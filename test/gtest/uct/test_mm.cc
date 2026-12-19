/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2015. ALL RIGHTS RESERVED.
*
* See file LICENSE for terms.
*/

extern "C" {
#include <uct/api/uct.h>
#include <uct/sm/mm/base/mm_md.h>
#include <uct/sm/mm/base/mm_ep.h>
#include <ucs/time/time.h>
}
#include "uct_p2p_test.h"
#include <common/test.h>
#include "uct_test.h"


class test_uct_mm : public uct_test {
public:

    struct mm_resource : public resource {
        std::string  shm_dir;

        mm_resource(const resource& res, const std::string& shm_dir = "") :
            resource(res.component, res.component_name, res.md_name,
                     res.local_cpus, res.tl_name, res.dev_name, res.dev_type,
                     res.sys_device),
            shm_dir(shm_dir)
        {
        }

        virtual std::string name() const {
            std::string name = resource::name();
            if (!shm_dir.empty()) {
                name += ",dir=" + shm_dir;
            }
            return name;
        }
    };

    typedef struct {
        unsigned length;
        /* data follows */
    } recv_desc_t;

    static std::vector<const resource*> enum_resources(const std::string& tl_name) {
        static std::vector<mm_resource> all_resources;

        if (all_resources.empty()) {
            std::vector<const resource*> r = uct_test::enum_resources("");
            for (std::vector<const resource*>::iterator iter = r.begin();
                 iter != r.end(); ++iter) {
                if ((*iter)->tl_name == "posix") {
                    enum_posix_variants(**iter, all_resources);
                } else {
                    all_resources.push_back(mm_resource(**iter));
                }
            }
        }

        return filter_resources(all_resources, resource::is_equal_tl_name,
                                tl_name);
    }

    test_uct_mm() : m_e1(NULL), m_e2(NULL) {
        if (GetParam()->tl_name == "posix") {
            set_posix_config();
        }
    }

    const mm_resource* GetParam() {
        return dynamic_cast<const mm_resource*>(uct_test::GetParam());
    }

    static void enum_posix_variants(const resource &res,
                                    std::vector<mm_resource> &variants) {
        variants.push_back(mm_resource(res, "."       ));
        variants.push_back(mm_resource(res, "/dev/shm"));
    }

    void set_posix_config() {
        set_config("POSIX_DIR=" + GetParam()->shm_dir);
    }

    virtual void init() {
        uct_test::init();

        m_e1 = uct_test::create_entity(0);
        m_entities.push_back(m_e1);

        check_skip_test();

        m_e2 = uct_test::create_entity(0);
        m_entities.push_back(m_e2);

        m_e1->connect(0, *m_e2, 0);
        m_e2->connect(0, *m_e1, 0);
    }

    static ucs_status_t mm_am_handler(void *arg, void *data, size_t length,
                                      unsigned flags) {
        recv_desc_t *my_desc = (recv_desc_t *) arg;
        uint64_t *test_mm_hdr = (uint64_t *) data;
        uint64_t *actual_data = (uint64_t *) test_mm_hdr + 1;
        unsigned data_length = length - sizeof(test_mm_hdr);

        my_desc->length = data_length;
        if (*test_mm_hdr == 0xbeef) {
            memcpy(my_desc + 1, actual_data, data_length);
        }

        return UCS_OK;
    }

    bool check_md_caps(uint64_t flags) {
        FOR_EACH_ENTITY(iter) {
            if (!(ucs_test_all_flags((*iter)->md_attr().flags, flags))) {
                return false;
            }
        }
        return true;
    }

    void test_attach_ptr(void *ptr, void *attach_ptr, uint64_t magic)
    {
        *(uint64_t*)attach_ptr = 0;
        ucs_memory_cpu_store_fence();

        *(uint64_t*)ptr        = magic;
        ucs_memory_cpu_load_fence();

        /* Writing to *ptr should also update *attach_ptr */
        EXPECT_EQ(magic, *(uint64_t*)attach_ptr)
            << "ptr=" << ptr << " attach_ptr=" << attach_ptr;

        UCS_TEST_MESSAGE <<  std::hex << *(uint64_t*)attach_ptr;
   }

    uct_mm_md_t *md(entity *e) {
        return ucs_derived_of(e->md(), uct_mm_md_t);
    }

    void test_attach(void *ptr, uct_mem_h memh, size_t size)
    {
        uct_mm_seg_t *seg = (uct_mm_seg_t*)memh;
        ucs_status_t status;

        size_t iface_addr_len = uct_mm_md_mapper_call(md(m_e1), iface_addr_length);
        std::vector<uint8_t> iface_addr(iface_addr_len);

        status = uct_mm_md_mapper_call(md(m_e1), iface_addr_pack, &iface_addr[0]);
        ASSERT_UCS_OK(status);

        uct_mm_remote_seg_t rseg;
        status = uct_mm_md_mapper_call(md(m_e2), mem_attach, seg->seg_id, size,
                                       &iface_addr[0], &rseg);
        ASSERT_UCS_OK(status);

        test_attach_ptr(ptr, rseg.address, 0xdeadbeef11111);

        uct_mm_md_mapper_call(md(m_e2), mem_detach, &rseg);
    }

    void test_rkey(void *ptr, uct_mem_h memh, size_t size)
    {
        ucs_status_t status;

        std::vector<uint8_t> rkey_buffer(m_e1->md_attr().rkey_packed_size);

        status = uct_md_mkey_pack(m_e1->md(), memh, &rkey_buffer[0]);
        ASSERT_UCS_OK(status);

        uct_rkey_bundle_t rkey_ob;
        status = uct_rkey_unpack(GetParam()->component, &rkey_buffer[0], &rkey_ob);
        ASSERT_UCS_OK(status);

        /* For shared memory transports, rkey is the offset between local and
         * remote pointers.
         */
        test_attach_ptr(ptr, UCS_PTR_BYTE_OFFSET(ptr, rkey_ob.rkey),
                        0xdeadbeef22222);

        uct_rkey_release(GetParam()->component, &rkey_ob);
    }

    void test_memh(void *ptr, uct_mem_h memh, size_t size) {
        test_attach(ptr, memh, size);
        test_attach(ptr, memh, size);
        test_rkey(ptr, memh, size);
    }

    void mem_alloc(uct_allocated_memory_t *mem)
    {
        size_t size               = ucs_min(100000u, m_e1->md_attr().max_alloc);
        uct_md_h md_ref           = m_e1->md();
        uct_alloc_method_t method = UCT_ALLOC_METHOD_MD;
        uct_mem_alloc_params_t params;

        params.field_mask = UCT_MEM_ALLOC_PARAM_FIELD_FLAGS    |
                            UCT_MEM_ALLOC_PARAM_FIELD_ADDRESS  |
                            UCT_MEM_ALLOC_PARAM_FIELD_MEM_TYPE |
                            UCT_MEM_ALLOC_PARAM_FIELD_MDS      |
                            UCT_MEM_ALLOC_PARAM_FIELD_NAME;
        params.flags      = UCT_MD_MEM_ACCESS_ALL;
        params.name       = "test_mm";
        params.mem_type   = UCS_MEMORY_TYPE_HOST;
        params.address    = NULL;
        params.mds.mds    = &md_ref;
        params.mds.count  = 1;

        ASSERT_UCS_OK(uct_mem_alloc(size, &method, 1, &params, mem));
    }

protected:
    entity *m_e1, *m_e2;
};

UCS_TEST_SKIP_COND_P(test_uct_mm, open_for_posix,
                     check_caps(UCT_IFACE_FLAG_AM_SHORT | UCT_IFACE_FLAG_CB_SYNC))
{
    uint64_t send_data   = 0xdeadbeef;
    uint64_t test_mm_hdr = 0xbeef;
    recv_desc_t *recv_buffer;

    recv_buffer = (recv_desc_t *)malloc(sizeof(*recv_buffer) +
                                        sizeof(uint64_t));
    recv_buffer->length = 0; /* Initialize length to 0 */

    /* set a callback for the uct to invoke for receiving the data */
    uct_iface_set_am_handler(m_e2->iface(), 0, mm_am_handler , recv_buffer,
                             0);

    /* send the data */
    uct_ep_am_short(m_e1->ep(0), 0, test_mm_hdr, &send_data, sizeof(send_data));

    /* progress sender and receiver until the receiver gets the message */
    wait_for_flag(&recv_buffer->length);

    ASSERT_EQ(sizeof(send_data), recv_buffer->length);
    EXPECT_EQ(send_data, *(uint64_t*)(recv_buffer+1));

    free(recv_buffer);
}

UCS_TEST_SKIP_COND_P(test_uct_mm, alloc,
                     !check_md_caps(UCT_MD_FLAG_ALLOC)) {
    uct_allocated_memory_t mem;

    mem_alloc(&mem);
    test_memh(mem.address, mem.memh, mem.length);
    ASSERT_UCS_OK(uct_mem_free(&mem));
}

UCS_TEST_SKIP_COND_P(test_uct_mm, rkey_unpack_freed_segment,
                     !check_md_caps(UCT_MD_FLAG_ALLOC)) {
    std::vector<uint8_t> rkey_buffer(m_e1->md_attr().rkey_packed_size);
    uct_allocated_memory_t mem;
    uct_rkey_bundle_t rkey_ob;

    mem_alloc(&mem);
    ASSERT_UCS_OK(uct_md_mkey_pack(m_e1->md(), mem.memh, &rkey_buffer[0]));
    ASSERT_UCS_OK(uct_mem_free(&mem));

    /* The caller can still use the other memory domains of the remote key */
    EXPECT_EQ(UCS_ERR_UNREACHABLE,
              uct_rkey_unpack(GetParam()->component, &rkey_buffer[0],
                              &rkey_ob));
}

UCS_TEST_SKIP_COND_P(test_uct_mm, reg,
                     !check_md_caps(UCT_MD_FLAG_REG)) {

    size_t size = ucs_min(100000u, m_e1->md_attr().max_reg);
    ucs_status_t status;

    std::vector<uint8_t> buffer(size);

    uct_mem_h memh;
    status = uct_md_mem_reg(m_e1->md(), &buffer[0], size, UCT_MD_MEM_ACCESS_ALL,
                            &memh);
    ASSERT_UCS_OK(status);

    test_memh(&buffer[0], memh, size);

    status = uct_md_mem_dereg(m_e1->md(), memh);
    ASSERT_UCS_OK(status);
}

static ucs_status_t mm_test_am_noop(void *arg, void *data, size_t length,
                                    unsigned flags)
{
    return UCS_OK;
}

static void mm_test_saturate_fifo(uct_ep_h ep, uct_iface_h peer_iface)
{
    uint64_t send_data = 0xdeadbeef;
    ucs_status_t status;

    uct_iface_set_am_handler(peer_iface, 0, mm_test_am_noop, NULL, 0);
    do {
        status = uct_ep_am_short(ep, 0, 0xbeef, &send_data, sizeof(send_data));
    } while (status == UCS_OK);
    ASSERT_EQ(UCS_ERR_NO_RESOURCE, status);
}

static ucs_status_t mm_test_pending_cb(uct_pending_req_t *self)
{
    return UCS_OK;
}

static void mm_test_purge_cb(uct_pending_req_t *self, void *arg)
{
    ++(*(unsigned *)arg);
}

typedef struct {
    uct_pending_req_t req;
    uct_ep_h          ep;
    int               done;
} mm_flush_pending_ctx_t;

static ucs_status_t mm_test_flush_pending_cb(uct_pending_req_t *self)
{
    mm_flush_pending_ctx_t *ctx = ucs_container_of(self, mm_flush_pending_ctx_t,
                                                   req);
    ucs_status_t status         = uct_ep_flush(ctx->ep, 0, NULL);

    if (status == UCS_OK) {
        ctx->done = 1;
        return UCS_OK;
    }
    return status;
}

UCS_TEST_SKIP_COND_P(test_uct_mm, flush_queued,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT)) {
    uct_mm_ep_t *ep = ucs_derived_of(m_e1->ep(0), uct_mm_ep_t);
    unsigned purged = 0;
    uct_pending_req_t preq;

    mm_test_saturate_fifo(m_e1->ep(0), m_e2->iface());

    preq.func = mm_test_pending_cb;
    ASSERT_UCS_OK(uct_ep_pending_add(m_e1->ep(0), &preq, 0));
    EXPECT_EQ(UCS_ERR_NO_RESOURCE, uct_ep_flush(m_e1->ep(0), 0, NULL));

    wait_for_cond([ep]() { return ucs_arbiter_group_is_empty(&ep->arb_group); },
                  [this]() { progress(); });
    uct_ep_pending_purge(m_e1->ep(0), mm_test_purge_cb, &purged);
    EXPECT_EQ(0u, purged);
    EXPECT_TRUE(ucs_arbiter_group_is_empty(&ep->arb_group));
}

/* sends complete locally, so nothing is outstanding once the queue is purged */
UCS_TEST_SKIP_COND_P(test_uct_mm, flush_after_pending_purge,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT)) {
    uct_mm_ep_t *ep = ucs_derived_of(m_e1->ep(0), uct_mm_ep_t);
    unsigned purged = 0;
    uct_pending_req_t preq;

    mm_test_saturate_fifo(m_e1->ep(0), m_e2->iface());

    preq.func = mm_test_pending_cb;
    ASSERT_UCS_OK(uct_ep_pending_add(m_e1->ep(0), &preq, 0));

    uct_ep_pending_purge(m_e1->ep(0), mm_test_purge_cb, &purged);
    EXPECT_EQ(1u, purged);
    EXPECT_TRUE(ucs_arbiter_group_is_empty(&ep->arb_group));
    EXPECT_EQ(UCS_OK, uct_ep_flush(m_e1->ep(0), 0, NULL));
}

/* another ep filled the shared FIFO; this ep has nothing queued */
UCS_TEST_SKIP_COND_P(test_uct_mm, flush_idle_ep_full_fifo,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT)) {
    unsigned purged = 0;
    uct_pending_req_t preq;
    uct_mm_ep_t *idle_ep;

    m_e1->connect(1, *m_e2, 1);
    idle_ep = ucs_derived_of(m_e1->ep(1), uct_mm_ep_t);

    mm_test_saturate_fifo(m_e1->ep(0), m_e2->iface());
    ASSERT_TRUE(ucs_arbiter_group_is_empty(&idle_ep->arb_group));

    EXPECT_EQ(UCS_OK, uct_ep_flush(m_e1->ep(1), 0, NULL));

    /* the FIFO is full, so the request must be queued rather than sent */
    preq.func = mm_test_pending_cb;
    EXPECT_UCS_OK(uct_ep_pending_add(m_e1->ep(1), &preq, 0));

    while (m_e2->progress()) {
    }
    wait_for_cond([idle_ep]() {
                      return ucs_arbiter_group_is_empty(&idle_ep->arb_group);
                  },
                  [this]() { progress(); });
    EXPECT_TRUE(ucs_arbiter_group_is_empty(&idle_ep->arb_group));

    uct_ep_pending_purge(m_e1->ep(1), mm_test_purge_cb, &purged);
}

/* a flush issued from a pending callback must complete, not reschedule */
UCS_TEST_SKIP_COND_P(test_uct_mm, flush_pending_dispatch_completes,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT)) {
    uct_mm_ep_t *ep = ucs_derived_of(m_e1->ep(0), uct_mm_ep_t);
    unsigned purged = 0;
    mm_flush_pending_ctx_t ctx;

    mm_test_saturate_fifo(m_e1->ep(0), m_e2->iface());
    ASSERT_TRUE(ucs_arbiter_group_is_scheduled(&ep->arb_group));
    ASSERT_EQ(UCS_ERR_NO_RESOURCE, uct_ep_flush(m_e1->ep(0), 0, NULL));

    ctx.req.func = mm_test_flush_pending_cb;
    ctx.ep       = m_e1->ep(0);
    ctx.done     = 0;
    ASSERT_UCS_OK(uct_ep_pending_add(m_e1->ep(0), &ctx.req, 0));

    wait_for_flag(&ctx.done);
    EXPECT_TRUE(ctx.done);
    EXPECT_TRUE(ucs_arbiter_group_is_empty(&ep->arb_group));

    /* ctx.req may still be queued if the wait timed out */
    uct_ep_pending_purge(m_e1->ep(0), mm_test_purge_cb, &purged);
}

static ucs_status_t mm_test_pending_no_res_cb(uct_pending_req_t *self)
{
    return UCS_ERR_NO_RESOURCE;
}

UCS_TEST_SKIP_COND_P(test_uct_mm, flush_pending_add_consistency,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT)) {
    unsigned purged = 0;
    uct_pending_req_t preq, extra;

    mm_test_saturate_fifo(m_e1->ep(0), m_e2->iface());

    preq.func = mm_test_pending_no_res_cb;
    ASSERT_UCS_OK(uct_ep_pending_add(m_e1->ep(0), &preq, 0));

    /* refresh cached_tail while the request stays queued */
    while (m_e2->progress()) {
    }
    m_e1->progress();

    EXPECT_EQ(UCS_ERR_NO_RESOURCE, uct_ep_flush(m_e1->ep(0), 0, NULL));

    extra.func = mm_test_pending_cb;
    EXPECT_NE(UCS_ERR_BUSY, uct_ep_pending_add(m_e1->ep(0), &extra, 0));

    uct_ep_pending_purge(m_e1->ep(0), mm_test_purge_cb, &purged);
}

#define MM_TEST_AM_ID_ORDER 1

typedef struct {
    uct_pending_req_t req;
    uct_ep_h          ep;
    uint64_t          seq;
    int               blocked;
} mm_order_ctx_t;

static ucs_status_t mm_test_am_record(void *arg, void *data, size_t length,
                                      unsigned flags)
{
    static_cast<std::vector<uint64_t>*>(arg)->push_back(*(uint64_t*)data);
    return UCS_OK;
}

static ucs_status_t mm_test_order_pending_cb(uct_pending_req_t *self)
{
    mm_order_ctx_t *ctx = ucs_container_of(self, mm_order_ctx_t, req);

    if (ctx->blocked) {
        return UCS_ERR_NO_RESOURCE;
    }

    return uct_ep_am_short(ctx->ep, MM_TEST_AM_ID_ORDER, ctx->seq, &ctx->seq,
                           sizeof(ctx->seq));
}

UCS_TEST_SKIP_COND_P(test_uct_mm, pending_add_preserves_order,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT)) {
    uct_mm_ep_t *ep = ucs_derived_of(m_e1->ep(0), uct_mm_ep_t);
    unsigned purged = 0;
    std::vector<uint64_t> received;
    mm_order_ctx_t first, second;
    ucs_status_t status;

    mm_test_saturate_fifo(m_e1->ep(0), m_e2->iface());
    uct_iface_set_am_handler(m_e2->iface(), MM_TEST_AM_ID_ORDER,
                             mm_test_am_record, &received, 0);

    first.req.func = mm_test_order_pending_cb;
    first.ep       = m_e1->ep(0);
    first.seq      = 1;
    first.blocked  = 1;
    ASSERT_UCS_OK(uct_ep_pending_add(m_e1->ep(0), &first.req, 0));

    /* refresh cached_tail while the first request stays queued */
    while (m_e2->progress()) {
    }
    m_e1->progress();
    EXPECT_TRUE(ucs_arbiter_group_is_scheduled(&ep->arb_group));

    second.req.func = mm_test_order_pending_cb;
    second.ep       = m_e1->ep(0);
    second.seq      = 2;
    second.blocked  = 0;

    /* BUSY means send now, which would overtake 'first' */
    status = uct_ep_pending_add(m_e1->ep(0), &second.req, 0);
    if (status == UCS_ERR_BUSY) {
        EXPECT_UCS_OK(uct_ep_am_short(m_e1->ep(0), MM_TEST_AM_ID_ORDER,
                                      second.seq, &second.seq,
                                      sizeof(second.seq)));
    } else {
        EXPECT_UCS_OK(status);
    }

    first.blocked = 0;
    wait_for_cond([&received]() { return received.size() == 2; },
                  [this]() { progress(); });

    /* contexts may still be queued if the wait timed out */
    uct_ep_pending_purge(m_e1->ep(0), mm_test_purge_cb, &purged);

    ASSERT_EQ(2u, received.size());
    EXPECT_EQ(first.seq, received[0]);
    EXPECT_EQ(second.seq, received[1]);
}

typedef struct {
    uct_pending_req_t req;
    uct_ep_h          ep;
    uint64_t          seq;
    int               sent;
    const int         *behind_sent;  /* set: flush after sending */
    int               behind_sent_at_flush;
    ucs_status_t      flush_status;
} mm_flush_in_cb_ctx_t;

static ucs_status_t mm_test_send_flush_pending_cb(uct_pending_req_t *self)
{
    mm_flush_in_cb_ctx_t *ctx = ucs_container_of(self, mm_flush_in_cb_ctx_t,
                                                 req);
    ucs_status_t status;

    status = uct_ep_am_short(ctx->ep, MM_TEST_AM_ID_ORDER, ctx->seq, &ctx->seq,
                             sizeof(ctx->seq));
    if (status != UCS_OK) {
        return status;
    }

    ctx->sent = 1;
    if (ctx->behind_sent != NULL) {
        ctx->flush_status         = uct_ep_flush(ctx->ep, 0, NULL);
        ctx->behind_sent_at_flush = *ctx->behind_sent;
    }
    return UCS_OK;
}

/* flush from a dispatched callback reports completion, even with requests
 * queued behind the dispatched one */
UCS_TEST_SKIP_COND_P(test_uct_mm, flush_in_pending_cb_with_queued,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT)) {
    unsigned purged = 0;
    std::vector<uint64_t> received;
    mm_flush_in_cb_ctx_t first, second;

    mm_test_saturate_fifo(m_e1->ep(0), m_e2->iface());
    uct_iface_set_am_handler(m_e2->iface(), MM_TEST_AM_ID_ORDER,
                             mm_test_am_record, &received, 0);

    second.req.func    = mm_test_send_flush_pending_cb;
    second.ep          = m_e1->ep(0);
    second.seq         = 2;
    second.sent        = 0;
    second.behind_sent = NULL;

    first.req.func             = mm_test_send_flush_pending_cb;
    first.ep                   = m_e1->ep(0);
    first.seq                  = 1;
    first.sent                 = 0;
    first.behind_sent          = &second.sent;
    first.behind_sent_at_flush = -1;
    first.flush_status         = UCS_ERR_LAST;

    ASSERT_UCS_OK(uct_ep_pending_add(m_e1->ep(0), &first.req, 0));
    EXPECT_UCS_OK(uct_ep_pending_add(m_e1->ep(0), &second.req, 0));

    wait_for_cond([&received]() { return received.size() == 2; },
                  [this]() { progress(); });

    /* contexts may still be queued if the wait timed out */
    uct_ep_pending_purge(m_e1->ep(0), mm_test_purge_cb, &purged);

    EXPECT_EQ(UCS_OK, first.flush_status);
    EXPECT_EQ(0, first.behind_sent_at_flush);
    ASSERT_EQ(2u, received.size());
    EXPECT_EQ(first.seq, received[0]);
    EXPECT_EQ(second.seq, received[1]);
}

UCT_INSTANTIATE_MM_TEST_CASE(test_uct_mm)
