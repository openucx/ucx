/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
* Copyright (C) UT-Battelle, LLC. 2016. ALL RIGHTS RESERVED.
* Copyright (C) ARM Ltd. 2016.All rights reserved.
* See file LICENSE for terms.
*/

#include "test_rc.h"
#include <uct/ib/rc/verbs/rc_verbs.h>
#include <uct/test_peer_failure.h>

#include <memory>
#include <vector>

extern "C" {
#include <ucs/arch/cpu.h>
#include <ucs/debug/memtrack_int.h>
#include <uct/api/v2/uct_v2.h>
}

#ifdef HAVE_MLX5_DV
extern "C" {
#include <uct/ib/mlx5/rc/rc_mlx5_common.h>
#include <uct/ib/mlx5/rc/rc_mlx5.h>
}
#endif


void test_rc::init()
{
    uct_test::init();

    m_e1 = uct_test::create_entity(0);
    m_entities.push_back(m_e1);

    check_skip_test();

    m_e2 = uct_test::create_entity(0);
    m_entities.push_back(m_e2);

    connect();
}

void test_rc::connect()
{
    m_e1->connect(0, *m_e2, 0);
    m_e2->connect(0, *m_e1, 0);

    uct_iface_set_am_handler(m_e1->iface(), 0, am_dummy_handler, NULL, 0);
    uct_iface_set_am_handler(m_e2->iface(), 0, am_dummy_handler, NULL, 0);
}

// Check that iface tx ops buffer and flush comp memory pool are moderated
// properly when we have communication ops + lots of flushes
void test_rc::test_iface_ops(int cq_len)
{
    entity *e = uct_test::create_entity(0);
    m_entities.push_back(e);
    e->connect(0, *m_e2, 0);

    mapped_buffer sendbuf(1024, 0ul, *e);
    mapped_buffer recvbuf(1024, 0ul, *m_e2);
    uct_completion_t comp;
    comp.count = cq_len * 512; // some big value to avoid func invocation
    comp.func  = NULL;

    UCS_TEST_GET_BUFFER_IOV(iov, iovcnt, sendbuf.ptr(), sendbuf.length(),
                            sendbuf.memh(), m_e1->iface_attr().cap.put.max_iov);
    // For _x transports several CQEs can be consumed per WQE, post less put zcopy
    // ops, so that flush would be successful (otherwise flush will return
    // NO_RESOURCES and completion will not be added for it).
    for (int i = 0; i < cq_len / 5; i++) {
        ASSERT_UCS_OK_OR_INPROGRESS(uct_ep_put_zcopy(e->ep(0), iov, iovcnt,
                                                     recvbuf.addr(),
                                                     recvbuf.rkey(), &comp));

        // Create some stress on iface (flush mp):
        // post 10 flushes per every put.
        for (int j = 0; j < 10; j++) {
            ASSERT_UCS_OK_OR_INPROGRESS(uct_ep_flush(e->ep(0), 0, &comp));
        }
    }

    flush();
}

UCS_TEST_SKIP_COND_P(test_rc, stress_iface_ops,
                     !check_caps(UCT_IFACE_FLAG_PUT_ZCOPY)) {
    int cq_len = 16;

    if (UCS_OK != uct_config_modify(m_iface_config, "RC_TX_CQ_LEN",
                                    ucs::to_string(cq_len).c_str())) {
        UCS_TEST_ABORT("Error: cannot modify RC_TX_CQ_LEN");
    }

    test_iface_ops(cq_len);
}

/* Check only rc_tx_ops since stats nodes can be retained until exit. */
static void get_rc_tx_ops_size(size_t &bytes)
{
    char *buf;
    size_t length;
    FILE *stream;
    const char *entry;
    int parsed;

    stream = open_memstream(&buf, &length);
    ASSERT_NE(nullptr, stream);
    ucs_memtrack_dump(stream);
    fclose(stream);

    entry  = strstr(buf, "rc_tx_ops:");
    parsed = (entry == nullptr) ? 0 :
             sscanf(entry, "rc_tx_ops: size: %zu", &bytes);
    free(buf);

    ASSERT_EQ(1, parsed);
}

UCS_TEST_P(test_rc, tx_ops_init_failure, "MEMTRACK_DEST=/dev/null")
{
    const bool was_tracking = ucs_memtrack_is_enabled();
    size_t before           = 0;
    size_t after            = 0;
    uct_iface_h iface;
    ucs_status_t status;

    if (was_tracking) {
        get_rc_tx_ops_size(before);
    } else {
        ucs_memtrack_init();
    }

    {
        /* The send pools share a writable ops table. Clear a mandatory
         * callback so mpool init fails after rc_tx_ops is allocated. */
        auto *ops = const_cast<ucs_mpool_ops_t*>(
                rc_iface(m_e1)->tx.send_op_mp.data->ops);
        ucs::mock mock;
        scoped_log_handler slh(wrap_errors_logger);

        mock.setup<ucs_mpool_chunk_alloc_func_t>(&ops->chunk_alloc, nullptr);
        status = uct_iface_open(m_e1->md(), m_e1->worker(),
                                &m_e1->iface_params(), m_iface_config, &iface);
    }

    if (status == UCS_OK) {
        uct_iface_close(iface);
    }

    get_rc_tx_ops_size(after);
    if (!was_tracking) {
        ucs_memtrack_cleanup();
    }

    ASSERT_EQ(UCS_ERR_INVALID_PARAM, status);
    EXPECT_EQ(before, after);
}

UCS_TEST_P(test_rc, tx_cq_moderation) {
    unsigned tx_mod   = ucs_min(rc_iface(m_e1)->config.tx_moderation / 4, 8);
    int16_t init_rsc  = rc_ep(m_e1)->txqp.available;

    send_am_messages(m_e1, tx_mod, UCS_OK);

    int16_t rsc = rc_ep(m_e1)->txqp.available;

    EXPECT_LE(rsc, init_rsc);

    short_progress_loop(100);

    EXPECT_EQ(rsc, rc_ep(m_e1)->txqp.available);

    flush();

    EXPECT_EQ(init_rsc, rc_ep(m_e1)->txqp.available);
}

UCS_TEST_P(test_rc, flush_fc, "FLUSH_MODE?=fc") {
    send_am_messages(m_e1, 1, UCS_OK);

    ucs_status_t status;
    do {
        status = uct_ep_flush(m_e1->ep(0), 0, NULL);
        short_progress_loop();
        if (status != UCS_ERR_NO_RESOURCE) {
            ASSERT_UCS_OK_OR_INPROGRESS(status);
        }
    } while (status != UCS_OK);
}

UCS_TEST_P(test_rc, flush_cancel_idle)
{
    flush();
    EXPECT_FALSE(rc_ep(m_e1)->flags & UCT_RC_EP_FLAG_FLUSH_CANCEL);
    ASSERT_UCS_OK(uct_ep_flush(m_e1->ep(0), UCT_FLUSH_FLAG_CANCEL, NULL));
    EXPECT_TRUE(rc_ep(m_e1)->flags & UCT_RC_EP_FLAG_FLUSH_CANCEL);
    ASSERT_UCS_OK(uct_ep_flush(m_e1->ep(0), UCT_FLUSH_FLAG_CANCEL, NULL));
}

UCS_TEST_P(test_rc, fence_am_short_consumed, "RC_FENCE=weak")
{
    uct_ib_fence_info_t *fence_info;

    if (GetParam()->tl_name == "rc_verbs") {
        fence_info = &ucs_derived_of(m_e1->ep(0), uct_rc_verbs_ep_t)->fi;
    } else {
#ifdef HAVE_MLX5_DV
        fence_info =
                &ucs_derived_of(m_e1->ep(0),
                                uct_rc_mlx5_ep_t)->super.tx.wq.fi;
#else
        UCS_TEST_ABORT("rc_mlx5 transport requires mlx5 DV support");
#endif
    }

    ASSERT_UCS_OK(uct_ep_fence(m_e1->ep(0), 0));
    EXPECT_NE(rc_iface(m_e1)->tx.fi.fence_beat, fence_info->fence_beat);

    ASSERT_UCS_OK(uct_ep_am_short(m_e1->ep(0), 0, 0, NULL, 0));
    EXPECT_EQ(rc_iface(m_e1)->tx.fi.fence_beat, fence_info->fence_beat);
}

void test_rc::test_sgl_reserve(unsigned flags)
{
    const bool get           = flags & SGL_GET;
    const bool cq_limited    = flags & SGL_CQ_LIMITED;
    const bool add_pending   = flags & SGL_ADD_PENDING;
    uct_iface_attr_v2_t attr = {};
    const size_t count       = 2;
    uct_rc_iface_t *iface    = rc_iface(m_e1);
    uct_rc_ep_t *ep          = rc_ep(m_e1);
    int cq_hidden            = 0;
    ucs_status_t status;
    uct_pending_req_t pend_req;
    size_t length;

    /* Without a WQE in flight, no completion releases a CQ reserve, only the
     * purge of the pending request does */
    ASSERT_TRUE(!cq_limited || add_pending);

    attr.field_mask = UCT_IFACE_ATTR_FIELD_CAP_FLAGS |
                      UCT_IFACE_ATTR_FIELD_MAX_PUT_SGL_ZCOPY_COUNT |
                      UCT_IFACE_ATTR_FIELD_MAX_GET_SGL_ZCOPY_COUNT;
    ASSERT_UCS_OK(uct_iface_query_v2(m_e1->iface(), &attr));
    if (get) {
        if (!(attr.cap.flags & UCT_IFACE_FLAG_V2_GET_SGL_ZCOPY) ||
            (attr.max_get_sgl_zcopy_count < count)) {
            UCS_TEST_SKIP_R("get_sgl_zcopy is not supported");
        }

        length = ucs_max((size_t)64, m_e1->iface_attr().cap.get.min_zcopy);
    } else {
        if (!(attr.cap.flags & UCT_IFACE_FLAG_V2_PUT_SGL_ZCOPY) ||
            (attr.max_put_sgl_zcopy_count < count)) {
            UCS_TEST_SKIP_R("put_sgl_zcopy is not supported");
        }

        length = 64;
    }

    mapped_buffer s0(length, 0ul, *m_e1), s1(length, 0ul, *m_e1);
    mapped_buffer r0(length, 0ul, *m_e2), r1(length, 0ul, *m_e2);
    void *buffers[]    = {s0.ptr(), s1.ptr()};
    size_t lengths[]   = {length, length};
    uct_mem_h memhs[]  = {s0.memh(), s1.memh()};
    uint64_t raddrs[]  = {r0.addr(), r1.addr()};
    uct_rkey_t rkeys[] = {r0.rkey(), r1.rkey()};
    auto sgl_zcopy     = [&]() {
        return get ? uct_ep_get_sgl_zcopy(m_e1->ep(0), buffers, lengths,
                                          memhs, raddrs, rkeys, NULL, NULL,
                                          count, NULL) :
                     uct_ep_put_sgl_zcopy(m_e1->ep(0), buffers, lengths,
                                          memhs, raddrs, rkeys, NULL, NULL,
                                          count, NULL);
    };

    if (cq_limited) {
        /* Leave CQ credits for one WQE less than the operation needs */
        cq_hidden               = iface->tx.cq_available - (int)(count - 1);
        iface->tx.cq_available -= cq_hidden;
    } else {
        /* A single PUT SHORT consumes exactly one TXQP credit */
        const int16_t initial = uct_rc_txqp_available(&ep->txqp);
        for (int16_t i = initial; i > (int16_t)(count - 1); --i) {
            ASSERT_UCS_OK(uct_ep_put_short(m_e1->ep(0), s0.ptr(), 8,
                                           r0.addr(), r0.rkey()));
        }

        ASSERT_EQ(uct_rc_txqp_available(&ep->txqp), (int16_t)(count - 1));
        ASSERT_GT(iface->tx.cq_available, (int16_t)(count - 1));
    }

    status = sgl_zcopy();
    ASSERT_EQ(UCS_ERR_NO_RESOURCE, status);
    EXPECT_EQ((uint16_t)(cq_limited ? 0 : count - 1), ep->txqp_reserve);
    EXPECT_EQ((uint16_t)(cq_limited ? count - 1 : 0), ep->cq_reserve);

    if (add_pending) {
        pend_req.func = [](uct_pending_req_t*) -> ucs_status_t {
            return UCS_ERR_NO_RESOURCE;
        };

        /* The reserve makes pending_add queue the refused operation rather
         * than return BUSY, while a send of one WQE would still fit */
        EXPECT_UCS_OK(uct_ep_pending_add(m_e1->ep(0), &pend_req, 0));
    }

    EXPECT_EQ(UCS_ERR_NO_RESOURCE, sgl_zcopy());
    EXPECT_EQ(UCS_ERR_NO_RESOURCE,
              uct_ep_am_short(m_e1->ep(0), 0, 0, NULL, 0));

    if (add_pending) {
        /* The pending request never completes, so purge it to drop the
         * reserve */
        uct_ep_pending_purge(m_e1->ep(0), NULL, NULL);
    }

    iface->tx.cq_available += cq_hidden;

    /* Without pending requests, the reserve is dropped on TX completion */
    flush();

    EXPECT_EQ(0, ep->txqp_reserve);
    EXPECT_EQ(0, ep->cq_reserve);
}

UCS_TEST_SKIP_COND_P(test_rc, sgl_pending_am_order,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT |
                                 UCT_IFACE_FLAG_PENDING  |
                                 UCT_IFACE_FLAG_PUT_SHORT))
{
    test_sgl_reserve(SGL_ADD_PENDING);
}

UCS_TEST_SKIP_COND_P(test_rc, sgl_reserve_released_on_completion,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT |
                                 UCT_IFACE_FLAG_PUT_SHORT))
{
    test_sgl_reserve(0);
}

UCS_TEST_SKIP_COND_P(test_rc, sgl_get_pending_am_order,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT |
                                 UCT_IFACE_FLAG_PENDING  |
                                 UCT_IFACE_FLAG_PUT_SHORT))
{
    test_sgl_reserve(SGL_GET | SGL_ADD_PENDING);
}

UCS_TEST_SKIP_COND_P(test_rc, sgl_get_reserve_released_on_completion,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT |
                                 UCT_IFACE_FLAG_PUT_SHORT))
{
    test_sgl_reserve(SGL_GET);
}

UCS_TEST_SKIP_COND_P(test_rc, sgl_cq_reserve_pending,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT |
                                 UCT_IFACE_FLAG_PENDING))
{
    test_sgl_reserve(SGL_CQ_LIMITED | SGL_ADD_PENDING);
}

UCS_TEST_SKIP_COND_P(test_rc, sgl_get_cq_reserve_pending,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT |
                                 UCT_IFACE_FLAG_PENDING))
{
    test_sgl_reserve(SGL_GET | SGL_CQ_LIMITED | SGL_ADD_PENDING);
}

/* The resource check of an operation of value + 1 WQEs, as the SGL one */
static ucs_status_t
check_tx_resources(uct_rc_iface_t *iface, uct_rc_ep_t *ep, uint16_t value)
{
    UCT_RC_CHECK_CQE_VALUE_RET(iface, ep, UCS_ERR_NO_RESOURCE, value);
    UCT_RC_CHECK_TXQP_VALUE_RET(iface, ep, UCS_ERR_NO_RESOURCE, value);
    return UCS_OK;
}

UCS_TEST_SKIP_COND_P(test_rc, tx_resource_check_no_reserve,
                     !check_caps(UCT_IFACE_FLAG_PUT_SHORT))
{
    mapped_buffer sendbuf(8, 0ul, *m_e1), recvbuf(8, 0ul, *m_e2);
    uct_rc_iface_t *iface = rc_iface(m_e1);
    uct_rc_ep_t *ep       = rc_ep(m_e1);
    int cq_hidden;

    /* With one CQ credit, an operation of two WQEs does not fit, and a check
     * which refuses it must leave room for a send of one WQE */
    cq_hidden               = iface->tx.cq_available - 1;
    iface->tx.cq_available -= cq_hidden;
    EXPECT_EQ(UCS_ERR_NO_RESOURCE, check_tx_resources(iface, ep, 1));
    EXPECT_EQ(0, ep->cq_reserve);
    EXPECT_UCS_OK(uct_ep_put_short(m_e1->ep(0), sendbuf.ptr(), 8,
                                   recvbuf.addr(), recvbuf.rkey()));
    iface->tx.cq_available += cq_hidden;

    /* The same with one free WQE in the send queue */
    for (int16_t i = uct_rc_txqp_available(&ep->txqp); i > 1; --i) {
        ASSERT_UCS_OK(uct_ep_put_short(m_e1->ep(0), sendbuf.ptr(), 8,
                                       recvbuf.addr(), recvbuf.rkey()));
    }

    ASSERT_EQ(1, uct_rc_txqp_available(&ep->txqp));
    EXPECT_EQ(UCS_ERR_NO_RESOURCE, check_tx_resources(iface, ep, 1));
    EXPECT_EQ(0, ep->txqp_reserve);
    EXPECT_UCS_OK(uct_ep_put_short(m_e1->ep(0), sendbuf.ptr(), 8,
                                   recvbuf.addr(), recvbuf.rkey()));

    flush();
}

UCS_TEST_SKIP_COND_P(test_rc, relaxed_order_required_strong_fence,
                     GetParam()->tl_name != "rc_mlx5",
                     "IB_PCI_RELAXED_ORDERING=yes")
{
#ifdef HAVE_MLX5_DV
    uct_rc_mlx5_iface_common_t *iface =
            ucs_derived_of(m_e1->iface(), uct_rc_mlx5_iface_common_t);

    EXPECT_EQ(UCT_IB_MLX5_WQE_CTRL_FLAG_STRONG_ORDER,
              iface->config.put_fence_flag);
    EXPECT_EQ(UCT_IB_MLX5_WQE_CTRL_FLAG_STRONG_ORDER,
              iface->config.atomic_fence_flag);
#endif
}

UCS_TEST_SKIP_COND_P(test_rc, relaxed_order_required_rejects_verbs,
                     GetParam()->tl_name != "rc_verbs")
{
    uct_ib_md_t *md                  = uct_ib_iface_md(&rc_iface(m_e1)->super);
    int saved_relaxed_order_required = md->relaxed_order_required;
    uct_iface_h iface                = NULL;
    ucs_status_t status;

    md->relaxed_order_required = 1;
    status = uct_iface_open(m_e1->md(), m_e1->worker(), &m_e1->iface_params(),
                            m_iface_config, &iface);
    md->relaxed_order_required = saved_relaxed_order_required;

    if (status == UCS_OK) {
        uct_iface_close(iface);
    }

    EXPECT_EQ(UCS_ERR_UNSUPPORTED, status);
}

/* Synthesize an error receive completion by replacing the poll_cq() operation
 * of the device context: receive work requests go to the shared receive queue,
 * which verbs can not move to an error state. */
static struct {
    struct ibv_cq      *cq;
    void               *desc;
    int                inject;
} failed_rx;

static int failed_rx_poll_cq(struct ibv_cq *cq, int num_entries,
                             struct ibv_wc *wc)
{
    if ((cq != failed_rx.cq) || (num_entries < 1) || !failed_rx.inject) {
        return 0;
    }

    failed_rx.inject = 0;
    wc[0].status     = IBV_WC_REM_ABORT_ERR;
    wc[0].wr_id      = (uintptr_t)failed_rx.desc;
    return 1;
}

static bool is_desc_in_pool(ucs_mpool_t *mp, void *desc)
{
    ucs_mpool_elem_t *elem;

    for (elem = mp->freelist; elem != NULL; elem = elem->next) {
        VALGRIND_MAKE_MEM_DEFINED(elem, sizeof(*elem));
        if (UCS_PTR_BYTE_OFFSET(elem, sizeof(*elem)) == desc) {
            return true;
        }
    }

    return false;
}

/* The repost batch must stay above the single completion reported here, so
 * that the released descriptor is not posted again. */
UCS_TEST_SKIP_COND_P(test_rc, failed_rx_release_desc,
                     GetParam()->tl_name != "rc_verbs", "IB_RX_MAX_BATCH=16")
{
    uct_rc_iface_t *rc = rc_iface(m_e2);

    if (ucs_derived_of(rc, uct_rc_verbs_iface_t)->srq == NULL) {
        UCS_TEST_SKIP_R("SRQ is disabled");
    }

    failed_rx.desc = ucs_mpool_get(&rc->rx.mp);
    ASSERT_TRUE(failed_rx.desc != NULL);

    failed_rx.cq     = rc->super.cq[UCT_IB_DIR_RX];
    failed_rx.inject = 1;

    ucs::mock mock;
    mock.setup(&failed_rx.cq->context->ops.poll_cq, failed_rx_poll_cq);

    progress();
    ASSERT_FALSE(failed_rx.inject);

    /* The completion was reported for a work request the queue never held */
    rc->rx.srq.available--;

    EXPECT_TRUE(is_desc_in_pool(&rc->rx.mp, failed_rx.desc))
            << "receive descriptor leaked";
}

/* A transport which fails to initialize an endpoint must remove it from
 * iface->ep_list, or uct_rc_iface_flush() would touch freed memory. */
UCS_TEST_SKIP_COND_P(test_rc, ep_init_failure_removed_from_ep_list,
                     GetParam()->tl_name != "rc_verbs")
{
    /* rx.max_bufs bounds the receive pool below rx.queue_len, and pinning
     * rx.bufs_grow keeps the pool valid regardless of rx.queue_len. */
    if (uct_config_modify(m_iface_config, "IB_RX_MAX_BUFS", "8") != UCS_OK) {
        UCS_TEST_SKIP_R("cannot limit the receive buffer pool");
    }

    ASSERT_UCS_OK(uct_config_modify(m_iface_config, "IB_RX_BUFS_GROW", "8"));

    ucs::handle<uct_iface_h> new_iface;
    UCS_TEST_CREATE_HANDLE(uct_iface_h, new_iface, uct_iface_close,
                           uct_iface_open, m_e1->md(), m_e1->worker(),
                           &m_e1->iface_params(), m_iface_config);

    uct_rc_iface_t *rc = ucs_derived_of(new_iface.get(), uct_rc_iface_t);
    if (rc->rx.srq.quota == 0) {
        UCS_TEST_SKIP_R("SRQ is disabled");
    }

    /* Compare the entry rather than walk the list, to not read freed memory. */
    ucs_list_link_t *first = rc->ep_list.next;

    uct_ep_params_t ep_params;
    ep_params.field_mask = UCT_EP_PARAM_FIELD_IFACE;
    ep_params.iface      = new_iface.get();

    scoped_log_handler wrap_err(wrap_errors_logger);
    scoped_log_handler wrap_warn(wrap_warns_logger);
    uct_ep_h ep          = NULL;
    ucs_status_t status  = uct_ep_create(&ep_params, &ep);

    if (ep != NULL) {
        uct_ep_destroy(ep); /* an unexpected ep would add a cleanup warning */
    }

    ASSERT_EQ(UCS_ERR_NO_MEMORY, status);
    EXPECT_EQ(first, rc->ep_list.next);
}

UCT_INSTANTIATE_RC_TEST_CASE(test_rc)

#ifdef HAVE_MLX5_DV
class test_rc_mlx5_psn : public test_rc {
public:
    void init() override
    {
        uct_test::init();

        modify_config("IB_PATH_MTU", "4096");
        m_e1 = uct_test::create_entity(0);
        m_entities.push_back(m_e1);

        check_skip_test();

        modify_config("IB_PATH_MTU", "512");
        m_e2 = uct_test::create_entity(0);
        m_entities.push_back(m_e2);

        connect();
    }

protected:
    uct_ib_mlx5_txwq_t *txwq()
    {
        return &ucs_derived_of(m_e1->ep(0),
                               uct_rc_mlx5_ep_t)->super.tx.wq;
    }
};

UCS_TEST_P(test_rc_mlx5_psn, path_mtu_from_rc_qp)
{
    uct_ib_iface_t *local_iface =
            ucs_derived_of(m_e1->iface(), uct_ib_iface_t);
    uct_ib_iface_t *peer_iface =
            ucs_derived_of(m_e2->iface(), uct_ib_iface_t);

    EXPECT_EQ(IBV_MTU_4096, local_iface->config.path_mtu);
    EXPECT_EQ(IBV_MTU_512, peer_iface->config.path_mtu);
    EXPECT_EQ(511, txwq()->path_mtu_mask);
    EXPECT_EQ(9, txwq()->path_mtu_shift);
}

UCS_TEST_SKIP_COND_P(test_rc_mlx5_psn, next_wqe_psn,
                     !check_caps(UCT_IFACE_FLAG_PUT_ZCOPY))
{
    static const size_t length = 513;
    uct_ib_mlx5_txwq_t *wq    = txwq();
    mapped_buffer sendbuf(length, 0ul, *m_e1);
    mapped_buffer recvbuf(length, 0ul, *m_e2);
    uct_iov_t zero_iov = {};
    uct_completion_t comp;
    ucs_status_t status;

    EXPECT_EQ(0, uct_ib_mlx5_txwq_get_next_wqe_psn(wq));

    ASSERT_UCS_OK(uct_ep_am_short(m_e1->ep(0), 0, 0, NULL, 0));
    EXPECT_EQ(1, uct_ib_mlx5_txwq_get_next_wqe_psn(wq));

    comp.func   = [](uct_completion_t*) {};
    comp.count  = 1;
    comp.status = UCS_OK;

    UCS_TEST_GET_BUFFER_IOV(iov, iovcnt, sendbuf.ptr(), sendbuf.length(),
                            sendbuf.memh(), 1);
    status = uct_ep_put_zcopy(m_e1->ep(0), iov, iovcnt, recvbuf.addr(),
                              recvbuf.rkey(), &comp);
    ASSERT_UCS_OK_OR_INPROGRESS(status);

    /* The RC QP uses the peer's 512-byte path MTU, so 513 bytes use 2 PSNs. */
    EXPECT_EQ(3, uct_ib_mlx5_txwq_get_next_wqe_psn(wq));

    if (status == UCS_INPROGRESS) {
        wait_for_value(&comp.count, 0, true);
    }

    zero_iov.buffer = sendbuf.ptr();
    zero_iov.length = 0;
    zero_iov.memh   = sendbuf.memh();
    zero_iov.stride = 0;
    zero_iov.count  = 1;
    comp.count      = 1;
    comp.status     = UCS_OK;

    status = uct_ep_put_zcopy(m_e1->ep(0), &zero_iov, 1, recvbuf.addr(),
                              recvbuf.rkey(), &comp);
    ASSERT_UCS_OK_OR_INPROGRESS(status);
    EXPECT_EQ(4, uct_ib_mlx5_txwq_get_next_wqe_psn(wq));

    if (status == UCS_INPROGRESS) {
        wait_for_value(&comp.count, 0, true);
    }

    wq->next_wqe_psn = UCS_MASK(24);
    ASSERT_UCS_OK(uct_ep_am_short(m_e1->ep(0), 0, 0, NULL, 0));
    EXPECT_EQ(UCS_BIT(24), wq->next_wqe_psn);
    EXPECT_EQ(0, uct_ib_mlx5_txwq_get_next_wqe_psn(wq));

    flush();
}

_UCT_INSTANTIATE_TEST_CASE(test_rc_mlx5_psn, rc_mlx5)
#endif


class test_rc_max_wr : public test_rc {
protected:
    virtual void init() {
        ucs_status_t status1, status2;
        status1 = uct_config_modify(m_iface_config, "RC_VERBS_TX_MAX_WR", "32");
        status2 = uct_config_modify(m_iface_config, "RC_TX_MAX_BB", "32");
        if (status1 != UCS_OK && status2 != UCS_OK) {
            UCS_TEST_ABORT("Error: cannot set rc max wr/bb");
        }
        test_rc::init();
    }
};

/* Check that max_wr stops from sending */
UCS_TEST_SKIP_COND_P(test_rc_max_wr, send_limit,
                     !check_caps(UCT_IFACE_FLAG_AM_BCOPY))
{
    /* first 32 messages should be OK */
    send_am_messages(m_e1, 32, UCS_OK);

    /* next message - should fail */
    send_am_messages(m_e1, 1, UCS_ERR_NO_RESOURCE);

    progress_loop();
    send_am_messages(m_e1, 1, UCS_OK);
}

UCT_INSTANTIATE_RC_TEST_CASE(test_rc_max_wr)

#ifdef HAVE_MLX5_DV
class test_rc_mlx5_bf_copy : public test_rc {
public:
    virtual void init()
    {
        test_rc::init();

        if (!check_bf_caps()) {
            cleanup();
            UCS_TEST_SKIP_R("write-combining UAR is not supported");
        }

        m_rx_count  = 0;
        m_rx_errors = 0;
        uct_iface_set_am_handler(m_e2->iface(), AM_ID, am_handler, this, 0);
    }

    /* BlueFlame writes the full WQE to the MMIO register, which is only valid
     * when the UAR is write-combining. */
    bool check_bf_caps()
    {
        FOR_EACH_ENTITY(entity) {
            uct_ib_mlx5_md_t *md = ucs_derived_of((*entity)->md(),
                                                  uct_ib_mlx5_md_t);
            if (!(md->flags & UCT_IB_MLX5_MD_FLAG_UAR_USE_WC)) {
                return false;
            }
        }
        return true;
    }

protected:
    enum {
        AM_ID       = 0,
        NUM_ITERS   = 512,
        MAX_PAYLOAD = UCT_IB_MLX5_BF_REG_SIZE
    };

    /* Post AM shorts of varying size, so that single-BB and multi-BB BlueFlame
     * copies and the send queue wrap-around are all exercised. */
    void test_bf_copy()
    {
        uct_rc_mlx5_base_ep_t *ep;
        uint8_t payload[MAX_PAYLOAD];
        size_t max_len, len, i;
        ucs_status_t status;
        unsigned iter;

        ep = ucs_derived_of(m_e1->ep(0), uct_rc_mlx5_base_ep_t);
        ASSERT_TRUE(ep->tx.wq.reg != NULL);
        ASSERT_EQ(UCT_IB_MLX5_MMIO_MODE_BF_POST, ep->tx.wq.reg->mode);

        max_len = m_e1->iface_attr().cap.am.max_short - sizeof(uint64_t);
        if (max_len > sizeof(payload)) {
            max_len = sizeof(payload);
        }

        for (iter = 0; iter < NUM_ITERS; ++iter) {
            len = iter % (max_len + 1);
            for (i = 0; i < len; ++i) {
                payload[i] = iter + i;
            }

            do {
                status = uct_ep_am_short(m_e1->ep(0), AM_ID, iter, payload,
                                         len);
                if (status == UCS_ERR_NO_RESOURCE) {
                    progress_loop();
                }
            } while (status == UCS_ERR_NO_RESOURCE);

            ASSERT_UCS_OK(status);
        }

        flush();
        wait_for_value(&m_rx_count, (unsigned)NUM_ITERS, true);
        EXPECT_EQ((unsigned)NUM_ITERS, m_rx_count);
        EXPECT_EQ(0u, m_rx_errors);
    }

    static ucs_status_t am_handler(void *arg, void *data, size_t length,
                                   unsigned flags)
    {
        test_rc_mlx5_bf_copy *self = reinterpret_cast<test_rc_mlx5_bf_copy*>(
                arg);
        const uint8_t *payload;
        uint64_t hdr;
        size_t i;

        if (length < sizeof(hdr)) {
            ++self->m_rx_errors;
            return UCS_OK;
        }

        memcpy(&hdr, data, sizeof(hdr));
        payload = reinterpret_cast<const uint8_t*>(data) + sizeof(hdr);

        for (i = 0; i < (length - sizeof(hdr)); ++i) {
            if (payload[i] != (uint8_t)(hdr + i)) {
                ++self->m_rx_errors;
                break;
            }
        }

        ++self->m_rx_count;
        return UCS_OK;
    }

    volatile unsigned m_rx_count;
    volatile unsigned m_rx_errors;
};

UCS_TEST_SKIP_COND_P(test_rc_mlx5_bf_copy, generic,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT),
                     "RC_MLX5_MMIO_MODE=bf_post",
                     "RC_MLX5_BF_COPY_MODE=generic",
                     "RC_FC_ENABLE?=n")
{
    test_bf_copy();
}

_UCT_INSTANTIATE_TEST_CASE(test_rc_mlx5_bf_copy, rc_mlx5)

#if UCT_IB_MLX5_HAVE_ST64B
class test_rc_mlx5_bf_copy_st64b : public test_rc_mlx5_bf_copy {
public:
    virtual void init()
    {
        if (!ucs_cpu_has_flag(UCS_CPU_FLAG_LS64)) {
            UCS_TEST_SKIP_R("CPU does not report LS64 support");
        }

        test_rc_mlx5_bf_copy::init();
    }
};

UCS_TEST_SKIP_COND_P(test_rc_mlx5_bf_copy_st64b, st64b,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT),
                     "RC_MLX5_MMIO_MODE=bf_post",
                     "RC_MLX5_BF_COPY_MODE=st64b",
                     "RC_FC_ENABLE?=n")
{
    test_bf_copy();
}

_UCT_INSTANTIATE_TEST_CASE(test_rc_mlx5_bf_copy_st64b, rc_mlx5)
#endif

#endif


/* Force rc_verbs to create QPs without an SRQ. */
class test_rc_no_srq : public test_rc {
protected:
    static const int NUM_EPS = 2;
    static const uint8_t RECOVERY_AM_ID = 1;

    virtual void init() {
        if (uct_config_modify(m_iface_config, "RC_VERBS_SRQ_ENABLE", "n") !=
            UCS_OK) {
            UCS_TEST_ABORT("Error: cannot disable SRQ");
        }

        test_rc::init();

        /* Fail instead of silently exercising the SRQ path. */
        if (verbs_iface(m_e1)->srq != NULL) {
            UCS_TEST_ABORT("SRQ is not disabled as requested");
        }
    }

    /* Use two QPs to exercise receive posting across multiple endpoints. */
    virtual void connect() {
        for (int i = 0; i < NUM_EPS; i++) {
            m_e1->connect(i, *m_e2, i);
            m_e2->connect(i, *m_e1, i);
        }

        uct_iface_set_am_handler(m_e1->iface(), 0, am_dummy_handler, NULL, 0);
        uct_iface_set_am_handler(m_e2->iface(), 0, am_dummy_handler, NULL, 0);
    }

    uct_rc_verbs_iface_t *verbs_iface(entity *e) {
        return ucs_derived_of(rc_iface(e), uct_rc_verbs_iface_t);
    }

    uint16_t rx_max_wr(entity *e) {
        return verbs_iface(e)->config.rx_max_wr;
    }

    uint16_t rx_available(entity *e, int ep_idx) {
        return ucs_derived_of(rc_ep(e, ep_idx),
                              uct_rc_verbs_ep_t)->rx_available;
    }

    void check_rx_config(entity *e, unsigned expected_batch) {
        unsigned batch   = rc_iface(e)->super.config.rx_max_batch;
        unsigned max_wr  = rx_max_wr(e);
        unsigned prepost = ucs_min(2 * expected_batch, max_wr);

        EXPECT_TRUE(rc_iface(e)->config.fc_enabled);
        EXPECT_GT(batch, 0u);
        EXPECT_EQ(expected_batch, batch);
        for (int ep_idx = 0; ep_idx < NUM_EPS; ep_idx++) {
            EXPECT_EQ(rx_max_wr(e) - prepost, rx_available(e, ep_idx));
        }

        EXPECT_GT(rc_iface(e)->config.fc_wnd_size, 0);
        EXPECT_LE(rc_iface(e)->config.fc_wnd_size +
                  rc_iface(e)->config.fc_soft_thresh - 1,
                  max_wr - batch + 1);
    }

    void check_rx_prepost_grows(unsigned expected_batch) {
        unsigned am_count  = 0;
        unsigned max_wr    = rx_max_wr(m_e2);
        unsigned available = max_wr - ucs_min(2 * expected_batch, max_wr);

        ASSERT_EQ(expected_batch, rc_iface(m_e2)->super.config.rx_max_batch);
        ASSERT_EQ(available, rx_available(m_e2, 0));
        ASSERT_EQ(available, rx_available(m_e2, 1));

        uct_iface_set_am_handler(m_e2->iface(), RECOVERY_AM_ID,
                                 am_count_handler, &am_count, 0);
        ucs::handle<entity*> count_handler(m_e2, reset_am_count_handler);
        for (unsigned i = 0; i < expected_batch; i++) {
            ASSERT_UCS_OK(send_am_message(m_e1, RECOVERY_AM_ID, 0));
            wait_for_value(&am_count, i + 1, true);
            ASSERT_EQ(i + 1, am_count);
            EXPECT_EQ((available + i + 1) % expected_batch,
                      rx_available(m_e2, 0));
        }

        EXPECT_EQ(available, rx_available(m_e2, 1));
        flush();
    }

    int max_qp_wr() {
        return IBV_DEV_ATTR(&ucs_derived_of(m_e1->md(), uct_ib_md_t)->dev,
                            max_qp_wr);
    }

    ucs_status_t open_iface(uct_iface_h *iface_p) {
        return uct_iface_open(m_e1->md(), m_e1->worker(),
                              &m_e1->iface_params(), m_iface_config, iface_p);
    }

    /* Open an interface with the given count of receive WRs per QP, to check
     * if the interface accepts it. */
    ucs_status_t try_rx_max_wr(const char *wr_count) {
        uct_iface_h iface;
        ucs_status_t status;

        ASSERT_UCS_OK(uct_config_modify(m_iface_config, "RC_VERBS_RX_MAX_WR",
                                        wr_count));
        status = open_iface(&iface);
        if (status == UCS_OK) {
            uct_iface_close(iface);
        }

        return status;
    }

    static ucs_status_t am_keep_desc(void *arg, void *data, size_t length,
                                     unsigned flags)
    {
        std::vector<void*> *descs = (std::vector<void*>*)arg;

        if (!(flags & UCT_CB_PARAM_FLAG_DESC)) {
            return UCS_OK;
        }

        descs->push_back(data);
        return UCS_INPROGRESS;
    }

    static ucs_status_t am_count_handler(void *arg, void *data, size_t length,
                                         unsigned flags)
    {
        ++(*(unsigned*)arg);
        return UCS_OK;
    }

    static void reset_am_count_handler(entity *e) {
        uct_iface_set_am_handler(e->iface(), RECOVERY_AM_ID, am_dummy_handler,
                                 NULL, 0);
    }

    /* Send one active message, waiting while the endpoint has no resources
     * for it. */
    void send_am_message_wait(entity *e, int ep_idx, uint8_t am_id = 0) {
        ucs_status_t status = UCS_ERR_NO_RESOURCE;

        wait_for_cond([&]() {
            status = send_am_message(e, am_id, ep_idx);
            return status != UCS_ERR_NO_RESOURCE;
        }, [this]() { progress(); }, 10.0);

        ASSERT_UCS_OK(status);
    }

    static ucs_log_func_rc_t
    no_rx_bufs_log_handler(const char *file, unsigned line,
                           const char *function, ucs_log_level_t level,
                           const ucs_log_component_config_t *comp_conf,
                           const char *message, va_list ap)
    {
        /* These tests intentionally exhaust the receive buffer pool and may
         * attempt to create a QP while no receive descriptor is available. */
        if (((level == UCS_LOG_LEVEL_WARN) &&
             !strcmp(function, UCS_PP_QUOTE(uct_iface_mpool_empty_warn))) ||
            ((level == UCS_LOG_LEVEL_ERROR) &&
             !strcmp(function,
                     UCS_PP_QUOTE(uct_rc_verbs_ep_prepost_recvs)))) {
            UCS_TEST_MESSAGE << file << ":" << line << ": "
                             << format_message(message, ap);
            return UCS_LOG_FUNC_RC_STOP;
        }

        return UCS_LOG_FUNC_RC_CONTINUE;
    }

    /* Whether some QP waits for receive buffers to post its receive WRs */
    bool rx_post_recv_pending(entity *e) {
        return verbs_iface(e)->rx_repost_needed;
    }

    bool rx_post_recv_waits(entity *e, int ep_idx) {
        return rx_available(e, ep_idx) == rx_max_wr(e);
    }

    /* Hold received descriptors until a QP runs out of receive WRs and
     * requests a retry from progress. */
    void exhaust_rx_bufs(std::vector<void*> &descs, int num_eps = NUM_EPS) {
        size_t expected = descs.size();

        uct_iface_set_am_handler(m_e2->iface(), 0, am_keep_desc, &descs, 0);

        wait_for_cond([this]() { return rx_post_recv_pending(m_e2); }, [&]() {
            ucs_status_t status;

            for (int ep_idx = 0; ep_idx < num_eps; ep_idx++) {
                if (rx_post_recv_waits(m_e2, ep_idx)) {
                    continue;
                }

                status = send_am_message(m_e1, 0, ep_idx);
                if (status == UCS_OK) {
                    expected++;
                    /* Do not send past the last hardware WR while its CQE
                     * still awaits receive-slot accounting. */
                    wait_for_cond([&]() { return descs.size() == expected; },
                                  [this]() { progress(); }, 5.0);
                    if (descs.size() != expected) {
                        UCS_TEST_ABORT("preparation receive did not complete");
                    }
                } else if (status != UCS_ERR_NO_RESOURCE) {
                    UCS_TEST_ABORT("failed to send: " <<
                                   ucs_status_string(status));
                }

                if (rx_post_recv_pending(m_e2)) {
                    break;
                }
            }

            progress();
        }, 10.0);

        if (!rx_post_recv_pending(m_e2)) {
            UCS_TEST_ABORT("receive posting did not request a retry after the "
                           "receive buffer pool was exhausted");
        }

        /* Observe every preparation message before replacing its handler. */
        wait_for_cond([&]() { return descs.size() == expected; },
                      [this]() { progress(); }, 5.0);
        ASSERT_EQ(expected, descs.size());
        flush(ucs::get_deadline(5.0));
    }

    /* Return receive descriptors to the pool, so that progress can post
     * receives again. */
    void release_rx_bufs(std::vector<void*> &descs, size_t first, size_t last) {
        uct_iface_set_am_handler(m_e2->iface(), 0, am_dummy_handler, NULL, 0);

        for (size_t i = first; i < last; i++) {
            uct_iface_release_desc(descs[i]);
        }
    }

    /* Index of the endpoint which gets receive buffers first once they are
     * returned. */
    int first_waiting_ep_index() {
        uct_rc_ep_t *ep;

        ucs_list_for_each(ep, &rc_iface(m_e2)->ep_list, list) {
            for (int ep_idx = 0; ep_idx < NUM_EPS; ep_idx++) {
                if ((m_e2->ep(ep_idx) != NULL) &&
                    (rc_ep(m_e2, ep_idx) == ep) &&
                    rx_post_recv_waits(m_e2, ep_idx)) {
                    return ep_idx;
                }
            }
        }

        UCS_TEST_ABORT("no waiting endpoint found");
    }

    /* Drain every QP while holding descriptors, so recovery cannot depend on
     * an unpolled preparation completion or a receive WR still on the QP. */
    void exhaust_empty_rx_qps(std::vector<void*> &descs,
                              uint16_t *prev_available) {
        exhaust_rx_bufs(descs);

        for (int ep_idx = 0; ep_idx < NUM_EPS; ep_idx++) {
            wait_for_cond([&]() {
                return rx_post_recv_waits(m_e2, ep_idx);
            }, [&]() {
                size_t expected = descs.size() + 1;

                send_am_message_wait(m_e1, ep_idx);
                wait_for_cond([&]() { return descs.size() == expected; },
                              [this]() { progress(); }, 5.0);
                if (descs.size() != expected) {
                    UCS_TEST_ABORT("preparation receive did not complete");
                }
            }, 5.0);

            if (rx_available(m_e2, ep_idx) != rx_max_wr(m_e2)) {
                UCS_TEST_ABORT("receive queue did not become empty");
            }

            prev_available[ep_idx] = rx_available(m_e2, ep_idx);
        }

        flush(ucs::get_deadline(5.0));
        if (!rx_post_recv_pending(m_e2)) {
            UCS_TEST_ABORT("empty receive queues did not request a retry");
        }
    }

    bool qp_gc_list_empty() {
        return ucs_list_is_empty(&rc_iface(m_e1)->qp_gc_list) &&
               ucs_list_is_empty(&rc_iface(m_e2)->qp_gc_list);
    }

    /* Poll flush completions for QPs pending destruction. Use a short timeout
     * so a broken drain fails before the test watchdog expires. */
    void wait_qp_gc_list_empty() {
        wait_for_cond([this]() { return qp_gc_list_empty(); },
                      [this]() { progress(); }, 5.0);
        EXPECT_TRUE(qp_gc_list_empty());
    }

    /* Verify that receive posting skips an endpoint which is marked as being
     * removed: flow control requests are ignored for it, so it must not
     * receive any more. Check one of the marks used for that. */
    void expect_no_repost_on_marked_ep(uint8_t ep_mark) {
        scoped_log_handler slh(no_rx_bufs_log_handler);
        unsigned batch = verbs_iface(m_e2)->super.super.config.rx_max_batch;
        std::vector<void*> descs;
        uint16_t prev_available[NUM_EPS];

        exhaust_empty_rx_qps(descs, prev_available);
        rc_ep(m_e2, 0)->flags |= ep_mark;
        release_rx_bufs(descs, 0, descs.size());
        progress_loop();

        EXPECT_EQ(prev_available[0], rx_available(m_e2, 0));
        EXPECT_EQ(prev_available[1] - batch, rx_available(m_e2, 1));
        EXPECT_FALSE(rx_post_recv_pending(m_e2));
        rc_ep(m_e2, 0)->flags &= ~ep_mark;

        /* The other QP was refilled by progress, so its next completion can
         * exercise the guard without directly posting receive WRs. */
        prev_available[1] = rx_available(m_e2, 1);
        ASSERT_LT(prev_available[1], rx_max_wr(m_e2));
        ASSERT_UCS_OK(send_am_message(m_e1, 0, 1));
        rc_ep(m_e2, 1)->flags |= ep_mark;
        progress_loop();
        EXPECT_EQ(prev_available[1] + 1, rx_available(m_e2, 1));

        /* A marked endpoint ignores flow control requests and must not have
         * anything scheduled on it later, so do not leave it in this state. */
        rc_ep(m_e2, 1)->flags &= ~ep_mark;
    }
};

UCS_TEST_P(test_rc_no_srq, last_wqe_after_rx_drain)
{
    uct_rc_verbs_iface_t *iface = verbs_iface(m_e1);
    unsigned quota              = iface->rx_cq_available;
    uct_rc_verbs_iface_qp_cleanup_ctx_t *cleanup_ctx;

    m_e1->destroy_ep(0);
    ASSERT_EQ(1ul, ucs_list_length(&iface->super.qp_gc_list));
    cleanup_ctx = ucs_list_head(&iface->super.qp_gc_list,
                                uct_rc_verbs_iface_qp_cleanup_ctx_t,
                                super.list);
    ASSERT_GT(cleanup_ctx->rx_remaining, 0u);

    /* Progress only the iface to verify that draining schedules cleanup. */
    wait_for_cond([&]() {
        return ucs_list_is_empty(&iface->super.qp_gc_list) ||
               (cleanup_ctx->rx_remaining == 0);
    }, [this]() { uct_iface_progress(m_e1->iface()); }, 5.0);

    ASSERT_FALSE(ucs_list_is_empty(&iface->super.qp_gc_list));
    EXPECT_EQ(0u, cleanup_ctx->rx_remaining);
    EXPECT_NE(UCS_CALLBACKQ_ID_NULL, cleanup_ctx->super.super.cb_id);
    EXPECT_EQ(quota, iface->rx_cq_available);

    wait_qp_gc_list_empty();
    EXPECT_EQ(quota + rx_max_wr(m_e1), iface->rx_cq_available);
}

UCS_TEST_SKIP_COND_P(test_rc_no_srq, last_wqe_already_drained,
                     !check_caps(UCT_IFACE_FLAG_AM_BCOPY))
{
    scoped_log_handler slh(hide_warns_logger);
    uct_rc_verbs_iface_t *iface = verbs_iface(m_e1);
    unsigned quota              = iface->rx_cq_available;
    uct_rc_verbs_iface_qp_cleanup_ctx_t *cleanup_ctx;

    send_am_messages(m_e1, 8, UCS_OK);
    ASSERT_UCS_OK_OR_INPROGRESS(
            uct_ep_flush(m_e1->ep(0), UCT_FLUSH_FLAG_CANCEL, NULL));
    ASSERT_TRUE(rc_ep(m_e1)->flags & UCT_RC_EP_FLAG_FLUSH_CANCEL);

    wait_for_cond([this]() {
        return rx_available(m_e1, 0) == rx_max_wr(m_e1);
    }, [this]() { uct_iface_progress(m_e1->iface()); }, 5.0);
    ASSERT_EQ(rx_max_wr(m_e1), rx_available(m_e1, 0));

    /* No receive WR remains, so no later RX CQE can trigger cleanup. */
    m_e1->destroy_ep(0);
    ASSERT_EQ(1ul, ucs_list_length(&iface->super.qp_gc_list));
    cleanup_ctx = ucs_list_head(&iface->super.qp_gc_list,
                                uct_rc_verbs_iface_qp_cleanup_ctx_t,
                                super.list);
    EXPECT_EQ(0u, cleanup_ctx->rx_remaining);
    EXPECT_NE(UCS_CALLBACKQ_ID_NULL, cleanup_ctx->super.super.cb_id);

    wait_qp_gc_list_empty();
    EXPECT_EQ(quota + rx_max_wr(m_e1), iface->rx_cq_available);
}

UCS_TEST_SKIP_COND_P(test_rc_no_srq, last_wqe_from_am_callback,
                     !check_caps(UCT_IFACE_FLAG_AM_BCOPY),
                     "RC_VERBS_RX_MAX_WR=2", "IB_RX_MAX_BATCH=1",
                     "RC_FC_ENABLE=n")
{
    uct_rc_verbs_iface_t *iface = verbs_iface(m_e2);
    int quota                   = iface->rx_cq_available;
    struct destroy_ctx {
        entity *receiver;
        uct_rc_verbs_iface_qp_cleanup_ctx_t *cleanup_ctx;
        unsigned rx_remaining;
    } ctx = {m_e2, NULL, 0};

    ASSERT_EQ(2u, iface->config.rx_max_wr);
    ASSERT_EQ(0, rx_available(m_e2, 0));
    ASSERT_TRUE(ucs_list_is_empty(&iface->super.qp_gc_list));

    uct_iface_set_am_handler(m_e2->iface(), RECOVERY_AM_ID,
            [](void *arg, void *data, size_t length, unsigned flags) {
                destroy_ctx *ctx = static_cast<destroy_ctx*>(arg);
                uct_rc_verbs_iface_t *iface = ucs_derived_of(
                        ctx->receiver->iface(), uct_rc_verbs_iface_t);

                ctx->receiver->destroy_ep(0);
                ctx->cleanup_ctx = ucs_list_head(&iface->super.qp_gc_list,
                        uct_rc_verbs_iface_qp_cleanup_ctx_t, super.list);
                ctx->rx_remaining = ctx->cleanup_ctx->rx_remaining;
                return UCS_OK;
            }, &ctx, 0);
    ucs::handle<entity*> handler(m_e2, reset_am_count_handler);

    ASSERT_UCS_OK(send_am_message(m_e1, RECOVERY_AM_ID, 0));
    /* Progress only the iface, leaving the cleanup callback pending. */
    wait_for_cond([&]() { return ctx.cleanup_ctx != NULL; },
                  [this]() { uct_iface_progress(m_e2->iface()); }, 5.0);
    ASSERT_TRUE(ctx.cleanup_ctx != NULL);
    EXPECT_EQ(2u, ctx.rx_remaining);
    EXPECT_LT(ctx.cleanup_ctx->rx_remaining, ctx.rx_remaining);

    wait_for_cond([&]() { return ctx.cleanup_ctx->rx_remaining == 0; },
                  [this]() { uct_iface_progress(m_e2->iface()); }, 5.0);
    ASSERT_EQ(0u, ctx.cleanup_ctx->rx_remaining);
    EXPECT_NE(UCS_CALLBACKQ_ID_NULL, ctx.cleanup_ctx->super.super.cb_id);
    EXPECT_EQ(quota, iface->rx_cq_available);

    wait_qp_gc_list_empty();
    EXPECT_EQ(quota + 2, iface->rx_cq_available);
}

/* Limit the refill batch to a quarter of the per-QP queue and reserve
 * receive WRs for messages sent before a flow control grant. */
UCS_TEST_P(test_rc_no_srq, rx_config, "IB_RX_MAX_BATCH=16",
           "RC_VERBS_RX_MAX_WR=32", "RC_FC_ENABLE=y")
{
    check_rx_config(m_e1, 8);
    check_rx_config(m_e2, 8);
}

UCS_TEST_P(test_rc_no_srq, rx_batch_limits,
           "RC_VERBS_RX_MAX_WR=128", "RC_FC_ENABLE=y")
{
    const struct {
        const char *max_batch;
        const char *queue_len;
        unsigned expected_batch;
    } configs[] = {{"0", NULL, 1}, {"16", "1", 16}, {"16", "32", 16}};

    for (const auto &config : configs) {
        SCOPED_TRACE(::testing::Message() << "RX_MAX_BATCH=" << config.max_batch
                     << " RX_QUEUE_LEN=" <<
                     ((config.queue_len == NULL) ? "unchanged" :
                                                   config.queue_len));
        ASSERT_UCS_OK(uct_config_modify(m_iface_config, "IB_RX_MAX_BATCH",
                                        config.max_batch));
        if (config.queue_len != NULL) {
            ASSERT_UCS_OK(uct_config_modify(m_iface_config, "IB_RX_QUEUE_LEN",
                                            config.queue_len));
        }

        entity *e = create_entity(0);
        m_entities.push_back(e);
        for (int ep_idx = 0; ep_idx < NUM_EPS; ep_idx++) {
            e->create_ep(ep_idx);
            ASSERT_TRUE(e->ep(ep_idx) != NULL);
        }

        check_rx_config(e, config.expected_batch);
        e->destroy_eps();
        m_entities.remove(e);
    }
}

UCS_TEST_P(test_rc_no_srq, fc_window,
           "IB_RX_MAX_BATCH=16", "RC_VERBS_RX_MAX_WR=128",
           "RC_FC_ENABLE=y", "RC_FC_WND_SIZE=512",
           "RC_FC_SOFT_THRESH=0.5", "RC_FC_HARD_THRESH=0.25")
{
    const struct {
        const char *max_wr;
        const char *soft_thresh;
        unsigned expected_window;
    } configs[] = {{"128", "0.5", 75}, {"128", "0.75", 64},
                   {"48", "0.5", 24}, {"48", "0.75", 21},
                   {"1", "0.5", 1}};

    for (const auto &config : configs) {
        SCOPED_TRACE(::testing::Message() << "RX_MAX_WR=" << config.max_wr
                     << " FC_SOFT_THRESH=" << config.soft_thresh);
        ASSERT_UCS_OK(uct_config_modify(m_iface_config, "RC_VERBS_RX_MAX_WR",
                                        config.max_wr));
        ASSERT_UCS_OK(uct_config_modify(m_iface_config, "RC_FC_SOFT_THRESH",
                                        config.soft_thresh));

        uct_iface_h iface   = NULL;
        ucs_status_t status = open_iface(&iface);
        ASSERT_UCS_OK(status);
        EXPECT_EQ(config.expected_window,
                  ucs_derived_of(iface, uct_rc_verbs_iface_t)->
                          super.config.fc_wnd_size);
        uct_iface_close(iface);
    }
}

UCS_TEST_P(test_rc_no_srq, fc_soft_thresh_invalid,
           "RC_FC_ENABLE=y", "RC_FC_SOFT_THRESH=0.5",
           "RC_FC_HARD_THRESH=0.25")
{
    scoped_log_handler slh(wrap_errors_logger);

    for (const char *value : {"-1", "0", "0.25", "1", "inf"}) {
        SCOPED_TRACE(::testing::Message() << "FC_SOFT_THRESH=" << value);
        ASSERT_UCS_OK(uct_config_modify(m_iface_config, "RC_FC_SOFT_THRESH",
                                        value));

        uct_iface_h iface   = NULL;
        ucs_status_t status = open_iface(&iface);
        if (status == UCS_OK) {
            uct_iface_close(iface);
        }

        EXPECT_EQ(UCS_ERR_INVALID_PARAM, status);
    }
}

UCS_TEST_SKIP_COND_P(test_rc_no_srq, rx_prepost_grows,
                     !check_caps(UCT_IFACE_FLAG_AM_BCOPY),
                     "IB_RX_MAX_BATCH=16", "RC_VERBS_RX_MAX_WR=128",
                     "IB_RX_MAX_BUFS=-1", "RC_FC_ENABLE=n")
{
    check_rx_prepost_grows(16);
}

UCS_TEST_SKIP_COND_P(test_rc_no_srq, rx_prepost_grows_batch_one,
                     !check_caps(UCT_IFACE_FLAG_AM_BCOPY),
                     "IB_RX_MAX_BATCH=1", "RC_VERBS_RX_MAX_WR=128",
                     "IB_RX_MAX_BUFS=-1", "RC_FC_ENABLE=n")
{
    check_rx_prepost_grows(1);
}

/* Report a real receive completion as failed, to exercise the error path of a
 * QP which has its own receive queue: the completion carries a valid QP
 * number, which the accounting of such a QP looks up. */
static struct {
    struct ibv_cq *cq;
    int           (*poll_cq)(struct ibv_cq*, int, struct ibv_wc*);
    void          *desc;
    uint32_t      qp_num;
    int           reported;
} flushed_rx;

static int flushed_rx_poll_cq(struct ibv_cq *cq, int num_entries,
                              struct ibv_wc *wc)
{
    int count = flushed_rx.poll_cq(cq, num_entries, wc);

    if ((cq == flushed_rx.cq) && (count > 0) && !flushed_rx.reported &&
        (wc[0].status == IBV_WC_SUCCESS)) {
        flushed_rx.desc     = (void*)(uintptr_t)wc[0].wr_id;
        flushed_rx.qp_num   = wc[0].qp_num;
        flushed_rx.reported = 1;
        wc[0].status        = IBV_WC_WR_FLUSH_ERR;
    }

    return count;
}

/* A flushed receive WR delivers no active message, so its descriptor must be
 * released and its slot must not be posted again. The repost batch is one, so
 * that reposting the slot would be visible. */
UCS_TEST_SKIP_COND_P(test_rc_no_srq, failed_rx_release_desc,
                     !check_caps(UCT_IFACE_FLAG_AM_BCOPY),
                     "IB_RX_MAX_BATCH=1")
{
    uct_rc_iface_t *rc      = rc_iface(m_e2);
    uint16_t prev_available = rx_available(m_e2, 0);

    ASSERT_EQ(1u, rc->super.config.rx_max_batch);
    ASSERT_EQ(rx_max_wr(m_e2) - ucs_min(2u, rx_max_wr(m_e2)), prev_available);

    flushed_rx.cq       = rc->super.cq[UCT_IB_DIR_RX];
    flushed_rx.poll_cq  = flushed_rx.cq->context->ops.poll_cq;
    flushed_rx.desc     = NULL;
    flushed_rx.reported = 0;

    ucs::mock mock;
    mock.setup(&flushed_rx.cq->context->ops.poll_cq, flushed_rx_poll_cq);

    send_am_messages(m_e1, 1, UCS_OK, 0, 0);
    wait_for_value(&flushed_rx.reported, 1, true);
    ASSERT_TRUE(flushed_rx.reported);

    /* The completion of this test is reported for the first QP only. */
    ASSERT_EQ(ucs_derived_of(rc_ep(m_e2, 0), uct_rc_verbs_ep_t)->qp->qp_num,
              flushed_rx.qp_num);

    EXPECT_TRUE(is_desc_in_pool(&rc->rx.mp, flushed_rx.desc))
            << "receive descriptor leaked";
    EXPECT_EQ(prev_available + 1, rx_available(m_e2, 0));
}

/* Two 384-entry receive queues can hold 768 descriptors. Limit the pool to
 * 1024 descriptors, so holding received descriptors eventually exhausts it
 * and prevents receive reposting from the completion path. */
#define UCT_TEST_NO_RX_BUFS_CONFIG \
    "IB_RX_MAX_BUFS~=1024", "RC_VERBS_RX_MAX_WR~=384"

/* Verify that progress retries receive posting after the shared receive buffer
 * pool is exhausted and descriptors are returned. */
UCS_TEST_SKIP_COND_P(test_rc_no_srq, no_rx_bufs,
                     (RUNNING_ON_VALGRIND ||
                      !check_caps(UCT_IFACE_FLAG_AM_BCOPY)),
                     UCT_TEST_NO_RX_BUFS_CONFIG)
{
    scoped_log_handler slh(no_rx_bufs_log_handler);
    unsigned am_count   = 0;
    std::vector<void*> descs;
    unsigned prev_total = 0;
    unsigned total      = 0;
    int ep_idx;

    exhaust_rx_bufs(descs);

    for (ep_idx = 0; ep_idx < NUM_EPS; ep_idx++) {
        prev_total += rx_available(m_e2, ep_idx);
    }

    /* Returning the descriptors must allow progress to repost receives. */
    release_rx_bufs(descs, 0, descs.size());

    wait_for_cond([this]() { return !rx_post_recv_pending(m_e2); },
                  [this]() { progress(); }, 5.0);
    EXPECT_FALSE(rx_post_recv_pending(m_e2));

    /* Verify that the waiting QPs reduced the total number of free receive WR
     * slots. */
    for (ep_idx = 0; ep_idx < NUM_EPS; ep_idx++) {
        total += rx_available(m_e2, ep_idx);
    }

    EXPECT_LT(total, prev_total);

    /* Count only recovery messages, not delayed preparation messages. */
    uct_iface_set_am_handler(m_e2->iface(), RECOVERY_AM_ID,
                             am_count_handler, &am_count, 0);
    ucs::handle<entity*> count_handler(m_e2, reset_am_count_handler);
    send_am_message_wait(m_e1, 0, RECOVERY_AM_ID);
    wait_for_value(&am_count, 1u, true);
    EXPECT_EQ(1u, am_count);
    flush(ucs::get_deadline(5.0));
}

/* Verify that the QP which the shared receive buffer pool left short gets the
 * next batch of receive WRs, before a QP which already got one. */
UCS_TEST_SKIP_COND_P(test_rc_no_srq, no_rx_bufs_waiting_order,
                     (RUNNING_ON_VALGRIND ||
                      !check_caps(UCT_IFACE_FLAG_AM_BCOPY)),
                     UCT_TEST_NO_RX_BUFS_CONFIG)
{
    scoped_log_handler slh(no_rx_bufs_log_handler);
    unsigned batch    = verbs_iface(m_e2)->super.super.config.rx_max_batch;
    unsigned am_count = 0;
    std::vector<void*> descs;
    uint16_t prev_available[NUM_EPS];
    int short_ep, first_ep;

    exhaust_empty_rx_qps(descs, prev_available);
    ASSERT_GT(batch, 1u);
    ASSERT_GE(descs.size(), batch + 1);
    first_ep = first_waiting_ep_index();

    /* A single WR is enough to resume completion-driven reposting. */
    release_rx_bufs(descs, 0, 1);
    progress_loop();
    EXPECT_EQ(prev_available[first_ep] - 1, rx_available(m_e2, first_ep));
    EXPECT_FALSE(rx_post_recv_waits(m_e2, first_ep));
    EXPECT_TRUE(rx_post_recv_pending(m_e2));

    short_ep = first_waiting_ep_index();
    EXPECT_NE(first_ep, short_ep);
    EXPECT_EQ(prev_available[short_ep], rx_available(m_e2, short_ep));
    progress_loop();
    EXPECT_TRUE(rx_post_recv_pending(m_e2));
    EXPECT_EQ(prev_available[short_ep], rx_available(m_e2, short_ep));

    /* The next batch reaches the empty QP, not the partially filled one. */
    release_rx_bufs(descs, 1, batch + 1);
    progress_loop();
    EXPECT_EQ(prev_available[first_ep] - 1, rx_available(m_e2, first_ep));
    EXPECT_EQ(prev_available[short_ep] - batch, rx_available(m_e2, short_ep));
    EXPECT_FALSE(rx_post_recv_pending(m_e2));
    release_rx_bufs(descs, batch + 1, descs.size());

    /* Consuming the single posted WR must trigger completion-driven refill. */
    uct_iface_set_am_handler(m_e2->iface(), RECOVERY_AM_ID,
                             am_count_handler, &am_count, 0);
    ucs::handle<entity*> count_handler(m_e2, reset_am_count_handler);
    send_am_message_wait(m_e1, first_ep, RECOVERY_AM_ID);
    wait_for_value(&am_count, 1u, true);
    EXPECT_EQ(rx_max_wr(m_e2) % batch, rx_available(m_e2, first_ep));
    flush(ucs::get_deadline(5.0));
}

/* Verify that destroying an empty QP at the retry position leaves the other
 * QP reachable by the next scan. */
UCS_TEST_SKIP_COND_P(test_rc_no_srq, no_rx_bufs_waiting_ep_destroy,
                     (RUNNING_ON_VALGRIND ||
                      !check_caps(UCT_IFACE_FLAG_AM_BCOPY)),
                     UCT_TEST_NO_RX_BUFS_CONFIG)
{
    scoped_log_handler slh(no_rx_bufs_log_handler);
    unsigned batch = verbs_iface(m_e2)->super.super.config.rx_max_batch;
    std::vector<void*> descs;
    uint16_t prev_available[NUM_EPS];
    int first_ep, other_ep;

    exhaust_empty_rx_qps(descs, prev_available);
    first_ep = first_waiting_ep_index();
    other_ep = (first_ep == 0) ? 1 : 0;

    m_e2->destroy_ep(first_ep);
    EXPECT_EQ(other_ep, first_waiting_ep_index());

    /* The remaining QP must still get receive WRs posted. */
    release_rx_bufs(descs, 0, descs.size());
    progress_loop();
    EXPECT_EQ(prev_available[other_ep] - batch,
              rx_available(m_e2, other_ep));
    EXPECT_FALSE(rx_post_recv_pending(m_e2));

    wait_qp_gc_list_empty();
}

/* Verify that destroying all empty QPs clears a stale interface retry flag. */
UCS_TEST_SKIP_COND_P(test_rc_no_srq, no_rx_bufs_waiting_all_eps_destroy,
                     (RUNNING_ON_VALGRIND ||
                      !check_caps(UCT_IFACE_FLAG_AM_BCOPY)),
                     UCT_TEST_NO_RX_BUFS_CONFIG)
{
    scoped_log_handler slh(no_rx_bufs_log_handler);
    std::vector<void*> descs;
    uint16_t prev_available[NUM_EPS];

    exhaust_empty_rx_qps(descs, prev_available);
    m_e2->destroy_eps();
    EXPECT_TRUE(ucs_list_is_empty(&rc_iface(m_e2)->ep_list));
    EXPECT_TRUE(rx_post_recv_pending(m_e2));
    uct_iface_progress(m_e2->iface());
    EXPECT_FALSE(rx_post_recv_pending(m_e2));
    release_rx_bufs(descs, 0, descs.size());
    wait_qp_gc_list_empty();
}

/* Verify that receive posting recovers on every QP when many QPs share an
 * exhausted receive buffer pool. 16 receive queues of 32 WRs can hold 512
 * descriptors, so a pool of 576 leaves little room for reposting. */
UCS_TEST_SKIP_COND_P(test_rc_no_srq, no_rx_bufs_many_eps,
                     (RUNNING_ON_VALGRIND ||
                      !check_caps(UCT_IFACE_FLAG_AM_BCOPY)),
                     "IB_RX_MAX_BUFS~=576", "RC_VERBS_RX_MAX_WR~=32")
{
    const int many_eps = 16;
    scoped_log_handler slh(no_rx_bufs_log_handler);
    unsigned am_count   = 0;
    std::vector<void*> descs;
    int ep_idx;

    for (ep_idx = NUM_EPS; ep_idx < many_eps; ep_idx++) {
        m_e1->connect(ep_idx, *m_e2, ep_idx);
        m_e2->connect(ep_idx, *m_e1, ep_idx);
    }

    exhaust_rx_bufs(descs, many_eps);
    release_rx_bufs(descs, 0, descs.size());

    /* Every QP delivers one recovery AM with a separate ID from preparation. */
    uct_iface_set_am_handler(m_e2->iface(), RECOVERY_AM_ID,
                             am_count_handler, &am_count, 0);
    ucs::handle<entity*> count_handler(m_e2, reset_am_count_handler);
    for (ep_idx = 0; ep_idx < many_eps; ep_idx++) {
        send_am_message_wait(m_e1, ep_idx, RECOVERY_AM_ID);
    }

    wait_for_value(&am_count, (unsigned)many_eps, true);
    EXPECT_EQ((unsigned)many_eps, am_count);
    flush(ucs::get_deadline(5.0));
}

/* Verify that fallback receive posting skips an endpoint marked for flush
 * cancellation after the receive buffer pool is exhausted. */
UCS_TEST_SKIP_COND_P(test_rc_no_srq, no_rx_bufs_flush_cancel_ep,
                     (RUNNING_ON_VALGRIND ||
                      !check_caps(UCT_IFACE_FLAG_AM_BCOPY)),
                     UCT_TEST_NO_RX_BUFS_CONFIG)
{
    expect_no_repost_on_marked_ep(UCT_RC_EP_FLAG_FLUSH_CANCEL);
}

/* Verify that fallback receive posting skips an endpoint which the error
 * handler marked, as its QP is in the error state then. */
UCS_TEST_SKIP_COND_P(test_rc_no_srq, no_rx_bufs_failed_ep,
                     (RUNNING_ON_VALGRIND ||
                      !check_caps(UCT_IFACE_FLAG_AM_BCOPY)),
                     UCT_TEST_NO_RX_BUFS_CONFIG)
{
    expect_no_repost_on_marked_ep(UCT_RC_EP_FLAG_ERR_HANDLER_INVOKED);
}

/* Verify that endpoint creation fails when no receive WR can be posted, but
 * succeeds when the pool can supply only part of RC_VERBS_RX_MAX_WR. */
UCS_TEST_SKIP_COND_P(test_rc_no_srq, no_rx_bufs_ep_create,
                     (RUNNING_ON_VALGRIND ||
                      !check_caps(UCT_IFACE_FLAG_AM_BCOPY)),
                     UCT_TEST_NO_RX_BUFS_CONFIG)
{
    const unsigned num_spare = 4;
    scoped_log_handler slh(no_rx_bufs_log_handler);
    std::vector<void*> descs;
    ucs::handle<uct_ep_h> ep;
    uct_ep_params_t ep_params;
    uct_ep_h failed_ep;
    ucs_status_t status;

    exhaust_rx_bufs(descs);
    ASSERT_GT(descs.size(), num_spare);

    ep_params.field_mask = UCT_EP_PARAM_FIELD_IFACE;
    ep_params.iface      = m_e2->iface();

    /* No receive descriptor is available, so endpoint creation must fail. */
    status = uct_ep_create(&ep_params, &failed_ep);
    if (status == UCS_OK) {
        /* Destroy an unexpected endpoint, since the interface would report it
         * as not destroyed at cleanup, and that warning would hide this
         * failure behind an extra one. */
        uct_ep_destroy(failed_ep);
    }
    ASSERT_EQ(UCS_ERR_NO_MEMORY, status);

    /* Return descriptors without progressing the existing QPs, so the new QP
     * can post only these receive WRs. */
    release_rx_bufs(descs, 0, num_spare);

    UCS_TEST_CREATE_HANDLE(uct_ep_h, ep, uct_ep_destroy, uct_ep_create,
                           &ep_params);
    EXPECT_EQ(rx_max_wr(m_e2) - num_spare,
              ucs_derived_of(ep.get(), uct_rc_verbs_ep_t)->rx_available);

    /* The posted receive WRs must also be drained when the QP is destroyed. */
    ep.reset();
    release_rx_bufs(descs, num_spare, descs.size());

    wait_qp_gc_list_empty();
}

/* Each endpoint reserves its full receive queue in the RX CQ. */
UCS_TEST_P(test_rc_no_srq, rx_cq_num_eps,
           "RC_VERBS_RX_CQ_LEN=128", "RC_VERBS_RX_MAX_WR=32")
{
    const int num_eps           = 4;
    const int wr                = 32;
    scoped_log_handler slh(wrap_errors_logger);
    uct_rc_verbs_iface_t *iface = verbs_iface(m_e2);
    uct_ep_params_t ep_params;
    uct_ep_h refused_ep;
    ucs_status_t status;
    int ep_idx;

    ASSERT_EQ(wr, rx_max_wr(m_e2));
    EXPECT_EQ((size_t)num_eps, m_e2->iface_attr().max_num_eps);

    /* The connected endpoints of the fixture already took their quota. */
    EXPECT_EQ((num_eps - NUM_EPS) * wr, iface->rx_cq_available);

    for (ep_idx = NUM_EPS; ep_idx < num_eps; ep_idx++) {
        m_e2->create_ep(ep_idx);
    }

    EXPECT_EQ(0, iface->rx_cq_available);

    /* The RX CQ has no room for the receive WRs of one more endpoint. */
    ep_params.field_mask = UCT_EP_PARAM_FIELD_IFACE;
    ep_params.iface      = m_e2->iface();
    status               = uct_ep_create(&ep_params, &refused_ep);
    if (status == UCS_OK) {
        uct_ep_destroy(refused_ep);
    }
    EXPECT_EQ(UCS_ERR_EXCEEDS_LIMIT, status);

    /* Destroying an endpoint returns its quota after its receive WRs are
     * drained, so that another endpoint can be created. */
    m_e2->destroy_ep(num_eps - 1);
    wait_for_value(&iface->rx_cq_available, wr, true);
    ASSERT_EQ(wr, iface->rx_cq_available);
    m_e2->create_ep(num_eps - 1);
}

UCS_TEST_P(test_rc_no_srq, rx_cq_len_invalid,
           "RC_VERBS_RX_MAX_WR=32", "RC_VERBS_RX_CQ_LEN=128")
{
    scoped_log_handler slh(wrap_errors_logger);

    for (const char *value : {"0", "31"}) {
        uct_iface_h iface = NULL;
        ucs_status_t status;

        ASSERT_UCS_OK(uct_config_modify(m_iface_config, "RC_VERBS_RX_CQ_LEN",
                                        value));
        status = open_iface(&iface);
        if (status == UCS_OK) {
            uct_iface_close(iface);
        }

        EXPECT_EQ(UCS_ERR_INVALID_PARAM, status) << " value: " << value;
    }
}

UCS_TEST_P(test_rc_no_srq, rx_cq_len_device_limit,
           "RC_VERBS_RX_MAX_WR=32", "RC_VERBS_RX_CQ_LEN=128")
{
    uct_ib_device_t *dev = &ucs_derived_of(m_e1->md(), uct_ib_md_t)->dev;
    int max_cqe          = IBV_DEV_ATTR(dev, max_cqe);
    int limit            = ucs_min(max_cqe, 128);

    /* Bound the simulated device limit to avoid allocating its largest CQ. */
    for (const char *value : {"inf", "256"}) {
        uct_iface_h iface = NULL;
        ucs_status_t status;

        ASSERT_UCS_OK(uct_config_modify(m_iface_config, "RC_VERBS_RX_CQ_LEN",
                                        value));
        IBV_DEV_ATTR(dev, max_cqe) = limit;
        status                     = open_iface(&iface);
        IBV_DEV_ATTR(dev, max_cqe) = max_cqe;
        ASSERT_UCS_OK(status);

        EXPECT_EQ(limit,
                  ucs_derived_of(iface, uct_rc_verbs_iface_t)->rx_cq_available);
        uct_iface_close(iface);
    }
}

/* Without flow control, the peer can send more messages than one receive
 * queue holds. Verify that all of them are delivered after RNR retries. */
UCS_TEST_SKIP_COND_P(test_rc_no_srq, rnr_fc_disabled,
                     (RUNNING_ON_VALGRIND ||
                      !check_caps(UCT_IFACE_FLAG_AM_BCOPY)),
                     "RC_FC_ENABLE=n", "RC_VERBS_RX_MAX_WR=32")
{
    unsigned am_count = 0;
    unsigned target   = rx_max_wr(m_e2) * 2;
    unsigned sent     = 0;

    if (rc_iface(m_e2)->config.fc_enabled) {
        UCS_TEST_SKIP_R("flow control is enabled");
    }

    uct_iface_set_am_handler(m_e2->iface(), 0, am_count_handler, &am_count, 0);

    /* Progress the sender only, so that the receive queue of the peer runs out
     * of receive WRs and the fabric reports RNR. */
    wait_for_cond([&]() { return sent >= target; }, [&]() {
        ucs_status_t status = send_am_message(m_e1, 0, 0);

        if (status == UCS_OK) {
            sent++;
        } else if (status == UCS_ERR_NO_RESOURCE) {
            uct_iface_progress(m_e1->iface());
        } else {
            UCS_TEST_ABORT("failed to send: " << ucs_status_string(status));
        }
    }, 10.0);

    ASSERT_GT(sent, (unsigned)rx_max_wr(m_e2));

    wait_for_value(&am_count, sent, true);
    EXPECT_EQ(sent, am_count);
    flush();
}

/* The count of receive WRs per QP must fit the receive queue of a QP: it may
 * not be zero, since a QP without an SRQ cannot receive anything then, and may
 * not exceed what the device allows or the 16 bits it is stored in. Note that
 * "inf" and a negative value both reach the validation as UINT_MAX, since the
 * numeric parser has no range check. */
UCS_TEST_P(test_rc_no_srq, rx_max_wr_invalid, "RC_VERBS_RX_CQ_LEN=256",
           "RC_VERBS_RX_MAX_WR=128")
{
    static const char *const invalid_values[] = {"0", "65536", "inf", "-1"};
    const int max_qp_wr_limit                 = max_qp_wr();
    const int max_cqe                         = IBV_DEV_ATTR(
            &ucs_derived_of(m_e1->md(), uct_ib_md_t)->dev, max_cqe);
    char str[32];

    {
        scoped_log_handler slh(wrap_errors_logger);

        for (size_t i = 0; i < ucs_static_array_size(invalid_values); i++) {
            EXPECT_EQ(UCS_ERR_INVALID_PARAM, try_rx_max_wr(invalid_values[i]))
                    << " value: " << invalid_values[i];
        }

        /* A count which the device cannot hold must be rejected too. */
        snprintf(str, sizeof(str), "%d", max_qp_wr_limit + 1);
        EXPECT_EQ(UCS_ERR_INVALID_PARAM, try_rx_max_wr(str));
    }

    /* The boundaries of the supported range must be accepted. */
    EXPECT_EQ(UCS_OK, try_rx_max_wr("1"));

    snprintf(str, sizeof(str), "%d",
             ucs_min(ucs_min(max_qp_wr_limit, (int)UINT16_MAX), max_cqe));
    ASSERT_UCS_OK(uct_config_modify(m_iface_config, "RC_VERBS_RX_CQ_LEN", str));
    EXPECT_EQ(UCS_OK, try_rx_max_wr(str));
}

/* This fixture accesses rc_verbs-specific state. */
_UCT_INSTANTIATE_TEST_CASE(test_rc_no_srq, rc_verbs)

class test_rc_srq_select : public test_rc {
protected:
    ucs_status_t open_iface(uct_iface_h *iface_p)
    {
        return uct_iface_open(m_e1->md(), m_e1->worker(),
                              &m_e1->iface_params(), m_iface_config, iface_p);
    }

    /* Open an interface as if the device did not support an SRQ */
    ucs_status_t open_without_srq(uct_iface_h *iface_p)
    {
        uct_ib_device_t *dev = &uct_ib_iface_md(&rc_iface(m_e1)->super)->dev;
        int max_srq          = IBV_DEV_ATTR(dev, max_srq);
        ucs_status_t status;

        IBV_DEV_ATTR(dev, max_srq) = 0;
        status                     = open_iface(iface_p);
        IBV_DEV_ATTR(dev, max_srq) = max_srq;

        return status;
    }

    bool device_has_srq()
    {
        return uct_ib_device_has_srq(
                &uct_ib_iface_md(&rc_iface(m_e1)->super)->dev);
    }

    void check_srq_used(uct_iface_h iface)
    {
        uct_rc_verbs_iface_t *verbs_iface =
                ucs_derived_of(iface, uct_rc_verbs_iface_t);

        EXPECT_TRUE(verbs_iface->srq != NULL);
        EXPECT_EQ(0, verbs_iface->rx_cq_available);
    }

    void check_no_srq_fallback()
    {
        uct_iface_h iface;

        ASSERT_UCS_OK(open_without_srq(&iface));

        EXPECT_TRUE(ucs_derived_of(iface, uct_rc_verbs_iface_t)->srq == NULL);
        uct_iface_close(iface);
    }
};

UCS_TEST_P(test_rc_srq_select, try_falls_back, "RC_VERBS_SRQ_ENABLE=try")
{
    check_no_srq_fallback();
}

UCS_TEST_P(test_rc_srq_select, uses_srq, "RC_VERBS_SRQ_ENABLE=try")
{
    uct_iface_h iface;

    if (!device_has_srq()) {
        UCS_TEST_SKIP_R("device does not support SRQ");
    }

    check_srq_used(m_e1->iface());
    ASSERT_UCS_OK(
            uct_config_modify(m_iface_config, "RC_VERBS_SRQ_ENABLE", "y"));
    ASSERT_UCS_OK(
            uct_config_modify(m_iface_config, "RC_VERBS_RX_CQ_LEN", "0"));

    ASSERT_UCS_OK(open_iface(&iface));

    check_srq_used(iface);
    uct_iface_close(iface);
}

UCS_TEST_P(test_rc_srq_select, yes_requires_srq, "RC_VERBS_SRQ_ENABLE=try")
{
    uct_iface_h iface = NULL;

    ASSERT_UCS_OK(
            uct_config_modify(m_iface_config, "RC_VERBS_SRQ_ENABLE", "y"));

    scoped_log_handler wrap_err(wrap_errors_logger);

    EXPECT_EQ(UCS_ERR_UNSUPPORTED, open_without_srq(&iface));
    if (iface != NULL) {
        uct_iface_close(iface);
    }

    ASSERT_EQ(1u, m_errors.size());
    EXPECT_NE(std::string::npos,
              m_errors[0].find("SRQ is requested but not supported"));
}

_UCT_INSTANTIATE_TEST_CASE(test_rc_srq_select, rc_verbs)


class test_rc_iface_flush_remote : public uct_test {
protected:
    entity *m_e1;
    entity *m_e2;
    entity *m_entity_flush_rkey;
    int m_err_count;
    /* Endpoint cleanup can complete an operation the test did not wait for */
    uct_completion_t m_comp;

public:
    int rc_iface_flush_rkey_enabled(entity *e)
    {
        uct_rc_iface_t *rc_iface = ucs_derived_of(e->iface(), uct_rc_iface_t);
        return uct_rc_iface_flush_rkey_enabled(rc_iface);
    }

    int rc_iface_flush_rkey_valid(entity *e)
    {
        uct_rc_iface_t *rc_iface = ucs_derived_of(e->iface(), uct_rc_iface_t);
        uct_ib_md_t *md          = uct_ib_iface_md(&rc_iface->super);
        return uct_ib_md_is_flush_rkey_valid(md->flush_rkey);
    }

    uct_iface_params_t iface_params()
    {
        uct_iface_params_t params = {};

        params.field_mask      = UCT_IFACE_PARAM_FIELD_ERR_HANDLER       |
                                 UCT_IFACE_PARAM_FIELD_ERR_HANDLER_ARG   |
                                 UCT_IFACE_PARAM_FIELD_OPEN_MODE         |
                                 UCT_IFACE_PARAM_FIELD_FEATURES;
        params.open_mode       = UCT_IFACE_OPEN_MODE_DEVICE;
        params.err_handler_arg = &m_err_count,
        params.err_handler     =
            [](void *arg, uct_ep_h ep, ucs_status_t status) {
                (*reinterpret_cast<int*>(arg))++;
                return UCS_OK;
        };
        params.features        = UCT_IFACE_FEATURE_PUT;

        return params;
    }

    void init()
    {
        uct_test::init();

        m_err_count               = 0;
        uct_iface_params_t params = iface_params();
        m_e1                      = uct_test::create_entity(params);
        params                    = iface_params();
        m_e2                      = uct_test::create_entity(params);
        m_e1->connect(0, *m_e2, 0);
        m_e2->connect(0, *m_e1, 0);

        params.features    |= UCT_IFACE_FEATURE_FLUSH_REMOTE;
        m_entity_flush_rkey = uct_test::create_entity(params);

        m_entities.push_back(m_e1);
        m_entities.push_back(m_e2);
        m_entities.push_back(m_entity_flush_rkey);
    }

    using map_size_t = std::map<std::string, std::pair<size_t, size_t>>;

    void check_sizes(entity *e, const map_size_t &sizes)
    {
        auto it = sizes.find(GetParam()->tl_name);
        ASSERT_NE(sizes.end(), it);

        EXPECT_EQ(it->second.first, e->iface_attr().ep_addr_len);
        EXPECT_EQ(it->second.second, e->iface_attr().iface_addr_len);
    }
};

UCS_TEST_P(test_rc_iface_flush_remote, size_no_flush_remote)
{
    /* rc_verbs appends the atomic MR id and flush rkey to the endpoint address
     * only when the MD provides a valid flush rkey. */
    int flush_rkey_valid = rc_iface_flush_rkey_valid(m_e1);
    map_size_t sizes = {
        {"rc_mlx5", {7, 1}},
        {"dc_mlx5", {0, 5}},
        {"rc_verbs", {flush_rkey_valid ? 7 : 4, 0}},
        {"gga_mlx5", {7, 8}},
    };
    check_sizes(m_e1, sizes);
}

UCS_TEST_P(test_rc_iface_flush_remote, size_flush_remote)
{
    int flush_rkey_enabled = rc_iface_flush_rkey_enabled(m_entity_flush_rkey);
    int flush_rkey_valid   = rc_iface_flush_rkey_valid(m_entity_flush_rkey);
    map_size_t sizes = {
        {"rc_mlx5", {flush_rkey_enabled ? 10 : 7, 1}},
        {"dc_mlx5", {0, flush_rkey_enabled ? 7 : 5}},
        {"rc_verbs", {flush_rkey_valid ? 7 : 4, 0}},
        {"gga_mlx5", {7, 8}},
    };
    check_sizes(m_entity_flush_rkey, sizes);
}

UCS_TEST_SKIP_COND_P(test_rc_iface_flush_remote, put_fence_no_flush_remote,
                     !check_caps(UCT_IFACE_FLAG_PUT_ZCOPY),
                     "IB_PCI_RELAXED_ORDERING?=try")
{
    mapped_buffer sendbuf(64, 0ul, *m_e1);
    mapped_buffer recvbuf(64, 0ul, *m_e2);
    UCS_TEST_GET_BUFFER_IOV(iov, iovcnt, sendbuf.ptr(), 64, sendbuf.memh(),
                            1);

    m_comp.func   = [](uct_completion_t*) {};
    m_comp.count  = 1;
    m_comp.status = UCS_OK;

    // Trigger the use of atomic key, PUT fails with invalid atomic_mr_offset
    ASSERT_UCS_OK(uct_ep_fence(m_e1->ep(0), 0));
    EXPECT_EQ(UCS_INPROGRESS,
              uct_ep_put_zcopy(m_e1->ep(0), iov, iovcnt, recvbuf.addr(),
                               recvbuf.rkey(), &m_comp));
    wait_for_value(&m_comp.count, 0, true);
    EXPECT_EQ(0, m_comp.count);
    EXPECT_EQ(0, m_err_count);
}

UCT_INSTANTIATE_RC_DC_GGA_TEST_CASE(test_rc_iface_flush_remote)


/*
 * A DevX memory domain whose flush memory key failed to register has an
 * invalid flush rkey, and rc_verbs then does not pass the atomic MR id to the
 * peer. Give the receiver an invalid flush rkey with non-zero bits 8-15, as
 * older versions did, and check that an atomic operation still updates the
 * requested address.
 */
class test_rc_verbs_invalid_flush_rkey : public uct_test {
public:
    test_rc_verbs_invalid_flush_rkey() :
        m_sender(NULL), m_receiver(NULL), m_md(NULL), m_flush_rkey(0)
    {
    }

    void init() override
    {
        uct_test::init();

        m_sender = uct_test::create_entity(0);
        m_entities.push_back(m_sender);
        m_receiver = uct_test::create_entity(0);
        m_entities.push_back(m_receiver);

        /* The skip condition needs the entities, and must be checked before
         * the flush rkey changes: a skip from init() does not call cleanup() */
        check_skip_test();

        /* Before connecting, so that the receiver passes no atomic MR id */
        m_md             = ucs_derived_of(m_receiver->md(), uct_ib_md_t);
        m_flush_rkey     = m_md->flush_rkey;
        m_md->flush_rkey = (0x5a << 8) | UCT_IB_MD_INVALID_FLUSH_RKEY;

        m_sender->connect(0, *m_receiver, 0);
        m_receiver->connect(0, *m_sender, 0);
    }

    void cleanup() override
    {
        /* The memory domain releases its flush memory key only when valid */
        if (m_md != NULL) {
            m_md->flush_rkey = m_flush_rkey;
        }

        uct_test::cleanup();
    }

protected:
    entity      *m_sender;
    entity      *m_receiver;
    uct_ib_md_t *m_md;
    uint32_t    m_flush_rkey;
};

UCS_TEST_SKIP_COND_P(test_rc_verbs_invalid_flush_rkey, atomic_add,
                     !check_atomics(UCS_BIT(UCT_ATOMIC_OP_ADD), OP64))
{
    static const uint64_t value     = 0x5a5a5a5a5a5a5a5aul;
    static const size_t   num_words = 512;
    /* A misplaced update lands before the target word */
    static const size_t   target    = 256;
    mapped_buffer recvbuf(num_words * sizeof(uint64_t), 0ul, *m_receiver);

    /* Only an indirect atomic key is created at the atomic MR offset; without
     * DevX, the atomic key is the memory key itself */
    uint32_t atomic_rkey = uct_ib_md_atomic_rkey(recvbuf.rkey());
    if ((atomic_rkey == UCT_IB_INVALID_MKEY) ||
        (atomic_rkey == uct_ib_md_direct_rkey(recvbuf.rkey()))) {
        UCS_TEST_SKIP_R("no indirect atomic key");
    }

    recvbuf.memset(0);
    ASSERT_UCS_OK(uct_ep_atomic64_post(m_sender->ep(0), UCT_ATOMIC_OP_ADD,
                                       value,
                                       recvbuf.addr() +
                                       (target * sizeof(uint64_t)),
                                       recvbuf.rkey()));
    m_sender->flush();

    auto words = static_cast<const uint64_t*>(recvbuf.ptr());
    for (size_t i = 0; i < num_words; ++i) {
        EXPECT_EQ((i == target) ? value : 0, words[i]) << "word " << i;
    }
}

_UCT_INSTANTIATE_TEST_CASE(test_rc_verbs_invalid_flush_rkey, rc_verbs)


class test_rc_get_limit : public test_rc {
public:
    struct am_completion_t {
        uct_completion_t uct;
        uct_ep_h         ep;
        int              cb_count;
    };

    test_rc_get_limit() {
        m_num_get_bytes = 8 * UCS_KBYTE + 557; // some non power of 2 value
        modify_config("RC_TX_NUM_GET_BYTES",
                      ucs::to_string(m_num_get_bytes).c_str());
        m_max_get_zcopy = 4096;
        modify_config("RC_MAX_GET_ZCOPY",
                      ucs::to_string(m_max_get_zcopy).c_str());
        if (!RUNNING_ON_VALGRIND) {
            /* Valgrind already has special small value for this */
            modify_config("RC_TX_QUEUE_LEN", "32");
        }

        if (!ucs::skip_hw_tm_offload()) {
            modify_config("RC_TM_ENABLE", "y", SETENV_IF_NOT_EXIST);
        }

        m_comp.func   = NULL;
        m_comp.count  = 300000; // some big value to avoid func invocation
        m_comp.status = UCS_OK;

        stats_activate();
    }

    ~test_rc_get_limit()
    {
        stats_restore();
    }

#ifdef ENABLE_STATS
    uint64_t get_no_reads_stat_counter(entity *e) {
        uct_rc_iface_t *iface = ucs_derived_of(e->iface(), uct_rc_iface_t);

        return UCS_STATS_GET_COUNTER(iface->stats, UCT_RC_IFACE_STAT_NO_READS);
    }
#endif

    ssize_t reads_available(entity *e) {
        return rc_iface(e)->tx.reads_available;
    }

    void post_max_reads(entity *e, const mapped_buffer &sendbuf,
                        const mapped_buffer &recvbuf) {
        UCS_TEST_GET_BUFFER_IOV(iov, iovcnt, sendbuf.ptr(), sendbuf.length(),
                                sendbuf.memh(), e->iface_attr().cap.get.max_iov);

        int i = 0;
        ucs_status_t status;
        do {
            if (i++ % 2) {
                status = uct_ep_get_zcopy(e->ep(0), iov, iovcnt, recvbuf.addr(),
                                          recvbuf.rkey(), &m_comp);
            } else {
                status = uct_ep_get_bcopy(e->ep(0), (uct_unpack_callback_t)memcpy,
                                          sendbuf.ptr(), sendbuf.length(),
                                          recvbuf.addr(), recvbuf.rkey(), &m_comp);
            }
        } while (status == UCS_INPROGRESS);

        EXPECT_EQ(UCS_ERR_NO_RESOURCE, status);
        EXPECT_GE(0u, reads_available(e));
    }

    void add_pending_ams(pending_send_request_t *reqs, int num_reqs) {
        for (int i = 0; i < num_reqs; ++i) {
            reqs[i].uct.func = pending_cb_send_am;
            reqs[i].ep       = m_e1->ep(0);
            reqs[i].cb_count = i;
            ASSERT_UCS_OK(uct_ep_pending_add(m_e1->ep(0), &reqs[i].uct, 0));
        }
    }

    static ucs_status_t pending_cb_send_am(uct_pending_req_t *self) {
        pending_send_request_t *req = ucs_container_of(self,
                                                       pending_send_request_t,
                                                       uct);

        return uct_ep_am_short(req->ep, AM_CHECK_ORDER_ID, req->cb_count,
                               NULL, 0);
    }

    static ucs_status_t am_handler_ordering(void *arg, void *data,
                                            size_t length, unsigned flags) {
        uint64_t *prev_sn = (uint64_t*)arg;
        uint64_t sn       = *(uint64_t*)data;

        EXPECT_LE(*prev_sn, sn);

        *prev_sn = sn;

        return UCS_OK;
    }

    static void get_comp_cb(uct_completion_t *self) {
        am_completion_t *comp = ucs_container_of(self, am_completion_t, uct);

        EXPECT_UCS_OK(self->status);

        ucs_status_t status = uct_ep_am_short(comp->ep, AM_CHECK_ORDER_ID,
                                              comp->cb_count, NULL, 0);
        EXPECT_TRUE(!UCS_STATUS_IS_ERR(status) ||
                    (status == UCS_ERR_NO_RESOURCE));
    }

    static size_t empty_pack_cb(void *dest, void *arg) {
        return 0ul;
    }

protected:
    static const uint8_t AM_CHECK_ORDER_ID = 1;
    unsigned             m_num_get_bytes;
    unsigned             m_max_get_zcopy;
    uct_completion_t     m_comp;
};

UCS_TEST_SKIP_COND_P(test_rc_get_limit, get_ops_limit,
                     !check_caps(UCT_IFACE_FLAG_GET_ZCOPY |
                                 UCT_IFACE_FLAG_GET_BCOPY))
{
    mapped_buffer sendbuf(1024, 0ul, *m_e1);
    mapped_buffer recvbuf(1024, 0ul, *m_e2);

    post_max_reads(m_e1, sendbuf, recvbuf);

#ifdef ENABLE_STATS
    EXPECT_GT(get_no_reads_stat_counter(m_e1), 0ul);
#endif

    // Check that it is possible to add to pending if get returns NO_RESOURCE
    // due to lack of get credits
    uct_pending_req_t pend_req;
    pend_req.func = NULL; // Make valgrind happy
    EXPECT_EQ(UCS_OK, uct_ep_pending_add(m_e1->ep(0), &pend_req, 0));
    uct_ep_pending_purge(m_e1->ep(0), NULL, NULL);

    flush();
    EXPECT_EQ(m_num_get_bytes, reads_available(m_e1));
}

// Check that get function fails for messages bigger than MAX_GET_ZCOPY value
UCS_TEST_SKIP_COND_P(test_rc_get_limit, get_size_limit,
                     !check_caps(UCT_IFACE_FLAG_GET_ZCOPY))
{
    EXPECT_EQ(m_max_get_zcopy, m_e1->iface_attr().cap.get.max_zcopy);

    mapped_buffer buf(m_max_get_zcopy + 1, 0ul, *m_e1);

    UCS_TEST_GET_BUFFER_IOV(iov, iovcnt, buf.ptr(), buf.length(), buf.memh(),
                            m_e1->iface_attr().cap.get.max_iov);

    scoped_log_handler wrap_err(wrap_errors_logger);
    ucs_status_t status = uct_ep_get_zcopy(m_e1->ep(0), iov, iovcnt,
                                           buf.addr(), buf.rkey(), &m_comp);
    EXPECT_EQ(UCS_ERR_INVALID_PARAM, status);

    flush();
    EXPECT_EQ(m_num_get_bytes, reads_available(m_e1));
}

// Check that get size value is trimmed by the actual maximum IB msg size
UCS_TEST_SKIP_COND_P(test_rc_get_limit, invalid_get_size,
                     !check_caps(UCT_IFACE_FLAG_GET_ZCOPY))
{
    size_t max_ib_msg = uct_ib_iface_port_attr(&rc_iface(m_e1)->super)->max_msg_sz;

    modify_config("RC_MAX_GET_ZCOPY", ucs::to_string(max_ib_msg + 1).c_str());

    scoped_log_handler wrap_warn(hide_warns_logger);
    entity *e = uct_test::create_entity(0);
    m_entities.push_back(e);

    EXPECT_EQ(m_max_get_zcopy, m_e1->iface_attr().cap.get.max_zcopy);
}

// Check that gets resource counter is not affected/changed when the get
// function fails due to lack of some other resources.
UCS_TEST_SKIP_COND_P(test_rc_get_limit, post_get_no_res,
                     !check_caps(UCT_IFACE_FLAG_GET_ZCOPY |
                                 UCT_IFACE_FLAG_AM_BCOPY))
{
    unsigned max_get_bytes = reads_available(m_e1);
    ucs_status_t status;

    do {
        status = send_am_message(m_e1, 0, 0);
    } while (status == UCS_OK);

    EXPECT_EQ(UCS_ERR_NO_RESOURCE, status);
    EXPECT_EQ(max_get_bytes, reads_available(m_e1));

    mapped_buffer buf(1024, 0ul, *m_e1);
    UCS_TEST_GET_BUFFER_IOV(iov, iovcnt, buf.ptr(), buf.length(), buf.memh(),
                            m_e1->iface_attr().cap.get.max_iov);

    status = uct_ep_get_zcopy(m_e1->ep(0), iov, iovcnt, buf.addr(), buf.rkey(),
                              &m_comp);
    EXPECT_EQ(UCS_ERR_NO_RESOURCE, status);
    EXPECT_EQ(max_get_bytes, reads_available(m_e1));
#ifdef ENABLE_STATS
    EXPECT_EQ(get_no_reads_stat_counter(m_e1), 0ul);
#endif

    flush();
}

UCS_TEST_SKIP_COND_P(test_rc_get_limit, check_rma_ops,
                     !check_caps(UCT_IFACE_FLAG_GET_ZCOPY |
                                 UCT_IFACE_FLAG_GET_BCOPY |
                                 UCT_IFACE_FLAG_PUT_SHORT |
                                 UCT_IFACE_FLAG_PUT_BCOPY |
                                 UCT_IFACE_FLAG_PUT_ZCOPY |
                                 UCT_IFACE_FLAG_AM_SHORT  |
                                 UCT_IFACE_FLAG_AM_BCOPY  |
                                 UCT_IFACE_FLAG_AM_ZCOPY))

{
    mapped_buffer sendbuf(1024, 0ul, *m_e1);
    mapped_buffer recvbuf(1024, 0ul, *m_e2);

    post_max_reads(m_e1, sendbuf, recvbuf);

    UCS_TEST_GET_BUFFER_IOV(iov, iovcnt, sendbuf.ptr(), 1, sendbuf.memh(), 1);
    uct_ep_h ep = m_e1->ep(0);

    EXPECT_EQ(UCS_ERR_NO_RESOURCE, uct_ep_put_short(ep, NULL, 0, 0, 0));
    EXPECT_EQ(UCS_ERR_NO_RESOURCE, uct_ep_put_bcopy(ep, NULL, NULL, 0, 0));
    EXPECT_EQ(UCS_ERR_NO_RESOURCE, uct_ep_put_zcopy(ep, iov, iovcnt, 0, 0,
                                                    NULL));

    if (check_atomics(UCS_BIT(UCT_ATOMIC_OP_ADD), FOP64)) {
        ASSERT_TRUE(check_atomics(UCS_BIT(UCT_ATOMIC_OP_ADD), OP64));
        ASSERT_TRUE(check_atomics(UCS_BIT(UCT_ATOMIC_OP_CSWAP), FOP64));
        EXPECT_EQ(UCS_ERR_NO_RESOURCE,
                  uct_ep_atomic64_post(ep, UCT_ATOMIC_OP_ADD, 0, 0, 0));
        EXPECT_EQ(UCS_ERR_NO_RESOURCE,
                  uct_ep_atomic64_fetch(ep, UCT_ATOMIC_OP_ADD, 0, NULL, 0, 0,
                                        NULL));
        EXPECT_EQ(UCS_ERR_NO_RESOURCE,
                  uct_ep_atomic_cswap64(ep, 0, 0, 0, 0, NULL, NULL));
    }

    if (check_atomics(UCS_BIT(UCT_ATOMIC_OP_ADD), FOP32)) {
        ASSERT_TRUE(check_atomics(UCS_BIT(UCT_ATOMIC_OP_ADD), OP32));
        ASSERT_TRUE(check_atomics(UCS_BIT(UCT_ATOMIC_OP_CSWAP), FOP32));
        EXPECT_EQ(UCS_ERR_NO_RESOURCE,
                  uct_ep_atomic32_post(ep, UCT_ATOMIC_OP_ADD, 0, 0, 0));
        EXPECT_EQ(UCS_ERR_NO_RESOURCE,
                  uct_ep_atomic32_fetch(ep, UCT_ATOMIC_OP_ADD, 0, NULL, 0, 0,
                                        NULL));
        EXPECT_EQ(UCS_ERR_NO_RESOURCE,
                  uct_ep_atomic_cswap32(ep, 0, 0, 0, 0, NULL, NULL));
    }

    EXPECT_EQ(UCS_ERR_NO_RESOURCE, uct_ep_am_short(ep, 0, 0, NULL, 0));
    EXPECT_EQ(UCS_ERR_NO_RESOURCE, uct_ep_am_bcopy(ep, 0, empty_pack_cb, NULL,
                                                   0));
    EXPECT_EQ(UCS_ERR_NO_RESOURCE, uct_ep_am_zcopy(ep, 0, NULL, 0, iov, iovcnt,
                                                   0, NULL));

    if (check_caps(UCT_IFACE_FLAG_TAG_EAGER_BCOPY)) {
        // we do not have partial tag offload support
        ASSERT_TRUE(check_caps(UCT_IFACE_FLAG_TAG_EAGER_SHORT |
                               UCT_IFACE_FLAG_TAG_EAGER_ZCOPY |
                               UCT_IFACE_FLAG_TAG_RNDV_ZCOPY));

        EXPECT_EQ(UCS_ERR_NO_RESOURCE, uct_ep_tag_eager_short(ep, 0ul, NULL, 0));
        EXPECT_EQ(UCS_ERR_NO_RESOURCE,
                  uct_ep_tag_eager_bcopy(ep, 0ul, 0ul, empty_pack_cb, NULL, 0));
        EXPECT_EQ(UCS_ERR_NO_RESOURCE,
                  uct_ep_tag_eager_zcopy(ep, 0ul, 0ul, iov, iovcnt, 0u, NULL));
        void *rndv_op = uct_ep_tag_rndv_zcopy(ep, 0ul, NULL, 0u, iov, iovcnt,
                                              0u, NULL);
        EXPECT_TRUE(UCS_PTR_IS_ERR(rndv_op));
        EXPECT_EQ(UCS_ERR_NO_RESOURCE,
                  uct_ep_tag_rndv_request(ep, 0ul, NULL, 0u, 0u));
    }

    flush();
    EXPECT_EQ(m_num_get_bytes, reads_available(m_e1));
}

// Check that outstanding get ops purged gracefully when ep is closed.
// Also check that get resources taken by those ops are released.
UCS_TEST_SKIP_COND_P(test_rc_get_limit, get_zcopy_purge,
                     !check_caps(UCT_IFACE_FLAG_GET_ZCOPY |
                                 UCT_IFACE_FLAG_GET_BCOPY))
{
    mapped_buffer sendbuf(1024, 0ul, *m_e1);
    mapped_buffer recvbuf(1024, 0ul, *m_e2);

    post_max_reads(m_e1, sendbuf, recvbuf);

    scoped_log_handler hide_warn(hide_warns_logger);

    unsigned flags      = UCT_FLUSH_FLAG_CANCEL;
    ucs_time_t deadline = ucs::get_deadline();
    ucs_status_t status;
    do {
        ASSERT_EQ(1ul, m_e1->num_eps());
        status = uct_ep_flush(m_e1->ep(0), flags, NULL);
        progress();
        if ((flags & UCT_FLUSH_FLAG_CANCEL) && (status != UCS_ERR_NO_RESOURCE)) {
            ASSERT_UCS_OK_OR_INPROGRESS(status);
            flags = UCT_FLUSH_FLAG_LOCAL;
            continue;
        }
    } while (((status == UCS_ERR_NO_RESOURCE) || (status == UCS_INPROGRESS)) &&
             (ucs_get_time() < deadline));

    m_e1->destroy_eps();
    flush();
    EXPECT_EQ(m_num_get_bytes, reads_available(m_e1));
}

UCS_TEST_SKIP_COND_P(test_rc_get_limit, get_sgl_no_comp,
                     !check_caps(UCT_IFACE_FLAG_GET_ZCOPY))
{
    static const size_t num_iters = 64;
    uct_iface_attr_v2_t attr_v2   = {};
    std::vector<std::unique_ptr<mapped_buffer> > local, remote;
    std::vector<void*> buffers;
    std::vector<size_t> lengths;
    std::vector<uct_mem_h> memhs;
    std::vector<uint64_t> remote_addrs;
    std::vector<uct_rkey_t> rkeys;
    ucs_status_t status;
    size_t count, length, i;

    attr_v2.field_mask = UCT_IFACE_ATTR_FIELD_CAP_FLAGS |
                         UCT_IFACE_ATTR_FIELD_MAX_GET_SGL_ZCOPY_COUNT;
    if ((uct_iface_query_v2(m_e1->iface(), &attr_v2) != UCS_OK) ||
        !(attr_v2.cap.flags & UCT_IFACE_FLAG_V2_GET_SGL_ZCOPY) ||
        (attr_v2.max_get_sgl_zcopy_count == 0)) {
        UCS_TEST_SKIP_R("get sgl zcopy is not supported");
    }

    const uct_iface_attr &attr = m_e1->iface_attr();
    count  = ucs_min(size_t(2), attr_v2.max_get_sgl_zcopy_count);
    length = ucs_min(ucs_max(size_t(1024), attr.cap.get.min_zcopy),
                     attr.cap.get.max_zcopy);

    ASSERT_LE(count * length, m_num_get_bytes);

    for (i = 0; i < count; ++i) {
        local.emplace_back(new mapped_buffer(length, 0ul, *m_e1));
        remote.emplace_back(new mapped_buffer(length, 0xABCul + i, *m_e2));
        buffers.push_back(local[i]->ptr());
        lengths.push_back(length);
        memhs.push_back(local[i]->memh());
        remote_addrs.push_back(remote[i]->addr());
        rkeys.push_back(remote[i]->rkey());
    }

    ASSERT_GT(num_iters * count * length, 2 * m_num_get_bytes);

    ucs_time_t deadline = ucs_get_time() +
                          ucs_time_from_sec(30 * ucs::test_time_multiplier());
    for (size_t iter = 0; iter < num_iters; ++iter) {
        do {
            status = uct_ep_get_sgl_zcopy(m_e1->ep(0), buffers.data(),
                                          lengths.data(), memhs.data(),
                                          remote_addrs.data(), rkeys.data(),
                                          NULL, NULL, count, NULL);
            if (status == UCS_ERR_NO_RESOURCE) {
                progress();
            }
        } while ((status == UCS_ERR_NO_RESOURCE) &&
                 (ucs_get_time() < deadline));
        ASSERT_UCS_OK_OR_INPROGRESS(status);
    }

    flush();
    EXPECT_EQ(m_num_get_bytes, reads_available(m_e1));

    for (i = 0; i < count; ++i) {
        local[i]->pattern_check(0xABCul + i);
    }
}

// Check that it is not possible to send while not all pendings are dispatched
// yet. RDMA_READ resources are released in get function completion callbacks.
// Since in RC transports completions are handled after pending dispatch
// (to preserve ordering), RDMA_READ resources should be returned to iface
// in deferred manner.
UCS_TEST_SKIP_COND_P(test_rc_get_limit, ordering_pending,
                     !check_caps(UCT_IFACE_FLAG_GET_ZCOPY |
                                 UCT_IFACE_FLAG_GET_BCOPY |
                                 UCT_IFACE_FLAG_AM_SHORT  |
                                 UCT_IFACE_FLAG_PENDING))
{
    volatile uint64_t sn = 0;
    ucs_status_t status;

    uct_iface_set_am_handler(m_e2->iface(), AM_CHECK_ORDER_ID,
                             am_handler_ordering, (void*)&sn, 0);

    mapped_buffer sendbuf(1024, 0ul, *m_e1);
    mapped_buffer recvbuf(1024, 0ul, *m_e2);

    post_max_reads(m_e1, sendbuf, recvbuf);

    EXPECT_EQ(UCS_ERR_NO_RESOURCE,
              uct_ep_am_short(m_e1->ep(0), AM_CHECK_ORDER_ID, 0, NULL, 0));

    const uint64_t num_pend = 3;
    pending_send_request_t reqs[num_pend];
    add_pending_ams(reqs, num_pend);

    do {
        progress();
        status = uct_ep_am_short(m_e1->ep(0), AM_CHECK_ORDER_ID, num_pend,
                                 NULL, 0);
    } while (status != UCS_OK);

    wait_for_value(&sn, num_pend, true);
    EXPECT_EQ(num_pend, sn);

    flush();
    EXPECT_EQ(m_num_get_bytes, reads_available(m_e1));
}

UCS_TEST_SKIP_COND_P(test_rc_get_limit, ordering_comp_cb,
                     !check_caps(UCT_IFACE_FLAG_GET_ZCOPY |
                                 UCT_IFACE_FLAG_GET_BCOPY |
                                 UCT_IFACE_FLAG_AM_SHORT  |
                                 UCT_IFACE_FLAG_PENDING))
{
    volatile uint64_t sn    = 0;
    const uint64_t num_pend = 3;

    uct_iface_set_am_handler(m_e2->iface(), AM_CHECK_ORDER_ID,
                             am_handler_ordering, (void*)&sn, 0);

    mapped_buffer sendbuf(1024, 0ul, *m_e1);
    mapped_buffer recvbuf(1024, 0ul, *m_e2);

    am_completion_t comp;
    comp.uct.func       = get_comp_cb;
    comp.uct.count      = 1;
    comp.uct.status     = UCS_OK;
    comp.ep             = m_e1->ep(0);
    comp.cb_count       = num_pend;
    ucs_status_t status = uct_ep_get_bcopy(m_e1->ep(0),
                                           (uct_unpack_callback_t)memcpy,
                                           sendbuf.ptr(), sendbuf.length(),
                                           recvbuf.addr(), recvbuf.rkey(),
                                           &comp.uct);
    ASSERT_FALSE(UCS_STATUS_IS_ERR(status));

    post_max_reads(m_e1, sendbuf, recvbuf);

    EXPECT_EQ(UCS_ERR_NO_RESOURCE,
              uct_ep_am_short(m_e1->ep(0), AM_CHECK_ORDER_ID, 0, NULL, 0));

    pending_send_request_t reqs[num_pend];
    add_pending_ams(reqs, num_pend);

    wait_for_value(&sn, num_pend - 1, true);
    EXPECT_EQ(num_pend - 1, sn);

    flush();
    EXPECT_EQ(m_num_get_bytes, reads_available(m_e1));
}

UCT_INSTANTIATE_RC_DC_GGA_TEST_CASE(test_rc_get_limit)


class test_gga_get_zcopy_purge : public test_rc {
};

UCS_TEST_SKIP_COND_P(test_gga_get_zcopy_purge, get_zcopy_purge,
                     !check_caps(UCT_IFACE_FLAG_GET_ZCOPY))
{
    mapped_buffer localbuf(64, 0ul, *m_e1);
    mapped_buffer remotebuf(64, 0ul, *m_e2);

    uct_completion_t comp;
    comp.func   = [](uct_completion_t*) {};
    comp.count  = 2;
    comp.status = UCS_OK;

    UCS_TEST_GET_BUFFER_IOV(iov, iovcnt, localbuf.ptr(), localbuf.length(),
                            localbuf.memh(), m_e1->iface_attr().cap.get.max_iov);
    ASSERT_UCS_OK_OR_INPROGRESS(uct_ep_get_zcopy(m_e1->ep(0), iov, iovcnt,
                                                 remotebuf.addr(),
                                                 remotebuf.rkey(), &comp));

    scoped_log_handler hide_warn(hide_warns_logger);
    m_e1->destroy_eps();

    EXPECT_EQ(1, comp.count);
    EXPECT_EQ(UCS_ERR_CANCELED, comp.status);
}

_UCT_INSTANTIATE_TEST_CASE(test_gga_get_zcopy_purge, gga_mlx5)


class test_rc_ece : public test_rc {
public:
    void init()
    {
        m_recv_count = 0;
        test_rc::init();
    }

    static size_t send_pack_cb(void *dest, void *arg)
    {
        size_t length = *(size_t*)arg;
        memset(dest, 0, length);
        return length;
    }

    static ucs_status_t
    recv_handler(void *arg, void *data, size_t length, unsigned flags)
    {
        EXPECT_EQ(*(size_t*)arg, length);
        ++m_recv_count;
        return UCS_OK;
    }

    void send_recv(uct_ep_h ep, entity *ent, size_t length, uint64_t ece)
    {
        EXPECT_EQ(ece, rc_iface(m_e1)->config.ece);

        uct_iface_set_am_handler(ent->iface(), 0, recv_handler, &length, 0);
        ssize_t packed_size = uct_ep_am_bcopy(ep, 0, send_pack_cb, &length, 0);
        ASSERT_EQ(length, packed_size);
        wait_for_value(&m_recv_count, (size_t)1, true);
    }

protected:
    static size_t m_recv_count;
};

size_t test_rc_ece::m_recv_count = 0;

/* An explicit ECE value makes interface creation fail on devices without ECE;
 * check the MD capability before opening the interface. */
class test_rc_ece_supported : public test_rc_ece {
public:
    void init() override
    {
        auto md = open_md();

        if (!ucs_derived_of(md.get(), uct_ib_md_t)->ece_enable) {
            UCS_TEST_SKIP_R("device does not support ECE");
        }

        test_rc_ece::init();
    }
};

UCS_TEST_SKIP_COND_P(test_rc_ece_supported, ece_0,
                     !check_caps(UCT_IFACE_FLAG_AM_BCOPY), "RC_ECE=0")
{
    send_recv(m_e1->ep(0), m_e2, m_e1->iface_attr().cap.am.max_bcopy, 0);
}

UCS_TEST_SKIP_COND_P(test_rc_ece_supported, ece_custom,
                     !check_caps(UCT_IFACE_FLAG_AM_BCOPY), "RC_ECE=43223")
{
    send_recv(m_e1->ep(0), m_e2, m_e1->iface_attr().cap.am.max_bcopy, 43223);
}

UCS_TEST_SKIP_COND_P(test_rc_ece_supported, ece_inf,
                     !check_caps(UCT_IFACE_FLAG_AM_BCOPY), "RC_ECE=inf")
{
    send_recv(m_e1->ep(0), m_e2, m_e1->iface_attr().cap.am.max_bcopy,
              UCS_ULUNITS_INF);
}

UCS_TEST_SKIP_COND_P(test_rc_ece, ece_auto,
                     !check_caps(UCT_IFACE_FLAG_AM_BCOPY), "RC_ECE=auto")
{
    send_recv(m_e1->ep(0), m_e2, m_e1->iface_attr().cap.am.max_bcopy,
              UCS_ULUNITS_AUTO);
}

UCT_INSTANTIATE_RC_DC_TEST_CASE(test_rc_ece)
UCT_INSTANTIATE_RC_DC_TEST_CASE(test_rc_ece_supported)

uint32_t test_rc_flow_control::m_am_rx_count = 0;

void test_rc_flow_control::init()
{
    /* For correct testing FC needs to be initialized during interface creation */
    if (UCS_OK != uct_config_modify(m_iface_config, "RC_FC_ENABLE", "y")) {
        UCS_TEST_ABORT("Error: cannot enable flow control");
    }
    test_rc::init();

    ucs_assert(rc_iface(m_e1)->config.fc_enabled);
    ucs_assert(rc_iface(m_e2)->config.fc_enabled);

    uct_iface_set_am_handler(m_e1->iface(), FLUSH_AM_ID, am_handler, NULL, 0);
    uct_iface_set_am_handler(m_e2->iface(), FLUSH_AM_ID, am_handler, NULL, 0);

}

void test_rc_flow_control::cleanup()
{
    /* Restore FC state to enabled, so iface cleanup will destroy the grant mpool */
    rc_iface(m_e1)->config.fc_enabled = 1;
    rc_iface(m_e2)->config.fc_enabled = 1;
    test_rc::cleanup();
}

void test_rc_flow_control::send_am_and_flush(entity *e, int num_msg)
{
    m_am_rx_count = 0;

    send_am_messages(e, num_msg - 1, UCS_OK);
    send_am_messages(e, 1, UCS_OK, FLUSH_AM_ID); /* send last msg with FLUSH id */
    wait_for_flag(&m_am_rx_count);
    EXPECT_EQ(m_am_rx_count, 1ul);
}

void test_rc_flow_control::validate_grant(entity *e)
{
    wait_for_flag(&get_fc_ptr(e)->fc_wnd);
    EXPECT_GT(get_fc_ptr(e)->fc_wnd, 0);
}

/* Check that FC window works as expected:
 * - If FC enabled, only 'wnd' messages can be sent in a row
 * - If FC is disabled 'wnd' does not limit senders flow  */
void test_rc_flow_control::test_general(int wnd, int soft_thresh,
                                        int hard_thresh, bool is_fc_enabled)
{
    set_fc_attributes(m_e1, is_fc_enabled, wnd, soft_thresh, hard_thresh);

    send_am_messages(m_e1, wnd, UCS_OK);
    send_am_messages(m_e1, 1, is_fc_enabled ?  UCS_ERR_NO_RESOURCE : UCS_OK);

    validate_grant(m_e1);
    send_am_messages(m_e1, 1, UCS_OK);

    if (!is_fc_enabled) {
        /* Make valgrind happy, need to enable FC for proper cleanup */
        set_fc_attributes(m_e1, true, wnd, wnd, 1);
    }
    flush();
}

void test_rc_flow_control::wait_fc_hard_resend(entity *e)
{
}

void test_rc_flow_control::test_pending_grant(int16_t wnd)
{
    /* Block send capabilities of m_e2 for fc grant to be
     * added to the pending queue. */
    disable_entity(m_e2);
    set_fc_attributes(m_e1, true, wnd, wnd, 1);

    send_am_and_flush(m_e1, wnd);

    /* Now m_e1 should be blocked by FC window and FC grant
     * should be in pending queue of m_e2. */
    send_am_messages(m_e1, 1, UCS_ERR_NO_RESOURCE);
    EXPECT_LE(get_fc_ptr(m_e1)->fc_wnd, 0);

    wait_fc_hard_resend(m_e1);

    /* Enable send capabilities of m_e2 and dispatch the pending queue directly,
     * so it does not depend on a send to generate a TX completion. */
    enable_entity(m_e2);
    dispatch_pending(m_e2);

    /* Check that m_e1 got grant */
    validate_grant(m_e1);
    send_am_messages(m_e1, 1, UCS_OK);
}

void test_rc_flow_control::test_flush_fc_disabled()
{
    set_fc_disabled(m_e1);
    ucs_status_t status;

    /* If FC is disabled, wnd=0 should not prevent the flush */
    get_fc_ptr(m_e1)->fc_wnd = 0;
    status = uct_ep_flush(m_e1->ep(0), 0, NULL);
    EXPECT_EQ(UCS_OK, status);

    /* send active message should be OK */
    get_fc_ptr(m_e1)->fc_wnd = 1;
    send_am_messages(m_e1, 1, UCS_OK);
    EXPECT_EQ(0, get_fc_ptr(m_e1)->fc_wnd);

    /* flush must have resources */
    status = uct_ep_flush(m_e1->ep(0), 0, NULL);
    EXPECT_FALSE(UCS_STATUS_IS_ERR(status)) << ucs_status_string(status);
}

void test_rc_flow_control::test_pending_purge(int wnd, int num_pend_sends)
{
    pending_send_request_t reqs[num_pend_sends];

    disable_entity(m_e2);
    set_fc_attributes(m_e1, true, wnd, wnd, 1);

    send_am_and_flush(m_e1, wnd);

    /* Now m2 ep should have FC grant message in the pending queue.
     * Add some user pending requests as well */
    for (int i = 0; i < num_pend_sends; i++) {
        reqs[i].uct.func    = NULL; /* make valgrind happy */
        reqs[i].purge_count = 0;
        EXPECT_EQ(uct_ep_pending_add(m_e2->ep(0), &reqs[i].uct, 0), UCS_OK);
    }
    uct_ep_pending_purge(m_e2->ep(0), purge_cb, NULL);

    for (int i = 0; i < num_pend_sends; i++) {
        EXPECT_EQ(1, reqs[i].purge_count);
    }
}


/* Check that FC window works as expected */
UCS_TEST_SKIP_COND_P(test_rc_flow_control, general_enabled,
                     !check_caps(UCT_IFACE_FLAG_AM_BCOPY))
{
    test_general(8, 4, 2, true);
}

UCS_TEST_SKIP_COND_P(test_rc_flow_control, general_disabled,
                     !check_caps(UCT_IFACE_FLAG_AM_BCOPY))
{
    test_general(8, 4, 2, false);
}

/* With equal soft and hard thresholds only hard requests are sent, and each of
 * them must be granted */
UCS_TEST_SKIP_COND_P(test_rc_flow_control, hard_request_only,
                     !check_caps(UCT_IFACE_FLAG_AM_BCOPY))
{
    test_general(4, 1, 1, true);
}

/* Test the scenario when ep is being destroyed while there is
 * FC grant message in the pending queue */
UCS_TEST_SKIP_COND_P(test_rc_flow_control, pending_only_fc,
                     !check_caps(UCT_IFACE_FLAG_AM_BCOPY))
{
    int wnd = 2;

    disable_entity(m_e2);
    set_fc_attributes(m_e1, true, wnd, wnd, 1);

    send_am_and_flush(m_e1, wnd);

    m_e2->destroy_ep(0);
    ASSERT_TRUE(ucs_arbiter_is_empty(&rc_iface(m_e2)->tx.arbiter));
}

/* Check that user callback passed to uct_ep_pending_purge is not
 * invoked for FC grant message */
UCS_TEST_SKIP_COND_P(test_rc_flow_control, pending_purge,
                     !check_caps(UCT_IFACE_FLAG_AM_BCOPY))
{
    test_pending_purge(2, 5);
}

/* Check that the peer still gets the FC grant when the pending FC grant
 * message is purged */
UCS_TEST_SKIP_COND_P(test_rc_flow_control, pending_purge_grant,
                     !check_caps(UCT_IFACE_FLAG_AM_BCOPY))
{
    int wnd = 2;

    disable_entity(m_e2);
    set_fc_attributes(m_e1, true, wnd, wnd, 1);

    send_am_and_flush(m_e1, wnd);
    send_am_messages(m_e1, 1, UCS_ERR_NO_RESOURCE);

    uct_ep_pending_purge(m_e2->ep(0), NULL, NULL);
    enable_entity(m_e2);

    send_am_messages(m_e2, 1, UCS_OK);
    validate_grant(m_e1);
    send_am_messages(m_e1, 1, UCS_OK);
}

UCS_TEST_SKIP_COND_P(test_rc_flow_control, pending_grant,
                     !check_caps(UCT_IFACE_FLAG_AM_BCOPY))
{
    test_pending_grant(5);
}

UCS_TEST_SKIP_COND_P(test_rc_flow_control, fc_disabled_flush,
                     !check_caps(UCT_IFACE_FLAG_AM_BCOPY))
{
    test_flush_fc_disabled();
}

UCT_INSTANTIATE_RC_TEST_CASE(test_rc_flow_control)


#ifdef ENABLE_STATS

void test_rc_flow_control_stats::test_general(int wnd, int soft_thresh,
                                              int hard_thresh)
{
    uint64_t v;

    set_fc_attributes(m_e1, true, wnd, soft_thresh, hard_thresh);

    send_am_messages(m_e1, wnd, UCS_OK);
    send_am_messages(m_e1, 1, UCS_ERR_NO_RESOURCE);

    v = UCS_STATS_GET_COUNTER(get_fc_ptr(m_e1)->stats, UCT_RC_FC_STAT_NO_CRED);
    EXPECT_EQ(1ul, v);

    validate_grant(m_e1);
    send_am_messages(m_e1, 1, UCS_OK);

    v = UCS_STATS_GET_COUNTER(get_fc_ptr(m_e1)->stats, UCT_RC_FC_STAT_TX_HARD_REQ);
    EXPECT_EQ(1ul, v);

    v = UCS_STATS_GET_COUNTER(get_fc_ptr(m_e1)->stats, UCT_RC_FC_STAT_RX_PURE_GRANT);
    EXPECT_EQ(1ul, v);
    flush();
}


UCS_TEST_SKIP_COND_P(test_rc_flow_control_stats, general,
                     !check_caps(UCT_IFACE_FLAG_AM_BCOPY))
{
    test_general(5, 2, 1);
}

UCS_TEST_SKIP_COND_P(test_rc_flow_control_stats, soft_request,
                     !check_caps(UCT_IFACE_FLAG_AM_BCOPY))
{
    uint64_t v;
    int wnd = 8;
    int s_thresh = 4;
    int h_thresh = 1;

    set_fc_attributes(m_e1, true, wnd, s_thresh, h_thresh);
    send_am_and_flush(m_e1, wnd - (s_thresh - 1));

    v = UCS_STATS_GET_COUNTER(get_fc_ptr(m_e1)->stats, UCT_RC_FC_STAT_TX_SOFT_REQ);
    EXPECT_EQ(1ul, v);
    v = UCS_STATS_GET_COUNTER(get_fc_ptr(m_e2)->stats, UCT_RC_FC_STAT_RX_SOFT_REQ);
    EXPECT_EQ(1ul, v);

    send_am_and_flush(m_e2, wnd - (s_thresh - 1));
    v = UCS_STATS_GET_COUNTER(get_fc_ptr(m_e1)->stats, UCT_RC_FC_STAT_RX_GRANT);
    EXPECT_EQ(1ul, v);
    v = UCS_STATS_GET_COUNTER(get_fc_ptr(m_e2)->stats, UCT_RC_FC_STAT_TX_GRANT);
    EXPECT_EQ(1ul, v);
}

/* The grant for the soft request is piggy-backed before the receiver gets the
 * hard request of the same window, so no pure grant must follow */
UCS_TEST_SKIP_COND_P(test_rc_flow_control_stats, hard_request_after_grant,
                     !check_caps(UCT_IFACE_FLAG_AM_BCOPY))
{
    uint64_t v;
    int wnd      = 8;
    int s_thresh = 4;
    int h_thresh = 2;

    set_fc_attributes(m_e1, true, wnd, s_thresh, h_thresh);
    send_am_and_flush(m_e1, wnd - (s_thresh - 1));

    /* m_e1 must not receive the grant before it sends the hard request */
    send_am_messages(m_e2, 1, UCS_OK);

    m_am_rx_count = 0;
    send_am_messages(m_e1, s_thresh - 2, UCS_OK);
    send_am_messages(m_e1, 1, UCS_OK, FLUSH_AM_ID);
    send_am_messages(m_e1, 1, UCS_ERR_NO_RESOURCE);
    wait_for_cond([]() { return m_am_rx_count > 0; },
                  [this]() { m_e2->progress(); });
    ASSERT_EQ(1u, m_am_rx_count);

    v = UCS_STATS_GET_COUNTER(get_fc_ptr(m_e2)->stats,
                              UCT_RC_FC_STAT_RX_HARD_REQ);
    EXPECT_EQ(1ul, v);
    v = UCS_STATS_GET_COUNTER(get_fc_ptr(m_e2)->stats,
                              UCT_RC_FC_STAT_TX_PURE_GRANT);
    EXPECT_EQ(0ul, v);

    validate_grant(m_e1);
    send_am_messages(m_e1, 1, UCS_OK);

    v = UCS_STATS_GET_COUNTER(get_fc_ptr(m_e1)->stats, UCT_RC_FC_STAT_RX_GRANT);
    EXPECT_EQ(1ul, v);
    v = UCS_STATS_GET_COUNTER(get_fc_ptr(m_e1)->stats,
                              UCT_RC_FC_STAT_RX_PURE_GRANT);
    EXPECT_EQ(0ul, v);
    flush();
}

/* The pure grant answers both requests of the window, so the next AM from the
 * receiver must not carry another grant */
UCS_TEST_SKIP_COND_P(test_rc_flow_control_stats, pure_grant_answers_soft,
                     !check_caps(UCT_IFACE_FLAG_AM_BCOPY))
{
    uint64_t v;
    int wnd      = 8;
    int s_thresh = 4;
    int h_thresh = 2;

    set_fc_attributes(m_e1, true, wnd, s_thresh, h_thresh);
    send_am_and_flush(m_e1, wnd);
    validate_grant(m_e1);

    v = UCS_STATS_GET_COUNTER(get_fc_ptr(m_e2)->stats,
                              UCT_RC_FC_STAT_RX_SOFT_REQ);
    EXPECT_EQ(1ul, v);
    v = UCS_STATS_GET_COUNTER(get_fc_ptr(m_e2)->stats,
                              UCT_RC_FC_STAT_TX_PURE_GRANT);
    EXPECT_EQ(1ul, v);

    send_am_and_flush(m_e2, 1);

    v = UCS_STATS_GET_COUNTER(get_fc_ptr(m_e2)->stats, UCT_RC_FC_STAT_TX_GRANT);
    EXPECT_EQ(0ul, v);
    v = UCS_STATS_GET_COUNTER(get_fc_ptr(m_e1)->stats, UCT_RC_FC_STAT_RX_GRANT);
    EXPECT_EQ(1ul, v);
}

UCT_INSTANTIATE_RC_TEST_CASE(test_rc_flow_control_stats)

#endif

#ifdef HAVE_MLX5_DV
class test_gga_fence_flags : public uct_test {
protected:
    void init()
    {
        uct_test::init();

        m_entity = uct_test::create_entity(0);
        m_entities.push_back(m_entity);
    }

    void cleanup()
    {
        m_iface.reset();
        uct_test::cleanup();
    }

    ucs_status_t open_iface(uct_ib_mlx5_dp_ordering_t dp_ordering,
                            bool relaxed_order, bool pci_atomics)
    {
        uct_ib_mlx5_md_t *md = ucs_derived_of(m_entity->md(), uct_ib_mlx5_md_t);
        uct_ib_device_t *dev      = &md->super.dev;
        uint8_t saved_dp_ordering = md->dp_ordering_cap_devx.rc;
        uint8_t saved_pci_fadd    = dev->pci_fadd_arg_sizes;
        uint8_t saved_pci_cswap   = dev->pci_cswap_arg_sizes;
        uint64_t saved_relaxed_order_mem_types =
                md->super.relaxed_order_mem_types;
        uct_iface_h tl_iface      = NULL;
        ucs_status_t status;

        m_iface.reset();
        md->dp_ordering_cap_devx.rc = dp_ordering;
        md->super.relaxed_order_mem_types =
                relaxed_order ? UCS_BIT(UCS_MEMORY_TYPE_HOST) : 0;
        dev->pci_fadd_arg_sizes     = pci_atomics ? sizeof(uint64_t) : 0;
        dev->pci_cswap_arg_sizes    = pci_atomics ? sizeof(uint64_t) : 0;

        status = uct_iface_open(m_entity->md(), m_entity->worker(),
                                &m_entity->iface_params(), m_iface_config,
                                &tl_iface);

        dev->pci_cswap_arg_sizes    = saved_pci_cswap;
        dev->pci_fadd_arg_sizes     = saved_pci_fadd;
        md->super.relaxed_order_mem_types =
                saved_relaxed_order_mem_types;
        md->dp_ordering_cap_devx.rc = saved_dp_ordering;

        if (status == UCS_OK) {
            m_iface.reset(tl_iface, uct_iface_close);
        }

        return status;
    }

    uct_rc_mlx5_iface_common_t *rc_iface()
    {
        return ucs_derived_of(m_iface.get(), uct_rc_mlx5_iface_common_t);
    }

    void
    check_enabled(uct_ib_mlx5_dp_ordering_t dp_ordering, uint8_t get_fence_flag)
    {
        EXPECT_EQ(dp_ordering, rc_iface()->config.dp_ordering_devx);
        EXPECT_NE(UCT_RC_FENCE_MODE_NONE, rc_iface()->super.config.fence_mode);
        EXPECT_EQ(UCT_IB_MLX5_WQE_CTRL_FLAG_STRONG_ORDER,
                  rc_iface()->config.put_fence_flag);
        EXPECT_EQ(get_fence_flag, rc_iface()->config.atomic_fence_flag);
    }

    void check_disabled(uct_ib_mlx5_dp_ordering_t dp_ordering)
    {
        EXPECT_EQ(dp_ordering, rc_iface()->config.dp_ordering_devx);
        EXPECT_EQ(UCT_RC_FENCE_MODE_NONE, rc_iface()->super.config.fence_mode);
        EXPECT_EQ(0, rc_iface()->config.put_fence_flag);
        EXPECT_EQ(0, rc_iface()->config.atomic_fence_flag);
    }

private:
    entity *m_entity = NULL;
    ucs::handle<uct_iface_h> m_iface;
};

UCS_TEST_P(test_gga_fence_flags, auto_ibta, "GGA_MLX5_AR_ENABLE=auto",
           "GGA_MLX5_FENCE=auto")
{
    ASSERT_UCS_OK(open_iface(UCT_IB_MLX5_DP_ORDERING_IBTA, false, false));
    check_enabled(UCT_IB_MLX5_DP_ORDERING_IBTA,
                  UCT_IB_MLX5_WQE_CTRL_FLAG_FENCE);
}

UCS_TEST_P(test_gga_fence_flags, weak_ibta, "GGA_MLX5_AR_ENABLE=auto",
           "GGA_MLX5_FENCE=weak")
{
    ASSERT_UCS_OK(open_iface(UCT_IB_MLX5_DP_ORDERING_IBTA, false, false));
    check_enabled(UCT_IB_MLX5_DP_ORDERING_IBTA,
                  UCT_IB_MLX5_WQE_CTRL_FLAG_FENCE);
}

UCS_TEST_P(test_gga_fence_flags, none_ibta, "GGA_MLX5_AR_ENABLE=auto",
           "GGA_MLX5_FENCE=none")
{
    ASSERT_UCS_OK(open_iface(UCT_IB_MLX5_DP_ORDERING_IBTA, false, false));
    check_disabled(UCT_IB_MLX5_DP_ORDERING_IBTA);
}

UCS_TEST_P(test_gga_fence_flags, auto_ooo, "GGA_MLX5_AR_ENABLE=auto",
           "GGA_MLX5_FENCE=auto")
{
    ASSERT_UCS_OK(open_iface(UCT_IB_MLX5_DP_ORDERING_OOO_RW, false, false));
    check_enabled(UCT_IB_MLX5_DP_ORDERING_OOO_RW,
                  UCT_IB_MLX5_WQE_CTRL_FLAG_STRONG_ORDER);
}

UCS_TEST_P(test_gga_fence_flags, none_ooo, "GGA_MLX5_AR_ENABLE=auto",
           "GGA_MLX5_FENCE=none")
{
    ASSERT_UCS_OK(open_iface(UCT_IB_MLX5_DP_ORDERING_OOO_RW, false, false));
    check_disabled(UCT_IB_MLX5_DP_ORDERING_OOO_RW);
}

UCS_TEST_P(test_gga_fence_flags, auto_relaxed_order, "GGA_MLX5_AR_ENABLE=auto",
           "GGA_MLX5_FENCE=auto")
{
    ASSERT_UCS_OK(open_iface(UCT_IB_MLX5_DP_ORDERING_IBTA, true, false));
    check_enabled(UCT_IB_MLX5_DP_ORDERING_IBTA,
                  UCT_IB_MLX5_WQE_CTRL_FLAG_FENCE);
}

UCS_TEST_P(test_gga_fence_flags, auto_pci_atomics, "GGA_MLX5_AR_ENABLE=auto",
           "GGA_MLX5_FENCE=auto")
{
    ASSERT_UCS_OK(open_iface(UCT_IB_MLX5_DP_ORDERING_IBTA, false, true));
    check_enabled(UCT_IB_MLX5_DP_ORDERING_IBTA,
                  UCT_IB_MLX5_WQE_CTRL_FLAG_FENCE);
}

_UCT_INSTANTIATE_TEST_CASE(test_gga_fence_flags, gga_mlx5)
#endif

test_uct_iface_attrs::attr_map_t test_rc_iface_attrs::get_num_iov() {
    if (has_transport("rc_mlx5") || has_transport("gga_mlx5")) {
        return get_num_iov_mlx5_common(0ul);
    } else {
        EXPECT_TRUE(has_transport("rc_verbs"));
        m_e->connect(0, *m_e, 0);
        uct_rc_verbs_ep_t *ep = ucs_derived_of(m_e->ep(0), uct_rc_verbs_ep_t);
        uint32_t max_sge = 0; // for gcc 10 -Og
        ASSERT_UCS_OK(uct_ib_qp_max_send_sge(ep->qp, &max_sge));

        attr_map_t iov_map;
        iov_map["put"] = iov_map["get"] = max_sge;
        iov_map["am"]  = max_sge - 1; // 1 iov reserved for am header
        return iov_map;
    }
}

test_uct_iface_attrs::attr_map_t
test_rc_iface_attrs::get_num_iov_mlx5_common(size_t av_size)
{
    attr_map_t iov_map;

#ifdef HAVE_MLX5_DV
    size_t rma_iov = has_transport("gga_mlx5") ? 1 :
                     // For RMA iovs can use all WQE space, remaining from
                     // control and remote address segments (and AV if relevant)
                     (UCT_IB_MLX5_MAX_SEND_WQE_SIZE -
                      (sizeof(struct mlx5_wqe_raddr_seg) +
                       sizeof(struct mlx5_wqe_ctrl_seg) + av_size)) /
                     sizeof(struct mlx5_wqe_data_seg);

    iov_map["put"] = iov_map["get"] = rma_iov;

    // For am zcopy just small constant number of iovs is allowed
    // (to preserve some inline space for AM zcopy header)
    iov_map["am"]  = UCT_IB_MLX5_AM_ZCOPY_MAX_IOV;

#if IBV_HW_TM
    if (UCT_RC_MLX5_TM_ENABLED(ucs_derived_of(m_e->iface(),
                                              uct_rc_mlx5_iface_common_t))) {
        // For TAG eager zcopy iovs can use all WQE space, remaining from control
        // segment, TMH header (+ inline data segment) and AV (if relevant)
        iov_map["tag"] = (UCT_IB_MLX5_MAX_SEND_WQE_SIZE -
                          (sizeof(struct mlx5_wqe_ctrl_seg) +
                           sizeof(struct mlx5_wqe_inl_data_seg) +
                           sizeof(struct ibv_tmh) + av_size)) /
                         sizeof(struct mlx5_wqe_data_seg);
    }
#endif // IBV_HW_TM
#endif // HAVE_MLX5_DV

    return iov_map;
}

UCS_TEST_P(test_rc_iface_attrs, iface_attrs)
{
    basic_iov_test();
}

UCT_INSTANTIATE_RC_TEST_CASE(test_rc_iface_attrs)

class test_rc_keepalive : public test_uct_peer_failure {
public:
    uct_rc_iface_t* rc_iface(entity *e) {
        return ucs_derived_of(e->iface(), uct_rc_iface_t);
    }

    virtual void disable_entity(entity *e) {
        rc_iface(e)->tx.cq_available = 0;
    }

    virtual void enable_entity(entity *e, unsigned cq_num = 128) {
        rc_iface(e)->tx.cq_available = cq_num;
    }

    virtual void inject_error(unsigned idx = 0) override
    {
        kill_receiver(idx);
    }
};

/* this test is quite tricky: it emulates missing iface resources
 * to force keepalive operation push into arbiter. after this
 * iface resources are restored, peer is killed and initiated processing
 * of arbiter operations.
 * we can't just call progress to initiate arbiter because there is
 * no completions, and we can't initiate completion by any operation
 * because it will produce failure (even in case if keepalive is not
 * called and test will pass even in case if keepalive doesn't work).
 */
UCS_TEST_SKIP_COND_P(test_rc_keepalive, pending,
                     !check_caps(UCT_IFACE_FLAG_EP_CHECK))
{
    ucs_status_t status;

    scoped_log_handler slh(wrap_errors_logger);
    flush();
    /* ensure that everything works as expected */
    EXPECT_EQ(0, m_err_count);

    /* regular ep_check operation should be completed successfully */
    status = uct_ep_check(ep0(), 0, NULL);
    ASSERT_UCS_OK(status);
    flush();
    EXPECT_EQ(0, m_err_count);

    /* emulate for lack of iface resources. after this all
     * send/keepalive/etc operations will not be processed */
    disable_entity(m_sender);

    /* try to send keepalive message: there are TX resources, but not CQ
     * resources. keepalive operation should be posted to pending queue */
    status = uct_ep_check(ep0(), 0, NULL);
    ASSERT_UCS_OK(status);

    inject_error();

    enable_entity(m_sender);

    /* initiate processing of pending operations: scheduled keepalive
     * operation should be processed & failed because peer is killed */
    ucs_arbiter_dispatch(&rc_iface(m_sender)->tx.arbiter, 1,
                         uct_rc_ep_process_pending, NULL);

    wait_for_flag(&m_err_count);
    EXPECT_EQ(1, m_err_count);
}

UCT_INSTANTIATE_RC_TEST_CASE(test_rc_keepalive)


#ifdef HAVE_MLX5_DV

class test_rc_mlx5 : public test_rc {
};

UCS_TEST_P(test_rc_mlx5, ep_activate) {
    struct ext_state {
        unsigned init = 0;
        unsigned cleanup = 0;
    } state;
    uct_rc_mlx5_ext_ops_t ops = {};
    std::unique_ptr<entity> e(create_entity(0));
    auto *iface = ucs_derived_of(e->iface(), uct_rc_mlx5_iface_common_t);

    if (iface->ext_ops != nullptr) {
        UCS_TEST_SKIP_R("an external provider is already attached");
    }

    ops.ep_init    = [](uct_ep_h ep, void *arg, void **ctx_p) {
        auto *state = static_cast<ext_state*>(arg);

        ++state->init;
        if (state->init == 1) {
            return UCS_ERR_IO_ERROR;
        }

        *ctx_p = (state->init == 2) ? nullptr : state;
        return UCS_OK;
    };
    ops.ep_cleanup = [](void *arg) { ++static_cast<ext_state*>(arg)->cleanup; };
    e->create_ep(0);
    iface->ext_ops = &ops;
    iface->ext_ctx = &state;
    {
        scoped_log_handler slh(wrap_errors_logger);
        EXPECT_EQ(UCS_ERR_NOT_CONNECTED, uct_ep_activate(e->ep(0)));
    }
    EXPECT_EQ(0u, state.init);
    EXPECT_EQ(0u, state.cleanup);
    e->connect_p2p_ep(e->ep(0), m_e2->ep(0));
    e->destroy_ep(0);
    EXPECT_EQ(0u, state.init);
    EXPECT_EQ(0u, state.cleanup);

    iface->ext_ops = nullptr;
    e->create_ep(0);
    iface->ext_ops = &ops;
    e->connect_p2p_ep(e->ep(0), m_e2->ep(0));
    EXPECT_EQ(UCS_ERR_IO_ERROR, uct_ep_activate(e->ep(0)));
    EXPECT_EQ(1u, state.init);
    EXPECT_EQ(0u, state.cleanup);
    {
        scoped_log_handler slh(wrap_errors_logger);
        EXPECT_EQ(UCS_ERR_INVALID_PARAM, uct_ep_activate(e->ep(0)));
    }
    EXPECT_EQ(2u, state.init);
    EXPECT_EQ(0u, state.cleanup);
    ASSERT_UCS_OK(uct_ep_activate(e->ep(0)));
    ASSERT_UCS_OK(uct_ep_activate(e->ep(0)));
    EXPECT_EQ(3u, state.init);
    EXPECT_EQ(0u, state.cleanup);
    e.reset();
    EXPECT_EQ(1u, state.cleanup);
}

UCS_TEST_P(test_rc_mlx5, peer_flush_mr)
{
    auto *ep   = ucs_derived_of(m_e1->ep(0), uct_rc_mlx5_base_ep_t);
    auto *peer = ucs_derived_of(m_e2->iface(), uct_rc_iface_t);

    EXPECT_EQ(uct_rc_iface_flush_rkey_enabled(peer),
              !!(ep->flags & UCT_RC_MLX5_EP_FLAG_PEER_FLUSH_MR_64K));
    EXPECT_FALSE(ep->flags & UCT_RC_MLX5_EP_FLAG_ERR_HANDLER_INPROGRESS);
}

UCS_TEST_P(test_rc_mlx5, bandwidth_fallback)
{
    auto *iface = ucs_derived_of(m_e1->iface(),
                                 uct_rc_mlx5_iface_common_t);
    uct_perf_attr_t perf_attr = {};
    uct_ep_attr_t attr        = {};
    ucs::handle<uct_rc_mlx5_iface_common_t*, const uct_rc_mlx5_ext_ops_t*>
            restore(iface, [](uct_rc_mlx5_iface_common_t *iface,
                              const uct_rc_mlx5_ext_ops_t *ops) {
                iface->ext_ops = ops;
            }, iface->ext_ops);

    iface->ext_ops       = NULL;
    perf_attr.field_mask = UCT_PERF_ATTR_FIELD_PATH_BANDWIDTH;
    attr.field_mask      = UCT_EP_ATTR_FIELD_BANDWIDTH;
    ASSERT_UCS_OK(uct_iface_estimate_perf(m_e1->iface(), &perf_attr));
    ASSERT_UCS_OK(uct_ep_query(m_e1->ep(0), &attr));
    EXPECT_DOUBLE_EQ(perf_attr.path_bandwidth.dedicated,
                     attr.bandwidth.dedicated);
    EXPECT_DOUBLE_EQ(perf_attr.path_bandwidth.shared, attr.bandwidth.shared);
}

UCS_TEST_P(test_rc_mlx5, ep_event_handler)
{
    auto *iface = ucs_derived_of(m_e1->iface(), uct_base_iface_t);
    uct_iface_set_ep_event_params_t params = {};
    uct_ep_h notified_ep                   = NULL;
    ucs::handle<uct_iface_h> handler(m_e1->iface(), [](uct_iface_h iface) {
        uct_iface_set_ep_event_params_t params = {};

        params.field_mask = UCT_IFACE_SET_EP_EVENT_PARAM_FIELD_CB;
        EXPECT_UCS_OK(uct_iface_set_ep_event_handler(iface, &params));
    });

    params.field_mask = UCT_IFACE_SET_EP_EVENT_PARAM_FIELD_CB |
                        UCT_IFACE_SET_EP_EVENT_PARAM_FIELD_ARG;
    params.cb = [](void *arg, uct_ep_h ep, unsigned events) {
        EXPECT_EQ(UCT_EP_EVENT_PATH_SPEED_CHANGE, events);
        *static_cast<uct_ep_h*>(arg) = ep;
    };
    params.arg = &notified_ep;
    ASSERT_UCS_OK(uct_iface_set_ep_event_handler(m_e1->iface(), &params));
    ASSERT_EQ(params.cb, iface->ep_event_cb);
    iface->ep_event_cb(iface->ep_event_arg, m_e1->ep(0),
                       UCT_EP_EVENT_PATH_SPEED_CHANGE);
    EXPECT_EQ(m_e1->ep(0), notified_ep);

    params.field_mask = UCT_IFACE_SET_EP_EVENT_PARAM_FIELD_CB;
    params.cb         = NULL;
    ASSERT_UCS_OK(uct_iface_set_ep_event_handler(m_e1->iface(), &params));
    EXPECT_EQ(nullptr, iface->ep_event_cb);
    EXPECT_EQ(nullptr, iface->ep_event_arg);
}

UCS_TEST_SKIP_COND_P(test_rc_mlx5, sgl_provider_caps,
                     !check_caps_v2(UCT_IFACE_FLAG_V2_PUT_SGL_ZCOPY))
{
    auto *iface = ucs_derived_of(m_e1->iface(), uct_rc_mlx5_iface_common_t);
    uct_rc_mlx5_ext_ops_t ops = {};
    ucs::handle<uct_rc_mlx5_iface_common_t*, const uct_rc_mlx5_ext_ops_t*>
            restore(iface, [](uct_rc_mlx5_iface_common_t *iface,
                              const uct_rc_mlx5_ext_ops_t *ops) {
                iface->ext_ops = ops;
            }, iface->ext_ops);

    iface->ext_ops = NULL;
    EXPECT_FALSE(m_e1->check_caps_v2(UCT_IFACE_FLAG_V2_PUT_SGL_STRIDED_ZCOPY));

    ops.ep_put_sgl_zcopy = [](void*, uct_ep_h, void* const*, const size_t*,
                              uct_mem_h const*, const uint64_t*,
                              uct_rkey_t const*, const size_t*, const size_t*,
                              size_t, uct_completion_t*) {
        return UCS_ERR_UNSUPPORTED;
    };
    iface->ext_ops = &ops;
    EXPECT_TRUE(m_e1->check_caps_v2(UCT_IFACE_FLAG_V2_PUT_SGL_STRIDED_ZCOPY));
    EXPECT_FALSE(m_e1->check_caps_v2(UCT_IFACE_FLAG_V2_GET_SGL_STRIDED_ZCOPY));
}

_UCT_INSTANTIATE_TEST_CASE(test_rc_mlx5, rc_mlx5)


class test_rc_mlx5_token_query : public test_rc {
protected:
    static constexpr uint32_t NUM_MESSAGES      = 10;
    static constexpr size_t   NUM_SGL_ELEMENTS  = 4;
    static constexpr size_t   SGL_BUFFER_LENGTH = 1024;

    static ucs_status_t am_handler(void *arg, void*, size_t, unsigned)
    {
        uint32_t *rx_count = static_cast<uint32_t*>(arg);

        ++*rx_count;
        return UCS_OK;
    }

    static void query_tx_token(uct_ep_h ep, uct_rc_mlx5_tx_token_t *tx_token)
    {
        uct_ep_attr_t attr = {};

        attr.field_mask = UCT_EP_ATTR_FIELD_TX_TOKEN;
        attr.tx_token   = tx_token;
        ASSERT_UCS_OK(uct_ep_query(ep, &attr));
    }

    static void query_rx_token(uct_iface_h iface,
                               const uct_rc_mlx5_tx_token_t *tx_token,
                               uct_rc_mlx5_rx_token_t *rx_token)
    {
        uct_iface_attr_v2_t attr = {};

        attr.field_mask = UCT_IFACE_ATTR_FIELD_TX_TOKEN |
                          UCT_IFACE_ATTR_FIELD_RX_TOKEN;
        attr.tx_token   = tx_token;
        attr.rx_token   = rx_token;
        ASSERT_UCS_OK(uct_iface_query_v2(iface, &attr));
    }

    size_t max_put_sgl_zcopy_count()
    {
        uct_iface_attr_v2_t attr = {};

        attr.field_mask = UCT_IFACE_ATTR_FIELD_MAX_PUT_SGL_ZCOPY_COUNT;
        ASSERT_UCS_OK(uct_iface_query_v2(m_e1->iface(), &attr));
        return attr.max_put_sgl_zcopy_count;
    }

    void verify_tokens(uint32_t expected_rx_token)
    {
        uct_rc_mlx5_tx_token_t tx_token = {};
        uct_rc_mlx5_rx_token_t rx_token = {};
        uct_rc_mlx5_base_ep_t *rx_ep;

        query_tx_token(m_e1->ep(0), &tx_token);
        query_rx_token(m_e2->iface(), &tx_token, &rx_token);

        rx_ep = ucs_derived_of(m_e2->ep(0), uct_rc_mlx5_base_ep_t);
        EXPECT_EQ(rx_ep->tx.wq.super.qp_num, be32toh(tx_token));
        EXPECT_EQ(expected_rx_token, be32toh(rx_token) & UCT_IB_MLX5_PSN_MASK);
    }
};

constexpr uint32_t test_rc_mlx5_token_query::NUM_MESSAGES;

UCS_TEST_SKIP_COND_P(test_rc_mlx5_token_query, am_short,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT) ||
                     !check_caps_v2(UCT_IFACE_FLAG_V2_QUERY_TOKEN))
{
    uint32_t rx_count = 0;
    ucs_status_t status;

    ASSERT_UCS_OK(uct_iface_set_am_handler(m_e2->iface(), 0, am_handler,
                                           &rx_count, 0));

    for (uint32_t i = 0; i < NUM_MESSAGES; ++i) {
        UCT_TEST_CALL_AND_TRY_AGAIN(uct_ep_am_short(m_e1->ep(0), 0, i, NULL, 0),
                                    status);
        ASSERT_UCS_OK(status);
    }

    wait_for_value(&rx_count, NUM_MESSAGES, true);

    verify_tokens(NUM_MESSAGES);
}

UCS_TEST_SKIP_COND_P(test_rc_mlx5_token_query, put_sgl_zcopy,
                     !check_caps(UCT_IFACE_FLAG_PUT_ZCOPY) ||
                     !check_caps_v2(UCT_IFACE_FLAG_V2_PUT_SGL_ZCOPY |
                                    UCT_IFACE_FLAG_V2_QUERY_TOKEN))
{
    if (max_put_sgl_zcopy_count() < NUM_SGL_ELEMENTS) {
        UCS_TEST_SKIP_R("max_put_sgl_zcopy_count is too small");
    }

    uct_rc_mlx5_base_ep_t *ep  = ucs_derived_of(m_e1->ep(0),
                                                uct_rc_mlx5_base_ep_t);
    const uct_iface_attr &attr = m_e1->iface_attr();
    size_t length = ucs_min(ucs_max(SGL_BUFFER_LENGTH, attr.cap.put.min_zcopy),
                            attr.cap.put.max_zcopy);
    mapped_buffer sendbuf(length, 0ul, *m_e1);
    mapped_buffer recvbuf(length, 0ul, *m_e2);
    uct_completion_t comp;
    ucs_status_t status;

    void *buffers[NUM_SGL_ELEMENTS]    = {sendbuf.ptr(), NULL,
                                          sendbuf.ptr(), NULL};
    size_t lengths[NUM_SGL_ELEMENTS]   = {length, 0, length, 0};
    uct_mem_h memhs[NUM_SGL_ELEMENTS]  = {sendbuf.memh(), UCT_MEM_HANDLE_NULL,
                                          sendbuf.memh(), UCT_MEM_HANDLE_NULL};
    uint64_t addrs[NUM_SGL_ELEMENTS]   = {recvbuf.addr(), recvbuf.addr(),
                                          recvbuf.addr(), recvbuf.addr()};
    uct_rkey_t rkeys[NUM_SGL_ELEMENTS] = {recvbuf.rkey(), recvbuf.rkey(),
                                          recvbuf.rkey(), recvbuf.rkey()};

    comp.func   = [](uct_completion_t*) {};
    comp.count  = NUM_MESSAGES;
    comp.status = UCS_OK;

    for (uint32_t i = 0; i < NUM_MESSAGES; ++i) {
        UCT_TEST_CALL_AND_TRY_AGAIN(
                uct_ep_put_sgl_zcopy(m_e1->ep(0), buffers, lengths, memhs,
                                     addrs, rkeys, NULL, NULL,
                                     NUM_SGL_ELEMENTS, &comp),
                status);
        ASSERT_EQ(UCS_INPROGRESS, status);
    }

    wait_for_value(&comp.count, 0, true);

    verify_tokens(uct_ib_mlx5_txwq_get_next_wqe_psn(&ep->tx.wq));

    flush();
}

_UCT_INSTANTIATE_TEST_CASE(test_rc_mlx5_token_query, rc_mlx5)

class test_rc_srq : public test_rc {
public:
    test_rc_srq() : m_buf8b(NULL), m_buf8k(NULL)
    {
    }

    void init()
    {
        test_rc::init();

        m_buf8b = new mapped_buffer(8, 0x1, *m_e1);
        m_buf8k = new mapped_buffer(8 * UCS_KBYTE, 0x2, *m_e1);
    }

    void connect()
    {
        test_rc::connect();

        m_e1->connect(0, *m_e2, 0);
        m_e2->connect(0, *m_e1, 0);
        m_e1->connect(1, *m_e2, 1);
        m_e2->connect(1, *m_e1, 1);
    }

    bool send(int ep, void *buf)
    {
        ssize_t status;

        status = uct_ep_am_bcopy(m_e1->ep(ep), 0, mapped_buffer::pack, buf, 0);
        if (status == UCS_ERR_NO_RESOURCE) {
            short_progress_loop();
            return false;
        } else if (status < 0) {
            ASSERT_UCS_OK((ucs_status_t)status);
        }

        return true;
    }

    void test_reorder() {
        unsigned i = 0;
        ucs_time_t deadline = ucs::get_deadline();
        while ((i < 10000) && (ucs_get_time() < deadline)) {
            if (send(0, m_buf8k) && send(1, m_buf8b)) {
                i++;
            }
        }
    }

    void cleanup() {
        delete m_buf8b;
        delete m_buf8k;
        test_rc::cleanup();
    }

protected:
    mapped_buffer *m_buf8b, *m_buf8k;
};

UCS_TEST_SKIP_COND_P(test_rc_srq, reorder_list,
                     !check_caps(UCT_IFACE_FLAG_AM_BCOPY),
                     "RC_SRQ_TOPO?=list")
{
    test_reorder();
}

UCS_TEST_SKIP_COND_P(test_rc_srq, reorder_cyclic,
                     !check_caps(UCT_IFACE_FLAG_AM_BCOPY),
                     /* Disable DDP to allow cyclic SRQ */
                     "RC_MLX5_DDP_ENABLE?=n",
                     "DC_MLX5_DDP_ENABLE?=n",
                     "RC_SRQ_TOPO?=cyclic,cyclic_emulated")
{
    test_reorder();
}

UCT_INSTANTIATE_RC_DC_TEST_CASE(test_rc_srq);

#endif
