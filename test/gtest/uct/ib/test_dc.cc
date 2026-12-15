/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2020. ALL RIGHTS RESERVED.
* Copyright (C) UT-Battelle, LLC. 2016. ALL RIGHTS RESERVED.
* Copyright (C) ARM Ltd. 2016.All rights reserved.
* See file LICENSE for terms.
*/

#include "test_rc.h"

#include <common/test.h>
#include <uct/uct_test.h>

extern "C" {
#include <uct/api/uct.h>
#include <uct/ib/mlx5/dc/dc_mlx5.h>
#include <uct/ib/mlx5/dc/dc_mlx5_ep.h>
}


#define UCT_DC_INSTANTIATE_TEST_CASE(_test_case) \
    _UCT_INSTANTIATE_TEST_CASE(_test_case, dc_mlx5)


class test_dc : public test_rc {
public:
    virtual void init() {
        uct_test::init();

        m_e1 = uct_test::create_entity(0);
        m_entities.push_back(m_e1);

        m_e2 = uct_test::create_entity(0);
        m_entities.push_back(m_e2);

        uct_iface_set_am_handler(m_e1->iface(), 0, am_dummy_handler, NULL, 0);
        uct_iface_set_am_handler(m_e2->iface(), 0, am_dummy_handler, NULL, 0);
    }

    entity* create_rand_entity() {
        if (UCS_OK != uct_config_modify(m_iface_config, "DC_TX_POLICY", "rand")) {
            UCS_TEST_ABORT("Error: cannot enable random DCI policy");
        }
        entity *rand_e = uct_test::create_entity(0);
        m_entities.push_back(rand_e);
        return rand_e;
    }

    static uct_dc_mlx5_iface_t* dc_iface(entity *e) {
        return ucs_derived_of(e->iface(), uct_dc_mlx5_iface_t);
    }

    static uct_dc_mlx5_ep_t* dc_ep(entity *e, int idx) {
        return ucs_derived_of(e->ep(idx), uct_dc_mlx5_ep_t);
    }

    /* A utility for pending tests, shorten test time 
       by reducing dci QP resources */
    void set_first_dci_availability(uct_ep_h ep, int available = 8)
    {
        ucs_status_t status = uct_ep_am_short(ep, 0, 0, NULL, 0);
        EXPECT_UCS_OK(status);
        uct_dc_mlx5_iface_dci(dc_iface(m_e1), 0)->txqp.available = available;
        uct_dc_mlx5_ep_t *dc_mlx5_ep = ucs_derived_of(ep, uct_dc_mlx5_ep_t);
        EXPECT_EQ(dc_mlx5_ep, uct_dc_mlx5_iface_dci(dc_iface(m_e1), dc_mlx5_ep->dci)->ep);
    }

    virtual void cleanup() {
        uct_test::cleanup();
    }

    static int n_warnings;

    static ucs_log_func_rc_t
    log_ep_destroy(const char *file, unsigned line, const char *function,
                   ucs_log_level_t level,
                   const ucs_log_component_config_t *comp_conf,
                   const char *message, va_list ap)
    {
        if (level != UCS_LOG_LEVEL_WARN) {
            /* debug messages are ignored */
            return UCS_LOG_FUNC_RC_CONTINUE;
        }
        if (strcmp("ep (%p) is destroyed with %d outstanding ops", message) == 0) {
            n_warnings++;
        }
        return UCS_LOG_FUNC_RC_STOP;
    }

protected:
    static uint32_t m_am_rx_count;
    static int      m_purge_count;

    struct dcs_comp {
        uct_completion_t uct_comp;
        entity *e;
    } comp;

    static void uct_comp_cb(uct_completion_t *uct_comp)
    {
        struct dcs_comp *comp = (struct dcs_comp *)uct_comp;

        EXPECT_UCS_OK(uct_comp->status);

        comp->e->destroy_eps();
    }

    static ucs_status_t am_handler(void *arg, void *data, size_t length,
                                   unsigned flags)
    {
        ++m_am_rx_count;
        return UCS_OK;
    }

    static ucs_status_t am_dummy_handler(void *arg, void *data, size_t length,
                                         unsigned flags) {
        return UCS_OK;
    }

    struct dcs_pending {
        uct_pending_req_t uct_req;
        entity *e;
        int is_done;
    } preq;

    static ucs_status_t uct_pending_flush(uct_pending_req_t *uct_req)
    {
        struct dcs_pending *preq = (struct dcs_pending *)uct_req;
        ucs_status_t status;
        uct_dc_mlx5_ep_t *ep;

        ep = dc_ep(preq->e, 0);
        EXPECT_NE(UCT_DC_MLX5_EP_NO_DCI, ep->dci);

        status = uct_ep_flush(preq->e->ep(0), 0, NULL);
        if (status == UCS_OK) {
            preq->is_done = 1;
        }
        return status;
    }

    static ucs_status_t uct_pending_dummy(uct_pending_req_t *uct_req)
    {
        struct dcs_pending *preq = (struct dcs_pending *)uct_req;
        uct_dc_mlx5_ep_t *ep;

        ep = dc_ep(preq->e, 0);

        EXPECT_NE(UCT_DC_MLX5_EP_NO_DCI, ep->dci);

        /* simulate arbiter stop because lack of global resource
         * operation still stands on pending
         */
        preq->is_done = 1;
        return UCS_INPROGRESS;
    }

    static void purge_cb(uct_pending_req_t *uct_req, void *arg)
    {
        struct dcs_pending *preq = (struct dcs_pending *)uct_req;

        EXPECT_NE(UCT_DC_MLX5_EP_NO_DCI, dc_ep(preq->e, 0)->dci);
    }

    static void purge_count_cb(uct_pending_req_t *uct_req, void *arg)
    {
        ++m_purge_count;
    }

};

int test_dc::n_warnings         = 0;
int test_dc::m_purge_count      = 0;
uint32_t test_dc::m_am_rx_count = 0;


UCS_TEST_P(test_dc, fixed_dest, "DC_FULL_HANDSHAKE_LATENCY=1us")
{
    auto params = m_e1->iface_params();

    EXPECT_DOUBLE_EQ(1e-6, dc_iface(m_e1)->tx.fhs_latency);

    params.field_mask |= UCT_IFACE_PARAM_FIELD_PERF_HINTS;
    params.perf_hints  = UCT_IFACE_PERF_HINT_FIXED_DEST;

    entity *fixed = uct_test::create_entity(params);
    m_entities.push_back(fixed);
    EXPECT_DOUBLE_EQ(0.0, dc_iface(fixed)->tx.fhs_latency);
}

UCS_TEST_P(test_dc, relaxed_order_required_unreachable_without_flush_rkey,
           "IB_PCI_RELAXED_ORDERING=yes")
{
    ucs::typed_auto_buffer<uct_device_addr_t> dev_addr(
            m_e2->iface_attr().device_addr_len);
    ucs::typed_auto_buffer<uct_iface_addr_t> iface_addr(
            m_e2->iface_attr().iface_addr_len);
    uct_iface_is_reachable_params_t params = {
        .field_mask  = UCT_IFACE_IS_REACHABLE_FIELD_DEVICE_ADDR |
                       UCT_IFACE_IS_REACHABLE_FIELD_IFACE_ADDR,
        .device_addr = *dev_addr,
        .iface_addr  = *iface_addr
    };
    uct_dc_mlx5_iface_addr_t *dc_addr =
            reinterpret_cast<uct_dc_mlx5_iface_addr_t*>(*iface_addr);

    ASSERT_UCS_OK(uct_iface_get_device_address(m_e2->iface(), *dev_addr));
    ASSERT_UCS_OK(uct_iface_get_address(m_e2->iface(), *iface_addr));
    ASSERT_TRUE(dc_addr->flags & UCT_DC_MLX5_IFACE_ADDR_FLUSH_RKEY);
    EXPECT_TRUE(uct_iface_is_reachable_v2(m_e1->iface(), &params));

    dc_addr->flags &= ~UCT_DC_MLX5_IFACE_ADDR_FLUSH_RKEY;
    EXPECT_FALSE(uct_iface_is_reachable_v2(m_e1->iface(), &params));
}

UCS_TEST_P(test_dc, relaxed_order_required_hides_invalid_flush_rkey,
           "IB_PCI_RELAXED_ORDERING=yes")
{
    uct_ib_md_t *md = uct_ib_iface_md(&dc_iface(m_e1)->super.super.super);
    uint32_t flush_rkey = md->flush_rkey;
    uct_tl_resource_desc_t *tl_resources;
    unsigned num_tl_resources;
    ucs_status_t status;
    unsigned i;

    ASSERT_TRUE(md->relaxed_order_required);
    ASSERT_TRUE(uct_ib_md_is_flush_rkey_valid(flush_rkey));

    md->flush_rkey = UCT_IB_MD_INVALID_FLUSH_RKEY;
    status = uct_md_query_tl_resources(&md->super, &tl_resources,
                                       &num_tl_resources);
    md->flush_rkey = flush_rkey;
    ASSERT_UCS_OK(status);

    for (i = 0; i < num_tl_resources; ++i) {
        EXPECT_STRNE("dc_mlx5", tl_resources[i].tl_name);
    }

    uct_release_tl_resource_list(tl_resources);
}

UCS_TEST_P(test_dc, fence_am_short_consumed, "RC_FENCE=weak")
{
    uct_dc_mlx5_iface_t *iface = dc_iface(m_e1);
    uct_dc_mlx5_ep_t *ep;
    uct_dc_dci_t *dci;
    ucs_status_t status;
    ucs_time_t deadline;

    m_e1->connect_to_iface(0, *m_e2);
    ASSERT_UCS_OK(uct_ep_am_short(m_e1->ep(0), 0, 0, NULL, 0));

    ep = dc_ep(m_e1, 0);
    ASSERT_NE(UCT_DC_MLX5_EP_NO_DCI, ep->dci);
    dci = uct_dc_mlx5_iface_dci(iface, ep->dci);

    ASSERT_UCS_OK(uct_ep_fence(m_e1->ep(0), 0));
    if (ep->flags & UCT_DC_MLX5_EP_FLAG_FENCE_FLUSH) {
        EXPECT_NE(rc_iface(m_e1)->tx.fi.fence_beat, uct_dc_mlx5_ep_fence_state(ep)->fi.fence_beat);
    } else {
        EXPECT_NE(rc_iface(m_e1)->tx.fi.fence_beat, dci->txwq.fi.fence_beat);
    }

    status = uct_ep_am_short(m_e1->ep(0), 0, 0, NULL, 0);
    if (ep->flags & UCT_DC_MLX5_EP_FLAG_FENCE_FLUSH) {
        EXPECT_EQ(UCS_ERR_NO_RESOURCE, status);
        deadline = ucs::get_deadline(DEFAULT_TIMEOUT_SEC);
        while ((ep->flags & UCT_DC_MLX5_EP_FLAG_FENCE_PENDING) &&
               (ucs_get_time() < deadline)) {
            progress();
        }
        ASSERT_FALSE(ep->flags & UCT_DC_MLX5_EP_FLAG_FENCE_PENDING);
        ASSERT_UCS_OK(uct_ep_am_short(m_e1->ep(0), 0, 0, NULL, 0));
    } else {
        ASSERT_UCS_OK(status);
    }

    if (ep->flags & UCT_DC_MLX5_EP_FLAG_FENCE_FLUSH) {
        EXPECT_EQ(rc_iface(m_e1)->tx.fi.fence_beat, uct_dc_mlx5_ep_fence_state(ep)->fi.fence_beat);
    } else {
        EXPECT_EQ(rc_iface(m_e1)->tx.fi.fence_beat, dci->txwq.fi.fence_beat);
    }
}

UCS_TEST_P(test_dc, fence_flush_without_dci, "IB_PCI_RELAXED_ORDERING=yes")
{
    uct_dc_mlx5_ep_t *ep;
    ucs_time_t deadline;

    m_e1->connect_to_iface(0, *m_e2);
    ep = dc_ep(m_e1, 0);
    ASSERT_TRUE(ep->flags & UCT_DC_MLX5_EP_FLAG_FENCE_FLUSH);
    ASSERT_EQ(UCT_DC_MLX5_EP_NO_DCI, ep->dci);
    ASSERT_EQ(UCT_RC_FENCE_MODE_WEAK, rc_iface(m_e1)->config.fence_mode);

    ep->flags |= UCT_DC_MLX5_EP_FLAG_FLUSH_REMOTE;
    ASSERT_UCS_OK(uct_ep_fence(m_e1->ep(0), 0));
    EXPECT_NE(rc_iface(m_e1)->tx.fi.fence_beat, uct_dc_mlx5_ep_fence_state(ep)->fi.fence_beat);
    EXPECT_EQ(UCS_ERR_NO_RESOURCE,
              uct_ep_flush(m_e1->ep(0), UCT_FLUSH_FLAG_REMOTE, NULL));
    EXPECT_FALSE(ep->flags & UCT_DC_MLX5_EP_FLAG_FLUSH_REMOTE);

    ASSERT_NE(UCT_DC_MLX5_EP_NO_DCI, ep->dci);
    deadline = ucs::get_deadline(DEFAULT_TIMEOUT_SEC);
    while ((ep->flags & UCT_DC_MLX5_EP_FLAG_FENCE_PENDING) &&
           (ucs_get_time() < deadline)) {
        progress();
    }

    ASSERT_FALSE(ep->flags & UCT_DC_MLX5_EP_FLAG_FENCE_PENDING);
    ASSERT_UCS_OK(uct_ep_flush(m_e1->ep(0), UCT_FLUSH_FLAG_REMOTE, NULL));
}

UCS_TEST_P(test_dc, fence_flush_hybrid_ep_destroy,
           "IB_PCI_RELAXED_ORDERING=yes", "DC_TX_POLICY=dcs_hybrid",
           "RC_FENCE=weak")
{
    uct_dc_mlx5_iface_t *iface = dc_iface(m_e1);
    uct_dc_mlx5_ep_t *ep;
    uct_dc_dci_t *dci;
    uct_rc_iface_send_op_t *op;
    ucs_time_t deadline;

    if (!uct_dc_mlx5_iface_is_hybrid(iface)) {
        UCS_TEST_SKIP_R("hybrid DCI policy is not available");
    }

    m_e1->connect_to_iface(0, *m_e2);
    ep = dc_ep(m_e1, 0);
    ASSERT_TRUE(ep->flags & UCT_DC_MLX5_EP_FLAG_FENCE_FLUSH);
    ASSERT_EQ(UCT_DC_MLX5_EP_NO_DCI, ep->dci);

    /* Avoid relying on another endpoint holding a software DCI long enough to
     * force this endpoint to use the shared hardware DCI. */
    ASSERT_UCS_OK(uct_dc_mlx5_set_ep_to_hw_dcs(iface, ep));
    ASSERT_EQ(UCT_DC_MLX5_HW_DCI_INDEX, ep->dci);

    ASSERT_UCS_OK(uct_iface_fence(m_e1->iface(), 0));
    EXPECT_EQ(UCS_ERR_NO_RESOURCE, uct_ep_am_short(m_e1->ep(0), 0, 0, NULL, 0));

    dci = uct_dc_mlx5_iface_dci(iface, ep->dci);
    ASSERT_TRUE(ep->flags & UCT_DC_MLX5_EP_FLAG_FENCE_PENDING);
    ASSERT_FALSE(ucs_queue_is_empty(&dci->txqp.outstanding));
    op = ucs_queue_head_elem_non_empty(&dci->txqp.outstanding,
                                       uct_rc_iface_send_op_t, queue);
    ASSERT_EQ((uct_ep_h)ep, op->ep);
    m_e1->destroy_eps();
    EXPECT_EQ(nullptr, op->ep);

    deadline = ucs::get_deadline(DEFAULT_TIMEOUT_SEC);
    while (!ucs_queue_is_empty(&dci->txqp.outstanding) &&
           (ucs_get_time() < deadline)) {
        progress();
    }
    EXPECT_TRUE(ucs_queue_is_empty(&dci->txqp.outstanding));
}

UCS_TEST_P(test_dc, fence_flush_shared_dci_parallel,
           "IB_PCI_RELAXED_ORDERING=yes", "DC_TX_POLICY=rand", "DC_NUM_DCI=1")
{
    uct_dc_mlx5_ep_t *ep1;
    uct_dc_mlx5_ep_t *ep2;
    ucs_time_t deadline;

    m_e1->connect_to_iface(0, *m_e2);
    m_e1->connect_to_iface(1, *m_e2);
    ep1 = dc_ep(m_e1, 0);
    ep2 = dc_ep(m_e1, 1);

    ASSERT_EQ(ep1->dci, ep2->dci);
    ASSERT_TRUE(ep1->flags & UCT_DC_MLX5_EP_FLAG_FENCE_FLUSH);
    ASSERT_TRUE(ep2->flags & UCT_DC_MLX5_EP_FLAG_FENCE_FLUSH);

    ASSERT_UCS_OK(uct_iface_fence(m_e1->iface(), 0));
    EXPECT_EQ(UCS_ERR_NO_RESOURCE, uct_ep_am_short(m_e1->ep(0), 0, 0, NULL, 0));
    ASSERT_TRUE(ep1->flags & UCT_DC_MLX5_EP_FLAG_FENCE_PENDING);
    EXPECT_EQ(UCS_ERR_NO_RESOURCE, uct_ep_am_short(m_e1->ep(1), 0, 0, NULL, 0));
    ASSERT_TRUE(ep2->flags & UCT_DC_MLX5_EP_FLAG_FENCE_PENDING);

    deadline = ucs::get_deadline(DEFAULT_TIMEOUT_SEC);
    while (((ep1->flags | ep2->flags) & UCT_DC_MLX5_EP_FLAG_FENCE_PENDING) &&
           (ucs_get_time() < deadline)) {
        progress();
    }

    ASSERT_FALSE(ep1->flags & UCT_DC_MLX5_EP_FLAG_FENCE_PENDING);
    ASSERT_FALSE(ep2->flags & UCT_DC_MLX5_EP_FLAG_FENCE_PENDING);
    ASSERT_UCS_OK(uct_ep_am_short(m_e1->ep(0), 0, 0, NULL, 0));
    ASSERT_UCS_OK(uct_ep_am_short(m_e1->ep(1), 0, 0, NULL, 0));
}

UCS_TEST_P(test_dc, dcs_single) {
    ucs_status_t status;
    uct_dc_mlx5_ep_t *ep;
    uct_dc_mlx5_iface_t *iface;
    uct_dci_index_t first_sw_dci;

    m_e1->connect_to_iface(0, *m_e2);
    ep = dc_ep(m_e1, 0);
    iface = dc_iface(m_e1);
    first_sw_dci = uct_dc_mlx5_iface_is_hybrid(dc_iface(m_e1)) ?
                           (UCT_DC_MLX5_HW_DCI_INDEX + 1) :
                           0;

    EXPECT_EQ(UCT_DC_MLX5_EP_NO_DCI, ep->dci);
    status = uct_ep_fence(m_e1->ep(0), 0);
    EXPECT_UCS_OK(status);
    status = uct_ep_am_short(m_e1->ep(0), 0, 0, NULL, 0);
    EXPECT_UCS_OK(status);
    /* dci 0 must be assigned to the ep */
    EXPECT_EQ(ucs_array_elem(&iface->tx.dci_pool[0].stack, 0), ep->dci);
    EXPECT_EQ(1, iface->tx.dci_pool[0].stack_top);
    EXPECT_EQ(ep, uct_dc_mlx5_iface_dci(iface, ep->dci)->ep);

    flush();

    /* after the flush dci must be released */
    EXPECT_EQ(UCT_DC_MLX5_EP_NO_DCI, ep->dci);
    EXPECT_EQ(0, iface->tx.dci_pool[0].stack_top);
    EXPECT_EQ(first_sw_dci, ucs_array_elem(&iface->tx.dci_pool[0].stack, 0));
}

UCS_TEST_P(test_dc, dcs_multi) {
    ucs_status_t status;
    uct_dc_mlx5_ep_t *ep;
    uct_dc_mlx5_iface_t *iface;
    unsigned i;

    iface = dc_iface(m_e1);
    for (i = 0; i <= iface->tx.ndci; i++) {
        m_e1->connect_to_iface(i, *m_e2);
    }

    for (i = 0; i < iface->tx.ndci; i++) {
        ep = dc_ep(m_e1, i);
        EXPECT_EQ(UCT_DC_MLX5_EP_NO_DCI, ep->dci);
        status = uct_ep_am_short(m_e1->ep(i), 0, 0, NULL, 0);
        EXPECT_UCS_OK(status);

        /* dci on free LIFO must be assigned to the ep */
        EXPECT_EQ(ucs_array_elem(&iface->tx.dci_pool[0].stack, i), ep->dci);
        EXPECT_EQ(i+1, iface->tx.dci_pool[0].stack_top);
        EXPECT_EQ(ep, uct_dc_mlx5_iface_dci(iface, ep->dci)->ep);
    }

    /* this should fail because there are no free dci */

    status = uct_ep_am_short(m_e1->ep(i), 0, 0, NULL, 0);
    if (!uct_dc_mlx5_iface_is_hybrid(iface)) {
        EXPECT_EQ(UCS_ERR_NO_RESOURCE, status);
    }

    flush();

    /* after the flush dci must be released */

    EXPECT_EQ(0, iface->tx.dci_pool[0].stack_top);
    for (i = 0; i < iface->tx.ndci; i++) {
        ep = dc_ep(m_e1, i);
        EXPECT_EQ(UCT_DC_MLX5_EP_NO_DCI, ep->dci);
    }
}

/**
 * send message, destroy ep while it is still holding dci.
 * Do not crash.
 */
UCS_TEST_P(test_dc, dcs_ep_destroy) {

    uct_dc_mlx5_ep_t *ep;
    uct_dc_mlx5_iface_t *iface;

    ucs_log_push_handler(log_ep_destroy);
    UCS_TEST_SCOPE_EXIT() { ucs_log_pop_handler(); } UCS_TEST_SCOPE_EXIT_END

    m_e1->connect_to_iface(0, *m_e2);
    ep = dc_ep(m_e1, 0);
    iface = dc_iface(m_e1);
    n_warnings = 0;
    EXPECT_EQ(UCT_DC_MLX5_EP_NO_DCI, ep->dci);
    send_am_messages(m_e1, 2, UCS_OK);
    /* dci 0 must be assigned to the ep */
    EXPECT_EQ(ucs_array_elem(&iface->tx.dci_pool[0].stack, 0), ep->dci);
    EXPECT_EQ(1, iface->tx.dci_pool[0].stack_top);
    EXPECT_EQ(ep, uct_dc_mlx5_iface_dci(iface, ep->dci)->ep);

    m_e1->destroy_eps();
    EXPECT_EQ(1, iface->tx.dci_pool[0].stack_top);

    flush();
    EXPECT_EQ(0, iface->tx.dci_pool[0].stack_top);
}

/**
 * destroy ep from the flush completion. It may not work in general but
 * it must work with dc ep
 */
UCS_TEST_P(test_dc, dcs_ep_flush_destroy) {

    ucs_status_t status;
    uct_dc_mlx5_ep_t *ep;
    uct_dc_mlx5_iface_t *iface;

    m_e1->connect_to_iface(0, *m_e2);
    ep = dc_ep(m_e1, 0);
    iface = dc_iface(m_e1);
    EXPECT_EQ(UCT_DC_MLX5_EP_NO_DCI, ep->dci);
    status = uct_ep_am_short(m_e1->ep(0), 0, 0, NULL, 0);
    EXPECT_UCS_OK(status);

    EXPECT_EQ(ucs_array_elem(&iface->tx.dci_pool[0].stack, 0), ep->dci);
    EXPECT_EQ(1, iface->tx.dci_pool[0].stack_top);
    EXPECT_EQ(ep, uct_dc_mlx5_iface_dci(iface, ep->dci)->ep);

    comp.uct_comp.count  = 1;
    comp.uct_comp.func   = uct_comp_cb;
    comp.uct_comp.status = UCS_OK;
    comp.e               = m_e1;

    status = uct_ep_flush(m_e1->ep(0), 0, &comp.uct_comp);
    do {
        progress();
    } while (comp.uct_comp.count > 0);

    EXPECT_EQ(0, iface->tx.dci_pool[0].stack_top);
}

UCS_TEST_P(test_dc, dcs_ep_flush_pending, "DC_NUM_DCI=1") {
    ucs_status_t status;
    uct_dc_mlx5_iface_t *iface;

    m_e1->connect_to_iface(0, *m_e2);
    m_e1->connect_to_iface(1, *m_e2);

    iface = dc_iface(m_e1);

    if (uct_dc_mlx5_iface_is_hybrid(iface)) {
        UCS_TEST_SKIP_R("hybrid DCI policy does not support pending flush requests while ndci = 1");
    }

    /* shorten test time by reducing dci QP resources */
    set_first_dci_availability(m_e1->ep(1));

    do {
        status = uct_ep_am_short(m_e1->ep(1), 0, 0, NULL, 0);
    } while (status == UCS_OK);

    EXPECT_EQ(UCS_ERR_NO_RESOURCE, status);

    /* flush another ep. Flush fails because there is no free dci */
    status = uct_ep_flush(m_e1->ep(0), 0, NULL);
    EXPECT_EQ(UCS_ERR_NO_RESOURCE, status);

    /* put flush op on pending */
    preq.is_done = 0;
    preq.e = m_e1;
    preq.uct_req.func = uct_pending_flush;
    status = uct_ep_pending_add(m_e1->ep(0), &preq.uct_req, 0);
    EXPECT_UCS_OK(status);

    status = uct_ep_am_short(m_e1->ep(0), 0, 0, NULL, 0);
    EXPECT_EQ(UCS_ERR_NO_RESOURCE, status);

    /* progress till ep is flushed */
    do {
        progress();
    } while (!preq.is_done);

    /* flush the other active ep */
    flush();

    status = uct_ep_am_short(m_e1->ep(0), 0, 0, NULL, 0);
    EXPECT_EQ(UCS_OK, status);
    flush();

    /* check that ep does not hold dci */
    EXPECT_EQ(0, iface->tx.dci_pool[0].stack_top);
}

/* check that ep does not hold dci after purge
 */
UCS_TEST_P(test_dc, dcs_ep_purge_pending, "DC_NUM_DCI=1") {

    ucs_status_t status;
    uct_dc_mlx5_iface_t *iface;
    uct_dc_mlx5_ep_t *ep;

    m_e1->connect_to_iface(0, *m_e2);

    iface = dc_iface(m_e1);
    if (uct_dc_mlx5_iface_is_hybrid(iface)) {
        UCS_TEST_SKIP_R("hybrid DCI policy does not support pending purge "
                        "requests while ndci = 1");
    }

    ep = dc_ep(m_e1, 0);
    set_first_dci_availability(m_e1->ep(0));

    do {
        status = uct_ep_am_short(m_e1->ep(0), 0, 0, NULL, 0);
    } while (status == UCS_OK);

    EXPECT_EQ(UCS_ERR_NO_RESOURCE, status);

    status = uct_ep_flush(m_e1->ep(0), 0, NULL);
    EXPECT_EQ(UCS_ERR_NO_RESOURCE, status);

    /* put flush op on pending */
    preq.is_done = 0;
    preq.e = m_e1;
    preq.uct_req.func = uct_pending_flush;
    status = uct_ep_pending_add(m_e1->ep(0), &preq.uct_req, 0);
    EXPECT_UCS_OK(status);

    uct_ep_pending_purge(m_e1->ep(0), purge_cb, NULL);
    flush();
    EXPECT_EQ(UCT_DC_MLX5_EP_NO_DCI, ep->dci);
}

UCS_TEST_P(test_dc, rand_dci_many_eps) {
    uct_dc_mlx5_ep_t *ep;

    m_am_rx_count  = 0;
    entity *rand_e = create_rand_entity();
    uct_iface_set_am_handler(m_e2->iface(), 0, am_handler, NULL, 0);

    uct_dc_mlx5_iface_t *iface = dc_iface(rand_e);
    int num_eps                = 2 * iface->tx.ndci;

    /* Create more eps than we have dcis, all eps should have a valid dci */
    for (int i = 0; i < num_eps; i++) {
        rand_e->connect_to_iface(i, *m_e2);
        ep = dc_ep(rand_e, i);
        EXPECT_NE(UCT_DC_MLX5_EP_NO_DCI, ep->dci);
    }

    /* Try to send on all eps (taking into account available resources) */
    uint32_t num_sends = num_eps;

    for (unsigned i = 0; i < num_sends; i++) {
        ucs_status_t status = uct_ep_am_short(rand_e->ep(i), 0, 0, NULL, 0);
        EXPECT_UCS_OK(status);
    }
    wait_for_value(&m_am_rx_count, num_sends, true);

    EXPECT_EQ(m_am_rx_count, num_sends);

    flush();
}

UCS_TEST_P(test_dc, rand_dci_pending_purge) {
    entity *rand_e             = create_rand_entity();
    uct_dc_mlx5_iface_t *iface = dc_iface(rand_e);
    int num_eps                = RUNNING_ON_VALGRIND ? 3 : 5;
    int ndci                   = iface->tx.ndci;
    int num_reqs               = 10;
    int idx                    = 0;
    uct_pending_req_t preq[num_eps * num_reqs * ndci];
    int dci_id;
    uct_dc_mlx5_ep_t *ep;

    for (dci_id = 0; dci_id < ndci; ++dci_id) {
        for (int i = 0; i < num_eps; i++) {
            int ep_id = i + dci_id*ndci;
            rand_e->connect_to_iface(ep_id, *m_e2);
            ep = dc_ep(rand_e, ep_id);
            EXPECT_NE(UCT_DC_MLX5_EP_NO_DCI, ep->dci);

            uct_dc_dci_t *dci   = uct_dc_mlx5_iface_dci(iface, ep->dci);
            int available       = dci->txqp.available;
            dci->txqp.available = 0;
            for (int j = 0; j < num_reqs; ++j, ++idx) {
                preq[idx].func = NULL;
                ASSERT_UCS_OK(uct_ep_pending_add(rand_e->ep(ep_id),
                                                 &preq[idx], 0));
            }
            dci->txqp.available = available;
        }
    }

    for (dci_id = 0; dci_id < ndci; ++dci_id) {
        for (int i = 0; i < num_eps; i++) {
            m_purge_count = 0;
            uct_ep_pending_purge(rand_e->ep(i + dci_id*ndci),
                                 purge_count_cb, NULL);
            EXPECT_EQ(num_reqs, m_purge_count);
        }
    }

    flush();
}

UCS_TEST_P(test_dc, pool_indices)
{
    constexpr uint8_t max_dci_pools       = UCT_DC_MLX5_IFACE_MAX_DCI_POOLS;
    constexpr uint8_t last_dci_pool_index = UCT_DC_MLX5_IFACE_MAX_DCI_POOLS - 1;

    /* Set num paths to max */
    modify_config("IB_NUM_PATHS", std::to_string(max_dci_pools).c_str());

    entity *rand_e      = create_rand_entity();
    bool used_last_pool = false;

    /* Create an ep for each pool */
    for (int i = 0; i < max_dci_pools; i++) {
        rand_e->connect_to_iface(i, *m_e2, i);
        uct_dc_mlx5_ep_t *ep = dc_ep(rand_e, i);
        if (uct_dc_mlx5_ep_pool_index(ep) == last_dci_pool_index) {
            used_last_pool = true;
        }
    }

    uint8_t num_dci_pools = dc_iface(rand_e)->tx.num_dci_pools;
    EXPECT_EQ(num_dci_pools, max_dci_pools);

    EXPECT_TRUE(used_last_pool);
}

UCS_TEST_SKIP_COND_P(test_dc, stress_iface_ops,
                     !check_caps(UCT_IFACE_FLAG_PUT_ZCOPY), "DC_NUM_DCI=1")
{
    test_iface_ops(dc_iface(m_e1)->tx.bb_max);
}

UCT_DC_INSTANTIATE_TEST_CASE(test_dc)


class test_dc_flow_control : public test_rc_flow_control {
protected:
    virtual void init()
    {
        modify_config("DC_MLX5_TX_POLICY", get_tx_policy_name());
        test_rc_flow_control::init();
    }

public:
    static std::vector<const struct resource*>
    enum_resources(const std::string &tl_name)
    {
        static std::vector<struct resource> all_resources;
        auto resources = uct_test::enum_resources(tl_name);

        if (resources.empty()) {
            return resources;
        }

        ucs_assert(tl_name == "dc_mlx5");

        if (all_resources.empty()) {
            std::vector<uct_dc_tx_policy_t> policies =
                    {UCT_DC_TX_POLICY_DCS_QUOTA, UCT_DC_TX_POLICY_DCS_HYBRID,
                     UCT_DC_TX_POLICY_RAND, UCT_DC_TX_POLICY_HW_DCS};
            for (auto policy : policies) {
                for (const auto &elem : resources) {
                    struct resource rsc = *elem;
                    rsc.variant         = policy;
                    rsc.variant_name    = uct_dc_tx_policy_names[policy];
                    all_resources.push_back(rsc);
                }
            }
        }

        return filter_resources(all_resources,
                                resource::is_equal_component_name, "");
    }

    int get_tx_policy() const
    {
        return GetParam()->variant;
    }

    std::string get_tx_policy_name() const
    {
        return GetParam()->variant_name;
    }

    /* virtual */
    uct_rc_fc_t* get_fc_ptr(entity *e, int ep_idx = 0) {
        return &ucs_derived_of(e->ep(ep_idx), uct_dc_mlx5_ep_t)->fc;
    }

    void set_fc_wnd(entity *e, int ep_idx = 0, int16_t fc_wnd = 0)
    {
        uct_dc_mlx5_iface_t *iface = ucs_derived_of(e->ep(ep_idx)->iface,
                                                    uct_dc_mlx5_iface_t);
        uct_dc_mlx5_ep_t *ep       = ucs_derived_of(e->ep(ep_idx),
                                                    uct_dc_mlx5_ep_t);

        get_fc_ptr(e, ep_idx)->fc_wnd = fc_wnd;
        ucs_status_t status           = uct_dc_mlx5_ep_check_fc(iface, ep);
        ASSERT_TRUE((status == UCS_OK) || (status == UCS_ERR_NO_RESOURCE));
    }

    virtual void disable_entity(entity *e) {
        uct_dc_mlx5_iface_t *iface      = ucs_derived_of(e->iface(),
                                                         uct_dc_mlx5_iface_t);
        uct_dc_mlx5_pool_stack_t *stack = &iface->tx.dci_pool[0].stack;
        uct_dci_index_t dci_index;
        uct_dc_dci_t *dci;

        uct_dc_iface_for_each_valid_dci(dci_index, dci, iface) {
            uct_rc_txqp_available_set(&dci->txqp, 0);
        }

        for (int i = ucs_array_length(stack); i < iface->tx.ndci; i++) {
            *ucs_array_append(stack, FAIL()) = i;
        }
        iface->tx.dci_pool[0].stack_top = iface->tx.ndci;
    }

    virtual void enable_entity(entity *e, unsigned cq_num = 128) {
        uct_dc_mlx5_iface_t *iface = ucs_derived_of(e->iface(),
                                                    uct_dc_mlx5_iface_t);
        uct_dci_index_t dci_index;
        uct_dc_dci_t *dci;

        uct_dc_iface_for_each_valid_dci(dci_index, dci, iface) {
            uct_rc_txqp_available_set(&dci->txqp, dci->txwq.bb_max);
        }

        ucs_array_length(&iface->tx.dci_pool[0].stack) = 0;
        iface->tx.dci_pool[0].stack_top                = 0;

        dispatch_pending(e);
    }

    virtual void dispatch_pending(entity *e) {
        uct_dc_mlx5_iface_t *iface = ucs_derived_of(e->iface(),
                                                    uct_dc_mlx5_iface_t);

        for (uint8_t pool_index = 0; pool_index < iface->tx.num_dci_pools;
             ++pool_index) {
            uct_dc_mlx5_iface_progress_pending(iface, pool_index);
        }
    }

    virtual void test_pending_grant(int16_t wnd)
    {
        test_rc_flow_control::test_pending_grant(wnd);
        flush();
    }
};

UCS_TEST_P(test_dc_flow_control, general_enabled)
{
    /* Do not set FC hard thresh bigger than 1, because DC decreases
     * the window by one when it sends fc grant request. So some checks
     * may fail if threshold is bigger than 1. */
    test_general(8, 4, 1, true);
}

UCS_TEST_P(test_dc_flow_control, general_disabled)
{
    test_general(8, 4, 1, false);
}

UCS_TEST_P(test_dc_flow_control, pending_grant)
{
    test_pending_grant(5);
}

/* Same as pending_grant, but with the AH cache disabled, to exercise
 * uct_dc_mlx5_ep_fc_pure_grant_send()'s uncached AH create/release. */
UCS_TEST_P(test_dc_flow_control, pending_grant_ah_cache_ttl_zero,
           "IB_AH_CACHE_TTL=0")
{
    test_pending_grant(5);
}

UCS_TEST_P(test_dc_flow_control, fc_disabled_flush)
{
    test_flush_fc_disabled();
}

UCS_TEST_P(test_dc_flow_control, fc_disabled_pending_no_dci) {

    pending_send_request_t pending_req;
    pending_req.uct.func = pending_cb;
    pending_req.cb_count = 0;

    set_fc_disabled(m_e1);

    /* Send on new endpoints until out of DCIs */
    for (int ep_index = 0; ep_index < 20; ++ep_index) {
        m_e1->connect(ep_index, *m_e2, ep_index);

        ucs_status_t status = uct_ep_am_short(m_e1->ep(ep_index), 0, 0, NULL, 0);
        if (status == UCS_ERR_NO_RESOURCE) {
            /* if FC is disabled, it should be OK to set fc_wnd to 0 */
            set_fc_wnd(m_e1, ep_index);

            /* Add to pending */
            status = uct_ep_pending_add(m_e1->ep(ep_index), &pending_req.uct, 0);
            ASSERT_UCS_OK(status);

            wait_for_flag(&pending_req.cb_count);
            EXPECT_EQ(1, pending_req.cb_count);
            break;
        }

        ASSERT_UCS_OK(status);
    }
}

/* Check that soft request is not handled by DC */
UCS_TEST_P(test_dc_flow_control, soft_request)
{
    int wnd = 8;
    int s_thresh = 4;
    int h_thresh = 1;

    set_fc_attributes(m_e1, true, wnd, s_thresh, h_thresh);

    send_am_and_flush(m_e1, wnd - (s_thresh - 1));

    set_tx_moderation(m_e2, 0);
    send_am_and_flush(m_e2, 1);

    /* Check that window is not updated */
    EXPECT_EQ(get_fc_ptr(m_e1)->fc_wnd, s_thresh - 1);
}

/* Check that:
 * 1) flush returns UCS_OK even if there is an outgoing grant request
 * 2) No crash when grant for destroyed ep arrives */
UCS_TEST_P(test_dc_flow_control, flush_destroy)
{
    int wnd                    = 5;
    uct_dc_mlx5_iface_t *iface = ucs_derived_of(m_e1->iface(),
                                                uct_dc_mlx5_iface_t);
    ucs_status_t status;

    if (uct_dc_mlx5_iface_is_policy_shared(iface)) {
        UCS_TEST_SKIP_R("shared dcis are not supported - no pending wait");
    }

    disable_entity(m_e2);

    set_fc_attributes(m_e1, true, wnd,
                      ucs_max((int)(wnd*0.5), 1),
                      ucs_max((int)(wnd*0.25), 1));

    send_am_and_flush(m_e1, wnd);

    /* At this point m_e1 sent grant request to m_e2, m_e2 received all
     * messages and added grant to m_e1 to pending queue
     * (because it does not have tx resources yet) */

    /* Invoke flush in a loop, because some send completions may not be polled yet */
    ucs_time_t timeout = ucs_get_time() + ucs_time_from_sec(DEFAULT_TIMEOUT_SEC);
    do {
        short_progress_loop();
        status = uct_ep_flush(m_e1->ep(0), 0, NULL);
    } while (((status == UCS_ERR_NO_RESOURCE) || (status == UCS_INPROGRESS)) &&
             (ucs_get_time() < timeout));
    ASSERT_UCS_OK(status);

    m_e1->destroy_eps();

    /* Enable send capabilities of m_e2 and send AM message to force pending queue
     * dispatch. Thus, pending grant will be sent to m_e1. There should not be
     * any warning/error and/or crash. */
    enable_entity(m_e2);
    set_tx_moderation(m_e2, 0);
    send_am_and_flush(m_e2, 1);
}

/* Check that there is no dci leak when just one (out of several) ep gets
 * grant. The leak can happen if some other ep has not got grant yet, but
 * is scheduled for dci allocation. */
UCS_TEST_P(test_dc_flow_control, dci_leak)
{
    disable_entity(m_e2);
    int wnd = 5;
    set_fc_attributes(m_e1, true, wnd,
                      ucs_max((int)(wnd*0.5), 1),
                      ucs_max((int)(wnd*0.25), 1));
    send_am_messages(m_e1, wnd, UCS_OK);
    send_am_messages(m_e1, 1, UCS_ERR_NO_RESOURCE);
    uct_pending_req_t req;
    req.func = reinterpret_cast<ucs_status_t (*)(uct_pending_req*)>
                               (ucs_empty_function_return_no_resource);
    EXPECT_UCS_OK(uct_ep_pending_add(m_e1->ep(0), &req, 0));

    /* Make sure that ep does not hold dci when sends completed */
    uct_dc_mlx5_iface_t *iface = ucs_derived_of(m_e1->iface(), uct_dc_mlx5_iface_t);
    ucs_time_t deadline        = ucs::get_deadline();
    while (iface->tx.dci_pool[0].stack_top && (ucs_get_time() < deadline)) {
        progress();
    }
    EXPECT_EQ(0, iface->tx.dci_pool[0].stack_top);

    /* Clean up FC and pending to avoid assertions during tear down */
    uct_ep_pending_purge(m_e1->ep(0),
           reinterpret_cast<void (*)(uct_pending_req*, void*)> (ucs_empty_function),
           NULL);
    enable_entity(m_e2);
    set_tx_moderation(m_e2, 0);
    send_am_messages(m_e2, 1, UCS_OK);
    validate_grant(m_e1);
}

UCT_DC_INSTANTIATE_TEST_CASE(test_dc_flow_control)


class test_dc_flow_control_with_hard_req_resend : public test_dc_flow_control
{
protected:
    virtual void init() {
        modify_config("DC_FC_HARD_REQ_TIMEOUT", "0.1s");
        test_dc_flow_control::init();
    }

    virtual void wait_fc_hard_resend(entity *e)
    {
        uct_dc_mlx5_iface_t *iface = ucs_derived_of(e->iface(),
                                                    uct_dc_mlx5_iface_t);
        uct_dc_mlx5_ep_t *ep       = ucs_derived_of(e->ep(0),
                                                    uct_dc_mlx5_ep_t);

        khiter_t it = kh_get(uct_dc_mlx5_fc_hash, &iface->tx.fc_hash,
                             (uint64_t)ep);
        ASSERT_NE(it, kh_end(&iface->tx.fc_hash));

        uct_dc_mlx5_ep_fc_entry_t *fc_entry = &kh_value(&iface->tx.fc_hash,
                                                        it);
        ucs_time_t fc_send_time = fc_entry->send_time;
        /* Progress only an entity which is going to resend FC_HARD_REQ to make
         * sure that FC_PURE_GRANT won't be resend by a peer */
        wait_for_value_change(&fc_entry->send_time, e);
        EXPECT_NE(fc_send_time, fc_entry->send_time);
    }
};

UCS_TEST_P(test_dc_flow_control_with_hard_req_resend, pending_grant)
{
    test_pending_grant(5);
}

UCT_DC_INSTANTIATE_TEST_CASE(test_dc_flow_control_with_hard_req_resend)


class test_dc_iface_attrs : public test_rc_iface_attrs {
public:
    attr_map_t get_num_iov() {
        return get_num_iov_mlx5_common(UCT_IB_MLX5_AV_FULL_SIZE);
    }
};

UCS_TEST_P(test_dc_iface_attrs, iface_attrs)
{
    basic_iov_test();
}

UCT_DC_INSTANTIATE_TEST_CASE(test_dc_iface_attrs)

class test_dc_fc_deadlock : public test_dc_flow_control {
public:
    test_dc_fc_deadlock() {
        modify_config("IB_TX_QUEUE_LEN", "8");
        modify_config("RC_FC_WND_SIZE", "128");
        modify_config("DC_TX_POLICY", "rand");
    }

protected:
    struct dc_pending {
        uct_pending_req_t uct_req;
        entity *e;
    };

    static ucs_status_t am_pending(uct_pending_req_t *req) {
        struct dc_pending *pr = reinterpret_cast<struct dc_pending *>(req);
        return uct_ep_am_short(pr->e->ep(0), 0, 0, NULL, 0);
    }
};

UCS_TEST_P(test_dc_fc_deadlock, basic, "DC_NUM_DCI=1")
{
    // Send to m_e2 until dci resources are exhausted.
    // Also set FC window to 0 emulating lack of all TX resources
    ucs_status_t status;
    do {
        status = uct_ep_am_short(m_e1->ep(0), 0, 0, NULL, 0);
    } while (status == UCS_OK);
    send_am_messages(m_e1, 1, UCS_ERR_NO_RESOURCE);
    set_fc_wnd(m_e1);

    // Add am send to pending
    struct dc_pending preq;
    preq.e            = m_e1;
    preq.uct_req.func = am_pending;
    EXPECT_UCS_OK(uct_ep_pending_add(m_e1->ep(0), &preq.uct_req, 0));

    // Send whole FC window to m_e1, which will force sending grant request.
    // This grant request will be added to pending on m_e1, because it has no
    // resources.
    int wnd = 5;
    set_fc_attributes(m_e2, true, wnd,
                      ucs_max((int)(wnd*0.5), 1),
                      ucs_max((int)(wnd*0.25), 1));
    send_am_and_flush(m_e2, wnd);

    // Now, make sure that m_e1 will send grant to m_e2 even though FC window
    // is still empty (dci resources will be restored during progression).
    // If grant was not sent, this would be a deadlock situation due to lack
    // of FC resources.
    validate_grant(m_e2);

    // Restore m_e1 for proper cleanup
    uct_ep_pending_purge(m_e1->ep(0), NULL, NULL);
}

UCT_DC_INSTANTIATE_TEST_CASE(test_dc_fc_deadlock)


#ifdef ENABLE_STATS

class test_dc_flow_control_stats : public test_rc_flow_control_stats {
public:
    /* virtual */
    void init() {
        if (UCS_OK != uct_config_modify(m_iface_config, "RC_FC_ENABLE", "y")) {
            UCS_TEST_ABORT("Error: cannot enable flow control");
        }
        test_rc_flow_control_stats::init();
    }

    uct_rc_fc_t* get_fc_ptr(entity *e, int ep_idx = 0) {
        return &ucs_derived_of(e->ep(ep_idx), uct_dc_mlx5_ep_t)->fc;
    }

    uct_rc_fc_t* fake_ep_fc_ptr(entity *e) {
        return &ucs_derived_of(e->iface(), uct_dc_mlx5_iface_t)->tx.fc_ep->fc;
    }
};

UCS_TEST_P(test_dc_flow_control_stats, general)
{
    test_general(5, 2, 1);
}

UCS_TEST_P(test_dc_flow_control_stats, fc_ep)
{
    uint64_t v;
    int wnd = 5;

    set_fc_attributes(m_e1, true, wnd,
                      ucs_max((int)(wnd*0.5), 1),
                      ucs_max((int)(wnd*0.25), 1));

    send_am_messages(m_e1, wnd, UCS_OK);
    validate_grant(m_e1);

    v = UCS_STATS_GET_COUNTER(get_fc_ptr(m_e1)->stats, UCT_RC_FC_STAT_TX_HARD_REQ);
    EXPECT_EQ(1ul, v);
    v = UCS_STATS_GET_COUNTER(fake_ep_fc_ptr(m_e2)->stats, UCT_RC_FC_STAT_RX_HARD_REQ);
    EXPECT_EQ(1ul, v);

    v = UCS_STATS_GET_COUNTER(get_fc_ptr(m_e1)->stats, UCT_RC_FC_STAT_RX_PURE_GRANT);
    EXPECT_EQ(1ul, v);
    v = UCS_STATS_GET_COUNTER(fake_ep_fc_ptr(m_e2)->stats, UCT_RC_FC_STAT_TX_PURE_GRANT);
    EXPECT_EQ(1ul, v);
    flush();
}


UCT_DC_INSTANTIATE_TEST_CASE(test_dc_flow_control_stats)

#endif
