/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2019. ALL RIGHTS RESERVED.
*
* See file LICENSE for terms.
*/

#include "ud_base.h"

#include <uct/uct_test.h>

#include <vector>

extern "C" {
#include <ucs/time/time.h>
#include <ucs/datastruct/queue.h>
#include <ucs/arch/atomic.h>
#include <ucs/arch/bitops.h>
#include <uct/ib/ud/base/ud_ep.h>
#include <uct/ib/ud/verbs/ud_verbs.h>
}


class test_ud : public ud_base_test {
public:

    static ucs_status_t clear_ack_req(uct_ud_ep_t *ep, uct_ud_neth_t *neth)
    {
        neth->packet_type &= ~UCT_UD_PACKET_FLAG_ACK_REQ;
        return UCS_OK;
    }

    static ucs_status_t drop_ctl(uct_ud_ep_t *ep, uct_ud_neth_t *neth)
    {
        if (neth->packet_type & UCT_UD_PACKET_FLAG_CTL) {
            return UCS_ERR_BUSY;
        }
        return UCS_OK;
    }

    static ucs_status_t count_rx_acks(uct_ud_ep_t *ep, uct_ud_neth_t *neth)
    {
        if (UCT_UD_PSN_COMPARE(neth->ack_psn, >, ep->tx.acked_psn)) {
            ucs_atomic_add32(&rx_ack_count, 1);
        }
        return UCS_OK;
    }

    static ucs_status_t save_tx_ackreqs(uct_ud_ep_t *ep, uct_ud_neth_t *neth)
    {
        if (neth->packet_type & UCT_UD_PACKET_FLAG_ACK_REQ) {
            tx_ackreq_psn = neth->psn;
        }
        return UCS_OK;
    }

    static ucs_status_t drop_rx(uct_ud_ep_t *ep, uct_ud_neth_t *neth) {
        ucs_atomic_add32(&rx_drop_count, 1);
        if (neth->packet_type & UCT_UD_PACKET_FLAG_ACK_REQ) {
            tx_ack_psn = neth->psn;
            ucs_atomic_add32(&ack_req_tx_cnt, 1);
            ucs_debug("RX: psn %u ack_req", neth->psn);
        }
        return UCS_ERR_BUSY;
    }

    static ucs_status_t ack_req_count_tx(uct_ud_ep_t *ep, uct_ud_neth_t *neth)
    {
        if (neth->packet_type & UCT_UD_PACKET_FLAG_ACK_REQ) {
            tx_ack_psn = neth->psn;
            ucs_atomic_add32(&ack_req_tx_cnt, 1);
        }
        return UCS_OK;
    }

    static ucs_status_t count_tx(uct_ud_ep_t *ep, uct_ud_neth_t *neth)
    {
        ucs_atomic_add32(&tx_count, 1);
        return UCS_OK;
    }

    static ucs_status_t invalidate_creq_tx(uct_ud_ep_t *ep, uct_ud_neth_t *neth)
    {
        if ((neth->packet_type & UCT_UD_PACKET_FLAG_CTL) &&
            (uct_ud_neth_get_dest_id(neth) == UCT_UD_EP_NULL_ID)) {
            uct_ud_neth_set_dest_id(neth, 0xbeef);
        }
        return UCS_OK;
    }

    static ucs_status_t drop_ack(uct_ud_ep_t *ep, uct_ud_neth_t *neth)
    {
        if (!(neth->packet_type & (UCT_UD_PACKET_FLAG_CTL|UCT_UD_PACKET_FLAG_AM))) {
            return UCS_ERR_BUSY;
        }
        return UCS_OK;
    }

    static ucs_status_t drop_creq(uct_ud_iface_t *iface, uct_ud_neth_t *neth)
    {
        if ((neth->packet_type & UCT_UD_PACKET_FLAG_CTL) &&
            ((uct_ud_ctl_hdr_t *)(neth + 1))->type == UCT_UD_PACKET_CREQ)
        {
            return UCS_ERR_BUSY;
        }

        return UCS_OK;
    }

    static ucs_status_t drop_all(uct_ud_iface_t *iface, uct_ud_neth_t *neth)
    {
        return UCS_ERR_BUSY;
    }

    static void ep_check_done(uct_completion_t *self)
    {
        ep_check_status = self->status;
        ucs_atomic_add32(&ep_check_count, 1);
    }

    /* Make a CREQ look as if it was sent by a new process which got the same
     * address, endpoint id and connection sequence number as the peer of
     * m_closed_ep */
    static ucs_status_t
    creq_from_new_peer(uct_ud_iface_t *iface, uct_ud_neth_t *neth)
    {
        uct_ud_ctl_hdr_t *ctl = (uct_ud_ctl_hdr_t*)(neth + 1);

        if ((neth->packet_type & UCT_UD_PACKET_FLAG_CTL) &&
            (ctl->type == UCT_UD_PACKET_CREQ)) {
            ctl->conn_req.conn_sn  = m_closed_ep->conn_sn;
            m_closed_ep->dest_ep_id =
                    uct_ib_unpack_uint24(ctl->conn_req.ep_addr.ep_id);
        }

        return UCS_OK;
    }

    /* Save a copy of the first CREQ, to deliver it again later */
    static ucs_status_t save_creq(uct_ud_iface_t *iface, uct_ud_neth_t *neth)
    {
        uct_ud_ctl_hdr_t *ctl = (uct_ud_ctl_hdr_t*)(neth + 1);
        size_t length         = sizeof(*neth) + sizeof(*ctl) +
                                iface->super.addr_size;

        if ((neth->packet_type & UCT_UD_PACKET_FLAG_CTL) &&
            (ctl->type == UCT_UD_PACKET_CREQ) && m_saved_creq.empty()) {
            m_saved_creq.assign((char*)neth, (char*)neth + length);
        }

        return UCS_OK;
    }

    void deliver_saved_creq(entity *e)
    {
        uct_ud_iface_t *ud_iface = iface(e);
        uct_ud_recv_skb_t *skb;

        ASSERT_FALSE(m_saved_creq.empty());
        uct_ud_enter(ud_iface);
        skb = (uct_ud_recv_skb_t*)ucs_mpool_get(&ud_iface->rx.mp);
        ASSERT_TRUE(skb != NULL);
        uct_ud_ep_process_rx(ud_iface, (uct_ud_neth_t*)&m_saved_creq[0],
                             m_saved_creq.size(), skb, 0);
        uct_ud_leave(ud_iface);
    }

    void wait_for_connect(entity *e)
    {
        wait_for_cond(
                [this, e]() {
                    return ep(e)->dest_ep_id != UCT_UD_EP_NULL_ID;
                },
                [this]() { short_progress_loop(); },
                TEST_UD_LINGER_TIMEOUT_IN_SEC);
        ASSERT_NE((uint32_t)UCT_UD_EP_NULL_ID, ep(e)->dest_ep_id);
    }

    void connect_to_iface(unsigned index = 0)
    {
        m_e1->connect_to_iface(index, *m_e2);
        m_e2->connect_to_iface(index, *m_e1);
    }

    void validate_connect(uct_ud_ep_t *ep, unsigned value,
                          double timeout_sec=TEST_UD_LINGER_TIMEOUT_IN_SEC) {
        ucs_time_t timeout = ucs_get_time() + ucs_time_from_sec(timeout_sec);
        while ((ep->dest_ep_id != value) && (ucs_get_time() < timeout)) {
            progress();
        }
        EXPECT_EQ(value, ep->dest_ep_id);
        EXPECT_EQ(value, ep->conn_sn);
        EXPECT_EQ(value, ep->ep_id);
    }

    unsigned no_creq_cnt(uct_ud_ep_t *ep) {
        return (ep->flags & UCT_UD_EP_FLAG_CREQ_NOTSENT) ? 1 : 0;
    }

    void validate_send(uct_ud_ep_t *ep, unsigned value) {
        EXPECT_GE(ep->tx.acked_psn, value - no_creq_cnt(ep));
    }

    void validate_recv(uct_ud_ep_t *ep, unsigned value,
                       double timeout_sec=TEST_UD_LINGER_TIMEOUT_IN_SEC) {
        ucs_time_t timeout = ucs_get_time() + ucs_time_from_sec(timeout_sec);
        while ((ucs_frag_list_sn(&ep->rx.ooo_pkts) < value - no_creq_cnt(ep)) &&
               (ucs_get_time() < timeout)) {
            progress();
        }
        EXPECT_EQ(value - no_creq_cnt(ep), ucs_frag_list_sn(&ep->rx.ooo_pkts));
    }

    void validate_flush(unsigned base_psn = 1u) {
        /* 1 packets transmitted, 1 packets received */
        EXPECT_EQ(base_psn + 1, ep(m_e1)->tx.psn);
        EXPECT_EQ(base_psn, ucs_frag_list_sn(&ep(m_e2)->rx.ooo_pkts));

        /* no data transmitted back */
        EXPECT_EQ(base_psn, ep(m_e2)->tx.psn);

        /* one packet was acked */
        EXPECT_EQ(0U, ucs_queue_length(&ep(m_e1)->tx.window));
        EXPECT_EQ(base_psn, ep(m_e1)->tx.acked_psn);
        EXPECT_EQ(base_psn, ep(m_e2)->rx.acked_psn);
    }

    void check_connection() {
        /* make sure that connection is good */
        EXPECT_UCS_OK(tx(m_e1));
        EXPECT_UCS_OK(tx(m_e1));
        flush();
        EXPECT_EQ(4, ep(m_e1, 0)->tx.psn);
        EXPECT_EQ(3, ep(m_e1)->tx.acked_psn);
    }

    uct_ud_ep_t *find_private_ep(entity *e, uint32_t dest_ep_id) {
        unsigned index;
        void *elem;

        ucs_ptr_array_for_each(elem, index, &iface(e)->eps) {
            uct_ud_ep_t *ud_ep = static_cast<uct_ud_ep_t*>(elem);

            if ((ud_ep->flags & UCT_UD_EP_FLAG_PRIVATE) &&
                (ud_ep->dest_ep_id == dest_ep_id)) {
                return ud_ep;
            }
        }

        return NULL;
    }


    static volatile uint32_t     rx_ack_count;
    static volatile uint32_t     rx_drop_count;
    static volatile uint32_t     ack_req_tx_cnt;
    static volatile uint32_t     tx_count;
    static volatile uct_ud_psn_t tx_ackreq_psn;
    static volatile uct_ud_psn_t tx_ack_psn;
    static volatile uint32_t     ep_check_count;
    static volatile ucs_status_t ep_check_status;
    /* Static, since the endpoint teardown completes a check left in flight */
    static uct_completion_t      ep_check_comp;
    static uct_ud_ep_t           *m_closed_ep;
    static std::vector<char>     m_saved_creq;
};

volatile uint32_t      test_ud::ack_req_tx_cnt = 0;
volatile uint32_t      test_ud::rx_ack_count   = 0;
volatile uint32_t      test_ud::rx_drop_count  = 0;
volatile uint32_t      test_ud::tx_count  = 0;
volatile uct_ud_psn_t  test_ud::tx_ackreq_psn = 0;
volatile uct_ud_psn_t  test_ud::tx_ack_psn = 0;
volatile uint32_t      test_ud::ep_check_count  = 0;
volatile ucs_status_t  test_ud::ep_check_status = UCS_OK;
uct_completion_t       test_ud::ep_check_comp;
uct_ud_ep_t            *test_ud::m_closed_ep = NULL;
std::vector<char>      test_ud::m_saved_creq;

UCS_TEST_SKIP_COND_P(test_ud, basic_tx,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT)) {
    unsigned i, N = 13;

    disable_async(m_e1);
    disable_async(m_e2);
    connect();
    set_tx_win(m_e1, 1024);
    for (i = 0; i < N; i++) {
        EXPECT_UCS_OK(tx(m_e1));
    }
    short_progress_loop();

    /* N packets transmitted, N packets received */
    EXPECT_EQ(N+1, ep(m_e1)->tx.psn);
    validate_recv(ep(m_e2), N);

    /* no data transmitted back */
    EXPECT_EQ(1, ep(m_e2)->tx.psn);

    /* nothing was acked */
    EXPECT_EQ(N, ucs_queue_length(&ep(m_e1)->tx.window));
    EXPECT_EQ(0, ep(m_e1)->tx.acked_psn);
    EXPECT_EQ(0, ep(m_e2)->rx.acked_psn);
}

UCS_TEST_SKIP_COND_P(test_ud, duplex_tx,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT)) {
    unsigned i, N = 5;

    disable_async(m_e1);
    disable_async(m_e2);
    connect();
    set_tx_win(m_e1, 1024);
    set_tx_win(m_e2, 1024);
    for (i = 0; i < N; i++) {
        EXPECT_UCS_OK(tx(m_e1));
        short_progress_loop();
        EXPECT_UCS_OK(tx(m_e2));
        short_progress_loop();
    }

    /* N packets transmitted, N packets received */
    EXPECT_EQ(N+1, ep(m_e1)->tx.psn);
    validate_recv(ep(m_e2), N);

    EXPECT_EQ(N+1, ep(m_e2)->tx.psn);
    validate_recv(ep(m_e1), N);

    /* everything but last packet from e2 is acked */
    EXPECT_EQ(N, ep(m_e1)->tx.acked_psn);
    EXPECT_EQ(N-1, ep(m_e2)->tx.acked_psn);
    EXPECT_EQ(N-1, ep(m_e1)->rx.acked_psn);
    EXPECT_EQ(N, ep(m_e2)->rx.acked_psn);
    EXPECT_EQ(1U, ucs_queue_length(&ep(m_e2)->tx.window));
    EXPECT_TRUE(ucs_queue_is_empty(&ep(m_e1)->tx.window));
}

/* send full window, rcv ack after progress, send some more */
UCS_TEST_SKIP_COND_P(test_ud, tx_window1,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT)) {
    unsigned i, N = 13;

    disable_async(m_e1);
    disable_async(m_e2);
    connect();
    set_tx_win(m_e1, N+1);
    for (i = 0; i < N; i++) {
        EXPECT_UCS_OK(tx(m_e1));
    }
    EXPECT_EQ(UCS_ERR_NO_RESOURCE, tx(m_e1));

    /* wait for ack */
    ucs_time_t timeout =
            ucs_get_time() + ucs_time_from_sec(TEST_UD_LINGER_TIMEOUT_IN_SEC);
    while ((ucs_get_time() < timeout) &&
            uct_ud_ep_no_window(ep(m_e1))) {
        short_progress_loop();
    }
    EXPECT_UCS_OK(tx(m_e1));
    EXPECT_UCS_OK(tx(m_e1));
    EXPECT_UCS_OK(tx(m_e1));
}

/* basic flush */
/* send packet, flush, wait till flush ended */

UCS_TEST_SKIP_COND_P(test_ud, flush_ep,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT)) {
    connect();
    EXPECT_UCS_OK(tx(m_e1));
    EXPECT_UCS_OK(ep_flush_b(m_e1));

    validate_flush();
}

UCS_TEST_SKIP_COND_P(test_ud, flush_iface,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT)) {
    connect();
    EXPECT_UCS_OK(tx(m_e1));
    EXPECT_UCS_OK(iface_flush_b(m_e1));

    validate_flush();
}

#if UCT_UD_EP_DEBUG_HOOKS

/* disable ack req,
 * send full window,
 * should not be able to send some more
 */
UCS_TEST_SKIP_COND_P(test_ud, tx_window2,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT)) {
    unsigned i, N = 13;

    disable_async(m_e1);
    disable_async(m_e2);
    connect();
    set_tx_win(m_e1, N+1);
    ep(m_e1)->tx.tx_hook = clear_ack_req;

    for (i = 0; i < N; i++) {
        EXPECT_UCS_OK(tx(m_e1));
    }
    EXPECT_EQ(UCS_ERR_NO_RESOURCE, tx(m_e1));
    short_progress_loop();
    EXPECT_EQ(UCS_ERR_NO_RESOURCE, tx(m_e1));
    EXPECT_EQ(UCS_ERR_NO_RESOURCE, tx(m_e1));
    EXPECT_EQ(UCS_ERR_NO_RESOURCE, tx(m_e1));
    EXPECT_EQ(N, ucs_queue_length(&ep(m_e1)->tx.window));
}


/* last packet in window must have ack_req
 * answered with ack control message
 */
UCS_TEST_SKIP_COND_P(test_ud, ack_req_single,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT)) {
    connect();
    disable_async(m_e1);
    disable_async(m_e2);
    set_tx_win(m_e1, 2);
    ack_req_tx_cnt = 0;
    tx_ack_psn = 0;
    rx_ack_count = 0;
    ep(m_e1)->tx.tx_hook = ack_req_count_tx;
    ep(m_e1)->rx.rx_hook = count_rx_acks;
    ep(m_e2)->rx.rx_hook = ack_req_count_tx;

    EXPECT_UCS_OK(tx(m_e1));
    EXPECT_EQ(1, ack_req_tx_cnt);
    EXPECT_EQ(1, tx_ack_psn);

    wait_for_flag(&rx_ack_count);
    EXPECT_EQ(2, ack_req_tx_cnt);
    EXPECT_EQ(1, tx_ack_psn);
    EXPECT_TRUE(ucs_queue_is_empty(&ep(m_e1)->tx.window));
}

/* test that ack request is sent on 1/4 of window */
UCS_TEST_SKIP_COND_P(test_ud, ack_req_window,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT)) {
    unsigned i, N = 16;

    disable_async(m_e1);
    disable_async(m_e2);
    connect();
    set_tx_win(m_e1, N);
    ack_req_tx_cnt = 0;
    tx_ack_psn = 0;
    rx_ack_count = 0;
    ep(m_e1)->tx.tx_hook = ack_req_count_tx;
    ep(m_e1)->rx.rx_hook = count_rx_acks;
    ep(m_e2)->rx.rx_hook = ack_req_count_tx;

    for (i = 0; i < N/4; i++) {
        EXPECT_UCS_OK(tx(m_e1));
    }
    EXPECT_EQ(1, ack_req_tx_cnt);
    EXPECT_EQ(N/4, tx_ack_psn);

    wait_for_flag(&rx_ack_count);
    EXPECT_EQ(2, ack_req_tx_cnt);
    EXPECT_EQ(N/4, tx_ack_psn);
    EXPECT_TRUE(ucs_queue_is_empty(&ep(m_e1)->tx.window));
}

/* simulate retransmission of the CREQ packet */
UCS_TEST_SKIP_COND_P(test_ud, crep_drop1,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT)) {
    m_e1->connect_to_iface(0, *m_e2);
    /* setup filter to drop crep */
    ep(m_e1, 0)->rx.rx_hook = drop_ctl;
    short_progress_loop(50);
    /* remove filter. Go to sleep. CREQ will be retransmitted */
    ep(m_e1, 0)->rx.rx_hook = uct_ud_ep_null_hook;
    twait(500);

    /* CREQ resend and connection shall be fully functional */
    validate_connect(ep(m_e1), 0U);

    EXPECT_EQ(2, ep(m_e1, 0)->tx.psn);
    EXPECT_EQ(1, ucs_frag_list_sn(&ep(m_e1, 0)->rx.ooo_pkts));

    check_connection();
}

/* check that creq is not left on tx window if
 * both sides connect simultaneously.
 */
UCS_TEST_SKIP_COND_P(test_ud, crep_drop2,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT)) {
    connect_to_iface();

    ep(m_e1)->rx.rx_hook = drop_ctl;
    ep(m_e2)->rx.rx_hook = drop_ctl;

    short_progress_loop(100);

    /* Remove filter for CREP to be handled and TX win to be freed. */
    ep(m_e1)->rx.rx_hook = uct_ud_ep_null_hook;
    ep(m_e2)->rx.rx_hook = uct_ud_ep_null_hook;

    validate_connect(ep(m_e1), 0U);
    validate_connect(ep(m_e2), 0U);

    /* Expect that creq (and maybe crep already) are sent */
    validate_send(ep(m_e1), 1);
    validate_send(ep(m_e2), 1);
    EXPECT_GE(ep(m_e1)->tx.psn, 2);
    EXPECT_GE(ep(m_e2)->tx.psn, 2);

    /* Wait for TX win to be empty (which means that all
     * CONN packets are handled) */
    ucs_time_t timeout =
            ucs_get_time() + ucs_time_from_sec(TEST_UD_LINGER_TIMEOUT_IN_SEC);
    while (ucs_get_time() < timeout) {
        if(ucs_queue_is_empty(&ep(m_e1)->tx.window) &&
           ucs_queue_is_empty(&ep(m_e2)->tx.window)) {
            break;
        }
        short_progress_loop();
    }
    EXPECT_TRUE(ucs_queue_is_empty(&ep(m_e1)->tx.window));
    EXPECT_TRUE(ucs_queue_is_empty(&ep(m_e2)->tx.window));
}

UCS_TEST_P(test_ud, crep_ack_drop) {
    ucs_status_t status;

    connect_to_iface();

    /* drop ACK from CERQ/CREP */
    ep(m_e1, 0)->rx.rx_hook = drop_ack;
    ep(m_e2, 0)->rx.rx_hook = drop_ack;

    short_progress_loop();

    status = uct_iface_set_am_handler(m_e2->iface(), 0,
                                      (uct_am_callback_t)ucs_empty_function_return_success,
                                      NULL, UCT_CB_FLAG_ASYNC);
    ASSERT_UCS_OK(status);

    /* allow sending the active message, in case the congestion window is
     * already reduced to minimum (=2) by the slow timer, since CREP ACK
     * was not received.
     */
    set_tx_win(m_e1, 10);

    do {
        status = send_am_message(m_e1);
        progress();
    } while (status == UCS_ERR_NO_RESOURCE);
    ASSERT_UCS_OK(status);

    validate_recv(ep(m_e2), 3u - no_creq_cnt(ep(m_e1)));

    ep(m_e1, 0)->rx.rx_hook = uct_ud_ep_null_hook;
    ep(m_e2, 0)->rx.rx_hook = uct_ud_ep_null_hook;

    /* Should receive both CREP and the active message */

    short_progress_loop();
    twait(500);
    short_progress_loop();

    status = send_am_message(m_e1);
    ASSERT_UCS_OK(status);

    short_progress_loop();

    m_e1->flush();
    m_e2->flush();
}

static const char resend_iov_buf[] = "abc";

static ucs_status_t
test_ud_am_handler(void *arg, void *data, size_t length, unsigned flags)
{
    *(uint32_t*)arg = 1;
    EXPECT_STREQ(resend_iov_buf, (char*)data);
    return UCS_OK;
}

UCS_TEST_P(test_ud, resend_iov)
{
    connect_to_iface();

    ep(m_e2, 0)->rx.rx_hook = drop_rx;
    rx_drop_count           = 0;

    UCS_TEST_GET_BUFFER_IOV(iov, iovcnt, resend_iov_buf, sizeof(resend_iov_buf),
                            UCT_MEM_HANDLE_NULL, 1);

    uint32_t received = 0;
    ASSERT_UCS_OK(uct_iface_set_am_handler(m_e2->iface(), 0, test_ud_am_handler,
                                           &received, UCT_CB_FLAG_ASYNC));

    ucs_status_t status;
    do {
        status = uct_ep_am_short_iov(m_e1->ep(0), 0, iov, iovcnt);
        progress();
    } while (status == UCS_ERR_NO_RESOURCE);
    ASSERT_UCS_OK(status);

    wait_for_flag(&rx_drop_count);
    ep(m_e2, 0)->rx.rx_hook = uct_ud_ep_null_hook;
    wait_for_flag(&received);

    m_e1->flush();
    m_e2->flush();
}

UCS_TEST_P(test_ud, creq_flush) {
    ucs_status_t status;

    m_e1->connect_to_iface(0, *m_e2);
    /* Setup filter to drop all packets. We have to drop CREP
     * and ACK_REQ packets. */
    ep(m_e1, 0)->rx.rx_hook = drop_rx;
    short_progress_loop();
    /* do flush while ep is being connected it must return in progress */
    status = uct_iface_flush(m_e1->iface(), 0, NULL);
    EXPECT_EQ(UCS_INPROGRESS, status);
}

UCS_TEST_SKIP_COND_P(test_ud, ca_ai,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT)) {
    ucs_status_t status;
    int prev_cwnd;
    int max_window;

    /* check initial window */
    disable_async(m_e1);
    disable_async(m_e2);
    /* only test up to 'small' window when on valgrind or EFA interface, as they
     * drop rx packets when window is too big and resends are disabled in this test
     */
    max_window = (ucs::is_aws() || RUNNING_ON_VALGRIND) ? 128 :
                                                          UCT_UD_CA_MAX_WINDOW;
    connect();
    EXPECT_EQ(UCT_UD_CA_MIN_WINDOW, ep(m_e1)->ca.cwnd);
    EXPECT_EQ(UCT_UD_CA_MIN_WINDOW, ep(m_e2)->ca.cwnd);

    ep(m_e1, 0)->rx.rx_hook = count_rx_acks;
    ep(m_e1, 0)->tx.tx_hook = save_tx_ackreqs;
    prev_cwnd = ep(m_e1)->ca.cwnd;
    rx_ack_count = 0;

    /* window increase up to max window should
     * happen when we receive acks */
    while (ep(m_e1)->ca.cwnd < max_window) {
       status = tx(m_e1);
       if (status != UCS_OK) {

           /* progress until getting all acks for our requests */
           do {
               progress();
           } while (UCT_UD_PSN_COMPARE(ep(m_e1)->tx.acked_psn, <, tx_ackreq_psn));

           /* it is possible to get no acks if tx queue is full.
            * But no more than 2 acks per window.
            * One at 1/4 and one at the end
            *
            * every new ack should cause window increase
            */
           EXPECT_LE(rx_ack_count, 2);
           EXPECT_EQ(rx_ack_count,
                     UCT_UD_CA_AI_VALUE * (ep(m_e1)->ca.cwnd - prev_cwnd));
           prev_cwnd = ep(m_e1)->ca.cwnd;
           rx_ack_count = 0;
       }
    }
}

/* skip valgrind for now */
UCS_TEST_SKIP_COND_P(test_ud, ca_md,
                     (RUNNING_ON_VALGRIND ||
                      !check_caps(UCT_IFACE_FLAG_AM_SHORT)),
                     "IB_TX_QUEUE_LEN=" UCS_PP_MAKE_STRING(UCT_UD_CA_MAX_WINDOW)) {

    unsigned prev_cwnd, new_cwnd;
    uint32_t new_tx_count;
    ucs_status_t status;
    unsigned num_sent;

    connect();

    validate_connect(ep(m_e1), 0U);

    /* assume we are at the max window
     * on receive drop all packets. After several retransmission
     * attempts the window will be reduced to the minimum
     */
    uct_ud_enter(iface(m_e1));
    set_tx_win(m_e1, UCT_UD_CA_MAX_WINDOW);
    ep(m_e2, 0)->rx.rx_hook = drop_rx;
    uct_ud_leave(iface(m_e1));

    num_sent = 0;
    while (num_sent < UCT_UD_CA_MAX_WINDOW) {
        status = tx(m_e1);
        if (status == UCS_ERR_NO_RESOURCE) {
            // the congestion window can shrink by async timer if ACKs are
            // not received fast enough
            break;
        }
        ASSERT_UCS_OK(status);
        progress();
        ++num_sent;
    }
    short_progress_loop();

    UCS_TEST_MESSAGE << "sent " << num_sent << " packets";
    EXPECT_GE(num_sent, 1u); /* at least one packet should be sent */

    ep(m_e1)->tx.tx_hook = count_tx;
    do {
        uct_ud_enter(iface(m_e1));
        tx_count  = 0;
        prev_cwnd = ep(m_e1, 0)->ca.cwnd;
        uct_ud_leave(iface(m_e1));

        do {
            progress();
        } while (ep(m_e1, 0)->ca.cwnd > (prev_cwnd / UCT_UD_CA_MD_FACTOR));
        short_progress_loop();

        uct_ud_enter(iface(m_e1));
        new_cwnd     = ep(m_e1, 0)->ca.cwnd;
        new_tx_count = tx_count;
        uct_ud_leave(iface(m_e1));

        EXPECT_GE(new_tx_count, ucs_min(new_cwnd - 1, num_sent));
        if (new_cwnd > UCT_UD_CA_MIN_WINDOW) {
           /* up to 3 additional ack_reqs per each resend */
           int order = ucs_ilog2(prev_cwnd / new_cwnd);
           EXPECT_LE(new_tx_count, (prev_cwnd - new_cwnd + 3) * order);
        }

    } while (ep(m_e1, 0)->ca.cwnd > UCT_UD_CA_MIN_WINDOW);
}

UCS_TEST_SKIP_COND_P(test_ud, ca_resend,
                     (RUNNING_ON_VALGRIND ||
                      !check_caps(UCT_IFACE_FLAG_AM_SHORT))) {

    int max_window = 9;
    int i;
    ucs_status_t status;

    connect();
    set_tx_win(m_e1, max_window);

    ep(m_e2, 0)->rx.rx_hook = drop_rx;
    for (i = 1; i < max_window; i++) {
        status = tx(m_e1);
        EXPECT_UCS_OK(status);
    }
    short_progress_loop();
    rx_drop_count = 0;
    ack_req_tx_cnt = 0;
    do {
        progress();
    } while(ep(m_e1)->ca.cwnd > max_window/2);
    /* expect at least 1 drop and 1 ack req */
    short_progress_loop(100);
    EXPECT_GE(rx_drop_count, 1u);
    EXPECT_GE(ack_req_tx_cnt, 1u);
}

UCS_TEST_P(test_ud, connect_iface_single_drop_creq) {
    /* single connect */
    iface(m_e2)->rx.hook = drop_creq;

    connect_to_iface();
    short_progress_loop(50);

    iface(m_e2)->rx.hook = uct_ud_iface_null_hook;

    validate_connect(ep(m_e2), 0U);
}
#endif

UCS_TEST_SKIP_COND_P(test_ud, connect_iface_single,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT)) {
    /* single connect */
    m_e1->connect_to_iface(0, *m_e2);
    short_progress_loop(TEST_UD_PROGRESS_TIMEOUT);
    validate_connect(ep(m_e1), 0U);

    EXPECT_EQ(2, ep(m_e1, 0)->tx.psn);
    EXPECT_EQ(1, ep(m_e1, 0)->tx.acked_psn);
    EXPECT_EQ(1, ucs_frag_list_sn(&ep(m_e1, 0)->rx.ooo_pkts));

    check_connection();
}

UCS_TEST_P(test_ud, connect_iface_2to1) {
    /* 2 to 1 connect */
    m_e1->connect_to_iface(0, *m_e2);
    m_e1->connect_to_iface(1, *m_e2);

    validate_connect(ep(m_e1), 0U);
    EXPECT_EQ(2, ep(m_e1,0)->tx.psn);
    EXPECT_EQ(1, ucs_frag_list_sn(&ep(m_e1, 0)->rx.ooo_pkts));

    validate_connect(ep(m_e1, 1), 1U);
    EXPECT_EQ(2, ep(m_e1,1)->tx.psn);
    EXPECT_EQ(1, ucs_frag_list_sn(&ep(m_e1, 1)->rx.ooo_pkts));
}

UCS_TEST_SKIP_COND_P(test_ud, connect_iface_seq,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT)) {
    /* sequential connect from both sides */
    m_e1->connect_to_iface(0, *m_e2);
    validate_connect(ep(m_e1), 0U);
    EXPECT_EQ(2, ep(m_e1)->tx.psn);
    /* one because of crep */
    EXPECT_EQ(1, ucs_frag_list_sn(&ep(m_e1)->rx.ooo_pkts));

    /* now side two connects. existing ep will be reused */
    m_e2->connect_to_iface(0, *m_e1);
    validate_connect(ep(m_e2), 0U);
    EXPECT_EQ(2, ep(m_e2)->tx.psn);
    /* one because creq sets initial psn */
    EXPECT_EQ(1, ucs_frag_list_sn(&ep(m_e2)->rx.ooo_pkts));

    check_connection();
}

UCS_TEST_P(test_ud, connect_iface_sim) {
    /* simultaneous connect from both sides */
    connect_to_iface();

    validate_connect(ep(m_e1), 0U);
    validate_connect(ep(m_e2), 0U);

    /* psns are not checked because it really depends on scheduling */
}

UCS_TEST_P(test_ud, connect_iface_sim2v2) {
    /* simultaneous connect from both sides */
    connect_to_iface(0);
    connect_to_iface(1);

    validate_connect(ep(m_e1),    0U);
    validate_connect(ep(m_e2),    0U);
    validate_connect(ep(m_e1, 1), 1U);
    validate_connect(ep(m_e2, 1), 1U);
    /* psns are not checked because it really depends on scheduling */
}

/*
 * check that:
 * - connect is not blocking when we run out of iface resources
 * - flush() will also progress pending CREQs
 */
UCS_TEST_P(test_ud, connect_iface_2k) {
    unsigned i;
    unsigned count = 2000 / ucs::test_time_multiplier();
    std::vector<unsigned> cids(count, 0);

    /* create 2k connections */
    for (i = 0; i < count; i++) {
        m_e1->connect_to_iface(i, *m_e2);
        cids[i] = UCT_UD_EP_NULL_ID;
    }

    flush();

    for (i = 0; i < count; i++) {
        ASSERT_EQ(cids[i], (unsigned)UCT_UD_EP_NULL_ID);
        cids[i] = ep(m_e1,i)->dest_ep_id;
        ASSERT_NE((unsigned)UCT_UD_EP_NULL_ID, ep(m_e1,i)->dest_ep_id);
        EXPECT_EQ(i, ep(m_e1,i)->conn_sn);
        EXPECT_EQ(i, ep(m_e1,i)->ep_id);
    }
}

UCS_TEST_P(test_ud, ep_destroy_simple) {
    uct_ep_h ep;
    ucs_status_t status;
    uct_ud_ep_t *ud_ep1, *ud_ep2;
    uct_ep_params_t ep_params;

    ep_params.field_mask = UCT_EP_PARAM_FIELD_IFACE;
    ep_params.iface      = m_e1->iface();

    status = uct_ep_create(&ep_params, &ep);
    EXPECT_UCS_OK(status);
    ud_ep1 = ucs_derived_of(ep, uct_ud_ep_t);
    uct_ep_destroy(ep);

    ep_params.iface = m_e1->iface();
    status = uct_ep_create(&ep_params, &ep);
    EXPECT_UCS_OK(status);
    /* coverity[use_after_free] */
    ud_ep2 = ucs_derived_of(ep, uct_ud_ep_t);
    uct_ep_destroy(ep);

    EXPECT_EQ(0U, ud_ep1->ep_id);
    EXPECT_EQ(1U, ud_ep2->ep_id);
}

UCS_TEST_SKIP_COND_P(test_ud, ep_destroy_flush,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT)) {
    uct_ep_h ep;
    ucs_status_t status;
    uct_ud_ep_t *ud_ep1;
    uct_ep_params_t ep_params;

    connect();
    EXPECT_UCS_OK(tx(m_e1));
    short_progress_loop();

    /* m_e1::ep[0] has to be revoked at the end of the testing */
    uct_ep_destroy(m_e1->ep(0));
    /* ep destroy should try to flush outstanding packets */
    short_progress_loop();
    validate_flush();

    /* next created ep must not reuse old id */
    ep_params.field_mask = UCT_EP_PARAM_FIELD_IFACE;
    ep_params.iface      = m_e1->iface();
    status = uct_ep_create(&ep_params, &ep);
    EXPECT_UCS_OK(status);
    ud_ep1 = ucs_derived_of(ep, uct_ud_ep_t);
    EXPECT_EQ(1U, ud_ep1->ep_id);
    uct_ep_destroy(ep);

    /* revoke m_e1::ep[0] as it was destroyed manually */
    m_e1->revoke_ep(0);
}

UCS_TEST_SKIP_COND_P(test_ud, ep_destroy_passive,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT)) {
    connect_to_iface(0);
    short_progress_loop(TEST_UD_PROGRESS_TIMEOUT);

    /* m_e2::ep[0] has to be revoked at the end of the testing */
    uct_ep_destroy(m_e2->ep(0));

    /* destroyed ep must still accept data */
    EXPECT_UCS_OK(tx(m_e1));
    EXPECT_UCS_OK(ep_flush_b(m_e1));

    validate_flush(3);

    /* revoke m_e2::ep[0] as it was destroyed manually */
    m_e2->revoke_ep(0);
}

UCS_TEST_P(test_ud, ep_destroy_creq) {
    uct_ep_h ep;
    ucs_status_t status;
    uct_ud_ep_t *ud_ep;
    uct_ep_params ep_params;

    /* single connect */
    m_e1->connect_to_iface(0, *m_e2);
    short_progress_loop(TEST_UD_PROGRESS_TIMEOUT);

    m_e1->destroy_ep(0);

    /* check that ep id are not reused on both sides */
    ep_params.field_mask = UCT_EP_PARAM_FIELD_IFACE;
    ep_params.iface      = m_e1->iface();
    status = uct_ep_create(&ep_params, &ep);
    EXPECT_UCS_OK(status);
    ud_ep = ucs_derived_of(ep, uct_ud_ep_t);
    uct_ep_destroy(ep);
    EXPECT_EQ(1U, ud_ep->ep_id);

    ep_params.iface = m_e2->iface();
    status = uct_ep_create(&ep_params, &ep);
    EXPECT_UCS_OK(status);
    /* coverity[use_after_free] */
    ud_ep = ucs_derived_of(ep, uct_ud_ep_t);
    uct_ep_destroy(ep);
    EXPECT_EQ(1U, ud_ep->ep_id);
}

/* Delayed CREP must not affect an endpoint which reused its ep_id */
UCS_TEST_P(test_ud, stale_crep_on_reused_ep_id, "UD_LINGER_TIMEOUT=1s") {
    entity *e3 = uct_test::create_entity(0);
    m_entities.push_back(e3);

    /* Hold the old CREP and keep the new connection in progress. */
    iface(m_e2)->tx.available = 0;
    iface(e3)->tx.available   = 0;

    m_e1->connect_to_iface(0, *m_e2);
    short_progress_loop();

    uint32_t ep_id    = ep(m_e1)->ep_id;
    uint32_t ep_index = uct_ud_ep_id_to_index(ep_id);
    m_e1->destroy_ep(0);
    wait_for_ep_destroyed(iface(m_e1), ep_index);

    m_e1->connect_to_iface(0, *e3);
    ASSERT_EQ(ep_index, uct_ud_ep_id_to_index(ep(m_e1)->ep_id));
    ASSERT_NE(ep_id, ep(m_e1)->ep_id);

    /* Deliver the old CREP to the endpoint which reused its ep_id. */
    iface(m_e2)->tx.available = 128;
    short_progress_loop();

    EXPECT_EQ(UCT_UD_EP_NULL_ID, ep(m_e1)->dest_ep_id);
    EXPECT_EQ(UCT_UD_INITIAL_PSN - 1, ep(m_e1)->tx.acked_psn);
    EXPECT_FALSE(ucs_queue_is_empty(&ep(m_e1)->tx.window));
}

/* Stale private endpoint must be released after its peer is gone, so that it is
 * not reused by a connection which is matched by the same conn_sn. */
UCS_TEST_P(test_ud, stale_private_ep_reuse, "UD_LINGER_TIMEOUT=1s",
           "UD_TIMEOUT=3s") {
    void *ud_ep GTEST_ATTRIBUTE_UNUSED_;

    m_e1->connect_to_iface(0, *m_e2);
    flush();

    /* m_e2 has a private endpoint which is connected to the endpoint of m_e1 */
    uint32_t old_id         = ep(m_e1)->ep_id;
    uct_ud_ep_t *private_ep = find_private_ep(m_e2, old_id);
    ASSERT_TRUE(private_ep != NULL);

    uint32_t private_index = uct_ud_ep_id_to_index(private_ep->ep_id);
    m_e1->destroy_ep(0);

    /* The second connection makes m_e2 hold 2 private endpoints, where the
     * stale one is matched by the next conn_sn of m_e2 */
    m_e1->connect_to_iface(0, *m_e2);
    flush();
    ASSERT_NE(old_id, ep(m_e1)->ep_id);

    wait_for_ep_destroyed(iface(m_e1), uct_ud_ep_id_to_index(old_id));

    /* The peer of the stale private endpoint is gone, so it must be released */
    wait_for_ep_destroyed(iface(m_e2), private_index);
    EXPECT_FALSE(ucs_ptr_array_lookup(&iface(m_e2)->eps, private_index, ud_ep));

    /* The private endpoint of the live connection must be kept */
    EXPECT_TRUE(find_private_ep(m_e2, ep(m_e1)->ep_id) != NULL);

    m_e2->connect_to_iface(0, *m_e1);
    flush();

    EXPECT_NE(UCT_UD_EP_NULL_ID, ep(m_e2)->dest_ep_id);
    EXPECT_NE(old_id, ep(m_e2)->dest_ep_id);
}

/* Private endpoint must be kept as long as its peer is alive. */
UCS_TEST_P(test_ud, private_ep_keepalive, "UD_TIMEOUT=3s") {
    ucs_time_t deadline = ucs_get_time() + ucs_time_from_sec(5);
    void *ud_ep GTEST_ATTRIBUTE_UNUSED_;

    m_e1->connect_to_iface(0, *m_e2);
    flush();

    uct_ud_ep_t *private_ep = find_private_ep(m_e2, ep(m_e1)->ep_id);
    ASSERT_TRUE(private_ep != NULL);

    uint32_t private_index = uct_ud_ep_id_to_index(private_ep->ep_id);

    /* Stay idle for several peer timeouts, the peer is alive and must be
     * detected as such */
    while (ucs_get_time() < deadline) {
        short_progress_loop();
    }

    ASSERT_TRUE(ucs_ptr_array_lookup(&iface(m_e2)->eps, private_index, ud_ep));
    EXPECT_EQ(ep(m_e1)->ep_id, private_ep->dest_ep_id);

    /* The connection is still usable */
    EXPECT_UCS_OK(tx(m_e1));
    flush();
}

#if UCT_UD_EP_DEBUG_HOOKS
/* A closed endpoint which lingers must not swallow the CREQ of a new peer which
 * got the same address, e.g. a new process which reused the QPN of a process
 * which exited. */
UCS_TEST_SKIP_COND_P(test_ud, creq_matches_closed_ep,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT)) {
    m_e1->connect_to_iface(0, *m_e2);
    wait_for_connect(m_e1);
    m_e2->connect_to_iface(0, *m_e1);
    EXPECT_UCS_OK(tx(m_e1));
    flush();

    /* The endpoint of m_e2 is closed and lingers in the connection table */
    m_closed_ep = ep(m_e2);
    m_e2->destroy_ep(0);
    ASSERT_TRUE(m_closed_ep->flags & UCT_UD_EP_FLAG_DISCONNECTED);
    m_e1->destroy_ep(0);

    iface(m_e2)->rx.hook = creq_from_new_peer;
    m_e1->connect_to_iface(0, *m_e2);
    wait_for_connect(m_e1);
    iface(m_e2)->rx.hook = uct_ud_iface_null_hook;

    EXPECT_UCS_OK(tx(m_e1));
    flush();
}

/* CREP which comes from a new endpoint, which answered a resent CREQ after the
 * endpoint which answered it first was closed, must not affect the connected
 * endpoint. */
UCS_TEST_SKIP_COND_P(test_ud, crep_after_closed_ep,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT), "UD_TIMEOUT=3s") {
    m_saved_creq.clear();
    iface(m_e2)->rx.hook = save_creq;
    m_e1->connect_to_iface(0, *m_e2);
    wait_for_connect(m_e1);
    iface(m_e2)->rx.hook = uct_ud_iface_null_hook;
    uint32_t dest_ep_id = ep(m_e1)->dest_ep_id;

    /* m_e2 takes the endpoint which answered the CREQ and closes it */
    m_e2->connect_to_iface(0, *m_e1);
    ASSERT_EQ(dest_ep_id, ep(m_e2)->ep_id);
    m_e2->destroy_ep(0);

    /* A resent copy of the CREQ arrives late and is answered by a new
     * endpoint of m_e2 */
    deliver_saved_creq(m_e2);
    uct_ud_ep_t *new_ep = find_private_ep(m_e2, ep(m_e1)->ep_id);
    ASSERT_TRUE(new_ep != NULL);
    short_progress_loop(TEST_UD_PROGRESS_TIMEOUT);

    /* Its CREP does not change the established connection */
    EXPECT_EQ(dest_ep_id, ep(m_e1)->dest_ep_id);
    EXPECT_UCS_OK(tx(m_e1));
    flush();

    /* The new endpoint is never acknowledged, so it must be released */
    wait_for_cond([new_ep]() {
                      return new_ep->flags & UCT_UD_EP_FLAG_DISCONNECTED;
                  },
                  [this]() { short_progress_loop(); },
                  TEST_UD_LINGER_TIMEOUT_IN_SEC);
    EXPECT_TRUE(new_ep->flags & UCT_UD_EP_FLAG_DISCONNECTED);
}

/* Simulate loss of ctl packets during simultaneous CREQs.
 * Use-case: CREQ and CREP packets from m_e2 to m_e1 are lost.
 * Check: that both eps (m_e1 and m_e2) are connected finally */
UCS_TEST_SKIP_COND_P(test_ud, ctls_loss,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT)) {
    iface(m_e2)->tx.available = 0;

    connect_to_iface();

    /* Simulate loss of CREQ to m_e1 */
    ep(m_e2)->tx.tx_hook = invalidate_creq_tx;
    iface(m_e2)->tx.available = 128;
    iface(m_e1)->tx.available = 128;

    /* Simulate loss of CREP to m_e1 */
    ep(m_e1)->rx.rx_hook = drop_ctl;
    short_progress_loop(300);

    /* m_e2 ep should be in connected state now, as it received CREQ which is
     * counter to its own CREQ. So, send a packet to m_e1 (which is not in
     * connected state yet) */
    ep(m_e2)->tx.tx_hook = uct_ud_ep_null_hook;
    set_tx_win(m_e2, 128);
    EXPECT_UCS_OK(tx(m_e2));
    short_progress_loop();
    ep(m_e1)->rx.rx_hook = uct_ud_ep_null_hook;
    twait(500);

    validate_connect(ep(m_e1), 0U);
    validate_connect(ep(m_e2), 0U);
}

/* An ep check completes when the peer acknowledges packets of the endpoint.
 * Use-case: nothing m_e1 sends reaches m_e2, but m_e1 receives the packets of
 * m_e2. m_e1 checks its endpoint while its CREQ is not acknowledged, and then
 * receives the CREQ of m_e2 (simultaneous connect).
 * Check: the check completes only after a packet of m_e1 reaches m_e2 */
UCS_TEST_SKIP_COND_P(test_ud, ep_check_simultaneous_creq_tx_lost,
                     !check_caps(UCT_IFACE_FLAG_EP_CHECK)) {
    ucs_time_t deadline;

    ep_check_comp.func   = ep_check_done;
    ep_check_comp.count  = 1;
    ep_check_comp.status = UCS_OK;
    ep_check_count       = 0;
    ep_check_status      = UCS_OK;

    iface(m_e2)->rx.hook = drop_all;
    m_e1->connect_to_iface(0, *m_e2);
    ASSERT_EQ(UCS_INPROGRESS, uct_ep_check(m_e1->ep(0), 0, &ep_check_comp));

    m_e2->connect_to_iface(0, *m_e1);
    validate_connect(ep(m_e1), 0U);
    short_progress_loop(100);
    EXPECT_EQ(0u, ep_check_count)
            << "ep check completed with status "
            << ucs_status_string(ep_check_status)
            << ", but no packet of the endpoint reached the peer";

    /* Resent packets of m_e1 reach m_e2 now */
    iface(m_e2)->rx.hook = uct_ud_iface_null_hook;
    deadline = ucs::get_deadline(TEST_UD_LINGER_TIMEOUT_IN_SEC);
    while ((ep_check_count == 0) && (ucs_get_time() < deadline)) {
        progress();
    }

    EXPECT_EQ(1u, ep_check_count);
    EXPECT_UCS_OK(ep_check_status);
    validate_connect(ep(m_e2), 0U);
}

/* As ep_check_simultaneous_creq_tx_lost, but m_e1 cannot send its CREP and
 * destroys the endpoint.
 * Check: the check completes once, as canceled */
UCS_TEST_SKIP_COND_P(test_ud, ep_check_simultaneous_creq_destroy,
                     !check_caps(UCT_IFACE_FLAG_EP_CHECK)) {
    int16_t tx_available;

    ep_check_comp.func   = ep_check_done;
    ep_check_comp.count  = 1;
    ep_check_comp.status = UCS_OK;
    ep_check_count       = 0;
    ep_check_status      = UCS_OK;

    iface(m_e2)->rx.hook = drop_all;
    m_e1->connect_to_iface(0, *m_e2);
    ASSERT_EQ(UCS_INPROGRESS, uct_ep_check(m_e1->ep(0), 0, &ep_check_comp));
    /* Reclaim the local CREQ send credit before hiding the TX resources. */
    short_progress_loop();

    /* No TX resources on m_e1: its CREP stays scheduled */
    tx_available              = iface(m_e1)->tx.available;
    iface(m_e1)->tx.available = 0;
    m_e2->connect_to_iface(0, *m_e1);
    validate_connect(ep(m_e1), 0U);
    ASSERT_TRUE(uct_ud_ep_ctl_op_check(ep(m_e1), UCT_UD_EP_OP_CREP));
    EXPECT_EQ(0u, ep_check_count)
            << "ep check completed with status "
            << ucs_status_string(ep_check_status)
            << ", but no packet of the endpoint reached the peer";

    m_e1->destroy_ep(0);
    iface(m_e1)->tx.available = tx_available;
    iface(m_e2)->rx.hook      = uct_ud_iface_null_hook;
    EXPECT_EQ(1u, ep_check_count) << "ep check lost on endpoint destroy";
    EXPECT_EQ(UCS_ERR_CANCELED, ep_check_status);
}

/* Destroy a connected endpoint with a check in flight, which the peer does not
 * acknowledge. The flush(CANCEL) of the destroy sends an ACK request, which is
 * outstanding when the endpoint is purged.
 * Check: the check completes once, as canceled */
UCS_TEST_SKIP_COND_P(test_ud, ep_check_destroy_ack_req_outstanding,
                     !check_caps(UCT_IFACE_FLAG_EP_CHECK)) {
    disable_async(m_e1);
    disable_async(m_e2);
    ep_check_comp.func   = ep_check_done;
    ep_check_comp.count  = 1;
    ep_check_comp.status = UCS_OK;
    ep_check_count       = 0;
    ep_check_status      = UCS_OK;

    connect();
    iface(m_e2)->rx.hook = drop_all;
    ASSERT_EQ(UCS_INPROGRESS, uct_ep_check(m_e1->ep(0), 0, &ep_check_comp));

    m_e1->destroy_ep(0);
    iface(m_e2)->rx.hook = uct_ud_iface_null_hook;
    EXPECT_EQ(1u, ep_check_count) << "ep check lost on endpoint destroy";
    EXPECT_EQ(UCS_ERR_CANCELED, ep_check_status);
}

/* Cancel a check waiting for an unsent CREP, without a peer ACK. Restoring TX
 * credits without progress keeps the CREP pending when flush(CANCEL) runs. */
UCS_TEST_SKIP_COND_P(test_ud, ep_check_simultaneous_creq_cancel,
                     !check_caps(UCT_IFACE_FLAG_EP_CHECK)) {
    /* May remain queued until endpoint teardown if an assertion fails. */
    static uct_completion_t flush_comp;
    int16_t tx_available;

    disable_async(m_e1);
    disable_async(m_e2);
    ep_check_comp.func   = ep_check_done;
    ep_check_comp.count  = 1;
    ep_check_comp.status = UCS_OK;
    ep_check_count       = 0;
    ep_check_status      = UCS_OK;
    flush_comp.func      = [](uct_completion_t *) {};
    flush_comp.count     = 1;
    flush_comp.status    = UCS_OK;

    iface(m_e2)->rx.hook = drop_all;
    m_e1->connect_to_iface(0, *m_e2);
    ASSERT_EQ(UCS_INPROGRESS, uct_ep_check(m_e1->ep(0), 0, &ep_check_comp));
    /* Reclaim the local CREQ send credit before hiding the TX resources. */
    short_progress_loop();
    tx_available              = iface(m_e1)->tx.available;
    iface(m_e1)->tx.available = 0;
    m_e2->connect_to_iface(0, *m_e1);
    validate_connect(ep(m_e1), 0U);
    iface(m_e1)->tx.available = tx_available;

    ASSERT_TRUE(uct_ud_ep_ctl_op_check(ep(m_e1), UCT_UD_EP_OP_CREP));
    ASSERT_EQ(0u, ep_check_count);
    ASSERT_EQ(UCS_INPROGRESS,
              uct_ep_flush(m_e1->ep(0), UCT_FLUSH_FLAG_CANCEL, &flush_comp));
    wait_for_cond([&]() {
        return (ep_check_count != 0) && (flush_comp.count == 0);
    }, [this]() { progress(); }, TEST_UD_LINGER_TIMEOUT_IN_SEC);

    EXPECT_EQ(1u, ep_check_count);
    EXPECT_UCS_OK(ep_check_status);
    EXPECT_EQ(0, flush_comp.count);
    EXPECT_UCS_OK(flush_comp.status);
    EXPECT_EQ(UCT_UD_EP_NULL_ID, ep(m_e2)->dest_ep_id);
    iface(m_e2)->rx.hook = uct_ud_iface_null_hook;
}
#endif

UCT_INSTANTIATE_UD_TEST_CASE(test_ud)


class test_ud_verbs_is_connected : public ud_base_test {
};

UCS_TEST_P(test_ud_verbs_is_connected, mismatched_device_addr)
{
    uct_ep_is_connected_params_t params = {0};
    uct_iface_attr_t attr;
    std::string dev_addr, iface_addr;

    connect();

    ASSERT_UCS_OK(uct_iface_query(m_e2->iface(), &attr));
    dev_addr.resize(attr.device_addr_len);
    iface_addr.resize(attr.iface_addr_len);
    ASSERT_UCS_OK(uct_iface_get_device_address(
            m_e2->iface(), (uct_device_addr_t*)dev_addr.data()));
    ASSERT_UCS_OK(uct_iface_get_address(m_e2->iface(),
                                        (uct_iface_addr_t*)iface_addr.data()));

    params.field_mask = UCT_EP_IS_CONNECTED_FIELD_DEVICE_ADDR |
                        UCT_EP_IS_CONNECTED_FIELD_IFACE_ADDR;
    params.device_addr = (uct_device_addr_t*)dev_addr.data();
    params.iface_addr  = (uct_iface_addr_t*)iface_addr.data();
    params.ep_addr = (uct_ep_addr_t*)iface_addr.data();

    EXPECT_TRUE(uct_ep_is_connected(m_e1->ep(0), &params));

    /* Flip the LID/GID byte, keep dest_qpn the same */
    ((uint8_t*)dev_addr.data())[1] ^= 1;

    EXPECT_FALSE(uct_ep_is_connected(m_e1->ep(0), &params));
}

_UCT_INSTANTIATE_TEST_CASE(test_ud_verbs_is_connected, ud_verbs)


class test_ud_verbs_ah_cache : public ud_base_test {
public:
    uct_ib_device_t *dev()
    {
        return uct_ib_iface_device(ucs_derived_of(m_e1->iface(),
                                                   uct_ib_iface_t));
    }

    /* ah_attr that ep(m_e1, 0) resolves to once connect() runs */
    ucs_status_t peer_ah_attr(struct ibv_ah_attr *ah_attr)
    {
        uct_ib_iface_t *ib_iface = ucs_derived_of(m_e1->iface(),
                                                  uct_ib_iface_t);
        std::string dev_addr;
        uct_iface_attr_t attr;
        enum ibv_mtu path_mtu;
        ucs_status_t status;

        status = uct_iface_query(m_e2->iface(), &attr);
        if (status != UCS_OK) {
            return status;
        }

        dev_addr.resize(attr.device_addr_len);
        status = uct_iface_get_device_address(
                m_e2->iface(), (uct_device_addr_t*)dev_addr.data());
        if (status != UCS_OK) {
            return status;
        }

        return uct_ib_iface_fill_ah_attr_from_addr(
                ib_iface, (uct_ib_address_t*)dev_addr.data(), 0, ah_attr,
                &path_mtu);
    }
};

UCS_TEST_P(test_ud_verbs_ah_cache, ep_churn_does_not_leak_ah_refs,
           "IB_AH_CACHE_TTL=60m", "UD_LINGER_TIMEOUT=10ms")
{
    static const int churn_count = 20;
    uct_ib_iface_t *ib_iface = ucs_derived_of(m_e1->iface(), uct_ib_iface_t);
    struct ibv_ah_attr ah_attr;
    uct_ib_ah_entry_t *entry;
    khint_t hash_size_before;
    int refcount_before;
    uct_ep_params_t ep_params;
    std::string dev_addr, iface_addr;
    uct_iface_attr_t attr;

    connect();

    ASSERT_UCS_OK(peer_ah_attr(&ah_attr));
    ASSERT_UCS_OK(uct_ib_iface_ah_get(ib_iface, &ah_attr, "test", &entry));
    hash_size_before = kh_size(&dev()->ah_hash);
    uct_ib_iface_ah_put(ib_iface, entry); /* drop our own probing ref */
    refcount_before = entry->refcount;

    ASSERT_UCS_OK(uct_iface_query(m_e2->iface(), &attr));
    dev_addr.resize(attr.device_addr_len);
    iface_addr.resize(attr.iface_addr_len);
    ASSERT_UCS_OK(uct_iface_get_device_address(
            m_e2->iface(), (uct_device_addr_t*)dev_addr.data()));
    ASSERT_UCS_OK(uct_iface_get_address(m_e2->iface(),
                                        (uct_iface_addr_t*)iface_addr.data()));

    ep_params.field_mask  = UCT_EP_PARAM_FIELD_IFACE |
                            UCT_EP_PARAM_FIELD_DEV_ADDR |
                            UCT_EP_PARAM_FIELD_IFACE_ADDR |
                            UCT_EP_PARAM_FIELD_PATH_INDEX;
    ep_params.iface       = m_e1->iface();
    ep_params.dev_addr    = (uct_device_addr_t*)dev_addr.data();
    ep_params.iface_addr  = (uct_iface_addr_t*)iface_addr.data();
    ep_params.path_index  = 0;

    for (int i = 0; i < churn_count; ++i) {
        uct_ep_h churn_ep;

        ASSERT_UCS_OK(uct_ep_create(&ep_params, &churn_ep));
        uct_ep_destroy(churn_ep);
    }

    /* Each churned ep lingers (disconnected, but not yet freed) and keeps
     * holding its AH reference until its linger timeout fires; the AH is
     * only released once every ep has actually been torn down. */
    wait_for_cond([&]() {
        return (kh_size(&dev()->ah_hash) == hash_size_before) &&
               (entry->refcount == refcount_before);
    }, [this]() { short_progress_loop(); });

    EXPECT_EQ(hash_size_before, kh_size(&dev()->ah_hash));
    EXPECT_EQ(refcount_before, entry->refcount);
}

_UCT_INSTANTIATE_TEST_CASE(test_ud_verbs_ah_cache, ud_verbs)


#if UCT_UD_EP_DEBUG_HOOKS
class test_ud_stale_ack : public test_ud {
public:
    static ucs_status_t inject_stale_ack_psn(uct_ud_ep_t *ep, uct_ud_neth_t *neth)
    {
        if (m_stale_ack_psn_to_inject != 0) {
            neth->ack_psn = m_stale_ack_psn_to_inject;
        }
        return UCS_OK;
    }

    static ucs_status_t capture_rx_ack_psn(uct_ud_ep_t *ep, uct_ud_neth_t *neth)
    {
        m_received_ack_psn = neth->ack_psn;
        return UCS_OK;
    }

    static void set_stale_ack_psn(uct_ud_psn_t psn) {
        m_stale_ack_psn_to_inject = psn;
    }

    static uct_ud_psn_t get_stale_ack_psn() {
        return m_stale_ack_psn_to_inject;
    }

    static uct_ud_psn_t get_received_ack_psn() {
        return m_received_ack_psn;
    }

private:
    /* Stale ACK PSN to inject - simulates ACK from before endpoint reset */
    static volatile uct_ud_psn_t m_stale_ack_psn_to_inject;
    /* Captured ACK PSN from received packet */
    static volatile uct_ud_psn_t m_received_ack_psn;
};

volatile uct_ud_psn_t test_ud_stale_ack::m_stale_ack_psn_to_inject = 0;
volatile uct_ud_psn_t test_ud_stale_ack::m_received_ack_psn        = 0;

UCS_TEST_SKIP_COND_P(test_ud_stale_ack, stale_ack_after_reset,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT)) {
    constexpr uct_ud_psn_t STALE_ACK_PSN = 135;
    constexpr uct_ud_psn_t WINDOW_SIZE = 1024;

    disable_async(m_e1);
    disable_async(m_e2);
    connect();
    set_tx_win(m_e1, WINDOW_SIZE);
    set_tx_win(m_e2, WINDOW_SIZE);

    uct_ud_ep_t *ud_ep1 = ep(m_e1);

    /* Send some data to advance PSN */
    for (int i = 0; i < 5; i++) {
        EXPECT_UCS_OK(tx(m_e1));
    }
    flush();

    /* Simulate endpoint reset on m_e1:
     * Reset PSN to low values as if endpoint was just created. */
    uct_ud_enter(iface(m_e1));
    ud_ep1->tx.psn       = 3;   /* Next PSN to send */
    ud_ep1->tx.acked_psn = 0;   /* Last ACKed PSN */
    ucs_queue_head_init(&ud_ep1->tx.window);  /* Clear TX window */
    uct_ud_leave(iface(m_e1));

    /* Set up TX hook on m_e2 to inject stale ack_psn in outgoing packets.
     * This simulates a delayed/stale packet arriving after reset. */
    set_stale_ack_psn(STALE_ACK_PSN);
    ep(m_e2)->tx.tx_hook = test_ud_stale_ack::inject_stale_ack_psn;
    ep(m_e1)->rx.rx_hook = test_ud_stale_ack::capture_rx_ack_psn;

    /* m_e2 sends a packet. Due to the hook, it will contain ack_psn=135. */
    EXPECT_UCS_OK(tx(m_e2));
    short_progress_loop();

    /* Verify the hook actually injected the stale ack_psn */
    EXPECT_EQ(STALE_ACK_PSN, get_received_ack_psn())
        << "Invalid value after the hook";

    set_stale_ack_psn(0);
    ep(m_e2)->tx.tx_hook = uct_ud_ep_null_hook;
    ep(m_e1)->rx.rx_hook = uct_ud_ep_null_hook;

    /* Verify endpoint state wasn't corrupted by the stale ACK */
    EXPECT_EQ(0, ud_ep1->tx.acked_psn);  /* Should NOT be STALE_ACK_PSN */
}

UCT_INSTANTIATE_UD_TEST_CASE(test_ud_stale_ack)

/* Test that simulates a stale EP reuse, when an EP with an existing dest_ep_id receives a CREQ with
 * a different ep_id, the dest_ep_id is updated. */
UCS_TEST_SKIP_COND_P(test_ud, stale_dest_ep_id_update,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT)) {
    constexpr uint32_t STALE_DEST_EP_ID = 0xBEEF;
    constexpr uint32_t REMOTE_EP_ID = 1;

    /* Create a dummy EP on m_e1 first, so the actual EP will have ep_id=1
     * (not 0, which could be confused with NULL/default values) */
    m_e1->create_ep(0);

    /* Start connection from m_e1 to m_e2 - block m_e2's TX to delay CREP */
    iface(m_e2)->tx.available = 0;

    m_e1->connect_to_iface(1, *m_e2);

    /* Let CREQ be received and passive EP created on m_e2 */
    short_progress_loop();

    /* m_e2 side: connect back, which will reuse the passive EP */
    m_e2->connect_to_iface(0, *m_e1);

    /* Now manually set a "stale" dest_ep_id on m_e2's EP to simulate
     * the scenario where the peer had a different ep_id before reset */
    ep(m_e2)->dest_ep_id = STALE_DEST_EP_ID;

    /* Allow m_e2 to send - CREP will be sent, and any pending CREQs processed */
    iface(m_e2)->tx.available = 128;

    /* Wait for m_e2's dest_ep_id to be updated from the stale value */
    wait_for_value(&ep(m_e2)->dest_ep_id, REMOTE_EP_ID, true,
                   TEST_UD_LINGER_TIMEOUT_IN_SEC);

    /* Allow m_e1 to process CREP from m_e2 */
    short_progress_loop();

    EXPECT_EQ(REMOTE_EP_ID, ep(m_e1, REMOTE_EP_ID)->ep_id);
    EXPECT_NE(UCT_UD_EP_NULL_ID, ep(m_e1, REMOTE_EP_ID)->dest_ep_id);
    EXPECT_NE(STALE_DEST_EP_ID, ep(m_e2)->dest_ep_id)
        << "dest_ep_id should have been updated from stale value";
    EXPECT_EQ(ep(m_e1, REMOTE_EP_ID)->ep_id, ep(m_e2)->dest_ep_id)
        << "dest_ep_id should match the remote EP's actual ep_id";
    EXPECT_EQ(REMOTE_EP_ID, ep(m_e2)->dest_ep_id)
        << "dest_ep_id should be 1 (not 0)";
}
#endif

class test_ud_peer_failure : public ud_base_test {
public:
    test_ud_peer_failure()
    {
        m_err_count = 0;
    }

    void init()
    {
        set_config("UD_TIMEOUT=3s");
        ud_base_test::init();
        connect();
    }

    void kill_receiver()
    {
        m_entities.remove(m_e2);
    }

    static ucs_status_t err_cb(void *arg, uct_ep_h ep, ucs_status_t status)
    {
        m_err_count++;
        return UCS_OK;
    }

    uct_error_handler_t get_err_handler() const
    {
        return err_cb;
    }

protected:
    static size_t m_err_count;
};

size_t test_ud_peer_failure::m_err_count = 0;

UCS_TEST_SKIP_COND_P(test_ud_peer_failure, send_am_after_kill,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT |
                                 UCT_IFACE_FLAG_EP_CHECK),
                     // Increase UD timer tick to not get NO_RESOURCE from AM
                     "UD_TIMER_TICK?=2s") {
    ucs_status_t status;

    flush();

    status = uct_ep_check(m_e1->ep(0), 0, NULL);
    ASSERT_UCS_OK(status);
    flush();
    // Allow keepalive request to complete
    short_progress_loop();

    // Set TX window to big enough value to not get UCS_ERR_NO_RESOURCE from
    // AM SHORT operations
    set_tx_win(m_e1, 1024);

    // We are still alive
    EXPECT_EQ(0, m_err_count);

    kill_receiver();

    status = uct_ep_check(m_e1->ep(0), 0, NULL);
    ASSERT_UCS_OK(status);

    // Post AM operation to check that an error could be detected by EP_CHECK
    // when an endpoint has an in-flight AM operation
    const ucs_time_t loop_end_limit = ucs::get_deadline(10.0);
    while ((m_err_count == 0) && (ucs_get_time() < loop_end_limit)) {
        const uint64_t send_data = 0;
        status = uct_ep_am_short(m_e1->ep(0), 0, 0, &send_data,
                                 sizeof(send_data));
        if (m_err_count == 0) {
            ASSERT_UCS_OK(status);
            // Have a 2-second deadline to wait for peer failure and ensure
            // scheduling new AM operations while no error was detected
            wait_for_flag(&m_err_count, 2.0);
        }
    }

    EXPECT_EQ(1, m_err_count);
}

/* A completion callback can send on its endpoint, e.g. a request of a
 * FAILOVER endpoint is restarted from its completion with an error. When the
 * peer times out, the endpoint purge completes the window with an error: a
 * send from such a callback must not leave a new packet in the window. */
struct ud_purge_send_comp {
    uct_completion_t super;
    uct_ep_h         ep;
    unsigned         count;
    ucs_status_t     status;
    ucs_status_t     send_status;
};

static void ud_purge_send_comp_cb(uct_completion_t *self)
{
    ud_purge_send_comp *comp = ucs_container_of(self, ud_purge_send_comp,
                                                super);
    const uint64_t send_data = 0;

    ++comp->count;
    comp->status = self->status;
    if (self->status != UCS_ERR_CANCELED) {
        /* Not from the endpoint destroy, if the test failed before the purge */
        comp->send_status = uct_ep_am_short(comp->ep, 0, 0, &send_data,
                                            sizeof(send_data));
    }
}

UCS_TEST_SKIP_COND_P(test_ud_peer_failure, send_from_purge_completion,
                     !check_caps(UCT_IFACE_FLAG_AM_SHORT))
{
    const uint64_t send_data = 0;
    /* Outlives the test body: the flush stays in the window if it fails */
    static ud_purge_send_comp comp;

    flush();
    set_tx_win(m_e1, 1024);
    kill_receiver();

    ASSERT_UCS_OK(uct_ep_am_short(m_e1->ep(0), 0, 0, &send_data,
                                  sizeof(send_data)));

    comp.super.func   = ud_purge_send_comp_cb;
    comp.super.count  = 1;
    comp.super.status = UCS_OK;
    comp.ep           = m_e1->ep(0);
    comp.count        = 0;
    comp.status       = UCS_OK;
    comp.send_status  = UCS_OK;
    ASSERT_EQ(UCS_INPROGRESS, uct_ep_flush(m_e1->ep(0), 0, &comp.super));

    wait_for_flag(&m_err_count, 10.0);
    EXPECT_EQ(1, m_err_count);
    EXPECT_EQ(1u, comp.count);
    EXPECT_NE(UCS_OK, comp.status);
    EXPECT_EQ(UCS_ERR_NO_RESOURCE, comp.send_status);
}

UCT_INSTANTIATE_UD_TEST_CASE(test_ud_peer_failure)


#ifdef HAVE_MLX5_DV
extern "C" {
#include <uct/ib/mlx5/ib_mlx5.h>
}
#endif

class test_ud_iface_attrs : public test_uct_iface_attrs {
public:
    attr_map_t get_num_iov() {
        attr_map_t iov_map;
#ifdef HAVE_MLX5_DV
        if (has_transport("ud_mlx5")) {
            // For am zcopy just small constant number of iovs is allowed
            // (to preserve some inline space for AM zcopy header)
            iov_map["am"] = UCT_IB_MLX5_AM_ZCOPY_MAX_IOV;

        } else
#endif
        {
            EXPECT_TRUE(has_transport("ud_verbs"));
            uct_ud_verbs_iface_t *iface = ucs_derived_of(m_e->iface(),
                                                         uct_ud_verbs_iface_t);
            size_t max_sge = 0;
            EXPECT_UCS_OK(uct_ud_verbs_qp_max_send_sge(iface, &max_sge));
            iov_map["am"]  = max_sge;
        }

        return iov_map;
    }
};

UCS_TEST_P(test_ud_iface_attrs, iface_attrs)
{
    basic_iov_test();
}

UCT_INSTANTIATE_UD_TEST_CASE(test_ud_iface_attrs)

