/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2025-2026. ALL RIGHTS RESERVED.
* See file LICENSE for terms.
*/

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include <string>
#include <thread>

#include <uct/api/uct.h>
#include "uct_test.h"

extern "C" {
#include <uct/cuda/base/cuda_util.h>
}

#if HAVE_MLX5_DV
#include <uct/ib/mlx5/ib_mlx5.h>
#endif

#include "cuda/test_kernels.h"

/* Ensure a CUDA context is active before UCX enumerates resources so that
 * cuda_ipc sys_device is set properly. */
class test_device_cuda_ctx_guard {
public:
    static test_device_cuda_ctx_guard &instance()
    {
        static test_device_cuda_ctx_guard guard;
        return guard;
    }

    test_device_cuda_ctx_guard(const test_device_cuda_ctx_guard&) = delete;

    test_device_cuda_ctx_guard &
    operator=(const test_device_cuda_ctx_guard&) = delete;

private:
    CUdevice  m_dev;
    CUcontext m_ctx;
    bool      m_is_active;

    test_device_cuda_ctx_guard() : m_dev(0), m_ctx(NULL), m_is_active(false)
    {
        (void)UCT_CUDADRV_FUNC_LOG_DEBUG(cuInit(0));

        if (UCT_CUDADRV_FUNC_LOG_ERR(cuDeviceGet(&m_dev, 0)) != UCS_OK) {
            return;
        }

        init();

        // In case of fork, cleanup the current context and re-initialize it
        // only in the parent process.
        pthread_atfork([]() { instance().cleanup(); },
                       []() { instance().init(); }, NULL);
    }

    ~test_device_cuda_ctx_guard()
    {
        cleanup();
    }

    void init()
    {
        if (m_is_active) {
            return;
        }

        if (UCT_CUDADRV_FUNC_LOG_ERR(cuDevicePrimaryCtxRetain(&m_ctx, m_dev)) !=
            UCS_OK) {
            return;
        }

        if (UCT_CUDADRV_FUNC_LOG_ERR(cuCtxPushCurrent(m_ctx)) != UCS_OK) {
            (void)UCT_CUDADRV_FUNC_LOG_WARN(cuDevicePrimaryCtxRelease(m_dev));
            return;
        }

        m_is_active = true;
    }

    void cleanup()
    {
        if (!m_is_active) {
            return;
        }

        (void)UCT_CUDADRV_FUNC_LOG_WARN(cuCtxPopCurrent(NULL));
        (void)UCT_CUDADRV_FUNC_LOG_WARN(cuDevicePrimaryCtxRelease(m_dev));
        m_is_active = false;
    }
};

static auto &g_test_device_cuda_ctx_guard =
        test_device_cuda_ctx_guard::instance();

class test_device : public uct_test {
protected:
    void skip_if_no_cuda() const
    {
        if (!(m_sender->md_attr().reg_mem_types &
              UCS_BIT(UCS_MEMORY_TYPE_CUDA))) {
            UCS_TEST_SKIP_R("CUDA registration not supported");
        }
    }

    void skip_if_not_rc_gda() const
    {
        if (!has_transport("rc_gda")) {
            UCS_TEST_SKIP_R("rc_gda transport not supported");
        }
    }

    ucs_status_t device_put(uint64_t send_seed, uint64_t recv_seed,
                            unsigned ep_index = 0, uint64_t dev_ep_flags = 0)
    {
        constexpr size_t length = 1024;
        mapped_buffer sendbuf(length, send_seed, *m_sender, 0,
                              UCS_MEMORY_TYPE_CUDA);
        mapped_buffer recvbuf(length, recv_seed, *m_receiver, 0,
                              UCS_MEMORY_TYPE_CUDA);

        device_mem_elem_handle elem(*m_sender, sendbuf.memh(), recvbuf.rkey());

        uct_device_ep_h dev_ep;
        ucs_status_t status;

        status = get_device_ep(m_sender->ep(ep_index), &dev_ep, dev_ep_flags);
        if (status != UCS_OK) {
            return status;
        }

        status = ucx_cuda::launch_uct_put(dev_ep, elem.dev_ptr(),
                                          elem.dev_ptr(), sendbuf.ptr(),
                                          (uintptr_t)recvbuf.ptr(), length);
        if (status != UCS_OK) {
            return status;
        }

        recvbuf.pattern_check(send_seed);
        return UCS_OK;
    }

    void reconnect_ep(unsigned index)
    {
        m_sender->destroy_ep(index);
        m_receiver->destroy_ep(index);
        short_progress_loop();

        connect_ep(index);
        short_progress_loop();
    }

    void reconnect_test()
    {
        skip_if_no_cuda();
        skip_if_not_rc_gda();

        ASSERT_UCS_OK(device_put(0x1111111111111111lu, 0x2222222222222222lu));
        reconnect_ep(0);
        ASSERT_UCS_OK(device_put(0x3333333333333333lu, 0x4444444444444444lu));
    }

    void connect_ep(unsigned index)
    {
        m_sender->create_ep(index);
        m_receiver->create_ep(index);
        m_sender->connect_p2p_ep(m_sender->ep(index), m_receiver->ep(index));
        m_receiver->connect_p2p_ep(m_receiver->ep(index), m_sender->ep(index));
    }

    virtual uct_error_handler_t get_err_handler() const
    {
        return NULL;
    }

    void init()
    {
        CUcontext ctx;
        ucs_status_t status;

        uct_test::init();
        m_receiver = uct_test::create_entity(0, get_err_handler());
        m_entities.push_back(m_receiver);

        m_sender = uct_test::create_entity(0, get_err_handler());
        m_entities.push_back(m_sender);

        m_sender->connect(0, *m_receiver, 0);

        m_cuda_dev = uct_cuda_get_cuda_device(
                m_sender->iface_attr().ctl_device);
        if (m_cuda_dev == CU_DEVICE_INVALID) {
            return;
        }

        status = UCT_CUDADRV_FUNC_LOG_ERR(
                cuDevicePrimaryCtxRetain(&ctx, m_cuda_dev));
        ASSERT_UCS_OK(status);

        status = UCT_CUDADRV_FUNC_LOG_ERR(cuCtxPushCurrent(ctx));
        ASSERT_UCS_OK(status);
    }

    void cleanup()
    {
        uct_test::cleanup();

        if (m_cuda_dev == CU_DEVICE_INVALID) {
            return;
        }

        (void)UCT_CUDADRV_FUNC_LOG_WARN(cuCtxPopCurrent(NULL));
        (void)UCT_CUDADRV_FUNC_LOG_WARN(cuDevicePrimaryCtxRelease(m_cuda_dev));
    }

    struct device_mem_elem_handle {
        const entity          &m_entity;
        uct_device_mem_elem_t m_host_buf;
        mapped_buffer         m_dev_buf;
        void                  *m_release_handle;

        device_mem_elem_handle(const entity &e, uct_mem_h memh,
                               uct_rkey_t rkey) :
            m_entity(e),
            m_dev_buf(sizeof(uct_device_mem_elem_t), 0, e, 0,
                      UCS_MEMORY_TYPE_CUDA),
            m_release_handle(nullptr)
        {
            EXPECT_UCS_OK(uct_md_mem_elem_pack(m_entity.md(), memh, rkey,
                                               &m_host_buf, &m_release_handle));
            EXPECT_EQ(CUDA_SUCCESS,
                      cuMemcpyHtoD((CUdeviceptr)m_dev_buf.ptr(), &m_host_buf,
                                   sizeof(uct_device_mem_elem_t)));
        }

        uct_device_mem_elem_t *dev_ptr()
        {
            return (uct_device_mem_elem_t*)m_dev_buf.ptr();
        }

        ~device_mem_elem_handle()
        {
            if (m_release_handle != nullptr) {
                uct_md_mem_elem_release(m_entity.md(), m_release_handle);
            }
        }
    };

    entity *m_sender;
    entity *m_receiver;

private:
    CUdevice m_cuda_dev = CU_DEVICE_INVALID;
};

UCS_TEST_P(test_device, put)
{
    skip_if_no_cuda();
    ASSERT_UCS_OK(device_put(0x1111111111111111lu, 0x2222222222222222lu));
}

UCS_TEST_P(test_device, reconnect)
{
    reconnect_test();
}

UCS_TEST_P(test_device, reconnect_multi_channel, "RC_GDA_NUM_CHANNELS?=4")
{
    reconnect_test();
}

UCS_TEST_P(test_device, destroy_one_of_multiple_eps)
{
    skip_if_no_cuda();
    skip_if_not_rc_gda();

    connect_ep(1);
    ASSERT_UCS_OK(device_put(0x1111111111111111lu, 0x2222222222222222lu, 0));
    ASSERT_UCS_OK(device_put(0x3333333333333333lu, 0x4444444444444444lu, 1));

    m_sender->destroy_ep(0);
    m_receiver->destroy_ep(0);
    short_progress_loop();

    ASSERT_UCS_OK(device_put(0x5555555555555555lu, 0x6666666666666666lu, 1));

    connect_ep(0);
    ASSERT_UCS_OK(device_put(0x7777777777777777lu, 0x8888888888888888lu, 0));
}

UCS_TEST_P(test_device, atomic)
{
    if (!(m_sender->md_attr().reg_mem_types & UCS_BIT(UCS_MEMORY_TYPE_CUDA))) {
        UCS_TEST_SKIP_R("CUDA registration not supported");
    }

    mapped_buffer signal(sizeof(uint64_t), 0, *m_receiver, 0,
                         UCS_MEMORY_TYPE_CUDA);
    uint64_t signal_val = 0;
    size_t i;

    device_mem_elem_handle elem(*m_sender, nullptr, signal.rkey());

    uct_device_ep_h dev_ep;
    ASSERT_UCS_OK(get_device_ep(m_sender->ep(0), &dev_ep));

    for (i = 0; i < 100; i++) {
        ASSERT_UCS_OK(ucx_cuda::launch_uct_atomic(dev_ep, elem.dev_ptr(),
                                                  (uintptr_t)signal.ptr(), 4));
        signal_val += 4;
        while (!mem_buffer::compare(&signal_val, signal.ptr(),
                                    sizeof(signal_val), UCS_MEMORY_TYPE_CUDA))
            ;
    }
}

UCS_TEST_P(test_device, flush)
{
    if (!(m_sender->md_attr().reg_mem_types & UCS_BIT(UCS_MEMORY_TYPE_CUDA))) {
        UCS_TEST_SKIP_R("CUDA registration not supported");
    }

    mapped_buffer signal(sizeof(uint64_t), 0, *m_receiver, 0,
                         UCS_MEMORY_TYPE_CUDA);
    constexpr unsigned num_ops = 8;
    constexpr uint64_t add     = 4;
    uint64_t signal_val        = num_ops * add;

    device_mem_elem_handle elem(*m_sender, nullptr, signal.rkey());

    uct_device_ep_h dev_ep;
    ASSERT_UCS_OK(get_device_ep(m_sender->ep(0), &dev_ep));
    ASSERT_UCS_OK(ucx_cuda::launch_uct_flush(dev_ep, elem.dev_ptr(),
                                             (uintptr_t)signal.ptr(), add,
                                             num_ops));
    EXPECT_TRUE(mem_buffer::compare(&signal_val, signal.ptr(),
                                    sizeof(signal_val), UCS_MEMORY_TYPE_CUDA));
}

_UCT_INSTANTIATE_TEST_CASE(test_device, rc_gda)
_UCT_INSTANTIATE_TEST_CASE(test_device, cuda_ipc)


class test_device_ep_error : public test_device {
protected:
    uct_error_handler_t get_err_handler() const override
    {
        return ep_error_handler;
    }

    /* Invalidate the sender endpoint, and check that a put fails and the
     * endpoint error is reported */
    void check_put_failure()
    {
        m_failed_ep = NULL;
        ASSERT_UCS_OK(uct_ep_invalidate(m_sender->ep(0), NULL));
        EXPECT_NE(UCS_OK,
                  device_put(0x1111111111111111lu, 0x2222222222222222lu));

        wait_for_value(&m_failed_ep, m_sender->ep(0), true);
        EXPECT_EQ(m_sender->ep(0), m_failed_ep);
        EXPECT_EQ(invalidated_ep_status(), m_ep_status);
    }

    /* Without the error syndrome, every error is a transport error */
    ucs_status_t invalidated_ep_status() const
    {
#if HAVE_MLX5_DV
        const uct_ib_mlx5_md_t *md = ucs_derived_of(m_sender->md(),
                                                    uct_ib_mlx5_md_t);

        if (md->flags & UCT_IB_MLX5_MD_FLAG_QP_ERROR_SYNDROME) {
            return UCS_ERR_CANCELED;
        }
#endif

        return UCS_ERR_ENDPOINT_TIMEOUT;
    }

private:
    static ucs_status_t
    ep_error_handler(void *arg, uct_ep_h ep, ucs_status_t status)
    {
        test_device_ep_error *self = reinterpret_cast<test_device_ep_error*>(
                arg);

        self->m_failed_ep = ep;
        self->m_ep_status = status;
        return UCS_OK;
    }

    uct_ep_h m_failed_ep     = NULL;
    ucs_status_t m_ep_status = UCS_OK;
};

UCS_TEST_P(test_device_ep_error, reuse_after_failure) {
    uct_device_ep_h failed_dev_ep, dev_ep;

    skip_if_no_cuda();
    check_put_failure();
    ASSERT_UCS_OK(get_device_ep(m_sender->ep(0), &failed_dev_ep));

    EXPECT_NE(UCS_OK, device_put(0x5555555555555555lu, 0x6666666666666666lu));
    reconnect_ep(0);
    ASSERT_UCS_OK(get_device_ep(m_sender->ep(0), &dev_ep));
    ASSERT_EQ(failed_dev_ep, dev_ep)
            << "the new endpoint did not reuse the channel block";

    ASSERT_UCS_OK(device_put(0x3333333333333333lu, 0x4444444444444444lu));
    check_put_failure();
}

_UCT_INSTANTIATE_TEST_CASE(test_device_ep_error, rc_gda)


class test_device_failover : public test_device_ep_error {
protected:
    static constexpr unsigned FAILOVER_EP = 1;

    void init() override
    {
        uct_device_ep_h dev_ep;

        test_device_ep_error::init();
        if (!has_transport("rc_gda")) {
            return;
        }

        /* The receiver does not post device operations, so it does not get
         * a device endpoint */
        connect_ep(FAILOVER_EP);
        ASSERT_UCS_OK(get_device_ep(m_sender->ep(FAILOVER_EP), &dev_ep,
                                    UCT_EP_GET_DEVICE_EP_FLAG_FAILOVER));
    }

    ucs_status_t failover_put(uint64_t send_seed, uint64_t recv_seed)
    {
        return device_put(send_seed, recv_seed, FAILOVER_EP,
                          UCT_EP_GET_DEVICE_EP_FLAG_FAILOVER);
    }

    /* Pause the endpoint, and return the sum of the receive PSNs of its
     * channels from the RX token */
    uint32_t pause(uct_ep_h ep)
    {
        std::vector<uint32_t> rx_token(1024);
        size_t length = rx_token.size() * sizeof(uint32_t);
        uint32_t sum  = 0;

        EXPECT_UCS_OK(uct_ep_failover_pause(ep, rx_token.data(), &length));
        EXPECT_GT(length, 0ul);
        EXPECT_EQ(0ul, length % sizeof(uint32_t));
        for (size_t i = 0; i < (length / sizeof(uint32_t)); ++i) {
            sum += ntohl(rx_token[i]);
        }

        return sum;
    }

    void check_put_fails_after_fail()
    {
        ASSERT_UCS_OK(uct_ep_failover_fail(m_sender->ep(FAILOVER_EP)));
        EXPECT_NE(UCS_OK,
                  failover_put(0x5555555555555555lu, 0x6666666666666666lu));
    }
};

UCS_TEST_P(test_device_failover, put) {
    skip_if_not_rc_gda();
    skip_if_no_cuda();
    ASSERT_UCS_OK(failover_put(0x1111111111111111lu, 0x2222222222222222lu));
}

UCS_TEST_P(test_device_failover, put_waits_for_failover,
           "RC_GDA_FAILOVER_TIMEOUT?=1s") {
    skip_if_not_rc_gda();
    skip_if_no_cuda();
    ASSERT_UCS_OK(uct_ep_invalidate(m_sender->ep(FAILOVER_EP), NULL));

    const ucs_time_t start = ucs_get_time();
    EXPECT_NE(UCS_OK,
              failover_put(0x1111111111111111lu, 0x2222222222222222lu));
    EXPECT_GE(ucs_time_to_sec(ucs_get_time() - start), 1.0);
}

UCS_TEST_P(test_device_failover, flags_mismatch) {
    uct_device_ep_h dev_ep;

    skip_if_not_rc_gda();
    ASSERT_UCS_OK(get_device_ep(m_sender->ep(0), &dev_ep));

    scoped_log_handler wrap_err(wrap_errors_logger);
    EXPECT_EQ(UCS_ERR_INVALID_PARAM,
              get_device_ep(m_sender->ep(FAILOVER_EP), &dev_ep));
    EXPECT_EQ(UCS_ERR_INVALID_PARAM,
              get_device_ep(m_sender->ep(0), &dev_ep,
                            UCT_EP_GET_DEVICE_EP_FLAG_FAILOVER));
}

UCS_TEST_P(test_device_failover, pause_rx_token) {
    skip_if_not_rc_gda();
    skip_if_no_cuda();
    ASSERT_UCS_OK(failover_put(0x1111111111111111lu, 0x2222222222222222lu));

    /* The put is sent in one packet, and nothing is sent to the sender */
    EXPECT_EQ(1u, pause(m_receiver->ep(FAILOVER_EP)));
    EXPECT_EQ(0u, pause(m_sender->ep(FAILOVER_EP)));
}

UCS_TEST_P(test_device_failover, fail) {
    skip_if_not_rc_gda();
    skip_if_no_cuda();
    ASSERT_UCS_OK(failover_put(0x1111111111111111lu, 0x2222222222222222lu));
    check_put_fails_after_fail();
}

UCS_TEST_P(test_device_failover, pause_and_fail) {
    skip_if_not_rc_gda();
    skip_if_no_cuda();
    ASSERT_UCS_OK(failover_put(0x1111111111111111lu, 0x2222222222222222lu));
    pause(m_sender->ep(FAILOVER_EP));
    check_put_fails_after_fail();
}

UCS_TEST_P(test_device_failover, cleanup_without_cuda_context) {
    CUresult ctx_status = CUDA_ERROR_UNKNOWN;
    CUcontext cuda_ctx  = nullptr;

    skip_if_not_rc_gda();
    skip_if_no_cuda();
    ASSERT_UCS_OK(failover_put(0x1111111111111111lu, 0x2222222222222222lu));
    pause(m_sender->ep(FAILOVER_EP));

    std::thread([&]() {
        ctx_status = cuCtxGetCurrent(&cuda_ctx);
        if ((ctx_status != CUDA_SUCCESS) || (cuda_ctx != nullptr)) {
            return;
        }

        uct_test::cleanup();
    }).join();

    EXPECT_EQ(CUDA_SUCCESS, ctx_status);
    EXPECT_EQ(nullptr, cuda_ctx);
}

UCS_TEST_P(test_device_failover, fail_without_device_ep) {
    skip_if_not_rc_gda();
    EXPECT_EQ(0u, pause(m_receiver->ep(FAILOVER_EP)));
    EXPECT_UCS_OK(uct_ep_failover_fail(m_receiver->ep(FAILOVER_EP)));
}

UCS_TEST_P(test_device_failover, without_flag) {
    uct_device_ep_h dev_ep;
    uint32_t rx_token;
    size_t length = sizeof(rx_token);

    skip_if_not_rc_gda();
    ASSERT_UCS_OK(get_device_ep(m_sender->ep(0), &dev_ep));
    EXPECT_EQ(UCS_ERR_INVALID_PARAM,
              uct_ep_failover_pause(m_sender->ep(0), &rx_token, &length));
    EXPECT_EQ(UCS_ERR_INVALID_PARAM, uct_ep_failover_fail(m_sender->ep(0)));
}

UCS_TEST_P(test_device_failover, unsupported) {
    uct_device_ep_h dev_ep;
    uint32_t rx_token;
    size_t length = sizeof(rx_token);

    if (has_transport("rc_gda")) {
        UCS_TEST_SKIP_R("rc_gda supports failover");
    }

    ASSERT_UCS_OK(get_device_ep(m_sender->ep(0), &dev_ep,
                                UCT_EP_GET_DEVICE_EP_FLAG_FAILOVER));
    EXPECT_EQ(UCS_ERR_UNSUPPORTED,
              uct_ep_failover_pause(m_sender->ep(0), &rx_token, &length));
    EXPECT_EQ(UCS_ERR_UNSUPPORTED, uct_ep_failover_fail(m_sender->ep(0)));
}

_UCT_INSTANTIATE_TEST_CASE(test_device_failover, rc_gda)
_UCT_INSTANTIATE_TEST_CASE(test_device_failover, cuda_ipc)
