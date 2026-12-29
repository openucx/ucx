/**
 * Copyright (C) Dmitry Spikhalsky 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#include <common/test.h>

extern "C" {
#include <uct/cuda/base/cuda_iface.h>
#include <ucs/async/eventfd.h>
}

#include <cuda.h>
#include <atomic>
#include <thread>
#include <unistd.h>


class test_cuda_event_arm : public ucs::test {
protected:
    void init() override
    {
        CUdevice device;
        int num_devices;

        ucs::test::init();
        m_iface.eventfd = UCS_ASYNC_EVENTFD_INVALID_FD;

        ASSERT_EQ(CUDA_SUCCESS, cuInit(0));
        ASSERT_EQ(CUDA_SUCCESS, cuDeviceGetCount(&num_devices));
        if (num_devices == 0) {
            UCS_TEST_SKIP_R("no cuda devices available");
        }

        ASSERT_EQ(CUDA_SUCCESS, cuDeviceGet(&device, 0));
        ASSERT_EQ(CUDA_SUCCESS, cuDevicePrimaryCtxRetain(&m_ctx, device));
        ASSERT_EQ(CUDA_SUCCESS, cuCtxPushCurrent(m_ctx));
        m_device              = device;
        m_ctx_rsc.cuda_device = CU_DEVICE_INVALID;

        ASSERT_UCS_OK(ucs_async_eventfd_create(&m_iface.eventfd));
        ucs_queue_head_init(&m_iface.active_queue);
        uct_cuda_base_queue_desc_init(&m_q_desc);
        ASSERT_UCS_OK(uct_cuda_base_init_stream(&m_q_desc.stream));
        ASSERT_EQ(CUDA_SUCCESS,
                  cuEventCreate(&m_event.event, CU_EVENT_DISABLE_TIMING));
        ucs_queue_push(&m_q_desc.event_queue, &m_event.queue);
        ucs_queue_push(&m_iface.active_queue, &m_q_desc.queue);
    }

    void cleanup() override
    {
        if (m_ctx != NULL) {
            m_blocked = false;
            destroy_queue();
            EXPECT_EQ(CUDA_SUCCESS, cuEventDestroy(m_event.event));
            /* Callbacks may still use the event fd if the test failed */
            EXPECT_EQ(CUDA_SUCCESS, cuCtxSynchronize());
            ucs_async_eventfd_destroy(m_iface.eventfd);
            EXPECT_EQ(CUDA_SUCCESS, cuCtxPopCurrent(NULL));
            EXPECT_EQ(CUDA_SUCCESS, cuDevicePrimaryCtxRelease(m_device));
        }

        ucs::test::cleanup();
    }

    static void CUDA_CB wait_unblocked(void *arg)
    {
        while (*reinterpret_cast<std::atomic<bool>*>(arg)) {
            usleep(100);
        }
    }

    /* Leave an outstanding event on the stream */
    void post_blocked_event()
    {
        m_blocked = true;
        ASSERT_EQ(CUDA_SUCCESS, cuLaunchHostFunc(m_q_desc.stream,
                                                 wait_unblocked, &m_blocked));
        ASSERT_EQ(CUDA_SUCCESS, cuEventRecord(m_event.event, m_q_desc.stream));
    }

    void destroy_queue()
    {
        if (m_q_desc.stream != NULL) {
            /* Avoid a warning about the outstanding event */
            ucs_queue_head_init(&m_q_desc.event_queue);
            uct_cuda_base_queue_desc_destroy(&m_ctx_rsc, &m_q_desc);
            m_q_desc.stream = NULL;
        }
    }

    ucs_status_t arm()
    {
        return uct_cuda_base_iface_event_fd_arm(&m_iface.super.super, 0);
    }

    /* Complete all work on the stream and return how many wakeups it sent */
    uint64_t complete_and_count_wakeups()
    {
        m_blocked = false;
        EXPECT_EQ(CUDA_SUCCESS, cuStreamSynchronize(m_q_desc.stream));
        return count_wakeups();
    }

    uint64_t count_wakeups()
    {
        uint64_t count = 0;

        EXPECT_EQ(sizeof(count), read(m_iface.eventfd, &count, sizeof(count)));
        return count;
    }

    CUcontext             m_ctx     = NULL;
    CUdevice              m_device  = CU_DEVICE_INVALID;
    uct_cuda_iface_t      m_iface   = {};
    uct_cuda_queue_desc_t m_q_desc  = {};
    uct_cuda_event_desc_t m_event   = {};
    uct_cuda_ctx_rsc_t    m_ctx_rsc = {};
    std::atomic<bool>     m_blocked{false};
};

UCS_TEST_F(test_cuda_event_arm, single_wakeup_callback)
{
    /* The second iteration checks that a new callback is enqueued after the
     * previous one was called */
    for (int i = 0; i < 2; ++i) {
        post_blocked_event();
        for (int j = 0; j < 100; ++j) {
            ASSERT_UCS_OK(arm());
        }

        EXPECT_EQ(1u, complete_and_count_wakeups());
        EXPECT_EQ(UCS_ERR_BUSY, arm());
    }
}

UCS_TEST_F(test_cuda_event_arm, destroy_waits_for_wakeup_callback)
{
    post_blocked_event();
    ASSERT_UCS_OK(arm());

    std::thread unblock([this]() {
        usleep(50000);
        m_blocked = false;
    });
    destroy_queue();
    EXPECT_EQ(1u, count_wakeups());
    unblock.join();
}
