/**
 * Copyright (C) Advanced Micro Devices, Inc. 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#include <common/test.h>

#include <hip_runtime.h>

#include <atomic>
#include <functional>
#include <vector>

extern "C" {
#include <uct/rocm/base/rocm_base.h>
#include <uct/rocm/ipc/rocm_ipc_cache.h>
#include <uct/rocm/ipc/rocm_ipc_iface.h>
#include <ucs/sys/sys.h>
#include <ucs/time/time.h>
}


class test_rocm_ipc_cache : public ucs::test {
protected:
    /* Owner side of an exported allocation with a test-controlled signal */
    struct exported_buffer {
        void               *ptr;
        hsa_signal_t       signal;
        uct_rocm_ipc_key_t key;
        void               *mapped;
    };

    /* Occupies the runtime thread that runs every signal async handler */
    class async_thread_blocker {
    public:
        async_thread_blocker() : m_entered(false), m_release(false),
                                 m_done(false)
        {
            m_signal.handle = 0;
        }

        ~async_thread_blocker()
        {
            release();
        }

        void block()
        {
            ASSERT_EQ(HSA_STATUS_SUCCESS,
                      hsa_signal_create(1, 0, NULL, &m_signal));
            ASSERT_EQ(HSA_STATUS_SUCCESS,
                      hsa_amd_signal_async_handler(m_signal,
                                                   HSA_SIGNAL_CONDITION_EQ, 0,
                                                   handler, this));
            hsa_signal_store_screlease(m_signal, 0);
            ASSERT_TRUE(wait_for([this]() { return m_entered.load(); }));
        }

        void release()
        {
            if (m_signal.handle == 0) {
                return;
            }

            m_release = true;
            if (m_entered) {
                EXPECT_TRUE(wait_for([this]() { return m_done.load(); }));
            }
            hsa_signal_destroy(m_signal);
            m_signal.handle = 0;
        }

    private:
        static bool handler(hsa_signal_value_t value, void *arg)
        {
            async_thread_blocker *self = static_cast<async_thread_blocker*>(
                    arg);

            self->m_entered = true;
            while (!self->m_release) {
                sched_yield();
            }
            self->m_done = true;
            return false;
        }

        hsa_signal_t      m_signal;
        std::atomic<bool> m_entered;
        std::atomic<bool> m_release;
        std::atomic<bool> m_done;
    };

    void init() override
    {
        static pid_t next_pid = 0x40000000;

        ucs::test::init();
        if ((uct_rocm_base_init() != HSA_STATUS_SUCCESS) ||
            (hipSetDevice(0) != hipSuccess)) {
            UCS_TEST_SKIP_R("ROCm is unavailable");
        }

        if (!uct_rocm_ipc_signal_invalidate_enabled()) {
            UCS_TEST_SKIP_R("ROCm IPC signal invalidation is disabled");
        }

        const char *legacy = getenv("HSA_ENABLE_IPC_MODE_LEGACY");
        if ((legacy != NULL) && !strcmp(legacy, "1")) {
            UCS_TEST_SKIP_R("ROCm legacy IPC mode does not defer detach");
        }

        /* Owner PID is only a cache key, so each test gets its own cache */
        m_pid = next_pid++;
    }

    void cleanup() override
    {
        /* Detach every mapping before its allocation is freed */
        for (exported_buffer &buf : m_buffers) {
            if (buf.mapped != NULL) {
                hsa_signal_store_screlease(buf.signal, -1000000);
            }
        }
        for (exported_buffer &buf : m_buffers) {
            if (buf.mapped != NULL) {
                EXPECT_TRUE(wait_for([&buf]() {
                    return !is_attached(buf.mapped, buf.key.length);
                }));
            }
        }

        for (exported_buffer &buf : m_buffers) {
            hsa_signal_destroy(buf.signal);
            EXPECT_EQ(hipSuccess, hipFree(buf.ptr));
        }
        m_buffers.clear();

        ucs::test::cleanup();
    }

    static bool wait_for(const std::function<bool()> &cond)
    {
        ucs_time_t deadline = ucs_get_time() +
                              ucs_time_from_sec(10.0 * ucs::test_time_multiplier());

        while (!cond()) {
            if (ucs_get_time() > deadline) {
                return false;
            }
            usleep(1000);
        }

        return true;
    }

    static bool is_attached(void *mapped, size_t length)
    {
        hsa_amd_pointer_info_t info = {};

        /* A dma-buf IPC import is reported as a graphics allocation */
        info.size = sizeof(info);
        return (hsa_amd_pointer_info(mapped, &info, NULL, NULL, NULL) ==
                HSA_STATUS_SUCCESS) &&
               ((info.type == HSA_EXT_POINTER_TYPE_IPC) ||
                (info.type == HSA_EXT_POINTER_TYPE_GRAPHICS)) &&
               (info.agentBaseAddress == mapped) &&
               (info.sizeInBytes == length);
    }

    exported_buffer &export_buffer(size_t length, uint64_t export_seq)
    {
        exported_buffer buf = {};
        hsa_amd_pointer_type_t mem_type;
        hsa_agent_t agent;
        void *base;
        size_t size;

        EXPECT_EQ(hipSuccess, hipMalloc(&buf.ptr, length));
        EXPECT_EQ(HSA_STATUS_SUCCESS,
                  uct_rocm_base_get_ptr_info(buf.ptr, length, &base, &size,
                                             &mem_type, &agent, NULL));
        EXPECT_EQ(HSA_STATUS_SUCCESS,
                  hsa_amd_ipc_memory_create(base, size, &buf.key.ipc));
        EXPECT_EQ(HSA_STATUS_SUCCESS,
                  hsa_amd_signal_create(1, 0, NULL, HSA_AMD_SIGNAL_IPC,
                                        &buf.signal));
        EXPECT_EQ(HSA_STATUS_SUCCESS,
                  hsa_amd_ipc_signal_create(buf.signal, &buf.key.ipc_signal));

        buf.key.export_seq = export_seq;
        buf.key.address    = (uintptr_t)base;
        buf.key.length     = size;
        buf.key.dev_num    = uct_rocm_base_get_dev_num(agent);
        buf.key.pid        = m_pid;
        buf.key.pid_ns     = ucs_sys_get_ns(UCS_SYS_NS_TYPE_PID);

        m_buffers.push_back(buf);
        return m_buffers.back();
    }

    void map(exported_buffer &buf)
    {
        ASSERT_UCS_OK(uct_rocm_ipc_cache_map_memhandle(&buf.key, &buf.mapped,
                                                       NULL));
        ASSERT_TRUE(is_attached(buf.mapped, buf.key.length));
    }

    /* Signal value the owner stores when it releases the allocation */
    static void owner_free(exported_buffer &buf)
    {
        hsa_signal_store_screlease(buf.signal,
                                   -(hsa_signal_value_t)buf.key.export_seq);
    }

    /* The deferral holds only until the detach timer expires */
    static bool within_detach_delay(ucs_time_t start)
    {
        return (ucs_get_time() - start) <
               ucs_time_from_sec(uct_rocm_ipc_signal_detach_delay());
    }

    pid_t                        m_pid;
    std::vector<exported_buffer> m_buffers;
};


/* A detach inside one process also deletes the exporter's own GEM handle, so
 * every buffer is allocated before the first detach. */
UCS_TEST_F(test_rocm_ipc_cache, lookup_before_callback_defers_detach) {
    async_thread_blocker blocker;
    hsa_signal_t released_signal;
    uct_rocm_ipc_key_t lookup_key;
    void *mapped;

    m_buffers.reserve(3);
    exported_buffer &freed = export_buffer(UCS_MBYTE * 2, 10);
    exported_buffer &older = export_buffer(UCS_MBYTE * 4, 5);
    exported_buffer &newer = export_buffer(UCS_MBYTE * 6, 11);

    /* The runtime fails to attach an IPC signal a second time in the process
     * that holds it, so the lookup key carries another released signal. The
     * cache detects the release through the signal of its own region. */
    ASSERT_EQ(HSA_STATUS_SUCCESS,
              hsa_amd_signal_create(0, 0, NULL, HSA_AMD_SIGNAL_IPC,
                                    &released_signal));
    lookup_key = freed.key;
    ASSERT_EQ(HSA_STATUS_SUCCESS,
              hsa_amd_ipc_signal_create(released_signal,
                                        &lookup_key.ipc_signal));
    map(freed);

    blocker.block();
    owner_free(freed);

    /* The cache sees the release before its signal handler can run */
    ucs_time_t free_time = ucs_get_time();
    EXPECT_EQ(UCS_ERR_INVALID_ADDR,
              uct_rocm_ipc_cache_map_memhandle(&lookup_key, &mapped, NULL));
    if (within_detach_delay(free_time)) {
        EXPECT_TRUE(is_attached(freed.mapped, freed.key.length));
    }
    blocker.release();

    /* Traffic to an allocation exported before the free keeps the mapping */
    map(older);
    if (within_detach_delay(free_time)) {
        EXPECT_TRUE(is_attached(freed.mapped, freed.key.length));
    }

    /* A key exported after the free releases it */
    map(newer);
    EXPECT_FALSE(is_attached(freed.mapped, freed.key.length));
    freed.mapped = NULL;

    hsa_signal_destroy(released_signal);
}

UCS_TEST_F(test_rocm_ipc_cache, freed_mapping_detached_without_map) {
    exported_buffer &freed = export_buffer(UCS_MBYTE * 2, 20);

    map(freed);
    owner_free(freed);

    EXPECT_TRUE(wait_for([&freed]() {
        return !is_attached(freed.mapped, freed.key.length);
    }));
    freed.mapped = NULL;
}
