/**
 * Copyright (C) SambaNova Systems, 2026. ALL RIGHTS RESERVED.
 * See file LICENSE for terms.
 */

#include <ucm/api/ucm.h>
#include <common/mem_buffer.h>
#include <common/test.h>

#include <atomic>
#include <chrono>
#include <dlfcn.h>
#include <thread>
#include <vector>


class rdu_hooks : public ucs::test {
protected:
    struct mem_event {
        void              *address;
        size_t            size;
        ucs_memory_type_t mem_type;
    };

    using mem_event_vec_t = std::vector<mem_event>;

    struct range {
        const void *address;
        size_t     size;
    };

    using range_vec_t = std::vector<range>;

    typedef void (*mapping_cb_t)(const void *bar2_va, size_t size,
                                 uint32_t rdu_id, bool mapped, void *arg);
    typedef void (*foreach_mapping_func_t)(mapping_cb_t cb, void *arg);

    virtual void init()
    {
        ucs::test::init();

        if (!mem_buffer::is_rdu_supported()) {
            UCS_TEST_SKIP_R("RDU memory is not supported");
        }

        ASSERT_UCS_OK(ucm_set_event_handler(UCM_EVENT_MEM_TYPE_ALLOC, 0,
                                            mem_event_callback,
                                            &m_alloc_events));
        ASSERT_UCS_OK(ucm_set_event_handler(UCM_EVENT_MEM_TYPE_FREE, 0,
                                            mem_event_callback,
                                            &m_free_events));
    }

    virtual void cleanup()
    {
        ucm_unset_event_handler(UCM_EVENT_MEM_TYPE_FREE, mem_event_callback,
                                &m_free_events);
        ucm_unset_event_handler(UCM_EVENT_MEM_TYPE_ALLOC, mem_event_callback,
                                &m_alloc_events);
        ucs::test::cleanup();
    }

    /* Find the event of a buffer. Only the allocation hook reports the
     * requested range; the free event reports the size from the runtime, which
     * may be rounded up, and existing allocations are reported as part of the
     * RDU device mapping, so for them the event only has to contain the
     * buffer. */
    static void check_event(const mem_event_vec_t &events,
                            const std::string &name, void *ptr, size_t size,
                            bool exact)
    {
        for (const auto &event : events) {
            if (exact ? ((event.address == ptr) && (event.size == size)) :
                        ((event.address <= ptr) &&
                         (UCS_PTR_BYTE_OFFSET(event.address, event.size) >=
                          UCS_PTR_BYTE_OFFSET(ptr, size)))) {
                EXPECT_EQ(UCS_MEMORY_TYPE_UNKNOWN, event.mem_type);
                return;
            }
        }

        ADD_FAILURE() << "could not find memory " << name << " event for "
                      << ptr << " size " << size;
    }

    void test_alloc_free(size_t size, mem_buffer::rdu_mem_kind kind)
    {
        void *ptr = mem_buffer::allocate_rdu(size, kind);

        check_event(m_alloc_events, "alloc", ptr, size, true);
        EXPECT_TRUE(m_free_events.empty());

        mem_buffer::release(ptr, UCS_MEMORY_TYPE_RDU);
        check_event(m_free_events, "free", ptr, size, false);
    }

    void test_existing_alloc(size_t size, mem_buffer::rdu_mem_kind kind)
    {
        const int events_mask = UCM_EVENT_MEM_TYPE_ALLOC |
                                UCM_EVENT_FLAG_EXISTING_ALLOC;
        void *ptr             = mem_buffer::allocate_rdu(size, kind);
        mem_event_vec_t events;

        /* The handler receives allocations made before it was registered */
        ASSERT_UCS_OK(ucm_set_event_handler(events_mask, 0, mem_event_callback,
                                            &events));
        check_event(events, "existing alloc", ptr, size, false);

        ucm_unset_event_handler(UCM_EVENT_MEM_TYPE_ALLOC, mem_event_callback,
                                &events);
        mem_buffer::release(ptr, UCS_MEMORY_TYPE_RDU);
    }

    static bool overlaps(const range &r, const void *ptr, size_t size)
    {
        return (r.address < UCS_PTR_BYTE_OFFSET(ptr, size)) &&
               (ptr < UCS_PTR_BYTE_OFFSET(r.address, r.size));
    }

    /* Mapped BAR2 slots which overlap a range, from the runtime. Skip the
     * test if the runtime does not report BAR2 mappings. */
    static range_vec_t mapped_slots(const void *ptr, size_t size)
    {
        struct ctx {
            range       want;
            range_vec_t found;
        } c                  = {{ptr, size}, {}};
        auto foreach_mapping = reinterpret_cast<foreach_mapping_func_t>(
                dlsym(RTLD_DEFAULT, "rdu_foreach_bar2_mapping"));

        if (foreach_mapping == NULL) {
            UCS_TEST_SKIP_R("the runtime does not report BAR2 mappings");
        }

        foreach_mapping(
                [](const void *va, size_t len, uint32_t rdu_id, bool mapped,
                   void *arg) {
                    ctx *c     = static_cast<ctx*>(arg);
                    range slot = {va, len};
                    if (mapped &&
                        overlaps(slot, c->want.address, c->want.size)) {
                        c->found.push_back(slot);
                    }
                },
                &c);
        return c.found;
    }

    static bool contains(const range_vec_t &slots, const range &slot)
    {
        for (const auto &s : slots) {
            if ((s.address == slot.address) && (s.size == slot.size)) {
                return true;
            }
        }

        return false;
    }

    static void mem_event_callback(ucm_event_type_t event_type,
                                   ucm_event_t *event, void *arg)
    {
        mem_event_vec_t *events = reinterpret_cast<mem_event_vec_t*>(arg);

        events->push_back({event->mem_type.address, event->mem_type.size,
                           event->mem_type.mem_type});
    }

    mem_event_vec_t m_alloc_events;
    mem_event_vec_t m_free_events;
};

UCS_TEST_F(rdu_hooks, alloc_free_hbm) {
    test_alloc_free(UCS_MBYTE, mem_buffer::rdu_mem_kind::HBM);
}

UCS_TEST_F(rdu_hooks, alloc_free_ddr) {
    test_alloc_free(UCS_MBYTE, mem_buffer::rdu_mem_kind::DDR);
}

UCS_TEST_F(rdu_hooks, alloc_free_small) {
    test_alloc_free(64, mem_buffer::rdu_mem_kind::HBM);
}

UCS_TEST_F(rdu_hooks, existing_alloc_hbm) {
    test_existing_alloc(UCS_MBYTE, mem_buffer::rdu_mem_kind::HBM);
}

UCS_TEST_F(rdu_hooks, existing_alloc_ddr) {
    test_existing_alloc(UCS_MBYTE, mem_buffer::rdu_mem_kind::DDR);
}

/* An allocation which maps a new BAR2 slot reports the whole slot, and its
 * release, if it unmaps the slot, reports the slot as freed. This is how
 * memory mapped by the runtime without rdu_malloc() (e.g. tensors and PEF
 * segments) reaches the memory type and registration caches. */
UCS_TEST_F(rdu_hooks, bar2_slot_map_unmap) {
    const size_t size         = UCS_MBYTE;
    range_vec_t mapped_before = mapped_slots(NULL, SIZE_MAX);
    void *ptr = mem_buffer::allocate_rdu(size, mem_buffer::rdu_mem_kind::HBM);
    range_vec_t slots = mapped_slots(ptr, size);
    range_vec_t new_slots;

    EXPECT_FALSE(slots.empty()) << "no mapped BAR2 slot holds " << ptr;
    for (const auto &slot : slots) {
        if (!contains(mapped_before, slot)) {
            new_slots.push_back(slot);
            check_event(m_alloc_events, "slot alloc", (void*)slot.address,
                        slot.size, true);
        }
    }

    mem_buffer::release(ptr, UCS_MEMORY_TYPE_RDU);
    if (new_slots.empty()) {
        UCS_TEST_SKIP_R("the BAR2 slot of the buffer was already mapped");
    }

    range_vec_t mapped_after = mapped_slots(ptr, size);
    for (const auto &slot : new_slots) {
        if (!contains(mapped_after, slot)) {
            check_event(m_free_events, "slot free", (void*)slot.address,
                        slot.size, true);
        }
    }
}

/* Releasing a buffer whose BAR2 slot stays mapped reports the range as memory
 * of unknown type again, after the release event: the runtime can reuse the
 * address without another event, so the range must not be dropped from the
 * memory type cache. */
UCS_TEST_F(rdu_hooks, free_reports_range_unknown) {
    const size_t size = UCS_MBYTE;
    void *keep = mem_buffer::allocate_rdu(size, mem_buffer::rdu_mem_kind::HBM);
    void *ptr  = mem_buffer::allocate_rdu(size, mem_buffer::rdu_mem_kind::HBM);
    size_t num_alloc_events;

    num_alloc_events = m_alloc_events.size();
    mem_buffer::release(ptr, UCS_MEMORY_TYPE_RDU);
    check_event(m_free_events, "free", ptr, size, false);

    mem_event_vec_t events(m_alloc_events.begin() + num_alloc_events,
                           m_alloc_events.end());
    check_event(events, "alloc after free", ptr, size, false);
    mem_buffer::release(keep, UCS_MEMORY_TYPE_RDU);
}

/* Removing a handler while a BAR2 slot event runs it waits for the event to
 * finish, so the handler and its argument are not released under it (e.g. a
 * registration cache destroyed by another thread). The handler holds the first
 * slot event for a while, and the main thread removes it meanwhile. The buffer
 * is released by the runtime directly, since the release hook holds the event
 * lock itself, and would hide a slot event which does not take it. */
UCS_TEST_F(rdu_hooks, unset_handler_waits_for_slot_event) {
    struct holder {
        range             slot;
        std::atomic<bool> entered{false};
        std::atomic<bool> unset_returned{false};
        std::atomic<bool> unset_during_cb{false};

        static void
        cb(ucm_event_type_t event_type, ucm_event_t *event, void *arg)
        {
            holder *h = static_cast<holder*>(arg);

            /* Hold only the event of the slot, not the one of the release
             * hook */
            if ((event->mem_type.address != h->slot.address) ||
                (event->mem_type.size != h->slot.size) ||
                h->entered.exchange(true)) {
                return;
            }

            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            h->unset_during_cb = h->unset_returned.load();
        }
    } h;
    const size_t size         = UCS_MBYTE;
    range_vec_t mapped_before = mapped_slots(NULL, SIZE_MAX);
    void *ptr = mem_buffer::allocate_rdu(size, mem_buffer::rdu_mem_kind::HBM);
    bool new_slot = false;

    for (const auto &slot : mapped_slots(ptr, size)) {
        if (!new_slot && !contains(mapped_before, slot)) {
            h.slot   = slot;
            new_slot = true;
        }
    }

    if (!new_slot) {
        mem_buffer::release(ptr, UCS_MEMORY_TYPE_RDU);
        UCS_TEST_SKIP_R("the BAR2 slot of the buffer was already mapped");
    }

    ASSERT_UCS_OK(ucm_set_event_handler(UCM_EVENT_MEM_TYPE_FREE, 0, h.cb, &h));
    std::thread releaser([ptr]() { mem_buffer::release_rdu_unhooked(ptr); });

    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!h.entered && (std::chrono::steady_clock::now() < deadline)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    ucm_unset_event_handler(UCM_EVENT_MEM_TYPE_FREE, h.cb, &h);
    h.unset_returned = true;
    releaser.join();

    if (!h.entered) {
        UCS_TEST_SKIP_R("another mapping still uses the BAR2 slot");
    }

    EXPECT_FALSE(h.unset_during_cb)
            << "ucm_unset_event_handler() returned while the handler was "
               "running";
}
