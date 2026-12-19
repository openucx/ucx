/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
 * Copyright (C) Intel Corporation, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#define __STDC_LIMIT_MACROS

#include <ucm/api/ucm.h>

#include <ucs/arch/atomic.h>
#include <ucs/type/status.h>
#include <common/test.h>
#include <common/test_helpers.h>
#include <pthread.h>
#include <sstream>
#include <stdint.h>
#include <dlfcn.h>
#include <libgen.h>

extern "C" {
#include <ucs/time/time.h>
#include <ucm/malloc/malloc_hook.h>
#include <ucm/bistro/bistro.h>
#include <ucm/mmap/mmap.h>
#include <ucm/util/reloc.h>
#include <ucs/sys/sys.h>
#ifdef HAVE_MALLOC_H
#include <malloc.h>
#endif
}

#if HAVE_MALLOC_SET_STATE && HAVE_MALLOC_GET_STATE
#  define HAVE_MALLOC_STATES 1
#endif /* HAVE_MALLOC_SET_STATE && HAVE_MALLOC_GET_STATE */

#define EXPECT_INCREASED(_value, _prev, _size, _name)  \
    {                                                  \
        EXPECT_GE(_value, (_prev) + (_size)) << _name; \
        _prev = _value;                                \
    }


class malloc_hook_test_no_events : public ucs::test {
protected:
    virtual ~malloc_hook_test_no_events()
    {
    }

    static void empty_event_callback(ucm_event_type_t event_type,
                                     ucm_event_t *event, void *arg)
    {
    }

    virtual void init()
    {
        ucs::test::init();
        m_enable_events = ucm_global_opts.enable_events;
        ucm_global_opts.enable_events = 0;
    }

    virtual void cleanup()
    {
        ucm_global_opts.enable_events = m_enable_events;
        ucs::test::cleanup();
    }

    int m_enable_events;
};

UCS_TEST_F(malloc_hook_test_no_events, empty_event) {
    ucs_status_t status;
    status = ucm_set_event_handler(0, 0, empty_event_callback, NULL);
    ASSERT_UCS_OK(status);
    ucm_unset_event_handler(0, empty_event_callback, NULL);
}


template <class T>
class mhook_thread {
public:
    mhook_thread(T *test): m_test(test)
    {
        pthread_create(&m_thread, NULL, thread_func, reinterpret_cast<void*>(m_test));
    }

    ~mhook_thread() {
        join();
        delete m_test;
    }

    void join() {
        void *retval;
        pthread_join(m_thread, &retval);
    }

protected:
    T         *m_test;
    pthread_t m_thread;

    static void *thread_func(void *arg) {
        T *test = reinterpret_cast<T*>(arg);
        test->test();
        return NULL;
    }
};

template <class T>
class mmap_event {
public:
    mmap_event(T *test): m_test(test), m_events(0), m_external_events(0)
    {
    }

    ~mmap_event()
    {
        unset();
        unset_external();
    }

    ucs_status_t set(int events)
    {
        ucs_status_t status;

        status = ucm_set_event_handler(events, 0, mem_event_callback,
                                       reinterpret_cast<void*>(m_test));
        ASSERT_UCS_OK(status);
        m_events |= events;
        return status;
    }

    ucs_status_t set_external(int events)
    {
        ucm_set_external_event(events);
        m_external_events |= events;
        return UCS_OK;
    }

    void unset()
    {
        if (m_events) {
            ucm_unset_event_handler(m_events, mem_event_callback,
                                    reinterpret_cast<void*>(m_test));
            m_events = 0;
        }
    }

    void unset_external()
    {
        if (m_external_events) {
            ucm_unset_external_event(m_external_events);
            m_external_events = 0;
        }
    }

protected:
    T   *m_test;
    int m_events;
    int m_external_events;

    static void mem_event_callback(ucm_event_type_t event_type,
                                   ucm_event_t *event,
                                   void *arg)
    {
        T *test = reinterpret_cast<T*>(arg);
        test->mem_event(event_type, event);
    }
};


class malloc_hook : public ucs::test {
    friend class mmap_event<malloc_hook>;
protected:
    /* use template argument to call/not call vm_unmap handler */
    /* GCC 4.4.7 doesn't allow to define template static function
     * with integer template argument. using template inner class
     * to define static function */
    template <int C> class bistro_hook {
    public:
        static int munmap(void *addr, size_t length)
        {
            UCM_BISTRO_PROLOGUE;
            malloc_hook::bistro_call_counter++;
            if (C) {
                /* notify aggregate vm_munmap event only */
                ucm_vm_munmap(addr, length);
            }
            int res = (intptr_t)syscall(SYS_munmap, addr, length);
            UCM_BISTRO_EPILOGUE;
            return res;
        }

        static int madvise(void *addr, size_t length, int advise)
        {
            UCM_BISTRO_PROLOGUE;
            malloc_hook::bistro_call_counter++;
            if (C) {
                /* notify aggregate vm_munmap event only */
                ucm_vm_munmap(addr, length);
            }
            int res = (intptr_t)syscall(SYS_madvise, addr, length, advise);
            UCM_BISTRO_EPILOGUE;
            return res;
        }
    };

    class bistro_patch {
    public:
        bistro_patch(const char* symbol, void *hook)
        {
            ucs_status_t status;
            void *func_ptr = ucm_reloc_get_orig(symbol, hook);
            if (func_ptr == NULL) {
                UCS_TEST_ABORT("could not find " << symbol);
            }
            status = ucm_bistro_patch(func_ptr, hook, symbol, NULL, &m_rp);
            ASSERT_UCS_OK(status);
            EXPECT_NE((intptr_t)m_rp, 0);
        }

        ~bistro_patch()
        {
            ucm_bistro_restore(m_rp);
        }

        ucm_bistro_restore_point_t* rp()
        {
            return m_rp;
        }

    protected:
        ucm_bistro_restore_point_t *m_rp;
    };

    void mem_event(ucm_event_type_t event_type, ucm_event_t *event)
    {
        m_got_event = 1;
    }

    virtual void init() {
        ucs_status_t status;
        mmap_event<malloc_hook> event(this);

        ucs::skip_on_address_sanitizer();

        m_got_event = 0;
        ucm_malloc_state_reset(128 * 1024, 128 * 1024);
        malloc_trim(0);
        status = event.set(UCM_EVENT_VM_MAPPED);
        ASSERT_UCS_OK(status);

        for (;;) {
            void *ptr = malloc(small_alloc_size);
            if (m_got_event) {
                /* If the heap grew, the minimal size is the previous one */
                free(ptr);
                break;
            } else {
                m_pts.push_back(ptr);
            }
        }
        event.unset();
    }

public:
    static int            small_alloc_count;
    static const size_t   small_alloc_size = 10000;
    ucs::ptr_vector<void> m_pts;
    int                   m_got_event;
    static volatile int   bistro_call_counter;
};

static bool skip_on_bistro() {
    return (ucm_global_opts.mmap_hook_mode == UCM_MMAP_HOOK_BISTRO);
}

static bool skip_on_bistro_without_valgrind() {
    /* BISTRO is disabled under valgrind, we may run tests */
    return (skip_on_bistro() && !RUNNING_ON_VALGRIND);
}

int malloc_hook::small_alloc_count            = 1000 / ucs::test_time_multiplier();
volatile int malloc_hook::bistro_call_counter = 0;

class test_thread {
public:
    test_thread(const std::string& name, int num_threads, pthread_barrier_t *barrier,
                malloc_hook *test, void (test_thread::*test_func)() = &test_thread::test) :
        m_name(name), m_num_threads(num_threads), m_barrier(barrier),
        m_map_size(0), m_unmap_size(0), m_test(test), m_event(this)
    {
        pthread_mutex_init(&m_stats_lock, NULL);
    }

    ~test_thread() {
        pthread_mutex_destroy(&m_stats_lock);
    }

    void test();
    void mem_event(ucm_event_type_t event_type, ucm_event_t *event);

private:
    typedef std::pair<void*, void*> range;

    bool is_ptr_in_range(void *ptr, size_t size, const std::vector<range> &ranges) {
        uintptr_t p = (uintptr_t)ptr;
        for (std::vector<range>::const_iterator iter = ranges.begin();
             iter != ranges.end(); ++iter) {
            uintptr_t begin = (uintptr_t)iter->first;
            uintptr_t end   = (uintptr_t)iter->second;
            if ((p >= begin) && (p < end)) {
                return true;
            }
        }
        return false;
    }

    static pthread_mutex_t   lock;
    static pthread_barrier_t barrier;

    std::string        m_name;
    int                m_num_threads;
    pthread_barrier_t  *m_barrier;

    pthread_mutex_t    m_stats_lock;
    size_t             m_map_size;
    size_t             m_unmap_size;
    std::vector<range> m_map_ranges;
    std::vector<range> m_unmap_ranges;

    malloc_hook        *m_test;
    mmap_event<test_thread> m_event;
};

pthread_mutex_t test_thread::lock = PTHREAD_MUTEX_INITIALIZER;

void test_thread::mem_event(ucm_event_type_t event_type, ucm_event_t *event)
{
    pthread_mutex_lock(&m_stats_lock);
    switch (event_type) {
    case UCM_EVENT_VM_MAPPED:
        m_map_ranges.push_back(range(event->vm_mapped.address,
                                     (char*)event->vm_mapped.address + event->vm_mapped.size));
        m_map_size += event->vm_mapped.size;
        break;
    case UCM_EVENT_VM_UNMAPPED:
        m_unmap_ranges.push_back(range(event->vm_unmapped.address,
                                       (char*)event->vm_unmapped.address + event->vm_unmapped.size));
        m_unmap_size += event->vm_unmapped.size;
        break;
    default:
        break;
    }
    pthread_mutex_unlock(&m_stats_lock);
}

void test_thread::test() {
    static const size_t large_alloc_size = 40 * 1024 * 1024;
    ucs_status_t result;
    ucs::ptr_vector<void> old_ptrs;
    ucs::ptr_vector<void> new_ptrs;
    void *ptr_r;
    size_t small_map_size;
    const size_t small_alloc_size = malloc_hook::small_alloc_size;
    int num_ptrs_in_range;
    static volatile uint32_t total_ptrs_in_range = 0;
    char *test_str;

    /* Allocate some pointers with old heap manager */
    for (unsigned i = 0; i < 10; ++i) {
        old_ptrs.push_back(malloc(small_alloc_size));
    }

    ptr_r = malloc(small_alloc_size);

    m_map_ranges.reserve  ((m_test->small_alloc_count * 8 + 10) * m_num_threads);
    m_unmap_ranges.reserve((m_test->small_alloc_count * 8 + 10) * m_num_threads);

    total_ptrs_in_range = 0;

    pthread_barrier_wait(m_barrier);

    /* Install memory hooks */
    result = m_event.set(UCM_EVENT_VM_MAPPED|UCM_EVENT_VM_UNMAPPED);
    ASSERT_UCS_OK(result);

    /* Allocate small pointers with new heap manager */
    for (int i = 0; i < m_test->small_alloc_count; ++i) {
        new_ptrs.push_back(malloc(small_alloc_size));
    }
    small_map_size = m_map_size;

    /* If this test runs more than once, then sbrk may not really allocate new
     * memory
     */
    EXPECT_GT(m_map_size, 0lu) << m_name;

    num_ptrs_in_range = 0;
    for (ucs::ptr_vector<void>::const_iterator iter = new_ptrs.begin();
                    iter != new_ptrs.end(); ++iter)
    {
        if (is_ptr_in_range(*iter, small_alloc_size, m_map_ranges)) {
            ++num_ptrs_in_range;
        }
    }

    /* Need at least one ptr in the mapped ranges in one the threads */
    ucs_atomic_add32(&total_ptrs_in_range, num_ptrs_in_range);
    pthread_barrier_wait(m_barrier);

    EXPECT_GT(total_ptrs_in_range, 0u);

    /* Allocate large chunk */
    void *ptr = malloc(large_alloc_size);
    EXPECT_GE(m_map_size, large_alloc_size + small_map_size) << m_name;
    EXPECT_TRUE(is_ptr_in_range(ptr, large_alloc_size, m_map_ranges)) << m_name;
    EXPECT_GE(malloc_usable_size(ptr), large_alloc_size);

    free(ptr);
    EXPECT_GE(m_unmap_size, large_alloc_size) << m_name;
    /* coverity[pass_freed_arg] */
    EXPECT_TRUE(is_ptr_in_range(ptr, large_alloc_size, m_unmap_ranges)) << m_name;

    /* Test strdup */
    void *s = strdup("test");
    free(s);

    /* Test setenv */
    pthread_mutex_lock(&lock);
    setenv("TEST", "VALUE", 1);
    test_str = getenv("TEST");
    if (test_str != NULL) {
        EXPECT_EQ(std::string("VALUE"), test_str);
    } else {
        UCS_TEST_ABORT("getenv(\"TEST\") returned NULL");
    }
    pthread_mutex_unlock(&lock);

    /* Test username */
    ucs_get_user_name();

    /* Test usable size */
    EXPECT_GE(malloc_usable_size(ptr_r), small_alloc_size);

    /* Test realloc */
    ptr_r = realloc(ptr_r, small_alloc_size / 2);
    free(ptr_r);

    /* Test C++ allocations */
    {
        std::vector<char> vec(large_alloc_size, 0);
        ptr = &vec[0];
        EXPECT_TRUE(is_ptr_in_range(ptr, large_alloc_size, m_map_ranges)) << m_name;
    }

    /* coverity[use_after_free] - we don't dereference ptr, just search it*/
    EXPECT_TRUE(is_ptr_in_range(ptr, large_alloc_size, m_unmap_ranges)) << m_name;

    /* Release old pointers (should not crash) */
    old_ptrs.clear();

    m_map_ranges.clear();
    m_unmap_ranges.clear();

    /* Don't release pointers before other threads exit, so they will map new memory
     * and not reuse memory from other threads.
     */
    pthread_barrier_wait(m_barrier);

    /* This must be done when all other threads are inactive, otherwise we may leak */
#if HAVE_MALLOC_STATES
    if (!RUNNING_ON_VALGRIND) {
        pthread_mutex_lock(&lock);
        void *state = malloc_get_state();
        malloc_set_state(state);
        free(state);
        pthread_mutex_unlock(&lock);
    }
#endif /* HAVE_MALLOC_STATES */

    pthread_barrier_wait(m_barrier);

    /* Release new pointers  */
    new_ptrs.clear();

    /* Call several malloc routines */
    malloc_trim(0);

    ptr = malloc(large_alloc_size);

    free(ptr);

    /* shmat/shmdt */
    size_t shm_seg_size = ucs_get_page_size() * 2;
    int shmid = shmget(IPC_PRIVATE, shm_seg_size, IPC_CREAT | SHM_R | SHM_W);
    EXPECT_NE(-1, shmid) << strerror(errno);

    ptr = shmat(shmid, NULL, 0);
    EXPECT_NE(MAP_FAILED, ptr) << strerror(errno);

    shmdt(ptr);
    shmctl(shmid, IPC_RMID, NULL);

    EXPECT_TRUE(is_ptr_in_range(ptr, shm_seg_size, m_unmap_ranges));

    /* madvise(DONTNEED) */
    {
        ptr = mmap(NULL, shm_seg_size, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        ASSERT_NE(MAP_FAILED, ptr) << strerror(errno);
        madvise(ptr, shm_seg_size, MADV_DONTNEED);

        EXPECT_TRUE(is_ptr_in_range(ptr, shm_seg_size, m_unmap_ranges));
        munmap(ptr, shm_seg_size);
    }

    /* mremap(FIXED) */
    {
        ptr = mmap(NULL, shm_seg_size, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        EXPECT_NE(MAP_FAILED, ptr);
        memset(ptr, 'a', shm_seg_size);

        void *ptr2 = mmap(NULL, shm_seg_size, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        EXPECT_NE(MAP_FAILED, ptr2) << strerror(errno);
        memset(ptr2, 'b', shm_seg_size);

        ptr_r = mremap(ptr, shm_seg_size, shm_seg_size,
                       MREMAP_MAYMOVE | MREMAP_FIXED, ptr2);
        EXPECT_NE(MAP_FAILED, ptr_r) << strerror(errno);
        EXPECT_EQ(ptr2, ptr_r);
        EXPECT_TRUE(is_ptr_in_range(ptr, shm_seg_size, m_unmap_ranges));

        /* Check that the memory was remapped */
        EXPECT_EQ('a', *(char*)ptr_r);

        munmap(ptr2, shm_seg_size);
        /* coverity[pass_freed_arg] */
        EXPECT_TRUE(is_ptr_in_range(ptr2, shm_seg_size, m_unmap_ranges));
    }

    /* Print results */
    pthread_mutex_lock(&lock);
    UCS_TEST_MESSAGE << m_name
                     << ": small mapped: " << small_map_size
                     <<  ", total mapped: " << m_map_size
                     <<  ", total unmapped: " << m_unmap_size;
    std::cout.flush();
    pthread_mutex_unlock(&lock);

    m_event.unset();
}

UCS_TEST_SKIP_COND_F(malloc_hook, single_thread,
                     skip_on_bistro_without_valgrind()) {
    pthread_barrier_t barrier;
    pthread_barrier_init(&barrier, NULL, 1);
    {
        mhook_thread<test_thread>(new test_thread("single-thread", 1, &barrier, this));
    }
    pthread_barrier_destroy(&barrier);
}

UCS_TEST_SKIP_COND_F(malloc_hook, multi_threads,
                     skip_on_bistro_without_valgrind()) {
    typedef mhook_thread<test_thread> thread_t;

    static const int num_threads = 8;
    ucs::ptr_vector<thread_t> threads;
    pthread_barrier_t barrier;

    malloc_trim(0);

    pthread_barrier_init(&barrier, NULL, num_threads);
    for (int i = 0; i < num_threads; ++i) {
        std::stringstream ss;
        ss << "thread " << i << "/" << num_threads;
        threads.push_back(new thread_t(new test_thread(ss.str(), num_threads, &barrier, this)));
    }

    threads.clear();
    pthread_barrier_destroy(&barrier);
}

UCS_TEST_F(malloc_hook, asprintf) {
    /* Install memory hooks */
    (void)dlerror();
}

static bool is_malloc_reloc_active() {
    return (ucm_mmap_hook_mode() == UCM_MMAP_HOOK_RELOC) &&
           ucm_global_opts.enable_malloc_reloc &&
           !ucm_global_opts.enable_malloc_hooks;
}

/* Returns an exit code, since gtest assertions don't propagate from the child */
static int valloc_check_page_aligned()
{
    static const size_t sizes[] = {1, 100, 4096, 10000, 1 * UCS_MBYTE};
    const size_t page_size      = ucs_get_page_size();
    void *ptr;

    if (!is_malloc_reloc_active()) {
        fprintf(stderr, "malloc relocation is not active\n");
        return 2;
    }

    for (size_t i = 0; i < ucs_static_array_size(sizes); ++i) {
        ptr = valloc(sizes[i]);
        if ((ptr == NULL) || (((uintptr_t)ptr % page_size) != 0)) {
            fprintf(stderr, "valloc(%zu) returned %p\n", sizes[i], ptr);
            return 1;
        }
        memset(ptr, 0, sizes[i]);
        free(ptr);
    }

    return 0;
}

class malloc_hook_system : private ucs::clear_dontcopy_regions,
                           public malloc_hook {
};

/* valloc() is replaced only with malloc relocation, so check it in a new
 * process. "threadsafe" re-executes the binary, so it picks up the env vars;
 * the default "fast" style only forks and keeps the parent's hooks.
 */
UCS_TEST_SKIP_COND_F(malloc_hook_system, valloc_page_aligned,
                     RUNNING_ON_VALGRIND) {
    ucs::scoped_setenv hook_mode("UCX_MEM_MMAP_HOOK_MODE", "reloc");
    ucs::scoped_setenv malloc_hooks("UCX_MEM_MALLOC_HOOKS", "n");
    ucs::scoped_setenv malloc_reloc("UCX_MEM_MALLOC_RELOC", "y");
    std::string style = ::testing::GTEST_FLAG(death_test_style);

    ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
    EXPECT_EXIT(_exit(valloc_check_page_aligned()),
                ::testing::ExitedWithCode(0), "");
    ::testing::GTEST_FLAG(death_test_style) = style;
}

UCS_TEST_SKIP_COND_F(malloc_hook, fork, "broken") {
    static const int num_processes = 4;
    pthread_barrier_t barrier;
    std::vector<pid_t> pids;
    pid_t pid;

    for (int i = 0; i < num_processes; ++i) {
        pid = fork();
        if (pid == 0) {
            pthread_barrier_init(&barrier, NULL, 1);
            {
                std::stringstream ss;
                ss << "process " << i << "/" << num_processes;
                test_thread thread(ss.str(), 1, &barrier, this);
            }
            pthread_barrier_destroy(&barrier);
            throw ucs::exit_exception(HasFailure());
        }
        pids.push_back(pid);
    }

    for (int i = 0; i < num_processes; ++i) {
        int status;
        waitpid(pids[i], &status, 0);
        EXPECT_EQ(0, WEXITSTATUS(status)) << "Process " << i << " failed";
    }
}

class malloc_hook_cplusplus : public malloc_hook {
public:

    malloc_hook_cplusplus() :
        m_mapped_size(0), m_unmapped_size(0),
        m_dynamic_mmap_config(ucm_global_opts.enable_dynamic_mmap_thresh),
        m_event(this) {
    }

    ~malloc_hook_cplusplus() {
        ucm_global_opts.enable_dynamic_mmap_thresh = m_dynamic_mmap_config;
    }

    void set() {
        ucs_status_t status;
        status = m_event.set(UCM_EVENT_VM_MAPPED|UCM_EVENT_VM_UNMAPPED);
        ASSERT_UCS_OK(status);
    }

    void unset() {
        m_event.unset();
    }

    void mem_event(ucm_event_type_t event_type, ucm_event_t *event)
    {
        switch (event_type) {
        case UCM_EVENT_VM_MAPPED:
            m_mapped_size   += event->vm_mapped.size;
            break;
        case UCM_EVENT_VM_UNMAPPED:
            m_unmapped_size += event->vm_unmapped.size;
            break;
        default:
            break;
        }
    }

protected:
    double measure_alloc_time(size_t size, unsigned iters)
    {
        ucs_time_t start_time = ucs_get_time();
        for (unsigned i = 0; i < iters; ++i) {
            void *ptr = malloc(size);
            /* prevent the compiler from optimizing-out the memory allocation */
            *(volatile char*)ptr = '5';
            free(ptr);
        }
        return ucs_time_to_sec(ucs_get_time() - start_time);
    }

    void test_dynamic_mmap_thresh()
    {
        const size_t size = 8 * UCS_MBYTE;

        set();

        std::vector<std::string> strs;

        m_mapped_size = 0;
        while (m_mapped_size < size) {
            strs.push_back(std::string(size, 't'));
        }

        m_unmapped_size = 0;
        strs.clear();
        EXPECT_GE(m_unmapped_size, size);

        m_mapped_size = 0;
        while (m_mapped_size < size) {
            strs.push_back(std::string());
            strs.back().resize(size);
        }

        m_unmapped_size = 0;
        strs.clear();
        if (ucm_global_opts.enable_dynamic_mmap_thresh) {
            EXPECT_EQ(0ul, m_unmapped_size);
        } else {
            EXPECT_GE(m_unmapped_size, size);
        }

        unset();
    }

    size_t m_mapped_size;
    size_t m_unmapped_size;
    int    m_dynamic_mmap_config;
    mmap_event<malloc_hook_cplusplus> m_event;
};


class mmap_hooks {
public:
    mmap_hooks(const std::string& name, int num_threads, pthread_barrier_t *barrier):
        m_num_threads(num_threads), m_mapped_size(0), m_unmapped_size(0),
        m_search_ptr(NULL), m_is_ptr_found(false), m_name(name),
        m_barrier(barrier), m_event(this)
    {
        pthread_spin_init(&m_lock,0);
    }

    void mem_event(ucm_event_type_t event_type, ucm_event_t *event)
    {
        pthread_spin_lock(&m_lock);
        switch (event_type) {
        case UCM_EVENT_VM_MAPPED:
            m_mapped_size += event->vm_mapped.size;
            break;
        case UCM_EVENT_VM_UNMAPPED:
            m_unmapped_size += event->vm_unmapped.size;
            if (m_search_ptr == event->vm_unmapped.address) {
                m_is_ptr_found = true;
            }
            break;
        default:
            break;
        }
        pthread_spin_unlock(&m_lock);
    }

    void test()
    {
        /*
         * Test memory mapping functions which override an existing mapping
         */
        size_t size          = ucs_get_page_size() * 800;
        size_t mapped_size   = 0;
        size_t unmapped_size = 0;
        void *buffer;
        int shmid;
        ucs_status_t status;
        int num_threads;

        EXPECT_EQ(0u, m_mapped_size) << m_name;
        EXPECT_EQ(0u, m_unmapped_size) << m_name;

        status = m_event.set(UCM_EVENT_VM_MAPPED|UCM_EVENT_VM_UNMAPPED);
        ASSERT_UCS_OK(status);

        pthread_barrier_wait(m_barrier);

        /* 1. Map a large buffer */
        {
            buffer = mmap(NULL, size, PROT_READ|PROT_WRITE,
                                MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
            ASSERT_NE(MAP_FAILED, buffer) << strerror(errno);

            EXPECT_INCREASED(m_mapped_size, mapped_size, size, m_name);
            EXPECT_INCREASED(m_unmapped_size, unmapped_size, 0, m_name);
        }

        /*
         * 2. Map another buffer in the same place.
         *    Expected behavior: unmap event on the old buffer
         */
        {
            void *remap = mmap(buffer, size, PROT_READ|PROT_WRITE,
                               MAP_PRIVATE|MAP_ANONYMOUS|MAP_FIXED, -1, 0);
            ASSERT_EQ(buffer, remap);

            EXPECT_INCREASED(m_mapped_size, mapped_size, size, m_name);
            EXPECT_INCREASED(m_unmapped_size, unmapped_size, size, m_name);
        }

        /* 3. Create a shared memory segment */
        {
            shmid = shmget(IPC_PRIVATE, size, IPC_CREAT | SHM_R | SHM_W);
            ASSERT_NE(-1, shmid) << strerror(errno) << m_name;
        }

        /*
         * 4. Attach the segment at the same buffer address.
         *    Expected behavior: unmap event on the old buffer
         */
        {
            m_is_ptr_found = false;
            m_search_ptr   = buffer;

            /* Make sure every thread will have a unique value of 'buffer' - no
             * thread will release its buffer before all others already
             * allocated theirs */
            pthread_barrier_wait(m_barrier);

            /* adding 0x1 to 'buffer' with SHM_RND flag should still send event
             * for 'buffer', because it aligns to SHMLBA
             */
            void *shmaddr = shmat(shmid, (char*)buffer + 0x1, SHM_REMAP | SHM_RND);
            ASSERT_EQ(buffer, shmaddr) << m_name;

            if (SHMLBA > 0x1) {
                EXPECT_TRUE(m_is_ptr_found);
            }
            EXPECT_INCREASED(m_mapped_size, mapped_size, size, m_name);
            EXPECT_INCREASED(m_unmapped_size, unmapped_size, size, m_name);
        }

        /* 5. Detach the sysv segment */
        {
            shmdt(buffer);

            EXPECT_INCREASED(m_unmapped_size, unmapped_size, size, m_name);
        }

        /* 6. Remove the shared memory segment */
        {
            int ret = shmctl(shmid, IPC_RMID, NULL);
            ASSERT_NE(-1, ret) << strerror(errno);
        }

        /* 7. Unmap the buffer */
        {
            munmap(buffer, size);

            EXPECT_INCREASED(m_unmapped_size, unmapped_size, size, m_name);
        }

        /* 8. sbrk call - single thread only */
        if (!RUNNING_ON_VALGRIND && (m_num_threads < 2)) {
            num_threads = 0;
            ucs_sys_enum_threads(enum_threads_cb, &num_threads);
            // use sbrk() only if there are 3 threads in the system:
            //   1. main thread
            //   2. watchdog thread
            //   3. test thread
            // otherwise, another thread can call use malloc/free in same time,
            // leading to heap corruption

            if (num_threads <= 3) {
                /* valgrind failed when sbrk is called directly,
                 * also sbrk is not thread safe */

                /* sbrk call is used to extend/cut memory heap,
                 * don't add any evaluations between calls sbrk+/sbrk- - it
                 * may break heap */
                sbrk(size);
                sbrk(-size);

                EXPECT_INCREASED(m_mapped_size, mapped_size, size, m_name);
                EXPECT_INCREASED(m_unmapped_size, unmapped_size, size, m_name);
            }
        }
        pthread_barrier_wait(m_barrier);
    }

protected:
    int                     m_num_threads;
    size_t                  m_mapped_size;
    size_t                  m_unmapped_size;
    void                    *m_search_ptr;
    bool                    m_is_ptr_found;
    pthread_spinlock_t      m_lock;
    std::string             m_name;
    pthread_barrier_t       *m_barrier;
    mmap_event<mmap_hooks>  m_event;

    static ucs_status_t enum_threads_cb(pid_t tid, void *ctx)
    {
        (*(int*)ctx)++;
        return UCS_OK;
    }
};


UCS_TEST_F(malloc_hook_cplusplus, new_delete) {
    const size_t size = 8 * 1000 * 1000;

    set();

    {
        std::vector<char> vec1(size, 0);
        std::vector<char> vec2(size, 0);
        std::vector<char> vec3(size, 0);
    }

    {
        std::vector<char> vec1(size, 0);
        std::vector<char> vec2(size, 0);
        std::vector<char> vec3(size, 0);
    }

    malloc_trim(0);

    EXPECT_GE(m_unmapped_size, size);

    unset();
}

UCS_TEST_SKIP_COND_F(malloc_hook_cplusplus, dynamic_mmap_enable,
                     RUNNING_ON_VALGRIND || skip_on_bistro()) {
    EXPECT_TRUE(ucm_global_opts.enable_dynamic_mmap_thresh);
    test_dynamic_mmap_thresh();
}

UCS_TEST_SKIP_COND_F(malloc_hook_cplusplus, dynamic_mmap_disable,
                     skip_on_bistro_without_valgrind()) {
    ucm_global_opts.enable_dynamic_mmap_thresh = 0;

    test_dynamic_mmap_thresh();
}

extern "C" {
    int ucm_dlmallopt_get(int);
};

UCS_TEST_SKIP_COND_F(malloc_hook_cplusplus, mallopt,
                     skip_on_bistro_without_valgrind()) {

    int v;
    int trim_thresh, mmap_thresh;
    char *p;
    size_t size;

    /* This test can not be run with the other
     * tests because it assumes that malloc hooks
     * are not initialized
     */
    p = getenv("MALLOC_TRIM_THRESHOLD_");
    if (p == NULL) {
        UCS_TEST_SKIP_R("MALLOC_TRIM_THRESHOLD_ is not set");
    }
    trim_thresh = atoi(p);

    p = getenv("MALLOC_MMAP_THRESHOLD_");
    if (p == NULL) {
        UCS_TEST_SKIP_R("MALLOC_MMAP_THRESHOLD_ is not set");
    }
    mmap_thresh = atoi(p);

    /* make sure that rcache is explicitly disabled so
     * that the malloc hooks are installed after the setenv()
     */
    p = getenv("UCX_IB_RCACHE");
    if ((p == NULL) || (p[0] != 'n')) {
        UCS_TEST_SKIP_R("rcache must be disabled");
    }

    set();

    v = ucm_dlmallopt_get(M_TRIM_THRESHOLD);
    EXPECT_EQ(trim_thresh, v);

    v = ucm_dlmallopt_get(M_MMAP_THRESHOLD);
    EXPECT_EQ(mmap_thresh, v);

    /* give a lot of extra space since the same block
     * can be also used by other allocations
     */
    if (trim_thresh > 0) {
        size = trim_thresh/2;
    } else if (mmap_thresh > 0) {
        size = mmap_thresh/2;
    } else {
        size = 10 * 1024 * 1024;
    }

    UCS_TEST_MESSAGE << "trim_thresh=" << trim_thresh << " mmap_thresh=" << mmap_thresh <<
                        " allocating=" << size;
    p = new char [size];
    ASSERT_TRUE(p != NULL);
    delete [] p;

    EXPECT_EQ(m_unmapped_size, size_t(0));

    unset();
}

UCS_TEST_SKIP_COND_F(malloc_hook_cplusplus, mmap_ptrs, RUNNING_ON_VALGRIND) {
    ucm_global_opts.enable_dynamic_mmap_thresh = 0;
    set();

    const size_t   size    = ucm_dlmallopt_get(M_MMAP_THRESHOLD) * 2;
    const size_t   max_mem = ucs_min(ucs_get_phys_mem_size() / 4, 4 * UCS_GBYTE);
    const unsigned count   = ucs_min(400000ul, max_mem / size);
    const unsigned iters   = 100000;

    std::vector< std::vector<char> > ptrs;

    size_t large_blocks = 0;

    /* Allocate until we get MMAP event
     * Lock memory to avoid going to swap and ensure consistet test results.
     */
    while (m_mapped_size == 0) {
        std::vector<char> str(size, 'r');
        ptrs.push_back(std::move(str));
        ++large_blocks;
    }

    /* Remove memory off the heap top, to ensure the following large allocations
     * will use mmap()
     */
    malloc_trim(0);

    /* Measure allocation time with "clear" heap state */
    double alloc_time = measure_alloc_time(size, iters);
    UCS_TEST_MESSAGE << "With " << large_blocks << " large blocks:"
                     << " allocated " << iters << " buffers of " << size
                     << " bytes in " << alloc_time << " sec";

    /* Allocate many large strings to trigger mmap() based allocation. */
    ptrs.resize(count);
    for (unsigned i = 0; i < count; ++i) {
        ptrs[i].resize(size, 't');
        ++large_blocks;
    }

    /* Measure allocation time with many large blocks on the heap */
    bool success = false;
    unsigned attempt = 0;
    while (!success && (attempt < 5)) {
        double alloc_time_with_ptrs = measure_alloc_time(size, iters);
        UCS_TEST_MESSAGE << "With " << large_blocks << " large blocks:"
                         << " allocated " << iters << " buffers of " << size
                         << " bytes in " << alloc_time_with_ptrs << " sec";

        /* Allow up to 75% difference */
        success = (alloc_time < 0.25) || (alloc_time_with_ptrs < (1.75 * alloc_time));
        ++attempt;
    }

    if (!success) {
        ADD_FAILURE() << "Failed after " << attempt << " attempts";
    }

    ptrs.clear();

    unset();

}

UCS_TEST_F(malloc_hook_cplusplus, remap_override_single_thread) {
    pthread_barrier_t barrier;
    pthread_barrier_init(&barrier, NULL, 1);
    {
        mhook_thread<mmap_hooks>(new mmap_hooks("single-thread", 1, &barrier));
    }
    pthread_barrier_destroy(&barrier);
}

UCS_TEST_F(malloc_hook_cplusplus, remap_override_multi_threads) {
    typedef mhook_thread<mmap_hooks> thread_t;

    static const int num_threads = 8;
    ucs::ptr_vector<thread_t> threads;
    pthread_barrier_t barrier;

    pthread_barrier_init(&barrier, NULL, num_threads);
    for (int i = 0; i < num_threads; ++i) {
        std::stringstream ss;
        ss << "thread " << i << "/" << num_threads;
        threads.push_back(new thread_t(new mmap_hooks(ss.str(), num_threads, &barrier)));
    }

    threads.clear();
    pthread_barrier_destroy(&barrier);
}

typedef int (munmap_f_t)(void *addr, size_t len);

UCS_TEST_SKIP_COND_F(malloc_hook, bistro_patch, RUNNING_ON_VALGRIND) {
    const size_t max_patch_size = 32;
    std::vector<uint8_t> patched(max_patch_size, 0);
    std::vector<uint8_t> origin(max_patch_size, 0);
    const char *symbol = "munmap";
    munmap_f_t *munmap_f;
    void *ptr;
    int res;

    /* set hook to mmap call */
    {
        bistro_patch patch(symbol, (void*)bistro_hook<0>::munmap);

        munmap_f = (munmap_f_t*)ucm_bistro_restore_addr(patch.rp());
        EXPECT_NE((intptr_t)munmap_f, 0);

        /* save partial body of patched function */
        memcpy(&patched[0], (const void*)munmap_f, max_patch_size);

        bistro_call_counter = 0;
        ptr                 = mmap(NULL, 4096, PROT_READ | PROT_WRITE,
                                   MAP_PRIVATE | MAP_ANONYMOUS, 0, 0);
        EXPECT_NE(ptr, MAP_FAILED);

        /* try to call munmap, we should jump into munmap_hook instead */
        res = munmap_f(ptr, 4096);
        EXPECT_EQ(res, 0);
        /* due to cache coherency issues on ARM systems could be executed
         * original function body, so, skip counter evaluation */
        EXPECT_GT(bistro_call_counter, 0);
    }

    bistro_call_counter = 0;
    /* now try to call mmap, we should NOT jump into mmap_hook */
    ptr = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, 0, 0);
    EXPECT_NE(ptr, MAP_FAILED);
    res = munmap_f(ptr, 4096);
    EXPECT_EQ(res, 0);
    EXPECT_EQ(bistro_call_counter, 0);  /* hook is not called */
    /* save partial body of restored function */
    memcpy(&origin[0], (const void*)munmap_f, max_patch_size);

#if !defined (__powerpc64__)
    EXPECT_NE(patched, origin);
#endif
}

UCS_TEST_SKIP_COND_F(malloc_hook, calloc_overflow,
                     skip_on_bistro_without_valgrind()) {
    /* volatile - prevent the compiler from folding the call */
    volatile size_t nmemb = (SIZE_MAX / 2) + 2;
    volatile size_t size  = 2; /* nmemb * size wraps around to 2 */
    volatile size_t count = 16;
    volatile size_t zero  = 0;
    mmap_event<malloc_hook> event(this);
    unsigned char *buf;
    void *ptr;
    size_t i;

    ASSERT_UCS_OK(event.set(UCM_EVENT_VM_MAPPED | UCM_EVENT_VM_UNMAPPED));

    errno = 0;
    ptr   = calloc(nmemb, size);
    EXPECT_EQ((void*)NULL, ptr);
    EXPECT_EQ(ENOMEM, errno);

    errno = 0;
    ptr   = calloc(nmemb, zero);
    EXPECT_NE(ENOMEM, errno);
    free(ptr);

    ptr = malloc(count * count);
    ASSERT_NE((void*)NULL, ptr);
    memset(ptr, 0xff, count * count);
    free(ptr);

    buf = (unsigned char*)calloc(count, count);
    ASSERT_NE((unsigned char*)NULL, buf);
    for (i = 0; i < (count * count); ++i) {
        ASSERT_EQ(0, buf[i]) << "offset " << i;
    }
    free(buf);
}

UCS_TEST_SKIP_COND_F(malloc_hook, test_event, RUNNING_ON_VALGRIND) {
    mmap_event<malloc_hook> event(this);
    ucs_status_t status;

    status = event.set(UCM_EVENT_VM_MAPPED | UCM_EVENT_VM_UNMAPPED);
    ASSERT_UCS_OK(status);

    status = ucm_test_events(UCM_EVENT_VM_MAPPED | UCM_EVENT_VM_UNMAPPED);
    ASSERT_UCS_OK(status);
}

UCS_TEST_SKIP_COND_F(malloc_hook, test_event_failed,
                     RUNNING_ON_VALGRIND || !skip_on_bistro()) {
    mmap_event<malloc_hook> event(this);
    ucs_status_t status;
    const char *symbol_munmap  = "munmap";
    const char *symbol_madvise = "madvise";

    status = event.set(UCM_EVENT_MUNMAP | UCM_EVENT_VM_UNMAPPED);
    ASSERT_UCS_OK(status);

    /* set hook to munmap call */
    {
        bistro_patch patch(symbol_munmap, (void*)bistro_hook<0>::munmap);
        EXPECT_TRUE(ucm_test_events(UCM_EVENT_MUNMAP)      == UCS_ERR_UNSUPPORTED);
        EXPECT_TRUE(ucm_test_events(UCM_EVENT_VM_UNMAPPED) == UCS_ERR_UNSUPPORTED);
        EXPECT_TRUE(ucm_test_events(UCM_EVENT_MUNMAP | UCM_EVENT_VM_UNMAPPED) ==
                    UCS_ERR_UNSUPPORTED);
    }
    /* set hook to madvise call */
    {
        bistro_patch patch(symbol_madvise, (void*)bistro_hook<0>::madvise);
        EXPECT_TRUE(ucm_test_events(UCM_EVENT_MADVISE)     == UCS_ERR_UNSUPPORTED);
        EXPECT_TRUE(ucm_test_events(UCM_EVENT_VM_UNMAPPED) == UCS_ERR_UNSUPPORTED);
    }
}

UCS_TEST_SKIP_COND_F(malloc_hook, test_external_event,
                     RUNNING_ON_VALGRIND || !skip_on_bistro()) {
    mmap_event<malloc_hook> event(this);
    ucs_status_t status;
    const char *symbol_munmap  = "munmap";
    const char *symbol_madvise = "madvise";

    status = event.set_external(UCM_EVENT_VM_UNMAPPED);
    ASSERT_UCS_OK(status);

    /* set hook to munmap call */
    {
        bistro_patch patch(symbol_munmap, (void*)bistro_hook<0>::munmap);
        /* OK due to UCM_EVENT_MUNMAP is not external */
        EXPECT_TRUE(ucm_test_external_events(UCM_EVENT_MUNMAP)      == UCS_OK);
        /* should fail */
        EXPECT_TRUE(ucm_test_external_events(UCM_EVENT_VM_UNMAPPED) == UCS_ERR_UNSUPPORTED);
        /* should fail */
        EXPECT_TRUE(ucm_test_external_events(UCM_EVENT_MUNMAP | UCM_EVENT_VM_UNMAPPED) ==
                    UCS_ERR_UNSUPPORTED);
    }
    /* set hook to madvise call */
    {
        bistro_patch patch(symbol_madvise, (void*)bistro_hook<0>::madvise);
        /* OK due to UCM_EVENT_MADVISE is not external */
        EXPECT_TRUE(ucm_test_external_events(UCM_EVENT_MADVISE)     == UCS_OK);
        EXPECT_TRUE(ucm_test_external_events(UCM_EVENT_VM_UNMAPPED) == UCS_ERR_UNSUPPORTED);
    }
    /* set hook to munmap/madvise call which notify vm_unmap */
    {
        bistro_patch patch_unmap(symbol_munmap, (void*)bistro_hook<1>::munmap);
        bistro_patch patch_advise(symbol_madvise, (void*)bistro_hook<1>::madvise);
        /* OK due to UCM_EVENT_MUNMAP is not external */
        EXPECT_TRUE(ucm_test_external_events(UCM_EVENT_MUNMAP)      == UCS_OK);
        /* OK due to UCM_EVENT_MADVISE is not external */
        EXPECT_TRUE(ucm_test_external_events(UCM_EVENT_MADVISE)     == UCS_OK);
        /* should be OK */
        EXPECT_TRUE(ucm_test_external_events(UCM_EVENT_VM_UNMAPPED) == UCS_OK);
        EXPECT_TRUE(ucm_test_external_events(UCM_EVENT_MUNMAP | UCM_EVENT_VM_UNMAPPED) ==
                    UCS_OK);
    }
    /* set hook to munmap & madvise call, but madvise does NOT notify vm_unmap */
    {
        bistro_patch patch_unmap(symbol_munmap, (void*)bistro_hook<1>::munmap);
        bistro_patch patch_advise(symbol_madvise, (void*)bistro_hook<0>::madvise);
        /* OK due to UCM_EVENT_MUNMAP is not external */
        EXPECT_TRUE(ucm_test_external_events(UCM_EVENT_MUNMAP)      == UCS_OK);
        /* OK due to UCM_EVENT_MADVISE is not external */
        EXPECT_TRUE(ucm_test_external_events(UCM_EVENT_MADVISE)     == UCS_OK);
        /* should fail */
        EXPECT_TRUE(ucm_test_external_events(UCM_EVENT_VM_UNMAPPED) == UCS_ERR_UNSUPPORTED);
        EXPECT_TRUE(ucm_test_external_events(UCM_EVENT_MUNMAP | UCM_EVENT_VM_UNMAPPED) ==
                    UCS_ERR_UNSUPPORTED);
    }
}

UCS_TEST_SKIP_COND_F(malloc_hook, test_event_unmap,
                     RUNNING_ON_VALGRIND || !skip_on_bistro()) {
    mmap_event<malloc_hook> event(this);
    ucs_status_t status;
    const char *symbol = "munmap";

    status = event.set(UCM_EVENT_MMAP | UCM_EVENT_MUNMAP | UCM_EVENT_VM_UNMAPPED);
    ASSERT_UCS_OK(status);

    /* set hook to mmap call */
    bistro_patch patch(symbol, (void*)bistro_hook<1>::munmap);

    /* munmap should be broken */
    status = ucm_test_events(UCM_EVENT_MUNMAP);
    EXPECT_TRUE(status == UCS_ERR_UNSUPPORTED);

    /* vm_unmap should be broken as well, because munmap is broken */
    status = ucm_test_events(UCM_EVENT_MUNMAP);
    EXPECT_TRUE(status == UCS_ERR_UNSUPPORTED);

    /* mmap should still work */
    status = ucm_test_events(UCM_EVENT_MMAP);
    EXPECT_TRUE(status == UCS_OK);
}

class memtype_hooks : public ucs::test_with_param<ucs_memory_type_t> {
public:
    void mem_event(ucm_event_type_t event_type, ucm_event_t *event)
    {
        m_events.push_back(event_t(event_type, *event));
    }

protected:
    typedef std::pair<ucm_event_type_t, ucm_event_t> event_t;

    bool is_event_fired(ucm_event_type_t event_type, void *address, size_t size)
    {
        for (size_t i = 0; i < m_events.size(); ++i) {
            if (event_type != m_events[i].first) {
                continue;
            }

            if ((event_type == UCM_EVENT_MEM_TYPE_ALLOC) &&
                (m_events[i].second.mem_type.address == address) &&
                ((m_events[i].second.mem_type.mem_type == mem_type()) ||
                 (m_events[i].second.mem_type.mem_type == UCS_MEMORY_TYPE_UNKNOWN)) &&
                (m_events[i].second.mem_type.size == size)) {
                return true;
            }

            if ((event_type == UCM_EVENT_MEM_TYPE_FREE) &&
                (m_events[i].second.mem_type.address == address) &&
                (m_events[i].second.mem_type.size == size)) {
                return true;
            }
        }

        return false;
    }

protected:
    ucs_memory_type_t mem_type() const
    {
        return GetParam();
    }

    std::vector<event_t> m_events;
};

UCS_TEST_SKIP_COND_P(memtype_hooks, alloc_free,
                     RUNNING_ON_VALGRIND || (GetParam() == UCS_MEMORY_TYPE_HOST))
{

    /* vector operations should not generate events */
    m_events.reserve(16);

    mmap_event<memtype_hooks> event_handler(this);

    UCS_TEST_MESSAGE << ucs_memory_type_names[mem_type()];

    ucs_status_t status;
    status = event_handler.set(UCM_EVENT_MEM_TYPE_ALLOC |
                               UCM_EVENT_MEM_TYPE_FREE);
    ASSERT_UCS_OK(status);

    const size_t size = 64 * UCS_KBYTE;
    ucs::auto_ptr<mem_buffer> buffer(new mem_buffer(size, mem_type()));
    void *ptr = buffer->ptr();

    EXPECT_TRUE(is_event_fired(UCM_EVENT_MEM_TYPE_ALLOC, ptr, size));
    m_events.clear();

    buffer.reset();

    EXPECT_TRUE(is_event_fired(UCM_EVENT_MEM_TYPE_FREE, ptr, size));
}

INSTANTIATE_TEST_SUITE_P(mem_types, memtype_hooks,
                        ::testing::ValuesIn(mem_buffer::supported_mem_types()));

class malloc_hook_dlopen : public malloc_hook {
protected:
    class library {
    public:
        typedef void* (*loader_t)(const char*, int);

        library(loader_t loader, const std::string &name = ""):
            m_loader(loader), m_name(name), m_lib(NULL)
        {
        }

        ~library()
        {
            close();
        }

        void *open(const std::string name = "")
        {
            if (!name.empty()) {
                m_name = name;
            }

            close();

            return (m_lib = m_loader(m_name.empty() ? NULL : m_name.c_str(), RTLD_NOW));
        }

        void attach(void *lib)
        {
            close();
            m_lib = lib;
        }

        void close()
        {
            if (m_lib != NULL) {
                dlclose(m_lib);
                m_lib = NULL;
            }
        }

        operator bool() const
        {
            return m_lib != NULL;
        }

        void* sym(const char *name)
        {
            return dlsym(m_lib, name);
        }

    protected:
        loader_t    m_loader;
        std::string m_name;
        void       *m_lib;
    };

public:
    typedef library::loader_t loader_t;

    static std::string get_lib_dir() {
#ifndef GTEST_UCM_HOOK_LIB_DIR
#  error "Missing build configuration"
#else
        return GTEST_UCM_HOOK_LIB_DIR;
#endif
    }

    static std::string get_lib_path_do_load() {
        return get_lib_dir() + "/libdlopen_test_do_load.so";
    }

    static std::string get_lib_path_do_mmap() {
        return get_lib_dir() + "/libdlopen_test_do_mmap.so";
    }

    static std::string get_lib_path_do_load_rpath() {
        return get_lib_dir() + "/libdlopen_test_do_load_rpath.so";
    }

    static std::string get_lib_path_do_load_sub_rpath() {
        return "libdlopen_test_rpath.so"; // library should be located using rpath
    }

    /* test for mmap events are fired from non-direct load modules
     * we are trying to load lib1, from lib1 load lib2, and
     * fire mmap event from lib2 */
    void test_indirect_dlopen(loader_t loader)
    {
        typedef void (*fire_mmap_f)(void);
        typedef void* (*load_lib_f)(const char *path, void* (*func)(const char*, int));

        const char *load_lib  = "load_lib";
        const char *fire_mmap = "fire_mmap";

        library lib(loader, get_lib_path_do_load());
        library lib2(NULL); // lib2 is used for attach only
        load_lib_f load;
        fire_mmap_f fire;
        ucs_status_t status;
        mmap_event<malloc_hook> event(this);

        status = event.set(UCM_EVENT_VM_MAPPED);
        ASSERT_UCS_OK(status);

        lib.open();
        ASSERT_TRUE(lib);

        load = (load_lib_f)lib.sym(load_lib);
        ASSERT_TRUE(load != NULL);

        lib2.attach(load(get_lib_path_do_mmap().c_str(), loader));
        ASSERT_TRUE(lib2);

        fire = (fire_mmap_f)lib2.sym(fire_mmap);
        ASSERT_TRUE(fire != NULL);

        m_got_event = 0;
        fire();
        EXPECT_GT(m_got_event, 0);
    }

    /* Test for rpath section of caller module is processes */
    void test_rpath_dlopen(loader_t loader)
    {
        typedef void* (*load_lib_f)(const char *path, void* (*func)(const char*, int));

        const char *load_lib = "load_lib";

        library lib(loader);
        library lib2(NULL); // lib2 is used for attach only
        load_lib_f load;
        ucs_status_t status;
        mmap_event<malloc_hook> event(this);

        /* in case if reloc mode is used - it force hook dlopen */
        status = event.set(UCM_EVENT_VM_MAPPED);
        ASSERT_UCS_OK(status);

        /* first check that without rpath library located in subdirectory could not be loaded */
        lib.open(get_lib_path_do_load());
        ASSERT_TRUE(lib);
        if (!lib) {
            return;
        }

        load = (load_lib_f)lib.sym(load_lib);
        ASSERT_TRUE(load != NULL);

        lib2.attach(load(get_lib_path_do_load_sub_rpath().c_str(), loader));
        ASSERT_FALSE(lib2);

        /* next check that rpath helps to load library located in subdirectory */
        /* don't care about opened libs - it will be closed automatically */
        lib.open(get_lib_path_do_load_rpath());
        ASSERT_TRUE(lib);
        if (!lib) {
            return;
        }

        load = (load_lib_f)lib.sym(load_lib);
        ASSERT_TRUE(load != NULL);

        lib2.attach(load(get_lib_path_do_load_sub_rpath().c_str(), loader));
        ASSERT_TRUE(lib2);
    }

    void test_dlopen_null(loader_t loader)
    {
        library lib(loader);

        lib.open();
        ASSERT_TRUE(lib);
    }
};

UCS_TEST_F(malloc_hook_dlopen, indirect_dlopen) {
    test_indirect_dlopen(dlopen);
}

UCS_TEST_F(malloc_hook_dlopen, indirect_ucm_dlopen) {
    test_indirect_dlopen(ucm_dlopen);
}

UCS_TEST_F(malloc_hook_dlopen, rpath_dlopen) {
    test_rpath_dlopen(dlopen);
}

UCS_TEST_F(malloc_hook_dlopen, rpath_ucm_dlopen) {
    test_rpath_dlopen(ucm_dlopen);
}

UCS_TEST_F(malloc_hook_dlopen, ucm_dlopen_null_dlopen) {
    test_dlopen_null(dlopen);
}

UCS_TEST_F(malloc_hook_dlopen, ucm_dlopen_null_ucm_dlopen) {
    test_dlopen_null(ucm_dlopen);
}

UCS_MT_TEST_F(malloc_hook_dlopen, dlopen_mt_with_memtype, 2) {
#ifndef GTEST_UCM_HOOK_LIB_DIR
#  error "Missing build configuration"
#endif
    mmap_event<malloc_hook> event(this);

    ucs_status_t status = event.set(UCM_EVENT_VM_MAPPED |
                                    UCM_EVENT_MEM_TYPE_ALLOC |
                                    UCM_EVENT_MEM_TYPE_FREE);
    ASSERT_UCS_OK(status);

    const std::string path = get_lib_path_do_mmap();
    static uint32_t count = 0;

    for (int i = 0; i < 100 / ucs::test_time_multiplier(); ++i) {
        /* Tests that calling dlopen() from 2 threads does not deadlock, if for
         * example we install memtype relocation patches and call dladdr() while
         * iterating over loaded libraries.
         */
        if (ucs_atomic_fadd32(&count, 1) % 2) {
            void *lib1 = dlopen(get_lib_path_do_mmap().c_str(), RTLD_LAZY);
            ASSERT_TRUE(lib1 != NULL);
            dlclose(lib1);
        } else {
            void *lib2 = dlopen(get_lib_path_do_load().c_str(), RTLD_LAZY);
            ASSERT_TRUE(lib2 != NULL);
            dlclose(lib2);
        }

        barrier();
    }

    event.unset();
}

#if defined(__x86_64__)
/*
 * Unit tests for the x86-64 single-instruction relocator used by bistro to
 * build the trampoline that jumps back to the original (unpatched) function.
 * These exercise machine-code emission directly, so they need no GPU/HSA and
 * run in CI regardless of which specific opcodes appear in a given libc/HSA
 * function prologue.
 */
class bistro_relocate : public ucs::test {
protected:
    /* Relocate a single instruction from 'src' into 'dst'. On success, reports
     * how many bytes were consumed from the source and emitted to the
     * destination. */
    static ucs_status_t relocate_one(const void *src, size_t src_len, void *dst,
                                     size_t dst_len, size_t *src_used,
                                     size_t *dst_used)
    {
        ucm_bistro_relocate_context_t ctx;
        ucs_status_t status;

        ctx.src_p   = src;
        ctx.src_end = UCS_PTR_BYTE_OFFSET(src, src_len);
        ctx.dst_p   = dst;
        ctx.dst_end = UCS_PTR_BYTE_OFFSET(dst, dst_len);

        status = ucm_bistro_relocate_one(&ctx);
        if (status == UCS_OK) {
            *src_used = UCS_PTR_BYTE_DIFF(src, ctx.src_p);
            *dst_used = UCS_PTR_BYTE_DIFF(dst, ctx.dst_p);
        }
        return status;
    }
};

/* endbr64 (CET landing pad) is position independent and must be copied through
 * verbatim. */
UCS_TEST_F(bistro_relocate, endbr64) {
    const uint8_t src[] = {0xF3, 0x0F, 0x1E, 0xFA};
    uint8_t dst[64];
    size_t src_used, dst_used;

    ASSERT_UCS_OK(relocate_one(src, sizeof(src), dst, sizeof(dst), &src_used,
                               &dst_used));
    EXPECT_EQ(sizeof(src), src_used);
    EXPECT_EQ(sizeof(src), dst_used);
    EXPECT_EQ(0, memcmp(dst, src, sizeof(src)));
}

/* "mov disp32(%rip), %rax" must be translated to an absolute-address load,
 * since the relocated code may be out of 32-bit range of the target:
 *   movabs $addr64, %rax   ; addr64 = next_ip + disp32
 *   mov    (%rax), %rax
 */
UCS_TEST_F(bistro_relocate, mov_rip_relative) {
    const int32_t disp32 = 0x11223344;
    uint8_t src[7]       = {0x48, 0x8B, 0x05}; /* REX.W MOV Gv,Ev ; modrm=05 */
    uint8_t dst[64];
    size_t src_used, dst_used;
    uint64_t addr;

    memcpy(&src[3], &disp32, sizeof(disp32));

    ASSERT_UCS_OK(relocate_one(src, sizeof(src), dst, sizeof(dst), &src_used,
                               &dst_used));
    EXPECT_EQ(sizeof(src), src_used);
    EXPECT_EQ(13u, dst_used);

    /* movabs $addr, %rax */
    EXPECT_EQ(0x48, dst[0]);
    EXPECT_EQ(0xB8, dst[1]); /* 0xB8 | %rax(0) */
    memcpy(&addr, &dst[2], sizeof(addr));
    EXPECT_EQ((uintptr_t)UCS_PTR_BYTE_OFFSET(src, sizeof(src)) + disp32, addr);

    /* mov (%rax), %rax */
    EXPECT_EQ(0x48, dst[10]);
    EXPECT_EQ(0x8B, dst[11]);
    EXPECT_EQ(0x00, dst[12]); /* mod=00, reg=%rax, r/m=%rax */
}

/* Same translation, but into a non-zero destination register (%rcx), to verify
 * the register index is propagated into both the movabs and the load. */
UCS_TEST_F(bistro_relocate, mov_rip_relative_reg) {
    const int32_t disp32 = 0x100;
    uint8_t src[7]       = {0x48, 0x8B, 0x0D}; /* modrm=0D -> %rcx */
    uint8_t dst[64];
    size_t src_used, dst_used;

    memcpy(&src[3], &disp32, sizeof(disp32));

    ASSERT_UCS_OK(relocate_one(src, sizeof(src), dst, sizeof(dst), &src_used,
                               &dst_used));
    EXPECT_EQ(13u, dst_used);
    EXPECT_EQ(0xB9, dst[1]); /* 0xB8 | %rcx(1) */

    EXPECT_EQ(0x09, dst[12]); /* mod=00, reg=%rcx, r/m=%rcx */
}

/* %rsp (reg=100) and %rbp (reg=101) can't encode "mov (%reg), %reg" directly
 * and are never used to hold a loaded pointer, so the relocator rejects them. */
UCS_TEST_F(bistro_relocate, mov_rip_relative_unsupported_reg) {
    const uint8_t rsp[7] = {0x48, 0x8B, 0x25, 0, 0, 0, 0}; /* dest %rsp */
    const uint8_t rbp[7] = {0x48, 0x8B, 0x2D, 0, 0, 0, 0}; /* dest %rbp */
    uint8_t dst[64];
    size_t src_used, dst_used;

    EXPECT_EQ(UCS_ERR_UNSUPPORTED,
              relocate_one(rsp, sizeof(rsp), dst, sizeof(dst), &src_used,
                           &dst_used));
    EXPECT_EQ(UCS_ERR_UNSUPPORTED,
              relocate_one(rbp, sizeof(rbp), dst, sizeof(dst), &src_used,
                           &dst_used));
}

/* Indirect near jump "jmp *disp8(%reg)" heads ROCr HSA dispatch thunks. It is
 * position independent, so it must be copied through verbatim. */
UCS_TEST_F(bistro_relocate, jmp_indirect_mem) {
    const uint8_t src[] = {0xFF, 0x60, 0x78}; /* jmp *0x78(%rax) */
    uint8_t dst[64];
    size_t src_used, dst_used;

    ASSERT_UCS_OK(relocate_one(src, sizeof(src), dst, sizeof(dst), &src_used,
                               &dst_used));
    EXPECT_EQ(sizeof(src), src_used);
    EXPECT_EQ(sizeof(src), dst_used);
    EXPECT_EQ(0, memcmp(dst, src, sizeof(src)));
}

/* Register-direct "jmp *%reg" is likewise position independent. */
UCS_TEST_F(bistro_relocate, jmp_indirect_reg) {
    const uint8_t src[] = {0xFF, 0xE0}; /* jmp *%rax */
    uint8_t dst[64];
    size_t src_used, dst_used;

    ASSERT_UCS_OK(relocate_one(src, sizeof(src), dst, sizeof(dst), &src_used,
                               &dst_used));
    EXPECT_EQ(sizeof(src), src_used);
    EXPECT_EQ(sizeof(src), dst_used);
    EXPECT_EQ(0, memcmp(dst, src, sizeof(src)));
}

/* The RIP-relative form "jmp *disp32(%rip)" is position dependent and must be
 * rejected rather than copied to a different address. */
UCS_TEST_F(bistro_relocate, jmp_indirect_rip) {
    const uint8_t src[6] = {0xFF, 0x25, 0, 0, 0, 0}; /* jmp *0x0(%rip) */
    uint8_t dst[64];
    size_t src_used, dst_used;

    EXPECT_EQ(UCS_ERR_UNSUPPORTED,
              relocate_one(src, sizeof(src), dst, sizeof(dst), &src_used,
                           &dst_used));
}

/* A SIB byte with mod=00 and base=101 carries a trailing disp32; copying only
 * the SIB would truncate the instruction, so this form is rejected. */
UCS_TEST_F(bistro_relocate, jmp_indirect_sib_disp32) {
    /* jmp *0x0(,%rax,8): FF /4, modrm=24 (SIB), sib=C5 (base=101), disp32 */
    const uint8_t src[7] = {0xFF, 0x24, 0xC5, 0, 0, 0, 0};
    uint8_t dst[64];
    size_t src_used, dst_used;

    EXPECT_EQ(UCS_ERR_UNSUPPORTED,
              relocate_one(src, sizeof(src), dst, sizeof(dst), &src_used,
                           &dst_used));
}

UCS_TEST_F(bistro_relocate, rocr_thunk_prologue) {
    /* endbr64; mov 0x11223344(%rip),%rax; jmp *0x78(%rax). The trailing nops
     * keep ucm_bistro_dump_code(), which dumps 16 bytes on error, in bounds. */
    static const uint8_t thunk[16] = {0xF3, 0x0F, 0x1E, 0xFA,
                                      0x48, 0x8B, 0x05, 0x44, 0x33, 0x22, 0x11,
                                      0xFF, 0x60, 0x78,
                                      0x90, 0x90};
    ucm_bistro_relocate_context_t ctx;
    size_t src_length, dst_length;
    uint8_t dst[64];
    uint64_t addr;

    /* Far jump patch: the final jmp is relocated too */
    ASSERT_UCS_OK(ucm_bistro_relocate_code(dst, thunk, 12, sizeof(dst),
                                           &dst_length, &src_length, "thunk",
                                           &ctx));
    EXPECT_EQ(14u, src_length);
    EXPECT_EQ(20u, dst_length);
    EXPECT_EQ(0, memcmp(dst, thunk, 4));           /* endbr64 verbatim */
    EXPECT_EQ(0x48, dst[4]);
    EXPECT_EQ(0xB8, dst[5]);                       /* movabs $addr, %rax */
    memcpy(&addr, &dst[6], sizeof(addr));
    EXPECT_EQ((uintptr_t)UCS_PTR_BYTE_OFFSET(thunk, 11) + 0x11223344, addr);
    EXPECT_EQ(0x48, dst[14]);
    EXPECT_EQ(0x8B, dst[15]);
    EXPECT_EQ(0x00, dst[16]);                      /* mov (%rax), %rax */
    EXPECT_EQ(0, memcmp(&dst[17], &thunk[11], 3)); /* jmp verbatim */

    /* Near jump patch: stops after the mov, before the jmp */
    ASSERT_UCS_OK(ucm_bistro_relocate_code(dst, thunk, 5, sizeof(dst),
                                           &dst_length, &src_length, "thunk",
                                           &ctx));
    EXPECT_EQ(11u, src_length);
    EXPECT_EQ(17u, dst_length);

    /* Destination too small for the expanded mov */
    EXPECT_EQ(UCS_ERR_BUFFER_TOO_SMALL,
              ucm_bistro_relocate_code(dst, thunk, 12, 16, &dst_length,
                                       &src_length, "thunk", &ctx));
}

/* "cmpb $imm8, (%reg)" is copied verbatim; the RIP-relative and SIB forms, and
 * other Grp 1 operations, are rejected. */
UCS_TEST_F(bistro_relocate, cmpb_reg_indirect) {
    const std::vector<uint8_t> cmpb = {0x80, 0x38, 0x00}; /* cmpb $0,(%rax) */
    const std::vector<std::vector<uint8_t>> rejected = {
        {0x80, 0x3D, 0, 0, 0, 0, 0}, /* cmpb $0,0x0(%rip) */
        {0x80, 0x3C, 0x24, 0x00}, /* cmpb $0,(%rsp) */
        {0x80, 0x08, 0x00} /* orb $0,(%rax) */
    };
    uint8_t dst[64];
    size_t src_used, dst_used;

    ASSERT_UCS_OK(relocate_one(cmpb.data(), cmpb.size(), dst, sizeof(dst),
                               &src_used, &dst_used));
    EXPECT_EQ(cmpb.size(), src_used);
    EXPECT_EQ(cmpb.size(), dst_used);
    EXPECT_EQ(0, memcmp(dst, cmpb.data(), cmpb.size()));

    for (const auto &src : rejected) {
        EXPECT_EQ(UCS_ERR_UNSUPPORTED,
                  relocate_one(src.data(), src.size(), dst, sizeof(dst),
                               &src_used, &dst_used));
    }
}

/* "mov disp8/disp32(base, index), %reg" with REX.W or REX.WR is copied
 * verbatim; a RIP-relative load into %r11 is rejected, since its translation
 * encodes only %rax-%rdi. */
UCS_TEST_F(bistro_relocate, mov_sib_load) {
    /* mov 0x8(%rsp),%r11; mov 0x8(%rsp),%rax; mov 0x100(%rsp),%rax */
    const std::vector<std::vector<uint8_t>> copied =
            {{0x4C, 0x8B, 0x5C, 0x24, 0x08},
             {0x48, 0x8B, 0x44, 0x24, 0x08},
             {0x48, 0x8B, 0x84, 0x24, 0x00, 0x01, 0x00, 0x00}};
    const uint8_t mov_rip_r11[] = {0x4C, 0x8B, 0x1D, 0, 0, 0, 0};
    uint8_t dst[64];
    size_t src_used, dst_used;
    ucs_status_t status;

    for (size_t i = 0; i < copied.size(); ++i) {
        status = relocate_one(copied[i].data(), copied[i].size(), dst,
                              sizeof(dst), &src_used, &dst_used);
        EXPECT_EQ(UCS_OK, status) << "form " << i;
        if (status != UCS_OK) {
            continue;
        }

        EXPECT_EQ(copied[i].size(), src_used) << "form " << i;
        EXPECT_EQ(copied[i].size(), dst_used) << "form " << i;
        EXPECT_EQ(0, memcmp(dst, copied[i].data(), copied[i].size()))
                << "form " << i;
    }

    EXPECT_EQ(UCS_ERR_UNSUPPORTED,
              relocate_one(mov_rip_r11, sizeof(mov_rip_r11), dst, sizeof(dst),
                           &src_used, &dst_used));
}

/*
 * Run Level Zero loader prologues through a far jump patch and call the
 * trampoline. Without endbr64 the prologue bytes are those of loader 1.24.0,
 * with it those of loader 1.28.2; the code after the prologue is synthetic.
 */
class bistro_loader_prologue : public ucs::test {
protected:
    using flag_func_t  = int (*)();
    using stack_func_t = uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t,
                                      uint64_t, uint64_t, uint64_t);

    void init() override
    {
        ucs::test::init();

        m_page = mmap(NULL, ucs_get_page_size(),
                      PROT_READ | PROT_WRITE | PROT_EXEC,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        /* Check the mapping before changing the global flag, since a skip or
         * abort from init() does not run cleanup() */
        if (m_page == MAP_FAILED) {
            int mmap_errno = errno;

            if ((mmap_errno == EACCES) || (mmap_errno == EPERM)) {
                UCS_TEST_SKIP_R("RWX mapping is denied");
            }

            UCS_TEST_ABORT("RWX mmap failed: " << strerror(mmap_errno));
        }

        m_force_far_jump = ucm_global_opts.bistro_force_far_jump;
        ucm_global_opts.bistro_force_far_jump = 1;
    }

    void cleanup() override
    {
        if (m_rp != NULL) {
            EXPECT_UCS_OK(ucm_bistro_restore(m_rp));
        }

        if (m_page != MAP_FAILED) {
            munmap(m_page, ucs_get_page_size());
        }

        ucm_global_opts.bistro_force_far_jump = m_force_far_jump;
        ucs::test::cleanup();
    }

    /* Write "[endbr64;] mov slot(%rip),%rax" followed by @a body, set the slot
     * to @a flag, patch the code with @a hook and return the trampoline. */
    void *patch(bool endbr64, const std::vector<uint8_t> &body, void *hook,
                const uint8_t *flag)
    {
        constexpr size_t slot_offset = 64;
        std::vector<uint8_t> code;
        ucs_status_t status;
        void *orig;
        int32_t disp;

        if (endbr64) {
            code = {0xF3, 0x0F, 0x1E, 0xFA};
        }

        /* REX.W 8B /r, modrm=05: RIP-relative load into %rax */
        code.insert(code.end(), {0x48, 0x8B, 0x05});
        disp = slot_offset - (code.size() + sizeof(disp));
        code.insert(code.end(), (const uint8_t*)&disp,
                    (const uint8_t*)&disp + sizeof(disp));
        code.insert(code.end(), body.begin(), body.end());
        if (code.size() > slot_offset) {
            ADD_FAILURE() << "prologue too long: " << code.size();
            return NULL;
        }

        memcpy(m_page, code.data(), code.size());
        *(const uint8_t**)UCS_PTR_BYTE_OFFSET(m_page, slot_offset) = flag;

        status = ucm_bistro_patch(m_page, hook, "loader_prologue", &orig,
                                  &m_rp);
        EXPECT_UCS_OK(status);
        return (status == UCS_OK) ? orig : NULL;
    }

    void test_flag_check(bool endbr64)
    {
        /* cmpb $0,(%rax); jne 1f; mov $1,%eax; ret; 1: mov $2,%eax; ret */
        const std::vector<uint8_t> body = {0x80, 0x38, 0x00, 0x75, 0x06, 0xB8,
                                           0x01, 0x00, 0x00, 0x00, 0xC3, 0xB8,
                                           0x02, 0x00, 0x00, 0x00, 0xC3};
        uint8_t flag                    = 0;
        flag_func_t orig;

        orig = (flag_func_t)patch(endbr64, body, (void*)flag_hook, &flag);
        ASSERT_TRUE(orig != NULL);

        EXPECT_EQ(flag_hook(), ((flag_func_t)m_page)());
        EXPECT_EQ(1, orig()); /* jne not taken */
        flag = 1;
        EXPECT_EQ(2, orig()); /* jne taken */
    }

    void test_stack_arg(bool endbr64)
    {
        /* mov 0x8(%rsp),%r11; mov %r11,%rax; ret */
        const std::vector<uint8_t> body = {0x4C, 0x8B, 0x5C, 0x24, 0x08,
                                           0x4C, 0x89, 0xD8, 0xC3};
        constexpr uint64_t stack_arg    = 0x1122334455667788ul;
        const uint8_t flag              = 0;
        stack_func_t orig;

        orig = (stack_func_t)patch(endbr64, body, (void*)stack_hook, &flag);
        ASSERT_TRUE(orig != NULL);

        EXPECT_EQ(0u, ((stack_func_t)m_page)(1, 2, 3, 4, 5, 6, stack_arg));
        /* The 7th argument is passed on the stack */
        EXPECT_EQ(stack_arg, orig(1, 2, 3, 4, 5, 6, stack_arg));
    }

private:
    static int flag_hook()
    {
        return 3;
    }

    static uint64_t stack_hook(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
                               uint64_t, uint64_t)
    {
        return 0;
    }

    void *m_page                     = MAP_FAILED;
    ucm_bistro_restore_point_t *m_rp = NULL;
    int m_force_far_jump             = 0;
};

/* Device, Host and Free of loader 1.24.0: the patch also covers the jne */
UCS_TEST_F(bistro_loader_prologue, flag_check_1_24) {
    test_flag_check(false);
}

/* Device, Host and Free of loaders 1.28.2 and 1.34.0: the patch ends at the
 * cmpb */
UCS_TEST_F(bistro_loader_prologue, flag_check_1_28) {
    test_flag_check(true);
}

/* Shared of loader 1.24.0 */
UCS_TEST_F(bistro_loader_prologue, stack_arg_1_24) {
    test_stack_arg(false);
}

/* Shared of loader 1.28.2 */
UCS_TEST_F(bistro_loader_prologue, stack_arg_1_28) {
    test_stack_arg(true);
}
#endif /* __x86_64__ */

#if defined(__aarch64__)
extern "C" {
uint64_t bistro_adrp_var;
uint64_t bistro_adrp_func();
}

/*
 * A function which returns the address of 'bistro_adrp_var'. It starts 0x40
 * bytes after a page boundary, and its first 16 bytes (the size of the bistro
 * patch) are an ADRP followed by register moves, which bistro can relocate.
 */
asm(".section .text.bistro_adrp,\"ax\"\n"
    ".balign 4096\n"
    ".skip 0x40\n"
    ".globl bistro_adrp_func\n"
    ".type bistro_adrp_func,@function\n"
    "bistro_adrp_func:\n"
    "    adrp x0, bistro_adrp_var\n"
    "    mov  x1, x0\n"
    "    mov  x2, x1\n"
    "    mov  x3, x2\n"
    "    add  x0, x3, :lo12:bistro_adrp_var\n"
    "    ret\n"
    ".size bistro_adrp_func, .-bistro_adrp_func\n"
    ".text\n");

static uint64_t bistro_adrp_hook()
{
    return 0;
}

class bistro_aarch64 : public ucs::test {};

/* ADRP is relative to the page of the instruction, so it must be relocated to
 * the same address even though the relocated code is at another page offset. */
UCS_TEST_F(bistro_aarch64, relocate_adrp) {
    const uint64_t expected = reinterpret_cast<uintptr_t>(&bistro_adrp_var);
    ucm_bistro_restore_point_t *rp;
    void *orig_func;

    ASSERT_EQ(0x40u,
              reinterpret_cast<uintptr_t>(bistro_adrp_func) & UCS_MASK(12));
    ASSERT_EQ(expected, bistro_adrp_func());

    ASSERT_UCS_OK(ucm_bistro_patch(reinterpret_cast<void*>(bistro_adrp_func),
                                   reinterpret_cast<void*>(bistro_adrp_hook),
                                   "bistro_adrp_func", &orig_func, &rp));
    EXPECT_EQ(0u, bistro_adrp_func());
    EXPECT_EQ(expected, reinterpret_cast<uint64_t (*)()>(orig_func)());

    ASSERT_UCS_OK(ucm_bistro_restore(rp));
    EXPECT_EQ(expected, bistro_adrp_func());
}
#endif /* __aarch64__ */
