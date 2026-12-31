/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
* Copyright (C) Intel Corporation, 2026. ALL RIGHTS RESERVED.
*
* See file LICENSE for terms.
*/

#include <common/test.h>
extern "C" {
#include <ucs/sys/lib.h>
#include <ucs/sys/module.h>
#include <ucs/sys/module_int.h>
#include <ucs/sys/ptr_arith.h>
#include <ucs/sys/sys.h>
#include <ucs/sys/sock.h>
#include <ucs/type/spinlock.h>
#include <ucs/time/time.h>
#include <ucs/arch/cpu.h>
}

#include <sys/mman.h>
#include <sys/stat.h>
#include <set>

class test_sys : public ucs::test {
protected:
    static const void *libucs_base()
    {
        return reinterpret_cast<const void*>(ucs_sys_get_lib_base_addr());
    }

    /* A static libucs is part of the test executable, not a loaded library */
    static void skip_if_libucs_static()
    {
        Dl_info test_info;

        if (dladdr(reinterpret_cast<const void*>(&libucs_base), &test_info) ==
            0) {
            UCS_TEST_ABORT("dladdr() failed for the test executable");
        }

        if (test_info.dli_fbase == libucs_base()) {
            UCS_TEST_SKIP_R("libucs is linked statically");
        }
    }

    static int get_mem_prot(void *address, size_t size) {
        return ucs_get_mem_prot((uintptr_t)address, (uintptr_t)address + size);
    }

    void test_dirname(char *path, int num_layers, const char *expected) {
        path = ucs_dirname(path, num_layers);
        EXPECT_EQ(std::string(expected), path);
    }

    void test_memunits(size_t size, const char *expected) {
        char buf[256];

        ucs_memunits_to_str(size, buf, sizeof(buf));
        EXPECT_EQ(std::string(expected), buf);
    }

    void test_read_file_number(const char *contents,
                               ucs_status_t expected_status,
                               long expected_value = 0)
    {
        char filename[PATH_MAX];
        long value = LONG_MIN;
        mode_t orig_umask;
        size_t length;
        ssize_t nwritten;
        ucs_status_t status;
        int fd;

        /* Create a temporary file to write the contents to */
        snprintf(filename, sizeof(filename), "%s/ucx_read_number_XXXXXX",
                 ucs_get_tmpdir());
        orig_umask = umask(S_IRWXG | S_IRWXO);
        fd         = mkstemp(filename);
        umask(orig_umask);
        if (fd < 0) {
            FAIL() << "failed to create temporary file";
            return;
        }

        length   = strlen(contents);
        nwritten = write(fd, contents, length);
        close(fd);
        if ((nwritten < 0) || ((size_t)nwritten != length)) {
            unlink(filename);
            FAIL() << "failed to write test file";
        }

        /* Read the contents of the file */
        status = ucs_read_file_number(&value, 1, "%s", filename);
        unlink(filename);

        EXPECT_EQ(expected_status, status);
        if (expected_status == UCS_OK) {
            EXPECT_EQ(expected_value, value);
        } else {
            EXPECT_EQ(LONG_MIN, value);
        }
    }

    static void check_cache_type(ucs_cpu_cache_type_t type, const char *name)
    {
        size_t cache;
        char memunits[32];

        cache = ucs_cpu_get_cache_size(type);

        ucs_memunits_to_str(cache, memunits, sizeof(memunits));
        UCS_TEST_MESSAGE << name << " cache: " << memunits;
    }

    /* The kernel or a seccomp filter can reject the system calls at runtime */
    static void skip_if_no_pidfd_getfd()
    {
#if HAVE_DECL_SYS_PIDFD_GETFD
        int pidfd, fd, err;

        pidfd = syscall(SYS_pidfd_open, getpid(), 0);
        if ((pidfd < 0) && ((errno == ENOSYS) || (errno == EPERM))) {
            UCS_TEST_SKIP_R(std::string("pidfd_open: ") + strerror(errno));
        }
        ASSERT_GE(pidfd, 0) << "pidfd_open: " << strerror(errno);

        fd  = syscall(SYS_pidfd_getfd, pidfd, pidfd, 0);
        err = errno;
        close(pidfd);
        if ((fd < 0) && ((err == ENOSYS) || (err == EPERM))) {
            UCS_TEST_SKIP_R(std::string("pidfd_getfd: ") + strerror(err));
        }
        ASSERT_GE(fd, 0) << "pidfd_getfd: " << strerror(err);
        close(fd);
#endif
    }
};

UCS_TEST_F(test_sys, read_file_number) {
    test_read_file_number("-1", UCS_OK, -1);
    test_read_file_number("0", UCS_OK, 0);
    test_read_file_number("-1\n", UCS_OK, -1);
    test_read_file_number("0\n", UCS_OK, 0);
    test_read_file_number("42", UCS_OK, 42);
    test_read_file_number("42\n", UCS_OK, 42);
    test_read_file_number("  0x2a \t\n", UCS_OK, 42);
    test_read_file_number("", UCS_ERR_INVALID_PARAM);
    test_read_file_number(" \t\n", UCS_ERR_INVALID_PARAM);
    test_read_file_number("not-a-number\n", UCS_ERR_INVALID_PARAM);
    test_read_file_number("42 trailing\n", UCS_ERR_INVALID_PARAM);
    test_read_file_number("42trailing\n", UCS_ERR_INVALID_PARAM);
    test_read_file_number("leading42\n", UCS_ERR_INVALID_PARAM);
    test_read_file_number("leading 42\n", UCS_ERR_INVALID_PARAM);
    test_read_file_number("42\n43", UCS_ERR_INVALID_PARAM);
    test_read_file_number("42\n43\n", UCS_ERR_INVALID_PARAM);
}

#if defined(SHM_HUGETLB) && defined(SHM_REMAP)
UCS_TEST_F(test_sys, sysv_hugetlb_fixed)
{
    const ssize_t huge_page_size = ucs_get_huge_page_size();
    const size_t page_size       = ucs_get_page_size();
    size_t length                = page_size;
    ucs_status_t status;
    int shmid;

    if (huge_page_size <= static_cast<ssize_t>(page_size)) {
        UCS_TEST_SKIP_R("huge pages are not supported");
    }

    /* Keep both neighbors and the entire rounded mapping in the reservation. */
    ucs::mmap_fixed_address region(2 * huge_page_size);
    char *base = static_cast<char*>(*region);
    char *ptr  = ucs_align_up_pow2_ptr(base + page_size, huge_page_size);
    void *addr = ptr;

    ptr[-1]        = 'a';
    ptr[page_size] = 'b';
    status         = ucs_sysv_alloc(&length, SIZE_MAX, &addr, SHM_HUGETLB,
                                    "fixed_hugetlb", &shmid);
    EXPECT_EQ('a', ptr[-1]);
    EXPECT_EQ('b', ptr[page_size]);
    if (status == UCS_ERR_NO_MEMORY) {
        UCS_TEST_SKIP_R("SysV huge pages are unavailable");
    }

    EXPECT_EQ(UCS_ERR_EXCEEDS_LIMIT, status);
    if (status == UCS_OK) {
        ASSERT_UCS_OK(ucs_sysv_free(addr));
        region.mark_unmapped(addr, length);
    }
}
#endif

UCS_TEST_F(test_sys, uuid) {
    std::set<uint64_t> uuids;
    for (unsigned i = 0; i < 10000; ++i) {
        uint64_t uuid = ucs_generate_uuid(0);
        std::pair<std::set<uint64_t>::iterator, bool> ret = uuids.insert(uuid);
        ASSERT_TRUE(ret.second);
    }
}

UCS_TEST_F(test_sys, machine_guid) {
    uint64_t guid1 = ucs_machine_guid();
    uint64_t guid2 = ucs_machine_guid();
    EXPECT_EQ(guid1, guid2);
}

UCS_TEST_F(test_sys, spinlock) {
    ucs_recursive_spinlock_t lock;
    pthread_t self;

    self = pthread_self();

    ucs_recursive_spinlock_init(&lock, 0);

    ucs_recursive_spin_lock(&lock);
    EXPECT_TRUE(ucs_recursive_spin_is_owner(&lock, self));

    /* coverity[double_lock] */
    ucs_recursive_spin_lock(&lock);
    EXPECT_TRUE(ucs_recursive_spin_is_owner(&lock, self));

    ucs_recursive_spin_unlock(&lock);
    EXPECT_TRUE(ucs_recursive_spin_is_owner(&lock, self));

    /* coverity[double_unlock] */
    ucs_recursive_spin_unlock(&lock);
    EXPECT_FALSE(ucs_recursive_spin_is_owner(&lock, self));
}

UCS_TEST_F(test_sys, get_mem_prot) {
    int x;

    ASSERT_TRUE( get_mem_prot(&x, sizeof(x)) & PROT_READ );
    ASSERT_TRUE( get_mem_prot(&x, sizeof(x)) & PROT_WRITE );
    ASSERT_TRUE( get_mem_prot((void*)&get_mem_prot, 1) & PROT_EXEC );

    ucs_time_t start_time = ucs_get_time();
    get_mem_prot(&x, sizeof(x));
    ucs_time_t duration = ucs_get_time() - start_time;
    UCS_TEST_MESSAGE << "Time: " << ucs_time_to_usec(duration) << " us";
}

UCS_TEST_F(test_sys, fcntl) {
    ucs_status_t status;
    int fd, fl;

    fd = open("/dev/null", O_RDONLY);
    if (fd < 0) {
        FAIL();
    }

    /* Add */
    status = ucs_sys_fcntl_modfl(fd, O_NONBLOCK, 0);
    EXPECT_TRUE(status == UCS_OK);

    fl = fcntl(fd, F_GETFL);
    EXPECT_GE(fl, 0);
    EXPECT_TRUE(fl & O_NONBLOCK);

    /* Remove */
    status = ucs_sys_fcntl_modfl(fd, 0, O_NONBLOCK);
    EXPECT_TRUE(status == UCS_OK);

    fl = fcntl(fd, F_GETFL);
    EXPECT_GE(fl, 0);
    EXPECT_FALSE(fl & O_NONBLOCK);

    close(fd);
}

UCS_TEST_F(test_sys, pidfd_getfd) {
    const bool supported = HAVE_DECL_SYS_PIDFD_GETFD;
    struct stat st = {}, dup_st = {};
    int pipefd[2], fd;
    ucs_status_t status;

    skip_if_no_pidfd_getfd();

    EXPECT_EQ(supported ? UCS_ERR_IO_ERROR : UCS_ERR_UNSUPPORTED,
              ucs_sys_pidfd_getfd(getpid(), -1, UCS_LOG_LEVEL_DEBUG, &fd));

    ASSERT_EQ(0, pipe(pipefd));
    status = ucs_sys_pidfd_getfd(getpid(), pipefd[1], UCS_LOG_LEVEL_DEBUG, &fd);
    EXPECT_EQ(supported ? UCS_OK : UCS_ERR_UNSUPPORTED, status);
    if (status == UCS_OK) {
        /* The new file descriptor refers to the write end of the same pipe */
        EXPECT_NE(pipefd[1], fd);
        EXPECT_EQ(FD_CLOEXEC, fcntl(fd, F_GETFD));
        EXPECT_EQ(O_WRONLY, fcntl(fd, F_GETFL) & O_ACCMODE);
        EXPECT_EQ(0, fstat(pipefd[1], &st));
        EXPECT_EQ(0, fstat(fd, &dup_st));
        EXPECT_EQ(st.st_dev, dup_st.st_dev);
        EXPECT_EQ(st.st_ino, dup_st.st_ino);
        close(fd);
    }

    close(pipefd[0]);
    close(pipefd[1]);
}

UCS_TEST_F(test_sys, memory) {
    size_t phys_size = ucs_get_phys_mem_size();
    UCS_TEST_MESSAGE << "Physical memory size: " << ucs::size_value(phys_size);
    EXPECT_GT(phys_size, 1ul * 1024 * 1024);
}

extern "C" {
int test_module_loaded = 0;
}

UCS_TEST_F(test_sys, module) {
    UCS_MODULE_FRAMEWORK_DECLARE(test);

    EXPECT_EQ(0, test_module_loaded);
    UCS_MODULE_FRAMEWORK_LOAD(test, 0);
    EXPECT_EQ(1, test_module_loaded);
}

UCS_TEST_F(test_sys, module_file_suffix) {
#ifndef UCX_MODULE_FILE_SUFFIX
    UCS_TEST_SKIP_R("module file suffix is not configured");
#else
    char suffixed_base[] = "libtest_module" UCX_MODULE_FILE_SUFFIX;
    char plain_base[]    = "libtest_module";
    char other_base[]    = "libother_module" UCX_MODULE_FILE_SUFFIX;

    ucs_module_normalize_base(suffixed_base, "libtest_");
    ucs_module_normalize_base(plain_base, "libtest_");
    ucs_module_normalize_base(other_base, "libtest_");

    EXPECT_STREQ("libtest_module", suffixed_base);
    EXPECT_STREQ("libtest_module", plain_base);
    EXPECT_STREQ("libother_module" UCX_MODULE_FILE_SUFFIX, other_base);
#endif
}

UCS_TEST_F(test_sys, lib_dlsym) {
    Dl_info sym_info;
    void *sym;

    skip_if_libucs_static();

    sym = ucs_sys_lib_dlsym(libucs_base(), "ucs_sys_get_lib_path");
    ASSERT_NE(nullptr, sym);
    ASSERT_NE(0, dladdr(sym, &sym_info));
    EXPECT_EQ(libucs_base(), sym_info.dli_fbase);
    EXPECT_STREQ(ucs_sys_get_lib_path(), sym_info.dli_fname);
}

/* A symbol of a dependency is found by dlsym() on the library, but it is not
 * defined by the library itself */
UCS_TEST_F(test_sys, lib_dlsym_dependency) {
    const char *symbol = "ucm_set_event_handler";
    Dl_info sym_info;
    void *sym;

    skip_if_libucs_static();

    ucs::handle<void*> lib(dlopen(ucs_sys_get_lib_path(),
                                  RTLD_LAZY | RTLD_NOLOAD),
                           [](void *handle) {
                               if (handle != nullptr) {
                                   dlclose(handle);
                               }
                           });
    ASSERT_NE(nullptr, lib.get());

    sym = dlsym(lib.get(), symbol);
    ASSERT_NE(nullptr, sym);
    ASSERT_NE(0, dladdr(sym, &sym_info));
    ASSERT_NE(libucs_base(), sym_info.dli_fbase);

    EXPECT_EQ(nullptr, ucs_sys_lib_dlsym(libucs_base(), symbol));
}

UCS_TEST_F(test_sys, lib_dlsym_missing) {
    skip_if_libucs_static();

    EXPECT_EQ(nullptr,
              ucs_sys_lib_dlsym(libucs_base(), "ucs_sys_lib_dlsym_missing"));
}

UCS_TEST_F(test_sys, lib_dlsym_not_in_library) {
    int on_stack = 0;

    EXPECT_EQ(nullptr, ucs_sys_lib_dlsym(&on_stack, "ucs_sys_get_lib_path"));
}

UCS_TEST_F(test_sys, soname_dlsym) {
    const char *symbol = "ucs_sys_get_lib_path";
    const char *soname;

    skip_if_libucs_static();

    /* The dynamic loader opens libucs by its soname */
    soname = ucs_basename(ucs_sys_get_lib_path());

    void *sym = ucs_sys_lib_dlsym(libucs_base(), symbol);

    ASSERT_NE(nullptr, sym);
    EXPECT_EQ(sym, ucs_sys_soname_dlsym(soname, symbol)) << soname;
    EXPECT_EQ(sym, ucs_sys_soname_dlsym(ucs_sys_get_lib_path(), symbol));
    EXPECT_EQ(nullptr,
              ucs_sys_soname_dlsym(soname, "ucs_sys_soname_dlsym_missing"));
    EXPECT_EQ(nullptr, ucs_sys_soname_dlsym("libucs_not_loaded.so.0", symbol));
}

UCS_TEST_F(test_sys, dirname) {
    char path[] = "/sys/devices/pci0000:00/0000:00:00.0";
    test_dirname(path, 3, "/sys");
}

UCS_TEST_F(test_sys, memunits_to_str) {
    test_memunits(256, "256");
    test_memunits(1256, "1256");
    test_memunits(UCS_KBYTE, "1K");
    test_memunits(UCS_MBYTE + UCS_KBYTE, "1025K");
    test_memunits(UCS_GBYTE, "1G");
    test_memunits(2 * UCS_GBYTE, "2G");
    test_memunits(UCS_TBYTE, "1T");
    test_memunits(UCS_TBYTE * 1024, "1P");
}

UCS_TEST_F(test_sys, cpu_cache) {
    check_cache_type(UCS_CPU_CACHE_L1d, "L1d");
    check_cache_type(UCS_CPU_CACHE_L1i, "L1i");
    check_cache_type(UCS_CPU_CACHE_L2, "L2");
    check_cache_type(UCS_CPU_CACHE_L3, "L3");
}
