/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
*
* See file LICENSE for terms.
*/

#include <common/test.h>
extern "C" {
#include <ucs/config/global_opts.h>
#include <ucs/memory/memtype_cache.h>
#include <ucs/memory/numa.h>
#include <ucs/sys/process_state.h>
#include <ucs/sys/string.h>
#include <ucs/sys/sys.h>
#include <ucs/sys/topo/base/topo.h>
#include <ucs/sys/uid.h>
#include <ucs/time/time.h>
}

#include <poll.h>
#include <sched.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>
#include <atomic>
#include <string>
#include <thread>
#include <vector>


class test_process_state : private ucs::clear_dontcopy_regions,
                          public ucs::test {
protected:
    /* Exit code of the child process when the test cannot run */
    static const int CHILD_SKIP = 77;

    void init() override
    {
        ucs::test::init();
        m_events.clear();
    }

    /* Whether the process has UCX users, which keep the process-wide state */
    static bool has_users()
    {
        ucs_process_state_handler_t handler = {init_a, NULL, {}};
        size_t num_events                   = m_events.size();

        ucs_process_state_register(&handler);
        ucs_process_state_unregister(&handler);
        return m_events.size() != num_events;
    }

    void skip_if_users()
    {
        if (has_users()) {
            UCS_TEST_SKIP_R("the process has UCX users");
        }
    }

    /* Hold and release the process state, which releases it */
    static void cycle_users()
    {
        ucs_process_state_hold();
        ucs_process_state_release();
    }

    static int child_error(const std::string &msg)
    {
        UCS_TEST_MESSAGE << msg;
        return 1;
    }

    void run_in_child(int (*check)(), const std::string &skip_reason)
    {
        int status;
        pid_t pid;

        pid = fork();
        ASSERT_NE(-1, pid) << strerror(errno);
        if (pid == 0) {
            _exit(check());
        }

        ASSERT_EQ(pid, waitpid(pid, &status, 0));
        ASSERT_TRUE(WIFEXITED(status)) << ucs::exit_status_info(status);
        if (WEXITSTATUS(status) == CHILD_SKIP) {
            UCS_TEST_SKIP_R(skip_reason);
        }

        EXPECT_EQ(0, WEXITSTATUS(status));
    }

    static bool wait_readable(int fd)
    {
        struct pollfd pfd = {fd, POLLIN, 0};

        return poll(&pfd, 1, 2000) == 1;
    }

    /* The VFS thread is stopped even if the daemon does not reply to the mount
     * request, or does not accept the connection */
    static int vfs_daemon_child(bool accept_conn)
    {
        const std::string sock_path = "/tmp/ucx_test_process_state_" +
                                      std::to_string(getpid()) + ".sock";
        struct sockaddr_un addr     = {};
        int listen_fd, conn_fd, ret;

        if (has_users()) {
            return CHILD_SKIP;
        }

        listen_fd = socket(AF_UNIX, SOCK_STREAM, 0);
        if (listen_fd < 0) {
            return child_error(std::string("failed to create a socket: ") +
                               strerror(errno));
        }

        addr.sun_family = AF_UNIX;
        ucs_strncpy_zero(addr.sun_path, sock_path.c_str(),
                         sizeof(addr.sun_path));
        /* A backlog of 0 still queues one connection */
        if ((bind(listen_fd, (struct sockaddr*)&addr, sizeof(addr)) != 0) ||
            (listen(listen_fd, 0) != 0)) {
            ret = child_error(std::string("failed to listen: ") +
                              strerror(errno));
            goto out;
        }

        if (ucs_global_opts_set_value("VFS_SOCK_PATH", sock_path.c_str()) !=
            UCS_OK) {
            ret = child_error("failed to set the VFS socket path");
            goto out;
        }

        ucs_process_state_hold();

        /* The thread connects only if VFS is enabled */
        if (!wait_readable(listen_fd)) {
            ucs_process_state_release();
            ret = CHILD_SKIP;
            goto out;
        }

        /* The child is killed if the release waits for the daemon */
        alarm(10);
        {
            scoped_log_handler slh(hide_warns_logger);

            if (accept_conn) {
                conn_fd = accept(listen_fd, NULL, NULL);
                wait_readable(conn_fd);
            } else {
                /* The connection which is not accepted fills the backlog, so
                 * the thread of the next user cannot connect */
                conn_fd = -1;
                ucs_process_state_release();
                ucs_process_state_hold();
            }

            ucs_process_state_release();
        }
        alarm(0);

        if (conn_fd >= 0) {
            close(conn_fd);
        }
        ret = 0;

    out:
        close(listen_fd);
        unlink(sock_path.c_str());
        return ret;
    }

    /* The last user discards the cached host name and namespaces */
    static int identity_change_child()
    {
        const std::string new_host_name = "ucx-process-state";
        std::string host_name;
        ucs_sys_ns_t user_ns, uts_ns;

        if (has_users()) {
            return CHILD_SKIP;
        }

        host_name = ucs_get_host_name();
        user_ns   = ucs_sys_get_ns(UCS_SYS_NS_TYPE_USER);
        uts_ns    = ucs_sys_get_ns(UCS_SYS_NS_TYPE_UTS);

        /* The process gets the capabilities of the new user namespace, which
         * owns the new UTS namespace */
        if (unshare(CLONE_NEWUSER | CLONE_NEWUTS) != 0) {
            return CHILD_SKIP;
        }

        if (sethostname(new_host_name.c_str(), new_host_name.size()) != 0) {
            return child_error(std::string("failed to set the host name: ") +
                               strerror(errno));
        }

        if ((ucs_get_host_name() != host_name) ||
            (ucs_sys_get_ns(UCS_SYS_NS_TYPE_USER) != user_ns) ||
            (ucs_sys_get_ns(UCS_SYS_NS_TYPE_UTS) != uts_ns)) {
            return child_error("the identity was read again");
        }

        cycle_users();

        if (ucs_get_host_name() != new_host_name) {
            return child_error(std::string("host name after the last user: ") +
                               ucs_get_host_name());
        }

        if ((ucs_sys_get_ns(UCS_SYS_NS_TYPE_USER) == user_ns) ||
            (ucs_sys_get_ns(UCS_SYS_NS_TYPE_UTS) == uts_ns)) {
            return child_error("namespaces after the last user");
        }

        return 0;
    }

    static int vfs_daemon_no_reply_child()
    {
        return vfs_daemon_child(true);
    }

    static int vfs_daemon_no_accept_child()
    {
        return vfs_daemon_child(false);
    }

    static void init_a()
    {
        m_events.push_back("init_a");
    }

    static void cleanup_a()
    {
        m_events.push_back("cleanup_a");
    }

    static void init_b()
    {
        m_events.push_back("init_b");
    }

    static void cleanup_b()
    {
        m_events.push_back("cleanup_b");
    }

    /* The handlers run with the lock of the process state held */
    static void init_active()
    {
        m_num_errors += m_active;
        m_active      = true;
        ++m_num_init;
    }

    static void cleanup_active()
    {
        m_num_errors += !m_active;
        m_active      = false;
        ++m_num_cleanup;
    }

    static std::vector<std::string> m_events;
    static std::atomic<bool> m_active;
    static unsigned m_num_init;
    static unsigned m_num_cleanup;
    static unsigned m_num_errors;
};

std::vector<std::string> test_process_state::m_events;
std::atomic<bool> test_process_state::m_active(false);
unsigned test_process_state::m_num_init    = 0;
unsigned test_process_state::m_num_cleanup = 0;
unsigned test_process_state::m_num_errors  = 0;


UCS_TEST_F(test_process_state, first_and_last_user) {
    skip_if_users();
    ucs::scoped_process_state_handler handler(init_a, cleanup_a);

    ucs_process_state_hold();
    ucs_process_state_hold();
    ucs_process_state_release();
    EXPECT_EQ(std::vector<std::string>({"init_a"}), m_events);

    ucs_process_state_release();
    EXPECT_EQ(std::vector<std::string>({"init_a", "cleanup_a"}), m_events);

    /* The next user initializes the state again */
    cycle_users();
    EXPECT_EQ(std::vector<std::string>(
                      {"init_a", "cleanup_a", "init_a", "cleanup_a"}),
              m_events);
}

UCS_TEST_F(test_process_state, order) {
    skip_if_users();
    ucs::scoped_process_state_handler handler_a(init_a, cleanup_a);
    ucs::scoped_process_state_handler handler_b(init_b, cleanup_b);

    cycle_users();
    EXPECT_EQ(std::vector<std::string>(
                      {"init_a", "init_b", "cleanup_b", "cleanup_a"}),
              m_events);
}

UCS_TEST_F(test_process_state, register_with_users) {
    skip_if_users();
    ucs::scoped_process_state_handler handler_a(init_a, cleanup_a);

    ucs_process_state_hold();
    {
        ucs::scoped_process_state_handler handler_b(init_b, cleanup_b);
        EXPECT_EQ(std::vector<std::string>({"init_a", "init_b"}), m_events);
    }

    /* A removed handler is not called anymore */
    ucs_process_state_release();
    EXPECT_EQ(std::vector<std::string>({"init_a", "init_b", "cleanup_a"}),
              m_events);
}

/* Users which hold and release the process state at once never see it
 * released, and the handlers alternate */
UCS_TEST_F(test_process_state, concurrent_hold_release) {
    const int num_threads    = 4;
    const int num_iterations = 1000;
    std::atomic<int> num_failures(0);
    std::vector<std::thread> threads;

    skip_if_users();
    m_active      = false;
    m_num_init    = 0;
    m_num_cleanup = 0;
    m_num_errors  = 0;
    ucs::scoped_process_state_handler handler(init_active, cleanup_active);

    for (int i = 0; i < num_threads; ++i) {
        threads.emplace_back([&]() {
            for (int j = 0; j < num_iterations; ++j) {
                ucs_process_state_hold();
                num_failures += !m_active;
                ucs_process_state_release();
            }
        });
    }

    for (std::thread &thread : threads) {
        thread.join();
    }

    EXPECT_EQ(0, num_failures.load());
    EXPECT_EQ(0u, m_num_errors);
    EXPECT_FALSE(m_active);
    EXPECT_GT(m_num_init, 0u);
    EXPECT_EQ(m_num_init, m_num_cleanup);
}

UCS_TEST_F(test_process_state, identity_is_read_again) {
    unsigned lo_index, lo_index_after;
    ucs_status_t status, status_after;

    skip_if_users();

    uint64_t system_id    = ucs_get_system_id();
    uint64_t machine_guid = ucs_machine_guid();
    std::string host_name = ucs_get_host_name();
    ucs_sys_ns_t pid_ns   = ucs_sys_get_ns(UCS_SYS_NS_TYPE_PID);
    ucs_sys_ns_t net_ns   = ucs_sys_get_ns(UCS_SYS_NS_TYPE_NET);
    std::string product   = ucs_sys_dmi_product_name();
    status                = ucs_get_loopback_ndev_index(&lo_index);
    unsigned num_nodes    = ucs_numa_num_configured_nodes();
    unsigned num_cpus     = ucs_numa_num_configured_cpus();
    ucs_numa_node_t node  = ucs_numa_node_of_cpu(0);
    double clocks         = ucs_get_cpu_clocks_per_sec();

    cycle_users();

    /* A measured TSC frequency can differ slightly */
    ucs_process_state_hold();
    EXPECT_NEAR(clocks, ucs_get_cpu_clocks_per_sec(), clocks * 1e-3);
    ucs_process_state_release();

    EXPECT_EQ(num_nodes, ucs_numa_num_configured_nodes());
    EXPECT_EQ(num_cpus, ucs_numa_num_configured_cpus());
    EXPECT_EQ(node, ucs_numa_node_of_cpu(0));

    EXPECT_EQ(system_id, ucs_get_system_id());
    EXPECT_EQ(machine_guid, ucs_machine_guid());
    EXPECT_EQ(host_name, ucs_get_host_name());
    EXPECT_EQ(pid_ns, ucs_sys_get_ns(UCS_SYS_NS_TYPE_PID));
    EXPECT_EQ(net_ns, ucs_sys_get_ns(UCS_SYS_NS_TYPE_NET));
    EXPECT_EQ(product, ucs_sys_dmi_product_name());

    status_after = ucs_get_loopback_ndev_index(&lo_index_after);
    EXPECT_EQ(status, status_after);
    if (status == UCS_OK) {
        EXPECT_EQ(lo_index, lo_index_after);
    }
}

UCS_TEST_F(test_process_state, topology_is_released) {
    const ucs_sys_bus_id_t bus_id = {0xffff, 0xff, 0x1f, 0x7};
    ucs_sys_device_t sys_dev;

    skip_if_users();

    ucs_process_state_hold();
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id, &sys_dev));
    ASSERT_UCS_OK(ucs_topo_sys_device_set_name(sys_dev, "test_dev", 100));
    EXPECT_NE(0u, ucs_topo_num_devices());
    ucs_process_state_release();

    EXPECT_EQ(0u, ucs_topo_num_devices());

    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id, &sys_dev));
    EXPECT_STRNE("test_dev", ucs_topo_sys_device_get_name(sys_dev));
}

UCS_TEST_F(test_process_state, memtype_cache_is_released) {
    std::vector<char> buf(ucs_get_page_size());
    ucs_memory_info_t mem_info;
    ucs_status_t status;

    skip_if_users();

    ucs_process_state_hold();
    /* The lookup creates the cache, which is needed to update it */
    status = ucs_memtype_cache_lookup(buf.data(), buf.size(), &mem_info);
    if (status != UCS_ERR_UNSUPPORTED) {
        ucs_memtype_cache_update(buf.data(), buf.size(), UCS_MEMORY_TYPE_CUDA,
                                 UCS_SYS_DEVICE_ID_UNKNOWN, 0);
        status = ucs_memtype_cache_lookup(buf.data(), buf.size(), &mem_info);
    }
    ucs_process_state_release();
    if (status == UCS_ERR_UNSUPPORTED) {
        UCS_TEST_SKIP_R("the memory type cache is disabled");
    }

    ASSERT_UCS_OK(status);
    EXPECT_EQ(UCS_MEMORY_TYPE_CUDA, mem_info.type);
    EXPECT_EQ(UCS_ERR_NO_ELEM,
              ucs_memtype_cache_lookup(buf.data(), buf.size(), &mem_info));
}

UCS_TEST_F(test_process_state, identity_change) {
    run_in_child(identity_change_child,
                 "UCX users exist, or cannot create namespaces");
}

UCS_TEST_F(test_process_state, vfs_daemon_no_reply) {
    run_in_child(vfs_daemon_no_reply_child,
                 "UCX users exist, or VFS is disabled");
}

UCS_TEST_F(test_process_state, vfs_daemon_no_accept) {
    run_in_child(vfs_daemon_no_accept_child,
                 "UCX users exist, or VFS is disabled");
}
