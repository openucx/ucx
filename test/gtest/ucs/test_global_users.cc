/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
*
* See file LICENSE for terms.
*/

#include <common/test.h>
extern "C" {
#include <ucs/sys/global_users.h>
#include <ucs/sys/sys.h>
#include <ucs/sys/uid.h>
}

#include <sched.h>
#include <sys/wait.h>
#include <unistd.h>
#include <string>
#include <vector>


class test_global_users : private ucs::clear_dontcopy_regions,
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
        ucs_global_users_handler_t handler = {init_a, NULL, {}};
        size_t num_events                  = m_events.size();

        ucs_global_users_handler_add(&handler);
        ucs_global_users_handler_remove(&handler);
        return m_events.size() != num_events;
    }

    void skip_if_users()
    {
        if (has_users()) {
            UCS_TEST_SKIP_R("the process has UCX users");
        }
    }

    /* Add and remove a user, which releases process-wide state */
    static void cycle_users()
    {
        ucs_global_users_add();
        ucs_global_users_remove();
    }

    static int child_error(const std::string &msg)
    {
        UCS_TEST_MESSAGE << msg;
        return 1;
    }

    /* The last user discards the cached host name and namespaces */
    static int identity_change_child()
    {
        const std::string new_host_name = "ucx-global-users";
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

    static std::vector<std::string> m_events;
};

std::vector<std::string> test_global_users::m_events;


UCS_TEST_F(test_global_users, first_and_last_user) {
    ucs_global_users_handler_t handler = {init_a, cleanup_a, {}};

    skip_if_users();
    ucs_global_users_handler_add(&handler);

    ucs_global_users_add();
    ucs_global_users_add();
    ucs_global_users_remove();
    EXPECT_EQ(std::vector<std::string>({"init_a"}), m_events);

    ucs_global_users_remove();
    EXPECT_EQ(std::vector<std::string>({"init_a", "cleanup_a"}), m_events);

    /* The next user initializes the state again */
    cycle_users();
    EXPECT_EQ(std::vector<std::string>(
                      {"init_a", "cleanup_a", "init_a", "cleanup_a"}),
              m_events);

    ucs_global_users_handler_remove(&handler);
}

UCS_TEST_F(test_global_users, order) {
    ucs_global_users_handler_t handler_a = {init_a, cleanup_a, {}};
    ucs_global_users_handler_t handler_b = {init_b, cleanup_b, {}};

    skip_if_users();
    ucs_global_users_handler_add(&handler_a);
    ucs_global_users_handler_add(&handler_b);

    cycle_users();
    EXPECT_EQ(std::vector<std::string>(
                      {"init_a", "init_b", "cleanup_b", "cleanup_a"}),
              m_events);

    ucs_global_users_handler_remove(&handler_b);
    ucs_global_users_handler_remove(&handler_a);
}

UCS_TEST_F(test_global_users, add_handler_with_users) {
    ucs_global_users_handler_t handler_a = {init_a, cleanup_a, {}};
    ucs_global_users_handler_t handler_b = {init_b, cleanup_b, {}};

    skip_if_users();
    ucs_global_users_handler_add(&handler_a);

    ucs_global_users_add();
    ucs_global_users_handler_add(&handler_b);
    EXPECT_EQ(std::vector<std::string>({"init_a", "init_b"}), m_events);

    /* A removed handler is not called anymore */
    ucs_global_users_handler_remove(&handler_b);
    ucs_global_users_remove();
    EXPECT_EQ(std::vector<std::string>({"init_a", "init_b", "cleanup_a"}),
              m_events);

    ucs_global_users_handler_remove(&handler_a);
}

UCS_TEST_F(test_global_users, identity_is_read_again) {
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

    cycle_users();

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

UCS_TEST_F(test_global_users, identity_change) {
    int status;
    pid_t pid;

    pid = fork();
    ASSERT_NE(-1, pid) << strerror(errno);
    if (pid == 0) {
        _exit(identity_change_child());
    }

    ASSERT_EQ(pid, waitpid(pid, &status, 0));
    ASSERT_TRUE(WIFEXITED(status)) << ucs::exit_status_info(status);
    if (WEXITSTATUS(status) == CHILD_SKIP) {
        UCS_TEST_SKIP_R("UCX users exist, or cannot create namespaces");
    }

    EXPECT_EQ(0, WEXITSTATUS(status));
}
