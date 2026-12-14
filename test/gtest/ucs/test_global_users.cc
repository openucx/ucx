/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
*
* See file LICENSE for terms.
*/

#include <common/test.h>
extern "C" {
#include <ucs/sys/global_users.h>
#include <ucs/sys/netlink.h>
#include <ucs/sys/sock.h>
#include <ucs/sys/sys.h>
#include <ucs/sys/uid.h>
}

#include <arpa/inet.h>
#include <string>
#include <vector>


class test_global_users : public ucs::test {
protected:
    void init() override
    {
        ucs::test::init();
        m_events.clear();
    }

    /* Add a handler and check that the process has no other UCX users */
    void add_handler(ucs_global_users_handler_t *handler)
    {
        size_t num_events = m_events.size();

        ucs_global_users_handler_add(handler);
        if (m_events.size() != num_events) {
            ucs_global_users_handler_remove(handler);
            UCS_TEST_SKIP_R("the process has UCX users");
        }
    }

    /* Add and remove a user, which releases process-wide state */
    static void cycle_users()
    {
        ucs_global_users_add();
        ucs_global_users_remove();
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

    add_handler(&handler);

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

    add_handler(&handler_a);
    add_handler(&handler_b);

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

    add_handler(&handler_a);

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
    ucs_global_users_handler_t handler = {init_a, cleanup_a, {}};
    unsigned lo_index, lo_index_after;
    ucs_status_t status, status_after;

    add_handler(&handler);
    ucs_global_users_handler_remove(&handler);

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

UCS_TEST_F(test_global_users, netlink_is_read_again) {
    ucs_global_users_handler_t handler = {init_a, cleanup_a, {}};
    struct sockaddr_in sin             = {};

    add_handler(&handler);
    ucs_global_users_handler_remove(&handler);

    sin.sin_family = AF_INET;
    ASSERT_EQ(1, inet_pton(AF_INET, "127.0.0.1", &sin.sin_addr));
    int is_host_addr = ucs_netlink_is_host_addr((struct sockaddr*)&sin);

    cycle_users();
    EXPECT_EQ(is_host_addr, ucs_netlink_is_host_addr((struct sockaddr*)&sin));

    /* Twice, to check that the caches were emptied and filled again */
    cycle_users();
    EXPECT_EQ(is_host_addr, ucs_netlink_is_host_addr((struct sockaddr*)&sin));
}
