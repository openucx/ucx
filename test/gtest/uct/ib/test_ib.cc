/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
* Copyright (C) UT-Battelle, LLC. 2014. ALL RIGHTS RESERVED.
* See file LICENSE for terms.
*/

#include <uct/ib/test_ib.h>
#include <uct/api/v2/uct_v2.h>
#include <climits>
extern "C" {
#include <uct/ib/base/ib_log.h>
}
#ifdef HAVE_MLX5_DV
extern "C" {
#include <uct/ib/mlx5/ib_mlx5.h>
#include <uct/ib/mlx5/rc/rc_mlx5_common.h>
}
#endif


test_uct_ib::test_uct_ib() : m_e1(NULL), m_e2(NULL) { }

void test_uct_ib::create_connected_entities() {
    m_e1 = uct_test::create_entity(0);
    m_e2 = uct_test::create_entity(0);

    m_entities.push_back(m_e1);
    m_entities.push_back(m_e2);

    m_e1->connect(0, *m_e2, 0);
    m_e2->connect(0, *m_e1, 0);
}

void test_uct_ib::init() {
    uct_test::init();
    create_connected_entities();
    check_skip_test();
    test_uct_ib::m_ib_am_handler_counter = 0;
}

void test_uct_ib::cleanup_entities()
{
    m_e1->destroy_eps();
    m_e2->destroy_eps();
    m_entities.remove(m_e1);
    m_entities.remove(m_e2);
    m_e1 = NULL;
    m_e2 = NULL;
}

void test_uct_ib::get_device_address(entity *e, std::vector<uint8_t> &dev_addr)
{
    dev_addr.resize(e->iface_attr().device_addr_len);
    ASSERT_UCS_OK(uct_iface_get_device_address(
            e->iface(), (uct_device_addr_t*)&dev_addr[0]));
}

int test_uct_ib::check_is_reachable(entity *from, entity *to, std::string &info)
{
    /* The buffer must stay valid even for a zero-length iface address */
    std::vector<uint8_t> iface_addr(to->iface_attr().iface_addr_len + 1);
    std::vector<uint8_t> dev_addr;
    uct_iface_is_reachable_params_t params;
    char info_str[256];
    int reachable;

    get_device_address(to, dev_addr);
    EXPECT_UCS_OK(uct_iface_get_address(to->iface(),
                                        (uct_iface_addr_t*)&iface_addr[0]));

    info_str[0]       = '\0';
    params.field_mask = UCT_IFACE_IS_REACHABLE_FIELD_DEVICE_ADDR |
                        UCT_IFACE_IS_REACHABLE_FIELD_IFACE_ADDR |
                        UCT_IFACE_IS_REACHABLE_FIELD_INFO_STRING |
                        UCT_IFACE_IS_REACHABLE_FIELD_INFO_STRING_LENGTH;
    params.device_addr        = (const uct_device_addr_t*)&dev_addr[0];
    params.iface_addr         = (const uct_iface_addr_t*)&iface_addr[0];
    params.info_string        = info_str;
    params.info_string_length = sizeof(info_str);

    reachable = uct_iface_is_reachable_v2(from->iface(), &params);
    info      = info_str;
    return reachable;
}

ucs_status_t test_uct_ib::ib_am_handler(void *arg, void *data,
                                        size_t length, unsigned flags) {
    recv_desc_t *my_desc  = (recv_desc_t *) arg;
    uint64_t *test_ib_hdr = (uint64_t *) data;
    uint64_t *actual_data = (uint64_t *) test_ib_hdr + 1;
    unsigned data_length  = length - sizeof(test_ib_hdr);

    my_desc->length = data_length;
    if (*test_ib_hdr == 0xbeef) {
        memcpy(my_desc + 1, actual_data , data_length);
    }
    ++test_uct_ib::m_ib_am_handler_counter;
    return UCS_OK;
}

void test_uct_ib::send_recv_short() {
    size_t start_am_counter = test_uct_ib::m_ib_am_handler_counter;
    uint64_t send_data      = 0xdeadbeef;
    uint64_t test_ib_hdr    = 0xbeef;
    recv_desc_t *recv_buffer;
    ucs_status_t status;

    check_caps_skip(UCT_IFACE_FLAG_AM_SHORT);

    recv_buffer = (recv_desc_t *) malloc(sizeof(*recv_buffer) + sizeof(uint64_t));
    recv_buffer->length = 0; /* Initialize length to 0 */

    /* set a callback for the uct to invoke for receiving the data */
    uct_iface_set_am_handler(m_e2->iface(), 0, ib_am_handler, recv_buffer, 0);

    /* send the data */
    status = uct_ep_am_short(m_e1->ep(0), 0, test_ib_hdr,
                             &send_data, sizeof(send_data));
    EXPECT_TRUE((status == UCS_OK) || (status == UCS_INPROGRESS));

    flush();
    wait_for_value(&test_uct_ib::m_ib_am_handler_counter,
                   start_am_counter + 1, true);

    ASSERT_EQ(sizeof(send_data), recv_buffer->length);
    EXPECT_EQ(send_data, *(uint64_t*)(recv_buffer+1));

    free(recv_buffer);
}

size_t test_uct_ib::m_ib_am_handler_counter = 0;

class test_uct_ib_perf : public test_uct_ib {
protected:
    void create_connected_entities() override
    {
        m_e1 = uct_test::create_entity(0);
        m_entities.push_back(m_e1);
    }

    static uct_perf_attr_t init_perf_attr(uct_ep_operation_t op)
    {
        uct_perf_attr_t perf_attr = {};

        perf_attr.field_mask         = UCT_PERF_ATTR_FIELD_OPERATION |
                                       UCT_PERF_ATTR_FIELD_LOCAL_MEMORY_TYPE |
                                       UCT_PERF_ATTR_FIELD_REMOTE_MEMORY_TYPE |
                                       UCT_PERF_ATTR_FIELD_LOCAL_SYS_DEVICE |
                                       UCT_PERF_ATTR_FIELD_REMOTE_SYS_DEVICE |
                                       UCT_PERF_ATTR_FIELD_BANDWIDTH |
                                       UCT_PERF_ATTR_FIELD_PATH_BANDWIDTH;
        perf_attr.operation          = op;
        perf_attr.local_memory_type  = UCS_MEMORY_TYPE_HOST;
        perf_attr.remote_memory_type = UCS_MEMORY_TYPE_HOST;
        perf_attr.local_sys_device   = UCS_SYS_DEVICE_ID_UNKNOWN;
        perf_attr.remote_sys_device  = UCS_SYS_DEVICE_ID_UNKNOWN;

        return perf_attr;
    }

    void check_get_put_bandwidth(bool expect_equal_bandwidth)
    {
        uct_ib_iface_t *iface    = ucs_derived_of(m_e1->iface(),
                                                  uct_ib_iface_t);
        uct_perf_attr_t get_perf = init_perf_attr(UCT_EP_OP_GET_ZCOPY);
        uct_perf_attr_t put_perf = init_perf_attr(UCT_EP_OP_PUT_ZCOPY);

        if (!(m_e1->iface_attr().cap.flags & UCT_IFACE_FLAG_GET_ZCOPY) ||
            !(m_e1->iface_attr().cap.flags & UCT_IFACE_FLAG_PUT_ZCOPY)) {
            UCS_TEST_SKIP_R("requires PUT and GET zcopy");
        }

        ASSERT_UCS_OK(uct_iface_estimate_perf(m_e1->iface(), &get_perf));
        ASSERT_UCS_OK(uct_iface_estimate_perf(m_e1->iface(), &put_perf));

        const auto &iface_attr    = m_e1->iface_attr();
        const auto num_paths      = iface_attr.dev_num_paths;
        const bool xdr_port       = uct_ib_iface_port_is_xdr(iface);
        const bool multiplane_xdr = uct_ib_iface_is_multiplane_xdr_bw(iface);
        const double put_bw       = put_perf.bandwidth.shared;
        double expected_get_bw    = put_bw;

        if (xdr_port || multiplane_xdr) {
            const double xdr_read_ratio = 0.4;

            if (!expect_equal_bandwidth) {
                expected_get_bw = ucs_min(put_bw,
                                          put_bw * num_paths * xdr_read_ratio);
            }

            const bool roce_lag = uct_ib_iface_is_roce(iface) &&
                                  (uct_ib_iface_roce_lag_level(iface) > 1);

            const bool xdr_lag              = roce_lag && multiplane_xdr;
            const bool xdr_port_without_lag = xdr_port && !roce_lag;

            if (xdr_lag || xdr_port_without_lag) {
                const double xdr_read_path_limit = 35e9;
                double path_ratio                = xdr_read_ratio;

                if (xdr_lag) {
                    path_ratio = ucs_min(path_ratio, 1.0 / num_paths);
                }

                const double expected_get_path_bw =
                        ucs_min(iface_attr.bandwidth.shared * path_ratio,
                                xdr_read_path_limit);

                EXPECT_DOUBLE_EQ(expected_get_path_bw,
                                 get_perf.path_bandwidth.shared);
            }
        }

        EXPECT_DOUBLE_EQ(expected_get_bw, get_perf.bandwidth.shared);
    }
};

UCS_TEST_P(test_uct_ib_perf, get_path_bandwidth, "IB_NUM_PATHS?=auto")
{
    check_get_put_bandwidth(false);
}

UCS_TEST_P(test_uct_ib_perf, get_path_bandwidth_explicit_num_paths,
           "IB_NUM_PATHS=4")
{
    check_get_put_bandwidth(true);
}

UCT_INSTANTIATE_IB_TEST_CASE(test_uct_ib_perf);

class test_uct_ib_addr : public test_uct_ib {
public:
    uct_ib_iface_config_t *ib_config() {
        return ucs_derived_of(m_iface_config, uct_ib_iface_config_t);
    }

    void test_address_pack(uint64_t subnet_prefix) {
        uct_ib_iface_t *iface = ucs_derived_of(m_e1->iface(), uct_ib_iface_t);
        static const uint16_t lid_in = 0x1ee7;
        union ibv_gid gid_in;
        uct_ib_address_t *ib_addr;
        size_t address_size;

        gid_in.global.subnet_prefix = subnet_prefix;
        gid_in.global.interface_id  = 0xdeadbeef;

        uct_ib_address_pack_params_t pack_params;
        pack_params.flags     = uct_ib_iface_address_pack_flags(iface);
        pack_params.gid       = gid_in;
        pack_params.lid       = lid_in;
        pack_params.roce_info = iface->gid_info.roce_info;
        pack_params.path_mtu  = iface->config.path_mtu;
        pack_params.gid_index = std::numeric_limits<uint8_t>::max();
        pack_params.pkey      = iface->pkey;
        address_size          = uct_ib_address_size(&pack_params);
        ib_addr               = (uct_ib_address_t*)malloc(address_size);
        uct_ib_address_pack(&pack_params, ib_addr);

        uct_ib_address_pack_params_t unpack_params;
        ASSERT_UCS_OK(uct_ib_address_unpack(ib_addr, &unpack_params));

        if (uct_ib_iface_is_roce(iface)) {
            EXPECT_TRUE(iface->config.force_global_addr);
            EXPECT_TRUE((unpack_params.flags & UCT_IB_ADDRESS_PACK_FLAG_ETH) != 0);
            EXPECT_EQ(iface->gid_info.roce_info.addr_family,
                      unpack_params.roce_info.addr_family);
            EXPECT_EQ(iface->gid_info.roce_info.ver,
                      unpack_params.roce_info.ver);
        } else {
            EXPECT_EQ(lid_in, unpack_params.lid);
        }

        if (ib_config()->is_global &&
            !(unpack_params.flags & UCT_IB_ADDRESS_PACK_FLAG_ETH)) {
            EXPECT_TRUE(unpack_params.flags & UCT_IB_ADDRESS_PACK_FLAG_SUBNET_PREFIX);
            EXPECT_EQ(gid_in.global.subnet_prefix, unpack_params.gid.global.subnet_prefix);

            EXPECT_TRUE(unpack_params.flags & UCT_IB_ADDRESS_PACK_FLAG_INTERFACE_ID);
            EXPECT_EQ(gid_in.global.interface_id, unpack_params.gid.global.interface_id);
        }

        if (iface->config.path_mtu == IBV_MTU_4096) {
            EXPECT_FALSE(unpack_params.flags &
                         UCT_IB_ADDRESS_PACK_FLAG_PATH_MTU);
            EXPECT_EQ(UCT_IB_ADDRESS_INVALID_PATH_MTU, unpack_params.path_mtu);
        } else {
            EXPECT_TRUE(unpack_params.flags &
                        UCT_IB_ADDRESS_PACK_FLAG_PATH_MTU);
            EXPECT_EQ(iface->config.path_mtu, unpack_params.path_mtu);
        }

        EXPECT_TRUE(!(unpack_params.flags & UCT_IB_ADDRESS_PACK_FLAG_GID_INDEX));
        EXPECT_EQ(UCT_IB_ADDRESS_INVALID_GID_INDEX, unpack_params.gid_index);

        EXPECT_TRUE((unpack_params.flags & UCT_IB_ADDRESS_PACK_FLAG_PKEY) != 0);
        EXPECT_EQ(iface->pkey, unpack_params.pkey);

        free(ib_addr);
    }

    void test_fill_ah_attr(uint64_t subnet_prefix) {
        uct_ib_iface_t *iface      = ucs_derived_of(m_e1->iface(),
                                                    uct_ib_iface_t);
        static const uint16_t lid  = 0x1ee7;
        const int config_is_global = ib_config()->is_global ||
                                     /* compatibility UCT_IB_ADDRESS_TYPE_GLOBAL */
                                     (ib_config()->addr_type == 2);
        union ibv_gid gid;
        struct ibv_ah_attr ah_attr;

        ASSERT_EQ(iface->config.force_global_addr,
                  config_is_global || uct_ib_iface_is_roce(iface) ||
                          ucs::is_aws());

        gid.global.subnet_prefix = subnet_prefix ?: iface->gid_info.gid.global.subnet_prefix;
        gid.global.interface_id  = 0xdeadbeef;

        uct_ib_iface_fill_ah_attr_from_gid_lid(iface, lid, &gid,
                                               iface->gid_info.gid_index, 0,
                                               &ah_attr);

        if (uct_ib_iface_is_roce(iface)) {
            /* in case of roce, should be global */
            EXPECT_TRUE(ah_attr.is_global);
        } else if (config_is_global) {
            /* in case of global address is forced - ah_attr should use GRH */
            EXPECT_TRUE(ah_attr.is_global);
        } else if (iface->gid_info.gid.global.subnet_prefix == gid.global.subnet_prefix) {
            /* in case of subnets are same - ah_attr depend from forced/nonforced GRH */
            EXPECT_EQ(ucs::is_aws(), ah_attr.is_global);
        } else if (iface->gid_info.gid.global.subnet_prefix != gid.global.subnet_prefix) {
            /* in case of subnets are different - ah_attr should use GRH */
            EXPECT_TRUE(ah_attr.is_global);
        }
    }

    /* Check the affinity of the interface with its own address, with the GID
     * bit flip_bit flipped if it is not negative, and with the other address
     * family if flip_af */
    void check_affinity(int flip_bit, unsigned expected, bool flip_af = false)
    {
        const uct_iface_attr_t &iface_attr = m_e1->iface_attr();
        std::vector<char> dev_addr(iface_attr.device_addr_len);
        std::vector<char> iface_addr(ucs_max(iface_attr.iface_addr_len, 1ul));
        uct_ib_address_t *ib_addr = (uct_ib_address_t*)&dev_addr[0];
        uct_iface_is_reachable_params_t params;
        unsigned affinity = UINT_MAX;

        ASSERT_UCS_OK(uct_iface_get_device_address(
                m_e1->iface(), (uct_device_addr_t*)ib_addr));
        ASSERT_UCS_OK(uct_iface_get_address(
                m_e1->iface(), (uct_iface_addr_t*)&iface_addr[0]));
        if (flip_bit >= 0) {
            /* The GID of a RoCE address follows its header */
            union ibv_gid *gid = (union ibv_gid*)(ib_addr + 1);
            gid->raw[flip_bit / 8] ^= UCS_BIT(7 - (flip_bit % 8));
        }
        if (flip_af) {
            ib_addr->flags ^= UCT_IB_ADDRESS_FLAG_ROCE_IPV6;
        }

        params.field_mask = UCT_IFACE_IS_REACHABLE_FIELD_DEVICE_ADDR |
                            UCT_IFACE_IS_REACHABLE_FIELD_IFACE_ADDR |
                            UCT_IFACE_IS_REACHABLE_FIELD_DEVICE_ADDR_LENGTH |
                            UCT_IFACE_IS_REACHABLE_FIELD_IFACE_ADDR_LENGTH |
                            UCT_IFACE_IS_REACHABLE_FIELD_AFFINITY;
        params.device_addr        = (uct_device_addr_t*)ib_addr;
        params.device_addr_length = iface_attr.device_addr_len;
        params.iface_addr         = (uct_iface_addr_t*)&iface_addr[0];
        params.iface_addr_length  = iface_attr.iface_addr_len;
        params.affinity           = &affinity;

        EXPECT_TRUE(uct_iface_is_reachable_v2(m_e1->iface(), &params))
                << "flip_bit " << flip_bit;
        EXPECT_EQ(expected, affinity) << "flip_bit " << flip_bit;
    }
};

/* The route check is disabled for the modified GIDs */
UCS_TEST_P(test_uct_ib_addr, affinity, "IB_ROCE_REACHABILITY_MODE=all")
{
    uct_ib_iface_t *iface = ucs_derived_of(m_e1->iface(), uct_ib_iface_t);

    if (!uct_ib_iface_is_roce_v2(iface)) {
        /* Only RoCEv2 reports an affinity */
        check_affinity(-1, UINT_MAX);
        return;
    }

    /* The affinity is the number of leading IP address bits in common, scaled
     * to 128 bits for IPv4, and none with another address family */
    check_affinity(-1, 128);
    if (iface->gid_info.roce_info.addr_family == AF_INET) {
        for (int bit : {96, 97, 120, 127}) {
            check_affinity(bit, (bit - 96) * 4);
        }
        /* Only the IPv4 address of an IPv4-mapped GID counts */
        check_affinity(0, 128);
    } else {
        for (int bit : {0, 1, 63, 64, 100, 126, 127}) {
            check_affinity(bit, bit);
        }
    }
    check_affinity(-1, 0, true);
}

UCS_TEST_P(test_uct_ib_addr, address_pack) {
    test_address_pack(UCT_IB_LINK_LOCAL_PREFIX);
    test_address_pack(UCT_IB_SITE_LOCAL_PREFIX | htobe64(0x7200));
    test_address_pack(0xdeadfeedbeefa880ul);
}

UCS_TEST_P(test_uct_ib_addr, address_pack_path_mtu, "IB_PATH_MTU=2048")
{
    uct_ib_iface_t *iface = ucs_derived_of(m_entities.front()->iface(),
                                           uct_ib_iface_t);
    size_t addr_len       = uct_ib_iface_address_size(iface);
    std::vector<char> buffer(addr_len);
    uct_ib_address_t *addr = (uct_ib_address_t*)&buffer[0];
    uct_ib_iface_address_pack(iface, addr);
    uct_ib_address_pack_params_t params;
    ASSERT_UCS_OK(uct_ib_address_unpack(addr, &params));
    EXPECT_TRUE(params.flags & UCT_IB_ADDRESS_PACK_FLAG_PATH_MTU);
    EXPECT_EQ(IBV_MTU_2048, params.path_mtu);
}

UCS_TEST_P(test_uct_ib_addr, fill_ah_attr) {
    test_fill_ah_attr(UCT_IB_LINK_LOCAL_PREFIX);
    test_fill_ah_attr(UCT_IB_SITE_LOCAL_PREFIX | htobe64(0x7200));
    test_fill_ah_attr(0xdeadfeedbeefa880ul);
    test_fill_ah_attr(0l);
}

UCS_TEST_P(test_uct_ib_addr, address_pack_global, "IB_IS_GLOBAL=y") {
    test_address_pack(UCT_IB_LINK_LOCAL_PREFIX);
    test_address_pack(UCT_IB_SITE_LOCAL_PREFIX | htobe64(0x7200));
    test_address_pack(0xdeadfeedbeefa880ul);
}

UCS_TEST_P(test_uct_ib_addr, fill_ah_attr_global, "IB_IS_GLOBAL=y") {
    test_fill_ah_attr(UCT_IB_LINK_LOCAL_PREFIX);
    test_fill_ah_attr(UCT_IB_SITE_LOCAL_PREFIX | htobe64(0x7200));
    test_fill_ah_attr(0xdeadfeedbeefa880ul);
    test_fill_ah_attr(0l);
}

UCT_INSTANTIATE_IB_TEST_CASE(test_uct_ib_addr);


class test_uct_ib_fabric_id : public test_uct_ib {
public:
    /* Every test creates its own entities, with the fabric id it needs */
    void init() {
        uct_test::init();
    }

protected:
    /* Identifier "0" puts the interface on the default fabric */
    void create_entities(const std::string &fabric_id1,
                         const std::string &fabric_id2) {
        modify_config("IB_FABRIC_ID", fabric_id1);
        m_e1 = uct_test::create_entity(0);
        m_entities.push_back(m_e1);

        modify_config("IB_FABRIC_ID", fabric_id2);
        m_e2 = uct_test::create_entity(0);
        m_entities.push_back(m_e2);
    }

    void check_unreachable(entity *from, entity *to,
                           const std::string &expected_info)
    {
        std::string info;

        EXPECT_FALSE(check_is_reachable(from, to, info));
        EXPECT_EQ(expected_info, info);
    }

    /* Packed device address length of an interface with the given fabric id */
    size_t fabric_id_addr_len(const std::string &fabric_id) {
        std::vector<uint8_t> dev_addr;
        size_t addr_len;

        create_entities(fabric_id, fabric_id);
        addr_len = m_e1->iface_attr().device_addr_len;
        EXPECT_EQ(addr_len, m_e2->iface_attr().device_addr_len);

        get_device_address(m_e1, dev_addr);
        EXPECT_EQ(addr_len, uct_ib_address_packed_size(
                                    (const uct_ib_address_t*)&dev_addr[0]));
        cleanup_entities();

        return addr_len;
    }
};

UCS_TEST_P(test_uct_ib_fabric_id, unset_keeps_address_format) {
    std::vector<uint8_t> dev_addr;
    std::string info;

    create_entities("0", "0");

    /* Nothing is appended to the address, and no address flag is consumed */
    get_device_address(m_e1, dev_addr);
    EXPECT_FALSE(((const uct_ib_address_t*)&dev_addr[0])->flags &
                 UCT_IB_ADDRESS_FLAG_FABRIC_ID);

    EXPECT_TRUE(check_is_reachable(m_e1, m_e2, info)) << info;
    EXPECT_TRUE(check_is_reachable(m_e2, m_e1, info)) << info;

    cleanup_entities();
}

UCS_TEST_P(test_uct_ib_fabric_id, set_appends_fabric_id) {
    size_t unset_len = fabric_id_addr_len("0");
    size_t set_len   = fabric_id_addr_len("10");

    EXPECT_EQ(unset_len + sizeof(uint16_t), set_len);
}

UCS_TEST_P(test_uct_ib_fabric_id, same_id_is_reachable) {
    std::string info;

    create_entities("10", "10");

    EXPECT_TRUE(check_is_reachable(m_e1, m_e2, info)) << info;
    EXPECT_TRUE(check_is_reachable(m_e2, m_e1, info)) << info;

    m_e1->connect(0, *m_e2, 0);
    m_e2->connect(0, *m_e1, 0);
    send_recv_short();

    cleanup_entities();
}

UCS_TEST_P(test_uct_ib_fabric_id, full_id_range) {
    create_entities("65534", "65535");

    check_unreachable(m_e1, m_e2, "fabric id local 65534 remote 65535");
    check_unreachable(m_e2, m_e1, "fabric id local 65535 remote 65534");

    cleanup_entities();
}

UCS_TEST_P(test_uct_ib_fabric_id, different_id_is_unreachable) {
    create_entities("10", "11");

    check_unreachable(m_e1, m_e2, "fabric id local 10 remote 11");
    check_unreachable(m_e2, m_e1, "fabric id local 11 remote 10");

    cleanup_entities();
}

UCS_TEST_P(test_uct_ib_fabric_id, missing_remote_id_is_unreachable) {
    create_entities("10", "0");

    /* An unset identifier is the default fabric, not a wildcard, so both
     * directions are rejected */
    check_unreachable(m_e1, m_e2, "fabric id local 10 remote 0");
    check_unreachable(m_e2, m_e1, "fabric id local 0 remote 10");

    cleanup_entities();
}

UCS_TEST_P(test_uct_ib_fabric_id, out_of_range_id_is_rejected)
{
    entity *e = uct_test::create_entity(0);
    m_entities.push_back(e);

    modify_config("IB_FABRIC_ID", "65536");
    scoped_log_handler wrap_err(wrap_errors_logger);
    uct_iface_h iface;
    ucs_status_t status = uct_iface_open(e->md(), e->worker(),
                                         &e->iface_params(), m_iface_config,
                                         &iface);
    EXPECT_EQ(UCS_ERR_INVALID_PARAM, status);
}

UCT_INSTANTIATE_IB_TEST_CASE(test_uct_ib_fabric_id);


class test_uct_ib_queue_len : public test_uct_ib {
public:
    /* Every test opens the interface by itself */
    void init() {
        uct_test::init();
    }

protected:
    void test_zero_is_rejected(const std::string &name) {
        entity *e = uct_test::create_entity(0);
        uct_iface_h iface;
        ucs_status_t status;

        m_entities.push_back(e);

        modify_config(name, "0");
        scoped_log_handler wrap_err(wrap_errors_logger);
        status = uct_iface_open(e->md(), e->worker(), &e->iface_params(),
                                m_iface_config, &iface);
        EXPECT_EQ(UCS_ERR_INVALID_PARAM, status);
    }
};

UCS_TEST_P(test_uct_ib_queue_len, zero_tx_queue_len_is_rejected)
{
    test_zero_is_rejected("IB_TX_QUEUE_LEN");
}

UCS_TEST_P(test_uct_ib_queue_len, zero_rx_queue_len_is_rejected)
{
    test_zero_is_rejected("IB_RX_QUEUE_LEN");
}

UCT_INSTANTIATE_IB_TEST_CASE(test_uct_ib_queue_len);


class test_uct_ib_ah_cache : public test_uct_ib {
public:
    /* Single unconnected entity: some transports (e.g. ud_verbs, srd) keep
     * a persistent AH ref on connected peers, which would skew the refcount
     * baseline these tests rely on. */
    void create_connected_entities() override
    {
        m_e1 = uct_test::create_entity(0);
        m_entities.push_back(m_e1);
    }

    uct_ib_iface_t *ib_iface() {
        return ucs_derived_of(m_e1->iface(), uct_ib_iface_t);
    }

    uct_ib_device_t *dev() {
        return uct_ib_iface_device(ib_iface());
    }

    /* ah_attr for this iface's own device address */
    ucs_status_t get_self_ah_attr(struct ibv_ah_attr *ah_attr) {
        uct_ib_iface_t *iface = ib_iface();
        std::vector<char> buf(uct_ib_iface_address_size(iface));
        uct_ib_address_t *ib_addr = (uct_ib_address_t*)&buf[0];
        enum ibv_mtu path_mtu;
        ucs_status_t status;

        status = uct_ib_iface_get_device_address(
                &iface->super.super, (uct_device_addr_t*)ib_addr);
        if (status != UCS_OK) {
            return status;
        }

        return uct_ib_iface_fill_ah_attr_from_addr(iface, ib_addr, 0, ah_attr,
                                                    &path_mtu);
    }
};

UCS_TEST_P(test_uct_ib_ah_cache, get_shares_entry_and_refcounts,
           "IB_AH_CACHE_TTL=60m")
{
    struct ibv_ah_attr ah_attr;
    uct_ib_ah_entry_t *e1, *e2;

    ASSERT_UCS_OK(get_self_ah_attr(&ah_attr));

    /* refcount includes the cache's own reference, in addition to callers' */
    ASSERT_UCS_OK(uct_ib_iface_ah_get(ib_iface(), &ah_attr, "test", &e1));
    ASSERT_UCS_OK(uct_ib_iface_ah_get(ib_iface(), &ah_attr, "test", &e2));
    EXPECT_EQ(e1, e2);
    EXPECT_EQ(3, e1->refcount);

    uct_ib_iface_ah_put(ib_iface(), e1);
    EXPECT_EQ(2, e2->refcount);
    uct_ib_iface_ah_put(ib_iface(), e2);
    EXPECT_EQ(1, e2->refcount); /* only the cache's own hold is left */
}

UCS_TEST_P(test_uct_ib_ah_cache, within_ttl_is_reused, "IB_AH_CACHE_TTL=60m")
{
    struct ibv_ah_attr ah_attr;
    uct_ib_ah_entry_t *entry;
    struct ibv_ah *ah1, *ah2;

    ASSERT_UCS_OK(get_self_ah_attr(&ah_attr));

    ASSERT_UCS_OK(uct_ib_iface_ah_get(ib_iface(), &ah_attr, "test", &entry));
    ah1 = entry->ah;
    uct_ib_iface_ah_put(ib_iface(), entry); /* only the cache's own hold left */

    ASSERT_UCS_OK(uct_ib_iface_ah_get(ib_iface(), &ah_attr, "test", &entry));
    ah2 = entry->ah;
    EXPECT_EQ(ah1, ah2);
    uct_ib_iface_ah_put(ib_iface(), entry);
}

UCS_TEST_P(test_uct_ib_ah_cache, past_ttl_is_requeried, "IB_AH_CACHE_TTL=1ms")
{
    struct ibv_ah_attr ah_attr;
    uct_ib_ah_entry_t *entry;

    ASSERT_UCS_OK(get_self_ah_attr(&ah_attr));

    ASSERT_UCS_OK(uct_ib_iface_ah_get(ib_iface(), &ah_attr, "test", &entry));
    uct_ib_iface_ah_put(ib_iface(), entry); /* only the cache's own hold left */

    /* Force the entry's age past the TTL deterministically */
    entry->creation_time = 0;

    /* Stale + no external holder: evicted and destroyed immediately, a new
     * entry is created and cached in its place. */
    ASSERT_UCS_OK(uct_ib_iface_ah_get(ib_iface(), &ah_attr, "test", &entry));
    EXPECT_NE(0, entry->creation_time);
    uct_ib_iface_ah_put(ib_iface(), entry);
}

UCS_TEST_P(test_uct_ib_ah_cache, referenced_past_ttl_keeps_old_entry_valid,
           "IB_AH_CACHE_TTL=1ms")
{
    struct ibv_ah_attr ah_attr;
    uct_ib_ah_entry_t *held_entry, *entry;
    struct ibv_ah *ah1;

    ASSERT_UCS_OK(get_self_ah_attr(&ah_attr));

    /* Keep a reference, so the entry is still held once it goes stale */
    ASSERT_UCS_OK(uct_ib_iface_ah_get(ib_iface(), &ah_attr, "test",
                                      &held_entry));
    ah1 = held_entry->ah;

    /* Force the entry's age past the TTL deterministically */
    held_entry->creation_time = 0;

    /* Stale + still referenced: the cache drops its own hold and forgets
     * this entry (but doesn't destroy it), and hands out a fresh one. */
    ASSERT_UCS_OK(uct_ib_iface_ah_get(ib_iface(), &ah_attr, "test", &entry));
    EXPECT_NE(held_entry, entry);
    EXPECT_NE(ah1, entry->ah);
    EXPECT_EQ(1, held_entry->refcount); /* only our own hold is left */

    /* The old entry's AH is still valid for as long as we hold it */
    EXPECT_EQ(ah1, held_entry->ah);

    uct_ib_iface_ah_put(ib_iface(), entry);
    uct_ib_iface_ah_put(ib_iface(), held_entry); /* frees the orphaned entry */
}

UCS_TEST_P(test_uct_ib_ah_cache, ttl_zero_disables_cache, "IB_AH_CACHE_TTL=0")
{
    struct ibv_ah_attr ah_attr;
    uct_ib_ah_entry_t *e1, *e2;

    ASSERT_UCS_OK(get_self_ah_attr(&ah_attr));

    ASSERT_UCS_OK(uct_ib_iface_ah_get(ib_iface(), &ah_attr, "test", &e1));
    ASSERT_UCS_OK(uct_ib_iface_ah_get(ib_iface(), &ah_attr, "test", &e2));

    EXPECT_NE(e1, e2);
    EXPECT_NE(e1->ah, e2->ah);
    EXPECT_EQ(1, e1->refcount); /* private entry: no cache reference */
    EXPECT_EQ(0u, kh_size(&dev()->ah_hash));

    uct_ib_iface_ah_put(ib_iface(), e1);
    uct_ib_iface_ah_put(ib_iface(), e2);
    EXPECT_EQ(0u, kh_size(&dev()->ah_hash));
}

UCS_TEST_P(test_uct_ib_ah_cache, hold_adds_independent_reference,
           "IB_AH_CACHE_TTL=60m")
{
    struct ibv_ah_attr ah_attr;
    uct_ib_ah_entry_t *entry;

    ASSERT_UCS_OK(get_self_ah_attr(&ah_attr));

    ASSERT_UCS_OK(uct_ib_iface_ah_get(ib_iface(), &ah_attr, "test", &entry));
    uct_ib_iface_ah_hold(ib_iface(), entry);
    EXPECT_EQ(3, entry->refcount);

    uct_ib_iface_ah_put(ib_iface(), entry);
    EXPECT_EQ(2, entry->refcount);
    uct_ib_iface_ah_put(ib_iface(), entry);
    EXPECT_EQ(1, entry->refcount); /* only the cache's own hold is left */
}

UCT_INSTANTIATE_IB_TEST_CASE(test_uct_ib_ah_cache);


test_uct_ib_with_specific_port::test_uct_ib_with_specific_port() {
    m_ibctx    = NULL;
    m_port     = 0;
    m_dev_name = "";

    memset(&m_port_attr, 0, sizeof(m_port_attr));
}

void test_uct_ib_with_specific_port::init() {
    size_t colon_pos = GetParam()->dev_name.find(":");
    std::string port_num_str;

    m_dev_name   = GetParam()->dev_name.substr(0, colon_pos);
    port_num_str = GetParam()->dev_name.substr(colon_pos + 1);

    /* port number */
    if (sscanf(port_num_str.c_str(), "%d", &m_port) != 1) {
        UCS_TEST_ABORT("Failed to get the port number on device: " << m_dev_name);
    }

    std::string abort_reason =
        "The requested device " + m_dev_name +
        " wasn't found in the device list.";
    struct ibv_device **device_list;
    int i, num_devices;

    /* get device list */
    device_list = ibv_get_device_list(&num_devices);
    if (device_list == NULL) {
        abort_reason = "Failed to get the device list.";
        num_devices = 0;
    }

    /* search for the given device in the device list */
    for (i = 0; i < num_devices; ++i) {
        if (strcmp(device_list[i]->name, m_dev_name.c_str())) {
            continue;
        }

        /* found this dev_name on the host - open it */
        m_ibctx = ibv_open_device(device_list[i]);
        if (m_ibctx == NULL) {
            abort_reason = "Failed to open the device.";
        }
        break;
    }

    ibv_free_device_list(device_list);
    if (m_ibctx == NULL) {
        UCS_TEST_ABORT(abort_reason);
    }

    if (ibv_query_port(m_ibctx, m_port, &m_port_attr) != 0) {
        UCS_TEST_ABORT("Failed to query port " << m_port <<
                       "on device: " << m_dev_name);
    }

    try {
        check_port_attr();
    } catch (...) {
        test_uct_ib_with_specific_port::cleanup();
        throw;
    }
}

void test_uct_ib_with_specific_port::cleanup() {
    if (m_ibctx != NULL) {
        ibv_close_device(m_ibctx);
        m_ibctx = NULL;
    }
}

class test_uct_ib_roce : public test_uct_ib {
};

UCS_TEST_P(test_uct_ib_roce, local_subnet_only,
           "IB_ROCE_REACHABILITY_MODE=local_subnet")
{
    send_recv_short();
}

UCS_TEST_P(test_uct_ib_roce, route, "IB_ROCE_REACHABILITY_MODE=route") {
    std::string info;

    EXPECT_TRUE(check_is_reachable(m_e1, m_e2, info)) << info;
    EXPECT_TRUE(check_is_reachable(m_e2, m_e1, info)) << info;
    send_recv_short();
}

UCT_INSTANTIATE_IB_TEST_CASE(test_uct_ib_roce);

class test_uct_ib_lmc : public test_uct_ib_with_specific_port {
public:
    void init() {
        test_uct_ib_with_specific_port::init();
        test_uct_ib::init();
    }

    void cleanup() {
        test_uct_ib::cleanup();
        test_uct_ib_with_specific_port::cleanup();
    }

    void check_port_attr() {
        /* check if a non zero lmc is set on the port */
        if (!m_port_attr.lmc) {
            UCS_TEST_SKIP_R("lmc is set to zero on an IB port");
        }
    }
};

UCS_TEST_P(test_uct_ib_lmc, non_default_lmc, "IB_LID_PATH_BITS=1") {
    send_recv_short();
}

UCT_INSTANTIATE_IB_TEST_CASE(test_uct_ib_lmc);

class test_uct_ib_gid_idx : public test_uct_ib_with_specific_port {
public:
    void init() {
        test_uct_ib_with_specific_port::init();
        test_uct_ib::init();
    }

    void cleanup() {
        test_uct_ib::cleanup();
        test_uct_ib_with_specific_port::cleanup();
    }

    void check_port_attr() {
        std::stringstream device_str;
        device_str << ibv_get_device_name(m_ibctx->device) << ":" << m_port;

        if (!IBV_PORT_IS_LINK_LAYER_ETHERNET(&m_port_attr)) {
            UCS_TEST_SKIP_R(device_str.str() + " is not Ethernet");
        }

        uct_ib_md_config_t *md_config =
            ucs_derived_of(m_md_config, uct_ib_md_config_t);
        ucs_config_allow_list_t dummy_subnet_list = {};
        auto uct_md                               = open_md();
        union ibv_gid gid;
        uct_ib_iface_t dummy_ib_iface;
        uct_ib_md_t *ib_md;
        ucs_status_t status;
        uint8_t gid_index;

        ib_md = ucs_derived_of(uct_md, uct_ib_md_t);

        dummy_ib_iface.config.port_num = m_port;
        dummy_ib_iface.super.md        = &ib_md->super;

        ASSERT_EQ(&ib_md->dev, uct_ib_iface_device(&dummy_ib_iface));

        dummy_subnet_list.mode = UCS_CONFIG_ALLOW_LIST_ALLOW_ALL;

        /* uct_ib_iface_init_roce_gid_info() requires only the port from the
         * ib_iface so we can use a dummy one here.
         * this function will set the gid_index in the dummy ib_iface. */
        status = uct_ib_iface_init_roce_gid_info(&dummy_ib_iface,
                                                 md_config->ext.gid_index,
                                                 &dummy_subnet_list);
        ASSERT_UCS_OK(status);

        gid_index = dummy_ib_iface.gid_info.gid_index;
        device_str << " gid index " << static_cast<int>(gid_index);

        /* check the gid index */
        if (ibv_query_gid(m_ibctx, m_port, gid_index, &gid) != 0) {
            UCS_TEST_ABORT("failed to query " + device_str.str());
        }

        /* check if the gid is valid to use */
        if (!uct_ib_device_is_gid_valid(&gid)) {
            UCS_TEST_SKIP_R(device_str.str() + " is empty");
        }

        if (!uct_ib_device_test_roce_gid_index(&ib_md->dev, m_port, &gid,
                                               gid_index)) {
            UCS_TEST_SKIP_R("failed to create address handle on " +
                            device_str.str());
        }
    }
};

UCS_TEST_P(test_uct_ib_gid_idx, non_default_gid_idx, "IB_GID_INDEX=1") {
    send_recv_short();
}

UCT_INSTANTIATE_IB_TEST_CASE(test_uct_ib_gid_idx);


#if HAVE_DEVX
class test_uct_ib_sl : public test_uct_ib_with_specific_port {
public:
    void check_port_attr() {
        auto uct_md = open_md();
        ucs_status_t status;

        uct_ib_mlx5_md_t *ib_md = ucs_derived_of(uct_md, uct_ib_mlx5_md_t);

        /* check if OOO SL mask can be detected for the port */
        status = uct_ib_mlx5_devx_query_ooo_sl_mask(ib_md, m_port,
                                                    &m_ooo_sl_mask);
        EXPECT_TRUE((status == UCS_OK) || (status == UCS_ERR_UNSUPPORTED));
        if (status != UCS_OK) {
            UCS_TEST_SKIP_R("OOO SL mask couldn't be detected for " +
                            m_dev_name + ":" + ucs::to_string(m_port));
        }
    }

    bool transport_has_ddp() const
    {
        if (!has_transport("rc_mlx5") && !has_transport("dc_mlx5")) {
            return false;
        }

        auto uct_md             = open_md();
        uct_ib_mlx5_md_t *ib_md = ucs_derived_of(uct_md, uct_ib_mlx5_md_t);
        int rc_has_ddp          = has_transport("rc_mlx5") &&
                                  (ib_md->dp_ordering_cap_devx.rc ==
                                   UCT_IB_MLX5_DP_ORDERING_OOO_ALL);
        int dc_has_ddp          = has_transport("dc_mlx5") &&
                                  (ib_md->dp_ordering_cap_devx.dc ==
                                   UCT_IB_MLX5_DP_ORDERING_OOO_ALL);
        return rc_has_ddp || dc_has_ddp;
    }

    void test_check_ib_sl_config() {
        const char *max_avail_sl_str = getenv("GTEST_MAX_IB_SL");
        uint8_t sl, max_avail_sl;

        if (max_avail_sl_str == NULL) {
            max_avail_sl = UCT_IB_SL_NUM;
        } else {
            max_avail_sl = std::min(strtoul(max_avail_sl_str, NULL, 0),
                                    static_cast<unsigned long>(UCT_IB_SL_NUM));
        }

        // go over all SLs, check UCTs could be initialized on a specific SL
        // and able to send/recv traffic
        for (sl = 0; sl < max_avail_sl; ++sl) {
            bool sl_supports_ar = UCS_BIT_GET(m_ooo_sl_mask, sl);
            if (!has_transport("rc_verbs") && !has_transport("ud_verbs")) {
                // if AR is configured on the given SL, set AR_ENABLE to "y",
                // otherwise - to "n" in order to test that AR_ENABLE parameter
                // works as expected w/o errors and warnings
                modify_config("IB_AR_ENABLE", sl_supports_ar ? "y" : "n");
            }

            modify_config("IB_SL", ucs::to_string(static_cast<uint16_t>(sl)));

            test_uct_ib::init();
            send_recv_short();
            test_uct_ib::cleanup();
        }
    }

protected:
    uint16_t m_ooo_sl_mask;
};


UCS_TEST_P(test_uct_ib_sl, check_ib_sl_config_without_ddp,
           "RC_MLX5_DDP_ENABLE?=n", "DC_MLX5_DDP_ENABLE?=n")
{
    test_check_ib_sl_config();
}

UCS_TEST_P(test_uct_ib_sl, check_ib_sl_config_with_ddp,
           "RC_MLX5_DDP_ENABLE?=try", "DC_MLX5_DDP_ENABLE?=try")

{
    if (!transport_has_ddp()) {
        UCS_TEST_SKIP_R("DDP is not supported by the transport");
    }

    test_check_ib_sl_config();
}

UCT_INSTANTIATE_IB_TEST_CASE(test_uct_ib_sl);
#endif

class test_uct_ib_utils : public ucs::test {
};

UCS_TEST_F(test_uct_ib_utils, sec_to_qp_time) {
    double avg;
    uint8_t qp_val;

    // 0 sec
    qp_val = uct_ib_to_qp_fabric_time(0);
    EXPECT_EQ(1, qp_val);

    // the average time defined for the [0, 1st element]
    qp_val = uct_ib_to_qp_fabric_time(4.096 * pow(2, 0) / UCS_USEC_PER_SEC);
    EXPECT_EQ(1, qp_val);

    // the time defined for the 1st element
    qp_val = uct_ib_to_qp_fabric_time(4.096 * pow(2, 1) / UCS_USEC_PER_SEC);
    EXPECT_EQ(1, qp_val);

    for (uint8_t index = 2; index <= UCT_IB_FABRIC_TIME_MAX; index++) {
        uint8_t prev_index = index - 1;

        // the time defined for the (i)th element
        qp_val = uct_ib_to_qp_fabric_time(4.096 * pow(2, index) / UCS_USEC_PER_SEC);
        EXPECT_EQ(index % UCT_IB_FABRIC_TIME_MAX, qp_val);

        // avg = (the average time defined for the [(i - 1)th element, (i)th element])
        avg = (4.096 * pow(2, prev_index) + 4.096 * pow(2, index)) * 0.5;
        qp_val = uct_ib_to_qp_fabric_time(avg / UCS_USEC_PER_SEC);
        EXPECT_EQ(index % UCT_IB_FABRIC_TIME_MAX, qp_val);

        // the average time defined for the [(i - 1)th element, avg]
        qp_val = uct_ib_to_qp_fabric_time((4.096 * pow(2, prev_index) + avg) * 0.5 / UCS_USEC_PER_SEC);
        EXPECT_EQ(prev_index, qp_val);

        // the average time defined for the [avg, (i)th element]
        qp_val = uct_ib_to_qp_fabric_time((avg +  4.096 * pow(2, index)) * 0.5 / UCS_USEC_PER_SEC);
        EXPECT_EQ(index % UCT_IB_FABRIC_TIME_MAX, qp_val);
    }
}

UCS_TEST_F(test_uct_ib_utils, sec_to_rnr_time) {
    double avg;
    uint8_t rnr_val;

    // 0 sec
    rnr_val = uct_ib_to_rnr_fabric_time(0);
    EXPECT_EQ(1, rnr_val);

    // the average time defined for the [0, 1st element]
    avg = uct_ib_qp_rnr_time_ms[1] * 0.5;
    rnr_val = uct_ib_to_rnr_fabric_time(avg / UCS_MSEC_PER_SEC);
    EXPECT_EQ(1, rnr_val);

    for (uint8_t index = 1; index < UCT_IB_FABRIC_TIME_MAX; index++) {
        uint8_t next_index = (index + 1) % UCT_IB_FABRIC_TIME_MAX;

        // the time defined for the (i)th element
        rnr_val = uct_ib_to_rnr_fabric_time(uct_ib_qp_rnr_time_ms[index] / UCS_MSEC_PER_SEC);
        EXPECT_EQ(index, rnr_val);

        // avg = (the average time defined for the [(i)th element, (i + 1)th element])
        avg = (uct_ib_qp_rnr_time_ms[index] + uct_ib_qp_rnr_time_ms[next_index]) * 0.5;
        rnr_val = uct_ib_to_rnr_fabric_time(avg / UCS_MSEC_PER_SEC);
        EXPECT_EQ(next_index, rnr_val);

        // the average time defined for the [(i)th element, avg]
        rnr_val = uct_ib_to_rnr_fabric_time((uct_ib_qp_rnr_time_ms[index] + avg) * 0.5 / UCS_MSEC_PER_SEC);
        EXPECT_EQ(index, rnr_val);

        // the average time defined for the [avg, (i + 1)th element]
        rnr_val = uct_ib_to_rnr_fabric_time((avg + uct_ib_qp_rnr_time_ms[next_index]) *
                                             0.5 / UCS_MSEC_PER_SEC);
        EXPECT_EQ(next_index, rnr_val);
    }

    // the time defined for the biggest value
    rnr_val = uct_ib_to_rnr_fabric_time(uct_ib_qp_rnr_time_ms[0] / UCS_MSEC_PER_SEC);
    EXPECT_EQ(0, rnr_val);

    // 1 sec
    rnr_val = uct_ib_to_rnr_fabric_time(1.);
    EXPECT_EQ(0, rnr_val);
}


#if HAVE_DEVX
class test_uct_ib_sl_utils : public test_uct_ib_utils {
protected:
    ucs_status_t ib_select_sl(ucs_ternary_auto_value_t ar_enable,
                              uint64_t test_ooo_sl_mask,
                              const uct_ib_iface_config_t &config,
                              uint8_t &sl) const {
        uint16_t ooo_sl_mask = (test_ooo_sl_mask !=
                                m_ooo_sl_mask_not_detected) ?
                               static_cast<uint16_t>(test_ooo_sl_mask) : 0;
        return uct_ib_mlx5_select_sl(&config, ar_enable, ooo_sl_mask,
                                     (test_ooo_sl_mask !=
                                      m_ooo_sl_mask_not_detected),
                                     "mlx5_0", 1, &sl);
    }

    ucs_status_t select_sl_ok(ucs_ternary_auto_value_t ar_enable,
                              unsigned long config_sl,
                              uint64_t ooo_sl_mask,
                              const uct_ib_iface_config_t &config) const {
        uint16_t sls_with_ar, sls_without_ar;
        ucs_status_t status;
        uint8_t sl;

        if (ooo_sl_mask != m_ooo_sl_mask_not_detected) {
            sls_with_ar    = static_cast<uint16_t>(ooo_sl_mask);
            sls_without_ar = static_cast<uint16_t>(~ooo_sl_mask);
        } else {
            sls_with_ar    =
            sls_without_ar = 0;
        }

        status = ib_select_sl(ar_enable, ooo_sl_mask, config, sl);
        if ((ooo_sl_mask == 0) || (ar_enable == UCS_AUTO)) {
            if (config_sl == UCS_ULUNITS_AUTO) {
                EXPECT_EQ(m_default_sl, sl);
            } else {
                EXPECT_EQ(static_cast<uint8_t>(config_sl), sl);
            }
        } else if (config_sl == UCS_ULUNITS_AUTO) {
            if ((ar_enable == UCS_YES) ||
                ((ar_enable == UCS_TRY) && (sls_with_ar != 0))) {
                EXPECT_EQ(ucs_ffs64_safe(sls_with_ar), sl);
            } else if ((ar_enable == UCS_NO) ||
                       ((ar_enable == UCS_TRY) && (sls_without_ar != 0))) {
                EXPECT_EQ(ucs_ffs64_safe(sls_without_ar), sl);
            } else {
                EXPECT_EQ(UCS_TRY, ar_enable);
                EXPECT_EQ(m_default_sl, sl);
            }
        } else {
            EXPECT_EQ(static_cast<uint8_t>(config_sl), sl);
        }

        return status;
    }

    static ucs_log_func_rc_t
    wrap_errors_check_sl_masks_logger(const char *file, unsigned line,
                                      const char *function,
                                      ucs_log_level_t level,
                                      const ucs_log_component_config_t *
                                      comp_conf,
                                      const char *message, va_list ap)
    {
        if (level == UCS_LOG_LEVEL_ERROR) {
            std::string err_str = format_message(message, ap);

            for (uint8_t sl = 0; sl < UCT_IB_SL_NUM; ++sl) {
                std::string sl_val = ucs::to_string(static_cast<uint16_t>(sl));

                if ((err_str.find(sl_val + ", ") == std::string::npos) &&
                    (err_str.find(sl_val + " }") == std::string::npos)) {
                    return UCS_LOG_FUNC_RC_CONTINUE;
                }
            }

            return UCS_LOG_FUNC_RC_STOP;
        }

        return UCS_LOG_FUNC_RC_CONTINUE;
    }

    ucs_status_t select_sl_nok(ucs_ternary_auto_value_t ar_enable,
                               unsigned long config_sl, uint64_t ooo_sl_mask,
                               const uct_ib_iface_config_t &config) const {
        scoped_log_handler slh(((ooo_sl_mask != m_ooo_sl_mask_not_detected) &&
                                (config_sl == UCS_ULUNITS_AUTO)) ?
                               wrap_errors_check_sl_masks_logger :
                               wrap_errors_logger);
        uint8_t sl;

        EXPECT_NE(UCS_AUTO, ar_enable);

        return ib_select_sl(ar_enable, ooo_sl_mask, config, sl);
    }

    void select_sl(ucs_ternary_auto_value_t ar_enable, unsigned long config_sl,
                   uint64_t ooo_sl_mask, ucs_status_t exp_status) const {
        uct_ib_iface_config_t config = {};
        ucs_status_t status;

        config.sl = config_sl;

        if (exp_status == UCS_OK) {
            status = select_sl_ok(ar_enable, config_sl, ooo_sl_mask, config);
        } else {
            status = select_sl_nok(ar_enable, config_sl, ooo_sl_mask, config);
        }
        EXPECT_EQ(exp_status, status);
    }

protected:
    const static uint64_t m_ooo_sl_mask_not_detected;
    const static uint8_t  m_default_sl;
};

const uint64_t test_uct_ib_sl_utils::m_ooo_sl_mask_not_detected =
                                     std::numeric_limits<uint64_t>::max();
const uint8_t  test_uct_ib_sl_utils::m_default_sl               = 0;


UCS_TEST_F(test_uct_ib_sl_utils, sl_selection) {
    const ucs_status_t err_status = UCS_ERR_UNSUPPORTED;

    for (unsigned i = 0; i < static_cast<unsigned>(UCS_TERNARY_LAST); i++) {
        ucs_ternary_auto_value_t ar_enable =
            static_cast<ucs_ternary_auto_value_t>(i);

        // select the default SL, with empty OOO SL mask
        select_sl(ar_enable, UCS_ULUNITS_AUTO, 0,
                  (ar_enable == UCS_YES) ? err_status : UCS_OK);

        // select the default SL, without OOO SL mask (not detected)
        select_sl(ar_enable, UCS_ULUNITS_AUTO, m_ooo_sl_mask_not_detected,
                  ((ar_enable != UCS_TRY) && (ar_enable != UCS_AUTO)) ?
                  err_status : UCS_OK);

        for (uint8_t sl = 0; sl < UCT_IB_SL_NUM; ++sl) {
            // select the default SL, with OOO SL mask which contains only <sl>
            select_sl(ar_enable, UCS_ULUNITS_AUTO, UCS_BIT(sl), UCS_OK);

            // select SL=<sl>, with empty OOO SL mask
            select_sl(ar_enable, sl, 0,
                      (ar_enable == UCS_YES) ? err_status : UCS_OK);

            // select SL=<sl>, without OOO SL mask (not detected)
            select_sl(ar_enable, sl, m_ooo_sl_mask_not_detected,
                      ((ar_enable != UCS_TRY) && (ar_enable != UCS_AUTO)) ?
                      err_status : UCS_OK);

            /* select SL=<sl>, with OOO SL mask which contains only <sl> */
            select_sl(ar_enable, sl, UCS_BIT(sl),
                      (ar_enable == UCS_NO) ? err_status : UCS_OK);

            // select SL=<sl>, with OOO SL mask which doesn't contain <sl>, but
            // it contains one another element
            select_sl(ar_enable, sl, UCS_BIT(UCT_IB_SL_NUM - 1 - sl),
                      (ar_enable == UCS_YES) ? err_status : UCS_OK);

            // select SL=<sl>, with OOO SL mask which contains <sl> and two
            // other elements
            select_sl(ar_enable, sl,
                      UCS_BIT(sl)                       |
                      UCS_BIT((sl + 1) % UCT_IB_SL_NUM) |
                      UCS_BIT((sl + 2) % UCT_IB_SL_NUM),
                      (ar_enable == UCS_NO) ? err_status : UCS_OK);

            // select SL=<sl>, with OOO SL mask which doesn't contain <sl>
            select_sl(ar_enable, sl,
                      UCS_BIT((sl + 1) % UCT_IB_SL_NUM) |
                      UCS_BIT((sl + 2) % UCT_IB_SL_NUM) |
                      UCS_BIT((sl + 3) % UCT_IB_SL_NUM),
                      (ar_enable == UCS_YES) ? err_status : UCS_OK);

            // select SL=<sl>, with full OOO SL mask
            select_sl(ar_enable, sl, UCS_MASK(UCT_IB_SL_NUM),
                      (ar_enable == UCS_NO) ? err_status : UCS_OK);

            // select SL=<sl>, with full OOO SL mask, except <sl>
            select_sl(ar_enable, sl, UCS_MASK(UCT_IB_SL_NUM) & ~UCS_BIT(sl),
                      (ar_enable == UCS_YES) ? err_status : UCS_OK);
        }
    }
}

UCS_TEST_F(test_uct_ib_sl_utils, query_ooo_sl_mask) {
    int num_devices;
    struct ibv_device **ib_device_list;
    ucs_status_t status;

    ib_device_list = ibv_get_device_list(&num_devices);
    if (ib_device_list == NULL) {
        num_devices = 0;
    }

    for (int i = 0; i < num_devices; ++i) {
        const char *dev_name = ibv_get_device_name(ib_device_list[i]);
        uct_md_config_t *md_config;
        uct_ib_md_t *ib_md;
        uct_ib_mlx5_md_t *ib_mlx5_md;
        uct_ib_device_t *dev;
        uct_md_h md;

        if (!uct_ib_device_is_accessible(ib_device_list[i])) {
            /* Skip non-existing IB devices */
            continue;
        }

        status = uct_md_config_read(&uct_ib_component, NULL, NULL, &md_config);
        EXPECT_UCS_OK(status);
        if (status != UCS_OK) {
            continue;
        }

        status = uct_md_open(&uct_ib_component, dev_name, md_config, &md);
        EXPECT_UCS_OK(status);
        if (status != UCS_OK) {
            goto out_md_config_release;
        }

        ib_md = ucs_derived_of(md, uct_ib_md_t);
        if (strcmp(ib_md->name, UCT_IB_MD_NAME(mlx5))) {
            goto out_md_close; /* MD is not derived mlx5 md */
        }

        ib_mlx5_md = ucs_derived_of(md, uct_ib_mlx5_md_t);
        dev        = &ib_mlx5_md->super.dev;

        for (uint8_t port_num = dev->first_port;
             port_num <= dev->num_ports; ++port_num) {
            uint16_t ooo_sl_mask = 0;
            ucs_string_buffer_t strb;

            status = uct_ib_mlx5_devx_query_ooo_sl_mask(ib_mlx5_md, port_num,
                                                        &ooo_sl_mask);
            EXPECT_TRUE((status == UCS_OK) || (status == UCS_ERR_UNSUPPORTED));
            if ((status != UCS_OK) && (status != UCS_ERR_UNSUPPORTED)) {
                continue;
            }

            ucs_string_buffer_init(&strb);
            UCS_TEST_MESSAGE << "OOO SL mask for " << dev_name << " - { "
                             << ucs_mask_str(ooo_sl_mask, &strb) << " }";
            ucs_string_buffer_cleanup(&strb);
        }

out_md_close:
        uct_md_close(md);

out_md_config_release:
        uct_config_release(md_config);
    }

    if (ib_device_list != NULL) {
        ibv_free_device_list(ib_device_list);
    }
}
#endif


class test_uct_event_ib : public test_uct_ib {
public:
    test_uct_event_ib() {
        length      = 8;
        test_ib_hdr = 0xbeef;
        m_buf1      = NULL;
        m_buf2      = NULL;
    }

    void init() {
        test_uct_ib::init();

        check_skip_test();

        m_buf1 = new mapped_buffer(length, 0x1, *m_e1);
        m_buf2 = new mapped_buffer(length, 0x2, *m_e2);

        /* set a callback for the uct to invoke for receiving the data */
        uct_iface_set_am_handler(m_e1->iface(), 0, ib_am_handler, m_buf1->ptr(),
                                 0);

        test_uct_event_ib::bcopy_pack_count = 0;
    }

    /* overload `test_uct_ib` variant to pass the async event handler to
     * the receive entity */
    void create_connected_entities() {
        /* `m_e1` entity is used as a receiver in UCT IB Event tests */
        m_e1 = uct_test::create_entity(0, NULL, NULL, NULL, NULL, NULL,
                                       async_event_handler, this);
        m_e2 = uct_test::create_entity(0);

        m_entities.push_back(m_e1);
        m_entities.push_back(m_e2);

        m_e1->connect(0, *m_e2, 0);
        m_e2->connect(0, *m_e1, 0);
    }

    static void async_event_handler(void *arg, unsigned flags) {
        test_uct_event_ib *self = static_cast<test_uct_event_ib*>(arg);
        self->m_async_event_ctx.signal();
    }

    static size_t pack_cb(void *dest, void *arg) {
        const mapped_buffer *buf = (const mapped_buffer *)arg;
        memcpy(dest, buf->ptr(), buf->length());
        ++test_uct_event_ib::bcopy_pack_count;
        return buf->length();
    }

    /* Use put_bcopy here to provide send_cq entry */
    void send_msg_e1_e2(size_t count = 1) {
        for (size_t i = 0; i < count; ++i) {
            ssize_t status = uct_ep_put_bcopy(m_e1->ep(0), pack_cb, (void *)m_buf1,
                                              m_buf2->addr(), m_buf2->rkey());
            if (status < 0) {
                ASSERT_UCS_OK((ucs_status_t)status);
            }
        }
    }

    void send_msg_e2_e1(size_t count = 1) {
        for (size_t i = 0; i < count; ++i) {
            ucs_status_t status = uct_ep_am_short(m_e2->ep(0), 0, test_ib_hdr,
                                                  m_buf2->ptr(), m_buf2->length());
            ASSERT_UCS_OK(status);
        }
    }

    size_t get_comp_events(const uct_iface_t *iface, const uct_ib_dir_t dir)
    {
        uct_ib_iface_t *ib_iface;
#if HAVE_MLX5_DV
        uct_rc_mlx5_iface_common_t *rc_mlx5_iface;
        if (has_transport("dc_mlx5") || has_transport("rc_mlx5")) {
            rc_mlx5_iface = ucs_derived_of(iface, uct_rc_mlx5_iface_common_t);
            return rc_mlx5_iface->cq[dir].cq_sn;
        }
#endif
        ib_iface = ucs_derived_of(iface, uct_ib_iface_t);
        return ib_iface->cq[dir]->comp_events_completed;
    }

    void ack_cq(const uct_iface_t *iface, const uct_ib_dir_t dir)
    {
        uct_ib_iface_t *ib_iface = ucs_derived_of(iface, uct_ib_iface_t);

        ibv_ack_cq_events(ib_iface->cq[dir], 1);
    }

    void check_cq(const uct_iface_t *iface, const uct_ib_dir_t dir,
                  const size_t value)
    {
        size_t completed_events = get_comp_events(iface, dir);

        if (value != completed_events) {
            /* acknowledge the completion to prevent iface dtor hung */
            ack_cq(iface, dir);
            UCS_TEST_ABORT(
                    "completed_events have to be 1 but the value "
                    << completed_events);
        }
    }

    void cleanup() {
        delete(m_buf1);
        delete(m_buf2);
        test_uct_ib::cleanup();
    }

protected:
    static const unsigned EVENTS = UCT_EVENT_RECV | UCT_EVENT_SEND_COMP;

    size_t length;
    uint64_t test_ib_hdr;
    mapped_buffer *m_buf1, *m_buf2;
    static size_t bcopy_pack_count;
    uct_test::async_event_ctx m_async_event_ctx;
};

size_t test_uct_event_ib::bcopy_pack_count = 0;


UCS_TEST_SKIP_COND_P(test_uct_event_ib, tx_cq,
                     !check_caps(UCT_IFACE_FLAG_PUT_BCOPY |
                                 UCT_IFACE_FLAG_CB_SYNC) ||
                     !check_event_caps(UCT_IFACE_FLAG_EVENT_SEND_COMP |
                                       UCT_IFACE_FLAG_EVENT_RECV))
{
    ucs_status_t status;

    status = uct_iface_event_arm(m_e1->iface(), EVENTS);
    ASSERT_EQ(status, UCS_OK);

    /* check initial state of the fd and [send|recv]_cq */
    EXPECT_FALSE(m_async_event_ctx.wait_for_event(*m_e1, 0));
    check_cq(m_e1->iface(), UCT_IB_DIR_TX, 0);
    check_cq(m_e1->iface(), UCT_IB_DIR_RX, 0);

    /* send the data */
    send_msg_e1_e2();

    /* make sure the file descriptor is signaled once */
    EXPECT_TRUE(m_async_event_ctx.wait_for_event(*m_e1,
                                                 1000 *
                                                 ucs::test_time_multiplier()));

    status = uct_iface_event_arm(m_e1->iface(), EVENTS);
    ASSERT_EQ(status, UCS_ERR_BUSY);

    /* make sure [send|recv]_cq handled properly */
    check_cq(m_e1->iface(), UCT_IB_DIR_TX, 1);
    check_cq(m_e1->iface(), UCT_IB_DIR_RX, 0);

    m_e1->flush();
}


UCS_TEST_SKIP_COND_P(test_uct_event_ib, txrx_cq,
                     !check_caps(UCT_IFACE_FLAG_PUT_BCOPY |
                                 UCT_IFACE_FLAG_CB_SYNC   |
                                 UCT_IFACE_FLAG_AM_SHORT) ||
                     !check_event_caps(UCT_IFACE_FLAG_EVENT_SEND_COMP |
                                       UCT_IFACE_FLAG_EVENT_RECV))
{
    const size_t msg_count = 1;
    ucs_status_t status;

    status = uct_iface_event_arm(m_e1->iface(), EVENTS);
    ASSERT_EQ(UCS_OK, status);

    /* check initial state of the fd and [send|recv]_cq */
    EXPECT_FALSE(m_async_event_ctx.wait_for_event(*m_e1, 0));
    check_cq(m_e1->iface(), UCT_IB_DIR_TX, 0);
    check_cq(m_e1->iface(), UCT_IB_DIR_RX, 0);

    /* send the data */
    send_msg_e1_e2(msg_count);
    send_msg_e2_e1(msg_count);

    twait(150); /* Let completion to be generated */

    /* Make sure all messages delivered */
    while ((test_uct_ib::m_ib_am_handler_counter   < msg_count) ||
           (test_uct_event_ib::bcopy_pack_count < msg_count)) {
        progress();
    }

    /* make sure the file descriptor is signaled */
    EXPECT_TRUE(m_async_event_ctx.wait_for_event(*m_e1,
                                                 1000 *
                                                 ucs::test_time_multiplier()));

    /* Acknowledge all the requests */
    short_progress_loop();
    status = uct_iface_event_arm(m_e1->iface(), EVENTS);
    ASSERT_EQ(UCS_ERR_BUSY, status);

    /* make sure [send|recv]_cq handled properly */
    check_cq(m_e1->iface(), UCT_IB_DIR_TX, 1);
    check_cq(m_e1->iface(), UCT_IB_DIR_RX, 1);

    m_e1->flush();
    m_e2->flush();
}

UCT_INSTANTIATE_IB_TEST_CASE(test_uct_event_ib);

class test_uct_ib_mtu : public test_uct_ib {
public:
    void create_connected_entities()
    {
        modify_config("IB_PATH_MTU", "4096");
        m_e1 = uct_test::create_entity(0);
        modify_config("IB_PATH_MTU", "2048");
        m_e2 = uct_test::create_entity(0);

        m_entities.push_back(m_e1);
        m_entities.push_back(m_e2);

        m_e1->connect(0, *m_e2, 0);
        m_e2->connect(0, *m_e1, 0);
    }

    static ucs_status_t
    ib_am_bcopy_handler(void *arg, void *data, size_t length, unsigned flags)
    {
        EXPECT_EQ((size_t)arg, length);
        ++test_uct_ib::m_ib_am_handler_counter;
        return UCS_OK;
    }

    static size_t ib_am_bcopy_pack_cb(void *dest, void *arg)
    {
        size_t length = (size_t)arg;

        memset(dest, 0, length);
        return length;
    }

    void send_recv_bcopy(uct_ep_h ep, entity *ent, size_t length)
    {
        size_t start_am_counter = test_uct_ib::m_ib_am_handler_counter;
        uct_ib_iface_t *iface   = ucs_derived_of(ep->iface, uct_ib_iface_t);
        uct_iface_attr_t attr;
        ucs_status_t status;
        size_t len;

        status = uct_iface_query(&iface->super.super, &attr);
        ASSERT_UCS_OK(status);
        ASSERT_TRUE(attr.cap.flags & UCT_IFACE_FLAG_AM_BCOPY);
        ASSERT_LE(length, attr.cap.am.max_bcopy);

        /* set a callback for the uct to invoke for receiving the data */
        uct_iface_set_am_handler(ent->iface(), 0, ib_am_bcopy_handler,
                                 (void*)length, 0);

        /* send the data */
        len = uct_ep_am_bcopy(ep, 0, ib_am_bcopy_pack_cb, (void*)length, 0);
        ASSERT_EQ(length, len);

        flush();
        wait_for_value(&test_uct_ib::m_ib_am_handler_counter,
                       start_am_counter + 1, true);
    }
};

UCS_TEST_SKIP_COND_P(test_uct_ib_mtu, non_equal_mtu,
                     !check_caps(UCT_IFACE_FLAG_AM_BCOPY))
{
    send_recv_bcopy(m_e1->ep(0), m_e2, m_e1->iface_attr().cap.am.max_bcopy);
    send_recv_bcopy(m_e2->ep(0), m_e1, m_e2->iface_attr().cap.am.max_bcopy);
}

UCT_INSTANTIATE_RC_TEST_CASE(test_uct_ib_mtu);


/* Exercise the packet dump path, which is normally only reachable with
 * trace-data logging enabled */
class test_uct_ib_log_data : public test_uct_ib {
public:
    /* Print the whole payload, like the UCP tracer does, so that a gather
     * buffer shorter than the reported length is caught */
    static void am_tracer(void *arg, uct_am_trace_type_t type, uint8_t id,
                          const void *data, size_t length, char *buffer,
                          size_t max)
    {
        const uint8_t *payload = (const uint8_t*)data;
        char *p                = buffer;
        char *endp             = buffer + max;
        size_t i;

        for (i = 0; i < length; ++i) {
            snprintf(p, endp - p, "%02x", payload[i]);
            p += strlen(p);
        }
    }

    static ucs_log_func_rc_t
    log_handler(const char *file, unsigned line, const char *function,
                ucs_log_level_t level,
                const ucs_log_component_config_t *comp_conf,
                const char *message, va_list ap)
    {
        char buf[UCT_IB_LOG_LINE_LEN * 2];
        va_list ap2;

        if (level != UCS_LOG_LEVEL_TRACE_DATA) {
            /* Hide the verbose messages the raised log level lets through */
            return (level >= UCS_LOG_LEVEL_DEBUG) ? UCS_LOG_FUNC_RC_STOP :
                                                    UCS_LOG_FUNC_RC_CONTINUE;
        }

        va_copy(ap2, ap);
        vsnprintf(buf, sizeof(buf), message, ap2);
        va_end(ap2);

        /* Trace-data is also emitted from the async progress thread */
        pthread_mutex_lock(&m_logger_mutex);
        m_lines.push_back(buf);
        pthread_mutex_unlock(&m_logger_mutex);
        return UCS_LOG_FUNC_RC_STOP;
    }

    static ucs_status_t am_handler(void *arg, void *data, size_t length,
                                   unsigned flags)
    {
        ++test_uct_ib::m_ib_am_handler_counter;
        return UCS_OK;
    }

    static std::vector<std::string> m_lines;
};

std::vector<std::string> test_uct_ib_log_data::m_lines;

UCS_TEST_SKIP_COND_P(test_uct_ib_log_data, dump_am_zcopy,
                     !check_caps(UCT_IFACE_FLAG_AM_ZCOPY))
{
    /* Two hex digits per byte, so this fills the log line and forces it to be
     * cut */
    static const size_t min_length = UCT_IB_LOG_LINE_LEN / 2;
    uint64_t hdr         = 0xfeedbeef;
    size_t start_counter = test_uct_ib::m_ib_am_handler_counter;
    size_t max_length    = m_e1->iface_attr().cap.am.max_zcopy - sizeof(hdr);
    size_t length        = ucs_min(max_length, 1024ul);
    bool truncated       = false;
    bool dumped          = false;

    if (UCS_MAX_LOG_LEVEL < UCS_LOG_LEVEL_TRACE_DATA) {
        UCS_TEST_SKIP_R("trace-data logging is not compiled in");
    } else if (length < min_length) {
        UCS_TEST_SKIP_R("am_zcopy is too small to fill a log line");
    }

    mapped_buffer sendbuf(length, 0ul, *m_e1);
    uct_iov_t iov{sendbuf.ptr(), sendbuf.length(), sendbuf.memh(), 0, 1};

    uct_iface_set_am_handler(m_e2->iface(), 0, am_handler, NULL, 0);
    ASSERT_UCS_OK(uct_iface_set_am_tracer(m_e1->iface(), am_tracer, NULL));
    ASSERT_UCS_OK(uct_iface_set_am_tracer(m_e2->iface(), am_tracer, NULL));

    m_lines.clear();
    {
        scoped_log_handler capture(log_handler);
        ucs::scoped_log_level trace_data(UCS_LOG_LEVEL_TRACE_DATA);

        ASSERT_UCS_OK_OR_INPROGRESS(uct_ep_am_zcopy(m_e1->ep(0), 0, &hdr,
                                                    sizeof(hdr), &iov, 1, 0,
                                                    NULL));
        flush();
        wait_for_value(&test_uct_ib::m_ib_am_handler_counter,
                       start_counter + 1, true);
    }

    ASSERT_FALSE(m_lines.empty());
    for (const std::string &line : m_lines) {
        ASSERT_LT(line.size(), (size_t)UCT_IB_LOG_LINE_LEN);
        if (line.size() == (UCT_IB_LOG_LINE_LEN - 1)) {
            EXPECT_EQ("...", line.substr(line.size() - 3));
            truncated = true;
        }

        dumped = dumped || (line.find(" am 0 ") != std::string::npos);
    }

    EXPECT_TRUE(dumped);
    EXPECT_TRUE(truncated);
}

UCT_INSTANTIATE_IB_TEST_CASE(test_uct_ib_log_data);
