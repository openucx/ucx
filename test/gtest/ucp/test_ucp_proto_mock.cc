/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2024-2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#include "ucp_test.h"
#include "test_ucp_wireup.h"

extern "C" {
#include <ucp/core/ucp_ep.inl>
#include <ucp/core/ucp_gpu_nic_assignment.h>
#include <ucp/core/ucp_mm.h>
#include <ucp/core/ucp_types.h>
#include <ucp/core/ucp_worker.inl>
#include <ucp/proto/proto.h>
#include <ucp/proto/proto_debug.h>
#include <ucp/proto/proto_multi.h>
#include <ucp/proto/proto_select.inl>
#include <ucp/rndv/proto_rndv.h>
#include <uct/base/uct_iface.h>
#include <ucs/memory/numa.h>
#include <ucs/sys/sys.h>
#include <ucs/sys/topo/base/topo.h>
#include <ucs/type/cpu_set.h>

#if HAVE_IB
#include <uct/ib/base/ib_md.h>
#endif
}

#include <cmath>
#include <initializer_list>
#include <limits>
#include <memory>
#include <set>

class mock_iface {
public:
    using iface_attr_func_t = std::function<void(uct_iface_attr&)>;
    using perf_attr_func_t  = std::function<void(uct_perf_attr_t&)>;

    mock_iface() : m_tl(nullptr), m_real_md(nullptr), m_mock_ep_events(false)
    {
        ucs_assert(m_self == nullptr);
        m_self = this;
    }

    ~mock_iface()
    {
        cleanup();
        m_self = nullptr;
    }

    void cleanup()
    {
        m_mock.cleanup();
    }

    void add_mock_iface(
            const std::string &dev_name = "mock",
            iface_attr_func_t cb = [](uct_iface_attr_t &iface_attr) {},
            perf_attr_func_t perf_cb = default_perf_mock,
            ucs_sys_device_t sys_device = UCS_SYS_DEVICE_ID_UNKNOWN,
            bool use_real_sys_device = false)
    {
        m_iface_attrs_funcs[dev_name]   = std::move(cb);
        m_perf_attrs_funcs[dev_name]    = std::move(perf_cb);
        m_sys_devices[dev_name]         = sys_device;
        m_use_real_sys_device[dev_name] = use_real_sys_device;
    }

    void add_mock_iface_on_sys_device(
            const std::string &dev_name, ucs_sys_device_t sys_device,
            iface_attr_func_t cb = [](uct_iface_attr_t &iface_attr) {},
            perf_attr_func_t perf_cb = default_perf_mock)
    {
        add_mock_iface(dev_name, std::move(cb), std::move(perf_cb),
                       sys_device);
    }

    void set_perf_mock(const std::string &dev_name, perf_attr_func_t perf_cb)
    {
        m_perf_attrs_funcs.at(dev_name) = std::move(perf_cb);
    }

    void add_mock_iface_on_real_device(
            const std::string &dev_name,
            iface_attr_func_t cb = [](uct_iface_attr_t &iface_attr) {},
            perf_attr_func_t perf_cb = default_perf_mock)
    {
        add_mock_iface(dev_name, std::move(cb), std::move(perf_cb),
                       UCS_SYS_DEVICE_ID_UNKNOWN, true);
    }

    /* Return the sys_dev assigned to a mock device during topology
     * registration in query_devices_mock(). */
    ucs_sys_device_t get_mock_sys_dev_by_name(const std::string &dev_name) const
    {
        return m_sys_devs_by_name.at(dev_name);
    }

    const std::vector<ucs_sys_device_t> &real_sys_devices() const
    {
        return m_real_sys_devices;
    }

    /* Retarget a mock resource after context creation and before connect(). */
    void set_mock_sys_dev(ucp_context_h context, const std::string &dev_name,
                          ucs_sys_device_t sys_dev)
    {
        update_mock_resources(context, dev_name,
                              [sys_dev](uct_tl_resource_desc_t &tl_rsc) {
                                  tl_rsc.sys_device = sys_dev;
                              });
        m_sys_devs_by_name.at(dev_name) = sys_dev;
    }

    /* Retarget a mock resource before the protocols using it are initialized */
    void set_mock_dev_type(ucp_context_h context, const std::string &dev_name,
                           uct_device_type_t dev_type)
    {
        update_mock_resources(context, dev_name,
                              [dev_type](uct_tl_resource_desc_t &tl_rsc) {
                                  tl_rsc.dev_type = dev_type;
                              });
    }

    void mock_transport(const std::string &tl_name)
    {
        /* Currently only one TL can be mocked */
        ucs_assert(nullptr == m_tl);

        m_tl = find_transport(tl_name);
        if (m_tl != nullptr) {
            m_mock.setup(&m_tl->query_devices, query_devices_mock);
            m_mock.setup(&m_tl->iface_open, iface_open_mock);
            return;
        }

        FAIL() << "Transport " << tl_name << " not found";
    }

    void mock_ep_events()
    {
        m_mock_ep_events = true;
    }

    static bool is_transport_registered(const std::string &tl_name)
    {
        uct_component_h *components;
        unsigned UCS_V_UNUSED num_components;
        ucs_status_t status;

        /*
         * Load/register UCT components and modules, but do not query their
         * resources. Querying resources would call TL query_devices callbacks.
         */
        status = uct_query_components(&components, &num_components);
        if (status != UCS_OK) {
            UCS_TEST_ABORT("Failed to query UCT components: "
                           << ucs_status_string(status));
        }

        uct_release_component_list(components);
        return find_transport(tl_name) != nullptr;
    }

    static uct_tl_t *find_transport(const std::string &tl_name)
    {
        uct_component_h component;

        ucs_list_for_each(component, &uct_components_list, list) {
            uct_tl_t *tl;
            ucs_list_for_each(tl, &component->tl_list, list) {
                if (tl_name == tl->name) {
                    return tl;
                }
            }
        }

        return nullptr;
    }

    void mock_cuda_ipc_remote_pid(ucp_worker_h worker)
    {
        ucp_context_h context = worker->context;

        for (ucp_rsc_index_t rsc_index = 0; rsc_index < context->num_tls;
             ++rsc_index) {
            const uct_tl_resource_desc_t *tl_rsc =
                    &context->tl_rscs[rsc_index].tl_rsc;

            if (std::string(tl_rsc->tl_name) != "cuda_ipc") {
                continue;
            }

            if (!UCS_STATIC_BITMAP_GET(context->tl_bitmap, rsc_index)) {
                continue;
            }

            ucp_worker_iface_t *wiface = ucp_worker_iface(worker, rsc_index);
            m_mock.setup(&wiface->iface->ops.iface_get_address,
                         cuda_ipc_get_address_mock);
        }
    }

#if HAVE_IB
    void ib_event(enum ibv_event_type event_type, uint8_t port_num)
    {
        uct_ib_async_event_t event = {};
        event.event_type = event_type;
        event.port_num   = port_num;
        uct_ib_md_t *md  = reinterpret_cast<uct_ib_md_t *>(m_self->m_real_md);
        uct_ib_handle_async_event(&md->dev, &event);
    }
#endif

private:
    void update_mock_resources(
            ucp_context_h context, const std::string &dev_name,
            const std::function<void(uct_tl_resource_desc_t&)> &update)
    {
        unsigned count = 0;

        for (ucp_rsc_index_t rsc_index = 0; rsc_index < context->num_tls;
             ++rsc_index) {
            uct_tl_resource_desc_t *tl_rsc = &context->tl_rscs[rsc_index].tl_rsc;

            if ((dev_name == tl_rsc->dev_name) &&
                (m_tl->name == std::string(tl_rsc->tl_name))) {
                update(*tl_rsc);
                ++count;
            }
        }

        ASSERT_GT(count, 0);
    }

    static ucs_status_t
    query_devices_mock(uct_md_h md, uct_tl_device_resource_t **tl_devices_p,
                       unsigned *num_tl_devices_p)
    {
        UCS_MOCK_ORIG_FUNC(m_self->m_mock, &m_self->m_tl->query_devices, md,
                           tl_devices_p, num_tl_devices_p);
        if (*num_tl_devices_p == 0) {
            return UCS_OK;
        }

        for (unsigned i = 0; i < *num_tl_devices_p; ++i) {
            ucs_sys_device_t sys_dev = (*tl_devices_p)[i].sys_device;

            if ((sys_dev != UCS_SYS_DEVICE_ID_UNKNOWN) &&
                (std::find(m_self->m_real_sys_devices.begin(),
                           m_self->m_real_sys_devices.end(),
                           sys_dev) == m_self->m_real_sys_devices.end())) {
                m_self->m_real_sys_devices.push_back(sys_dev);
            }
        }

        /* Instantiate mock devices only for the first available device */
        const char *first_dev_name = (*tl_devices_p)[0].name;
        if (m_self->m_real_dev_name.empty()) {
            m_self->m_real_dev_name = first_dev_name;
            m_self->m_real_md       = md;
        } else if (m_self->m_real_dev_name != first_dev_name) {
            *num_tl_devices_p = 0;
            return UCS_OK;
        }

        /*
         * The number of real devices (and their names) do not match the mocked
         * ones. In order to pretend that all the mocked devices are supported,
         * we remember the first real device name, and then substitute the
         * response with the mocked devices names. Each mock is assigned either
         * the first real device's sys_device, one explicitly requested via
         * add_mock_iface(), or a freshly registered synthetic topology
         * device (so that mocked distances can be set) when none was requested.
         * The resulting sys_device is recorded per name for later lookup. Later
         * on the iface_open_mock will use the real device name (same for all
         * mocks) to create the mocked iface.
         */
        auto mock_devices  = (uct_tl_device_resource_t*)ucs_calloc(
                                    m_self->m_iface_attrs_funcs.size(),
                                    sizeof(uct_tl_device_resource_t),
                                    "mock_tl_devices");
        unsigned dev_count = 0;
        for (const auto &it : m_self->m_iface_attrs_funcs) {
            ucs_strncpy_safe(mock_devices[dev_count].name, it.first.c_str(),
                             UCT_DEVICE_NAME_MAX);
            mock_devices[dev_count].type = (*tl_devices_p)[0].type;

            ucs_sys_device_t sys_dev = m_self->m_sys_devices[it.first];
            if (m_self->m_use_real_sys_device[it.first]) {
                sys_dev = (*tl_devices_p)[0].sys_device;
            } else if (sys_dev == UCS_SYS_DEVICE_ID_UNKNOWN) {
                ucs_sys_bus_id_t bus_id = {
                    .domain   = 0xffff,
                    .bus      = 0xff,
                    .slot     = 0xff,
                    .function = static_cast<uint8_t>(dev_count),
                };

                auto status = ucs_topo_find_device_by_bus_id(&bus_id, &sys_dev);
                ucs_assert_always(status == UCS_OK);
                ucs_assert_always(sys_dev != UCS_SYS_DEVICE_ID_UNKNOWN);
            }

            mock_devices[dev_count].sys_device   = sys_dev;
            m_self->m_sys_devs_by_name[it.first] = sys_dev;
            ++dev_count;
        }

        ucs_free(*tl_devices_p);
        *tl_devices_p     = mock_devices;
        *num_tl_devices_p = dev_count;
        return UCS_OK;
    }

    static ucs_status_t
    iface_open_mock(uct_md_h md, uct_worker_h worker,
                    const uct_iface_params_t *params,
                    const uct_iface_config_t *config, uct_iface_h *iface_p)
    {
        ucs_assert(params->field_mask & UCT_IFACE_PARAM_FIELD_DEVICE);
        uct_iface_params_t iface_open_params   = *params;
        iface_open_params.mode.device.dev_name = m_self->m_real_dev_name.c_str();

        UCS_MOCK_ORIG_FUNC(m_self->m_mock, &m_self->m_tl->iface_open, md,
                           worker, &iface_open_params, config, iface_p);

        uct_base_iface_t *base      = ucs_derived_of(*iface_p, uct_base_iface_t);
        m_self->m_iface_names[base] = params->mode.device.dev_name;
        m_self->m_mock.setup(&(*iface_p)->ops.iface_query, iface_query_mock);
        m_self->m_mock.setup(&base->internal_ops->iface_estimate_perf, perf_mock);
        if (m_self->m_mock_ep_events) {
            m_self->m_mock.setup(
                    &base->internal_ops->iface_set_ep_event_handler,
                    uct_base_iface_set_ep_event_handler);
        }
        return UCS_OK;
    }

    static ucs_status_t
    iface_query_mock(uct_iface_h iface, uct_iface_attr_t *iface_attr)
    {
        UCS_MOCK_ORIG_FUNC(m_self->m_mock, &iface->ops.iface_query, iface,
                           iface_attr);

        uct_base_iface_t *base  = ucs_derived_of(iface, uct_base_iface_t);
        std::string &iface_name = m_self->m_iface_names[base];
        auto it                 = m_self->m_iface_attrs_funcs.find(iface_name);
        (it->second)(*iface_attr);
        return UCS_OK;
    }

    static ucs_status_t perf_mock(uct_iface_h iface, uct_perf_attr_t *perf_attr)
    {
        uct_base_iface_t *base = ucs_derived_of(iface, uct_base_iface_t);
        uct_iface_attr_t iface_attr;
        ucs_status_t status;

        UCS_MOCK_ORIG_FUNC(m_self->m_mock,
                           &base->internal_ops->iface_estimate_perf, iface,
                           perf_attr);

        if (perf_attr->field_mask & (UCT_PERF_ATTR_FIELD_BANDWIDTH |
                                     UCT_PERF_ATTR_FIELD_PATH_BANDWIDTH)) {
            status = iface_query_mock(iface, &iface_attr);
            if (status != UCS_OK) {
                return status;
            }

            if (perf_attr->field_mask & UCT_PERF_ATTR_FIELD_BANDWIDTH) {
                perf_attr->bandwidth = iface_attr.bandwidth;
            }

            if (perf_attr->field_mask & UCT_PERF_ATTR_FIELD_PATH_BANDWIDTH) {
                perf_attr->path_bandwidth = iface_attr.bandwidth;
            }
        }

        std::string &iface_name = m_self->m_iface_names[base];
        auto it                 = m_self->m_perf_attrs_funcs.find(iface_name);
        (it->second)(*perf_attr);
        return UCS_OK;
    }

    static ucs_status_t
    cuda_ipc_get_address_mock(uct_iface_h iface, uct_iface_addr_t *iface_addr)
    {
        UCS_MOCK_ORIG_FUNC(m_self->m_mock, &iface->ops.iface_get_address, iface,
                           iface_addr);

        *(pid_t*)iface_addr = getpid() + 1;
        return UCS_OK;
    }

    static void default_perf_mock(uct_perf_attr_t& perf_attr)
    {
        if (ucs_test_all_flags(perf_attr.field_mask,
                               UCT_PERF_ATTR_FIELD_BANDWIDTH |
                               UCT_PERF_ATTR_FIELD_PATH_BANDWIDTH)) {
            perf_attr.path_bandwidth = perf_attr.bandwidth;
        }
    }

    /* We have to use singleton to mock C functions */
    static mock_iface *m_self;

    ucs::mock                                           m_mock;
    uct_tl_t                                           *m_tl;
    std::unordered_map<uct_base_iface_t *, std::string> m_iface_names;
    std::map<std::string, iface_attr_func_t>            m_iface_attrs_funcs;
    std::map<std::string, perf_attr_func_t>             m_perf_attrs_funcs;
    std::map<std::string, ucs_sys_device_t>             m_sys_devices;
    std::map<std::string, bool>                         m_use_real_sys_device;
    std::map<std::string, ucs_sys_device_t>             m_sys_devs_by_name;
    std::vector<ucs_sys_device_t>                       m_real_sys_devices;
    std::string                                         m_real_dev_name;
    uct_md_h                                            m_real_md;
    bool                                                m_mock_ep_events;
};

mock_iface *mock_iface::m_self = nullptr;

class test_ucp_proto_mock : public ucp_test, public mock_iface {
public:
    const static size_t INF                               = UCS_MEMUNITS_INF;
    const static uint16_t AM_ID                           = 123;

    struct proto_select_data {
        size_t      range_start{0};
        size_t      range_end{0};
        std::string desc{"unknown"};
        std::string config;

        proto_select_data() = default;

        proto_select_data(size_t range_start,
                          const ucp_proto_query_attr_t &attr) :
            proto_select_data(range_start, attr.max_msg_length, attr.desc,
                              attr.config)
        {
        }

        proto_select_data(size_t range_start, size_t range_end,
                          std::string desc, std::string config) :
            range_start(range_start),
            range_end(range_end),
            desc(std::move(desc)),
            config(std::move(config)){};

        bool operator==(const proto_select_data &other) const
        {
            return (range_start == other.range_start) &&
                   (range_end == other.range_end) && (desc == other.desc) &&
                   (config == other.config);
        }

        bool operator!=(const proto_select_data &other) const
        {
            return !(*this == other);
        }

        friend std::ostream &
        operator<<(std::ostream &os, const proto_select_data &data)
        {
            os << data.range_start << "..";
            if (data.range_end == SIZE_MAX) {
                os << "inf";
            } else {
                os << data.range_end;
            }
            return os << " desc: " << data.desc << ", config: " << data.config;
        }
    };

    using proto_select_data_vec_t = std::vector<proto_select_data>;
    using sys_dev_set_t           = std::set<ucs_sys_device_t>;

    static void get_test_variants(std::vector<ucp_test_variant> &variants)
    {
        add_variant(variants,
                    UCP_FEATURE_TAG | UCP_FEATURE_AM | UCP_FEATURE_RMA);
    }

    virtual void init() override
    {
        /* This test is for dynamic protocol selection available only in v2 */
        if (!is_proto_enabled()) {
            UCS_TEST_SKIP_R("Proto v2 is disabled");
        }

        /* Reset topo provider to force reload from config */
        ucs_sys_topo_reset_provider();

        /*
         * By default TOPO_PRIO="sysfs,default"
         * We keep only default config to always have the same topo distances
         * when test is being executed on different machines.
         */
        modify_config("TOPO_PRIO", topo_prio());

        /* Avoid a host-dependent assignment (the default is 'auto') */
        modify_config("GPU_NIC_ASSIGNMENT_MODE", "off");

        ucp_test::init();
        post_ucp_init();
        connect();
    }

    virtual void cleanup() override
    {
        mock_iface::cleanup();
        ucp_test::cleanup();
        /* Reset topo provider to not affect subsequent tests */
        ucs_sys_topo_reset_provider();
    }

    static void check_ep_config(const entity &e,
                                const proto_select_data_vec_t &data_vec,
                                ucp_proto_select_key_t key)
    {
        ucp_ep_config_t *config = ucp_worker_ep_config(e.worker(),
                                                       ep_config_index(e));
        check_proto_select(e, config->proto_select, data_vec, key);
    }

    static void check_rkey_config(const entity &e,
                                  const proto_select_data_vec_t &data_vec,
                                  ucp_proto_select_key_t key,
                                  ucp_worker_cfg_index_t rkey_cfg_index)
    {
        ucp_rkey_config_t *config = ucp_worker_rkey_config(e.worker(),
                                                           rkey_cfg_index);
        check_proto_select(e, config->proto_select, data_vec, key,
                           rkey_cfg_index);
    }

    /*
     * Helper function that returns a key that matches any protocol selection.
     * It is used to first create the default key matching any protocol, and
     * then the fine-grained setting can be applied to match specific use case.
     */
    static ucp_proto_select_key_t any_key()
    {
        ucp_proto_select_key_t key;
        /* We set all key params to UINT8_MAX, meaning default value, was not
         * explicitly configured with a fine-grained setting */
        key.u64 = UINT64_MAX;
        return key;
    }

    void connect()
    {
        sender().connect(&receiver(), get_ep_params());
        send_recv_am(1); /* Wait for connection establishment */
    }

protected:
    virtual const char *topo_prio() const
    {
        return "default";
    }

    virtual void post_ucp_init()
    {
    }

    static bool
    select_elem_match(ucp_worker_h worker, const ucp_proto_select_elem_t &elem,
                      const proto_select_data &data, size_t range_start)
    {
        ucp_proto_query_attr_t attr;
        if (!ucp_proto_select_elem_query(worker, &elem, range_start, &attr)) {
            return false;
        }

        return (data.range_end == attr.max_msg_length) &&
               (data.desc == attr.desc) && (data.config == attr.config);
    }

    static proto_select_data
    select_data_for_range(ucp_worker_h worker,
                          const ucp_proto_select_elem_t &elem,
                          size_t range_start)
    {
        ucp_proto_query_attr_t attr;

        if (ucp_proto_select_elem_query(worker, &elem, range_start, &attr)) {
            return proto_select_data(range_start, attr);
        }

        return proto_select_data();
    }

    static void dump_select_info(const entity &e,
                                 const ucp_proto_select_param_t &select_param,
                                 const ucp_proto_select_elem_t &select_elem,
                                 ucp_worker_cfg_index_t rkey_cfg_index)
    {
        ucs_string_buffer_t strb = UCS_STRING_BUFFER_INITIALIZER;
        ucp_proto_select_elem_info(e.worker(), ep_config_index(e),
                                   rkey_cfg_index, &select_param,
                                   &select_elem, 1, 0, &strb);

        char *line;
        ucs_string_buffer_for_each_token(line, &strb, "\n") {
            UCS_TEST_MESSAGE << line;
        }
        ucs_string_buffer_cleanup(&strb);
    }

    static void
    check_proto_select_elem(const entity &e,
                            const ucp_proto_select_param_t &select_param,
                            const ucp_proto_select_elem_t &select_elem,
                            const proto_select_data_vec_t &data_vec,
                            ucp_worker_cfg_index_t rkey_cfg_index)
    {
        bool failed        = false;
        unsigned range_idx = 0;
        for (auto &expected_data : data_vec) {
            size_t range_start = expected_data.range_start;
            auto actual_data   = select_data_for_range(e.worker(), select_elem,
                                                       range_start);
            EXPECT_EQ(expected_data, actual_data)
                    << "unexpected difference at range["
                    << (failed = true, range_idx) << "]";

            /* As we cannot get range_start directly, we assert that protocol
             * is different at that range */
            if (range_start > 0) {
                auto prev_actual_data = select_data_for_range(e.worker(),
                                                              select_elem,
                                                              range_start - 1);
                EXPECT_NE(expected_data, prev_actual_data)
                        << "unexpected equality at range["
                        << (failed = true, range_idx) << "]";
            }
            ++range_idx;
        }
        if (failed) {
            dump_select_info(e, select_param, select_elem, rkey_cfg_index);
        }
    }

    static void check_proto_select(
            const entity &e, const ucp_proto_select_t &proto_select,
            const proto_select_data_vec_t &data_vec,
            const ucp_proto_select_key_t &key,
            ucp_worker_cfg_index_t rkey_cfg_index = UCP_WORKER_CFG_INDEX_NULL)
    {
        ucp_proto_select_elem_t select_elem;
        ucp_proto_select_key_t select_key;

        bool found = false;
        kh_foreach(proto_select.hash, select_key.u64, select_elem, {
            if (key_match(key, select_key)) {
                check_proto_select_elem(e, select_key.param, select_elem,
                                        data_vec, rkey_cfg_index);
                found = true;
            }
        })
        if (!found) {
            FAIL() << "Did not find matching protocol selection keys";
        }
    }

    static bool
    key_match(ucp_proto_select_key_t req, ucp_proto_select_key_t actual)
    {
        /*
         * For each field of the protocol selection key check whether it has a
         * default value (UINT8_MAX - meaning a wildcard), or the fine-grained
         * setting matches was provided and matches the actual value.
         */
#define CMP_FIELD(FIELD) \
        if ((UINT8_MAX != req.param.FIELD) && \
            (req.param.FIELD != actual.param.FIELD)) { \
            return false; \
        }

        CMP_FIELD(op_id_flags);
        CMP_FIELD(op_attr);
        CMP_FIELD(dt_class);
        CMP_FIELD(mem_type);
        return true;
    }

    void
    send_recv_am(size_t size, ucs_memory_type_t mem_type = UCS_MEMORY_TYPE_HOST)
    {
        /* Prepare receiver data handler */
        mem_buffer recv_buf(size, mem_type);
        struct ctx_t {
            mem_buffer                     *buf;
            bool                            received;
            ucp_worker_h                    worker;
            ucp_am_recv_data_nbx_callback_t cmpl;
        } ctx = {&recv_buf, false, receiver().worker()};

        ctx.cmpl = [](void *req, ucs_status_t status, size_t len, void *arg) {
            ((ctx_t *)arg)->received = true;
            ucp_request_free(req);
        };

        auto cb = [](void *arg, const void *header, size_t header_length,
                     void *data, size_t len, const ucp_am_recv_param_t *param) {
            ctx_t *ctx = (ctx_t *)arg;

            if (param->recv_attr & UCP_AM_RECV_ATTR_FLAG_DATA) {
                memcpy(ctx->buf->ptr(), data, len);
                ctx->received = true;
                return UCS_OK;
            }

            ucs_assert(param->recv_attr & UCP_AM_RECV_ATTR_FLAG_RNDV);
            ucp_request_param_t params;
            params.op_attr_mask = UCP_OP_ATTR_FIELD_CALLBACK |
                                  UCP_OP_ATTR_FIELD_USER_DATA;
            params.user_data    = arg;
            params.cb.recv_am   = ctx->cmpl;

            auto sptr = ucp_am_recv_data_nbx(ctx->worker, data, ctx->buf->ptr(),
                                             len, &params);
            EXPECT_FALSE(UCS_PTR_IS_ERR(sptr));
            return UCS_INPROGRESS;
        };

        /* Set receiver callback */
        ucp_am_handler_param_t am_param;
        am_param.field_mask = UCP_AM_HANDLER_PARAM_FIELD_ID |
                              UCP_AM_HANDLER_PARAM_FIELD_CB |
                              UCP_AM_HANDLER_PARAM_FIELD_ARG |
                              UCP_AM_HANDLER_PARAM_FIELD_FLAGS;
        am_param.id         = AM_ID;
        am_param.cb         = cb;
        am_param.arg        = &ctx;
        am_param.flags      = UCP_AM_FLAG_PERSISTENT_DATA;
        ASSERT_UCS_OK(ucp_worker_set_am_recv_handler(ctx.worker, &am_param));

        /* Send data */
        mem_buffer buf(size, mem_type);
        ucp_request_param_t param = {};
        auto sptr = ucp_am_send_nbx(sender().ep(), AM_ID, NULL, 0ul, buf.ptr(),
                                    buf.size(), &param);
        EXPECT_FALSE(UCS_PTR_IS_ERR(sptr));

        /* Wait for completion */
        EXPECT_EQ(UCS_OK, request_wait(sptr));
        wait_for_flag(&ctx.received);
        EXPECT_TRUE(ctx.received);
    }

    void send_recv_am_range(size_t msg_start, size_t msg_end, size_t msg_step,
                            ucs_memory_type_t mem_type = UCS_MEMORY_TYPE_HOST)
    {
        for (size_t msg_size = msg_start; msg_size <= msg_end;
             msg_size += msg_step) {
            send_recv_am(msg_size, mem_type);
        }
    }

    static ucp_worker_cfg_index_t ep_config_index(const entity &e)
    {
        return e.ep()->cfg_index;
    }

    static ucs::handle<ucp_mem_h, ucp_context_h>
    mem_map(entity &e, void *address, size_t length,
            ucs_memory_type_t mem_type = UCS_MEMORY_TYPE_HOST)
    {
        ucp_mem_map_params_t mem_map_params;
        mem_map_params.field_mask  = UCP_MEM_MAP_PARAM_FIELD_ADDRESS |
                                     UCP_MEM_MAP_PARAM_FIELD_LENGTH  |
                                     UCP_MEM_MAP_PARAM_FIELD_MEMORY_TYPE;
        mem_map_params.address     = address;
        mem_map_params.length      = length;
        mem_map_params.memory_type = mem_type;
        ucp_mem_h mem;
        ASSERT_UCS_OK(ucp_mem_map(e.ucph(), &mem_map_params, &mem));
        return {
            mem,
            [](ucp_mem_h mem, ucp_context_h context) {
                 static_cast<void>(ucp_mem_unmap(context, mem));
            },
            e.ucph()
        };
    }

    static ucs::handle<ucp_mem_h, ucp_context_h>
    mem_map(entity &e, mem_buffer &buf)
    {
        return mem_map(e, buf.ptr(), buf.size(), buf.mem_type());
    }

    static ucs::handle<void*> rkey_pack(entity &e, ucp_mem_h memh)
    {
        void *rkey_buffer;
        size_t rkey_buffer_size;
        ASSERT_UCS_OK(ucp_rkey_pack(e.ucph(), memh, &rkey_buffer,
                                    &rkey_buffer_size));
        return {rkey_buffer, ucp_rkey_buffer_release};
    }

    static ucs::handle<ucp_rkey_h> rkey_unpack(ucp_ep_h ep, void *rkey_buffer)
    {
        ucp_rkey_h rkey;
        ASSERT_UCS_OK(ucp_ep_rkey_unpack(ep, rkey_buffer, &rkey));
        return {rkey, ucp_rkey_destroy};
    }

    ucp_worker_cfg_index_t
    send_recv_rma(size_t size, ucp_operation_id_t op_id,
                  ucs_memory_type_t mem_type = UCS_MEMORY_TYPE_HOST,
                  ucp_ep_h ep = nullptr)
    {
        if (ep == nullptr) {
            ep = sender().ep();
        }

        mem_buffer recv_buf(size, mem_type);
        recv_buf.pattern_fill(1);
        auto memh        = mem_map(receiver(), recv_buf);
        auto rkey_packed = rkey_pack(receiver(), memh);
        auto rkey        = rkey_unpack(ep, rkey_packed);

        mem_buffer send_buf(size, mem_type);
        send_buf.pattern_fill(2);

        ucp_request_param_t req_param;
        req_param.op_attr_mask = 0;
        ucs_status_ptr_t sptr;
        if (op_id == UCP_OP_ID_PUT) {
            sptr = ucp_put_nbx(ep, send_buf.ptr(), size,
                               (uint64_t)recv_buf.ptr(), rkey, &req_param);
        } else if (op_id == UCP_OP_ID_GET) {
            sptr = ucp_get_nbx(ep, send_buf.ptr(), size,
                               (uint64_t)recv_buf.ptr(), rkey, &req_param);
        } else {
            sptr = nullptr;
            ADD_FAILURE() << "Invalid operation ID: " << op_id;
            return UCP_WORKER_CFG_INDEX_NULL;
        }

        EXPECT_EQ(UCS_OK, request_wait(sptr));

        if (op_id == UCP_OP_ID_PUT) {
            /* PUT completes locally, so its data may not be at the target */
            EXPECT_EQ(UCS_OK, request_wait(ucp_ep_flush_nbx(ep, &req_param)));
            recv_buf.pattern_check(2);
        } else if (op_id == UCP_OP_ID_GET) {
            send_buf.pattern_check(1);
        }

        return rkey->cfg_index;
    }

    static ucp_proto_t *find_proto(const std::string &name)
    {
        for (ucp_proto_id_t id = 0; id < ucp_protocols_count(); ++id) {
            if (name == ucp_protocols[id]->name) {
                /* The protocols are defined as non-const objects */
                return const_cast<ucp_proto_t*>(ucp_protocols[id]);
            }
        }

        return nullptr;
    }

    void test_cuda_rma(ucp_operation_id_t op_id,
                       const proto_select_data_vec_t &data_vec)
    {
        auto rkey_cfg_index = send_recv_rma(UCS_MBYTE, op_id,
                                            UCS_MEMORY_TYPE_CUDA);
        ASSERT_NE(rkey_cfg_index, UCP_WORKER_CFG_INDEX_NULL);

        ucp_proto_select_key_t key = any_key();
        key.param.op_id_flags      = op_id;
        key.param.op_attr          = 0;
        key.param.mem_type         = UCS_MEMORY_TYPE_CUDA;

        check_rkey_config(sender(), data_vec, key, rkey_cfg_index);
    }

    sys_dev_set_t lane_map_sys_devs(ucp_lane_map_t lane_map)
    {
        ucp_context_h context            = sender().worker()->context;
        const ucp_ep_config_t *ep_config = ucp_worker_ep_config(
                sender().worker(), ep_config_index(sender()));
        sys_dev_set_t result;
        ucp_lane_index_t lane;
        ucp_rsc_index_t rsc_index;

        ucs_for_each_bit(lane, lane_map) {
            EXPECT_LT(lane, ep_config->key.num_lanes);
            if (lane >= ep_config->key.num_lanes) {
                continue;
            }

            rsc_index = ep_config->key.lanes[lane].rsc_index;
            EXPECT_NE(UCP_NULL_RESOURCE, rsc_index);
            if (rsc_index != UCP_NULL_RESOURCE) {
                result.insert(context->tl_rscs[rsc_index].tl_rsc.sys_device);
            }
        }

        return result;
    }

    const ucp_proto_config_t *
    am_rndv_remote_proto_config(ucs_memory_type_t mem_type,
                                ucs_sys_device_t sys_dev)
    {
        ucp_ep_config_t *ep_config = ucp_worker_ep_config(sender().worker(),
                                                          ep_config_index(
                                                                  sender()));
        const ucp_memory_info_t mem_info = {
            .type    = static_cast<uint8_t>(mem_type),
            .sys_dev = sys_dev,
            .flags   = UCS_MEM_FLAG_REGISTRABLE
        };
        ucp_proto_select_param_t select_param;
        const ucp_proto_threshold_elem_t *threshold;

        ucp_proto_select_param_init(&select_param, UCP_OP_ID_AM_SEND, 0, 0,
                                    UCP_DATATYPE_CONTIG, &mem_info, 1);
        threshold = ucp_proto_select_lookup(sender().worker(),
                                            &ep_config->proto_select,
                                            ep_config_index(sender()),
                                            UCP_WORKER_CFG_INDEX_NULL,
                                            &select_param, UCS_MBYTE);
        if (threshold == nullptr) {
            ADD_FAILURE() << "protocol selection failed";
            return nullptr;
        }

        if (strcmp(threshold->proto_config.proto->name, "am/rndv") != 0) {
            ADD_FAILURE() << "expected am/rndv protocol, got "
                          << threshold->proto_config.proto->name;
            return nullptr;
        }

        return &static_cast<const ucp_proto_rndv_ctrl_priv_t*>(
                        threshold->proto_config.priv)
                        ->remote_proto_config;
    }
};

class test_ucp_proto_mock_rcx : public test_ucp_proto_mock {
public:
    test_ucp_proto_mock_rcx()
    {
        mock_transport("rc_mlx5");
    }

    virtual void init() override
    {
        /* Device with higher BW and latency */
        add_mock_iface("mock_0:1", [](uct_iface_attr_t &iface_attr) {
            iface_attr.cap.am.max_short  = 2000;
            iface_attr.cap.put.max_short = 2048;
            iface_attr.bandwidth.shared  = 28e9;
            iface_attr.latency.c         = 600e-9;
            iface_attr.latency.m         = 1e-9;
            iface_attr.cap.get.max_zcopy = 16384;
        });
        /* Device with smaller BW but lower latency */
        add_mock_iface("mock_1:1", [](uct_iface_attr_t &iface_attr) {
            iface_attr.cap.am.max_short  = 208;
            iface_attr.cap.put.max_short = 2048;
            iface_attr.bandwidth.shared  = 24e9;
            iface_attr.latency.c         = 500e-9;
            iface_attr.latency.m         = 1e-9;
        });
        test_ucp_proto_mock::init();
    }
};

UCS_TEST_P(test_ucp_proto_mock_rcx, memtype_copy_enable,
           "IB_NUM_PATHS?=1", "MAX_RNDV_LANES=1",
           "MEMTYPE_COPY_ENABLE=n")
{
    ucp_proto_select_key_t key = any_key();
    key.param.op_id_flags      = UCP_OP_ID_AM_SEND;
    key.param.op_attr          = 0;

    check_ep_config(sender(), {
        {0,       0, "rendezvous no data fetch", ""},
        {1,      64, "rendezvous zero-copy fenced write to remote",
                     "rc_mlx5/mock_0:1"},
        {21992, INF, "rendezvous zero-copy read from remote",
                     "rc_mlx5/mock_0:1"},
    }, key);
}

UCS_TEST_P(test_ucp_proto_mock_rcx, rndv_1_lane, "IB_NUM_PATHS?=1",
           "MAX_RNDV_LANES=1")
{
    ucp_proto_select_key_t key = any_key();
    key.param.op_id_flags      = UCP_OP_ID_AM_SEND;
    key.param.op_attr          = 0;

    /* Prefer mock_0:1 iface for RNDV because it has larger BW */
    check_ep_config(sender(), {
        {0,     200,   "short",                "rc_mlx5/mock_1:1"},
        {201,   404,   "copy-in",              "rc_mlx5/mock_1:1"},
        {405,   8246,  "zero-copy",            "rc_mlx5/mock_1:1"},
        {8247,  21145, "multi-frag zero-copy", "rc_mlx5/mock_1:1"},
        {21146, INF,   "rendezvous zero-copy read from remote",
                       "rc_mlx5/mock_0:1"},
    }, key);
}

UCS_TEST_P(test_ucp_proto_mock_rcx, zero_rndv_perf_diff, "IB_NUM_PATHS?=1",
           "MAX_RNDV_LANES=1", "RNDV_PERF_DIFF=0")
{
    ucp_proto_select_key_t key = any_key();
    key.param.op_id_flags      = UCP_OP_ID_AM_SEND;
    key.param.op_attr          = 0;

    check_ep_config(sender(), {
        {0,     200,   "short",                "rc_mlx5/mock_1:1"},
        {201,   404,   "copy-in",              "rc_mlx5/mock_1:1"},
        {405,   8246,  "zero-copy",            "rc_mlx5/mock_1:1"},
        {8247,  21563, "multi-frag zero-copy", "rc_mlx5/mock_1:1"},
        {21564, INF,   "rendezvous zero-copy read from remote",
                       "rc_mlx5/mock_0:1"},
    }, key);
}

UCS_TEST_P(test_ucp_proto_mock_rcx, rndv_2_lanes, "IB_NUM_PATHS?=2",
           "MAX_RNDV_LANES=2")
{
    ucp_proto_select_key_t key = any_key();
    key.param.op_id_flags      = UCP_OP_ID_AM_SEND;
    key.param.op_attr          = 0;

    /* The optimal RNDV config must use mock_0:1 and mock_1:1 proportionally. */
    check_ep_config(sender(), {
        {0,     200,   "short",                "rc_mlx5/mock_1:1/path0"},
        {201,   404,   "copy-in",              "rc_mlx5/mock_1:1/path0"},
        {405,   8246,  "zero-copy",            "rc_mlx5/mock_1:1/path0"},
        {8247,  19149, "multi-frag zero-copy", "rc_mlx5/mock_1:1/path0"},
        {19150, INF,   "rendezvous zero-copy read from remote",
         "47% on rc_mlx5/mock_1:1/path0 and 53% on rc_mlx5/mock_0:1/path0"},
    }, key);
}

UCS_TEST_P(test_ucp_proto_mock_rcx, rndv_send_recv_small_frag,
           "IB_NUM_PATHS?=2", "MAX_RNDV_LANES=2", "RNDV_THRESH=0")
{
    send_recv_am_range(UCS_KBYTE, 64 * UCS_KBYTE, UCS_KBYTE);
}

UCS_TEST_P(test_ucp_proto_mock_rcx, rndv_4_paths,
           "IB_NUM_PATHS?=4", "MAX_RNDV_LANES=8", "RNDV_THRESH=0")
{
    ucp_proto_select_key_t key = any_key();
    key.param.op_id_flags      = UCP_OP_ID_AM_SEND;
    key.param.op_attr          = 0;

    /* All existing IB paths should be selected. */
    check_ep_config(sender(), {
        {1,       477,    "rendezvous fragmented copy-in copy-out",
         "rc_mlx5/mock_1:1/path0"},
        {478,     3813,   "rendezvous zero-copy", "rc_mlx5/mock_1:1/path0"},
        {3814,    283699, "rendezvous zero-copy read from remote",
         "12% on rc_mlx5/mock_1:1/path0, 14% on rc_mlx5/mock_0:1/path0, "
         "14% on rc_mlx5/mock_0:1/path1, 12% on rc_mlx5/mock_1:1/path1, 14%"},
        {283700,  INF,    "rendezvous zero-copy fenced write to remote",
         "12% on rc_mlx5/mock_1:1/path0, 14% on rc_mlx5/mock_0:1/path0, "
         "14% on rc_mlx5/mock_0:1/path1, 12% on rc_mlx5/mock_1:1/path1, 14%"},
    }, key);
}

UCS_TEST_P(test_ucp_proto_mock_rcx, rma_put_2_lanes,
           "IB_NUM_PATHS?=1", "MAX_RMA_RAILS=2")
{
    auto rkey_cfg_index = send_recv_rma(64 * UCS_KBYTE,
                                        UCP_OP_ID_PUT);

    ucp_proto_select_key_t key = any_key();
    key.param.op_id_flags      = UCP_OP_ID_PUT;
    key.param.op_attr          = 0;

    check_rkey_config(sender(), {
        {0,    2048, "short",     "rc_mlx5/mock_1:1"},
        {2049, INF,  "zero-copy", "47% on rc_mlx5/mock_1:1 and 53% on rc_mlx5/mock_0:1"},
    }, key, rkey_cfg_index);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_rcx, rcx, "rc_x")

class test_ucp_proto_mock_rcx_bandwidth : public test_ucp_proto_mock {
public:
    test_ucp_proto_mock_rcx_bandwidth()
    {
        mock_transport("rc_mlx5");
    }

    virtual void init() override
    {
        for (unsigned port = 1; port <= num_ports(); ++port) {
            add_mock_iface(
                    "mock:" + std::to_string(port),
                    [port](uct_iface_attr_t &attr) {
                        attr.cap.put.max_zcopy   = 64 * UCS_KBYTE;
                        attr.bandwidth.dedicated = 0;
                        attr.bandwidth.shared    = (port == 1) ? 28e9 : 24e9;
                        attr.latency.c           = 500e-9;
                        attr.latency.m           = 0;
                    });
        }

        modify_config("NUM_PPN", "1");
        modify_config("SINGLE_NET_DEVICE", "n");
        modify_config("ZCOPY_THRESH", "0");
        modify_config("MIN_RMA_CHUNK_SIZE", "8k");
        modify_config("RMA_ZCOPY_MAX_SEG_SIZE", "64k");
        test_ucp_proto_mock::init();
    }

protected:
    virtual unsigned num_ports() const
    {
        return 1;
    }

    void check_put_bandwidth(const std::map<std::string, unsigned> &paths,
                             double bandwidth,
                             const std::set<std::string> &shared_ifaces =
                                     {"mock:1", "mock:2"})
    {
        for (unsigned port = 1; port <= num_ports(); ++port) {
            std::string name = "mock:" + std::to_string(port);
            bool shared      = shared_ifaces.count(name) != 0;
            set_perf_mock(name, [shared](uct_perf_attr_t &perf) {
                perf.flags = shared ?
                             UCT_PERF_ATTR_FLAGS_SHARED_PATH_BANDWIDTH : 0;
            });
        }

        auto index = send_recv_rma(64 * UCS_KBYTE, UCP_OP_ID_PUT);
        const ucp_memory_info_t mem_info = {UCS_MEMORY_TYPE_HOST,
                                           UCS_SYS_DEVICE_ID_UNKNOWN,
                                           UCS_MEM_FLAG_REGISTRABLE};
        ucp_proto_select_param_t param;
        ucp_proto_select_param_init(&param, UCP_OP_ID_PUT, 0, 0,
                                     UCP_DATATYPE_CONTIG, &mem_info, 1);
        auto threshold = ucp_proto_select_lookup(
                sender().worker(),
                &ucp_worker_rkey_config(sender().worker(), index)->proto_select,
                ep_config_index(sender()), index, &param, 64 * UCS_KBYTE);
        ASSERT_NE(nullptr, threshold);
        ASSERT_STREQ("put/offload/zcopy", threshold->proto_config.proto->name);
        ASSERT_NE(nullptr, threshold->proto_config.init_elem);
        auto segment = ucp_proto_perf_find_segment_lb(
                threshold->proto_config.init_elem->perf, 4 * UCS_KBYTE);
        ASSERT_NE(nullptr, segment);
        ASSERT_LE(ucp_proto_perf_segment_start(segment), 4 * UCS_KBYTE);
        EXPECT_NEAR(1.0 / bandwidth,
                    ucp_proto_perf_segment_func(
                            segment, UCP_PROTO_PERF_FACTOR_LOCAL_TL).m,
                    1e-4 / bandwidth);

        auto priv = static_cast<const ucp_proto_multi_priv_t*>(
                threshold->proto_config.priv);
        std::map<std::string, unsigned> selected_paths;
        std::set<ucp_rsc_index_t> devices;
        std::vector<double> lane_bandwidths;
        double total_bandwidth = 0;
        double min_bandwidth   = 28e9;
        const auto &ep_key     = ucp_ep_config(sender().ep())->key;
        for (unsigned i = 0; i < priv->num_lanes; ++i) {
            auto rsc_index = ep_key.lanes[priv->lanes[i].super.lane].rsc_index;
            const auto &rsc = sender().ucph()->tl_rscs[rsc_index];
            std::string name = rsc.tl_rsc.dev_name;
            ASSERT_TRUE((name == "mock:1") || (name == "mock:2"));
            double lane_bandwidth = (name == "mock:1") ? 28e9 : 24e9;
            ++selected_paths[name];
            devices.insert(rsc.dev_index);
            lane_bandwidths.push_back(lane_bandwidth);
            total_bandwidth += lane_bandwidth;
            min_bandwidth    = std::min(min_bandwidth, lane_bandwidth);
        }

        EXPECT_EQ(paths, selected_paths);
        EXPECT_EQ(paths.size(), devices.size());
        size_t min_end_offset = 0;
        for (unsigned i = 0; i < priv->num_lanes; ++i) {
            EXPECT_NEAR(lane_bandwidths[i] / total_bandwidth,
                        static_cast<double>(priv->lanes[i].weight) /
                                UCP_PROTO_MULTI_WEIGHT_MAX,
                        1.0 / UCP_PROTO_MULTI_WEIGHT_MAX);
            EXPECT_EQ(static_cast<size_t>(0.5 + 64 * UCS_KBYTE *
                                                   lane_bandwidths[i] / 28e9),
                      priv->lanes[i].max_frag);
            min_end_offset += static_cast<size_t>(8 * UCS_KBYTE *
                                                  lane_bandwidths[i] /
                                                  min_bandwidth);
            EXPECT_EQ(min_end_offset, priv->lanes[i].min_end_offset);
        }
    }
};

UCS_TEST_P(test_ucp_proto_mock_rcx_bandwidth, shared_paths_2,
           "IB_NUM_PATHS?=2", "MAX_RMA_RAILS=2")
{
    check_put_bandwidth({{"mock:1", 2}}, 28e9);
}

UCS_TEST_P(test_ucp_proto_mock_rcx_bandwidth, shared_paths_4,
           "IB_NUM_PATHS?=4", "MAX_RMA_RAILS=4")
{
    check_put_bandwidth({{"mock:1", 4}}, 28e9);
}

UCS_TEST_P(test_ucp_proto_mock_rcx_bandwidth, legacy_paths_2,
           "IB_NUM_PATHS?=2", "MAX_RMA_RAILS=2")
{
    check_put_bandwidth({{"mock:1", 2}}, 56e9, {});
}

UCS_TEST_P(test_ucp_proto_mock_rcx_bandwidth, legacy_paths_4,
           "IB_NUM_PATHS?=4", "MAX_RMA_RAILS=4")
{
    check_put_bandwidth({{"mock:1", 4}}, 112e9, {});
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_rcx_bandwidth, rcx, "rc_x")

class test_ucp_proto_mock_rcx_bandwidth_multi_port :
    public test_ucp_proto_mock_rcx_bandwidth {
protected:
    virtual unsigned num_ports() const override
    {
        return 2;
    }
};

UCS_TEST_P(test_ucp_proto_mock_rcx_bandwidth_multi_port, independent_resources,
           "IB_NUM_PATHS?=1", "MAX_RMA_RAILS=2")
{
    check_put_bandwidth({{"mock:1", 1}, {"mock:2", 1}}, 52e9);
}

UCS_TEST_P(test_ucp_proto_mock_rcx_bandwidth_multi_port, asymmetric_paths,
           "IB_NUM_PATHS?=2", "MAX_RMA_RAILS=3")
{
    /* Two 28GB/s paths carry 70% of the data on one shared interface. */
    check_put_bandwidth({{"mock:1", 2}, {"mock:2", 1}}, 40e9);
}

UCS_TEST_P(test_ucp_proto_mock_rcx_bandwidth_multi_port, mixed_paths,
           "IB_NUM_PATHS?=2", "MAX_RMA_RAILS=3")
{
    check_put_bandwidth({{"mock:1", 2}, {"mock:2", 1}}, 80e9, {"mock:2"});
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_rcx_bandwidth_multi_port, rcx,
                              "rc_x")

class test_ucp_proto_mock_rcx2 : public test_ucp_proto_mock {
public:
    test_ucp_proto_mock_rcx2()
    {
        mock_transport("rc_mlx5");
    }

    virtual void init() override
    {
        /* Device with high BW and lower latency */
        add_mock_iface("mock_0:1", [](uct_iface_attr_t &iface_attr) {
            iface_attr.cap.am.max_short  = 208;
            iface_attr.bandwidth.shared  = 28e9;
            iface_attr.latency.c         = 500e-9;
            iface_attr.latency.m         = 1e-9;
            iface_attr.cap.get.max_zcopy = 16384;
        });
        /* Device with lower BW and higher latency */
        add_mock_iface("mock_1:1", [](uct_iface_attr_t &iface_attr) {
            iface_attr.cap.am.max_short = 2000;
            iface_attr.bandwidth.shared = 24e9;
            iface_attr.latency.c        = 600e-9;
            iface_attr.latency.m        = 1e-9;
        });
        test_ucp_proto_mock::init();
    }
};

UCS_TEST_P(test_ucp_proto_mock_rcx2, rndv_send_recv_small_frag,
           "IB_NUM_PATHS?=2", "MAX_RNDV_LANES=2", "RNDV_THRESH=0")
{
    ucp_proto_select_key_t key = any_key();
    key.param.op_id_flags      = UCP_OP_ID_AM_SEND;
    key.param.op_attr          = 0;

    check_ep_config(sender(), {
        {1,   433, "rendezvous fragmented copy-in copy-out",
         "rc_mlx5/mock_0:1/path0"},
        {434, INF, "rendezvous zero-copy read from remote",
         "54% on rc_mlx5/mock_0:1/path0 and 46% on rc_mlx5/mock_1:1/path0"},
    }, key);

    send_recv_am_range(UCS_KBYTE, 64 * UCS_KBYTE, UCS_KBYTE);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_rcx2, rcx, "rc_x")

class test_ucp_proto_mock_rcx3 : public test_ucp_proto_mock {
public:
    test_ucp_proto_mock_rcx3()
    {
        mock_transport("rc_mlx5");
    }

    virtual void init() override
    {
        /* Device with high BW and lower latency, but 0 get_zcopy.
         * This use case is similar to cuda_ipc when NVLink is not available. */
        add_mock_iface("mock_0:1", [](uct_iface_attr_t &iface_attr) {
            iface_attr.cap.am.max_short  = 208;
            iface_attr.bandwidth.shared  = 28e9;
            iface_attr.latency.c         = 500e-9;
            iface_attr.latency.m         = 1e-9;
            iface_attr.cap.get.max_zcopy = 0;
        });
        /* Device with lower BW and higher latency */
        add_mock_iface("mock_1:1", [](uct_iface_attr_t &iface_attr) {
            iface_attr.cap.am.max_short = 2000;
            iface_attr.bandwidth.shared = 24e9;
            iface_attr.latency.c        = 600e-9;
            iface_attr.latency.m        = 1e-9;
        });
        test_ucp_proto_mock::init();
    }
};

UCS_TEST_P(test_ucp_proto_mock_rcx3, single_lane_no_zcopy,
           "IB_NUM_PATHS?=1", "MAX_RNDV_LANES=2", "RNDV_THRESH=0")
{
    ucp_proto_select_key_t key = any_key();
    key.param.op_id_flags      = UCP_OP_ID_AM_SEND;
    key.param.op_attr          = 0;

    /* Check that get_zcopy is selected on slower device */
    check_ep_config(sender(), {
        {1,    94,    "rendezvous fragmented copy-in copy-out", "rc_mlx5/mock_0:1"},
        {95,   53753, "rendezvous zero-copy read from remote",  "rc_mlx5/mock_1:1"},
        {53754, INF,  "rendezvous zero-copy fenced write to remote",
         "54% on rc_mlx5/mock_0:1 and 46% on rc_mlx5/mock_1:1"},
    }, key);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_rcx3, rcx, "rc_x")

class test_ucp_proto_mock_rcx_slow_dev : public test_ucp_proto_mock {
public:
    test_ucp_proto_mock_rcx_slow_dev()
    {
        mock_transport("rc_mlx5");
    }

    virtual void init() override
    {
        /* With the default MULTI_LANE_MAX_RATIO=4, mock_1:1 is fast enough to
         * be used together with mock_0:1, and mock_2:1 is too slow */
        add_mock_iface("mock_0:1", iface_attr_func(20e9));
        add_mock_iface("mock_1:1", iface_attr_func(6e9));
        add_mock_iface("mock_2:1", iface_attr_func(4e9));
        test_ucp_proto_mock::init();
    }

protected:
    using lane_devs_t = std::multiset<std::pair<unsigned, unsigned>>;
    using dev_names_t = std::set<std::string>;

    static iface_attr_func_t iface_attr_func(double bandwidth)
    {
        return [bandwidth](uct_iface_attr_t &iface_attr) {
            iface_attr.bandwidth.shared = bandwidth;
            iface_attr.latency.c        = 600e-9;
            iface_attr.latency.m        = 1e-9;
        };
    }

    /* Local and remote system devices of each lane, swapped if requested */
    static lane_devs_t lane_devs(ucp_ep_h ep, bool swap)
    {
        const ucp_ep_config_key_t &key = ucp_ep_config(ep)->key;
        lane_devs_t result;

        for (ucp_lane_index_t lane = 0; lane < key.num_lanes; ++lane) {
            const unsigned local_sys_dev  =
                    ucp_ep_get_tl_rsc(ep, lane)->sys_device;
            const unsigned remote_sys_dev = key.lanes[lane].dst_sys_dev;

            if (swap) {
                result.emplace(remote_sys_dev, local_sys_dev);
            } else {
                result.emplace(local_sys_dev, remote_sys_dev);
            }
        }

        return result;
    }

    /* Local devices of all lanes */
    static dev_names_t lane_dev_names(ucp_ep_h ep)
    {
        dev_names_t result;

        for (ucp_lane_index_t lane = 0; lane < ucp_ep_num_lanes(ep); ++lane) {
            result.insert(ucp_ep_get_tl_rsc(ep, lane)->dev_name);
        }

        return result;
    }

    /* Select the sender lanes from the receiver address as if the receiver had
     * the given release version */
    void select_lanes(unsigned dst_version, ucp_ep_config_key_t &key)
    {
        unpacked_address receiver_address(receiver().worker());

        receiver_address.unpack(sender().worker());
        receiver_address.address.dst_version = dst_version;
        ::select_lanes(sender(), receiver_address.address, key);
    }

    /* Local and remote system devices of the sender lanes of the given type */
    lane_devs_t
    lane_devs(const ucp_ep_config_key_t &key, ucp_lane_type_t lane_type)
    {
        ucp_context_h context = sender().ucph();
        lane_devs_t result;

        for (ucp_lane_index_t lane = 0; lane < key.num_lanes; ++lane) {
            if (key.lanes[lane].lane_types & UCS_BIT(lane_type)) {
                const ucp_rsc_index_t rsc_index = key.lanes[lane].rsc_index;

                result.emplace(context->tl_rscs[rsc_index].tl_rsc.sys_device,
                               key.lanes[lane].dst_sys_dev);
            }
        }

        return result;
    }
};

/* The receiver selects its lanes from the address in the wireup request, which
 * has only the devices of the sender lanes and so lacks the device which is too
 * slow to be used. Both sides must still select matching lanes. */
UCS_TEST_P(test_ucp_proto_mock_rcx_slow_dev, wireup_request_lanes,
           "IB_NUM_PATHS?=2")
{
    const dev_names_t fast_devs = {"mock_0:1", "mock_1:1"};
    ucp_worker_h worker         = receiver().worker();

    wait_for_value(&worker->num_all_eps, 1u);
    ASSERT_EQ(1u, worker->num_all_eps);
    ucp_ep_h receiver_ep = ucs_list_head(&worker->all_eps, ucp_ep_ext_t,
                                         ep_list)->ep;

    EXPECT_EQ(fast_devs, lane_dev_names(sender().ep()));
    EXPECT_EQ(fast_devs, lane_dev_names(receiver_ep));
    EXPECT_EQ(lane_devs(sender().ep(), false), lane_devs(receiver_ep, true));
}

/* A peer of an older release selects the slow lanes and drops them only after
 * the selection, so one of the 4 AM_BW lanes is selected on the slow device and
 * dropped. The selection with such a peer must be the same, so that both sides
 * get the same lanes. */
UCS_TEST_P(test_ucp_proto_mock_rcx_slow_dev, older_peer_lanes,
           "IB_NUM_PATHS?=2", "MAX_EAGER_RAILS=4")
{
    const unsigned dev0 = get_mock_sys_dev_by_name("mock_0:1");
    const unsigned dev1 = get_mock_sys_dev_by_name("mock_1:1");
    ucp_ep_config_key_t key;

    /* Both paths of both fast devices */
    select_lanes(UCP_MIN_DST_VERSION_WIREUP_SKIP_SLOW_LANES, key);
    EXPECT_EQ(lane_devs_t({{dev0, dev0}, {dev0, dev0}, {dev1, dev1},
                           {dev1, dev1}}),
              lane_devs(key, UCP_LANE_TYPE_AM_BW));

    /* The slow device takes the lane of the second path of mock_1:1 and is
     * dropped */
    select_lanes(UCP_MIN_DST_VERSION_WIREUP_SKIP_SLOW_LANES - 1, key);
    EXPECT_EQ(lane_devs_t({{dev0, dev0}, {dev0, dev0}, {dev1, dev1}}),
              lane_devs(key, UCP_LANE_TYPE_AM_BW));
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_rcx_slow_dev, rcx, "rc_x")

/* Base class for RMA protocol selection on CUDA memory, over a single mocked
 * high bandwidth device */
class test_ucp_proto_mock_rcx_cuda : public test_ucp_proto_mock {
public:
    test_ucp_proto_mock_rcx_cuda()
    {
        mock_transport("rc_mlx5");
    }

    virtual void init() override
    {
        if (!mem_buffer::is_mem_type_supported(UCS_MEMORY_TYPE_CUDA)) {
            UCS_TEST_SKIP_R("CUDA memory is not supported");
        }

        add_cuda_mock_iface();
        test_ucp_proto_mock::init();
    }

protected:
    void require_cuda_net_md()
    {
        if (!check_reg_mem_types(sender(), UCS_MEMORY_TYPE_CUDA)) {
            UCS_TEST_SKIP_R("No endpoint lane can register CUDA memory");
        }
    }

    /* Add the mocked device the test selects protocols on */
    virtual void add_cuda_mock_iface() = 0;

    static void set_mock_iface_attr(uct_iface_attr_t &iface_attr)
    {
        iface_attr.bandwidth.shared = 28e9;
        iface_attr.latency.c        = 500e-9;
        iface_attr.latency.m        = 1e-9;
    }
};

/* Device which reads from remote memory much slower than it writes to it, like
 * a GPU with no direct read data path to the peer memory */
class test_ucp_proto_mock_rcx_slow_get : public test_ucp_proto_mock_rcx_cuda {
protected:
    virtual void add_cuda_mock_iface() override
    {
        add_mock_iface("mock", [](uct_iface_attr_t &iface_attr) {
            set_mock_iface_attr(iface_attr);
            /* Keep get_zcopy available on all message sizes */
            iface_attr.cap.get.min_zcopy = 0;
        }, [](uct_perf_attr_t &perf_attr) {
            if (!(perf_attr.field_mask & UCT_PERF_ATTR_FIELD_OPERATION) ||
                (perf_attr.operation != UCT_EP_OP_GET_ZCOPY)) {
                return;
            }

            if (perf_attr.field_mask & UCT_PERF_ATTR_FIELD_BANDWIDTH) {
                perf_attr.bandwidth.dedicated = 0;
                perf_attr.bandwidth.shared    = UCS_MBYTE;
            }

            if (perf_attr.field_mask & UCT_PERF_ATTR_FIELD_PATH_BANDWIDTH) {
                perf_attr.path_bandwidth.dedicated = 0;
                perf_attr.path_bandwidth.shared    = UCS_MBYTE;
            }
        });
    }
};

UCS_TEST_P(test_ucp_proto_mock_rcx_slow_get, get, "IB_NUM_PATHS?=1")
{
    require_cuda_net_md();

    /* On message sizes larger than about 1KB, get/rndv is cheaper than
     * get/zcopy, since it makes the remote side write the data by the fast data
     * path. It is not selected on any message size, because it is a fallback of
     * get/zcopy. */
    test_cuda_rma(UCP_OP_ID_GET, {
        {1, INF, "zero-copy", "rc_mlx5/mock"},
    });
}

UCS_TEST_P(test_ucp_proto_mock_rcx_slow_get, get_no_zcopy_proto,
           "IB_NUM_PATHS?=1", "PROTOS=^get/zcopy", "RNDV_SCHEME=put_zcopy")
{
    require_cuda_net_md();

    /* Same mock configuration as above, only get/zcopy is excluded: get/rndv
     * is then selected, which shows it was a candidate dropped by the fallback
     * rule. The rendezvous scheme is forced, so that the message size on which
     * the remote side switches from am/zcopy to put/zcopy, which depends on
     * the device attributes of the host, does not change the expected ranges.
     */
    test_cuda_rma(UCP_OP_ID_GET, {
        {1, INF, "rndv using zero-copy fenced write to remote",
         "rc_mlx5/mock"},
    });
}

UCS_TEST_P(test_ucp_proto_mock_rcx_slow_get, get_zcopy_thresh,
           "IB_NUM_PATHS?=1", "ZCOPY_THRESH=4k",
           "PROTO_EMULATION_ENABLE=n")
{
    require_cuda_net_md();

    /* With software emulation disabled, get/zcopy and get/rndv are the only
     * candidates. Below ZCOPY_THRESH both are disabled by configuration and
     * re-enabled; get/rndv must still be dropped as a fallback of get/zcopy,
     * leaving only get/zcopy. */
    test_cuda_rma(UCP_OP_ID_GET, {
        {1, INF, "zero-copy", "rc_mlx5/mock"},
    });
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_rcx_slow_get, rcx_gpu,
                              "rc_x,cuda,rocm")

/* Device with no get_zcopy data path at all, like cuda_ipc without NVLink */
class test_ucp_proto_mock_rcx_no_get_zcopy :
    public test_ucp_proto_mock_rcx_cuda {
protected:
    virtual void add_cuda_mock_iface() override
    {
        add_mock_iface("mock", [](uct_iface_attr_t &iface_attr) {
            set_mock_iface_attr(iface_attr);
            iface_attr.cap.get.max_zcopy = 0;
        });
    }
};

UCS_TEST_P(test_ucp_proto_mock_rcx_no_get_zcopy, get, "IB_NUM_PATHS?=1",
           "RNDV_SCHEME=put_zcopy")
{
    require_cuda_net_md();

    /* No get/zcopy protocol is available, so get/rndv is not dropped as its
     * fallback and is selected, without having to exclude get/zcopy by
     * UCX_PROTOS.
     * The rendezvous scheme is forced, so that the message size on which the
     * remote side switches from am/zcopy to put/zcopy, which depends on the
     * device attributes of the host, does not change the expected ranges. */
    test_cuda_rma(UCP_OP_ID_GET, {
        {1, INF, "rndv using zero-copy fenced write to remote",
         "rc_mlx5/mock"},
    });
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_rcx_no_get_zcopy, rcx_gpu,
                              "rc_x,cuda,rocm")

class test_ucp_proto_mock_rcx_numa : public test_ucp_proto_mock {
public:
    test_ucp_proto_mock_rcx_numa() :
        m_topo_state(nullptr), m_local_sys_dev(UCS_SYS_DEVICE_ID_UNKNOWN),
        m_remote_sys_dev(UCS_SYS_DEVICE_ID_UNKNOWN), m_affinity_set(false)
    {
        UCS_CPU_ZERO(&m_worker_cpu_mask);
        mock_transport("rc_mlx5");
    }

    virtual ucp_worker_params_t get_worker_params() override
    {
        ucp_worker_params_t params = ucp_test::get_worker_params();

        params.field_mask |= UCP_WORKER_PARAM_FIELD_CPU_MASK;
        params.cpu_mask    = m_worker_cpu_mask;
        return params;
    }

    virtual void init() override
    {
        auto iface_attr_func = [](uct_iface_attr_t &iface_attr) {
            iface_attr.cap.am.max_short  = 2000;
            iface_attr.cap.put.max_short = 2048;
            iface_attr.bandwidth.shared  = 28e9;
            iface_attr.latency.c         = 500e-9;
            iface_attr.latency.m         = 1e-9;
            iface_attr.cap.get.max_zcopy = 16384;
        };

        if (is_transport_registered("rc_gda")) {
            UCS_TEST_SKIP_R("rc_gda transport is registered");
        }

        setup_numa_topology();
        add_mock_iface_on_sys_device("mock_0:1", m_remote_sys_dev,
                                     iface_attr_func);
        add_mock_iface_on_sys_device("mock_1:1", m_local_sys_dev,
                                     iface_attr_func);
        test_ucp_proto_mock::init();
    }

    virtual void cleanup() override
    {
        test_ucp_proto_mock::cleanup();
        cleanup_numa_topology();
    }

protected:
    virtual const char *topo_prio() const override
    {
        return "sysfs";
    }

private:
    void setup_numa_topology()
    {
        ucs_sys_cpuset_t test_affinity;
        ucs_numa_node_t local_node, remote_node;
        int local_cpu, remote_cpu;

        if (ucs_sys_getaffinity(&m_orig_affinity) != 0) {
            UCS_TEST_SKIP_R("failed to get process affinity");
        }

        find_numa_cpus(local_cpu, remote_cpu, local_node, remote_node);

        CPU_ZERO(&test_affinity);
        CPU_SET(local_cpu, &test_affinity);
        CPU_SET(remote_cpu, &test_affinity);
        if (ucs_sys_setaffinity(&test_affinity) != 0) {
            UCS_TEST_SKIP_R("failed to set process affinity");
        }

        m_affinity_set = true;
        UCS_CPU_ZERO(&m_worker_cpu_mask);
        UCS_CPU_SET(local_cpu, &m_worker_cpu_mask);

        m_topo_state = ucs_topo_extract_state();
        ASSERT_TRUE(m_topo_state != nullptr);

        add_fake_sys_device("mock_remote", 0, remote_node, &m_remote_sys_dev);
        add_fake_sys_device("mock_local", 1, local_node, &m_local_sys_dev);
    }

    void cleanup_numa_topology()
    {
        if (m_topo_state != nullptr) {
            ucs_topo_restore_state(m_topo_state);
            m_topo_state = nullptr;
            ucs_sys_topo_reset_provider();
        }

        if (m_affinity_set) {
            ucs_sys_setaffinity(&m_orig_affinity);
            m_affinity_set = false;
        }
    }

    void find_numa_cpus(int &local_cpu, int &remote_cpu,
                        ucs_numa_node_t &local_node,
                        ucs_numa_node_t &remote_node) const
    {
        unsigned cpu, num_cpus;

        local_cpu   = -1;
        remote_cpu  = -1;
        local_node  = UCS_NUMA_NODE_UNDEFINED;
        remote_node = UCS_NUMA_NODE_UNDEFINED;

        num_cpus = ucs_min(ucs_numa_num_configured_cpus(), UCS_CPU_SETSIZE);
        for (cpu = 0; cpu < num_cpus; ++cpu) {
            ucs_numa_node_t cpu_node;

            if (!CPU_ISSET(cpu, &m_orig_affinity)) {
                continue;
            }

            cpu_node = ucs_numa_node_of_cpu(cpu);
            if (cpu_node == UCS_NUMA_NODE_UNDEFINED) {
                continue;
            }

            if (local_cpu < 0) {
                local_cpu  = cpu;
                local_node = cpu_node;
            } else if (cpu_node != local_node) {
                remote_cpu  = cpu;
                remote_node = cpu_node;
                break;
            }
        }

        if (remote_cpu < 0) {
            UCS_TEST_SKIP_R("need CPUs from at least two NUMA nodes");
        }
    }

    static void
    add_fake_sys_device(const char *name, uint8_t function,
                        ucs_numa_node_t numa_node,
                        ucs_sys_device_t *sys_dev_p)
    {
        ucs_sys_bus_id_t bus_id;

        bus_id.domain   = 0xfffe;
        bus_id.bus      = 0xfe;
        bus_id.slot     = 0x1f;
        bus_id.function = function;

        ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id, sys_dev_p));
        ASSERT_UCS_OK(ucs_topo_sys_device_set_name(*sys_dev_p, name, 10));
        ASSERT_UCS_OK(ucs_topo_sys_device_set_numa_node(*sys_dev_p,
                                                        numa_node));
    }

protected:
    ucs_global_state_t *m_topo_state;
    ucs_sys_cpuset_t    m_orig_affinity;
    ucs_cpu_set_t       m_worker_cpu_mask;
    ucs_sys_device_t    m_local_sys_dev;
    ucs_sys_device_t    m_remote_sys_dev;
    bool                m_affinity_set;
};

UCS_TEST_P(test_ucp_proto_mock_rcx_numa, worker_cpu_mask_affects_score,
           "IB_NUM_PATHS?=1", "MAX_RNDV_LANES=1", "MAX_EAGER_LANES=1")
{
    ucp_ep_config_t *config = ucp_worker_ep_config(sender().worker(),
                                                   ep_config_index(sender()));
    ucp_lane_index_t lane   = config->key.am_lane;
    ucp_rsc_index_t rsc_index;
    ucs_sys_device_t sys_dev;

    ASSERT_NE(UCP_NULL_LANE, lane);

    rsc_index = config->key.lanes[lane].rsc_index;
    sys_dev   = sender().worker()->context->tl_rscs[rsc_index].
                tl_rsc.sys_device;
    EXPECT_EQ(m_local_sys_dev, sys_dev);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_rcx_numa, rcx, "rc_x")

class test_ucp_proto_mock_cma : public test_ucp_proto_mock {
public:
    test_ucp_proto_mock_cma()
    {
        mock_transport("cma");
    }

    virtual void init() override
    {
        add_mock_iface();
        test_ucp_proto_mock::init();
    }
};

UCS_TEST_P(test_ucp_proto_mock_cma, am_send_1_lane)
{
    ucp_proto_select_key_t key = any_key();
    key.param.op_id_flags      = UCP_OP_ID_AM_SEND;
    key.param.op_attr          = 0;

    check_ep_config(sender(), {
        {0,      92, "short",                                 "posix/memory"},
        {93,   5028, "copy-in",                               "posix/memory"},
        {5029, INF,  "rendezvous zero-copy read from remote", "cma/mock"},
    }, key);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_cma, mm_cma, "posix,cma")

/*
 * Test the protocol fallback rule, which is used to keep put/rndv and
 * get/rndv out of protocol selection wherever a zcopy protocol is available.
 * Those protocols require non-host memory, so the rule is tested here on the
 * eager protocols selected by test_ucp_proto_mock_cma.am_send_1_lane, which
 * uses the same mock configuration.
 */
class test_ucp_proto_mock_fallback : public test_ucp_proto_mock_cma {
public:
    /* Protocol selection is done when the endpoint is connected, so the rule
     * must be added before that */
    virtual void post_ucp_init() override
    {
        ucp_proto_t *fallback  = find_proto("am/egr/short");
        ucp_proto_t *preferred = find_proto("am/egr/single/bcopy");
        ASSERT_NE(nullptr, fallback);
        ASSERT_NE(nullptr, preferred);

        m_fallback.reset(
                new scoped_fallback(fallback, preferred, TEST_PROTO_CLASS));

        test_ucp_proto_mock_cma::post_ucp_init();
    }

private:
    /* Declares a fallback rule between two protocols, and restores the global
     * 'ucp_protocols[]' entries when destroyed. The rule is scoped to the test
     * object rather than to cleanup(), which is not called when init() fails
     * after the rule was added.
     */
    class scoped_fallback {
    public:
        scoped_fallback(ucp_proto_t *fallback, ucp_proto_t *preferred,
                        unsigned proto_class) :
            m_fallback(fallback),
            m_preferred(preferred),
            m_proto_class(fallback->proto_class),
            m_fallback_class(preferred->fallback_class)
        {
            m_fallback->proto_class     = proto_class;
            m_preferred->fallback_class = proto_class;
        }

        ~scoped_fallback()
        {
            m_fallback->proto_class     = m_proto_class;
            m_preferred->fallback_class = m_fallback_class;
        }

    private:
        ucp_proto_t *m_fallback;
        ucp_proto_t *m_preferred;
        unsigned    m_proto_class;
        unsigned    m_fallback_class;
    };

    /* Protocol class which is not used by any protocol, so that the test does
     * not depend on the classes declared by the RMA protocols */
    static const unsigned TEST_PROTO_CLASS = UCS_BIT(31);

    std::unique_ptr<scoped_fallback> m_fallback;
};

UCS_TEST_P(test_ucp_proto_mock_fallback, am_send_1_lane)
{
    ucp_proto_select_key_t key = any_key();
    key.param.op_id_flags      = UCP_OP_ID_AM_SEND;
    key.param.op_attr          = 0;

    /* The short protocol is a fallback of the copy-in protocol, so it is not
     * selected anymore, even though it is faster on small message sizes. The
     * ranges which the copy-in protocol does not cover are not affected. */
    check_ep_config(sender(), {
        {0,    5028, "copy-in",                               "posix/memory"},
        {5029, INF,  "rendezvous zero-copy read from remote", "cma/mock"},
    }, key);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_fallback, mm_cma,
                              "posix,cma")

class test_ucp_proto_mock_tcp : public test_ucp_proto_mock {
public:
    test_ucp_proto_mock_tcp()
    {
        mock_transport("tcp");
    }

    virtual void init() override
    {
        add_mock_iface("mock", [](uct_iface_attr_t &iface_attr) {
            iface_attr.bandwidth.dedicated = 0;
            iface_attr.bandwidth.shared    = 100e9 / 8; /* 100Gb/s */
            iface_attr.latency.c           = 20e-6;
            iface_attr.latency.m           = 0;
            iface_attr.cap.am.max_zcopy    = 64 * UCS_KBYTE;
        });
        test_ucp_proto_mock::init();
    }
};

UCS_TEST_P(test_ucp_proto_mock_tcp, am_send_1_lane)
{
    ucp_proto_select_key_t key = any_key();
    key.param.op_id_flags      = UCP_OP_ID_AM_SEND;
    key.param.op_attr          = 0;

    check_ep_config(sender(), {
        {0,      0,      "short",                                       "tcp/mock"},
        {1,      65528,  "zero-copy",                                   "tcp/mock"},
        {65529,  367108, "multi-frag zero-copy",                        "tcp/mock"},
        {367109, INF,    "rendezvous zero-copy fenced write to remote", "tcp/mock"},
    }, key);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_tcp, tcp, "tcp")

class test_ucp_proto_mock_self : public test_ucp_proto_mock {
public:
    test_ucp_proto_mock_self()
    {
        mock_transport("self");
    }

    virtual void init() override
    {
        add_mock_iface();
        test_ucp_proto_mock::init();
    }
};

UCS_TEST_P(test_ucp_proto_mock_self, rkey_ptr)
{
    ucp_proto_select_key_t key = any_key();
    key.param.op_id_flags      = UCP_OP_ID_AM_SEND;
    key.param.op_attr          = 0;

    check_ep_config(sender(), {
        {0,    2284, "short",                                     "self/mock"},
        {2285, INF,  "rendezvous copy from mapped remote memory", "self/mock"},
    }, key);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_self, self, "self")

class test_ucp_proto_mock_gpu : public test_ucp_proto_mock {
public:
    test_ucp_proto_mock_gpu()
    {
        mock_transport("rc_mlx5");
    }

    virtual void init() override
    {
        add_mock_iface("mock", [](uct_iface_attr_t &iface_attr) {
            iface_attr.cap.am.max_short = 2000;
            iface_attr.bandwidth.shared = 28e9;
            iface_attr.latency.c        = 600e-9;
            iface_attr.latency.m        = 1e-9;
        });
        test_ucp_proto_mock::init();
    }
};

UCS_TEST_P(test_ucp_proto_mock_gpu, cuda_managed_ppln_host_frag,
           "RNDV_FRAG_MEM_TYPES=host", "IB_NUM_PATHS?=1", "MAX_RNDV_LANES=1")
{
    send_recv_am(1024, UCS_MEMORY_TYPE_CUDA_MANAGED);

    ucp_proto_select_key_t key = any_key();
    key.param.op_id_flags      = UCP_OP_ID_AM_SEND;
    key.param.op_attr          = 0;
    key.param.mem_type         = UCS_MEMORY_TYPE_CUDA_MANAGED;

    check_ep_config(sender(), {
        {0, 0,    "short",   "rc_mlx5/mock"},
        {1, 8246, "copy-in", "rc_mlx5/mock"},
        {8247, 512 * UCS_KBYTE,
         "rendezvous cuda_copy, fenced write to remote, frag host, cuda_copy, frag host",
         "rc_mlx5/mock"},
        {(512 * UCS_KBYTE) + 1, INF,
         "rendezvous pipeline cuda_copy, fenced write to remote, frag host, cuda_copy, frag host",
         "rc_mlx5/mock"},
        }, key);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_gpu, rcx_gpu,
                              "rc_x,cuda,rocm")

class test_ucp_proto_mock_mtype_sys_dev : public test_ucp_proto_mock {
public:
    test_ucp_proto_mock_mtype_sys_dev() :
        m_user_sys_dev(UCS_SYS_DEVICE_ID_UNKNOWN),
        m_transfer_sys_dev(UCS_SYS_DEVICE_ID_UNKNOWN),
        m_topo_state(nullptr)
    {
        mock_transport("rc_mlx5");
    }

    virtual void init() override
    {
        auto iface_attr_func = [](uct_iface_attr_t &iface_attr) {
            iface_attr.cap.am.max_short = 2000;
            iface_attr.bandwidth.shared = 28e9;
            iface_attr.latency.c        = 600e-9;
            iface_attr.latency.m        = 1e-9;
        };

        if (!mem_buffer::is_mem_type_supported(UCS_MEMORY_TYPE_CUDA_MANAGED)) {
            UCS_TEST_SKIP_R("CUDA managed memory is unavailable");
        }

        m_topo_state = ucs_topo_extract_state();
        ASSERT_NE(nullptr, m_topo_state);

        try {
            add_mock_iface_on_real_device("mock", iface_attr_func);
            test_ucp_proto_mock::init();
        } catch (...) {
            cleanup();
            throw;
        }
    }

    virtual void post_ucp_init() override
    {
        setup_fake_sibling_topology();
    }

    virtual void cleanup() override
    {
        test_ucp_proto_mock::cleanup();
        if (m_topo_state != nullptr) {
            ucs_topo_restore_state(m_topo_state);
            m_topo_state = nullptr;
            ucs_sys_topo_reset_provider();
        }

        m_user_sys_dev     = UCS_SYS_DEVICE_ID_UNKNOWN;
        m_transfer_sys_dev = UCS_SYS_DEVICE_ID_UNKNOWN;
    }

protected:
    void
    check_mtype_uses_host_frag(ucp_operation_id_t op_id, const char *proto_name)
    {
        static constexpr size_t msg_size = UCS_KBYTE;
        uint8_t remote                   = 0;
        ucp_worker_h worker              = sender().worker();

        if (worker->mem_type_ep[UCS_MEMORY_TYPE_CUDA_MANAGED] == NULL) {
            UCS_TEST_SKIP_R("CUDA managed memory type endpoint is unavailable");
        }

        auto memh        = mem_map(receiver(), &remote, sizeof(remote));
        auto rkey_packed = rkey_pack(receiver(), memh);
        auto rkey        = rkey_unpack(sender().ep(), rkey_packed);
        ucp_worker_cfg_index_t ep_cfg_index = ep_config_index(sender());
        ucp_rkey_config_t *rkey_config =
                ucp_worker_rkey_config(worker, rkey->cfg_index);
        ucp_memory_info_t mem_info;
        ucp_proto_select_param_t select_param;
        const ucp_proto_select_elem_t *select_elem;
        const ucp_proto_threshold_elem_t *threshold;
        ucp_proto_query_attr_t attr;

        ASSERT_FALSE(ucs_topo_is_reachable(m_transfer_sys_dev, m_user_sys_dev));

        mem_info.type    = UCS_MEMORY_TYPE_CUDA_MANAGED;
        mem_info.sys_dev = m_user_sys_dev;
        mem_info.flags   = UCS_MEM_FLAG_REGISTRABLE;
        ucp_proto_select_param_init(&select_param, op_id, 0, 0,
                                    UCP_DATATYPE_CONTIG, &mem_info, 1);
        select_elem = ucp_proto_select_lookup_slow(worker,
                                                   &rkey_config->proto_select,
                                                   1, ep_cfg_index,
                                                   rkey->cfg_index,
                                                   &select_param);
        ASSERT_NE(nullptr, select_elem);

        threshold = ucp_proto_thresholds_search_slow(select_elem->thresholds,
                                                     msg_size);
        ASSERT_STREQ(proto_name, threshold->proto_config.proto->name);
        if (op_id == UCP_OP_ID_RNDV_RECV) {
            const auto *rpriv = static_cast<const ucp_proto_rndv_bulk_priv_t*>(
                    threshold->proto_config.priv);
            EXPECT_EQ(UCS_MEMORY_TYPE_HOST, rpriv->frag_mem_type);
            EXPECT_EQ(UCS_SYS_DEVICE_ID_UNKNOWN, rpriv->frag_sys_dev);
        }

        ucp_proto_config_query(worker, &threshold->proto_config, msg_size,
                               &attr);
        EXPECT_STREQ("rc_mlx5/mock", attr.config);
    }

    ucs_sys_device_t m_user_sys_dev;
    ucs_sys_device_t m_transfer_sys_dev;

private:
    void setup_fake_sibling_topology()
    {
        static constexpr uintptr_t fake_sibling_value  = 0x11685001;
        static constexpr uintptr_t fake_dma_value      = 0x11685002;
        static constexpr uintptr_t fake_user_value     = 0x11685003;
        static constexpr uintptr_t fake_transfer_value = 0x11685004;
        ucs_sys_device_t dma_sys_dev, sibling_sys_dev, transfer_sys_dev;
        ucs_sys_bus_id_t cuda_bus_id, transfer_bus_id;
        ucp_memory_info_t cuda_mem_info;

        /* CUDA managed memory is host-preferred on some systems and therefore
         * has no device identity. Use a real CUDA allocation to discover the
         * GPU BDF, then create a distinct alias so the test does not modify the
         * topology state of the real GPU. */
        mem_buffer cuda_buffer(1, UCS_MEMORY_TYPE_CUDA);
        ucp_memory_detect(sender().ucph(), cuda_buffer.ptr(),
                          cuda_buffer.size(), &cuda_mem_info);
        ASSERT_EQ(UCS_MEMORY_TYPE_CUDA, cuda_mem_info.type);
        ASSERT_NE(UCS_SYS_DEVICE_ID_UNKNOWN, cuda_mem_info.sys_dev);
        ASSERT_UCS_OK(ucs_topo_get_device_bus_id(cuda_mem_info.sys_dev,
                                                 &cuda_bus_id));

        ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id_and_user_value(
                &cuda_bus_id, fake_sibling_value, &sibling_sys_dev));
        ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id_and_user_value(
                &cuda_bus_id, fake_dma_value, &dma_sys_dev));
        ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id_and_user_value(
                &cuda_bus_id, fake_user_value, &m_user_sys_dev));
        ASSERT_UCS_OK(ucs_topo_sys_device_set_name(sibling_sys_dev,
                                                   "fake_sibling_nic", 10));
        ASSERT_UCS_OK(ucs_topo_sys_device_set_name(dma_sys_dev,
                                                   "fake_sibling_dma", 10));
        ASSERT_UCS_OK(ucs_topo_sys_device_set_name(m_user_sys_dev,
                                                   "fake_user_acc", 10));
        ASSERT_UCS_OK(ucs_topo_sys_device_enable_aux_path(m_user_sys_dev));
        ASSERT_UCS_OK(ucs_topo_sys_device_set_sys_dev_aux(sibling_sys_dev,
                                                          dma_sys_dev));
        ASSERT_TRUE(ucs_topo_is_sibling(sibling_sys_dev, m_user_sys_dev));

        /* Use an alias of a real transport device as the non-sibling mock NIC.
         * This keeps all topology entries resolvable through sysfs. */
        for (ucs_sys_device_t sys_dev : real_sys_devices()) {
            ASSERT_UCS_OK(
                    ucs_topo_get_device_bus_id(sys_dev, &transfer_bus_id));
            ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id_and_user_value(
                    &transfer_bus_id, fake_transfer_value, &transfer_sys_dev));
            ASSERT_UCS_OK(ucs_topo_sys_device_set_name(transfer_sys_dev,
                                                       "fake_transfer_nic",
                                                       10));
            m_transfer_sys_dev = transfer_sys_dev;
            ASSERT_UCS_OK(
                    ucs_topo_sys_device_set_sys_dev_aux(transfer_sys_dev,
                                                        transfer_sys_dev));

            if (!ucs_topo_is_reachable(transfer_sys_dev, m_user_sys_dev)) {
                break;
            }

            /* This candidate shares the user's PCIe bridge. Demote it before
             * trying another BDF, then restore the intended sibling. */
            ASSERT_UCS_OK(
                    ucs_topo_sys_device_enable_aux_path(transfer_sys_dev));
            m_transfer_sys_dev = UCS_SYS_DEVICE_ID_UNKNOWN;
            ASSERT_UCS_OK(ucs_topo_sys_device_set_sys_dev_aux(sibling_sys_dev,
                                                              dma_sys_dev));
        }

        if (m_transfer_sys_dev == UCS_SYS_DEVICE_ID_UNKNOWN) {
            UCS_TEST_SKIP_R("no real NIC BDF outside the fake sibling path");
        }

        for (ucs::ptr_vector<entity>::const_iterator iter = entities().begin();
             iter != entities().end(); ++iter) {
            set_mock_sys_dev((*iter)->ucph(), "mock", m_transfer_sys_dev);
        }

        ASSERT_FALSE(ucs_topo_is_reachable(m_transfer_sys_dev, m_user_sys_dev));
    }

    ucs_global_state_t *m_topo_state;
};

UCS_TEST_P(test_ucp_proto_mock_mtype_sys_dev, get_host_frag_non_sibling,
           "RNDV_SCHEME=get_ppln", "RNDV_THRESH=1", "RNDV_FRAG_MEM_TYPES=host",
           "RNDV_FRAG_SIZE=host:8K", "IB_NUM_PATHS?=1", "MAX_RNDV_LANES=1")
{
    check_mtype_uses_host_frag(UCP_OP_ID_RNDV_RECV, "rndv/get/mtype");
}

UCS_TEST_P(test_ucp_proto_mock_mtype_sys_dev, put_host_frag_non_sibling,
           "RNDV_SCHEME=put_ppln", "RNDV_THRESH=1", "RNDV_FRAG_MEM_TYPES=host",
           "RNDV_FRAG_SIZE=host:8K", "IB_NUM_PATHS?=1", "MAX_RNDV_LANES=1")
{
    check_mtype_uses_host_frag(UCP_OP_ID_RNDV_SEND, "rndv/put/mtype");
}

/* A wire-packed rkey sys_dev belongs to the peer's topology namespace. Model
 * a numeric collision with our unreachable fake GPU alias and verify that the
 * nested remote selection uses the namespace-safe local device instead. */
UCS_TEST_P(test_ucp_proto_mock_mtype_sys_dev,
           put_zcopy_remote_sys_dev_namespace, "RNDV_SCHEME=put_zcopy",
           "IB_NUM_PATHS?=1", "MAX_RNDV_LANES=1")
{
    static constexpr size_t select_size = UCS_MBYTE;
    uint8_t remote                      = 0;
    ucp_worker_h worker                 = sender().worker();

    auto memh        = mem_map(receiver(), &remote, sizeof(remote));
    auto rkey_packed = rkey_pack(receiver(), memh);
    auto rkey        = rkey_unpack(sender().ep(), rkey_packed);

    ucp_worker_cfg_index_t ep_cfg_index = ep_config_index(sender());
    const ucp_rkey_config_t *base_rkey_config =
            ucp_worker_rkey_config(worker, rkey->cfg_index);
    const ucp_ep_config_t *ep_config      = ucp_worker_ep_config(worker,
                                                                 ep_cfg_index);
    ucp_rkey_config_key_t rkey_config_key = base_rkey_config->key;
    ucs_sys_dev_distance_t lanes_distance[UCP_MAX_LANES];
    ucp_worker_cfg_index_t rkey_cfg_index;
    ucp_rkey_config_t *rkey_config;
    ucp_memory_info_t mem_info;
    ucp_proto_select_param_t select_param;
    const ucp_proto_select_elem_t *select_elem;
    const ucp_proto_threshold_elem_t *threshold;
    const ucp_proto_rndv_ctrl_priv_t *rpriv;

    ASSERT_EQ(UCS_SYS_DEVICE_ID_UNKNOWN, rkey_config_key.sys_dev);
    memcpy(lanes_distance, base_rkey_config->lanes_distance,
           ep_config->key.num_lanes * sizeof(lanes_distance[0]));

    rkey_config_key.sys_dev = m_user_sys_dev;
    ASSERT_UCS_OK(ucp_worker_rkey_config_get(worker, &rkey_config_key,
                                             lanes_distance, &rkey_cfg_index));

    mem_info.type    = UCS_MEMORY_TYPE_HOST;
    mem_info.sys_dev = m_transfer_sys_dev;
    mem_info.flags   = UCS_MEM_FLAG_REGISTRABLE;
    ucp_proto_select_param_init(&select_param, UCP_OP_ID_RNDV_RECV, 0, 0,
                                UCP_DATATYPE_CONTIG, &mem_info, 1);

    rkey_config = ucp_worker_rkey_config(worker, rkey_cfg_index);
    select_elem = ucp_proto_select_lookup_slow(worker,
                                               &rkey_config->proto_select, 1,
                                               ep_cfg_index, rkey_cfg_index,
                                               &select_param);
    ASSERT_NE(nullptr, select_elem);

    threshold = ucp_proto_thresholds_search_slow(select_elem->thresholds,
                                                 select_size);
    ASSERT_STREQ("rndv/rtr", threshold->proto_config.proto->name);
    rpriv = static_cast<const ucp_proto_rndv_ctrl_priv_t*>(
            threshold->proto_config.priv);

    EXPECT_EQ(m_transfer_sys_dev,
              rpriv->remote_proto_config.select_param.sys_dev);
    EXPECT_STREQ("rndv/put/zcopy", rpriv->remote_proto_config.proto->name);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_mtype_sys_dev, rcx_gpu,
                              "rc_x,cuda,rocm")

class test_ucp_proto_mock_cuda_ipc : public test_ucp_proto_mock {
public:
    test_ucp_proto_mock_cuda_ipc()
    {
        if (has_transport("rc_x")) {
            mock_transport("rc_mlx5");
        }
    }

    virtual void init() override
    {
        if (!mem_buffer::is_mem_type_supported(UCS_MEMORY_TYPE_CUDA)) {
            UCS_TEST_SKIP_R("CUDA memory is not supported");
        }

        if (!has_transport("rc_x")) {
            UCS_TEST_SKIP_R("rc_mlx5 transport is not supported");
        }

        /* Keep protocol selection independent of NVLink probing. */
        modify_config("CUDA_IPC_ENABLE_GET_ZCOPY", "on", SETENV_IF_NOT_EXIST);

        add_mock_iface("mock", [](uct_iface_attr_t &iface_attr) {
            iface_attr.cap.am.max_short  = 208;
            iface_attr.cap.put.max_short = 2048;
            iface_attr.bandwidth.shared  = 28e9;
            iface_attr.latency.c         = 500e-9;
            iface_attr.latency.m         = 1e-9;
        });
        test_ucp_proto_mock::init();
    }

    virtual void post_ucp_init() override
    {
        mock_cuda_ipc_remote_pid(sender().worker());
        mock_cuda_ipc_remote_pid(receiver().worker());
    }

protected:
    /* Return the memory domain index of the cuda_ipc lane, or
     * UCP_NULL_RESOURCE if no such lane was selected. */
    ucp_md_index_t cuda_ipc_md_index()
    {
        ucp_context_h context         = sender().ucph();
        const ucp_ep_config_t *config = ucp_ep_config(sender().ep());

        for (auto lane = 0; lane < config->key.num_lanes; ++lane) {
            const ucp_rsc_index_t rsc_index = config->key.lanes[lane].rsc_index;
            if ((rsc_index != UCP_NULL_RESOURCE) &&
                (std::string(context->tl_rscs[rsc_index].tl_rsc.tl_name) ==
                 "cuda_ipc")) {
                return context->tl_rscs[rsc_index].md_index;
            }
        }

        return UCP_NULL_RESOURCE;
    }

    /* Return the protocols selected for every message size range to receive
     * rendezvous data into a CUDA buffer from the given remote key config */
    proto_select_data_vec_t
    rndv_recv_select_data(ucp_worker_cfg_index_t rkey_cfg_index)
    {
        ucp_worker_h worker        = sender().worker();
        ucp_memory_info_t mem_info = {UCS_MEMORY_TYPE_CUDA,
                                      UCS_SYS_DEVICE_ID_UNKNOWN,
                                      UCS_MEM_FLAG_REGISTRABLE};
        proto_select_data_vec_t data_vec;
        ucp_proto_select_param_t select_param;
        ucp_proto_select_elem_t *select_elem;
        ucp_proto_query_attr_t attr;
        size_t range_start;

        ucp_proto_select_param_init(&select_param, UCP_OP_ID_RNDV_RECV, 0, 0,
                                    UCP_DATATYPE_CONTIG, &mem_info, 1);
        select_elem = ucp_proto_select_lookup_slow(
                worker,
                &ucp_worker_rkey_config(worker, rkey_cfg_index)->proto_select,
                1, ep_config_index(sender()), rkey_cfg_index, &select_param);
        if (select_elem == nullptr) {
            ADD_FAILURE() << "rendezvous receive protocols were not selected";
            return data_vec;
        }

        range_start = 0;
        while (ucp_proto_select_elem_query(worker, select_elem, range_start,
                                           &attr)) {
            data_vec.emplace_back(range_start, attr);
            if (attr.max_msg_length == SIZE_MAX) {
                break;
            }

            range_start = attr.max_msg_length + 1;
        }

        if (data_vec.empty() || (data_vec.back().range_end != SIZE_MAX)) {
            ADD_FAILURE() << "protocols are not selected for all message sizes";
            dump_select_info(sender(), select_param, *select_elem,
                             rkey_cfg_index);
        }

        return data_vec;
    }

    static bool uses_cuda_ipc(const proto_select_data_vec_t &data_vec)
    {
        return std::any_of(data_vec.begin(), data_vec.end(),
                           [](const proto_select_data &data) {
                               return data.config.find("cuda_ipc") !=
                                      std::string::npos;
                           });
    }

    /* Return the protocols selected to receive rendezvous data into a CUDA
     * buffer, for a remote key like the one of a CUDA buffer whose cuda_ipc
     * rkey could not be unpacked. If peer_unreachable is true, the unpack
     * failed because the devices cannot access each other at all, otherwise
     * because of the remote buffer only (e.g. it has no IPC handle). */
    proto_select_data_vec_t rndv_recv_select_data_unreachable(
            bool peer_unreachable)
    {
        ucp_worker_h worker = sender().worker();
        ucp_worker_cfg_index_t rkey_cfg_index, unreachable_cfg_index;
        ucp_rkey_config_key_t rkey_config_key;
        proto_select_data_vec_t data_vec;
        ucp_rkey_config_t *rkey_config;
        ucp_md_index_t md_index;

        md_index = cuda_ipc_md_index();
        if (md_index == UCP_NULL_RESOURCE) {
            ADD_FAILURE() << "no cuda_ipc lane";
            return data_vec;
        }

        rkey_cfg_index = send_recv_rma(UCS_MBYTE, UCP_OP_ID_PUT,
                                       UCS_MEMORY_TYPE_CUDA);
        if (rkey_cfg_index == UCP_WORKER_CFG_INDEX_NULL) {
            ADD_FAILURE() << "no remote key configuration";
            return data_vec;
        }

        rkey_config = ucp_worker_rkey_config(worker, rkey_cfg_index);
        EXPECT_TRUE(rkey_config->key.md_map & UCS_BIT(md_index));
        data_vec = rndv_recv_select_data(rkey_cfg_index);
        EXPECT_TRUE(uses_cuda_ipc(data_vec))
                << ::testing::PrintToString(data_vec);

        /* Same remote key, but cuda_ipc rkey unpack failed */
        rkey_config_key                     = rkey_config->key;
        rkey_config_key.md_map             &= ~UCS_BIT(md_index);
        rkey_config_key.unreachable_md_map |= UCS_BIT(md_index);
        if (peer_unreachable) {
            rkey_config_key.flags |= UCP_RKEY_CONFIG_FLAG_PEER_UNREACHABLE;
        }

        EXPECT_UCS_OK(ucp_worker_rkey_config_get(worker, &rkey_config_key,
                                                 rkey_config->lanes_distance,
                                                 &unreachable_cfg_index));
        return rndv_recv_select_data(unreachable_cfg_index);
    }
};

UCS_TEST_P(test_ucp_proto_mock_cuda_ipc, put, "ZCOPY_THRESH=1")
{
    test_cuda_rma(UCP_OP_ID_PUT, {
        {1, INF, "zero-copy", "cuda_ipc/cuda"},
    });
}

UCS_TEST_P(test_ucp_proto_mock_cuda_ipc, get, "ZCOPY_THRESH=1")
{
    test_cuda_rma(UCP_OP_ID_GET, {
        {1, INF, "zero-copy", "cuda_ipc/cuda"},
    });
}

/*
 * When cuda_ipc rkey unpack fails because the devices cannot access each other
 * (e.g. no P2P support), the nested remote protocol estimation must not assume
 * the peer can use cuda_ipc to access the local buffer either, including the
 * staging buffers of rndv/rtr/mtype.
 */
UCS_TEST_P(test_ucp_proto_mock_cuda_ipc, rndv_recv_unreachable,
           "ZCOPY_THRESH=1")
{
    auto data_vec = rndv_recv_select_data_unreachable(true);
    EXPECT_FALSE(uses_cuda_ipc(data_vec)) << ::testing::PrintToString(data_vec);
}

/*
 * When cuda_ipc rkey unpack fails only because of the remote buffer (e.g. it
 * has no IPC handle), the peer may still access local buffers with cuda_ipc,
 * e.g. the staging buffers of rndv/rtr/mtype, which have their own handle.
 */
UCS_TEST_P(test_ucp_proto_mock_cuda_ipc, rndv_recv_unsupported_handle,
           "ZCOPY_THRESH=1")
{
    auto data_vec = rndv_recv_select_data_unreachable(false);
    EXPECT_TRUE(uses_cuda_ipc(data_vec)) << ::testing::PrintToString(data_vec);
}

UCP_INSTANTIATE_TEST_CASE_TLS_GPU_AWARE(test_ucp_proto_mock_cuda_ipc,
                                        shm_rc_ipc, "rc_x,cuda_ipc,rocm_ipc")

/*
 * cuda_ipc can copy memory from a different node only if the allocation is
 * exportable to that node. Force the endpoint to be inter-node and check that
 * the RTR protocol advertises the cuda_ipc memory domain only for buffers
 * which have UCS_MEM_FLAG_MEMTYPE_COPY_INTER_NODE.
 */
class test_ucp_proto_mock_cuda_ipc_inter_node :
        public test_ucp_proto_mock_cuda_ipc {
public:
    test_ucp_proto_mock_cuda_ipc_inter_node() :
        m_ep_config(nullptr), m_ep_config_flags(0)
    {
    }

    virtual void init() override
    {
        test_ucp_proto_mock_cuda_ipc::init();

        m_ep_config       = ucp_ep_config(sender().ep());
        m_ep_config_flags = m_ep_config->key.flags;
        m_ep_config->key.flags &= ~(UCP_EP_CONFIG_KEY_FLAG_SELF |
                                    UCP_EP_CONFIG_KEY_FLAG_INTRA_NODE);
    }

    virtual void cleanup() override
    {
        if (m_ep_config != nullptr) {
            m_ep_config->key.flags = m_ep_config_flags;
        }

        test_ucp_proto_mock_cuda_ipc::cleanup();
    }

protected:
    /* Return the memory domains which rndv/rtr would pack into the RTR message
     * for a CUDA receive buffer with the given memory flags. */
    ucp_md_map_t rtr_md_map(uint8_t mem_flags)
    {
        ucp_memory_info_t mem_info = {UCS_MEMORY_TYPE_CUDA,
                                      UCS_SYS_DEVICE_ID_UNKNOWN, mem_flags};
        ucp_proto_select_init_protocols_t *proto_init;
        ucp_proto_select_param_t select_param;
        ucp_proto_select_elem_t *select_elem;
        ucp_proto_init_elem_t *proto;

        ucp_proto_select_param_init(&select_param, UCP_OP_ID_RNDV_RECV, 0, 0,
                                    UCP_DATATYPE_CONTIG, &mem_info, 1);

        select_elem = ucp_proto_select_lookup_slow(sender().worker(),
                                                   &m_ep_config->proto_select,
                                                   1,
                                                   ep_config_index(sender()),
                                                   UCP_WORKER_CFG_INDEX_NULL,
                                                   &select_param);
        if (select_elem == nullptr) {
            ADD_FAILURE() << "rendezvous receive protocols were not selected";
            return 0;
        }

        proto_init = &select_elem->proto_init;
        ucs_array_for_each(proto, &proto_init->protocols) {
            if (std::string(ucp_proto_id_field(proto->proto_id, name)) !=
                "rndv/rtr") {
                continue;
            }

            auto rpriv = reinterpret_cast<const ucp_proto_rndv_ctrl_priv_t*>(
                    &ucs_array_elem(&proto_init->priv_buf,
                                    proto->priv_offset));
            return rpriv->md_map;
        }

        ADD_FAILURE() << "rndv/rtr protocol was not initialized";
        return 0;
    }

private:
    ucp_ep_config_t *m_ep_config;
    unsigned        m_ep_config_flags;
};

UCS_TEST_P(test_ucp_proto_mock_cuda_ipc_inter_node, rtr_md_map,
           "IB_NUM_PATHS?=1")
{
    const ucp_md_index_t md_index = cuda_ipc_md_index();

    ASSERT_NE(UCP_NULL_RESOURCE, md_index) << "no cuda_ipc lane";

    EXPECT_FALSE(rtr_md_map(UCS_MEM_FLAG_REGISTRABLE) & UCS_BIT(md_index));
    EXPECT_TRUE(rtr_md_map(UCS_MEM_FLAG_REGISTRABLE |
                           UCS_MEM_FLAG_MEMTYPE_COPY_INTER_NODE) &
                UCS_BIT(md_index));
}

UCP_INSTANTIATE_TEST_CASE_TLS_GPU_AWARE(test_ucp_proto_mock_cuda_ipc_inter_node,
                                        shm_rc_ipc, "rc_x,cuda_ipc,rocm_ipc")

class test_ucp_proto_mock_rcx_twins : public test_ucp_proto_mock {
public:
    test_ucp_proto_mock_rcx_twins()
    {
        mock_transport("rc_mlx5");
    }

    virtual void init() override
    {
        auto iface_attr_func = [](uct_iface_attr_t &iface_attr) {
            iface_attr.cap.am.max_short  = 208;
            iface_attr.cap.put.max_short = 2048;
            iface_attr.bandwidth.shared  = 28e9;
            iface_attr.latency.c         = 500e-9;
            iface_attr.latency.m         = 1e-9;
        };

        add_mock_iface("mock_0:1", iface_attr_func);
        add_mock_iface("mock_1:1", [](uct_iface_attr_t &iface_attr) {
            iface_attr.cap.am.max_short = 2000;
            iface_attr.bandwidth.shared = 24e9;
            iface_attr.latency.c        = 600e-9;
            iface_attr.latency.m        = 1e-9;
        });
        add_mock_iface("mock_2:1", iface_attr_func);
        test_ucp_proto_mock::init();
    }
};

class test_ucp_proto_mock_rcx_twins_tag : public test_ucp_proto_mock_rcx_twins {
protected:
    void check_config(const proto_select_data_vec_t &data_vec);
};

void test_ucp_proto_mock_rcx_twins_tag::check_config(
        const proto_select_data_vec_t &data_vec)
{
    ucp_proto_select_key_t key = any_key();
    key.param.op_id_flags      = UCP_OP_ID_TAG_SEND;
    key.param.op_attr          = 0;

    check_ep_config(sender(), data_vec, key);
}

UCS_TEST_P(test_ucp_proto_mock_rcx_twins_tag, use_all_net_devices,
           "IB_NUM_PATHS?=2")
{
    check_config(
            {{0, 200, "eager short", "rc_mlx5/mock_0:1/path0"},
             {201, 404, "eager copy-in copy-out", "rc_mlx5/mock_0:1/path0"},
             {405, 8246, "eager zero-copy copy-out", "rc_mlx5/mock_0:1/path0"},
             {8247, 18542, "multi-frag eager zero-copy copy-out",
              "rc_mlx5/mock_0:1/path0"},
             // SINGLE_NET_DEVICE=n [default]
             // Use two network devices with the same bandwidth in 50/50 ratio
             {18543, INF, "rendezvous zero-copy read from remote",
              "50% on rc_mlx5/mock_0:1/path0 and 50% on "
              "rc_mlx5/mock_2:1/path0"}});
}

UCS_TEST_P(test_ucp_proto_mock_rcx_twins_tag, use_single_net_device_0,
           "IB_NUM_PATHS?=2", "SINGLE_NET_DEVICE=y", "NODE_LOCAL_ID=0")
{
    check_config(
            {{0, 200, "eager short", "rc_mlx5/mock_0:1/path0"},
             {201, 404, "eager copy-in copy-out", "rc_mlx5/mock_0:1/path0"},
             {405, 8246, "eager zero-copy copy-out", "rc_mlx5/mock_0:1/path0"},
             {8247, 18542, "multi-frag eager zero-copy copy-out",
              "rc_mlx5/mock_0:1/path0"},
             // SINGLE_NET_DEVICE=y, NODE_LOCAL_ID=0
             // Use two paths of the zero network device in 50/50 ratio
             {18543, INF, "rendezvous zero-copy read from remote",
              "rc_mlx5/mock_0:1 50% on path0 and 50% on path1"}});
}

UCS_TEST_P(test_ucp_proto_mock_rcx_twins_tag, use_single_net_device_1,
           "IB_NUM_PATHS?=2", "SINGLE_NET_DEVICE=y", "NODE_LOCAL_ID=1")
{
    check_config(
            {{0, 200, "eager short", "rc_mlx5/mock_0:1/path0"},
             {201, 404, "eager copy-in copy-out", "rc_mlx5/mock_0:1/path0"},
             {405, 8246, "eager zero-copy copy-out", "rc_mlx5/mock_0:1/path0"},
             {8247, 18542, "multi-frag eager zero-copy copy-out",
              "rc_mlx5/mock_0:1/path0"},
             // SINGLE_NET_DEVICE=y, NODE_LOCAL_ID=1
             // Use two paths of the second network device in 50/50
             {18543, INF, "rendezvous zero-copy read from remote",
              "rc_mlx5/mock_2:1 50% on path0 and 50% on path1"}});
}

UCS_TEST_P(test_ucp_proto_mock_rcx_twins_tag, use_single_net_device_2,
           "IB_NUM_PATHS?=2", "SINGLE_NET_DEVICE=y", "NODE_LOCAL_ID=2")
{
    check_config(
            {{0, 200, "eager short", "rc_mlx5/mock_0:1/path0"},
             {201, 404, "eager copy-in copy-out", "rc_mlx5/mock_0:1/path0"},
             {405, 8246, "eager zero-copy copy-out", "rc_mlx5/mock_0:1/path0"},
             {8247, 18542, "multi-frag eager zero-copy copy-out",
              "rc_mlx5/mock_0:1/path0"},
             // SINGLE_NET_DEVICE=y, NODE_LOCAL_ID=2
             // Use two paths of the zero network device in 50/50 ratio
             {18543, INF, "rendezvous zero-copy read from remote",
              "rc_mlx5/mock_0:1 50% on path0 and 50% on path1"}});
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_rcx_twins_tag, rcx, "rc_x")

class test_ucp_proto_mock_rcx_twins_rndv_min :
    public test_ucp_proto_mock_rcx_twins_tag {
public:
    virtual void init() override
    {
        auto iface_attr_func = [](uct_iface_attr_t &iface_attr) {
            iface_attr.cap.am.max_short  = 208;
            iface_attr.cap.get.min_zcopy = 65;
            iface_attr.bandwidth.shared  = 28e9;
            iface_attr.latency.c         = 500e-9;
            iface_attr.latency.m         = 1e-9;
        };

        add_mock_iface("mock_0:1", iface_attr_func);
        add_mock_iface("mock_1:1", iface_attr_func);
        add_mock_iface("mock_2:1", iface_attr_func);
        test_ucp_proto_mock::init();
    }
};

UCS_TEST_P(test_ucp_proto_mock_rcx_twins_rndv_min,
           rndv_respects_lane_min_length,
           "IB_NUM_PATHS?=1", "RNDV_THRESH=1", "RNDV_SCHEME=get_zcopy",
           "MAX_RNDV_LANES=2")
{
    check_config(
            {{0, 129, "eager short", "rc_mlx5/mock_0:1"},
             {130, INF, "rendezvous zero-copy read from remote",
              "50% on rc_mlx5/mock_0:1 and 50% on rc_mlx5/mock_1:1"}});
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_rcx_twins_rndv_min, rcx,
                              "rc_x")

class test_ucp_proto_mock_rcx_twins_put : public test_ucp_proto_mock_rcx_twins {
protected:
    void check_config(const proto_select_data_vec_t &data_vec);
};

void test_ucp_proto_mock_rcx_twins_put::check_config(
        const proto_select_data_vec_t &data_vec)
{
    ucp_proto_select_key_t key = any_key();
    key.param.op_id_flags      = UCP_OP_ID_PUT;
    key.param.op_attr          = 0;

    check_rkey_config(sender(), data_vec, key, 0);
}

UCS_TEST_P(test_ucp_proto_mock_rcx_twins_put, use_single_net_device_rank_0,
           "IB_NUM_PATHS?=2", "SINGLE_NET_DEVICE=y", "NODE_LOCAL_ID=0")
{
    check_config({{0, 2048, "short", "rc_mlx5/mock_0:1/path0"},
                  {2049, INF, "zero-copy", "rc_mlx5/mock_0:1/path0"}});
}

UCS_TEST_P(test_ucp_proto_mock_rcx_twins_put, use_single_net_device_rank_1,
           "IB_NUM_PATHS?=2", "SINGLE_NET_DEVICE=y", "NODE_LOCAL_ID=1")
{
    check_config({{0, 2048, "short", "rc_mlx5/mock_0:1/path0"},
                  {2049, INF, "zero-copy", "rc_mlx5/mock_2:1/path0"}});
}

UCS_TEST_P(test_ucp_proto_mock_rcx_twins_put, use_single_net_device_rank_2,
           "IB_NUM_PATHS?=2", "SINGLE_NET_DEVICE=y", "NODE_LOCAL_ID=2")
{
    check_config({{0, 2048, "short", "rc_mlx5/mock_0:1/path0"},
                  {2049, INF, "zero-copy", "rc_mlx5/mock_0:1/path0"}});
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_rcx_twins_put, rcx, "rc_x")

class test_ucp_proto_mock_rcx_same_bdf_put : public test_ucp_proto_mock {
public:
    test_ucp_proto_mock_rcx_same_bdf_put() :
        m_low_user_value_sys_dev(UCS_SYS_DEVICE_ID_UNKNOWN),
        m_high_user_value_sys_dev(UCS_SYS_DEVICE_ID_UNKNOWN)
    {
        mock_transport("rc_mlx5");
    }

    virtual void init() override
    {
        auto iface_attr_func = [](uct_iface_attr_t &iface_attr) {
            iface_attr.cap.put.max_short = 2048;
            iface_attr.bandwidth.shared  = 28e9;
            iface_attr.latency.c         = 500e-9;
            iface_attr.latency.m         = 1e-9;
        };

        setup_same_bdf_topology();
        add_mock_iface_on_sys_device("mock_0:1", m_high_user_value_sys_dev,
                                     iface_attr_func);
        add_mock_iface_on_sys_device("mock_1:1", m_low_user_value_sys_dev,
                                     iface_attr_func);
        test_ucp_proto_mock::init();
    }

protected:
    void check_config(const proto_select_data_vec_t &data_vec)
    {
        ucp_proto_select_key_t key = any_key();
        key.param.op_id_flags      = UCP_OP_ID_PUT;
        key.param.op_attr          = 0;

        check_rkey_config(sender(), data_vec, key, 0);
    }

private:
    void setup_same_bdf_topology()
    {
        ucs_sys_bus_id_t bus_id;

        bus_id.domain   = 0xfffd;
        bus_id.bus      = 0xfd;
        bus_id.slot     = 0x1f;
        bus_id.function = 0;

        /* Do not extract/restore topology here: UCP init still probes real
         * transports, and clearing global topology can break hardware caches. */
        ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id_and_user_value(
                &bus_id, 2, &m_high_user_value_sys_dev));
        ASSERT_UCS_OK(ucs_topo_sys_device_set_name(
                m_high_user_value_sys_dev, "mock_high_user_value", 10));

        ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id_and_user_value(
                &bus_id, 1, &m_low_user_value_sys_dev));
        ASSERT_UCS_OK(ucs_topo_sys_device_set_name(
                m_low_user_value_sys_dev, "mock_low_user_value", 10));
    }

    ucs_sys_device_t m_low_user_value_sys_dev;
    ucs_sys_device_t m_high_user_value_sys_dev;
};

UCS_TEST_P(test_ucp_proto_mock_rcx_same_bdf_put,
           single_net_device_orders_same_bdf_by_user_value_0,
           "IB_NUM_PATHS?=2", "SINGLE_NET_DEVICE=y", "NODE_LOCAL_ID=0")
{
    check_config({{0, 2048, "short", "rc_mlx5/mock_0:1/path0"},
                  {2049, INF, "zero-copy", "rc_mlx5/mock_1:1/path0"}});
}

UCS_TEST_P(test_ucp_proto_mock_rcx_same_bdf_put,
           single_net_device_orders_same_bdf_by_user_value_1,
           "IB_NUM_PATHS?=2", "SINGLE_NET_DEVICE=y", "NODE_LOCAL_ID=1")
{
    check_config({{0, 2048, "short", "rc_mlx5/mock_0:1/path0"},
                  {2049, INF, "zero-copy", "rc_mlx5/mock_0:1/path0"}});
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_rcx_same_bdf_put, rcx,
                              "rc_x")

class test_ucp_proto_mock_rcx_twins_get : public test_ucp_proto_mock_rcx_twins {
protected:
    void check_config(const proto_select_data_vec_t &data_vec);
};

void test_ucp_proto_mock_rcx_twins_get::check_config(
        const proto_select_data_vec_t &data_vec)
{
    uint8_t remote   = 42;
    auto memh        = mem_map(receiver(), &remote, sizeof(remote));
    auto rkey_packed = rkey_pack(receiver(), memh);
    auto rkey        = rkey_unpack(sender().ep(), rkey_packed);

    uint8_t local = 0;
    ucp_request_param_t req_param;
    req_param.op_attr_mask = 0;
    auto status            = ucp_get_nbx(sender().ep(), &local, sizeof(local),
                                         (uint64_t)&remote, rkey, &req_param);
    request_wait(status);
    ASSERT_EQ(local, 42);

    ucp_proto_select_key_t key = any_key();
    key.param.op_id_flags      = UCP_OP_ID_GET;
    key.param.op_attr          = 0;

    check_rkey_config(sender(), data_vec, key, rkey->cfg_index);
}

UCS_TEST_P(test_ucp_proto_mock_rcx_twins_get, use_single_net_device_rank_0,
           "IB_NUM_PATHS?=2", "SINGLE_NET_DEVICE=y", "NODE_LOCAL_ID=0")
{
    check_config({{0, 624, "copy-out", "rc_mlx5/mock_0:1/path0"},
                  {625, INF, "zero-copy", "rc_mlx5/mock_0:1/path0"}});
}

UCS_TEST_P(test_ucp_proto_mock_rcx_twins_get, use_single_net_device_rank_1,
           "IB_NUM_PATHS?=2", "SINGLE_NET_DEVICE=y", "NODE_LOCAL_ID=1")
{
    check_config({{0, 624, "copy-out", "rc_mlx5/mock_2:1/path0"},
                  {625, INF, "zero-copy", "rc_mlx5/mock_2:1/path0"}});
}

UCS_TEST_P(test_ucp_proto_mock_rcx_twins_get, use_single_net_device_rank_2,
           "IB_NUM_PATHS?=2", "SINGLE_NET_DEVICE=y", "NODE_LOCAL_ID=2")
{
    check_config({{0, 624, "copy-out", "rc_mlx5/mock_0:1/path0"},
                  {625, INF, "zero-copy", "rc_mlx5/mock_0:1/path0"}});
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_rcx_twins_get, rcx, "rc_x")

class test_ucp_proto_mock_rcx_twins_get_inline_0 :
    public test_ucp_proto_mock_rcx_twins_get {
protected:
    test_ucp_proto_mock_rcx_twins_get_inline_0()
    {
        modify_config("IB_NUM_PATHS", "1", SETENV_IF_NOT_EXIST);
        modify_config("IB_TX_INLINE_RESP", "0", SETENV_IF_NOT_EXIST);
    }
};

UCS_TEST_P(test_ucp_proto_mock_rcx_twins_get_inline_0,
           multi_rail_max_min_size_one, "MAX_RMA_RAILS=2", "ZCOPY_THRESH=0")
{
    check_config({{1, INF, "zero-copy",
                   "50% on rc_mlx5/mock_0:1 and 50% on rc_mlx5/mock_2:1"}});
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_rcx_twins_get_inline_0, rcx,
                              "rc_x")

/*
 * Tests the min-distance filter and deterministic sort in
 * ucp_proto_multi_filter_single_net_device(). Sets up three mock NICs
 * with identical bandwidth (so all survive the filter's bandwidth
 * tiebreaker) and gives mock_1:1 a lower iface latency so it wins the
 * wireup AM/RMA-lane race and lands at lane[0]. This makes the
 * lane-index insertion order (mock_1:1 first) differ from the
 * deterministic bus-id sorted order [mock_0:1, mock_1:1, mock_2:1].
 *
 * Installs a "proto_mock" topology provider that gives any known sys_dev
 * pair a 100ns latency penalty unless it is one of the explicit adjacent
 * pairs with mock_1:1. This makes mock_0:1 and mock_2:1 adjacent to the
 * buffer while mock_1:1 (the buffer's own device) is "far".
 *
 * Each test asserts two ranges in the proto cache:
 *   - 0..64 (get/bcopy "copy-out"): reg_mem_info unknown, so all NICs
 *     have sys_latency=0 and survive the filter; the seed runs over
 *     the sorted set [mock_0:1, mock_1:1, mock_2:1].
 *   - 65..INF (get/zcopy "zero-copy"): reg_mem_info is filled from
 *     select_param; the filter drops mock_1:1 and the seed runs over
 *     [mock_0:1, mock_2:1].
 */
class test_ucp_proto_mock_rcx_trio_local_distance_get :
    public test_ucp_proto_mock {
public:
    test_ucp_proto_mock_rcx_trio_local_distance_get()
    {
        mock_transport("rc_mlx5");
    }

    virtual void init() override
    {
        auto iface_attr_slow = [](uct_iface_attr_t &iface_attr) {
            iface_attr.cap.am.max_short  = 208;
            iface_attr.cap.put.max_short = 2048;
            iface_attr.bandwidth.shared  = 28e9;
            iface_attr.latency.c         = 600e-9;
            iface_attr.latency.m         = 1e-9;
        };

        auto iface_attr_fast = [](uct_iface_attr_t &iface_attr) {
            iface_attr.cap.am.max_short  = 208;
            iface_attr.cap.put.max_short = 2048;
            iface_attr.bandwidth.shared  = 28e9;
            iface_attr.latency.c         = 300e-9;
            iface_attr.latency.m         = 1e-9;
        };

        add_mock_iface("mock_0:1", iface_attr_slow); /* bus 0 */
        add_mock_iface("mock_1:1", iface_attr_fast); /* bus 1, lane[0] */
        add_mock_iface("mock_2:1", iface_attr_slow); /* bus 2 */
        test_ucp_proto_mock::init();

        s_low_adjacent_sys_dev  = get_mock_sys_dev_by_name("mock_0:1");
        s_local_sys_dev         = get_mock_sys_dev_by_name("mock_1:1");
        s_high_adjacent_sys_dev = get_mock_sys_dev_by_name("mock_2:1");

        const ucs_sys_topo_ops_t topo_ops = {
            .get_distance                   = get_distance,
            .get_memory_distance            = get_memory_distance,
            .get_memory_distance_for_cpuset = get_memory_distance_for_cpuset
        };
        ASSERT_UCS_OK(ucs_sys_topo_provider_push(&topo_ops));
    }

    virtual void cleanup() override
    {
        ucs_sys_topo_provider_pop();
        s_low_adjacent_sys_dev  = UCS_SYS_DEVICE_ID_UNKNOWN;
        s_local_sys_dev         = UCS_SYS_DEVICE_ID_UNKNOWN;
        s_high_adjacent_sys_dev = UCS_SYS_DEVICE_ID_UNKNOWN;
        test_ucp_proto_mock::cleanup();
    }

protected:
    void check_get_picks(const std::string &zcopy_mock,
                         const std::string &bcopy_mock)
    {
        uint8_t remote   = 42;
        auto memh        = mem_map(receiver(), &remote, sizeof(remote));
        auto rkey_packed = rkey_pack(receiver(), memh);
        auto rkey        = rkey_unpack(sender().ep(), rkey_packed);

        uint8_t local       = 0;
        auto local_memh     = mem_map(sender(), &local, sizeof(local));
        local_memh->sys_dev = get_mock_sys_dev_by_name("mock_1:1");

        ucp_request_param_t req_param;
        req_param.op_attr_mask = UCP_OP_ATTR_FIELD_MEMH;
        req_param.memh         = local_memh;

        auto *status = ucp_get_nbx(sender().ep(), &local, sizeof(local),
                                   (uint64_t)&remote, rkey, &req_param);
        request_wait(status);
        ASSERT_EQ(local, 42);

        ucp_proto_select_key_t key = any_key();
        key.param.op_id_flags      = UCP_OP_ID_GET;
        key.param.op_attr          = 0;

        const std::string bcopy_config = "rc_mlx5/" + bcopy_mock + "/path0";
        const std::string zcopy_config = "rc_mlx5/" + zcopy_mock + "/path0";
        check_rkey_config(sender(),
                          {{0, 64, "copy-out", bcopy_config},
                           {65, INF, "zero-copy", zcopy_config}},
                          key, rkey->cfg_index);
    }

    static int is_adjacent_to_local(ucs_sys_device_t device1,
                                    ucs_sys_device_t device2)
    {
        if (device1 == s_local_sys_dev) {
            return (device2 == s_low_adjacent_sys_dev) ||
                   (device2 == s_high_adjacent_sys_dev);
        }

        if (device2 == s_local_sys_dev) {
            return (device1 == s_low_adjacent_sys_dev) ||
                   (device1 == s_high_adjacent_sys_dev);
        }

        return 0;
    }

    static ucs_status_t get_distance(ucs_sys_device_t device1,
                                     ucs_sys_device_t device2,
                                     ucs_sys_dev_distance_t *distance)
    {
        *distance = ucs_topo_default_distance;
        if ((device1 != UCS_SYS_DEVICE_ID_UNKNOWN) &&
            (device2 != UCS_SYS_DEVICE_ID_UNKNOWN) &&
            !is_adjacent_to_local(device1, device2)) {
            distance->latency = 100e-9;
        }
        return UCS_OK;
    }

    static void
    get_memory_distance(ucs_sys_device_t, ucs_sys_dev_distance_t *distance)
    {
        *distance = ucs_topo_default_distance;
    }

    static void
    get_memory_distance_for_cpuset(ucs_sys_device_t, const ucs_cpu_set_t *,
                                   ucs_sys_dev_distance_t *distance)
    {
        *distance = ucs_topo_default_distance;
    }

private:
    static ucs_sys_device_t s_low_adjacent_sys_dev;
    static ucs_sys_device_t s_local_sys_dev;
    static ucs_sys_device_t s_high_adjacent_sys_dev;
};

ucs_sys_device_t
test_ucp_proto_mock_rcx_trio_local_distance_get::s_low_adjacent_sys_dev =
        UCS_SYS_DEVICE_ID_UNKNOWN;
ucs_sys_device_t
test_ucp_proto_mock_rcx_trio_local_distance_get::s_local_sys_dev =
        UCS_SYS_DEVICE_ID_UNKNOWN;
ucs_sys_device_t
test_ucp_proto_mock_rcx_trio_local_distance_get::s_high_adjacent_sys_dev =
        UCS_SYS_DEVICE_ID_UNKNOWN;

UCS_TEST_P(test_ucp_proto_mock_rcx_trio_local_distance_get,
           single_net_dev_local_id_0_picks_lowest_adjacent_sys_dev,
           "IB_NUM_PATHS?=2", "SINGLE_NET_DEVICE=y", "NODE_LOCAL_ID=0",
           "ZCOPY_THRESH=0")
{
    /* zcopy: 0 % 2 = 0 -> mock_0:1.   bcopy: 0 % 3 = 0 -> mock_0:1. */
    check_get_picks("mock_0:1", "mock_0:1");
}

UCS_TEST_P(test_ucp_proto_mock_rcx_trio_local_distance_get,
           single_net_dev_local_id_1_picks_highest_adjacent_sys_dev,
           "IB_NUM_PATHS?=2", "SINGLE_NET_DEVICE=y", "NODE_LOCAL_ID=1",
           "ZCOPY_THRESH=0")
{
    /* zcopy: 1 % 2 = 1 -> mock_2:1.   bcopy: 1 % 3 = 1 -> mock_1:1. */
    check_get_picks("mock_2:1", "mock_1:1");
}

UCS_TEST_P(test_ucp_proto_mock_rcx_trio_local_distance_get,
           single_net_dev_local_id_2_wraps_to_lowest_adjacent_sys_dev,
           "IB_NUM_PATHS?=2", "SINGLE_NET_DEVICE=y", "NODE_LOCAL_ID=2",
           "ZCOPY_THRESH=0")
{
    /* zcopy: 2 % 2 = 0 -> mock_0:1.   bcopy: 2 % 3 = 2 -> mock_2:1. */
    check_get_picks("mock_0:1", "mock_2:1");
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_rcx_trio_local_distance_get,
                              rcx, "rc_x")

class test_ucp_proto_mock_scoped_acc_devices {
protected:
    ~test_ucp_proto_mock_scoped_acc_devices()
    {
        for (auto sys_dev : m_gpus) {
            if (sys_dev != UCS_SYS_DEVICE_ID_UNKNOWN) {
                ucs_assert_always(
                        ucs_topo_sys_device_set_class(
                                sys_dev, UCS_TOPO_DEVICE_CLASS_UNKNOWN) ==
                        UCS_OK);
            }
        }
    }

    static ucs_sys_device_t register_mock_gpu(uint8_t slot)
    {
        const ucs_sys_bus_id_t bus_id = {
            .domain   = 0xfffc,
            .bus      = 0xfc,
            .slot     = slot,
            .function = 0,
        };
        ucs_sys_device_t sys_dev      = UCS_SYS_DEVICE_ID_UNKNOWN;

        EXPECT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id, &sys_dev));
        EXPECT_UCS_OK(ucs_topo_sys_device_set_class(sys_dev,
                                                    UCS_TOPO_DEVICE_CLASS_ACC));
        return sys_dev;
    }

    ucs_sys_device_t m_gpus[3] = {
        UCS_SYS_DEVICE_ID_UNKNOWN,
        UCS_SYS_DEVICE_ID_UNKNOWN,
        UCS_SYS_DEVICE_ID_UNKNOWN,
    };
};

class test_ucp_proto_mock_rcx_gpu_nic :
    protected test_ucp_proto_mock_scoped_acc_devices,
    public test_ucp_proto_mock {
public:
    test_ucp_proto_mock_rcx_gpu_nic() :
        m_assignment(nullptr),
        m_original_assignment(nullptr),
        m_original_reg_md_map(),
        m_rkey_cfg_index(UCP_WORKER_CFG_INDEX_NULL),
        m_context_state_saved(false),
        m_absent_nic(UCS_SYS_DEVICE_ID_UNKNOWN)
    {
        mock_transport("rc_mlx5");
        modify_config("IB_NUM_PATHS", "1", SETENV_IF_NOT_EXIST);
        modify_config("MAX_RMA_RAILS", "3");
        modify_config("MAX_RNDV_LANES", "3");
    }

    virtual void init() override
    {
        for (unsigned i = 0; i < ucs_static_array_size(m_nics); ++i) {
            add_rc_device(i);
        }

        m_gpus[0]    = register_mock_gpu(0x11);
        m_gpus[1]    = register_mock_gpu(0x12);
        m_absent_nic = register_absent_nic();

        test_ucp_proto_mock::init();
    }

    virtual void cleanup() override
    {
        if (m_context_state_saved) {
            ucp_context_h context = sender().worker()->context;

            context->gpu_nic_assignment = m_original_assignment;
            memcpy(context->reg_md_map, m_original_reg_md_map,
                   sizeof(context->reg_md_map));
            for (const auto &md_flags : m_original_md_flags) {
                context->tl_mds[md_flags.first].attr.flags = md_flags.second;
            }

            if (m_assignment != nullptr) {
                ucp_gpu_nic_assignment_release(m_assignment);
                ucs_free(m_assignment);
                m_assignment = nullptr;
            }

            m_context_state_saved = false;
        }

        test_ucp_proto_mock::cleanup();
    }

protected:
    virtual void post_ucp_init() override
    {
        ucp_context_h context    = sender().worker()->context;
        ucp_md_map_t mock_md_map = 0;
        ucp_rsc_index_t rsc_index;

        for (unsigned i = 0; i < ucs_static_array_size(m_nics); ++i) {
            m_nics[i] = get_mock_sys_dev_by_name(nic_name(i));
        }

        m_original_assignment = context->gpu_nic_assignment;
        memcpy(m_original_reg_md_map, context->reg_md_map,
               sizeof(m_original_reg_md_map));
        m_context_state_saved = true;

        for (rsc_index = 0; rsc_index < context->num_tls; ++rsc_index) {
            const ucp_tl_resource_desc_t *tl_rsc = &context->tl_rscs[rsc_index];

            if ((strcmp(tl_rsc->tl_rsc.tl_name, "rc_mlx5") == 0) &&
                (endpoint_nics().count(tl_rsc->tl_rsc.sys_device) != 0)) {
                mock_md_map |= UCS_BIT(tl_rsc->md_index);
            }
        }

        EXPECT_NE(0, mock_md_map);
        context->reg_md_map[UCS_MEMORY_TYPE_CUDA] |= mock_md_map;
    }

    void install_assignment(ucs_sys_device_t gpu_sys_dev,
                            const sys_dev_set_t &assigned_nics)
    {
        install_assignment({gpu_sys_dev}, assigned_nics,
                           UCP_GPU_NIC_ASSIGNMENT_MODE_FLIP);
    }

    /* Build the assignment of a single topology group */
    void install_assignment(const std::vector<ucs_sys_device_t> &gpus,
                            const sys_dev_set_t &nics,
                            ucp_gpu_nic_assignment_mode_t mode)
    {
        ucs_topo_groups_t groups;
        ucs_topo_group_t *group;
        ucs_topo_group_element_t *gpu;
        ucs_topo_group_element_t *nic;
        ucp_gpu_nic_assignment_t *assignment;
        ucs_status_t status;

        ASSERT_TRUE(m_context_state_saved);
        ASSERT_EQ(nullptr, m_assignment);

        ucs_array_init_dynamic(&groups);
        const ucs::handle<ucs_topo_groups_t*> groups_guard(
                &groups, ucs_topo_release_groups);
        group = ucs_array_append(&groups,
                                 FAIL() << "failed to append topology group");
        ucs_topo_init_group(group);

        for (auto gpu_sys_dev : gpus) {
            gpu = ucs_array_append(&group->gpus,
                                   FAIL() << "failed to append topology GPU");
            memset(gpu, 0, sizeof(*gpu));
            gpu->sys_devs[0]  = gpu_sys_dev;
            gpu->num_sys_devs = 1;
        }

        for (auto nic_sys_dev : nics) {
            nic = ucs_array_append(&group->nics,
                                   FAIL() << "failed to append topology NIC");
            memset(nic, 0, sizeof(*nic));
            nic->sys_devs[0]  = nic_sys_dev;
            nic->num_sys_devs = 1;
        }

        assignment = static_cast<ucp_gpu_nic_assignment_t*>(
                ucs_malloc(sizeof(*assignment), "mock gpu-nic assignment"));
        ASSERT_NE(nullptr, assignment);

        status = ucp_gpu_nic_assignment_build(&groups, mode, assignment);
        if (status != UCS_OK) {
            ucs_free(assignment);
        }

        ASSERT_UCS_OK(status);
        m_assignment                                   = assignment;
        sender().worker()->context->gpu_nic_assignment = m_assignment;
    }

    void set_nic_bandwidth(unsigned index, double bandwidth)
    {
        ASSERT_LT(index, ucs_static_array_size(m_nics));
        m_bandwidth[nic_name(index)] = bandwidth;
    }

    void set_nic_sys_dev(unsigned index, ucs_sys_device_t sys_dev)
    {
        set_mock_sys_dev(sender().ucph(), nic_name(index), sys_dev);
    }

    /* Present a mock NIC as a non-network device, e.g. shared memory */
    void set_non_net_device(unsigned index)
    {
        ASSERT_LT(index, ucs_static_array_size(m_nics));
        set_mock_dev_type(sender().ucph(), nic_name(index),
                          UCT_DEVICE_TYPE_SHM);
    }

    /* Present the memory domain of the mock NICs as one that accesses memory
     * without registering it, like tcp. All mock NICs are devices of the same
     * memory domain. */
    void set_unregistered_mock_md()
    {
        ucp_context_h context = sender().worker()->context;
        ucp_rsc_index_t rsc_index;
        ucp_md_index_t md_index;

        /* Any mock NIC leads to the shared memory domain */
        for (rsc_index = 0; rsc_index < context->num_tls; ++rsc_index) {
            if (context->tl_rscs[rsc_index].tl_rsc.sys_device == m_nics[0]) {
                break;
            }
        }

        ASSERT_LT(rsc_index, context->num_tls)
                << "no transport resource on mock NIC " << nic_name(0);
        md_index = context->tl_rscs[rsc_index].md_index;
        m_original_md_flags.emplace_back(md_index,
                                         context->tl_mds[md_index].attr.flags);

        /* Without a memory handle requirement, zero-copy lanes only need
         * access to the memory type, which the IB memory domain has for host
         * memory */
        context->tl_mds[md_index].attr.flags &= ~UCT_MD_FLAG_NEED_MEMH;
        /* The memory domain registers no memory type */
        for (auto &reg_md_map : context->reg_md_map) {
            reg_md_map &= ~UCS_BIT(md_index);
        }
    }

    const ucs_sys_device_bitmap_t *
    resolve_assignment(ucs_memory_type_t mem_type, ucs_sys_device_t sys_dev,
                       ucs_memory_type_t reg_mem_type,
                       ucs_sys_device_t reg_mem_sys_dev,
                       ucp_lane_type_t lane_type = UCP_LANE_TYPE_RMA_BW)
    {
        const ucp_proto_select_key_t select_key       = make_select_key(
                UCP_OP_ID_PUT, mem_type, UCP_DATATYPE_CONTIG, sys_dev, 1);
        ucp_proto_multi_init_params_t params          = {};
        ucp_proto_common_init_params_t *common_params = &params.super;
        ucp_proto_init_params_t *init_params          = &common_params->super;
        ucs_sys_device_t owner_sys_dev;

        init_params->worker                 = sender().worker();
        init_params->select_param           = &select_key.param;
        common_params->reg_mem_info.type    = reg_mem_type;
        common_params->reg_mem_info.sys_dev = reg_mem_sys_dev;
        params.first.lane_type              = lane_type;
        params.middle.lane_type             = lane_type;

        owner_sys_dev = ucp_proto_multi_get_owner_sys_dev(&params);
        return ucp_proto_multi_get_assigned_nic_bitmap(&params, owner_sys_dev);
    }

    ucp_proto_query_attr_t
    query_protocol_candidate(ucp_operation_id_t op_id,
                             ucs_memory_type_t mem_type,
                             ucp_dt_class_t dt_class, ucs_sys_device_t sys_dev,
                             uint8_t sg_count, const char *protocol_name,
                             uint8_t op_flags = 0)
    {
        const ucp_proto_select_key_t select_key    = make_select_key(
                op_id, mem_type, dt_class, sys_dev, sg_count, op_flags);
        const ucp_proto_select_elem_t *select_elem = select_direct(
                select_key.param);
        const ucp_proto_init_elem_t *init_elem =
                find_protocol_candidate(select_elem, protocol_name);
        ucp_proto_query_attr_t attr = {};

        if (init_elem == nullptr) {
            ADD_FAILURE() << protocol_name << " candidate not found";
            return attr;
        }

        const ucp_proto_query_params_t query_params = {
            .proto         = ucp_protocols[init_elem->proto_id],
            .priv          = &ucs_array_elem(&select_elem->proto_init.priv_buf,
                                    init_elem->priv_offset),
            .worker        = sender().worker(),
            .select_param  = &select_key.param,
            .ep_config_key = &ucp_worker_ep_config(sender().worker(),
                                                   test_cfg_index())
                                      ->key,
            .msg_length    = UCS_MBYTE
        };

        query_params.proto->query(&query_params, &attr);
        return attr;
    }

    void expect_protocol_lanes(ucp_operation_id_t op_id,
                               ucs_memory_type_t mem_type,
                               ucp_dt_class_t dt_class,
                               ucs_sys_device_t sys_dev, uint8_t sg_count,
                               const char *protocol_name, unsigned expected)
    {
        const ucp_proto_query_attr_t attr = query_protocol_candidate(
                op_id, mem_type, dt_class, sys_dev, sg_count, protocol_name);

        EXPECT_EQ(expected, ucs_popcount(attr.lane_map)) << protocol_name;
    }

    bool
    has_protocol_candidate(ucp_operation_id_t op_id, ucs_memory_type_t mem_type,
                           ucp_dt_class_t dt_class, ucs_sys_device_t sys_dev,
                           uint8_t sg_count, const char *protocol_name)
    {
        const ucp_proto_select_key_t select_key =
                make_select_key(op_id, mem_type, dt_class, sys_dev, sg_count);

        return find_protocol_candidate(select_direct(select_key.param),
                                       protocol_name) != nullptr;
    }

    void
    expect_direct_candidates(ucs_sys_device_t sys_dev,
                             const sys_dev_set_t &expected_nics,
                             ucs_memory_type_t mem_type = UCS_MEMORY_TYPE_CUDA)
    {
        const ucp_operation_id_t op_ids[] = {UCP_OP_ID_PUT, UCP_OP_ID_GET};

        for (auto op_id : op_ids) {
            const char *name = direct_protocol_name(op_id);
            if (expected_nics.empty()) {
                EXPECT_FALSE(has_protocol_candidate(op_id, mem_type,
                                                    UCP_DATATYPE_CONTIG,
                                                    sys_dev, 1, name));
            } else {
                expect_protocol_candidates(op_id, mem_type, UCP_DATATYPE_CONTIG,
                                           sys_dev, 1, name, expected_nics);
            }
        }
    }

    void expect_protocol_candidates(ucp_operation_id_t op_id,
                                    ucs_memory_type_t mem_type,
                                    ucp_dt_class_t dt_class,
                                    ucs_sys_device_t sys_dev, uint8_t sg_count,
                                    const char *protocol_name,
                                    const sys_dev_set_t &expected_nics,
                                    uint8_t op_flags = 0)
    {
        const ucp_proto_query_attr_t attr =
                query_protocol_candidate(op_id, mem_type, dt_class, sys_dev,
                                         sg_count, protocol_name, op_flags);

        EXPECT_EQ(expected_nics, lane_map_sys_devs(attr.lane_map))
                << protocol_name;
    }

    void expect_mtype_candidates(ucs_memory_type_t mem_type,
                                 ucs_sys_device_t sys_dev,
                                 const sys_dev_set_t &expected_nics)
    {
        const uint8_t op_flags = UCP_PROTO_SELECT_OP_FLAG_PPLN_FRAG;

        expect_protocol_candidates(UCP_OP_ID_RNDV_RECV, mem_type,
                                   UCP_DATATYPE_CONTIG, sys_dev, 1,
                                   "rndv/get/mtype", expected_nics, op_flags);
        expect_protocol_candidates(UCP_OP_ID_RNDV_SEND, mem_type,
                                   UCP_DATATYPE_CONTIG, sys_dev, 1,
                                   "rndv/put/mtype", expected_nics, op_flags);
    }

    ucs_sys_device_t local_cuda_staging_sys_dev()
    {
        ucp_memory_info_t mem_info = ucp_mem_info_unknown;
        ucp_md_index_t md_index;

        EXPECT_UCS_OK(ucp_mm_get_alloc_md_index(sender().ucph(),
                                                UCS_MEMORY_TYPE_CUDA,
                                                UCS_SYS_DEVICE_ID_UNKNOWN,
                                                &md_index, &mem_info));
        return mem_info.sys_dev;
    }

    sys_dev_set_t endpoint_nics() const
    {
        return {m_nics[0], m_nics[1], m_nics[2]};
    }

    ucs_sys_device_t mapped_gpu() const
    {
        return m_gpus[0];
    }

    ucs_sys_device_t unmapped_gpu() const
    {
        return m_gpus[1];
    }

    ucs_sys_device_t nic(unsigned index) const
    {
        if (index >= ucs_static_array_size(m_nics)) {
            ADD_FAILURE() << "NIC index " << index << " is out of range";
            return UCS_SYS_DEVICE_ID_UNKNOWN;
        }

        return m_nics[index];
    }

    ucs_sys_device_t absent_nic() const
    {
        return m_absent_nic;
    }

    ucp_gpu_nic_assignment_t *assignment() const
    {
        return m_assignment;
    }

    void set_failed_lanes(std::initializer_list<unsigned> failed)
    {
        auto ep              = sender().ep();
        auto key             = ucp_ep_config(ep)->key;
        const unsigned flags = ucp_ep_err_mode_init_flags(
                UCP_ERR_HANDLING_MODE_FAILOVER);

        ucp_ep_config_key_set_err_mode(&key, flags);
        for (unsigned index : failed) {
            const auto name = nic_name(index);

            for (ucp_lane_index_t lane = 0; lane < key.num_lanes; ++lane) {
                if (name == ucp_ep_get_tl_rsc(ep, lane)->dev_name) {
                    key.lanes[lane].lane_types |= UCS_BIT(UCP_LANE_TYPE_FAILED);
                }
            }
        }

        ASSERT_UCS_OK(ucp_worker_get_ep_config(ep->worker, &key, flags,
                                               &m_test_cfg_index));
    }

private:
    ucp_worker_cfg_index_t m_test_cfg_index = UCP_WORKER_CFG_INDEX_NULL;

    ucp_worker_cfg_index_t test_cfg_index()
    {
        return (m_test_cfg_index == UCP_WORKER_CFG_INDEX_NULL) ?
                       ep_config_index(sender()) :
                       m_test_cfg_index;
    }

    static std::string nic_name(unsigned index)
    {
        return std::string("mock_") + std::to_string(index) + ":1";
    }

    static const char *direct_protocol_name(ucp_operation_id_t op_id)
    {
        return (op_id == UCP_OP_ID_PUT) ? "put/offload/zcopy" : "get/zcopy";
    }

    void add_rc_device(unsigned index)
    {
        const std::string dev_name = nic_name(index);

        m_bandwidth[dev_name] = 20e9;
        add_mock_iface(
                dev_name,
                [this, dev_name](uct_iface_attr_t &iface_attr) {
                    iface_attr.cap.am.max_short    = 208;
                    iface_attr.cap.put.min_zcopy   = 0;
                    iface_attr.cap.put.max_zcopy   = UCS_MBYTE;
                    iface_attr.cap.put.max_iov     = 1;
                    iface_attr.cap.get.max_zcopy   = UCS_MBYTE;
                    iface_attr.cap.get.max_iov     = 1;
                    iface_attr.bandwidth.dedicated = 0;
                    iface_attr.bandwidth.shared    = m_bandwidth.at(dev_name);
                    iface_attr.latency.c           = 500e-9;
                    iface_attr.latency.m           = 0;
                },
                [this, dev_name](uct_perf_attr_t &perf_attr) {
                    perf_attr.bandwidth.shared = m_bandwidth.at(dev_name);
                    perf_attr.path_bandwidth   = perf_attr.bandwidth;
                });
    }

    static ucs_sys_device_t register_absent_nic()
    {
        const ucs_sys_bus_id_t bus_id = {
            .domain   = 0xfffb,
            .bus      = 0xfb,
            .slot     = 0x1f,
            .function = 0,
        };
        ucs_sys_device_t sys_dev      = UCS_SYS_DEVICE_ID_UNKNOWN;

        EXPECT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id, &sys_dev));
        return sys_dev;
    }

    ucp_worker_cfg_index_t rkey_config_index()
    {
        uint8_t remote = 0;

        if (m_rkey_cfg_index == UCP_WORKER_CFG_INDEX_NULL) {
            auto memh        = mem_map(receiver(), &remote, sizeof(remote));
            auto rkey_packed = rkey_pack(receiver(), memh);
            auto rkey        = rkey_unpack(sender().ep(), rkey_packed);

            m_rkey_cfg_index = rkey->cfg_index;
        }

        return m_rkey_cfg_index;
    }

    static ucp_proto_select_key_t
    make_select_key(ucp_operation_id_t op_id, ucs_memory_type_t mem_type,
                    ucp_dt_class_t dt_class, ucs_sys_device_t sys_dev,
                    uint8_t sg_count, uint8_t op_flags = 0)
    {
        const ucp_memory_info_t mem_info  = {
            .type    = static_cast<uint8_t>(mem_type),
            .sys_dev = sys_dev,
            .flags   = UCS_MEM_FLAG_REGISTRABLE
        };
        ucp_proto_select_key_t select_key = {};

        ucp_proto_select_param_init(&select_key.param, op_id, 0, op_flags,
                                    dt_class, &mem_info, sg_count);
        return select_key;
    }

    const ucp_proto_select_elem_t *
    select_direct(const ucp_proto_select_param_t &select_param)
    {
        const ucp_operation_id_t op_id = ucp_proto_select_op_id(&select_param);
        ucp_worker_h worker            = sender().worker();
        ucp_worker_cfg_index_t rkey_cfg_index;
        ucp_proto_select_t *proto_select;
        ucp_ep_config_t *ep_config;
        ucp_rkey_config_t *rkey_config;
        const auto ep_cfg_index = test_cfg_index();

        /* Send operations without a remote key use the endpoint table */
        if ((op_id == UCP_OP_ID_TAG_SEND) || (op_id == UCP_OP_ID_AM_SEND)) {
            ep_config      = ucp_worker_ep_config(worker, ep_cfg_index);
            rkey_cfg_index = UCP_WORKER_CFG_INDEX_NULL;
            proto_select   = &ep_config->proto_select;
        } else {
            if (ucp_worker_rkey_resolve_ep_config(worker, rkey_config_index(),
                                                  ep_cfg_index,
                                                  &rkey_cfg_index) != UCS_OK) {
                ADD_FAILURE() << "failed to resolve rkey configuration";
                return nullptr;
            }

            rkey_config    = ucp_worker_rkey_config(worker, rkey_cfg_index);
            proto_select   = &rkey_config->proto_select;
        }

        return ucp_proto_select_lookup_slow(worker, proto_select, 0,
                                            ep_cfg_index, rkey_cfg_index,
                                            &select_param);
    }

    static const ucp_proto_init_elem_t *
    find_protocol_candidate(const ucp_proto_select_elem_t *select_elem,
                            const char *protocol_name)
    {
        const ucp_proto_init_elem_t *init_elem;

        if (select_elem == nullptr) {
            return nullptr;
        }

        ucs_array_for_each(init_elem, &select_elem->proto_init.protocols) {
            if (strcmp(ucp_proto_id_field(init_elem->proto_id, name),
                       protocol_name) == 0) {
                return init_elem;
            }
        }

        return nullptr;
    }

    std::map<std::string, double> m_bandwidth;
    ucs_sys_device_t m_nics[3] = {
        UCS_SYS_DEVICE_ID_UNKNOWN,
        UCS_SYS_DEVICE_ID_UNKNOWN,
        UCS_SYS_DEVICE_ID_UNKNOWN,
    };
    ucp_gpu_nic_assignment_t *m_assignment;
    ucp_gpu_nic_assignment_t *m_original_assignment;
    ucp_md_map_t m_original_reg_md_map[UCS_MEMORY_TYPE_LAST];
    std::vector<std::pair<ucp_md_index_t, uint64_t>> m_original_md_flags;
    ucp_worker_cfg_index_t m_rkey_cfg_index;
    bool m_context_state_saved;
    ucs_sys_device_t m_absent_nic;
};

static const struct {
    ucp_operation_id_t op_id;
    ucp_dt_class_t     dt_class;
    uint8_t            sg_count;
    const char         *name;
} gpu_nic_rma_protocols[] =
        {{UCP_OP_ID_PUT, UCP_DATATYPE_CONTIG, 1, "put/offload/zcopy"},
         {UCP_OP_ID_GET, UCP_DATATYPE_CONTIG, 1, "get/zcopy"},
         {UCP_OP_ID_PUT, UCP_DATATYPE_IOV, 2, "put/offload/zcopy"},
         {UCP_OP_ID_GET, UCP_DATATYPE_IOV, 2, "get/zcopy"},
         {UCP_OP_ID_PUT, UCP_DATATYPE_SGL, 0, "put/sgl/offload_sw"}};

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic, filters_before_performance_modeling)
{
    /* Filtering after the slow-lane check would drop both assigned NICs */
    set_nic_bandwidth(1, 100e9);
    install_assignment(mapped_gpu(), {nic(0), nic(2)});

    expect_direct_candidates(mapped_gpu(), {nic(0), nic(2)});
}

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic, assigned_nic_filters_rma_protocols)
{
    /* Without the assignment, only this NIC would pass the slow-lane check */
    set_nic_bandwidth(0, 100e9);
    install_assignment(mapped_gpu(), {nic(2)});

    for (const auto &proto : gpu_nic_rma_protocols) {
        expect_protocol_candidates(proto.op_id, UCS_MEMORY_TYPE_CUDA,
                                   proto.dt_class, mapped_gpu(), proto.sg_count,
                                   proto.name, {nic(2)});
    }
}

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic,
           empty_assignment_rejects_rma_protocols)
{
    install_assignment(mapped_gpu(), {});

    expect_direct_candidates(unmapped_gpu(), endpoint_nics());
    for (const auto &proto : gpu_nic_rma_protocols) {
        EXPECT_FALSE(has_protocol_candidate(proto.op_id, UCS_MEMORY_TYPE_CUDA,
                                            proto.dt_class, mapped_gpu(),
                                            proto.sg_count, proto.name))
                << proto.name;
    }
}

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic, resolve_assignment_owner)
{
    struct resolver_case {
        const char        *name;
        ucs_memory_type_t mem_type;
        ucs_sys_device_t  sys_dev;
        ucs_memory_type_t reg_mem_type;
        ucs_sys_device_t  reg_sys_dev;
        bool              assigned;
    };
    const ucs_sys_device_t unknown = UCS_SYS_DEVICE_ID_UNKNOWN;
    const resolver_case cases[]    = {
        {"application GPU", UCS_MEMORY_TYPE_CUDA, mapped_gpu(),
            UCS_MEMORY_TYPE_CUDA, mapped_gpu(), true},
        {"unregistered buffer uses the application owner", UCS_MEMORY_TYPE_CUDA,
            mapped_gpu(), UCS_MEMORY_TYPE_UNKNOWN, unknown, true},
        {"unregistered host buffer", UCS_MEMORY_TYPE_HOST, unknown,
            UCS_MEMORY_TYPE_UNKNOWN, unknown, false},
        {"managed CUDA located on the GPU", UCS_MEMORY_TYPE_CUDA_MANAGED,
            mapped_gpu(), UCS_MEMORY_TYPE_CUDA_MANAGED, mapped_gpu(), true},
        {"non-CUDA GPU memory", UCS_MEMORY_TYPE_ROCM, mapped_gpu(),
            UCS_MEMORY_TYPE_ROCM, mapped_gpu(), true},
        {"host memory", UCS_MEMORY_TYPE_HOST, unknown, UCS_MEMORY_TYPE_HOST,
            unknown, false},
        {"unknown device", UCS_MEMORY_TYPE_CUDA, unknown, UCS_MEMORY_TYPE_CUDA,
            unknown, false},
        {"unmapped GPU", UCS_MEMORY_TYPE_CUDA, unmapped_gpu(),
            UCS_MEMORY_TYPE_CUDA, unmapped_gpu(), false},
        {"CUDA staging owner", UCS_MEMORY_TYPE_CUDA, unmapped_gpu(),
            UCS_MEMORY_TYPE_CUDA, mapped_gpu(), true},
        {"CUDA staging owner does not fall back", UCS_MEMORY_TYPE_CUDA,
            mapped_gpu(), UCS_MEMORY_TYPE_CUDA, unmapped_gpu(), false},
        {"host staging falls back to the application owner",
            UCS_MEMORY_TYPE_CUDA, mapped_gpu(), UCS_MEMORY_TYPE_HOST, unknown,
            true},
        {"unknown staging device falls back to the application owner",
            UCS_MEMORY_TYPE_CUDA, mapped_gpu(), UCS_MEMORY_TYPE_CUDA, unknown,
            true},
    };
    const ucs_sys_device_bitmap_t *expected_bitmap;
    ucp_context_h context;

    install_assignment(mapped_gpu(), {nic(0)});
    expected_bitmap = ucp_gpu_nic_assignment_lookup(assignment(), mapped_gpu());
    ASSERT_NE(nullptr, expected_bitmap);

    for (const auto &test_case : cases) {
        EXPECT_EQ(test_case.assigned ? expected_bitmap : nullptr,
                  resolve_assignment(test_case.mem_type, test_case.sys_dev,
                                     test_case.reg_mem_type,
                                     test_case.reg_sys_dev))
                << test_case.name;
    }

    EXPECT_EQ(expected_bitmap,
              resolve_assignment(UCS_MEMORY_TYPE_CUDA, mapped_gpu(),
                                 UCS_MEMORY_TYPE_CUDA, mapped_gpu(),
                                 UCP_LANE_TYPE_AM_BW))
            << "AM_BW lanes";
    EXPECT_EQ(nullptr, resolve_assignment(UCS_MEMORY_TYPE_CUDA, mapped_gpu(),
                                          UCS_MEMORY_TYPE_CUDA, mapped_gpu(),
                                          UCP_LANE_TYPE_AM))
            << "AM lanes only";

    context                     = sender().worker()->context;
    context->gpu_nic_assignment = nullptr;
    EXPECT_EQ(nullptr, resolve_assignment(UCS_MEMORY_TYPE_CUDA, mapped_gpu(),
                                          UCS_MEMORY_TYPE_CUDA, mapped_gpu()))
            << "NULL context assignment";
    context->gpu_nic_assignment = assignment();
}

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic, host_memory_keeps_all_lanes)
{
    install_assignment(mapped_gpu(), {nic(2)});

    expect_direct_candidates(UCS_SYS_DEVICE_ID_UNKNOWN, endpoint_nics(),
                             UCS_MEMORY_TYPE_HOST);
}

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic,
           partial_assignment_uses_available_nic)
{
    /* absent_nic() has no transport resource, which does not happen in
     * practice since the assignment is built only from the NICs allowed by
     * UCX_NET_DEVICES and UCX_TLS */
    install_assignment(mapped_gpu(), {nic(2), absent_nic()});

    expect_direct_candidates(mapped_gpu(), {nic(2)});
}

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic, assignment_keeps_non_net_lanes)
{
    set_non_net_device(2);
    install_assignment(mapped_gpu(), {nic(0)});

    expect_direct_candidates(mapped_gpu(), {nic(0), nic(2)});
}

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic,
           empty_assignment_keeps_non_net_lanes)
{
    set_non_net_device(2);
    install_assignment(mapped_gpu(), {});

    expect_direct_candidates(mapped_gpu(), {nic(2)});
}

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic,
           assignment_keeps_device_ordinal_tie_break, "MAX_RMA_RAILS=1")
{
    /* The BDF-ordinal tie break picks nic(1) for an odd ordinal, rather than
     * the first lane on nic(0) */
    const unsigned ordinal     = ucs_topo_sys_device_get_bdf_class_ordinal(
            m_gpus[0]);
    const ucs_sys_device_t gpu = ((ordinal % 2) != 0) ? m_gpus[0] : m_gpus[1];

    install_assignment(gpu, {nic(0), nic(1)});
    expect_direct_candidates(gpu, {nic(1)});
}

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic, shared_assignment_spreads_gpus,
           "MAX_RMA_RAILS=1")
{
    /* Both GPUs are assigned the same NICs, so only the device ordinal
     * separates them. The mock GPUs have consecutive BDF ordinals, and the
     * tie-break picks the NIC at the ordinal modulo the number of NICs. */
    const unsigned ordinal  = ucs_topo_sys_device_get_bdf_class_ordinal(
            m_gpus[0]);
    const unsigned num_nics = endpoint_nics().size();

    install_assignment({m_gpus[0], m_gpus[1]}, endpoint_nics(),
                       UCP_GPU_NIC_ASSIGNMENT_MODE_SHARED);

    expect_direct_candidates(m_gpus[0], {nic(ordinal % num_nics)});
    expect_direct_candidates(m_gpus[1], {nic((ordinal + 1) % num_nics)});
}

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic,
           rndv_zcopy_uses_application_assignment, "RNDV_THRESH=1")
{
    install_assignment(mapped_gpu(), {nic(2)});

    expect_protocol_candidates(UCP_OP_ID_RNDV_RECV, UCS_MEMORY_TYPE_CUDA,
                               UCP_DATATYPE_CONTIG, mapped_gpu(), 1,
                               "rndv/get/zcopy", {nic(2)});
    expect_protocol_candidates(UCP_OP_ID_RNDV_SEND, UCS_MEMORY_TYPE_CUDA,
                               UCP_DATATYPE_CONTIG, mapped_gpu(), 1,
                               "rndv/put/zcopy", {nic(2)});
}

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic,
           rndv_remote_estimate_uses_local_assignment, "RNDV_THRESH=1",
           "RNDV_SCHEME=get_zcopy")
{
    const ucp_proto_config_t *remote_config;
    ucp_proto_query_attr_t attr;

    install_assignment(mapped_gpu(), {nic(2)});
    remote_config = am_rndv_remote_proto_config(UCS_MEMORY_TYPE_CUDA,
                                                mapped_gpu());
    ASSERT_NE(nullptr, remote_config);
    EXPECT_STREQ("rndv/get/zcopy", remote_config->proto->name);

    ucp_proto_config_query(sender().worker(), remote_config, UCS_MBYTE, &attr);
    EXPECT_EQ(sys_dev_set_t{nic(2)}, lane_map_sys_devs(attr.lane_map));
}

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic, full_assignment_keeps_all_lanes)
{
    install_assignment(mapped_gpu(), endpoint_nics());

    expect_direct_candidates(mapped_gpu(), endpoint_nics());
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_rcx_gpu_nic, rcx, "rc_x")

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic, registered_standby,
           "MAX_RMA_RAILS=3,assigned:1", "MULTI_LANE_MAX_RATIO=4") {
    const auto primary = nic(0);
    const auto backup  = nic(2);

    /* Both standbys pass the bandwidth filter. */
    set_nic_bandwidth(1, 10e9);
    install_assignment(mapped_gpu(), {primary});

    set_failed_lanes({});
    expect_direct_candidates(mapped_gpu(), {primary});

    set_failed_lanes({1});
    expect_direct_candidates(mapped_gpu(), {primary});

    set_failed_lanes({0});
    expect_direct_candidates(mapped_gpu(), {backup});
}

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic, failover_unknown_sys_dev) {
    const auto primary = nic(0);

    install_assignment(mapped_gpu(), {primary});
    /* Both paths use the assigned NIC. Fail only the first path. */
    set_nic_sys_dev(1, primary);
    set_nic_sys_dev(2, UCS_SYS_DEVICE_ID_UNKNOWN);

    set_failed_lanes({0});
    expect_direct_candidates(mapped_gpu(), {primary, UCS_SYS_DEVICE_ID_UNKNOWN});
}

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic, standby_registration_limit,
           "MAX_HCA_PER_GPU=0") {
    const auto primary = nic(0);
    install_assignment(mapped_gpu(), {primary});

    set_failed_lanes({0});
    expect_direct_candidates(mapped_gpu(), {});
}

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic, standby_positive_registration_limit,
           "MAX_HCA_PER_GPU=2", "MULTI_LANE_MAX_RATIO=4")
{
    const ucs_sys_device_t nics[] = {nic(0), nic(1), nic(2)};
    auto context                  = sender().ucph();
    auto original_mds             = context->tl_mds;
    auto original_md_count        = context->num_mds;
    auto original_resources       = context->tl_rscs;
    auto original_reg_map         = context->reg_md_map[UCS_MEMORY_TYPE_CUDA];
    std::vector<ucp_tl_md_t> mds(original_mds,
                                 original_mds + original_md_count);
    std::vector<ucp_tl_resource_desc_t> resources(
            original_resources, original_resources + context->num_tls);
    ucp_md_map_t reg_map = 0;

    ASSERT_LE(mds.size() + ucs_static_array_size(nics), UCP_MAX_MDS);
    /* Protocol probing only needs separate local MD indices and attributes.
     * Reuse the underlying transport MD without opening extra devices. */
    for (unsigned i = 0; i < ucs_static_array_size(nics); ++i) {
        const auto md_index = mds.size();
        bool found          = false;

        for (auto &resource : resources) {
            if ((resource.tl_rsc.sys_device != nics[i]) ||
                (strcmp(resource.tl_rsc.tl_name, "rc_mlx5") != 0)) {
                continue;
            }

            if (!found) {
                mds.push_back(original_mds[resource.md_index]);
                auto &name = mds.back().rsc.md_name;
                ucs_snprintf_safe(name, sizeof(name), "mock_md_%u", i);
                found = true;
            }

            resource.md_index = md_index;
        }

        ASSERT_TRUE(found) << "no resource on mock NIC " << i;
        reg_map |= UCS_BIT(md_index);
    }

    const auto restore = [=](ucp_context_h ctx) {
        ctx->tl_mds                           = original_mds;
        ctx->num_mds                          = original_md_count;
        ctx->tl_rscs                          = original_resources;
        ctx->reg_md_map[UCS_MEMORY_TYPE_CUDA] = original_reg_map;
    };
    const std::unique_ptr<ucp_context_t, decltype(restore)> context_guard(
            context, restore);
    context->tl_mds                           = mds.data();
    context->num_mds                          = mds.size();
    context->tl_rscs                          = resources.data();
    context->reg_md_map[UCS_MEMORY_TYPE_CUDA] = reg_map;

    /* With the default mock topology all distances tie, so the MD names
     * put NICs 0 and 1 inside the registration limit. */
    ASSERT_EQ(UCS_BIT(original_md_count) | UCS_BIT(original_md_count + 1),
              ucp_context_select_reg_mds(context, reg_map, mapped_gpu()));
    install_assignment(mapped_gpu(), {nics[0]});
    set_nic_bandwidth(2, 30e9);
    set_failed_lanes({0});
    expect_direct_candidates(mapped_gpu(), {nics[1]});
}

class test_ucp_proto_mock_rcx_gpu_nic_cuda :
    public test_ucp_proto_mock_rcx_gpu_nic {
public:
    virtual void init() override
    {
        if (!mem_buffer::is_mem_type_supported(UCS_MEMORY_TYPE_CUDA)) {
            UCS_TEST_SKIP_R("CUDA memory is not supported");
        }

        test_ucp_proto_mock_rcx_gpu_nic::init();
    }
};

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic_cuda,
           host_staging_falls_back_to_application_assignment, "RNDV_THRESH=1",
           "RNDV_FRAG_MEM_TYPES=host", "RNDV_FRAG_SIZE=host:8K")
{
    install_assignment(mapped_gpu(), {nic(2)});
    expect_mtype_candidates(UCS_MEMORY_TYPE_CUDA, mapped_gpu(), {nic(2)});
}

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic_cuda,
           unregistered_nics_are_not_restricted, "RNDV_THRESH=1",
           "RNDV_FRAG_MEM_TYPES=host", "RNDV_FRAG_SIZE=host:8K")
{
    set_unregistered_mock_md();
    install_assignment(mapped_gpu(), {nic(2)});
    expect_mtype_candidates(UCS_MEMORY_TYPE_CUDA, mapped_gpu(),
                            endpoint_nics());
}

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic_cuda,
           cuda_staging_uses_staging_assignment, "RNDV_THRESH=1",
           "RNDV_FRAG_MEM_TYPES=cuda", "RNDV_FRAG_SIZE=cuda:8K")
{
    const ucs_sys_device_t stage_gpu = local_cuda_staging_sys_dev();

    ASSERT_NE(UCS_SYS_DEVICE_ID_UNKNOWN, stage_gpu);
    install_assignment(stage_gpu, {nic(2)});
    expect_mtype_candidates(UCS_MEMORY_TYPE_CUDA_MANAGED,
                            UCS_SYS_DEVICE_ID_UNKNOWN, {nic(2)});
}

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic_cuda,
           bcopy_uses_application_assignment)
{
    install_assignment(mapped_gpu(), {nic(2)});
    expect_protocol_candidates(UCP_OP_ID_PUT, UCS_MEMORY_TYPE_CUDA,
                               UCP_DATATYPE_CONTIG, mapped_gpu(), 1,
                               "put/offload/bcopy", {nic(2)});
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_rcx_gpu_nic_cuda, rcx_gpu,
                              "rc_x,cuda,rocm")

class test_ucp_proto_mock_rcx_gpu_nic_auto_rails :
    public test_ucp_proto_mock_rcx_gpu_nic {
public:
    test_ucp_proto_mock_rcx_gpu_nic_auto_rails()
    {
        modify_config("MAX_RMA_RAILS", "1,assigned:auto");
        modify_config("MAX_RNDV_RAILS", "2,assigned:auto");
        modify_config("RNDV_THRESH", "1");
    }

protected:
    void expect_rma_lanes(ucs_memory_type_t mem_type, ucs_sys_device_t sys_dev,
                          unsigned expected)
    {
        for (const auto &proto : gpu_nic_rma_protocols) {
            expect_protocol_lanes(proto.op_id, mem_type, proto.dt_class,
                                  sys_dev, proto.sg_count, proto.name,
                                  expected);
        }
    }

    void expect_rndv_lanes(ucs_memory_type_t mem_type, ucs_sys_device_t sys_dev,
                           unsigned expected)
    {
        expect_protocol_lanes(UCP_OP_ID_RNDV_RECV, mem_type,
                              UCP_DATATYPE_CONTIG, sys_dev, 1, "rndv/get/zcopy",
                              expected);
        expect_protocol_lanes(UCP_OP_ID_RNDV_SEND, mem_type,
                              UCP_DATATYPE_CONTIG, sys_dev, 1, "rndv/put/zcopy",
                              expected);
    }
};

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic_auto_rails,
           assigned_nics_use_assigned_limit)
{
    install_assignment(mapped_gpu(), endpoint_nics());

    /* All assigned NICs, more than both default limits */
    expect_rma_lanes(UCS_MEMORY_TYPE_CUDA, mapped_gpu(), 3);
    expect_rndv_lanes(UCS_MEMORY_TYPE_CUDA, mapped_gpu(), 3);

    expect_rma_lanes(UCS_MEMORY_TYPE_CUDA, unmapped_gpu(), 1);
    expect_rndv_lanes(UCS_MEMORY_TYPE_CUDA, unmapped_gpu(), 2);

    expect_rma_lanes(UCS_MEMORY_TYPE_HOST, UCS_SYS_DEVICE_ID_UNKNOWN, 1);
    expect_rndv_lanes(UCS_MEMORY_TYPE_HOST, UCS_SYS_DEVICE_ID_UNKNOWN, 2);
}

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic_auto_rails,
           assigned_limit_caps_assigned_nics, "MAX_RMA_RAILS=3,assigned:1")
{
    install_assignment(mapped_gpu(), {nic(0), nic(1)});

    expect_rma_lanes(UCS_MEMORY_TYPE_CUDA, mapped_gpu(), 1);
}

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic_auto_rails,
           no_assignment_uses_default_limit)
{
    expect_rma_lanes(UCS_MEMORY_TYPE_CUDA, mapped_gpu(), 1);
    expect_rndv_lanes(UCS_MEMORY_TYPE_CUDA, mapped_gpu(), 2);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_rcx_gpu_nic_auto_rails, rcx,
                              "rc_x")

static const struct {
    ucp_operation_id_t op_id;
    const char         *name;
} gpu_nic_am_bw_protocols[] = {{UCP_OP_ID_TAG_SEND, "egr/multi/zcopy"},
                               {UCP_OP_ID_TAG_SEND, "egr/multi/bcopy"},
                               {UCP_OP_ID_AM_SEND, "am/egr/multi/zcopy"},
                               {UCP_OP_ID_AM_SEND, "am/egr/multi/zcopy/psn"},
                               {UCP_OP_ID_AM_SEND, "am/egr/multi/bcopy"},
                               {UCP_OP_ID_RNDV_SEND, "rndv/am/zcopy"},
                               {UCP_OP_ID_RNDV_SEND, "rndv/am/bcopy"}};

/* Eager protocols need a CUDA memory type endpoint for the receiver copy */
class test_ucp_proto_mock_rcx_gpu_nic_am_bw :
    public test_ucp_proto_mock_rcx_gpu_nic_cuda {
public:
    test_ucp_proto_mock_rcx_gpu_nic_am_bw()
    {
        /* Wireup creates AM_BW lanes only with more than one eager lane */
        modify_config("MAX_EAGER_LANES", "3");
    }

protected:
    ucs_sys_device_t am_lane_nic()
    {
        const ucp_ep_config_t *ep_config = ucp_worker_ep_config(
                sender().worker(), ep_config_index(sender()));
        const sys_dev_set_t sys_devs     = lane_map_sys_devs(
                UCS_BIT(ep_config->key.am_lane));

        EXPECT_EQ(1u, sys_devs.size());
        return sys_devs.empty() ? UCS_SYS_DEVICE_ID_UNKNOWN : *sys_devs.begin();
    }

    ucs_sys_device_t non_am_lane_nic()
    {
        const ucs_sys_device_t am_nic = am_lane_nic();

        for (auto nic_sys_dev : endpoint_nics()) {
            if (nic_sys_dev != am_nic) {
                return nic_sys_dev;
            }
        }

        ADD_FAILURE() << "no NIC without the AM lane";
        return UCS_SYS_DEVICE_ID_UNKNOWN;
    }

    void expect_am_protocol_candidates(ucs_sys_device_t gpu_sys_dev,
                                       const sys_dev_set_t &expected_nics)
    {
        for (const auto &proto : gpu_nic_am_bw_protocols) {
            expect_protocol_candidates(proto.op_id, UCS_MEMORY_TYPE_CUDA,
                                       UCP_DATATYPE_CONTIG, gpu_sys_dev, 1,
                                       proto.name, expected_nics);
        }
    }
};

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic_am_bw,
           assignment_filters_am_bw_lanes, "RNDV_THRESH=1")
{
    const ucs_sys_device_t assigned_nic = non_am_lane_nic();

    install_assignment(mapped_gpu(), {assigned_nic});

    /* A GPU without an assignment uses the AM_BW lanes of every NIC */
    expect_am_protocol_candidates(unmapped_gpu(), endpoint_nics());
    /* The first AM lane is kept even though its NIC is not assigned */
    expect_am_protocol_candidates(mapped_gpu(), {am_lane_nic(), assigned_nic});
}

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic_am_bw, failover_am_bw_lanes) {
    const unsigned failed = (am_lane_nic() == nic(0)) ? 1 : 0;
    auto expected_nics    = endpoint_nics();

    install_assignment(mapped_gpu(), {nic(failed)});
    expected_nics.erase(nic(failed));
    set_failed_lanes({failed});

    expect_protocol_candidates(UCP_OP_ID_AM_SEND, UCS_MEMORY_TYPE_CUDA,
                               UCP_DATATYPE_CONTIG, mapped_gpu(), 1,
                               "am/egr/multi/zcopy/psn", expected_nics);
}

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic_am_bw,
           am_lane_only_assignment_rejects_am_protocols, "RNDV_THRESH=1")
{
    /* Only the AM lane's NIC is assigned, so every AM_BW lane is removed */
    install_assignment(mapped_gpu(), {am_lane_nic()});

    for (const auto &proto : gpu_nic_am_bw_protocols) {
        EXPECT_FALSE(has_protocol_candidate(proto.op_id, UCS_MEMORY_TYPE_CUDA,
                                            UCP_DATATYPE_CONTIG, mapped_gpu(),
                                            1, proto.name))
                << proto.name;
    }
}

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic_am_bw,
           rndv_am_auto_uses_assigned_nics, "RNDV_THRESH=1",
           "MAX_RNDV_RAILS=2,assigned:auto")
{
    install_assignment(mapped_gpu(), endpoint_nics());

    /* Host memory keeps the rendezvous fallback of 2 */
    expect_protocol_lanes(UCP_OP_ID_RNDV_SEND, UCS_MEMORY_TYPE_HOST,
                          UCP_DATATYPE_CONTIG, UCS_SYS_DEVICE_ID_UNKNOWN, 1,
                          "rndv/am/zcopy", 2);

    /* The assigned GPU uses all its AM_BW lanes */
    expect_protocol_lanes(UCP_OP_ID_RNDV_SEND, UCS_MEMORY_TYPE_CUDA,
                          UCP_DATATYPE_CONTIG, mapped_gpu(), 1, "rndv/am/zcopy",
                          endpoint_nics().size());

    /* A GPU without assigned NICs keeps the rendezvous fallback of 2 */
    expect_protocol_lanes(UCP_OP_ID_RNDV_SEND, UCS_MEMORY_TYPE_CUDA,
                          UCP_DATATYPE_CONTIG, unmapped_gpu(), 1,
                          "rndv/am/zcopy", 2);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_rcx_gpu_nic_am_bw, rcx_gpu,
                              "rc_x,cuda,rocm")

/* With a single eager lane wireup creates no AM_BW lanes, so the AM lane is
 * the protocol's only lane */
class test_ucp_proto_mock_rcx_gpu_nic_am_only :
    public test_ucp_proto_mock_rcx_gpu_nic_am_bw {
public:
    test_ucp_proto_mock_rcx_gpu_nic_am_only()
    {
        modify_config("MAX_EAGER_LANES", "1");
    }
};

UCS_TEST_P(test_ucp_proto_mock_rcx_gpu_nic_am_only,
           unassigned_am_lane_keeps_am_protocols, "RNDV_THRESH=1")
{
    /* Assign a NIC other than the AM lane's, and leave no AM_BW lane that
     * could replace it */
    install_assignment(mapped_gpu(), {non_am_lane_nic()});

    /* The protocols stay selectable, and the whole message goes over the
     * unassigned AM lane */
    expect_am_protocol_candidates(mapped_gpu(), {am_lane_nic()});
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_rcx_gpu_nic_am_only, rcx_gpu,
                              "rc_x,cuda,rocm")

class test_ucp_proto_mock_rcx_single_net_dev :
    protected test_ucp_proto_mock_scoped_acc_devices,
    public test_ucp_proto_mock {
public:
    test_ucp_proto_mock_rcx_single_net_dev()
    {
        mock_transport("rc_mlx5");
    }

    virtual void init() override
    {
        auto iface_attr_func = [](uct_iface_attr_t &iface_attr) {
            iface_attr.cap.am.max_short  = 208;
            iface_attr.cap.put.max_short = 2048;
            iface_attr.bandwidth.shared  = 28e9;
            iface_attr.latency.c         = 600e-9;
            iface_attr.latency.m         = 1e-9;
        };

        add_mock_iface("mock_0:1", iface_attr_func);
        add_mock_iface("mock_1:1", iface_attr_func);
        add_mock_iface("mock_2:1", iface_attr_func);

        /* Register out of BDF order to verify that the ordinal, rather than
         * topology insertion order, drives protocol selection. */
        m_gpus[2] = register_mock_gpu(0x03);
        m_gpus[0] = register_mock_gpu(0x01);
        m_gpus[1] = register_mock_gpu(0x02);

        test_ucp_proto_mock::init();
    }

protected:
    static void
    add_node_local_id_variant(std::vector<ucp_test_variant> &variants,
                              size_t node_local_id)
    {
        ucp_params_t params = {};
        params.field_mask   = UCP_PARAM_FIELD_FEATURES |
                              UCP_PARAM_FIELD_NODE_LOCAL_ID;
        params.features = UCP_FEATURE_TAG | UCP_FEATURE_AM | UCP_FEATURE_RMA;
        params.node_local_id = node_local_id;
        add_variant(variants, params);
    }

    static const char *expected_device_name(unsigned selection_id)
    {
        static const char *names[] = {"mock_0:1", "mock_1:1", "mock_2:1"};
        return names[selection_id % 3];
    }

    static unsigned gpu_ordinal(ucs_sys_device_t gpu_sys_dev)
    {
        const unsigned ordinal = ucs_topo_sys_device_get_bdf_class_ordinal(
                gpu_sys_dev);
        EXPECT_NE(UCS_SYS_DEVICE_ORDINAL_INVALID, ordinal);
        return ordinal;
    }

    ucp_proto_query_attr_t select_am_rndv_data_attr(ucs_sys_device_t sys_dev)
    {
        const ucp_proto_config_t *remote_config =
                am_rndv_remote_proto_config(UCS_MEMORY_TYPE_HOST, sys_dev);
        ucp_proto_query_attr_t attr = {};

        if (remote_config != nullptr) {
            ucp_proto_config_query(sender().worker(), remote_config, UCS_MBYTE,
                                   &attr);
        }

        return attr;
    }

    void expect_selected_device(ucs_sys_device_t sys_dev, unsigned selection_id)
    {
        const ucp_proto_query_attr_t attr = select_am_rndv_data_attr(sys_dev);
        const ucs_sys_device_t expected_sys_dev = get_mock_sys_dev_by_name(
                expected_device_name(selection_id));

        EXPECT_GT(ucs_popcount(attr.lane_map), 1);
        EXPECT_EQ(sys_dev_set_t{expected_sys_dev},
                  lane_map_sys_devs(attr.lane_map));
    }

    ucs_sys_device_t gpu_with_auto_selection_not(unsigned selection_id)
    {
        for (auto sys_dev : m_gpus) {
            if ((gpu_ordinal(sys_dev) % 3) != selection_id) {
                return sys_dev;
            }
        }

        ADD_FAILURE() << "all automatic selections matched " << selection_id;
        return m_gpus[0];
    }
};

UCS_TEST_P(test_ucp_proto_mock_rcx_single_net_dev,
           auto_selects_and_caches_each_device, "SINGLE_NET_DEVICE=y",
           "NODE_LOCAL_ID=auto", "IB_NUM_PATHS?=2", "MAX_RNDV_LANES=3")
{
    const unsigned first_ordinal = gpu_ordinal(m_gpus[0]);

    EXPECT_EQ(UCS_ULUNITS_AUTO,
              sender().worker()->context->config.node_local_id);
    for (unsigned i = 0; i < 3; ++i) {
        EXPECT_EQ(first_ordinal + i, gpu_ordinal(m_gpus[i]));
        expect_selected_device(m_gpus[i], gpu_ordinal(m_gpus[i]));
    }
}

UCS_TEST_P(test_ucp_proto_mock_rcx_single_net_dev, auto_host_falls_back_to_zero,
           "SINGLE_NET_DEVICE=y", "NODE_LOCAL_ID=auto", "IB_NUM_PATHS?=2",
           "MAX_RNDV_LANES=3")
{
    EXPECT_EQ(UCS_ULUNITS_AUTO,
              sender().worker()->context->config.node_local_id);
    expect_selected_device(UCS_SYS_DEVICE_ID_UNKNOWN, 0);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_rcx_single_net_dev, rcx,
                              "rc_x")

class test_ucp_proto_mock_rcx_single_net_dev_api :
    public test_ucp_proto_mock_rcx_single_net_dev {
public:
    static void get_test_variants(std::vector<ucp_test_variant> &variants)
    {
        add_node_local_id_variant(variants, 1);
    }
};

UCS_TEST_P(test_ucp_proto_mock_rcx_single_net_dev_api,
           api_id_overrides_auto_ordinal, "SINGLE_NET_DEVICE=y",
           "NODE_LOCAL_ID=auto", "IB_NUM_PATHS?=2", "MAX_RNDV_LANES=3")
{
    EXPECT_EQ(1ul, sender().worker()->context->config.node_local_id);
    expect_selected_device(gpu_with_auto_selection_not(1), 1);
}

UCS_TEST_P(test_ucp_proto_mock_rcx_single_net_dev_api,
           numeric_config_overrides_api_id, "SINGLE_NET_DEVICE=y",
           "NODE_LOCAL_ID=2", "IB_NUM_PATHS?=2", "MAX_RNDV_LANES=3")
{
    EXPECT_EQ(2ul, sender().worker()->context->config.node_local_id);
    expect_selected_device(gpu_with_auto_selection_not(2), 2);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_rcx_single_net_dev_api, rcx,
                              "rc_x")

class test_ucp_proto_mock_am_tiebreak : public test_ucp_proto_mock {
public:
    test_ucp_proto_mock_am_tiebreak()
    {
        mock_transport("rc_mlx5");
    }

protected:
    void add_mock_device(const std::string &dev_name, double bandwidth,
                         double latency)
    {
        add_mock_iface(dev_name,
                       [bandwidth, latency](uct_iface_attr_t &iface_attr) {
            iface_attr.cap.am.max_short = 208;
            iface_attr.bandwidth.shared = bandwidth;
            iface_attr.latency.c        = latency;
            iface_attr.latency.m        = 1e-9;
        });
    }

    void check_config(const std::string &config)
    {
        ucp_proto_select_key_t key = any_key();
        key.param.op_id_flags      = UCP_OP_ID_AM_SEND;
        key.param.op_attr          = 0;

        check_ep_config(sender(), {{0, 200, "short", config}}, key);
    }
};

class test_ucp_proto_mock_am_tiebreak_equal_score :
    public test_ucp_proto_mock_am_tiebreak {
public:
    virtual void init() override
    {
        add_mock_device("mock_0:1", 10e9, 500e-9);
        add_mock_device("mock_1:1", 28e9, 500e-9);
        test_ucp_proto_mock::init();
    }
};

UCS_TEST_P(test_ucp_proto_mock_am_tiebreak_equal_score, higher_bandwidth_wins,
           "IB_NUM_PATHS?=1")
{
    check_config("rc_mlx5/mock_1:1");
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_am_tiebreak_equal_score, rcx,
                              "rc_x")

class test_ucp_proto_mock_am_tiebreak_score_dominates :
    public test_ucp_proto_mock_am_tiebreak {
public:
    virtual void init() override
    {
        add_mock_device("mock_0:1", 10e9, 500e-9);
        add_mock_device("mock_1:1", 28e9, 2000e-9);
        test_ucp_proto_mock::init();
    }
};

UCS_TEST_P(test_ucp_proto_mock_am_tiebreak_score_dominates,
           score_beats_bandwidth, "IB_NUM_PATHS?=1")
{
    check_config("rc_mlx5/mock_0:1");
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_am_tiebreak_score_dominates,
                              rcx, "rc_x")

class test_ucp_proto_mock_am_tiebreak_within_window :
    public test_ucp_proto_mock_am_tiebreak {
public:
    virtual void init() override
    {
        add_mock_device("mock_0:1", 10e9, 500e-9);
        add_mock_device("mock_1:1", 28e9, 508e-9);
        test_ucp_proto_mock::init();
    }
};

UCS_TEST_P(test_ucp_proto_mock_am_tiebreak_within_window,
           latency_beats_bandwidth, "IB_NUM_PATHS?=1")
{
    check_config("rc_mlx5/mock_0:1");
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_am_tiebreak_within_window,
                              rcx, "rc_x")

class test_ucp_proto_mock_keepalive_tiebreak :
    public test_ucp_proto_mock_am_tiebreak {
public:
    test_ucp_proto_mock_keepalive_tiebreak()
    {
        modify_config("KEEPALIVE_INTERVAL", "1s");
    }

    virtual ucp_ep_params_t get_ep_params() override
    {
        ucp_ep_params_t params = test_ucp_proto_mock::get_ep_params();

        params.field_mask     |= UCP_EP_PARAM_FIELD_ERR_HANDLING_MODE |
                                 UCP_EP_PARAM_FIELD_ERR_HANDLER;
        params.err_mode        = UCP_ERR_HANDLING_MODE_PEER;
        params.err_handler.cb  = reinterpret_cast<ucp_err_handler_cb_t>(
                                         ucs_empty_function);
        params.err_handler.arg = reinterpret_cast<void*>(this);

        return params;
    }

    virtual void init() override
    {
        const size_t lower_max_inflight_eps = SIZE_MAX - (SIZE_MAX / 100);

        add_keepalive_mock_device("mock_0:1", 10e9, 500e-9, SIZE_MAX);
        add_keepalive_mock_device("mock_1:1", 28e9, 500e-9,
                                  lower_max_inflight_eps);
        test_ucp_proto_mock::init();
    }

protected:
    void add_keepalive_mock_device(const std::string &dev_name,
                                   double bandwidth, double latency,
                                   size_t max_inflight_eps)
    {
        add_mock_iface(dev_name,
                       [bandwidth, latency](uct_iface_attr_t &iface_attr) {
            iface_attr.cap.flags &= ~UCT_IFACE_FLAG_EP_KEEPALIVE;
            iface_attr.cap.flags |= UCT_IFACE_FLAG_EP_CHECK |
                                    UCT_IFACE_FLAG_CONNECT_TO_EP |
                                    UCT_IFACE_FLAG_ERRHANDLE_PEER_FAILURE;
            iface_attr.cap.am.max_short = 208;
            iface_attr.bandwidth.shared = bandwidth;
            iface_attr.latency.c        = latency;
            iface_attr.latency.m        = 1e-9;
        }, [max_inflight_eps](uct_perf_attr_t &perf_attr) {
            if (perf_attr.field_mask &
                UCT_PERF_ATTR_FIELD_MAX_INFLIGHT_EPS) {
                perf_attr.max_inflight_eps = max_inflight_eps;
            }
        });
    }

    void check_keepalive_lane(const std::string &dev_name)
    {
        const ucp_ep_config_t *config = ucp_worker_ep_config(sender().worker(),
                                                             ep_config_index(
                                                                     sender()));
        const ucp_lane_index_t lane   = config->key.keepalive_lane;

        ASSERT_NE(UCP_NULL_LANE, lane);
        EXPECT_STREQ(dev_name.c_str(),
                     ucp_ep_get_tl_rsc(sender().ep(), lane)->dev_name);
    }
};

UCS_TEST_P(test_ucp_proto_mock_keepalive_tiebreak,
           higher_bandwidth_within_score_window, "IB_NUM_PATHS?=1")
{
    check_keepalive_lane("mock_1:1");
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_keepalive_tiebreak, rcx,
                              "rc_x")


class test_ucp_proto_mock_path_bw : public test_ucp_proto_mock {
public:
    ~test_ucp_proto_mock_path_bw()
    {
        m_self = nullptr;
    }

    void init() override
    {
        const auto &tls = GetParam().transports;
        ucs_assert(m_self == nullptr);
        m_self    = this;
        m_tl_name = (std::find(tls.begin(), tls.end(), "cma") != tls.end()) ?
                            "cma" : "rc_mlx5";
        mock_transport(m_tl_name);
        if (m_tl_name == "cma") {
            mock_ep_events();
        }

        modify_config("IB_NUM_PATHS", "1", SETENV_IF_NOT_EXIST);
        modify_config("MAX_RMA_RAILS", "2");
        modify_config("ZCOPY_THRESH", "0");
        modify_config("MIN_RMA_CHUNK_SIZE", "1k");
        const size_t max_zcopy = this->max_zcopy();
        const double get_ratio = this->get_path_ratio();
        for (unsigned i = 0; i < 2; ++i) {
            const unsigned num_paths = this->num_paths(i);
            add_mock_iface("mock_" + std::to_string(i) + ":1",
                    [num_paths, max_zcopy](uct_iface_attr_t &attr) {
                        attr.bandwidth         = {0, 32.0 * UCS_GBYTE};
                        attr.latency           = {500e-9, 0};
                        attr.dev_num_paths     = num_paths;
                        attr.cap.put.max_zcopy = max_zcopy;
                        attr.cap.get.max_zcopy = max_zcopy;
                    },
                    [num_paths, get_ratio](uct_perf_attr_t &perf_attr) {
                        /* The paths share the device, as on RoCE LAG, and
                         * the read path can limit get */
                        bool get = (perf_attr.field_mask &
                                    UCT_PERF_ATTR_FIELD_OPERATION) &&
                                   uct_ep_op_is_get(perf_attr.operation);
                        if (perf_attr.field_mask &
                            UCT_PERF_ATTR_FIELD_PATH_BANDWIDTH) {
                            perf_attr.path_bandwidth = {
                                0, (get ? get_ratio : 1.0) * 32.0 *
                                           UCS_GBYTE / num_paths};
                        }
                    });
        }
        test_ucp_proto_mock::init();
        install_hooks(sender().ep());
    }

    void cleanup() override
    {
        m_hooks.cleanup();
        test_ucp_proto_mock::cleanup();
    }

protected:
    /* Number of paths of the device mock_<dev>:1 */
    virtual unsigned num_paths(unsigned dev) const
    {
        return 1;
    }

    virtual size_t max_zcopy() const
    {
        return UCS_MBYTE;
    }

    /* Share of the path estimate which get has */
    virtual double get_path_ratio() const
    {
        return 1.0;
    }

    void install_hooks(ucp_ep_h ep)
    {
        for (ucp_lane_index_t lane = 0; lane < ucp_ep_num_lanes(ep); ++lane) {
            const auto *rsc = ucp_ep_get_tl_rsc(ep, lane);
            if (m_tl_name != rsc->tl_name) {
                continue;
            }

            auto tl_ep = ucp_ep_get_lane(ep, lane);
            auto iface = ucs_derived_of(tl_ep->iface, uct_base_iface_t);
            m_lane_ids[tl_ep] = (std::string(rsc->dev_name) == "mock_1:1");
            m_hooks.setup(&iface->internal_ops->ep_query, query_bandwidth);
            if (iface->internal_ops->ep_put_sgl_zcopy != nullptr) {
                m_hooks.setup(&iface->internal_ops->ep_put_sgl_zcopy,
                              count_put_sgl);
            }

            m_hooks.setup(&tl_ep->iface->ops.ep_put_zcopy, count_put_zcopy);
            m_hooks.setup(&tl_ep->iface->ops.ep_get_zcopy, count_get_zcopy);
        }
    }

    uct_ep_h lane_ep(ucp_ep_h ep, unsigned lane_id) const
    {
        for (ucp_lane_index_t lane = 0; lane < ucp_ep_num_lanes(ep); ++lane) {
            auto it = m_lane_ids.find(ucp_ep_get_lane(ep, lane));
            if ((it != m_lane_ids.end()) && (it->second == lane_id)) {
                return it->first;
            }
        }

        return nullptr;
    }

    static void invoke_event(uct_ep_h tl_ep)
    {
        auto iface = ucs_derived_of(tl_ep->iface, uct_base_iface_t);

        ASSERT_NE(nullptr, iface->ep_event_cb);
        iface->ep_event_cb(iface->ep_event_arg, tl_ep,
                           UCT_EP_EVENT_PATH_SPEED_CHANGE);
    }

    /* Transport endpoints of the RMA bandwidth lanes */
    static std::vector<uct_ep_h> rma_bw_lane_eps(ucp_ep_h ep)
    {
        const auto &key = ucp_ep_config(ep)->key;
        std::vector<uct_ep_h> tl_eps;

        for (ucp_lane_index_t i = 0;
             (i < UCP_MAX_LANES) && (key.rma_bw_lanes[i] != UCP_NULL_LANE);
             ++i) {
            tl_eps.push_back(ucp_ep_get_lane(ep, key.rma_bw_lanes[i]));
        }

        return tl_eps;
    }

    /* Provide the samples and deliver the event of each lane from worker
     * progress */
    void set_samples(const std::map<uct_ep_h, double> &samples)
    {
        for (const auto &sample : samples) {
            m_samples[sample.first] = sample.second;
            ucs_callbackq_add_oneshot(&sender().worker()->uct->progress_q,
                    this, [](void *arg) -> unsigned {
                        invoke_event(static_cast<uct_ep_h>(arg));
                        return 1;
                    }, sample.first);
        }

        while (progress()) {
        }
    }

    void set_samples(ucp_ep_h ep, double first, double second)
    {
        uct_ep_h tl_eps[] = {lane_ep(ep, 0), lane_ep(ep, 1)};

        ASSERT_NE(nullptr, tl_eps[0]);
        ASSERT_NE(nullptr, tl_eps[1]);
        set_samples({{tl_eps[0], first}, {tl_eps[1], second}});
    }

    void fail_query(uct_ep_h tl_ep, ucs_status_t status)
    {
        m_query_status[tl_ep] = status;
    }

    static const ucp_ep_path_bw_t *path_bw(ucp_ep_h ep)
    {
        auto hash   = &ep->worker->ep_path_bw;
        khiter_t it = kh_get(ucp_worker_ep_path_bw, hash, ep);

        return (it == kh_end(hash)) ? nullptr : kh_value(hash, it);
    }

    /* Per-process sample of a degraded lane, or NaN if there is none */
    double sample(ucp_ep_h ep, unsigned lane_id) const
    {
        auto state            = path_bw(ep);
        ucp_lane_index_t lane = ucp_ep_lookup_lane(ep, lane_ep(ep, lane_id));

        if ((state == nullptr) || (lane == UCP_NULL_LANE) ||
            (state->bandwidth[lane][UCP_EP_PATH_BW_OP_PUT] ==
             UCP_EP_PATH_BW_INVALID)) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        return state->bandwidth[lane][UCP_EP_PATH_BW_OP_PUT];
    }

    void reset_counters()
    {
        m_bytes[0]     = m_bytes[1]     = 0;
        m_fragments[0] = m_fragments[1] = 0;
    }

    void check_rma(ucp_operation_id_t op_id, ucp_ep_h ep, double first,
                   double second, size_t size, double tolerance)
    {
        reset_counters();
        send_recv_rma(size, op_id, UCS_MEMORY_TYPE_HOST, ep);
        EXPECT_EQ(size, m_bytes[0] + m_bytes[1]);
        EXPECT_NEAR(size * first / (first + second), m_bytes[0], tolerance);
    }

    void check_put(ucp_ep_h ep, double first, double second,
                   size_t size = 40 * UCS_KBYTE, double tolerance = 2)
    {
        check_rma(UCP_OP_ID_PUT, ep, first, second, size, tolerance);
    }

    void check_get(ucp_ep_h ep, double first, double second,
                   size_t size = 40 * UCS_KBYTE, double tolerance = 2)
    {
        check_rma(UCP_OP_ID_GET, ep, first, second, size, tolerance);
    }

    void put_sgl(ucp_ep_h ep, size_t num_elems, size_t elem_size)
    {
        std::vector<std::unique_ptr<mem_buffer>> src, dst;
        std::vector<ucs::handle<ucp_mem_h, ucp_context_h>> memhs;
        std::vector<ucs::handle<ucp_rkey_h>> rkeys;
        std::vector<ucp_rkey_h> rkey_array;
        std::vector<void*> buffers;
        std::vector<uint64_t> remote_addrs;
        std::vector<size_t> lengths(num_elems, elem_size);

        for (size_t i = 0; i < num_elems; ++i) {
            src.emplace_back(new mem_buffer(elem_size, UCS_MEMORY_TYPE_HOST));
            dst.emplace_back(new mem_buffer(elem_size, UCS_MEMORY_TYPE_HOST));
            src.back()->pattern_fill(i + 2);
            dst.back()->pattern_fill(1);
            memhs.push_back(mem_map(receiver(), *dst.back()));
            auto rkey_packed = rkey_pack(receiver(), memhs.back());
            rkeys.push_back(rkey_unpack(ep, rkey_packed));
            rkey_array.push_back(rkeys.back());
            buffers.push_back(src.back()->ptr());
            remote_addrs.push_back((uint64_t)dst.back()->ptr());
        }

        ucp_dt_local_sgl_t local   = {};
        local.field_mask           = UCP_DT_LOCAL_SGL_FIELD_BUFFERS |
                                     UCP_DT_LOCAL_SGL_FIELD_LENGTHS;
        local.buffers              = buffers.data();
        local.lengths              = lengths.data();
        ucp_dt_remote_sgl_t remote = {};
        remote.field_mask          = UCP_DT_REMOTE_SGL_FIELD_REMOTE_ADDRS |
                                     UCP_DT_REMOTE_SGL_FIELD_LENGTHS |
                                     UCP_DT_REMOTE_SGL_FIELD_RKEYS;
        remote.remote_addrs        = remote_addrs.data();
        remote.lengths             = lengths.data();
        remote.rkeys               = rkey_array.data();
        ucp_request_param_t param  = {};
        param.op_attr_mask         = UCP_OP_ATTR_FIELD_DATATYPE |
                                     UCP_OP_ATTR_FIELD_REMOTE_DATATYPE |
                                     UCP_OP_ATTR_FIELD_REMOTE |
                                     UCP_OP_ATTR_FIELD_REMOTE_COUNT;
        param.datatype             = ucp_dt_make_sgl();
        param.remote_datatype      = ucp_dt_make_sgl();
        param.remote               = &remote;
        param.remote_count         = num_elems;

        reset_counters();
        auto sptr = ucp_put_nbx(ep, &local, num_elems, UCP_REMOTE_ADDR_INVALID,
                                UCP_RKEY_INVALID, &param);
        EXPECT_EQ(UCS_OK, request_wait(sptr));
        /* PUT completes locally, so its data may not be at the target */
        ucp_request_param_t flush_param = {};
        EXPECT_EQ(UCS_OK, request_wait(ucp_ep_flush_nbx(ep, &flush_param)));
        for (size_t i = 0; i < num_elems; ++i) {
            dst[i]->pattern_check(i + 2);
        }
        EXPECT_EQ(num_elems * elem_size, m_bytes[0] + m_bytes[1]);
    }

    std::map<uct_ep_h, unsigned> m_lane_ids;
    size_t m_bytes[2]       = {};
    unsigned m_fragments[2] = {};

private:
    static void count_bytes(uct_ep_h ep, size_t bytes)
    {
        auto it = m_self->m_lane_ids.find(ep);
        if (it != m_self->m_lane_ids.end()) {
            m_self->m_bytes[it->second] += bytes;
            ++m_self->m_fragments[it->second];
        }
    }

    static ucs_status_t count_put_zcopy(uct_ep_h ep, const uct_iov_t *iov,
                                        size_t count, uint64_t remote_addr,
                                        uct_rkey_t rkey, uct_completion_t *comp)
    {
        return count_zcopy(ep, iov, count,
                           m_self->m_hooks.orig_func(
                                   &ep->iface->ops.ep_put_zcopy, ep, iov,
                                   count, remote_addr, rkey, comp));
    }

    static ucs_status_t count_get_zcopy(uct_ep_h ep, const uct_iov_t *iov,
                                        size_t count, uint64_t remote_addr,
                                        uct_rkey_t rkey, uct_completion_t *comp)
    {
        return count_zcopy(ep, iov, count,
                           m_self->m_hooks.orig_func(
                                   &ep->iface->ops.ep_get_zcopy, ep, iov,
                                   count, remote_addr, rkey, comp));
    }

    static ucs_status_t count_zcopy(uct_ep_h ep, const uct_iov_t *iov,
                                    size_t count, ucs_status_t status)
    {
        size_t length = 0;

        if (!UCS_STATUS_IS_ERR(status)) {
            for (size_t i = 0; i < count; ++i) {
                length += iov[i].length * iov[i].count;
            }
            count_bytes(ep, length);
        }

        return status;
    }

    static ucs_status_t
    count_put_sgl(uct_ep_h ep, void * const *buffers, const size_t *lengths,
                  uct_mem_h const *memhs, const uint64_t *remote_addrs,
                  uct_rkey_t const *rkeys, const size_t *counts,
                  const size_t *strides, size_t count, uct_completion_t *comp)
    {
        auto iface  = ucs_derived_of(ep->iface, uct_base_iface_t);
        auto status = m_self->m_hooks.orig_func(
                &iface->internal_ops->ep_put_sgl_zcopy, ep, buffers, lengths,
                memhs, remote_addrs, rkeys, counts, strides, count, comp);
        size_t length = 0;

        if (!UCS_STATUS_IS_ERR(status)) {
            for (size_t i = 0; i < count; ++i) {
                length += lengths[i] * ((counts == nullptr) ? 1 : counts[i]);
            }
            count_bytes(ep, length);
        }

        return status;
    }

    static ucs_status_t query_bandwidth(uct_ep_h ep, uct_ep_attr_t *attr)
    {
        if (attr->field_mask & UCT_EP_ATTR_FIELD_BANDWIDTH) {
            auto status = m_self->m_query_status.find(ep);
            if (status != m_self->m_query_status.end()) {
                return status->second;
            }

            /* Like the default path estimate, a shared NIC path rate */
            auto it = m_self->m_samples.find(ep);
            if (it != m_self->m_samples.end()) {
                attr->bandwidth = {0, it->second};
                return UCS_OK;
            }
        }

        auto iface = ucs_derived_of(ep->iface, uct_base_iface_t);
        return m_self->m_hooks.orig_func(&iface->internal_ops->ep_query,
                                         ep, attr);
    }

    static test_ucp_proto_mock_path_bw *m_self;
    ucs::mock m_hooks;
    std::string m_tl_name;
    std::map<uct_ep_h, double> m_samples;
    std::map<uct_ep_h, ucs_status_t> m_query_status;
};

test_ucp_proto_mock_path_bw *test_ucp_proto_mock_path_bw::m_self = nullptr;

UCS_TEST_P(test_ucp_proto_mock_path_bw, samples_follow_events)
{
    auto ep              = sender().ep();
    auto worker          = sender().worker();
    const auto ep_cfgs   = ucs_array_length(&worker->ep_config);
    const auto rkey_cfgs = ucs_array_length(&worker->rkey_config);

    EXPECT_EQ(nullptr, path_bw(ep));
    for (unsigned i = 0; i < 512; ++i) {
        const double first  = (16 + (i % 16)) * (UCS_GBYTE / 2.0);
        const double second = (16 + (i / 32)) * (UCS_GBYTE / 2.0);
        set_samples(ep, first, second);
        ASSERT_EQ(first, sample(ep, 0)) << "update " << i;
        ASSERT_EQ(second, sample(ep, 1)) << "update " << i;
    }
    EXPECT_EQ(ep_cfgs, ucs_array_length(&worker->ep_config));
    EXPECT_EQ(rkey_cfgs, ucs_array_length(&worker->rkey_config));
    EXPECT_TRUE(ep->flags & UCP_EP_FLAG_PATH_DEGRADED);
    set_samples(ep, 32.0 * UCS_GBYTE, 32.0 * UCS_GBYTE);
    EXPECT_FALSE(ep->flags & UCP_EP_FLAG_PATH_DEGRADED);
}

UCS_TEST_P(test_ucp_proto_mock_path_bw, samples_per_process, "NUM_PPN=8")
{
    auto ep = sender().ep();

    /* Same per-process share as the static lane model and the path estimate */
    set_samples(ep, 8.0 * UCS_GBYTE, 16.0 * UCS_GBYTE);
    EXPECT_EQ(1.0 * UCS_GBYTE, sample(ep, 0));
    EXPECT_EQ(2.0 * UCS_GBYTE, sample(ep, 1));

    set_samples(ep, 8.0 * UCS_GBYTE, 32.0 * UCS_GBYTE);
    EXPECT_TRUE(std::isnan(sample(ep, 1)));
}

UCS_TEST_P(test_ucp_proto_mock_path_bw, unusable_samples)
{
    auto ep = sender().ep();

    /* A rate below 1 B/s means stalled */
    set_samples(ep, 8.0 * UCS_GBYTE, 0.5);
    EXPECT_EQ(8.0 * UCS_GBYTE, sample(ep, 0));
    EXPECT_EQ(0.0, sample(ep, 1));

    /* Without a newer sample, the previous one is kept */
    fail_query(lane_ep(ep, 0), UCS_ERR_TIMED_OUT);
    set_samples(ep, 16.0 * UCS_GBYTE, 32.0 * UCS_GBYTE);
    EXPECT_EQ(8.0 * UCS_GBYTE, sample(ep, 0));
    EXPECT_TRUE(std::isnan(sample(ep, 1)));
    EXPECT_TRUE(ep->flags & UCP_EP_FLAG_PATH_DEGRADED);
}

UCS_TEST_P(test_ucp_proto_mock_path_bw, reconfig_resets_samples)
{
    /* PUT short takes a fast path which does not check the worker epoch, so
     * send a message above the short limit to reconfigure the endpoint */
    const size_t size = 64 * UCS_KBYTE;
    auto ep           = sender().ep();
    auto worker       = sender().worker();

    set_samples(ep, 8.0 * UCS_GBYTE, 32.0 * UCS_GBYTE);
    /* The rkey configuration must exist before the port speed change, so the
     * next PUT sees a new epoch and reconfigures the endpoint */
    send_recv_rma(size, UCP_OP_ID_PUT);

    /* A port speed change moves the endpoint to another configuration */
    const auto cfg_index = ep->cfg_index;
    auto lane            = ucp_ep_lookup_lane(ep, lane_ep(ep, 0));
    ASSERT_NE(UCP_NULL_LANE, lane);
    ++ucp_worker_iface(worker, ucp_ep_get_rsc_index(ep, lane))->port_speed;
    ++worker->epoch;
    fail_query(lane_ep(ep, 0), UCS_ERR_TIMED_OUT);
    send_recv_rma(size, UCP_OP_ID_PUT);
    ASSERT_NE(cfg_index, ep->cfg_index);

    /* A sample of the previous configuration is not kept */
    set_samples(ep, 8.0 * UCS_GBYTE, 16.0 * UCS_GBYTE);
    EXPECT_TRUE(std::isnan(sample(ep, 0)));
    EXPECT_EQ(16.0 * UCS_GBYTE, sample(ep, 1));
    EXPECT_EQ(ep->cfg_index, path_bw(ep)->cfg_index);
}

UCS_TEST_P(test_ucp_proto_mock_path_bw, destroy_with_pending_update)
{
    auto ep = sender().ep();

    /* The update is deferred to progress, so leave it pending for the
     * destruction of the endpoint and the interfaces in cleanup */
    set_samples(ep, 8.0 * UCS_GBYTE, 32.0 * UCS_GBYTE);
    invoke_event(lane_ep(ep, 0));
    EXPECT_NE(nullptr, path_bw(ep));
}

UCS_TEST_P(test_ucp_proto_mock_path_bw, put_split_and_recovery)
{
    auto ep = sender().ep();

    check_put(ep, 1, 1);
    for (unsigned i = 0; i < 64; ++i) {
        const double first  = (16 + ((i + 1) % 16)) * (1 + ((i / 16) % 2)) *
                              (UCS_GBYTE / 4.0);
        const double second = (16 + (i / 4)) * (UCS_GBYTE / 2.0);
        set_samples(ep, first, second);
        check_put(ep, first, second);
    }

    /* The last samples were asymmetric, so recovery must be applied */
    set_samples(ep, 32.0 * UCS_GBYTE, 32.0 * UCS_GBYTE);
    check_put(ep, 1, 1);
}

UCS_TEST_P(test_ucp_proto_mock_path_bw, put_endpoint_isolation)
{
    sender().connect(&receiver(), get_ep_params(), 1);
    flush_workers();
    auto ep      = sender().ep();
    auto sibling = sender().ep(0, 1);
    install_hooks(sibling);
    set_samples(ep, 8.0 * UCS_GBYTE, 32.0 * UCS_GBYTE);
    check_put(sibling, 1, 1);
    set_samples(sibling, 32.0 * UCS_GBYTE, 8.0 * UCS_GBYTE);
    check_put(ep, 1, 4);
    check_put(sibling, 4, 1);
}

UCS_TEST_P(test_ucp_proto_mock_path_bw, large_put)
{
    /* The last round is partial, so allow one fragment of the slow lane */
    set_samples(sender().ep(), 8.0 * UCS_GBYTE, 32.0 * UCS_GBYTE);
    check_put(sender().ep(), 1, 4, 10 * UCS_MBYTE + 100 * UCS_KBYTE,
              UCS_MBYTE / 4);
    EXPECT_GT(m_fragments[0], 1u);
    EXPECT_GT(m_fragments[1], 1u);
}

UCS_TEST_P(test_ucp_proto_mock_path_bw, put_zero_sample_skips_lane)
{
    set_samples(sender().ep(), 0, 32.0 * UCS_GBYTE);
    check_put(sender().ep(), 0, 1, 40 * UCS_KBYTE, 0);
    check_put(sender().ep(), 0, 1, 10 * UCS_MBYTE, 0);
    EXPECT_EQ(0u, m_fragments[0]);
}

UCS_TEST_P(test_ucp_proto_mock_path_bw, put_nearly_stalled_paths)
{
    /* The shares of the lanes are far below one unit of the static weight */
    set_samples(sender().ep(), 2.0, 4.0);
    check_put(sender().ep(), 1, 2);
}

UCS_TEST_P(test_ucp_proto_mock_path_bw, put_slow_lane_many_rounds)
{
    /* The share is above the minimal fragment, but in each of the rounds the
     * lane would send about one byte */
    set_samples(sender().ep(), 40.0 * UCS_KBYTE, 32.0 * UCS_GBYTE);
    check_put(sender().ep(), 0, 1, 64 * UCS_MBYTE, 0);
}

UCS_TEST_P(test_ucp_proto_mock_path_bw, put_shared_sample_per_process,
           "NUM_PPN=8")
{
    /* Samples and the lane model are both per-process shares */
    set_samples(sender().ep(), 8.0 * UCS_GBYTE, 32.0 * UCS_GBYTE);
    check_put(sender().ep(), 1, 4);
}

UCS_TEST_P(test_ucp_proto_mock_path_bw, put_sgl)
{
    auto ep = sender().ep();

    set_samples(ep, 8.0 * UCS_GBYTE, 32.0 * UCS_GBYTE);
    put_sgl(ep, 4, UCS_MBYTE);
    /* Elements are split per lane payload, so only the share is bounded */
    EXPECT_GT(m_bytes[0], 0u);
    EXPECT_LE(m_bytes[0], UCS_MBYTE + (UCS_MBYTE / 4));

    set_samples(ep, 0, 32.0 * UCS_GBYTE);
    put_sgl(ep, 4, UCS_MBYTE);
    EXPECT_EQ(0u, m_bytes[0]);
}

UCS_TEST_P(test_ucp_proto_mock_path_bw, get_split_and_recovery)
{
    auto ep = sender().ep();

    check_get(ep, 1, 1);

    /* Get is split by the samples of put, as put */
    set_samples(ep, 8.0 * UCS_GBYTE, 32.0 * UCS_GBYTE);
    EXPECT_TRUE(ep->flags & UCP_EP_FLAG_PATH_DEGRADED);
    check_put(ep, 1, 4);
    check_get(ep, 1, 4);
    check_get(ep, 1, 4, 10 * UCS_MBYTE + 100 * UCS_KBYTE, UCS_MBYTE / 4);

    set_samples(ep, 32.0 * UCS_GBYTE, 32.0 * UCS_GBYTE);
    EXPECT_FALSE(ep->flags & UCP_EP_FLAG_PATH_DEGRADED);
    check_get(ep, 1, 1);
}

UCS_TEST_P(test_ucp_proto_mock_path_bw, get_zero_sample_skips_lane)
{
    auto ep = sender().ep();

    set_samples(ep, 0, 32.0 * UCS_GBYTE);
    check_get(ep, 0, 1, 40 * UCS_KBYTE, 0);
    check_get(ep, 0, 1, 10 * UCS_MBYTE, 0);
    EXPECT_EQ(0u, m_fragments[0]);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_path_bw, rcx, "rc_x")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_path_bw, mm_cma, "posix,cma")


/* Get has half of the path estimate, as on ports which limit reads */
class test_ucp_proto_mock_path_bw_read_limited :
        public test_ucp_proto_mock_path_bw {
protected:
    double get_path_ratio() const override
    {
        return 0.5;
    }
};

UCS_TEST_P(test_ucp_proto_mock_path_bw_read_limited, get_split)
{
    auto ep = sender().ep();

    /* Get compares the samples with its own lower path estimate */
    set_samples(ep, 24.0 * UCS_GBYTE, 32.0 * UCS_GBYTE);
    check_put(ep, 3, 4);
    check_get(ep, 1, 1);

    set_samples(ep, 8.0 * UCS_GBYTE, 32.0 * UCS_GBYTE);
    check_put(ep, 1, 4);
    check_get(ep, 1, 2);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_path_bw_read_limited, rcx,
                              "rc_x")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_path_bw_read_limited, mm_cma,
                              "posix,cma")


/* Send and progress of a single-thread worker do not hold the async lock */
class test_ucp_proto_mock_path_bw_single_thread :
        public test_ucp_proto_mock_path_bw {
protected:
    ucp_worker_params_t get_worker_params() override
    {
        ucp_worker_params_t params = ucp_test::get_worker_params();

        params.thread_mode = UCS_THREAD_MODE_SINGLE;
        return params;
    }
};

UCS_TEST_P(test_ucp_proto_mock_path_bw_single_thread,
           put_reconfig_resets_samples)
{
    auto ep     = sender().ep();
    auto worker = sender().worker();

    set_samples(ep, 8.0 * UCS_GBYTE, 32.0 * UCS_GBYTE);
    check_put(ep, 1, 4);

    /* A port speed change moves the endpoint to another configuration */
    auto lane = ucp_ep_lookup_lane(ep, lane_ep(ep, 0));
    ASSERT_NE(UCP_NULL_LANE, lane);
    ++ucp_worker_iface(worker, ucp_ep_get_rsc_index(ep, lane))->port_speed;
    ++worker->epoch;
    check_put(ep, 1, 1);
    /* Until then, PUT does not look up the samples */
    EXPECT_FALSE(ep->flags & UCP_EP_FLAG_PATH_DEGRADED);

    /* The samples of the new configuration come with the next events */
    set_samples(ep, 8.0 * UCS_GBYTE, 32.0 * UCS_GBYTE);
    check_put(ep, 1, 4);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_path_bw_single_thread, rcx,
                              "rc_x")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_path_bw_single_thread,
                              mm_cma, "posix,cma")


class test_ucp_proto_mock_path_bw_force_close :
        public test_ucp_proto_mock_path_bw_single_thread {
public:
    void init() override
    {
        test_ucp_proto_mock_path_bw::init();

        /* With error handling, wireup completes and replaces the lanes later */
        flush_workers();
        install_hooks(sender().ep());
    }

protected:
    /* Error handling allows to force close the endpoint */
    ucp_ep_params_t get_ep_params() override
    {
        ucp_ep_params_t params = test_ucp_proto_mock_path_bw::get_ep_params();

        params.field_mask     |= UCP_EP_PARAM_FIELD_ERR_HANDLING_MODE |
                                 UCP_EP_PARAM_FIELD_ERR_HANDLER;
        params.err_mode        = UCP_ERR_HANDLING_MODE_PEER;
        params.err_handler.cb  = reinterpret_cast<ucp_err_handler_cb_t>(
                                         ucs_empty_function);
        params.err_handler.arg = reinterpret_cast<void*>(this);
        return params;
    }
};

UCS_TEST_P(test_ucp_proto_mock_path_bw_force_close, close_during_worker_flush,
           "FLUSH_WORKER_EPS=n")
{
    auto worker = sender().worker();
    auto ep     = sender().ep();

    set_samples(ep, 8.0 * UCS_GBYTE, 32.0 * UCS_GBYTE);
    ASSERT_NE(nullptr, path_bw(ep));

    /* An operation in flight keeps the worker flush going, and the flush holds
     * a reference to the first endpoint until it completes */
    {
        ucs::scoped_async_lock lock(worker->async);
        ucp_worker_flush_ops_count_add(worker, 1);
    }

    void *flush_req = sender().flush_worker_nb();
    ASSERT_TRUE(UCS_PTR_IS_PTR(flush_req));

    void *close_req     = sender().disconnect_nb(0, 0,
                                                 UCP_EP_CLOSE_FLAG_FORCE);
    ucs_time_t deadline = ucs::get_deadline();
    while (!is_request_completed(close_req) && (ucs_get_time() < deadline)) {
        progress();
    }

    sender().close_ep_req_free(close_req);
    ASSERT_NE(nullptr, path_bw(ep));

    /* The flush releases the last reference from worker progress, which
     * destroys the endpoint without the async lock */
    {
        ucs::scoped_async_lock lock(worker->async);
        ucp_worker_flush_ops_count_add(worker, -1);
    }

    ASSERT_UCS_OK(request_wait(flush_req));
    /* The endpoint is released, so use it only as a key */
    EXPECT_EQ(kh_end(&worker->ep_path_bw),
              kh_get(ucp_worker_ep_path_bw, &worker->ep_path_bw, ep));
}

/* With error handling, the mock cma devices get no RMA lanes */
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_path_bw_force_close, rcx,
                              "rc_x")


class test_ucp_proto_mock_path_bw_multi_path :
        public test_ucp_proto_mock_path_bw {
protected:
    unsigned num_paths(unsigned dev) const override
    {
        return 2;
    }
};

UCS_TEST_P(test_ucp_proto_mock_path_bw_multi_path, recovery)
{
    auto ep     = sender().ep();
    auto tl_eps = rma_bw_lane_eps(ep);
    std::map<uct_ep_h, double> samples;

    ASSERT_FALSE(tl_eps.empty());

    /* A healthy path reports the path estimate, a share of the device */
    for (auto tl_ep : tl_eps) {
        samples[tl_ep] = 16.0 * UCS_GBYTE;
    }
    set_samples(samples);
    EXPECT_FALSE(ep->flags & UCP_EP_FLAG_PATH_DEGRADED);

    samples[tl_eps.front()] = 8.0 * UCS_GBYTE;
    set_samples(samples);
    EXPECT_TRUE(ep->flags & UCP_EP_FLAG_PATH_DEGRADED);

    samples[tl_eps.front()] = 16.0 * UCS_GBYTE;
    set_samples(samples);
    EXPECT_FALSE(ep->flags & UCP_EP_FLAG_PATH_DEGRADED);
}

UCS_TEST_P(test_ucp_proto_mock_path_bw_multi_path, put_split)
{
    /* A sample is compared with the path estimate, not the whole device */
    set_samples(sender().ep(), 8.0 * UCS_GBYTE, 16.0 * UCS_GBYTE);
    check_put(sender().ep(), 1, 2);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_path_bw_multi_path, rcx,
                              "rc_x")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_path_bw_multi_path, mm_cma,
                              "posix,cma")


/* The first device has two paths, the second one */
class test_ucp_proto_mock_path_bw_mixed_paths :
        public test_ucp_proto_mock_path_bw {
protected:
    unsigned num_paths(unsigned dev) const override
    {
        return (dev == 0) ? 2 : 1;
    }
};

UCS_TEST_P(test_ucp_proto_mock_path_bw_mixed_paths, put_split)
{
    /* The sample scales the static share of its lane only */
    set_samples(sender().ep(), 12.0 * UCS_GBYTE, 32.0 * UCS_GBYTE);
    check_put(sender().ep(), 3, 4);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_path_bw_mixed_paths, rcx,
                              "rc_x")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_path_bw_mixed_paths, mm_cma,
                              "posix,cma")


/* The first device, with two paths of 16 GB/s, is behind a 12 GB/s link */
class test_ucp_proto_mock_path_bw_capped :
        public test_ucp_proto_mock_path_bw_mixed_paths {
public:
    void cleanup() override
    {
        if (s_capped_sys_dev != UCS_SYS_DEVICE_ID_UNKNOWN) {
            ucs_sys_topo_provider_pop();
            s_capped_sys_dev = UCS_SYS_DEVICE_ID_UNKNOWN;
        }

        test_ucp_proto_mock_path_bw_mixed_paths::cleanup();
    }

protected:
    /* The endpoints select protocols when they connect */
    void post_ucp_init() override
    {
        const ucs_sys_topo_ops_t topo_ops = {
            .get_distance                   = get_distance,
            .get_memory_distance            = get_memory_distance,
            .get_memory_distance_for_cpuset = get_memory_distance_for_cpuset
        };

        test_ucp_proto_mock_path_bw_mixed_paths::post_ucp_init();
        ASSERT_UCS_OK(ucs_sys_topo_provider_push(&topo_ops));
        s_capped_sys_dev = get_mock_sys_dev_by_name("mock_0:1");
    }

private:
    static ucs_status_t get_distance(ucs_sys_device_t device1,
                                     ucs_sys_device_t device2,
                                     ucs_sys_dev_distance_t *distance)
    {
        *distance = ucs_topo_default_distance;
        if ((device1 == s_capped_sys_dev) || (device2 == s_capped_sys_dev)) {
            distance->bandwidth = 12.0 * UCS_GBYTE;
        }
        return UCS_OK;
    }

    static void
    get_memory_distance(ucs_sys_device_t device,
                        ucs_sys_dev_distance_t *distance)
    {
        get_distance(UCS_SYS_DEVICE_ID_UNKNOWN, device, distance);
    }

    static void
    get_memory_distance_for_cpuset(ucs_sys_device_t device,
                                   const ucs_cpu_set_t *,
                                   ucs_sys_dev_distance_t *distance)
    {
        get_memory_distance(device, distance);
    }

    static ucs_sys_device_t s_capped_sys_dev;
};

ucs_sys_device_t test_ucp_proto_mock_path_bw_capped::s_capped_sys_dev =
        UCS_SYS_DEVICE_ID_UNKNOWN;

UCS_TEST_P(test_ucp_proto_mock_path_bw_capped, put_split)
{
    /* A path of the first device carries up to the link bandwidth, which is
     * what a sample of the path is compared with */
    set_samples(sender().ep(), 9.0 * UCS_GBYTE, 32.0 * UCS_GBYTE);
    check_put(sender().ep(), 9, 32);

    /* So a path which carries the whole link keeps its static share */
    set_samples(sender().ep(), 12.0 * UCS_GBYTE, 32.0 * UCS_GBYTE);
    check_put(sender().ep(), 12, 32);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_path_bw_capped, rcx, "rc_x")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_path_bw_capped, mm_cma,
                              "posix,cma")


class test_ucp_proto_mock_path_bw_large_frag :
        public test_ucp_proto_mock_path_bw {
protected:
    size_t max_zcopy() const override
    {
        /* Like RC, where one fragment can carry a whole large message */
        return UCS_GBYTE;
    }
};

UCS_TEST_P(test_ucp_proto_mock_path_bw_large_frag, put_stalled_lane)
{
    /* A share below the minimal fragment would hold every request */
    set_samples(sender().ep(), 25.0 * UCS_KBYTE, 32.0 * UCS_GBYTE);
    check_put(sender().ep(), 0, 1, UCS_MBYTE, 0);
    check_put(sender().ep(), 0, 1, 64 * UCS_MBYTE, 0);

    /* A slow lane keeps a share which it can carry */
    set_samples(sender().ep(), 32.0 * UCS_MBYTE, 32.0 * UCS_GBYTE);
    check_put(sender().ep(), 1, 1024, 64 * UCS_MBYTE, UCS_KBYTE);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_path_bw_large_frag, rcx,
                              "rc_x")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_path_bw_large_frag, mm_cma,
                              "posix,cma")


#if HAVE_DECL_IBV_EVENT_DEVICE_SPEED_CHANGE

class test_ucp_proto_mock_rcx_speed_change : public test_ucp_proto_mock {
public:
    test_ucp_proto_mock_rcx_speed_change()
    {
        mock_transport("rc_mlx5");
    }

    virtual void init() override
    {
        m_port_speed["mock_0:1"] = 28e9;
        add_mock_iface("mock_0:1", [](uct_iface_attr_t &iface_attr) {
            iface_attr.cap.get.min_zcopy = 0;
            iface_attr.bandwidth.shared  = 28e9;
            iface_attr.latency.c         = 600e-9;
            iface_attr.latency.m         = 1e-9;
        }, [this](uct_perf_attr_t &perf_attr) {
            perf_attr.bandwidth.shared = this->m_port_speed["mock_0:1"];
            perf_attr.path_bandwidth   = perf_attr.bandwidth;
        });

        m_port_speed["mock_1:1"] = 24e9;
        add_mock_iface("mock_1:1", [](uct_iface_attr_t &iface_attr) {
            iface_attr.cap.get.min_zcopy = 0;
            iface_attr.bandwidth.shared  = 24e9;
            iface_attr.latency.c         = 500e-9;
            iface_attr.latency.m         = 1e-9;
        }, [this](uct_perf_attr_t &perf_attr) {
            perf_attr.bandwidth.shared = this->m_port_speed["mock_1:1"];
            perf_attr.path_bandwidth   = perf_attr.bandwidth;
        });
        test_ucp_proto_mock::init();
    }

    void set_port_speed(const std::string &iface_name, double port_speed)
    {
        m_port_speed[iface_name] = port_speed;

        ib_event(IBV_EVENT_DEVICE_SPEED_CHANGE, 0);
        while (progress());
    }

    void test_port_speed(std::function<ucp_worker_cfg_index_t()> send,
                         ucp_operation_id_t op_id)
    {
        ucp_worker_h worker = sender().worker();

        // Capture the initial configurations
        const auto initial_rkey_cfg_index = send();
        ASSERT_NE(UCP_WORKER_CFG_INDEX_NULL, initial_rkey_cfg_index);
        size_t rkey_config_count = ucs_array_length(&worker->rkey_config);
        unsigned ep_config_count = worker->ep_config.length;
        EXPECT_GT(rkey_config_count, 0);
        EXPECT_GT(ep_config_count, 0);

        // Existing configurations are used during second operation
        EXPECT_EQ(initial_rkey_cfg_index, send());
        EXPECT_EQ(ucs_array_length(&worker->rkey_config), rkey_config_count);
        EXPECT_EQ(worker->ep_config.length, ep_config_count);

        ucp_proto_select_key_t key = any_key();
        key.param.op_id_flags      = op_id;
        key.param.op_attr          = 0;

        check_rkey_config(sender(), {
            {0, INF, "zero-copy", "47% on rc_mlx5/mock_1:1 and 53% on rc_mlx5/mock_0:1"},
        }, key, initial_rkey_cfg_index);

        // Reduce port_speed of mock_0:1 by 50%, new EP & rkey configs are created
        // Each new EP config adds two rkey configs: RMA and rendezvous
        set_port_speed("mock_0:1", 14e9);
        const auto reduced_rkey_cfg_index = send();
        EXPECT_NE(initial_rkey_cfg_index, reduced_rkey_cfg_index);
        EXPECT_EQ(ucs_array_length(&worker->rkey_config),
                  rkey_config_count += 2);
        EXPECT_EQ(worker->ep_config.length, ++ep_config_count);

        // Slightly change port_speed, so that quantized value remains the same
        // This shouldn't affect EP or rkey config
        set_port_speed("mock_0:1", 14.5e9);
        EXPECT_EQ(reduced_rkey_cfg_index, send());
        EXPECT_EQ(ucs_array_length(&worker->rkey_config), rkey_config_count);
        EXPECT_EQ(worker->ep_config.length, ep_config_count);

        check_rkey_config(sender(), {
            {0, INF, "zero-copy", "64% on rc_mlx5/mock_1:1 and 36% on rc_mlx5/mock_0:1"},
        }, key, reduced_rkey_cfg_index);

        // Reduce port_speed of mock_1:1 to be equal with mock_0:1,
        // new EP & rkey configs are created
        set_port_speed("mock_1:1", 14e9);
        const auto equal_rkey_cfg_index = send();
        EXPECT_NE(reduced_rkey_cfg_index, equal_rkey_cfg_index);
        EXPECT_EQ(ucs_array_length(&worker->rkey_config),
                  rkey_config_count += 2);
        EXPECT_EQ(worker->ep_config.length, ++ep_config_count);

        check_rkey_config(sender(), {
            {0, INF, "zero-copy", "50% on rc_mlx5/mock_1:1 and 50% on rc_mlx5/mock_0:1"},
        }, key, equal_rkey_cfg_index);

        // Reset port_speeds to initial values, should switch to initial configs
        set_port_speed("mock_0:1", 28e9);
        set_port_speed("mock_1:1", 24e9);
        EXPECT_EQ(initial_rkey_cfg_index, send());
        EXPECT_EQ(ucs_array_length(&worker->rkey_config), rkey_config_count);
        EXPECT_EQ(worker->ep_config.length, ep_config_count);
    }

protected:
    std::map<std::string, double> m_port_speed;
};

UCS_TEST_P(test_ucp_proto_mock_rcx_speed_change, rma_put,
           "IB_NUM_PATHS?=1", "MAX_RMA_RAILS=2", "ZCOPY_THRESH=0")
{
    test_port_speed([this]() {
        return send_recv_rma(64 * UCS_KBYTE, UCP_OP_ID_PUT);
    }, UCP_OP_ID_PUT);
}

UCS_TEST_P(test_ucp_proto_mock_rcx_speed_change, rma_get,
           "IB_NUM_PATHS?=1", "MAX_RMA_RAILS=2", "ZCOPY_THRESH=0")
{
    test_port_speed([this]() {
        return send_recv_rma(64 * UCS_KBYTE, UCP_OP_ID_GET);
    }, UCP_OP_ID_GET);
}

/* Each element of the SGL has its own remote key. After a port speed change,
 * the put moves only the first remote key to a configuration for the new
 * endpoint configuration, and the others keep their configuration. */
UCS_TEST_P(test_ucp_proto_mock_rcx_speed_change, rma_put_sgl,
           "IB_NUM_PATHS?=1", "MAX_RMA_RAILS=2", "ZCOPY_THRESH=0")
{
    const size_t num_elems = 4;
    const size_t length    = 16 * UCS_KBYTE;
    ucs::ptr_vector<mapped_buffer> rbufs;
    ucs::ptr_vector<mem_buffer> lbufs;
    std::vector<ucs::handle<ucp_rkey_h>> rkey_handles;
    std::vector<ucp_rkey_h> rkeys;
    std::vector<void*> buffers;
    std::vector<size_t> lengths(num_elems, length);
    std::vector<uint64_t> remote_addrs;
    ucp_dt_local_sgl_t local   = {};
    ucp_dt_remote_sgl_t remote = {};
    ucp_request_param_t param  = {};

    for (size_t i = 0; i < num_elems; ++i) {
        rbufs.push_back(new mapped_buffer(length, receiver()));
        lbufs.push_back(new mem_buffer(length, UCS_MEMORY_TYPE_HOST, i + 1));
        rkey_handles.push_back(rbufs.at(i).rkey(sender()));
        rkeys.push_back(rkey_handles.back());
        buffers.push_back(lbufs.at(i).ptr());
        remote_addrs.push_back((uint64_t)rbufs.at(i).ptr());
    }

    local.field_mask      = UCP_DT_LOCAL_SGL_FIELD_BUFFERS |
                            UCP_DT_LOCAL_SGL_FIELD_LENGTHS;
    local.buffers         = buffers.data();
    local.lengths         = lengths.data();
    remote.field_mask     = UCP_DT_REMOTE_SGL_FIELD_REMOTE_ADDRS |
                            UCP_DT_REMOTE_SGL_FIELD_LENGTHS |
                            UCP_DT_REMOTE_SGL_FIELD_RKEYS;
    remote.remote_addrs   = remote_addrs.data();
    remote.lengths        = lengths.data();
    remote.rkeys          = rkeys.data();
    param.op_attr_mask    = UCP_OP_ATTR_FIELD_DATATYPE |
                            UCP_OP_ATTR_FIELD_REMOTE_DATATYPE |
                            UCP_OP_ATTR_FIELD_REMOTE;
    param.datatype        = ucp_dt_make_sgl();
    param.remote_datatype = ucp_dt_make_sgl();
    param.remote          = &remote;

    /* The remote keys have a configuration for the current endpoint
     * configuration since their unpack */
    ucp_worker_cfg_index_t rkey_cfg_index = rkeys[0]->cfg_index;

    set_port_speed("mock_0:1", 14e9);
    ASSERT_UCS_OK(request_wait(ucp_put_nbx(sender().ep(), &local, num_elems,
                                           UCP_REMOTE_ADDR_INVALID,
                                           UCP_RKEY_INVALID, &param)));
    EXPECT_NE(rkey_cfg_index, rkeys[0]->cfg_index);

    flush_ep(sender());
    for (size_t i = 0; i < num_elems; ++i) {
        rbufs.at(i).pattern_check(i + 1);
    }
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_rcx_speed_change, rcx, "rc_x")

#ifdef ENABLE_STATS

class test_ucp_proto_mock_rcx_speed_change_stats :
    public test_ucp_proto_mock_rcx_speed_change {
public:
    test_ucp_proto_mock_rcx_speed_change_stats()
    {
        stats_activate();
    }

    ~test_ucp_proto_mock_rcx_speed_change_stats()
    {
        stats_restore();
    }

    uint64_t get_zcopy_bytes_sent(ucp_ep_h ep, ucp_lane_index_t lane_index)
    {
        uct_base_ep_t *uct_ep = ucs_derived_of(ucp_ep_get_lane(ep, lane_index),
                                               uct_base_ep_t);

        return UCS_STATS_GET_COUNTER(uct_ep->stats, UCT_EP_STAT_BYTES_ZCOPY);
    }

    std::vector<uint64_t> get_zcopy_bytes_each_lane(ucp_ep_h ep)
    {
        const ucp_lane_index_t num_lanes = ucp_ep_num_lanes(ep);
        std::vector<uint64_t> bytes;

        bytes.reserve(num_lanes);
        for (ucp_lane_index_t lane = 0; lane < num_lanes; ++lane) {
            bytes.push_back(get_zcopy_bytes_sent(ep, lane));
        }

        return bytes;
    }

    void expect_byte_distribution(
            ucp_ep_h ep, const std::vector<uint64_t> &bytes_before,
            size_t expected_bytes,
            const std::map<std::string, double> &expected_rates,
            double byte_tolerance)
    {
        const ucp_lane_index_t num_lanes = ucp_ep_num_lanes(ep);
        uint64_t bytes_sent              = 0;
        unsigned used_lanes              = 0;
        double total_rate                = 0.0;
        std::map<std::string, uint64_t> device_bytes;

        for (const auto &entry : expected_rates) {
            total_rate += entry.second;
        }

        ASSERT_GT(total_rate, 0.0);
        for (ucp_lane_index_t lane = 0; lane < num_lanes; ++lane) {
            const ucp_rsc_index_t rsc_index = ucp_ep_get_rsc_index(ep, lane);

            if (rsc_index == UCP_NULL_RESOURCE) {
                continue;
            }

            const uint64_t lane_bytes = get_zcopy_bytes_sent(ep, lane) -
                                        bytes_before[lane];
            const uct_tl_resource_desc_t *tl_rsc = ucp_ep_get_tl_rsc(ep, lane);

            UCS_TEST_MESSAGE << "lane[" << static_cast<unsigned>(lane)
                             << "] (" << tl_rsc->dev_name << ") sent "
                             << lane_bytes << " zcopy bytes";
            if (lane_bytes > 0) {
                ++used_lanes;
            }

            device_bytes[tl_rsc->dev_name] += lane_bytes;
            bytes_sent += lane_bytes;
        }

        for (const auto &entry : expected_rates) {
            const auto actual     = device_bytes.find(entry.first);
            const double expected = expected_bytes * entry.second / total_rate;

            ASSERT_TRUE(actual != device_bytes.end())
                    << "no lane found for " << entry.first;
            EXPECT_NEAR(expected, actual->second, byte_tolerance)
                    << "unexpected zcopy distribution for " << entry.first;
        }

        EXPECT_EQ(expected_rates.size(), static_cast<size_t>(used_lanes));
        EXPECT_EQ(expected_bytes, bytes_sent);
    }
};

UCS_TEST_P(test_ucp_proto_mock_rcx_speed_change_stats, two_rails,
           "IB_NUM_PATHS?=1", "MAX_RMA_RAILS=2", "ZCOPY_THRESH=0")
{
    /* Message sizes are set proportional to the total rail rates and below the
     * fixed-point weight scale, so the expected byte counts are integers.
     */
    const size_t initial_msg_size   = 52 * UCS_KBYTE;
    const size_t reduced_msg_size   = 38 * UCS_KBYTE;
    /* Two rounding stages in multi-rail length calculation may cause each rail
     * to differ from the ideal value by up to 1 byte. Use 2-byte tolerance
     * (1 byte per rail) to avoid false failures due to rounding effects.
     */
    constexpr double byte_tolerance = 2.0;
    ucp_ep_h sender_ep              = sender().ep();
    auto bytes_before               = get_zcopy_bytes_each_lane(sender_ep);
    ucp_worker_cfg_index_t initial_rkey_cfg_index;
    ucp_worker_cfg_index_t reduced_rkey_cfg_index;

    initial_rkey_cfg_index = send_recv_rma(initial_msg_size, UCP_OP_ID_PUT);
    expect_byte_distribution(sender_ep, bytes_before, initial_msg_size,
                             m_port_speed, byte_tolerance);
    bytes_before = get_zcopy_bytes_each_lane(sender_ep);
    send_recv_rma(initial_msg_size, UCP_OP_ID_GET);
    expect_byte_distribution(sender_ep, bytes_before, initial_msg_size,
                             m_port_speed, byte_tolerance);

    set_port_speed("mock_0:1", 14e9);
    bytes_before = get_zcopy_bytes_each_lane(sender_ep);

    reduced_rkey_cfg_index = send_recv_rma(reduced_msg_size, UCP_OP_ID_PUT);
    EXPECT_NE(initial_rkey_cfg_index, reduced_rkey_cfg_index);
    expect_byte_distribution(sender_ep, bytes_before, reduced_msg_size,
                             m_port_speed, byte_tolerance);
    bytes_before = get_zcopy_bytes_each_lane(sender_ep);
    send_recv_rma(reduced_msg_size, UCP_OP_ID_GET);
    expect_byte_distribution(sender_ep, bytes_before, reduced_msg_size,
                             m_port_speed, byte_tolerance);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_mock_rcx_speed_change_stats, rcx,
                              "rc_x")

#endif // ENABLE_STATS

#endif // HAVE_DECL_IBV_EVENT_DEVICE_SPEED_CHANGE
