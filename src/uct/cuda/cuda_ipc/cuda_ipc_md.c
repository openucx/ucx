/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2018-2026. ALL RIGHTS RESERVED.
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "cuda_ipc.inl"
#include "cuda_ipc_cache.h"
#include "cuda_ipc_md.h"
#include "cuda_ipc_vmm_multi.h"

#include <ucs/debug/log.h>
#include <ucs/debug/memtrack_int.h>
#include <ucs/profile/profile.h>
#include <ucs/sys/string.h>
#include <ucs/sys/sys.h>
#include <ucs/sys/uid.h>
#include <ucs/time/time.h>
#include <ucs/type/class.h>
#include <uct/api/v2/uct_v2.h>
#include <uct/cuda/base/cuda_nvml.h>
#include <uct/cuda/base/cuda_util.h>
#include <uct/api/device/uct_device_types.h>

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>

/* Indicates whether PID NS is contained in rkey.
 * Wire compatibility isn't broken because PID is used only for caching
 * purposes. */
#define UCT_CUDA_IPC_RKEY_FLAG_PID_NS UCS_BIT(31)

#define UCT_CUDA_IPC_IMEX_CHANNELS_PATH \
    "/dev/nvidia-caps-imex-channels"

/* Multiplier used to derive an emulated host id from the configured host */
#define UCT_CUDA_IPC_NVLINK_DOMAIN_HOST_MIX 0x9E3779B97F4A7C15ull

/* IMEX channel reported when the NVLink domain is emulated without one */
#define UCT_CUDA_IPC_NVLINK_DOMAIN_IMEX_CHANNEL 0

typedef struct {
    const void                  *mapped_addr;
    CUdevice                    cu_dev;
    uct_cuda_ipc_cache_region_t *cache_region;
    int                         free_unused_mapping;
} uct_cuda_ipc_rkey_handle_t;

typedef struct {
    uct_cuda_ipc_mapping_t mapping;
    CUdevice               cu_dev;
} uct_cuda_ipc_mem_elem_release_handle_t;

static ucs_config_field_t uct_cuda_ipc_md_config_table[] = {
    {"", "", NULL,
     ucs_offsetof(uct_cuda_ipc_md_config_t, super), UCS_CONFIG_TYPE_TABLE(uct_md_config_table)},

    {"ENABLE_MNNVL", "try",
     "Enable multi-node NVLINK capabilities.",
     ucs_offsetof(uct_cuda_ipc_md_config_t, enable_mnnvl), UCS_CONFIG_TYPE_TERNARY},

    {"NVLINK_DOMAIN", "auto",
     "NVLink domain used to check multi-node NVLINK reachability.\n"
     " auto              - fabric cluster UUID and clique ID from NVML.\n"
     " <domain>[:<host>] - emulate host <host> in NVLink domain <domain>:\n"
     "                     enable multi-node NVLINK and fabric support even\n"
     "                     without a GPU fabric or an IMEX channel (then\n"
     "                     IMEX channel 0 is reported), and treat peers\n"
     "                     configured with another <host> as different\n"
     "                     hosts, also when they run on the same machine.\n"
     "                     <host> defaults to <domain>.\n"
     "                     Values are decimal, hex (0x...) or octal (0...),\n"
     "                     and <host> must be smaller than ULONG_MAX.\n"
     "                     Only reachability is emulated: memory handles\n"
     "                     still use the real host, so an emulated remote\n"
     "                     host on the same machine stays local for the\n"
     "                     data path. Intended for testing the fallback to\n"
     "                     other transports.\n"
     "                     Ignored if ENABLE_MNNVL=n, which disables\n"
     "                     multi-node NVLINK altogether.",
     ucs_offsetof(uct_cuda_ipc_md_config_t, nvlink_domain),
     UCS_CONFIG_TYPE_STRING},

    {"CACHE_MAX_REGIONS", "inf",
     "Maximum number of regions in each per-peer CUDA IPC remote handle cache.\n"
     "Each remote peer has a separate cache; this limit applies independently\n"
     "to each one. Regions are evicted in LRU order when this limit is exceeded.",
     ucs_offsetof(uct_cuda_ipc_md_config_t, cache_max_regions),
     UCS_CONFIG_TYPE_ULUNITS},

    {"CACHE_MAX_SIZE", "inf",
     "Maximum total size of regions in each per-peer CUDA IPC remote handle cache.\n"
     "Each remote peer has a separate cache; this limit applies independently\n"
     "to each one. Regions are evicted in LRU order when this limit is exceeded.",
     ucs_offsetof(uct_cuda_ipc_md_config_t, cache_max_size),
     UCS_CONFIG_TYPE_MEMUNITS},

    {"CACHE", "y", "Enable remote IPC memory handle mapping cache",
     ucs_offsetof(uct_cuda_ipc_md_config_t, enable_remote_cache),
     UCS_CONFIG_TYPE_BOOL},

    {"FD_EXCHANGE_DIR", "",
     "Directory for passing POSIX file descriptor handles of CUDA VMM memory\n"
     "to peers which cannot take them with pidfd_getfd(), such as processes\n"
     "in another PID namespace. It must exist and be visible to the peers at\n"
     "the same absolute path, for example a volume mounted into every\n"
     "container, and its path can be at most 32 characters long. Descriptors\n"
     "are passed only between processes with the same user and group IDs.\n"
     "Empty disables the exchange.",
     ucs_offsetof(uct_cuda_ipc_md_config_t, fd_exchange_dir),
     UCS_CONFIG_TYPE_STRING},

    {"FD_EXCHANGE_TIMEOUT", "5s",
     "Time to wait for a POSIX file descriptor handle from the process which\n"
     "owns it, through the FD exchange socket. The owner replies from its\n"
     "async thread, so only a stopped owner makes a peer wait this long. The\n"
     "value of the first memory domain which opens the exchange is used.",
     ucs_offsetof(uct_cuda_ipc_md_config_t, fd_exchange_timeout),
     UCS_CONFIG_TYPE_TIME},

    {NULL}
};

static uct_cuda_ipc_dev_cache_t *uct_cuda_ipc_create_dev_cache(int dev_num)
{
    uct_cuda_ipc_dev_cache_t *cache;
    ucs_status_t status;
    int i, num_devices;

    status = UCT_CUDADRV_FUNC_LOG_ERR(cuDeviceGetCount(&num_devices));
    if (UCS_OK != status) {
        return NULL;
    }

    cache = ucs_malloc(sizeof(*cache) + (num_devices * sizeof(uint8_t)),
                       "uct_cuda_ipc_dev_cache_t");
    if (cache == NULL) {
        ucs_error("failed to allocate memory for uct_cuda_ipc_dev_cache_t");
        return NULL;
    }

    cache->dev_num = dev_num;
    for (i = 0; i < num_devices; ++i) {
        cache->accessible[i] = UCT_CUDA_IPC_ACCESS_UNKNOWN;
    }

    return cache;
}

#if HAVE_DECL_CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED
static int uct_cuda_ipc_device_supports_fabric(CUdevice cuda_device)
{
    int supported;

    if (UCT_CUDADRV_FUNC(cuDeviceGetAttribute(
                &supported,
                CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED,
                cuda_device), UCS_LOG_LEVEL_DEBUG) != UCS_OK) {
        return 0;
    }

    return supported;
}

/* The GPU driver uses the lowest IMEX channel accessible by the process for all
 * fabric handle operations, see
 * https://docs.nvidia.com/multi-node-nvlink-systems/imex-guide/imexchannels.html */
static ucs_status_t
uct_cuda_ipc_md_lowest_imex_channel_cb(const struct dirent *entry, void *arg)
{
    static const char channel_prefix[] = "channel";
    uint32_t *lowest_channel           = arg;
    const char *channel_str;
    unsigned long channel;
    char path[PATH_MAX];
    char *end;

    if (strncmp(entry->d_name, channel_prefix,
                sizeof(channel_prefix) - 1) != 0) {
        return UCS_OK;
    }

    channel_str = entry->d_name + sizeof(channel_prefix) - 1;
    channel     = strtoul(channel_str, &end, 10);
    if ((*channel_str == '\0') || (*end != '\0') ||
        (channel >= *lowest_channel)) {
        return UCS_OK;
    }

    ucs_snprintf_safe(path, sizeof(path), "%s/%s",
                      UCT_CUDA_IPC_IMEX_CHANNELS_PATH, entry->d_name);
    if (access(path, R_OK | W_OK) == 0) {
        *lowest_channel = channel;
    }

    return UCS_OK;
}
#endif

/* Returns the IMEX channel used for fabric handles, or
 * UCT_CUDA_IPC_IMEX_CHANNEL_INVALID if CUDA fabric is not supported */
static uint32_t uct_cuda_ipc_md_get_imex_channel(void)
{
#if HAVE_DECL_CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED
    uint32_t imex_channel = UCT_CUDA_IPC_IMEX_CHANNEL_INVALID;
    ucs_status_t status;
    CUdevice cu_device;

    /* md_open can run without a current context, so query CUDA device 0. */
    status = UCT_CUDADRV_FUNC(cuDeviceGet(&cu_device, 0), UCS_LOG_LEVEL_DEBUG);
    if ((status != UCS_OK) || !uct_cuda_ipc_device_supports_fabric(cu_device)) {
        return UCT_CUDA_IPC_IMEX_CHANNEL_INVALID;
    }

    if (ucs_sys_readdir(UCT_CUDA_IPC_IMEX_CHANNELS_PATH,
                        uct_cuda_ipc_md_lowest_imex_channel_cb,
                        &imex_channel) != UCS_OK) {
        return UCT_CUDA_IPC_IMEX_CHANNEL_INVALID;
    }

    return imex_channel;
#else
    return UCT_CUDA_IPC_IMEX_CHANNEL_INVALID;
#endif
}

static uct_cuda_ipc_dev_cache_t *
uct_cuda_ipc_get_dev_cache(uct_cuda_ipc_component_t *component,
                           const uct_cuda_ipc_extended_rkey_t *ext_rkey)
{
    const uct_cuda_ipc_rkey_t *rkey   = &ext_rkey->super;
    khash_t(cuda_ipc_uuid_hash) *hash = &component->uuid_hash;
    uct_cuda_ipc_uuid_hash_key_t key;
    uct_cuda_ipc_dev_cache_t *cache;
    khiter_t iter;
    int ret;

    key.uuid     = rkey->uuid;
    key.type     = rkey->ph.handle_type;
    key.is_local = uct_cuda_ipc_is_rkey_local(rkey->pid, ext_rkey->pid_ns);

    iter = kh_put(cuda_ipc_uuid_hash, hash, key, &ret);
    if (ret == UCS_KH_PUT_KEY_PRESENT) {
        return kh_val(hash, iter);
    } else if ((ret == UCS_KH_PUT_BUCKET_EMPTY) ||
               (ret == UCS_KH_PUT_BUCKET_CLEAR)) {
        cache = uct_cuda_ipc_create_dev_cache(kh_size(hash) - 1);
        if (NULL != cache) {
            kh_val(hash, iter) = cache;
        }
        return cache;
    } else {
        ucs_error("kh_put(cuda_ipc_uuid_hash) failed with %d", ret);
        return NULL;
    }
}

static size_t uct_cuda_ipc_rkey_packed_size(void)
{
    return ucs_sys_ns_is_default(UCS_SYS_NS_TYPE_PID) ?
                   sizeof(uct_cuda_ipc_rkey_t) :
                   sizeof(uct_cuda_ipc_extended_rkey_t);
}

static ucs_status_t
uct_cuda_ipc_md_query(uct_md_h md, uct_md_attr_v2_t *md_attr)
{
    uct_md_base_md_query(md_attr);
    md_attr->flags            = UCT_MD_FLAG_REG |
                                UCT_MD_FLAG_NEED_RKEY |
                                UCT_MD_FLAG_INVALIDATE |
                                UCT_MD_FLAG_INVALIDATE_RMA |
                                UCT_MD_FLAG_INVALIDATE_AMO |
                                UCT_MD_FLAG_IPC_MEMTYPE_COPY |
                                UCT_MD_FLAG_RKEY_PTR;
    md_attr->reg_mem_types    = UCS_BIT(UCS_MEMORY_TYPE_CUDA);
    md_attr->cache_mem_types  = UCS_BIT(UCS_MEMORY_TYPE_CUDA);
    md_attr->access_mem_types = UCS_BIT(UCS_MEMORY_TYPE_CUDA);
    md_attr->rkey_packed_size = uct_cuda_ipc_rkey_packed_size();
    return UCS_OK;
}

#if HAVE_DECL_SYS_PIDFD_GETFD
static ucs_status_t
uct_cuda_ipc_md_fd_server_create(uct_cuda_ipc_md_t *md,
                                 const uct_cuda_ipc_md_config_t *config)
{
    char *local_dir     = uct_cuda_ipc_component.fd_exchange_dir;
    const char *dir     = config->fd_exchange_dir;
    ucs_status_t status = UCS_OK;
    const char *path;

    if (dir[0] == '\0') {
        return UCS_OK;
    }

    /* Importers accept only sockets under the directory of this process, so
     * all its memory domains must use the same one */
    pthread_mutex_lock(&uct_cuda_ipc_component.lock);
    if ((local_dir[0] != '\0') && (strcmp(local_dir, dir) != 0)) {
        ucs_error("inconsistent CUDA IPC FD exchange directory %s, the first "
                  "memory domain uses %s", dir, local_dir);
        status = UCS_ERR_INVALID_PARAM;
        goto out_unlock;
    }

    status = ucs_fd_exchange_server_create(dir, &md->fd_server);
    if (status != UCS_OK) {
        ucs_warn("cuda_ipc: POSIX FD handles will not be passed to other PID "
                 "namespaces through %s", dir);
        status = UCS_OK;
        goto out_unlock;
    }

    path = ucs_fd_exchange_server_path(md->fd_server);
    if (strlen(path) >= UCT_CUDA_IPC_FD_SOCK_PATH_MAX) {
        ucs_warn("cuda_ipc: POSIX FD exchange socket path %s is longer than %d "
                 "characters, use a shorter directory", path,
                 UCT_CUDA_IPC_FD_SOCK_PATH_MAX - 1);
        ucs_fd_exchange_server_destroy(md->fd_server);
        md->fd_server = NULL;
        goto out_unlock;
    }

    /* The first server records the directory and the timeout for the importers,
     * and the last one to close releases the directory, see
     * uct_cuda_ipc_md_fd_server_destroy() */
    if (uct_cuda_ipc_component.num_fd_servers++ == 0) {
        ucs_strncpy_zero(local_dir, dir, UCT_CUDA_IPC_FD_SOCK_PATH_MAX);
        uct_cuda_ipc_component.fd_exchange_timeout =
                ucs_time_from_sec(config->fd_exchange_timeout);
    }

out_unlock:
    pthread_mutex_unlock(&uct_cuda_ipc_component.lock);
    return status;
}

static void uct_cuda_ipc_md_fd_server_destroy(uct_cuda_ipc_md_t *md)
{
    ucs_fd_exchange_server_destroy(md->fd_server);

    pthread_mutex_lock(&uct_cuda_ipc_component.lock);
    ucs_assert(uct_cuda_ipc_component.num_fd_servers > 0);
    if (--uct_cuda_ipc_component.num_fd_servers == 0) {
        /* Nothing is served from the directory anymore, so the next memory
         * domain can use another one */
        uct_cuda_ipc_component.fd_exchange_dir[0] = '\0';
    }
    pthread_mutex_unlock(&uct_cuda_ipc_component.lock);
}

static void uct_cuda_ipc_mem_serve_posix_fd(uct_cuda_ipc_md_t *md,
                                            uct_cuda_ipc_lkey_t *key)
{
    int fd = key->ph.handle.posix_fd.fd;
    ucs_status_t status;

    if (md->fd_server == NULL) {
        return;
    }

    /* The descriptor number is unique in this process, so it is the key */
    status = ucs_fd_exchange_server_add_fd(md->fd_server, fd, fd);
    if (status != UCS_OK) {
        return;
    }

    ucs_strncpy_zero(key->ph.handle.posix_fd.sock_path,
                     ucs_fd_exchange_server_path(md->fd_server),
                     sizeof(key->ph.handle.posix_fd.sock_path));
}

static ucs_status_t uct_cuda_ipc_mem_export_posix_fd(uct_cuda_ipc_md_t *md,
                                                     void *addr,
                                                     uct_cuda_ipc_lkey_t *key)
{
    CUmemGenericAllocationHandle alloc_handle;
    ucs_status_t status;

    status = UCT_CUDADRV_FUNC(cuMemRetainAllocationHandle(&alloc_handle, addr),
                              UCS_LOG_LEVEL_DIAG);
    if (status != UCS_OK) {
        ucs_debug("unable to export POSIX FD handle for ptr: %p", addr);
        return status;
    }

    status = UCT_CUDADRV_FUNC_LOG_ERR(cuMemExportToShareableHandle(
            &key->ph.handle.posix_fd.fd, alloc_handle,
            CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0));
    UCT_CUDADRV_FUNC_LOG_WARN(cuMemRelease(alloc_handle));
    if (status != UCS_OK) {
        ucs_debug("unable to export POSIX FD handle for ptr: %p", addr);
        return status;
    }

    key->ph.handle_type               = UCT_CUDA_IPC_KEY_HANDLE_TYPE_POSIX_FD;
    key->ph.handle.posix_fd.system_id = ucs_get_system_id();
    uct_cuda_ipc_mem_serve_posix_fd(md, key);
    ucs_trace("posix_fd export: addr=%p fd=%d pid=%d system_id=0x%" PRIx64
              " sock_path=%s", addr, key->ph.handle.posix_fd.fd, getpid(),
              key->ph.handle.posix_fd.system_id,
              key->ph.handle.posix_fd.sock_path);
    return UCS_OK;
}
#endif

#if HAVE_CUDA_FABRIC
static ucs_status_t
uct_cuda_ipc_mem_export_fabric_mempool(const void *addr,
                                       uct_cuda_ipc_lkey_t *key,
                                       CUmemoryPool mempool)
{
    ucs_status_t status;

    status = UCT_CUDADRV_FUNC(cuMemPoolExportToShareableHandle(
            (void*)&key->ph.handle.fabric_handle, mempool,
            CU_MEM_HANDLE_TYPE_FABRIC, 0), UCS_LOG_LEVEL_DIAG);
    if (status != UCS_OK) {
        ucs_debug("unable to export handle for mempool ptr: %p", addr);
        return UCS_ERR_UNSUPPORTED;
    }

    status = UCT_CUDADRV_FUNC_LOG_ERR(
            cuMemPoolExportPointer(&key->ph.ptr, (CUdeviceptr)key->d_bptr));
    if (status != UCS_OK) {
        return status;
    }

    key->ph.handle_type = UCT_CUDA_IPC_KEY_HANDLE_TYPE_MEMPOOL;
    ucs_trace("packed mempool handle and export pointer for %p", addr);
    return UCS_OK;
}

static ucs_status_t uct_cuda_ipc_mem_export_fabric(void *addr,
                                                   uct_cuda_ipc_lkey_t *key,
                                                   CUmemoryPool mempool)
{
    CUmemGenericAllocationHandle handle;
    ucs_status_t status;

    status = UCT_CUDADRV_FUNC(cuMemRetainAllocationHandle(&handle, addr),
                              UCS_LOG_LEVEL_DIAG);
    if (status == UCS_OK) {
        status = UCT_CUDADRV_FUNC_LOG_ERR(
                cuMemExportToShareableHandle(&key->ph.handle.fabric_handle,
                                             handle, CU_MEM_HANDLE_TYPE_FABRIC,
                                             0));
        UCT_CUDADRV_FUNC_LOG_WARN(cuMemRelease(handle));
        if (status != UCS_OK) {
            ucs_debug("unable to export handle for VMM ptr: %p", addr);
            return UCS_ERR_UNSUPPORTED;
        }

        key->ph.handle_type = UCT_CUDA_IPC_KEY_HANDLE_TYPE_VMM;
        ucs_trace("packed vmm fabric handle for %p", addr);
        return UCS_OK;
    }

    if (mempool == NULL) {
        return UCS_ERR_INVALID_ADDR;
    }

    return uct_cuda_ipc_mem_export_fabric_mempool(addr, key, mempool);
}
#endif /* HAVE_CUDA_FABRIC */

static ucs_status_t
uct_cuda_ipc_mem_add_reg(uct_cuda_ipc_md_t *md, void *addr,
                         uct_cuda_ipc_memh_t *memh, uct_cuda_ipc_lkey_t **key_p)
{
    uct_cuda_ipc_lkey_t *key;
    ucs_status_t status;
    int is_ctx_pushed;
    CUdevice cuda_device;
#if HAVE_CUDA_FABRIC || HAVE_DECL_SYS_PIDFD_GETFD
#define UCT_CUDA_IPC_QUERY_NUM_ATTRS 3
    CUmemoryPool mempool;
    CUpointer_attribute attr_type[UCT_CUDA_IPC_QUERY_NUM_ATTRS];
    void *attr_data[UCT_CUDA_IPC_QUERY_NUM_ATTRS];
    int legacy_capable;
    uint64_t allowed_handle_types;
#endif

    key = ucs_calloc(1, sizeof(*key), "uct_cuda_ipc_lkey_t");
    if (key == NULL) {
        return UCS_ERR_NO_MEMORY;
    }

    status = uct_cuda_ipc_check_and_push_ctx((CUdeviceptr)addr, &cuda_device,
                                             &is_ctx_pushed);
    if (status != UCS_OK) {
        goto out;
    }

    status = UCT_CUDADRV_FUNC_LOG_ERR(
            cuMemGetAddressRange(&key->d_bptr, &key->b_len, (CUdeviceptr)addr));
    if (status != UCS_OK) {
        goto out_pop_ctx;
    }

    status = UCT_CUDADRV_FUNC_LOG_ERR(cuPointerGetAttribute(&key->ph.buffer_id,
                                      CU_POINTER_ATTRIBUTE_BUFFER_ID,
                                      (CUdeviceptr)addr));
    if (status != UCS_OK) {
        goto out_pop_ctx;
    }

#if HAVE_CUDA_FABRIC || HAVE_DECL_SYS_PIDFD_GETFD
    /* cuda_ipc can handle VMM, mallocasync, and legacy pinned device so need to
     * pack appropriate handle */

    attr_type[0] = CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE;
    attr_data[0] = &legacy_capable;
    attr_type[1] = CU_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES;
    attr_data[1] = &allowed_handle_types;
    attr_type[2] = CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE;
    attr_data[2] = &mempool;

    status = UCT_CUDADRV_FUNC_LOG_ERR(
            cuPointerGetAttributes(ucs_static_array_size(attr_data), attr_type,
                attr_data, (CUdeviceptr)addr));
    if (status != UCS_OK) {
        goto out_pop_ctx;
    }

    if (legacy_capable) {
        goto legacy_path;
    }

#if HAVE_CUDA_FABRIC
    if (allowed_handle_types & CU_MEM_HANDLE_TYPE_FABRIC) {
        status = uct_cuda_ipc_mem_export_fabric(addr, key, mempool);
        if (status == UCS_OK) {
            goto common_path;
        }
        if (status != UCS_ERR_UNSUPPORTED) {
            goto out_pop_ctx;
        }
    }
#endif /* HAVE_CUDA_FABRIC */

#if HAVE_DECL_SYS_PIDFD_GETFD
    if (allowed_handle_types & CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
        status = uct_cuda_ipc_mem_export_posix_fd(md, addr, key);
        if (status == UCS_OK) {
            goto common_path;
        }
    }
#endif /* HAVE_DECL_SYS_PIDFD_GETFD */

    key->ph.handle_type = UCT_CUDA_IPC_KEY_HANDLE_TYPE_NO_IPC;
    goto common_path;
#endif /* HAVE_CUDA_FABRIC || HAVE_DECL_SYS_PIDFD_GETFD */
legacy_path:
    key->ph.handle_type = UCT_CUDA_IPC_KEY_HANDLE_TYPE_LEGACY;
    status              = UCT_CUDADRV_FUNC_LOG_ERR(
            cuIpcGetMemHandle(&key->ph.handle.legacy, (CUdeviceptr)key->d_bptr));
    if (status != UCS_OK) {
        goto out_pop_ctx;
    }

common_path:
    ucs_list_add_tail(&memh->list, &key->link);
    ucs_trace("registered addr:%p/%p length:%zd type:%u dev_num:%d "
              "buffer_id:%llu",
              addr, (void*)key->d_bptr, key->b_len, key->ph.handle_type,
              cuda_device, key->ph.buffer_id);

    memh->dev_num = cuda_device;
    *key_p        = key;
    status        = UCS_OK;

out_pop_ctx:
    uct_cuda_ipc_check_and_pop_ctx(is_ctx_pushed);
out:
    if (status != UCS_OK) {
        ucs_free(key);
    }

    return status;
}

static ucs_status_t
uct_cuda_ipc_mkey_pack(uct_md_h md, uct_mem_h tl_memh, void *address,
                       size_t length, const uct_md_mkey_pack_params_t *params,
                       void *mkey_buffer)
{
    uct_cuda_ipc_rkey_t *packed = mkey_buffer;
    uct_cuda_ipc_memh_t *memh   = tl_memh;
    uct_cuda_ipc_extended_rkey_t *ext_rkey;
    uct_cuda_ipc_lkey_t *key;
    ucs_status_t status;
#if HAVE_CUDA_FABRIC
    const uct_cuda_ipc_vmm_multi_meta_t *meta;
    uct_cuda_ipc_vmm_multi_range_t range;
#endif

    ucs_list_for_each(key, &memh->list, link) {
        if (((uintptr_t)address >= key->d_bptr) &&
            ((uintptr_t)address < (key->d_bptr + key->b_len))) {
            goto found;
        }
    }

    status = uct_cuda_ipc_mem_add_reg(ucs_derived_of(md, uct_cuda_ipc_md_t),
                                      address, memh, &key);
    if (status != UCS_OK) {
        return status;
    }

found:
    /* The packed key is sent as is, so its padding must be defined as well */
    memset(packed, 0, uct_cuda_ipc_rkey_packed_size());

    packed->pid    = memh->pid;
    packed->ph     = key->ph;
    packed->d_bptr = key->d_bptr;
    packed->b_len  = key->b_len;

#if HAVE_CUDA_FABRIC
    if ((key->ph.handle_type == UCT_CUDA_IPC_KEY_HANDLE_TYPE_VMM) &&
        (((uintptr_t)address + length) > (key->d_bptr + key->b_len))) {
        status = uct_cuda_ipc_mkey_pack_vmm_multi_chunk(memh, address, length,
                                                        &meta, &range);
        if (status != UCS_OK) {
            return status;
        }

        packed->ph.handle_type          =
                UCT_CUDA_IPC_KEY_HANDLE_TYPE_VMM_MULTI;
        packed->ph.handle.fabric_handle = meta->fabric_handle;
        memset(&packed->ph.ptr, 0, sizeof(packed->ph.ptr));
        packed->ph.vmm_multi            = range.info;
        packed->ph.pool                 = NULL;
        packed->ph.buffer_id            = meta->buffer_id;
        packed->d_bptr                  = range.d_bptr;
        packed->b_len                   = range.b_len;
    }
#endif

    ucs_assertv(((uintptr_t)address + length) <=
                        (packed->d_bptr + packed->b_len),
                "buffer 0x%lx..0x%lx region 0x%llx..0x%llx", (uintptr_t)address,
                (uintptr_t)address + length, packed->d_bptr,
                packed->d_bptr + packed->b_len);

    if (!ucs_sys_ns_is_default(UCS_SYS_NS_TYPE_PID)) {
        ext_rkey         = (uct_cuda_ipc_extended_rkey_t*)packed;
        ext_rkey->pid_ns = memh->pid_ns;

        ucs_assertv_always(!(packed->pid & UCT_CUDA_IPC_RKEY_FLAG_PID_NS),
                           "pid=%d", packed->pid);
        packed->pid |= UCT_CUDA_IPC_RKEY_FLAG_PID_NS;
    }

    return UCT_CUDADRV_FUNC_LOG_ERR(cuDeviceGetUuid(&packed->uuid,
                                                    memh->dev_num));
}

static uct_cuda_ipc_rkey_handle_t *
uct_cuda_ipc_create_rkey_handle(uint64_t flags)
{
    uct_cuda_ipc_rkey_handle_t *rkey_handle;

    rkey_handle = ucs_malloc(sizeof(*rkey_handle), "uct_cuda_ipc_rkey_handle");
    if (rkey_handle == NULL) {
        ucs_error("failed to allocate memory for uct_cuda_ipc_rkey_handle");
        return NULL;
    }

    rkey_handle->mapped_addr         = NULL;
    rkey_handle->cu_dev              = CU_DEVICE_INVALID;
    rkey_handle->cache_region        = NULL;
    rkey_handle->free_unused_mapping = !!(
            flags & UCT_RKEY_UNPACK_FLAG_FREE_UNUSED_MAPPING);
    return rkey_handle;
}

static void uct_cuda_ipc_uuid_to_string(const CUuuid *uuid, char *buffer,
                                        size_t max)
{
    const uint8_t *bytes = (const uint8_t*)uuid->bytes;

    ucs_snprintf_safe(buffer, max,
                      "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-"
                      "%02x%02x-%02x%02x%02x%02x%02x%02x",
                      bytes[0], bytes[1], bytes[2], bytes[3], bytes[4],
                      bytes[5], bytes[6], bytes[7], bytes[8], bytes[9],
                      bytes[10], bytes[11], bytes[12], bytes[13], bytes[14],
                      bytes[15]);
}

static ucs_status_t
uct_cuda_ipc_nvml_device_by_uuid(const CUuuid *uuid, nvmlDevice_t *device)
{
    char uuid_string[NVML_DEVICE_UUID_BUFFER_SIZE];

    uct_cuda_ipc_uuid_to_string(uuid, uuid_string, sizeof(uuid_string));
    return UCT_CUDA_NVML_WRAP_CALL(nvmlDeviceGetHandleByUUID, uuid_string,
                                   device);
}

ucs_ternary_auto_value_t
uct_cuda_ipc_nvml_peer_accessible(CUdevice cu_dev, const CUuuid *remote_uuid)
{
    static const nvmlGpuP2PCapsIndex_t p2p_caps[] = {NVML_P2P_CAPS_INDEX_READ,
                                                     NVML_P2P_CAPS_INDEX_WRITE};
    ucs_ternary_auto_value_t result = UCS_NO;
    nvmlDevice_t local_device, remote_device;
    nvmlGpuP2PStatus_t p2p_status;
    CUuuid local_uuid;
    unsigned i;

    if (UCT_CUDADRV_FUNC(cuDeviceGetUuid(&local_uuid, cu_dev),
                         UCS_LOG_LEVEL_DEBUG) != UCS_OK) {
        return UCS_TRY;
    }

    if (memcmp(&local_uuid, remote_uuid, sizeof(local_uuid)) == 0) {
        return UCS_YES;
    }

    if ((uct_cuda_ipc_nvml_device_by_uuid(&local_uuid, &local_device) !=
         UCS_OK) ||
        (uct_cuda_ipc_nvml_device_by_uuid(remote_uuid, &remote_device) !=
         UCS_OK)) {
        return UCS_TRY;
    }

    /* CUDA IPC has a single reachability verdict for both GET and PUT, so
     * reject the peer only if neither native P2P read nor write is supported */
    for (i = 0; i < ucs_static_array_size(p2p_caps); ++i) {
        if (UCT_CUDA_NVML_WRAP_CALL(nvmlDeviceGetP2PStatus, local_device,
                                    remote_device, p2p_caps[i],
                                    &p2p_status) != UCS_OK) {
            return UCS_TRY;
        }

        if (p2p_status == NVML_P2P_STATUS_OK) {
            return UCS_YES;
        }

        if (p2p_status == NVML_P2P_STATUS_UNKNOWN) {
            result = UCS_TRY;
        }
    }

    return result;
}

static ucs_status_t uct_cuda_ipc_access_status(uint8_t accessible)
{
    switch (accessible) {
    case UCT_CUDA_IPC_ACCESS_OK:
        return UCS_OK;
    case UCT_CUDA_IPC_ACCESS_NO_HANDLE:
        /* Only this kind of remote memory handle cannot be used */
        return UCS_ERR_UNSUPPORTED;
    default:
        return UCS_ERR_UNREACHABLE;
    }
}

static ucs_status_t
uct_cuda_ipc_is_peer_accessible(uct_cuda_ipc_component_t *component,
                                uct_cuda_ipc_unpacked_rkey_t *rkey,
                                uct_cuda_ipc_rkey_handle_t *rkey_handle,
                                CUdevice cu_dev)
{
    ucs_status_t status;
    void *mapped_addr;
    uct_cuda_ipc_dev_cache_t *cache;
    ucs_ternary_auto_value_t peer_accessible;
    uint8_t accessible;

    rkey_handle->cu_dev = cu_dev;

    pthread_mutex_lock(&component->lock);
    cache = uct_cuda_ipc_get_dev_cache(component, &rkey->super);
    if (ucs_unlikely(NULL == cache)) {
        pthread_mutex_unlock(&component->lock);
        return UCS_ERR_NO_RESOURCE;
    }

    /* use unique id for stream id; this means that relative remote
     * device number of multiple peers do not map on the same stream and reduces
     * stream sequentialization */
    rkey->stream_id = cache->dev_num;
    accessible      = cache->accessible[cu_dev];
    pthread_mutex_unlock(&component->lock);

    if (ucs_likely(accessible != UCT_CUDA_IPC_ACCESS_UNKNOWN)) {
        return uct_cuda_ipc_access_status(accessible);
    }

    /* unchecked, add to cache */
    peer_accessible = uct_cuda_ipc_nvml_peer_accessible(
            cu_dev, &rkey->super.super.uuid);
    if (peer_accessible == UCS_NO) {
        accessible = UCT_CUDA_IPC_ACCESS_UNREACHABLE;
        ucs_debug("nvml p2p check: device %d has no native p2p access to "
                  "remote memory addr %p len %zu",
                  cu_dev, (void*)rkey->super.super.d_bptr,
                  rkey->super.super.b_len);
        goto out;
    }

    /* Check if peer is reachable by trying to open memory handle. This is
     * necessary when the device is not visible through CUDA_VISIBLE_DEVICES
     * and checking peer accessibility through CUDA driver API is not
     * possible.
     * Previously, reachability was checked by opening a memory handle
     * and immediately closing it as the handle to memory handle cache
     * was not not globally visible. Doing this with multiple threads is an
     * issue as a thread may first check reachability, and later open the
     * handle, and save mapped pointer in cache as part of a put/get
     * operation. At this point another thread can then close the same
     * memory handle as part of reachability check. This leads to a
     * cuMemcpyAsync error when accessing the mapped pointer as part of
     * put/get operation.
     * Now, we immediately insert into cache to save on calling
     * OpenMemHandle for the same handle because the cache is globally
     * accessible using rkey->pid.
     * The handle is opened outside the component lock, since taking a POSIX
     * FD handle from its owner may wait for the owner process, which must not
     * stall the remote keys of other peers. The device cache lives as long as
     * the component, and threads which check the same peer at once each open
     * the handle, which the memory handle cache shares between them. */
    status = uct_cuda_ipc_map_memhandle(&rkey->super, cu_dev, &mapped_addr,
                                        &rkey_handle->cache_region,
                                        UCS_LOG_LEVEL_DEBUG);
    if (status == UCS_OK) {
        rkey_handle->mapped_addr = mapped_addr;
    }

    if ((status == UCS_OK) || (status == UCS_ERR_ALREADY_EXISTS)) {
        accessible = UCT_CUDA_IPC_ACCESS_OK;
    } else if (status == UCS_ERR_TIMED_OUT) {
        /* A timeout of the FD exchange is transient, so it is not cached and
         * the next remote key of the peer tries again */
        return UCS_ERR_UNREACHABLE;
    } else if ((peer_accessible == UCS_YES) &&
               (rkey->super.super.ph.handle_type ==
                UCT_CUDA_IPC_KEY_HANDLE_TYPE_NO_IPC)) {
        /* The devices have P2P access, but the remote buffer has no IPC
         * handle (e.g. a memory pool without an exportable handle type),
         * so other buffers of the peer may still be accessible */
        accessible = UCT_CUDA_IPC_ACCESS_NO_HANDLE;
        ucs_debug("device %d has p2p access, but remote memory addr %p "
                  "len %zu has no ipc handle",
                  cu_dev, (void*)rkey->super.super.d_bptr,
                  rkey->super.super.b_len);
    } else {
        /* The failure may be caused by missing P2P access */
        accessible = UCT_CUDA_IPC_ACCESS_UNREACHABLE;
    }

out:
    /* Another thread may have checked the same peer meanwhile, and its verdict
     * is kept */
    pthread_mutex_lock(&component->lock);
    if (cache->accessible[cu_dev] == UCT_CUDA_IPC_ACCESS_UNKNOWN) {
        cache->accessible[cu_dev] = accessible;
    }
    pthread_mutex_unlock(&component->lock);

    return uct_cuda_ipc_access_status(accessible);
}

UCS_PROFILE_FUNC(ucs_status_t, uct_cuda_ipc_rkey_unpack,
                 (component, rkey_buffer, params, rkey_p, handle_p),
                 uct_component_t *component, const void *rkey_buffer,
                 const uct_rkey_unpack_params_t *params, uct_rkey_t *rkey_p,
                 void **handle_p)
{
    uct_cuda_ipc_component_t *com     = ucs_derived_of(component,
                                                       uct_cuda_ipc_component_t);
    const uct_cuda_ipc_rkey_t *packed = rkey_buffer;
    uct_cuda_ipc_unpacked_rkey_t *unpacked;
    uct_cuda_ipc_rkey_handle_t *rkey_handle;
    ucs_sys_device_t sys_dev;
    uint64_t flags;
    CUdevice cuda_device;
    CUdevice avail_cuda_device;
    ucs_status_t status;
    const uct_cuda_ipc_extended_rkey_t *ext_rkey;

    sys_dev = UCS_PARAM_VALUE(UCT_RKEY_UNPACK_FIELD, params, sys_device,
                              SYS_DEVICE, UCS_SYS_DEVICE_ID_UNKNOWN);
    flags   = UCS_PARAM_VALUE(UCT_RKEY_UNPACK_FIELD, params, flags, FLAGS, 0);

#if HAVE_CUDA_FABRIC
    if ((packed->ph.handle_type == UCT_CUDA_IPC_KEY_HANDLE_TYPE_VMM_MULTI) &&
        !uct_cuda_ipc_vmm_multi_is_supported(&packed->ph.vmm_multi)) {
        ucs_debug("unsupported multi-chunk VMM key: version %u handle type %u",
                  packed->ph.vmm_multi.version,
                  packed->ph.vmm_multi.handle_type);
        return UCS_ERR_UNREACHABLE;
    }
#endif

    unpacked = ucs_malloc(sizeof(*unpacked), "uct_cuda_ipc_unpacked_rkey_t");
    if (NULL == unpacked) {
        ucs_error("failed to allocate memory for uct_cuda_ipc_unpacked_rkey_t");
        status = UCS_ERR_NO_MEMORY;
        goto err;
    }

    unpacked->super.super      = *packed;
    unpacked->super.super.pid &= ~UCT_CUDA_IPC_RKEY_FLAG_PID_NS;

    rkey_handle = uct_cuda_ipc_create_rkey_handle(flags);
    if (rkey_handle == NULL) {
        status = UCS_ERR_NO_MEMORY;
        goto err_free_key;
    }

    /* Check if PID NS exists before using it (for wire compatibility) */
    if (packed->pid & UCT_CUDA_IPC_RKEY_FLAG_PID_NS) {
        ext_rkey               = (uct_cuda_ipc_extended_rkey_t*)packed;
        unpacked->super.pid_ns = ext_rkey->pid_ns;
    } else {
        unpacked->super.pid_ns = ucs_sys_get_default_ns(UCS_SYS_NS_TYPE_PID);
    }

    status = uct_cuda_ctx_primary_push_avail(0, sys_dev, &cuda_device,
                                             &avail_cuda_device,
                                             UCS_LOG_LEVEL_DEBUG);
    if (status != UCS_OK) {
        status = UCS_ERR_UNREACHABLE;
        goto err_free_rkey_handle;
    }

    /* Check if peer is accessible, and if that check required mapping a memory
     * handle, save it in the rkey handle */
    status = uct_cuda_ipc_is_peer_accessible(com, unpacked, rkey_handle,
                                             avail_cuda_device);
    if (cuda_device != avail_cuda_device) {
        uct_cuda_ctx_primary_pop_and_release(avail_cuda_device);
    }
    if (status != UCS_OK) {
        goto err_free_rkey_handle;
    }

    *handle_p = rkey_handle;
    *rkey_p   = (uintptr_t) unpacked;
    return UCS_OK;

err_free_rkey_handle:
    ucs_free(rkey_handle);
err_free_key:
    ucs_free(unpacked);
err:
    return status;
}

static void uct_cuda_ipc_rkey_release_unmap_memhandle(uct_rkey_t uct_rkey,
                                                      const void *handle)
{
    const uct_cuda_ipc_rkey_handle_t *rkey_handle = handle;
    uct_cuda_ipc_extended_rkey_t *extended_rkey;
    uct_cuda_ipc_mapping_t mapping;

    if ((uct_rkey == 0) || (rkey_handle == NULL)) {
        return;
    }

    if ((rkey_handle->mapped_addr == NULL) &&
        !rkey_handle->free_unused_mapping) {
        return;
    }

    extended_rkey = (uct_cuda_ipc_extended_rkey_t*)uct_rkey;

#if HAVE_CUDA_FABRIC
    /* Views are not in the single-allocation page table, and a view at the
     * key's base may belong to another metadata buffer */
    if ((rkey_handle->mapped_addr == NULL) &&
        (extended_rkey->super.ph.handle_type ==
         UCT_CUDA_IPC_KEY_HANDLE_TYPE_VMM_MULTI)) {
        uct_cuda_ipc_unmap_unused_view(extended_rkey, rkey_handle->cu_dev);
        return;
    }
#endif

    uct_cuda_ipc_mapping_init(&mapping, extended_rkey,
                              rkey_handle->mapped_addr,
                              rkey_handle->cache_region);
    uct_cuda_ipc_unmap_memhandle(&mapping, rkey_handle->cu_dev,
                                 uct_cuda_ipc_component.enable_remote_cache &&
                                         !rkey_handle->free_unused_mapping);
}

static ucs_status_t uct_cuda_ipc_rkey_release(uct_component_t *component,
                                              uct_rkey_t rkey, void *handle)
{
    uct_cuda_ipc_rkey_release_unmap_memhandle(rkey, handle);
    ucs_free(handle);
    ucs_free((void *)rkey);
    return UCS_OK;
}

static ucs_status_t
uct_cuda_ipc_mem_reg(uct_md_h md, void *address, size_t length,
                     const uct_md_mem_reg_params_t *params, uct_mem_h *memh_p)
{
    uct_cuda_ipc_memh_t *memh;

    memh = ucs_malloc(sizeof(*memh), "uct_cuda_ipc_memh_t");
    if (NULL == memh) {
        ucs_error("failed to allocate memory for uct_cuda_ipc_memh_t");
        return UCS_ERR_NO_MEMORY;
    }

    /* dev_num is initialized during pack in uct_cuda_ipc_mem_add_reg */
    memh->dev_num = CU_DEVICE_INVALID;
    memh->pid     = getpid();
    memh->pid_ns  = ucs_sys_get_ns(UCS_SYS_NS_TYPE_PID);
    ucs_list_head_init(&memh->list);
#if HAVE_CUDA_FABRIC
    memh->reg_address = (CUdeviceptr)address;
    memh->reg_length  = length;
    memh->vmm_multi   = NULL;
#endif

    *memh_p = memh;
    return UCS_OK;
}

static ucs_status_t
uct_cuda_ipc_mem_dereg(uct_md_h md, const uct_md_mem_dereg_params_t *params)
{
    uct_cuda_ipc_md_t *cuda_md = ucs_derived_of(md, uct_cuda_ipc_md_t);
    uct_cuda_ipc_memh_t *memh  = params->memh;
    uct_cuda_ipc_lkey_t *key, *tmp;

    UCT_MD_MEM_DEREG_CHECK_PARAMS(params, 0);

#if HAVE_CUDA_FABRIC
    uct_cuda_ipc_vmm_multi_meta_destroy(memh);
#endif

    ucs_list_for_each_safe(key, tmp, &memh->list, link) {
        if (key->ph.handle_type == UCT_CUDA_IPC_KEY_HANDLE_TYPE_POSIX_FD) {
            if (key->ph.handle.posix_fd.sock_path[0] != '\0') {
                ucs_fd_exchange_server_remove_fd(cuda_md->fd_server,
                                                 key->ph.handle.posix_fd.fd);
            }

            close(key->ph.handle.posix_fd.fd);
        }
        ucs_free(key);
    }

    ucs_free(memh);
    return UCS_OK;
}

/* Set MNNVL support and the NVLink domain of the MD from the GPU fabric info */
static void uct_cuda_ipc_md_init_mnnvl(uct_cuda_ipc_md_t *md,
                                       ucs_ternary_auto_value_t mnnvl_enable)
{
#if !HAVE_NVML_FABRIC_INFO
    static int mnnvl_supported = 0;
#else
    static int mnnvl_supported = -1;
    static uint64_t nvlink_domain;
    nvmlGpuFabricInfoV_t fabric_info;
    nvmlDevice_t device;
    ucs_status_t status;
    char buf[64];
    uint64_t cluster_uuid[2];

    if (mnnvl_supported != -1) {
        goto out;
    }

    status = UCT_CUDA_NVML_WRAP_CALL(nvmlDeviceGetHandleByIndex, 0, &device);
    if (status != UCS_OK) {
        goto out_not_supported;
    }

    fabric_info.version = nvmlGpuFabricInfo_v2;
    status              = UCT_CUDA_NVML_WRAP_CALL(nvmlDeviceGetGpuFabricInfoV,
                                                  device, &fabric_info);
    if (status != UCS_OK) {
        goto out_not_supported;
    }

    ucs_debug("fabric_info: state=%u status=%u uuid=%s clique=%u",
              fabric_info.state, fabric_info.status,
              ucs_str_dump_hex(fabric_info.clusterUuid,
                               NVML_GPU_FABRIC_UUID_LEN, buf, sizeof(buf),
                               SIZE_MAX),
              fabric_info.cliqueId);

    /* Copy to avoid an unaligned access */
    UCS_STATIC_ASSERT(NVML_GPU_FABRIC_UUID_LEN == sizeof(cluster_uuid));
    memcpy(cluster_uuid, fabric_info.clusterUuid, sizeof(cluster_uuid));
    if ((fabric_info.state == NVML_GPU_FABRIC_STATE_COMPLETED) &&
        (fabric_info.status == NVML_SUCCESS) &&
        (cluster_uuid[0] | cluster_uuid[1]) != 0) {
        /* Fold the cluster UUID and clique ID into 64 bits, to keep the device
         * address short. Peers compare the folded values, so the formula is
         * part of the wire protocol and must not change between versions. */
        nvlink_domain = cluster_uuid[0] ^ cluster_uuid[1] ^
                        fabric_info.cliqueId;
        mnnvl_supported = 1;
        goto out;
    }

out_not_supported:
    mnnvl_supported = 0;
out:
    md->nvlink_domain = nvlink_domain;
#endif
    md->enable_mnnvl = mnnvl_supported;
    if ((mnnvl_enable == UCS_YES) && !mnnvl_supported) {
        ucs_error("multi-node NVLINK support is requested but not supported");
    } else {
        ucs_debug("multi-node NVLINK support is %s", mnnvl_supported ?
                  "enabled" : "disabled");
    }
}

/* Parse an unsigned number (decimal, 0x hex or 0 octal), rejecting a sign,
 * whitespace and overflow, which strtoul() would accept. *end_p is set after
 * the number. */
static ucs_status_t
uct_cuda_ipc_md_parse_ulong(const char *str, unsigned long *value_p,
                            char **end_p)
{
    if (!isdigit((unsigned char)*str)) {
        return UCS_ERR_INVALID_PARAM;
    }

    errno    = 0;
    *value_p = strtoul(str, end_p, 0);
    return (errno == 0) ? UCS_OK : UCS_ERR_INVALID_PARAM;
}

/* Parse "<domain>[:<host>]", <host> defaults to <domain> */
static ucs_status_t
uct_cuda_ipc_md_parse_nvlink_domain(const char *str, unsigned long *domain_p,
                                    unsigned long *host_p)
{
    char *end;

    if (uct_cuda_ipc_md_parse_ulong(str, domain_p, &end) != UCS_OK) {
        return UCS_ERR_INVALID_PARAM;
    }

    if (*end == '\0') {
        *host_p = *domain_p;
        return UCS_OK;
    }

    if ((*end != ':') ||
        (uct_cuda_ipc_md_parse_ulong(end + 1, host_p, &end) != UCS_OK)) {
        return UCS_ERR_INVALID_PARAM;
    }

    return (*end == '\0') ? UCS_OK : UCS_ERR_INVALID_PARAM;
}

/* Enable MNNVL and set the NVLink domain and host of the MD from the
 * "<domain>[:<host>]" configuration, instead of the GPU fabric info */
static ucs_status_t
uct_cuda_ipc_md_emulate_nvlink_domain(uct_cuda_ipc_md_t *md,
                                      const char *nvlink_domain)
{
    unsigned long domain, host;
    ucs_status_t status;

    status = uct_cuda_ipc_md_parse_nvlink_domain(nvlink_domain, &domain,
                                                 &host);
    /* Host ULONG_MAX would wrap (host + 1) in the host mix to 0 */
    if ((status != UCS_OK) || (host == ULONG_MAX)) {
        ucs_error("invalid NVLink domain '%s', expected "
                  "\"<domain>[:<host>]\" or \"auto\"", nvlink_domain);
        return UCS_ERR_INVALID_PARAM;
    }

    md->nvlink_domain = domain;
    md->enable_mnnvl  = 1;
    /* Processes with different emulated hosts look like different hosts to
     * each other, while real hosts stay distinguishable */
    md->system_uuid  ^= (host + 1) * UCT_CUDA_IPC_NVLINK_DOMAIN_HOST_MIX;
    /* Peers on other hosts are reachable only with fabric support */
    if (!uct_cuda_ipc_md_fabric_supported(md)) {
        md->imex_channel = UCT_CUDA_IPC_NVLINK_DOMAIN_IMEX_CHANNEL;
    }

    ucs_diag("emulating host %lu in NVLink domain %lu, IMEX channel %u", host,
             domain, md->imex_channel);
    return UCS_OK;
}

static void uct_cuda_ipc_md_close(uct_md_h md)
{
    uct_cuda_ipc_md_t *cuda_md = ucs_derived_of(md, uct_cuda_ipc_md_t);

#if HAVE_DECL_SYS_PIDFD_GETFD
    if (cuda_md->fd_server != NULL) {
        uct_cuda_ipc_md_fd_server_destroy(cuda_md);
    }
#endif

    ucs_free(cuda_md);
}

static ucs_status_t
uct_cuda_ipc_md_mem_elem_pack(uct_md_h md, uct_mem_h memh, uct_rkey_t rkey,
                              uct_device_mem_elem_t *mem_elem,
                              void **release_handle_p)
{
    uct_cuda_ipc_unpacked_rkey_t *key = (uct_cuda_ipc_unpacked_rkey_t*)rkey;
    uct_cuda_ipc_md_device_mem_element_t *cuda_ipc_md_mem_element =
            (uct_cuda_ipc_md_device_mem_element_t*)mem_elem;
    uct_cuda_ipc_mem_elem_release_handle_t *release_handle;
    uct_cuda_ipc_cache_region_t *cache_region;
    ucs_status_t status;
    CUdevice cuda_device;
    void *mapped_addr;

    if (UCT_CUDADRV_FUNC_LOG_DEBUG(cuCtxGetDevice(&cuda_device)) != UCS_OK) {
        return UCS_ERR_UNREACHABLE;
    }

    release_handle = ucs_malloc(sizeof(*release_handle),
                                "uct_cuda_ipc_mem_elem_release_handle");
    if (release_handle == NULL) {
        return UCS_ERR_NO_MEMORY;
    }

    status = uct_cuda_ipc_map_memhandle(&key->super, cuda_device, &mapped_addr,
                                        &cache_region, UCS_LOG_LEVEL_ERROR);
    if (ucs_unlikely(status != UCS_OK)) {
        ucs_free(release_handle);
        return status;
    }

    cuda_ipc_md_mem_element->mapped_offset =
            UCS_PTR_BYTE_DIFF(key->super.super.d_bptr, mapped_addr);

    uct_cuda_ipc_mapping_init(&release_handle->mapping, &key->super,
                              mapped_addr, cache_region);
    release_handle->cu_dev = cuda_device;
    *release_handle_p      = release_handle;

    return UCS_OK;
}

static void uct_cuda_ipc_md_mem_elem_release(uct_md_h md, void *release_handle)
{
    uct_cuda_ipc_mem_elem_release_handle_t *handle = release_handle;

    uct_cuda_ipc_unmap_memhandle(&handle->mapping, handle->cu_dev,
                                 uct_cuda_ipc_component.enable_remote_cache);
    ucs_free(handle);
}

static ucs_status_t
uct_cuda_ipc_md_open(uct_component_t *component, const char *md_name,
                     const uct_md_config_t *config, uct_md_h *md_p)
{
    static uct_md_ops_t md_ops = {
        .close              = uct_cuda_ipc_md_close,
        .query              = uct_cuda_ipc_md_query,
        .mem_alloc          = (uct_md_mem_alloc_func_t)ucs_empty_function_return_unsupported,
        .mem_free           = (uct_md_mem_free_func_t)ucs_empty_function_return_unsupported,
        .mem_advise         = (uct_md_mem_advise_func_t)ucs_empty_function_return_unsupported,
        .mem_reg            = uct_cuda_ipc_mem_reg,
        .mem_dereg          = uct_cuda_ipc_mem_dereg,
        .mem_query          = (uct_md_mem_query_func_t)ucs_empty_function_return_unsupported,
        .mkey_pack          = uct_cuda_ipc_mkey_pack,
        .mem_elem_pack      = uct_cuda_ipc_md_mem_elem_pack,
        .mem_elem_release   = uct_cuda_ipc_md_mem_elem_release,
        .mem_attach         = (uct_md_mem_attach_func_t)ucs_empty_function_return_unsupported,
        .detect_memory_type = (uct_md_detect_memory_type_func_t)ucs_empty_function_return_unsupported
    };
    uct_cuda_ipc_md_config_t *ipc_config = ucs_derived_of(config,
                                                          uct_cuda_ipc_md_config_t);
    static ucs_init_once_t init_enable_remote_cache = UCS_INIT_ONCE_INITIALIZER;
    uct_cuda_ipc_md_t* md;
    ucs_status_t status;

    UCS_INIT_ONCE(&init_enable_remote_cache) {
        uct_cuda_ipc_component.enable_remote_cache =
                ipc_config->enable_remote_cache;
    }

    if (uct_cuda_ipc_component.enable_remote_cache !=
        ipc_config->enable_remote_cache) {
        ucs_error("inconsistent CUDA IPC remote memory handle mapping cache "
                  "enable parameter");
        return UCS_ERR_INVALID_PARAM;
    }

    md = ucs_calloc(1, sizeof(*md), "uct_cuda_ipc_md");
    if (md == NULL) {
        return UCS_ERR_NO_MEMORY;
    }

    md->super.ops       = &md_ops;
    md->super.component = &uct_cuda_ipc_component.super;
    md->imex_channel    = uct_cuda_ipc_md_get_imex_channel();
    md->system_uuid     = ucs_get_system_id();
    if (uct_cuda_ipc_md_fabric_supported(md)) {
        ucs_debug("CUDA fabric IPC support is enabled, IMEX channel %u",
                  md->imex_channel);
    } else {
        ucs_debug("CUDA fabric IPC support is disabled");
    }

    if (ipc_config->enable_mnnvl == UCS_NO) {
        ucs_debug("multi-node NVLINK support is disabled");
    } else if (!strcasecmp(ipc_config->nvlink_domain, UCS_VALUE_AUTO_STR)) {
        uct_cuda_ipc_md_init_mnnvl(md, ipc_config->enable_mnnvl);
    } else {
        status = uct_cuda_ipc_md_emulate_nvlink_domain(
                md, ipc_config->nvlink_domain);
        if (status != UCS_OK) {
            ucs_free(md);
            return status;
        }
    }

    /* Peers import POSIX FD handles with pidfd_getfd(), which requires them to
     * pass the ptrace access check against this process. Export the handles
     * even if peers are not allowed: the same process, its descendants and
     * peers with CAP_SYS_PTRACE still pass the check, and other peers fall
     * back when the import fails. */
    ucs_sys_pidfd_enable_peers();

    /* The POSIX FD handle, with its socket path, must not grow the handle
     * union beyond the legacy handle, which sets the remote key size */
    UCS_STATIC_ASSERT(ucs_field_sizeof(uct_cuda_ipc_md_handle_t,
                                       handle.posix_fd) <=
                      sizeof(CUipcMemHandle));
#if HAVE_DECL_SYS_PIDFD_GETFD
    status = uct_cuda_ipc_md_fd_server_create(md, ipc_config);
    if (status != UCS_OK) {
        ucs_free(md);
        return status;
    }
#endif

    uct_cuda_ipc_cache_set_global_limits(ipc_config->cache_max_regions,
                                         ipc_config->cache_max_size);

    *md_p = &md->super;

    return UCS_OK;
}

static ucs_status_t
uct_cuda_ipc_rkey_ptr(uct_component_t *component, uct_rkey_t rkey, void *handle,
                      uint64_t remote_addr, void **local_addr_p)
{
    uct_cuda_ipc_rkey_handle_t *rkey_handle     = handle;
    uct_cuda_ipc_extended_rkey_t *extended_rkey =
            (uct_cuda_ipc_extended_rkey_t*)rkey;

    if (rkey_handle->mapped_addr != NULL) {
        *local_addr_p = uct_cuda_ipc_rkey_get_local_addr(
                &extended_rkey->super, remote_addr, rkey_handle->mapped_addr);
        return UCS_OK;
    }

    return uct_cuda_ipc_map_remote_addr(extended_rkey, remote_addr,
                                        rkey_handle->cu_dev,
                                        &rkey_handle->mapped_addr,
                                        local_addr_p,
                                        &rkey_handle->cache_region);
}

uct_cuda_ipc_component_t uct_cuda_ipc_component = {
    .super = {
        .query_md_resources = uct_cuda_base_query_md_resources,
        .md_open            = uct_cuda_ipc_md_open,
        .cm_open            = (uct_component_cm_open_func_t)ucs_empty_function_return_unsupported,
        .rkey_unpack        = uct_cuda_ipc_rkey_unpack,
        .rkey_ptr           = uct_cuda_ipc_rkey_ptr,
        .rkey_release       = uct_cuda_ipc_rkey_release,
        .rkey_compare       = uct_base_rkey_compare,
        .name               = "cuda_ipc",
        .md_config          = {
            .name           = "Cuda-IPC memory domain",
            .prefix         = "CUDA_IPC_",
            .table          = uct_cuda_ipc_md_config_table,
            .size           = sizeof(uct_cuda_ipc_md_config_t),
        },
        .cm_config          = UCS_CONFIG_EMPTY_GLOBAL_LIST_ENTRY,
        .tl_list            = UCT_COMPONENT_TL_LIST_INITIALIZER(&uct_cuda_ipc_component.super),
        .flags              = 0,
        .md_vfs_init        =
                (uct_component_md_vfs_init_func_t)ucs_empty_function
    },
    .uuid_hash              = KHASH_STATIC_INITIALIZER,
    .lock                   = PTHREAD_MUTEX_INITIALIZER,
    .enable_remote_cache    = 0
};
UCT_COMPONENT_REGISTER(&uct_cuda_ipc_component.super);

UCS_STATIC_CLEANUP {
    uct_cuda_ipc_dev_cache_t *cache;

    kh_foreach_value(&uct_cuda_ipc_component.uuid_hash, cache, {
        ucs_free(cache);
    })
    kh_destroy_inplace(cuda_ipc_uuid_hash, &uct_cuda_ipc_component.uuid_hash);
    pthread_mutex_destroy(&uct_cuda_ipc_component.lock);
}
