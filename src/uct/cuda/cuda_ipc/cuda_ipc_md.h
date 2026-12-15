/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2018-2026. ALL RIGHTS RESERVED.
 * See file LICENSE for terms.
 */

#ifndef UCT_CUDA_IPC_MD_H
#define UCT_CUDA_IPC_MD_H

#include <uct/base/uct_md.h>
#include <uct/cuda/base/cuda_md.h>
#include <uct/cuda/base/cuda_iface.h>
#include <ucs/datastruct/khash.h>
#include <ucs/type/spinlock.h>
#include <ucs/config/types.h>
#include <ucs/sys/fd_exchange.h>


/* Maximal length of the FD exchange socket path in a POSIX FD handle, which
 * leaves 32 characters for the exchange directory. The handle must not grow
 * beyond the legacy IPC handle, which sets the size of the remote key on the
 * wire. */
#define UCT_CUDA_IPC_FD_SOCK_PATH_MAX 48


typedef enum {
    UCT_CUDA_IPC_KEY_HANDLE_TYPE_NO_IPC = 0,
    UCT_CUDA_IPC_KEY_HANDLE_TYPE_LEGACY, /* cudaMalloc memory */
    UCT_CUDA_IPC_KEY_HANDLE_TYPE_VMM, /* cuMemCreate memory */
    UCT_CUDA_IPC_KEY_HANDLE_TYPE_MEMPOOL, /* cudaMallocAsync memory */
    UCT_CUDA_IPC_KEY_HANDLE_TYPE_POSIX_FD, /* POSIX file descriptor */
    UCT_CUDA_IPC_KEY_HANDLE_TYPE_VMM_MULTI, /* Multi-chunk VMM memory */
} uct_cuda_ipc_key_handle_t;


#if HAVE_CUDA_FABRIC
/**
 * @brief Handle type of the metadata buffer and allocations
 */
typedef enum {
    UCT_CUDA_IPC_VMM_MULTI_HANDLE_FABRIC = 0 /* Fabric handle */
} uct_cuda_ipc_vmm_multi_handle_t;


/**
 * @brief Inline description of the metadata of a multi-chunk VMM key
 */
typedef struct {
    uint8_t  version;
    uint8_t  handle_type; /* uct_cuda_ipc_vmm_multi_handle_t */
    uint8_t  reserved[2];
    uint16_t first_chunk;
    uint16_t num_chunks;
    size_t   meta_size;
} uct_cuda_ipc_vmm_multi_info_t;


typedef struct uct_cuda_ipc_vmm_multi_meta uct_cuda_ipc_vmm_multi_meta_t;
#endif


typedef struct uct_cuda_ipc_md_handle {
    uct_cuda_ipc_key_handle_t handle_type;
    union {
        CUipcMemHandle        legacy;        /* Legacy IPC handle */
#if HAVE_CUDA_FABRIC
        CUmemFabricHandle     fabric_handle; /* VMM/Mallocasync export handle */
#endif
        struct {
            int               fd;            /* POSIX file descriptor */
            uint64_t          system_id;     /* Machine identifier for
                                                same-machine verification */
            /* FD exchange server socket of the owner process, empty if the
             * descriptor is available only through pidfd_getfd() */
            char              sock_path[UCT_CUDA_IPC_FD_SOCK_PATH_MAX];
        } posix_fd;
    } handle;
#if HAVE_CUDA_FABRIC
    union {
        CUmemPoolPtrExportData        ptr;
        uct_cuda_ipc_vmm_multi_info_t vmm_multi;
    };
    CUmemoryPool              pool;
#endif
    unsigned long long        buffer_id;
} uct_cuda_ipc_md_handle_t;


/* Channels are character devices numbered by their minor, which is below 2^20 */
#define UCT_CUDA_IPC_IMEX_CHANNEL_INVALID UINT32_MAX


/**
 * @brief cuda ipc MD descriptor
 */
typedef struct uct_cuda_ipc_md {
    uct_md_t                 super;             /**< Domain info */
    int                      enable_mnnvl;      /**< Multi-node NVLINK support status */
    /** IMEX channel used to export and import fabric handles. Fabric handles
     *  can be imported only by a process which has access to the same
     *  channel. */
    uint32_t                 imex_channel;
    /** NVLink domain of the GPU fabric, valid if enable_mnnvl. GPUs on
     *  different nodes can reach each other over multi-node NVLINK only if
     *  both are equal. */
    uint64_t                 nvlink_domain;
    /** Identifies this host to cuda_ipc peers */
    uint64_t                 system_uuid;
    /* Serves POSIX FD handles to peers which cannot use pidfd_getfd(), NULL
     * if disabled */
    ucs_fd_exchange_server_t *fd_server;
} uct_cuda_ipc_md_t;


static UCS_F_ALWAYS_INLINE int
uct_cuda_ipc_md_fabric_supported(const uct_cuda_ipc_md_t *md)
{
    return md->imex_channel != UCT_CUDA_IPC_IMEX_CHANNEL_INVALID;
}


typedef struct {
    uint8_t type;     /**< uct_cuda_ipc_key_handle_t */
    uint8_t is_local; /**< 1 if the key is local (PID+PID_NS), 0 otherwise */
    CUuuid  uuid;     /**< GPU Device UUID */
} uct_cuda_ipc_uuid_hash_key_t;


/* Accessibility of a remote device from a local device, cached in
 * uct_cuda_ipc_dev_cache_t */
typedef enum {
    /* Not checked yet */
    UCT_CUDA_IPC_ACCESS_UNKNOWN = 0,
    /* Remote memory handles can be mapped */
    UCT_CUDA_IPC_ACCESS_OK,
    /* NVML reports P2P access, but the remote buffer has no IPC handle, so
     * other memory of the same peer may still be accessible, and vice versa */
    UCT_CUDA_IPC_ACCESS_NO_HANDLE,
    /* The remote device is not accessible: NVML reports no native P2P access,
     * or mapping a remote memory handle failed */
    UCT_CUDA_IPC_ACCESS_UNREACHABLE
} uct_cuda_ipc_access_t;


typedef struct {
    /* GPU Device number */
    int     dev_num;
    /* Cache of accessible devices (uct_cuda_ipc_access_t) */
    uint8_t accessible[0];
} uct_cuda_ipc_dev_cache_t;


ucs_ternary_auto_value_t
uct_cuda_ipc_nvml_peer_accessible(CUdevice cu_dev, const CUuuid *remote_uuid);


static UCS_F_ALWAYS_INLINE int
uct_cuda_ipc_uuid_equals(uct_cuda_ipc_uuid_hash_key_t key1,
                         uct_cuda_ipc_uuid_hash_key_t key2)
{
    int64_t *a64 = (int64_t *)key1.uuid.bytes;
    int64_t *b64 = (int64_t *)key2.uuid.bytes;

    return (key1.type == key2.type) && (key1.is_local == key2.is_local) &&
           (a64[0] == b64[0]) && (a64[1] == b64[1]);
}


static UCS_F_ALWAYS_INLINE khint32_t
uct_cuda_ipc_uuid_hash_func(uct_cuda_ipc_uuid_hash_key_t key)
{
    int64_t *i64 = (int64_t *)key.uuid.bytes;
    return kh_int64_hash_func(i64[0] ^ i64[1] ^ (key.type << 1) ^ key.is_local);
}


KHASH_INIT(cuda_ipc_uuid_hash, uct_cuda_ipc_uuid_hash_key_t,
           uct_cuda_ipc_dev_cache_t*, 1, uct_cuda_ipc_uuid_hash_func,
           uct_cuda_ipc_uuid_equals);


/**
 * @brief cuda ipc component extension
 */
typedef struct {
    uct_component_t             super;
    khash_t(cuda_ipc_uuid_hash) uuid_hash;
    pthread_mutex_t             lock;
    /** Enable remote IPC memory handle mapping cache */
    int                         enable_remote_cache;
    /** Directory of the POSIX FD exchange of this process, empty if disabled.
        Importers take descriptors only from sockets under it. */
    char                        fd_exchange_dir[UCT_CUDA_IPC_FD_SOCK_PATH_MAX];
    /** Number of memory domains which serve descriptors from fd_exchange_dir.
        The directory is released when the last one closes. */
    unsigned                    num_fd_servers;
    /** Time to wait for a descriptor from its owner through the exchange */
    ucs_time_t                  fd_exchange_timeout;
} uct_cuda_ipc_component_t;

extern uct_cuda_ipc_component_t uct_cuda_ipc_component;

/**
 * @brief cuda ipc domain configuration.
 */
typedef struct uct_cuda_ipc_md_config {
    uct_md_config_t          super;
    ucs_ternary_auto_value_t enable_mnnvl;
    /** Emulated NVLink domain and host, "<domain>[:<host>]" or "auto" */
    char                     *nvlink_domain;
    unsigned long            cache_max_regions; /**< Max cached IPC regions per peer */
    size_t                   cache_max_size;    /**< Max total cached IPC mapping size */
    /** Enable remote IPC memory handle mapping cache */
    int                      enable_remote_cache;
    /** Shared directory for the POSIX FD handle exchange, empty to disable */
    char                     *fd_exchange_dir;
    /** Time to wait for a POSIX FD handle through the exchange, in seconds */
    double                   fd_exchange_timeout;
} uct_cuda_ipc_md_config_t;


/**
 * @brief list of cuda ipc regions registered for memh
 */
typedef struct {
    pid_t           pid;     /* PID as key to resolve peer_map hash */
    ucs_sys_ns_t    pid_ns;  /* PID namespace */
    int             dev_num; /* GPU Device number */
    ucs_list_link_t list;
#if HAVE_CUDA_FABRIC
    CUdeviceptr     reg_address; /* Registered range start */
    size_t          reg_length;  /* Registered range length */
    /* Multi-chunk VMM metadata */
    uct_cuda_ipc_vmm_multi_meta_t *vmm_multi;
#endif
} uct_cuda_ipc_memh_t;


/**
 * @brief cudar ipc region registered for exposure
 */
typedef struct {
    uct_cuda_ipc_md_handle_t  ph;     /* Memory handle of GPU memory */
    CUdeviceptr               d_bptr; /* Allocation base address */
    size_t                    b_len;  /* Allocation size */
    ucs_list_link_t           link;
} uct_cuda_ipc_lkey_t;


/**
 * @brief cuda ipc remote key for put/get
 */
typedef struct {
    uct_cuda_ipc_md_handle_t  ph;      /* Memory handle of GPU memory */
    pid_t                     pid;     /* PID as key to resolve peer_map hash */
    CUdeviceptr               d_bptr;  /* Allocation base address */
    size_t                    b_len;   /* Allocation size */
    CUuuid                    uuid;    /* GPU Device UUID */
} uct_cuda_ipc_rkey_t;


/**
 * @brief cuda ipc extended remote key
 */
typedef struct {
    uct_cuda_ipc_rkey_t super;
    ucs_sys_ns_t        pid_ns; /* PID namespace */
} uct_cuda_ipc_extended_rkey_t;


typedef struct {
    uct_cuda_ipc_extended_rkey_t super;
    int                          stream_id;
} uct_cuda_ipc_unpacked_rkey_t;

#endif
