/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2025-2026. ALL RIGHTS RESERVED.
*
* See file LICENSE for terms.
*/

#ifndef UCT_GDAKI_CUH_H
#define UCT_GDAKI_CUH_H

#include "gdaki_dev.h"

#include <infiniband/mlx5dv.h> /* TODO add to gpunetio */
#include <cuda.h>              /* TODO add to gpunetio */
#include "gpunetio/device/doca_gpunetio_dev_verbs_qp.cuh"
#include "common.cuh"
#include <cooperative_groups.h>
#include <cuda/atomic>

#define UCT_RC_GDA_RESV_WQE_NO_RESOURCE -1ULL
#define UCT_RC_GDA_WQE_ERR              UCS_BIT(63)
#define UCT_RC_GDA_WQE_MASK             UCS_MASK(63)

/* A CTA-shared QP requires all concurrent submitters to use the same block
 * and sharing mode, including flush. */
#ifndef UCT_RC_GDAKI_RESOURCE_SHARING_MODE
#define UCT_RC_GDAKI_RESOURCE_SHARING_MODE \
    DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU
#endif

template<doca_gpu_dev_verbs_resource_sharing_mode sharing_mode>
struct uct_rc_gdaki_scope {
    static constexpr bool cta = sharing_mode ==
                                DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_CTA;
    static_assert(cta || (sharing_mode ==
                          DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU),
                  "GDAKI QPs require CTA or GPU resource sharing");

    static constexpr cuda::thread_scope thread_scope =
            cta ? cuda::thread_scope_block : cuda::thread_scope_device;
};

#ifndef UCT_RC_GDA_USE_LDG
#define UCT_RC_GDA_USE_LDG 0
#endif

template <typename T>
UCS_F_DEVICE T uct_rc_mlx5_load_const(const T *ptr) {
#if UCT_RC_GDA_USE_LDG
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

UCS_F_DEVICE uint32_t uct_rc_mlx5_gda_wqe_idx_inc_mask(uint32_t wqe_idx,
                                                       uint32_t increment)
{
    return (wqe_idx + increment) & DOCA_GPUNETIO_VERBS_WQE_PI_MASK;
}

UCS_F_DEVICE uct_rc_gdaki_dev_qp_t *
uct_rc_mlx5_gda_get_qp(uct_rc_gdaki_dev_ep_t *ep, unsigned cid)
{
    return ep->qps + cid;
}

UCS_F_DEVICE void *uct_rc_mlx5_gda_get_wqe_ptr(uct_rc_gdaki_dev_ep_t *ep,
                                               unsigned cid, uint16_t wqe_idx)
{
    const uint16_t wqe_num    = uct_rc_mlx5_load_const(&ep->sq_wqe_num);
    const uintptr_t wqe_addr  = uct_rc_mlx5_load_const((uintptr_t*)&ep->sq_wqe_daddr);
    const uint32_t idx        = wqe_idx & (wqe_num - 1);
    return (void*)(wqe_addr + cid * uct_rc_mlx5_load_const(&ep->wq_stride) +
                   (idx << DOCA_GPUNETIO_IB_MLX5_WQE_SQ_SHIFT));
}

UCS_F_DEVICE uint16_t uct_rc_mlx5_gda_bswap16(uint16_t x)
{
    uint32_t ret;
    asm volatile("{\n\t"
                 ".reg .b32 mask;\n\t"
                 ".reg .b32 ign;\n\t"
                 "mov.b32 mask, 0x1;\n\t"
                 "prmt.b32 %0, %1, ign, mask;\n\t"
                 "}"
                 : "=r"(ret)
                 : "r"((uint32_t)x));
    return ret;
}

UCS_F_DEVICE uint64_t uct_rc_mlx5_gda_parse_cqe(uct_rc_gdaki_dev_ep_t *ep,
                                                unsigned cid, uint16_t *wqe_cnt,
                                                uint8_t *opcode)
{
    uct_rc_gdaki_dev_qp_t *qp = uct_rc_mlx5_gda_get_qp(ep, cid);
    auto *cqe64               = reinterpret_cast<mlx5_cqe64*>(qp->cq_buff);
    uint32_t *data_ptr        = (uint32_t*)&cqe64->wqe_counter;
    uint32_t data             = READ_ONCE(*data_ptr);
    uint64_t rsvd_idx         = READ_ONCE(qp->sq_rsvd_index);

    *wqe_cnt = uct_rc_mlx5_gda_bswap16(data);
    if (opcode != nullptr) {
        *opcode = data >> 28;
    }

    return rsvd_idx - ((rsvd_idx - *wqe_cnt) & 0xffff);
}

template<doca_gpu_dev_verbs_resource_sharing_mode sharing_mode>
UCS_F_DEVICE uint64_t
uct_rc_mlx5_gda_refresh_rsvd_limit(uct_rc_gdaki_dev_ep_t *ep, unsigned cid)
{
    using scope = uct_rc_gdaki_scope<sharing_mode>;
    uct_rc_gdaki_dev_qp_t *qp = uct_rc_mlx5_gda_get_qp(ep, cid);
    uint64_t pi;

    if (scope::cta) {
        uint16_t wqe_cnt;

        pi = uct_rc_mlx5_gda_parse_cqe(ep, cid, &wqe_cnt, nullptr);
    } else {
        cuda::atomic_ref<uint64_t, scope::thread_scope> rsvd_ref(
                qp->sq_rsvd_index);
        auto *cqe = reinterpret_cast<mlx5_cqe64*>(qp->cq_buff);

        /* A delayed poller must decode the CQE against its earlier SQ index. */
        const uint64_t rsvd_idx = rsvd_ref.load(cuda::memory_order_acquire);
        const uint32_t data     = READ_ONCE(
                *reinterpret_cast<uint32_t*>(&cqe->wqe_counter));
        const uint64_t delta =
                (rsvd_idx - uct_rc_mlx5_gda_bswap16(data)) & 0xffff;
        if (((data >> 28) == DOCA_GPUNETIO_IB_MLX5_CQE_INVALID) ||
            (delta > rsvd_idx)) {
            cuda::atomic_ref<uint64_t, scope::thread_scope> limit_ref(
                    qp->sq_rsvd_limit);

            return limit_ref.load(cuda::memory_order_relaxed);
        }
        pi = rsvd_idx - delta;
    }

    const uint64_t limit = pi + ep->sq_wqe_num + 1;
    const uint64_t old_limit =
            doca_gpu_dev_verbs_atomic_max<uint64_t, sharing_mode>(
                    &qp->sq_rsvd_limit, limit);
    return (old_limit > limit) ? old_limit : limit;
}

template<doca_gpu_dev_verbs_resource_sharing_mode sharing_mode>
UCS_F_DEVICE uint64_t uct_rc_mlx5_gda_reserv_wqe_thread(
        uct_rc_gdaki_dev_ep_t *ep, unsigned cid, unsigned count)
{
    using scope = uct_rc_gdaki_scope<sharing_mode>;
    uct_rc_gdaki_dev_qp_t *qp = uct_rc_mlx5_gda_get_qp(ep, cid);
    cuda::atomic_ref<uint64_t, scope::thread_scope> rsvd_ref(qp->sq_rsvd_index);
    cuda::atomic_ref<uint64_t, scope::thread_scope> limit_ref(qp->sq_rsvd_limit);

    if (scope::cta) {
        const uint64_t wqe_base =
                rsvd_ref.fetch_add(count, cuda::memory_order_relaxed);
        const uint64_t wqe_end = wqe_base + count;
        uint64_t limit         = limit_ref.load(cuda::memory_order_relaxed);

        while (wqe_end > limit) {
            limit = uct_rc_mlx5_gda_refresh_rsvd_limit<sharing_mode>(ep, cid);
            if (wqe_end <= limit) {
                break;
            }

            uint64_t wqe_next = wqe_end;
            if (rsvd_ref.compare_exchange_strong(wqe_next, wqe_base,
                                                 cuda::memory_order_relaxed)) {
                return UCT_RC_GDA_RESV_WQE_NO_RESOURCE;
            }
            limit = limit_ref.load(cuda::memory_order_relaxed);
        }

        return wqe_base;
    }

    uint64_t wqe_base = rsvd_ref.load(cuda::memory_order_relaxed);
    uint64_t limit    = limit_ref.load(cuda::memory_order_relaxed);
    uint64_t wqe_end;

    do {
        wqe_end = wqe_base + count;
        if (wqe_end > limit) {
            limit = uct_rc_mlx5_gda_refresh_rsvd_limit<sharing_mode>(ep, cid);
            if (wqe_end > limit) {
                return UCT_RC_GDA_RESV_WQE_NO_RESOURCE;
            }
        }
    } while (!rsvd_ref.compare_exchange_weak(wqe_base, wqe_end,
                                            cuda::memory_order_relaxed));

    return wqe_base;
}

template<ucs_device_level_t level,
         doca_gpu_dev_verbs_resource_sharing_mode sharing_mode>
UCS_F_DEVICE void
uct_rc_mlx5_gda_reserv_wqe(uct_rc_gdaki_dev_ep_t *ep, unsigned cid,
                           unsigned count, unsigned lane_id, uint64_t &wqe_base)
{
    if (lane_id == 0) {
        wqe_base = uct_rc_mlx5_gda_reserv_wqe_thread<sharing_mode>(ep, cid,
                                                                   count);
    }

    if (level == UCS_DEVICE_LEVEL_WARP) {
        wqe_base = __shfl_sync(0xffffffff, wqe_base, 0);
    } else if (level == UCS_DEVICE_LEVEL_BLOCK) {
        __syncthreads();
    }
}

UCS_F_DEVICE void uct_rc_mlx5_gda_wqe_prepare_put_or_atomic(
        void *wqe_ptr, uint16_t wqe_idx, uint32_t qpn_ds, uint32_t opcode,
        unsigned ctrl_flags, uint64_t raddr, uint32_t rkey, uint64_t laddr,
        uint32_t lkey, uint32_t bytes, bool is_atomic, uint64_t add,
        uint32_t immediate)
{
    uint64_t *dseg_ptr  = (uint64_t*)wqe_ptr + 4 + 2 * is_atomic;
    uint64_t *cseg_ptr  = (uint64_t*)wqe_ptr;
    uint64_t *rseg_ptr  = (uint64_t*)wqe_ptr + 2;
    uint64_t *atseg_ptr = (uint64_t*)wqe_ptr + 4;
    struct doca_gpu_dev_verbs_wqe_ctrl_seg cseg;
    struct mlx5_wqe_raddr_seg rseg;
    struct mlx5_wqe_data_seg dseg;
    struct mlx5_wqe_atomic_seg atseg;

    cseg.opmod_idx_opcode = doca_gpu_dev_verbs_bswap32(
            ((uint32_t)wqe_idx << DOCA_GPUNETIO_VERBS_WQE_IDX_SHIFT) | opcode);
    /* The pre-encoded QPN leaves the highest byte free for the segment count. */
    cseg.qpn_ds           = qpn_ds | ((3u + is_atomic) << 24);
    cseg.fm_ce_se         = ctrl_flags;
    cseg.imm              = doca_gpu_dev_verbs_bswap32(immediate);

    rseg.raddr = doca_gpu_dev_verbs_bswap64(raddr);
    rseg.rkey  = rkey;

    dseg.byte_count = doca_gpu_dev_verbs_bswap32(bytes);
    dseg.lkey       = lkey;
    dseg.addr       = doca_gpu_dev_verbs_bswap64(laddr);

    if (is_atomic) {
        atseg.swap_add = doca_gpu_dev_verbs_bswap64(add);
        doca_gpu_dev_verbs_store_wqe_seg(atseg_ptr, (uint64_t*)&(atseg));
    }

    doca_gpu_dev_verbs_store_wqe_seg(cseg_ptr, (uint64_t*)&(cseg));
    doca_gpu_dev_verbs_store_wqe_seg(rseg_ptr, (uint64_t*)&(rseg));
    doca_gpu_dev_verbs_store_wqe_seg(dseg_ptr, (uint64_t*)&(dseg));
}

UCS_F_DEVICE void uct_rc_mlx5_gda_wqe_prepare_nop(
        uct_rc_gdaki_dev_ep_t *ep, void *wqe_ptr, uint16_t wqe_idx,
        unsigned ctrl_flags, unsigned cid)
{
    const uct_rc_gdaki_dev_qp_t *qp = uct_rc_mlx5_gda_get_qp(ep, cid);
    doca_gpunetio_ib_mlx5_wqe_ctrl_seg cseg;

    cseg.opmod_idx_opcode = doca_gpu_dev_verbs_bswap32(
            ((uint32_t)wqe_idx << DOCA_GPUNETIO_VERBS_WQE_IDX_SHIFT) |
            DOCA_GPUNETIO_IB_MLX5_OPCODE_NOP);
    cseg.qpn_ds   = doca_gpu_dev_verbs_bswap32((qp->sq_num << 8) | 1);
    cseg.fm_ce_se = ctrl_flags;

    doca_gpu_dev_verbs_store_wqe_seg(
            static_cast<uint64_t*>(wqe_ptr),
            reinterpret_cast<uint64_t*>(&cseg));
}

UCS_F_DEVICE bool uct_rc_mlx5_gda_sq_boundary(const uct_rc_gdaki_dev_ep_t *ep,
                                              uint64_t wqe_base,
                                              uint64_t wqe_next)
{
    return (wqe_base ^ wqe_next) & uct_rc_mlx5_load_const(&ep->sq_wqe_num);
}

template<doca_gpu_dev_verbs_resource_sharing_mode sharing_mode>
UCS_F_DEVICE void
uct_rc_mlx5_gda_db(uct_rc_gdaki_dev_ep_t *ep, uct_rc_gdaki_dev_qp_t *qp,
                   uint32_t qpn_ds, uint64_t *db_ptr, uint64_t wqe_base,
                   unsigned count, uint64_t flags)
{
    using scope = uct_rc_gdaki_scope<sharing_mode>;
    cuda::atomic_ref<uint64_t, scope::thread_scope> ref(qp->sq_ready_index);
    constexpr bool cta_sharing = scope::cta;
    const uint64_t wqe_next = wqe_base + count;
    const bool skip_db         = !(flags & UCT_DEVICE_FLAG_NODELAY) &&
                                 !uct_rc_mlx5_gda_sq_boundary(ep, wqe_base, wqe_next);

    if (!cta_sharing && skip_db) {
        doca_gpu_dev_verbs_fence_release<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU>();
        const uint64_t wqe_base_orig = wqe_base;
        while (!ref.compare_exchange_strong(wqe_base, wqe_next,
                                            cuda::memory_order_relaxed)) {
            wqe_base = wqe_base_orig;
        }
    } else {
        /* Only the producer holding this ticket can advance the ready index. */
        while (ref.load(cta_sharing ? cuda::memory_order_acquire :
                                      cuda::memory_order_relaxed) != wqe_base) {
        }

        if (!skip_db) {
            auto dbrec_ptr = &qp->qp_dbrec[MLX5_SND_DBR];

            doca_gpu_dev_common_ring_db(db_ptr, qpn_ds, wqe_next);
            doca_gpu_dev_common_update_dbr(dbrec_ptr, wqe_next);
            doca_gpu_dev_common_ring_db(db_ptr, qpn_ds, wqe_next);
        }

        ref.store(wqe_next, cta_sharing ? cuda::memory_order_release :
                                          cuda::memory_order_relaxed);
    }

    if (!cta_sharing || !skip_db) {
        doca_gpu_dev_verbs_fence_acquire<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_CTA>();
    }
}

UCS_F_DEVICE bool
uct_rc_mlx5_gda_fc(const uct_rc_gdaki_dev_ep_t *ep, uint16_t wqe_idx)
{
    return !(wqe_idx & ep->sq_fc_mask);
}

template<ucs_device_level_t level,
         doca_gpu_dev_verbs_resource_sharing_mode sharing_mode>
UCS_F_DEVICE ucs_status_t uct_rc_mlx5_gda_ep_single(
        uct_rc_gdaki_dev_ep_t *ep, uct_rc_gdaki_dev_qp_t *qp,
        const void *address, uint32_t lkey, uint64_t remote_address,
        uint32_t rkey, size_t length, unsigned cid, uint32_t qpn_ds,
        uint64_t *db_ptr, uint64_t flags, uct_device_completion_t *tl_comp,
        uint32_t opcode, bool is_atomic, uint64_t add, uint32_t immediate)
{
    uct_rc_gda_completion_t *comp = &tl_comp->rc_gda;
    unsigned cflag                = 0;
    uint64_t wqe_base;
    unsigned lane_id;
    unsigned num_lanes;

    uct_dev_exec_init<level>(lane_id, num_lanes);
    uct_rc_mlx5_gda_reserv_wqe<level, sharing_mode>(ep, cid, 1, lane_id,
                                                    wqe_base);
    if (wqe_base == UCT_RC_GDA_RESV_WQE_NO_RESOURCE) {
        return UCS_ERR_NO_RESOURCE;
    }

    if (lane_id == 0) {
        uint16_t wqe_idx = (uint16_t)wqe_base;
        /* Return the final credit before the next deferred batch fills the SQ. */
        if ((comp != nullptr) || uct_rc_mlx5_gda_fc(ep, wqe_idx) ||
            uct_rc_mlx5_gda_sq_boundary(ep, wqe_base, wqe_base + 1)) {
            cflag = DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_UPDATE;
            if (comp != nullptr) {
                comp->wqe_idx    = wqe_base;
                comp->channel_id = cid;
                comp->sys_scope  = (opcode == MLX5_OPCODE_RDMA_READ);
            }
        }

        auto *wqe = uct_rc_mlx5_gda_get_wqe_ptr(ep, cid, wqe_idx);
        uct_rc_mlx5_gda_wqe_prepare_put_or_atomic(wqe, wqe_idx, qpn_ds, opcode,
                                                  cflag, remote_address, rkey,
                                                  reinterpret_cast<uint64_t>(
                                                          address),
                                                  lkey, length, is_atomic, add,
                                                  immediate);
    }

    uct_dev_sync<level>();

    if (lane_id == 0) {
        uct_rc_mlx5_gda_db<sharing_mode>(ep, qp, qpn_ds, db_ptr, wqe_base, 1,
                                         flags);
    }

    uct_dev_sync<level>();
    return UCS_INPROGRESS;
}

template<ucs_device_level_t level,
         doca_gpu_dev_verbs_resource_sharing_mode sharing_mode =
                 UCT_RC_GDAKI_RESOURCE_SHARING_MODE>
UCS_F_DEVICE ucs_status_t uct_rc_mlx5_gda_ep_put(
        uct_device_ep_h tl_ep, const uct_device_mem_elem_t *src_uct_elem,
        const uct_device_mem_elem_t *tl_mem_elem, const void *address,
        uint64_t remote_address, size_t length, unsigned channel_id,
        uint64_t flags, uct_device_completion_t *comp)
{
    auto ep       = reinterpret_cast<uct_rc_gdaki_dev_ep_t*>(tl_ep);
    auto mem_elem = reinterpret_cast<const uct_ib_md_device_mem_element_t*>(
            tl_mem_elem);
    auto local_mem_elem =
            reinterpret_cast<const uct_ib_md_device_mem_element_t*>(
                    src_uct_elem);
    auto cid = channel_id & ep->channel_mask;
    auto *qp              = uct_rc_mlx5_gda_get_qp(ep, cid);
    const uint32_t qpn_ds = uct_rc_mlx5_load_const(&qp->qpn_ds);
    auto *db_ptr          = reinterpret_cast<uint64_t*>(uct_rc_mlx5_load_const(
            reinterpret_cast<const uintptr_t*>(&qp->sq_db)));

    return uct_rc_mlx5_gda_ep_single<level, sharing_mode>(
            ep, qp, address, local_mem_elem->lkey, remote_address,
            mem_elem->rkey, length, cid, qpn_ds, db_ptr, flags, comp,
            MLX5_OPCODE_RDMA_WRITE, false, 0, 0);
}

template<ucs_device_level_t level,
         doca_gpu_dev_verbs_resource_sharing_mode sharing_mode =
                 UCT_RC_GDAKI_RESOURCE_SHARING_MODE>
UCS_F_DEVICE ucs_status_t uct_rc_mlx5_gda_ep_put_with_notif(
        uct_device_ep_h tl_ep, const uct_device_mem_elem_t *src_uct_elem,
        const uct_device_mem_elem_t *tl_mem_elem, const void *address,
        uint64_t remote_address, size_t length, uint32_t notif,
        unsigned channel_id, uint64_t flags, uct_device_completion_t *comp)
{
    auto ep       = reinterpret_cast<uct_rc_gdaki_dev_ep_t*>(tl_ep);
    auto mem_elem = reinterpret_cast<const uct_ib_md_device_mem_element_t*>(
            tl_mem_elem);
    auto local_mem_elem =
            reinterpret_cast<const uct_ib_md_device_mem_element_t*>(
                    src_uct_elem);
    auto cid = channel_id & ep->channel_mask;

    if (ucs_unlikely(!ep->remote_rx_notif)) {
        return UCS_ERR_UNSUPPORTED;
    }

    auto *qp              = uct_rc_mlx5_gda_get_qp(ep, cid);
    const uint32_t qpn_ds = uct_rc_mlx5_load_const(&qp->qpn_ds);
    auto *db_ptr          = reinterpret_cast<uint64_t*>(uct_rc_mlx5_load_const(
            reinterpret_cast<const uintptr_t*>(&qp->sq_db)));

    return uct_rc_mlx5_gda_ep_single<level, sharing_mode>(
            ep, qp, address, local_mem_elem->lkey, remote_address,
            mem_elem->rkey, length, cid, qpn_ds, db_ptr, flags, comp,
            MLX5_OPCODE_RDMA_WRITE_IMM, false, 0, notif);
}

UCS_F_DEVICE void uct_rc_mlx5_gda_publish_rx(uct_rc_gdaki_dev_qp_t *qp,
                                             uint32_t cq_ci, uint32_t rq_pi)
{
    // Equal CQ/RQ depths: new RQ credits enable reuse of consumed CQ slots.
    // The RQ release orders prior CQE reads and the CQ DBR update before reuse.
    const uint32_t cq_db = doca_gpu_dev_verbs_bswap32(cq_ci & 0x00ffffffu);
    asm volatile("st.relaxed.sys.global.b32 [%0], %1;" ::"l"(
                         &qp->rx_cq_dbrec[0]),
                 "r"(cq_db)
                 : "memory");
    const uint32_t rq_db = doca_gpu_dev_verbs_bswap32(rq_pi & 0xffffu);
    asm volatile("st.release.sys.global.b32 [%0], %1;" ::"l"(
                         &qp->qp_dbrec[MLX5_RCV_DBR]),
                 "r"(rq_db)
                 : "memory");
}

UCS_F_DEVICE ucs_status_t uct_rc_mlx5_gda_ep_read_notif(uct_device_ep_h tl_ep,
                                                        unsigned channel_id,
                                                        uint64_t notif_index,
                                                        uint32_t *notif)
{
    auto ep              = reinterpret_cast<uct_rc_gdaki_dev_ep_t*>(tl_ep);
    auto cid             = channel_id & ep->channel_mask;
    auto qp              = uct_rc_mlx5_gda_get_qp(ep, cid);
    const unsigned depth = ep->rq_wqe_num;
    if (depth < 2) {
        return UCS_ERR_UNSUPPORTED;
    }
    // The CQ continues across reuse while the QP's receive WQEs start at zero.
    const uint32_t cq_index = qp->cq_reuse_start +
                              static_cast<uint32_t>(notif_index);
    auto cqe                = reinterpret_cast<mlx5_cqe64*>(qp->rx_cq_daddr) +
                              (cq_index & (depth - 1));
    const uint8_t opown     = doca_gpu_dev_verbs_load_relaxed_sys_global(
            &cqe->op_own);
    if ((opown & 1) != !!(cq_index & depth)) {
        return UCS_INPROGRESS;
    }
    doca_gpu_dev_verbs_fence_acquire<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();

    const unsigned opcode  = opown >> 4;
    const uint32_t cqe_qpn = doca_gpu_dev_verbs_bswap32(
                                     doca_gpu_dev_verbs_load_relaxed_sys_global(
                                             &cqe->sop_drop_qpn)) &
                             0x00ffffffu;
    const uint32_t value   = doca_gpu_dev_verbs_bswap32(
            doca_gpu_dev_verbs_load_relaxed_sys_global(&cqe->imm_inval_pkey));
    if ((opcode != DOCA_GPUNETIO_IB_MLX5_CQE_RESP_WR_IMM) ||
        (cqe_qpn != qp->sq_num)) {
        // Includes request/response error CQEs and unexpected operations.
        return UCS_ERR_IO_ERROR;
    }
    *notif = value;

    const unsigned half = depth / 2;
    const uint32_t next = static_cast<uint32_t>(notif_index) + 1;
    if ((next & (half - 1)) == 0) {
        uct_rc_mlx5_gda_publish_rx(qp, cq_index + 1, next + depth);
    }
    return UCS_OK;
}

template<ucs_device_level_t level,
         doca_gpu_dev_verbs_resource_sharing_mode sharing_mode =
                 UCT_RC_GDAKI_RESOURCE_SHARING_MODE>
UCS_F_DEVICE ucs_status_t uct_rc_mlx5_gda_ep_get(
        uct_device_ep_h tl_ep, const uct_device_mem_elem_t *dst_uct_elem,
        const uct_device_mem_elem_t *tl_mem_elem, void *address,
        uint64_t remote_address, size_t length, unsigned channel_id,
        uint64_t flags, uct_device_completion_t *comp)
{
    auto ep       = reinterpret_cast<uct_rc_gdaki_dev_ep_t*>(tl_ep);
    auto mem_elem = reinterpret_cast<const uct_ib_md_device_mem_element_t*>(
            tl_mem_elem);
    auto local_mem_elem =
            reinterpret_cast<const uct_ib_md_device_mem_element_t*>(
                    dst_uct_elem);
    const unsigned cid = channel_id & ep->channel_mask;
    auto *qp = uct_rc_mlx5_gda_get_qp(ep, cid);
    const uint32_t qpn_ds = uct_rc_mlx5_load_const(&qp->qpn_ds);
    auto *db_ptr = reinterpret_cast<uint64_t*>(uct_rc_mlx5_load_const(
            reinterpret_cast<const uintptr_t*>(&qp->sq_db)));

    return uct_rc_mlx5_gda_ep_single<level, sharing_mode>(
            ep, qp, address, local_mem_elem->lkey, remote_address,
            mem_elem->rkey, length, cid, qpn_ds, db_ptr, flags, comp,
            MLX5_OPCODE_RDMA_READ, false, 0, 0);
}

template<ucs_device_level_t level,
         doca_gpu_dev_verbs_resource_sharing_mode sharing_mode =
                 UCT_RC_GDAKI_RESOURCE_SHARING_MODE>
UCS_F_DEVICE ucs_status_t uct_rc_mlx5_gda_ep_atomic_add(
        uct_device_ep_h tl_ep, const uct_device_mem_elem_t *tl_mem_elem,
        uint64_t value, uint64_t remote_address, unsigned channel_id,
        uint64_t flags, uct_device_completion_t *comp)
{
    auto ep       = reinterpret_cast<uct_rc_gdaki_dev_ep_t*>(tl_ep);
    auto mem_elem = reinterpret_cast<const uct_ib_md_device_mem_element_t*>(
            tl_mem_elem);
    auto cid      = channel_id & ep->channel_mask;
    auto *qp      = uct_rc_mlx5_gda_get_qp(ep, cid);
    const uint32_t qpn_ds = uct_rc_mlx5_load_const(&qp->qpn_ds);
    auto *db_ptr          = reinterpret_cast<uint64_t*>(uct_rc_mlx5_load_const(
            reinterpret_cast<const uintptr_t*>(&qp->sq_db)));

    return uct_rc_mlx5_gda_ep_single<level, sharing_mode>(
            ep, qp, ep->atomic_va, ep->atomic_lkey, remote_address,
            mem_elem->rkey, sizeof(uint64_t), cid, qpn_ds, db_ptr, flags, comp,
            MLX5_OPCODE_ATOMIC_FA, true, value, 0);
}

UCS_F_DEVICE void
uct_rc_mlx5_gda_qedump(const char *pfx, void *buff, ssize_t len)
{
    uint32_t *p = (uint32_t*)buff;
    size_t c;

    while (len > 0) {
        printf("%4s %#lx+%04lx:", pfx, (intptr_t)buff, p - (uint32_t*)buff);
        for (c = 0; c < 4; c++) {
            printf(" %08x", doca_gpu_dev_verbs_bswap32(p[c]));
        }
        printf("\n");
        p   += 4;
        len -= 16;
    }
}

template<ucs_device_level_t level>
UCS_F_DEVICE void uct_rc_mlx5_gda_ep_progress(uct_device_ep_h tl_ep)
{
}

UCS_F_DEVICE ucs_status_t uct_rc_mlx5_gda_check_cqe(
        uct_rc_gdaki_dev_ep_t *ep, const uct_rc_gda_completion_t &comp)
{
    unsigned cid              = comp.channel_id;
    int64_t margin            = static_cast<int64_t>(comp.wqe_idx);
    uint8_t sys_scope         = comp.sys_scope;
    uct_rc_gdaki_dev_qp_t *qp = uct_rc_mlx5_gda_get_qp(ep, cid);
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device> sys_completed(
            qp->sq_sys_completed_index);
    uint16_t wqe_cnt, wqe_idx;
    uint8_t opcode;
    void *wqe_ptr;
    int64_t pi;

    /* GETs publish their completions through the system-scope watermark, so
     * waiters can skip the CQE read. PUTs have no watermark: every waiter
     * reads the CQE and fences at GPU scope. */
    if (sys_scope && (margin < static_cast<int64_t>(sys_completed.load(
                                       cuda::std::memory_order_acquire)))) {
        return UCS_OK;
    }

    pi = uct_rc_mlx5_gda_parse_cqe(ep, cid, &wqe_cnt, &opcode);

    if (pi < margin) {
        return UCS_INPROGRESS;
    }

    if (opcode != MLX5_CQE_REQ_ERR) {
        if (sys_scope) {
            doca_gpu_dev_verbs_fence_acquire<
                    DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();
            sys_completed.fetch_max(static_cast<uint64_t>(pi) + 1,
                                    cuda::std::memory_order_release);
        } else {
            doca_gpu_dev_verbs_fence_acquire<
                    DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU>();
        }

        return UCS_OK;
    }

    wqe_idx = wqe_cnt & (ep->sq_wqe_num - 1);
    wqe_ptr = uct_rc_mlx5_gda_get_wqe_ptr(ep, cid, wqe_idx);
    uct_rc_mlx5_gda_qedump("WQE", wqe_ptr, 64);
    uct_rc_mlx5_gda_qedump("CQE", ep->qps[cid].cq_buff, 64);
    return UCS_ERR_IO_ERROR;
}

template<ucs_device_level_t level>
UCS_F_DEVICE ucs_status_t uct_rc_mlx5_gda_ep_check_completion(
        uct_device_ep_h tl_ep, uct_device_completion_t *tl_comp)
{
    auto ep = reinterpret_cast<uct_rc_gdaki_dev_ep_t*>(tl_ep);

    return uct_rc_mlx5_gda_check_cqe(ep, tl_comp->rc_gda);
}

template<ucs_device_level_t level,
         doca_gpu_dev_verbs_resource_sharing_mode sharing_mode =
                 UCT_RC_GDAKI_RESOURCE_SHARING_MODE>
UCS_F_DEVICE ucs_status_t uct_rc_mlx5_gda_ep_flush(uct_device_ep_h tl_ep,
                                                   unsigned channel_id,
                                                   uint64_t flags)
{
    auto ep  = reinterpret_cast<uct_rc_gdaki_dev_ep_t*>(tl_ep);
    auto cid = channel_id & ep->channel_mask;
    ucs_status_t status = UCS_INPROGRESS;
    uint64_t wqe_base;
    unsigned lane_id;
    unsigned num_lanes;

    uct_dev_exec_init<level>(lane_id, num_lanes);

    if (lane_id == 0) {
        do {
            wqe_base = uct_rc_mlx5_gda_reserv_wqe_thread<sharing_mode>(ep, cid,
                                                                       1);
        } while (wqe_base == UCT_RC_GDA_RESV_WQE_NO_RESOURCE);

        uct_rc_mlx5_gda_wqe_prepare_nop(
                ep,
                uct_rc_mlx5_gda_get_wqe_ptr(
                        ep, cid, static_cast<uint16_t>(wqe_base)),
                static_cast<uint16_t>(wqe_base),
                DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_UPDATE |
                        DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_FENCE,
                cid);
    }

    uct_dev_sync<level>();

    if (lane_id == 0) {
        auto *qp              = uct_rc_mlx5_gda_get_qp(ep, cid);
        const uint32_t qpn_ds = uct_rc_mlx5_load_const(&qp->qpn_ds);
        auto *db_ptr = reinterpret_cast<uint64_t*>(uct_rc_mlx5_load_const(
                reinterpret_cast<const uintptr_t*>(&qp->sq_db)));
        uct_rc_mlx5_gda_db<sharing_mode>(ep, qp, qpn_ds, db_ptr, wqe_base, 1,
                                         flags | UCT_DEVICE_FLAG_NODELAY);

        /* The flushed operations may include GETs */
        uct_rc_gda_completion_t comp = {wqe_base, cid, 1};
        do {
            status = uct_rc_mlx5_gda_check_cqe(ep, comp);
        } while (status == UCS_INPROGRESS);
    }

    uct_dev_sync<level>();

    status = static_cast<ucs_status_t>(
            uct_dev_bcast<level>(static_cast<int>(status), lane_id));
    if ((status == UCS_OK) && (lane_id != 0)) {
        /* Synchronize with the leader's release to observe GET data */
        cuda::atomic_ref<uint64_t, cuda::thread_scope_device> sys_completed(
                uct_rc_mlx5_gda_get_qp(ep, cid)->sq_sys_completed_index);
        sys_completed.load(cuda::std::memory_order_acquire);
    }

    return status;
}

#endif /* UCT_GDAKI_CUH_H */
