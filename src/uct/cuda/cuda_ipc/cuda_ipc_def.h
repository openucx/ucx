/**
 * Copyright (c) Devin Huang, 2026. ALL RIGHTS RESERVED.
 * See file LICENSE for terms.
 */

#ifndef UCT_CUDA_IPC_DEF_H
#define UCT_CUDA_IPC_DEF_H

#include <ucs/sys/pidfd_def.h>


/* The CUDA IPC registration path queries the memory-pool attribute. */
#if UCS_SYS_HAVE_PIDFD && HAVE_DECL_CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE && \
    defined(HAVE_CUMEMRETAINALLOCATIONHANDLE)
#  define UCT_CUDA_IPC_HAVE_POSIX_FD 1
#else
#  define UCT_CUDA_IPC_HAVE_POSIX_FD 0
#endif

#endif
