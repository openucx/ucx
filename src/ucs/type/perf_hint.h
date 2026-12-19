/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
*
* See file LICENSE for terms.
*/

#ifndef UCS_TYPE_PERF_HINT_H
#define UCS_TYPE_PERF_HINT_H

#include <ucs/sys/compiler_def.h>


/**
 * @ingroup UCS_RESOURCE
 * @brief Performance hints for UCP contexts and UCT interfaces.
 *
 * These flags describe expected communication patterns for performance
 * estimation. They do not restrict communication. Transports ignore hints
 * they do not support.
 */
typedef enum {
    /**
     * Consecutive sends usually target the same peer. DC omits the extra
     * full-handshake round trip from its steady-state latency estimate.
     */
    UCS_PERF_HINT_FIXED_DEST = UCS_BIT(0)
} ucs_perf_hint_t;


#endif
