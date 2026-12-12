/*
 * Copyright (C) MThreads 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#include <musa_runtime_api.h>

musaError_t musaGetDeviceCount(int *count)
{
    *count = 1;
    return musaSuccess;
}
