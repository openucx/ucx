/*
 * Copyright (C) MThreads 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#include <musa_runtime_api.h>
#include <fcntl.h>
#include <string.h>
#include <unistd.h>

int access(const char *path, int mode)
{
    if ((mode == F_OK) && ((strcmp(path, "/dev/dri") == 0) ||
                           (strcmp(path, "/sys/module/mtgpu") == 0))) {
        return 0;
    }

    return faccessat(AT_FDCWD, path, mode, 0);
}

musaError_t musaGetDeviceCount(int *count)
{
    *count = 1;
    return musaSuccess;
}
