/*
 * Copyright (C) MThreads 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#include <musa_runtime_api.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#define MUSAMOCK_DEVICE_COUNT 1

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
    *count = MUSAMOCK_DEVICE_COUNT;
    return musaSuccess;
}

musaError_t musaDeviceGetPCIBusId(char *id, int length, int device)
{
    if ((device < 0) || (device >= MUSAMOCK_DEVICE_COUNT)) {
        return musaErrorInvalidDevice;
    }

    snprintf(id, length, "fffa:00:00.%d", device);
    return musaSuccess;
}
