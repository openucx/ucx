/*
 * Copyright (C) MThreads 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#include <musa_runtime_api.h>
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int access(const char *path, int mode)
{
    const char *hide_sysfs;

    if ((mode == F_OK) && (strcmp(path, "/dev/dri") == 0)) {
        return 0;
    }

    if ((mode == F_OK) && ((strcmp(path, "/sys/module") == 0) ||
                           (strcmp(path, "/sys/module/mtgpu") == 0))) {
        hide_sysfs = getenv("MUSAMOCK_HIDE_SYSFS");
        if ((hide_sysfs != NULL) && (strcmp(hide_sysfs, "1") == 0)) {
            errno = ENOENT;
            return -1;
        }

        return 0;
    }

    return faccessat(AT_FDCWD, path, mode, 0);
}

musaError_t musaGetDeviceCount(int *count)
{
    *count = 2;
    return musaSuccess;
}

musaError_t musaDeviceGetPCIBusId(char *id, int length, int device)
{
    static const char bdf[][16] = {
        "fffa:00:00.0",
        "fffa:00:00.1"
    };

    if ((device < 0) || (device >= 2)) {
        return musaErrorInvalidDevice;
    }

    if (length < (int)sizeof(bdf[device])) {
        return musaErrorInvalidValue;
    }

    memcpy(id, bdf[device], sizeof(bdf[device]));
    return musaSuccess;
}
