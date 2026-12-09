/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2021-2026. ALL RIGHTS RESERVED.
* Copyright (C) Intel Corporation, 2026. ALL RIGHTS RESERVED.
*
* See file LICENSE for terms.
*/

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "lib.h"

#include <ucs/debug/log.h>


ucs_status_t ucs_sys_get_lib_info(Dl_info *dl_info)
{
    int ret;

    (void)dlerror();
    ret = dladdr(ucs_sys_get_lib_info, dl_info);
    if (ret == 0) {
        return UCS_ERR_NO_MEMORY;
    }

    return UCS_OK;
}

const char *ucs_sys_get_lib_path()
{
    ucs_status_t status;
    Dl_info dl_info;

    status = ucs_sys_get_lib_info(&dl_info);
    if (status != UCS_OK) {
        return "<failed to resolve libucs path>";
    }

    return dl_info.dli_fname;
}

unsigned long ucs_sys_get_lib_base_addr()
{
    ucs_status_t status;
    Dl_info dl_info;

    status = ucs_sys_get_lib_info(&dl_info);
    if (status != UCS_OK) {
        return 0;
    }

    return (uintptr_t)dl_info.dli_fbase;
}

void *ucs_sys_lib_dlsym(const void *lib_addr, const char *symbol)
{
    Dl_info lib_info, sym_info;
    void *sym;

    if (dladdr(lib_addr, &lib_info) == 0) {
        ucs_debug("no loaded library contains address %p", lib_addr);
        return NULL;
    }

    /* dlsym() also searches the dependencies of the library */
    sym = ucs_sys_soname_dlsym(lib_info.dli_fname, symbol);
    if ((sym != NULL) &&
        ((dladdr(sym, &sym_info) == 0) ||
         (sym_info.dli_fbase != lib_info.dli_fbase))) {
        ucs_debug("%s at %p is not defined by %s", symbol, sym,
                  lib_info.dli_fname);
        return NULL;
    }

    return sym;
}

void *ucs_sys_soname_dlsym(const char *soname, const char *symbol)
{
    const char *error;
    void *dl_handle;
    void *sym;

    dl_handle = dlopen(soname, RTLD_LAZY | RTLD_NOLOAD);
    if (dl_handle == NULL) {
        error = dlerror();
        ucs_debug("library %s is not loaded: %s", soname,
                  (error != NULL) ? error : "unknown error");
        return NULL;
    }

    /* The library stays loaded, since the caller keeps it loaded */
    sym = ucs_sys_dlsym(dl_handle, symbol);
    dlclose(dl_handle);
    return sym;
}

void *ucs_sys_dlsym(void *dl, const char *symbol)
{
    const char *error;
    void *sym;

    (void)dlerror();
    sym = dlsym(dl, symbol);
    if (sym == NULL) {
        error = dlerror();
        ucs_debug("dlsym('%s') failed: %s", symbol,
                  (error != NULL) ? error : "unknown error");
    }

    return sym;
}
