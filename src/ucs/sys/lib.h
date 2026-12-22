/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2021-2026. ALL RIGHTS RESERVED.
* Copyright (C) Intel Corporation, 2026. ALL RIGHTS RESERVED.
*
* See file LICENSE for terms.
*/

#ifndef LIB_H
#define LIB_H

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include <ucs/sys/compiler_def.h>
#include <ucs/sys/preprocessor.h>
#include <ucs/sys/stubs.h>
#include <ucs/type/status.h>

#include <stdint.h>
#include <dlfcn.h>


BEGIN_C_DECLS

/**
 * @return Full info on current library.
 */
ucs_status_t ucs_sys_get_lib_info(Dl_info *dl_info);


/**
 * @return Full path to current library.
 */
const char *ucs_sys_get_lib_path();


/**
 * @return UCS library loading address.
 */
unsigned long ucs_sys_get_lib_base_addr();


/**
 * Find a symbol defined by the loaded library which contains an address.
 *
 * The lookup does not load any library, and a symbol which is defined only by
 * a dependency of that library is not returned. The caller must keep the
 * library loaded for as long as it uses the returned address.
 *
 * @param [in] lib_addr  Address inside the library, e.g. one of its functions.
 * @param [in] symbol    Name of the symbol to find.
 *
 * @return Address of the symbol in the requested library, or NULL if the
 *         lookup fails.
 */
void *ucs_sys_lib_dlsym(const void *lib_addr, const char *symbol);


/**
 * Find a symbol in the loaded library with the given soname or path, or in one
 * of its dependencies. The lookup does not load any library, and the caller
 * must keep the library loaded for as long as it uses the returned address.
 *
 * @param [in] soname  Soname or path of the library, e.g. "libibverbs.so.1".
 * @param [in] symbol  Name of the symbol to find.
 *
 * @return Address of the symbol, or NULL if the library is not loaded or the
 *         symbol is not found.
 */
void *ucs_sys_soname_dlsym(const char *soname, const char *symbol);


/**
 * Get an optional function of a loaded library. Shared objects look it up at
 * runtime, so loading them does not require the library to define it; objects
 * built without PIC (static archives) reference it directly. Each call site
 * looks the function up once and caches the result, without a lock.
 *
 * @param [in] _soname  Soname of the library which defines @a _func.
 * @param [in] _func    Optional function declared by the included headers.
 *
 * @return Pointer to @a _func, or NULL if the loaded library does not define
 *         it.
 */
#ifdef UCX_SHARED_LIB
#  define UCS_SYS_LIB_FUNC(_soname, _func) \
      ({ \
          static void *_func_p = (void*)ucs_empty_function; \
          \
          if (_func_p == (void*)ucs_empty_function) { \
              _func_p = ucs_sys_soname_dlsym(_soname, \
                                             UCS_PP_MAKE_STRING(_func)); \
          } \
          \
          (ucs_typeof(_func)*)_func_p; \
      })
#else
#  define UCS_SYS_LIB_FUNC(_soname, _func) (&(_func))
#endif


/**
 * Look up a symbol in an opened library, and log a debug message if it is not
 * found.
 *
 * @param [in] dl      Handle of the opened library.
 * @param [in] symbol  Name of the symbol to find.
 *
 * @return Address of the symbol, or NULL if it is not found.
 */
void *ucs_sys_dlsym(void *dl, const char *symbol);

END_C_DECLS

#endif /* LIB_H */
