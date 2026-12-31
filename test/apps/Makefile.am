#
# Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
# Copyright (C) UT-Battelle, LLC. 2015. ALL RIGHTS RESERVED.
# Copyright (C) ARM Ltd. 2017.  ALL RIGHTS RESERVED.
# Copyright (C) Intel Corporation, 2026. ALL RIGHTS RESERVED.
#
# See file LICENSE for terms.
#

EXTRA_DIST = \
	test_cuda_get_symbol_address.cu \
	uct_info/uct_info.c

SUBDIRS = profiling

SUBDIRS += iodemo

if HAVE_TEST_APPS
noinst_PROGRAMS = \
	test_ucp_dlopen \
	test_ucp_config \
	test_ucs_dlopen \
	test_link_map \
	test_dlopen_cfg_print \
	test_init_mt \
	test_memtrack_limit \
	test_hooks \
	test_ucx_dlopen_isolation

noinst_LTLIBRARIES = libtest_ucx_isolation_plugin.la

objdir_apps = $(shell sed -n -e 's/^objdir=\(.*\)$$/\1/p' $(LIBTOOL))

libtest_ucx_isolation_plugin_la_SOURCES  = test_ucx_isolation_plugin.c
libtest_ucx_isolation_plugin_la_CPPFLAGS = $(BASE_CPPFLAGS)
libtest_ucx_isolation_plugin_la_CFLAGS   = $(BASE_CFLAGS) $(LT_CFLAGS)
libtest_ucx_isolation_plugin_la_LDFLAGS  = -module -avoid-version \
                                           -rpath $(abs_builddir)
libtest_ucx_isolation_plugin_la_LIBADD   = $(top_builddir)/src/ucp/libucp.la

test_hooks_SOURCES  = test_hooks.c
test_hooks_CPPFLAGS = $(BASE_CPPFLAGS) \
                      -DLIB_PATH=$(abs_top_builddir)/src/ucs/$(objdir_apps)/libucs.so
test_hooks_CFLAGS   = $(BASE_CFLAGS)
test_hooks_LDADD    = -ldl

test_ucs_dlopen_SOURCES  = test_ucs_dlopen.c
test_ucs_dlopen_CPPFLAGS = $(BASE_CPPFLAGS) \
                           -DLIB_PATH=$(abs_top_builddir)/src/ucs/$(objdir_apps)/libucs.so
test_ucs_dlopen_CFLAGS   = $(BASE_CFLAGS)
test_ucs_dlopen_LDADD    = -ldl

test_ucp_dlopen_SOURCES  = test_ucp_dlopen.c
test_ucp_dlopen_CPPFLAGS = $(BASE_CPPFLAGS) \
                           -DLIB_PATH=$(abs_top_builddir)/src/ucp/$(objdir_apps)/libucp.so
test_ucp_dlopen_CFLAGS   = $(BASE_CFLAGS)
test_ucp_dlopen_LDADD    = -ldl

test_ucp_config_SOURCES  = test_ucp_config.c
test_ucp_config_CPPFLAGS = $(BASE_CPPFLAGS)
test_ucp_config_CFLAGS   = $(BASE_CFLAGS)
test_ucp_config_LDADD    = $(top_builddir)/src/ucp/libucp.la

test_memtrack_limit_SOURCES  = test_memtrack_limit.c
test_memtrack_limit_CPPFLAGS = $(BASE_CPPFLAGS)
test_memtrack_limit_CFLAGS   = $(BASE_CFLAGS)
test_memtrack_limit_LDADD    = $(top_builddir)/src/ucs/libucs.la

test_link_map_SOURCES  = test_link_map.c
test_link_map_CPPFLAGS = $(BASE_CPPFLAGS)
test_link_map_CFLAGS   = $(BASE_CFLAGS)
test_link_map_LDADD    = -ldl $(top_builddir)/src/ucp/libucp.la

test_dlopen_cfg_print_SOURCES  = test_dlopen_cfg_print.c
test_dlopen_cfg_print_CPPFLAGS = $(BASE_CPPFLAGS) -g \
	-DUCS_LIB_PATH=$(abs_top_builddir)/src/ucs/$(objdir_apps)/libucs.so \
	-DUCT_LIB_PATH=$(abs_top_builddir)/src/uct/$(objdir_apps)/libuct.so
test_dlopen_cfg_print_CFLAGS   = $(BASE_CFLAGS)
test_dlopen_cfg_print_LDADD    = -ldl

test_ucx_dlopen_isolation_SOURCES  = test_ucx_dlopen_isolation.c
test_ucx_dlopen_isolation_CPPFLAGS = $(BASE_CPPFLAGS)
test_ucx_dlopen_isolation_CFLAGS   = $(BASE_CFLAGS)
test_ucx_dlopen_isolation_LDADD    = -ldl

test_init_mt_SOURCES  = test_init_mt.c
test_init_mt_CPPFLAGS = $(BASE_CPPFLAGS)
test_init_mt_CFLAGS   = $(BASE_CFLAGS) $(OPENMP_CFLAGS)
test_init_mt_LDADD    = $(top_builddir)/src/ucp/libucp.la

if HAVE_CUDA
noinst_PROGRAMS                += test_cuda_hook_dynamic

test_cuda_hook_dynamic_SOURCES  = test_cuda_hook.c
test_cuda_hook_dynamic_CPPFLAGS = $(BASE_CPPFLAGS) $(CUDA_CPPFLAGS)
test_cuda_hook_dynamic_CFLAGS   = $(BASE_CFLAGS)
test_cuda_hook_dynamic_LDFLAGS  = $(CUDA_LDFLAGS)
test_cuda_hook_dynamic_LDADD    = $(top_builddir)/src/ucp/libucp.la \
                                  $(top_builddir)/src/ucm/libucm.la \
                                  $(CUDA_LIBS) $(CUDART_LIBS)

noinst_PROGRAMS          += test_no_cuda_ctx
test_no_cuda_ctx_SOURCES  = test_no_cuda_ctx.c
test_no_cuda_ctx_CPPFLAGS = $(BASE_CPPFLAGS) $(CUDA_CPPFLAGS)
test_no_cuda_ctx_CFLAGS   = $(BASE_CFLAGS)
test_no_cuda_ctx_LDFLAGS  = $(CUDA_LDFLAGS)
test_no_cuda_ctx_LDADD    = $(top_builddir)/src/ucp/libucp.la \
                            $(CUDA_LIBS)

if HAVE_CUDA_STATIC
noinst_PROGRAMS                += test_cuda_hook_static
test_cuda_hook_static_SOURCES   = test_cuda_hook.c
test_cuda_hook_static_CPPFLAGS  = $(BASE_CPPFLAGS) $(CUDA_CPPFLAGS)
test_cuda_hook_static_CFLAGS    = $(BASE_CFLAGS)
test_cuda_hook_static_LDFLAGS   = $(CUDA_LDFLAGS)
test_cuda_hook_static_LDADD     = $(top_builddir)/src/ucp/libucp.la \
                                  $(top_builddir)/src/ucm/libucm.la \
                                  $(CUDART_STATIC_LIBS) $(CUDA_LIBS)
endif

if HAVE_NVCC

include $(top_srcdir)/config/cuda.am

# Could be simply added as .cu to _SOURCES if there was no specific CPPFLAGS
$(eval $(call nvcc-source, custom-test_cuda_get_symbol_address.o, \
	test_cuda_get_symbol_address.cu,CUDA_CPPFLAGS))

noinst_PROGRAMS                      += test_cuda_get_symbol_address
test_cuda_get_symbol_address_SOURCES  =
test_cuda_get_symbol_address_LDFLAGS  = $(CUDA_LDFLAGS)
test_cuda_get_symbol_address_LDADD    = $(CUDART_LIBS) custom-test_cuda_get_symbol_address.o \
                                        $(top_builddir)/src/ucp/libucp.la \
                                        $(top_builddir)/src/ucm/libucm.la

endif

endif

if HAVE_ZE
noinst_PROGRAMS       += test_ze_hook
test_ze_hook_SOURCES   = test_ze_hook.c
test_ze_hook_CPPFLAGS  = $(BASE_CPPFLAGS) $(ZE_CPPFLAGS)
test_ze_hook_CFLAGS    = $(BASE_CFLAGS)
test_ze_hook_LDFLAGS   = $(ZE_LDFLAGS)
test_ze_hook_LDADD     = $(top_builddir)/src/ucp/libucp.la \
                         $(top_builddir)/src/ucm/libucm.la \
                         $(top_builddir)/src/ucs/libucs.la \
                         $(ZE_LIBS) -ldl
endif

if HAVE_TCMALLOC
noinst_PROGRAMS       += test_tcmalloc
test_tcmalloc_SOURCES  = test_tcmalloc.c
test_tcmalloc_CPPFLAGS = $(BASE_CPPFLAGS)
test_tcmalloc_CFLAGS   = $(BASE_CFLAGS)
test_tcmalloc_LDADD    = -ldl $(TCMALLOC_LIB) \
                          $(top_builddir)/src/ucp/libucp.la
endif

endif
