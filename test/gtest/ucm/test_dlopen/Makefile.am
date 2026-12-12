#
# Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2018. ALL RIGHTS RESERVED.
# Copyright (C) Intel Corporation, 2026. ALL RIGHTS RESERVED.
#
# See file LICENSE for terms.
#


noinst_lib_LTLIBRARIES = \
	libdlopen_test_do_mmap.la \
	libdlopen_test_do_load.la \
	libdlopen_test_do_load_rpath.la \
	libucm_hook_test_target.la \
	libucm_hook_test_caller_early.la \
	libucm_hook_test_caller_late.la

libdlopen_test_do_mmap_la_SOURCES       = dlopen_test_do_mmap.c
libdlopen_test_do_load_la_SOURCES       = dlopen_test_do_load.c
libdlopen_test_do_load_rpath_la_SOURCES = dlopen_test_do_load.c
noinst_libdir = ${PWD}/.noinst

libdlopen_test_do_load_rpath_la_CPPFLAGS = -I$(top_srcdir)/src
libdlopen_test_do_load_la_CPPFLAGS       = -I$(top_srcdir)/src
libdlopen_test_do_load_rpath_la_LDFLAGS  = -R=${PWD}/rpath-subdir/.libs

# Hook targets and callers for the ucm_install_hooks() tests. The callers leave
# the targets undefined: the test loads the target library with RTLD_GLOBAL
# first, and loads the late caller after a failed installation.
libucm_hook_test_target_la_SOURCES       = ucm_hook_test_target.c
libucm_hook_test_caller_early_la_SOURCES = ucm_hook_test_caller.c
libucm_hook_test_caller_late_la_SOURCES  = ucm_hook_test_caller.c

SUBDIRS = rpath-subdir
