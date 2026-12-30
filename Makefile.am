#
# Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
# Copyright (C) UT-Battelle, LLC. 2014-2015. ALL RIGHTS RESERVED.
# Copyright (C) The University of Tennessee and The University
#               of Tennessee Research Foundation. 2016. ALL RIGHTS RESERVED.
#
# See file LICENSE for terms.
#

# Build . before src so that our all-local and clean-local hooks kicks in at
# the right time.

EXTRA_DIST =
ACLOCAL_AMFLAGS = -I config/m4

noinst_HEADERS = \
	src/uct/api/uct.h \
	src/uct/api/v2/uct_v2.h \
	src/uct/api/uct_def.h \
	src/uct/api/tl.h

doxygen_doc_files = $(noinst_HEADERS)

dist_doc_DATA = \
	LICENSE \
	THIRD_PARTY_NOTICES

if !DOCS_ONLY
perftest_dir = $(pkgdatadir)/perftest
dist_perftest__DATA = \
	contrib/ucx_perftest_config/msg_pow2 \
	contrib/ucx_perftest_config/msg_pow2_iov \
	contrib/ucx_perftest_config/msg_pow2_large \
	contrib/ucx_perftest_config/README \
	contrib/ucx_perftest_config/test_types_uct \
	contrib/ucx_perftest_config/test_types_ucp \
	contrib/ucx_perftest_config/test_types_ucp_rma \
	contrib/ucx_perftest_config/test_types_ucp_rma_iov \
	contrib/ucx_perftest_config/test_types_ucp_amo \
	contrib/ucx_perftest_config/test_types_ucp_buffers \
	contrib/ucx_perftest_config/test_types_ucp_checkpoint \
	contrib/ucx_perftest_config/test_types_ucp_daemon \
	contrib/ucx_perftest_config/test_types_ucp_device_cuda \
	contrib/ucx_perftest_config/test_types_ucp_sgl \
	contrib/ucx_perftest_config/transports

SUBDIRS = \
	src/ucm \
	src/ucs \
	src/uct \
	src/ucp

SUBDIRS += \
	src/tools/vfs \
	src/tools/info \
	src/tools/perf \
	src/tools/profile \
	bindings/go \
	bindings/java \
	test/apps \
	examples \
	cmake \
	config

if HAVE_GTEST
SUBDIRS += test/gtest
endif

if HAVE_MPICC
SUBDIRS += test/mpi
endif

EXTRA_DIST += contrib/configure-devel
EXTRA_DIST += contrib/configure-release
EXTRA_DIST += contrib/configure-release-mt
EXTRA_DIST += contrib/configure-prof
EXTRA_DIST += contrib/configure-opt
EXTRA_DIST += contrib/buildrpm.sh
EXTRA_DIST += contrib/lsan.supp
EXTRA_DIST += contrib/valgrind.supp
EXTRA_DIST += contrib/ucx_perftest_config/msg_pow2
EXTRA_DIST += contrib/ucx_perftest_config/README
EXTRA_DIST += contrib/ucx_perftest_config/test_types_uct
EXTRA_DIST += contrib/ucx_perftest_config/test_types_ucp
EXTRA_DIST += contrib/ucx_perftest_config/test_types_ucp_daemon
EXTRA_DIST += contrib/ucx_perftest_config/transports
EXTRA_DIST += debian/changelog
EXTRA_DIST += debian/compat
EXTRA_DIST += debian/copyright
EXTRA_DIST += debian/control
EXTRA_DIST += debian/ucx.install
EXTRA_DIST += debian/ucx-cuda.install
EXTRA_DIST += debian/ucx-gaudi.install
EXTRA_DIST += debian/ucx-gdrcopy.install
EXTRA_DIST += debian/ucx-xpmem.install
EXTRA_DIST += debian/ucx.prerm
EXTRA_DIST += debian/rules
EXTRA_DIST += debian/source/format
EXTRA_DIST += ucx.pc.in
EXTRA_DIST += ucx.spec
endif #!DOCS_ONLY
EXTRA_DIST += docs/uml/uct.dot

.PHONY: lcov lcov-clean

if HAVE_LCOV
distclean-local: lcov-clean
	find . -name "*.gcno" -type f -exec rm -f {} \;

LCOV_DIR = lcov_data
LCOV_INFO = lcov.info

lcov-clean:
	$(RM) -r $(LCOV_DIR)
	find . -name "*.gcda" -type f -exec rm -f {} \;

lcov:
	mkdir -p $(LCOV_DIR)
	$(LCOVBIN) -c -d src -o $(LCOV_DIR)/$(LCOV_INFO)
	$(GENHTMLBIN) -o $(LCOV_DIR) --legend $(LCOV_DIR)/$(LCOV_INFO)
endif

include $(srcdir)/docs/doxygen/doxygen.am

.PHONY: docs docs-clean

pkgconfigdir = $(libdir)/pkgconfig
pkgconfig_DATA = ucx.pc

install-exec-hook:
	@if test -n "$(UCX_LIBRARY_FILE_SUFFIX)"; then \
		for dir in "$(DESTDIR)$(libdir)" "$(DESTDIR)$(moduledir)"; do \
			if test -d "$$dir"; then \
				for lib in "$$dir"/*$(UCX_LIBRARY_FILE_SUFFIX).so.*; do \
					test -e "$$lib" || continue; \
					link=`echo "$$lib" | sed 's/\.so\..*/.so/'`; \
					$(LN_S) -f "`basename "$$lib"`" "$$link"; \
				done; \
			fi; \
		done; \
	fi

uninstall-hook:
	@if test -n "$(UCX_LIBRARY_FILE_SUFFIX)"; then \
		for dir in "$(DESTDIR)$(libdir)" "$(DESTDIR)$(moduledir)"; do \
			if test -d "$$dir"; then \
				for link in "$$dir"/*$(UCX_LIBRARY_FILE_SUFFIX).so; do \
					test -L "$$link" || continue; \
					$(RM) "$$link"; \
				done; \
			fi; \
		done; \
	fi

DOCLIST = docs/doxygen/doxygen-doc/ucx.tag

FORMAT = pdf
DOT_CLEANFILES =

if HAVE_GTEST
gtest:
	@make -C test/gtest test
endif

if HAVE_DOT
DOCLIST += docs/uml/uml.tag docs/uml/uct.$(FORMAT) docs/uml/ucp.$(FORMAT)
DOT_CLEANFILES += docs/uml/uml.tag docs/uml/uct.$(FORMAT) docs/uml/ucp.$(FORMAT)
endif

docs: $(DOCLIST)

docs-clean:
	$(RM) $(DX_CLEANFILES)
	$(RM) $(DOT_CLEANFILES)

docs/doxygen/doxygen-doc/ucx.tag: $(doxygen_doc_files) doxygen-doc

docs/uml/uml.tag:
	mkdir -p docs/uml
	echo `date` > $@

.dot.pdf:
	dot -T pdf -o $@ $<

MOSTLYCLEANFILES = $(DX_CLEANFILES) $(DOT_CLEANFILES)
