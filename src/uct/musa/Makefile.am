#
# Copyright (C) MThreads 2026. ALL RIGHTS RESERVED.
# See file LICENSE for terms.
#

if HAVE_MUSA

module_LTLIBRARIES      = libuct_musa.la
libuct_musa_la_CPPFLAGS = $(BASE_CPPFLAGS) $(MUSA_CPPFLAGS)
libuct_musa_la_CFLAGS   = $(BASE_CFLAGS) $(LT_CFLAGS)
libuct_musa_la_LDFLAGS  = $(MUSA_LDFLAGS) -version-info $(SOVERSION) \
                          $(UCX_LT_RELEASE) \
                          $(patsubst %, -Xlinker %, -L$(MUSA_ROOT)/lib -rpath $(MUSA_ROOT)/lib) \
                          $(patsubst %, -Xlinker %, --enable-new-dtags) \
                          $(patsubst %, -Xlinker %, -rpath $(MUSA_ROOT)/lib64)
libuct_musa_la_LIBADD   = $(top_builddir)/src/ucs/libucs.la \
                          $(top_builddir)/src/uct/libuct.la \
                          $(MUSA_LIBS)

noinst_HEADERS = \
	base/musa_base.h \
	musa_copy/musa_copy_md.h

libuct_musa_la_SOURCES = \
	base/musa_base.c \
	musa_copy/musa_copy_md.c

include $(top_srcdir)/config/module.am

endif
