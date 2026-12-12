# Copyright (C) MThreads 2026. ALL RIGHTS RESERVED.
# See file LICENSE for terms.

MUSA_ROOT ?= /usr/local/musa
srcdir := $(dir $(lastword $(MAKEFILE_LIST)))

libmusamock.so: $(srcdir)musamock.c
	$(CC) $(CPPFLAGS) -I$(MUSA_ROOT)/include $(CFLAGS) -fPIC -shared \
		$(LDFLAGS) -o $@ $<
