#
# Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2025-2026. ALL RIGHTS RESERVED.
# See file LICENSE for terms.
#

if HAVE_GDA

module_LTLIBRARIES             = libuct_ib_mlx5_gda.la
libuct_ib_mlx5_gda_la_CPPFLAGS = $(BASE_CPPFLAGS) $(IBVERBS_CPPFLAGS) \
                                 $(CUDA_CPPFLAGS)
libuct_ib_mlx5_gda_la_CFLAGS   = $(BASE_CFLAGS) $(LT_CFLAGS) $(CUDA_CFLAGS)
libuct_ib_mlx5_gda_la_LDFLAGS  = $(IBVERBS_LDFLAGS) $(CUDA_LDFLAGS) \
                                 -version-info $(SOVERSION) \
                                 $(UCX_LT_RELEASE)
libuct_ib_mlx5_gda_la_LIBADD   = $(top_builddir)/src/ucs/libucs.la \
                                 $(top_builddir)/src/uct/libuct.la \
                                 $(top_builddir)/src/uct/ib/libuct_ib.la \
                                 $(top_builddir)/src/uct/ib/mlx5/libuct_ib_mlx5.la \
                                 $(top_builddir)/src/uct/cuda/libuct_cuda.la \
                                 $(CUDA_LIBS) $(NVML_LIBS)
libuct_ib_mlx5_gda_ladir       = $(includedir)/uct/ib/mlx5/gdaki

libuct_ib_mlx5_gda_la_SOURCES = \
	gdaki_channel.c \
	gdaki_cuda.c \
	gdaki_ep.c \
	gdaki_failover.c \
	gdaki_iface.c \
	gdaki_topo.c

nobase_dist_libuct_ib_mlx5_gda_la_HEADERS = \
	gdaki.cuh \
	gdaki_dev.h \
	common.cuh \
	d2p.cuh \
	d2p.h \
	d2p_proto.h \
	gpunetio/common/doca_gpunetio_verbs_def.h \
	gpunetio/common/doca_gpunetio_verbs_dev.h \
	gpunetio/device/doca_gpunetio_dev_verbs_common.cuh \
	gpunetio/device/doca_gpunetio_dev_verbs_qp.cuh \
	gpunetio/device/doca_gpunetio_dev_verbs_cq.cuh

noinst_HEADERS = \
	gdaki_channel.h \
	gdaki_cuda.h \
	gdaki_ep.h \
	gdaki_failover.h \
	gdaki_iface.h \
	gdaki_topo.h

PKG_CONFIG_NAME=ib-mlx5-gda

include $(top_srcdir)/config/module.am
include $(top_srcdir)/config/module-pkg-config.am

endif
