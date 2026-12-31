# Copyright (C) MThreads 2026. ALL RIGHTS RESERVED.
# See file LICENSE for terms.
#
# UCX MUSA builder image.
#
# Local build:
#   docker build -t musa-builder:local \
#       -f buildlib/dockers/musa-builder.Dockerfile buildlib/dockers
#
# CI publish: this image is pulled by the musa_amd64 container in
# buildlib/pr/main.yml. Push it to the internal registry under a unique,
# content-reflecting tag, e.g.
#   rdmz-harbor.rdmz.labs.mlnx/ucx/x86_64/ubuntu22.04/builder:musa-sdk-5.2.0
# and keep main.yml's image ref in sync with the published tag.
#
# The MUSA SDK base ships the runtime headers and libmusart under
# /usr/local/musa, which is what UCX needs to configure --with-musa.
FROM registry.mthreads.com/mcconline/musa_sdk:5.2.0-devel-ubuntu22.04-s5000

# The SDK base has no compiler or autotools. libmthreads-compute provides
# libmusa.so.1, which libmusart loads at run time.
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        autoconf \
        automake \
        build-essential \
        git \
        libibverbs-dev \
        librdmacm-dev \
        libmthreads-compute=5.2.0 \
        libtool \
        m4 \
        pkg-config && \
    rm -rf /var/lib/apt/lists/*
