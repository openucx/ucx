# Copyright (C) MThreads 2026. ALL RIGHTS RESERVED.
# See file LICENSE for terms.
#
# Build for linux/amd64 and mirror to the musa_amd64 tag in buildlib/pr/main.yml.
FROM registry.mthreads.com/mcconline/musa_sdk:5.2.0-devel-ubuntu22.04-s5000

USER root
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        autoconf automake g++ git libtool m4 make pkg-config \
        libmthreads-compute && \
    ldconfig && ldconfig -p | grep -F 'libmusa.so.1' && \
    rm -rf /var/lib/apt/lists/*
