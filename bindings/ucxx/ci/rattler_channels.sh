#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Populates RATTLER_ARGS and RATTLER_CHANNELS for both Conda package builds.
source rapids-rattler-channel-string

if [ -n "${UCXX_CONDA_SNAPSHOT_DIR:-}" ]; then
    RATTLER_CHANNELS=(
        -c "file://$UCXX_CONDA_SNAPSHOT_DIR/rapidsai-nightly"
        -c "file://$UCXX_CONDA_SNAPSHOT_DIR/conda-forge"
    )
    rapids-logger "Using local Rattler channels: ${RATTLER_CHANNELS[*]}"
fi
