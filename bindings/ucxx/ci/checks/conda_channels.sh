#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

set -euo pipefail

export ucxx_conda_dir=/auto/sw_tools/ucxx-conda
export PATH="$PWD/../../buildlib/tools/ucxx-conda:$PATH"
export RAPIDS_CONDA_BLD_OUTPUT_DIR=/package-output
export RAPIDS_CUDA_VERSION=12.9.2

# Use the UCX CI channel helper and stub the build and its setup.
source() {
    case "$1" in
        rapids-configure-sccache|rapids-datetime-string) ;;
        *) builtin source "$@" ;;
    esac
}
rapids-logger() { :; }
rapids-print-env() { :; }
rapids-generate-version() { head -n 1 VERSION; }
rapids-artifact-name() { :; }
rapids-download-from-github() { printf '/pr-libucxx\n'; }
sccache() { :; }
rm() { [[ "$*" == "-rf $RAPIDS_CONDA_BLD_OUTPUT_DIR/build_cache" ]]; }

rattler-build() {
    local channels=()
    while (($#)); do
        case "$1" in
            -c|--channel) channels+=("$2"); shift ;;
        esac
        shift
    done
    diff -u <(printf '%s\n' "${expected[@]}") <(printf '%s\n' "${channels[@]}")
    checked=true
}

expected=(
    file:///auto/sw_tools/ucxx-conda/rapidsai-nightly
    file:///auto/sw_tools/ucxx-conda/conda-forge
)
( checked=false; source ci/build_cpp.sh; [[ "$checked" == true ]] )
expected=(/pr-libucxx "${expected[@]}")
( checked=false; source ci/build_python.sh; [[ "$checked" == true ]] )
