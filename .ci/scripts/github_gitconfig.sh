#!/bin/bash -eu
# Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
# See file LICENSE for terms.
#
# Write a git config file that authenticates every github.com request with
# UCX_GITHUB_TOKEN.
#
# Usage: github_gitconfig.sh <file>

dest=${1:?Usage: $0 <file>}
: "${UCX_GITHUB_TOKEN:?}"
auth=$(printf %s "x-access-token:${UCX_GITHUB_TOKEN}" | base64 | tr -d '\n')

umask 077
printf '[http "https://github.com/"]\n\textraheader = AUTHORIZATION: basic %s\n' \
       "${auth}" > "${dest}"
