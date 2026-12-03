#!/bin/bash
#
# Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
#
# See file LICENSE for terms.
#

set -euo pipefail

if (( $# < 4 )); then
    echo "Usage: $0 JOB_ID LEGACY_INSTALL CURRENT_INSTALL IB_DEVICE [NUM_EPS ...]" >&2
    exit 1
fi

job_id=$1
legacy_install=$(realpath "$2")
current_install=$(realpath "$3")
ib_device=$4
shift 4
if (( $# == 0 )); then
    set -- 32 48 64 80 96 128 192 256
fi

if [[ ! "$job_id" =~ ^[1-9][0-9]*$ || "$legacy_install" == "$current_install" ]]; then
    echo "Provide a Slurm job number and two different UCX installations" >&2
    exit 1
fi

node_list=$(squeue --noheader --jobs="$job_id" --states=RUNNING --format=%N)
if [[ -z "$node_list" ]]; then
    echo "Slurm job $job_id has no running allocation" >&2
    exit 1
fi
mapfile -t nodes < <(scontrol show hostnames "$node_list")
if (( ${#nodes[@]} != 2 )); then
    echo "The test requires a two-node Slurm allocation" >&2
    exit 1
fi

workdir=$(mktemp -d "$current_install/wirecompat-fhs.XXXXXX")
test_binary="$workdir/test_ucp_wire_compat_rma"
repo_dir=$(realpath "$(dirname "$0")/../..")
server_pid=
cleanup()
{
    if [[ -n "$server_pid" ]]; then
        kill "$server_pid" 2>/dev/null || :
        wait "$server_pid" 2>/dev/null || :
    fi
    rm -rf -- "$workdir"
}
trap cleanup EXIT

# Use the same application on both hosts, linked only against public UCX APIs.
srun --jobid="$job_id" --nodes=1 --ntasks=1 --nodelist="${nodes[0]}" \
    cc -Wall -I"$legacy_install/include" -I"$repo_dir/examples" \
    "$repo_dir/test/apps/test_ucp_wire_compat_rma.c" \
    -L"$legacy_install/lib" -lucp -lucs -o "$test_binary"

port=$((20000 + job_id % 20000))

run_peer()
(
    local node=$1 install=$2 num_eps=$3 latency=$4
    local latency_env=()
    shift 4

    if [[ "$install" == "$current_install" ]]; then
        latency_env=("UCX_DC_MLX5_FULL_HANDSHAKE_LATENCY=$latency")
    fi

    exec timeout -k 5s 45s srun --jobid="$job_id" --nodes=1 --ntasks=1 \
        --nodelist="$node" \
        stdbuf -oL env "LD_LIBRARY_PATH=$install/lib" \
        UCX_TLS=rc_x,dc_x "UCX_NET_DEVICES=$ib_device" UCX_ADDRESS_VERSION=v1 \
        UCX_UNIFIED_MODE=n \
        UCX_DC_MLX5_DCI_FULL_HANDSHAKE=y "UCX_NUM_EPS=$num_eps" \
        UCX_LOG_LEVEL=info "${latency_env[@]}" \
        "$test_binary" "$port" "$@"
)

fail_case()
{
    echo "$*" >&2
    cat "$workdir/server" "$workdir/client" >&2
    exit 1
}

run_case()
{
    local server_install=$1 client_install=$2 num_eps=$3 latency=$4
    local server_transport client_transport
    local pattern='s/.* rma\((rc_mlx5|dc_mlx5)\/.*/\1/p'

    port=$((port + 1))
    : >"$workdir/client"
    run_peer "${nodes[0]}" "$server_install" "$num_eps" "$latency" >"$workdir/server" 2>&1 &
    server_pid=$!

    while ! grep -qF 'Waiting for connection...' "$workdir/server"; do
        kill -0 "$server_pid" 2>/dev/null || fail_case "PUT server failed to start"
        sleep 0.1
    done
    run_peer "${nodes[1]}" "$client_install" "$num_eps" "$latency" "${nodes[0]}" \
        >"$workdir/client" 2>&1 || fail_case "PUT client failed"
    wait "$server_pid" || fail_case "PUT server failed"
    server_pid=

    server_transport=$(sed -nE "$pattern" "$workdir/server" | tail -n 1)
    client_transport=$(sed -nE "$pattern" "$workdir/client" | tail -n 1)
    if [[ -z "$server_transport" || -z "$client_transport" ]]; then
        fail_case "Both peers must report a direct RC or DC RMA lane"
    fi
    echo "NUM_EPS=$num_eps FHS_LATENCY=$latency server=$server_transport client=$client_transport"
    if [[ "$server_install" == "$current_install" ]]; then
        current_transport=$server_transport
    else
        current_transport=$client_transport
    fi
}

for server_install in "$legacy_install" "$current_install"; do
    if [[ "$server_install" == "$legacy_install" ]]; then
        client_install=$current_install
    else
        client_install=$legacy_install
    fi
    echo "Server uses $server_install, client uses $client_install"

    crossover=false
    for num_eps in "$@"; do
        run_case "$server_install" "$client_install" "$num_eps" 0ns
        baseline_transport=$current_transport
        run_case "$server_install" "$client_install" "$num_eps" 140ns
        if [[ "$baseline_transport" == dc_mlx5 && "$current_transport" == rc_mlx5 ]]; then
            crossover=true
            break
        fi
    done
    if [[ "$crossover" != true ]]; then
        echo "No DC-to-RC switch at the same NUM_EPS after increasing FHS latency" >&2
        exit 1
    fi
done
