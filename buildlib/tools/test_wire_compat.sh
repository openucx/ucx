#!/bin/bash -eE
#
# Copyright (c) 2023, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See file LICENSE for terms.
#

run_both_roles()
{
    local run=$1 legacy=$2 current=$3
    shift 3

    "$run" "$legacy" "$current" "$@"
    "$run" "$current" "$legacy" "$@"
}

run_loopback()
{
    local server_lib_path=$1 client_lib_path=$2
    local server_pid

    LD_LIBRARY_PATH="$server_lib_path" stdbuf -oL "$exe_name" -p "$port" \
        "${common_opts[@]}" &
    server_pid=$!
    sleep 5
    LD_LIBRARY_PATH="$client_lib_path" stdbuf -oL "$exe_name" -p "$port" \
        "${common_opts[@]}" "$client_opt" 127.0.0.1
    if ! kill -9 "$server_pid"; then
        echo "server already terminated"
    fi
    port=$((port + 10))
}

config_option()
{
    local install=$1

    timeout -k 5s 45s srun --jobid="$job_id" --nodes=1 --ntasks=1 \
        --nodelist="${nodes[0]}" env "LD_LIBRARY_PATH=$install/lib" \
        "$install/bin/ucx_info" -f |
        sed -n '/^UCX_DC_MLX5_FULL_HANDSHAKE_LATENCY=/p'
}

cleanup()
{
    if [[ -n "$server_pid" ]]; then
        kill "$server_pid" 2>/dev/null || :
        wait "$server_pid" 2>/dev/null || :
    fi
    rm -rf -- "$workdir"
}

run_peer()
{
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
        UCX_UNIFIED_MODE=n UCX_PROTO_ENABLE=y \
        UCX_PROTOS=put/offload/short,put/offload/bcopy,put/offload/zcopy \
        UCX_DC_MLX5_DCI_FULL_HANDSHAKE=y "UCX_NUM_EPS=$num_eps" \
        UCX_LOG_LEVEL=info "${latency_env[@]}" \
        "$test_binary" -P -p "$port" "$@"
}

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
    local pattern='s/^PUT protocol:.*(rc_mlx5|dc_mlx5)\/.*/\1/p'

    port=$((port + 1))
    : >"$workdir/client"
    (run_peer "${nodes[0]}" "$server_install" "$num_eps" "$latency") \
        >"$workdir/server" 2>&1 &
    server_pid=$!

    while ! grep -qF 'Waiting for connection...' "$workdir/server"; do
        kill -0 "$server_pid" 2>/dev/null || fail_case "PUT server failed to start"
        sleep 0.1
    done
    (run_peer "${nodes[1]}" "$client_install" "$num_eps" "$latency" -n "${nodes[0]}") \
        >"$workdir/client" 2>&1 || fail_case "PUT client failed"
    wait "$server_pid" || fail_case "PUT server failed"
    server_pid=

    server_transport=$(sed -nE "$pattern" "$workdir/server" | tail -n 1)
    client_transport=$(sed -nE "$pattern" "$workdir/client" | tail -n 1)
    if [[ -z "$server_transport" || -z "$client_transport" ]]; then
        fail_case "Both peers must complete a native PUT on RC or DC"
    fi
    echo "NUM_EPS=$num_eps FHS_LATENCY=$latency server=$server_transport client=$client_transport"
    if [[ "$server_install" == "$current_install" ]]; then
        current_transport=$server_transport
    else
        current_transport=$client_transport
    fi
}

run_fhs_role()
{
    local server_install=$1 client_install=$2
    local num_eps baseline_transport
    shift 2

    echo "Server uses $server_install, client uses $client_install"
    for num_eps in "$@"; do
        run_case "$server_install" "$client_install" "$num_eps" 0ns
        baseline_transport=$current_transport
        run_case "$server_install" "$client_install" "$num_eps" 140ns
        if [[ "$baseline_transport" == dc_mlx5 && "$current_transport" == rc_mlx5 ]]; then
            return 0
        fi
    done

    echo "No DC-to-RC switch at the same NUM_EPS after increasing FHS latency" >&2
    return 1
}

if [[ "${1:-}" != --fhs ]]; then
    set -x
    exe_name=$1
    client_opt=$2
    read -r -a common_opts <<< "${3:-}"
    port=$((10000 + 1000 * AZP_AGENT_ID + 100 * WIRE_COMPAT_STAGE_ID))

    export UCX_CM_REUSEADDR=y UCX_LOG_LEVEL=info UCX_WARN_UNUSED_ENV_VARS=n
    run_both_roles run_loopback "$UCX_LEGACY_LIB_PATH" "$UCX_PR_LIB_PATH"
    exit
fi

shift
set -uo pipefail

if (( $# < 4 )); then
    echo "Usage: $0 --fhs JOB_ID LEGACY_INSTALL CURRENT_INSTALL IB_DEVICE [NUM_EPS ...]" >&2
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

if [[ ! "$job_id" =~ ^[1-9][0-9]*$ ]]; then
    echo "Provide a numeric Slurm job ID" >&2
    exit 1
fi
for install in "$legacy_install" "$current_install"; do
    if [[ ! -r "$install/lib/libucp.so.0" || ! -x "$install/bin/ucx_info" ]]; then
        echo "Missing libucp or ucx_info in $install" >&2
        exit 1
    fi
done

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

legacy_option=$(config_option "$legacy_install")
current_option=$(config_option "$current_install")
if [[ -n "$legacy_option" || -z "$current_option" ]]; then
    echo "Only the current library may support the FHS latency estimate" >&2
    exit 1
fi

workdir=$(mktemp -d "$current_install/wirecompat-fhs.XXXXXX")
test_binary="$workdir/ucp_hello_world"
repo_dir=$(realpath "$(dirname "$0")/../..")
server_pid=
trap cleanup EXIT

# Use the same application on both hosts, linked only against public UCX APIs.
timeout -k 5s 45s srun --jobid="$job_id" --nodes=1 --ntasks=1 \
    --nodelist="${nodes[0]}" cc -Wall -pthread -I"$legacy_install/include" \
    "$repo_dir/examples/ucp_hello_world.c" -L"$legacy_install/lib" \
    -lucp -lucs -o "$test_binary"

port=$((20000 + job_id % 20000))

run_both_roles run_fhs_role "$legacy_install" "$current_install" "$@"
