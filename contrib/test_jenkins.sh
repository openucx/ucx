#!/bin/bash -eEx
#
# Testing script for OpenUCX, to run from Jenkins CI
#
# Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
# Copyright (C) ARM Ltd. 2016-2018.  ALL RIGHTS RESERVED.
#
# See file LICENSE for terms.
#
#
# Environment variables set by Jenkins CI:
#  - WORKSPACE         : path to work dir
#  - BUILD_NUMBER      : azure build number
#  - JOB_URL           : azure job url
#  - EXECUTOR_NUMBER   : number of executor within the test machine
#  - RUN_TESTS         : whether to run unit tests
#  - TEST_PERF         : whether to validate performance
#  - ASAN_CHECK        : set to enable Address Sanitizer instrumentation build
#  - VALGRIND_CHECK    : set to enable running tests with Valgrind
#  - BUILD_ONLY_TARBALL: build for tests, pack the tree into this tarball, exit
#  - PREBUILT_TARBALL  : use the build tree from this tarball instead of building
#
# Optional environment variables (could be set by job configuration):
#  - nworkers : number of parallel executors
#  - worker   : number of current parallel executor
#  - PERFTEST_REPEAT               : device perftest runs per side for
#                                    the base-vs-head compare (default 3)
#  - PERFTEST_REGRESSION_THRESHOLD : advisory regression threshold, in
#                                    percent (default 15)
#

source $(dirname $0)/../buildlib/az-helpers.sh
source $(dirname $0)/../buildlib/tools/common.sh

WORKSPACE=${WORKSPACE:=$PWD}
ucx_inst=${WORKSPACE}/install

# Absolute path to the source tree, captured before any 'cd' so it stays valid
# regardless of the current directory at call time.
ucx_src_dir=$(cd "$(dirname "$0")" && pwd)

if [ -z "$BUILD_NUMBER" ]; then
	echo "Running interactive"
	BUILD_NUMBER=1
	WS_URL=file://$WORKSPACE
	RUN_TESTS=yes
	TEST_PERF=1
	TIMEOUT=""
	APP_TIMEOUT=""
	APP_TIMEOUT_CMD=""
else
	echo "Running under azure"
	WS_URL=$JOB_URL/ws
	if [[ "$VALGRIND_CHECK" == "yes" ]]; then
		TIMEOUT="timeout 300m"
	else
		TIMEOUT="timeout 200m"
	fi
	APP_TIMEOUT="run_app_timeout"
	APP_TIMEOUT_CMD="timeout -k 1m 20m"
fi


have_ptrace=$(capsh --print | grep 'Bounding' | grep ptrace || true)
have_strace=$(strace -V || true)

#
# Override maven repository path, to cache the downloaded packages across tests
#
export maven_repo=${WORKSPACE}/.deps

#
# Set up parallel test execution - "worker" and "nworkers" should be set by jenkins
#
if [ -z "$worker" ] || [ -z "$nworkers" ]
then
	worker=0
	nworkers=1
fi
echo "==== Running on $(hostname), worker $worker / $nworkers ===="

# Report an warning message to Azure pipeline
log_warning() {
	msg=$1
	test "x$RUNNING_IN_AZURE" = "xyes" && { azure_log_warning "${msg}" ; set -x; } || echo "${msg}"
}

# Report an error message to Azure pipeline
log_error() {
	msg=$1
	test "x$RUNNING_IN_AZURE" = "xyes" && { azure_log_error "${msg}" ; set -x; } || echo "${msg}"
}

# Keep the script stderr for messages from commands with redirected output
exec {stderr_fd}>&2

#
# Run a test application, fail the script if it does not exit within the timeout
#
run_app_timeout() {
	local rc=0

	$APP_TIMEOUT_CMD "$@" || rc=$?
	if [ $rc -eq 124 ] || [ $rc -eq 137 ]
	then
		log_error "Command did not exit within the timeout: $*" >&${stderr_fd}
		# Fails the script also from a pipeline or a command substitution
		kill -TERM $$
	fi

	return $rc
}

#
# Check whether this test should do a task with given index,
# according to the parallel test execution parameters.
#
should_do_task() {
	set +x
	[[ $((task % nworkers)) -eq ${worker} ]]
	rc=$?
	set -x
	return $rc
}

#
# Do a given task only if the current worker is supposed to do it.
#
do_distributed_task() {
	set +x
	task=$1
	ntasks=$2
	shift 2
	if should_do_task $task $ntasks
	then
		echo "==== Running '$@' (task $task/$ntasks) ===="
		set -x
		$@
	else
		echo "==== Skipping '$@' (task $task/$ntasks) ===="
		set -x
	fi
}

#
# Take a list of tasks, and return only the ones this worker should do
#
get_my_tasks() {
	set +x
	task_list=$@
	ntasks=$(echo $task_list|wc -w)
	task=0
	my_task_list=""
	for item in $task_list
	do
		should_do_task $task $ntasks && my_task_list="$my_task_list $item"
		task=$((task + 1))
	done
	echo $my_task_list
	set -x
}

#
# Expands a CPU list such as "0-3,17" to "0 1 2 3 17" (each cpu in a new line)
#
expand_cpulist() {
	cpulist=$1
	tokens=$(echo ${cpulist} | tr ',' ' ')
	for token in ${tokens}
	do
		# if there is no '-', first and last would be equal
		first=$(echo ${token} | cut -d'-' -f1)
		last=$( echo ${token} | cut -d'-' -f2)

		for ((cpu=${first};cpu<=${last};++cpu))
		do
			echo ${cpu}
		done
	done
}

#
# Get the N'th CPU that the current process can run on
#
slice_affinity() {
	set +x
	n=$1

	# get affinity mask of the current process
	compact_cpulist=$(bash -c 'taskset -cp $$' | cut -d: -f2)
	cpulist=$(expand_cpulist ${compact_cpulist})

	echo "${cpulist}" | head -n $((n + 1)) | tail -1
	set -x
}

#
# Wait for a background test application, kill it on timeout
#
wait_app() {
	local app_pid=$1
	local app_name=$2

	if ! $APP_TIMEOUT_CMD tail -s 0.1 --pid=${app_pid} -f /dev/null
	then
		log_error "${app_name} (pid ${app_pid}) did not exit within the timeout, killing it"
		# SIGABRT makes UCX print a backtrace
		kill -ABRT ${app_pid} || true
		timeout 10 tail -s 0.1 --pid=${app_pid} -f /dev/null || kill -9 ${app_pid} || true
		exit 1
	fi

	wait ${app_pid}
}

run_loopback_app() {
	test_exe=$1
	test_args="-l $2"

	affinity=$(slice_affinity 0)

	taskset -c $affinity ${test_exe} ${test_args} &
	pid=$!

	wait_app ${pid} "${test_exe} loopback" || true
}

expect_failure() {
	local expected_error=$1
	local output
	shift

	if output=$($APP_TIMEOUT "$@" 2>&1); then
		printf '%s\n' "$output"
		log_error "Command unexpectedly succeeded: $*"
		return 1
	fi

	if ! grep -qF "$expected_error" <<< "$output"; then
		printf '%s\n' "$output"
		log_error "Expected error not found: $expected_error"
		return 1
	fi
}

run_client_server_app() {
	test_exe=$1
	test_args=$2
	server_addr_arg=$3
	kill_server=$4
	error_emulation=$5
	out_file=${6:-}

	server_port_arg="-p $server_port"
	step_server_port

	affinity_server=$(slice_affinity 0)
	affinity_client=$(slice_affinity 1)

	taskset -c $affinity_server ${test_exe} ${test_args} ${server_port_arg} &
	server_pid=$!

	sleep 15

	if [ $error_emulation -eq 1 ]
	then
		set +Ee
	fi

	if [ -n "${out_file}" ]
	then
		taskset -c $affinity_client ${test_exe} ${test_args} ${server_addr_arg} ${server_port_arg} > "${out_file}" 2>&1 &
	else
		taskset -c $affinity_client ${test_exe} ${test_args} ${server_addr_arg} ${server_port_arg} &
	fi
	client_pid=$!

	client_rc=0
	wait_app ${client_pid} "${test_exe} client" || client_rc=$?

	# Echo captured output so it still appears in the CI log.
	[ -n "${out_file}" ] && cat "${out_file}" || true

	if [ $error_emulation -eq 1 ]
	then
		set -eE
	elif [ ${client_rc} -ne 0 ]
	then
		# SIGTERM, unlike SIGKILL, is forwarded by a 'timeout' wrapper
		kill ${server_pid} || true
		wait ${server_pid} || true
		return ${client_rc}
	fi

	if [ $kill_server -eq 1 ]
	then
		kill -9 ${server_pid} || true # ignore failure
	fi

	server_rc=0
	wait_app ${server_pid} "${test_exe} server" || server_rc=$?

	# A server killed by the test itself also exits with 137
	if [ $kill_server -eq 0 ] && [ $error_emulation -eq 0 ] &&
	   { [ ${server_rc} -eq 124 ] || [ ${server_rc} -eq 137 ]; }
	then
		log_warning "${test_exe} server did not exit within the timeout"
	fi
}

run_hello() {
	api=$1
	shift

	test_args="$@"
	test_name=${api}_hello_world

	if [ ! -x ${test_name} ]
	then
		$MAKEP -C examples ${test_name}
	fi

	# set smaller timeouts so the test will complete faster
	if [[ ${test_args} =~ "-e" ]]
	then
		export UCX_UD_TIMEOUT=15s
		export UCX_RC_TIMEOUT=1ms
		export UCX_RC_RETRY_COUNT=4
	fi

	if [[ ${test_args} =~ "-e" ]]
	then
		error_emulation=1
	else
		error_emulation=0
	fi

	run_client_server_app "./examples/${test_name}" "${test_args}" "-n $(hostname)" 0 ${error_emulation}

	if [[ ${test_args} == *"-e"* ]]
	then
		unset UCX_UD_TIMEOUT
		unset UCX_RC_TIMEOUT
		unset UCX_RC_RETRY_COUNT
	fi
}

#
# Compile and run UCP hello world example
#
run_ucp_hello() {
	if $APP_TIMEOUT ./src/tools/info/ucx_info -e -u twe|grep ERROR
	then
		return # skip if cannot create ucp ep
	fi

	mem_types_list="host "

	if [ "X$have_cuda" != "Xno" ]
	then
		mem_types_list+="cuda cuda-managed "
	fi

	export UCX_KEEPALIVE_INTERVAL=1s
	export UCX_KEEPALIVE_NUM_EPS=10
	export UCX_LOG_LEVEL=info
	export UCX_MM_ERROR_HANDLING=y

	for tls in all tcp,cuda shm,cuda
	do
		export UCX_TLS=${tls}
		for test_mode in -w -f -b -erecv -esend -ekeepalive
		do
			for mem_type in $mem_types_list
			do
				echo "==== Running UCP hello world with mode ${test_mode} and \"${mem_type}\" memory type ===="
				run_hello ucp ${test_mode} -m ${mem_type}
			done
		done
	done
	rm -f ./ucp_hello_world

	unset UCX_KEEPALIVE_INTERVAL
	unset UCX_KEEPALIVE_NUM_EPS
	unset UCX_LOG_LEVEL
	unset UCX_TLS
	unset UCX_MM_ERROR_HANDLING
}

#
# Compile and run UCT hello world example
#
run_uct_hello() {
	mem_types_list="host "

	if [ "X$have_cuda" != "Xno" ] && (lsmod | grep -q 'nv.*_peer.*mem')
	then
		# cuda: test RDMA GPUDirect
		mem_types_list+="cuda-managed cuda "
	fi

	for send_func in -i -b -z
	do
		for ucx_dev in $(get_active_ib_devices)
		do
			for mem_type in $mem_types_list
			do
				echo "==== Running UCT hello world server on rc/${ucx_dev} with sending ${send_func} and \"${mem_type}\" memory type ===="
				run_hello uct -d ${ucx_dev} -t "rc_verbs" ${send_func} -m ${mem_type}
			done
		done
		for ucx_dev in $(get_active_ip_ifaces)
		do
			echo "==== Running UCT hello world server on tcp/${ucx_dev} with sending ${send_func} ===="
			run_hello uct -d ${ucx_dev} -t "tcp" ${send_func}
		done
	done
	rm -f ./uct_hello_world
}

run_client_server() {
	test_name=ucp_client_server

	mem_types_list="host"
	msg_size_list="1 16 256 4096 65534"
	api_list="am tag stream"

	if [ "X$have_cuda" != "Xno" ]
	then
		mem_types_list+=" cuda cuda-managed "
	fi

	if [ ! -x ${test_name} ]
	then
		$MAKEP -C examples ${test_name}
	fi

	server_ip=$1
	if [ "$server_ip" == "" ]
	then
		return
	fi

	for mem_type in ${mem_types_list}
	do
		for api in ${api_list}
		do
			for msg_size in ${msg_size_list}
			do
				echo "==== Running UCP client-server with \"${mem_type}\" memory type using \"${api}\" API with msg_size={$msg_size} ===="
				run_client_server_app "./examples/${test_name}" "-m ${mem_type} -c ${api} -s ${msg_size}" "-a ${server_ip}" 1 0
			done
		done
	done
}

run_ucp_client_server() {
	echo "==== Running UCP client-server  ===="
	run_client_server $(get_rdma_device_ip_addr)
	run_client_server $(get_non_rdma_ip_addr)
	run_client_server "127.0.0.1"
}

run_io_demo() {
	server_rdma_addr=$(get_rdma_device_ip_addr)
	server_nonrdma_addr=$(get_non_rdma_ip_addr)
	mem_types_list="host "

	if [ "X$have_cuda" != "Xno" ]
	then
		mem_types_list+="cuda cuda-managed "
	fi

	if [ -z "$server_rdma_addr" ] && [ -z "$server_nonrdma_addr" ]
	then
		return
	fi

	for mem_type in $mem_types_list
	do
		echo "==== Running UCP IO demo with \"${mem_type}\" memory type ===="

		test_args="$@ -o write,read -d 128:4194304 -P 2 -i 10000 -w 10 -c 5 -m ${mem_type} -q"
		test_name=io_demo

		for server_ip in $server_rdma_addr $server_nonrdma_addr
		do
			run_client_server_app "./test/apps/iodemo/${test_name}" "${test_args}" "${server_ip}" 1 0
		done

		if [ "${mem_type}" == "host" ]
		then
			run_client_server_app "./test/apps/iodemo/${test_name}" "${test_args}" "127.0.0.1" 1 0
		fi
	done
}

#
# Parse the protocol configuration info in ucx_perftest stdout to get active
# devices 
#
parse_active_devices() {
    file=$1
    config_cnt=$2
    found=0

    while IFS= read -r line;
	do
        [[ $line == *"| perftest self cfg#$config_cnt "* ]] || continue

        IFS= read -r line || return 1  # | remote memory write by ucp_put* from host memory to host                                            |
        IFS= read -r line || return 1  # +--------+-------------+------------------------------------------------------------------------------+
        IFS= read -r line || return 1  # | Range  | Description |                                    Config                                    |
        IFS= read -r line || return 1  # +--------+-------------+------------------------------------------------------------------------------+
        IFS= read -r line || return 1  # | 0..inf | zero-copy   | 34% on rc_mlx5/mlx5_0:1, 34% on rc_mlx5/mlx5_2:1 and 32% on rc_mlx5/mlx5_1:1 |
		found=1
        break
    done < "$file"

    if [[ $found -ne 1 ]];
	then
        echo "Error: Failed to find protocol configuration count $config_cnt in standard out" >&2 
        return 1
    fi

    for word in $line;
	do
        if [[ $word == */*:* ]];
		then
            device=${word#*/}
            device=${device%%:*}
            echo "$device"
        fi
    done
}

#
# Verify expected devices match the active device list
#
verify_active_devices() {
    file=$1
    config_cnt=$2
    expected=$3

    actual=$(parse_active_devices "$file" "$config_cnt") || return 1
    actual_sorted=$(echo "$actual" | sort | paste -sd' ')
    expected_sorted=$(echo "$expected" | tr ' ' '\n' | sort | paste -sd' ')

    if [[ "$actual_sorted" != "$expected_sorted" ]];
	then
        echo "Error: configuration ${config_cnt} device mismatch"
        echo "  expected: ${expected_sorted}"
        echo "  actual:   ${actual_sorted}"
        return 1
    fi

    return 0
}

#
# Cleanup processes running in background 
#
kill_background_processes() {
    for pid in "$@"
    do
        kill -9 "${pid}" || true
    done
}

#
# Fault Tolerance Test using ucx_perftest
#
run_ucx_perftest_fault_tolerance() {

	if [[ $(uname -m) != "x86_64" ]]; then
		echo "==== Skip UCX Perftest Fault Tolerance Test on $(uname -m) ===="
		return 0
	fi

	echo "==== Running UCX Perftest Fault Tolerance Test ===="

	test_exe="${ucx_inst}/bin/ucx_perftest"
	drop_tool="/hpc/local/oss/ucx/fault_tolerance/ucx_drop_tool"
	output_file=ucx_perftest.stdout
	settle_seconds=10
	sl=$(( EXECUTOR_NUMBER + 1 ))
	tc=$(( EXECUTOR_NUMBER + 31 ))
	devices=$(get_active_ib_devnames)
	device_cnt=$(echo ${devices} | wc -w)
	background_pids=()
	config_cnt=0
	affinity=$(slice_affinity 0)
	expected_devices="${devices}"

	if [[ "${devices}" == "" ]];
	then
		echo "No IB devices detected. Skipping Fault Tolerance test"
		return 0 
	fi

	if [[ ! -x "${drop_tool}" ]];
	then
		echo "Warning: Could not find drop tool at ${drop_tool}"
		return 0 
	fi

	export UCX_IB_SL=${sl}
	export UCX_IB_TRAFFIC_CLASS=${tc}
	export UCX_ZCOPY_THRESH=0
	export UCX_MIN_RMA_CHUNK_SIZE=64
	export UCX_PROTO_INFO=y
	export UCX_RC_MLX5_RETRY_COUNT=2
	export UCX_IB_NUM_PATHS=1
	export UCX_NET_DEVICES=$(get_active_ib_devnames | paste -sd,)
	export UCX_MAX_RMA_RAILS=${device_cnt}
	export UCX_TLS=rc_x 

	args="-t ucp_put_lat    \
		-n 1000000000000000 \
		-s 1048576          \
		-efailover          \
		-l"

	taskset -c ${affinity} ${test_exe} ${args} > ${output_file} 2>&1 &
	background_pids+=($!)

	sleep ${settle_seconds} 

	if ! verify_active_devices ${output_file} ${config_cnt} "${devices}";
	then
		kill_background_processes "${background_pids[@]}"
		return 1
	fi

	echo "Baseline protocol configuration uses devices: ${devices}"

	# Loop through active IB devices. Block each one in turn and verify traffic
	for dev in $(get_active_ib_devnames)
	do
		echo "Blocking traffic with service level ${sl} or traffic class ${tc} on device ${dev}..."
		${drop_tool} -d ${dev} -s ${sl} -t ${tc} &
		background_pids+=($!)
		config_cnt=$((config_cnt + 1))

		sleep ${settle_seconds}

		expected_devices=$(echo "$expected_devices" | tr ' ' '\n' | grep -vFx "$dev" | paste -sd' ')

		if ! verify_active_devices ${output_file} ${config_cnt} "${expected_devices}";
		then
			kill_background_processes "${background_pids[@]}"
			return 1
		fi

		echo "Reconfiguration ${config_cnt} uses devices: ${expected_devices}"
	done

	kill_background_processes "${background_pids[@]}"

	unset UCX_IB_SL
	unset UCX_IB_TRAFFIC_CLASS
	unset UCX_ZCOPY_THRESH
	unset UCX_MIN_RMA_CHUNK_SIZE
	unset UCX_PROTO_INFO
	unset UCX_RC_MLX5_RETRY_COUNT
	unset UCX_IB_NUM_PATHS
	unset UCX_NET_DEVICES
	unset UCX_MAX_RMA_RAILS
	unset UCX_TLS

	return 0
}

#
# Run UCX performance test
# Note: If requested running with MPI, MPI has to be initialized before
# The function accepts 0 (default value) or 1 that means launching w/ or w/o MPI
#
run_ucx_perftest() {
	if [ $# -eq 0 ]
	then
		with_mpi=0
	else
		with_mpi=$1
	fi
	ucx_inst_ptest=$ucx_inst/share/ucx/perftest

	# hack for perftest, no way to override params used in batch
	# todo: fix in perftest
	sed -s 's,-n [0-9]*,-n 100,g' $ucx_inst_ptest/msg_pow2 | sort -R >  $ucx_inst_ptest/msg_pow2_short
	cat $ucx_inst_ptest/test_types_uct                     | sort -R >  $ucx_inst_ptest/test_types_short_uct
	cat $ucx_inst_ptest/test_types_ucp     | grep -v cuda  | sort -R >  $ucx_inst_ptest/test_types_short_ucp
	cat $ucx_inst_ptest/test_types_ucp_rma | grep -v cuda  | sort -R >> $ucx_inst_ptest/test_types_short_ucp

	ucx_perftest="$ucx_inst/bin/ucx_perftest"
	uct_test_args="-b $ucx_inst_ptest/test_types_short_uct \
				-b $ucx_inst_ptest/msg_pow2_short -w 1"

	ucp_test_args="-b $ucx_inst_ptest/test_types_short_ucp \
				-b $ucx_inst_ptest/msg_pow2_short -w 1"

	if [ $with_mpi -ne 1 ]; then
		expect_failure "device id is not supported for memory allocator" \
			"$ucx_perftest" -t tag_lat -m host:0 -l
		expect_failure "device API is not supported for host" \
			"$ucx_perftest" -t ucp_put_lat -a -m host -l
		expect_failure "option requires an argument" \
			"$ucx_perftest" -t tag_lat -l -e

		# A failed test fails the batch, also when later tests pass
		printf '%s\n' "bad_dev -d no_such_dev" "good_dev -d lo" \
			> $ucx_inst_ptest/devices_fail_first
		expect_failure "Cannot use tcp/no_such_dev" \
			"$ucx_perftest" -b $ucx_inst_ptest/devices_fail_first \
			-b $ucx_inst_ptest/msg_pow2_short -t am_lat -D bcopy -x tcp -l
	fi

	# IP ifaces
	ip_ifaces=$(get_active_ip_ifaces)

	# shared memory, IB devices, IP ifaces
	devices="memory $(get_active_ib_devices) ${ip_ifaces}"

	# Run on all devices
	my_devices=$(get_my_tasks $devices)
	for ucx_dev in $my_devices
	do
		if [[ $ucx_dev =~ .*mlx5.* ]]; then
			opt_transports="-b $ucx_inst_ptest/transports"
			tls=`awk '{print $3 }' $ucx_inst_ptest/transports | tr '\n' ',' | sed -r 's/,$//; s/mlx5/x/g'`
			dev=$ucx_dev
		elif [[ $ucx_dev =~ memory ]]; then
			opt_transports="-x posix"
			tls="shm"
			dev="all"
		elif printf '%s\n' "$ip_ifaces" | grep -qxF "$ucx_dev"; then
			opt_transports="-x tcp"
			tls="tcp"
			dev=$ucx_dev
		else
			opt_transports="-x rc_verbs"
			tls="rc_v"
			dev=$ucx_dev
		fi

		echo "==== Running ucx_perf kit on $ucx_dev ===="
		if [ $with_mpi -eq 1 ]
		then
			# Run UCP performance test
			which mpirun
			$MPIRUN -np 2 -x UCX_NET_DEVICES=$dev -x UCX_TLS=$tls $ucx_perftest $ucp_test_args

			# Run UCP loopback performance test
			which mpirun
			$MPIRUN -np 1 -x UCX_NET_DEVICES=$dev -x UCX_TLS=$tls $ucx_perftest $ucp_test_args "-l"
		else
			export UCX_NET_DEVICES=$dev
			export UCX_TLS=$tls

			# Run UCT performance test
			run_client_server_app "$ucx_perftest" "$uct_test_args -d ${ucx_dev} ${opt_transports}" \
								"$(hostname)" 0 0

			# Run UCT loopback performance test
			run_loopback_app "$ucx_perftest" "$uct_test_args -d ${ucx_dev} ${opt_transports}"

			# Run UCP performance test
			run_client_server_app "$ucx_perftest" "$ucp_test_args" "$(hostname)" 0 0

			# Run UCP performance test with 2 threads
			run_client_server_app "$ucx_perftest" "$ucp_test_args -T 2" "$(hostname)" 0 0

			# Run UCP loopback performance test
			run_loopback_app "$ucx_perftest" "$ucp_test_args"

			unset UCX_NET_DEVICES
			unset UCX_TLS
		fi
	done

	# run cuda tests if cuda module was loaded and GPU is found, and only in
	# client/server mode, to reduce testing time
	if [ "X$have_cuda" != "Xno" ] && [ $with_mpi -ne 1 ]
	then
		gdr_options="n "
		if (lsmod | grep -q 'nv.*_peer.*mem')
		then
			echo "GPUDirectRDMA module (nv_peer_mem/nvidia_peermem) is present"
			gdr_options+="y "
		fi

		if [ $num_gpus -gt 1 ]; then
			export CUDA_VISIBLE_DEVICES=$(($worker%$num_gpus)),$(($(($worker+1))%$num_gpus))
		fi

		cat $ucx_inst_ptest/test_types_ucp | grep cuda | sort -R > $ucx_inst_ptest/test_types_short_ucp
		sed -s 's,-n [0-9]*,-n 10 -w 1,g' $ucx_inst_ptest/msg_pow2 | sort -R > $ucx_inst_ptest/msg_pow2_short

		echo "==== Running ucx_perf with cuda memory ===="

		expect_failure "device API is not supported for" \
			"$ucx_perftest" -t ucp_put_lat -a -m cuda,host -l
		$APP_TIMEOUT "$ucx_perftest" -t tag_lat -m cuda:0,host -s 8 -n 1 -w 0 -l -f
		expect_failure "device ids must match in loopback mode" \
			"$ucx_perftest" -t tag_lat -m cuda:0,cuda:1 -l
		expect_failure "cuda device index 2147483647 is invalid" \
			"$ucx_perftest" -t tag_lat -m cuda:2147483647 -s 8 -l

		if $APP_TIMEOUT $ucx_perftest -h 2>&1 | grep -q "cuda-async"
		then
			echo "==== Running ucx_perf with cuda-async memory ===="
			cuda_async_test_args="-t tag_lat -D contig,contig"
			cuda_async_test_args+=" -m cuda-async,cuda-async:0 -s 8 -n 10 -w 1"
			run_client_server_app "$ucx_perftest" "$cuda_async_test_args" \
					      "$(hostname)" 0 0
		else
			echo "==== cuda-async memory is not supported, skipping ===="
		fi

		if $ucx_perftest -h 2>&1 | grep -q "cuda-vmm"
		then
			# Fabric allocation needs an IMEX channel, and the fabric handle
			# granularity needs a GPU and driver which support fabric handles
			if cuda_vmm_output=$("$ucx_perftest" -t tag_lat -m cuda-vmm \
					     -s 8 -n 1 -w 0 -l 2>&1)
			then
				cuda_vmm_fabric=yes
			elif grep -qF "cuMemCreate() failed" <<< "$cuda_vmm_output"
			then
				cuda_vmm_fabric=no
			elif grep -qF "cuMemGetAllocationGranularity() failed" \
				<<< "$cuda_vmm_output"
			then
				cuda_vmm_fabric=unsupported
			else
				printf '%s\n' "$cuda_vmm_output"
				log_error "cuda-vmm loopback test failed"
				return 1
			fi

			if [ "$cuda_vmm_fabric" != "unsupported" ]
			then
				expect_failure "larger than the allocation granularity" \
					"$ucx_perftest" -t tag_lat -m cuda-vmm-multi -s 8 -n 1 -l
			fi

			if [ "$cuda_vmm_fabric" = "yes" ]
			then
				echo "==== Running ucx_perf with cuda-vmm memory ===="
				cuda_vmm_test_args="-t ucp_put_bw -n 10 -w 1"
				run_client_server_app "$ucx_perftest" \
						      "$cuda_vmm_test_args -m cuda-vmm -s 8" \
						      "$(hostname)" 0 0
				# gdr_copy cannot register a multi-chunk buffer
				# TODO: remove once openucx/ucx#12665 is merged
				export UCX_TLS=^gdr_copy
				run_client_server_app "$ucx_perftest" \
						      "$cuda_vmm_test_args -m cuda-vmm-multi -s 8388608" \
						      "$(hostname)" 0 0
				unset UCX_TLS
			else
				echo "==== cuda-vmm fabric memory is not supported, skipping ===="
			fi
		fi

		for memtype_cache in y n
		do
			for gdr in $gdr_options
			do
				export UCX_MEMTYPE_CACHE=$memtype_cache
				export UCX_IB_GPU_DIRECT_RDMA=$gdr
				run_client_server_app "$ucx_perftest" "$ucp_test_args" "$(hostname)" 0 0
				unset UCX_MEMTYPE_CACHE
				unset UCX_IB_GPU_DIRECT_RDMA
			done
		done

		# Memory type cache which tracks only explicitly registered memory,
		# since UCM events are disabled
		for gdr in $gdr_options
		do
			export UCX_MEM_EVENTS=n
			export UCX_MEMTYPE_CACHE=y
			export UCX_IB_GPU_DIRECT_RDMA=$gdr
			run_client_server_app "$ucx_perftest" "$ucp_test_args" "$(hostname)" 0 0
			unset UCX_MEM_EVENTS
			unset UCX_MEMTYPE_CACHE
			unset UCX_IB_GPU_DIRECT_RDMA
		done

		export UCX_TLS=self,shm,cma,cuda_copy
		run_client_server_app "$ucx_perftest" "$ucp_test_args" "$(hostname)" 0 0
		unset UCX_TLS

		# Specifically test cuda_ipc for large message sizes
		cat $ucx_inst_ptest/test_types_ucp | grep -v cuda | sort -R > $ucx_inst_ptest/test_types_cuda_ucp
		ucp_test_args_large="-b $ucx_inst_ptest/test_types_cuda_ucp \
			             -b $ucx_inst_ptest/msg_pow2_large -w 1"
		for ipc_cache in y n
		do
			export UCX_TLS=self,sm,cuda_copy,cuda_ipc
			export UCX_CUDA_IPC_CACHE=$ipc_cache
			run_client_server_app "$ucx_perftest" "$ucp_test_args_large" "$(hostname)" 0 0
			unset UCX_CUDA_IPC_CACHE
			unset UCX_TLS
		done

		echo "==== Running ucx_perf one-sided with cuda memory ===="

		# Add RMA tests to the list of tests
		cat $ucx_inst_ptest/test_types_ucp_rma | grep cuda | sort -R >> $ucx_inst_ptest/test_types_short_ucp
		run_client_server_app "$ucx_perftest" "$ucp_test_args" "$(hostname)" 0 0

		# Run AMO tests
		echo -e "4 -s 4\n8 -s 8" > "$ucx_inst_ptest/msg_atomic"
		ucp_test_args_atomic="-b $ucx_inst_ptest/test_types_ucp_amo \
			              -b $ucx_inst_ptest/msg_atomic \
				      -n 1000 -w 1"
		run_client_server_app "$ucx_perftest" "$ucp_test_args_atomic" "$(hostname)" 0 0

		unset CUDA_VISIBLE_DEVICES
	fi
}

start_perftest_daemon() {
	daemon_exe="$1"

	# Find daemon port
	dmn_port="$server_port"
	step_server_port

	# We explicitly disable cuda transport, because it's not p2p and therefore
	# imposes INVALIDATE_RMA flag for all lanes (@see ucp_ep_config_init).
	# However invalidating of imported rkeys is not supported by the daemon.
	# TODO: Should we support invalidation of imported keys?
	# Normally cuda_ipc cannot be used to communicate between host and DPU,
	# unless we run both processes on host for testing purposes.

	# Mandatory options to run the daemon
	# - UCX_RNDV_THRESH=0 is needed to enforce RNDV protocol usage, as it's the
	# only supported protocol between host and DPU
	# - UCX_RNDV_SCHEME=put_zcopy. On low buffer dimensions (below ~8KB) UCX
	# prefers bcopy over zero-copy, but bcopy workflow is not supported by DPU
	# daemon. The workaround is to force rendezvous scheme to use zero-copy.
	# get_zcopy option is not good enough, because bcopy is still selected for
	# tiny messages (below 64 bytes)
	dmn_env="UCX_TLS=^cuda UCX_TCP_CM_REUSEADDR=y UCX_RNDV_THRESH=0 UCX_RNDV_SCHEME=put_zcopy"

	# Run the daemon
	env $dmn_env $daemon_exe -p $dmn_port &

	# Return the daemon pid and port
	eval "$2=$!"
	eval "$3=$dmn_port"
}

#
# Run UCX performance daemon test
#
run_ucx_perftest_with_daemon() {
	ucx_inst_ptest=$ucx_inst/share/ucx/perftest

	ucx_perftest="$ucx_inst/bin/ucx_perftest"
	ucx_perftest_daemon="$ucx_inst/bin/ucx_perftest_daemon"
	ucp_test_args="-b $ucx_inst_ptest/test_types_ucp_daemon"

	devices="$(get_ib_bf_devices $(get_active_ib_devices))"
	for ucx_dev in $devices
	do
		echo "==== Running ucx_perftest over a daemon on $ucx_dev ===="
		ip_addr=$(get_rdma_device_ip_addr $ucx_dev)
		if [ -z "$ip_addr" ]
		then
			echo "Cannot find IPv4 address for device $ucx_dev"
			continue
		fi

		export UCX_NET_DEVICES=$ucx_dev

		# Start client and server daemons
		start_perftest_daemon $ucx_perftest_daemon server_dmn_pid server_dmn_port
		start_perftest_daemon $ucx_perftest_daemon client_dmn_pid client_dmn_port

		ucp_client_args="-g $ip_addr:$client_dmn_port -G $ip_addr:$server_dmn_port $(hostname)"

		run_client_server_app "$ucx_perftest" "$ucp_test_args" "$ucp_client_args" 0 0

		kill ${client_dmn_pid} || true # ignore failure
		kill ${server_dmn_pid} || true # ignore failure
		wait_app $client_dmn_pid "perftest client daemon" || true
		wait_app $server_dmn_pid "perftest server daemon" || true

		unset UCX_TLS
		unset UCX_NET_DEVICES
	done
}

#
# Run the cuda device perftest against a given install prefix, capturing the
# client output to a results file (when given).
#
run_device_perftest_at() {
	local inst=$1
	local out_file=${2:-}
	# TODO: Run on all GPUs & NICs combinations
	local ucp_test_args="-b ${inst}/share/ucx/perftest/test_types_ucp_device_cuda"
	local ucp_client_args="-a $(hostname)"

	# Pin both peers without constraining the installed batch configuration
	export CUDA_VISIBLE_DEVICES=$(($worker%$num_gpus))
	# TODO: Run with cuda_ipc_tls (cuda_copy,rc,cuda_ipc)
	export UCX_TLS="cuda_copy,rc,rc_gda"
	# Bound both peers so a hung build cannot stall the job
	run_client_server_app "timeout -s ABRT -k 30s 5m ${inst}/bin/ucx_perftest" \
		"${ucp_test_args}" "${ucp_client_args}" 0 0 "${out_file}"
	unset UCX_TLS
	unset CUDA_VISIBLE_DEVICES
}

#
# Build UCX at a specific commit into a given install prefix, used to
# produce the "before" binaries for perf regression compare. Built in devel
# mode to match the head leg's devel build; gtest is disabled because it is
# never run here and does not change the ucx_perftest / libucp / libuct codegen.
#
build_ucx_at_commit() {
	local sha=$1
	local inst=$2
	local base_src="${WORKSPACE}/base-src"

	(cd "${WORKSPACE}" && git worktree add -f --detach "${base_src}" "${sha}") \
		|| return 1

	local rc=0
	(
		WORKSPACE="${base_src}"
		ucx_inst="${inst}"
		prepare
		build devel --disable-gtest --without-valgrind
	) || rc=1

	(cd "${WORKSPACE}" && git worktree remove --force "${base_src}") || true
	return ${rc}
}

#
# Run UCX performance cuda device test, and (on a PR build) compare the
# bandwidth/latency against the PR base to catch device-API regressions.
#
run_ucx_perftest_cuda_device() {
	if [ "X$have_cuda" == "Xno" ]; then
		echo "==== CUDA not available, skipping CUDA device tests ===="
		return 0
	fi

	if ! has_gpunetio_devel; then
		echo "==== DOCA not available, skipping CUDA device tests ===="
		return 0
	fi

	num_gpus=$(get_num_gpus)
	if [ "$num_gpus" -eq 0 ]; then
		echo "==== No NVIDIA GPUs found, skipping CUDA device tests ===="
		return 0
	fi

	echo "==== Running ucx_perftest with cuda kernel ===="
	local repeat="${PERFTEST_REPEAT:-3}"
	# OSU perf (dedicated nodes) uses 5%; device perf runs on shared, noisier
	# GPU CI nodes, so the default tolerance is higher.
	local threshold="${PERFTEST_REGRESSION_THRESHOLD:-15}"
	local res_dir="${WORKSPACE}/device_perf"
	rm -rf "${res_dir}"
	mkdir -p "${res_dir}"

	# On a PR build the checkout is the merge ref: HEAD^1 is the target branch
	# tip (base) and HEAD^2 is the PR head. master / non-merge builds have no
	# HEAD^2, so there is nothing to compare against - run once for coverage.
	if ! (cd "${WORKSPACE}" && git rev-parse --verify -q HEAD^2 >/dev/null 2>&1)
	then
		echo "==== Not a PR merge build; running device perftest without comparison ===="
		run_device_perftest_at "${ucx_inst}"
		return 0
	fi

	local base_sha
	local base_inst="${WORKSPACE}/install-base"
	base_sha=$(cd "${WORKSPACE}" && git rev-parse HEAD^1)
	echo "==== Building base ${base_sha} for device perftest comparison ===="
	if ! build_ucx_at_commit "${base_sha}" "${base_inst}"
	then
		echo "==== Base build failed; running device perftest without comparison ===="
		run_device_perftest_at "${ucx_inst}"
		return 0
	fi

	# Interleave head/base runs so both see the same node-load window - on the
	# shared GPU CI nodes, measuring them far apart would skew the comparison.
	# Alternate the order each iteration so warmup cost is not always paid by
	# the same side. Base-run failures are tolerated ('|| true'): the check is
	# advisory and a broken base must not fail the job; the compare script
	# reports missing baseline data as a warning.
	local i
	for i in $(seq 1 "${repeat}")
	do
		if [ $((i % 2)) -eq 1 ]
		then
			run_device_perftest_at "${ucx_inst}"  "${res_dir}/head.${i}.txt"
			run_device_perftest_at "${base_inst}" "${res_dir}/base.${i}.txt" || true
		else
			run_device_perftest_at "${base_inst}" "${res_dir}/base.${i}.txt" || true
			run_device_perftest_at "${ucx_inst}"  "${res_dir}/head.${i}.txt"
		fi
	done

	echo "==== Comparing device perftest: base vs head ===="
	python3 "${ucx_src_dir}/../buildlib/tools/compare_ucx_perftest.py" \
		--names "${ucx_inst}/share/ucx/perftest/test_types_ucp_device_cuda" \
		--threshold "${threshold}" \
		--base "${res_dir}"/base.*.txt \
		--head "${res_dir}"/head.*.txt
}

#
# Run UCX performance test from a config file on all active IB devices
#
run_ucx_perftest_config() {
	config_name=$1
	tmp_name=$2
	test_label=$3

	ucx_inst_ptest=$ucx_inst/share/ucx/perftest
	ucx_perftest="$ucx_inst/bin/ucx_perftest"

	if [ "X$have_cuda" != "Xno" ] && [ "$(get_num_gpus)" -gt 0 ]; then
		cat $ucx_inst_ptest/$config_name | \
			sort -R > $ucx_inst_ptest/$tmp_name
	else
		echo "==== CUDA not available, running host-only $test_label tests ===="
		cat $ucx_inst_ptest/$config_name | grep -v cuda | \
			sort -R > $ucx_inst_ptest/$tmp_name
	fi

	ucp_test_args="-b $ucx_inst_ptest/$tmp_name -w 1"

	for ucx_dev in $(get_active_ib_devices)
	do
		echo "==== Running ucx_perftest $test_label on $ucx_dev ===="
		export UCX_NET_DEVICES=$ucx_dev
		run_client_server_app "$ucx_perftest" "$ucp_test_args" "$(hostname)" 0 0
		unset UCX_NET_DEVICES
	done
}

#
# Run UCX scatter-gather list (SGL) performance test
#
run_ucx_perftest_sgl() {
	run_ucx_perftest_config test_types_ucp_sgl test_types_sgl_ucp SGL
}

#
# Run UCX bandwidth performance test rotating several message buffers
#
run_ucx_perftest_buffers() {
	expect_failure "multiple message buffers are only supported" \
		"$ucx_inst/bin/ucx_perftest" -t ucp_put_lat -u 2 -l
	run_ucx_perftest_config test_types_ucp_buffers test_types_buffers_ucp \
		"buffer rotation"
}

#
# Run UCX one-sided performance test with IOV datatype
#
run_ucx_perftest_rma_iov() {
	run_ucx_perftest_config test_types_ucp_rma_iov test_types_rma_iov_ucp \
		"IOV RMA"
}

#
# Test malloc hooks with mpi
#
test_malloc_hooks_mpi() {
	for mode in reloc bistro
	do
		for tname in malloc_hooks malloc_hooks_unmapped external_events flag_no_install
		do
			echo "==== Running memory hook (${tname} mode ${mode}) on MPI ===="
			which mpirun
			$MPIRUN -np 1 \
				./test/mpi/test_memhooks -t $tname -m ${mode}
		done

		echo "==== Running memory hook (malloc_hooks mode ${mode}) on MPI with LD_PRELOAD ===="
		ucm_lib=$PWD/src/ucm/.libs/libucm.so
		ls -l $ucm_lib
		which mpirun
		$MPIRUN -np 1 -x LD_PRELOAD=$ucm_lib \
			./test/mpi/test_memhooks -t malloc_hooks -m ${mode}
	done
}

#
# Run tests with MPI library
#
run_mpi_tests() {
	prev_LD_LIBRARY_PATH=$LD_LIBRARY_PATH
	mpi_module=hpcx-ga-gcc
	if module_load ${mpi_module}
	then
		if mpirun --version
		then
			# Prevent our tests from using UCX libraries from hpcx module by prepending
			# our local library path first
			save_LD_LIBRARY_PATH=${LD_LIBRARY_PATH}
			export LD_LIBRARY_PATH=${ucx_inst}/lib:${MPI_HOME}/lib:${prev_LD_LIBRARY_PATH}

			build release-mt --with-mpi --enable-assertions

			# check whether installation is valid (it compiles examples at least)
			$MAKEP installcheck

			MPIRUN_COMMON="$APP_TIMEOUT mpirun \
					--allow-run-as-root \
					--bind-to none \
					-x UCX_ERROR_SIGNALS \
					-x UCX_HANDLE_ERRORS"

			MPIRUN="${MPIRUN_COMMON} \
					-mca pml ob1 \
					-mca osc ^ucx \
					-mca btl tcp,self \
					-mca btl_tcp_if_include lo \
					-mca orte_allowed_exit_without_sync 1 \
					-mca coll ^hcoll,ml,ucc"

			# One worker runs the MPI tests, so cover all devices here
			worker=0 nworkers=1 run_ucx_perftest 1

			test_malloc_hooks_mpi

			if [ "X$have_cuda" != "Xno" ] && [ -x ./test/mpi/test_mpi_cuda ]
			then
				echo "==== Running MPI CUDA tests ===="
				${MPIRUN_COMMON} -np 2 ./test/mpi/test_mpi_cuda

				echo "==== Running MPI CUDA tests without cuda_ipc ===="
				${MPIRUN_COMMON} -np 2  -x UCX_TLS=^cuda_ipc \
						./test/mpi/test_mpi_cuda

				echo "==== Running MPI CUDA tests with put_ppln ===="
				${MPIRUN_COMMON} -np 2  -x UCX_RNDV_SCHEME=put_ppln \
						./test/mpi/test_mpi_cuda
			fi

			if [ "X$have_cuda" != "Xno" ] && [ -x ./test/mpi/test_rma_cuda ]
			then
				echo "==== Running RMA CUDA tests ===="
				${MPIRUN_COMMON} -np 2 ./test/mpi/test_rma_cuda
			fi

			# test_ucp_rkey_destroy are not run: they fail on the CI GPU hosts

			# Restore LD_LIBRARY_PATH so subsequent tests will not take UCX libs
			# from installation directory
			export LD_LIBRARY_PATH=${save_LD_LIBRARY_PATH}

			make_clean distclean
		else
			echo "==== Not running MPI tests ===="
		fi

		module unload ${mpi_module}
	else
		echo "==== Not running MPI tests ===="
	fi
}

build_ucx_profiling_test() {
	# compile the profiling example code
	gcc -o ucx_profiling ../test/apps/profiling/ucx_profiling.c \
		-lm -lucs -I${ucx_inst}/include -L${ucx_inst}/lib -Wl,-rpath=${ucx_inst}/lib
}

#
# Test profiling infrastructure
#
test_profiling() {
	echo "==== Running profiling example  ===="

	build_ucx_profiling_test

	UCX_PROFILE_MODE=log UCX_PROFILE_FILE=ucx_jenkins.prof $APP_TIMEOUT ./ucx_profiling

	UCX_READ_PROFILE="$APP_TIMEOUT ${ucx_inst}/bin/ucx_read_profile"
	$UCX_READ_PROFILE -r ucx_jenkins.prof | grep "printf" -C 20
	$UCX_READ_PROFILE -r ucx_jenkins.prof | grep -q "calc_pi"
	$UCX_READ_PROFILE -r ucx_jenkins.prof | grep -q "print_pi"
}

test_ucs_load() {
	if [ -z "${have_ptrace}" ] || [ -z "${have_strace}" ]
	then
		log_warning "==== Not running UCS library loading test ===="
		return
	fi

	build_ucx_profiling_test

	# Make sure UCS library constructor does not call socket()
	echo "==== Running UCS library loading test ===="
	$APP_TIMEOUT strace ./ucx_profiling &> strace.log
	! grep '^socket' strace.log
}

test_ucs_dlopen() {
	$MAKEP

	# Make sure UCM is not unloaded
	echo "==== Running UCS dlopen test with memhooks ===="
	$APP_TIMEOUT ./test/apps/test_ucs_dlopen

	# Test global config list integrity after loading/unloading of UCT
	echo "==== Running test_dlopen_cfg_print ===="
	$APP_TIMEOUT ./test/apps/test_dlopen_cfg_print
}

test_ucp_dlopen() {
	# Make sure UCP library, when opened with dlopen(), loads CMA module
	LIB_CMA=`find ${ucx_inst} -name libuct_cma.so.0`
	if [ -n "$LIB_CMA" ]
	then
		echo "==== Running UCP library loading test ===="
		$APP_TIMEOUT ./test/apps/test_ucp_dlopen | grep 'cma'
	else
		echo "==== Not running UCP library loading test ===="
	fi

	# Test module allow-list
	UCX_MODULES=^ib,rdmacm $APP_TIMEOUT ./src/tools/info/ucx_info -d |& tee ucx_info_noib.log
	if grep -in "component:\s*ib$" ucx_info_noib.log
	then
		echo "IB module was loaded even though it was disabled"
		exit 1
	fi

	# Test module allow-list passed through ucp_config_modify()
	$APP_TIMEOUT ./test/apps/test_ucp_config -c "UCX_MODULES=^ib,rdmacm" |& tee ucx_config_noib.log
	if grep -in "component:\s*ib$" ucx_config_noib.log
	then
		echo "IB module was loaded even though it was disabled"
		exit 1
	fi
}

test_ucm_hooks() {
    total=30
    # Leave a CPU to the patching thread: with more threads than CPUs, a thread
    # preempted inside the patched code may not run again before the bistro
    # grace period ends
    num_cpus=$((NPROC < $(nproc) ? NPROC : $(nproc)))
    max_threads=$((num_cpus > 1 ? num_cpus - 1 : 1))
    echo "==== Running UCM Bistro hook test ===="
    for i in $(seq 1 $total); do
        threads=$(((RANDOM % max_threads) + 1))

        echo "iteration $i/$total: $threads threads"
        timeout 10 ./test/apps/test_hooks -n $threads >test_hooks.log 2>&1 || \
            { \
                echo "ERROR running bistro hook test:"; \
                cat test_hooks.log; \
                exit 1; \
            }
    done

    echo "SUCCESS running bistro hook test:"
    cat test_hooks.log
}

test_init_mt() {
	echo "==== Running multi-thread init ===="
	# Each thread requires 5MB. Cap threads number by total available shared memory.
	max_threads=$(df /dev/shm | awk '/shm/ {printf "%d", $4 / 5000}')
	num_threads=$(($max_threads < $(nproc) ? $max_threads : $(nproc)))
	$MAKEP
	for ((i=0;i<10;++i))
	do
		OMP_NUM_THREADS=$num_threads timeout 5m ./test/apps/test_init_mt
	done
}

test_memtrack() {
	echo "==== Running memtrack test ===="
	UCX_MEMTRACK_DEST=stdout GTEST_FILTER=test_memtrack.sanity $TIMEOUT make -C ./test/gtest test

	echo "==== Running memtrack limit test ===="
	UCX_MEMTRACK_DEST=stdout UCX_HANDLE_ERRORS=none UCX_MEMTRACK_LIMIT=512MB $APP_TIMEOUT ./test/apps/test_memtrack_limit |& grep -C 100 'SUCCESS'
	UCX_MEMTRACK_DEST=stdout UCX_HANDLE_ERRORS=none UCX_MEMTRACK_LIMIT=412MB $APP_TIMEOUT ./test/apps/test_memtrack_limit |& grep -C 100 'reached'
}

test_unused_env_var() {
	# We must create a UCP worker to get the warning about unused variables
	echo "==== Running ucx_info env vars test ===="
	UCX_IB_PORTS=mlx5_0:1 $APP_TIMEOUT ./src/tools/info/ucx_info -epw -u t | grep "unused" | grep -q -E "UCX_IB_PORTS"

	# Check that suggestions for similar ucx env vars are printed
	echo "==== Running fuzzy match test ===="
	$APP_TIMEOUT ../test/apps/test_fuzzy_match.py --ucx_info ./src/tools/info/ucx_info
}

ucx_build_has() {
	$APP_TIMEOUT ./src/tools/info/ucx_info -b | grep -qP "^#define $1 +1\$"
}

test_env_var_aliases() {
	echo "==== Running MLX5 env var aliases test ===="
	if ucx_build_has IBV_HW_TM
	then
		vars=( "TM_ENABLE" "TM_LIST_SIZE" "TX_MAX_BB" )
		for var in "${vars[@]}"
		do
			for tl in "RC_MLX5" "DC_MLX5"
			do
				val=$($APP_TIMEOUT ./src/tools/info/ucx_info -c | grep "${tl}_${var}" | cut -d'=' -f2)
				if [ -z $val ]
				then
					echo "UCX_${tl}_${var} does not exist in UCX config"
					exit 1
				fi
				# To check that changing env var takes an effect,
				# create some value, which is different from the default.
				magic_val=`echo $val | sed -e ' s/inf\|auto/15/; s/n/swap/; s/y/n/; s/swap/y/; s/\([0-9]\)/\11/'`

				# Check that both (tl name and common RC) aliases work
				for var_alias in "RC" $tl
				do
					var_name=UCX_${var_alias}_${var}
					val_set=$(export $var_name=$magic_val; $APP_TIMEOUT ./src/tools/info/ucx_info -c | grep "${tl}_${var}" | cut -d'=' -f2)
					if [ "$val_set" != "$magic_val" ]
					then
						echo "Can't set $var_name"
						exit 1
					fi
				done
			done
		done
	else
		echo "HW TM is not compiled in UCX"
	fi
}

test_malloc_hook() {
	echo "==== Running malloc hooks test ===="
	if [ -x ./test/apps/test_tcmalloc ]
	then
		$APP_TIMEOUT ./test/apps/test_tcmalloc
	fi
}

test_no_cuda_context() {
	echo "==== Running no CUDA context test ===="
	if [ "X$have_cuda" != "Xno" ] && [ -x ./test/apps/test_no_cuda_ctx ]
	then
		$APP_TIMEOUT ./test/apps/test_no_cuda_ctx
	fi
}

run_gtest_watchdog_test() {
	watchdog_timeout=$1
	sleep_time=$2
	expected_runtime=$3
	expected_err_str="Connection timed out - abort testing"

	echo "==== Running watchdog timeout test ===="

	start_time=`date +%s`

	$TIMEOUT env WATCHDOG_GTEST_TIMEOUT_=$watchdog_timeout \
		WATCHDOG_GTEST_SLEEP_TIME_=$sleep_time \
		GTEST_FILTER=test_watchdog.watchdog_timeout \
		make -C ./test/gtest test 2>&1 | tee watchdog_timeout_test &
	pid=$!
	wait $pid

	end_time=`date +%s`

	res="$(grep -x "$expected_err_str" watchdog_timeout_test)" || true

	rm -f watchdog_timeout_test

	if [ "$res" != "$expected_err_str" ]
	then
		echo "didn't find [$expected_err_str] string in the test output"
		exit 1
	fi

	runtime=$(($end_time-$start_time))

	if [ $runtime -gt $expected_runtime ]
	then
		echo "Watchdog timeout test takes $runtime seconds that" \
			"is greater than expected $expected_runtime seconds"
		exit 1
	fi
}

run_cuda_usr_ctx_gtest() {
	echo "==== Running cuda user context test ===="
	$TIMEOUT env \
		GTEST_CLEAR_CUDA_CTX_=y \
		GTEST_FILTER='*test_p2p_create_destroy_ctx*' \
		make -C test/gtest test
}

run_malloc_hook_gtest() {
	# GTEST_SHARD_INDEX/GTEST_TOTAL_SHARDS should NOT be set

	echo "==== Running malloc hooks mallopt() test, $compiler_name compiler ===="
	$TIMEOUT env \
		UCX_IB_RCACHE=n \
		MALLOC_TRIM_THRESHOLD_=-1 \
		MALLOC_MMAP_THRESHOLD_=-1 \
		GTEST_FILTER=malloc_hook_cplusplus.mallopt \
			make -C test/gtest test

	echo "==== Running malloc hooks mmap_ptrs test with MMAP_THRESHOLD=16384, $compiler_name compiler ===="
	$TIMEOUT env \
		MALLOC_MMAP_THRESHOLD_=16384 \
		GTEST_FILTER=malloc_hook_cplusplus.mmap_ptrs \
			make -C test/gtest test

	echo "==== Running cuda hooks, $compiler_name compiler ===="
	$TIMEOUT env \
		GTEST_FILTER='cuda_hooks.*' \
			make -C test/gtest test

	echo "==== Running cuda hooks with far jump, $compiler_name compiler ===="
	$TIMEOUT env \
		UCX_MEM_BISTRO_FORCE_FAR_JUMP=y \
		GTEST_FILTER='cuda_hooks.*' \
			make -C test/gtest test
}

run_rc_verbs_nosrq_gtest() {
	gtest_filter='rc_verbs/test_rc*'
	gtest_filter+=':rc_verbs/test_uct_peer_failure*'
	gtest_filter+=':rc_verbs/test_uct_pending*'
	gtest_filter+=':rc_verbs/uct_flush_test*'
	gtest_filter+=':rc_verbs/uct_p2p_am_test*'
	gtest_filter+=':rc/test_ucp_peer_failure*'
	gtest_filter+=':rc/test_ucp_tag_match*'
	gtest_filter+=':rc/test_ucp_wireup*'
	gtest_filter+=':-*test_rc_no_srq*:*test_rc_srq_select*'

	echo "==== Running rc_verbs gtest with SRQ disabled ===="
	# Use finite RNR retries so that persistent RNR fails with an explicit
	# retry-exceeded error instead of hanging until the watchdog aborts.
	$TIMEOUT env \
		UCX_RC_VERBS_SRQ_ENABLE=n \
		UCX_RC_VERBS_RX_CQ_LEN=262144 \
		UCX_RC_VERBS_RX_MAX_WR=64 \
		UCX_RC_VERBS_RNR_RETRY_COUNT=6 \
		GTEST_FILTER="$gtest_filter" \
		make -C test/gtest test
}

set_gtest_common_test_flags() {
	export GTEST_RANDOM_SEED=0
	export GTEST_SHUFFLE=1
	# Run UCT tests for TCP over fastest device only
	export GTEST_UCT_TCP_FASTEST_DEV=1
	export OMP_NUM_THREADS=4
}

set_gtest_make_test_flags() {
	set_gtest_common_test_flags

	# Distribute the tests among the workers
	export GTEST_SHARD_INDEX=$worker
	export GTEST_TOTAL_SHARDS=$nworkers
	# Report TOP-20 longest test at the end of testing
	export GTEST_REPORT_LONGEST_TESTS=20

	GTEST_EXTRA_ARGS=""
	if [ "$TEST_PERF" == 1 ] && [[ "$VALGRIND_CHECK" != "yes" ]]
	then
		# Check performance with 10 retries and 2 seconds interval
		GTEST_EXTRA_ARGS="$GTEST_EXTRA_ARGS -p 10 -i 2.0"
	fi
	export GTEST_EXTRA_ARGS
}

unset_test_flags() {
	unset OMP_NUM_THREADS

	unset GTEST_EXTRA_ARGS
	unset GTEST_REPORT_LONGEST_TESTS
	unset GTEST_TOTAL_SHARDS
	unset GTEST_SHARD_INDEX
	unset GTEST_UCT_TCP_FASTEST_DEV
	unset GTEST_SHUFFLE
	unset GTEST_RANDOM_SEED
}

run_specific_tests() {
	set_gtest_common_test_flags

	# Run specific tests
	do_distributed_task 0 5 run_cuda_usr_ctx_gtest
	do_distributed_task 1 5 run_malloc_hook_gtest
	do_distributed_task 2 5 run_gtest_watchdog_test 5 60 300
	do_distributed_task 3 5 test_memtrack
	do_distributed_task 4 5 run_rc_verbs_nosrq_gtest

	unset_test_flags
}

#
# Run the test suite (gtest)
# Arguments: <compiler-name> <make-target> [configure-flags]
#
run_gtest_make() {
	compiler_name=$1
	make_target=$2

	set_gtest_make_test_flags

	# Run all tests
	echo "==== Running make -C test/gtest $make_target, $compiler_name compiler ===="
	$TIMEOUT make -C test/gtest $make_target

	unset_test_flags
}

#
# Run the test suite (gtest)
# Arguments: <compiler-name> [configure-flags]
#
run_gtest() {
	compiler_name=$1

	run_specific_tests
	run_gtest_make $compiler_name test
}

run_gtest_armclang() {
	if [[ $(hostname) =~ '-bf1' ]]
	then
		# Skip armclang test on SoC platform
		return 0
	fi

	if module_load arm-compiler/arm-hpc-compiler
	then
		if armclang -v
		then
			# Force using loaded gcc toolchain instead of host gcc, to avoid
			# compatibility issues
			ARMCLANG_CFLAGS=""
			if [ -n ${GCC_DIR} ]; then
				ARMCLANG_CFLAGS+=" --gcc-toolchain=${GCC_DIR}"
			fi

			# Disable go build, since armclang has some old go compiler.
			build devel --enable-gtest "$@" \
				CC=armclang \
				CXX=armclang++ \
				CFLAGS="${ARMCLANG_CFLAGS}" \
				--without-go \
				--without-valgrind

			run_gtest "armclang"
		else
			echo "==== Not running with armclang compiler ===="
			log_warning "armclang compiler is unusable"
		fi

		module unload arm-compiler/arm-hpc-compiler
	else
		echo "==== Not running with armclang compiler ===="
	fi
}

#
# Run the test suite (gtest) in release configuration with small subset of tests
#
run_gtest_release() {
	export GTEST_SHARD_INDEX=0
	export GTEST_TOTAL_SHARDS=1
	export GTEST_RANDOM_SEED=0
	export GTEST_SHUFFLE=1
	export OMP_NUM_THREADS=4

	echo "==== Running unit tests (release configuration) ===="
	# Check:
	# - Important object sizes
	# - Unexpected RNDV test, to cover rkey handling in tag offload flow
	#   (see GH #3827 for details)
	env GTEST_FILTER=\*test_obj_size\*:\*test_ucp_tag_match.rndv_rts_unexp\* \
		$TIMEOUT make -C test/gtest test

	unset OMP_NUM_THREADS
	unset GTEST_SHARD_INDEX
	unset GTEST_TOTAL_SHARDS
	unset GTEST_RANDOM_SEED
	unset GTEST_SHUFFLE
}

run_ucx_info() {
	echo "==== Running ucx_info ===="

	$APP_TIMEOUT ./src/tools/info/ucx_info -s -f -c -v -y -d -b -p -w -e -uart -m 20M -T -M
}

run_ucx_tl_check() {
	# Test transport selection
	$APP_TIMEOUT ../test/apps/test_ucx_tls.py -p $ucx_inst

	# Test setting many lanes
	UCX_IB_NUM_PATHS=8 \
		UCX_MAX_EAGER_LANES=4 \
		UCX_MAX_RNDV_LANES=4 \
		$APP_TIMEOUT ./src/tools/info/ucx_info -u t -e
}

#
# Run release mode tests
#
run_release_mode_tests() {
	build release --enable-gtest
	test_profiling
	test_ucs_load
	test_ucp_dlopen
	run_gtest_release
	test_ucm_hooks
}

#
# Run nt_buffer_transfer tests
#
run_nt_buffer_transfer_build() {
	expected=$1
	shift

	build release --enable-gtest --enable-optimizations "$@"
	actual=no
	if ucx_build_has HAVE_NT_AVX512BW
	then
		actual=yes
	fi

	if [ "$actual" != "$expected" ]
	then
		azure_log_error "HAVE_NT_AVX512BW is $actual, expected $expected ($*)"
		exit 1
	fi

	echo "==== Running test_arch tests ($*) ===="
	$TIMEOUT ./test/gtest/gtest --gtest_filter="test_arch.*"
}

run_nt_buffer_transfer_tests() {
	host_avx512bw=no
	if grep -qw avx512bw /proc/cpuinfo
	then
		host_avx512bw=yes
	fi

	run_nt_buffer_transfer_build no
	run_nt_buffer_transfer_build $host_avx512bw --with-avx512bw
}

set_ucx_common_test_env() {
	export UCX_HANDLE_ERRORS=bt
	export UCX_ERROR_SIGNALS=SIGILL,SIGSEGV,SIGBUS,SIGFPE,SIGPIPE,SIGABRT
	export UCX_TCP_PORT_RANGE="$((33000 + EXECUTOR_NUMBER * 1000))-$((33999 + EXECUTOR_NUMBER * 1000))"
	export UCX_TCP_CM_REUSEADDR=y

	# Don't cross-connect RoCE devices
	export UCX_IB_ROCE_SUBNET_PREFIX_LEN=inf

	export LSAN_OPTIONS=suppressions=${WORKSPACE}/contrib/lsan.supp
	export ASAN_OPTIONS=protect_shadow_gap=0
}

run_configure_tests() {
	echo "==== Run configure tests ===="

	../contrib/configure-release --with-verbs
	grep 'build_modules=' config.log
	if ! grep -qwE '^build_modules=.*:ib.*:rdmacm.*:mlx5' config.log
	then
		azure_log_error "missing modules configuring with verbs"
		exit 1
	fi

	../contrib/configure-release --without-verbs
	grep 'build_modules=' config.log
	if grep -wE '^build_modules=.*:(ib|rdmacm|efa|mlx5)' config.log
	then
		azure_log_error "some modules were not disabled without verbs"
		exit 1
	fi
}

#
# Build for devel tests and gtest, or for ASAN
#
build_for_tests() {
	if [[ "$ASAN_CHECK" == "yes" ]]; then
		build devel --enable-gtest --enable-asan --without-valgrind
		return
	fi

	export UCX_PROTO_REQUEST_RESET=y

	# configuration related tests
	run_configure_tests

	build devel --enable-gtest --without-valgrind
}

#
# Run all tests
#
run_tests() {
	export UCX_PROTO_REQUEST_RESET=y

	[ -n "$PREBUILT_TARBALL" ] || build_for_tests

	# devel mode tests
	do_distributed_task 0 4 test_unused_env_var
	do_distributed_task 1 4 run_ucx_info
	do_distributed_task 2 4 run_ucx_tl_check
	do_distributed_task 3 4 test_ucs_dlopen
	do_distributed_task 0 4 test_env_var_aliases
	do_distributed_task 1 4 test_malloc_hook
	do_distributed_task 2 4 test_init_mt
	do_distributed_task 3 4 run_ucp_client_server
	do_distributed_task 0 4 test_no_cuda_context
	do_distributed_task 1 4 run_ucx_perftest_with_daemon
	do_distributed_task 1 4 run_ucx_perftest_cuda_device
	do_distributed_task 2 4 run_ucx_perftest_sgl
	do_distributed_task 3 4 run_ucx_perftest_rma_iov
	do_distributed_task 0 4 run_ucx_perftest_buffers

	# long devel tests
	do_distributed_task 0 4 run_ucp_hello
	do_distributed_task 1 4 run_uct_hello
	do_distributed_task 2 4 run_ucx_perftest
	do_distributed_task 3 4 run_io_demo

	# all are running gtest
	run_gtest "default"

	# build and run gtest with armclang
	run_gtest_armclang

	# release mode tests
	do_distributed_task 0 4 run_release_mode_tests

	# nt_buffer_transfer tests
	do_distributed_task 0 4 run_nt_buffer_transfer_tests

	# fault tolerance tests
	do_distributed_task 1 4 run_ucx_perftest_fault_tolerance

	# mpi tests, last: they rebuild the tree
	do_distributed_task 1 4 run_mpi_tests
}

run_asan_check() {
	[ -n "$PREBUILT_TARBALL" ] || build_for_tests

	if ! ldd ${WORKSPACE}/build-test/test/gtest/gtest | grep -q "libasan.so"
	then
		azure_log_error "Error: ASan is not loaded."
		exit 1
	fi

	run_gtest "default"
}

run_valgrind_check() {
	if [[ $(uname -m) =~ "aarch" ]] || [[ $(uname -m) =~ "ppc" ]]; then
		echo "==== Skip valgrind tests on `uname -m` ===="
		return
	fi

	# Load newer valgrind if native is older than 3.10
	if ! (echo "valgrind-3.10.0"; valgrind --version) | sort -CV; then
		echo "load new valgrind"
		module load tools/valgrind-3.12.0
	fi

	echo "==== Run valgrind tests ===="
	build devel --enable-gtest
	run_gtest_make "default" test_valgrind
	module unload tools/valgrind-3.12.0
}

prepare
try_load_cuda_env

if [ -n "$PREBUILT_TARBALL" ]
then
	# Give the whole tree one timestamp, newer than the fresh checkout, so make
	# treats every prebuilt target as up to date
	tar -xf "$PREBUILT_TARBALL" -C ${WORKSPACE}
	now=$(date +%s.%N)
	find ${WORKSPACE}/build-test ${WORKSPACE}/install -exec touch -h -d "@${now}" {} +

	# The tree holds absolute paths, so it only works at the path it was built in
	prebuilt_workspace=$(cat ${WORKSPACE}/build-test/prebuilt_workspace)
	if [ "${prebuilt_workspace}" != "${WORKSPACE}" ]
	then
		log_error "Prebuilt tree is from ${prebuilt_workspace}, workspace is ${WORKSPACE}"
		exit 1
	fi
fi

if [ "$RUN_TESTS" == "yes" ]
then
    check_machine
    set_ucx_common_test_env

    if [ -n "$BUILD_ONLY_TARBALL" ]; then
        build_for_tests
        echo "${WORKSPACE}" > ${WORKSPACE}/build-test/prebuilt_workspace
        tar -cf "$BUILD_ONLY_TARBALL" -C ${WORKSPACE} build-test install
    elif [[ "$ASAN_CHECK" == "yes" ]]; then
        run_asan_check
    elif [[ "$VALGRIND_CHECK" == "yes" ]]; then
        run_valgrind_check
    else
        run_tests
    fi
fi
