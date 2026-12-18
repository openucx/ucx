#!/bin/bash
#SBATCH --job-name=ucx-checkpoint
#SBATCH --nodes=3
#SBATCH --exclusive
#SBATCH --time=00:30:00
#
# Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
#
# See file LICENSE for terms.
#
# Checkpoint/restore test for UCX process-wide state.
#
# ucx_perftest --checkpoint reads its tests from a FIFO and waits for the next
# one with no UCP context. Then it is dumped with CRIU and restored on the next
# node of the Slurm allocation. The logs show the identity UCX sees in every
# test, and the protocols it selects.
#
# Usage, in an allocation of 2 nodes or more, from salloc or with sbatch:
#   test_checkpoint.sh [loopback|client_server] [batch-file]
#   client_server: the client stays on the first node, the server moves to
#                  the other nodes and to the first one
#   batch-file: tests, one checkpoint between every two, default:
#               test_types_ucp_checkpoint installed with ucx_perftest, with
#               host and CUDA memory
#
# CUDA is suspended around every checkpoint when ucx_perftest uses it, steps
# get a GPU when the allocation has some.
#
# Environment, the run directory must be shared by the nodes:
#   UCX_PERFTEST     ucx_perftest command (ucx_perftest)
#   CRIU             CRIU command with root, e.g. "sudo -n criu" (criu)
#   CUDA_CHECKPOINT  cuda-checkpoint command (cuda-checkpoint)
#   RUN_DIR          logs and images, one directory per run (ucx-checkpoint in
#                    the UCX tree)
#   TIMEOUT          seconds to wait for a test to complete (600)
#   UCX_TLS          (^gdr_copy: GDRCopy cannot pin memory after cuda-checkpoint)
#   UCX_PROTO_INFO   (used)
#

set -u

usage()     { sed -n 's/^#   \(test_checkpoint.sh .*\)/\1/p' $0; exit 1; }
count()     { local n=$(grep -cs "$1" $RUN/app.log); echo ${n:-0}; }
exited()    { grep -qs '^EXIT ' $RUN/app.log; }
alive()     { kill -0 $(cat $RUN/pid) 2>/dev/null; }
paused()    { [ $(count 'CHECKPOINT READY') -ge $1 ] || exited || ! alive; }
listening() { [ $(count 'Waiting for connection') -gt $1 ]; }
test_line() { sed -n "$(($1 + 1))p" $RUN/tests.txt; }

# Messages go to stderr: the stdout of the client loop is its FIFO
wait_for() { # timeout_s description command...
	local n=$(($1 * 5)) what=$2

	shift 2
	until "$@"
	do
		((n--)) || { echo "timeout waiting for $what" >&2; return 1; }
		[ $((n % 50)) -ne 0 ] || echo "waiting for $what" >&2
		sleep 0.2
	done
}

server_node() { # k
	local nodes=($SERVER_NODES)

	echo ${nodes[$(($1 % ${#nodes[@]}))]}
}

# Suspends (running) or resumes (checkpointed) CUDA in ucx_perftest, only if
# it is in that state: without CUDA, it is in none
cuda_toggle() { # running|checkpointed
	local pid=$(sed -n 's/.*READY pid=\([0-9]*\).*/\1/p' $RUN/app.log | tail -1)

	[ "$($CUDA_CHECKPOINT --get-state --pid $pid 2>/dev/null)" != $1 ] ||
		$CUDA_CHECKPOINT --toggle --pid $pid
}

# Starts the ucx_perftest server, in a shell which reports its exit status
start() {
	setsid bash -c "$SERVER; echo EXIT \$?" </dev/null >>$RUN/app.log 2>&1 3>&- &
	echo $! > $RUN/pid
	disown
}

criu_run() { # dump|restore k criu-options...
	$CRIU $1 -D $RUN/img.$2 --libdir $RUN/no-plugins --manage-cgroups=ignore \
		-v4 -o $1.log "${@:3}"
}

# Saves the process to images k, which stops it
save() { # k
	cuda_toggle running && criu_run dump $1 -t $(cat $RUN/pid)
}

# Restores the process from images k, on the current node
restore() { # k
	criu_run restore $1 -d && cuda_toggle checkpointed
}

# On a node: the server, started or restored, given test k, and saved when it
# waits for the next one
server() { # k
	local k=$1

	# Short form, as UCX reports it
	hostname -s > $RUN/host.$k
	cat /proc/sys/kernel/random/boot_id > $RUN/boot_id.$k

	# With a writer, ucx_perftest waits for the next test instead of reading
	# the end of the file
	exec 3<>$RUN/server.fifo
	if [ $k -eq 0 ]
	then
		start
	else
		restore $((k - 1)) || return 1
	fi

	test_line $k >&3
	wait_for $TIMEOUT "test $k" paused $((k + 1)) || return 1
	if exited
	then
		echo "ucx_perftest $(grep '^EXIT' $RUN/app.log) in test $k"
		return 1
	elif ! alive
	then
		echo "ucx_perftest died in test $k"
		return 1
	elif [ $k -eq $((TESTS - 1)) ]
	then
		exec 3>&-
		wait_for 60 "ucx_perftest to exit" exited
	else
		save $k
	fi
}

# On the first node: the client, given test k once the server listens for it,
# with the node of the server
client() {
	local k

	for k in $(seq 0 $((TESTS - 1)))
	do
		wait_for $TIMEOUT "server to listen for test $k" listening $k ||
			return 1
		[ $k -eq 0 ] || echo "@$(server_node $k)"
		test_line $k
	done 3<>$RUN/client.fifo >&3 &

	# The loop is the only writer, the client reads the end of the file after
	# the last test
	wait_for 60 "server to listen" listening 0 && exec $CLIENT
}

TOPOLOGY=${1:-}
NODES=($([ -z "${SLURM_JOB_NODELIST:-}" ] ||
         scontrol show hostnames $SLURM_JOB_NODELIST))
# sbatch runs a copy of the script
script=$(realpath $0)
[ -z "${SLURM_JOB_ID:-}" ] || [[ $script != */slurm_script ]] ||
	script=$(scontrol show job $SLURM_JOB_ID | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')
RUN=${RUN_DIR:-${script%/contrib/*}/ucx-checkpoint}/$$
UCX_PERFTEST=$(command -v ${UCX_PERFTEST:-ucx_perftest})
BATCH=${2:-${UCX_PERFTEST%/bin/*}/share/ucx/perftest/test_types_ucp_checkpoint}
PERFTEST="stdbuf -oL $UCX_PERFTEST --checkpoint"
# Not a terminal, stdin makes an MPI build use MPI, which --checkpoint rejects
$UCX_PERFTEST -h </dev/null 2>&1 | grep -q 'MPI mode' && PERFTEST+=" -P 0"
PORT=$((13500 + RANDOM % 1000))
SRUN="srun -N1 -n1 --overlap"
CRIU=${CRIU:-criu}
CUDA_CHECKPOINT=${CUDA_CHECKPOINT:-cuda-checkpoint}
TIMEOUT=${TIMEOUT:-600}
CLIENT=""

export UCX_TLS=${UCX_TLS:-^gdr_copy} UCX_PROTO_INFO=${UCX_PROTO_INFO:-used}

# Steps get no GPU unless they ask for it
scontrol show job ${SLURM_JOB_ID:-0} 2>/dev/null | grep -q 'gres/gpu=' &&
	SRUN+=" --gres=gpu:1"

case $TOPOLOGY in
loopback)
	SERVER_NODES="${NODES[*]}"
	SERVER="$PERFTEST -l -b $RUN/server.fifo"
	;;
client_server)
	# The server also comes to the node of the client
	SERVER_NODES="${NODES[*]:1} ${NODES[0]:-}"
	SERVER="$PERFTEST -p $PORT -b $RUN/server.fifo"
	CLIENT="$PERFTEST ${NODES[1]:-} -p $PORT -b $RUN/client.fifo"
	;;
*)
	usage
	;;
esac

if [ $(echo $SERVER_NODES | wc -w) -lt 2 ]
then
	echo "$TOPOLOGY needs to restore on 2 nodes, e.g. salloc -N2"
	exit 1
fi

if [ ! -f "$BATCH" ]
then
	echo "no batch file $BATCH, set UCX_PERFTEST or give one"
	exit 1
fi

mkdir -p $RUN/no-plugins
grep -vE '^\s*(#|$)' $BATCH > $RUN/tests.txt

cd $RUN
TESTS=$(wc -l < tests.txt)
mkfifo server.fifo client.fifo
# Before the client looks for it, NFS caches that a file does not exist
touch app.log
# CRIU run as root may be squashed on NFS
for k in $(seq 0 $((TESTS - 1)))
do
	mkdir -m 777 img.$k
done

export RUN TESTS SERVER CLIENT SERVER_NODES CRIU CUDA_CHECKPOINT TIMEOUT
export -f count exited alive paused listening test_line wait_for server_node \
          cuda_toggle start criu_run save restore server client
echo "logs and images in $RUN"
echo "server: ${SERVER#stdbuf -oL }"
[ -z "$CLIENT" ] || echo "client on ${NODES[0]}: ${CLIENT#stdbuf -oL }"

if [ -n "$CLIENT" ]
then
	$SRUN -w ${NODES[0]} bash -c client </dev/null >client.log 2>&1 &
	client_pid=$!
fi

for k in $(seq 0 $((TESTS - 1)))
do
	echo "test $k on $(server_node $k):" $(test_line $k)
	if ! $SRUN -w $(server_node $k) bash -c "server $k"
	then
		echo "FAIL in test $k, see $RUN"
		[ -z "$CLIENT" ] || kill $client_pid
		exit 1
	fi
done

rc=0
grep -q '^EXIT 0$' app.log || rc=1

# Every test must see the node it runs on, not the identity cached before
for k in $(seq 0 $((TESTS - 1)))
do
	host=$(cat host.$k) boot_id=$(cat boot_id.$k)
	id=$(grep -m1 "^CHECKPOINT IDENTITY .* seq=$k " app.log)
	if [[ "$id " != *" host=$host "* ]] || [[ "$id " != *" boot_id=$boot_id "* ]]
	then
		echo "test $k on $host boot_id=$boot_id saw: ${id:-no identity}"
		rc=1
	fi
done

log=app.log
if [ -n "$CLIENT" ]
then
	wait $client_pid || rc=1
	log=client.log
fi

echo "tests with results: $(grep -c '^Final:' $log) of $TESTS," \
     "ucx_perftest $(grep '^EXIT' app.log)"
echo "RESULT: $([ $rc -eq 0 ] && echo PASS || echo FAIL)"
[ $rc -ne 0 ] || rm -rf img.*
exit $rc
