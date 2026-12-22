# Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
# See file LICENSE for terms.

from contextlib import ExitStack
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

from benchmark_runner import BenchmarkRunner


class UcxPerfRunner(BenchmarkRunner):
    def __init__(self, *, executable, devices, cpu, sl, traffic_class, log,
                 mode="auto", message_size=1048576, iterations=10**15):
        devices = tuple(devices)
        if not devices:
            raise ValueError("Specify at least one UCX device")
        if message_size <= 0 or iterations <= 0:
            raise ValueError("Message size and iteration count must be positive")
        if mode not in ("auto", "token"):
            raise ValueError("Failover mode must be auto or token")
        self._command = [executable, "-t", "ucp_put_lat", "-l", "-efailover",
                         "-v", "-s", str(message_size), "-n", str(iterations),
                         "-c", str(cpu)]
        self._env = dict(os.environ, LC_ALL="C", UCX_TLS="rc_x",
                         UCX_NET_DEVICES=",".join(devices),
                         UCX_MAX_RMA_RAILS=str(len(devices)), UCX_IB_NUM_PATHS="1",
                         UCX_IB_SL=str(sl), UCX_IB_TRAFFIC_CLASS=str(traffic_class),
                         UCX_PROTO_INFO="y", UCX_ZCOPY_THRESH="0",
                         UCX_MIN_RMA_CHUNK_SIZE="64", UCX_RC_MLX5_RETRY_COUNT="2",
                         UCX_FAILOVER_MODE=mode, UCX_LOG_FILE="stderr")
        if mode == "token":
            self._env["UCX_IB_INDIRECT_ATOMIC"] = "n"
        self._iterations = iterations
        self._log = Path(log)
        self._process = None
        self._ucx_log = None

    @property
    def ucx_log_path(self):
        return Path(self._ucx_log.name) if self._ucx_log is not None else None

    def start(self):
        if self._process is not None:
            raise RuntimeError("Stop ucx_perftest before starting it again")

        job_id = self._env.get("SLURM_JOB_ID") or self._env.get("BUILD_ID") or str(os.getpid())
        job_id = re.sub(r"[^a-zA-Z0-9_-]", "_", job_id)
        with self._log.open("wb") as output, ExitStack() as files:
            reader = files.enter_context(self._log.open("rb"))
            ucx_log = files.enter_context(tempfile.NamedTemporaryFile(
                prefix=f"ucx-{job_id}-", suffix=".log", dir="/tmp"
            ))
            self._process = subprocess.Popen(
                self._command, env=self._env, stdout=output, stderr=ucx_log,
                start_new_session=True
            )
            self._files = files.pop_all()
        self._reader = reader
        self._ucx_log = ucx_log
        self._skip_partial_report = False

    def discard_pending_samples(self):
        end = self._reader.seek(0, os.SEEK_END)
        self._skip_partial_report = False
        if end:
            self._reader.seek(end - 1)
            self._skip_partial_report = self._reader.read(1) != b"\n"

    def check_running(self):
        if self._process is None:
            raise RuntimeError("ucx_perftest has not been started")
        status = self._process.poll()
        if status is None:
            return

        end = self._ucx_log.seek(0, os.SEEK_END)
        self._ucx_log.seek(max(0, end - 4096))
        diagnostics = self._ucx_log.read().decode(errors="replace").strip()
        message = f"ucx_perftest exited ({status}). See {self._log}"
        if diagnostics:
            message += f"\n{diagnostics}"
        raise RuntimeError(message)

    def sample(self):
        self.check_running()

        position = self._reader.tell()
        line = self._reader.readline()
        if line.startswith(b"iterations,") and line.endswith(b"\n"):
            position = self._reader.tell()
            line = self._reader.readline()

        if not line.endswith(b"\n"):
            self._reader.seek(position)  # Retry an incomplete report on the next call.
            return None

        if self._skip_partial_report:
            self._skip_partial_report = False
            return None

        fields = line.split(b",")
        if len(fields) != 8:
            return None
        try:
            # OpenMP builds can prefix the iteration count with "[thread N]".
            iterations = int(fields[0].rsplit(b"]", 1)[-1])
            bandwidth = float(fields[4])
        except ValueError:
            return None
        if iterations >= self._iterations or not math.isfinite(bandwidth) or bandwidth < 0:
            return None
        return bandwidth

    def stop(self):
        if self._process is None:
            return
        self._process.terminate()
        try:
            self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait(timeout=5)
        self._files.close()
        self._ucx_log = None
        self._process = None
