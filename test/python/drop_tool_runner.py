# Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
# See file LICENSE for terms.

import os
import signal
import subprocess

from benchmark_runner import BenchmarkRunner


class DropToolRunner(BenchmarkRunner):
    def __init__(self, *, executable, device, sl, traffic_class):
        self._command = [executable, "-d", device, "-s", str(sl),
                         "-t", str(traffic_class), "-b", "-1"]
        self._process = None

    def start(self):
        if self._process is not None:
            raise RuntimeError("Stop the drop tool before starting it again")
        self._process = subprocess.Popen(self._command, start_new_session=True)

    def check_running(self):
        if self._process is None:
            raise RuntimeError("Drop tool has not been started")
        status = self._process.poll()
        if status is not None:
            raise RuntimeError(f"Drop tool exited ({status})")

    def stop(self):
        if self._process is None:
            return

        # The fault-tolerance test removes an indefinite drop with SIGKILL.
        try:
            os.killpg(self._process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self._process.wait(timeout=5)
        self._process = None
