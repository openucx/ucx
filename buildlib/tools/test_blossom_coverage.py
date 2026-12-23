#!/usr/bin/env python3
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See file LICENSE for terms.

"""Check MAD transport selection and fault-injection prerequisites."""

from pathlib import Path
import re
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]


def function(path, name):
    source = (ROOT / path).read_text()
    return re.search(r"^" + name + r"\(\) \{\n.*?^\}$",
                     source, re.M | re.S).group()


class BlossomCoverageTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.cwd = Path(self.directory.name)

    def run_shell(self, source):
        return subprocess.run(["bash", "-eE", "-c", source], cwd=self.cwd,
                              text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT)

    def test_mad_peers_use_ib_on_the_selected_hca(self):
        executable = self.cwd / "install/bin/ucx_perftest"
        executable.parent.mkdir(parents=True)
        executable.write_text('#!/bin/bash\nprintf "%s %s\\n" '
                              '"$UCX_TLS" "$UCX_NET_DEVICES"\n')
        executable.chmod(0o755)
        setup = ('sudo() { :; }; BUILD_BUILDID=1; '
                 'detect_active_ib_hca() { echo mlx5_7:1; }; '
                 'docker() { if [ "$1" = run ]; then '
                 'while [ "$1" != bash ]; do shift; done; "$@"; fi; };\n')
        server = function("buildlib/tools/test_mad.sh", "docker_run_srv")
        client = function("buildlib/tools/test_mad.sh", "run_mad_test")
        result = self.run_shell(setup + server + "\n" + client +
                                '\ndocker_run_srv test\nrun_mad_test 123\n')
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(result.stdout.strip(), "ib mlx5_7:1")
        self.assertEqual((self.cwd / "ucx_perf_srv_test_1.log").read_text(),
                         "ib mlx5_7:1\n")

    def test_fault_injection_requires_its_tool_when_ib_is_present(self):
        source = function("contrib/test_jenkins.sh",
                          "run_ucx_perftest_fault_tolerance")
        source = source.split("\n\texport UCX_IB_SL", 1)[0] + "\n}"
        tool = self.cwd / "drop_tool"
        source = source.replace("/hpc/local/oss/ucx/fault_tolerance/ucx_drop_tool",
                                str(tool))
        for arch, devices, present, expected in [
                ("x86_64", "mlx5_7", False, 1),
                ("x86_64", "mlx5_7", True, 0),
                ("x86_64", "", False, 0),
                ("aarch64", "mlx5_7", False, 0)]:
            with self.subTest(arch=arch, devices=devices, present=present):
                if tool.exists():
                    tool.unlink()
                if present:
                    tool.write_text("#!/bin/bash\nexit 0\n")
                    tool.chmod(0o755)
                setup = (f'uname() {{ echo {arch}; }}; '
                         f'get_active_ib_devnames() {{ echo "{devices}"; }}; '
                         'slice_affinity() { echo 0; };\n')
                result = self.run_shell(setup + source +
                                        "\nrun_ucx_perftest_fault_tolerance")
                self.assertEqual(result.returncode, expected, result.stdout)


if __name__ == "__main__":
    unittest.main()
