#!/usr/bin/env python3
#
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See file LICENSE for terms.
#
"""Exercise CI control flow without building UCX or requiring RDMA hardware."""

from pathlib import Path
import re
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]


def function(path, name):
    source = (ROOT / path).read_text()
    return re.search(r"^" + name + r"\(\) [({]\n.*?^[})]$",
                     source, re.M | re.S).group()


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.cwd = Path(self.directory.name)

    def executable(self, name, content="exit 0"):
        path = self.cwd / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/bash\n" + content + "\n")
        path.chmod(0o755)
        return path

    def run_shell(self, source):
        return subprocess.run(["bash", "-eE", "-c", source], cwd=self.cwd,
                              text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT)

    def test_module_check_requires_both_executables(self):
        source = function("contrib/test_jenkins.sh", "test_ucp_dlopen")
        for info_rc, config_rc in [(0, 0), (37, 0), (0, 23), (0, None)]:
            with self.subTest(info=info_rc, config=config_rc):
                self.executable("src/tools/info/ucx_info", f"exit {info_rc}")
                config = self.cwd / "test/apps/test_ucp_config"
                if config.exists():
                    config.unlink()
                if config_rc is not None:
                    self.executable("test/apps/test_ucp_config",
                                    f"echo diagnostic >&2; exit {config_rc}")
                result = self.run_shell("find() { :; }; APP_TIMEOUT=; " +
                                        source + "\ntest_ucp_dlopen")
                self.assertEqual(result.returncode == 0,
                                 info_rc == 0 and config_rc == 0, result.stdout)

    def test_release_build_enables_test_applications(self):
        source = function("contrib/test_jenkins.sh", "run_release_mode_tests")
        stubs = "build() { printf '%s ' \"$@\"; };\n"
        for name in ["test_profiling", "test_ucs_load", "test_ucp_dlopen",
                     "run_gtest_release", "test_ucm_hooks"]:
            stubs += name + "() { :; };\n"
        result = self.run_shell(stubs + source + "\nrun_release_mode_tests")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("--enable-test-apps", result.stdout)

    def test_static_server_exit_status(self):
        source = function("buildlib/tools/build_static.sh", "build_static")
        for name in ["contrib/configure-devel", "buildlib/tools/check_tls.sh",
                     "test/apps/uct_info/uct_info",
                     "test/apps/uct_info/uct_info_static"]:
            self.executable(name)
        for server_rc in [0, 23]:
            with self.subTest(server_rc=server_rc):
                self.executable("test/apps/uct_info/ucp_hello_world_static",
                                '[[ " $* " == *" -n "* ]] && exit 0\n'
                                f"exit {server_rc}")
                setup = (f'WORKSPACE="{self.cwd}"; MAKE=true; MAKEP=true; '
                         'RUN_TLS=; EXECUTOR_NUMBER=0; '
                         'sleep() { :; }; az_module_load() { :; }; '
                         'az_module_unload() { :; };\n')
                result = self.run_shell(setup + source + "\nbuild_static")
                self.assertEqual(result.returncode, server_rc, result.stdout)

    def test_loopback_propagates_failure(self):
        source = function("contrib/test_jenkins.sh", "run_loopback_app")
        for rc in [0, 23]:
            with self.subTest(rc=rc):
                exe = self.executable("app", f"exit {rc}")
                setup = ('slice_affinity() { echo 0; }; '
                         'taskset() { shift 2; "$@"; }; '
                         'wait_app() { wait "$1"; };\n')
                result = self.run_shell(setup + source +
                                        f'\nrun_loopback_app "{exe}" ""')
                self.assertEqual(result.returncode, rc, result.stdout)

    def test_server_failure_is_ignored_only_when_expected(self):
        source = function("contrib/test_jenkins.sh", "run_client_server_app")
        exe = self.executable("app", '[[ " $* " == *" -n "* ]] && exit 0\n'
                                     'exit 23')
        setup = ('slice_affinity() { echo 0; }; '
                 'taskset() { shift 2; "$@"; }; sleep() { :; }; '
                 'step_server_port() { :; }; wait_app() { wait "$1"; };\n')
        for kill_server, emulation, expected in [(0, 0, 23), (1, 0, 0),
                                                  (0, 1, 0)]:
            with self.subTest(kill=kill_server, emulation=emulation):
                result = self.run_shell(setup + source +
                                        f'\nrun_client_server_app "{exe}" '
                                        f'"" "-n localhost" {kill_server} '
                                        f'{emulation}')
                self.assertEqual(result.returncode, expected, result.stdout)

    def test_clang_uses_the_module_when_native_compiler_is_absent(self):
        source = function("buildlib/tools/builds.sh", "build_clang")
        self.executable("contrib/configure-devel", 'echo CONFIGURED')
        for native, module_rc, expected in [(0, 0, 0), (1, 0, 0), (1, 23, 23)]:
            with self.subTest(native=native, module_rc=module_rc):
                setup = (f'WORKSPACE="{self.cwd}"; MAKEP=true; '
                         f'command() {{ return {native}; }}; '
                         'clang() { :; }; '
                         f'az_module_load() {{ echo MODULE; return {module_rc}; }};\n')
                result = self.run_shell(setup + source + "\nbuild_clang")
                self.assertEqual(result.returncode, expected, result.stdout)
                self.assertEqual("MODULE" in result.stdout, native == 1)
                self.assertEqual("CONFIGURED" in result.stdout, expected == 0)

    def test_malloc_hook_cannot_silently_skip_a_missing_test(self):
        source = function("contrib/test_jenkins.sh", "test_malloc_hook")
        for rc in [None, 0, 23]:
            with self.subTest(rc=rc):
                path = self.cwd / "test/apps/test_tcmalloc"
                if path.exists():
                    path.unlink()
                if rc is not None:
                    self.executable("test/apps/test_tcmalloc", f"exit {rc}")
                result = self.run_shell("APP_TIMEOUT=; " + source +
                                        "\ntest_malloc_hook")
                self.assertEqual(result.returncode, 127 if rc is None else rc,
                                 result.stdout)

    def test_armclang_cannot_silently_skip_an_unusable_compiler(self):
        source = function("buildlib/tools/builds.sh", "build_armclang")
        self.executable("contrib/configure-devel")
        for rc in [0, 42]:
            with self.subTest(rc=rc):
                setup = (f'WORKSPACE="{self.cwd}"; MAKEP=true; '
                         'uname() { echo aarch64; }; '
                         'az_module_load() { return 0; }; '
                         'az_module_unload() { :; }; azure_log_error() { :; }; '
                         f'armclang() {{ return {rc}; }};\n')
                result = self.run_shell(setup + source + "\nbuild_armclang")
                self.assertEqual(result.returncode == 0, rc == 0, result.stdout)

    def test_variants_do_not_use_the_optional_gcc_module_gate(self):
        source = "\n".join(function("buildlib/tools/builds.sh", name)
                           for name in ["build_no_devx",
                                        "build_no_openmp",
                                        "build_gcc_debug_opt_with_dndebug"])
        if "build_gcc_config() {" in (ROOT / "buildlib/tools/builds.sh").read_text():
            source = function("buildlib/tools/builds.sh", "build_gcc_config") + "\n" + source
        self.executable("contrib/configure-devel", 'printf "%s\\n" "$@"')
        for name, flag in [("build_no_devx", "--with-devx=no"),
                           ("build_no_openmp", "--disable-openmp"),
                           ("build_gcc_debug_opt_with_dndebug", "-DNDEBUG")]:
            with self.subTest(variant=name):
                result = self.run_shell(f'WORKSPACE="{self.cwd}"; MAKEP=true; '
                                        'build_gcc() { exit 79; };\n' +
                                        source + "\n" + name)
                self.assertEqual(result.returncode, 0, result.stdout)
                self.assertIn(flag, result.stdout)

    def test_rpm_database_probe_does_not_require_an_rpm_package(self):
        source = (ROOT / "buildlib/tools/builds.sh").read_text()
        block = source.split('echo "==== Test install RPM (dry-run) ===="')[1]
        block = block.split('echo "==== Build debug RPM ===="')[0]
        setup = ('rpm() { case "$1" in -qa) return 0;; '
                 '-q) return 1;; -Uvh) echo INSTALL_CHECK_RAN;; esac; }; '
                 'azure_log_warning() { :; }; '
                 'azure_complete_with_issues() { :; };\n')
        result = self.run_shell(setup + block)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("INSTALL_CHECK_RAN", result.stdout)

    def test_format_check_fails_on_a_patch_or_tool_error(self):
        source = (ROOT / "buildlib/pr/codestyle.yml").read_text()
        block = source.split("  - job: format\n", 1)[1]
        block = block.split("      - bash: |\n", 1)[1]
        block = block.split("        condition:", 1)[0]
        block = "\n".join(line[10:] for line in block.splitlines())
        self.executable("buildlib/az-helpers.sh",
                        'azure_log_issue() { echo ERROR; }; '
                        'azure_complete_with_issues() { echo WARNING; }')
        for message, tool_rc, dirty, expected in [
                ("no modified files to format", 0, 0, 0),
                ("clang-format did not modify any files", 0, 0, 0),
                ("diff --git", 0, 1, 1), ("", 42, 0, 42)]:
            with self.subTest(message=message, tool_rc=tool_rc):
                setup = ('git() { if [ "$1" = diff ]; then '
                         f'return {dirty}; fi; }}; '
                         f'git-clang-format() {{ echo "{message}"; '
                         f'return {tool_rc}; }};\n')
                result = self.run_shell(setup + block)
                self.assertEqual(result.returncode, expected, result.stdout)

    def test_rdma_guard_requires_the_port_query_tool(self):
        source = function("buildlib/tools/common.sh", "check_machine")
        setup = ('get_ib_devices() { :; }; lscpu() { :; }; uname() { :; }; '
                 'free() { :; }; apt() { :; }; ibv_devinfo() { :; }; '
                 'show_gids() { :; };\n')
        for devices, tool, expected in [(0, 1, 1), (0, 0, 0), (1, 1, 0)]:
            with self.subTest(devices=devices, tool=tool):
                result = self.run_shell(setup +
                                        f'compgen() {{ return {devices}; }}; '
                                        f'command() {{ return {tool}; }};\n' +
                                        source + "\ncheck_machine")
                self.assertEqual(result.returncode, expected, result.stdout)


if __name__ == "__main__":
    unittest.main()
