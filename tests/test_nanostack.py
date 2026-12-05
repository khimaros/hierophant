"""end-to-end tests for the nanostack.toml job commands."""

import os
import re
import shutil
import stat
import subprocess
import tomllib
import unittest
from pathlib import Path

from common import ROOT, tmpdir

NANOSTACK_TOML = ROOT / "nanostack.toml"
PLACEHOLDER = re.compile(r"(?<!\$)\{([A-Za-z_][A-Za-z0-9_]*)(:name)?\}")
ALLOWED_PARAMS = {"host", "model"}
BASE_CMDS = ("git", "rsync", "cmake", "ninja", "g++", "make", "python3", "tmux")
SH_UTILS = ("mkdir", "env", "ls")


def load_search_job():
    return tomllib.loads(NANOSTACK_TOML.read_text())["jobs"]["search"]


def write_exec(path: Path, body: str) -> None:
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def make_host_env(add_cleanup, *, uid=1000, passwordless_sudo=False, cmds=BASE_CMDS,
                  vulkan_header=False, spirv_cmake=False, vulkan_icd=False):
    """isolated PATH, HOME and SYSROOT simulating a remote host for setup."""
    root = tmpdir(add_cleanup)
    bindir, home, sysroot, log = root / "bin", root / "home", root / "sysroot", root / "calls.log"
    bindir.mkdir()
    home.mkdir()
    sysroot.mkdir()
    for util in SH_UTILS:
        target = shutil.which(util)
        if target:
            (bindir / util).symlink_to(target)
    for cmd in cmds:
        write_exec(bindir / cmd, "exit 0")
    write_exec(bindir / "id", f"echo {uid}")
    write_exec(bindir / "apt-get", f'echo "apt-get $*" >> "{log}"')
    if passwordless_sudo:
        write_exec(bindir / "sudo", f'if [ "$1" = "-n" ] && [ "$2" = "true" ]; then exit 0; fi\n'
                                    f'echo "sudo $*" >> "{log}"')
    else:
        write_exec(bindir / "sudo", 'echo "sudo: a terminal is required" >&2; exit 1')
    if vulkan_header:
        p = sysroot / "usr" / "include" / "vulkan" / "vulkan.h"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("")
    if spirv_cmake:
        p = sysroot / "usr" / "share" / "cmake" / "SPIRV-Headers" / "SPIRV-HeadersConfig.cmake"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("")
    if vulkan_icd:
        p = sysroot / "usr" / "share" / "vulkan" / "icd.d" / "radeon_icd.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}")
    env = {"PATH": str(bindir), "HOME": str(home), "SYSROOT": str(sysroot)}
    return home, env, log


def run_setup(home: Path, env: dict, host="worker"):
    setup = load_search_job()["setup"].replace("{host}", host)
    return subprocess.run(["/bin/sh", "-c", setup], cwd=home, env=env, capture_output=True, text=True, check=False)


class NanostackJob(unittest.TestCase):
    def test_placeholders_are_known_job_params(self):
        job = load_search_job()
        for key in ("setup", "push", "run", "pull", "logs"):
            val = job.get(key, "")
            texts = val if isinstance(val, list) else [val]
            for text in texts:
                found = {m.group(1) for m in PLACEHOLDER.finditer(text)}
                self.assertLessEqual(found, ALLOWED_PARAMS, f"{key} has unknown placeholders: {found - ALLOWED_PARAMS}")

    def test_non_root_without_sudo_prints_exact_install_command(self):
        present = ("git", "rsync", "cmake", "ninja", "g++", "python3")
        home, env, log = make_host_env(self.addCleanup, uid=1000, passwordless_sudo=False, cmds=present)
        p = run_setup(home, env, host="worker")
        self.assertNotEqual(p.returncode, 0)
        self.assertFalse(log.exists(), "should not invoke apt-get without privileges")
        self.assertIn("worker", p.stderr)
        self.assertIn("sudo apt-get update && sudo apt-get install -y", p.stderr)
        for pkg in ("make", "tmux", "glslc", "libvulkan-dev", "spirv-headers", "mesa-vulkan-drivers"):
            self.assertIn(pkg, p.stderr)
        for pkg in ("git", "rsync", "cmake", "ninja-build", "build-essential", "python3"):
            self.assertNotIn(f" {pkg}", p.stderr)

    def test_cuda_host_does_not_require_vulkan_deps(self):
        home, env, log = make_host_env(self.addCleanup, uid=1000, passwordless_sudo=False,
                                       cmds=(*BASE_CMDS, "nvcc"))
        p = run_setup(home, env)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertFalse(log.exists())
        self.assertTrue((home / "src" / "hierophant").is_dir())

    def test_vulkan_host_with_all_deps_succeeds_without_apt(self):
        home, env, log = make_host_env(self.addCleanup, uid=1000, passwordless_sudo=False,
                                       cmds=(*BASE_CMDS, "glslc"),
                                       vulkan_header=True, spirv_cmake=True, vulkan_icd=True)
        p = run_setup(home, env)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertFalse(log.exists())

    def test_screen_satisfies_session_multiplexer_requirement(self):
        cmds = tuple(c for c in BASE_CMDS if c != "tmux") + ("screen", "glslc")
        home, env, log = make_host_env(self.addCleanup, uid=1000, passwordless_sudo=False,
                                       cmds=cmds,
                                       vulkan_header=True, spirv_cmake=True, vulkan_icd=True)
        p = run_setup(home, env)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertFalse(log.exists())

    def test_root_auto_installs_only_missing_packages(self):
        cmds = tuple(c for c in BASE_CMDS if c != "tmux") + ("glslc",)
        home, env, log = make_host_env(self.addCleanup, uid=0, cmds=cmds,
                                       vulkan_header=True, spirv_cmake=False, vulkan_icd=True)
        p = run_setup(home, env)
        self.assertEqual(p.returncode, 0, p.stderr)
        calls = log.read_text().splitlines()
        self.assertEqual(calls, ["apt-get update", "apt-get install -y tmux spirv-headers"])

    def test_passwordless_sudo_auto_installs_missing_packages(self):
        cmds = tuple(c for c in BASE_CMDS if c != "tmux") + ("glslc",)
        home, env, log = make_host_env(self.addCleanup, uid=1000, passwordless_sudo=True, cmds=cmds,
                                       vulkan_header=True, spirv_cmake=True, vulkan_icd=True)
        p = run_setup(home, env)
        self.assertEqual(p.returncode, 0, p.stderr)
        calls = log.read_text().splitlines()
        self.assertEqual(calls, ["sudo -n apt-get update",
                                 "sudo -n env DEBIAN_FRONTEND=noninteractive apt-get install -y tmux"])

    def test_pull_ignores_missing_remote_out_dir(self):
        pull = load_search_job()["pull"]
        self.assertIn("--ignore-missing-args", pull)
        self.assertIn(os.sep + "." + os.sep + "$d", pull)
