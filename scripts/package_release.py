#!/usr/bin/env python3
"""stage and pack a relocatable, whitelisted release tarball for hierophant."""

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINARIES = ("hierophant-core", "llama-server", "llama-cli", "llama-perplexity")
DOCS = ("LICENSE", "README.md")
HOME_PATH = re.compile(rb"(?:/home/|/Users/)")
LLAMA_TEMPLATES = Path("build/_deps/llama_cpp-src/models/templates")


def default_target():
    arch = platform.machine().lower()
    arch = {"amd64": "x86_64", "arm64": "aarch64"}.get(arch, arch)
    sysname = platform.system().lower()
    if sysname == "darwin":
        return f"{arch}-apple-darwin"
    return f"{arch}-unknown-{sysname}-gnu"


def active_libs(bin_dir):
    """current shared libraries and their symlink chains in bin_dir, skipping stale versions."""
    out = set()
    for p in sorted(bin_dir.iterdir()):
        name = p.name
        if not (name.endswith((".so", ".dylib")) and name.startswith("lib")):
            continue
        cur = p
        while True:
            out.add(cur)
            if not cur.is_symlink():
                break
            nxt = cur.parent / os.readlink(cur)
            if not nxt.exists() or nxt in out:
                break
            cur = nxt
    return sorted(out)


def copy_entry(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_symlink():
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(os.readlink(src), dst)
    else:
        shutil.copy2(src, dst)


def stage_tree(stage, build_dir, version):
    """copy only whitelisted release files into stage."""
    copy_entry(ROOT / "hierophant", stage / "hierophant")
    (stage / "VERSION").write_text(f"{version.lstrip('v')}\n", encoding="utf-8")
    for doc in DOCS:
        if (ROOT / doc).is_file():
            copy_entry(ROOT / doc, stage / doc)
    for rel, glob in (("scripts", "*.py"), ("configs", "*.toml"), ("templates", "*")):
        for p in sorted((ROOT / rel).glob(glob)):
            if p.is_file():
                copy_entry(p, stage / rel / p.name)
    bin_dir = build_dir / "bin"
    for name in BINARIES:
        src = bin_dir / name
        if not src.is_file():
            sys.exit(f"error: missing binary {src}; run make build first")
        copy_entry(src, stage / "build" / "bin" / name)
    for lib in active_libs(bin_dir):
        copy_entry(lib, stage / "build" / "bin" / lib.name)
    tpl_dir = ROOT / LLAMA_TEMPLATES
    if tpl_dir.is_dir():
        for p in sorted(tpl_dir.glob("*.jinja")):
            copy_entry(p, stage / LLAMA_TEMPLATES / p.name)


def verify_stage(stage, version):
    """confirm the staged bundle runs standalone and leaks no local home paths."""
    core = stage / "build" / "bin" / "hierophant-core"
    if HOME_PATH.search(core.read_bytes()):
        sys.exit(f"error: {core} contains a local home path")
    env = {k: v for k, v in os.environ.items() if k != "HIEROPHANT_VERSION"}
    p = subprocess.run([sys.executable, "-IB", str(stage / "hierophant"), "--version"],
                       env=env, capture_output=True, text=True, check=False)
    want = f"hierophant {version.lstrip('v')}"
    if p.returncode != 0 or p.stdout.strip() != want:
        sys.exit(f"error: staged --version got {p.stdout!r} (rc={p.returncode}), expected {want!r}")
    p2 = subprocess.run([sys.executable, "-IB", str(stage / "hierophant"), "core", "version"],
                        env=env, capture_output=True, text=True, check=False)
    if p2.returncode != 0 or not p2.stdout.startswith("llama.cpp "):
        sys.exit(f"error: staged core version failed (rc={p2.returncode}): {p2.stderr}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", required=True, help="release tag or version (e.g. v0.1.0)")
    ap.add_argument("--target", default=default_target(), help="target triple for archive name")
    ap.add_argument("--build-dir", default="build", help="cmake build directory")
    ap.add_argument("--out-dir", default="dist", help="output directory for the archive")
    args = ap.parse_args(argv)
    name = f"hierophant-{args.version}-{args.target}"
    out_dir = ROOT / args.out_dir
    stage = out_dir / name
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)
    try:
        stage_tree(stage, ROOT / args.build_dir, args.version)
        verify_stage(stage, args.version)
        archive = out_dir / f"{name}.tar.gz"
        with tarfile.open(archive, "w:gz") as tf:
            tf.add(stage, arcname=name)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    print(f"wrote {archive}")


if __name__ == "__main__":
    main()
