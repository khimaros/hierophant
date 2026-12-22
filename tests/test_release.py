"""static and hygiene checks on .github/workflows/release.yml, versioning, and build paths."""

import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import package_release

WORKFLOW = ROOT / ".github/workflows/release.yml"
RELEASE_NOTES = ROOT / ".github/release-notes.md"
VERSION_FILE = ROOT / "VERSION"
MAKEFILE = ROOT / "Makefile"
BUMP_SCRIPT = ROOT / "scripts" / "bump.py"
HERO_SVG = ROOT / "docs" / "media" / "hero.svg"
CLI = ROOT / "hierophant"
CORE = ROOT / "build/bin/hierophant-core"
SHA_USES = re.compile(r"^\s*-?\s*uses:\s*([^\s#]+)")
FULL_SHA = re.compile(r"^[^@]+@[0-9a-f]{40}$")
BAD_TAG_GLOB = re.compile(r"v\[0-9\]\+")
HOME_PATH = re.compile(rb"(?:/home/|/Users/)")


class ReleaseWorkflowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = WORKFLOW.read_text(encoding="utf-8") if WORKFLOW.is_file() else ""

    def test_exists_and_ascii(self):
        self.assertTrue(WORKFLOW.is_file(), f"missing {WORKFLOW}")
        self.assertTrue(self.text.isascii(), "workflow must be ASCII only")

    def test_tag_glob_has_no_regex_plus(self):
        self.assertTrue(self.text, f"missing {WORKFLOW}")
        top = self.text.split("\njobs:", 1)[0]
        self.assertIsNone(
            BAD_TAG_GLOB.search(top),
            "github actions tag filters use glob syntax, not regex '+'",
        )
        self.assertIn("v[0-9]*.[0-9]*.[0-9]*", top)
        self.assertIn(r"^v[0-9]+\.[0-9]+\.[0-9]+$", self.text)

    def test_actions_pinned_to_full_sha(self):
        uses = [
            m.group(1)
            for line in self.text.splitlines()
            if (m := SHA_USES.match(line))
        ]
        self.assertTrue(uses, "expected at least one uses: step")
        for ref in uses:
            self.assertRegex(ref, FULL_SHA, f"action not pinned to 40-char sha: {ref}")

    def test_concurrency_and_least_privilege(self):
        self.assertIn("cancel-in-progress: false", self.text)
        top = self.text.split("\njobs:", 1)[0]
        self.assertIn("contents: read", top)
        self.assertNotIn("contents: write", top)

    def test_no_workflow_level_secrets_or_local_paths(self):
        top = self.text.split("\njobs:", 1)[0]
        self.assertNotIn("secrets.", top, "scope secrets to individual steps, not workflow env")
        self.assertNotIn("/home/", self.text)
        self.assertNotIn("/Users/", self.text)

    def test_mise_deterministic_and_scoped(self):
        self.assertIn('MISE_AUTO_INSTALL: "0"', self.text)
        self.assertIn("install_args:", self.text)

    def test_uses_gh_release_and_checksums(self):
        self.assertNotIn("softprops/action-gh-release", self.text)
        self.assertIn("gh release create", self.text)
        self.assertIn("SHA256SUMS", self.text)

    def test_cli_reports_version(self):
        p = subprocess.run([sys.executable, "-I", str(CLI), "--version"], capture_output=True, text=True, check=False)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertRegex(p.stdout.strip(), r"^hierophant .+")
        env = {**os.environ, "HIEROPHANT_VERSION": "1.2.3"}
        p2 = subprocess.run([sys.executable, "-I", str(CLI), "-V"], env=env, capture_output=True, text=True, check=False)
        self.assertEqual(p2.returncode, 0, p2.stderr)
        self.assertEqual(p2.stdout.strip(), "hierophant 1.2.3")

    def test_binary_leaks_no_home_paths(self):
        self.assertTrue(CORE.is_file(), f"missing {CORE}; run make build")
        self.assertIsNone(HOME_PATH.search(CORE.read_bytes()), "compiled binary leaks local home path")

    def test_verify_stage_writes_no_pycache(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = pathlib.Path(tmp) / "stage"
            (stage / "scripts").mkdir(parents=True)
            (stage / "build").mkdir()
            shutil.copy2(CLI, stage / "hierophant")
            shutil.copy2(ROOT / "scripts" / "hierophant_config.py", stage / "scripts" / "hierophant_config.py")
            (stage / "VERSION").write_text("0.0.1\n", encoding="utf-8")
            os.symlink(ROOT / "build" / "bin", stage / "build" / "bin")
            package_release.verify_stage(stage, "v0.0.1")
            caches = list(stage.rglob("__pycache__")) + list(stage.rglob("*.pyc"))
            self.assertEqual(caches, [], f"staged tree polluted with bytecode: {caches}")

    def test_manifest_version_matches_tag_and_cli(self):
        self.assertTrue(VERSION_FILE.is_file(), f"missing canonical {VERSION_FILE}")
        manifest = VERSION_FILE.read_text(encoding="utf-8").strip()
        self.assertRegex(manifest, r"^[0-9]+\.[0-9]+\.[0-9]+$", f"invalid VERSION: {manifest!r}")
        self.assertIn("GITHUB_REF_NAME#v", self.text, "check job must verify VERSION == tag")
        self.assertIn("VERSION", self.text, "check job must read VERSION")
        env = {k: v for k, v in os.environ.items() if k != "HIEROPHANT_VERSION"}
        p = subprocess.run([sys.executable, "-IB", str(CLI), "--version"],
                           env=env, capture_output=True, text=True, check=False)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout.strip(), f"hierophant {manifest}")

    def test_make_bump_defaults_to_minor_and_is_file_only(self):
        self.assertTrue(BUMP_SCRIPT.is_file(), f"missing {BUMP_SCRIPT}")
        self.assertIn("bump:", MAKEFILE.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "VERSION").write_text("0.9.6\n", encoding="utf-8")
            p = subprocess.run([sys.executable, "-IB", str(BUMP_SCRIPT), "--root", str(root)],
                               capture_output=True, text=True, check=False)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual((root / "VERSION").read_text(encoding="utf-8"), "0.10.0\n")
            self.assertIn("git tag v0.10.0", p.stdout)
            p2 = subprocess.run([sys.executable, "-IB", str(BUMP_SCRIPT), "--root", str(root), "--level", "patch"],
                                capture_output=True, text=True, check=False)
            self.assertEqual(p2.returncode, 0, p2.stderr)
            self.assertEqual((root / "VERSION").read_text(encoding="utf-8"), "0.10.1\n")
            p3 = subprocess.run([sys.executable, "-IB", str(BUMP_SCRIPT), "--root", str(root), "--level", "major"],
                                capture_output=True, text=True, check=False)
            self.assertEqual(p3.returncode, 0, p3.stderr)
            self.assertEqual((root / "VERSION").read_text(encoding="utf-8"), "1.0.0\n")
            p4 = subprocess.run([sys.executable, "-IB", str(BUMP_SCRIPT), "--root", str(root), "--version", "v2.3.4"],
                                capture_output=True, text=True, check=False)
            self.assertEqual(p4.returncode, 0, p4.stderr)
            self.assertEqual((root / "VERSION").read_text(encoding="utf-8"), "2.3.4\n")

    def test_release_notes_and_publish_wiring(self):
        self.assertTrue(RELEASE_NOTES.is_file(), f"missing {RELEASE_NOTES}")
        notes = RELEASE_NOTES.read_text(encoding="utf-8")
        self.assertTrue(notes.isascii(), "release-notes.md must be ASCII only")
        self.assertIn("## install", notes)
        self.assertIn("reap install --bundle github.com/khimaros/hierophant", notes)
        self.assertIn("SHA256SUMS", notes)
        self.assertIn("## quick start", notes)
        publish_block = self.text.split("\n  publish:", 1)[1]
        self.assertIn("actions/checkout@", publish_block, "publish job must checkout .github/release-notes.md")
        self.assertIn('--notes "$(cat .github/release-notes.md)"', publish_block)
        self.assertIn("--generate-notes", publish_block)

    def test_makefile_canonical_targets_and_prerequisites(self):
        mk = MAKEFILE.read_text(encoding="utf-8")
        for target in ("build:", "lint:", "test:", "test-e2e:", "precommit:", "bump:", "release:", "clean:",
                       "clean-intermediates:"):
            self.assertIn(target, mk, f"Makefile missing canonical target {target}")
        self.assertRegex(mk, r"(?m)^release:.*build")
        self.assertRegex(mk, r"(?m)^precommit:.*build.*lint|^precommit:.*lint.*build")
        self.assertIn("SHA256SUMS", mk)
        self.assertIn("sysctl -n hw.ncpu", mk, "Makefile JOBS should fall back to sysctl on macOS")

    def test_macos_cmake_strips_build_rpath_and_debug_paths(self):
        cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("CMAKE_BUILD_WITH_INSTALL_RPATH ON", cmake)
        self.assertIn('CMAKE_INSTALL_RPATH "@loader_path"', cmake)
        self.assertIn("LINKER:-S", cmake)

    def test_staged_bundle_runs_via_reap_style_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = pathlib.Path(tmp) / "bundles" / "hierophant"
            ext_bin = pathlib.Path(tmp) / "bin"
            (bundle / "scripts").mkdir(parents=True)
            (bundle / "build").mkdir()
            ext_bin.mkdir()
            shutil.copy2(CLI, bundle / "hierophant")
            shutil.copy2(ROOT / "scripts" / "hierophant_config.py", bundle / "scripts" / "hierophant_config.py")
            (bundle / "VERSION").write_text("0.1.0\n", encoding="utf-8")
            os.symlink(ROOT / "build" / "bin", bundle / "build" / "bin")
            link = ext_bin / "hierophant"
            os.symlink(bundle / "hierophant", link)
            env = {k: v for k, v in os.environ.items() if k != "HIEROPHANT_VERSION"}
            p1 = subprocess.run([sys.executable, "-IB", str(link), "--version"],
                                env=env, capture_output=True, text=True, check=False)
            self.assertEqual(p1.returncode, 0, p1.stderr)
            self.assertEqual(p1.stdout.strip(), "hierophant 0.1.0")
            p2 = subprocess.run([sys.executable, "-IB", str(link), "core", "version"],
                                env=env, capture_output=True, text=True, check=False)
            self.assertEqual(p2.returncode, 0, p2.stderr)
            self.assertTrue(p2.stdout.startswith("llama.cpp "), p2.stdout)

    def test_media_hero_exists_and_meets_hygiene(self):
        self.assertIn("media:", MAKEFILE.read_text(encoding="utf-8"))
        self.assertTrue(HERO_SVG.is_file(), f"missing {HERO_SVG}; run make media")
        raw = HERO_SVG.read_bytes()
        self.assertLessEqual(len(raw), 500 * 1024, f"{HERO_SVG} exceeds 500 KB")
        self.assertIsNone(HOME_PATH.search(raw), f"{HERO_SVG} leaks local home path")
        text = raw.decode("utf-8")
        self.assertTrue(text.isascii(), f"{HERO_SVG} must be ASCII only")
        self.assertIn("#09090b", text)
        self.assertIn('viewBox="0 0 1280 800"', text)


if __name__ == "__main__":
    unittest.main()
