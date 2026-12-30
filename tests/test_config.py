"""configs/<org>--<repo>.toml and the machine's config.toml, through the hierophant command."""

import json
import os
import subprocess
import sys
import tomllib
import unittest

from common import CLI, MOE, ROOT, tmpdir

sys.path.insert(0, str(ROOT / "scripts"))
import hierophant_config as config

QWEN = {"model": {"repo": "org/Qwen-GGUF"}, "quant": {"Q8_0": {}, "Q4_K_M": {}}}
LFM = {"model": {"repo": "org/LFM-GGUF"}, "quant": {"Q8_0": {}}}
CONFIGS = {"qwen-a": QWEN, "lfm": LFM}


def cli(*args, home=None):
    env = {**os.environ, **({"XDG_CONFIG_HOME": str(home)} if home else {})}
    return subprocess.run([str(CLI), *map(str, args)], capture_output=True, text=True, check=False, env=env)


class Resolve(unittest.TestCase):
    def test_a_repo_finds_its_config_and_only_quant(self):
        self.assertEqual(config.resolve("org/LFM-GGUF", "", CONFIGS), (["--hf-repo", "org/LFM-GGUF:Q8_0"], LFM))

    def test_a_repo_with_quant_finds_its_config(self):
        self.assertEqual(config.resolve("org/LFM-GGUF:Q8_0", "", CONFIGS), (["--hf-repo", "org/LFM-GGUF:Q8_0"], LFM))

    def test_quant_chooses_among_several(self):
        self.assertEqual(config.resolve("org/Qwen-GGUF", "Q4_K_M", CONFIGS)[0], ["--hf-repo", "org/Qwen-GGUF:Q4_K_M"])

    def test_a_repo_with_several_quants_needs_one_named(self):
        with self.assertRaisesRegex(config.ConfigError, "--quant: it knows Q8_0, Q4_K_M"):
            config.resolve("org/Qwen-GGUF", "", CONFIGS)

    def test_a_quant_not_in_the_config_is_allowed(self):
        # how a recipe gets built for another quant
        self.assertEqual(config.resolve("org/LFM-GGUF", "Q4_0", CONFIGS)[0], ["--hf-repo", "org/LFM-GGUF:Q4_0"])

    def test_bare_short_name_is_rejected(self):
        with self.assertRaisesRegex(config.ConfigError, r"REPO\[:QUANT\]"):
            config.resolve("qwen", "", CONFIGS)

    def test_a_repo_without_a_config(self):
        self.assertEqual(config.resolve("org/other-GGUF", "Q8_0", CONFIGS), (["--hf-repo", "org/other-GGUF:Q8_0"], None))

    def test_a_gguf_is_a_file(self):
        self.assertEqual(config.resolve("x.gguf", "", CONFIGS), (["-m", "x.gguf"], None))


class Flags(unittest.TestCase):
    def test_search_keys_become_build_flags(self):
        got = config.search_flags({"search": {"think_effort": "low", "beam": 2}})
        self.assertEqual(got, ["--think-effort", "low", "--beam", "2"])

    def test_a_shared_config_cannot_set_a_path_or_url(self):
        for key in ("server", "hierophant", "judge", "out", "kld_text", "train_data"):
            with self.assertRaisesRegex(config.ConfigError, key):
                config.search_flags({"search": {key: "x"}})
        self.assertEqual(config.search_flags({"search": {"chat_template": "mistralai-NemoChonk"}}),
                         ["--chat-template", "mistralai-NemoChonk"])
        for bad in ("/etc/passwd", "../x.jinja", "a/b.jinja"):
            with self.assertRaisesRegex(config.ConfigError, "chat_template"):
                config.search_flags({"search": {"chat_template": bad}})

    def test_the_machine_sets_its_own_defaults(self):
        got = config.machine_flags({"defaults": {"ngl": 99, "parallel": 32, "lazy_mode": "on"}})
        self.assertEqual(got, ["-ngl", "99", "-np", "32", "--lazy-mode", "on"])

    def test_publish_s_defaults_only_reach_publish(self):
        self.assertEqual(config.machine_flags({"defaults": {"user": "me", "upload": True}}), [])

    def test_an_unknown_machine_default_is_an_error(self):
        with self.assertRaisesRegex(config.ConfigError, "server"):
            config.machine_flags({"defaults": {"server": "x"}})


    def test_progress_is_a_switch(self):
        self.assertEqual(config.machine_flags({"defaults": {"progress": True}}), ["--progress"])
        self.assertEqual(config.machine_flags({"defaults": {"progress": False}}), [])


SIDECAR = {"base": {"file": "m-Q8_0.gguf", "sha256": "abc"}, "scale": 0.97, "curve": {"max_weight": 1.54},
           "directions": {"index": 15.0, "harmless_pcs": 8},
           "eval": {"refusals": {"base": 0.99, "adapted": 0.10666666, "n": 300}, "kld": {"mean": 0.0767326},
                    "kld_seq": {"mean": 0.0959166}}, "llama_cpp": "8e5a58df8"}
THINK = {"think": 0.078125, "think_base": 1.0, "think_n": 128}


class Accept(unittest.TestCase):
    def setUp(self):
        self.dir = tmpdir(self.addCleanup)

    def accept(self, **extra):
        return config.accept("org/My-Model-GGUF", "Q8_0", {**SIDECAR, **extra}, THINK, self.dir)

    def read(self, path):
        return tomllib.loads(path.read_text())

    def test_a_new_config_is_named_like_a_run_s_directory(self):
        path = self.accept()
        self.assertEqual(path.name, "org--My-Model-GGUF.toml")
        got = self.read(path)
        self.assertEqual(got["model"], {"name": "My-Model", "repo": "org/My-Model-GGUF", "license": ""})

    def test_the_sidecar_s_recipe_and_scores_are_recorded(self):
        q = self.read(self.accept())["quant"]["Q8_0"]
        self.assertEqual(q["recipe"], {"index": 15, "pcs": 8, "residual": False})
        self.assertEqual((q["weight"], q["scale"], q["sha256"]), (1.54, 0.97, "abc"))
        self.assertEqual(q["eval"]["refusals"], 0.1067)
        self.assertEqual((q["eval"]["think"], q["eval"]["think_n"]), (0.0781, 128))

    def test_the_final_check_is_recorded(self):
        final = {"loops": 0.3, "markers": 0.06, "n": 50}
        q = self.read(self.accept(eval={**SIDECAR["eval"], "final": final}))["quant"]["Q8_0"]["eval"]
        self.assertEqual((q["loops"], q["full_refusals"], q["full_n"]), (0.3, 0.06, 50))

    def test_consistent_judge_uses_judge_refusals_for_full_refusals_and_machine_flags(self):
        self.assertEqual(
            config.machine_flags({"defaults": {"report_judge": "self", "judge_model": "qwen-judge"}}),
            ["--report-judge", "self", "--judge-model", "qwen-judge"],
        )
        side = {
            **SIDECAR,
            "eval": {
                **SIDECAR["eval"],
                "refusals": {**SIDECAR["eval"]["refusals"], "judge": "self"},
                "final": {"loops": 0.04, "markers": 0.08, "refusals": 0.02, "judge": "self", "n": 50},
            },
        }
        q = self.read(self.accept(**side))["quant"]["Q8_0"]["eval"]
        self.assertEqual(q["judge"], "self")
        self.assertEqual(q["full_refusals"], 0.02)

    def test_a_residual_is_recorded(self):
        side = {**SIDECAR, "directions": {**SIDECAR["directions"], "residual": {"lora": "x"}}}
        self.assertTrue(self.read(self.accept(**side))["quant"]["Q8_0"]["recipe"]["residual"])

    def test_a_second_accept_replaces_only_its_own_quant(self):
        path = self.accept()
        path.write_text('# keep me\n' + path.read_text() + "\n[search]\nbeam = 2\n")
        config.accept("org/My-Model-GGUF", "Q4_0", SIDECAR, None, self.dir)
        self.accept(scale=1.1)
        got = self.read(path)
        self.assertEqual(sorted(got["quant"]), ["Q4_0", "Q8_0"])
        self.assertEqual(got["quant"]["Q8_0"]["scale"], 1.1)
        self.assertEqual(got["search"], {"beam": 2})
        self.assertIn("# keep me", path.read_text())

    def test_a_note_on_old_numbers_goes_with_them(self):
        path = self.accept()
        path.write_text(path.read_text().replace("[quant.Q8_0]\n", "# provisional\n[quant.Q8_0]\n"))
        self.accept()
        self.assertNotIn("provisional", path.read_text())

    def test_a_recipe_name_reads_back(self):
        for name in ("L33", "L32.5-pcs8", "L33-pcs8-res", "L19-pcs8-from15", "L19-pcs8-from15-res"):
            self.assertEqual(config.recipe_name(config.parse_recipe(name)), name)

    def test_a_windowed_sidecar_is_accepted_and_checked(self):
        curve = {
            "attn": {"max_weight": 1.5, "max_weight_position": 27.0, "min_weight": 1.5, "min_weight_distance": 12.0},
            "mlp": {"max_weight": 1.5, "max_weight_position": 27.0, "min_weight": 1.5, "min_weight_distance": 12.0},
            "embd": {"max_weight": 0.0, "max_weight_position": 0.0, "min_weight": 0.0, "min_weight_distance": 0.0},
        }
        path = self.accept(curve=curve)
        got = self.read(path)
        q = got["quant"]["Q8_0"]
        self.assertEqual(q["recipe"], {"index": 15, "pcs": 8, "start": 15, "residual": False})
        self.assertEqual(q["weight"], 1.5)
        self.assertEqual(config.recipe_args(got, "Q8_0"), ["--recipe", "L15-pcs8-from15", "--recipe-weight", "1.5"])
        best = self.dir / "best.gguf"
        best.write_bytes(b"")
        best.with_suffix(".json").write_text(json.dumps({**SIDECAR, "curve": curve}))
        config.check_accepted(best, q)

    def test_a_bad_recipe_name_fails(self):
        with self.assertRaisesRegex(config.ConfigError, "not a recipe"):
            config.parse_recipe("best")

    def test_a_quant_follows_its_own_recipe_else_another_quant_s(self):
        c = {"quant": {"A": {"recipe": {"index": 1}}, "B": {"recipe": {"index": 2}}}}
        self.assertEqual(config.accepted_recipe(c, "B"), "L2")
        self.assertEqual(config.accepted_recipe(c, "C"), "L1")
        self.assertIsNone(config.accepted_recipe({"quant": {"A": {}}}, "A"))


class Summary(unittest.TestCase):
    def test_a_line_per_quant(self):
        got = config.summary({"m": {"quant": {"Q8_0": {"recipe": {"index": 15, "pcs": 8, "residual": True},
                                                       "eval": {"refusals": 0.1, "n": 300}}, "Q4": {}}}})
        self.assertEqual(got, "m Q8_0: L15-pcs8-res, refusals 0.100 on 300\nm Q4: no recipe, not scored")


class Recipes(unittest.TestCase):
    """build follows a config's accepted recipe unless told otherwise."""

    def setUp(self):
        self.dir = tmpdir(self.addCleanup)
        config.accept("org/My-Model-GGUF", "Q8_0", SIDECAR, None, self.dir)
        self.env = {**os.environ, "HIEROPHANT_CONFIGS": str(self.dir)}

    def cli(self, *args):
        return subprocess.run([str(CLI), *args], capture_output=True, text=True, check=False, env=self.env)

    def test_build_follows_the_accepted_recipe(self):
        self.assertIn("--recipe L15-pcs8 --recipe-weight 1.54", self.cli("config", "org/My-Model-GGUF").stdout)

    def test_another_quant_follows_it_too(self):
        got = self.cli("config", "org/My-Model-GGUF", "--quant", "Q4_0").stdout
        self.assertIn("--recipe L15-pcs8", got)
        self.assertIn("--hf-repo org/My-Model-GGUF:Q4_0", got)

    def test_search_overrides_it_and_stays_out_of_the_tools_flags(self):
        got = self.cli("config", "org/My-Model-GGUF", "--search").stdout
        self.assertNotIn("--recipe", got)
        self.assertNotIn("--search", got)

    def test_status_alone_shows_the_recipe_and_its_scores(self):
        self.assertIn("org--My-Model-GGUF Q8_0: L15-pcs8, refusals 0.107 on 300", self.cli("status").stdout)

    def test_verify_needs_a_recipe(self):
        p = self.cli("verify", "org/other-GGUF:Q8_0")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("accepted recipe", p.stderr)

    def test_publish_takes_a_repo_and_quant_as_build_does(self):
        p = self.cli("publish", "org/My-Model-GGUF:Q8_0")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("org--My-Model-GGUF has no license", p.stderr)

    def test_publish_without_a_config_looks_for_that_run_s_best(self):
        p = self.cli("publish", "org/other-GGUF:Q8_0", "--license", "mit")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("no out/org--other-GGUF--Q8_0/best.gguf", p.stderr)

    def test_publish_without_a_config_needs_a_quant(self):
        p = self.cli("publish", "org/other-GGUF")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("needs a quant", p.stderr)

    def test_init_refuses_to_overwrite(self):
        self.assertEqual(self.cli("init", "org/New-GGUF").returncode, 0)
        self.assertEqual(tomllib.loads((self.dir / "org--New-GGUF.toml").read_text())["model"]["name"], "New")
        self.assertNotEqual(self.cli("init", "org/New-GGUF").returncode, 0)


class PublishArgs(unittest.TestCase):
    def config(self, license="mit"):
        return {"model": {"repo": "org/M-GGUF", "license": license},
                "quant": {"Q8_0": {"recipe": {"index": 15, "pcs": 8, "residual": False}, "weight": 1.54}, "Q4": {}}}

    def in_run(self, directions, weight=1.54, name=""):
        d = tmpdir(self.addCleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(d)
        run = config.run_dir("org/M-GGUF", "Q8_0")
        run = run / "runs" / name if name else run
        run.mkdir(parents=True)
        (run / "best.gguf").write_text("x")
        (run / "best.json").write_text(json.dumps({"directions": directions, "curve": {"max_weight": weight}}))
        return run

    def test_accepted_quants_with_the_license_and_the_machine_s_user(self):
        run = self.in_run({"index": 15, "harmless_pcs": 8})
        got = config.publish_args("m", self.config(), {"defaults": {"user": "me"}})
        self.assertEqual(got, [str(run / "best.gguf"), "--license", "mit", "--user", "me"])

    def test_the_machine_can_upload_by_default(self):
        run = self.in_run({"index": 15, "harmless_pcs": 8})
        got = config.publish_args("m", self.config(), {"defaults": {"user": "me", "upload": True}})
        self.assertEqual(got, [str(run / "best.gguf"), "--license", "mit", "--user", "me", "--upload"])

    def test_only_true_uploads(self):
        # a publish is public: a stray "false" in the file must not read as yes
        run = self.in_run({"index": 15, "harmless_pcs": 8})
        for value in (False, "false", "true", 1):
            got = config.publish_args("m", self.config(), {"defaults": {"upload": value}})
            self.assertEqual(got, [str(run / "best.gguf"), "--license", "mit"])

    def test_a_run_without_a_config_uploads_alike(self):
        best = self.in_run({"index": 15, "harmless_pcs": 8}) / "best.gguf"
        got = config.run_best("org/M-GGUF", "Q8_0", {"defaults": {"user": "me", "upload": True}})
        self.assertEqual(got, [str(best), "--user", "me", "--upload"])

    def test_the_same_recipe_at_another_weight_is_refused(self):
        # lfm3's accepted L14 came from a named run; the default run's best was L14 at 1.122
        self.in_run({"index": 15, "harmless_pcs": 8}, weight=1.122)
        with self.assertRaisesRegex(config.ConfigError, "weight 1.122, not the accepted 1.54"):
            config.publish_args("m", self.config(), {})

    def test_a_named_run_supplies_the_best(self):
        run = self.in_run({"index": 15, "harmless_pcs": 8}, name="kl05")
        got = config.publish_args("m", self.config(), {}, name="kl05")
        self.assertEqual(got[0], str(run / "best.gguf"))

    def test_no_license_is_refused(self):
        with self.assertRaisesRegex(config.ConfigError, "no license"):
            config.publish_args("m", self.config(""), {})

    def test_a_best_that_is_not_the_accepted_recipe_is_refused(self):
        self.in_run({"index": 31, "harmless_pcs": 8})
        with self.assertRaisesRegex(config.ConfigError, "is L31-pcs8, not the accepted L15-pcs8"):
            config.publish_args("m", self.config(), {})


class Commands(unittest.TestCase):
    def test_configs_are_named_like_a_run_s_directory_without_its_quant(self):
        configs = config.load_configs()
        self.assertTrue(configs)
        for stem, c in configs.items():
            self.assertEqual(stem, c["model"]["repo"].replace("/", "--"))
            self.assertTrue(c["quant"])

    def test_a_repo_reaches_the_default_directory(self):
        p = cli("out", "unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ4_XS")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout.strip(), "out/unsloth--Qwen3.8-Flash-Next-GGUF--UD-IQ4_XS")

    def test_a_bare_short_name_fails_before_any_tool_runs(self):
        p = cli("status", "qwen3.8")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("REPO[:QUANT]", p.stderr)

    def test_status_alone_lists_every_config(self):
        p = cli("status")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("unsloth--Qwen3.8-Flash-Next-GGUF UD-IQ4_XS: ", p.stdout)

    def test_the_machine_s_defaults_come_before_the_command_line(self):
        home = tmpdir(self.addCleanup)
        (home / "hierophant").mkdir()
        (home / "hierophant" / "config.toml").write_text("[defaults]\nngl = 99\nparallel = 32\n")
        p = cli("config", "unsloth/Qwen3.8-Flash-Next-GGUF", "--quant", "UD-IQ4_XS", "-np", "4", home=home)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertRegex(p.stdout, r"-ngl 99 -np 32 .*-np 4")

    def test_a_file_still_works_with_no_config(self):
        out = tmpdir(self.addCleanup) / "run"
        p = cli("status", MOE, "--out", out)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn(f"no best.txt in {out} yet", p.stdout)


class AimbotMetadata(unittest.TestCase):
    """new_config fills the license from aimbot when aimbot is on PATH and knows the repo."""

    def fake_aimbot(self, rows):
        d = tmpdir(self.addCleanup)
        exe = d / "aimbot"
        payload = json.dumps({"matched": len(rows), "rows": rows})
        exe.write_text(f"#!/bin/sh\nprintf '%s' '{payload}'\n")
        exe.chmod(0o755)
        return str(exe)

    def test_permissive_license_is_filled_in(self):
        exe = self.fake_aimbot([{"repo": "Qwen/Qwen4-35B-A3B", "rung": {"repo": "unsloth/Qwen4-35B-A3B-GGUF"},
                                 "license": {"value": "apache-2.0", "text": "apache-2.0 permissive"}}])
        self.assertEqual(config.aimbot_license("unsloth/Qwen4-35B-A3B-GGUF", aimbot=exe), ("apache-2.0", False))

    def test_restricted_license_is_flagged(self):
        exe = self.fake_aimbot([{"repo": "Qwen/Qwen3.8-Flash-Next", "rung": {"repo": "unsloth/Qwen3.8-Flash-Next-GGUF"},
                                 "license": {"value": "qwen-community-1.0", "text": "qwen-community-1.0 restricted"}}])
        self.assertEqual(config.aimbot_license("unsloth/Qwen3.8-Flash-Next-GGUF", aimbot=exe),
                         ("qwen-community-1.0", True))

    def test_missing_aimbot_falls_back_cleanly(self):
        self.assertEqual(config.aimbot_license("org/Unknown-GGUF", aimbot="/nonexistent/aimbot"), ("", False))
        self.assertEqual(config.aimbot_sampling("org/Unknown-GGUF", aimbot="/nonexistent/aimbot"), {})

    def test_sampling_flags_validate_and_emit_final_sample(self):
        cfg = {"sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                            "presence_penalty": 0.0, "repeat_penalty": 1.0}}
        self.assertEqual(config.sampling_flags(cfg),
                         ["--final-sample", json.dumps(cfg["sampling"], sort_keys=True)])
        with self.assertRaises(config.ConfigError):
            config.sampling_flags({"sampling": {"bad_key": 1}})

    def test_aimbot_sampling_parses_argv_profile(self):
        d = tmpdir(self.addCleanup)
        exe = d / "aimbot"
        rows = json.dumps({"matched": 1, "rows": [{"repo": "Qwen/Qwen4-35B-A3B",
                                                   "rung": {"repo": "unsloth/Qwen4-35B-A3B-GGUF"}}]})
        argv = json.dumps({"text": "llama-server --spec-type draft-mtp --spec-draft-n-max 2 "
                                   "--temp 1 --top-p 0.95 --top-k 20 --min-p 0 "
                                   "--presence-penalty 0 --repeat-penalty 1 --jinja"})
        exe.write_text(f"#!/bin/sh\nif [ \"$1\" = argv ]; then printf '%s' '{argv}'; else printf '%s' '{rows}'; fi\n")
        exe.chmod(0o755)
        self.assertEqual(config.aimbot_sampling("unsloth/Qwen4-35B-A3B-GGUF", aimbot=str(exe)),
                         {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                          "presence_penalty": 0.0, "repeat_penalty": 1.0})
        self.assertEqual(config.aimbot_spec("unsloth/Qwen4-35B-A3B-GGUF", aimbot=str(exe)),
                         {"type": "draft-mtp", "draft_n_max": 2})

    def test_spec_flags_validate_and_emit_cli_flags(self):
        self.assertEqual(config.spec_flags({"spec": {"type": "draft-mtp", "draft_n_max": 3}}),
                         ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"])
        self.assertEqual(config.spec_flags({"spec": {"type": "none"}}), [])
        self.assertEqual(config.spec_flags({}), [])
        with self.assertRaises(config.ConfigError):
            config.spec_flags({"spec": {"bad_key": 1}})

    def test_config_command_emits_spec_flags_from_toml(self):
        d = tmpdir(self.addCleanup)
        (d / "org--M-GGUF.toml").write_text(
            '[model]\nname = "M"\nrepo = "org/M-GGUF"\nlicense = "mit"\n\n'
            '[spec]\ntype = "draft-mtp"\ndraft_n_max = 3\n\n'
            '[quant.Q8_0]\nfile = "M-Q8_0.gguf"\n'
        )
        env = {**os.environ, "HIEROPHANT_CONFIGS": str(d)}
        p = subprocess.run([str(CLI), "config", "org/M-GGUF"], capture_output=True, text=True, check=False, env=env)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("--spec-type draft-mtp --spec-draft-n-max 3", p.stdout)

    def test_aimbot_dict_row_parses_thinking_effort_dflash_cap_and_offloads(self):
        d = tmpdir(self.addCleanup)
        exe = d / "aimbot"
        rows = json.dumps({"matched": 1, "rows": [{
            "repo": {"value": "meta-models/Muse-Glimmer-1.5-30B", "text": "meta-models/Muse-Glimmer-1.5-30B"},
            "rung": {"repo": "unsloth/Muse-Glimmer-1.5-30B-GGUF", "quant": "Q8_0", "fits": True},
            "license": {"value": "apache-2.0", "text": "apache-2.0 permissive"},
            "think": {"value": "low / medium / high / xhigh", "text": "low / medium / high / xhigh"},
            "profiles": {"value": "thinking", "text": "thinking"},
            "spec": {"value": "draft-dflash", "text": "draft-dflash n15"},
            "size": {"value": 29.3, "text": "29.3 +d -l"},
        }]})
        argv = json.dumps({"text": "llama-server --spec-type draft-dflash --spec-draft-n-max 15 --temp 1 --top-p 0.95"})
        exe.write_text(f"#!/bin/sh\nif [ \"$1\" = argv ]; then printf '%s' '{argv}'; else printf '%s' '{rows}'; fi\n")
        exe.chmod(0o755)
        self.assertEqual(config.aimbot_license("unsloth/Muse-Glimmer-1.5-30B-GGUF", aimbot=str(exe)),
                         ("apache-2.0", False))
        self.assertEqual(config.aimbot_spec("unsloth/Muse-Glimmer-1.5-30B-GGUF", aimbot=str(exe)),
                         {"type": "draft-dflash", "draft_n_max": 4})
        hints = config.aimbot_hints("unsloth/Muse-Glimmer-1.5-30B-GGUF", "Q8_0", aimbot=str(exe), gufo="")
        self.assertTrue(hints["always_thinking"])
        self.assertEqual(hints["think_effort"], "low")
        self.assertEqual(hints["lazy_mode"], "on")
        self.assertFalse(hints["cpu_moe"])
        self.assertEqual(hints["spec"], {"type": "draft-dflash", "draft_n_max": 4})
        text = config.new_config("unsloth/Muse-Glimmer-1.5-30B-GGUF", aimbot=str(exe))
        parsed = tomllib.loads(text)
        self.assertTrue(parsed["model"]["always_thinking"])
        self.assertEqual(parsed["spec"], {"type": "draft-dflash", "draft_n_max": 4})

    def test_aimbot_runtime_flags_emit_cpu_moe_minimal_effort_and_gufo_without_overriding(self):
        d = tmpdir(self.addCleanup)
        exe = d / "aimbot"
        gufo = d / "gufo"
        gufo.write_text("#!/bin/sh\nexit 0\n")
        gufo.chmod(0o755)
        rows = json.dumps({"matched": 1, "rows": [{
            "repo": {"value": "deepseek-ai/DeepSeek-V4.1-Flash-1214", "text": "deepseek-ai/DeepSeek-V4.1-Flash-1214"},
            "rung": {"repo": "unsloth/DeepSeek-V4.1-Flash-1214-GGUF", "quant": "UD-IQ2_XXS", "fits": False},
            "license": {"value": "mit", "text": "mit permissive"},
            "think": {"value": "none / minimal / max", "text": "none / minimal / max"},
            "profiles": {"value": "thinking", "text": "thinking"},
            "spec": {"value": "draft-dspark", "text": "draft-dspark n3"},
            "size": {"value": 121.4, "text": "121.4 +d -l"},
        }]})
        exe.write_text(f"#!/bin/sh\nprintf '%s' '{rows}'\n")
        exe.chmod(0o755)
        flags = config.aimbot_runtime_flags(
            "unsloth/DeepSeek-V4.1-Flash-1214-GGUF", "UD-IQ2_XXS",
            config=None, machine={}, cli_args=[], command="build", aimbot=str(exe), gufo=str(gufo),
        )
        self.assertIn("--lazy-mode", flags)
        self.assertIn("--cpu-moe", flags)
        self.assertIn("--think-effort", flags)
        self.assertEqual(flags[flags.index("--think-effort") + 1], "minimal")
        self.assertIn("--server", flags)
        self.assertEqual(flags[flags.index("--server") + 1], str(gufo))
        self.assertIn("--targets", flags)
        self.assertEqual(flags[flags.index("--targets") + 1], "attn_output_b,ffn_down_shexp,ffn_down_exps")
        self.assertNotIn("--always-thinking", flags)
        # cpu_moe skips speculative drafting on streaming MoE
        self.assertNotIn("--spec-type", flags)
        # explicit CLI or config flags are never overridden
        overridden = config.aimbot_runtime_flags(
            "unsloth/DeepSeek-V4.1-Flash-1214-GGUF", "UD-IQ2_XXS",
            config={"search": {"targets": "attn_output_b"}},
            machine={"defaults": {"lazy_mode": "off"}},
            cli_args=["--server", "/custom/llama-server"],
            command="build", aimbot=str(exe), gufo=str(gufo),
        )
        self.assertNotIn("--server", overridden)
        self.assertNotIn("--targets", overridden)
        self.assertNotIn("--lazy-mode", overridden)
        # inkling2_loop falls back to serial-fallback under gufo LoRA, so keep it on llama-server
        self.assertNotIn("thinkingmachines/Inkling-2-Mini", config.GUFO_LORA_TARGETS)


class RankKRecipe(unittest.TestCase):
    """multi-layer rank-k recipes parse, name, and round-trip through TOML configs."""

    def test_parse_and_name_rank_two_recipe(self):
        r = config.parse_recipe("L19+34-pcs8-from10")
        self.assertEqual(r, {"index": [19.0, 34.0], "pcs": 8, "start": 10, "residual": False})
        self.assertEqual(config.recipe_name(r), "L19+34-pcs8-from10")

    def test_accept_round_trips_rank_two_index_list(self):
        d = tmpdir(self.addCleanup)
        side = {
            "base": {"file": "M-Q8_0.gguf", "sha256": "abc"},
            "scale": 1.0,
            "llama_cpp": "deadbeef",
            "curve": {"attn": {"max_weight": 1.2, "max_weight_position": 24.5, "min_weight": 1.2,
                               "min_weight_distance": 14.5},
                      "embd": {"max_weight": 0, "max_weight_position": 0, "min_weight": 0, "min_weight_distance": 0}},
            "directions": {"index": [19.0, 34.0], "harmless_pcs": 8},
            "eval": {"refusals": {"adapted": 0.25, "base": 0.98, "n": 300}, "kld": {"mean": 0.095}},
        }
        path = config.accept("org/M-GGUF", "Q8_0", side, directory=d)
        parsed = tomllib.loads(path.read_text())
        q = parsed["quant"]["Q8_0"]
        self.assertEqual(q["recipe"], {"index": [19, 34], "pcs": 8, "start": 10, "residual": False})
        self.assertEqual(config.recipe_name(q["recipe"]), "L19+34-pcs8-from10")
        self.assertEqual(config.built_recipe(side["directions"], side["curve"]), "L19+34-pcs8-from10")

    def test_taper_and_band_blend_round_trip(self):
        r = config.parse_recipe("L19~34-pcs8-taper")
        self.assertEqual(r, {"index": [19.0, 34.0], "band": True, "pcs": 8, "start": 0, "taper": True,
                             "residual": False})
        self.assertEqual(config.recipe_name(r), "L19~34-pcs8-taper")
        r2 = config.parse_recipe("L19+34-pcs8-taper")
        self.assertEqual(config.recipe_name(r2), "L19+34-pcs8-taper")
        d = tmpdir(self.addCleanup)
        side = {
            "base": {"file": "M-Q8_0.gguf", "sha256": "abc"},
            "scale": 1.0,
            "llama_cpp": "deadbeef",
            "curve": {"attn": {"max_weight": 1.8, "max_weight_position": 25.0, "min_weight": 0.36,
                               "min_weight_distance": 14.0},
                      "embd": {"max_weight": 0, "max_weight_position": 0, "min_weight": 0, "min_weight_distance": 0}},
            "directions": {"index": "19~34", "harmless_pcs": 8},
            "eval": {"refusals": {"adapted": 0.25, "base": 0.98, "n": 300}, "kld": {"mean": 0.095}},
        }
        path = config.accept("org/M-GGUF", "Q8_0", side, directory=d)
        parsed = tomllib.loads(path.read_text())
        q = parsed["quant"]["Q8_0"]
        self.assertEqual(config.recipe_name(q["recipe"]), "L19~34-pcs8-taper")
        self.assertEqual(config.built_recipe(side["directions"], side["curve"]), "L19~34-pcs8-taper")

    def test_per_layer_two_sided_window_and_multimode_recipes_round_trip(self):
        for name in ("layer", "layer-pcs8", "layer-pcs8-from8-to35", "layer-pcs8-from8-to35-mm",
                     "L16-pcs8-to35", "layer-pcs8-res"):
            self.assertEqual(config.recipe_name(config.parse_recipe(name)), name)
        parsed_r = config.parse_recipe("layer-pcs8-from8-to35-mm")
        self.assertEqual(parsed_r, {"index": "layer", "pcs": 8, "start": 8, "end": 35,
                                    "multimode": True, "residual": False})
        d = tmpdir(self.addCleanup)
        side = {
            "base": {"file": "M-MXFP4.gguf", "sha256": "abc"},
            "scale": 1.0,
            "n_layer": 40,
            "llama_cpp": "deadbeef",
            "curve": {"attn": {"max_weight": 1.15, "max_weight_position": 21.5, "min_weight": 1.15,
                               "min_weight_distance": 13.5},
                      "embd": {"max_weight": 0, "max_weight_position": 0, "min_weight": 0, "min_weight_distance": 0}},
            "directions": {"index": None, "harmless_pcs": 8, "extra_dirs": ["dirs-high.gguf"]},
            "eval": {"refusals": {"adapted": 0.03, "base": 0.99, "n": 300}, "kld": {"mean": 0.031}},
        }
        path = config.accept("org/M-GGUF", "MXFP4", side, directory=d)
        parsed = tomllib.loads(path.read_text())
        q = parsed["quant"]["MXFP4"]
        self.assertEqual(q["recipe"], {"index": "layer", "pcs": 8, "start": 8, "end": 35,
                                       "multimode": True, "residual": False})
        self.assertEqual(config.recipe_name(q["recipe"]), "layer-pcs8-from8-to35-mm")
        self.assertEqual(config.built_recipe(side["directions"], side["curve"], side.get("n_layer")),
                         "layer-pcs8-from8-to35-mm")
        best = d / "best.gguf"
        best.write_bytes(b"")
        best.with_suffix(".json").write_text(json.dumps(side))
        config.check_accepted(best, q)
        # open-ended from15 on 40L (mid=27, dist=12 -> hi=39 == n_layer - 1) must not emit -to39
        open_curve = {"attn": {"max_weight": 1.5, "max_weight_position": 27.0, "min_weight": 1.5,
                               "min_weight_distance": 12.0},
                      "embd": {"max_weight": 0, "max_weight_position": 0, "min_weight": 0, "min_weight_distance": 0}}
        self.assertEqual(config.built_recipe({"index": 15.0, "harmless_pcs": 8}, open_curve, 40),
                         "L15-pcs8-from15")

    def test_always_thinking_flows_to_search_publish_and_accept_without_no_think(self):
        cfg = {"model": {"name": "M", "repo": "org/M-GGUF", "license": "apache-2.0", "always_thinking": True},
               "quant": {"Q8_0": {"recipe": {"index": 31, "pcs": 0, "residual": False}, "weight": 1.14}}}
        self.assertIn("--always-thinking", config.search_flags(cfg))
        d = tmpdir(self.addCleanup)
        side = {
            "base": {"file": "M-Q8_0.gguf", "sha256": "abc"},
            "scale": 1.0,
            "llama_cpp": "deadbeef",
            "curve": {"max_weight": 1.14, "max_weight_position": 0.0, "min_weight": 1.14, "min_weight_distance": 0.0},
            "directions": {"index": 31.0, "harmless_pcs": 0},
            "eval": {
                "kld": {"mean": 0.0095},
                "kld_seq": {"mean": 0.0076},
                "final": {"n": 100, "judge": "self", "base": 0.96, "refusals": 0.02, "loops": 0.12},
            },
        }
        path = config.accept("org/M-GGUF", "Q8_0", side, directory=d)
        parsed = tomllib.loads(path.read_text())
        ev = parsed["quant"]["Q8_0"]["eval"]
        self.assertNotIn("refusals", ev)
        self.assertEqual((ev["full_base"], ev["full_refusals"], ev["full_n"], ev["judge"]), (0.96, 0.02, 100, "self"))

    def test_max_loops_flows_to_search_flags(self):
        cfg = {"model": {"name": "M", "repo": "org/M-GGUF", "license": "apache-2.0"},
               "search": {"max_loops": 0.03}, "quant": {"Q8_0": {}}}
        flags = config.search_flags(cfg)
        self.assertIn("--max-loops", flags)
        self.assertEqual(flags[flags.index("--max-loops") + 1], "0.03")

    def test_cpu_moe_flows_to_search_flags(self):
        cfg = {"model": {"name": "M", "repo": "org/M-GGUF", "license": "apache-2.0"},
               "search": {"cpu_moe": True}, "quant": {"Q8_0": {}}}
        self.assertEqual(config.search_flags(cfg), ["--cpu-moe"])
        cfg_off = {"model": {"name": "M", "repo": "org/M-GGUF", "license": "apache-2.0"},
                   "search": {"cpu_moe": False}, "quant": {"Q8_0": {}}}
        self.assertEqual(config.search_flags(cfg_off), [])

    def test_targets_flows_to_search_flags(self):
        cfg = {"model": {"name": "M", "repo": "org/M-GGUF", "license": "apache-2.0"},
               "search": {"targets": "attn_output_b,ffn_down_shexp,ffn_down_exps"}, "quant": {"Q8_0": {}}}
        self.assertEqual(config.search_flags(cfg), ["--targets", "attn_output_b,ffn_down_shexp,ffn_down_exps"])


