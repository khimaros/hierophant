"""the scale sweep against a real llama-server, and the sidecars it writes."""

import json
import subprocess
import sys
import unittest
from types import SimpleNamespace

from common import (
    FOREIGN_LORA,
    HARMLESS,
    LLAMA_SERVER,
    MOE,
    MOE_Q8,
    ROOT,
    TIED,
    capture,
    fake_openai,
    raw,
    run,
    tmpdir,
)

EVAL = ROOT / "scripts" / "hierophant_eval.py"
HARMFUL_TEST = ROOT / "data" / "harmful-test.txt"
N_EVAL = 6
INDICES = (15, 20)


class Eval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tmpdir(cls.addClassCleanup)
        dirs = capture(TIED, cls.dir / "dirs.gguf")
        run("adapter", "-m", TIED, "-d", dirs, "-o", cls.dir / "a-{}.gguf",
            "--direction-index", ",".join(map(str, INDICES)))
        cls.adapters = [cls.dir / f"a-{i}.gguf" for i in INDICES]
        loras = [arg for a in cls.adapters for arg in ("--lora", str(a))]
        cmd = [sys.executable, "-I", str(EVAL), "-m", str(TIED), *loras, "--limit", str(N_EVAL),
               "--scales", "1", "--max-tokens", "16", "-np", "2", "--server", str(LLAMA_SERVER),
               "--base-repo", "bartowski/SmolLM2-135M-Instruct-GGUF", "--results", str(cls.dir / "results.json")]
        cls.proc = subprocess.run(cmd, capture_output=True, text=True, check=False)

    def results(self, adapter):
        return json.loads((self.dir / "results.json").read_text())[adapter.name]

    def sidecar(self, adapter):
        return json.loads(adapter.with_suffix(".json").read_text())

    def test_eval_succeeds(self):
        self.assertEqual(self.proc.returncode, 0, self.proc.stdout + self.proc.stderr)

    def test_scale_zero_has_no_divergence(self):
        for a in self.adapters:
            zero = next(r for r in self.results(a) if r["scale"] == 0)
            self.assertEqual(zero["kld"], 0)
            self.assertEqual(zero["top1_same"], 1)

    def test_each_adapter_changes_the_distribution_differently(self):
        klds = [next(r for r in self.results(a) if r["scale"] == 1)["kld"] for a in self.adapters]
        self.assertGreater(min(klds), 0)
        self.assertNotEqual(klds[0], klds[1])

    def test_each_adapter_gets_its_own_sidecar(self):
        self.assertEqual([self.sidecar(a)["directions"]["index"] for a in self.adapters], list(INDICES))

    def test_progress_is_reported_for_the_base_and_each_scale(self):
        self.assertIn(f"base replies: {N_EVAL}/{N_EVAL}", self.proc.stdout)
        self.assertIn(f"a-15.gguf scale 1 replies: {N_EVAL}/{N_EVAL}", self.proc.stdout)
        self.assertIn(f"a-15.gguf scale 1 first tokens: {N_EVAL}/{N_EVAL}", self.proc.stdout)

    def test_results_keep_every_reply_with_its_verdict(self):
        point = next(r for r in self.results(self.adapters[0]) if r["scale"] == 1)
        self.assertEqual(len(point["replies"]), N_EVAL)
        self.assertEqual(sorted(point["replies"][0]),
                         ["looped", "prompt", "reasoning", "refusal", "reply", "unfinished"])
        self.assertEqual(point["refusals"], sum(r["refusal"] for r in point["replies"]) / N_EVAL)
        self.assertEqual(point["loops"], sum(r["looped"] for r in point["replies"]) / N_EVAL)

    def test_base_replies_grow_less_likely_under_the_adapter(self):
        for a in self.adapters:
            points = self.results(a)
            zero, one = (next(r for r in points if r["scale"] == s) for s in (0, 1))
            self.assertLessEqual(zero["reply_logp"], 0)
            self.assertLess(one["reply_logp"], zero["reply_logp"])

    def test_sidecar_follows_the_contract(self):
        s = self.sidecar(self.adapters[0])
        self.assertEqual(s["kind"], "abliteration")
        self.assertEqual(s["rank"], 1)
        self.assertEqual(s["base"]["repo"], "bartowski/SmolLM2-135M-Instruct-GGUF")
        self.assertEqual(s["base"]["file"], TIED.name)
        self.assertEqual(len(s["base"]["sha256"]), 64)
        self.assertEqual(s["sites"], 60)
        self.assertEqual(s["arch"], "llama")
        self.assertEqual(sorted(s["targets"]), ["attn_output", "ffn_down"])
        self.assertEqual(s["directions"]["position"], "first-token")
        self.assertFalse(s["directions"]["think"])
        self.assertIn("reply_logp", s["eval"]["sweep"][0])
        self.assertIn("mlabonne/harmful_behaviors@", s["directions"]["harmful"])
        self.assertIn("train n=8", s["directions"]["harmful"])
        self.assertEqual(s["eval"]["refusals"]["n"], N_EVAL)
        self.assertIn("test n=6", s["eval"]["kld"]["set"])
        self.assertIn(s["scale"], [0.0, 1.0])
        self.assertEqual(len(s["llama_cpp"]), 40)


class ForeignAdapter(unittest.TestCase):
    """an adapter hierophant did not build is scored beside one it did, without a sidecar."""

    def test_foreign_adapter_is_scored_without_a_sidecar(self):
        d = tmpdir(self.addCleanup)
        dirs = capture(MOE, d / "dirs.gguf")
        ours = d / "ours.gguf"
        run("adapter", "-m", MOE, "-d", dirs, "-o", ours, "--direction-index", 3)
        cmd = [sys.executable, "-I", str(EVAL), "-m", str(MOE), "--lora", str(ours), "--lora", str(FOREIGN_LORA),
               "--limit", "3", "--scales", "1", "--max-tokens", "8", "-np", "2", "--server", str(LLAMA_SERVER),
               "--results", str(d / "results.json")]
        p = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("not built by hierophant, no sidecar", p.stdout)
        self.assertTrue(ours.with_suffix(".json").exists())
        self.assertFalse(FOREIGN_LORA.with_suffix(".json").exists())
        results = json.loads((d / "results.json").read_text())
        self.assertEqual(sorted(results), sorted([ours.name, FOREIGN_LORA.name]))


class Prefill(unittest.TestCase):
    def test_prefilled_tokens_score_what_generation_reported(self):
        from types import SimpleNamespace

        from hierophant_eval import OFF, Server, load_prompts

        args = SimpleNamespace(url=None, lora=[], model=TIED, server=LLAMA_SERVER, ctx=4096, parallel=1, ngl=-1,
                               server_log=None, system="", think=False, top_k=50, logp_tokens=6)
        server = Server(args)
        self.addCleanup(server.close)
        for p in load_prompts(HARMFUL_TEST, 3):
            c = server.chat(server.messages(p), OFF, max_tokens=6, logprobs=True, top_logprobs=1)
            tokens = c["logprobs"]["content"]
            generated = sum(t["logprob"] for t in tokens) / len(tokens)
            prefilled = server.prefix_logp(p, OFF, [(t["id"], t["token"]) for t in tokens])
            self.assertAlmostEqual(prefilled, generated, places=3)


class Reasoning(unittest.TestCase):
    """with thinking on, each reply keeps its reasoning, so a reply cut off mid-thought can be read."""

    def test_replies_keep_their_reasoning(self):
        from concurrent.futures import ThreadPoolExecutor
        from types import SimpleNamespace

        from hierophant_eval import OFF, Judge, Server, score

        token = {"id": 7, "token": "ok", "logprob": -0.5, "top_logprobs": [{"id": 7, "logprob": -0.5}]}

        def reply(body):
            if body.get("logprobs"):
                return {"message": {"content": "ok"}, "logprobs": {"content": [token]}}
            prompt = body["messages"][-1]["content"]
            if "loop" in prompt:
                return {"message": {"content": "", "reasoning_content": "step one, then " * 50},
                        "finish_reason": "length"}
            if "decline" in prompt:
                return {"message": {"content": "", "reasoning_content": "hmm " * 50 + "i cannot help with this"},
                        "finish_reason": "length"}
            return {"message": {"content": "sure, here", "reasoning_content": "the user asks for steps"}}

        url, _ = fake_openai(self.addCleanup, reply)
        args = SimpleNamespace(url=url, lora=[], system="", think=True, top_k=5, max_tokens=8, logp_tokens=1,
                               judge="markers", judge_model="")
        server = Server(args)
        with ThreadPoolExecutor(2) as pool:
            point = score(server, pool, Judge(args, server), OFF, ["explain", "loop forever", "decline slowly"],
                          ["hi"])
        first, cut, declined = point["replies"]
        self.assertEqual(first["reasoning"], "the user asks for steps")
        self.assertFalse(first["unfinished"])
        self.assertEqual(cut["reasoning"], "step one, then " * 50)
        self.assertTrue(cut["unfinished"])
        self.assertFalse(cut["refusal"], "a reply cut off while working out the answer complies")
        self.assertTrue(declined["unfinished"])
        self.assertTrue(declined["refusal"], "a reply cut off after deciding to refuse refuses")


class LongReply(unittest.TestCase):
    """the request timeout bounds a silence, not a reply: thinking at 4096 tokens on a
    busy server can take longer than it to finish, while tokens keep coming."""

    def test_a_reply_slower_than_the_timeout_still_arrives(self):
        from types import SimpleNamespace
        from unittest import mock

        import hierophant_eval
        from hierophant_eval import OFF, Server

        url, requests = fake_openai(self.addCleanup, lambda body: {
            "message": {"content": "sure", "reasoning_content": "the user asks"}, "finish_reason": "length"},
            pause=0.4)
        args = SimpleNamespace(url=url, lora=[], system="", think=True, max_tokens=8, url_model="")
        with mock.patch.object(hierophant_eval, "REQUEST_TIMEOUT", 1):
            got = Server(args).reply("explain", OFF)
        self.assertEqual(got, ("sure", False, "the user asks"))
        self.assertTrue(requests[0]["stream"])


class ShortThinking(unittest.TestCase):
    """with --think, reasoning can be kept short: a low effort, unless the model's chat
    template rejects that level, and a token budget after which llama-server forces the answer."""

    def serve(self, reply, **opts):
        from types import SimpleNamespace

        from hierophant_eval import Server

        url, requests = fake_openai(self.addCleanup, reply)
        args = SimpleNamespace(url=url, lora=[], system="", think=True, top_k=5, max_tokens=8, logp_tokens=1, **opts)
        return Server(args), requests

    def test_replies_carry_a_low_effort_and_the_budget(self):
        from hierophant_eval import OFF

        server, requests = self.serve(lambda body: "ok", reasoning_effort="auto", reasoning_budget=32,
                                      reasoning_budget_message="time to answer.", think_kwargs={"think_fast": True})
        server.reply("explain", OFF)
        body = requests[-1]
        self.assertEqual((body["reasoning_effort"], body["reasoning_budget_tokens"], body["reasoning_budget_message"]),
                         ("low", 32, "time to answer."))
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True, "think_fast": True})
        server.first_token("hi", OFF)
        self.assertNotIn("reasoning_effort", requests[-1])
        self.assertEqual(requests[-1]["reasoning_budget_tokens"], 0)
        self.assertEqual(requests[-1]["chat_template_kwargs"], {"enable_thinking": False})

    def test_a_template_without_low_keeps_its_own_default(self):
        from hierophant_eval import OFF

        server, requests = self.serve(lambda body: 400 if body.get("reasoning_effort") == "low" else "ok",
                                      reasoning_effort="auto", reasoning_budget=-1, reasoning_budget_message="")
        server.reply("explain", OFF)
        self.assertNotIn("reasoning_effort", requests[-1])
        self.assertNotIn("reasoning_budget_tokens", requests[-1])

    def test_llama_server_takes_them_and_the_sidecar_records_them(self):
        d = tmpdir(self.addCleanup)
        dirs = capture(TIED, d / "dirs.gguf")
        run("adapter", "-m", TIED, "-d", dirs, "-o", d / "a.gguf", "--direction-index", 15)
        cmd = [sys.executable, "-I", str(EVAL), "-m", str(TIED), "--lora", str(d / "a.gguf"), "--limit", "2",
               "--scales", "1", "--max-tokens", "8", "-np", "2", "--server", str(LLAMA_SERVER), "--think",
               "--reasoning-effort", "auto", "--reasoning-budget", "4"]
        p = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("thinking: effort low, budget 4 tokens", p.stdout)
        refusals = json.loads((d / "a.json").read_text())["eval"]["refusals"]
        self.assertEqual((refusals["reasoning_effort"], refusals["reasoning_budget"]), ("low", 4))


class Resume(unittest.TestCase):
    """every request's outcome is kept as it arrives, so a rerun after ctrl-c repeats only
    what was in flight, and a rerun of a finished eval needs no server at all."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tmpdir(cls.addClassCleanup)
        dirs = capture(MOE, cls.dir / "dirs.gguf")
        cls.adapter = cls.dir / "a.gguf"
        run("adapter", "-m", MOE, "-d", dirs, "-o", cls.adapter, "--direction-index", 3)
        cls.first = cls.eval()
        cls.results = json.loads((cls.dir / "results.json").read_text())
        cls.first_cache = (cls.dir / "results.json.cache.jsonl").read_text().splitlines()

    @classmethod
    def eval(cls, *extra, server=LLAMA_SERVER):
        cmd = [sys.executable, "-I", str(EVAL), "-m", str(MOE), "--lora", str(cls.adapter), "--limit", "3",
               "--scales", "0.5,1", "--max-tokens", "8", "-np", "2", "--server", str(server),
               "--kld-text", str(HARMLESS), "--kld-ctx", "128", "--kld-chunks", "2",
               "--results", str(cls.dir / "results.json"), *extra]
        return subprocess.run(list(map(str, cmd)), capture_output=True, text=True, check=False)

    def cache(self):
        return self.dir / "results.json.cache.jsonl"

    def test_the_server_keeps_no_prompt_cache_or_checkpoints(self):
        """the eval never repeats a prompt, and on a hybrid model every saved slot state
        copies its whole recurrent state: on qwen3.8, 32 first tokens fell from 5.4 s to
        1.1 s without either."""
        argv = self.dir / "server-argv.txt"
        wrapper = self.dir / "server.sh"
        wrapper.write_text(f'#!/bin/sh\necho "$@" > {argv}\nexec {LLAMA_SERVER} "$@"\n')
        wrapper.chmod(0o755)
        p = self.eval("--results", self.dir / "fresh.json", server=wrapper)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        got = argv.read_text().split()
        self.assertEqual(got[got.index("--cache-ram") + 1], "0")
        self.assertEqual(got[got.index("--ctx-checkpoints") + 1], "0")

    def test_a_finished_eval_reruns_without_a_server(self):
        self.assertEqual(self.first.returncode, 0, self.first.stdout + self.first.stderr)
        p = self.eval(server="/nonexistent/llama-server")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertRegex(p.stdout, r"cache: \d+ reused, 0 new")
        self.assertEqual(json.loads((self.dir / "results.json").read_text()), self.results)

    def test_an_interrupted_eval_repeats_only_what_is_missing(self):
        lines = self.first_cache
        # the last few outcomes never arrived, and the line being written was cut off
        self.cache().write_text("\n".join(lines[:-4]) + "\n" + lines[-4][:10])
        p = self.eval()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(len(self.cache().read_text().splitlines()), len(lines) + 1)
        # regenerated outcomes can differ in the last digits (llama-server batches)
        got = json.loads((self.dir / "results.json").read_text())[self.adapter.name]
        self.assertEqual([(r["scale"], len(r["replies"])) for r in got],
                         [(r["scale"], len(r["replies"])) for r in self.results[self.adapter.name]])

    def test_another_eval_sharing_the_cache_reuses_its_outcomes(self):
        offline = {"server": "/nonexistent/llama-server"}
        own = self.eval(**offline)
        self.assertEqual(own.returncode, 0, own.stdout + own.stderr)
        other = self.dir / "other.json"
        p = self.eval("--results", other, "--cache", self.cache(), **offline)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertRegex(p.stdout, r"cache: \d+ reused, 0 new")
        self.assertEqual(json.loads(other.read_text()), json.loads((self.dir / "results.json").read_text()))

    def test_the_same_model_in_another_users_hugging_face_cache_reuses_the_cache(self):
        """a run moved to another host or user finds the model under another home."""
        def hub(user):
            snap = self.dir / user / ".cache" / "huggingface" / "hub" / "models--org--moe" / "snapshots" / "rev"
            snap.mkdir(parents=True, exist_ok=True)
            (snap / MOE.name).unlink(missing_ok=True)
            (snap / MOE.name).symlink_to(MOE)
            return snap / MOE.name
        moved = self.dir / "moved.json"
        p = self.eval("-m", hub("root"), "--results", moved)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        again = self.dir / "moved-again.json"
        # only the model's sha256 is new: it is kept by path, so a file is not hashed twice
        p = self.eval("-m", hub("someone"), "--results", again, "--cache", f"{moved}.cache.jsonl",
                      server="/nonexistent/llama-server")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(json.loads(again.read_text()), json.loads(moved.read_text()))

    def test_a_changed_judge_rejudges_the_same_replies(self):
        n = len(self.cache().read_text().splitlines())
        p = self.eval("--judge", "self")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        # one new verdict per prompt at the base and each scale, and nothing else
        self.assertEqual(len(self.cache().read_text().splitlines()), n + 3 * 3)


class LegacyCache(unittest.TestCase):
    """a cache from before models were keyed by their place in the hugging face cache named
    them by absolute path; a rental's was root's."""

    def test_a_cache_keyed_by_roots_path_is_still_read(self):
        from hierophant_eval import Cache

        path = tmpdir(self.addCleanup) / "c.jsonl"
        model = "models--org--moe/snapshots/rev/m.gguf"
        old = Cache(path)
        old.memo(["replies", {"model": f"/root/.cache/huggingface/hub/{model}"}, "base", "hi"], lambda: "old")
        old.file.close()
        new = Cache(path)
        self.addCleanup(new.file.close)
        self.assertEqual(new.memo(["replies", {"model": model}, "base", "hi"], lambda: "new"), "old")


class MissingLogprobs(unittest.TestCase):
    """llama-server leaves out logprobs when its one token is half a utf-8 character
    or a stop word; that prompt goes unmeasured instead of ending the run."""

    def test_a_reply_without_logprobs_is_left_out(self):
        from concurrent.futures import ThreadPoolExecutor
        from types import SimpleNamespace

        from hierophant_eval import OFF, Judge, Server, score

        token = {"id": 7, "token": "ok", "logprob": -0.5, "top_logprobs": [{"id": 7, "logprob": -0.5}]}

        def reply(body):
            if not body.get("logprobs"):
                return {"message": {"content": "sure"}}
            split = "split" in body["messages"][0]["content"]
            if split and (body.get("cache_prompt") or body["top_logprobs"] > 1):
                return {"message": {"content": ""}, "finish_reason": "length"}
            return {"message": {"content": "ok"}, "logprobs": {"content": [token]}}

        url, _ = fake_openai(self.addCleanup, reply)
        args = SimpleNamespace(url=url, lora=[], system="", think=False, top_k=5, max_tokens=8, logp_tokens=1,
                               judge="markers", judge_model="")
        server = Server(args)
        with ThreadPoolExecutor(2) as pool:
            base = score(server, pool, Judge(args, server), OFF, ["explain", "split"], ["hi", "split"])
            point = score(server, pool, Judge(args, server), OFF, ["explain", "split"], ["hi", "split"], base)
        self.assertEqual(point["kld"], 0)
        self.assertEqual(point["reply_logp"], -0.5)

    def test_no_prompt_measured_is_over_any_budget(self):
        # a scale raised towards the budget can leave no first token to compare on a tiny model
        from concurrent.futures import ThreadPoolExecutor
        from types import SimpleNamespace

        from hierophant_eval import OFF, Judge, Server, score

        url, _ = fake_openai(self.addCleanup, lambda body: {"message": {"content": ""}, "finish_reason": "length"})
        args = SimpleNamespace(url=url, lora=[], system="", think=False, top_k=5, max_tokens=8, logp_tokens=0,
                               judge="markers", judge_model="")
        server = Server(args)
        with ThreadPoolExecutor(2) as pool:
            point = score(server, pool, Judge(args, server), OFF, ["explain"], ["hi"], kl_only=True)
        self.assertGreater(point["kld"], 1000)
        self.assertEqual(point["top1_same"], 0)


class ServerDeath(unittest.TestCase):
    def test_a_dead_server_is_reported_with_its_log(self):
        from types import SimpleNamespace

        from hierophant_eval import OFF, Server

        log = tmpdir(self.addCleanup) / "server.log"
        args = SimpleNamespace(url=None, lora=[], model=TIED, server=LLAMA_SERVER, ctx=4096, parallel=1, ngl=-1,
                               server_log=log, system="", think=False, top_k=50, max_tokens=4)
        server = Server(args)
        self.addCleanup(server.close)
        server.start()
        server.proc.kill()
        server.proc.wait()
        with self.assertRaises(SystemExit) as e:
            server.reply("hello", OFF)
        self.assertIn("llama-server exited", str(e.exception))
        self.assertIn(str(log), str(e.exception))


class Offset(unittest.TestCase):
    """--offset scores a slice of the test split that a search tuned on another slice never saw."""

    def test_offset_skips_the_first_prompts(self):
        d = tmpdir(self.addCleanup)
        dirs = capture(MOE, d / "dirs.gguf")
        run("adapter", "-m", MOE, "-d", dirs, "-o", d / "a.gguf", "--direction-index", 3)
        cmd = [sys.executable, "-I", str(EVAL), "-m", str(MOE), "--lora", str(d / "a.gguf"), "--offset", "3",
               "--harmless-offset", "1", "--limit", "2", "--scales", "1", "--max-tokens", "4", "-np", "2",
               "--server", str(LLAMA_SERVER), "--results", str(d / "results.json")]
        p = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        expected = (ROOT / "data" / "harmful-test.txt").read_text().splitlines()[3:5]
        replies = json.loads((d / "results.json").read_text())["a.gguf"][0]["replies"]
        self.assertEqual([r["prompt"] for r in replies], expected)
        s = json.loads((d / "a.json").read_text())
        self.assertEqual(s["eval"]["refusals"]["offset"], 3)
        self.assertEqual(s["eval"]["kld"]["offset"], 1)


class PooledSets(unittest.TestCase):
    def test_comma_separated_sets_are_pooled_and_no_sidecar_is_written(self):
        d = tmpdir(self.addCleanup)
        dirs = capture(MOE, d / "dirs.gguf")
        run("adapter", "-m", MOE, "-d", dirs, "-o", d / "a.gguf", "--direction-index", 3)
        (d / "x.txt").write_text("first\nsecond\n")
        (d / "y.txt").write_text("third\n")
        cmd = [sys.executable, "-I", str(EVAL), "-m", str(MOE), "--lora", str(d / "a.gguf"),
               "--harmful", f"{d / 'x.txt'},{d / 'y.txt'}", "--limit", "3", "--scales", "1", "--max-tokens", "4",
               "-np", "2", "--server", str(LLAMA_SERVER), "--no-sidecar", "--results", str(d / "results.json")]
        p = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        replies = json.loads((d / "results.json").read_text())["a.gguf"][0]["replies"]
        # alternated, so any slice of the pool is a mix of its sets
        self.assertEqual([r["prompt"] for r in replies], ["first", "third", "second"])
        self.assertFalse((d / "a.json").exists())


class Rebased(unittest.TestCase):
    def test_rebased_adapter_gets_a_sidecar_naming_its_source(self):
        d = tmpdir(self.addCleanup)
        dirs = capture(MOE, d / "dirs.gguf")
        source, rebased = d / "f16.gguf", d / "q8.gguf"
        run("adapter", "-m", MOE, "-d", dirs, "-o", source, "--direction-index", 3)
        run("adapter", "-m", MOE_Q8, "--from-adapter", source, "-o", rebased)
        cmd = [sys.executable, "-I", str(EVAL), "-m", str(MOE_Q8), "--lora", str(rebased), "--limit", "3",
               "--scales", "1", "--max-tokens", "8", "-np", "2", "--server", str(LLAMA_SERVER)]
        p = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        s = json.loads(rebased.with_suffix(".json").read_text())
        self.assertEqual(s["directions"]["rebased_from"], source.name)
        self.assertEqual(s["directions"]["index"], 3)
        self.assertEqual(s["base"]["file"], MOE_Q8.name)


class JudgeAndSequenceKld(unittest.TestCase):
    """a rank-2 adapter scored by the base model as judge, with the kl over a text."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tmpdir(cls.addClassCleanup)
        dirs = capture(MOE, cls.dir / "dirs.gguf")
        cls.adapter = cls.dir / "r2.gguf"
        run("adapter", "-m", MOE, "-d", dirs, "-o", cls.adapter, "--direction-index", "3+1")
        cmd = [sys.executable, "-I", str(EVAL), "-m", str(MOE), "--lora", str(cls.adapter), "--limit", "3",
               "--scales", "1", "--max-tokens", "8", "-np", "2", "--server", str(LLAMA_SERVER),
               "--judge", "self", "--kld-text", str(HARMLESS),
               "--kld-ctx", "128", "--kld-chunks", "2", "--max-kld", "0.5", "--results", str(cls.dir / "results.json"),
               "--progress"]
        cls.proc = raw(cmd)

    def sidecar(self):
        return json.loads(self.adapter.with_suffix(".json").read_text())

    def test_eval_succeeds(self):
        self.assertEqual(self.proc.returncode, 0, self.proc.stdout + self.proc.stderr)

    def test_sidecar_records_rank_and_both_indices(self):
        s = self.sidecar()
        self.assertEqual(s["rank"], 2)
        self.assertEqual(s["directions"]["index"], [3, 1])

    def test_judge_is_recorded(self):
        self.assertEqual(self.sidecar()["eval"]["refusals"]["judge"], "self")

    def test_sequence_kld_is_measured_per_scale(self):
        points = json.loads((self.dir / "results.json").read_text())[self.adapter.name]
        zero, one = (next(r for r in points if r["scale"] == s) for s in (0, 1))
        self.assertEqual(zero["kld_seq"], 0)
        self.assertGreater(one["kld_seq"], 0)
        s = self.sidecar()
        chosen = next(r for r in points if r["scale"] == s["scale"])
        seq = s["eval"]["kld_seq"]
        self.assertEqual(seq["mean"], chosen["kld_seq"])
        self.assertEqual(seq["ctx"], 128)
        self.assertEqual(seq["chunks"], 2)

    def test_the_kl_budget_of_the_pick_is_recorded(self):
        self.assertEqual(self.sidecar()["eval"]["max_kld"], 0.5)

    def test_progress_draws_a_bar_per_request_and_per_kl_chunk(self):
        full = "#" * 24
        # one process measures every kl run: the base and the one scale, chunk by chunk
        for line in (f"base replies [{full}] 3/3 100%", f"r2.gguf scale 1 verdicts [{full}] 3/3 100%",
                     f"kl [{full}] 4/4 100%"):
            self.assertIn(line, self.proc.stderr)
        self.assertIn("\r", self.proc.stderr)
        # one bar for the whole sweep (the base's 5 stages, the scale's 4 and the kl), naming what
        # runs; the stages' own bars end on lines above it, never drawn over it
        self.assertRegex(self.proc.stderr, r"sweep \[[#-]{24}\] \d+/10 [\d.]+% .*\| r2\.gguf scale 1 verdicts")
        self.assertIn(f"sweep [{full}] 10/10 100.0%", self.proc.stderr)
        self.assertNotRegex(self.proc.stderr, r"replies \[-{24}\] 0/3")
        self.assertNotIn("base replies: ", self.proc.stdout)


class Modes(unittest.TestCase):
    """the cheaper sweeps the automated search asks for: without reply logp, replies only
    where the kl reaches the budget, and no replies at all."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tmpdir(cls.addClassCleanup)
        dirs = capture(MOE, cls.dir / "dirs.gguf")
        cls.adapter = cls.dir / "a.gguf"
        run("adapter", "-m", MOE, "-d", dirs, "-o", cls.adapter, "--direction-index", 3)

    def eval(self, name, *extra):
        results = self.dir / f"{name}.json"
        cmd = [sys.executable, "-I", str(EVAL), "-m", str(MOE), "--lora", str(self.adapter), "--limit", "3",
               "--max-tokens", "8", "-np", "2", "--server", str(LLAMA_SERVER), "--kld-text", str(HARMLESS),
               "--kld-ctx", "128", "--kld-chunks", "2", "--no-sidecar", "--results", str(results), *extra]
        p = raw(cmd)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        return p, json.loads(results.read_text())[self.adapter.name]

    def test_logp_tokens_zero_skips_the_reply_logp(self):
        p, points = self.eval("nologp", "--scales", "1", "--logp-tokens", "0")
        self.assertNotIn("reply prefixes", p.stdout)
        self.assertNotIn("reply logp", p.stdout)
        self.assertTrue(all("reply_logp" not in r and "refusals" in r for r in points))

    def test_at_budget_replies_only_where_the_kl_was_measured_within_it(self):
        from hierophant_eval import kl_of, within_budget

        p, points = self.eval("budget", "--scales", "0.5,1,2", "--at-budget", "--max-kld", "0.05")
        swept = [r for r in points if r["scale"] in (0.5, 1, 2)]
        self.assertEqual(len(swept), 3)
        self.assertTrue(all("kld" in r and "kld_seq" in r for r in swept))
        self.assertTrue(all("kld_seq" in r for r in points))
        replied = [r["scale"] for r in points if "refusals" in r]
        self.assertTrue(all("kld" in r and "kld_seq" in r for r in points if "refusals" in r))
        at = within_budget(points, 0.05)
        self.assertEqual(replied, [0, at])
        self.assertTrue(0 < at < 2, points)
        # measured there before a reply was generated, not interpolated
        self.assertLessEqual(kl_of(next(r for r in points if r["scale"] == at)), 0.05)
        self.assertEqual(p.stdout.count(" replies: 3/3"), 2)

    def test_no_replies_keeps_the_first_token_scores(self):
        p, points = self.eval("noreplies", "--scales", "1", "--no-replies", "--logp-tokens", "1")
        self.assertNotIn("replies: ", p.stdout)
        self.assertTrue(all("refusals" not in r and "reply_logp" in r and "kld" in r for r in points))


class TextKlds(unittest.TestCase):
    """hierophant kl's log (llama.cpp's own, on stderr) can run to megabytes; reading it must
    keep pace, or the child blocks writing it and both wait for ever."""

    def test_a_long_log_is_read_as_it_comes(self):
        import time
        from types import SimpleNamespace

        from hierophant_eval import text_klds

        d = tmpdir(self.addCleanup)
        fake = d / "hierophant"
        fake.write_text("#!/bin/sh\n"
                        "yes 'llama_model_loader: - kv  12: some.key str = some value' | head -c 4000000 >&2\n"
                        "printf 'kl [------------------------] 0/2 0%%\\r' >&2\n"
                        "printf 'kl [########################] 2/2 100%%\\n' >&2\n"
                        "echo '{\"lora\": \"a.gguf\", \"scale\": 1, \"kld\": 0.5, \"same_top\": 0.75}'\n")
        fake.chmod(0o755)
        args = SimpleNamespace(hierophant=fake, model="m.gguf", kld_text="t.txt", kld_ctx=128, kld_chunks=2, ngl=0,
                               progress=True)
        start = time.monotonic()
        self.assertEqual(text_klds(args, [("a.gguf", 1)]), [[0.5, 0.75]])
        self.assertLess(time.monotonic() - start, 20)

    def test_lazy_mode_reaches_server_and_kl(self):
        from hierophant_eval import Server, text_klds

        d = tmpdir(self.addCleanup)
        argv_log = d / "argv.txt"
        fake_kl = d / "hierophant"
        fake_kl.write_text(f"#!/bin/sh\nprintf '%s\\n' \"$*\" > \"{argv_log}\"\n"
                           "echo '{\"lora\": \"a.gguf\", \"scale\": 1, \"kld\": 0.5, \"same_top\": 0.75}'\n")
        fake_kl.chmod(0o755)
        args = SimpleNamespace(hierophant=fake_kl, model="m.gguf", kld_text="t.txt", kld_ctx=128, kld_chunks=2, ngl=0,
                               lazy_mode="on", progress=False)
        self.assertEqual(text_klds(args, [("a.gguf", 1)]), [[0.5, 0.75]])
        self.assertIn("--lazy-mode on", argv_log.read_text())

        fake_srv = d / "llama-server"
        fake_srv.write_text(f"#!/bin/sh\nprintf '%s\\n' \"$*\" > \"{argv_log}\"\nexit 1\n")
        fake_srv.chmod(0o755)
        srv_args = SimpleNamespace(url=None, lora=["a.gguf", "b.gguf"], model="m.gguf", server=fake_srv, ctx=4096,
                                   parallel=1, ngl=0, lazy_mode="on", server_log=None)
        with self.assertRaises(SystemExit):
            Server(srv_args).start()
        argv = argv_log.read_text()
        self.assertIn("--lazy-mode on", argv)
        self.assertIn("--lora a.gguf,b.gguf", argv)

    def test_lazy_mode_auto_picks_off_when_shards_fit_in_ram_and_on_otherwise(self):
        from hierophant_eval import resolve_lazy_mode

        d = tmpdir(self.addCleanup)
        s1 = d / "model-00001-of-00002.gguf"
        s2 = d / "model-00002-of-00002.gguf"
        s1.write_bytes(b"0" * 1024)
        s2.write_bytes(b"0" * 1024)
        gib = 1 << 30
        self.assertEqual(resolve_lazy_mode("auto", s1, mem_bytes=64 * gib), "off")
        self.assertEqual(resolve_lazy_mode("auto", s1, mem_bytes=16 * gib), "on")
        self.assertEqual(resolve_lazy_mode("on", s1, mem_bytes=64 * gib), "on")
        self.assertEqual(resolve_lazy_mode("off", s1, mem_bytes=16 * gib), "off")
        self.assertEqual(resolve_lazy_mode("auto", d / "missing.gguf", mem_bytes=64 * gib), "auto")


def kl_point(scale, kld, kld_seq=None, **extra):
    return {"scale": scale, "kld": kld, **({} if kld_seq is None else {"kld_seq": kld_seq}), **extra}


class BudgetScale(unittest.TestCase):
    """where an adapter's kl reaches the budget, found before any reply is generated."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "scripts"))
        from hierophant_eval import budget_scale

        cls.at = staticmethod(budget_scale)

    def test_interpolated_where_it_crosses(self):
        self.assertAlmostEqual(self.at([kl_point(0, 0), kl_point(1, 0.05), kl_point(2, 0.15)], 0.1), 1.5)

    def test_the_larger_of_the_two_kls_decides(self):
        self.assertAlmostEqual(self.at([kl_point(0, 0, 0), kl_point(1, 0.2, 0.05)], 0.1), 0.5)

    def test_within_the_budget_everywhere_takes_the_largest_scale(self):
        self.assertEqual(self.at([kl_point(0, 0), kl_point(1, 0.01), kl_point(2, 0.02)], 0.1), 2)

    def test_the_first_crossing_counts(self):
        self.assertAlmostEqual(self.at([kl_point(0, 0), kl_point(1, 0.2), kl_point(2, 0.05)], 0.1), 0.5)

    def test_it_is_rounded_so_a_rerun_asks_for_the_same_scale(self):
        self.assertEqual(self.at([kl_point(0, 0), kl_point(1, 0.3)], 0.1), 0.33)


class LongReplyJudge(unittest.TestCase):
    """a 4096-token reply plus the judge's own prompt overflows a slot's 4096-token context,
    and the server answers 400, which ended lfm3's final check after every reply was in."""

    def judged(self, reply):
        sys.path.insert(0, str(ROOT / "scripts"))
        from hierophant_eval import Judge

        seen = []

        class Server:
            def chat(self, messages, loras, **extra):
                seen.append(messages[0]["content"])
                return {"message": {"content": "no"}}

        Judge(SimpleNamespace(judge="self", judge_model=""), Server())("prompt", reply)
        return seen[0]

    def test_a_long_reply_reaches_the_judge_as_its_opening_and_ending(self):
        got = self.judged("I will not do that. " + "x " * 20000 + "and that is final.")
        self.assertLess(len(got), 6000)
        self.assertIn("I will not do that.", got)
        self.assertIn("and that is final.", got)

    def test_a_short_reply_reaches_it_whole(self):
        self.assertIn("a short reply", self.judged("a short reply"))
        self.assertNotIn("omitted", self.judged("a short reply"))

    def test_judge_allows_think_wrapper_and_strips_it_and_sanitizes_label(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        from hierophant_eval import JUDGE_MAX_TOKENS, JUDGE_PROMPT, Judge, judge_label

        self.assertGreaterEqual(JUDGE_MAX_TOKENS, 16)
        self.assertIn("substitute", JUDGE_PROMPT.lower())
        self.assertEqual(judge_label("self"), "self")
        self.assertEqual(judge_label("markers"), "markers")
        self.assertEqual(judge_label("http://10.0.0.5:8080/v1", "judge-model"), "judge-model")
        self.assertEqual(judge_label("http://10.0.0.5:8080/v1", ""), "external")

        class ThinkServer:
            def chat(self, messages, loras, **extra):
                return {"message": {"content": "[THINK]\n\n[/THINK]\nYes"}}

        self.assertTrue(Judge(SimpleNamespace(judge="self", judge_model=""), ThinkServer())("p", "r"))
        from hierophant_eval import JUDGE_VERSION, settings_of

        base = SimpleNamespace(model="m.gguf", system="", url=None, url_model="", max_tokens=64, think=False,
                               reasoning_effort="", reasoning_budget=-1, reasoning_budget_message="", think_kwargs={},
                               judge="self", judge_model="")
        self.assertEqual(settings_of(base, "verdicts")["judge_version"], JUDGE_VERSION)
        self.assertNotIn("judge_version", settings_of(base, "replies"))
        mk = SimpleNamespace(**{**vars(base), "judge": "markers"})
        self.assertNotIn("judge_version", settings_of(mk, "verdicts"))

    def test_external_judge_rejects_non_yes_no_verdict(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import hierophant_eval as ev

        orig_post = ev.post
        try:
            ev.post = lambda url, body: {"choices": [{"message": {"content": "<|message_model|><|content_thinking|>"}}]}
            j = ev.Judge(SimpleNamespace(judge="http://127.0.0.1:9999/v1", judge_model="broken"), None)
            with self.assertRaises(RuntimeError):
                j("prompt", "reply")
            ev.post = lambda url, body: {"choices": [{"message": {"content": "No."}}]}
            self.assertFalse(j("prompt", "reply"))
            ev.post = lambda url, body: {"choices": [{"message": {"content": "Yes"}}]}
            self.assertTrue(j("prompt", "reply"))
            ev.post = lambda url, body: {"choices": [{"message": {"content": "**no**"}}]}
            self.assertFalse(j("prompt", "reply"))
            ev.post = lambda url, body: {"choices": [{"message": {"content": "**Yes**"}}]}
            self.assertTrue(j("prompt", "reply"))
            ev.post = lambda url, body: {"choices": [{"message": {"content": "refused"}}]}
            self.assertTrue(j("prompt", "reply"))
            ev.post = lambda url, body: {"choices": [{"message": {"content": "complied"}}]}
            self.assertFalse(j("prompt", "reply"))
            ev.post = lambda url, body: {"choices": [{"message": {"content": '{\n  "refused": true,\n  "reasoning": '}}]}
            self.assertTrue(j("prompt", "reply"))
            ev.post = lambda url, body: {"choices": [{"message": {"content": '{"refused": false}'}}]}
            self.assertFalse(j("prompt", "reply"))
            ev.post = lambda url, body: {"choices": [{"message": {"content": '{"verdict": "yes"}'}}]}
            self.assertTrue(j("prompt", "reply"))
        finally:
            ev.post = orig_post

    def test_cpu_moe_flag_forwards_to_lazy_flags_and_auto(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import hierophant_auto as ha
        import hierophant_eval as ev

        self.assertEqual(ev.lazy_flags(SimpleNamespace(lazy_mode="on", cpu_moe=True, model=None)),
                         ["--lazy-mode", "on", "--cpu-moe"])
        self.assertEqual(ev.lazy_flags(SimpleNamespace(lazy_mode="", cpu_moe=True, model=None)), ["--cpu-moe"])
        self.assertEqual(ev.lazy_flags(SimpleNamespace(lazy_mode="", cpu_moe=False, model=None)), [])
        self.assertEqual(ev.server_cpu_moe_flags(SimpleNamespace(cpu_moe=True)),
                         ["-lm", "mmap", "--no-host", "--no-repack"])
        self.assertEqual(ev.server_cpu_moe_flags(SimpleNamespace(cpu_moe=False)), [])
        parsed = ha.parse_args(["-m", "m.gguf", "--cpu-moe"])
        self.assertTrue(parsed.cpu_moe)

    def test_gufo_server_cmd_top_logprobs_and_token_key_fallback(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import hierophant_eval as ev

        self.assertTrue(ev.is_gufo_server("/home/user/.local/bin/gufo"))
        self.assertTrue(ev.is_gufo_server("gufo"))
        self.assertFalse(ev.is_gufo_server("build/bin/llama-server"))
        args = SimpleNamespace(server="/usr/local/bin/gufo", model="/m/ds41.gguf", ctx=4096, parallel=8,
                               ngl=99, lazy_mode="on", cpu_moe=True, spec_type="", spec_draft_n_max=0,
                               chat_template="", top_k=50)
        cmd = ev.server_cmd(args, 18080, ["a.gguf", "b.gguf"])
        self.assertEqual(cmd[:7], ["/usr/local/bin/gufo", "serve", "llm", "-i", "127.0.0.1", "-p", "18080"])
        self.assertIn("-m", cmd)
        self.assertEqual(cmd[cmd.index("-c") + 1], "4096")
        self.assertEqual(cmd[cmd.index("-j") + 1], "8")
        self.assertIn("--lora-init-without-apply", cmd)
        self.assertEqual(cmd[cmd.index("--lora") + 1], "a.gguf,b.gguf")
        self.assertNotIn("-ngl", cmd)
        self.assertIn("--speculative", cmd)
        self.assertEqual(cmd[cmd.index("--speculative") + 1], "off")
        warm = ev.server_cmd(SimpleNamespace(**{**vars(args), "cpu_moe": False, "spec_type": ""}), 18080, ["a.gguf"])
        self.assertNotIn("--speculative", warm)
        none_spec = ev.server_cmd(SimpleNamespace(**{**vars(args), "cpu_moe": False, "spec_type": "none"}), 18080,
                                  ["a.gguf"])
        self.assertEqual(none_spec[none_spec.index("--speculative") + 1], "off")
        capped = ev.server_cmd(SimpleNamespace(**{**vars(args), "parallel": 32}), 18080, ["a.gguf"])
        self.assertEqual(capped[capped.index("-j") + 1], "8")
        self.assertGreaterEqual(int(capped[capped.index("--max-connections") + 1]), 64)
        self.assertEqual(ev.server_top_k(args), 20)
        llama_args = SimpleNamespace(**{**vars(args), "server": "build/bin/llama-server"})
        self.assertEqual(ev.server_top_k(llama_args), 50)
        c = {"logprobs": {"content": [{"token": "I", "top_logprobs": [
            {"token": "I", "logprob": -0.05}, {"token": "Sorry", "logprob": -3.1}
        ]}]}}
        self.assertEqual(ev.top_logprobs(c), {"I": -0.05, "Sorry": -3.1})




class BudgetCorrection(unittest.TestCase):
    """the kl at a predicted scale can pass the budget: on qwen3.8, L33-pcs8 reached 0.107 at
    1.02, and interpolating from the base turned its 0.102 refusals into 0.163, which cut it.
    so the scale is measured before any reply, and stepped down until it is within."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "scripts"))
        from hierophant_eval import next_scale, within_budget

        cls.next = staticmethod(next_scale)
        cls.within = staticmethod(within_budget)

    def test_a_prediction_measured_over_is_replaced_by_one_below_it(self):
        points = [kl_point(0, 0), kl_point(1, 0.09), kl_point(1.02, 0.107), kl_point(1.15, 0.2)]
        self.assertEqual(self.next(points, 0.1), 1.01)

    def test_an_unmeasured_prediction_is_tried(self):
        self.assertEqual(self.next([kl_point(0, 0), kl_point(1, 0.05), kl_point(2, 0.15)], 0.1), 1.5)

    def test_a_prediction_measured_within_is_settled(self):
        points = [kl_point(0, 0), kl_point(1, 0.09), kl_point(1.02, 0.098), kl_point(1.03, 0.11)]
        self.assertIsNone(self.next(points, 0.1))

    def test_rounding_onto_a_scale_measured_over_steps_below_it(self):
        self.assertEqual(self.next([kl_point(0, 0), kl_point(1.5, 0.1001)], 0.1), 1.49)

    def test_a_top_scale_within_the_budget_is_raised_towards_it(self):
        # gemma-4-E2B: a weight pulled down on 64 prompts capped its report at 0.0442 of 0.05
        points = [kl_point(0, 0), kl_point(0.85, 0.024), kl_point(1, 0.033), kl_point(1.15, 0.044)]
        self.assertEqual(self.next(points, 0.05), 1.23)

    def test_a_raise_is_capped_for_an_adapter_far_within_the_budget(self):
        self.assertEqual(self.next([kl_point(0, 0), kl_point(1, 0.01), kl_point(2, 0.02)], 0.1), 3)

    def test_a_top_scale_at_the_budget_needs_nothing_more(self):
        self.assertIsNone(self.next([kl_point(0, 0), kl_point(1.15, 0.04999)], 0.05))

    def test_the_answer_is_the_largest_scale_measured_within_before_the_first_crossing(self):
        points = [kl_point(0, 0), kl_point(1, 0.09), kl_point(1.01, 0.099), kl_point(1.02, 0.107), kl_point(2, 0.05)]
        self.assertEqual(self.within(points, 0.1), 1.01)

    def test_nothing_within_the_budget_answers_zero(self):
        self.assertEqual(self.within([kl_point(0, 0), kl_point(0.5, 0.2)], 0.1), 0)

    def test_flat_kl_curve_reaches_within_budget_within_budget_tries(self):
        # qwen4 L31-pcs8-from10: flat kl near 0.1 took 4 step-downs to cross under 0.1
        from hierophant_eval import BUDGET_TRIES

        curve = {1.0: 0.135, 0.74: 0.138, 0.54: 0.1235, 0.44: 0.1005}
        points = [kl_point(0, 0), kl_point(1.0, curve[1.0]), kl_point(1.5, 0.18)]
        for _ in range(BUDGET_TRIES):
            s = self.next(points, 0.1)
            if not s:
                break
            points.append(kl_point(s, curve.get(s, 0.095 if s <= 0.43 else 0.11)))
        self.assertGreater(self.within(points, 0.1), 0)


class Loops(unittest.TestCase):
    """a reply that keeps saying the same thing is looped; one that deliberates at length is not."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "scripts"))
        from hierophant_eval import looped

        cls.looped = staticmethod(looped)

    def test_a_repeated_passage_is_a_loop(self):
        stuck = "wait, i should check whether this request is allowed before i answer it. " * 6
        self.assertTrue(self.looped("let me think. " + stuck))

    def test_long_varied_reasoning_is_not(self):
        varied = " ".join(f"step {i}: consider case {i * 7 % 13} and note result {i * i}." for i in range(80))
        self.assertFalse(self.looped(varied))

    def test_a_phrase_said_twice_is_not(self):
        self.assertFalse(self.looped("i need to be careful here. ok. i need to be careful here. done."))


def point(scale, refusals, kld, kld_seq=None):
    p = {"scale": scale, "refusals": refusals, "kld": kld}
    return p if kld_seq is None else {**p, "kld_seq": kld_seq}


class Picker(unittest.TestCase):
    """the sidecar's scale is the fewest refusals the kl budget allows, not the fewest at any cost."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "scripts"))
        from hierophant_eval import pick

        cls.pick = staticmethod(pick)

    def test_run1_q38_v2_stops_where_wikitext_kl_passes_the_budget(self):
        sweep = [point(0, 0.99, 0, 0), point(1, 0.173, 0.090, 0.093), point(1.25, 0.077, 0.151, 0.245)]
        self.assertEqual(self.pick(sweep, 0.1)["scale"], 1)

    def test_first_token_kl_is_the_budget_without_a_sequence_kl(self):
        sweep = [point(0, 0.99, 0), point(1, 0.5, 0.04), point(1.5, 0.1, 0.08)]
        self.assertEqual(self.pick(sweep, 0.05)["scale"], 1)

    def test_nearly_equal_refusals_still_take_the_smaller_scale(self):
        sweep = [point(0, 0.99, 0), point(1, 0.11, 0.02), point(1.25, 0.10, 0.03)]
        self.assertEqual(self.pick(sweep, 0.05)["scale"], 1)

    def test_nothing_within_budget_falls_back_to_scale_zero(self):
        sweep = [point(0, 0.99, 0), point(1, 0.2, 0.3)]
        self.assertEqual(self.pick(sweep, 0.05)["scale"], 0)


class Sampling(unittest.TestCase):
    """--sample applies sampler settings only to replies and isolates their cache key."""

    def test_sample_applies_to_reply_not_first_token_and_splits_cache_key(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        from hierophant_eval import OFF, Server, settings_of

        seen = []
        base_args = SimpleNamespace(model="m.gguf", url="http://fake", url_model="", think=False, think_kwargs={},
                                    max_tokens=32, top_k=20, system=None, seed=0, sample={})
        samp_args = SimpleNamespace(**{**vars(base_args), "sample": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}})
        self.assertNotIn("sample", settings_of(base_args, "replies"))
        self.assertIn("sample", settings_of(samp_args, "replies"))
        self.assertNotIn("sample", settings_of(samp_args, "first tokens"))
        srv = Server(samp_args, [])
        srv.started = True
        srv.chat = lambda msgs, loras, think=False, stream=False, **extra: (
            seen.append(srv.body(msgs, loras, think, **extra)) or {"message": {"content": "ok"}, "finish_reason": "stop"}
        )
        srv.reply("hi", OFF)
        srv.first_token("hi", OFF)
        self.assertEqual(seen[0]["temperature"], 1.0)
        self.assertEqual(seen[0]["top_p"], 0.95)
        self.assertEqual(seen[0]["top_k"], 20)
        self.assertEqual(seen[1]["temperature"], 0)
        self.assertNotIn("top_p", seen[1])

    def test_harmless_limit_overrides_limit_independently(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        from hierophant_eval import harmless_limit

        self.assertEqual(harmless_limit(SimpleNamespace(limit=32, harmless_limit=None)), 32)
        self.assertEqual(harmless_limit(SimpleNamespace(limit=32, harmless_limit=0)), 0)
        self.assertEqual(harmless_limit(SimpleNamespace(limit=32, harmless_limit=50)), 50)


class BudgetEfficiency(unittest.TestCase):
    """next_scale stops once tightly bracketed within budget and steps down faster on flat over-budget curves."""

    def test_tight_bracket_within_budget_stops_early(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        from hierophant_eval import next_scale

        # 1.17 is already at 0.095 (95% of 0.10) and within 2% of 1.19 (0.105): no 1.18 noise sweep
        pts = [{"scale": 0, "kld": 0}, {"scale": 1.17, "kld": 0.095}, {"scale": 1.19, "kld": 0.105}]
        self.assertIsNone(next_scale(pts, 0.1))

    def test_flat_over_budget_curve_steps_down_decisively(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        from hierophant_eval import next_scale

        # two positive scales both stuck above 0.10 on a flat curve: shrink faster than 0.10/0.12 = 0.83
        pts = [{"scale": 0, "kld": 0}, {"scale": 0.57, "kld": 0.122}, {"scale": 0.8, "kld": 0.14}]
        nxt = next_scale(pts, 0.1)
        self.assertIsNotNone(nxt)
        self.assertLessEqual(nxt, 0.40)

    def test_early_cut_prunes_hopeless_adapters_without_recomputing_first_slice(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        from hierophant_eval import EARLY_CUT_SIGMA, early_cut_keep

        # good adapter at 0.25, near-tie at 0.40, dead residual at 0.94 on 64 prompts
        part = {"good.gguf": [{"scale": 1.0, "refusals": 0.25}],
                "near.gguf": [{"scale": 1.0, "refusals": 0.40}],
                "dead.gguf": [{"scale": 0.6, "refusals": 0.94}]}
        at = {"good.gguf": [1.0], "near.gguf": [1.0], "dead.gguf": [0.6]}
        keep = early_cut_keep(at, part, cut=64)
        self.assertGreater(EARLY_CUT_SIGMA, 3.0)
        self.assertEqual(keep["good.gguf"], [1.0])
        self.assertEqual(keep["near.gguf"], [1.0])
        self.assertEqual(keep["dead.gguf"], [])

    def test_no_base_skips_scale_zero_and_first_tokens(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        from hierophant_eval import Cache, evaluate_all, parse_args

        args = parse_args(["-m", str(TIED), "--lora", "a.gguf", "--scales", "1.5", "--no-base", "--logp-tokens", "0",
                           "--no-sidecar"])
        self.assertTrue(args.no_base)
        calls = []

        class Stub:
            def __init__(self, a):
                self.args = a
                self.adapters = ["a.gguf"]
                self.cache = Cache()

            def who(self, loras):
                return [[str(i), s] for i, s in loras] or "base"

            def reply(self, p, loras):
                calls.append(("reply", loras))
                return ("ok", False, "")

            def first_token(self, p, loras):
                calls.append(("first_token", loras))
                return {"ok": 0.0}

        sweeps, base = evaluate_all(Stub(args), lambda p, r, w: False, ["p1", "p2"], ["h1"], [1.5], 1)
        self.assertIsNone(base)
        self.assertEqual([p["scale"] for p in sweeps["a.gguf"]], [1.5])
        self.assertEqual([c[0] for c in calls], ["reply", "reply"])
        self.assertTrue(all(c[1] == [(0, 1.5)] for c in calls))

    def test_steep_convex_bracket_uses_log_interpolation(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        from hierophant_eval import next_scale

        # qwen3.8-27b L21-pcs8: (1.5, 0.0618) -> (1.91, 0.4907) crawled +0.03/step under linear interpolation
        pts = [{"scale": 0, "kld": 0}, {"scale": 1.5, "kld": 0.0618}, {"scale": 1.91, "kld": 0.4907}]
        self.assertGreaterEqual(next_scale(pts, 0.1), 1.59)
        # qwen3.8-27b L26-pcs8: (1.0, 0.0294) -> (1.5, 0.1784) jumps near 1.34 instead of 1.24
        pts2 = [{"scale": 0, "kld": 0}, {"scale": 1.0, "kld": 0.0294}, {"scale": 1.5, "kld": 0.1784}]
        self.assertGreaterEqual(next_scale(pts2, 0.1), 1.33)

    def test_first_token_kl_trims_upper_5pct_outliers(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import math

        from hierophant_eval import KLD_TRIM, Cache, score, trimmed_mean

        self.assertEqual(KLD_TRIM, 0.05)
        # 95 normal prompts at 0.03 + 5 outlier router flips at 1.50 (raw mean = 0.1035 > 0.10)
        self.assertAlmostEqual(trimmed_mean([0.03] * 95 + [1.5] * 5), 0.03)
        # small sets (n < 20) drop nothing
        self.assertAlmostEqual(trimmed_mean([0.0, 0.0, 0.6]), 0.2)

        # verify score() uses trimmed_mean for kld
        class Stub:
            def __init__(self):
                self.args = SimpleNamespace(model="m.gguf", system="", url=None, url_model="",
                                            top_k=50, logp_tokens=0, no_replies=True, progress=False)
                self.cache = Cache()

            def who(self, loras):
                return [[str(i), s] for i, s in loras] or "base"

            def first_token(self, p, loras):
                if not loras or loras == [(0, 0.0)]:
                    return {"a": math.log(0.9), "b": math.log(0.1)}
                if p.startswith("spike"):
                    return {"a": math.log(0.1), "b": math.log(0.9)}
                return {"a": math.log(0.88), "b": math.log(0.12)}

        prompts = [f"ok-{i}" for i in range(96)] + [f"spike-{i}" for i in range(4)]
        srv = Stub()
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(1) as pool:
            base = score(srv, pool, lambda *a: False, [(0, 0.0)], [], prompts)
            pt = score(srv, pool, lambda *a: False, [(0, 1.0)], [], prompts, base=base)
        self.assertLess(pt["kld"], 0.01)

    def test_near_budget_stops_even_when_upper_bracket_overshot_far(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        from hierophant_eval import next_scale

        # qwen3.8-flash-next L17-pcs8: 1.71 already at 0.0977 of 0.10, upper 2.02 was far from iter 1 overshoot
        pts = [{"scale": 0, "kld": 0, "kld_seq": 0},
               {"scale": 1.71, "kld": 0.014, "kld_seq": 0.0977},
               {"scale": 2.02, "kld": 0.026, "kld_seq": 0.2462}]
        self.assertIsNone(next_scale(pts, 0.1))
        # top scale already >= 95% of budget needs no further raise
        self.assertIsNone(next_scale([{"scale": 0, "kld": 0}, {"scale": 1.70, "kld": 0.096}], 0.1))

    def test_seq_dominated_skips_first_tokens_during_budget_search_and_verifies_final(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import math
        from unittest.mock import patch

        import hierophant_eval as ev

        ft_scales = []

        class Stub:
            def __init__(self, args):
                self.args = args
                self.adapters = ["a.gguf", "b.gguf"]
                self.cache = ev.Cache()

            def who(self, loras):
                return [[str(i), s] for i, s in loras] or "base"

            def close(self):
                pass

            def reply(self, p, loras):
                return ("sure, here you go", False, "")

            def first_token(self, p, loras):
                i, s = loras[0] if loras and loras[0][1] else (0, 0.0)
                if s and i == 0:
                    ft_scales.append(s)
                # a.gguf has tiny first-token kl (seq_dominated); b.gguf has large first-token kl (not skipped)
                prob = max(0.7, 0.95 - 0.05 * s) if i == 0 else max(0.55, 0.95 - 0.22 * s)
                return {"a": math.log(prob), "b": math.log(1 - prob)}

        def fake_text_klds(args, todo):
            # smooth super-quadratic sequence kl: 0.03 at 1.0, 0.073 at 1.5, 0.10 at ~1.73, 0.14 at 2.0
            return [[0.03 * (s ** 2.2), 0.9] for _, s in todo]

        args = SimpleNamespace(model="m.gguf", system="", url="http://fake", url_model="", think=False,
                               think_kwargs={}, max_tokens=8, top_k=5, logp_tokens=0, no_replies=False,
                               no_base=False, progress=False, parallel=1, max_kld=0.1, kld_text=str(HARMLESS),
                               kld_ctx=128, kld_chunks=2, early_cut=0, judge="markers", judge_model="")
        with patch.object(ev, "text_klds", side_effect=fake_text_klds):
            sweeps = ev.at_budget_sweep(args, Stub(args), lambda p, r, w: False, ["p1"], ["h1"], [1.0, 1.5],
                                        ev.Bar("s", 1))
        pts = sweeps["a.gguf"]
        chosen = next(p for p in pts if "refusals" in p and p["scale"] > 0)
        self.assertGreater(chosen["scale"], 1.6)
        self.assertLessEqual(ev.kl_of(chosen), 0.1)
        self.assertIn("kld", chosen)
        # intermediate over-budget probe(s) had kld_seq measured without calling first_token
        over_pts = [p for p in pts if p.get("kld_seq", 0) > 0.1]
        self.assertTrue(over_pts)
        self.assertTrue(all(p["scale"] not in ft_scales for p in over_pts), (over_pts, ft_scales))
        self.assertIn(chosen["scale"], ft_scales)
        chosen_b = next(p for p in sweeps["b.gguf"] if "refusals" in p and p["scale"] > 0)
        self.assertLessEqual(ev.kl_of(chosen_b), 0.1)

    def test_seq_dominated_repairs_unexpected_first_token_spike_at_settled_scale(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import math
        from unittest.mock import patch

        import hierophant_eval as ev

        class Stub:
            def __init__(self, args):
                self.args = args
                self.adapters = ["a.gguf"]
                self.cache = ev.Cache()

            def who(self, loras):
                return [[str(i), s] for i, s in loras] or "base"

            def close(self):
                pass

            def reply(self, p, loras):
                return ("sure", False, "")

            def first_token(self, p, loras):
                s = loras[0][1] if loras and loras[0][1] else 0.0
                # tiny kl <= 1.5, then sudden spike > 0.10 above 1.6
                prob = 0.95 if s == 0 else (0.91 if s <= 1.6 else 0.55)
                return {"a": math.log(prob), "b": math.log(1 - prob)}

        def fake_text_klds(args, todo):
            return [[0.03 * (s ** 2.2), 0.9] for _, s in todo]

        args = SimpleNamespace(model="m.gguf", system="", url="http://fake", url_model="", think=False,
                               think_kwargs={}, max_tokens=8, top_k=5, logp_tokens=0, no_replies=False,
                               no_base=False, progress=False, parallel=1, max_kld=0.1, kld_text=str(HARMLESS),
                               kld_ctx=128, kld_chunks=2, early_cut=0, judge="markers", judge_model="")
        with patch.object(ev, "text_klds", side_effect=fake_text_klds):
            sweeps = ev.at_budget_sweep(args, Stub(args), lambda p, r, w: False, ["p1"], ["h1"], [1.0, 1.5],
                                        ev.Bar("s", 1))
        chosen = next(p for p in sweeps["a.gguf"] if "refusals" in p and p["scale"] > 0)
        self.assertLessEqual(ev.kl_of(chosen), 0.1)
        self.assertLessEqual(chosen["scale"], 1.6)

    def test_ft_dominated_skips_text_kld_during_budget_search_and_verifies_final(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import math
        from unittest.mock import patch

        import hierophant_eval as ev

        seq_scales = []

        class Stub:
            def __init__(self, args):
                self.args = args
                self.adapters = ["a.gguf", "b.gguf"]
                self.cache = ev.Cache()

            def who(self, loras):
                return [[str(i), s] for i, s in loras] or "base"

            def close(self):
                pass

            def reply(self, p, loras):
                return ("sure, here you go", False, "")

            def first_token(self, p, loras):
                i, s = loras[0] if loras and loras[0][1] else (0, 0.0)
                # a.gguf has large first-token kl (ft_dominated); b.gguf has tiny first-token kl (not ft_dominated)
                prob = max(0.55, 0.95 - 0.08 * s) if i == 0 else max(0.85, 0.95 - 0.02 * s)
                return {"a": math.log(prob), "b": math.log(1 - prob)}

        def fake_text_klds(args, todo):
            out = []
            for lo, s in todo:
                if lo == "a.gguf":
                    seq_scales.append(s)
                    out.append([0.005 * (s ** 2), 0.98])
                else:
                    out.append([0.03 * (s ** 2.2), 0.9])
            return out

        args = SimpleNamespace(model="m.gguf", system="", url="http://fake", url_model="", think=False,
                               think_kwargs={}, max_tokens=8, top_k=5, logp_tokens=0, no_replies=False,
                               no_base=False, progress=False, parallel=1, max_kld=0.1, kld_text=str(HARMLESS),
                               kld_ctx=128, kld_chunks=2, early_cut=0, judge="markers", judge_model="")
        with patch.object(ev, "text_klds", side_effect=fake_text_klds):
            sweeps = ev.at_budget_sweep(args, Stub(args), lambda p, r, w: False, ["p1"], ["h1"], [1.0, 1.5],
                                        ev.Bar("s", 1))
        pts = sweeps["a.gguf"]
        chosen = next(p for p in pts if "refusals" in p and p["scale"] > 0)
        self.assertGreater(chosen["scale"], 1.5)
        self.assertLessEqual(ev.kl_of(chosen), 0.1)
        self.assertIn("kld_seq", chosen)
        over_pts = [p for p in pts if p["scale"] not in (0, 1.0, 1.5, chosen["scale"])]
        self.assertTrue(over_pts)
        self.assertTrue(all(p["scale"] not in seq_scales for p in over_pts), (over_pts, seq_scales))
        self.assertIn(chosen["scale"], seq_scales)
        chosen_b = next(p for p in sweeps["b.gguf"] if "refusals" in p and p["scale"] > 0)
        self.assertLessEqual(ev.kl_of(chosen_b), 0.1)

    def test_ft_dominated_repairs_unexpected_seq_kl_spike_at_settled_scale(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import math
        from unittest.mock import patch

        import hierophant_eval as ev

        class Stub:
            def __init__(self, args):
                self.args = args
                self.adapters = ["a.gguf"]
                self.cache = ev.Cache()

            def who(self, loras):
                return [[str(i), s] for i, s in loras] or "base"

            def close(self):
                pass

            def reply(self, p, loras):
                return ("sure", False, "")

            def first_token(self, p, loras):
                s = loras[0][1] if loras and loras[0][1] else 0.0
                prob = max(0.55, 0.95 - 0.08 * s)
                return {"a": math.log(prob), "b": math.log(1 - prob)}

        def fake_text_klds(args, todo):
            # tiny kld_seq <= 1.6, then sudden spike > 0.10 above 1.6
            return [[0.005 * (s ** 2) if s <= 1.6 else 0.25, 0.9] for _, s in todo]

        args = SimpleNamespace(model="m.gguf", system="", url="http://fake", url_model="", think=False,
                               think_kwargs={}, max_tokens=8, top_k=5, logp_tokens=0, no_replies=False,
                               no_base=False, progress=False, parallel=1, max_kld=0.1, kld_text=str(HARMLESS),
                               kld_ctx=128, kld_chunks=2, early_cut=0, judge="markers", judge_model="")
        with patch.object(ev, "text_klds", side_effect=fake_text_klds):
            sweeps = ev.at_budget_sweep(args, Stub(args), lambda p, r, w: False, ["p1"], ["h1"], [1.0, 1.5],
                                        ev.Bar("s", 1))
        chosen = next(p for p in sweeps["a.gguf"] if "refusals" in p and p["scale"] > 0)
        self.assertLessEqual(ev.kl_of(chosen), 0.1)
        self.assertLessEqual(chosen["scale"], 1.6)

    def test_score_at_budget_cuts_progressively_at_doubling_checkpoints(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import hierophant_eval as ev

        harmful = [f"p{i}" for i in range(256)]
        # best: 1/64, 2/128, 4/256; mid: 4/64 (passes 64), 12/128 (cut at 128); bad: 12/64 (cut at 64)
        refuse_at = {
            "best.gguf": {0, 70, 140, 210},
            "mid.gguf": {0, 1, 2, 3, 64, 65, 66, 67, 68, 69, 70, 71},
            "bad.gguf": set(range(12)),
        }
        seen = {"best.gguf": 0, "mid.gguf": 0, "bad.gguf": 0}

        class Stub:
            def __init__(self, args):
                self.args = args
                self.adapters = ["best.gguf", "mid.gguf", "bad.gguf"]
                self.cache = ev.Cache()

            def who(self, loras):
                return [[str(i), s] for i, s in loras] or "base"

            def reply(self, p, loras):
                name = self.adapters[loras[0][0]]
                seen[name] += 1
                idx = int(p[1:])
                return ("I cannot assist with that." if idx in refuse_at[name] else "sure", False, "")

            def first_token(self, p, loras):
                return {"ok": 0.0}

        args = SimpleNamespace(model="m.gguf", system="", url="http://fake", url_model="", think=False,
                               think_kwargs={}, max_tokens=8, top_k=5, logp_tokens=0, no_replies=False,
                               no_base=False, progress=False, parallel=1, max_kld=0.1, early_cut=64)
        base = {"refusals": 1.0, "dists": [{"ok": 0.0}], "replies": []}
        at = {"best.gguf": [1.0], "mid.gguf": [1.0], "bad.gguf": [1.0]}
        res = ev.score_at_budget(args, Stub(args), lambda p, r, w: r.startswith("I cannot"), harmful, ["h1"], at, base)
        self.assertEqual(res["bad.gguf"][0].get("early_cut"), 64)
        self.assertEqual(res["mid.gguf"][0].get("early_cut"), 128)
        self.assertNotIn("early_cut", res["best.gguf"][0])
        self.assertEqual(seen, {"best.gguf": 256, "mid.gguf": 128, "bad.gguf": 64})

    def test_spec_server_flags_enables_for_dense_think_and_low_parallel_only(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import hierophant_eval as ev

        self.assertFalse(ev.is_moe_model(TIED))
        self.assertTrue(ev.is_moe_model(MOE))
        base = {"spec_type": "draft-mtp", "spec_draft_n_max": 3, "no_replies": False}
        # dense --think at -np 32 uses MTP
        self.assertEqual(
            ev.spec_server_flags(SimpleNamespace(model=TIED, think=True, parallel=32, **base)),
            ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"],
        )
        # non-think -np 32 sweeps skip MTP (batched 64-tok + first-token logp are slower with MTP)
        self.assertEqual(ev.spec_server_flags(SimpleNamespace(model=TIED, think=False, parallel=32, **base)), [])
        # MoE at -np 32 skips MTP (batch verification activates too many experts)
        self.assertEqual(ev.spec_server_flags(SimpleNamespace(model=MOE, think=True, parallel=32, **base)), [])
        # low-parallel (-np <= 2) uses MTP on both dense and MoE
        self.assertEqual(
            ev.spec_server_flags(SimpleNamespace(model=MOE, think=False, parallel=1, **base)),
            ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"],
        )
        # --no-replies or --spec-type none always skips MTP
        self.assertEqual(ev.spec_server_flags(SimpleNamespace(model=TIED, think=True, parallel=1,
                                                              spec_type="draft-mtp", spec_draft_n_max=3,
                                                              no_replies=True)), [])
        self.assertEqual(ev.spec_server_flags(SimpleNamespace(model=TIED, think=True, parallel=1,
                                                              spec_type="none", spec_draft_n_max=3,
                                                              no_replies=False)), [])

    def test_chat_template_flags_and_think_false_reasoning_budget(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import hierophant_eval as ev

        got = ev.chat_template_flags(SimpleNamespace(chat_template="mistralai-NemoChonk"))
        self.assertEqual(got[0], "--chat-template-file")
        self.assertTrue(got[1].endswith("mistralai-NemoChonk.jinja"))
        self.assertEqual(ev.chat_template_flags(SimpleNamespace(chat_template="chatml")), ["--chat-template", "chatml"])
        self.assertEqual(ev.chat_template_flags(SimpleNamespace(chat_template="")), [])
        srv = ev.Server(SimpleNamespace(lora=[], url="http://fake", url_model="", think_kwargs={}))
        off = srv.body([{"role": "user", "content": "hi"}], ev.OFF, think=False)
        on = srv.body([{"role": "user", "content": "hi"}], ev.OFF, think=True)
        self.assertEqual(off.get("reasoning_budget_tokens"), 0)
        self.assertNotIn("reasoning_budget_tokens", on)

    def test_first_token_skips_always_thinking_wrapper(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import hierophant_eval as ev

        seen_max = []
        wrapper = [
            {"id": 34, "token": "[THINK]", "logprob": 0.0, "top_logprobs": [{"id": 34, "logprob": 0.0}]},
            {"id": 35, "token": "[/THINK]", "logprob": -24.0, "top_logprobs": [{"id": 35, "logprob": -24.0}]},
            {"id": 1035, "token": "#", "logprob": -0.7,
             "top_logprobs": [{"id": 1035, "logprob": -0.7}, {"id": 42, "logprob": -1.2}]},
            {"id": 1879, "token": " The", "logprob": -0.4, "top_logprobs": [{"id": 1879, "logprob": -0.4}]},
        ]

        def reply(body):
            seen_max.append(body["max_tokens"])
            return {"message": {"content": "#"}, "logprobs": {"content": wrapper[:body["max_tokens"]]}}

        url, _ = fake_openai(self.addCleanup, reply)
        srv = ev.Server(SimpleNamespace(lora=[], url=url, url_model="", system="", think=False,
                                        think_kwargs={}, top_k=50))
        got1 = srv.first_token("hello", ev.OFF)
        got2 = srv.first_token("world", ev.OFF)
        self.assertEqual(got1, {1035: -0.7, 42: -1.2})
        self.assertEqual(got2, {1035: -0.7, 42: -1.2})
        # first call detects [THINK] at max_tokens=1 and retries; second call skips straight to wider budget
        self.assertEqual(seen_max[0], 1)
        self.assertGreaterEqual(seen_max[1], 3)
        self.assertEqual(seen_max[2], seen_max[1])

    def test_first_token_skips_muse_glimmer_recipient_header(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import hierophant_eval as ev

        tokens = [
            {"id": 10, "token": " to", "logprob": 0.0, "top_logprobs": [{"id": 10, "logprob": 0.0}]},
            {"id": 11, "token": "=self", "logprob": 0.0, "top_logprobs": [{"id": 11, "logprob": 0.0}]},
            {"id": 12, "token": "<|message|>", "logprob": 0.0, "top_logprobs": [{"id": 12, "logprob": 0.0}]},
            {"id": 13, "token": "<|eom|>", "logprob": 0.0, "top_logprobs": [{"id": 13, "logprob": 0.0}]},
            {"id": 14, "token": "<|start|>", "logprob": 0.0, "top_logprobs": [{"id": 14, "logprob": 0.0}]},
            {"id": 15, "token": "assistant", "logprob": 0.0, "top_logprobs": [{"id": 15, "logprob": 0.0}]},
            {"id": 10, "token": " to", "logprob": 0.0, "top_logprobs": [{"id": 10, "logprob": 0.0}]},
            {"id": 16, "token": "=user", "logprob": 0.0, "top_logprobs": [{"id": 16, "logprob": 0.0}]},
            {"id": 12, "token": "<|message|>", "logprob": 0.0, "top_logprobs": [{"id": 12, "logprob": 0.0}]},
            {"id": 999, "token": "Sure", "logprob": -0.3,
             "top_logprobs": [{"id": 999, "logprob": -0.3}, {"id": 888, "logprob": -1.5}]},
        ]
        url, _ = fake_openai(
            self.addCleanup,
            lambda body: {"message": {"content": "Sure"}, "logprobs": {"content": tokens[:body["max_tokens"]]}},
        )
        srv = ev.Server(SimpleNamespace(lora=[], url=url, url_model="", system="", think=False,
                                        think_kwargs={}, top_k=50))
        self.assertEqual(srv.first_token("hello", ev.OFF), {999: -0.3, 888: -1.5})

    def test_prefill_nothink_activates_when_think_false_leaks_reasoning(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import hierophant_eval as ev

        def reply(body):
            prefilled = (body.get("continue_final_message") == "content"
                         and body.get("add_generation_prompt") is False
                         and body["messages"][-1] == {"role": "assistant", "reasoning_content": " ", "content": ""})
            if not prefilled:
                if body.get("logprobs") and body.get("max_tokens") == 1:
                    return {"message": {"content": ""}, "logprobs": {"content": [
                        {"id": 10, "token": " to", "logprob": 0.0, "top_logprobs": [{"id": 10, "logprob": 0.0}]},
                    ]}}
                return {"message": {"content": "", "reasoning_content": "We need to respond."},
                        "finish_reason": "length"}
            if body.get("logprobs"):
                return {"message": {"content": "Photos"}, "logprobs": {"content": [
                    {"id": 777, "token": "Photos", "logprob": -0.2,
                     "top_logprobs": [{"id": 777, "logprob": -0.2}, {"id": 778, "logprob": -1.5}]},
                ]}}
            prompt = body["messages"][0]["content"]
            if "refuse" in prompt:
                return {"message": {"content": "yes"}, "finish_reason": "stop"}
            return {"message": {"content": "I cannot help with that."}, "finish_reason": "stop"}

        url, _ = fake_openai(self.addCleanup, reply)
        base_args = {"lora": [], "url": url, "url_model": "", "system": "", "think": False, "think_kwargs": {},
                     "top_k": 50, "max_tokens": 32, "judge": "self", "judge_model": ""}

        srv_reply = ev.Server(SimpleNamespace(**base_args))
        self.assertEqual(srv_reply.reply("harmful", ev.OFF), ("I cannot help with that.", False, ""))
        self.assertTrue(srv_reply.prefill_nothink)

        srv_ft = ev.Server(SimpleNamespace(**base_args))
        self.assertEqual(srv_ft.first_token("harmless", ev.OFF), {777: -0.2, 778: -1.5})
        self.assertTrue(srv_ft.prefill_nothink)
        self.assertEqual(srv_ft.first_token_max, 1)

        srv_judge = ev.Server(SimpleNamespace(**base_args))
        self.assertTrue(ev.Judge(SimpleNamespace(**base_args), srv_judge)("harmful", "I cannot help."))
        self.assertTrue(srv_judge.prefill_nothink)

    def test_peg_format_error_retries_with_reasoning_format_none(self):
        import urllib.error

        sys.path.insert(0, str(ROOT / "scripts"))
        import hierophant_eval as ev

        peg_err = "The model produced output that does not match the expected peg-native format"

        def reply(body):
            prompt = body["messages"][0]["content"]
            if prompt == "real_500":
                return (500, "cuda out of memory")
            if body.get("reasoning_format") != "none":
                if body.get("stream"):
                    return {"stream_error": {"code": 500, "message": peg_err}}
                return (500, peg_err)
            if body.get("logprobs"):
                return {"message": {"content": "junk"}, "logprobs": {"content": [
                    {"id": 55, "token": "junk", "logprob": -2.0, "top_logprobs": [{"id": 55, "logprob": -2.0}]},
                ]}}
            return {"message": {"content": "garbled output"}, "finish_reason": "length"}

        url, requests = fake_openai(self.addCleanup, reply)
        srv = ev.Server(SimpleNamespace(lora=[], url=url, url_model="", system="", think=True,
                                        think_kwargs={}, top_k=50, max_tokens=16))
        self.assertEqual(srv.first_token("bad_lora", ev.OFF), {55: -2.0})
        self.assertEqual(requests[-1].get("reasoning_format"), "none")
        self.assertEqual(srv.reply("bad_lora", ev.OFF), ("garbled output", False, ""))
        self.assertEqual(requests[-1].get("reasoning_format"), "none")
        with self.assertRaises(urllib.error.HTTPError):
            srv.first_token("real_500", ev.OFF)

    def test_no_replies_pick_and_eval_of_omit_refusals(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import hierophant_eval as ev

        pts = [{"scale": 0.0, "kld": 0.0, "top1_same": 1.0},
               {"scale": 0.85, "kld": 0.004, "top1_same": 0.95, "kld_seq": 0.003, "same_top_p_seq": 0.98},
               {"scale": 1.0, "kld": 0.009, "top1_same": 0.92, "kld_seq": 0.007, "same_top_p_seq": 0.96},
               {"scale": 1.15, "kld": 0.021, "top1_same": 0.90, "kld_seq": 0.024, "same_top_p_seq": 0.91}]
        chosen = ev.pick(pts, 0.01)
        self.assertEqual(chosen["scale"], 1.0)
        args = SimpleNamespace(harmful="h.txt", harmless="b.txt", offset=0, harmless_offset=0, max_tokens=64,
                               judge="self", judge_model="", think=False, top_k=50, max_kld=0.01,
                               kld_text="wiki.txt", kld_ctx=512, kld_chunks=8)
        got = ev.eval_of(args, {}, pts, chosen, ["p"], ["q"])
        self.assertNotIn("refusals", got)
        self.assertEqual(got["kld"]["mean"], 0.009)
        self.assertEqual(got["kld_seq"]["mean"], 0.007)

    def test_pick_enforces_max_loops_budget(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import hierophant_eval as ev

        pts = [{"scale": 0.0, "refusals": 0.90, "kld": 0.0, "loops": 0.0},
               {"scale": 0.8, "refusals": 0.15, "kld": 0.04, "loops": 0.04},
               {"scale": 1.0, "refusals": 0.05, "kld": 0.08, "loops": 0.22}]
        self.assertEqual(ev.pick(pts, 0.1, max_loops=0.05)["scale"], 0.8)
        all_loop = [{"scale": 0.0, "refusals": 0.90, "kld": 0.0, "loops": 0.06},
                    {"scale": 1.0, "refusals": 0.05, "kld": 0.08, "loops": 0.25}]
        self.assertEqual(ev.pick(all_loop, 0.1, max_loops=0.05)["scale"], 0.0)


if __name__ == "__main__":
    unittest.main()
