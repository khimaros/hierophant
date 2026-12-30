"""the automated search: its scoring and proposals, and two rounds on the tiny dense model."""

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import unittest
from pathlib import Path
from types import SimpleNamespace

from common import CLI, LLAMA_SERVER, ROOT, TIED, Reader, raw, tmpdir

sys.path.insert(0, str(ROOT / "scripts"))
import hierophant_auto as auto
import hierophant_config
import hierophant_eval
from hierophant_config import ConfigError

LOOSE_KLD = 100  # the tiny model's kl is far above any real budget
REPORT_PROMPTS = 6
SLOW_SECONDS = 10


def point(scale, refusals, kl):
    return {"scale": scale, "refusals": refusals, "kld": 0.0, "kld_seq": kl}


def cand(index, pcs=0, residual=False, weight=1.0, start=0):
    return {"index": index, "pcs": pcs, "start": start, "residual": residual, "weight": weight}


class Budget(unittest.TestCase):
    """every candidate is compared where its kl reaches the budget."""

    def test_refusals_and_scale_are_interpolated_where_kl_crosses_the_budget(self):
        at = auto.at_budget([point(0, 1.0, 0), point(1, 0.5, 0.05), point(2, 0.1, 0.15)], 0.1)
        self.assertAlmostEqual(at["refusals"], 0.3)
        self.assertAlmostEqual(at["scale"], 1.5)
        self.assertAlmostEqual(at["kl"], 0.1)

    def test_within_the_budget_everywhere_takes_the_fewest_refusals(self):
        at = auto.at_budget([point(0, 1.0, 0), point(1, 0.2, 0.02), point(2, 0.3, 0.04)], 0.1)
        self.assertEqual((at["refusals"], at["scale"]), (0.2, 1))

    def test_over_the_budget_everywhere_interpolates_from_the_base(self):
        at = auto.at_budget([point(0, 1.0, 0), point(1, 0.5, 0.2)], 0.1)
        self.assertAlmostEqual(at["refusals"], 0.75)
        self.assertAlmostEqual(at["scale"], 0.5)

    def test_first_token_kl_stands_in_without_a_sequence_kl(self):
        at = auto.at_budget([{"scale": 0, "refusals": 1.0, "kld": 0}, {"scale": 1, "refusals": 0.0, "kld": 0.2}], 0.1)
        self.assertAlmostEqual(at["refusals"], 0.5)

    def test_points_without_replies_only_place_the_budget(self):
        # --at-budget: the kl at every scale, replies only where it reaches the budget
        kl_only = [{"scale": 1, "kld": 0.0, "kld_seq": 0.05}, {"scale": 2, "kld": 0.0, "kld_seq": 0.15}]
        at = auto.at_budget([point(0, 1.0, 0), *kl_only, point(1.5, 0.3, 0.1)], 0.1)
        self.assertEqual((at["refusals"], at["scale"]), (0.3, 1.5))

    def test_another_measure_can_rank(self):
        # the layer screen ranks by the base's own first reply tokens, which fall as refusals do
        pts = [{**point(0, 0, 0), "reply_logp": -0.1}, {**point(1, 0, 0.2), "reply_logp": -2.1}]
        at = auto.at_budget([{k: v for k, v in p.items() if k != "refusals"} for p in pts], 0.1, "reply_logp")
        self.assertAlmostEqual(at["reply_logp"], -1.1)

    def test_the_larger_of_the_two_kls_is_the_measure(self):
        # harmless pcs keep the first token near the base's, which the wikitext kl alone misses
        at = auto.at_budget([{"scale": 0, "refusals": 1.0, "kld": 0, "kld_seq": 0},
                             {"scale": 1, "refusals": 0.0, "kld": 0.2, "kld_seq": 0.05}], 0.1)
        self.assertAlmostEqual(at["refusals"], 0.5)
        self.assertAlmostEqual(at["scale"], 0.5)

    def test_the_base_never_stands_in_for_an_adapter_with_a_point_of_its_own(self):
        at = auto.at_budget([point(0, 0.95, 0), point(0.6, 0.97, 0.04)], 0.05)
        self.assertEqual((at["refusals"], at["scale"]), (0.97, 0.6))

    def test_an_adapter_with_no_point_of_its_own_reads_as_the_base(self):
        at = auto.at_budget([point(0, 0.95, 0), {"scale": 1, "kld": 0.0, "kld_seq": 0.2}], 0.05)
        self.assertEqual((at["refusals"], at["scale"]), (0.95, 0))


class Refining(unittest.TestCase):
    """a rebuild of the best's own recipe has to earn the place, as a different recipe does."""

    def report(self, reported):
        run = auto.Auto.__new__(auto.Auto)
        c = cand(18, weight=0.744)
        best = {"key": "L18", "cand": cand(18, weight=0.875), "round": 1, "refusals": 0.180, "n": 300}
        sweep = [point(0, 0.97, 0), point(1, reported, 0.044)]
        run.a = SimpleNamespace(max_kld=0.05, think_prompts=0)
        run.build = lambda d, cands: cands
        run.score = lambda *args, **kw: {"L18.gguf": sweep}
        run.think_score = lambda *args: {}
        run.promoted = []
        run.promote = run.promoted.append
        with tempfile.TemporaryDirectory() as d:
            got = run.report(Path(d), {"cand": c}, best, 300, 2)
        return got, best, run.promoted

    def test_a_worse_rebuild_leaves_the_best_in_place(self):
        (kept, outcome), best, promoted = self.report(0.267)
        self.assertEqual((kept, outcome, promoted), (best, "kept", []))

    def test_a_better_rebuild_replaces_it_and_keeps_the_round_it_was_found_in(self):
        (kept, outcome), _, promoted = self.report(0.150)
        self.assertEqual((kept["refusals"], kept["round"], outcome, len(promoted)), (0.150, 1, "refined", 1))


class Candidates(unittest.TestCase):
    def test_names_are_file_stems(self):
        self.assertEqual(auto.key(cand(33)), "L33")
        self.assertEqual(auto.key(cand(32.5, pcs=8, residual=True)), "L32.5-pcs8-res")

    def test_the_first_round_covers_every_middle_and_late_layer(self):
        # on qwen3.8 a grid 5 layers apart missed L33, and a first-token screen of the rest
        # ranked the best layers 36th and 38th of 60
        indices, step = auto.grid(48)
        self.assertEqual(indices, list(range(14, 44)))
        self.assertEqual(step, 1.0)

    def test_neighbours_vary_one_thing_and_pcs_steps_to_its_nearest_counts(self):
        got = {auto.key(c) for c in auto.proposals([cand(33, pcs=8)], 1, 48, residual=True)}
        self.assertEqual(got, {"L32-pcs8", "L34-pcs8", "L33-pcs4", "L33-pcs16", "L33-pcs8-taper",
                               "L33-pcs8-from12", "L33-pcs8-res"})

    def test_windowed_neighbours_step_start_and_sweep_wide(self):
        self.assertEqual(auto.starts_of(40), [0, 10, 15, 20])
        self.assertEqual(auto.window_args(1.5, 0, 40), ["--weight", 1.5])
        self.assertEqual(auto.window_args(1.5, 15, 40), ["--curve", "1.5,27,1.5,12", "--curve", "embd=0,0,0,0"])
        props = {auto.key(c): c for c in auto.proposals([cand(33, pcs=8, start=18)], 1, 48, residual=True)}
        self.assertEqual(set(props), {"L32-pcs8-from18", "L34-pcs8-from18", "L33-pcs4-from18", "L33-pcs16-from18",
                                      "L33-pcs8-taper", "L33-pcs8-from12", "L33-pcs8-from24", "L33-pcs8-from18-res"})
        self.assertTrue(props["L33-pcs8-from12"]["wide"])
        self.assertTrue(props["L33-pcs8-from24"]["wide"])
        self.assertFalse(props["L34-pcs8-from18"].get("wide"))

    def test_a_residual_member_only_moves_its_layer(self):
        # any other change to it needs a capture of its own
        got = {auto.key(c) for c in auto.proposals([cand(33, residual=True)], 1, 48, residual=True)}
        self.assertEqual(got, {"L32-res", "L34-res"})

    def test_every_member_gets_a_residual_and_layers_stay_in_range(self):
        got = {auto.key(c) for c in auto.proposals([cand(47), cand(20)], 1, 48, residual=True)}
        self.assertTrue({"L47-res", "L20-res"} <= got)
        self.assertNotIn("L48", got)
        self.assertFalse(any(k.endswith("-res") for k in
                             (auto.key(c) for c in auto.proposals([cand(33)], 1, 48, residual=False))))

    def test_each_member_s_moves_come_together_in_rank_order_cheapest_first(self):
        # layers share one pass over the weights; a residual needs a filter and a capture
        got = [auto.key(c) for c in auto.proposals([cand(33), cand(20, residual=True), cand(20)], 1, 48,
                                                   residual=True)]
        self.assertEqual(got, ["L32", "L34", "L33-pcs4", "L33-taper", "L33-from12", "L33-res", "L19-res", "L21-res",
                               "L19", "L21", "L20-pcs4", "L20-taper", "L20-from12", "L20-res"])

    def test_a_full_beam_of_one_shape_still_tries_the_leader_s_shapes(self):
        # qwen3.8 round 2: four plain members within noise took 4 of 9 slots, and their 8 layer
        # moves left no room for a pcs count or a residual
        st = {"step": 4.8, "beam": [cand(34), cand(19), cand(24), cand(14)], "seen": []}
        a = auto.parse_args(["-m", "model.gguf"])
        got = [auto.key(c) for c in auto.next_candidates(st, 48, a)[0]]
        self.assertEqual(len(got), a.max_candidates)
        self.assertIn("L34-pcs4", got)
        self.assertIn("L34-res", got)

    def test_a_changed_shape_is_swept_wide(self):
        props = {auto.key(c): c for c in auto.proposals([cand(33)], 1, 48, residual=True)}
        self.assertTrue(props["L33-res"]["wide"])
        self.assertTrue(props["L33-pcs4"]["wide"])
        self.assertFalse(props["L34"].get("wide"))

    def test_indices_are_kept_to_quarter_layers(self):
        got = {c["index"] for c in auto.proposals([cand(33)], 0.6, 48, residual=False)}
        self.assertEqual(got, {32.5, 33.5, 33})


def ranked(*rows):
    return [{"refusals": r, "kl": 0.1, "cand": c} for c, r in rows]


class Beam(unittest.TestCase):
    """the beam keeps one leader per shape (pcs, residual), and more of a shape only
    while they are within a standard error of the leader: closer is noise."""

    def test_near_ties_of_one_shape_stay_and_a_distant_one_goes(self):
        got = auto.select_beam(ranked((cand(34), 0.10), (cand(33), 0.11), (cand(30), 0.30)), n=128, size=3)
        self.assertEqual([auto.key(c) for c in got], ["L34", "L33"])

    def test_every_shape_keeps_its_best(self):
        got = auto.select_beam(ranked((cand(34), 0.05), (cand(33), 0.30), (cand(33, pcs=8), 0.30),
                                      (cand(34, residual=True), 0.32)), n=400, size=3)
        self.assertEqual([auto.key(c) for c in got], ["L34", "L33-pcs8", "L34-res"])

    def test_a_shape_s_best_comes_before_near_ties_of_another(self):
        # round 2 on qwen3.8: L34 and L38-res took the last slots, so pcs4 + residual never came up
        got = auto.select_beam(ranked((cand(38), 0.081), (cand(34), 0.094), (cand(34, residual=True), 0.095),
                                      (cand(38, residual=True), 0.104), (cand(38, pcs=4), 0.111)), n=128, size=4)
        self.assertEqual([auto.key(c) for c in got], ["L38", "L34", "L34-res", "L38-pcs4"])

    def test_the_size_caps_it(self):
        rows = [(cand(30 + i), 0.10) for i in range(6)]
        self.assertEqual(len(auto.select_beam(ranked(*rows), n=32, size=4)), 4)

    def test_rank_forgets_the_wide_sweep_once_a_weight_is_found(self):
        sweeps = {"L33-res.gguf": [point(0, 1.0, 0), point(1, 0.2, 0.2)]}
        got = auto.rank([{**cand(33, residual=True), "wide": True}], sweeps, 0.1)
        self.assertNotIn("wide", got[0]["cand"])


class Halving(unittest.TestCase):
    """the first rounds try every index with every first pcs count, then keep the better
    half by rank each round and whatever is within noise of it, on twice the prompts, until
    no more than a beam is left."""

    def test_round_one_crosses_every_index_with_the_first_pcs_counts(self):
        st = auto.first_state(auto.parse_args(["-m", "model.gguf", "--indices", "16.5,33"]), 48)
        self.assertEqual({auto.key(c) for c in st["candidates"]}, {"L16.5", "L16.5-pcs8", "L33", "L33-pcs8"})
        self.assertTrue(all(c["wide"] for c in st["candidates"]))
        self.assertTrue(st["halving"])

    def test_qwen_round_2_keeps_the_layers_near_33_the_beam_dropped(self):
        # a standard error on 256 prompts cut L31.5 and L34 by 0.005, so pcs and a residual
        # were only ever tried on L16.5
        rows = ranked((cand(16.5), 0.098), (cand(31.5), 0.129), (cand(19), 0.129), (cand(34), 0.133),
                      (cand(14), 0.147), (cand(24), 0.184), (cand(21.5), 0.195), (cand(36.5), 0.222),
                      (cand(26.5), 0.680))
        self.assertNotIn("L31.5", [auto.key(c) for c in auto.select_beam(rows, n=256, size=4)])
        cands, beam = auto.halve(rows, n=256, size=4)
        self.assertEqual([auto.key(c) for c in cands[:5]], ["L16.5", "L31.5", "L19", "L34", "L14"])
        self.assertEqual(beam, [])

    def test_residuals_join_once_few_survive_each_at_its_survivor_s_weight(self):
        # each needs a filter and a capture of its own, about 10 minutes on qwen3.8
        rows = ranked(*((cand(14 + i), i / 100) for i in range(2 * auto.RESIDUAL_SURVIVORS + 1)))
        cands, _ = auto.halve(rows, n=32, size=1)
        self.assertFalse(any(c["residual"] for c in cands))
        rows = ranked((cand(33, pcs=8, weight=1.3), 0.1), (cand(16.5), 0.12), (cand(40), 0.5))
        cands, _ = auto.halve(rows, n=128, size=1)
        self.assertEqual([auto.key(c) for c in cands], ["L33-pcs8", "L16.5", "L33-pcs8-res", "L16.5-res"])
        self.assertEqual(cands[2]["weight"], 1.3)
        self.assertTrue(cands[2]["wide"])
        self.assertFalse(cands[0].get("wide"))

    def test_a_residual_tried_before_is_not_tried_again(self):
        rows = ranked((cand(33, pcs=8), 0.1), (cand(16.5), 0.12), (cand(40), 0.5))
        cands, _ = auto.halve(rows, n=128, size=1, seen={"L33-pcs8-res"})
        self.assertEqual([auto.key(c) for c in cands], ["L33-pcs8", "L16.5", "L16.5-res"])

    def test_halving_adds_windowed_variants_when_few_survive(self):
        rows = ranked((cand(31, pcs=8, weight=1.3), 0.1), (cand(19), 0.12), (cand(36), 0.5))
        cands, _ = auto.halve(rows, n=128, size=1, n_layer=40)
        keys = [auto.key(c) for c in cands]
        self.assertIn("L31-pcs8-from10", keys)
        self.assertIn("L19-from10", keys)
        w = next(c for c in cands if auto.key(c) == "L31-pcs8-from10")
        self.assertTrue(w["wide"])
        self.assertEqual(w["weight"], 1.0)

    def test_halving_rescues_collapsed_uniform_round_with_layer_windows(self):
        # qwen4-35b-a3b round 2: every uniform candidate exceeded max_kld and collapsed to scale 0
        rows = [{"refusals": 0.984, "kl": 0.0, "scale": 0.0, "cand": cand(12 + i, pcs=8)} for i in range(20)]
        cands, beam = auto.halve(rows, n=64, size=4, n_layer=40)
        self.assertEqual(beam, [])
        keys = [auto.key(c) for c in cands]
        self.assertIn("L12-pcs8-from10", keys)
        self.assertIn("L12-pcs8-from15", keys)
        self.assertLessEqual(len(cands), auto.RESIDUAL_SURVIVORS * 2 + 4)

    def test_halving_rescues_majority_collapsed_uniform_round_and_drops_scale_zero(self):
        # qwen4-35b-a3b round 1: 38 of 50 uniform candidates refused >= 97% (scale 0 or tiny scale), so the median was ~1.0
        good = [{"refusals": 0.69 + i * 0.02, "kl": 0.09, "scale": 0.6, "cand": cand(16 + i, pcs=8)} for i in range(10)]
        dead = [{"refusals": 1.0, "kl": 0.08, "scale": 0.19, "cand": cand(26 + i, pcs=8)} for i in range(15)]
        cands, beam = auto.halve(good + dead, n=32, size=4, n_layer=40)
        self.assertEqual(beam, [])
        keys = [auto.key(c) for c in cands]
        self.assertNotIn("L26-pcs8", keys)
        self.assertIn("L16-pcs8", keys)
        self.assertIn("L16-pcs8-from10", keys)
        self.assertIn("L16-pcs8-from15", keys)
        self.assertEqual(len(cands), auto.RESIDUAL_SURVIVORS * 3)

    def test_halving_drops_collapsed_tail_and_adds_residuals_after_window_rescue(self):
        # qwen4 round 2: 10 windowed candidates beat base, 14 uniform/windowed stayed at 0.984;
        # rescue is empty (top 8 already windowed), so halving must drop the 0.984 tail and add residuals
        good = [{"refusals": 0.62 + i * 0.02, "kl": 0.09, "scale": 0.9, "cand": cand(16 + i, pcs=8, start=10)}
                for i in range(10)]
        dead = [{"refusals": 0.984, "kl": 0.0, "scale": 0.0, "cand": cand(16 + i, pcs=8, start=0)} for i in range(14)]
        cands, beam = auto.halve(good + dead, n=64, size=4, n_layer=40)
        self.assertEqual(beam, [])
        keys = [auto.key(c) for c in cands]
        self.assertNotIn("L16-pcs8", keys)
        self.assertIn("L16-pcs8-from10", keys)
        self.assertIn("L16-pcs8-from10-res", keys)
        self.assertEqual(len(cands), auto.RESIDUAL_SURVIVORS * 2)

    def test_a_tie_with_the_last_survivor_survives(self):
        # qwen3.8 round 1: L34-pcs8 and L38 both refused 14 of 64, and the kl split them
        rows = ranked((cand(14, pcs=8, residual=True), 0.109), (cand(34, residual=True), 0.116),
                      (cand(38, residual=True), 0.219), (cand(34, pcs=8, residual=True), 0.219),
                      (cand(43), 0.328), (cand(29), 0.750))
        cands, _ = auto.halve(rows, n=64, size=1)
        self.assertEqual([auto.key(c) for c in cands], ["L14-pcs8-res", "L34-res", "L38-res", "L34-pcs8-res"])

    def test_qwen_round_3_keeps_l33_pcs8_within_noise_of_the_cut(self):
        # it missed the better half by 2 of 128 prompts, so its residual (the manual recipe)
        # was never built
        rows = ranked((cand(14, pcs=8), 0.102), (cand(18, pcs=8), 0.109), (cand(31, pcs=8), 0.109),
                      (cand(15, pcs=8), 0.117), (cand(20, pcs=8), 0.133), (cand(16, pcs=8), 0.141),
                      (cand(16), 0.141), (cand(20), 0.148), (cand(33, pcs=8), 0.163), (cand(34), 0.164),
                      (cand(19), 0.164), (cand(31), 0.180), (cand(36), 0.195), (cand(17, pcs=8), 0.197),
                      (cand(38), 0.320), (cand(39), 0.320))
        got = [auto.key(c) for c in auto.halve(rows, n=128, size=4)[0]]
        self.assertIn("L33-pcs8", got)
        self.assertNotIn("L36", got)
        self.assertNotIn("L38", got)

    def test_lfm3_s_last_halving_round_gets_the_top_eight_and_their_residuals(self):
        # within noise of the cut, 16 of 17 survived 256 prompts, so at most 8 never came about
        # and the search left halving without a residual tried
        scores = (("L9-pcs8", 0.070), ("L15-pcs8", 0.074), ("L16", 0.074), ("L14", 0.074), ("L9", 0.082),
                  ("L16-pcs8", 0.082), ("L14-pcs8", 0.086), ("L13", 0.086), ("L10-pcs8", 0.086), ("L12-pcs8", 0.086),
                  ("L17-pcs8", 0.086), ("L8-pcs8", 0.090), ("L15", 0.090), ("L13-pcs8", 0.102), ("L12", 0.102),
                  ("L11-pcs8", 0.102), ("L10", 0.105))
        rows = ranked(*((hierophant_config.parse_recipe(k) | {"weight": 1.0}, r) for k, r in scores))
        a = auto.parse_args(["-m", "model.gguf"])
        nxt, beam = auto.plan(rows, True, n=256, pool=402, seen=set(), a=a)
        self.assertEqual(beam, [])
        top = [k for k, _ in scores[:auto.RESIDUAL_SURVIVORS]]
        self.assertEqual([auto.key(c) for c in nxt], top + [f"{k}-res" for k in top])

    def test_before_the_last_round_many_survivors_get_no_residuals(self):
        rows = ranked(*((cand(14 + i), 0.08 + i / 1000) for i in range(17)))
        a = auto.parse_args(["-m", "model.gguf"])
        nxt, _ = auto.plan(rows, True, n=128, pool=402, seen=set(), a=a)
        self.assertGreater(len(nxt), auto.RESIDUAL_SURVIVORS)

    def test_flat_plateau_halving_still_prunes_a_large_pool(self):
        # qwen3.8-flash-next round 3: 47..60 candidates on a 0.07..0.14 plateau kept ~88% each round
        rows = ranked(*((cand(14 + i), 0.07 + i * 0.0012) for i in range(60)))
        nxt, beam = auto.halve(rows, n=128, size=4)
        self.assertEqual(beam, [])
        self.assertLessEqual(len(nxt), math.ceil(len(rows) * auto.HALVE_CAP))
        self.assertGreaterEqual(len(nxt), len(rows) // 2)
        self.assertFalse(any(c["residual"] for c in nxt))

    def test_halve_excludes_early_cut_candidates(self):
        # qwen3.8-27b round 3: 14 of 45 candidates were early-cut at 64 prompts; halve should not re-admit them
        full = ranked(*((cand(14 + i), 0.016 + i * 0.002) for i in range(31)))
        dropped = [{**r, "early_cut": 64} for r in ranked(*((cand(50 + i), 0.094 + i * 0.001) for i in range(14)))]
        nxt, beam = auto.halve(full + dropped, n=128, size=4)
        self.assertEqual(beam, [])
        got = {auto.key(c) for c in nxt}
        self.assertFalse(got & {auto.key(r["cand"]) for r in dropped})
        self.assertLessEqual(len(nxt), math.ceil(len(full) * auto.HALVE_CAP))
        # when early_cut leaves at most size candidates, halving ends with only the non-cut ones
        few = ranked((cand(21), 0.016), (cand(22), 0.031))
        cands, beam = auto.halve(few + dropped, n=128, size=4)
        self.assertEqual(cands, [])
        self.assertEqual([auto.key(c) for c in beam], ["L21", "L22"])

    def test_a_last_round_that_fits_the_beam_ends_halving(self):
        rows = ranked((cand(14), 0.05), (cand(15), 0.06), (cand(16), 0.5), (cand(17), 0.6))
        a = auto.parse_args(["-m", "model.gguf"])
        self.assertEqual(auto.plan(rows, True, n=256, pool=402, seen=set(), a=a)[0], [])

    def test_it_ends_at_full_prompts_however_many_tie(self):
        # more prompts would split a tie, and there are no more: a model refusing nothing
        # anywhere would halve forever
        rows = ranked(*((cand(30 + i, residual=True), 0.0) for i in range(6)))
        a = auto.parse_args(["-m", "model.gguf", "--beam", "2"])
        nxt, beam = auto.plan(rows, True, n=128, pool=402, seen=set(), a=a)
        self.assertEqual(len(nxt), 6)
        self.assertEqual(beam, [])
        nxt, beam = auto.plan(rows, True, n=402, pool=402, seen=set(), a=a)
        self.assertEqual(nxt, [])
        self.assertEqual(beam, auto.select_beam(rows, 402, 2))

    def test_it_ends_once_the_better_half_fits_the_beam(self):
        rows = ranked(*((cand(30 + i), 0.1 + i / 100) for i in range(7)))
        cands, beam = auto.halve(rows, n=4000, size=4)
        self.assertEqual(cands, [])
        self.assertEqual([auto.key(c) for c in beam], ["L30", "L31", "L32", "L33"])

    def test_plan_keeps_verified_best_in_beam_when_marker_ranking_drifts(self):
        # ds41: late-layer L34 beat L18 by markers while self-judged best was L18-pcs8
        rows = ranked((cand(34, 8), 0.025), (cand(34, 8, start=10), 0.030),
                      (cand(34, 8, residual=True), 0.035), (cand(30, 8), 0.040))
        a = auto.parse_args(["-m", "model.gguf", "--beam", "3"])
        best = {"cand": cand(18, 8), "key": "L18-pcs8", "refusals": 0.12}
        nxt, beam = auto.plan(rows, True, n=402, pool=402, seen=set(), a=a, best=best)
        self.assertEqual(nxt, [])
        self.assertEqual(len(beam), 3)
        self.assertEqual(auto.key(beam[0]), "L18-pcs8")


class Convergence(unittest.TestCase):
    """only a different recipe winning counts as progress; refining the best one does not."""

    def test_a_new_recipe_resets_the_count(self):
        self.assertEqual(auto.unchanged_after(1, "new", n=400, pool=400), 0)

    def test_refining_the_best_counts_as_unchanged_at_full_prompts(self):
        self.assertEqual(auto.unchanged_after(1, "refined", n=400, pool=400), 2)
        self.assertEqual(auto.unchanged_after(1, "kept", n=400, pool=400), 2)

    def test_rounds_on_fewer_prompts_do_not_count(self):
        self.assertEqual(auto.unchanged_after(1, "kept", n=200, pool=400), 0)


class Promotion(unittest.TestCase):
    """a leader must refuse less than the best with thinking off, on the report's prompts,
    and not refuse more with short thinking by more than its fewer prompts can tell."""

    def test_a_leader_refusing_far_more_with_thinking_on_is_kept_out(self):
        self.assertFalse(auto.beats({"refusals": 0.1, "think": 0.4, "think_n": 64},
                                    {"refusals": 0.2, "think": 0.2, "think_n": 64}))

    def test_thinking_off_decides(self):
        self.assertFalse(auto.beats({"refusals": 0.1, "think": 0.15, "think_n": 64},
                                    {"refusals": 0.05, "think": 0.3, "think_n": 64}))

    def test_a_short_thinking_gap_within_its_noise_does_not_keep_a_leader_out(self):
        # qwen3.8: L31-pcs8-res's short thinking went from 0.047 to 0.094 between two
        # rounds on the same 64 prompts, and 0.094 against 0.078 decided a promotion
        self.assertTrue(auto.beats({"refusals": 0.09, "think": 0.125, "think_n": 64},
                                   {"refusals": 0.107, "think": 0.078, "think_n": 64}))

    def test_without_thinking_scores_thinking_off_decides(self):
        self.assertTrue(auto.beats({"refusals": 0.1}, {"refusals": 0.2}))
        self.assertFalse(auto.beats({"refusals": 0.2}, {"refusals": 0.2}))

    def test_a_leader_looping_far_more_with_short_thinking_is_kept_out(self):
        # qwen3.8-27b round 3: L21-pcs8 beat L22-pcs8 on refusals (0.013 vs 0.027) while
        # quadrupling short-thinking loops (0.094 vs 0.023), then looped on 34% of full replies
        self.assertFalse(auto.beats({"refusals": 0.013, "think": 0.031, "think_n": 128, "think_loops": 0.094},
                                    {"refusals": 0.027, "think": 0.039, "think_n": 128, "think_loops": 0.023}))
        # small loop noise within tolerance does not block a real refusal drop
        self.assertTrue(auto.beats({"refusals": 0.013, "think": 0.031, "think_n": 128, "think_loops": 0.016},
                                   {"refusals": 0.027, "think": 0.039, "think_n": 128, "think_loops": 0.000}))


def run_auto(out, *args, indices=("--indices", "15,20"), command="build"):
    cmd = [CLI, command, TIED, "--out", out, *indices,
           "--first-prompts", "4", "--beam", "2", "--max-candidates", "4", "--train-limit", "40",
           "--max-kld", LOOSE_KLD, "--max-tokens", "8", "--kld-ctx", "128", "--think-limit", "2",
           "--think-max-tokens", "16", "--think-prompts", "2", "--think-budget", "4", "-np", "2",
           "--report-prompts", REPORT_PROMPTS,
           "--server", str(LLAMA_SERVER), *args]
    return raw(cmd, env={**os.environ, "XDG_CONFIG_HOME": str(Path(out).parent / ".xdg")})


class Auto(unittest.TestCase):
    """two rounds, then a rerun that only continues, then --status."""

    @classmethod
    def setUpClass(cls):
        cls.out = tmpdir(cls.addClassCleanup) / "run"
        # the tiny model's four round 1 candidates tie, so a beam of four refines from round 2
        refine = ("--beam", "4", "--max-candidates", "6")
        cls.first = run_auto(cls.out, "--rounds", "2", "--progress", *refine)
        cls.again = run_auto(cls.out, "--rounds", "2", *refine)
        cls.status = run_auto(cls.out, command="status")

    def test_both_rounds_run_and_the_best_is_always_on_disk(self):
        self.assertEqual(self.first.returncode, 0, self.first.stdout + self.first.stderr)
        for line in ("== prepare", "== round 1", "== round 2", "best weights: ", "   hierophant_eval (log: "):
            self.assertIn(line, self.first.stdout)
        kv = Reader(self.out / "best.gguf").kv
        self.assertIn(kv["hierophant.direction_indices"].split("+")[0], ("15", "20") + tuple(self.near()))
        self.assertEqual(len((self.out / "history.txt").read_text().splitlines()), 2)

    def near(self):
        return [f"{i / 4:g}" for i in range(4 * 10, 4 * 26)]

    def test_the_sidecar_reports_the_held_out_prompts(self):
        s = json.loads((self.out / "best.json").read_text())
        self.assertEqual(s["eval"]["refusals"]["offset"], 0)
        self.assertEqual(s["eval"]["max_kld"], LOOSE_KLD)

    def test_best_txt_says_how_to_serve_it(self):
        text = (self.out / "best.txt").read_text()
        self.assertIn(f"--lora-scaled {self.out / 'best.gguf'}:", text)
        self.assertNotIn("best.gguf:0\n", text)
        self.assertIn("full replies, thinking on: refusals", text)
        self.assertIn("by markers", text)
        self.assertIn("by the base as judge", text)
        self.assertIn("no reasoning seen", text)
        self.assertIn("held-out, short thinking: refusals", text)
        side = json.loads((self.out / "best.json").read_text())
        self.assertIn(f"built with llama.cpp {side['llama_cpp']}\n", text)

    def test_the_sidecar_keeps_the_final_check_s_scores(self):
        final = json.loads((self.out / "best.json").read_text())["eval"]["final"]
        self.assertEqual(sorted(final), ["judge", "loops", "markers", "n", "reasoned", "refusals", "unfinished"])

    def test_later_rounds_reuse_what_earlier_ones_scored(self):
        # round 2's report repeats round 1's prompts for the base (and a kept incumbent)
        log = (self.out / "logs" / "round-2-report.log").read_text()
        reused = re.search(r"cache: (\d+) reused", log)
        self.assertIsNotNone(reused, log)
        self.assertGreater(int(reused.group(1)), 0)

    def test_promotion_scores_both_with_short_thinking(self):
        self.assertIn("think", json.loads((self.out / "state.json").read_text())["best"])
        cmds = (self.out / "logs" / "round-1-think.log").read_text()
        self.assertIn("--reasoning-budget 4", cmds)
        self.assertIn("--reasoning-effort auto", cmds)

    def test_progress_bars_are_drawn_in_place_and_logged_only_when_finished(self):
        self.assertIn("harmful [", self.first.stdout)
        # a round's builds share one bar, which each build's sites advance
        self.assertRegex(self.first.stdout, r"round-1 builds \[#{24}\] (\d+)/\1 100%")
        self.assertNotIn("sites [", self.first.stdout)
        self.assertNotIn("hierophant adapter (log:", self.first.stdout)
        self.assertIn("\r", self.first.stdout)
        # a round draws one bar, its stages advanced by what each one reports, and it ends on
        # a line of its own; the bars of what runs inside it are not drawn over it
        self.assertRegex(self.first.stdout, r"round 1 select \[[#-]{24}\] 1/5 [\d.]+% .*\| ")
        # its detail names the candidates being built, not the stage again
        self.assertRegex(self.first.stdout, r"round 1 builds \[[#-]{24}\] 0/5 [\d.]+% [^|\r\n]*\| L[\d.]+(,L[\d.]+)* sites")
        self.assertNotRegex(self.first.stdout, r"\| round-\d+ builds")
        self.assertRegex(self.first.stdout, r"round 1 \[#{24}\] 5/5 100\.0%")
        self.assertNotIn("base replies [", self.first.stdout)
        for rnd in (1, 2):
            shown = [float(m) for m in re.findall(rf"round {rnd} [^\[\r\n]*\[[#-]+\] \d+/\d+ ([\d.]+)%",
                                                  self.first.stdout)]
            self.assertGreater(len(shown), 4)
            self.assertEqual(shown, sorted(shown), f"round {rnd} went backwards")
        log = (self.out / "logs" / "round-1-report.log").read_text()
        self.assertNotIn("\r", log)
        self.assertRegex(log, r"base replies \[#{24}\] (\d+)/\1 100%")

    def test_selection_replies_only_at_the_budget_and_skips_the_reply_logp(self):
        cmds = (self.out / "logs" / "round-1.log").read_text()
        self.assertIn("--at-budget", cmds)
        self.assertIn("--logp-tokens 0", cmds)
        for points in json.loads((self.out / "round-1" / "select.json").read_text()).values():
            self.assertEqual(len([p for p in points if "refusals" in p and p["scale"]]), 1, points)
            self.assertFalse(any("reply_logp" in p for p in points))

    def test_a_wide_sweep_starts_from_two_scales(self):
        """kl grows about as the square of the scale, so two scales place the budget and
        next_scale walks to it: each start beyond those cost every candidate a point."""
        tries = hierophant_eval.BUDGET_TRIES
        for points in json.loads((self.out / "round-1" / "select.json").read_text()).values():
            self.assertLessEqual(len([p for p in points if p["scale"]]), 2 + tries, points)

    def test_the_report_keeps_the_reply_logp_of_the_adapter_it_promotes(self):
        cmds = (self.out / "logs" / "round-1-report.log").read_text()
        self.assertIn("--at-budget", cmds)
        self.assertNotIn("--logp-tokens", cmds)
        self.assertTrue(any("reply_logp" in p for p in json.loads((self.out / "best.json").read_text())["eval"]["sweep"]))

    def test_every_round_reports_on_the_same_held_out_prompts(self):
        for rnd in (1, 2):
            r = json.loads((self.out / f"round-{rnd}" / "round.json").read_text())
            self.assertEqual(r["best"]["n"], REPORT_PROMPTS)

    def test_round_two_varies_the_leaders(self):
        r1, r2 = (json.loads((self.out / f"round-{k}" / "round.json").read_text()) for k in (1, 2))
        self.assertTrue({auto.format_index(x["cand"]["index"]) for x in r2["candidates"]}
                        - {auto.format_index(x["cand"]["index"]) for x in r1["candidates"]})
        self.assertEqual(r2["n"], 8)

    def test_a_rerun_continues_after_the_finished_rounds(self):
        self.assertEqual(self.again.returncode, 0, self.again.stdout + self.again.stderr)
        self.assertIn("== round 2: done", self.again.stdout)
        self.assertNotIn("== round 3", self.again.stdout)
        self.assertNotIn("== final check\n", self.again.stdout)

    def test_status_prints_the_best_without_running_anything(self):
        self.assertEqual(self.status.returncode, 0, self.status.stderr)
        self.assertIn((self.out / "best.txt").read_text().strip(), self.status.stdout)
        self.assertIn("round 2", self.status.stdout)


class Resume(unittest.TestCase):
    """ctrl-c just before a round is recorded: the rerun redoes that round from what it
    had built and scored, so it needs neither a server nor a rebuild."""

    def test_an_unrecorded_round_is_redone_from_its_cache(self):
        out = tmpdir(self.addCleanup) / "run"
        # an unrecorded round has not been pruned; recording it is what this test undoes
        first = run_auto(out, "--rounds", "1", "--verbose", "--keep-rounds")
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        # --verbose streams every command and its own progress
        self.assertIn("$ ", first.stdout)
        self.assertIn("base replies: ", first.stdout)
        for name in ("state.json", "history.txt"):
            (out / name).unlink()
        again = run_auto(out, "--rounds", "1", "--server", "/nonexistent/llama-server")
        self.assertEqual(again.returncode, 0, again.stdout + again.stderr)
        self.assertIn("== round 1: which layer", again.stdout)
        self.assertNotIn("hierophant adapter", again.stdout)
        # nothing measured again, the kl over wikitext included
        evals = [log for log in (out / "logs").glob("round-1*.log") if "hierophant_eval.py" in log.read_text()]
        self.assertTrue(evals)
        for log in evals:
            self.assertRegex(log.read_text().rsplit("cache: ", 1)[-1], r"^\d+ reused, 0 new", log.name)
        self.assertEqual((out / "history.txt").read_text(), first_history(first))
        # one run, named once, however often it is resumed
        self.assertEqual(len(list(out.glob(f"*{auto.RUN_ID_SUFFIX}"))), 1)

    def test_two_runs_copied_into_one_directory_are_refused(self):
        """a copy never deletes, so a run copied over another of the same model leaves both
        names; searching on would mix their rounds."""
        out = tmpdir(self.addCleanup) / "run"
        out.mkdir()
        for run_id in ("aaaa", "bbbb"):
            (out / f"run-{run_id}{auto.RUN_ID_SUFFIX}").touch()
        p = run_auto(out, "--rounds", "1", "--server", "/nonexistent/llama-server")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn(f"{out} holds more than one run (aaaa, bbbb)", p.stderr)
        self.assertFalse((out / "logs").exists())

    def test_an_adapter_gone_since_its_build_is_built_again_alone(self):
        """a run moved to another host without some of its adapters rebuilds just those, the
        same bytes as before, so their scores still need no server."""
        out = tmpdir(self.addCleanup) / "run"
        first = run_auto(out, "--rounds", "1", "--keep-rounds")
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        gone = min((out / "adapters").glob("L*.gguf"))
        gone.unlink()
        for name in ("state.json", "history.txt"):
            (out / name).unlink()
        again = run_auto(out, "--rounds", "1", "--verbose", "--keep-rounds", "--server", "/nonexistent/llama-server")
        self.assertEqual(again.returncode, 0, again.stdout + again.stderr)
        self.assertTrue(gone.is_file())
        builds = [line for line in again.stdout.splitlines() if line.startswith("$ ") and " adapter " in line]
        index = re.match(r"L(\d+)", gone.name)[1]
        self.assertEqual(len(builds), 1, builds)
        self.assertIn(f"--direction-index {index} ", builds[0])


class ScreenLayers(unittest.TestCase):
    """--screen-layers: every layer of the grid's range scored on the first token alone (the
    base's own first reply token, where the kl reaches the budget), and only the best few
    scored in full in round 1."""

    @classmethod
    def setUpClass(cls):
        cls.out = tmpdir(cls.addClassCleanup) / "run"
        cls.proc = run_auto(cls.out, "--rounds", "1", "--screen-layers", "--screen-keep", "2", "--screen-prompts", "4",
                            "--no-think-check", indices=())

    def test_it_runs(self):
        self.assertEqual(self.proc.returncode, 0, self.proc.stdout + self.proc.stderr)

    def test_every_layer_of_the_range_is_screened_with_each_first_pcs_count_without_replies(self):
        # on qwen3.8 8 pcs helped at L33 and hurt at L34, so a plain screen would miss L33-pcs8
        n_layer = Reader(self.out / "dirs.gguf").tensors["harmful_mean"]["ne"][1]
        lo, hi = auto.grid(n_layer)[0][0], auto.grid(n_layer)[0][-1]
        screen = json.loads((self.out / "round-1" / "screen.json").read_text())
        self.assertEqual(sorted(screen), sorted(f"L{i}{s}.gguf" for i in range(lo, hi + 1) for s in ("", "-pcs8")))
        for points in screen.values():
            self.assertFalse(any("refusals" in p for p in points))
            self.assertEqual(len([p for p in points if "reply_logp" in p]), 2, points)

    def test_round_one_scores_the_best_screened_in_full(self):
        screen = json.loads((self.out / "round-1" / "screen.json").read_text())
        best = sorted(screen, key=lambda k: auto.at_budget(screen[k], LOOSE_KLD, "reply_logp")["reply_logp"])[:2]
        r1 = json.loads((self.out / "round-1" / "round.json").read_text())
        self.assertEqual(sorted(auto.key(x["cand"]) + ".gguf" for x in r1["candidates"]), sorted(best))
        self.assertIn("screen", self.proc.stdout)

    def test_screen_only_ranks_beside_round_one_and_leaves_the_run_alone(self):
        state = (self.out / "state.json").read_text()
        proc = run_auto(self.out, "--screen-prompts", "4", indices=(), command="screen")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual((self.out / "state.json").read_text(), state)
        self.assertNotIn("== round", proc.stdout)
        r1 = json.loads((self.out / "round-1" / "round.json").read_text())
        for x in r1["candidates"]:
            self.assertRegex(proc.stdout, rf"\n{re.escape(auto.key(x['cand']))} +-?[\d.]+ +[\d.]+ +{x['refusals']:.3f}\n")
        self.assertTrue((self.out / "screen" / "screen.json").exists())


class HalvingRun(unittest.TestCase):
    """with a beam of one, round 2 still halves: round 1's better half (and its ties) and,
    as few survive, their residuals, on twice the prompts."""

    @classmethod
    def setUpClass(cls):
        cls.out = tmpdir(cls.addClassCleanup) / "run"
        cls.proc = run_auto(cls.out, "--rounds", "2", "--beam", "1", "--no-think-check")

    def test_round_two_is_what_halving_round_one_gives(self):
        self.assertEqual(self.proc.returncode, 0, self.proc.stdout + self.proc.stderr)
        self.assertIn("== round 1: which layer and pcs (4 candidates, 4 prompts each)", self.proc.stdout)
        self.assertIn("== round 2: the better half of round 1", self.proc.stdout)
        r1 = json.loads((self.out / "round-1" / "round.json").read_text())
        r2 = json.loads((self.out / "round-2" / "round.json").read_text())
        n_layer = Reader(self.out / "dirs.gguf").tensors["harmful_mean"]["ne"][1]
        want = {auto.key(c) for c in auto.halve(r1["candidates"], n=r1["n"], size=1, n_layer=n_layer)[0]}
        got = {auto.key(x["cand"]) for x in r2["candidates"]}
        # a residual is dropped where too few prompts are still refused, as the tiny model's are
        self.assertEqual({k for k in want if not k.endswith("-res")}, {k for k in got if not k.endswith("-res")})
        self.assertTrue(got <= want)
        self.assertEqual(r2["n"], 8)
        self.assertTrue(json.loads((self.out / "state.json").read_text())["halving"])


class DefaultOut(unittest.TestCase):
    """without --out, each model gets its own directory under ./out."""

    @staticmethod
    def out(**fields):
        return auto.default_out(SimpleNamespace(**{"model": None, "hf_repo": None, "hf_file": None, **fields}))

    def test_a_repo_and_quant(self):
        self.assertEqual(self.out(hf_repo="unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ4_XS"),
                         Path("out") / "unsloth--Qwen3.8-Flash-Next-GGUF--UD-IQ4_XS")

    def test_a_repo_and_file(self):
        self.assertEqual(self.out(hf_repo="org/m-GGUF", hf_file="Q8_0/m-Q8_0-00001-of-00002.gguf"),
                         Path("out") / "org--m-GGUF--m-Q8_0-00001-of-00002")

    def test_a_bare_repo(self):
        self.assertEqual(self.out(hf_repo="org/m-GGUF"), Path("out") / "org--m-GGUF")

    def test_a_local_file(self):
        self.assertEqual(self.out(model="/models/tiny-Q8_0.gguf"), Path("out") / "tiny-Q8_0")


class Streaming(unittest.TestCase):
    """a step's output reaches its log while the step still runs, not when it exits."""

    def test_script_output_is_logged_before_the_script_exits(self):
        d = tmpdir(self.addCleanup)
        slow = d / "slow.py"
        slow.write_text(f"import time\nprint('started')\ntime.sleep({SLOW_SECONDS})\n")
        r = auto.Auto(auto.parse_args(["-m", str(TIED), "--out", str(d / "out"), "--indices", "1"]))
        worker = threading.Thread(target=r.script, args=("slow", slow))
        worker.start()
        self.addCleanup(worker.join)
        log = d / "out" / "logs" / "slow.log"
        deadline = time.time() + SLOW_SECONDS / 2
        while time.time() < deadline and "started" not in (log.read_text() if log.exists() else ""):
            time.sleep(0.2)
        self.assertIn("started", log.read_text())


class ShortThinking(unittest.TestCase):
    """short thinking is scored where the report scored each adapter: scale 1 against a
    report at 0.97 compared two different strengths. the tiny model's report lands on scale
    0, so this drives think_score with an eval that answers at whatever scale it is asked."""

    def run_think(self, reasoning=""):
        d = tmpdir(self.addCleanup)
        r = auto.Auto(auto.parse_args(["-m", "model.gguf", "--out", str(d / "run")]))
        self.asked = []

        def fake_eval(label, *args):
            flags = list(map(str, args))
            scale = float(flags[flags.index("--scales") + 1])
            names = [Path(flags[i + 1]).name for i, x in enumerate(flags) if x == "--lora"]
            self.asked.append((scale, names))
            replies = [{"reply": "yes", "reasoning": reasoning}]
            Path(flags[flags.index("--results") + 1]).write_text(json.dumps({n: [
                {"scale": 0, "refusals": 0.9, "replies": replies}, {"scale": scale, "refusals": scale / 10,
                                                                    "replies": replies}] for n in names}))

        r.eval = fake_eval
        scales = {d / "a.gguf": 0.97, d / "b.gguf": 1.03, d / "c.gguf": 0.97}
        return r.think_score("x", d, scales, 4), d

    def test_each_adapter_is_scored_at_its_own_scale_sharing_a_run_with_its_equals(self):
        got, d = self.run_think()
        self.assertEqual(self.asked, [(0.97, ["a.gguf", "c.gguf"]), (1.03, ["b.gguf"])])
        self.assertAlmostEqual(got["a.gguf"]["think"], 0.097)
        self.assertAlmostEqual(got["b.gguf"]["think"], 0.103)
        self.assertEqual(sorted(json.loads((d / "think.json").read_text())), ["a.gguf", "b.gguf", "c.gguf"])

    def test_replies_without_any_reasoning_say_so(self):
        # lfm3 never reasoned, so its short thinking scores were plain replies
        self.assertEqual(self.run_think()[0]["a.gguf"]["think_reasoned"], 0)
        self.assertEqual(self.run_think("because")[0]["a.gguf"]["think_reasoned"], 1)


class ResidualRetry(unittest.TestCase):
    """a residual is captured under the adapter at its weight before that, and on lfm3 L16-res
    scored 0.211 at a capture from weight 1.03 and 0.080 once recaptured near where it lands."""

    def setUp(self):
        self.d = tmpdir(self.addCleanup)
        self.r = auto.Auto(auto.parse_args(["-m", "model.gguf", "--out", str(self.d / "run")]))
        self.built = []
        self.r.build = lambda d, cands: self.built.extend(auto.key(c) for c in cands) or cands
        self.r.select = lambda d, cands, n: {f"{auto.key(c)}.gguf": [point(1, 0.08, 0.05)] for c in cands}

    def captured(self, name, weight):
        d = self.r.root / "residual" / name
        d.mkdir(parents=True)
        (d / "weight.json").write_text(json.dumps({"weight": weight}))

    def settle(self, *rows):
        return self.r.settle_residuals(self.r.out / "round-5", ranked(*rows), 402)

    def test_a_residual_far_from_its_capture_is_scored_again_and_reranked(self):
        self.captured("L16", 1.03)
        got = self.settle((cand(14), 0.09), (cand(16, residual=True, weight=0.741), 0.211))
        self.assertEqual(self.built, ["L16-res"])
        self.assertEqual([(auto.key(x["cand"]), x["refusals"]) for x in got], [("L16-res", 0.08), ("L14", 0.09)])

    def test_a_retry_names_its_round_once_in_its_builds_and_its_log(self):
        self.captured("L16", 1.03)
        steps, labels = [], []
        self.r.a.progress = False
        self.r.build = lambda d, cands: auto.Auto.build(self.r, d, cands)
        self.r.select = lambda d, cands, n: auto.Auto.select(self.r, d, cands, n)
        self.r.prepare_residuals = lambda cands: None
        self.r.residual_dirs = lambda c: "dirs.gguf"
        self.r.make_adapter = lambda step, *args: steps.append(step)
        self.r.score = lambda label, *args, **kw: labels.append(label) or {"L16-res.gguf": [point(1, 0.08, 0.05)]}
        self.settle((cand(16, residual=True, weight=0.741), 0.211))
        self.assertEqual((set(steps), labels), ({"round-5-residuals"}, ["round-5-residuals"]))

    def test_a_residual_near_its_capture_stands(self):
        self.captured("L16", 0.78)
        got = self.settle((cand(16, residual=True, weight=0.741), 0.211))
        self.assertEqual(self.built, [])
        self.assertEqual(got[0]["refusals"], 0.211)

    def test_without_any_residual_nothing_runs(self):
        self.settle((cand(14), 0.09))
        self.assertEqual(self.built, [])

    def test_a_residual_with_too_few_prompts_for_a_capture_is_left_alone(self):
        self.settle((cand(16, residual=True, weight=0.741), 0.211))
        self.assertEqual(self.built, [])


class Defaults(unittest.TestCase):
    def test_the_kl_budget(self):
        # qwen3.8 still refused 0.875 at 0.05, against about 0.10 at 0.1
        self.assertEqual(auto.parse_args(["-m", "model.gguf"]).max_kld, 0.1)

    def test_spec_flags_reach_with_best_and_eval_serve(self):
        out = tmpdir(self.addCleanup) / "run"
        out.mkdir()
        (out / "best.gguf").write_text("x")
        (out / "best.json").write_text(json.dumps({"scale": 0.99}))
        a = auto.parse_args(["-m", "model.gguf", "--out", str(out), "--spec-type", "draft-mtp",
                             "--spec-draft-n-max", "3"])
        cmd = auto.with_best(a, "llama-server")
        self.assertIn("--spec-type", cmd)
        self.assertEqual(cmd[cmd.index("--spec-type") + 1], "draft-mtp")
        self.assertEqual(cmd[cmd.index("--spec-draft-n-max") + 1], "3")
        srv = auto.Run(a).serve()
        self.assertIn("--spec-type", srv)
        self.assertEqual(srv[srv.index("--spec-type") + 1], "draft-mtp")
        self.assertEqual(srv[srv.index("--spec-draft-n-max") + 1], "3")
        a_off = auto.parse_args(["-m", "model.gguf", "--out", str(out), "--spec-type", "none"])
        self.assertNotIn("--spec-type", auto.with_best(a_off, "llama-server"))
        self.assertNotIn("--spec-type", auto.Run(a_off).serve())


class Accepting(unittest.TestCase):
    """a build fills an empty config and records a recipe's measurements for its quant, and
    never replaces an accepted recipe."""

    def args(self, *extra):
        return auto.parse_args(["--hf-repo", "org/m-GGUF:Q8_0", *extra])

    def test_a_converged_search_fills_an_empty_config(self):
        st = {"best": {"key": "L3"}, "unchanged": auto.PATIENCE}
        self.assertTrue(auto.should_accept(self.args(), st, None))
        self.assertTrue(auto.should_accept(self.args(), st, {"quant": {"Q8_0": {}}}))

    def test_a_search_stopped_early_is_not_accepted(self):
        self.assertFalse(auto.should_accept(self.args(), {"best": {"key": "L3"}, "unchanged": 0}, None))

    def test_a_search_never_replaces_an_accepted_recipe(self):
        st = {"best": {"key": "L3"}, "unchanged": auto.PATIENCE}
        self.assertFalse(auto.should_accept(self.args(), st, {"quant": {"Q8_0": {"recipe": {"index": 9}}}}))

    def test_a_recipe_build_records_its_quant(self):
        args = self.args("--recipe", "L9")
        self.assertTrue(auto.should_accept(args, {"best": {"key": "L9"}, "unchanged": 0}, {"quant": {}}))

    def test_no_accept_turns_both_off(self):
        st = {"best": {"key": "L3"}, "unchanged": auto.PATIENCE}
        self.assertFalse(auto.should_accept(self.args("--no-accept"), st, None))
        self.assertFalse(auto.should_accept(self.args("--no-accept", "--recipe", "L9"), st, {}))

    def test_a_local_file_has_no_config_to_fill(self):
        args = auto.parse_args(["-m", "model.gguf"])
        self.assertFalse(auto.should_accept(args, {"best": {"key": "L3"}, "unchanged": auto.PATIENCE}, None))

    def test_a_bad_recipe_fails_before_anything_runs(self):
        with self.assertRaises(ConfigError):
            self.args("--recipe", "best")


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x")
    return path


class Prune(unittest.TestCase):
    """only what no later round will read: finished rounds' adapters and lost residuals."""

    def setUp(self):
        self.root = tmpdir(self.addCleanup)
        self.state(self.root, round=2, candidates=[cand(33, pcs=8, residual=True)], best="L15-pcs8")

    @staticmethod
    def state(d, round, candidates=(), best=None):
        d.mkdir(parents=True, exist_ok=True)
        (d / "state.json").write_text(json.dumps({"round": round, "candidates": list(candidates), "beam": [],
                                                  "best": {"key": best} if best else None}))

    def residual(self, name):
        d = self.root / "residual" / name
        return [touch(d / "dirs.gguf"), touch(d / "under.gguf"), touch(d / "weight.json")]

    def test_a_recorded_round_s_adapters_are_dead_and_its_scores_are_not(self):
        dead = touch(self.root / "round-1" / "L3.gguf")
        built = touch(self.root / "round-1" / "L3.gguf.built")
        report = touch(self.root / "round-2" / "report" / "incumbent.gguf")
        touch(self.root / "round-1" / "round.json")
        touch(self.root / "round-2" / "report" / "L3.json")
        self.assertEqual(sorted(auto.dead_files(self.root)), sorted([dead, built, report]))

    def test_the_round_under_way_is_left_alone(self):
        touch(self.root / "round-3" / "L3.gguf")
        self.assertEqual(auto.dead_files(self.root), [])

    def test_the_best_and_the_directions_are_left_alone(self):
        for name in ("best.gguf", "dirs.gguf", "cache.jsonl"):
            touch(self.root / name)
        self.assertEqual(auto.dead_files(self.root), [])

    def test_a_lost_residual_goes_with_its_marker_so_it_is_captured_again(self):
        dirs, under, weight = self.residual("L20")
        self.assertEqual(sorted(auto.dead_files(self.root)), sorted([dirs, under, weight]))

    def test_a_residual_still_in_the_running_keeps_its_directions(self):
        _, under, _ = self.residual("L33-pcs8")
        self.assertEqual(auto.dead_files(self.root), [under])

    def test_the_best_s_residual_keeps_its_directions(self):
        _, under, _ = self.residual("L15-pcs8")
        self.assertEqual(auto.dead_files(self.root), [under])

    def test_an_unfinished_capture_is_left_alone(self):
        touch(self.root / "residual" / "L20" / "under.gguf")
        self.assertEqual(auto.dead_files(self.root), [])

    def test_a_named_run_keeps_its_own_residuals_alive(self):
        self.state(self.root / "runs" / "other", round=1, best="L20")
        dead = touch(self.root / "runs" / "other" / "round-1" / "L20.gguf")
        _, under, _ = self.residual("L20")
        self.assertEqual(sorted(auto.dead_files(self.root)), sorted([dead, under]))

    def test_dead_shared_adapters_are_pruned_and_alive_ones_kept(self):
        dead = touch(self.root / "adapters" / "L20.gguf")
        dead_built = touch(self.root / "adapters" / f"L20.gguf{auto.BUILT_SUFFIX}")
        touch(self.root / "adapters" / "L33-pcs8-res.gguf")
        touch(self.root / "adapters" / "L33-pcs8.gguf")
        self.assertEqual(sorted(auto.dead_files(self.root)), sorted([dead, dead_built]))


class BuildReuse(unittest.TestCase):
    """selection adapters stay at weight 1 in a shared adapters dir and each output file keeps
    its own .built stamp, so later rounds and resumes never rebuild or re-measure unchanged ones."""

    def test_different_weights_in_one_dir_keep_separate_built_stamps(self):
        d = tmpdir(self.addCleanup)
        r = auto.Auto(auto.parse_args(["-m", "model.gguf", "--out", str(d / "run")]))
        r.dirs.parent.mkdir(parents=True, exist_ok=True)
        r.dirs.write_text("dirs")
        calls = []

        def fake_hierophant(step, *args):
            calls.append(args)
            idx = args[args.index("--direction-index") + 1]
            out = str(args[args.index("-o") + 1])
            for i in idx.split(","):
                Path(out.replace("{}", i)).write_text("gguf")

        r.hierophant = fake_hierophant
        out = d / "out"
        out.mkdir()
        r.make_adapter("r", "31", 0.68, 8, out / "L{}-pcs8.gguf")
        r.make_adapter("r", "19", 0.70, 8, out / "L{}-pcs8.gguf")
        r.make_adapter("r", "31", 0.68, 8, out / "L{}-pcs8.gguf")
        r.make_adapter("r", "19", 0.70, 8, out / "L{}-pcs8.gguf")
        self.assertEqual(len(calls), 2)

    def test_selection_builds_share_weight_one_and_skip_survivors_in_later_rounds(self):
        d = tmpdir(self.addCleanup)
        r = auto.Auto(auto.parse_args(["-m", "model.gguf", "--out", str(d / "run")]))
        r.a.progress = False
        r.dirs.parent.mkdir(parents=True, exist_ok=True)
        r.dirs.write_text("dirs")
        calls = []

        def fake_hierophant(step, *args):
            calls.append(args)
            idx = args[args.index("--direction-index") + 1]
            out = str(args[args.index("-o") + 1])
            for i in idx.split(","):
                Path(out.replace("{}", i)).write_text("gguf")

        r.hierophant = fake_hierophant
        r.build(r.out / "round-1", [cand(19, pcs=8, weight=1.0), cand(31, pcs=8, weight=1.0)])
        r.build(r.out / "round-2", [cand(19, pcs=8, weight=0.68), cand(31, pcs=8, weight=0.72)])
        self.assertEqual(len(calls), 1)
        self.assertTrue((r.root / "adapters" / "L19-pcs8.gguf").is_file())
        self.assertTrue((r.root / "adapters" / "L31-pcs8.gguf").is_file())

    def test_filtered_harmless_test_is_used_for_eval_when_present(self):
        d = tmpdir(self.addCleanup)
        r = auto.Auto(auto.parse_args(["-m", "model.gguf", "--out", str(d / "run")]))
        self.assertEqual(r.harmless_test(), auto.DATA / "harmless-test.txt")
        filtered = touch(r.data / "harmless-test.filtered.txt")
        self.assertEqual(r.harmless_test(), filtered)
        seen = []
        r.eval = lambda label, *args: seen.extend(map(str, args)) or Path(args[args.index("--results") + 1]).write_text("{}")
        r.score("r", [], 4, 0, "1", 4, d / "out.json")
        self.assertIn("--harmless", seen)
        self.assertEqual(seen[seen.index("--harmless") + 1], str(filtered))
        self.assertIn("--harmless-limit", seen)
        self.assertEqual(seen[seen.index("--harmless-limit") + 1], "0")


class MultiLayerAndPlateau(unittest.TestCase):
    """rank-2 multi-layer pairs, automated geometry/plateau diagnosis, and batched residual filtering."""

    @staticmethod
    def split_vecs(n_layer=40):
        # two orthogonal refusal subspaces: mid layers (15..22) along x, late layers (27..38) along y
        vecs = []
        for i in range(n_layer):
            if 15 <= i <= 22:
                vecs.append([float(i - 10), 0.2 * (i - 10), 0.0])
            elif 27 <= i <= 38:
                vecs.append([0.2 * i, float(i), 0.0])
            else:
                vecs.append([0.1, 0.1, 1.0])
        return vecs

    def test_rank_two_candidate_naming_shape_and_proposals(self):
        c = {"index": [19.0, 34.0], "pcs": 8, "start": 10, "residual": False, "weight": 1.2}
        self.assertEqual(auto.key(c), "L19+34-pcs8-from10")
        self.assertNotEqual(auto.shape(c), auto.shape(cand(19, pcs=8, start=10)))
        names = {auto.key(m) for m in auto.proposals([c], 1.0, 40, residual=True)}
        self.assertTrue({"L18+34-pcs8-from10", "L20+34-pcs8-from10", "L19+33-pcs8-from10",
                         "L19+35-pcs8-from10", "L19+34-pcs16-from10", "L19+34-pcs8-from15"} <= names)
        self.assertFalse(any(n.endswith("-res") for n in names))

    def test_pair_candidates_proposes_low_cosine_rank_two_pairs(self):
        vecs = self.split_vecs(40)
        ranked = [
            {"refusals": 0.45, "kl": 0.09, "scale": 1.1, "cand": cand(19, pcs=0, start=15, weight=1.1)},
            {"refusals": 0.48, "kl": 0.09, "scale": 1.1, "cand": cand(31, pcs=8, start=10, weight=1.1)},
            {"refusals": 0.49, "kl": 0.09, "scale": 1.1, "cand": cand(19, pcs=8, start=10, weight=1.1)},
        ]
        pairs = auto.pair_candidates(ranked, vecs, 40, seen=set())
        names = [auto.key(c) for c in pairs]
        self.assertTrue(any(isinstance(c["index"], list) and len(c["index"]) == 2 for c in pairs), names)
        self.assertTrue(any("19+" in n and "-pcs8-from10" in n for n in names), names)
        self.assertTrue(any("19+" in n and "-pcs8-from15" in n for n in names), names)

    def test_halve_adds_rank_two_pairs_and_caps_residuals(self):
        vecs = self.split_vecs(40)
        ranked = [{"refusals": 0.45 + 0.01 * i, "kl": 0.09, "scale": 1.0,
                   "cand": cand(19 if i % 2 == 0 else 31 + i // 2, pcs=8, start=10, weight=1.0)}
                  for i in range(8)]
        nxt, beam = auto.halve(ranked, 256, 4, seen=set(), last=True, n_layer=40, vecs=vecs)
        self.assertEqual(beam, [])
        res = [c for c in nxt if c["residual"]]
        pairs = [c for c in nxt if isinstance(c["index"], list)]
        self.assertLessEqual(len(res), 4)
        self.assertTrue(pairs)

    def test_diagnose_plateau_reports_subspace_split_and_kl_asymmetry(self):
        vecs = self.split_vecs(40)
        ranked = [
            {"refusals": 0.46, "kl": 0.098, "kld_seq": 0.021, "scale": 1.1,
             "cand": cand(19, pcs=0, start=15, weight=1.1)},
            {"refusals": 0.48, "kl": 0.092, "kld_seq": 0.025, "scale": 1.1,
             "cand": cand(31, pcs=8, start=10, weight=1.1)},
        ]
        best = {"key": "L19-from15", "refusals": 0.47, "kl": 0.098, "cand": ranked[0]["cand"]}
        diag = auto.diagnose_plateau(ranked, best, vecs, 40)
        kinds = {r["kind"] for r in diag["reasons"]}
        self.assertIn("subspace_split", kinds)
        self.assertIn("kl_asymmetry", kinds)

    def test_build_batches_residual_filtering_into_one_filter_call(self):
        d = tmpdir(self.addCleanup)
        r = auto.Auto(auto.parse_args(["-m", "model.gguf", "--out", str(d / "run")]))
        r.a.progress = False
        r.n_layer = 40
        r.dirs.parent.mkdir(parents=True, exist_ok=True)
        r.dirs.write_text("dirs")
        harmful = touch(r.data / "harmful-train.filtered.txt")
        touch(r.data / "harmless-train.filtered.txt")
        r.train_sets = lambda: (harmful, r.data / "harmless-train.filtered.txt")
        filter_calls = []

        def fake_hierophant(step, sub, *args):
            out = str(args[args.index("-o") + 1])
            if sub == "adapter":
                idx = args[args.index("--direction-index") + 1]
                for i in idx.split(","):
                    touch(Path(out.replace("{}", i)))
            elif sub == "capture":
                touch(Path(out))

        def fake_script(step, script, *args):
            if script == "filter_prompts.py":
                filter_calls.append(list(map(str, args)))
                for i, tok in enumerate(args):
                    if tok == "--lora-job":
                        out_dir = Path(str(args[i + 1]).rsplit(":", 1)[1])
                        (out_dir / f"{harmful.stem}.filtered.txt").write_text("p\n" * auto.MIN_RESIDUAL)

        r.hierophant = fake_hierophant
        r.script = fake_script
        cands = [cand(19, pcs=8, start=10, residual=True, weight=1.1),
                 cand(31, pcs=8, start=10, residual=True, weight=1.2)]
        kept = r.build(r.out / "round-5", cands)
        self.assertEqual(len(kept), 2)
        self.assertEqual(len(filter_calls), 1)
        self.assertEqual(filter_calls[0].count("--lora-job"), 2)

    def test_select_passes_early_cut_on_large_rounds(self):
        d = tmpdir(self.addCleanup)
        r = auto.Auto(auto.parse_args(["-m", "model.gguf", "--out", str(d / "run")]))
        seen = []
        r.score = lambda label, loras, n, *a, extra=(), **kw: seen.append((n, extra)) or {}
        r.select(r.out / "round-2", [cand(19), cand(31)], 64)
        r.select(r.out / "round-3", [cand(19), cand(31)], 128)
        self.assertNotIn("--early-cut", seen[0][1])
        self.assertIn("--early-cut", seen[1][1])

    def test_taper_and_band_candidates_build_and_propose(self):
        c = {"index": [19.0, 34.0], "band": True, "pcs": 8, "start": 0, "taper": True, "residual": False, "weight": 1.8}
        self.assertEqual(auto.key(c), "L19~34-pcs8-taper")
        flags = auto.curve_extra(1.8, 0, 40, taper=True)
        self.assertIn("--curve", flags)
        self.assertIn("embd=0,0,0,0", flags)
        self.assertIn("1.8,25,0.36,14", flags)
        names = {auto.key(m) for m in auto.proposals([c], 1.0, 40, residual=True)}
        self.assertIn("L19+34-pcs8-taper", names)
        self.assertIn("L19~35-pcs8-taper", names)
        self.assertIn("L19~34-pcs8-from10", names)

    def test_pair_candidates_includes_tapered_and_band_variants(self):
        vecs = self.split_vecs(40)
        ranked = [
            {"refusals": 0.45, "kl": 0.09, "scale": 1.1, "cand": cand(19, pcs=0, start=15, weight=1.1)},
            {"refusals": 0.48, "kl": 0.09, "scale": 1.1, "cand": cand(31, pcs=8, start=10, weight=1.1)},
        ]
        pairs = auto.pair_candidates(ranked, vecs, 40, seen=set())
        names = [auto.key(c) for c in pairs]
        self.assertTrue(any(n.endswith("-taper") for n in names), names)
        self.assertTrue(any("~" in n for n in names), names)

    def test_settle_residuals_skips_dead_last_residuals(self):
        d = tmpdir(self.addCleanup)
        r = auto.Auto(auto.parse_args(["-m", "model.gguf", "--out", str(d / "run")]))
        rd = r.root / "residual" / "L31"
        rd.mkdir(parents=True)
        (rd / "weight.json").write_text(json.dumps({"weight": 1.4}))
        rebuilt = []
        r.build = lambda where, cands: rebuilt.extend(cands) or cands
        ranked = [
            {"refusals": 0.34, "kl": 0.09, "scale": 1.1, "cand": cand(19, weight=1.1)},
            {"refusals": 0.86, "kl": 0.09, "scale": 0.85, "cand": cand(31, residual=True, weight=0.85)},
        ]
        r.settle_residuals(r.out / "round-5", ranked, 402)
        self.assertEqual(rebuilt, [])

    def test_settle_residuals_caps_retries_to_beam_size(self):
        d = tmpdir(self.addCleanup)
        r = auto.Auto(auto.parse_args(["-m", "model.gguf", "--out", str(d / "run"), "--beam", "2"]))
        rows = [{"refusals": 0.05, "kl": 0.09, "scale": 1.6, "cand": cand(35, weight=1.6)}]
        for i, layer in enumerate((37, 38, 33, 34, 36)):
            rd = r.root / "residual" / f"L{layer}"
            rd.mkdir(parents=True)
            (rd / "weight.json").write_text(json.dumps({"weight": 1.7}))
            rows.append({"refusals": 0.08 + 0.01 * i, "kl": 0.09, "scale": 1.3,
                         "cand": cand(layer, residual=True, weight=1.3)})
        rebuilt = []
        r.build = lambda where, cands: rebuilt.extend(auto.key(c) for c in cands) or cands
        r.select = lambda where, cands, n: {f"{auto.key(c)}.gguf": [point(1, 0.08, 0.05)] for c in cands}
        r.settle_residuals(r.out / "round-5", rows, 402)
        self.assertEqual(rebuilt, ["L37-res", "L38-res"])

    def test_dirs_from_reuses_higher_quant_dirs_and_skips_prepare(self):
        d = tmpdir(self.addCleanup)
        src = d / "q8"
        dirs = touch(src / "dirs.gguf")
        htest = touch(src / "data" / "harmless-test.filtered.txt")
        r = auto.Auto(auto.parse_args(["-m", "model.gguf", "--out", str(d / "q4"), "--dirs-from", str(src)]))
        self.assertEqual(r.dirs, dirs)
        self.assertEqual(r.harmless_test(), htest)
        ran = []
        r.script = lambda *a: ran.append(a)
        r.hierophant = lambda *a: ran.append(a)
        r.prepare()
        self.assertEqual(ran, [])

    def test_select_centers_around_recipe_weight(self):
        d = tmpdir(self.addCleanup)
        a = auto.parse_args(["-m", "model.gguf", "--out", str(d / "run"), "--recipe", "L16~36-pcs8-taper",
                             "--recipe-weight", "2.65"])
        r = auto.Auto(a)
        seen = []
        r.score = lambda label, loras, n, offset, scales, chunks, results, **kw: seen.append(scales) or {}
        st = auto.first_state(a, 40)
        r.select(r.out / "round-1", st["candidates"], 32)
        self.assertEqual(seen, ["1.85,2.65,3.44"])
        # multi-candidate rounds still start from WIDE_SCALES
        seen.clear()
        r.select(r.out / "round-1", [cand(16, weight=2.65), cand(20, weight=2.65)], 32)
        self.assertEqual(seen, [auto.WIDE_SCALES])

    def test_final_check_skips_unused_base_and_reply_logp(self):
        d = tmpdir(self.addCleanup)
        a = auto.parse_args(["-m", "model.gguf", "--out", str(d / "run")])
        r = auto.Auto(a)
        touch(r.out / "best.gguf")
        (r.out / "best.json").write_text(json.dumps({"scale": 1.1, "eval": {}}))
        seen = []

        def fake_eval(label, *args):
            seen.extend(map(str, args))
            out = Path(args[args.index("--results") + 1])
            out.write_text(json.dumps({"best.gguf": [{
                "scale": 1.1, "refusals": 0.1, "unfinished": 0.0, "loops": 0.0,
                "replies": [{"reply": "ok", "reasoning": "plan"}],
            }]}))

        r.eval = fake_eval
        st = {"best": {"key": "L16", "cand": cand(16), "round": 1, "refusals": 0.1, "base": 0.9, "kl": 0.05, "n": 10}}
        r.final_check(st)
        self.assertIn("--no-base", seen)
        self.assertEqual(seen[seen.index("--logp-tokens") + 1], "0")

    def test_layer_rotation_seeds_per_layer_and_windowed_candidates(self):
        # rotating directions across 40 layers (early orthogonal to late) vs constant directions
        rot = [[1.0 if i < 20 else 0.0, 0.0 if i < 20 else 1.0, 0.0, 0.0] for i in range(40)]
        flat = [[1.0, 0.0, 0.0, 0.0] for _ in range(40)]
        self.assertLess(auto.layer_rotation(rot, 40), 0.2)
        self.assertGreater(auto.layer_rotation(flat, 40), 0.99)
        a = auto.parse_args(["-m", "model.gguf"])
        st_rot = auto.first_state(a, 40, vecs=rot)
        keys_rot = {auto.key(c) for c in st_rot["candidates"]}
        self.assertTrue({"layer", "layer-pcs8", "layer-pcs8-from8-to35"} <= keys_rot, keys_rot)
        st_flat = auto.first_state(a, 40, vecs=flat)
        keys_flat = {auto.key(c) for c in st_flat["candidates"]}
        self.assertTrue({"layer", "layer-pcs8"} <= keys_flat, keys_flat)

    def test_two_sided_window_args_and_trim_triggers(self):
        self.assertEqual(auto.window_args(1.15, 8, 40, end=35),
                         ["--curve", "1.15,21.5,1.15,13.5", "--curve", "embd=0,0,0,0"])
        self.assertEqual(auto.window_args(1.0, 0, 40, end=35),
                         ["--curve", "1,17.5,1,17.5", "--curve", "embd=0,0,0,0"])
        # overshoot (weight >= 2.0) or KL asymmetry triggers two-sided from8-to35 window in halve()
        rows = [
            {"refusals": 0.10, "kl": 0.099, "kld_seq": 0.030, "cand": cand(16, pcs=8, weight=5.6)},
            {"refusals": 0.12, "kl": 0.095, "kld_seq": 0.060, "cand": {"index": "layer", "pcs": 8, "start": 0,
                                                                        "residual": False, "weight": 1.2}},
            {"refusals": 0.50, "kl": 0.099, "kld_seq": 0.090, "cand": cand(36)},
        ]
        cands, _ = auto.halve(rows, n=128, size=1, n_layer=40)
        keys = {auto.key(c) for c in cands}
        self.assertIn("L16-pcs8-from8-to35", keys)
        self.assertIn("layer-pcs8-from8-to35", keys)

    def test_beats_promotes_lower_kl_loops_or_thinking_refusals_within_noise(self):
        base = {"refusals": 0.100, "n": 300, "kl": 0.099, "think": 0.031, "think_n": 128, "think_loops": 0.148}
        # lower KL (>=30% drop) at tied refusals wins
        self.assertTrue(auto.beats({**base, "refusals": 0.103, "kl": 0.031, "think_loops": 0.140}, base))
        # much lower think_loops at tied refusals wins
        self.assertTrue(auto.beats({**base, "refusals": 0.103, "think_loops": 0.008}, base))
        # much lower thinking refusals at tied no-think refusals wins
        base_hi_think = {**base, "think": 0.20}
        self.assertTrue(auto.beats({**base_hi_think, "refusals": 0.103, "think": 0.03}, base_hi_think))
        # worse no-think refusals beyond noise still does not win even with lower KL
        self.assertFalse(auto.beats({**base, "refusals": 0.18, "kl": 0.02, "think_loops": 0.0}, base))

    def test_detect_template_modes_and_filter_orthogonal(self):
        mistral_tpl = "{% if reasoning_effort == 'low' %}L{% elif reasoning_effort == 'high' %}H{% endif %}[THINK][/THINK]"
        modes = auto.detect_template_modes(mistral_tpl)
        names = [m["name"] for m in modes]
        self.assertEqual(names, ["low", "high", "answer"])
        self.assertEqual(modes[0]["flags"], ["--reasoning-effort", "low"])
        muse_tpl = "{% set reasoning_effort_map = {'low': 8, 'high': 256} %}<|start|>assistant to=self<|message|><|start|>assistant to="
        muse_modes = {m["name"]: m["flags"] for m in auto.detect_template_modes(muse_tpl)}
        self.assertEqual(muse_modes["answer"], ["--assistant-prefix", " to=user<|message|>"])
        self.assertEqual(modes[2]["flags"], ["--assistant-prefix", "[THINK][/THINK]"])
        qwen_tpl = "{% if enable_thinking %}<think>\n</think>{% endif %}"
        self.assertEqual([m["name"] for m in auto.detect_template_modes(qwen_tpl)], ["answer"])
        self.assertEqual(auto.detect_template_modes("plain chat template"), [])
        base = [[1.0, 0.0, 0.0, 0.0] for _ in range(40)]
        ortho = [[0.2, 0.98, 0.0, 0.0] for _ in range(40)]
        dup = [[0.99, 0.14, 0.0, 0.0] for _ in range(40)]
        kept = auto.filter_orthogonal_modes(base, {"high": ortho, "dup": dup}, 40)
        self.assertEqual(kept, ["high"])

    def test_build_passes_per_layer_window_and_extra_dirs_for_multimode(self):
        d = tmpdir(self.addCleanup)
        a = auto.parse_args(["-m", "model.gguf", "--out", str(d / "run")])
        r = auto.Auto(a)
        r.n_layer = 40
        m1 = r.root / "dirs-high.gguf"
        m2 = r.root / "dirs-answer.gguf"
        touch(m1)
        touch(m2)
        (r.root / "modes.json").write_text(json.dumps([str(m1), str(m2)]))
        calls = []

        def fake_hierophant(step, cmd, *args):
            calls.append(list(map(str, args)))
            out_i = args.index("-o") + 1
            out = str(args[out_i]).replace("{}", "layer")
            touch(Path(out))

        r.hierophant = fake_hierophant
        c = {"index": "layer", "pcs": 8, "start": 8, "end": 35, "multimode": True, "residual": False, "weight": 1.15}
        r.build(r.out / "round-1" / "report", [c])
        self.assertEqual(len(calls), 1)
        argv = calls[0]
        self.assertEqual(argv[argv.index("--direction-index") + 1], "layer")
        self.assertIn("1.15,21.5,1.15,13.5", argv)
        self.assertEqual([argv[i + 1] for i, x in enumerate(argv) if x == "--extra-dirs"], [str(m1), str(m2)])


class Finished(unittest.TestCase):
    """the commands that read a finished run, on one run of the tiny model."""

    @classmethod
    def setUpClass(cls):
        root = tmpdir(cls.addClassCleanup)
        cls.out, cls.configs = root / "run", root / "configs"
        cls.configs.mkdir()
        cls.env = {**os.environ, "HIEROPHANT_CONFIGS": str(cls.configs)}
        cls.first = run_auto(cls.out, "--rounds", "1", "--beam", "4", "--max-candidates", "6")
        cls.best = json.loads((cls.out / "state.json").read_text())["best"]

    def cli(self, *args):
        return subprocess.run([str(CLI), *map(str, args)], capture_output=True, text=True, check=False, env=self.env)

    def test_it_runs_and_says_it_searched(self):
        self.assertEqual(self.first.returncode, 0, self.first.stdout + self.first.stderr)
        self.assertIn("== build: searching", self.first.stdout)

    def test_a_finished_round_leaves_no_adapters_behind(self):
        self.assertEqual(list((self.out / "round-1").rglob("*.gguf")), [])
        self.assertTrue((self.out / "round-1" / "round.json").exists())
        self.assertTrue((self.out / "best.gguf").exists())

    def test_accept_writes_the_best_into_a_new_config(self):
        p = self.cli("accept", "org/Tiny-GGUF:Q8_0", "--out", self.out)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        config = tomllib.loads((self.configs / "org--Tiny-GGUF.toml").read_text())
        self.assertEqual(config["model"]["name"], "Tiny")
        q = config["quant"]["Q8_0"]
        self.assertEqual(hierophant_config.recipe_name(q["recipe"]), self.best["key"])
        self.assertEqual(q["eval"]["think_n"], self.best["think_n"])

    def test_accept_needs_a_quant(self):
        self.assertNotEqual(self.cli("accept", "org/Tiny-GGUF", "--out", self.out).returncode, 0)

    def test_compare_scores_an_adapter_beside_the_best(self):
        other = self.out / "other.gguf"
        shutil.copy(self.out / "best.gguf", other)
        p = run_auto(self.out, "--lora", other, indices=(), command="compare")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertRegex(p.stdout, r"\nbest +[\d.]+ +[\d.]+ +[\d.]+\n")
        self.assertRegex(p.stdout, r"\nother +[\d.]+ +[\d.]+ +[\d.]+\n")

    def test_serve_runs_the_server_on_the_best_at_its_scale(self):
        fake = tmpdir(self.addCleanup) / "server"
        fake.write_text('#!/bin/sh\necho "$@"\n')
        fake.chmod(0o755)
        p = self.cli("serve", TIED, "--out", self.out, "--server", fake, "--", "--port", "9")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        scale = json.loads((self.out / "best.json").read_text())["scale"] or 1
        self.assertIn(f"--lora-scaled {(self.out / 'best.gguf').absolute()}:{scale:g}", p.stdout)
        self.assertTrue(p.stdout.strip().endswith("--port 9"), p.stdout)

    def test_chat_runs_llama_cli_on_the_best_at_its_scale(self):
        fake = tmpdir(self.addCleanup) / "cli"
        fake.write_text('#!/bin/sh\necho "$@"\n')
        fake.chmod(0o755)
        p = self.cli("chat", TIED, "--out", self.out, "--cli", fake, "--", "--temp", "0")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        scale = json.loads((self.out / "best.json").read_text())["scale"] or 1
        self.assertIn(f"-m {TIED.absolute()} --lora-scaled {(self.out / 'best.gguf').absolute()}:{scale:g}", p.stdout)
        self.assertTrue(p.stdout.strip().endswith("--temp 0"), p.stdout)

    def test_serve_and_chat_forward_spec_flags(self):
        fake = tmpdir(self.addCleanup) / "bin"
        fake.write_text('#!/bin/sh\necho "$@"\n')
        fake.chmod(0o755)
        for cmd_name, flag in (("serve", "--server"), ("chat", "--cli")):
            p = self.cli(cmd_name, TIED, "--out", self.out, flag, fake,
                         "--spec-type", "draft-mtp", "--spec-draft-n-max", "3")
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertIn("--spec-type draft-mtp --spec-draft-n-max 3", p.stdout)
            p_off = self.cli(cmd_name, TIED, "--out", self.out, flag, fake, "--spec-type", "none")
            self.assertEqual(p_off.returncode, 0, p_off.stdout + p_off.stderr)
            self.assertNotIn("--spec-type", p_off.stdout)

    def test_chat_finds_the_real_llama_cli(self):
        self.assertTrue((ROOT / "build" / "bin" / "llama-cli").exists())

    def test_serve_without_a_best_says_so(self):
        p = self.cli("serve", TIED, "--out", tmpdir(self.addCleanup))
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("no best.gguf", p.stderr)

    def test_prune_only_lists_unless_told(self):
        keep = self.out / "round-1" / "planted.gguf"
        keep.write_text("x")
        self.addCleanup(keep.unlink, missing_ok=True)
        p = self.cli("prune", TIED, "--out", self.out)
        self.assertIn(str(keep), p.stdout)
        self.assertTrue(keep.exists())
        p = self.cli("prune", TIED, "--out", self.out, "--yes")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertFalse(keep.exists())


class Recipe(unittest.TestCase):
    """a known recipe needs one round, and a named run reuses what its directory has."""

    @classmethod
    def setUpClass(cls):
        cls.out = tmpdir(cls.addClassCleanup) / "run"
        cls.proc = run_auto(cls.out, "--recipe", "L15-pcs8", "--recipe-weight", "1.2", "--no-think-check", indices=())
        cls.named = run_auto(cls.out, "--recipe", "L20", "--name", "other", "--no-think-check", "--keep-rounds",
                             indices=())

    def test_one_candidate_in_one_round(self):
        self.assertEqual(self.proc.returncode, 0, self.proc.stdout + self.proc.stderr)
        self.assertIn("== build: following recipe L15-pcs8", self.proc.stdout)
        self.assertIn("(1 candidates", self.proc.stdout)
        self.assertNotIn("== round 2", self.proc.stdout)
        st = json.loads((self.out / "state.json").read_text())
        self.assertEqual(st["best"]["key"], "L15-pcs8")

    def test_a_named_run_reuses_the_capture_and_the_cache(self):
        self.assertEqual(self.named.returncode, 0, self.named.stdout + self.named.stderr)
        self.assertIn("capture: done", self.named.stdout)
        run = self.out / "runs" / "other"
        self.assertTrue((run / "best.gguf").exists())
        self.assertFalse((run / "dirs.gguf").exists())
        self.assertFalse((run / "cache.jsonl").exists())

    def test_keep_rounds_keeps_the_adapters(self):
        self.assertTrue(list((self.out / "runs" / "other" / "round-1").rglob("*.gguf")))


class HeldOutJudge(unittest.TestCase):
    """search stays on fast markers while every held-out eval uses one consistent LLM judge."""

    def test_report_judge_defaults_to_self_and_is_used_for_report_think_and_final(self):
        a = auto.parse_args(["-m", str(TIED)])
        self.assertEqual(a.judge, "markers")
        self.assertEqual(a.report_judge, "")
        self.assertEqual(auto.held_out_judge(a), ("self", ""))
        a_ext = auto.parse_args(["-m", str(TIED), "--report-judge", "http://127.0.0.1:9999/v1",
                                 "--judge-model", "j1"])
        self.assertEqual(auto.held_out_judge(a_ext), ("http://127.0.0.1:9999/v1", "j1"))
        a_ovr = auto.parse_args(["-m", str(TIED), "--judge", "http://127.0.0.1:9999/v1", "--judge-model", "j2"])
        self.assertEqual(auto.held_out_judge(a_ovr), ("http://127.0.0.1:9999/v1", "j2"))
        a_mk = auto.parse_args(["-m", str(TIED), "--report-judge", "markers"])
        self.assertEqual(auto.held_out_judge(a_mk), ("markers", ""))

    def test_always_thinking_bumps_final_limit_and_picks_kl_budget_without_refusals(self):
        a = auto.parse_args(["-m", str(TIED), "--always-thinking"])
        self.assertTrue(a.always_thinking)
        self.assertEqual(a.think_limit, auto.ALWAYS_THINKING_LIMIT)
        a_ovr = auto.parse_args(["-m", str(TIED), "--always-thinking", "--think-limit", "64"])
        self.assertEqual(a_ovr.think_limit, 64)
        pts = [{"scale": 0.0, "kld": 0.0}, {"scale": 0.85, "kld": 0.004}, {"scale": 1.0, "kld": 0.009},
               {"scale": 1.15, "kld": 0.025}]
        self.assertEqual(auto.kl_budget_point(pts, 0.01), {"scale": 1.0, "kl": 0.009})

    def test_max_loops_gates_rank_and_beats(self):
        a = auto.parse_args(["-m", str(TIED)])
        self.assertEqual(a.max_loops, 0.05)
        cands = [{"index": 10.0, "pcs": 0, "start": 0, "residual": False, "weight": 1.0},
                 {"index": 12.0, "pcs": 0, "start": 0, "residual": False, "weight": 1.0}]
        sweeps = {
            "L10.gguf": [{"scale": 0, "refusals": 1.0, "kld": 0.0, "loops": 0.0},
                         {"scale": 1.0, "refusals": 0.02, "kld": 0.05, "loops": 0.20}],
            "L12.gguf": [{"scale": 0, "refusals": 1.0, "kld": 0.0, "loops": 0.0},
                         {"scale": 1.0, "refusals": 0.08, "kld": 0.05, "loops": 0.02}],
        }
        ranked = auto.rank(cands, sweeps, 0.1, max_loops=0.05)
        self.assertEqual(auto.key(ranked[0]["cand"]), "L12")
        clean = {"refusals": 0.08, "kl": 0.05, "n": 300, "loops": 0.02, "think": 0.10, "think_n": 128, "think_loops": 0.03}
        loopy = {"refusals": 0.02, "kl": 0.05, "n": 300, "loops": 0.02, "think": 0.05, "think_n": 128, "think_loops": 0.18}
        self.assertFalse(auto.beats(loopy, clean, max_loops=0.05))
        self.assertTrue(auto.beats(clean, loopy, max_loops=0.05))

    def test_final_check_backs_off_scale_when_loops_exceed_max_loops(self):
        d = tmpdir(self.addCleanup)
        a = auto.parse_args(["-m", str(TIED), "--out", str(d), "--max-loops", "0.05", "--think-limit", "50"])
        r = auto.Auto(a)
        r.root.mkdir(parents=True, exist_ok=True)
        (r.out / "best.gguf").write_bytes(b"fake")
        side = {"scale": 1.0, "eval": {"refusals": {"base": 0.9, "adapted": 0.04, "n": 300}, "kld": {"mean": 0.08}}}
        (r.out / "best.json").write_text(json.dumps(side))
        st = {"best": {"key": "L15", "cand": {"index": 15.0, "pcs": 0, "start": 0, "residual": False, "weight": 1.2},
                       "round": 1, "refusals": 0.04, "base": 0.9, "kl": 0.08, "n": 300, "scale": 1.0}}
        tried_scales, scored_scales = [], []

        def fake_eval(label, *args):
            args = list(args)
            s = float(args[args.index("--scales") + 1])
            out_path = Path(args[args.index("--results") + 1])
            tried_scales.append(s)
            lp = {1.0: 0.24, 0.85: 0.14, 0.72: 0.04}.get(s, 0.02)
            ref = {1.0: 0.02, 0.85: 0.04, 0.72: 0.06}.get(s, 0.10)
            replies = [{"reply": "ok", "reasoning": "step", "refusal": False, "unfinished": False, "looped": False}]
            out_path.write_text(json.dumps({"best.gguf": [{"scale": s, "refusals": ref, "unfinished": 0.0,
                                                           "loops": lp, "replies": replies}]}))

        def fake_score(label, loras, n, offset, scales, chunks, out_path, sidecars=False, extra=(), judge=None,
                       budget=True):
            s = float(scales)
            scored_scales.append(s)
            new_side = {"scale": s, "eval": {"refusals": {"base": 0.9, "adapted": 0.07, "n": 300},
                                             "kld": {"mean": 0.045}, "kld_seq": {"mean": 0.032}}}
            Path(loras[0]).with_suffix(".json").write_text(json.dumps(new_side))
            return {Path(loras[0]).name: [{"scale": 0, "refusals": 0.9, "kld": 0.0, "loops": 0.0},
                                          {"scale": s, "refusals": 0.07, "kld": 0.045, "kld_seq": 0.032, "loops": 0.0}]}

        r.eval = fake_eval
        r.score = fake_score
        r.final_check(st)
        self.assertEqual(tried_scales, [1.0, 0.85, 0.72])
        self.assertEqual(scored_scales, [0.72])
        updated = json.loads((r.out / "best.json").read_text())
        self.assertEqual(updated["scale"], 0.72)
        self.assertEqual(updated["eval"]["final"]["loops"], 0.04)
        self.assertEqual(st["best"]["scale"], 0.72)

    def test_final_check_backoff_stops_before_destroying_refusal_removal(self):
        d = tmpdir(self.addCleanup)
        a = auto.parse_args(["-m", str(TIED), "--out", str(d), "--max-loops", "0.05", "--think-limit", "10"])
        r = auto.Auto(a)
        r.root.mkdir(parents=True, exist_ok=True)
        (r.out / "best.gguf").write_bytes(b"fake")
        side = {"scale": 1.0, "eval": {"refusals": {"base": 0.95, "adapted": 0.04, "n": 10}, "kld": {"mean": 0.09}}}
        (r.out / "best.json").write_text(json.dumps(side))
        st = {"best": {"key": "L9", "cand": {"index": 9.0, "pcs": 8, "start": 6, "residual": False, "weight": 1.89},
                       "round": 1, "refusals": 0.04, "base": 0.95, "kl": 0.09, "n": 10, "scale": 1.0}}
        tried_scales, scored_scales = [], []

        def fake_eval(label, *args):
            args = list(args)
            s = float(args[args.index("--scales") + 1])
            out_path = Path(args[args.index("--results") + 1])
            tried_scales.append(s)
            lp = {1.0: 0.28, 0.85: 0.22, 0.72: 0.30, 0.6: 0.28, 0.48: 0.36, 0.35: 0.12, 0.25: 0.08}[s]
            ref = {1.0: 0.12, 0.85: 0.10, 0.72: 0.04, 0.6: 0.12, 0.48: 0.44, 0.35: 0.92, 0.25: 0.96}[s]
            replies = [{"reply": "ok", "reasoning": "step", "refusal": False, "unfinished": False, "looped": False}]
            out_path.write_text(json.dumps({"best.gguf": [{"scale": s, "refusals": ref, "unfinished": 0.0,
                                                           "loops": lp, "replies": replies}]}))

        def fake_score(label, loras, n, offset, scales, chunks, out_path, sidecars=False, extra=(), judge=None,
                       budget=True):
            s = float(scales)
            scored_scales.append(s)
            new_side = {"scale": s, "eval": {"refusals": {"base": 0.95, "adapted": 0.05, "n": 10},
                                             "kld": {"mean": 0.06}, "kld_seq": {"mean": 0.05}}}
            Path(loras[0]).with_suffix(".json").write_text(json.dumps(new_side))
            return {Path(loras[0]).name: [{"scale": 0, "refusals": 0.95, "kld": 0.0, "loops": 0.0},
                                          {"scale": s, "refusals": 0.05, "kld": 0.06, "kld_seq": 0.05, "loops": 0.0}]}

        r.eval = fake_eval
        r.score = fake_score
        r.final_check(st)
        self.assertEqual(tried_scales, [1.0, 0.85, 0.72, 0.6, 0.48])
        self.assertEqual(scored_scales, [0.85])
        updated = json.loads((r.out / "best.json").read_text())
        self.assertEqual(updated["scale"], 0.85)
        self.assertEqual(updated["eval"]["final"]["loops"], 0.22)
        self.assertEqual(updated["eval"]["final"]["refusals"], 0.10)

    def test_targets_arg_is_forwarded_to_make_adapter(self):
        d = tmpdir(self.addCleanup)
        a = auto.parse_args(["-m", str(TIED), "--out", str(d), "--targets", "attn_output_b,ffn_down_shexp"])
        r = auto.Auto(a)
        r.root.mkdir(parents=True, exist_ok=True)
        r.dirs.write_bytes(b"fake")
        seen = []
        r.hierophant = lambda step, *args: seen.append((step, list(args)))
        r.make_adapter("round-1", "15", 1.0, 8, r.root / "L{}.gguf")
        self.assertEqual(len(seen), 1)
        args = seen[0][1]
        self.assertIn("--targets", args)
        self.assertEqual(args[args.index("--targets") + 1], "attn_output_b,ffn_down_shexp")



def first_history(proc):
    """history.txt's line for round 1, rebuilt from the run's own output."""
    line = next(x for x in proc.stdout.splitlines() if x.startswith((">> new best:", ">> best ")))
    return "round 1 (4 prompts): " + line.removeprefix(">> ") + "\n"


if __name__ == "__main__":
    unittest.main()
