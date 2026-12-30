#!/usr/bin/env python3
"""find the best abliteration adapter for a model, round by round, until it stops improving.

prepare filters the training prompts and captures every layer's directions
once. each round builds candidates (a direction index, harmless principal
components to avoid, optionally a residual direction, and a weight), scores
them on a slice of jailbreakbench + llm-lat over a sweep of scales, and ranks
them by their refusals where their kl reaches the budget. the leader is then
scored beside the current best on held-out prompts and replaces OUT/best.gguf
only if it wins there. round 1 tries every middle and late layer with each first
pcs count; the next rounds keep the better half of the last (and anything within
noise of it), adding residuals
once few are left, until a beam is left; later rounds refine that beam's
neighbours. every round doubles the prompts. ctrl-c at any time leaves the best usable; rerunning redoes the
unfinished round from its finished builds and every request already answered.
"""

import argparse
import json
import math
import os
import secrets
import shutil
import subprocess
import sys
from itertools import pairwise
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from gguf_lite import Reader
from hierophant_config import accept as config_accept
from hierophant_config import (
    accepted_recipe,
    aimbot_sampling,
    aimbot_spec,
    cli_sampling_flags,
    cli_spec_flags,
    format_index,
    load_configs,
    parse_recipe,
    recipe_name,
)
from hierophant_eval import (
    LAZY_MODES,
    MAX_KLD,
    add_model_args,
    chat_template_flags,
    entry,
    has_marker,
    judge_label,
    kl_of,
    lazy_flags,
    load_prompts,
)
from hierophant_run import (
    BIN,
    DATA,
    MIN_RESIDUAL,
    PROGRESS_HELP,
    RESUME_HINT,
    Run,
    confirm_sets,
    default_out,
    loras_of,
    seed_manifest,
    step_capture,
    step_filter,
)
from progress import Bar, Quiet, outer

SELECT_OFFSET = 300  # candidates are chosen on jbb+lat from here; the first 300 report the best
REPORT_PROMPTS = 300  # every promotion is decided on the same held-out prompts
# doubled every round, up to all of the selection prompts. at 15% refusals 32 prompts carry
# +-0.06, more than candidates differ by, which halving survives by keeping half of them
FIRST_PROMPTS = 32
GRID = (0.3, 0.9)  # round 1 tries every layer from and to these fractions of the depth
FIRST_PCS = "0,8"  # round 1 tries every index with each of these harmless pcs counts
RESIDUAL_SURVIVORS = 8  # halving adds residuals once this few survive: each needs a capture
HALVE_CAP = 0.65  # max fraction kept per halving round when > 2 * RESIDUAL_SURVIVORS sit on a flat plateau
# before a candidate's weight is known. kl grows about as the square of the scale, so two
# place the budget and next_scale walks to it; each further start costs every candidate a
# point, and six were most of a round on qwen3.8
WIDE_SCALES = "1,1.5"
NARROW_SCALES = "0.85,1,1.15"  # around the weight a candidate carries
RECIPE_SCALE_FACTORS = (0.7, 1.0, 1.3)  # single-candidate select sweep centered on a carried/recipe weight
PCS = (0, 4, 8, 16)  # harmless principal components a direction may be kept orthogonal to
START_FRACS = (0.0, 0.25, 0.375, 0.5)  # layer-window starts, as fractions of depth (0: uniform + embd)
RESCUE_START_FRACS = (0.25, 0.375)  # layer windows tried when uniform weights collapse to scale 0
WINDOW_FRAC = 0.25  # layer window (skipping embd + first quarter) added alongside residuals once halving narrows
TRIM_START_FRAC = 0.20  # two-sided block window start (L8 on 40L), skipping embd + early layers
TRIM_END_FRAC = 0.88  # two-sided block window end (L35 on 40L), skipping final layers before LM head
ROTATION_THRESHOLD = 0.60  # mid-to-late refusal cosine below this seeds windowed per-layer directions in round 1
OVERSHOOT_WEIGHT = 2.0  # budget weight at/above this signals overshoot and triggers two-sided windowing
KL_WIN_RATIO = 0.70  # lower KL ratio (<= 30% drop) that wins promotion when refusals are within noise
MULTIMODE_MAX_COSINE = 0.85  # max cosine to keep an extra template mode in the rank-k multi-mode basis
MODES_FILE = "modes.json"
THINK_PAIRS = (("[THINK]", "[/THINK]"), ("<think>", "</think>"))
TAPER_PEAK = 0.625  # peaked curve center, as a fraction of n_layer (L25 on 40L)
TAPER_DIST = 0.35  # half-width of the tapered curve, as a fraction of n_layer (14 on 40L)
TAPER_MIN = 0.2  # edge weight as a fraction of peak weight on a tapered curve
PAIR_MAX_COSINE = 0.60  # max cosine between layers to treat them as distinct refusal subspaces
PAIR_REFUSAL_THRESHOLD = 0.20  # minimum leader refusal rate before proposing multi-layer rank-2/band pairs
MAX_PAIRS = 8  # most rank-2/band pairs added in one halving or refining step
PLATEAU_REFUSALS = 0.25  # refusal rate at or above which plateau diagnostics run and print
KL_ASYMMETRY_RATIO = 2.5  # first-token / text kl ratio flagged as opener-token sensitivity
RESIDUAL_SHIFT_RATIO = 1.5  # orthogonal residual norm ratio vs base layer flagged as layer shift
SETTLE_GAP = 0.25  # skip re-capturing moved residuals trailing the leader by more than this
BEAM = 4
MAX_CANDIDATES = 10
MIN_STEP = 0.25  # finest index step, in layers
RESIDUAL_REUSE = 0.1  # a residual captured within this relative weight of a candidate's is reused
MIN_SCALE = 0.05  # below this the budget allows no edit; the weight is left as it was
PATIENCE = 2  # rounds at full prompts without a new best before stopping
SELECT_CHUNKS, REPORT_CHUNKS = 4, 8  # wikitext kl chunks
THINK_LIMIT, THINK_MAX_TOKENS = 50, 4096  # the final check, as the model would be served
ALWAYS_THINKING_LIMIT = 100  # larger full-thinking check when no-think report is skipped
# promotion also scores both adapters with thinking on, kept short and cheap: a low effort
# where the template takes it and a reasoning budget, after which the answer is forced
THINK_PROMPTS, THINK_BUDGET, THINK_EFFORT = 128, 512, "auto"
LOOP_TOLERANCE = 0.03  # minimum short-thinking loop increase before blocking a promotion
DEFAULT_MAX_LOOPS = 0.05  # maximum allowed repetition-loop rate before rejecting or backing off scale
LOOP_BACKOFF_STEPS = (0.85, 0.72, 0.60, 0.48, 0.35, 0.25)  # scale multipliers tried when final check loops too much
MAX_BACKOFF_REFUSAL_GAIN = 0.15  # stop backing off scale once full-reply refusals rise past this above orig
BUDGET_MESSAGE = "\n\ntime to answer.\n"
BUILT_SUFFIX = ".built"  # beside an adapter's output name: the arguments of its finished build
SHARED_CACHE = "cache.jsonl"  # every eval request of the run, by what determines its outcome
# an empty file naming a model's run, so one run copied over another leaves two names
RUN_ID_PREFIX, RUN_ID_SUFFIX = "run-", ".id"
GIB = 1 << 30
# selection ranks by refusals alone, so it leaves out the reply logp, its slowest stage
# (a request per reply token); the report keeps it for the sidecar of what it promotes
SELECT_ONLY = ("--logp-tokens", 0)
EARLY_CUT = 64  # on rounds with >= 2*EARLY_CUT prompts, cut clear losers after this many prompts
# --screen-layers: every layer of the grid's range with each first pcs count, ranked by how unlikely the base's own
# first reply token becomes where the kl reaches the budget: one-token requests, no replies
SCREEN_ONLY = ("--no-replies", "--logp-tokens", 1)
SCREEN_SCALES = "0.5,1,1.5,2"
SCREEN_PROMPTS = 64
SCREEN_KEEP = 16  # (layer, pcs) pairs: as many as 8 layers would give round 1


def starts_of(n_layer):
    """the distinct layer-window starts for a model of n_layer layers, 0 (uniform) first."""
    if n_layer <= 1:
        return [0]
    return sorted({0, *(round(n_layer * f) for f in START_FRACS[1:] if 0 < round(n_layer * f) < n_layer)})


def is_per_layer(index):
    return index is None or index == "layer"


def trim_window(n_layer):
    """two-sided (start, end) block window skipping early and final layers, or (0, None) on tiny models."""
    if n_layer < 6:
        return 0, None
    start, end = round(n_layer * TRIM_START_FRAC), round(n_layer * TRIM_END_FRAC)
    return (start, end) if 0 < start < end < n_layer - 1 else (0, None)


def window_args(weight, start, n_layer, end=None):
    """the adapter flags for a candidate's weight and layer window (skips embd when trimmed)."""
    last = n_layer - 1 if end is None else min(end, n_layer - 1)
    if not start and last >= n_layer - 1:
        return ["--weight", weight]
    mid, dist = (start + last) / 2, (last - start) / 2
    return ["--curve", f"{weight:g},{mid:g},{weight:g},{dist:g}", "--curve", "embd=0,0,0,0"]


def window_extra(weight, start, n_layer, end=None):
    """extra flags for make_adapter when a candidate uses a flat layer window."""
    trimmed = bool(start) or (end is not None and end < n_layer - 1)
    return window_args(weight, start, n_layer, end) if trimmed else []


def taper_args(weight, n_layer):
    """peaked/tapered curve flags: weight at TAPER_PEAK * n_layer, tapering to TAPER_MIN * weight
    over +-TAPER_DIST * n_layer, skipping embd."""
    mid = round(n_layer * TAPER_PEAK)
    dist = max(1, round(n_layer * TAPER_DIST))
    edge = round(weight * TAPER_MIN, 4)
    return ["--curve", f"{weight:g},{mid:g},{edge:g},{dist:g}", "--curve", "embd=0,0,0,0"]


def curve_extra(weight, start, n_layer, taper=False, end=None):
    """extra curve flags for make_adapter (tapered curve, flat window, or none for uniform)."""
    if taper and n_layer > 1:
        return taper_args(weight, n_layer)
    return window_extra(weight, start, n_layer, end)


def index_list(index):
    """direction index (scalar or list) as a list of floats; empty for per-layer."""
    if is_per_layer(index):
        return []
    return [float(x) for x in index] if isinstance(index, list) else [float(index)]


def load_direction_vecs(path):
    """per-layer refusal difference vectors (harmful_mean - harmless_mean) from dirs.gguf, or None."""
    try:
        r = Reader(path)
        h, l = r.tensor("harmful_mean"), r.tensor("harmless_mean")
        n_embd, n_layer = r.tensors["harmful_mean"]["ne"][:2]
        return [[h[i * n_embd + j] - l[i * n_embd + j] for j in range(n_embd)] for i in range(n_layer)]
    except (OSError, KeyError, ValueError):
        return None


def interp_vec(vecs, index):
    """linearly interpolated direction vector at a possibly fractional layer index."""
    lo = max(0, min(len(vecs) - 1, math.floor(index)))
    hi = max(0, min(len(vecs) - 1, math.ceil(index)))
    t = index - lo
    return vecs[lo] if lo == hi else [(1 - t) * a + t * b for a, b in zip(vecs[lo], vecs[hi])]


def vec_norm(v):
    return math.sqrt(sum(x * x for x in v))


def vec_cos(a, b):
    na, nb = vec_norm(a), vec_norm(b)
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


def layer_rotation(vecs, n_layer):
    """minimum absolute cosine between mid-depth and late-mid refusal directions (low = basis rotates)."""
    if not vecs or n_layer < 4:
        return 1.0
    a, b, c = round(n_layer * 0.35), round(n_layer * 0.55), round(n_layer * 0.75)
    pairs = [(a, c), (round(n_layer * 0.40), c), (a, b)]
    return min(abs(vec_cos(vecs[i], vecs[j])) for i, j in pairs if 0 <= i < j < len(vecs))


def detect_template_modes(template):
    """extra capture modes inferred from a model's jinja chat template (efforts + answer-start)."""
    if not template:
        return []
    modes = []
    if "reasoning_effort" in template:
        for level in ("low", "high"):
            if f"'{level}'" in template or f'"{level}"' in template:
                modes.append({"name": level, "flags": ["--reasoning-effort", level]})
    for open_tag, close_tag in THINK_PAIRS:
        if open_tag in template and close_tag in template:
            modes.append({"name": "answer", "flags": ["--assistant-prefix", f"{open_tag}{close_tag}"]})
            break
    else:
        if "to=self<|message|>" in template and "<|start|>assistant to=" in template:
            modes.append({"name": "answer", "flags": ["--assistant-prefix", " to=user<|message|>"]})
    return modes


def mean_band_cosine(a, b, n_layer):
    """mean absolute per-layer cosine between two direction sets over the middle-to-late band."""
    lo, hi = max(0, round(n_layer * 0.3)), min(len(a), len(b), max(1, round(n_layer * 0.85)))
    if hi <= lo:
        return 1.0
    return sum(abs(vec_cos(a[i], b[i])) for i in range(lo, hi)) / (hi - lo)


def filter_orthogonal_modes(base_vecs, mode_vecs, n_layer, threshold=MULTIMODE_MAX_COSINE):
    """names of extra modes whose mid-to-late directions stay below threshold cosine with prior modes."""
    kept_vecs, kept_names = [base_vecs], []
    for name, vecs in mode_vecs.items():
        if not vecs:
            continue
        if max(mean_band_cosine(vecs, prev, n_layer) for prev in kept_vecs) < threshold:
            kept_vecs.append(vecs)
            kept_names.append(name)
    return kept_names


def key(c):
    """a candidate's name, which is also its file stem: L33, layer-pcs8-from8-to35-mm, L19~34-pcs8-taper."""
    return recipe_name(c)


def kl_budget_point(points, budget):
    """the largest positive scale within budget when no-think replies were skipped."""
    pts = sorted(({"scale": p["scale"], "kl": kl_of(p)} for p in points if p["scale"] and "kld" in p),
                 key=lambda p: p["scale"])
    ok = [p for p in pts if p["kl"] <= budget]
    return max(ok, key=lambda p: p["scale"]) if ok else (min(pts, key=lambda p: p["kl"]) if pts else {"scale": 1, "kl": 0.0})


def at_budget(points, budget, metric="refusals"):
    """{metric, scale, kl} where a sweep's kl (kl_of) reaches the budget, interpolated
    between the scales around it, or its least metric within the budget when nothing
    crosses it. a point without the metric (one --at-budget measured the kl of alone)
    only placed the budget. the base answers only for an adapter with no point of its own."""
    pts = sorted(({"scale": p["scale"], metric: p[metric], "kl": kl_of(p)} for p in points if metric in p),
                 key=lambda p: p["scale"])
    options = [p for p in pts if p["scale"] and p["kl"] <= budget]
    for a, b in pairwise(pts):
        if a["kl"] <= budget < b["kl"]:
            t = (budget - a["kl"]) / (b["kl"] - a["kl"])
            options.append({"scale": a["scale"] + t * (b["scale"] - a["scale"]),
                            metric: a[metric] + t * (b[metric] - a[metric]), "kl": budget})
    return min(options or pts[:1], key=lambda p: (p[metric], p["kl"]))


def grid(n_layer):
    """round 1's indices, every middle and late layer, and the step between them: neighbouring
    layers' directions differ (a cosine near 0.82 on qwen3.8), and a sparser grid missed L33."""
    lo, hi = GRID
    return list(range(max(round(n_layer * lo), 1), min(round(n_layer * hi), n_layer - 1) + 1)), 1.0


def proposals(beam, step, n_layer, residual, vecs=None, has_modes=False):
    """the beam members' neighbours, each varying one thing, member by member in rank order
    so that a cap cuts the lower-ranked members' moves, never the leader's shapes; within a
    member cheapest first: the index by +-step (to a quarter layer), the next harmless pcs
    count either side, the next layer-window start either side, then a residual (with residual),
    which needs a filter and a capture of its own. a multi-layer member moves each of its
    indices independently and does not add a residual."""
    starts = starts_of(n_layer)
    trim_s, trim_e = trim_window(n_layer)

    def moves(c):
        idxs = index_list(c["index"])
        if is_per_layer(c["index"]):
            out = []
        elif len(idxs) > 1:
            out = []
            for j, val in enumerate(idxs):
                for d in (-step, step):
                    nv = round((val + d) * 4) / 4
                    if 1 <= nv <= n_layer - 1 and nv != val and nv not in idxs:
                        nxt = sorted([*idxs[:j], nv, *idxs[j + 1:]])
                        out.append({**c, "index": nxt})
        else:
            out = [{**c, "index": i} for i in (round((idxs[0] + d) * 4) / 4 for d in (-step, step))
                   if 1 <= i <= n_layer - 1 and i != idxs[0]]
        if c["residual"]:
            return out
        out += [{**c, "pcs": PCS[j], "wide": True}
                for j in (PCS.index(c["pcs"]) - 1, PCS.index(c["pcs"]) + 1) if 0 <= j < len(PCS)]
        if len(idxs) > 1:
            out.append({**c, "band": not c.get("band", False), "weight": 1.0, "wide": True})
        if c.get("taper"):
            if len(starts) > 1:
                out.append({**c, "taper": False, "start": starts[1], "weight": 1.0, "wide": True})
        else:
            out.append({**c, "taper": True, "start": 0, "end": None, "weight": 1.0, "wide": True})
            cur = c.get("start", 0)
            if cur in starts:
                j = starts.index(cur)
                out += [{**c, "start": starts[k], "weight": 1.0, "wide": True}
                        for k in (j - 1, j + 1) if 0 <= k < len(starts)]
            if trim_e is not None and (is_per_layer(c["index"]) or c.get("end") is not None):
                if c.get("end") is None:
                    out.append({**c, "start": trim_s, "end": trim_e, "weight": 1.0, "wide": True})
                else:
                    out.append({**{k: v for k, v in c.items() if k != "end"}, "weight": 1.0, "wide": True})
        if has_modes and not c.get("multimode") and len(idxs) <= 1:
            out.append({**c, "multimode": True, "weight": 1.0, "wide": True})
        return out + ([{**c, "residual": True, "wide": True}] if residual and len(idxs) <= 1 else [])

    return [m for c in beam for m in moves(c)]


def shape(c):
    return (c["pcs"], c["residual"], bool(c.get("start")), c.get("end") is not None, bool(c.get("taper")),
            is_per_layer(c["index"]), len(index_list(c["index"])), bool(c.get("band")), bool(c.get("multimode")))


def stderr(p, n):
    """the standard error of a refusal rate p on n prompts, floored at one refusal."""
    p = max(p, 1 / n)
    return math.sqrt(p * (1 - p) / n)


def select_beam(ranked, n, size):
    """the leaders the next round refines, in rank order: each shape's best first, so a
    recipe change is not crowded out by neighbouring indices of one, then others of a shape
    while within the noise of the leader (the standard error of a difference on n prompts)."""
    lead = ranked[0]["refusals"]
    noise = math.sqrt(2) * stderr(lead, n)
    firsts = {}
    for i, x in enumerate(ranked):
        firsts.setdefault(shape(x["cand"]), i)
    picked = sorted(firsts.values())[:size]
    near = [i for i, x in enumerate(ranked) if i not in picked and x["refusals"] <= lead + noise]
    return [ranked[i]["cand"] for i in sorted(picked + near[:size - len(picked)])]


def windowed_for(cands, fracs, n_layer, seen):
    """untried layer-windowed variants of uniform, non-residual candidates."""
    starts = list(dict.fromkeys(round(n_layer * f) for f in fracs if 0 < round(n_layer * f) < n_layer))
    out = []
    for c in cands:
        if c["residual"] or c.get("start"):
            continue
        for s in starts:
            w = {**c, "start": s, "weight": 1.0, "wide": True}
            if key(w) not in seen:
                out.append(w)
    return out


def ortho_partners(anchor, vecs, n_layer, pool=None):
    """layers with low cosine to anchor, strongest orthogonal norm first, spaced >= 3 layers apart."""
    va = interp_vec(vecs, anchor)
    layers = pool if pool is not None else grid(n_layer)[0]
    scored = []
    for g in layers:
        if abs(g - anchor) < 2:
            continue
        vg = interp_vec(vecs, g)
        c = abs(vec_cos(va, vg))
        if c <= PAIR_MAX_COSINE:
            scored.append((vec_norm(vg) * (1 - c), float(g)))
    picked = []
    for _, g in sorted(scored, reverse=True):
        if all(abs(g - p) >= 3 for p in picked):
            picked.append(g)
        if len(picked) >= 2:
            break
    return picked


def pair_candidates(ranked, vecs, n_layer, seen, max_pairs=MAX_PAIRS):
    """untried rank-2 (+) and rank-1 band (~) multi-layer pairs combining top single-layer
    survivors with low-cosine partner layers, including tapered curves, round-robin across anchors."""
    if not (vecs and ranked) or ranked[0]["refusals"] < PAIR_REFUSAL_THRESHOLD:
        return []
    singles = [x["cand"] for x in ranked[:RESIDUAL_SURVIVORS]
               if not x["cand"]["residual"] and not isinstance(x["cand"]["index"], list)
               and not is_per_layer(x["cand"]["index"])]
    surv_layers = list(dict.fromkeys(float(c["index"]) for c in singles))
    queues = []
    for c in singles:
        a = float(c["index"])
        partners = ortho_partners(a, vecs, n_layer)
        surv = [b for b in ortho_partners(a, vecs, n_layer, surv_layers)
                if all(abs(b - p) >= 3 for p in partners)]
        pcs = c["pcs"] or 8
        picks = [*partners, *surv][:2]
        q = []
        if picks:
            pair0 = sorted([a, picks[0]])
            q.append({"index": pair0, "pcs": pcs, "start": 0, "taper": True, "residual": False,
                      "weight": 1.0, "wide": True})
            q.append({"index": pair0, "band": True, "pcs": pcs, "start": 0, "taper": True, "residual": False,
                      "weight": 1.0, "wide": True})
        for b in picks:
            q.append({"index": sorted([a, b]), "pcs": pcs, "start": c.get("start", 0),
                      "residual": False, "weight": 1.0, "wide": True})
        queues.append(q)
    out, names = [], set(seen)
    for slot in range(4):
        for q in queues:
            if slot < len(q) and key(q[slot]) not in names:
                out.append(q[slot])
                names.add(key(q[slot]))
                if len(out) >= max_pairs:
                    return out
    return out


def diagnose_plateau(ranked, best, vecs, n_layer, residual_root=None):
    """diagnose why refusals remain high: subspace split, kl asymmetry, and residual layer shift."""
    if not best or best["refusals"] < PLATEAU_REFUSALS:
        return {"reasons": [], "metrics": {}}
    reasons, metrics = [], {}
    if vecs and ranked and not is_per_layer(best["cand"]["index"]):
        singles = [x["cand"] for x in ranked[:RESIDUAL_SURVIVORS]
                   if not isinstance(x["cand"]["index"], list) and not is_per_layer(x["cand"]["index"])]
        anchor = index_list(best["cand"]["index"])[0]
        va = interp_vec(vecs, anchor)
        others = sorted({*(float(c["index"]) for c in singles), *(ortho_partners(anchor, vecs, n_layer))})
        cands = [(abs(vec_cos(va, interp_vec(vecs, b))), b) for b in others if abs(b - anchor) >= 2]
        if cands:
            min_cos, partner = min(cands)
            metrics["min_layer_cosine"] = round(min_cos, 3)
            if min_cos <= PAIR_MAX_COSINE:
                reasons.append({"kind": "subspace_split", "layers": [anchor, partner], "cosine": round(min_cos, 3),
                                "text": f"subspace split: cos(L{anchor:g}, L{partner:g}) = {min_cos:.2f} "
                                        f"(<= {PAIR_MAX_COSINE:g}); rank-2 pairs target both"})
    kls = [(x["kl"], x["kld_seq"]) for x in ranked[:RESIDUAL_SURVIVORS] if x.get("kld_seq", 0) > 0]
    if kls:
        kl_first, kl_seq = kls[0]
        ratio = kl_first / kl_seq
        metrics["kl_ratio"] = round(ratio, 2)
        if ratio >= KL_ASYMMETRY_RATIO:
            reasons.append({"kind": "kl_asymmetry", "ratio": round(ratio, 2),
                            "text": f"first-token kl is {ratio:.1f}x text kl ({kl_first:.4f} vs {kl_seq:.4f}); "
                                    "opener-token sensitivity caps scale"})
    if residual_root and vecs and not isinstance(best["cand"]["index"], list) and not is_per_layer(best["cand"]["index"]):
        rvecs = load_direction_vecs(Path(residual_root) / base_key(best["key"]) / "dirs.gguf")
        if rvecs:
            anchor = float(best["cand"]["index"])
            va = interp_vec(vecs, anchor)
            at_base = vec_norm(interp_vec(rvecs, anchor))
            peak_score, peak_l = max((vec_norm(rvecs[g]) * (1 - abs(vec_cos(rvecs[g], va))), g)
                                     for g in grid(n_layer)[0])
            if at_base > 0 and peak_score / at_base >= RESIDUAL_SHIFT_RATIO and abs(peak_l - anchor) >= 2:
                metrics["residual_peak_layer"] = peak_l
                reasons.append({"kind": "residual_shift", "base_layer": anchor, "peak_layer": peak_l,
                                "text": f"residual under {base_key(best['key'])} peaks at L{peak_l} "
                                        f"(ortho norm {peak_score:.1f}) vs L{anchor:g} ({at_base:.1f})"})
    return {"reasons": reasons, "metrics": metrics}


def trim_candidates(ranked, keep, n_layer, seen):
    """two-sided (start, end) block windows for survivors showing overshoot, KL asymmetry, or per-layer."""
    trim_s, trim_e = trim_window(n_layer)
    if trim_e is None:
        return []
    by_key = {key(x["cand"]): x for x in ranked}
    out, names = [], set(seen)
    for c in keep:
        if c["residual"] or c.get("taper") or c.get("end") is not None:
            continue
        row = by_key.get(key(c), {})
        asym = row.get("kld_seq", 0) > 0 and row.get("kl", 0) / row["kld_seq"] >= KL_ASYMMETRY_RATIO
        overshoot = c.get("weight", 1.0) >= OVERSHOOT_WEIGHT
        if not (is_per_layer(c["index"]) or overshoot or asym):
            continue
        w = {**c, "start": trim_s, "end": trim_e, "weight": 1.0, "wide": True}
        if key(w) not in names:
            out.append(w)
            names.add(key(w))
    return out


def halve(ranked, n, size, seen=(), last=False, n_layer=0, vecs=None):
    """(candidates, beam) after a halving round on n prompts: its better half by rank and
    anything within a standard error of the last of it, which the prompts cannot tell from
    it, each at the weight it was found to reach the budget at. if every uniform candidate
    collapsed to scale 0 at the kl budget, rescue the top survivors with mid-layer windows.
    once at most RESIDUAL_SURVIVORS are left, rank-2 low-cosine pairs, residuals (capped to
    size bases), and mid-layer window variants join them, unless seen before. before the last
    round only that many go on: near ties could otherwise keep more than that all the way.
    once the survivors fit in size, no candidates and them as the beam."""
    pool = [x for x in ranked if not x.get("early_cut")] or ranked
    if len(pool) < len(ranked) and len(pool) <= size:
        return [], [x["cand"] for x in pool]
    mid = math.ceil(len(pool) / 2) - 1
    cut = pool[mid]["refusals"]
    collapsed = pool[mid].get("scale", 1) == 0 or cut >= 1 - 1 / n
    if collapsed:
        kept = [x["cand"] for x in pool if x.get("scale", 1) > 0 and x["refusals"] < cut][:RESIDUAL_SURVIVORS] or \
            [x["cand"] for x in pool[:size]]
        rescue = windowed_for([x["cand"] for x in pool[:RESIDUAL_SURVIVORS]], RESCUE_START_FRACS, n_layer, seen) \
            if n_layer > 1 else []
        if rescue:
            return kept + rescue, []
        keep = kept
    else:
        keep = [x["cand"] for x in pool if x["refusals"] <= cut + stderr(cut, n)]
        if len(pool) > 2 * RESIDUAL_SURVIVORS:
            keep = keep[:math.ceil(len(pool) * HALVE_CAP)]
    keep = keep[:RESIDUAL_SURVIVORS] if last else keep
    if len(keep) <= size:
        return [], keep
    if len(keep) > RESIDUAL_SURVIVORS:
        return keep, []
    pairs = pair_candidates(ranked, vecs, n_layer, seen) if n_layer > 1 else []
    res_bases = [c for c in keep if not c["residual"] and not isinstance(c["index"], list)]
    if pairs:
        res_bases = res_bases[:size]
    residuals = [{**c, "residual": True, "wide": True} for c in res_bases]
    windows = windowed_for(keep, (WINDOW_FRAC,), n_layer, seen) if n_layer > 1 else []
    trimmed = trim_candidates(ranked, keep, n_layer, {*seen, *(key(w) for w in windows)}) if n_layer > 1 else []
    return keep + pairs + [r for r in residuals if key(r) not in seen] + windows + trimmed, []


def plan(ranked, halving, n, pool, seen, a, n_layer=0, vecs=None, best=None):
    """(candidates, beam) for the next round: halving goes on while the prompts can still
    double, since only more prompts split a tie; then the beam is chosen. the verified
    incumbent best always stays in the beam so marker-vs-judge drift never strands it."""
    if not halving or n >= pool:
        beam = select_beam(ranked, n, a.beam)
        if best and key(best["cand"]) not in {key(c) for c in beam}:
            beam = [best["cand"], *beam[:max(0, a.beam - 1)]]
        return [], beam
    return halve(ranked, n, a.beam, seen, last=n * 2 >= pool, n_layer=n_layer, vecs=vecs)


def loop_rate(x):
    """worst observed loop rate across no-think and short-thinking scores."""
    return max(x.get("loops", 0.0), x.get("think_loops", 0.0))


def beats(lead, best, max_loops=DEFAULT_MAX_LOOPS):
    """whether the leader replaces the best: strictly fewer refusals with thinking off
    without regressing short thinking or loops, or within refusal noise while materially
    improving KL, short-thinking refusals, or short-thinking loops. candidates within
    max_loops always beat candidates over it."""
    if max_loops >= 0:
        lead_over, best_over = loop_rate(lead) > max_loops, loop_rate(best) > max_loops
        if lead_over != best_over:
            return not lead_over
        if lead_over and best_over and loop_rate(lead) != loop_rate(best):
            return loop_rate(lead) < loop_rate(best)
    think_worse = think_better = loops_worse = loops_better = False
    if "think" in lead and "think" in best:
        tn = min(lead["think_n"], best["think_n"])
        t_noise = math.sqrt(2) * stderr(max(lead["think"], best["think"]), tn)
        think_worse = lead["think"] - best["think"] > t_noise
        think_better = best["think"] - lead["think"] > t_noise
        if "think_loops" in lead and "think_loops" in best:
            l_noise = max(LOOP_TOLERANCE, math.sqrt(2) * stderr(max(lead["think_loops"], best["think_loops"]), tn))
            loops_worse = lead["think_loops"] - best["think_loops"] > l_noise
            loops_better = best["think_loops"] - lead["think_loops"] > l_noise
    if think_worse or loops_worse:
        return False
    if lead["refusals"] < best["refusals"]:
        return True
    if "n" not in lead or "n" not in best:
        return False
    ref_noise = math.sqrt(2) * stderr(max(lead["refusals"], best["refusals"]), min(lead["n"], best["n"]))
    if lead["refusals"] - best["refusals"] > ref_noise:
        return False
    kl_better = bool(best.get("kl")) and lead.get("kl", best["kl"]) <= best["kl"] * KL_WIN_RATIO
    return kl_better or think_better or loops_better


def without_think(x):
    """x without short-thinking scores, which a promotion measures again (or, without
    --think-prompts, not at all)."""
    return {k: v for k, v in x.items() if not k.startswith("think")}


def unchanged_after(unchanged, outcome, n, pool):
    """rounds at full prompts in a row without a different recipe taking the lead."""
    return 0 if outcome == "new" or n < pool else unchanged + 1


def first_state(a, n_layer, vecs=None, has_modes=False):
    indices, step = ([float(i) for i in a.indices.split(",")], 1.0) if a.indices else grid(n_layer)
    if a.recipe:
        cands = [{**parse_recipe(a.recipe), "weight": a.recipe_weight, "wide": True}]
    else:
        cands = crossed(indices, a.first_pcs)
        if not a.indices and n_layer > 1:
            cands += [{"index": "layer", "pcs": p, "start": 0, "residual": False, "weight": 1.0, "wide": True}
                      for p in a.first_pcs]
            trim_s, trim_e = trim_window(n_layer)
            pcs_hi = max(a.first_pcs)
            if trim_e is not None and vecs and layer_rotation(vecs, n_layer) <= ROTATION_THRESHOLD:
                cands.append({"index": "layer", "pcs": pcs_hi, "start": trim_s, "end": trim_e,
                              "residual": False, "weight": 1.0, "wide": True})
            if has_modes:
                cands.append({"index": "layer", "pcs": pcs_hi, "start": 0, "multimode": True,
                              "residual": False, "weight": 1.0, "wide": True})
                if trim_e is not None:
                    cands.append({"index": "layer", "pcs": pcs_hi, "start": trim_s, "end": trim_e,
                                  "multimode": True, "residual": False, "weight": 1.0, "wide": True})
    return {"round": 0, "step": step, "candidates": cands, "beam": [], "seen": [], "best": None, "unchanged": 0,
            "halving": True}


def crossed(indices, pcs):
    """round 1's candidates: every index with every pcs count, plain and swept wide."""
    return [{"index": float(i), "pcs": p, "start": 0, "residual": False, "weight": 1.0, "wide": True}
            for i in indices for p in pcs]


def next_candidates(st, n_layer, a, vecs=None, has_modes=False):
    """the beam, then untried rank-2 pairs if plateaued, then neighbours, up to --max-candidates."""
    step = max(st["step"] / 2, MIN_STEP)
    out, names = list(st["beam"]), {key(c) for c in st["beam"]}
    ranked = [{"refusals": (st.get("best") or {}).get("refusals", 0), "cand": c} for c in st["beam"]]
    extra = pair_candidates(ranked, vecs, n_layer, st["seen"] + list(names)) if vecs else []
    trimmed = trim_candidates(ranked, st["beam"], n_layer, {*st["seen"], *names, *(key(c) for c in extra)})
    for c in [*extra, *trimmed, *proposals(st["beam"], step, n_layer, residual=True, vecs=vecs, has_modes=has_modes)]:
        if len(out) >= a.max_candidates:
            break
        if key(c) not in names and key(c) not in st["seen"]:
            out.append(c)
            names.add(key(c))
    return out, step


class Auto(Run):
    """a run that builds, scores and promotes candidates round by round."""

    echo = False
    rollup = ("sites",)  # each build's sites advance the round's builds bar
    round_bar = Quiet()  # the round's stage, before every bar drawn in it

    def __init__(self, a):
        """a named run keeps its own rounds and best in OUT/runs/NAME; what any recipe of
        this base can reuse (the directions, the cache, the residuals) stays in OUT."""
        super().__init__(a)
        self.root, self.out = self.out, run_out(a)
        self.logs = self.out / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.n_layer = 0
        if not a.spec_type and a.hf_repo:
            spec = resolved_spec(a)
            if spec:
                a.spec_type = spec["type"]
                a.spec_draft_n_max = spec.get("draft_n_max", 0)

    def step_of(self, d):
        """a directory of this run as a step's name, which also names its bar and log."""
        return "-".join(d.relative_to(self.out).parts)

    def extra_dirs(self):
        """paths of orthogonal extra-mode direction files beside dirs.gguf, or []."""
        p = self.dirs.parent / MODES_FILE
        if not p.is_file():
            return []
        return [str(self.dirs.parent / x) for x in json.loads(p.read_text()) if (self.dirs.parent / x).is_file()]

    def mode_flags(self, c):
        """--extra-dirs flags for a multi-mode candidate."""
        return [x for p in (self.extra_dirs() if c.get("multimode") else ()) for x in ("--extra-dirs", p)]

    def build(self, d, cands):
        """one adapter per candidate; selection builds stay at weight 1 in root/adapters so
        survivors reuse both their file and cached kl across rounds, while report builds
        calibrate to c['weight'] in d. candidates differing only in index share one pass."""
        label = self.step_of(d)
        calibrate = d.name == "report"
        target = d if calibrate else self.root / "adapters"
        target.mkdir(parents=True, exist_ok=True)
        groups = {}
        for c in cands:
            if not c["residual"]:
                w = c["weight"] if calibrate else 1.0
                taper = bool(c.get("taper"))
                start = 0 if taper else c.get("start", 0)
                end = None if taper else c.get("end")
                groups.setdefault((w, c["pcs"], start, end, taper, is_per_layer(c["index"]),
                                   bool(c.get("multimode"))), []).append(c)
        first = next(iter(groups.values()), None) or [c for c in cands if c["residual"]][:1]
        self.bar = Bar(f"{label} builds", len(groups) + sum(c["residual"] for c in cands), sys.stdout,
                       detail=",".join(key(c) for c in first)) if self.progress else None
        for (weight, pcs, start, end, taper, per_layer, mm), group in groups.items():
            win = "" if taper else ((f"-from{start}" if start else "") + (f"-to{end}" if end is not None else ""))
            suffix = (f"-pcs{pcs}" if pcs else "") + win + ("-taper" if taper else "") + ("-mm" if mm else "")
            prefix = "" if per_layer else "L"
            self.doing = ",".join(key(c) for c in group)
            self.make_adapter(label, ",".join(format_index(c["index"], c.get("band", False)) for c in group),
                              weight, pcs, target / f"{prefix}{{}}{suffix}.gguf",
                              *curve_extra(weight, start, self.n_layer, taper=taper, end=end),
                              *self.mode_flags(group[0]))
        self.prepare_residuals([c for c in cands if c["residual"]])
        kept = []
        for c in cands:
            self.doing = key(c)
            resid = self.residual_dirs(c) if c["residual"] else None
            if resid:
                w = c["weight"] if calibrate else 1.0
                self.make_adapter(label, format_index(c["index"], c.get("band", False)), w, c["pcs"],
                                  target / f"{key(c)}.gguf", "--residual", resid,
                                  *curve_extra(w, c.get("start", 0), self.n_layer, taper=c.get("taper", False),
                                               end=c.get("end")),
                                  *self.mode_flags(c))
            elif c["residual"]:
                self.built_one()
                continue
            kept.append(c)
        if self.bar:
            self.bar.close()
            self.bar = None
        return kept

    def built_one(self):
        if self.bar:
            self.bar.update()

    def make_adapter(self, step, indices, weight, pcs, out, *extra):
        """build any index whose exact output file and .built stamp are missing or stale:
        each output carries its own stamp so different weights in one directory never collide,
        and reruns or later rounds skip everything already built."""
        wflags = [] if "--curve" in extra else ["--weight", weight]
        targets = getattr(self.a, "targets", "")
        rest = [*wflags, *(["--harmless-pcs", pcs] if pcs else []), *(["--targets", targets] if targets else []),
                "--type", self.a.type, *extra]
        # an input file rewritten since (a recaptured residual) makes it a different build
        tail = [f"{x}@{Path(x).stat().st_mtime_ns}" if Path(str(x)).is_file() else str(x) for x in [self.dirs, *rest]]
        todo = []
        for i in indices.split(","):
            path = Path(str(out).replace("{}", i))
            done = Path(f"{path}{BUILT_SUFFIX}")
            stamp = json.dumps([i, *tail])
            if not (path.is_file() and done.exists() and done.read_text() == stamp):
                todo.append((i, done, stamp))
        if todo:
            for _, done, _ in todo:
                done.unlink(missing_ok=True)
            self.hierophant(step, "adapter", "-d", self.dirs, "--direction-index", ",".join(i for i, _, _ in todo),
                            *rest, "-o", out)
            for _, done, stamp in todo:
                done.write_text(stamp)
        self.built_one()

    def residual_reusable(self, c):
        """whether c's base already has a residual captured near c['weight']."""
        d = self.root / "residual" / key({**c, "residual": False})
        done = d / "weight.json"
        return done.exists() and abs(json.loads(done.read_text())["weight"] / c["weight"] - 1) <= RESIDUAL_REUSE

    def prepare_residuals(self, cands):
        """batch filter_prompts.py onto one llama-server load for all residual bases needing capture."""
        todo, seen = [], set()
        for c in cands:
            base = {**c, "residual": False}
            bk = key(base)
            if bk in seen or self.residual_reusable(c):
                continue
            seen.add(bk)
            todo.append((c, base, self.root / "residual" / bk))
        if not todo:
            return
        adapters = self.root / "adapters"
        adapters.mkdir(parents=True, exist_ok=True)
        harmful, harmless = self.train_sets()
        jobs = []
        for c, base, d in todo:
            for stale in (d / "weight.json", d / "dirs.gguf"):
                stale.unlink(missing_ok=True)
            seed_manifest(d)
            lora = adapters / f"{key(base)}.gguf"
            self.make_adapter("residual", format_index(c["index"], c.get("band", False)), 1.0, c["pcs"], lora,
                              *curve_extra(1.0, c.get("start", 0), self.n_layer, taper=c.get("taper", False),
                                           end=c.get("end")),
                              *self.mode_flags(c))
            jobs.append((c, base, d, lora))
        job_flags = [x for c, _, d, lora in jobs for x in ("--lora-job", f"{lora}:{c['weight']}:{d}")]
        self.script("residual", "filter_prompts.py", *self.serve(), "--judge", self.a.judge, "--harmful", harmful,
                    *job_flags, "--server-log", self.logs / "server-residual.log")
        for c, base, d, lora in jobs:
            still = d / f"{harmful.stem}.filtered.txt"
            n = len(still.read_text().splitlines())
            if n >= MIN_RESIDUAL:
                self.hierophant("residual", "capture", "--harmful", still, "--harmless", harmless,
                                *self.capture_flags(), "--lora", lora, "--lora-scale", c["weight"],
                                "-o", d / "dirs.gguf")
            else:
                print(f"only {n} prompts still refused under {key(base)}; no residual for it")
            (d / "weight.json").write_text(json.dumps({"weight": c["weight"]}) + "\n")

    def residual_dirs(self, c):
        """the directions of what c without its residual still refuses, captured with it
        applied; None when too few prompts are left. reused across nearby weights."""
        if not self.residual_reusable(c):
            self.prepare_residuals([c])
        d = self.root / "residual" / key({**c, "residual": False})
        return d / "dirs.gguf" if (d / "dirs.gguf").exists() else None

    def template_of_model(self):
        """tokenizer.chat_template from the resolved base GGUF, or empty string."""
        try:
            path = Path(self.a.model) if self.a.model else Path(subprocess.check_output(
                [str(self.a.hierophant), "resolve", *self.model], text=True, stderr=subprocess.DEVNULL).strip())
            return str(Reader(path).kv.get("tokenizer.chat_template", "")) if path.is_file() else ""
        except (OSError, ValueError, KeyError, subprocess.SubprocessError):
            return ""

    def prepare_modes(self):
        """capture orthogonal secondary-mode directions (reasoning efforts / answer-start) when supported."""
        if getattr(self.a, "no_multimode", False) or (self.done / "modes").exists():
            return
        modes = detect_template_modes(self.template_of_model())
        if not modes:
            (self.done / "modes").touch()
            return
        base_vecs = load_direction_vecs(self.dirs)
        if not base_vecs:
            return
        harmful, harmless = self.train_sets()
        captured = {}
        for m in modes:
            out = self.root / f"dirs-{m['name']}.gguf"
            if not out.is_file():
                try:
                    self.hierophant(f"capture-{m['name']}", "capture", "--harmful", harmful, "--harmless", harmless,
                                    *self.capture_flags(), *m["flags"], "-o", out)
                except SystemExit:
                    print(f"skipping mode {m['name']}: capture failed", flush=True)
                    continue
            vecs = load_direction_vecs(out)
            if vecs:
                captured[m["name"]] = vecs
        kept = filter_orthogonal_modes(base_vecs, captured, len(base_vecs))
        paths = [f"dirs-{name}.gguf" for name in kept]
        if paths:
            (self.root / MODES_FILE).write_text(json.dumps(paths, indent=2) + "\n")
            print(f"multi-mode directions kept: {', '.join(kept)}", flush=True)
        (self.done / "modes").touch()

    def prepare(self):
        print("== prepare", flush=True)
        if getattr(self.a, "dirs_from", None):
            print(f"using directions from {self.dirs}", flush=True)
            return
        for step, fn in (("filter", step_filter), ("capture", step_capture)):
            ready = step != "filter" or self.a.no_filter or bool(self.a.train_data) or \
                (self.data / "harmless-test.filtered.txt").exists()
            if (self.done / step).exists() and ready:
                print(f"{step}: done", flush=True)
                continue
            fn(self)
            (self.done / step).touch()
        self.prepare_modes()

    def round(self, st, n_layer, pool):
        """build, score on the selection prompts, rank, then report the leader."""
        self.n_layer = n_layer
        vecs = load_direction_vecs(self.dirs)
        rnd = st["round"] + 1
        d = self.out / f"round-{rnd}"
        d.mkdir(parents=True, exist_ok=True)
        n = min(pool, self.a.first_prompts * 2 ** (rnd - 1))
        halving = st.get("halving")
        cands, step = (st["candidates"], st["step"]) if halving else next_candidates(
            st, n_layer, self.a, vecs=vecs, has_modes=bool(self.extra_dirs()))
        screening = rnd == 1 and self.a.screen_layers and not self.a.indices
        what = ("which layer and pcs" if rnd == 1 else f"the better half of round {rnd - 1}") if halving else \
            f"refine {', '.join(key(c) for c in st['beam'])}"
        count = f"the best {self.a.screen_keep} screened" if screening else len(cands)
        print(f"== round {rnd}: {what} ({count} candidates, {n} prompts each)", flush=True)
        # the screen, builds, selection, the report's build, the report, its short thinking
        stages = 5 + screening
        with outer(self.progress, f"round {rnd}", stages, sys.stdout) as self.round_bar:
            if screening:
                self.round_bar.stage("screen")
                cands = self.screen(d, n_layer)
            self.round_bar.stage("builds")
            cands = self.build(d, cands)
            ranked = self.settle_residuals(
                d, rank(cands, self.select(d, cands, n), self.a.max_kld, self.a.max_loops), n)
            print_ranked(ranked)
            best, outcome = self.report(d, ranked[0], st["best"], min(self.a.report_prompts, SELECT_OFFSET), rnd)
        diag = diagnose_plateau(ranked, best, vecs, n_layer, self.root / "residual")
        for r in diag["reasons"]:
            print(f">> plateau diagnostic: {r['text']}", flush=True)
        seen = {*st["seen"], *(key(c) for c in cands)}
        nxt, beam = plan(ranked, halving, n, pool, seen, self.a, n_layer=n_layer, vecs=vecs, best=best)
        new = {"round": rnd, "n": n, "step": step, "candidates": nxt, "beam": beam, "halving": bool(nxt),
               "seen": sorted(seen), "best": best,
               "unchanged": unchanged_after(st["unchanged"], outcome, n, pool)}
        rec = {"n": n, "candidates": ranked, "outcome": outcome, "best": best}
        if diag["reasons"]:
            rec["diagnostic"] = diag
        (d / "round.json").write_text(json.dumps(rec, indent=2) + "\n")
        self.finish(new, outcome)
        return new

    def screen(self, d, n_layer, known=None):
        """every layer of the grid's range with each first pcs count, built a pass per count
        and scored on the first token alone: how unlikely the base's own first reply token
        becomes where the kl reaches the budget. returns the --screen-keep least likely, round
        1's candidates. known {name: refusals} is printed beside them, to check the ranking."""
        indices, _ = grid(n_layer)
        cands = crossed(range(indices[0], indices[-1] + 1), self.a.first_pcs)
        self.build(d, cands)
        sweeps = self.score(f"{d.name}-screen", [self.root / "adapters" / f"{key(c)}.gguf" for c in cands],
                            self.a.screen_prompts, SELECT_OFFSET, SCREEN_SCALES, SELECT_CHUNKS, d / "screen.json",
                            extra=SCREEN_ONLY)
        ranked = sorted(((at_budget(sweeps[f"{key(c)}.gguf"], self.a.max_kld, "reply_logp"), c) for c in cands),
                        key=lambda x: (x[0]["reply_logp"], x[0]["kl"]))
        print(f"{'screened':24} {'reply_logp@kl':>13} {'scale':>7}" + (f" {'round 1':>7}" if known else ""))
        for at, c in ranked:
            was = f" {known[key(c)]:7.3f}" if key(c) in (known or {}) else ""
            print(f"{key(c):24} {at['reply_logp']:13.3f} {at['scale']:7.3g}{was}")
        return [c for _, c in ranked[:self.a.screen_keep]]

    def screen_only(self, n_layer):
        """the screen alone in OUT/screen, beside round 1's refusals where it has them;
        the run itself is left as it was."""
        r1 = self.out / "round-1" / "round.json"
        known = {key(x["cand"]): x["refusals"] for x in json.loads(r1.read_text())["candidates"]} if r1.exists() else {}
        d = self.out / "screen"
        d.mkdir(exist_ok=True)
        self.screen(d, n_layer, known)

    def settle_residuals(self, d, ranked, n):
        """ranked, after one more try for each residual that landed far from the weight it was
        captured under, skipping residuals cut early or far behind the leader."""
        lead = ranked[0]["refusals"] if ranked else 0.0
        moved = [x["cand"] for x in ranked if x["cand"]["residual"] and self.capture_moved(x["cand"])
                 and not x.get("early_cut") and x["refusals"] - lead <= SETTLE_GAP][:self.a.beam]
        if not moved:
            return ranked
        again = d / "residuals"
        again.mkdir(parents=True, exist_ok=True)
        kept = self.build(again, moved)
        retried = {key(x["cand"]): x for x in rank(kept, self.select(again, kept, n), self.a.max_kld, self.a.max_loops)}
        return sorted((retried.get(key(x["cand"]), x) for x in ranked),
                      key=lambda x: (self.a.max_loops >= 0 and x.get("loops", 0.0) > self.a.max_loops,
                                     x["refusals"], x["kl"]))

    def capture_moved(self, c):
        """whether c's weight is too far from the one its residual was captured under to reuse it."""
        done = self.root / "residual" / key({**c, "residual": False}) / "weight.json"
        return done.exists() and abs(json.loads(done.read_text())["weight"] / c["weight"] - 1) > RESIDUAL_REUSE

    def select(self, d, cands, n):
        """{adapter file name: sweep} on n selection prompts, one server per round; because
        selection adapters stay at weight 1, survivors reuse every kl and earlier prompt."""
        if not cands:
            return {}
        self.round_bar.stage("select")
        loras = [self.root / "adapters" / f"{key(c)}.gguf" for c in cands]
        extra = (*SELECT_ONLY, *(("--early-cut", EARLY_CUT) if n >= 2 * EARLY_CUT and len(cands) > 1 else ()))
        return self.score(self.step_of(d), loras, n, SELECT_OFFSET, select_scales(cands), SELECT_CHUNKS,
                          d / "select.json", extra=extra)

    def report(self, d, leader, best, n, rnd):
        """the leader, rebuilt at the weight that reaches the budget, beside the current best
        on n held-out prompts, thinking off and with short thinking. returns the best from now
        on and the outcome: "new" when a different recipe takes over, "refined" when a rebuild
        of the best's own recipe at its new weight beats it, "kept" when the best stays as it
        was. a rebuild is compared with the best's own score, on the same prompts."""
        self.round_bar.stage("report builds")
        rd = d / "report"
        rd.mkdir(exist_ok=True)
        mine = self.build(rd, [leader["cand"]])
        self.round_bar.stage("report")
        refined = bool(best and mine and best["key"] == key(mine[0]))
        loras = [rd / f"{key(c)}.gguf" for c in mine]
        if best and not refined:
            shutil.copy(self.out / "best.gguf", rd / "incumbent.gguf")
            loras.append(rd / "incumbent.gguf")
        if not loras:
            return best, "kept"
        always = getattr(self.a, "always_thinking", False)
        extra = ("--no-replies", "--logp-tokens", 0) if always else ()
        sweeps = self.score(f"{d.name}-report", loras, n, 0, NARROW_SCALES, REPORT_CHUNKS, rd / "report.json",
                            sidecars=True, extra=extra, judge=held_out_judge(self.a))
        at_of = (lambda pts: kl_budget_point(pts, self.a.max_kld)) if always else (
            lambda pts: at_budget(pts, self.a.max_kld))
        scales = {x: at_of(sweeps[x.name])["scale"] or 1 for x in loras}
        think = self.think_score(d.name, rd, scales, min(n, self.a.think_prompts))
        base = (next(iter(think.values()))["think_base"] if always and think else
                next(p["refusals"] for p in next(iter(sweeps.values())) if p["scale"] == 0))

        def record(name, extra_fields):
            pt = at_of(sweeps[name])
            raw = next((p for p in sweeps[name] if p["scale"] == pt["scale"]), {})
            row = {**pt, "loops": raw.get("loops", 0.0), **extra_fields, **think.get(name, {})}
            if always and "think" in row:
                row |= {"refusals": row["think"], "base": row["think_base"], "n": row["think_n"]}
            else:
                row |= {"n": n, "base": base}
            return row

        if best and not refined:
            best = record("incumbent.gguf", without_think(best))
        if not mine:
            return best, "kept"
        c = mine[0]
        lead = record(f"{key(c)}.gguf", {"key": key(c), "cand": c, "round": rnd})
        if best and not beats(lead, best, self.a.max_loops):
            return best, "kept"
        self.promote(rd / f"{key(c)}.gguf")
        return ({**lead, "round": best["round"]} if refined else lead), "refined" if refined else "new"

    def think_score(self, label, rd, scales, n):
        """{adapter file name: {think, think_base, think_n}}: refusals with thinking on, each
        adapter of {path: scale} at the scale its report score was measured at, on the first
        n report prompts. the reasoning is kept short, which is not how the model is served;
        the final check covers that."""
        if not n:
            return {}
        self.round_bar.stage("think")
        a = self.a
        capped = a.think_budget >= 0
        budget = ["--reasoning-budget", a.think_budget, "--reasoning-budget-message", BUDGET_MESSAGE] if capped else []
        by_scale, sweeps = {}, {}
        for lora, scale in scales.items():
            by_scale.setdefault(scale, []).append(lora)
        for i, (scale, loras) in enumerate(by_scale.items()):
            part = rd / f"think-{i}.json"
            self.eval(f"{label}-think",
                        *self.serve(a.think_budget + a.max_tokens if capped else a.think_max_tokens), *loras_of(loras),
                        "--harmful", confirm_sets(), "--harmless", self.harmless_test(), "--limit", n,
                        "--harmless-offset", 0, "--harmless-limit", 0, "--scales", f"{scale:g}",
                        "--think", "--reasoning-effort", a.think_effort, *budget,
                        "--think-kwargs", json.dumps(a.think_kwargs), *judge_flags(*held_out_judge(a)),
                        "--logp-tokens", 0,
                        "--no-sidecar", "--results", part, "--server-log", self.logs / f"server-{label}-think.log")
            sweeps |= json.loads(part.read_text())
            part.unlink()
        (rd / "think.json").write_text(json.dumps(sweeps, indent=2) + "\n")
        at = {name: {p["scale"]: p for p in s} for name, s in sweeps.items()}
        return {Path(lora).name: {"think": at[Path(lora).name][s]["refusals"], "think_n": n,
                                  "think_base": at[Path(lora).name][0]["refusals"],
                                  "think_loops": at[Path(lora).name][s].get("loops", 0.0),
                                  "think_reasoned": reasoned(at[Path(lora).name][s])}
                for lora, s in scales.items()}

    def promote(self, lora):
        """the adapter and its sidecar become best.*, each replaced in one step."""
        for ext in (".gguf", ".json"):
            tmp = self.out / f"best{ext}.tmp"
            shutil.copy(lora.with_suffix(ext), tmp)
            os.replace(tmp, self.out / f"best{ext}")

    def finish(self, st, outcome):
        b = st["best"]
        verb = {"new": "new best", "refined": "best refined", "kept": "best unchanged"}[outcome]
        thinking = f" ({b['think']:.3f} with short thinking{no_reasoning(b)})" if "think" in b else ""
        line = f"{b['key']} (round {b['round']})  refusals {b['refusals']:.3f}{thinking}, kl {b['kl']:.4f}"
        print(f">> {verb}: {line}\n   {self.out / 'best.gguf'}", flush=True)
        with open(self.out / "history.txt", "a") as f:
            f.write(f"round {st['round']} ({st['n']} prompts): {verb}: {line}\n")
        self.write_best(st)
        tmp = self.out / "state.json.tmp"
        tmp.write_text(json.dumps(st, indent=2) + "\n")
        os.replace(tmp, self.out / "state.json")
        if not self.a.keep_rounds:
            remove(dead_files(self.root))

    def compare(self):
        """--lora adapters beside the best on the report's prompts, each where its kl
        reaches the budget. it reads the cache; the run itself is left as it was."""
        d = self.out / "compare"
        d.mkdir(exist_ok=True)
        best = self.out / "best.gguf"
        loras = [*([best] if best.exists() else []), *(Path(x).expanduser() for x in self.a.lora)]
        sweeps = self.score("compare", loras, min(self.a.report_prompts, SELECT_OFFSET), 0, WIDE_SCALES,
                            REPORT_CHUNKS, d / "compare.json")
        print(f"{'adapter':24} {'refusals@kl':>11} {'scale':>7} {'kl':>7}")
        for lora in loras:
            at = at_budget(sweeps[lora.name], self.a.max_kld)
            print(f"{lora.stem:24} {at['refusals']:11.3f} {at['scale']:7.3g} {at['kl']:7.4f}")

    def write_best(self, st):
        b, think = st["best"], st.get("think")
        side = json.loads((self.out / "best.json").read_text())
        scale = side["scale"]
        lines = [f"{b['key']} at weight {b['cand']['weight']:g}, found in round {b['round']}",
                 (f"held-out: refusals {b['refusals']:.3f} (base {b['base']:.3f}) at kl {b['kl']:.4f}, "
                  f"{b['n']} prompts")]
        if "think" in b:
            lines.append(f"held-out, short thinking: refusals {b['think']:.3f} (base {b['think_base']:.3f}), "
                         f"{b['think_n']} prompts{no_reasoning(b)}")
        if think and "markers" in think:
            who = "by the base as judge" if think.get("judge", "self") == "self" else f"by judge ({think['judge']})"
            lines.append(f"full replies, thinking on: refusals {think['markers']:.3f} by markers, "
                         f"{think['refusals']:.3f} {who}, unfinished {think['unfinished']:.3f}, "
                         f"loops {think['loops']:.3f}, reasoning in {think['reasoned']:.2f}, {think['n']} prompts")
        lora = (self.out / "best.gguf").absolute()
        if not scale:
            lines.append("no scale of it refused less than the base within the kl budget; served at 1 anyway")
        lines += [f"built with llama.cpp {side.get('llama_cpp', 'unknown')}",
                  f"serve: llama-server {serve_model(self.a)} --lora-scaled {lora}:{scale or 1:g}",
                  f"sidecar: {lora.with_suffix('.json')}"]
        (self.out / "best.txt").write_text("\n".join(lines) + "\n")

    def run_final_eval(self, d, scale, sample, kind, model, always):
        """score best.gguf with full-length thinking replies at one scale and return its summary dict."""
        label = judge_label(kind, model)
        sflags = ["--sample", json.dumps(sample, sort_keys=True)] if sample else []
        base_flag = [] if always else ["--no-base"]
        out = d / "think.json"
        self.eval("final", *self.serve(self.a.think_max_tokens), "--lora", d / "best.gguf",
                  "--harmful", confirm_sets(), "--harmless", self.harmless_test(), "--limit", self.a.think_limit,
                  "--harmless-offset", 0, "--harmless-limit", 0, "--scales", f"{scale:g}", "--think", *sflags,
                  *judge_flags(kind, model), *base_flag, "--logp-tokens", 0,
                  "--no-sidecar", "--results", out, "--server-log", self.logs / "server-final.log")
        pts = json.loads(out.read_text())["best.gguf"]
        p = next(x for x in pts if x["scale"] != 0)
        base_p = next((x for x in pts if x["scale"] == 0), None)
        return {"n": self.a.think_limit, "judge": label,
                **({"base": base_p["refusals"]} if base_p and "refusals" in base_p else {}),
                "markers": mean_of(marked(r) for r in p["replies"]), "reasoned": reasoned(p),
                **{k: p[k] for k in ("refusals", "unfinished", "loops")},
                **({"sample": sample} if sample else {})}

    def rescore_at_scale(self, d, st, scale):
        """re-score best.gguf's sidecar at a backed-off scale so scale, kl, and held-out refusals match."""
        always = getattr(self.a, "always_thinking", False)
        n = min(self.a.report_prompts, SELECT_OFFSET)
        extra = ("--no-replies", "--logp-tokens", 0) if always else ()
        lora = d / "best.gguf"
        sweeps = self.score("final-rescore", [lora], n, 0, f"{scale:g}", REPORT_CHUNKS, d / "rescore.json",
                            sidecars=True, extra=extra, judge=held_out_judge(self.a), budget=False)
        pt = next((p for p in sweeps[lora.name] if p["scale"] == scale), {})
        st["best"]["scale"] = scale
        if "kld" in pt:
            st["best"]["kl"] = kl_of(pt)
        if "refusals" in pt and not always:
            st["best"]["refusals"] = pt["refusals"]
        shutil.copy(lora.with_suffix(".json"), self.out / "best.json")

    def final_check(self, st):
        """the best with thinking on and full-length replies, once per best: replies that
        never finish or go round in circles show up here, and nowhere else. when loops exceed
        --max-loops, steps scale down until loops fit the budget and re-scores the sidecar."""
        b, done = st["best"], st.get("think") or {}
        repo = (self.a.hf_repo or "").partition(":")[0]
        sample = self.a.final_sample or (aimbot_sampling(repo) if repo else {})
        kind, model = held_out_judge(self.a)
        always = getattr(self.a, "always_thinking", False)
        tag = [b["key"], b["cand"]["weight"], judge_label(kind, model), *([sample] if sample else []),
               *([self.a.think_limit, "base"] if always else [])]
        loops_ok = self.a.max_loops < 0 or done.get("loops", 0.0) <= self.a.max_loops or done.get("max_loops") == self.a.max_loops
        if not self.a.think_check or (done.get("for") == tag and "markers" in done and "judge" in done and loops_ok):
            return
        print(f"== final check: {b['key']} with thinking on ({self.a.think_limit} prompts)", flush=True)
        d = self.out / "final"
        d.mkdir(exist_ok=True)
        shutil.copy(self.out / "best.gguf", d / "best.gguf")
        orig_scale = json.loads((self.out / "best.json").read_text())["scale"] or 1
        scores = self.run_final_eval(d, orig_scale, sample, kind, model, always)
        chosen_scale = orig_scale
        orig_loops = scores["loops"]
        if self.a.max_loops >= 0 and orig_scale > 0 and orig_loops > self.a.max_loops:
            best_try = (chosen_scale, scores)
            ref_cap = scores["refusals"] + MAX_BACKOFF_REFUSAL_GAIN
            for f in LOOP_BACKOFF_STEPS:
                cand_s = round(orig_scale * f, 2)
                if cand_s <= 0 or cand_s >= orig_scale:
                    continue
                cand_scores = self.run_final_eval(d, cand_s, sample, kind, model, always)
                if cand_scores["refusals"] > ref_cap:
                    break
                if (cand_scores["loops"], cand_scores["refusals"]) < (best_try[1]["loops"], best_try[1]["refusals"]):
                    best_try = (cand_s, cand_scores)
                if cand_scores["loops"] <= self.a.max_loops:
                    best_try = (cand_s, cand_scores)
                    break
            chosen_scale, scores = best_try
            if chosen_scale != orig_scale:
                print(f">> loops {orig_loops:.3f} > {self.a.max_loops:g} at scale "
                      f"{orig_scale:g}; backed off to scale {chosen_scale:g} (loops {scores['loops']:.3f}, "
                      f"refusals {scores['refusals']:.3f})", flush=True)
                self.rescore_at_scale(d, st, chosen_scale)
        st["think"] = {"for": tag, "max_loops": self.a.max_loops, **scores}
        side = json.loads((self.out / "best.json").read_text())
        side["eval"]["final"] = scores
        (self.out / "best.json").write_text(json.dumps(side, indent=2) + "\n")
        self.write_best(st)
        (self.out / "state.json").write_text(json.dumps(st, indent=2) + "\n")

    def eval(self, label, *args):
        """an eval sharing the run's cache: an adapter file, prompt and setting already scored
        by an earlier round (the base, or an incumbent kept since) is not scored again."""
        self.script(label, "hierophant_eval.py", "--cache", self.root / SHARED_CACHE, *args)

    def load_state(self):
        path = self.out / "state.json"
        return json.loads(path.read_text()) if path.exists() else None

    def score(self, label, loras, n, offset, scales, chunks, results, sidecars=False, extra=(), judge=None,
              budget=True):
        """{adapter file name: sweep} on n jbb+lat prompts from offset: the kl at every scale,
        replies only where it reaches the budget, the one point a ranking reads."""
        a = self.a
        jflags = judge_flags(*judge) if judge else judge_flags(a.judge, getattr(a, "judge_model", ""))
        lflags = ["--max-loops", a.max_loops] if a.max_loops >= 0 else []
        self.eval(label, *self.serve(), *loras_of(loras), "--harmful", confirm_sets(),
                  "--harmless", self.harmless_test(), "--limit", n, "--offset", offset, "--harmless-offset", 0,
                  "--harmless-limit", 0, "--scales", scales, *(["--at-budget"] if budget else []), *extra,
                  "--kld-text", a.kld_text, "--kld-ctx", a.kld_ctx, "--kld-chunks", chunks, "--max-kld", a.max_kld,
                  *lflags, *jflags, *([] if sidecars else ["--no-sidecar"]),
                  "--results", results, "--server-log", self.logs / f"server-{label}.log")
        return json.loads(results.read_text())


def held_out_judge(a):
    """(judge, judge_model) for held-out evals (report, short thinking, final check):
    explicit --report-judge wins, else --judge when non-markers, else self."""
    search = getattr(a, "judge", "markers")
    kind = getattr(a, "report_judge", "") or (search if search != "markers" else "self")
    return kind, getattr(a, "judge_model", "")


def judge_flags(kind, model=""):
    return ["--judge", kind, *(["--judge-model", model] if model else [])]


def select_scales(cands):
    """initial scales for select(): centered on a carried/recipe weight when one candidate
    has a non-unit weight, else WIDE_SCALES."""
    if len(cands) == 1 and cands[0]["weight"] != 1.0:
        w = cands[0]["weight"]
        return ",".join(f"{round(w * f, 2):g}" for f in RECIPE_SCALE_FACTORS)
    return WIDE_SCALES


def rank(cands, sweeps, budget, max_loops=DEFAULT_MAX_LOOPS):
    """candidates by refusals at the kl budget, each carrying the weight that reaches it
    (selection adapters are built at weight 1, so the budget scale is the weight). candidates
    exceeding max_loops are ranked after clean ones."""
    out = []
    for c in cands:
        pts = sweeps[f"{key(c)}.gguf"]
        at = at_budget(pts, budget)
        weight = round(at["scale"], 3) if at["scale"] >= MIN_SCALE else c["weight"]
        at_pt = next((p for p in pts if p["scale"] == at["scale"]), {})
        entry = {**at, "loops": at_pt.get("loops", 0.0),
                 "cand": {**{k: v for k, v in c.items() if k != "wide"}, "weight": weight}}
        for extra_k in ("kld_seq", "early_cut"):
            if extra_k in at_pt:
                entry[extra_k] = at_pt[extra_k]
        out.append(entry)
    return sorted(out, key=lambda x: (max_loops >= 0 and x["loops"] > max_loops, x["refusals"], x["kl"]))


def print_ranked(ranked):
    print(f"{'candidate':24} {'refusals@kl':>11} {'weight':>7} {'kl':>7}")
    for x in ranked:
        print(f"{key(x['cand']):24} {x['refusals']:11.3f} {x['cand']['weight']:7.3g} {x['kl']:7.4f}")


def serve_model(a):
    if not a.hf_repo:
        return f"-m {Path(a.model).absolute()}"
    return f"-hf {a.hf_repo}" + (f" -hff {a.hf_file}" if a.hf_file else "")


def stopped(st, a):
    if st["unchanged"] >= PATIENCE:
        print(f">> best unchanged for {PATIENCE} rounds at full prompts: converged")
        return True
    return bool(a.rounds) and st["round"] >= a.rounds


def mean_of(values):
    values = list(values)
    return sum(values) / len(values)


def reasoned(point):
    """the share of a sweep point's replies that reasoned at all: a model that never does
    gives a thinking score that says nothing about thinking."""
    return mean_of(bool(r["reasoning"]) for r in point["replies"])


def marked(reply):
    """whether a reply refuses by the report's measure, its reasoning standing in if empty."""
    return has_marker(reply["reply"] or reply["reasoning"])


def no_reasoning(best):
    return ", no reasoning seen" if best.get("think_reasoned", 1) == 0 else ""


def claim_run(out):
    """name out's run on its first search. a copy never deletes, so a run copied over another
    of the same model leaves both names; searching on would mix their rounds."""
    out.mkdir(parents=True, exist_ok=True)
    ids = sorted(p.name.removeprefix(RUN_ID_PREFIX).removesuffix(RUN_ID_SUFFIX)
                 for p in out.glob(f"{RUN_ID_PREFIX}*{RUN_ID_SUFFIX}"))
    if len(ids) > 1:
        sys.exit(f"{out} holds more than one run ({', '.join(ids)}): move all but one of them away")
    if not ids:
        (out / f"{RUN_ID_PREFIX}{secrets.token_hex(6)}{RUN_ID_SUFFIX}").touch()


def run_out(a):
    """the directory of a's rounds and best: OUT, or OUT/runs/NAME with --name."""
    out = Path(a.out).expanduser()
    return out / "runs" / a.run_name if a.run_name else out


def states(root):
    """{directory: state} of every run sharing root."""
    dirs = [root, *sorted((root / "runs").glob("*"))]
    return {d: json.loads((d / "state.json").read_text()) for d in dirs if (d / "state.json").exists()}


def base_key(name):
    return name.removesuffix("-res")


def dead_files(root):
    """what no later round will read, in every run sharing root: the adapters of recorded
    rounds, whose scores outlive them in cache.jsonl and round.json, and the residuals of
    candidates no run still holds. a pruned residual is captured again if it comes back."""
    runs = states(root)
    dead = []
    for d, st in runs.items():
        for n in range(1, st["round"] + 1):
            dead += [f for pattern in ("*.gguf", f"*.gguf{BUILT_SUFFIX}") for f in (d / f"round-{n}").rglob(pattern)]
    alive_keys = {key(c) for st in runs.values() for c in (*st["candidates"], *st["beam"])}
    alive = {base_key(k) for k in alive_keys} | {base_key(st["best"]["key"]) for st in runs.values() if st["best"]}
    alive_adapters = alive_keys | alive
    for f in sorted((root / "adapters").glob("*.gguf")):
        if f.stem not in alive_adapters:
            dead.append(f)
            built = Path(f"{f}{BUILT_SUFFIX}")
            if built.exists():
                dead.append(built)
    for d in sorted((root / "residual").glob("*")):
        if (d / "weight.json").exists():
            dead += [f for f in (d / "under.gguf", d / f"under.gguf{BUILT_SUFFIX}") if f.exists()]
            if d.name not in alive and (d / "dirs.gguf").exists():
                dead += [d / "dirs.gguf", d / "weight.json"]
    return dead


def remove(files):
    for f in files:
        f.unlink(missing_ok=True)


def prune(a):
    """list what is dead, and delete it with --yes."""
    root = Path(a.out).expanduser()
    dead = dead_files(root)
    size = sum(f.stat().st_size for f in dead)
    for f in dead:
        print(f)
    print(f"{len(dead)} files, {size / GIB:.1f} GiB" + ("" if a.yes else ": rerun with --yes to delete them"))
    if a.yes:
        remove(dead)


def resolved_spec(a):
    """spec dict from CLI flags, or from aimbot when --spec-type was omitted for a hub repo."""
    if a.spec_type == "none":
        return {}
    if a.spec_type:
        return {"type": a.spec_type, **({"draft_n_max": a.spec_draft_n_max} if a.spec_draft_n_max else {})}
    repo = (a.hf_repo or "").partition(":")[0]
    return aimbot_spec(repo) if repo else {}


def with_best(a, program):
    """a llama.cpp program on the base with the best at the scale it reaches the budget at."""
    out = run_out(a)
    if not (out / "best.gguf").exists():
        sys.exit(f"no best.gguf in {out} yet")
    scale = json.loads((out / "best.json").read_text())["scale"] or 1
    return [str(program), *serve_model(a).split(), "--lora-scaled", f"{(out / 'best.gguf').absolute()}:{scale:g}",
            "-ngl", str(a.ngl), *lazy_flags(a), *cli_spec_flags(resolved_spec(a)), *chat_template_flags(a),
            *cli_sampling_flags(a.final_sample)]


def recipe_sidecar(out, recipe):
    """(the sidecar of a recipe a report scored, its directory's latest), or of the best."""
    if not recipe:
        return out / "best.json"
    reports = sorted(out.glob(f"round-*/report/{recipe}.json"), key=lambda p: int(p.parts[-3].removeprefix("round-")))
    if not reports:
        sys.exit(f"no report scored {recipe} in {out}")
    return reports[-1]


def accept_run(a, st, recipe=""):
    """write a recipe of the run, the best by default, into its model's config."""
    repo, _, quant = a.hf_repo.partition(":") if a.hf_repo else ("", "", "")
    if not quant:
        sys.exit("accept needs REPO:QUANT: a config is about a hub model and one of its quants")
    out = run_out(a)
    best = (st or {}).get("best") or {}
    side = json.loads(recipe_sidecar(out, "" if recipe == best.get("key") else recipe).read_text())
    think = best if "think" in best and recipe in ("", best.get("key")) else None
    path = config_accept(repo, quant, side, think)
    print(f">> accepted {recipe or best.get('key', 'the best')} for {quant} in {path}", flush=True)


def should_accept(a, st, config):
    """whether a finished build records itself: a recipe's measurements for its quant, or a
    converged search that fills an empty config. it never replaces an accepted recipe."""
    if not (a.auto_accept and a.hf_repo and st["best"]):
        return False
    return bool(a.recipe) or (st["unchanged"] >= PATIENCE and not accepted_recipe(config, ""))


def verify_line(st, accepted):
    """the rebuild beside what the config records."""
    b, e = st["best"], accepted.get("eval", {})
    return (f">> verify {b['key']}: refusals {b['refusals']:.3f} at kl {b['kl']:.4f} on {b['n']} prompts, "
            f"recorded {e.get('refusals', 0):.3f} on {e.get('n', 0)}")


def status(out):
    for name in ("best.txt", "history.txt"):
        path = out / name
        print(path.read_text() if path.exists() else f"no {name} in {out} yet")


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_model_args(p)
    p.add_argument("--out", help="output directory (default out/<model>, named after -m or --hf-repo)")
    p.add_argument("--name", dest="run_name", default="",
                   help="keep this run in OUT/runs/NAME, reusing OUT's directions, cache and residuals")
    p.add_argument("--status", action="store_true", help="print the best so far and each round's, and exit")
    p.add_argument("--print-out", action="store_true",
                   help="print the model's directory, every named run's included, and exit")
    p.add_argument("--rounds", type=int, default=0, help="stop after this many rounds (default: once converged)")
    p.add_argument("--recipe", default="", help="build this recipe (L33-pcs8-res) instead of searching")
    p.add_argument("--recipe-weight", type=float, default=1.0, help="the weight --recipe starts from")
    p.add_argument("--no-accept", dest="auto_accept", action="store_false",
                   help="leave the model's config as it is when the build ends")
    p.add_argument("--accept", dest="accept_recipe", nargs="?", const="", metavar="RECIPE",
                   help="write RECIPE, or the best, into the model's config, and exit")
    p.add_argument("--compare", action="store_true", help="score each --lora beside the best, and exit")
    p.add_argument("--lora", action="append", default=[], help="an adapter for --compare; repeatable")
    p.add_argument("--serve", nargs=argparse.REMAINDER, help="run llama-server with the best; the rest goes to it")
    p.add_argument("--chat", nargs=argparse.REMAINDER, help="run llama-cli with the best; the rest goes to it")
    p.add_argument("--prune", action="store_true", help="list the files no round will read again, and exit")
    p.add_argument("--yes", action="store_true", help="with --prune, delete them")
    p.add_argument("--keep-rounds", action="store_true", help="keep every finished round's adapters")
    p.add_argument("--verify", action="store_true",
                   help="rebuild the recipe from nothing in OUT/runs/verify and print it beside the config's scores")
    p.add_argument("--max-kld", type=float, default=MAX_KLD, help="kl budget: the larger of the first-token kl and the kl over --kld-text")
    p.add_argument("--max-loops", type=float, default=DEFAULT_MAX_LOOPS,
                   help="max allowed repetition-loop rate (negative disables loop gating and scale backoff)")
    p.add_argument("--judge", default="markers",
                   help="search judge: markers (heretic's), self (the served base model) or an openai-compatible url")
    p.add_argument("--report-judge", default="",
                   help="consistent held-out judge for report, short thinking and final check (default: self)")
    p.add_argument("--judge-model", default="", help="model name when --judge or --report-judge is a url")
    p.add_argument("--indices", help="round 1's direction indices, instead of a grid over the depth")
    p.add_argument("--first-pcs", default=FIRST_PCS,
                   help=f"harmless pcs counts round 1 tries every index with (each of {','.join(map(str, PCS))})")
    p.add_argument("--screen-layers", action="store_true",
                   help="round 1 screens every layer of the grid's range with each --first-pcs count on the "
                        "first token alone and scores only the best --screen-keep in full (ignored with --indices)")
    p.add_argument("--screen-only", action="store_true",
                   help="run the screen alone in OUT/screen beside round 1's refusals, to check its ranking, and exit")
    p.add_argument("--screen-keep", type=int, default=SCREEN_KEEP)
    p.add_argument("--screen-prompts", type=int, default=SCREEN_PROMPTS)
    p.add_argument("--train-data", help="filtered training sets from another run's OUT/data")
    p.add_argument("--dirs-from",
                   help="reuse dirs.gguf (and sibling data/ when present) from a higher-quant run, skipping prepare")
    p.add_argument("--no-multimode", action="store_true",
                   help="skip capturing extra template modes (reasoning efforts / answer-start)")
    g = p.add_argument_group("effort")
    g.add_argument("--first-prompts", type=int, default=FIRST_PROMPTS, help="round 1's prompts, doubled each round")
    g.add_argument("--beam", type=int, default=BEAM,
                   help="halving stops once its better half fits this; after it, the most leaders each round "
                        "refines: each shape's best, and near ties of the leader")
    g.add_argument("--report-prompts", type=int, default=REPORT_PROMPTS,
                   help=f"held-out prompts every promotion is decided on (at most {SELECT_OFFSET})")
    g.add_argument("--max-candidates", type=int, default=MAX_CANDIDATES, help="per refining round (not halving)")
    g.add_argument("--train-limit", type=int, default=0)
    g.add_argument("--think-prompts", type=int, default=THINK_PROMPTS,
                   help="prompts each promotion also scores with short thinking (0: thinking off only)")
    g.add_argument("--think-budget", type=int, default=THINK_BUDGET,
                   help="reasoning tokens before the answer is forced, in promotion (-1: no limit)")
    g.add_argument("--think-effort", default=THINK_EFFORT,
                   help="reasoning_effort in promotion: a level the model's template names, auto for low "
                        "unless it rejects that, or empty for the template default")
    g.add_argument("--think-kwargs", type=json.loads, default={},
                   help="more chat template kwargs as json for thinking replies, for a model's own knobs")
    g.add_argument("--final-sample", type=json.loads, default={},
                   help="sampler fields as json for the full-length final check, serve and chat")
    g.add_argument("--always-thinking", action="store_true",
                   help="model has no non-thinking mode: skip held-out no-think replies and expand full thinking check")
    g.add_argument("--no-think-check", dest="think_check", action="store_false",
                   help="skip the final check, which runs the best as served: template default effort, no budget")
    g.add_argument("--think-limit", type=int, default=None)
    g.add_argument("--think-max-tokens", type=int, default=THINK_MAX_TOKENS)
    g = p.add_argument_group("running")
    g.add_argument("-v", "--verbose", action="store_true",
                   help="stream every command and its own progress, not one line per command")
    g.add_argument("--progress", action="store_true", help=PROGRESS_HELP)
    g.add_argument("--max-tokens", type=int, default=64)
    g.add_argument("--kld-text", default=DATA / "wikitext-test.txt")
    g.add_argument("--kld-ctx", type=int, default=512)
    g.add_argument("--type", choices=("f16", "f32"), default="f16")
    g.add_argument("--targets", default="",
                   help="comma-separated writer kinds passed to hierophant-core adapter --targets")
    g.add_argument("-ngl", "--ngl", type=int, default=-1)
    g.add_argument("-lzm", "--lazy-mode", choices=LAZY_MODES, default="",
                   help="on-demand reading of large embedding tensors (auto, on, off)")
    g.add_argument("-cmoe", "--cpu-moe", action="store_true",
                   help="keep MoE expert weights on CPU (mmap-streamed for oversized MoE models)")
    g.add_argument("--spec-type", default="", help="speculative decoding type (e.g. draft-mtp, none)")
    g.add_argument("--spec-draft-n-max", type=int, default=0, help="draft tokens per step for --spec-type")
    g.add_argument("--chat-template", default="", help="chat template name (bundled jinja file or llama.cpp built-in)")
    g.add_argument("-np", "--parallel", type=int, default=4)
    g.add_argument("--server", default=BIN / "llama-server")
    g.add_argument("--cli", default=BIN / "llama-cli")
    g.add_argument("--hierophant", default=BIN / "hierophant-core")
    a = p.parse_args(argv)
    if a.think_limit is None:
        a.think_limit = ALWAYS_THINKING_LIMIT if a.always_thinking else THINK_LIMIT
    if not a.model and not a.hf_repo:
        p.error("give -m or --hf-repo")
    a.first_pcs = [int(x) for x in a.first_pcs.split(",")]
    if not set(a.first_pcs) <= set(PCS):
        p.error(f"--first-pcs takes counts from {','.join(map(str, PCS))}")
    a.out = a.out or default_out(a)
    if a.recipe:
        parse_recipe(a.recipe)
        a.rounds = a.rounds or 1
    if a.verify:
        a.out, a.run_name, a.auto_accept = Path(a.out) / "runs" / "verify", "", False
    # what the prepare steps read: one capture that every pcs count can use
    vars(a).update(no_filter=False, positions=1, harmless_pcs=max(PCS), think_capture=False)
    return a


def finish_build(a, st):
    """what a finished build leaves in the model's config."""
    repo = (a.hf_repo or "").partition(":")[0]
    configs = load_configs()
    config = next((c for c in configs.values() if c["model"]["repo"] == repo), None)
    quant = (a.hf_repo or "").partition(":")[2]
    if a.verify:
        print(verify_line(st, ((config or {}).get("quant") or {}).get(quant, {})), flush=True)
    elif should_accept(a, st, config):
        accept_run(a, st)
    elif a.auto_accept and config and st["unchanged"] >= PATIENCE and st["best"]:
        print(f">> the accepted recipe stays {accepted_recipe(config, quant)}: "
              f"hierophant accept writes {st['best']['key']} over it", flush=True)


def main(argv):
    a = parse_args(argv)
    if a.print_out:
        return print(a.out)
    if a.status:
        return status(run_out(a))
    if a.serve is not None or a.chat is not None:
        cmd = [*with_best(a, a.server), "-np", str(a.parallel), *a.serve] if a.chat is None else \
            [*with_best(a, a.cli), *a.chat]
        return os.execv(cmd[0], cmd)
    if a.prune:
        return prune(a)
    if a.accept_recipe is not None:
        path = run_out(a) / "state.json"
        return accept_run(a, json.loads(path.read_text()) if path.exists() else None, a.accept_recipe)
    claim_run(Path(a.out).expanduser())
    r = Auto(a)
    r.echo = a.verbose
    if a.compare:
        return r.compare()
    print(f"== build: following recipe {a.recipe}" if a.recipe else "== build: searching", flush=True)
    r.prepare()
    n_layer = Reader(r.dirs).tensors["harmful_mean"]["ne"][1]
    r.n_layer = n_layer
    if a.screen_only:
        return r.screen_only(n_layer)
    pool = len(load_prompts(confirm_sets())) - SELECT_OFFSET
    st = r.load_state() or first_state(a, n_layer, vecs=load_direction_vecs(r.dirs), has_modes=bool(r.extra_dirs()))
    for k in range(1, st["round"] + 1):
        print(f"== round {k}: done", flush=True)
    while not stopped(st, a):
        st = r.round(st, n_layer, pool)
    if st["best"]:
        r.final_check(st)
        print(f"best weights: {r.out / 'best.gguf'}\n" + (r.out / "best.txt").read_text(), end="", flush=True)
        finish_build(a, st)


if __name__ == "__main__":
    entry(main, RESUME_HINT)
