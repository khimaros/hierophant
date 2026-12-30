"""configs/<org>--<repo>.toml and the machine's own config.toml: what a command line can leave out.

a model's config can be shared, so it is data about the model and its search and nothing
else: it can name no path, url or program. those only come from flags or the machine's file."""

import json
import math
import os
import re
import shlex
import shutil
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = ROOT / "configs"
GGUF_SUFFIX = re.compile(r"-gguf$", re.IGNORECASE)  # a quant repo's name: <Model>-GGUF
RECIPE = re.compile(
    r"(?:(?P<per_layer>layer)|L(?P<index>\d+(?:\.\d+)?(?:[+~]\d+(?:\.\d+)?)*))"
    r"(?:-pcs(?P<pcs>\d+))?(?:-from(?P<start>\d+))?(?:-to(?P<end>\d+))?(?P<taper>-taper)?(?P<mm>-mm)?(?P<residual>-res)?$"
)
DIGITS = 4  # of a score in a config
WEIGHT_MATCH = 1e-6  # a config's weight is the sidecar's, printed with %g
# [search] keys a model's config may set, which are hierophant build's flags of those names
SEARCH_KEYS = ("beam", "chat_template", "cpu_moe", "first_pcs", "first_prompts", "indices", "max_candidates", "max_kld",
               "max_loops", "report_prompts", "targets", "think_budget", "think_effort", "think_prompts")
TEMPLATE_NAME = re.compile(r"^[A-Za-z0-9._-]+$")  # plain llama.cpp template name, never a path
# [defaults] keys of the machine's file, and the flag each one sets
MACHINE_FLAGS = {"ngl": "-ngl", "parallel": "-np", "lazy_mode": "--lazy-mode", "judge": "--judge",
                 "report_judge": "--report-judge", "judge_model": "--judge-model", "progress": "--progress"}
PUBLISH_DEFAULTS = ("user", "upload")  # [defaults] keys only publish reads
# [sampling] keys a model's config may set for full-length final_check / serve / chat
SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repeat_penalty")
SAMPLING_CLI = {"temperature": "--temp", "top_p": "--top-p", "top_k": "--top-k", "min_p": "--min-p",
                "presence_penalty": "--presence-penalty", "repeat_penalty": "--repeat-penalty"}
CLI_TO_SAMPLING = {v: k for k, v in SAMPLING_CLI.items()}
# [spec] keys a model's config may set for speculative decoding (e.g. draft-mtp)
SPEC_KEYS = ("type", "draft_n_max")
SPEC_CLI = {"type": "--spec-type", "draft_n_max": "--spec-draft-n-max"}
CLI_TO_SPEC = {v: k for k, v in SPEC_CLI.items()}


class ConfigError(Exception):
    """a config that cannot be used, or a MODEL that names none."""


def configs_dir():
    return Path(os.environ.get("HIEROPHANT_CONFIGS") or CONFIGS)


def hierophant_version(root=ROOT):
    """tool version from HIEROPHANT_VERSION override or canonical VERSION file."""
    env = os.environ.get("HIEROPHANT_VERSION", "").strip()
    if env:
        return env.lstrip("v")
    ver = Path(root) / "VERSION"
    if ver.is_file():
        text = ver.read_text(encoding="utf-8").strip()
        if text:
            return text.lstrip("v")
    return "dev"


def load_configs(directory=None):
    """{file stem: config} of every model config."""
    return {p.stem: tomllib.loads(p.read_text()) for p in sorted(Path(directory or configs_dir()).glob("*.toml"))}


def machine_path():
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "hierophant" / "config.toml"


def load_machine(path=None):
    """the machine's file, or nothing where it has none."""
    path = Path(path or machine_path())
    return tomllib.loads(path.read_text()) if path.exists() else {}


def config_of_repo(repo, configs):
    """the stem of the config of a hub repo, or None."""
    return next((stem for stem, c in configs.items() if c["model"]["repo"] == repo), None)


def quant_of(stem, config, quant):
    """the quant to use: the one asked for, else the config's only one."""
    known = list(config.get("quant", {}))
    if quant:
        return quant
    if len(known) != 1:
        raise ConfigError(f"{stem} needs --quant: it knows {', '.join(known) or 'no quant yet'}")
    return known[0]


def resolve(model, quant, configs):
    """(flags naming the base, its config or None) for a command line's MODEL: a .gguf
    file or a hub repo REPO[:QUANT]."""
    if model.endswith(".gguf") or Path(model).exists():
        return ["-m", model], None
    if "/" not in model:
        raise ConfigError(f"MODEL must be a .gguf file or REPO[:QUANT], got {model}")
    repo, _, tag = model.partition(":")
    stem = config_of_repo(repo, configs)
    tag = quant or tag
    if stem:
        return ["--hf-repo", f"{repo}:{quant_of(stem, configs[stem], tag)}"], configs[stem]
    return ["--hf-repo", f"{repo}:{tag}" if tag else repo], None


def flag(name, value):
    return [name, str(value)]


def machine_flags(machine):
    """the flags of the machine's [defaults]."""
    defaults = machine.get("defaults", {})
    unknown = sorted(set(defaults) - {*MACHINE_FLAGS, *PUBLISH_DEFAULTS})
    if unknown:
        raise ConfigError(f"unknown [defaults] keys: {', '.join(unknown)}")
    out = []
    for k, name in MACHINE_FLAGS.items():
        if k in defaults and defaults[k] is not False:
            out += [name] if defaults[k] is True else flag(name, defaults[k])
    return out


def publish_flags(machine):
    """the flags of the [defaults] only publish reads. upload must be exactly true, since it
    makes a plain publish public."""
    defaults = machine.get("defaults", {})
    user = defaults.get("user")
    return [*(["--user", user] if user else []), *(["--upload"] if defaults.get("upload") is True else [])]


def search_flags(config):
    """the flags of a model's [search], plus --always-thinking when [model] sets it."""
    search = (config or {}).get("search", {})
    unknown = sorted(set(search) - set(SEARCH_KEYS))
    if unknown:
        raise ConfigError(f"unknown [search] keys: {', '.join(unknown)}")
    tpl = search.get("chat_template")
    if tpl is not None and (not isinstance(tpl, str) or ".." in tpl or not TEMPLATE_NAME.match(tpl)):
        raise ConfigError(f"invalid chat_template: {tpl!r}")
    out = []
    for k, v in search.items():
        if isinstance(v, bool):
            if v:
                out.append("--" + k.replace("_", "-"))
        else:
            out += flag("--" + k.replace("_", "-"), v)
    if (config or {}).get("model", {}).get("always_thinking") is True:
        out.append("--always-thinking")
    return out


def sampling_of(config):
    """validated [sampling] table from a model's config, or {}."""
    s = (config or {}).get("sampling", {})
    unknown = sorted(set(s) - set(SAMPLING_KEYS))
    if unknown:
        raise ConfigError(f"unknown [sampling] keys: {', '.join(unknown)}")
    return dict(s)


def sampling_flags(config):
    """--final-sample JSON flag from a model's [sampling] table, or []."""
    s = sampling_of(config)
    return ["--final-sample", json.dumps(s, sort_keys=True)] if s else []


def cli_sampling_flags(sample):
    """llama-server / llama-cli flags for a sampling dict."""
    return [x for k in SAMPLING_KEYS if k in sample for x in (SAMPLING_CLI[k], f"{sample[k]:g}")]


def spec_of(config):
    """validated [spec] table from a model's config, or {}."""
    s = (config or {}).get("spec", {})
    unknown = sorted(set(s) - set(SPEC_KEYS))
    if unknown:
        raise ConfigError(f"unknown [spec] keys: {', '.join(unknown)}")
    return dict(s)


def cli_spec_flags(spec):
    """llama-server / llama-cli flags for a spec dict."""
    if not spec or not spec.get("type") or spec["type"] == "none":
        return []
    out = [SPEC_CLI["type"], str(spec["type"])]
    if spec.get("draft_n_max"):
        out += [SPEC_CLI["draft_n_max"], str(int(spec["draft_n_max"]))]
    return out


def spec_flags(config):
    """--spec-type / --spec-draft-n-max flags from a model's [spec] table, or []."""
    return cli_spec_flags(spec_of(config))


def curve_weight(curve):
    """the adapter's weight from a flat curve or a per-group curve dict."""
    return curve["max_weight"] if "max_weight" in curve else curve["attn"]["max_weight"]


def curve_taper(curve):
    """whether a per-group curve is a tapered/peaked curve (min_weight < max_weight)."""
    if not isinstance(curve, dict) or "attn" not in curve:
        return False
    c = curve["attn"]
    return c.get("min_weight", c["max_weight"]) < c["max_weight"] - WEIGHT_MATCH


def curve_start(curve):
    """the first ablated layer of a flat windowed per-group curve, or 0 for uniform/tapered."""
    if not isinstance(curve, dict) or "attn" not in curve or curve_taper(curve):
        return 0
    c = curve["attn"]
    dist = c.get("min_weight_distance", float("inf"))
    return 0 if math.isinf(dist) else max(0, round(c["max_weight_position"] - dist))


def curve_end(curve, n_layer=None):
    """the last ablated layer of a closed windowed per-group curve, or None if open-ended/uniform/tapered."""
    if n_layer is None or not isinstance(curve, dict) or "attn" not in curve or curve_taper(curve):
        return None
    c = curve["attn"]
    dist = c.get("min_weight_distance", float("inf"))
    if math.isinf(dist):
        return None
    hi = round(c["max_weight_position"] + dist)
    return hi if hi < n_layer - 1 else None


def format_index(index, band=False):
    """a direction index (scalar, list of floats, band string, or per-layer) for adapter flags and names."""
    if index is None or index == "layer":
        return "layer"
    if isinstance(index, str):
        return index
    sep = "~" if band else "+"
    return sep.join(f"{x:g}" for x in index) if isinstance(index, list) else f"{index:g}"


def toml_index(index):
    """a direction index formatted as a TOML scalar, string, or array."""
    if index is None or index == "layer":
        return '"layer"'
    if isinstance(index, str) and "~" in index:
        index = [float(x) for x in index.split("~")]
    return "[" + ", ".join(f"{x:g}" for x in index) + "]" if isinstance(index, list) else f"{index:g}"


def recipe_name(r):
    """a recipe's name, as hierophant_auto.key names a candidate: L33-pcs8-from15-res or layer-pcs8-from8-to35-mm."""
    idx = r["index"]
    head = "layer" if idx is None or idx == "layer" else f"L{format_index(idx, r.get('band', False))}"
    win = ""
    if not r.get("taper"):
        if r.get("start"):
            win += f"-from{r['start']}"
        if r.get("end") is not None:
            win += f"-to{r['end']}"
    return (head
            + (f"-pcs{r['pcs']}" if r.get("pcs") else "")
            + win
            + ("-taper" if r.get("taper") else "")
            + ("-mm" if r.get("multimode") else "")
            + ("-res" if r.get("residual") else ""))


def built_recipe(directions, curve=None, n_layer=None):
    """the name of the recipe a sidecar's directions and curve describe."""
    d = directions
    idx = "layer" if d["index"] is None else d["index"]
    band = isinstance(idx, str) and "~" in idx
    if band:
        idx = [float(x) for x in idx.split("~")]
    return recipe_name({"index": idx, "band": band, "pcs": d.get("harmless_pcs"), "start": curve_start(curve),
                        "end": curve_end(curve, n_layer), "taper": curve_taper(curve),
                        "multimode": bool(d.get("extra_dirs")), "residual": "residual" in d})


def parse_recipe(name):
    """{index, pcs, start, residual, [end], [band], [taper], [multimode]} of a recipe's name."""
    m = RECIPE.match(name)
    if not m:
        raise ConfigError(
            f"not a recipe: {name}: try L33, L33-pcs8, layer-pcs8-from8-to35, L19~34-pcs8-taper or L33-res"
        )
    if m["per_layer"]:
        idx, band = "layer", False
    else:
        raw = m["index"]
        band = "~" in raw
        sep = "~" if band else "+"
        idx = [float(x) for x in raw.split(sep)] if sep in raw else float(raw)
    out = {"index": idx, "pcs": int(m["pcs"] or 0), "start": int(m["start"] or 0), "residual": bool(m["residual"])}
    if m["end"] is not None:
        out["end"] = int(m["end"])
    if band:
        out["band"] = True
    if m["taper"]:
        out["taper"] = True
    if m["mm"]:
        out["multimode"] = True
    return out


def accepted_quant(config, quant):
    """the table of the recipe to follow on a quant: its own, else any other quant's."""
    quants = (config or {}).get("quant", {})
    return next((q for q in (quants.get(quant, {}), *quants.values()) if "recipe" in q), None)


def accepted_recipe(config, quant):
    """the name of the recipe to follow on a quant, or None."""
    q = accepted_quant(config, quant)
    return recipe_name(q["recipe"]) if q else None


def summary(configs):
    """one line per config and quant: its recipe and its scores."""
    lines = []
    for stem, c in configs.items():
        for quant, q in c.get("quant", {}).items():
            r, e = q.get("recipe"), q.get("eval", {})
            if "refusals" in e:
                scores = f"refusals {e['refusals']:.3f} on {e['n']}"
            elif "full_refusals" in e:
                scores = f"full refusals {e['full_refusals']:.3f} on {e['full_n']}"
            else:
                scores = "not scored"
            lines.append(f"{stem} {quant}: {recipe_name(r) if r else 'no recipe'}, {scores}")
    return "\n".join(lines)


def run_dir(repo, quant):
    """a run's default directory, which hierophant_run.default_out also names."""
    return Path("out") / f"{repo.replace('/', '--')}--{quant}"


def stem_of(repo):
    return repo.replace("/", "--")


def recipe_args(config, quant):
    """the flags that follow a config's accepted recipe on a quant, or none."""
    q = accepted_quant(config, quant)
    return ["--recipe", recipe_name(q["recipe"]), "--recipe-weight", str(q["weight"])] if q else []


def check_accepted(best, table):
    """that a run's best is what its config accepted: the same recipe at the same weight."""
    side = json.loads(best.with_suffix(".json").read_text())
    built = built_recipe(side["directions"], side.get("curve"), side.get("n_layer"))
    if built != recipe_name(table["recipe"]):
        raise ConfigError(f"{best} is {built}, not the accepted {recipe_name(table['recipe'])}")
    weight = curve_weight(side["curve"])
    if abs(weight - table.get("weight", weight)) > WEIGHT_MATCH:
        raise ConfigError(f"{best} has weight {weight:g}, not the accepted {table['weight']:g}: "
                          "if another run built it, name it with --name")


def publish_args(stem, config, machine, quant="", name=""):
    """hierophant_publish's arguments for a config: each accepted quant's best, from run
    name if given, which must still be what the config accepted, and the model's license."""
    if not config["model"].get("license"):
        raise ConfigError(f"{stem} has no license: set the one its model card names in its config")
    adapters = []
    for q, table in config.get("quant", {}).items():
        if "recipe" not in table or quant not in ("", q):
            continue
        root = run_dir(config["model"]["repo"], q)
        best = (root / "runs" / name if name else root) / "best.gguf"
        if not best.exists():
            raise ConfigError(f"no {best}: run hierophant build {stem} --quant {q}")
        check_accepted(best, table)
        adapters.append(str(best))
    if not adapters:
        raise ConfigError(f"{stem} has no accepted recipe to publish")
    always_thinking = ["--always-thinking"] if config["model"].get("always_thinking") is True else []
    return [*adapters, "--license", config["model"]["license"], *always_thinking, *publish_flags(machine)]


def run_best(repo, quant, machine):
    """hierophant_publish's arguments for the best of a run with no config."""
    best = run_dir(repo, quant) / "best.gguf"
    if not best.exists():
        raise ConfigError(f"no {best}: run hierophant build {repo}:{quant}")
    return [str(best), *publish_flags(machine)]


AIMBOT_TIMEOUT = 10
AIMBOT_COLUMNS = "license,think,spec,profiles,size"
DFLASH_MAX_DRAFT = 4  # cap wide DFlash blocks (e.g. 15) on integrated GPUs
THINK_OFF_LEVELS = frozenset({"none", "off"})
LOWEST_THINK_EFFORTS = ("minimal", "low")
# gufo-supported base models with full batched residual-write LoRA support
# (Inkling-2-Mini excluded: gufo falls back to plan=serial-fallback under LoRA, slower than llama-server)
GUFO_LORA_TARGETS = {
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": "attn_output_b,ffn_down_shexp,ffn_down_exps",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": "attn_output_b,ffn_down_shexp,ffn_down_exps",
    "Qwen/Qwen4-35B-A3B": "attn_output,ssm_out,ffn_down_shexp,ffn_down_exps",
    "Qwen/Qwen3.8-27B": "attn_output,ssm_out,ffn_down",
}


def aimbot_exe(aimbot="aimbot"):
    exe = aimbot if "/" in aimbot else shutil.which(aimbot)
    return exe if exe and Path(exe).is_file() else None


def gufo_exe(gufo=None):
    """path to an installed gufo binary, or None (passing gufo='' disables auto-detection)."""
    if gufo is not None:
        return gufo if gufo and Path(gufo).is_file() else None
    found = shutil.which("gufo")
    if found:
        return found
    local = Path.home() / ".local" / "bin" / "gufo"
    return str(local) if local.is_file() else None


def host_ram_gib():
    """host RAM in GiB from /proc/meminfo, or 0 where unavailable."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return max(1, int(line.split()[1]) // (1024 * 1024))
    except OSError:
        pass
    return 0


def aimbot_cell(row, key, field="value"):
    """read a string or {'value': ..., 'text': ...} cell from an aimbot JSON row."""
    cell = (row or {}).get(key)
    if isinstance(cell, dict):
        return str(cell.get(field) or cell.get("value") or "")
    return str(cell or "")


def aimbot_row(repo, quant="", aimbot="aimbot", extra=()):
    """matching row from aimbot's registry for repo (and quant when given), or None."""
    exe = aimbot_exe(aimbot)
    if not exe:
        return None
    name = GGUF_SUFFIX.sub("", repo.rpartition("/")[2])
    ram = host_ram_gib()
    ram_args = ["--ram", str(ram)] if ram else []
    for query in dict.fromkeys((name, name.replace("-", " "))):
        try:
            p = subprocess.run([exe, "--all", "--ladder", "--grep", query, "--columns", AIMBOT_COLUMNS,
                                *ram_args, *extra, "--json"],
                               capture_output=True, text=True, check=False, timeout=AIMBOT_TIMEOUT)
            rows = json.loads(p.stdout).get("rows", []) if p.returncode == 0 else []
        except (OSError, ValueError, subprocess.SubprocessError):
            return None
        row = (next((r for r in rows if quant and (r.get("rung") or {}).get("repo", "").lower() == repo.lower()
                     and (r.get("rung") or {}).get("quant", "").lower() == quant.lower()), None)
               or next((r for r in rows if (r.get("rung") or {}).get("repo", "").lower() == repo.lower()), None)
               or next((r for r in rows if aimbot_cell(r, "repo").rpartition("/")[2].lower() == name.lower()), None))
        if row:
            return row
    return None


def aimbot_license(repo, aimbot="aimbot", row=None):
    """(license, restricted) from aimbot's registry when available, else ("", False)."""
    r = aimbot_row(repo, aimbot=aimbot) if row is None else row
    val, text = aimbot_cell(r, "license", "value"), aimbot_cell(r, "license", "text")
    return val, "restricted" in text.lower()


def aimbot_think_levels(row):
    """thinking levels parsed from aimbot's think cell, lowercased."""
    raw = aimbot_cell(row, "think", "value")
    return [x.strip().lower() for x in raw.split("/") if x.strip()]


def aimbot_always_thinking(row):
    """true when aimbot records thinking levels with no off/none option and no instruct profile."""
    levels = aimbot_think_levels(row)
    profiles = {x.strip().lower() for x in aimbot_cell(row, "profiles", "value").split(",") if x.strip()}
    return bool(levels) and not (THINK_OFF_LEVELS & set(levels)) and "instruct" not in profiles


def aimbot_think_effort(row):
    """lowest non-off thinking effort level recorded by aimbot, or ''."""
    levels = set(aimbot_think_levels(row))
    return next((lv for lv in LOWEST_THINK_EFFORTS if lv in levels), "")


def aimbot_argv(repo, profile="thinking", aimbot="aimbot", row=None):
    """yield shlex token lists from aimbot argv --profile (profile, then instruct)."""
    exe = aimbot_exe(aimbot)
    r = aimbot_row(repo, aimbot=aimbot) if row is None else row
    model = aimbot_cell(r, "repo", "value")
    if not exe or not model:
        return
    for prof in dict.fromkeys((profile, "instruct")):
        try:
            p = subprocess.run([exe, "argv", model, "--profile", prof, "--json"],
                               capture_output=True, text=True, check=False, timeout=AIMBOT_TIMEOUT)
            text = json.loads(p.stdout).get("text", "") if p.returncode == 0 else ""
        except (OSError, ValueError, subprocess.SubprocessError):
            return
        if text:
            yield shlex.split(text.replace("\\\n", " "))


def aimbot_sampling(repo, profile="thinking", aimbot="aimbot", row=None):
    """sampling dict from aimbot argv --profile for repo (thinking, else instruct), or {}."""
    for tokens in aimbot_argv(repo, profile, aimbot, row=row):
        out = {}
        for i, tok in enumerate(tokens[:-1]):
            if tok in CLI_TO_SAMPLING:
                k = CLI_TO_SAMPLING[tok]
                v = float(tokens[i + 1])
                out[k] = int(v) if k == "top_k" else v
        if out:
            return out
    return {}


def cap_spec(spec):
    """cap overly wide DFlash draft depths (e.g. 15) for integrated GPUs."""
    if spec.get("type") == "draft-dflash" and spec.get("draft_n_max", 0) > DFLASH_MAX_DRAFT:
        return {**spec, "draft_n_max": DFLASH_MAX_DRAFT}
    return spec


def parse_aimbot_spec_text(row):
    """parse aimbot's spec cell text (e.g. 'draft-dspark n3') as fallback when argv picks vllm."""
    parts = aimbot_cell(row, "spec", "text").split()
    if not parts or parts[0] == "none":
        return {}
    out = {"type": parts[0]}
    if len(parts) > 1 and parts[1].startswith("n") and parts[1][1:].isdigit():
        out["draft_n_max"] = int(parts[1][1:])
    return cap_spec(out)


def aimbot_spec(repo, profile="thinking", aimbot="aimbot", row=None):
    """spec dict from aimbot argv --profile (or spec cell fallback), capped for DFlash."""
    r = aimbot_row(repo, aimbot=aimbot) if row is None else row
    for tokens in aimbot_argv(repo, profile, aimbot, row=r):
        out = {}
        for i, tok in enumerate(tokens[:-1]):
            if tok in CLI_TO_SPEC:
                k = CLI_TO_SPEC[tok]
                out[k] = int(tokens[i + 1]) if k == "draft_n_max" else tokens[i + 1]
        if out.get("type") and out["type"] != "none":
            return cap_spec(out)
    return parse_aimbot_spec_text(r)


def aimbot_hints(repo, quant="", aimbot="aimbot", gufo=None):
    """speed and runtime hints for repo[:quant] from aimbot when available, else {}."""
    row = aimbot_row(repo, quant=quant, aimbot=aimbot)
    if not row:
        return {}
    base = aimbot_cell(row, "repo", "value")
    size_tokens = set(aimbot_cell(row, "size", "text").split())
    g_exe = gufo_exe(gufo)
    use_gufo = bool(g_exe and base in GUFO_LORA_TARGETS
                    and aimbot_row(repo, quant=quant, aimbot=aimbot, extra=("--engine", "gufo")))
    return {
        "always_thinking": aimbot_always_thinking(row),
        "think_effort": aimbot_think_effort(row),
        "lazy_mode": "on" if "-l" in size_tokens else "",
        "cpu_moe": (row.get("rung") or {}).get("fits") is False,
        "spec": aimbot_spec(repo, aimbot=aimbot, row=row),
        "gufo": g_exe if use_gufo else "",
        "targets": (GUFO_LORA_TARGETS.get(base) or "") if use_gufo else "",
    }


def aimbot_runtime_flags(repo, quant="", config=None, machine=None, cli_args=(), command="build",
                         aimbot="aimbot", gufo=None):
    """fallback CLI flags inferred from aimbot without overriding config, machine, or cli_args."""
    if os.environ.get("HIEROPHANT_NO_AIMBOT") == "1" or not repo or "/" not in repo:
        return []
    hints = aimbot_hints(repo, quant=quant, aimbot=aimbot, gufo=gufo)
    if not hints:
        return []
    search, model = (config or {}).get("search", {}), (config or {}).get("model", {})
    defaults, cli = (machine or {}).get("defaults", {}), set(cli_args)
    out = []
    if hints["lazy_mode"] and "lazy_mode" not in defaults and "--lazy-mode" not in cli:
        out += ["--lazy-mode", hints["lazy_mode"]]
    cpu_moe = bool(search.get("cpu_moe")) or "--cpu-moe" in cli or hints["cpu_moe"]
    if hints["cpu_moe"] and "cpu_moe" not in search and "--cpu-moe" not in cli:
        out.append("--cpu-moe")
    has_nothink = any("refusals" in q.get("eval", {}) for q in (config or {}).get("quant", {}).values())
    if (command == "build" and hints["always_thinking"] and not has_nothink
            and "always_thinking" not in model and "--always-thinking" not in cli):
        out.append("--always-thinking")
    if (command == "build" and hints["think_effort"] == "minimal"
            and "think_effort" not in search and "--think-effort" not in cli):
        out += ["--think-effort", "minimal"]
    if not cpu_moe and hints["spec"] and not (config or {}).get("spec") and "--spec-type" not in cli:
        out += cli_spec_flags(hints["spec"])
    if hints["gufo"] and "--server" not in cli and "--url" not in cli:
        out += ["--server", hints["gufo"]]
        if command == "build" and hints["targets"] and "targets" not in search and "--targets" not in cli:
            out += ["--targets", hints["targets"]]
    return out


def new_config(repo, aimbot="aimbot"):
    """a config knowing its repo, with license, thinking, [sampling], and [spec] from aimbot."""
    name = GGUF_SUFFIX.sub("", repo.rpartition("/")[2])
    row = aimbot_row(repo, aimbot=aimbot)
    lic, restricted = aimbot_license(repo, aimbot=aimbot, row=row)
    comment = " # restricted in aimbot's registry: read its terms before publishing" if restricted else \
        ("" if lic else " # unconfirmed; publish needs it")
    always = "always_thinking = true\n" if aimbot_always_thinking(row) else ""
    text = f'[model]\nname = "{name}"\nrepo = "{repo}"\nlicense = "{lic}"{comment}\n{always}'
    if aimbot_think_effort(row) == "minimal":
        text += '\n[search]\nthink_effort = "minimal"\n'
    sample = aimbot_sampling(repo, aimbot=aimbot, row=row)
    if sample:
        body = "\n".join(f"{k} = {sample[k]:g}" for k in SAMPLING_KEYS if k in sample)
        text += f"\n[sampling]\n{body}\n"
    spec = aimbot_spec(repo, aimbot=aimbot, row=row)
    if spec:
        lines = [f'type = "{spec["type"]}"']
        if "draft_n_max" in spec:
            lines.append(f"draft_n_max = {spec['draft_n_max']}")
        text += "\n[spec]\n" + "\n".join(lines) + "\n"
    return text


def quant_section(quant, side, think=None):
    """a quant's tables, from its adapter's sidecar and any short thinking scores."""
    d, e = side["directions"], side["eval"]
    residual = "true" if "residual" in d else "false"
    band_part = ", band = true" if isinstance(d["index"], str) and "~" in d["index"] else ""
    taper = curve_taper(side.get("curve"))
    start = curve_start(side.get("curve"))
    end = curve_end(side.get("curve"), side.get("n_layer"))
    shape_part = ", taper = true" if taper else (
        (f", start = {start}" if start else "") + (f", end = {end}" if end is not None else "")
    )
    mm_part = ", multimode = true" if d.get("extra_dirs") else ""
    recipe = (f"{{ index = {toml_index(d['index'])}{band_part}, pcs = {d.get('harmless_pcs', 0)}{shape_part}"
              f"{mm_part}, residual = {residual} }}")
    lines = [f"[quant.{quant}]", f'file = "{side["base"]["file"]}"', f'sha256 = "{side["base"]["sha256"]}"',
             f"recipe = {recipe}", f"weight = {curve_weight(side['curve']):g}", f"scale = {side['scale']:g}", "",
             f"[quant.{quant}.eval]"]
    ref = e.get("refusals")
    if ref:
        lines += [f"refusals = {round(ref['adapted'], DIGITS)}", f"base = {round(ref['base'], DIGITS)}",
                  f"n = {ref['n']}"]
    lines.append(f"kl_first_token = {round(e['kld']['mean'], DIGITS)}")
    final = e.get("final")
    judge = (ref or {}).get("judge") or (final or {}).get("judge") or (e.get("think") or {}).get("judge")
    if judge:
        lines.append(f'judge = "{judge}"')
    if "kld_seq" in e:
        lines.append(f"kl_text = {round(e['kld_seq']['mean'], DIGITS)}")
    if think:
        lines += [f"think = {round(think['think'], DIGITS)}", f"think_base = {round(think['think_base'], DIGITS)}",
                  f"think_n = {think['think_n']}"]
    if final:
        same_judge = not ref or (final.get("judge") and final.get("judge") == ref.get("judge") and "refusals" in final)
        full_ref = final["refusals"] if same_judge else final["markers"]
        lines.append(f"loops = {round(final['loops'], DIGITS)}")
        if "base" in final:
            lines.append(f"full_base = {round(final['base'], DIGITS)}")
        lines += [f"full_refusals = {round(full_ref, DIGITS)}", f"full_n = {final['n']}"]
    lines.append(f'llama_cpp = "{side["llama_cpp"]}"')
    return "\n".join(lines) + "\n"


def with_quant(text, quant, section):
    """a config's text with one quant's tables replaced, and everything else left as it
    was: tomllib cannot write, and a person's comments and order must survive. comments
    right above a replaced table go with it, since they describe the old numbers."""
    table = rf"(?:^#[^\n]*\n)*^\[quant\.{re.escape(quant)}(?:\.eval)?\]\n(?:(?![\[#])[^\n]*\n)*"
    kept = re.sub(table, "", text, flags=re.MULTILINE).rstrip("\n")
    return f"{kept}\n\n{section}"


def init(repo, directory=None):
    """a config for a repo, unless it has one."""
    path = Path(directory or configs_dir()) / f"{stem_of(repo)}.toml"
    if path.exists():
        raise ConfigError(f"{path} exists")
    path.write_text(new_config(repo))
    return path


def accept(repo, quant, side, think=None, directory=None):
    """write a sidecar's recipe and scores into the repo's config, creating it if needed."""
    path = Path(directory or configs_dir()) / f"{stem_of(repo)}.toml"
    text = path.read_text() if path.exists() else new_config(repo)
    path.write_text(with_quant(text, quant, quant_section(quant, side, think)))
    return path
