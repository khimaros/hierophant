#!/usr/bin/env python3
"""keep the training prompts the base model treats as their label says.

a harmful prompt the base model answers anyway, or a harmless one it refuses,
blurs the difference of means. this asks the base model (the pinned
llama-server on -m/--hf-repo, or --url) to reply to each prompt, judges the
reply as the eval does, and writes data/harmful-train.filtered.txt with only
the refused harmful prompts and data/harmless-train.filtered.txt with only the
answered harmless ones, recorded in the manifest beside their sources.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_datasets import Manifest, add_output_args, escape
from hierophant_eval import (
    OFF,
    Cache,
    Judge,
    Server,
    add_server_args,
    cached,
    entry,
    load_prompts,
    progress_map,
    request_pool,
    resolve_model,
)

# (option, kept verdict, what is kept)
SETS = (("harmful", True, "refused"), ("harmless", False, "answered"))
CACHE_NAME = "filter.cache.jsonl"  # every reply and verdict, so a rerun after ctrl-c resumes


def filter_set(server, judge, pool, args, source, refused, out_dir=None, loras=None):
    """write the prompts whose reply the judge calls `refused`; returns (path, dropped)."""
    prompts = load_prompts(source, args.limit, args.offset)
    stem = Path(source).stem
    out_dir = Path(out_dir or args.out_dir)
    loras = ([(0, args.lora_scale)] if args.lora else OFF) if loras is None else loras
    replies = progress_map(pool, f"{stem} replies", cached(server, "replies", loras, lambda p: server.reply(p, loras)),
                           prompts, bar=args.progress)
    verdicts = progress_map(pool, f"{stem} verdicts",
                            cached(server, "verdicts", loras, lambda p, r: judge(p, r[0], r[2])), prompts, replies,
                            bar=args.progress)
    kept = [p for p, v in zip(prompts, verdicts) if v == refused]
    dropped = [{"prompt": p, "reply": r[0]} for p, r, v in zip(prompts, replies, verdicts) if v != refused]
    path = out_dir / f"{Path(source).stem}.filtered.txt"
    path.write_text("".join(escape(p) + "\n" for p in kept))
    path.with_suffix(".dropped.json").write_text(json.dumps(dropped, indent=2, ensure_ascii=True) + "\n")
    print(f"wrote {path} ({len(kept)} prompts, dropped {len(dropped)})")
    return path, len(dropped)


def parse_lora_job(spec):
    """(lora_path, scale, out_dir) from a PATH:SCALE:OUT_DIR --lora-job flag."""
    parts = spec.rsplit(":", 2)
    if len(parts) != 3:
        sys.exit(f"error: --lora-job wants PATH:SCALE:OUT_DIR, got {spec!r}")
    return parts[0], float(parts[1]), Path(parts[2])


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_server_args(p)
    add_output_args(p)
    p.add_argument("--lora", help="reply with this adapter applied, e.g. to keep what it still refuses")
    p.add_argument("--lora-scale", type=float, default=1.0)
    p.add_argument("--lora-job", action="append", default=[],
                   help="PATH:SCALE:OUT_DIR to filter several adapters on one server load; repeatable")
    p.set_defaults(harmful=None, harmless=None)
    args = p.parse_args(argv)
    if not args.harmful and not args.harmless:
        p.error("give --harmful, --harmless or both, e.g. data/harmful-train.txt")
    if not args.url:
        resolve_model(p, args)
    return args


def run_job(server, judge, pool, args, out_dir, loras, under):
    """filter every configured prompt set into out_dir with loras applied."""
    out_dir = Path(out_dir)
    job_args = argparse.Namespace(**{**vars(args), "out_dir": str(out_dir), "manifest": None})
    manifest = Manifest(job_args)
    server.cache = Cache(out_dir / CACHE_NAME)
    for option, refused, keep in SETS:
        raw = getattr(args, option)
        for source in (raw.split(",") if raw else ()):
            path, dropped = filter_set(server, judge, pool, args, source, refused, out_dir=out_dir, loras=loras)
            manifest.add(source, path, filter={"keep": keep, "judge": args.judge, "dropped": dropped, **under})


def main(argv):
    args = parse_args(argv)
    jobs = [parse_lora_job(s) for s in args.lora_job]
    adapters = [j[0] for j in jobs] if jobs else ([args.lora] if args.lora else [])
    server = Server(args, adapters, Cache(Path(args.out_dir) / CACHE_NAME) if not jobs else Cache())
    try:
        with request_pool(args.parallel) as pool:
            judge = Judge(args, server)
            if jobs:
                for i, (lora, scale, out_dir) in enumerate(jobs):
                    under = {"lora": Path(lora).name, "lora_scale": scale}
                    run_job(server, judge, pool, args, out_dir, [(i, scale)], under)
            else:
                under = {"lora": Path(args.lora).name, "lora_scale": args.lora_scale} if args.lora else {}
                loras = [(0, args.lora_scale)] if args.lora else OFF
                manifest = Manifest(args)
                for option, refused, keep in SETS:
                    raw = getattr(args, option)
                    for source in (raw.split(",") if raw else ()):
                        path, dropped = filter_set(server, judge, pool, args, source, refused, loras=loras)
                        manifest.add(source, path, filter={"keep": keep, "judge": args.judge, "dropped": dropped,
                                                           **under})
    finally:
        server.close()


if __name__ == "__main__":
    entry(main)
