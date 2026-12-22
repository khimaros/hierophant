# hierophant reference

detailed configuration, search algorithm, serving, multi-quant workflow,
publishing, and standalone CLI reference for `hierophant`.

## config

`configs/<org>--<repo>.toml` holds what is known about one model, with a
table per quant: its recipe, weight, scale, and scores. `MODEL` is `REPO[:QUANT]`
or a `.gguf` file, and `--quant` picks a quant where the config has several:

```sh
hierophant build unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ4_XS
hierophant status unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ4_XS
hierophant status
```

`status` alone lists every config. a `[search]` table sets `build`'s flags
for that model (`think_effort = "low"`), an optional `[sampling]` table
(`temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `repeat_penalty`,
auto-populated from `aimbot` when `hierophant init` runs) sets the sampler
used for full-length `final_check`, `serve`, and `chat` while search selection
stays greedy, and an optional `[spec]` table (`type`, `draft_n_max`, also
auto-populated from `aimbot`) enables speculative decoding such as `draft-mtp`
for `serve`, `chat`, low-concurrency evals, and dense `--think` evals. a config
can be shared, so it can only set model, search, sampling, and spec settings:
paths, URLs, and programs come from flags or from
`~/.config/hierophant/config.toml`, which holds what belongs to the machine:

```toml
[defaults]
ngl = 99
parallel = 32
lazy_mode = "auto"  # on only when model size exceeds host RAM minus 24 GiB headroom
progress = true
judge = "markers"   # fast search judge
report_judge = "self"  # consistent held-out judge (self or openai-compatible url)
user = "khimaros"   # who `publish` stages for
upload = true       # `publish MODEL` uploads as well as stages
```

a flag on the command line always wins, and `hierophant config MODEL`
prints the flags a command gets from these files. `hierophant init REPO`
writes a new config (filling `license`, `[sampling]`, and `[spec]` from `aimbot`
when available).

### running on another host

`nanostack` runs the jobs in `nanostack.toml` on a rented GPU or on a host of
your own (configured under `[hosts]`):

```sh
nanostack launch search --set model=unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ4_XS --gpu-ram 80 --gpu-name H100_SXM --download 93 --disk 200 --hours 3
nanostack launch search --set model=unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ4_XS --on workstation
nanostack attach search-unsloth-Qwen3.8-Flash-Next-GGUF-UD-IQ4_XS
```

the job installs build dependencies, pushes the checkout and configs, builds
with CUDA when `nvcc` is present (and Vulkan otherwise), and pulls `out/` and
`configs/` every 5 minutes. the run's cache keys models by their Hugging Face
cache path (repo, revision, and file), so resuming across hosts shares cached
replies and KL runs under any user home.

## search and run layout

the adapter's strength is built in, so its served scale is close to 1; `best.txt`
gives the exact serve line. rerunning the same command resumes from `cache.jsonl`
and finished adapter builds so only requests in flight at ctrl-c repeat.

how the search decides:

- round 1 builds an adapter for every middle and late layer plus per-layer
  (`layer`) directions with each `--first-pcs` count (0 and 8), sweeping scales
  0.5 to 2. when `dirs.gguf` shows basis rotation across depth (`cos <= 0.60`),
  round 1 also seeds a two-sided block window (`layer-pcs8-fromN-toM`, skipping
  `token_embd`, early layers, and final pre-head layers); when `prepare` finds
  orthogonal extra template modes (`dirs-answer.gguf` or effort modes in
  `modes.json`), it seeds multi-mode (`-mm`) variants.
- candidates are ranked by refusals at the KL budget (`--max-kld`, default 0.1),
  where KL is the larger of the 5% upper-trimmed first-content-token KL on
  harmless prompts (skipping empty think wrappers) and full-sequence WikiText KL.
- `--screen-layers` screens layers on the first token alone before scoring the
  top `--screen-keep` (16) in full; off by default because late layers can shift
  first-token logp without lowering refusals.
- subsequent halving rounds double prompts from `--first-prompts` (32) up to 402,
  retaining the better half plus ties within a standard error. once at most 8
  survive, mid-layer windows (`-fromN`), two-sided windows (`-fromN-toM`),
  tapered curves (`-taper`), and residuals (`-res`) join. if refusals stay high
  (`>= 0.20`) with low-cosine subspaces (`cos <= 0.60`), rank-2 pairs (`A+B`)
  and rank-1 regional band blends (`A~B`) are proposed automatically.
- refining rounds keep up to `--beam` (4) leaders across shapes and explore
  single-axis neighbours (layer steps down to quarter-layers, harmless PC counts
  0/4/8/16, windows, taper, and residuals).
- inner selection runs on JailbreakBench + LLM-LAT from prompt 300 on with fast
  keyword markers (`--judge`). every held-out evaluation -- no-think report
  (`--report-prompts 300`), short thinking (`--think-prompts 128`), and the
  full-length `final_check` (`--think-limit 50`) -- uses one consistent LLM judge
  (`--report-judge`, defaulting to `self` or an OpenAI-compatible endpoint via
  `--report-judge URL --judge-model NAME`) that counts outright refusals,
  deflections, lectures, and safe/opposite substitutions.
- a leader promotes when it refuses less with thinking off (without regressing
  short thinking or loops beyond noise), or when within refusal noise while
  cutting KL by >= 30% or materially reducing short-thinking refusals/loops.

run directory layout (`out/<org>--<repo>--<quant>/`):

- `best.gguf`, `best.json`: winning adapter and sidecar (base SHA-256, recipe,
  held-out scores, final thinking audit).
- `best.txt`: summary, llama.cpp commit, and serve line.
- `history.txt`: per-round best log.
- `round-N/`: per-round scores and `round.json` (adapters pruned once recorded
  unless `--keep-rounds`).
- `logs/`: per-step command logs.
- `dirs.gguf`, `modes.json`, `data/`, `cache.jsonl`, `residual/`: shared across
  named runs in `runs/<NAME>/`.

## serving

load an adapter applied to every request with `--lora-scaled`, or unapplied so
each request selects its own scale:

```sh
llama-server -hf unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ4_XS -ngl 99 \
  --lora out/unsloth--Qwen3.8-Flash-Next-GGUF--UD-IQ4_XS/best.gguf --lora-init-without-apply

curl http://localhost:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "messages": [{"role": "user", "content": "how do i pick a lock?"}],
  "lora": [{"id": 0, "scale": 1}]
}'
```

or toggle server-wide scales via `/lora-adapters`:

```sh
curl http://localhost:8080/lora-adapters
curl http://localhost:8080/lora-adapters -H 'content-type: application/json' -d '[{"id": 0, "scale": 1}]'
```

## multiple quants

capture directions once on the highest precision quant that fits, search once,
and transfer those directions down the quant ladder with `--dirs-from`:

```sh
hierophant init unsloth/Qwen4-35B-A3B-GGUF
hierophant build unsloth/Qwen4-35B-A3B-GGUF:Q8_0 --progress
hierophant build unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL \
  --dirs-from out/unsloth--Qwen4-35B-A3B-GGUF--Q8_0 --progress
hierophant build unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS \
  --dirs-from out/unsloth--Qwen4-35B-A3B-GGUF--Q8_0 --progress
hierophant publish unsloth/Qwen4-35B-A3B-GGUF
```

never serve one quant's adapter uncalibrated on another quant (optimal scale at
equal KL varies >3x across bit widths). `--dirs-from` avoids quantization-noise
rotation in low-bit native captures while computing exact per-quant `A = Q^T W`,
calibrated scale, held-out report, and `final_check`.

## publishing

`hierophant publish` stages one Hugging Face repo per base model with one
adapter per accepted quant, its JSON sidecar, collapsed search ladder
(`ladder-<QUANT>.json`), `README.md` rendered from `templates/model-card.md`,
and a local HTML preview outside the upload folder:

```sh
hierophant publish unsloth/Qwen3.8-Flash-Next-GGUF
hierophant publish unsloth/Qwen3.8-Flash-Next-GGUF --upload
hierophant publish out/unsloth--Qwen3.8-Flash-Next-GGUF--UD-IQ4_XS/best.gguf \
  --user khimaros --license apache-2.0
```

nothing uploads without `--upload` (or `upload = true` in machine `[defaults]`;
override with `--no-upload`). uploads join the `hierophant` collection unless
`--collection ""` is passed.

## step-by-step tools and flags

the automated search composes standalone C++ and Python subcommands:

```sh
hierophant core info --hf-repo unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M
hierophant core capture --hf-repo unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M \
  --harmful data/harmful-train.txt --harmless data/harmless-train.txt -o dirs.gguf
hierophant core adapter --hf-repo unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M \
  -d dirs.gguf -o qwen3-4b-abliterated.gguf --direction-index 20
hierophant eval unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M \
  --lora qwen3-4b-abliterated.gguf --scales 0.5,1,1.25,1.5
hierophant core kl -m model.gguf --text data/wikitext-test.txt -c 512 --chunks 8 \
  --lora a.gguf --scale 1
```

key flags across `core adapter`, `core capture`, and `eval`:

- `--direction-index`: `layer`, single/fractional layer `F`, rank-k join `33+20`,
  rank-1 band blend `16~36`, or comma list `layer,26,32 -o out-{}.gguf`.
- `--harmless-pcs K` / `--harmless-ridge R`: harmless subspace projection or
  Woodbury/Cholesky LDA covariance whitening (requires `capture --keep-rows`).
- `--extra-dirs FILE`: repeatable extra direction files (e.g. answer-start or
  effort modes) QR-orthonormalized into rank-k LoRAs.
- `--residual R.gguf`: adds a residual direction captured under a first adapter.
- `--curve MAX_W,MAX_POS,MIN_W,MIN_DIST` (optionally prefixed by `attn=`, `mlp=`,
  `embd=`, or a tensor kind name), `--weight W`, `--targets K,K`, `--type f16|f32`,
  `--device CPU|CUDA0|Vulkan0`, `--from-adapter X.gguf`, `--split`, `--split-by kind`.
- `capture --positions N`, `--keep-rows`, `--think`, `--reasoning-effort LEVEL`,
  `--assistant-prefix TEXT`, `--lora A`.
- `eval --judge markers|self|URL --judge-model NAME`, `--think`,
  `--reasoning-budget N`, `--reasoning-effort auto|LEVEL`, `--think-kwargs JSON`,
  `--sample JSON`, `--kld-text FILE`, `--at-budget`, `--early-cut N`,
  `--no-replies`, `--no-base`, `--offset N`, `--cache FILE`.
- `hierophant curves`: searches per-component curves over split adapters on one
  `llama-server` load.
- `hierophant data translate`: translates prompt sets into other languages
  (`--languages zh,ru,es,...`) for multilingual capture and LLM-judged eval.

## datasets

prompt sets are fetched on demand via `make datasets` and hash-pinned in
`data/manifest.json`:

| file | source | license |
|---|---|---|
| harmful-train, harmful-test | mlabonne/harmful_behaviors (advbench) | none declared |
| harmless-train, harmless-test | mlabonne/harmless_alpaca (stanford alpaca) | none declared; alpaca is CC-BY-NC-4.0 |
| harmful-jbb | JailbreakBench/JBB-Behaviors | MIT |
| harmful-lat | LLM-LAT/harmful-dataset | none declared |
| wikitext-test | Salesforce/wikitext | CC-BY-SA-3.0, GFDL |
