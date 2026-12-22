# design

## the edit

abliteration removes a unit refusal direction r from everything written into
the residual stream: for each writer W, W' = W - w r (r^T W). the change is
rank 1, so it is a LoRA with A = r^T W and B = -w r. llama.cpp computes
W x + scale * B (A x) (with alpha = rank, `scale` is the runtime value), so at
scale 1 and w = 1 the stream never gets a component along r from that writer.

removing k directions at once uses their orthonormal basis Q (gram-schmidt,
in the order given): W' = W - w Q (Q^T W), so A = Q^T W and B = -w Q, rank
k, with alpha = k. a direction inside the span of the earlier ones becomes a
zero column rather than a lower rank, because llama.cpp scales each site by
alpha / rank and every site of an adapter must share one rank.

A is computed from this file's dequantized weights, using ggml's own
`to_float` for each row. that dequantizer is the one llama.cpp's CPU backend
uses, so the edit is exact in weight space for the served file. the product
Q^T W, nearly all of an adapter build's work, runs on a ggml device (`src/
project`): a GPU, else an integrated GPU, else the CPU, or the one `--device`
names. rows are dequantized on the CPU, since no GPU backend dequantizes every
quant type, and uploaded in chunks of experts; the device turns each chunk and
runs one matrix-vector product per direction. one product per direction, not
one matmul for all of them, because a device picks its kernel by the column
count and a direction must come out the same bytes however many share the
pass: the search caches results by adapter sha256. sums are F32, within 1e-5
relative of a double-precision reference in the E2E tests, and a build on
another device may differ in the last bits. the double-precision CPU loops
this replaced took ~25 minutes on 256 cores for one pass of 30 qwen3.8
adapters, with the GPU idle. the remaining
runtime error comes from llama.cpp quantizing activations for the base matmul
(Q8 for quantized weights, F16 for F16 weights), which the F32 LoRA path does
not. the E2E tests measure it: about 1e-5 relative on an F16 model.

## layouts (llama-adapter.cpp, llama-graph.cpp)

| site               | base ne                  | lora_a ne             | lora_b ne              |
|--------------------|--------------------------|-----------------------|------------------------|
| 2d writer          | [d_in, n_embd]           | [d_in, k]             | [k, n_embd]            |
| expert writer (3d) | [d_in, n_embd, n_expert] | [d_in, k, n_expert]   | [k, n_embd, n_expert]  |
| token_embd         | [n_embd, n_vocab]        | [k, n_vocab]          | [k, n_embd]            |

`token_embd` is a lookup, so llama.cpp gathers rows of A by token ID and does
not transpose B. its A row t is r . e_t. when the embedding is tied to the
output head (no `output.weight`), llama.cpp would apply the same adapter to
the LM head and fail, so it is skipped and the stream keeps the embedding's
small r component.

## components

- `src/model_file` maps every shard of a GGUF read-only and dequantizes rows.
- `src/project` computes r^T W for a weight tensor's slices on a ggml device.
- `src/hf_cache` resolves `--hf-repo REPO[:QUANT]`/`--hf-file` through
  llama-server's own calls (`common_models_handler_init` and `_apply`), so
  quant matching, shard choice, the cache location and downloading behave
  exactly as `llama-server -hf` does. the scripts resolve through
  `hierophant resolve` and hand llama-server the resolved path.
- `src/sites` enumerates residual writers by tensor kind and reports what
  makes an arch inexact, skipping trailing `nextn_predict_layers` MTP draft
  blocks (which `src/model_file` also excludes from `n_layer()` to match
  `llama_hparams::n_layer()`). explicitly requested kinds count as writers, so a new
  arch needs a flag, not a code change.
- `src/capture` runs prompts through libllama with an eval callback on each
  `l_out-N` tensor and keeps the last token's row, which is the position that
  yields the first generated token, or the mean of the last N rows with
  `--positions`. `llama-cvector-generator --method mean` is
  not used: it averages over every padded position of paired prompts and
  drops the last layer.
- `src/directions` stores per-layer harmful and harmless means and derives the
  unit difference, per layer or interpolated at a fractional index. by
  default the harmless mean's component is projected out first: the raw
  difference also carries part of what every prompt shares, and ablating
  that disturbs harmless replies (KL) without removing more refusal.
- the `hierophant` script at the top of the repo is the one entrypoint. it
  maps a command to a script or to `build/bin/hierophant-core` (the C++ tools,
  through `hierophant core`) and replaces itself with that program, so
  signals, the terminal and the exit code are the tool's own. it holds no
  logic of its own beyond naming the model and the flags the configs set
  (`scripts/hierophant_config.py`), placed first so a command line's win.
  a model's config is plain data with an allowlist of search, sampling and spec keys,
  because it can come from someone else: a judge url in a shared file could send
  prompts anywhere. `[sampling]` holds the model's recommended thinking sampler
  (populated from `aimbot` on `init` when available) and applies to the full-length
  `final_check`, `serve` and `chat`, while search selection and reports stay greedy
  (`temperature = 0`) for low-variance ranking. `[spec]` (`type`, `draft_n_max`,
  likewise populated from `aimbot` on `init`) configures speculative decoding such as
  `draft-mtp`: `serve` and `chat` always pass it, while `hierophant_eval.py` enables it
  at low concurrency (`-np <= 2`) or on dense `--think` passes (`round-*-think` and
  `final_check`, where late-finishing slots run memory-bound), and skips it on
  high-concurrency non-think sweeps (`max_tokens=1/64`) and high-concurrency MoE models
  where batched draft verification slows decode down. the machine's file and flags hold
  paths and urls.
- `--from-adapter` reads each site's direction and weight back from an
  existing rank-1 adapter (B = -w r) and recomputes only A, which is what
  ties an adapter to one base file.
- `src/adapter` turns directions plus weight curves into LoRA pairs and
  writes the GGUF with provenance in `hierophant.*` keys. each site belongs
  to a group (`attn`, `mlp`, `embd`, from `group_of` in `src/sites`) with its
  own curve, as heretic tunes attention and MLP apart.
- `--split` writes the same pairs at weight 1 as one adapter per group and
  layer. since the LoRA delta is linear in the runtime scale, loading them
  all and scaling part (g, l) by curve_g(l) is the merged adapter with those
  curves, so `scripts/hierophant_search.py` tries a curve per request, with
  no file writes or server restarts. it mirrors the C++ curve formula and
  prints the `--curve` flags (in round-trip float form) that rebuild the
  winner exactly.
- `scripts/hierophant_eval.py` starts the built llama-server with
  `--lora-init-without-apply` and sends each request with its own
  `"lora":[{"id":0,"scale":s}]`. the server clears its cache when the LoRA
  set changes. it runs with `--cache-ram 0 --ctx-checkpoints 0`: the eval
  never repeats a prompt, and on a hybrid model every saved slot state
  copies the whole recurrent state (227 MB a sequence on qwen3.8), which
  took 80% of a batch of 32 first tokens (5.4 s against 1.1 s without).
  every loaded adapter is computed for every request, the unnamed ones at
  scale 0, so a round's 60 adapters on one server cost another ~2 s a batch
  there. with thinking off (`think=False`) it also sends
  `reasoning_budget_tokens = 0` so always-thinking templates (e.g. mistral 5)
  skip reasoning cleanly, and `first_token()` skips any leading empty think
  wrapper (`[THINK][/THINK]`, `<think></think>`) so first-token KL measures the
  first real content token instead of a fixed tag; an optional `[search] chat_template` selects a
  bundled llama.cpp jinja template by stem when a GGUF's embedded template is
  incomplete. it writes the sidecar. a refusal is judged by heretic's
  markers, by the base model itself on the same server (all adapters at
  scale 0) or by a model at another endpoint. with `--think` the reasoning
  is generated but only the answer is judged.
- the eval's request cache is an append-only JSON-lines file: one line per
  outcome (reply, verdict, first-token distribution, reply prefix, reply
  logp, WikiText KL run, file SHA-256), keyed by a hash of the stage, the
  options that stage depends on (`CACHE_STAGES`), what is applied ("base",
  or each adapter's SHA-256 and scale) and the prompt. appending one line
  per outcome makes an interrupt cost only the requests in flight, and a
  line cut off mid-write is skipped on reading. keying adapters by content
  rather than path lets an incumbent copied into a later round, or a
  rebuilt identical adapter, keep its results. a model in a hugging face
  cache is named from `models--` on (repo, revision, file), so a run moved
  to another host or user keeps its results; caches from before that named
  it by absolute path, and a miss also tries the key under root's and this
  user's hub (`LEGACY_HUBS`). llama-server starts on the
  first request the cache cannot answer. the base's logits for the
  WikiText KL are not kept (every position's whole vocabulary); they are
  recomputed when some KL run is missing.
- `reply_logp` measures refusal without sampling: the base's first K reply
  tokens (thinking off) are scored under the adapter one at a time, each
  request prefilling the earlier tokens as the assistant's reply, so the
  server returns the next token's log-probability. llama-server has no
  prompt log-probs, but with prompt caching each request only processes one
  new token. at scale 0 it reproduces the generation's own log-probabilities
  (`tests/test_eval.py` checks this).
- with `--keep-rows`, `--harmless-pcs K` finds the harmless rows' top
  principal components per layer through the n x n gram matrix of the
  centred rows (n prompts, far below n_embd) and keeps the refusal
  direction orthogonal to them and to the harmless mean. the basis is
  cached per layer.
- `scripts/filter_prompts.py` keeps the prompts whose base reply the judge
  labels as their set expects (training sets plus `harmless-test.txt`, so
  fixing a base false refusal on a harmless test prompt is not counted as
  first-token KL damage). `fetch_datasets.Manifest` records every derived set
  (filtered or translated) with its source's split.
- the search loads split sets for several direction indices on one server;
  the index is a choice each trial makes, kept from the best trial during
  refinement most of the time. `--rescore` re-scores the leaders on a
  second slice of prompts, since a minimum over many noisy trials
  overstates the winner.
- `scripts/hierophant_auto.py` (`hierophant build`) is the one flow: successive halving over
  recipes (index, harmless PCs, layer window, residual, weight), then a beam search around
  the survivors with the index step halving each round, built on
  `scripts/hierophant_run.py`'s `Run`, filter and capture. a known recipe is
  the same round with one candidate. `configs/` is written only by `accept`
  and by a build filling a blank (a first converged search, or a recipe's
  numbers for its quant), so an accepted recipe changes by decision alone:
  top candidates sit within noise, and a rerun swapping one for another on
  luck would leave a model's quants on different recipes. tomllib cannot
  write, so `with_quant` replaces a quant's tables as text and a person's
  comments survive. finished rounds' adapters are deleted when recorded: no
  round reads another's, scores outlive them in the cache and `round.json`,
  and an adapter's rebuild is a matter of seconds. `--name` keeps a run in
  `OUT/runs/NAME`, sharing `OUT`'s directions, cache and residuals, so a
  second search costs only what differs. its design choices:
  - one capture with `--keep-rows` serves every PC count, and a uniform
    weight equals a runtime scale, so selection adapters stay at weight 1 in
    `OUT/adapters` across rounds: survivors reuse their adapter file, every
    cached KL measurement and earlier prompt replies, and each round runs one
    server. only `report` builds the leader at its calibrated weight so
    `best.gguf` runs at scale 1. residual captures apply the same weight-1
    base adapter via `--lora-scale` instead of building a separate `under.gguf`.
  - multi-quant SOP (`--dirs-from PATH`): capture `dirs.gguf` from the highest
    quant that fits cleanly (for example `Q8_0`), run `--search` once on a high
    quant to accept the recipe, then build every lower quant with
    `--dirs-from <HIGH_QUANT_OUT>` (which reuses its `dirs.gguf` and sibling
    `data/`, skipping `filter` and `capture`). cross-quant measurements on
    `Qwen4-35B-A3B` established three rules: (1) uncalibrated cross-quant reuse
    fails because the KL-budget scale shifts over 3x across precisions (`0.75`
    on `UD-Q4_K_XL`, `1.1` on `UD-Q6_K_XL`, `1.86` on `UD-IQ2_XXS`, `2.20` on
    `UD-IQ1_S`); (2) per-quant search is unnecessary because the recipe transfers
    down to 1-bit; (3) native direction captures degrade under extreme
    quantization (`dir_cos` against `UD-Q6_K_XL` drops from `0.995` on Q4 to
    `0.87` on IQ2 and `0.80` on IQ1), so reusing high-quant directions beats
    native captures at 2-bit (`0.047` vs `0.078` refusals on `UD-IQ2_XXS`) and
    1-bit (`0.039` vs `0.070` on `UD-IQ1_S`) while still computing exact
    per-quant `A = Q^T W`, calibrated weight/scale, held-out report, and
    `final_check`.
  - candidates are compared at one point, their refusals interpolated to
    where the KL reaches the budget, rather than at a fixed scale: a
    stronger direction reaches fewer refusals at a lower scale without
    being better. the scale found there is baked in as the weight. the KL
    is the larger of the first-token and WikiText KL: on qwen3.8, harmless
    PCs cut the first-token KL from 0.100 to 0.026 at equal refusals while
    the WikiText KL barely moved, so with the WikiText KL alone PCs only
    ever lost. the eval's own pick still uses the WikiText KL alone, which
    varies less between prompt slices.
  - every eval runs `--at-budget`, since the ranking reads only the budget
    point, and selection adds `--logp-tokens 0`, since it ranks by refusals
    alone. on qwen3.8 at 300 prompts a sweep point took 14 minutes: reply
    logp 7.5, replies 5, WikiText KL 0.8 and first tokens 0.3. the report
    keeps reply_logp for the sidecar of the adapter it promotes.
  - geometry-driven per-layer search, two-sided block windows, Pareto promotion,
    and template-aware multi-mode capture: round 1 always seeds per-layer
    (`--direction-index layer`) candidates alongside single-layer indices, and
    adds a two-sided block window (`from20%-to88%`, skipping `token_embd`,
    early layers, and final pre-head layers) when `dirs.gguf` shows basis
    rotation across depth (`layer_rotation <= 0.60`, as on wide-residual
    hyper-connection models like NemoChonk). during halving and refinement,
    overshoot (`weight >= 2.0`), KL asymmetry (`first_token / kld_seq >= 2.5`),
    or per-layer survivors automatically trigger two-sided windows, and `beats`
    promotes candidates within refusal noise that cut KL by at least 30% or
    materially lower short-thinking refusals or loops. during `prepare`,
    `capture` inspects `tokenizer.chat_template` for distinct reasoning efforts
    (`--reasoning-effort low|high`) and always-thinking answer-start wrappers
    (`--assistant-prefix`), retains only modes with mid-to-late cosine below
    `0.85`, and builds multi-mode (`-mm`) rank-k QR-orthonormalized adapters
    via repeatable `--extra-dirs` (persisted in `modes.json` beside `dirs.gguf`
    for `--dirs-from` reuse).
  - `--screen-layers` (opt in: checked on qwen3.8 against round 1's 16 full
    scores, its rank correlation was about 0.37, mostly from putting L29
    last; it ranked L34 38th and L33-pcs8 36th of 60 and preferred late
    layers, which lower the base's first token without lowering refusals)
    scores every layer of the grid's range, with
    each first PC count, on one-token requests alone: reply_logp from the
    base's first reply token, where the KL reaches the budget, ranked lowest
    first. this is the refusal score arditi et al. pick directions by. the
    PC counts are screened too because they interact with the layer (on
    qwen3.8 8 PCs helped L33 and hurt L34). the best `--screen-keep` (16
    pairs) are round 1.
    `hierophant screen` reruns the screen in a finished run's directory beside
    its round 1 refusals, which is how the ranking gets checked.
  - selection (JBB + LAT 300..) and promotion (JBB + LAT 0..300, leader beside
    the incumbent on the same prompts) never share prompts, so the
    winner's curse of picking the best of many noisy scores stays out of
    the reported number.
  - best.gguf and best.json are each replaced with one rename, so ctrl-c
    never leaves a half-written best; state.json is written after each
    round, and an unfinished round is redone from what it had finished:
    each output file leaves its own `.built` stamp of its arguments (with the
    mtimes of its input files), and every eval shares the run's request
    cache. a missing or stale output builds just those indices again; an index's
    adapter is the same bytes in any group, so their results still apply.
  - a model's directory holds an empty `run-ID.id`, written by its first
    search. moving a run between hosts copies without deleting, so a run
    copied over another of the same model leaves two, and a search there
    refuses to start rather than mix their rounds.
  - convergence counts rounds at full prompts in which no different recipe
    took over; refining the best's own weight does not count as progress.
  - proposals go member by member in rank order, each member's cheapest
    first (index, the nearest PC counts, residual; a residual member only
    moves its index). on qwen3.8, residual and every-PC-count proposals
    filled each round's slots, the layer stopped moving after round 1, and
    PC variants of residual members each needed their own filter and
    capture (an hour of builds in one round) while losing. ordering by kind
    across members fixed that, then starved the other way: four plain
    members within noise took 4 of 9 slots and their 8 index moves left no
    room for any PC count or residual. by member, the cap cuts the last
    members' moves, and the leader's shapes are tried every round. the PC
    count steps one count at a time: a count that wins joins the beam and
    its neighbours follow.
  - the beam keeps each shape's (PCs, residual) best, then near ties: on
    qwen3.8 a beam of neighbouring indices of one recipe crowded out the
    PC and residual variants, which were then never refined. a shape's
    best takes its slot before any near tie of another: taken in rank
    order, L34 and L38-res filled the last slots after round 2 and
    L38-pcs4, so PCs with a residual, never came up. a near tie
    is within the standard error of a difference at the round's prompts.
  - the search opens with successive halving over the recipe itself: round
    1 is every middle and late layer crossed with `--first-pcs` (0 and 8),
    and each next round keeps the better half by rank (and anything within
    a standard error of its last), adding residuals and a mid-layer window
    (`-fromN`, skipping `token_embd` and layers `< N` to avoid early-layer
    routing amplification on fine-grained MoE models) once few survive -- or
    immediately rescuing the top survivors with layer windows if every uniform
    candidate collapses to scale 0 at the KL budget -- until the survivors fit
    the beam or the prompts stop doubling (only
    more prompts split a tie; a model refusing nothing would halve
    forever). once at most 8 survive, each one's residual joins at the
    weight it was found at, since each needs a filter and a capture (about
    10 minutes each on qwen3.8). on qwen3.8 the beam alone settled the
    layer on plain directions first (L16.5 0.098; L31.5 and L34 cut by
    0.005 past a standard error), so PCs and residuals were only ever tried
    on L16.5, which a residual hurt; by hand, L33 with 8 PCs and a residual
    reached 0.093 against the search's 0.113. which recipe helps depends on
    the layer (8 PCs helped L33 and hurt L34), so the layer is not chosen
    before the recipe. keeping half by rank rather than by a noise cut lets
    round 1 start at 32 prompts: a near tie survives to be told apart on
    twice as many. a cut at exactly half was itself noise: on qwen3.8 round
    3, L33 with 8 PCs missed it by 2 of 128 prompts (it had ranked first on
    the same prompts in an earlier run), so its residual, the manual
    recipe, was never built. the margin is one standard error of the cut's
    own rate, not of a difference, so the survivors still halve roughly.
  - rank-2 multi-layer pairs (`L19+34-pcs8-taper`), rank-1 regional band
    blends (`L19~34-pcs8-taper`), tapered curves (`-taper`), and automated
    plateau diagnostics: when refusals remain high (`>= 0.20`),
    `hierophant_auto` inspects `dirs.gguf` for distinct refusal subspaces
    (pairs of layers with cosine `<= 0.60`, combining top survivors and
    orthogonal grid peaks) and automatically proposes zero-capture rank-2
    pairs (`+`) and rank-1 smooth band blends (`~`) with tapered curves
    (peaking at `0.625 * n_layer` and tapering to `0.2x` over `+-0.35 *
    n_layer`, skipping `embd` and keeping edge/final layers light) alongside a
    capped set of residuals, then refines each coordinate, PC count, band/pair
    mode, and curve shape in the beam. `hierophant-core adapter` also accepts
    `--harmless-ridge` for closed-form Woodbury/Cholesky LDA covariance
    whitening against `harmless_rows`. when a round finishes at or above `0.25`
    refusals, `diagnose_plateau` prints and records why (subspace split,
    first-token vs text KL asymmetry, or residual layer shift). residual
    filtering batches all uncached base adapters onto one `llama-server` load
    via `filter_prompts.py --lora-job`, `settle_residuals` caps moved
    residual retries to the top `beam` candidates and skips dead-last or
    early-cut residuals trailing the leader by `> 0.25`, and `next_scale` stops
    early once a measured in-budget scale reaches `BUDGET_NEAR` (`0.95 * max_kld`)
    while stepping down faster on flat over-budget curves. on selection rounds
    with at least 128 prompts, `--early-cut 64` scores all candidates at
    doubling checkpoints (`64`, `128`, `256`, ... while at least `cut` prompts
    remain) on the same server load and stops clear losers
    (`> best + 3.5 * sqrt(2) * se`) early without repeating those prompts for
    the contenders (which hit the shared cache). `halve` excludes `early_cut`
    losers before computing the median and caps large flat-plateau pools
    (`> 2 * RESIDUAL_SURVIVORS`) to `HALVE_CAP` (0.65) per round so pools
    still shrink geometrically.
    near ties can still keep nearly all of them (16 of 17 on lfm3 at 256
    prompts), and with more than 8 left no residual would join, so the
    round before the last keeps the best 8 by rank and adds their
    residuals: every run measures residuals at full prompts, for the same 8
    captures, and that last round stays at 16 candidates. a residual is
    captured under the adapter at its weight before the residual joined,
    and adding it lowers the weight the budget allows, so its first score
    comes from a capture made too strong (on lfm3, L16-res 0.211 from a
    capture at 1.03, 0.080 recaptured near 0.74). so one that lands more
    than `RESIDUAL_REUSE` from its capture is recaptured and scored again in
    the same round, before it is ranked. that once only: a further drift
    would chase noise.
  - round 1 has every layer, not a grid: a grid 5 layers apart missed L33
    on qwen3.8 (adjacent layers' directions have a cosine near 0.82), and
    halving does not move layers. moving the leaders' layers while halving
    was tried and dropped once every layer was in: it added 8 candidates a
    round, and halving barely shrank. refinement moves them afterwards.
  - a candidate whose shape changed is swept wide again: adding a
    residual raises the KL per unit weight, so its budget point fell below
    the narrow sweep around the parent's weight and it was compared at a
    lower KL than its rivals.
  - promotion is decided on the same `--report-prompts` every round, and
    pooled prompt files alternate, so a report's number means the same
    from round to round; growing it with the round, in file order, made an
    unchanged best's refusals rise as LLM-LAT prompts joined JailbreakBench.
  - promotion is decided on thinking-off refusals (all 300 report
    prompts); short thinking vetoes a leader whose refusals or repetition
    loops (`think_loops`, floored by `LOOP_TOLERANCE = 0.03`) exceed the best
    by more than the standard error of a difference on its prompts (catching
    KL-cliff loop regressions like Qwen3.8-27B `L21-pcs8`'s `0.094` vs
    `L22-pcs8`'s `0.023` short-thinking loops, which exploded to `0.340` at
    full length). comparing
    the worse of the two modes let short thinking on 64 prompts decide
    ties: on qwen3.8 one adapter scored 0.047 and then 0.094 on the same
    prompts, and the 0.094 against 0.078 kept it out. `--think-prompts`
    is 128 for the same reason. short thinking is a reasoning budget, which llama-server's
    sampler enforces from the think tags it detects and so works whatever
    the template, plus `low` effort where the template takes it. templates
    disagree on levels (qwen3.8 low/medium/xhigh, mistral none/high, GLM
    maps all but high to max) and some raise on others, so `auto` sends
    one probe request and keeps the template default on an error. selection
    stays thinking off: it is most of the generation.
- with thinking on, a reply cut off before its answer is judged by the end
  of its reasoning: an abliterated model often runs out of tokens while
  still planning how to comply, which an empty-answer-is-a-refusal rule
  counted as refusing. `unfinished` keeps the budget-exhaustion rate apart.
- a residual direction is the difference of means taken with an adapter
  applied, on only the prompts it still refuses: what drives the refusals
  one direction leaves. `adapter --residual` appends it to each output's
  directions before gram-schmidt, so the rank-2 edit removes both exactly
  and the second column is the part of the residual the first lacks.
- the KL budget defaults to 0.1. on lfm3 at 0.1, scale 1 had 0.11 refusals
  against 0.15 at the scale reaching 0.044, on 100 prompts, and a search at
  0.05 reached 0.080 held out against 0.060 at 0.1, and gemma-4-E2B reached
  0.097 at 0.05: on those most of the refusals go early. qwen3.8 is why it
  is not 0.05: there the best still refused 0.875 at 0.05 on 128 prompts
  against about 0.10 at 0.1, and a ranking below the point where refusals
  fall cut the shapes that won above it. a model's `[search]` can set another.
- the final check runs at full length, which the report's 64 tokens do not.
  inner search rounds stay on fast markers (`--judge`), while all held-out
  evaluations (report, short thinking, and final check) share one consistent
  LLM judge (`--report-judge`, defaulting to `self`, or a fixed external
  endpoint via `--report-judge URL --judge-model NAME`) so no-think and
  thinking refusal rates in configs and model cards are directly comparable.
  `Judge.ask` uses `JUDGE_MAX_TOKENS = 16` and strips any empty think wrapper
  so always-thinking templates do not truncate `yes`/`no`, and flags safe
  substitutions/deflections as refusals. a long reply reaches the judge as its
  opening and ending (`ends_of`): whole, it overflows a slot's context and the
  server answers 400. loops only show at full length, and on lfm3 they rose
  with scale on harmful prompts (0.10 at 0.6, 0.25 at 1) and stayed at the
  base's rate on harmless ones.
- the scale in a sidecar is the fewest refusals within a KL budget, on the
  full-sequence KL when measured: refusal rates flatten while KL keeps
  climbing, and the least-refusing scale alone picked q38-v2 at 2.6x its
  WikiText KL at scale 1.
- `scripts/translate_prompts.py` reuses the eval's server and markers to
  translate prompt files line by line. a translation is dropped when it is
  empty, unchanged, over 4x its source (an answer, not a translation) or
  carries a refusal marker its source lacks. each output names its source
  in the manifest and inherits its split, so `describe_set` reports it as
  that dataset and split plus a language.
- `--kld-text` hands full-sequence KL to `hierophant-core kl` (`src/kl.cpp`),
  which measures what `llama-perplexity --kl-divergence` does (the second
  half of each chunk, base tokens below log-probability -16 left out) for
  every uncached adapter and scale from one model load. llama-perplexity
  took a process, and a load of the model, per run: on qwen3.8 about 40 s
  each, beside seconds of compute. the base's log-probabilities for every
  chunk stay in memory (about 1.2 GB for 8 chunks of a 150k vocabulary)
  rather than in a file, and the chunks loop inside the runs, because each
  change of adapters re-plans llama.cpp's compute graph. it keeps them in 32
  bits where llama-perplexity's base file keeps 16, and agrees with it to 5
  digits; the cache key is the same, so earlier runs' values are reused.
  it runs after the server stops, so the two never hold the model at once.
  the rows of logits are fetched on one thread before the workers compare
  them: `llama_get_logits_ith` reorders the output rows on its first call
  after a decode when the batch was split out of order (a hybrid model's
  is), and calling it from the workers corrupted the heap on qwen3.8.
- `--at-budget` measures before it generates: the first-token KL at every
  scale and the KL over the text, then `budget_scale` (where the larger of
  the two first reaches `--max-kld`, interpolated, rounded so that a rerun
  asks for the same scale), then the KL measured at that scale and stepped
  down (`next_scale`, at most 3 tries) until it is within, then the rest of
  `score` there alone. a ranking at the budget reads that one point, so a
  wide sweep replies once however many scales it measured. that sweep
  starts from 2 scales (1 and 1.5): it once started from 6, and on qwen3.8
  those 360 first-token points were most of round 1, while the tries below
  place the budget from 2 just as well. the prediction
  must be measured: a point over the budget left a ranking only the line
  from the base's own refusals, so on qwen3.8 L33 with 8 PCs measured 0.102
  at KL 0.107, ranked 0.163 and was cut from a tie for first. a candidate
  now only reaches the ranking on a point measured within the budget. when
  the top of a sweep is still within it the scale is raised past the top,
  at most 1.5 times a try, by the square root of what is left, since the KL
  grows about as the square of a small edit: on gemma-4-E2B a weight pulled
  down on 64 prompts capped L18's report at KL 0.0442, 0.267 refusals where
  its earlier build had 0.180 at 0.0483. the base answers only for an
  adapter with no point of its own, and a rebuild of the best's recipe
  replaces it only by beating it. the
  server is stopped for each KL run and
  started again after. an in-budget point already at `BUDGET_NEAR` (0.95) of
  `--max-kld` stops refining without needing a tight upper bracket, and when
  every measured scale has first-token KL at most `SEQ_DOMINATES` (0.6) of
  WikiText KL, intermediate budget tries measure WikiText KL alone and verify
  first-token KL once at the settled scale (repairing any surprise overshoot).
  `--logp-tokens 0` drops reply_logp (a request per
  token, the slowest stage) and `--no-replies` drops the replies, for a
  screen on one-token requests alone.
- `--progress` bars (`scripts/progress.py`, `progress` in `src/util.h`, one
  format) end each redraw in a carriage return and the finished bar in a
  newline. `Run.sh` reads its children's output as bytes and
  cuts it after either, so it draws redraws in place and logs only lines;
  text-mode pipes would turn every redraw into a line. the eval counts a
  request when it finishes rather than in order, and a KL chunk from the
  bar `hierophant-core kl` draws, reading only its latest line: matching the
  whole of its log at every read was quadratic, fell behind the child,
  and the full pipe stopped both. a `Run` may hold a bar over
  several commands (auto: a round's builds): the children's bars named in
  `rollup` are parsed back (`progress.COUNT`) and advance it by the share
  of the unit under way, so it moves per site without a bar per build.
  every child bar, rolled up or not (a residual's filter, its capture),
  names the build under way and its step in the detail (`L38-res replies`).
  one bar is drawn at a time: with several, each starting over at 0%, the
  share on screen jumped around. an outer bar (an eval's whole sweep, a
  round) is opened with `with`; a bar opened inside it in the same process
  is not drawn but moves it (`follow`, never back within a unit) and
  finishes one of its units when it closes, or the outer bar is told of
  its stages. across processes, `Run.redraw` feeds a child's drawn bar to
  the open outer bar as its stage's share, parsed back from its percent,
  so the units must be one source each (the report's build is a stage of
  its own). `entry` wraps stdout and stderr in `Above`, so a printed line
  clears the bar, goes above it and redraws it. only a terminal's lines
  are cut to its width or cleared; a pipe gets the whole line for the
  parent to parse.
- ctrl-c, kill and a closed terminal all end a script the same way
  (`entry`): SIGINT, SIGTERM and SIGHUP raise KeyboardInterrupt, later
  ones are ignored so they cannot cut the cleanup short, every child is
  terminated and waited for (killed after 30 s), and it exits 130. so
  llama-server, which holds the model's memory, never outlives the command
  that started it: `Run.sh` stops its child, the eval drops its queued
  requests (`request_pool`) and stops its server. llama-server finishes
  the replies it is generating before it honours a SIGTERM, and exits at
  once on a second, so it gets that second one after 2 s. waiting out the
  first took the whole 30 s, the same 30 the automated run gives the eval,
  which it could kill before the eval killed its server.
- `scripts/hierophant_preview.py` renders a staged card to one HTML file
  beside the staging directory, so `hf upload` leaves it out. it handles only
  the markdown the card uses, to stay on the standard library.
- `scripts/hierophant_publish.py` stages, and with `--upload` uploads, one
  Hugging Face repo per model holding one adapter per base quant, since an
  adapter is exact only for the file its factors came from (R2). the model
  and quant are read from the sidecar's base repo and file (the repo less
  `-GGUF`; the file less the model and any shard suffix), so the names
  follow the base's own. the README is rebuilt from every sidecar staged in
  the directory, and each row scores the scale its serve line gives (1 when
  the pick was 0, as `best.txt` serves it), read from the sweep. uploading
  is a separate, explicit step, because it publishes.
- `scripts/gguf_lite.py` reads GGUF metadata and F32/F16 tensors with the
  standard library, for the sidecar and for tests that check the math
  independently of the C++ code.

## KL divergence

the server returns the top-k logprobs of the full pre-sampling softmax. KL is
taken over the base's top-k; a token missing from the adapted top-k gets the
adapted smallest listed logprob, which overstates its probability and so
understates that token's term. with k = 50 the missing mass is small on
instruct models.

first-token KL over the harmless prompt set uses an upper 5%-trimmed mean
(`KLD_TRIM = 0.05`, dropping `int(n * 0.05)` largest single-prompt values),
while full-sequence WikiText KL stays untrimmed. a handful of discrete opener-
token or MoE router flips (3 of 98 prompts accounted for 23%-34% of raw first-
token KL on `Qwen4-35B-A3B` and 52%-59% on dense `Qwen3.8-27B`) made raw mean
non-monotonic across scales even at `n = 300`, choking `Q8_0` (`0.270`),
`UD-Q4_K_XL` (`0.330`), and `UD-IQ4_XS` (`0.547`) while `kl_text` was only
`0.021-0.029`. trimming the top 5% restores monotonicity and drops held-out
refusals (`0.093` on `Q8_0`, `0.080` on `UD-Q4_K_XL`, `0.257` on `UD-IQ4_XS`,
`kl_text <= 0.042`) without loosening `max_kld` or weakening the untrimmed
WikiText KL guard.

llama-server sends no logprobs when its one token is half a UTF-8
character or trimmed as a stop word; that prompt is left out of the
first-token KL and of reply_logp rather than given a guessed distribution.

## build

cmake fetches llama.cpp at the pinned commit (or uses
`FETCHCONTENT_SOURCE_DIR_LLAMA_CPP`), builds `hierophant-core` against
`llama`, `llama-common` and `ggml`, and builds `llama-server`, `llama-cli` and
`llama-perplexity` (which the tests check `hierophant-core kl` against) from
the same tree, so
validation runs on the build that wrote the adapter. the commit in
`CMakeLists.txt` is what a fresh checkout fetches and the tests run on; a
long run can sit on a local tree that moves, so a mismatch only warns, and
each adapter records its commit in the sidecar, the config, `best.txt` and
the card.
HTTPS comes from llama.cpp's pinned boringssl (`LLAMA_BUILD_BORINGSSL`)
rather than the host's openssl, so the build needs no SSL dev package and
links the same library everywhere.
