# hierophant

abliteration LoRA adapters computed directly from quantized GGUF weights.

![hierophant KL-budgeted abliteration chart](docs/media/hero.svg)

status: active | tags: ai

keeping a second full-precision or quantized copy of every decensored model
wastes tens of gigabytes of disk and prevents switching behavior per request.
hierophant extracts refusal directions from the base model, projects them onto
the exact dequantized weights of your GGUF, and writes a 1-2 MB `llama.cpp`
LoRA adapter you can toggle or scale at serving time.

## features

- **exact GGUF-native LoRA ablation**: computes `W' = W - w Q Q^T W` directly
  from quantized tensors (embeddings, attention/SSM outputs, and dense or MoE
  down-projections) with zero full-model copy.
- **automated depth and subspace search**: searches single-layer, per-layer
  (`layer`), rank-2 pair (`A+B`), regional band (`A~B`), two-sided depth window
  (`-fromN-toM`), tapered curve (`-taper`), harmless PCA/LDA ridge protection
  (`--harmless-pcs`, `--harmless-ridge`), multi-mode (`-mm`), and residual
  (`-res`) recipes automatically.
- **strict LLM-judged refusal audit**: inner search rounds use fast keyword
  markers while all held-out reporting (no-think `n=300`, short thinking
  `n=128`, and full-length thinking `n=50`) uses one consistent LLM judge
  (`--report-judge`, defaulting to `self` or an OpenAI-compatible endpoint) that
  catches outright refusals, deflections, lectures, and safe/opposite
  substitutions alongside repetition loops.
- **dual KL drift budget**: calibrates every candidate to the larger of trimmed
  first-content-token KL on harmless prompts (skipping empty think wrappers) and
  full-sequence WikiText KL.
- **quant-ladder transfer and publishing**: capture clean directions once on a
  high-precision quant and transfer them down to 2-bit/1-bit quants with
  `--dirs-from`, then stage and upload versioned Hugging Face repos and model
  cards with `hierophant publish`.

## quick start

install the prebuilt bundle with [reap](https://github.com/khimaros/reap) (or
download the archive and `SHA256SUMS` from
[GitHub Releases](https://github.com/khimaros/hierophant/releases)):

```sh
reap install --bundle github.com/khimaros/hierophant
hierophant --version
hierophant data fetch data --more
hierophant build unsloth/Qwen3.5-0.8B-MTP-GGUF:Q8_0 --progress
```

the best adapter is always written to `out/<org>--<repo>--<quant>/best.gguf`
(safe to stop with ctrl-c and resume anytime).

## usage

common workflows (see [docs/reference.md](docs/reference.md) for all flags,
machine defaults, multi-host runs, curve search, and multilingual translation):

```sh
# inspect ablatable sites and architecture caveats
hierophant core info --hf-repo unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ4_XS

# search or follow the accepted recipe in configs/<org>--<repo>.toml
hierophant build unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ4_XS --progress -ngl 99 -np 32

# transfer high-quant directions onto lower quants
hierophant build unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS \
  --dirs-from out/unsloth--Qwen4-35B-A3B-GGUF--Q8_0 --progress

# chat or serve with the winning adapter (or toggle per request via --lora-init-without-apply)
hierophant chat unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ4_XS
hierophant serve unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ4_XS -- --port 8080

# check status, verify reproducibility, or stage/upload a Hugging Face repo
hierophant status
hierophant verify unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ4_XS
hierophant publish unsloth/Qwen3.8-Flash-Next-GGUF --upload
```

## architecture

```text
harmful + harmless prompts -> filter -> capture (dirs.gguf + modes) -> project (A = Q^T W, B = -w Q) -> KL-budgeted search + LLM audit -> best.gguf
```

`hierophant` pairs a C++17 core (`hierophant-core`, linked against pinned
`llama.cpp` with CUDA/Vulkan/CPU backends) for activation capture, exact
quantized weight projection, and sequence KL with a zero-dependency stdlib
Python orchestrator (`scripts/hierophant_*.py`) driving `llama-server`,
resumable JSONL caching, model configs in `configs/`, and Hugging Face
publishing.

limitations:

- adapters are exact only for the base GGUF SHA-256 they were built from; use
  `--dirs-from` or `core adapter --from-adapter` to rebase onto another quant.
- `llama-server` cannot batch requests carrying different LoRA scales together,
  so mixing per-request scales on one server reduces concurrent throughput.
- reasoning models with thinking enabled can deliberate at length before
  answering; serve with a generous token budget and check `loops` in `best.txt`.
- CUDA and Vulkan builds can differ slightly in the last floating-point digits.

## development

toolchains are pinned in [mise.toml](mise.toml):

```sh
mise install
make                      # build C++ tools + llama.cpp (pass CMAKE_ARGS=-DGGML_VULKAN=on for Vulkan)
make datasets             # fetch hash-pinned harmful/harmless/WikiText prompt sets
make lint                 # ruff + clang-format checks
make test                 # end-to-end test suite (alias for make test-e2e)
make test-e2e             # end-to-end tests against tiny pinned GGUF models
make precommit            # build + lint + release/hygiene validation
make media                # regenerate docs/media/hero.svg from configs/*.toml
make release              # stage forge-portable release tarball + SHA256SUMS
make clean-intermediates  # strip heavy CMake/BoringSSL intermediates, keep build/bin/*
```

see [REQUIREMENTS.md](REQUIREMENTS.md), [DESIGN.md](DESIGN.md),
[CONTRIBUTING.md](CONTRIBUTING.md), and [docs/reference.md](docs/reference.md).
