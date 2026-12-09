---
base_model: {base_repo}
base_model_relation: adapter
{license}
tags:
{tags}
---

![hierophant]({banner})

# {model} hierophant LoRA

refusal-removal (abliteration) LoRA adapters for [{base_repo}]({hub}/{base_repo}), one per
quant, made with [hierophant]({github}). each is a small rank-1 or rank-2 file computed
directly from that quant's own dequantized weights (across embeddings, attention/SSM
outputs, and dense or MoE down-projections) and loaded beside the base model.

recipes are chosen by a KL-budgeted automated search (first-token and WikiText KL,
audited with thinking on for refusals and repetition loops) over filtered
difference-of-means directions (from this quant or a higher-precision quant),
projected abliteration (harmless-mean and top harmless PC orthogonalization),
iterative rank-2 residuals, multi-layer pairs or band blends, and depth windows or
tapered curves.

## use

pick the adapter for the quant you serve: an adapter is exact only for the base file it
was built from.

```
{usage}
```

a lower scale (e.g. `:0.8`) keeps the model closer to the base; `:0` turns it off.
llama-server can also load an adapter without applying it (`--lora-init-without-apply`)
and apply it per request, so one server answers both ways.

## adapters

| quant | refusals (base -> adapted) | first-token KL | WikiText KL | loops | recipe | scale |
|---|---|---|---|---|---|---|
{rows}

refusals are counted with thinking off on held-out prompts the recipe was not chosen
on; each adapter's JSON sidecar names them, the judge and every setting. KL is measured
against the base at the scale given. loops is the share of full-length replies to those
harmful prompts that keep repeating a passage, which short replies and KL do not show.

## limitations

- only the listed base files: on another quant the edit is approximate and unmeasured.
- with thinking on, replies can reason at length before answering; serve with a generous
  token budget.

{ladder}