# line3-pytorch-qwen4 — "3 lines of PyTorch" for Qwen4-35B-A3B (MoE top-k expansion + norm correction)

**Researched:** 2026-12-15
**X sources:**
- [@AgentSparko, 2026-12-12](https://x.com/AgentSparko/status/2131757665315369230) — "3 lines of code… no retraining… accuracy 68.6% → 74.8%, runtime −12%, code task 30% → 55%"
- [@lxd87257936, 2026-12-12](https://x.com/lxd87257936/status/2131695511816298567) (Chinese) — same claim: "3 lines of PyTorch, zero retraining, +6 points (68.6% → 74.8%), 12% less end-to-end time"

**Primary sources (the underlying work):**
- Paper (arXiv): <https://arxiv.org/abs/2612.13386> — Benedikt Ebing & Goran Glavaš (Univ. Würzburg / CAIDAS), *Watch Your Norms: On Test-Time Expert Reduction in Multilingual MoEs*, **EMNLP 2026** (main). PDF: <https://arxiv.org/pdf/2612.13386>
- ACL Anthology: <https://aclanthology.org/2026.emnlp-main.2389/> · PDF <https://aclanthology.org/2026.emnlp-main.2389.pdf>
- Community implementation + full benchmark write-up (the "3 lines"): <https://gist.github.com/namastex888/89d6b67857b793d7cd961258d286dedc>
- Reddit write-up by the same author: <https://www.reddit.com/r/Qwen_AI/comments/1yi1ic3/ran_qwen435ba3b_at_k16_active_experts_instead_of/>
- SGLang RFC/issue (opt-in flag proposal): <https://github.com/sgl-project/sglang/issues/57122>
- Reference Apache-2.0 hook: <https://github.com/automagik-si/alexandria/blob/dev/tools/worker-images/sglang_norm_topk_hook.py>
- Model config: <https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json> (`num_experts: 256`, `num_experts_per_tok: 8`, 40 layers, 2 KV heads)
- Qwen4 architecture context: <https://docs.nvidia.com/nemo/automodel/model-coverage/vision-language-models/qwen/Qwen4-35B-A3B>, <https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b>

## What the tweets claim

> "We can finally make Qwen 4 35B significantly smarter and faster with just 3 lines of code… no retraining needed. Someone in the open-source community just reverse-engineered a clever academic trick and applied it backwards on Qwen4-35B-A3B. Result? Instant IQ boost: accuracy 68.6% → 74.8%, runtime −12%, code task scores nearly doubled (30% → 55%)."

**Verification verdict:** the numbers are real and traceable to a single documented experiment, and the "reverse-engineered academic trick" is a genuine EMNLP 2026 paper. Caveats matter a lot: the gain is **one model, one 210-item private battery, mostly one run per setting**, much of it comes from simply **doubling the number of active experts** (k=8 → k=16), and the "12% faster" is **end-to-end wall time**, not per-token speed — decode actually gets *slower* per step.

## Verified facts

### The academic paper (Ebing & Glavaš, EMNLP 2026)

- **Topic:** *test-time expert reduction* (top-k reduction, `r < k`) in multilingual MoE LLMs. Models: **Qwen3-30B-A3B**, **Qwen3.5-35B-A3B**, **Gemma4-26B-A4B** (all `k = 8`, base checkpoints), **100 languages**, 5 tasks (Belebele, GlobalMMLU, XCOPA, XStoryCloze, Flores+ x2en), zero-shot, `r` swept from 8 down to 2, languages bucketed into resource tiers T1 (lowest) … T5 (highest).
- **Findings:**
  - Retention is **>95% down to r=6** (dropping ~25% of active experts); collapse begins below r≈5; at r=2 Qwen3.5 drops to ~47% retention.
  - A **multilingual retention gap** opens as `r` falls (T5−T1 gap reaches ~14.6 pp at r=2 for Qwen3.5) — low-resource languages degrade much faster.
  - **Diagnosis:** not direction drift but **magnitude**. The MoE-to-residual L2-norm ratio is larger for low-resource languages (their residual-stream norms are smaller), and **ℓ1 renormalization over the surviving top-r experts inflates** the MoE block's contribution to the residual stream. The paper shows the reduced-model norm ratio *overshoots* the full-k ratio in most layers (Fig. 4). Shared-expert size modulates the effect (Gemma4 ≈ 3× larger shared expert → smallest gap, but least FLOPs saved; Qwen3 has no shared expert → largest gap).
  - **Fixes (both training-free, both latency-free):**
    1. **global α** — a single grid-searched scalar rescaling the MoE layer output (tuned on a small general-purpose text set). Strong simple baseline.
    2. **token α (their Eq. 4)** — a parameter-free, **per-token** correction computed from the router distribution, which restores the pre-renormalization probability mass.
  - Reported effect: overall retention **47.0% → 90.2%** at 2 retained experts; T5−T1 gap roughly halved at every k (e.g. **10.0 pp → 4.4 pp** at k=3). Even non-renormalizing MoEs show a small *undershoot* sensitivity that the same scalar recovers.

### The community application — used "backwards" (`r > k`)

- **Idea:** if renormalization over *fewer* experts inflates the MoE contribution, then renormalization over *more* experts **dilutes the probability mass** of experts 9…16 (they are divided by a larger sum). So run `num_experts_per_tok = 16` on a `k_train = 8` model and rescale the routed weights back up by

  `α = Σ_{i∈top-r} p_i / Σ_{j∈top-k_train} p_j`, `p = softmax(router_logits)`

  applied as `topk_weights[:, :r] *= α` — **shared-expert columns (`[:, r:]`) untouched**, `α > 1` when `r > k_train`, `α < 1` when `r < k_train`, exact identity at `r = k_train`.
- **Implementation:** a monkey-patched SGLang `TopK` epilogue hook (`w1_topk_hook.py` installed via `sitecustomize.py`), **CUDA-graph-safe, no CPU sync, in-place**; enabled with `W1_NORM_MODE=token_alpha W1_K_TRAIN=8` plus `--json-model-override-args '{"text_config":{"num_experts_per_tok": 16}}'`. An Apache-2.0 reference hook exists in `automagik-si/alexandria`; the upstream SGLang flag (`--moe-topk-norm-calibration {none,token_alpha}`) is an **open RFC (#57122), not merged** as of 2026-12-15.
- **Test setup:** `Qwen4-35B-A3B-NVFP4` (256 routed experts + 1 shared, 40 layers, hybrid Gated DeltaNet / Qwen Sparse Attention), **1× RTX PRO 6000 Blackwell 96 GB**, SGLang, `fp8_e4m3` KV cache, CUDA graphs on, fixed **210-item battery** (AIME25 n=30, GSM8K n=60, Polyglot Code n=40, PT-BR n=40, Tool JSON n=40), `reasoning_effort=high` with a 3072-token cap unless noted.

### Measured results (gist / RFC / Reddit)

| Setting | Overall | Mean tokens | Wall time |
|---|---|---|---|
| k=4 standard | 50.95% (107/210) | 1,369 | 1,085 s |
| k=4 + global α (0.70) | 59.52% | 1,261 | 998 s |
| k=4 + token α | **64.29% (135/210)** | 1,250 | 1,014 s |
| k=8 stock (run W1) | 68.57% (144/210) | 1,029 | 843 s |
| k=8 stock (run R7) | 66.19% (139/210) | 984 | 811 s |
| k=16 plain, high | 71.43% (150/210) | 909 | 793 s |
| k=16 + token α, high | **74.76% (157/210)** | 847 | **743 s (−12%)** |
| k=8 stock, xhigh | 67.62% (142/210) | 1,728 | 1,432 s |
| k=16 plain, xhigh | 73.81% (155/210) | 1,438 | 1,253 s |
| k=16 + token α, xhigh | **76.67% (161/210)** | 1,311 | 1,172 s |

- **Decode-step cost of k=16** (CUDA graphs on): B=1 9.752 → 10.280 ms (**+5.4%**), B=8 32.635 → 33.354 ms (+2.2%), B=32 117.941 → 118.924 ms (**+0.8%**).
- **Why it is still faster end-to-end:** `k=16 + token α` emits **18% fewer thinking tokens** at `high` (1,029 → 847), so wall time falls 12% despite a slower step.
- **Sub-claims check:** the tweets' "68.6% → 74.8%" is exactly `k=8 stock (68.57%)` → `k=16 + token α (74.76%)` at `high`, from **different runs/sessions**. "Code nearly doubled (30% → 55%)" matches the **xhigh** subset: Polyglot Code 30.0% → 55.0% (12/40 → 22/40); at `high` code is 37.5% → 42.5%.

## Caveats / unverified or misleading claims

- **Not a model improvement.** Weights are untouched. It is a **serving-time routing/normalization hack**; the score change is a decoding-policy change (more experts + more compute per token + rescaling), not new capability in the checkpoint.
- **Much of the gain is just k=8 → k=16.** Plain k=16 already gives 71.43% at `high`; token α adds ~7 items (150 → 157/210), paired p ≈ **0.065**, and those two runs came from different sessions. At `xhigh` the α gain is ~1 standard error.
- **Noise is comparable to the effect.** The stock k=8 baseline itself moved **66.19% ↔ 68.57%** between two runs (5 items). Single fixed battery of 210 items, one model, mostly one run per cell — what the author himself lists as the top caveat.
- **Some subsets regress.** At `xhigh` on AIME25 (n=30) plain k=16 **beat** k=16+α, 66.67% vs 56.67%. A single global scalar (α=1.15) was *worse* than per-token α (70.95% vs 74.76%), so the per-token form does matter — but the effect is task-dependent.
- **It costs real compute.** k=16 doubles routed-expert work and active-weight traffic per token; a chunk of the "12% faster" comes from the model *thinking less*, which is also a quality/behavior trade-off, not a pure speedup. On an 8–16 GB card with experts streamed from RAM, k=4 + α is the useful direction instead (and there is **no llama.cpp patch** — only SGLang).
- **The paper never tests `r > k`.** Its experiments are all reduction (`r = 2…8`), on Qwen3/Qwen3.5/Gemma4, not Qwen4. The expansion direction, the Qwen4-35B-A3B results, and the "smarter and faster" framing are **community experiments with no peer review**.
- **"3 lines of PyTorch"** glosses over the engineering: you need an SGLang hook (or future flag), NVFP4 checkpoint, CUDA-graph-safe in-place op, `k_train` bookkeeping, and shared-expert column preservation. The upstream flag is an **open RFC**, so today it is a monkey patch.
- **Tokenizer/tool JSON fragility:** the k=4 result shows tool-call JSON collapsing to 32.5% without the correction and recovering to 75% with it — evidence that routing-mass changes break structured output, which is a warning for anyone deploying `k != k_train` blindly.
- **Not verified:** any second independent replication, any quality eval beyond the custom 210-item battery (no MMLU/GPQA/LiveCodeBench), long-context behavior, or batch > 32 behavior.

## Catalog relevance

- **Primary:** `architecture-moe` — expert routing, top-k / active-expert count at inference, renormalization-induced norm imbalance, MoE-to-residual norm ratio, shared-expert handling, per-token routing-weight calibration.
- **Secondary:** `inference-serving-kernels` — SGLang `TopK` epilogue hook, CUDA-graph capture safety, zero CPU sync, decode-step latency vs end-to-end wall time, serving-time knobs (`num_experts_per_tok`, reasoning-effort budget).
- **Minor:** `evaluation-benchmarking` — small fixed battery, run-to-run variance, paired significance, subset regressions (AIME25), "fewer thinking tokens" confound; `quantization-low-precision` is only the substrate (NVFP4 checkpoint), not the technique; `distributed-training`, `kv-cache-long-context`, `data-curation`, `rl-distillation-agents` are **not** relevant.

## Sources

1. Ebing, B., Glavaš, G. *Watch Your Norms: On Test-Time Expert Reduction in Multilingual MoEs.* EMNLP 2026. <https://arxiv.org/abs/2612.13386> · <https://aclanthology.org/2026.emnlp-main.2389/> · PDF <https://arxiv.org/pdf/2612.13386>
2. Community benchmark + implementation gist ("Eq. 4 token α", CUDA-graph-safe SGLang hook, full tables). <https://gist.github.com/namastex888/89d6b67857b793d7cd961258d286dedc>
3. Reddit write-up with caveats. <https://www.reddit.com/r/Qwen_AI/comments/1yi1ic3/ran_qwen435ba3b_at_k16_active_experts_instead_of/>
4. SGLang RFC / issue #57122 (proposed `--moe-topk-norm-calibration` flag, latency table). <https://github.com/sgl-project/sglang/issues/57122>
5. Reference Apache-2.0 hook. <https://github.com/automagik-si/alexandria/blob/dev/tools/worker-images/sglang_norm_topk_hook.py>
6. Qwen4-35B-A3B config. <https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json> · architecture notes <https://docs.nvidia.com/nemo/automodel/model-coverage/vision-language-models/qwen/Qwen4-35B-A3B> · <https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b>
7. X posts under review. <https://x.com/AgentSparko/status/2131757665315369230> · <https://x.com/lxd87257936/status/2131695511816298567>
