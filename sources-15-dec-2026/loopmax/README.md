# LoopMax — NUS (Aggressive Speculative Decoding for Looped Transformers)

**Researched:** 2026-12-15
**X source:** [@crazyMLguy post](https://x.com/crazyMLguy/status/2130820083014684889)
**Primary sources:**
- Paper (arXiv:2612.11533, submitted 7 Dec 2026): <https://arxiv.org/abs/2612.11533> · HTML: <https://arxiv.org/html/2612.11533v1>
- Code: <https://github.com/haiquanlu/LoopMax> (Apache-2.0)
- Project page: <https://haiquanlu.github.io/LoopMax/>

## What the tweet claims

> "Speculative decoding just got a reported 9.9× speedup. Researchers at the National University of Singapore introduced LoopMax, a speculative decoding technique designed for looped transformers... the LLM uses its own early computational iterations to predict tokens and its full computation to verify them. Key results: 9.9× average greedy decoding speedup. 16.3 accepted tokens per verification on average. No separate draft model required. Specifically designed for looped transformers."

**Verification verdict:** all headline claims are verified by the paper, repo, and project page (with the caveat that "no separate draft model" means a trained drafter reusing the target's frozen backbone — not zero training/parameters added).

## Verified facts

### Authors & venue
- Haiquan Lu, Zigeng Chen, Xinchao Wang — **National University of Singapore** (arXiv cs.AI, preprint formatted for ICML, Dec 7 2026).

### Mechanism
LoopMax targets **looped transformers** — models that apply one shared stack of Transformer blocks R times per token (Ouro-1.4B, Ouro-2.6B, Huginn-3.5B). Recurrent depth makes decoding slow; LoopMax turns the recurrence into a speculative-decoding mechanism:

1. **Shared-backbone drafting (target drafts for itself).**
   - The drafter is **one shallow loop** through the target's own **frozen backbone**: embeddings, FFNs, norms, and LM head are shared; **only copied attention projections are trained** (initialized from the target's attention weights) with bidirectional attention inside the draft block. No FFN LoRA (ablation: attention-only beats Full-LoRA and Attn+LoRA in speedup).
   - The drafter reads the **prefix keys/values cached by the target on its final loop (R)** at each layer — deeply processed context with no recomputation. Ablation: final-loop cache (R4) beats first-loop cache (R1) by 18.0–48.4% speedup and 15.9–40.2% τ.
   - Draft block = 16 positions: the known anchor token x_t followed by 15 MASK tokens; one parallel pass predicts all 15 candidates.
   - Training: frozen target run on Open-PerfectBlend prompts with target-regenerated responses (~1.4M conversations per target); up to 512 anchors sampled per sequence, draft blocks trained in parallel with isolated attention masks. Loss = λ·CE + (1−λ)·L1(teacher, draft) with λ=0.1, position weights exp(−(j−1)/γ), γ=7 (following DFlash). Recipes: 8 GPUs, global batch 64, sequences cut at 4,096 tokens, 1% held-out.
2. **Speculative verification across recurrent depths.**
   - The target first runs the anchor + candidates through only its **first d < R shallow loops** and applies a readout at depth d. Under greedy, if the shallow prediction matches at least **k=8 consecutive** draft tokens (default; search over k=4/8/12), the matching prefix is kept and the drafter extends with **another block**. Under sampling, a shallow modified-rejection-sampling test gates extension.
   - When extension stops, the target **resumes from the saved depth-d states** and runs loops d+1…R over the whole sequence in **one pass**, verifying all drafted blocks jointly; final acceptance is decided by the **full-depth target**, so the output distribution is unchanged (greedy outputs exact; sampling uses modified rejection sampling against each token's actual proposal distribution, q_i or s_i).
   - Depths: **(d, R) = (1, 4)** for Ouro-1.4B/2.6B, **(8, 32)** for Huginn-3.5B. On Huginn, two drafter core passes are used at inference (R2 gives 11.47× vs R1 8.86×-class results; R4/R8/R16 are slower due to draft latency).
   - Compute: with n blocks, n shallow d-loop checks + one (R−d)-loop resumed pass instead of n full R-loop passes (e.g., 2 blocks = 5 vs 8 loops on Ouro; 40 vs 64 on Huginn).

### Released artifacts
- Hub drafters: `haiquanlu/Ouro-1.4B-LoopMax` (1/4 loops), `haiquanlu/Ouro-2.6B-LoopMax` (1/4 loops), `haiquanlu/Huginn-0125-LoopMax` (8/32 loops).
- Package `loopmax` with `loopmax-generate`, `loopmax-regenerate`, `loopmax-prepare`, training CLI (`loopmax.training.cli`), `loopmax-export`, `loopmax-benchmark`.
- **SGLang v0.5.23 plugin** (`--speculative-algorithm LOOPMAX`), supports concurrency >1 and single-request worker; `scripts/serve_sglang.sh`.

### Reported results (verified against paper Table 1 & project page)
Evaluated on Ouro-1.4B, Ouro-2.6B, Huginn-3.5B across 7 benchmarks (GSM8K, MATH-500, AIME25, HumanEval, MBPP, BBH, MT-Bench), up to 2,048 new tokens, **one NVIDIA H200**, **batch size 1**, Transformers backend.

| Target | Speedup (greedy T=0) | τ (greedy) | Speedup (T=1, top-p 0.7) | τ (sampling) |
| --- | --- | --- | --- | --- |
| Ouro-1.4B | 8.86× | 13.04 | 6.99× | 10.77 |
| Ouro-2.6B | 9.36× | 14.82 | 8.18× | 12.02 |
| Huginn-3.5B | 11.47× | 21.17 | 7.84× | 11.05 |
| **Average** | **9.90×** | **16.34** | **7.67×** | **11.28** |

- **Baselines (same looped targets, same training data/protocol):** DFlash (5-layer separate drafter) averages **5.34×** greedy (τ 5.89) and 4.42× sampling; LoopSpec averages **3.51×** greedy (τ 4.64) and 3.04× sampling. LoopMax is 1.85× DFlash and 2.82× LoopSpec on greedy speedup (paper: 1.9×/2.8×).
- Per-benchmark greedy highlights: HumanEval Ouro-2.6B 14.32× (τ 27.11), Huginn AIME25 15.26× (τ 32.45), Huginn HumanEval 15.19×; weakest is MT-Bench (5.60–6.61×).
- **Speculative verification ablation (Ouro-2.6B):** direct verification 7.36×/10.25×/9.31× on MATH-500/HumanEval/BBH; ungated extension boosts τ but drops BBH speedup to 7.70×; gated k=8 gives 8.84×/14.32×/10.15×. Shallow agreement gate raises overall speedup from 9.05× (unconditional) to ~11.1× per paper intro.
- **SGLang serving (single H200, concurrency 1–16):** up to **10.1×** on Ouro-2.6B (HumanEval, concurrency 1; 5.4× at concurrency 16) and **14.3×** on Huginn-3.5B (HumanEval, concurrency 1; 5.5× at concurrency 16). Example: Ouro-2.6B HumanEval 78 tok/s AR → 783 tok/s LoopMax at concurrency 1, 4,284 tok/s at concurrency 16 vs 788 AR.

### Hardware
- Single **NVIDIA H200** for both Transformers-backend speedups and SGLang serving experiments. No other GPU sizes/models tested.

## Caveats / limits
- **Only looped transformers:** evaluated exclusively on small open looped models (Ouro-1.4B, Ouro-2.6B, Huginn-3.5B). Not applicable to standard dense/MoE LLMs without looped recurrence. The paper notes looped architectures also appear in Nanbeige4.3-3B, Inkling-2-Mini, GLM-5.4, etc., but those were not evaluated.
- **A trained drafter per target is still required** (attention projections initialized from target; trained on ~1.4M target-regenerated conversations). "No separate draft model" means no independent draft network — not zero extra training. The README training recipe needs 8 GPUs (can reduce with gradient accumulation).
- **"Lossless"** holds under the standard matched speculative-sampling conditions; greedy output equals the target, sampling matches the target distribution. The paper reports distribution-preservation arguments, not downstream accuracy comparisons (it is exact by construction).
- **Acceleration depends on batch/GPU:** results are batch size 1 on H200; SGLang throughput gains shrink from ~10–14× at concurrency 1 to ~5× at concurrency 16. Max generation 2,048 tokens; prompts/benchmarks standard reasoning/code/chat, not long-context.
- **Baseline fairness:** DFlash is re-implemented on looped transformers and trained with the same data/protocol; LoopSpec uses published proposal depths (1,2)/(4,8). DFlash's own paper numbers on standard models are not comparable.
- **Ablation caveats:** shallow verification threshold k=8 is a default; ungated extension or overly permissive k=4 adds rollback overhead; drafter depth beyond 2 passes hurts speedup despite higher τ.
- Tweet headline numbers (9.9×, 16.3 tokens, NUS, no separate draft model) all match the primary sources; "reported" framing is appropriate since these are paper/repo claims, single H200, small looped models.

## Catalog relevance
- **Primary:** `inference-serving-kernels` — speculative decoding for looped/recurrent-depth transformers, shared-backbone drafting, multi-depth speculative verification, SGLang integration, rollout/verification batching.
- **Secondary:** `attention-sequence` — draft block design with anchor + mask tokens and bidirectional attention inside the block; reading layer-aligned final-loop prefix KV caches; recurrent-depth architecture behavior.
- **Secondary:** `kv-cache-long-context` — reuse of the target's final-loop prefix KV cache across draft blocks, saved depth-d states and cache rollback on rejection.
- **Tertiary:** `training-optimization` — training only copied attention projections weighted by probability L1 + CE to teacher distribution; `evaluation-benchmarking` — not a new evaluation method (uses standard seven benchmarks); not relevant otherwise.
- **Not relevant:** `architecture-moe`, `quantization-low-precision`, `distributed-training` (though drafter training uses 8 GPUs), `data-curation`, `rl-distillation-agents`.

## All sources
1. arXiv abstract — <https://arxiv.org/abs/2612.11533>
2. arXiv HTML full text — <https://arxiv.org/html/2612.11533v1>
3. GitHub repo & README — <https://github.com/haiquanlu/LoopMax>
4. Project page — <https://haiquanlu.github.io/LoopMax/>
5. X post by @crazyMLguy — <https://x.com/crazyMLguy/status/2130820083014684889>
6. Secondary coverage: <https://blockchain.news/news/loopmax-speculative-decoding-looped-transformers>, <https://news.the9.pro/p/loopmax-decodes-small-looped-models-9-9-faster-with-the-11781>
