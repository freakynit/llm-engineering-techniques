# SoloSpec — NVIDIA (Turning Any LLM into Its Own Diffusion Drafter)

**Researched:** 2026-12-15
**X source:** [@bebuu_ai post](https://x.com/bebuu_ai/status/2132245429672927303)
**Primary sources:**
- Paper (PDF): <https://nvlabs.github.io/SoloSpec/downloads/SoloSpec.pdf>
- Project page: <https://nvlabs.github.io/SoloSpec/>
- Code: <https://github.com/NVlabs/SoloSpec> (serving guide: <https://raw.githubusercontent.com/NVlabs/SoloSpec/main/serving/README.md>)
- Model card (Qwen3.8-27B): <https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec>

## What the tweet claims

> "NVIDIA just made local LLMs 3.65x faster, with ZERO quality loss and NO draft model. 1,016 tokens/sec on qwen 3.8 27B coding... open-sourced SoloSpec weights on Hugging Face for Qwen3.8-27B, Nemotron-3.5-Lightning-30B-A3B, DiffusionGemma-26B... tiny LoRA (92M two-pass / 404M one-pass) + LiteTree head... 1,016 tok/s greedy (6.83 tokens/pass) on GB300 one-pass; GB200 SGLang two-pass 168.3 -> 541.9 tok/s (3.22x, 10.24 tokens/round); RTX PRO 6000 Blackwell 296.5 tok/s (3.15x geomean); DGX Spark 3.65x geomean (one-pass)... you need Blackwell / DGX hardware."

**Verification verdict:** mostly accurate, with important framing caveats (see "Verified facts" and "Caveats / unverified or misleading claims").

## Verified facts (from paper, repo, project page, model card)

### Mechanism
- SoloSpec turns a **frozen autoregressive LLM into its own speculative drafter** by training only a **LoRA adapter** on attention layers (and, in hybrid models, recurrent/Gated DeltaNet projections). There is **no separate draft model** and **no extra KV cache** — draft and verify share the base weights and prefix cache.
  - **Two-pass schedule:** LoRA ON → the same model drafts a block of tokens **bidirectionally in parallel** in one forward pass. LoRA OFF → the same frozen model verifies the block **causally** in a second forward pass. Both passes read the same prefix cache; the frozen verifier decides how many draft tokens to accept and supplies the next token.
  - **One-pass schedule:** a single forward pass verifies the current proposal (LoRA off, causal rows) **while simultaneously drafting the next block** (LoRA on, draft rows), using a row layout that isolates draft and verify.
- **Lossless in principle:** tokens are always committed by the frozen target's predictions; with matched verification/sampling settings the sampling procedure preserves the target autoregressive distribution (exact arithmetic). Draft-side approximations are allowed because only verification must be exact.
- Additional techniques in the paper:
  1. **Prediction carry** — instead of discarding the rejected suffix, the next draft is initialized with the verifier's top-k soft predictions (k ∈ [8, 10]) on rejected positions, shifted by the number of committed tokens.
  2. **Expected-length training objective** — online/on-policy training that maximizes expected accepted length (plus cross-entropy on the accepted prefix and first disagreement); a weighted TV/L_EL term is added to CE loss.
  3. **LiteTree** — a small learned head (a few million params) that re-scores draft candidates to build/hedge tree verification; makes decoding 2–11% faster across five targets.
  4. **Lossy drafting, exact verification** — the draft pass can use cheaper computation: lower-precision weight copies (e.g., NVFP4 draft copies of linear layers + LM head with LoRA folded in, target stays FP8), **fewer experts** routed per draft token (e.g., top-4 experts on Gemma-4-26B), and sparse attention — all without changing the output distribution.
- Adapter placement (selected attention projections; for Qwen3.8-27B, attention + GDN outputs) matters more than adapter rank. An adapter trained at rank 512 and SVD-compressed to rank 128/256 loses little acceptance.

### Released weights (three model families, as of 2026-12-15)
| Target | Schedule / Params | Status |
| --- | --- | --- |
| Qwen3.8-27B (dense hybrid: 16 attention + 48 Gated DeltaNet layers) | Two-pass LoRA **92,274,688** params + head **8,279,929**; One-pass LoRA **403,775,488** + head **4,283,769** | **Released** (two-pass Dec 12, 2026; one-pass Dec 13, 2026; one-pass code and adapter released) |
| DiffusionGemma-26B-A4B (diffusion-trained MoE) | Two-pass LoRA ~368M | **Released** |
| Nemotron-3.5-Lightning-30B-A3B (Mamba + attention MoE) | Two-pass LoRA ~293M | **Released** |
| Qwen3.6-35B-A3B, Qwen3-8B, Qwen3.5-9B, Gemma-4-31B, Gemma-4-26B-A4B, Nemotron-3.5-Super-VL-120B-A12B, Inkling-2-Mini | Evaluated in paper | **Coming soon** (not yet on HF) |

Source: project page model zoo and HF model card. The tweet's list of three released model families matches.

### Reported results
- **Paper abstract (7 targets: Qwen3.8-27B, Qwen3.6-35B-A3B, Qwen3-8B, Qwen3.5-9B, Gemma-4-31B, Gemma-4-26B-A4B, DiffusionGemma-26B-A4B, Nemotron-3.5-Lightning-30B-A3B, Nemotron-3.5-Super-VL-120B-A12B, Inkling-2-Mini; three GPUs: RTX PRO 6000, GB300, DGX Spark):** accepts **1.3–2.3× as many tokens per verification** as the fastest released drafter and is **up to 3.7× as fast as AR** and **1.5× as fast as DFlash** at batch size 1.
- **Paper Table 6 — geometric-mean decode speedup vs tuned AR (NVFP4 target, batch 1, T=1, top-k 20, top-p 0.95, thinking off):**
  | Target | GPU | Two-pass | One-pass |
  | --- | --- | --- | --- |
  | Qwen3.8-27B | RTX PRO 6000 | 3.07× | 3.15× |
  | Qwen3.8-27B | GB300 | 2.45× | 3.51× |
  | Qwen3.8-27B | DGX Spark | 3.32× | **3.65×** |
  | Gemma-4-31B | RTX / GB300 / DGX Spark | 2.82× / 3.26× / 2.72× | 2.98× / 3.50× / 3.66× |
  - RTX and GB300 average SPEED-Bench Qual, 16K, 32K and 128K; DGX Spark averages the three long-context workloads (16K/32K/128K). At RTX 128K Qwen3.8: two-pass 3.46×, one-pass 3.26×.
  - Project page notes the DGX Spark one-pass results use an **earlier paper configuration**; the checkpoint used for paper's thinking-on GPQA-Diamond and LiveCodeBench numbers is "unconfirmed."
- **Model card — Qwen3.8-27B coding benchmark (71 SPEED-Bench coding prompts, batch 1, thinking off):**
  - **One-pass (GB300, research runtime, 4,096-token cap):** **1,016 decode tok/s greedy** with **6.834 greedy tokens/pass**; sampled (T=1, top-k 20, top-p 0.95): **5.872 ± 0.422 tokens/pass** over four seeds.
  - **Two-pass (GB200, SGLang patch, NVFP4 target, 1,024-token cap):** **541.88** and **540.00** decode tok/s vs **168.29** ordinary SGLang AR → **3.22× / 3.21× decode throughput**, **2.59× end-to-end** (including TTFT); **10.24 tokens/round** (28,005 tokens / 2,735 rounds).
  - **Two-pass (RTX PRO 6000 Blackwell Max-Q, research runtime):** 296.49 and 283.76 decode tok/s (pooled 290.17), **9.41 tokens/round** pooled (server counts 9.652 and 9.293).
  - Two-pass adapter acts on attention and Gated DeltaNet outputs; the project page says the adapter's experimental variants extend beyond output projections.

### Hardware / software requirements
- Current kernels/recipes target **NVIDIA Blackwell** (GB200, GB300, RTX PRO 6000 Blackwell, DGX Spark) on **Linux**.
- Serving paths: **SGLang** (Qwen3.8-27B two-pass and one-pass, DiffusionGemma, GB200/GB300), **vLLM** (Nemotron-3.5-Lightning-30B-A3B), and a **PyTorch** reference/trainer (BF16 target; online on-policy Qwen3-8B example). Distributed training recipes live in an NVIDIA Model Optimizer PR.
- Qwen3.8-27B two-pass SGLang reference deployment uses an arm64 GB200 Docker image (`lmsysorg/sglang@sha256:ee63...`) and the `nvidia/Qwen3.8-27B-NVFP4` target.
- Qwen3.8-27B context up to 262,144 tokens. License: NVIDIA Open Model Agreement + Apache-2.0.

### Training data
- Two-pass: online/on-policy LoRA training; verifier generates continuations. Prompts from Nemotron-Post-Training-Dataset-v2, Nemotron-Cascade-2-SFT-Data, Nemotron-Cascade-2-RL-data (math, code, chat, STEM, tool use). One-pass: 1M examples from Nemotron-Cascade-2 prompts covering chat, science, math, instruction following, SWE, tool use.

## Caveats / unverified or misleading tweet claims
- **"ZERO quality loss"** is true only in the distribution-preservation sense under matched verification and sampling. It is not a claim that outputs are bit-identical: with identical per-request seeds, AR and SoloSpec produced **different texts on all 71 prompts** under sampling. Greedy output is deterministic across restarts, but a 32-token sampled example repeated on a running server and changed after restart (256-token sampled request reproduced every ID across two GB200 starts). The one-pass pair's model card says "Verified to have met prescribed quality standards? Yes for the two-pass pair"; one-pass verification only covered acceptance length and decode throughput on 71 coding prompts.
- **"3.65x faster"** is specifically the geometric-mean **decode** speedup of the **one-pass** schedule on **DGX Spark** using an **earlier paper configuration**, not a universal or end-to-end number. On GB300 two-pass Qwen3.8 is 2.45× and actually 0.85× of the fastest released drafter in two-pass mode (3.51× with one-pass). Paper headline is "up to 3.7×".
- **"1,016 tok/s"** is greedy decode throughput on 71 coding prompts on one GB300 with thinking off and a 4,096-token cap — not general chat/reasoning throughput.
- **"NO draft model"** is accurate in the sense that no separate drafter weights are loaded, but a trained **LoRA adapter + LiteTree head** (and, for one-pass Qwen3.8, a ~404M-param adapter) must be loaded per target, and one must be trained for new targets.
- **Batch size 1 only:** paper explicitly lists preserving speed at larger batch sizes as future work; at larger batches the full-model draft pass becomes compute-bound.
- **Serving restrictions:** SGLang integration rejects requests with nonempty `logit_bias`, positive `min_new_tokens`, non-neutral `presence/frequency/repetition_penalty`, or any grammar (`regex`, `ebnf`, `json_schema`, structured tags); use ordinary AR for those. Two-pass Qwen sampling needs `min_p=0` and `top_k` 1–64 or -1.
- **Checkpoint/version caveats:** the paper's thinking-on GPQA/LiveCodeBench two-pass checkpoint is unconfirmed; project page's DGX Spark one-pass results are from an earlier configuration; acceptance on image inputs unmeasured.
- **Hardware gate:** the tweet's final caveat ("need Blackwell / DGX hardware right now") is consistent with the model card (NVIDIA Blackwell microarchitecture, Linux).
- Third-party articles (e.g., i10x.ai, opentools.ai, vramcalculator.com) are secondary summaries; all numbers above are taken from the primary paper/model card.

## Catalog relevance
- **Primary:** `inference-serving-kernels` — self-speculative decoding (LoRA-based diffusion drafting, tree verification / LiteTree, one-pass verify-and-draft schedule, SGLang/vLLM integration, kernel tuning).
- **Secondary:** `quantization-low-precision` — lossy drafting under exact verification (NVFP4 draft copies of FP8 targets, precision split between draft and verify); `kv-cache-long-context` — no drafter KV cache, shared prefix cache reused across draft and verify passes, long-context (up to 128K/262K) gains.
- **Tertiary / possible:** `architecture-moe` — routing fewer experts in draft pass for MoE targets; `training-optimization` — expected-accepted-length training objective, prediction carry as auxiliary training/decoding signal, LoRA rank compression.
- **Not relevant:** `attention-sequence`, `distributed-training`, `data-curation`, `rl-distillation-agents`, `evaluation-benchmarking` (evaluation uses SPEED-Bench but no new evaluation method).

## All sources
1. SoloSpec project page — <https://nvlabs.github.io/SoloSpec/>
2. SoloSpec paper PDF — <https://nvlabs.github.io/SoloSpec/downloads/SoloSpec.pdf>
3. GitHub NVlabs/SoloSpec — <https://github.com/NVlabs/SoloSpec>
4. Serving README — <https://raw.githubusercontent.com/NVlabs/SoloSpec/main/serving/README.md>
5. Hugging Face model card `nvidia/Qwen3.8-27B-SoloSpec` — <https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec>
6. X post by @bebuu_ai — <https://x.com/bebuu_ai/status/2132245429672927303>
7. Secondary coverage: <https://i10x.ai/news/nvidia-solospec-speculative-decoding-qwen3-8-27b-speedup-vs-dflash2>, <https://opentools.ai/news/nvidia-solospec-speculative-decoding-lora-drafter-3x-faster-llm-inference-guide>
