# QAD — Liquid AI (Quantization-Aware Distillation for 4-Bit On-Device LLMs)

**Researched:** 2026-12-15
**X source:** [@carne_asado post, 2026-12-13](https://x.com/carne_asado/status/2132209886155153585)
**Primary sources:**
- NeurIPS 2026 workshop page (abstract + authors): <https://neurips.cc/virtual/2026/170061>
- OpenReview (paper PDF, behind a bot check at research time): <https://openreview.net/pdf?id=Lc5ByfbARS> · forum: <https://openreview.net/forum?id=Lc5ByfbARS>
- First author's site (award + talk): <https://adityatadimeti.com/>
- Liquid AI blog (release + numbers): <https://liquid.ai/blog/qad> · mirror: <https://huggingface.co/blog/LiquidAI/qad>
- Workshop site: <https://odi2026.github.io> (On-Device Intelligence, NeurIPS 2026, Sat 2026-12-12, Room C3.6, oral 08:20–08:35)
- Weights: <https://huggingface.co/LiquidAI/LFM2.5-230M-GGUF>, <https://huggingface.co/LiquidAI/LFM2.5-350M-GGUF>, <https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF>, <https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF>, <https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF>
- Feed coverage: <https://techbeat.co/story/liquid-ai-lfm2-5-qad-q4-0-models-recover-97-of-bf16-accuracy>

## What the tweet claims

> "Liquid AI just won best paper at the NeurIPS On Device Intelligence workshop for their quantization aware distillation paper. super cool idea: instead of trying to round the weights better, they teach the model to work with the rounding."

**Verification verdict:** essentially accurate. The paper exists, is in the NeurIPS 2026 On-Device Intelligence workshop, won the **Best Paper Award** (author's site: "QAD paper wins the Best Paper Award at ODI 2026"), and the central finding is exactly the reverse of "round better" — QAD makes weight-reconstruction error *worse* while making the quantized model's outputs *closer* to the teacher. Note that the tweet's framing (and the paper) is about **training a student against the deployment quantizer**, not about a new rounding rule.

## Verified facts

### Mechanism (paper abstract; blog)

- **Setup:** frozen high-precision (BF16) **teacher** → **student initialized from the same weights** but trained *through* the exact quantizer used at inference. "Training explicitly against the quantizer used at inference time."
- **Target format:** **Q4_0** — llama.cpp's blockwise 4-bit integer format with FP16 block scales. The paper matches, per the abstract, the quantizer's **block structure, scale dtype, per-tensor type assignment, and activation path used by its CPU kernels** — i.e. the student sees the same arithmetic (`x·W_q` with the same dequant path) the CPU kernel performs, not a floating-point simulation of a "generic 4-bit".
- **Models:** LFM2.5 **230M**, **350M**, **1.2B-Instruct** in the paper (the release also covers **2.6B**, and later a **24B-A2B** MoE build with Q4_0 and Q2_K_L).
- **Claimed zero deployment cost:** the QAD artifact has the *same GGUF file format, size, and kernels* as a PTQ Q4_0 build — no extra runtime, no extra memory.
- **What the gain is *not*:** it is not better alignment to the quantization grid. QAD **increases weight-reconstruction error on the Q4_0 grid by 4.3–7.4%** while **reducing KL divergence to the BF16 teacher by 40.3–53.6%**. The student adapts the *quantized computation*, not the weights' proximity to the grid.
- **Not just "more training":** at 350M, matched **supervised** and **quantization-aware fine-tuning** controls on the same data "fall below PTQ", so the gain is not explained by extra gradient steps.

### Reported results (paper abstract; Liquid blog)

| Metric | Value |
|---|---|
| Q4_0 quality as % of BF16 aggregate | PTQ **86.8–92.6%** → QAD **96.5–97.7%** (7 benchmarks) |
| Fraction of PTQ quality loss recovered | **64.9–73.4%** (paper); per-model **70.6% / 73.4% / 65.5% / 48.4%** (blog, 230M/350M/1.2B/2.6B) |
| BF16 retained after QAD (blog, 5-run means) | **97.1% / 96.5% / 97.4% / 96.6%** |
| Benchmarks | GPQA Diamond, MMLU-Pro, IFEval, IFBench, Multi-IF, BFCLv4, + GSM8K (230M/350M) or AIME25 (1.2B/2.6B) |
| Quantizer specificity | exporting through a second, structurally similar 4-bit format loses **0.9–1.6 points** of the gain |

### Deployment / runtime facts (blog + model cards)

- **Hardware profiled:** MacBook Pro (Apple M5 Max, GPU), NucBox EVO-X2 (Ryzen AI Max+ 395, GPU), Samsung Galaxy S26 Ultra (Snapdragon 8 Elite Gen 5, Arm CPU), Raspberry Pi 5 (BCM2712, Arm CPU). 100 generated tokens after a 256-token prefill (Pi 5: 32 decode-only tokens, no prefill, for the small models).
- **Throughput claim:** 230M/350M QAD Q4_0 match **Q5_K_M** quality within run-to-run variance at **4–33% higher decode throughput**; 1.2B/2.6B match **Q4_K_M** at **3–14% higher throughput**; matches Unsloth's **UD-Q4_K_XL** where applicable (230M, 1.2B).
- **Artifacts:** `LFM2.5-*-QAD-Q4_0.gguf` (plus `LFM2.5-24B-A2B-QAD-Q2_K_L.gguf`, 9.5 GB, mostly Q2_K experts / Q8_0 elsewhere). The 2.6B repo also ships the **FP32 pre-GGUF source weights** under `qad/`.
- **Reproducibility:** the model card pins llama.cpp revision `74ade52741203e5c8f81eaf06a96cb1cfe15f2a3` and states that F16→Q4_0 conversion reproduced every tensor byte of the released artifact.
- **Licensing:** LFM license (`lfm1.0`, "other"); llama.cpp-compatible.

## Caveats / unverified claims

- **Paper full text not verified.** The OpenReview PDF and forum were behind an anti-bot check at research time; only the **official abstract** (NeurIPS page) plus the first author's site and the vendor blog were readable. Therefore the following are **unverified**: the exact loss (the abstract implies KL-to-teacher, matching the standard QAD recipe; the vendor blog says "distill a high-precision teacher into a quantized student"), training-data volume, token counts, GPU-hours, number of training steps, LR schedule, and whether weights (not just activations) are STE-quantized inside the training graph. Do not treat these as established.
- **Best Paper Award** is confirmed by the author's own site and by third-party X posts (e.g. @vivmarquez), and is consistent with the workshop's oral slot — but I could not find an official ODI 2026 awards page listing it.
- **"97% of BF16" is vendor-run, vendor-selected benchmarks**, 5 repeats; no independent replication found. It is an aggregate over seven benchmarks, not per-task parity — individual tasks still lose points (e.g. 2.6B recovers only 48.4% of the gap).
- **The gains are quantizer-specific** — by the authors' own ablation, ~1 point is lost when exporting through a different 4-bit format. A QAD checkpoint is therefore *not* a free upgrade for another runtime's 4-bit format.
- **Small models only in the paper** (230M–2.6B). The 24B-A2B QAD release is a MoE model, but the paper's controlled experiments and recovery percentages do not cover it; its README only asserts "trained to recover the accuracy lost to Q4_0".
- **Deployment cost is genuinely zero only for the matched format** (same GGUF/kernels); you still need to *train* the QAD student (cost undisclosed).
- **"Instead of trying to round the weights better"** is the tweet's paraphrase; the paper's precise statement is that the recovery does **not** come from closer grid alignment (error actually rises 4.3–7.4%) — the model adapts *around* the error.

## Catalog relevance

- **Primary:** `quantization-low-precision` — deployment-aligned 4-bit (Q4_0 / Q2_K_L) quantization, QAT/distillation against the real quantizer, weight-reconstruction-error vs KL trade-off, quantizer-specific adaptation, format-parity artifacts.
- **Secondary:** `rl-distillation-agents` — teacher→student distillation objective, supervised/quantization-aware fine-tuning controls, teacher-KL diagnostics. Boundary note: this is *not* RL, but the catalog's distillation/teacher techniques live in this group.
- **Secondary:** `inference-serving-kernels` — llama.cpp CPU/GPU kernel path parity, GGUF format/size/throughput claims, on-device (phone, Pi, laptop) decode.
- **Minor:** `evaluation-benchmarking` — "fraction of lost quality recovered" as a deployment-aligned metric, BF16 in-format ceiling, 5-repeat means; `kv-cache-long-context` and `distributed-training` are **not** relevant (small models, single-device, no cache work).

## Sources

1. Tadimeti, A., Maltsev, A. *Quantization-Aware Distillation for 4-Bit On-Device Language Models.* NeurIPS 2026 Workshop on On-Device Intelligence. <https://neurips.cc/virtual/2026/170061>
2. OpenReview record (PDF gated). <https://openreview.net/pdf?id=Lc5ByfbARS>
3. Author page — award/talk notes, LFM3/LFM2 report links. <https://adityatadimeti.com/>
4. Liquid AI, "LFM2.5 Q4_0: Quantization-Aware Distillation for Edge Deployment" (Aug 2026). <https://liquid.ai/blog/qad> · <https://huggingface.co/blog/LiquidAI/qad>
5. ODI 2026 workshop program. <https://odi2026.github.io>
6. Model cards / artifacts. <https://huggingface.co/LiquidAI/LFM2.5-350M-GGUF> · <https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF> (FP32 QAD source: `qad/README.md`) · <https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF>
7. Tech Beat summary (secondary, notes no independent validation). <https://techbeat.co/story/liquid-ai-lfm2-5-qad-q4-0-models-recover-97-of-bf16-accuracy>
8. X post under review. <https://x.com/carne_asado/status/2132209886155153585>
