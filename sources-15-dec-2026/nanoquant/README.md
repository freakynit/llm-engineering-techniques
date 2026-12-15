# NanoQuant — Samsung Research (Sub-1-Bit Weight Quantization of LLMs)

**Researched:** 2026-12-15
**X source:** [@thesupermannx post, 2026-12-11](https://x.com/thesupermannx/status/2131419874903867401)
**Primary sources:**
- Paper (arXiv abs): <https://arxiv.org/abs/2602.06694> — *NanoQuant: Efficient Sub-1-Bit Quantization of Large Language Models*, Hyochan Chong*, Dongkyu Kim*, Changdong Kim, Minseop Choi (Samsung Research). ICML 2026, PMLR 306.
- Paper (PDF): <https://arxiv.org/pdf/2602.06694v2> (v1 2026-02-06, v2 2026-05-18, v3 2026-06-14)
- Code (Apache-2.0): <https://github.com/SamsungLabs/NanoQuant> — `[ICML 2026]`
- Vendor technical blog: <https://research.samsung.com/blog/NanoQuant-Efficient-Sub-1-Bit-Quantization-of-Large-Language-Models>
- ICML 2026 poster page: <https://icml.cc/virtual/2026/poster/61392>
- HF papers page: <https://huggingface.co/papers/2602.06694>
- Independent skeptical write-up: <https://singularity.kiwi/samsung-nanoquant-sub-1-bit-local-ai-2026> (2026-10-09)

## What the tweet claims

> "Samsung dropped a method that shrinks a 70B LLM down to 5.35 GB. It's called 'NanoQuant'. It runs a 70-billion parameter model on an 8 GB consumer GPU at 20 tokens per second. For years, running a 70B model meant renting a data center. In standard FP16, it eats roughly 140 GB ..."

**Verification verdict:** the compression ratio, the 8 GB GPU target and the ~20 tok/s figure are all supported by the paper and code. Two framing issues: the paper is **not new** (submitted 2026-02-06, ICML 2026) and the 20 tok/s number is the *most aggressive 0.55-bit* configuration at *short output lengths*, where perplexity roughly doubles versus FP16 (details below).

## Verified facts

### Mechanism (paper §3, vendor blog)

- **Method class:** weight-only **post-training quantization (PTQ)** — no retraining, calibration only.
- **Core representation:** low-rank binary factorization instead of per-weight binarization:

  `W ≈ s1 ⊙ (U_{±1} V_{±1}^T) ⊙ s2^T`, with `U ∈ {−1,+1}^{d_out×r}`, `V ∈ {−1,+1}^{d_in×r}`, per-output-channel scale `s1 ∈ R^{d_out}`, per-input-channel scale `s2 ∈ R^{d_in}`.
  Storage is `r·(d_out + d_in)` binary values plus `(d_out + d_in)` floats, so the effective cost drops **below 1 bit/weight** for a suitable rank `r`. The paper's point is that in-place binary PTQ (`W ≈ α·B_{±1}`) is structurally ≥1 bit/weight and in practice lands at **2–3 effective bits** once scales/group masks are counted.
- **Three-phase pipeline:**
  1. **Global Hessian-aware calibration** — KFAC-style *diagonal* preconditioners `D_in`, `D_out` built from activation/gradient statistics with **shrinkage regularization** `γ` on the diagonal (γ≈0.2 for Llama/Qwen, γ≈0.6 for Gemma/Rnj), so the target becomes `W_target = D_out · W · D_in`.
  2. **Sequential block reconstruction** (per transformer block, in order, using activations produced by the *already quantized* prefix):
     - *Step 1 — error-propagation mitigation:* fine-tune the current block's full-precision weights to absorb error from earlier blocks.
     - *Step 2 — LB-ADMM initialization:* solve the low-rank **binary** factorization as a constrained problem (ridge term `λ`, penalty `ρ`), alternating continuous factor updates (linear solve via **stabilized Cholesky**, `O(r³/3)`), auxiliary-variable updates via **SVID** (sign-value independent decomposition, i.e. best sign-preserving rank-1 approximation), and dual updates. Then **magnitude balancing** `η = sqrt(‖V̂‖_F / ‖Û‖_F)` to remove the U/V scale ambiguity and extract `s1`, `s2` as mean absolute row/column magnitudes.
     - *Step 3 — factorized refinement:* jointly tune latent factors + scales with a **straight-through estimator** against block outputs; final weights are `sign(U)`, `sign(V)`, packed to bits. Paper reports sign-flip rates of **0.47%–6.82%** across layers of Llama-3.2-1B block 0 (i.e. initialization is already near a local optimum).
  3. **Scale-only model reconstruction:** freeze and bit-pack all binary factors, then tune *only* the floating-point scale vectors globally by minimizing **KL divergence between teacher and quantized-model logits**. Because binaries are frozen, 70B calibration fits on one GPU.
- **Calibration budget:** 128 WikiText-2 samples × 2048 tokens ≈ **0.26M tokens** (Table 4), seed 0. Appendix C lists LR 1e-4 / 1e-5 / 1e-6 for the three tuning stages, batch sizes 4 / 1 / 1, 8 epochs per stage with cosine schedule, 400 ADMM steps, `torch 2.6.0`, `transformers 4.51.3`, CUDA 12.4, **1× NVIDIA H100 80 GB**.
- **Kernels:** custom CUDA **GEMV** (decode, token-by-token; bit-unpack + FP16 FMA, deliberately *no* Tensor Cores) and **GEMM** (prefill/batched; based on Marlin-style `mma.sync` pipeline with `cp.async`). Shipped in `src/nanoquant/kernel` (`compile_kernel.sh`, `bench_decode.sh`).
- **Supported architectures (repo):** OPT, Llama-1/2/3, Qwen-2.5/3, Gemma-2/3, Rnj-1. >70B path uses `--device_map auto` for GPU+CPU offload.

### Reported results (paper, vendor blog, repo)

| Claim | Value | Source |
|---|---|---|
| Llama-2-70B compressed | **138.04 GB → 5.35 GB (25.8×)**, 13 hours on 1× H100 | abstract, blog §4 |
| 70B inference on consumer 8 GB GPU | **20.11 tok/s at 32 output tokens**, peak memory **5.86 GB** (RTX 3050 8 GB, 0.55-bit) | Table 12 |
| Same table, longer outputs | 19.74 / 19.18 / 17.68 / 15.37 / **12.13** tok/s at 64 / 128 / 256 / 512 / 1024 tokens; peak mem 5.87 → 6.20 GB | Table 12 |
| Llama-2-7B, 0.55-bit, RTX 3050 | 134.10 tok/s, 1.07 GB peak | Table 12 |
| Llama-2-13B, 0.55-bit, RTX 3050 | 83.83 tok/s, 1.70 GB peak | Table 12 |
| RTX 3050 vs BF16 (Llama-3.2-1B/3B) | up to **3.6–3.7× throughput**, 5.4× lower peak memory, 3.9× better energy/token | Fig. 4, §4.4 |
| H100 vs BF16 (L2-13B, Qwen3-32B) | up to **10× lower inference memory**, faster decode, better J/token | Fig. 5 |
| Jetson TX2 (no Tensor Cores) | up to **12.2× faster GEMV** than PyTorch FP16, batch ≤ 16 | Fig. 10, App. E |
| vs GemLite 1-bit Triton kernels | NanoQuant GEMV faster on H100, gap widens on consumer GPUs | repo, Fig. 12–13 |
| Compression of L2-7B to 1-bit | **1.24 GB**, PPL 10.34, **1.7 GPU-hours**, 0.26M tokens | Table 4 |

**Quality (the part the tweet omits):**

| Model / bits | WikiText-2 PPL | BF16 reference | Best comparison |
|---|---|---|---|
| Llama-2-7B, 1.00 | **10.34** | 5.47 | HBLLM R 7.60, ARB-LLM RC 11.80, BiLLM 19.87, STBLLM 10.12 |
| Llama-3-8B, 1.00 | **14.97** | 6.24 | HBLLM 8.88, ARB-LLM 7.89 |
| Qwen3-8B, 1.00 | **12.47** | 7.00 | HBLLM 10.51, ARB-LLM 12.74 |
| Llama-2-70B, 0.55 | **9.82** | 4.88 | — |
| Llama-2-7B, 0.80 / 0.55 | 12.20 / 16.66 | 5.47 | — |
| Llama-3-8B zero-shot avg, 1.00 | **45.95** | 71.44 | HBLLM 54.30, ARB-LLM 51.86 |
| Qwen3-8B zero-shot avg, 1.00 | **48.94** | 71.22 | HBLLM 54.30 |

- The paper's own claim is "**competitive in low-memory regimes**", not parity: at 1 bit NanoQuant beats BiLLM/STBLLM/ARB-LLM but **loses to HBLLM** on Llama-3-8B and Qwen3-8B perplexity and on zero-shot accuracy.
- **vs QAT** (Table 7): NanoQuant at 1 bit is roughly on par (L2-7B PPL 9.01 vs LittleBit 9.08, DBF 9.25) while using **1.05M tokens / 2.1 GPU-hours** instead of 196M–1.38B tokens / 37.6–123.6 GPU-hours.
- **vs vector quantization** (Table 8, L2-7B): 2-bit NanoQuant 6.52 PPL at 1.99 GB vs QTIP 6.29 at 2.15 GB; 1-bit NanoQuant 8.99 vs AQLM+PV 8.28 — i.e. cheaper/faster to produce, slightly worse quality.

## Caveats / unverified or misleading claims

- **"Samsung dropped" / breaking news:** incorrect framing — arXiv v1 is **2026-02-06**, revised May/June, accepted to **ICML 2026**. The December tweet is eight months late.
- **"20 tokens per second"** is real but is the **0.55-bit** setting (not 1-bit), with **32 output tokens** and 128 input tokens; it decays to **12.13 tok/s at 1024 output tokens**. Memory grows with sequence length (5.86 → 6.20 GB), so "fits 8 GB" is marginal at long context.
- **Quality cost is large:** at that 0.55-bit setting Llama-2-70B perplexity is **9.82 vs 4.88 FP16** (2× worse); at 1 bit Llama-3-8B drops ~25 points of average zero-shot accuracy. The paper says "competitive", never "lossless".
- **NVIDIA-only:** all speed/memory wins come from hand-written **CUDA** GEMV/GEMM. No ROCm, Metal, CPU, or mobile ports exist; the paper lists Blackwell- and edge-specific kernel work as future work.
- **Small calibration set** (0.26M tokens) is a strength for cost but the paper lists distribution shift as a limitation; more data improves results (Table 9/10).
- **"Samsung dropped a 13B model under 1 GB"** is a *different* viral claim that the singularity.kiwi piece debunks: the paper's own runtime table gives 13B peak **1.70 GB**; only the 7B model dips to **1.07 GB**.
- Not independently replicated as of 2026-12-15 (code is public; no third-party re-benchmark found).
- I did not run the code; all numbers above are quoted from the paper/blog/repo.

## Catalog relevance

- **Primary:** `quantization-low-precision` — weight-only PTQ, low-rank binary factorization, sub-1-bit bpw accounting, calibration/reconstruction, QAT-vs-PTQ cost comparison.
- **Secondary:** `inference-serving-kernels` — custom binary GEMV/GEMM CUDA kernels, Tensor-Core-free decode path, kernel benchmarks vs GemLite, energy/token measurement.
- **Minor / boundary:** `kv-cache-long-context` only in the sense of *weight* memory footprint vs context length (no KV-cache work); `training-optimization` only for the ADMM/low-rank initialization as an optimization technique (no training); `architecture-moe` is *not* a fit despite the phrase "mixture-of-rank" (it is low-rank bases, not experts). `evaluation-benchmarking` is relevant only as the PPL/zero-shot gates used to judge compression.

## Sources

1. Chong, Kim, Kim, Choi. *NanoQuant: Efficient Sub-1-Bit Quantization of Large Language Models.* arXiv:2602.06694 (ICML 2026). <https://arxiv.org/abs/2602.06694> · PDF <https://arxiv.org/pdf/2602.06694v2>
2. SamsungLabs/NanoQuant code + README (Apache-2.0). <https://github.com/SamsungLabs/NanoQuant>
3. Samsung Research blog, "NanoQuant: Efficient Sub-1-Bit Quantization of Large Language Models". <https://research.samsung.com/blog/NanoQuant-Efficient-Sub-1-Bit-Quantization-of-Large-Language-Models>
4. ICML 2026 poster. <https://icml.cc/virtual/2026/poster/61392>
5. Hugging Face papers page. <https://huggingface.co/papers/2602.06694>
6. Singularity Kiwi, "Samsung's Sub-1-Bit Paper Is Real. The Viral Numbers Are Not." (2026-10-09). <https://singularity.kiwi/samsung-nanoquant-sub-1-bit-local-ai-2026>
7. X post under review. <https://x.com/thesupermannx/status/2131419874903867401>
