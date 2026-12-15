# Latent Sparse Attention (LSA) — Prefrontal AI + ETH Zurich

**Researched:** 2026-12-15
**X source:** [@crazyMLguy post](https://x.com/crazyMLguy/status/2131891929734644098)
**Primary sources:**
- Paper (arXiv:2610.42147, v1 submitted 30 Oct 2026): <https://arxiv.org/abs/2610.42147> · HTML: <https://arxiv.org/html/2610.42147v1>
- Code: <https://github.com/Prefrontal-AI/latent-sparse-attention> (Apache-2.0)
- HF paper page: <https://huggingface.co/papers/2610.42147>

## What the tweet claims

> "Qwen3.8-27B just got 72× faster attention at 10 million tokens. Researchers introduced Latent Sparse Attention (LSA), which groups context into blocks and selectively attends to the most relevant ones instead of processing everything. Results at 10M context: 72.4× faster prefill attention, 42.5× faster decode attention, comparable accuracy on long-context benchmarks. End-to-end testing on B300 GPUs also showed 5.7× faster time to first token and 1.5× faster decoding."

**Verification verdict:** the speedup numbers match the paper, but the "groups context into blocks" description is inaccurate (LSA clusters keys **semantically by content** in a learned latent space, not by positional blocks), and 72×/42.5× are **single attention layer** measurements on H200 — not end-to-end model speedups (end-to-end is 5.7× TTFT and 1.5× TPOT on B300 for Qwen3.8-27B).

## Verified facts

### Authors & institutions
- Ales Kubicek, Andrea Caciolai, Liangzu Peng (core contributors), Sukrit Sumant, Benjamin Hoover, Fraser Greenlee, Ruairidh M. Battleday, Radim Urban, Torsten Hoefler, James C. R. Whittington (senior author). **Prefrontal AI (London, UK)** and **ETH Zurich** (Urban, Hoefler). Preprint (formatted for ICML).

### Protocol & Hardware
- Models: **Qwen-3.8-27B** (full attention baseline; 10M context reached with **YaRN factor 40**, factor 42 for PaperTrail at 10M) and **GLM-5.3-Flash** (has its own sparse attention baseline and no explicit positional encoding). Also a ~0.5B 24-layer hybrid model for N-LSA native training (every fourth layer attention, 8 query heads / 1 KV head of 128 dims, no positional encoding).
- Hardware: **NVIDIA H200** and **B300** GPUs. Serving: **SGLang** fork with tensor parallelism (TP8), context parallelism (CP8) and decode context parallelism (DCP8), plus EP8 for GLM.
- Kernels: custom CuTe DSL kernels (H200 and B300) + Triton fallback for clustering, scoring, selection and expansion of the indexer. Attention reuses existing kernels (FlashAttention-3) reading the per-query index list J_i as a page table — **the attention kernel itself is unchanged**.
- Pretraining/native configs run on NVIDIA H200; evaluation benchmark suites: MMLU-Pro (2,000 sample), GPQA-Diamond, AIME25 (4 repeats), MATH-500 (100), LongBench v2 (60), RULER 13 tasks from 4k to 10M (100 prompts/task up to 1M, 20 beyond), plus a new **PaperTrail** benchmark (multi-hop fact trails embedded in recent scientific papers, three difficulty tiers).

### Mechanism
**Problem motivation:** in existing sparse attention with a dedicated indexer, the indexer itself scores every key/block. At 10M tokens, **98% of the prefill time** of sparse attention is spent on indexing; a "free" indexer would make sparse attention a further 58× faster in prefill and 8.9× in decode.

**LSA indexer (shared process for D-LSA and N-LSA):**
1. **Key normalization:** L2-normalize each index key.
2. **Pooling:** sum every `n_pool`(=4) consecutive index keys into one pool key.
3. **Clustering:** in cluster blocks of `n_cluster`(=512) consecutive keys, pool keys are clustered bottom-up with **Ward's agglomerative method** into buckets (~8 keys average, max 16 keys per bucket). Merges happen in parallel. Buckets inside a cluster block are immutable once formed.
4. **Bucket cache:** stores each bucket's unit-norm centroid + an index table mapping bucket → key positions. At 10M tokens this is **246 MiB per layer** (D-LSA Flat) vs 331 MiB for GLM-5.3-Flash sparse index and 642 MiB for QSA.
5. **Query scoring:** query heads are summed into one index query, projected to small dimension `d_idx=64`, L2-normalized, scored against bucket centroids: `s_{i,b} = c_b · q_i`. Select top `p` buckets, expand best-first into `k` "long-range" keys, plus `n_sink=4` sink keys and a sliding window `n_w=512` (one cluster block). One index list `J_i` per query is shared across all attention heads.
6. **Attention:** computed only over the `n_sink + k + n_w` selected keys.

**Search variants:**
- **Flat search:** score every bucket centroid per query → O(T) per query, quadratic indexer prefill (but far cheaper constant). Default for decode in single-request evaluation.
- **Tree search:** buckets organized into a hierarchy of "node buckets"; beam search descends level by level → O(log T) centroids per query, indexer prefill O(T log T) (**subquadratic**). Note: D-LSA Tree decodes with flat search when only one request runs; tree decode pays off with many concurrent requests.

**Two training variants:**
- **D-LSA (Distilled):** applies LSA to a pretrained frozen model. Adds per-layer index projections `W_K^idx`, `W_Q^idx` (from attention keys/queries to `d_idx=64`) and a per-layer temperature τ. Trains only those via **forward KL** between the frozen layer's head-averaged attention over selectable keys and the indexer softmax. On Qwen-3.8-27B, projections read only the RoPE-free quarter of dimensions. Distillation: 352M tokens of long documents (16k–1M tokens, seven domains), 48k steps, lr 3e-4 — a fraction of DSA's 2.1B-token dense warm-up. **No sparse fine-tuning of the base model** (supported but omitted due to cost).
  - **D-LSA (Training-Free):** replaces learned projections with the leading `d_idx` principal directions of the keys (PCA) — no training; close to D-LSA on Qwen, trails on GLM.
- **N-LSA (Native):** trained from scratch on **next-token loss alone**; uses the attention's own keys (no index projections, no teacher, no auxiliary loss, **no added parameters**); single KV head; bucket score = max over query heads of `q̂_{i,h} · c_b`; gradients stop through selection. No positional encoding (RoPE could cluster RoPE-free part). Uses flat search only; tree search native training left to future work.

**Design parameters (D-LSA Flat):**
| Parameter | Qwen-3.8-27B | GLM-5.3-Flash |
| --- | --- | --- |
| k long-range keys | 4,096 | 2,048 (<1M) / 4,096 (≥1M) |
| p buckets | 1,024 | 512 (<1M) / 1,024 (≥1M) |
| n_sink, n_w | 4, 512 | 4, 512 |
| d_idx | 64 | 64 |
| n_pool / n_cluster | 4 / 512 | 4 / 512 |
| bucket avg/max size | 8 / 16 | 8 / 16 |

### Reported results (H200 unless noted)
**Single attention layer at 10M tokens ("up to ...×"):**
| Model / baseline | Prefill speedup (H200) | Decode speedup (H200) | Prefill / Decode (B300, from text) |
| --- | --- | --- | --- |
| Qwen-3.8-27B, D-LSA vs **full attention** | **72.4×** | **42.5×** | 42.9× / 18.4× |
| GLM-5.3-Flash, D-LSA vs **its own sparse attention** | **22.7×** | **4.6×** | 12.5× / 5.2× |
- At 512k the gain is much smaller: 2.1× prefill on GLM one layer; 3.5× at 1M rising to 22.7× at 10M.
- Extrapolation: D-LSA (Tree) is predicted to be >90× faster than baseline sparse attention prefill at 100M tokens (shaded extrapolation beyond measured 10M).
- Prefill timing: last chunk of 32,768 queries on one GPU; decode: one step of one request with CUDA graph enabled.

**End-to-end production serving (SGLang, one request at a time, median of three 256-output-token requests, chunked prefill 32,768):**
- Qwen-3.8-27B @10M (TP8 + DCP8 on H200): TTFT baseline 4,582.2 s → D-LSA **8.02×** (another table row shows 9.21× for Tree); TPOT 32.1 ms → **2.87×**. Paper text: "reduces TTFT by 9.2× and TPOT by 2.9× at 10M".
- Qwen-3.8-27B @10M on **B300 TP8**: TTFT 2,172.2 s → **5.7×**, TPOT → **1.5×** (matches the tweet's B300 end-to-end numbers: 5.73× / 1.46× in table).
- GLM-5.3-Flash @10M H200: CP8/DCP8 TTFT **2.24×**, TPOT **2.10×**; TP8 TTFT **5.83×**, TPOT **1.91×**. B300: CP8 1.56×/2.21×, TP8 4.76×/2.56×.
- **Important:** at 512k and 1M on Qwen-3.8-27B H200, D-LSA often runs **0.87×–1.00×** (slightly slower than or equal to full attention) for TPOT, and TTFT gains at 512k are only 1.61×. On B300 TP8 Qwen at 512k–1M, TTFT is 0.79×–0.84× (slower than baseline). The paper says only global attention layers speed up — other layers (DeltaNet etc.) keep their cost.

**Accuracy:**
- Knowledge/reasoning/LongBench v2: D-LSA stays **within the 95% confidence interval** of baselines, no measurable change to reasoning length.
- Qwen-3.8-27B: D-LSA (Flat) stays **within 5 points** of full attention up to 1M tokens, and **exceeds** it at 10M: RULER **63.9 vs 59.9**; PaperTrail **29.1 vs 19.8**. Also beats Block Sparse Attention (Flat) on RULER from 128k on.
- GLM-5.3-Flash: within **3 points** of baseline sparse attention up to 1M, **trails by up to 8 points at 2M–5M**, within 4 points on RULER at 10M (66.8 vs ~? baseline; D-LSA Tree 55.8 at 10M).
- D-LSA (Tree) loses accuracy past 1M on GLM (55.8 vs 66.8 RULER at 10M); Block Sparse Attention (Tree) falls behind from 512k.
- D-LSA (Training-Free): close on Qwen, trails trained D-LSA on GLM.
- RULER sub-tasks MultiKey 2/3 and CWE degrade most for all methods including baselines.

**N-LSA (native training, ~0.5B hybrid model):**
- Validation loss at 128k decay: N-LSA **1.085**, equal to Full Attention 1.085; PISA 1.100, NSA 1.117, SWA 1.154.
- One attention layer fwd+bwd: **1.1×** faster than Full Attention with FlashAttention-3 at 64k, **1.6×** faster at 128k (per-layer). Whole-model decay phase **1.24×** faster at same val loss.
- RULER 128k: N-LSA **32.2** vs Full Attention 34.7; NSA 19.2, PISA 14.6, SWA 3.0.
- **Costs:** at shorter contexts, selection costs more than it saves; peak memory **higher**: 6.8 GiB vs 5.8 GiB per layer at 128k (storing per-query selected indices for backward, linear in context).

### Released artifacts
- SGLang fork image: `ghcr.io/prefrontal-ai/sglang:lsa-v0.1.0` (B300 image tag `lsa-v0.1.0-b300`); plugin installed from this repo, registered via `sglang.srt.plugins`, activated by `lsa` block in model override JSON.
- Distilled maps release `d-lsa-weights-v1` for Qwen3.8-27B and GLM-5.3-Flash; native-decay checkpoints `n-lsa-weights-v1`; datasets LongDocs, traces, PaperTrail, RULER sources.
- CLI `lsa` (uv, Python 3.12) with evaluation/training/distillation subcommands.

## Caveats / limits
- **Not positional block grouping:** the tweet's "groups context into blocks and selectively attends to the most relevant ones" is a simplification/mischaracterization. LSA pools consecutive keys (4:1) and then clusters pool keys **by content** in a learned latent space (Ward clustering) into semantic buckets; tree search adds a hierarchy of clusters. It keeps the full KV cache and selects keys per query — it is **not** KV-cache eviction or positional block sparsity.
- **Headline 72.4×/42.5× are per-attention-layer** on one H200 at 10M tokens, measured as the last 32,768-query prefill chunk / one decode step, against full attention. End-to-end gains are far smaller (Qwen H200 9.2× TTFT, 2.9× TPOT; B300 5.7× TTFT, 1.5× TPOT) because only global attention layers accelerate.
- **Sub-1M slow-downs:** D-LSA can be slower than the baseline at shorter contexts (e.g., Qwen B300 TP8 TTFT 0.79–0.84× at 512k–1M; TPOT ~0.6–0.9×). Benefits appear mainly near/above 1M tokens.
- **KV cache still linear in context:** LSA accelerates finding keys, not storing them. At 10M tokens on GLM-5.3-Flash, a layer's KV cache is 10 GiB (1.25 GiB/rank with CP8), and the **246 MiB bucket cache is replicated on every CP rank**. Memory savings only in the indexer metadata.
- **10M context requires extrapolation:** Qwen-3.8-27B is evaluated at 10M using YaRN factor 40 (42 for PaperTrail), and accuracy figures at 10M use reduced prompt counts (20 prompts/task beyond 1M) and subsets of benchmarks.
- **Accuracy gaps at intermediate context:** up to 8-point RULER deficit on GLM at 2M–5M; tree search loses accuracy past 1M on GLM; native N-LSA only tested on a ~0.5B model, 128k, flat search only — scaling to larger models/longer contexts/tree search is open.
- **Implementation constraints:** paper results use H200/B300 custom kernels and an SGLang fork with context parallelism; `--disable-prefill-cuda-graph` is required (prefill key selection happens on the host, not CUDA-graph capturable; decode is still captured). Native trainer used for released weights is not in the repo (tensors mapped to repo trainer). Kernel results include projections + indexer + attention; clustering is amortized across decode steps.
- **"72× faster attention"** is not "72× faster model." The tweet's end-to-end B300 numbers (5.7× TTFT, 1.5× decode) correspond specifically to Qwen3.8-27B TP8 on B300 at 10M tokens.

## Catalog relevance
- **Primary:** `attention-sequence` — learned-latent semantic clustering / hierarchical tree routing of keys for sparse attention, query-to-centroid scoring, top-k bucket selection, sink + window, subquadratic indexer prefill.
- **Primary (co-equal):** `kv-cache-long-context` — ultra-long-context (up to 10M tokens) sparse indexing over a full KV cache, bucket/centroid cache metadata, context-parallel bucket-cache replication, KV cache still linear in context.
- **Secondary:** `inference-serving-kernels` — CuTe DSL / Triton indexer kernels for H200/B300, SGLang plugin integration, context parallelism, TTFT/TPOT end-to-end measurements, CUDA-graph constraints.
- **Secondary:** `training-optimization` — D-LSA indexer distillation via forward KL against frozen layer's head-averaged attention; N-LSA trained natively on next-token loss alone; training speedups at 128k.
- **Tertiary:** `quantization-low-precision` — not a quantization method; **only** tangential (kernels and B300 support). Not relevant: `architecture-moe`, `distributed-training` (CP/TP is serving, not training method; native training on 8 GPUs), `data-curation` (PaperTrail/LongDocs are new eval/data artifacts, not a curation technique per se — could be noted under `evaluation-benchmarking` for PaperTrail), `rl-distillation-agents` (no RL/agents; "distillation" here is indexer distillation, not teacher-student model distillation).
- **Evaluation/benchmarking (minor):** introduces PaperTrail, a new ultra-long-context scientific multi-hop retrieval benchmark.

## All sources
1. arXiv abstract — <https://arxiv.org/abs/2610.42147>
2. arXiv HTML full text — <https://arxiv.org/html/2610.42147v1>
3. GitHub repo & README — <https://github.com/Prefrontal-AI/latent-sparse-attention>
4. HF paper page — <https://huggingface.co/papers/2610.42147>
5. X post by @crazyMLguy — <https://x.com/crazyMLguy/status/2131891929734644098>
6. Secondary coverage: <https://sotaaz.com/post/latent-sparse-attention-en>, <https://explainx.ai/blog/latent-sparse-attention-lsa-72-4x-full-attention-22-7x-sparse-10m-tokens-claimed-vs-verified-2026>, <https://nexforce.ai/en/blog/latent-sparse-attention-10m-token-context>
