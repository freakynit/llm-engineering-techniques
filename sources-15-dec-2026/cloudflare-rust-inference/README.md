# Cloudflare Infire: Rust LLM Inference Engine with RDMA Prefill/Decode Disaggregation

**Catalog file:** `techniques-15-dec-2026/cloudflare-rust-inference/README.md`
**Topic date:** 2026-12-15 (Cloudflare blog dated 2026-12-11)
**Primary source:** Sven Sauleau, *Open-sourcing Infire: Lessons from building an inference engine in Rust*, Cloudflare Blog, December 11, 2026
**Tweet under review:** <https://x.com/shubh6200/status/2132320021108175122>

---

## 1. Tweet claim vs. verified source

The tweet says:

> "Cloudflare built its own LLM inference engine in Rust. Here's what I found most interesting. They separated prefill and decode onto different GPU servers and used RDMA to transfer KV cache directly between GPU memory. Their benchmarks report up to 44% faster prefill than SGLang on one workload. The architecture and engineering tradeoffs are worth reading."

**Verification against Cloudflare's blog (primary source):**

| Tweet claim | Status in Cloudflare blog |
| --- | --- |
| Cloudflare built its own LLM inference engine in Rust | **Verified.** Infire is Cloudflare's Rust inference engine; announced/open-sourced Dec 11, 2026. |
| Separated prefill and decode onto different GPU servers | **Verified.** Three-server design: router (`infire-server-router`), prefill server (`infire-server --execution-mode=prefill`), decode server. Prefill and decode each run on **dedicated machines with 8× H200 GPUs**, prefill **TP4/PP2**, decode **TP8/PP1**. |
| RDMA to transfer KV cache directly between GPU memory | **Verified.** Uses **Mooncake Transfer Engine** (C++ library with Rust bindings) to move KV-cache pages GPU-to-GPU over RDMA without staging in CPU memory. Requires RDMA-capable NICs and a private network. |
| Benchmarks report up to 44% faster prefill than SGLang on one workload | **Mostly verified, with missing context:** blog reports up to **~44% faster prefill and ~14% faster decode** than **SGLang 0.5.18**, benchmarking **Kimi K2.7 Code** on 8× H200 machines in an isolated environment **similar to production**, "focusing on higher concurrency levels." The blog says "higher throughput on some workloads in our internal benchmarks," not universal superiority. |
| Worth reading / tradeoffs | **Verified.** Cloudflare explicitly says Infire is now **a generation behind** on newer models/features, is open-sourced as a **research reference implementation**, **not production-ready**, and it does **not currently plan to use it for new model deployments**. |

The tweet omits the most important caveats: Infire is a reference/research project, disaggregation currently supports **FP8 only**, there is **no application-layer authentication** in disaggregation, and Cloudflare does not plan to deploy it for new models.

---

## 2. Sources

1. Primary blog: <https://blog.cloudflare.com/open-sourcing-infire>
2. Code repository (Apache 2.0): <https://github.com/cloudflareresearch/infire> (README: <https://raw.githubusercontent.com/cloudflareresearch/infire/main/README.md>)
3. Tweet: <https://x.com/shubh6200/status/2132320021108175122>
4. Earlier Cloudflare Infire post ("Building the foundation for running extra-large language models", Apr 2026): <https://blog.cloudflare.com/high-performance-llms>
5. Cloudflare KV-cache exposure/remediation post (GLM-5.3, SGLang, Mooncake RDMA): <https://blog.cloudflare.com/kv-cache-exposure-remediation>
6. Mooncake: <https://github.com/kvcache-ai/Mooncake> and paper (FAST'25): Qin et al., *Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot*
7. SGLang disaggregated prefill/decode docs (comparison baseline): <https://docs.sglang.ai/>
8. Secondary coverage: <https://mlq.ai/news/cloudflare-open-sources-infire-its-rust-llm-inference-engine-with-rdma-disaggregated-prefilldecode>, <https://opentools.ai/news/cloudflare-infire-open-source-rust-inference-engine-kimi-benchmarks-how-to-run-guide>, <https://chipdispatch.com/articles/cloudflare-open-sources-infire-an-rdma-disaggregated-rust-inference-engine>

---

## 3. What Infire is

- Cloudflare introduced **Infire** in 2026 as its high-performance LLM inference engine, built to improve throughput per GPU and reduce GPU count needed for the same workload/latency.
- Motivation: AI demand growth and expensive GPUs. Related Cloudflare projects from the same effort: **Omni** (scheduling and colocating models), **Unweight** (weight memory use), and **Infire** (the engine itself).
- Written in **Rust** for type safety, memory safety, and control over batching, memory, and CUDA kernels; exposes a **Python API** (sync `infire.LLM.load(...).chat(...)` and a polling `generate()` API that advances Rust execution token-by-token). Repo README states Python **3.13+** for the bindings, server default port **3000**, supports **tensor and pipeline parallelism**, and accepts OpenAI-compatible chat/completion requests; no weights are included.
- Repo README states Infire **supports Llama 3.1, experimental Llama 4, and Kimi K2 text models**.
- Build prerequisites: Rust toolchain, NVIDIA driver, **CUDA toolkit ≥ 13.0**.
- Disaggregated PD in the repo requires the `disagg-pd` feature, Mooncake, RDMA, and a private network (<https://github.com/cloudflareresearch/infire/blob/main/docs/disagg-pd.md>).
- License: **Apache License 2.0** (per blog and repo README; repository `cloudflareresearch/infire`).
- Cloudflare's own positioning: **"a research project and should be considered a reference implementation rather than production-ready."** It was used for Workers AI's earlier Llama 3.1 8B deployment, but Cloudflare is **not** planning to use it for new model deployments. Repo README repeats: "It isn't production-ready, and it doesn't keep up with every new model or serving feature."

---

## 4. Mechanism and architecture

### 4.1 Models and engine features implemented

- **Llama 3.1-8B** (initial single-GPU support).
- **Llama 4 Scout** (MoE, one routed expert per token): first multi-GPU model in Infire, weights/computation distributed across GPUs. Workers AI served Llama 4 Scout on 4× H100, but the Workers AI deployment did **not** use Infire; later deprioritized as model aged.
- **Kimi K2.5** (early 2026):
  - MoE with multiple routed experts combined per token.
  - **Multi-head Latent Attention (MLA)**: caches a compact latent KV vector + positional key per token instead of full K/V vectors per KV head.
- **Kimi K2.7 Code**: architecture-compatible with K2.5, mostly weight-loading for support; main work was performance tuning.
- **Kernel tuning with AI agents:** Cloudflare guided AI agents alternating code edits and benchmark runs to tune GPU kernels.
- **Prefill pipeline parallelism:** interleaved requests so different GPU stages work concurrently.
- **Serving:** OpenAI-compatible HTTP chat completions; continuous batching/request scheduling (as described generally); paged KV cache preallocated at startup and registered for RDMA; sampling with seed supplied by router unless client provides it.

### 4.2 Benchmark setup and results (blog-reported)

- **Model:** Kimi K2.7 Code.
- **Hardware:** machines with **8× H200 GPUs each**, isolated environment similar to production.
- **Baseline:** **SGLang 0.5.18**.
- **Load focus:** higher concurrency levels.
- **Results:**
  - **Up to ~44% faster prefill** (prefill TPS vs. concurrency).
  - **Up to ~14% faster decode** (decode TPS vs. concurrency).
  - Because prefill is faster, **lower time to first token (TTFT)**.
- **Context/caveat:** These are Cloudflare internal benchmarks ("standard set of internal benchmarks"); exact prompts, concurrency points, sequence lengths, SLOs, and variance are not published in the blog. The claim is "up to" and "higher throughput on some workloads", not a generalized win over SGLang.

### 4.3 Prefill/Decode (PD) disaggregation design

**Why split:** prefill is usually compute-bound; decode is usually memory-bandwidth-bound. When colocated, prefill work delays decode steps and leaves GPU capacity unused. Splitting lets each phase be tuned, scaled independently for input-heavy vs. output-heavy traffic, and potentially run on different hardware. The blog notes Workers AI shifted production traffic to disaggregated serving and **p90 time per token fell roughly 3×** (general Workers AI result, not an Infire-specific benchmark).

**Infire's three-server setup:**

| Component | Role | Hardware/topology |
| --- | --- | --- |
| Router (`infire-server-router`) | Accepts OpenAI-compatible HTTP completion requests; coordinates transaction; generates request ID and optional sampling seed; forwards request to both prefill and decode servers; streams response from decode to client | Can run on any node |
| Prefill server (`infire-server --execution-mode=prefill`) | Tokenizes prompt, fills KV cache, samples first output token `y₀`, transfers KV pages over RDMA once decode provides destination info | Dedicated machine, **8× H200, TP4 / PP2** |
| Decode server | Tokenizes same input to compute required cache pages, posts destination info to prefill, receives KV over RDMA, emits `y₀`, continues generation from `y₁` | Dedicated machine, **8× H200, TP8 / PP1** |

**KV-cache transfer protocol and validation:**

1. Router sends request to both prefill and decode.
2. At startup, Infire **preallocates GPU KV-cache pages** and **registers them for RDMA** (zero-copy GPU-to-GPU path via Mooncake Transfer Engine; no CPU-memory staging).
3. Decode computes how many pages the prompt needs and sends destination info to prefill via:
   `PUT /prefills/<request-id>/destination` with:
   - `prompt_token_count`, `prefill_token_count`,
   - `prompt_token_digest` (SHA-256 of ordered token IDs),
   - KV-cache layout: `protocol_version`, `layout_version`, model architecture (`kimi_k2` in example), `cache_dtype` (`fp8_e4m3`), `tokens_per_page` (64), `layer_count` (61), `row_width` (576), `row_bytes` (576), `page_bytes` (2,248,704), `tensor_parallel_size` (8), `pipeline_parallel_size` (1),
   - Mooncake endpoint + per-rank page mapping (`logical_page`, `physical_page`, GPU address, `valid_tokens`).
4. Prefill verifies prompt token counts, token digest, and KV layout compatibility; transfers **only** KV cache for the prompt.
5. Prefill replies with transfer receipt containing `first_token` ID (`y₀`), `transferred_tokens`, `transferred_bytes`; releases its KV pages after successful transfer.
6. Decode emits `y₀` and generates subsequent tokens; if no destination arrives, prefill **retains completed cache up to 300 seconds** before releasing.

**KV volume and transfer example (Kimi K2.7 Code):**

- BF16 cache: **~4.50 GB for 8k prompt tokens**, **~144 GB for 256k tokens** across 8× H200.
- With eight independent **400 Gb/s InfiniBand** links fully utilized, theoretical transfer time: **11.2 ms** (8k) and **360 ms** (256k).
- Infire disaggregation **supports FP8 only**, halving those sizes/times (e.g., ~2.25 GB for 8k, ~72 GB for 256k, ideal ~5.6 ms / ~180 ms).
- The receipt example shows 2 transferred tokens = 17,989,632 bytes (2 pages across ranks), consistent with FP8 configuration.

**Networking / security:**

- Prefill and decode require **RDMA-capable network interfaces**.
- "Make sure to keep the prefill/decode servers on a private network; **Infire's disaggregation has no application-layer authentication.**"
- Mooncake is C++; Infire wrote **Rust bindings** and each server process advertises a Mooncake IP:port endpoint.

---

## 5. Reported results summary

| Metric | Value | Conditions | Source |
| --- | --- | --- | --- |
| Prefill throughput | up to **~44% faster** than SGLang 0.5.18 | Kimi K2.7 Code, 8× H200, higher concurrency, internal benchmark | Cloudflare blog |
| Decode throughput | up to **~14% faster** than SGLang 0.5.18 | same | Cloudflare blog |
| Workers AI production | p90 time/token fell **~3×** after shifting to disaggregated serving | Workers AI production (not Infire-specific) | Cloudflare blog |
| Theoretical KV transfer (BF16) | 11.2 ms @ 8k, 360 ms @ 256k | 8×400 Gb/s IB fully utilized, 8× H200 | Cloudflare blog |
| Theoretical KV transfer (FP8) | ~half those sizes/times (implied ~5.6 ms / ~180 ms) | Infire disaggregation supports FP8 only | Derived from blog |
| TTFT | lower than SGLang | consequence of faster prefill | Cloudflare blog |

No other independent benchmarks of Infire were found in the sources checked. The 44% figure is not a peer-reviewed or reproducible artifact from the blog; run the repo's benchmarks on your own model/GPU configuration to verify.

---

## 6. Hardware, software, and deployment requirements

- **GPUs:** NVIDIA H200 (8× per prefill server, 8× per decode server in documented setup); CUDA ≥ 13.0. Earlier Llama 4 Scout support targeted 4× H100; Llama 3.1 8B single GPU.
- **Topology examples:** prefill TP4/PP2, decode TP8/PP1; both pools need distinct topology/tuning.
- **Network:** RDMA-capable NICs, 400 Gb/s InfiniBand in sizing example; private network required (no app-layer auth in disaggregated mode).
- **KV/data transport:** Mooncake Transfer Engine via Rust bindings; GPU-memory RDMA registration; FP8 (`fp8_e4m3`) cache only in disaggregation; page size 64 tokens/layer 61/row width 576 for Kimi K2 family.
- **Runtime:** Rust toolchain, NVIDIA driver, CUDA toolkit ≥ 13.0, Python API bindings.
- **Supported engine models:** Llama 3.1-8B, Llama 4 Scout (partial/legacy), Kimi K2.5, Kimi K2.7 Code (as described); newer models such as Kimi K3.1 Pro are not supported yet and would require additional work.

---

## 7. Caveats and limitations

From Cloudflare's blog and code/design details:

1. **Reference implementation, not production-ready.** Cloudflare explicitly labels Infire a research project; it is a generation behind popular engines in newer model/feature support and Cloudflare does not plan to use it for new deployments.
2. **Maintenance burden.** Keeping a custom inference engine current with new model architectures/data types takes significant human effort and slows experimentation; Cloudflare cites Kimi K3.1 Pro (2.8T params, different attention, different weight/activation dtypes) as an example of ongoing support cost.
3. **Benchmark scope.** "Up to ~44% prefill / ~14% decode" over SGLang 0.5.18 on one model, one machine class, internal benchmark, higher concurrency; no public detailed methodology, error bars, or latency-SLO sweep in the blog. Not a blanket claim over SGLang/vLLM.
4. **Disaggregation is FP8-only.** BF16 disaggregation is not supported; that halves KV-cache precision (with potential accuracy implications, not evaluated in the blog).
5. **No application-layer authentication in disaggregation.** Must run on a private network; relevant security risk noted by Cloudflare itself. (Cloudflare also separately published an incident post about cross-request KV-cache exposure in a Workers AI GLM-5.3 model and remediation with SGLang: <https://blog.cloudflare.com/kv-cache-exposure-remediation> — context for why auth/isolation matters.)
6. **KV transfer is non-trivial.** Even at 400 Gb/s × 8, 256k-token BF16 cache takes ~360 ms ideal; real transfer times depend on network load, and transfer latency adds to end-to-end latency unless overlapped. FP8 halves it but still ~180 ms ideal at 256k.
7. **Cache retention and lifecycle:** prefill holds completed cache up to 300 s if destination doesn't arrive; stale/leaked cache pages are a resource consideration.
8. **No federated/speculative/etc. claims.** Infire's feature set is narrower than production engines; Cloudflare itself says newer serving features lag.
9. **Agent/benchmark caveat:** Cloudflare notes for many agent workloads, multiple model/tool calls hide model latency, so faster inference is not always the dominant user-experience lever.
10. **Repo not audited here.** The repository was not cloned/reviewed in this research; claims about implementation come from the blog and public repo metadata/search results.

---

## 8. Practical takeaways

- Infire is a clean, documented, Apache-2.0 **reference implementation** of RDMA-disaggregated PD serving in a memory-safe systems language with a direct GPU-to-GPU KV path (Mooncake Transfer Engine) and explicit layout/digest validation.
- Its design is a useful blueprint for building or evaluating disaggregated serving: separate router/prefill/decode processes, distinct TP/PP topologies per phase, preallocated+RDMA-registered paged KV cache, strict layout/digest checks, and no CPU staging.
- Do not treat "44% faster than SGLang" as a general result. It is a narrow internal benchmark on Kimi K2.7 Code with 8× H200 and FP8, reported as "up to" and "on some workloads," while Cloudflare itself is not deploying Infire going forward.
- The strongest verified architectural takeaway is operational: **PD disaggregation with RDMA KV transfer can improve latency stability** (Cloudflare reports ~3× lower p90 time/token at Workers AI scale using disaggregated serving overall), but it adds networking, security (no app-layer auth), FP8-only cache constraints, and engine-maintenance complexity.

---

## 9. Catalog relevance

Categories from the catalog taxonomy that fit this topic:

- **`inference-serving-kernels`** — primary fit. Rust inference engine, prefill/decode disaggregation, pipeline-parallel prefill, topology choices (TP/PP per phase), serving router, kernel tuning with agents, and serving benchmarks vs. SGLang.
- **`kv-cache-long-context`** — primary/secondary fit. Paged GPU KV cache, MLA compact latent KV cache, FP8 KV cache, preallocation/RDMA registration, GPU-to-GPU KV transfer, page layout/digest validation, cache retention, and long-context (256k) transfer sizing.
- **`architecture-moe`** — secondary fit. MoE model support (Llama 4 Scout single-expert routing vs. Kimi K2.5 multi-expert), MLA attention architecture specifics relevant to KV layout.
- **`evaluation-benchmarking`** — minor/adjacent fit. Internal prefill/decode throughput and TTFT comparisons vs. SGLang; caveats about benchmark scope. Not a benchmark-design paper.

Adjacent but not primary:

- **`distributed-training`** — only for general TP/PP/RDMA-collective mechanics; this is inference serving, not training-time distributed optimization.
- **`quantization-low-precision`** — Infire disaggregation uses FP8 KV cache (`fp8_e4m3`) and FP8 halving of transfer size, but low-precision quantization is not the paper's main lever.

Not applicable:

- `attention-sequence` (MLA is noted but no new attention algorithm),
- `training-optimization` (no training),
- `data-curation` (no data work),
- `rl-distillation-agents` (uses AI agents for kernel tuning, but not agent training/RL/distillation).

---

## 10. Bottom line

The tweet accurately describes the architecture (Rust engine, separate GPU servers for prefill/decode, RDMA GPU-to-GPU KV transfer via Mooncake) and the "up to 44% faster prefill vs. SGLang" number, but it omits crucial context: the 44% is one internal benchmark on Kimi K2.7 Code on 8× H200 at higher concurrency (with ~14% decode gain), disaggregation is FP8-only with no app-layer authentication, and Cloudflare positions Infire as a non-production reference implementation it does not plan to use for new model deployments. The most useful takeaway is the well-documented disaggregated serving design and its engineering/security tradeoffs, not a claim that Infire beats production engines generally.
