# RedRSI-Serve and FleetRSI: Agentic Self-Improvement for LLM Serving

**Catalog file:** `techniques-15-dec-2026/redrsi-serve/README.md`
**Topic date:** 2026-12-15 (papers/releases dated 2026-12-10/11; tweets dated 2026-12-14)
**Primary sources:**
- RedRSI Team (RAI Studio, Xiaohongshu), *RedRSI-Serve: A Trustworthy, High-Efficiency, and Self-Evolving Multi-Agent RSI System for Production LLM Serving*, arXiv:2612.18163v1, 11 Dec 2026
- Yifei Liu et al. (Xiaohongshu Inc., SJTU, PKU), *FleetRSI: Scaling Recursive Self-Improvement for LLM Serving via Agent-GPU Disaggregation*, arXiv:2612.16214v1, 10 Dec 2026
**Tweets under review:**
- <https://x.com/crazyMLguy/status/2132318489398685972> (RedRSI-Serve)
- <https://x.com/YuvrajInfer/status/2132342148540588166> (FleetRSI)

---

## 1. Important clarification: two different systems/papers

The task brief attributes **"55× more verified eval throughput and 35.9% faster than stock SGLang"** to RedRSI-Serve. Those numbers are actually from the **companion paper FleetRSI** (arXiv:2612.16214v1) and the YuvrajInfer tweet, not from RedRSI-Serve.

- **RedRSI-Serve** (arXiv:2612.18163, GitHub `redai-studio/RedRSI-Serve`): self-evolving multi-agent system + co-designed serving runtime. Headline results: up to **4.73× online serving speedup**, **4.46× batch throughput speedup**, **19.2× long-horizon from-scratch speedup** (3.0× human-expert throughput), **1.5×–3.9× (2.5× avg) active accelerator utilization**, **up to 5.8× faster convergence** than sequential loops, **100% crash-free** with lossless (byte-exact or calibrated noise-floor) fidelity.
- **FleetRSI** (arXiv:2612.16214): disaggregated RSI system separating GPU-free agent exploration from a shared GPU pool. Headline results: **up to 86% GPU pool occupancy**, **up to 55× verified evaluation throughput** (scaling to 128 agents/64 GPUs), **1.58× faster** to target throughput than statically bound multi-agent RSI, and **35.9% faster than stock SGLang within one hour** (287.5 vs 211.5 tok/s/GPU on Qwen3.8-27B/H20).

### 1.1 Tweet claims vs. verified sources

**Tweet @crazyMLguy (RedRSI-Serve):**

| Tweet claim | Verification in RedRSI-Serve paper/repo |
| --- | --- |
| Chinese researchers built AI agents that automatically optimize LLM inference | **Verified.** RedRSI Team, RAI Studio (Xiaohongshu); LLM agents optimize kernels, graphs/speculative decoding, scheduling, collectives, and model layers. |
| Xiaohongshu open-sourced RedRSI-Serve, a self-improving multi-agent system that experiments with inference configurations, kernels and deployment strategies | **Verified.** Apache-2.0 GitHub repo `redai-studio/RedRSI-Serve`; dual-loop multi-agent workflow (inner dynamic agent selection, outer meta-evolution + hardware-scoped experience memory). |
| Up to 4.73× higher inference throughput | **Verified in paper Table 3**, with caveats: controlled online serving on 8× H800 Qwen-27B on SGLang v0.5.22, 5-hour matched budget, 1069.6 → 5059.3 tok/s; not universal (other scenarios 1.27×–2.69×; vLLM H800 only 1.31×). |
| Nearly 90% less optimization and validation time | **Verified as claim** "cutting per-trial verification latency by up to 90%" / "nearly two orders of magnitude" startup+graph-warmup collapse; details are in figures/tables, not a single universal percentage. |
| 3× the human-expert serving capacity on Huawei Ascend 950DT | **Verified with scope:** long-horizon 16× Ascend 950DT Qwen-VL multimodal 12P:4D disaggregated deployment: 0.50 → 9.60 QPS (19.2× total; 3.0× vs 3.20 QPS human expert baseline), 23 accepted milestones, ~40K avg input tokens, full vision resolution, >2,000 eval prompts, under four latency SLOs. |
| Supports vLLM, SGLang and vLLM-Ascend | **Verified.** Three open-source base engines. |

**Tweet @YuvrajInfer (FleetRSI):**

| Tweet claim | Verification in FleetRSI paper |
| --- | --- |
| 55× more verified evaluation throughput and 35.9% faster than stock SGLang in one hour | **Verified as reported in paper.** 55.0× verified eval throughput vs 1A/8G baseline (247.5 vs 4.5 evals/h at 64 GPUs, 128 agents/40-minute aligned window); 35.9% faster than stock SGLang v0.5.17 (287.5 vs 211.5 tok/s/GPU) within one hour, 128 agents/64 GPUs. Note: the 55× is relative to a single-agent 8-GPU baseline, not to SGLang; 35.9% is a one-hour optimization result on Qwen3.8-27B/H20. |
| Separates agent exploration from GPU execution | **Verified.** Three-layer disaggregated RSI: GPU-free Agent Exploration Layer, Orchestration Layer, GPU Resource Layer. |
| Speculatively validates queued candidates along gain-ranked, load-adaptive prefix chain | **Verified.** §3.3 speculative trunk integration; window `W = max(1, min(G_free, W_max))`, predecessor-gated, cooperative cancellation of dependent suffixes. |
| Models GPU groups as stateful entities with affinity batching | **Verified.** §3.4 resident engine reuse + affinity batching + lazy migration. |
| On production workloads scaling to 128 agents and 64 GPUs: up to 86% GPU pool occupancy | **Verified with scope.** 86.1% peak lease occupancy during agent scaling on 8 GPUs; 128 agents/64 GPUs sustained 49.0% mean / 100% during parallel waves; up to 86% is peak. |
| Reaches target serving throughput 1.58× faster than statically bound multi-agent RSI | **Verified.** 22.3 min vs 35.2 min to common 285 tok/s/GPU target. |
| Beats stock SGLang by 35.9% within one hour | **Verified as reported.** 287.5 tok/s/GPU vs 211.5 stock SGLang (and 226.9 SGLang+MTP), 8× H20 × 8 nodes, BF16 Qwen3.8-27B. |

---

## 2. Sources

**RedRSI-Serve:**
1. Paper HTML: <https://arxiv.org/html/2612.18163v1>
2. Paper PDF: <https://arxiv.org/pdf/2612.18163>
3. Paper abs: <https://arxiv.org/abs/2612.18163>
4. GitHub repo: <https://github.com/redai-studio/RedRSI-Serve>
5. Repo README: <https://raw.githubusercontent.com/redai-studio/RedRSI-Serve/main/README.md>
6. Technical report summary: <https://raw.githubusercontent.com/redai-studio/RedRSI-Serve/main/docs/technical_report/README.md>
7. Tweet: <https://x.com/crazyMLguy/status/2132318489398685972>
8. Secondary coverage: <https://baike.baidu.com/en/item/RedRSI-Serve/8527290>, <https://x.com/Chinazhidx/status/2131339750715859271>, <https://m.163.com/dy/article/LDTH4QKV0519D45U.html>

**FleetRSI:**
9. Paper HTML: <https://arxiv.org/html/2612.16214v1> (also <https://arxiv.org/html/2612.16214>)
10. Paper abs: <https://arxiv.org/abs/2612.16214>
11. Tweet: <https://x.com/YuvrajInfer/status/2132342148540588166>
12. Related upstream system RSInfer: arXiv:2612.05815 (cited by FleetRSI)

**Related comparison:**
13. Cloudflare Infire (separate disaggregated serving system): <https://blog.cloudflare.com/open-sourcing-infire>

---

## 3. RedRSI-Serve: what it is and how it works

### 3.1 Problem framing

Production LLM serving must adapt across heterogeneous accelerators (NVIDIA GPU, Huawei Ascend NPU), model families (dense/linear-attention MoE, multimodal VLMs, large sparse MoE), and workload regimes (latency-sensitive online serving vs high-concurrency batch). Bottlenecks span operator kernels, graph capture/speculative decoding, continuous batching, KV-cache management, and collective communication. Manual cross-layer tuning takes weeks.

RedRSI-Serve extends **Infra RSI** (infrastructure recursive self-improvement): LLM coding agents autonomously propose, verify, and retain serving-engine improvements without modifying pretrained model weights.

Four bottlenecks in existing RSI workflows that RedRSI-Serve targets:

1. **Uncontrolled agent edits:** free-form agents may crash engines, tamper with benchmark harnesses, or silently degrade numerics.
2. **Mutual agent–accelerator waiting bubbles:** single-agent loops serialize CPU reasoning/code synthesis with GPU trials, leaving cluster idle.
3. **Black-box cold restarts:** tearing down distributed workers and reloading multi-hundred-GB checkpoints per trial costs minutes.
4. **Static workflow rigidity:** fixed agent roles keep spending budget on saturated layers after bottlenecks shift.

### 3.2 Dual-evolving multi-agent workflow

**Inner loop (online selection/reallocation):**
- Concurrent domain-specialized solver agents (powered by DeepSeek in evaluation) run domain workflows in parallel on CPU:
  - Operator/kernel agent: hotspot profiling, CUDA/Triton kernel synthesis, async compile with numerical Δp screening, Tier-2 hot-swap evaluation.
  - Graph & speculative decoding agent.
  - Scheduling agent: queue/KV occupancy, batching policies, parallel topologies; Tier-1 live refresh or Tier-3 cached reboot.
  - Model-layer and collective-communication agents.
- Workflow controller tracks profiler attribution shares and rolling acceptance rates. When a domain's runtime share shrinks or vendor-locked paths yield zero gain, it prunes that agent stream and blacklists uninvoked symbols; when collectives/graph replay/scheduler contention rise, it spawns specialist agents for the new bottleneck.

**Outer loop (meta-evolution across runs):**
- Frontier auditor models (Gemini/Codex in the paper's setup) analyze multi-agent trajectories (stage latency, token use, tool-call patterns, acceptance rates).
- Evolve active agent selection, per-agent stage ordering, AST context injectors, and screening gates. Candidates are benchmarked from frozen starting points under strict monotonic Pareto rollback; only configurations advancing speedup/token cost/wall-clock Pareto frontier are promoted (`W0 → Wn`); regressions revert.
- **Hardware-scoped experience memory:** distill atomic, single-cause rules with explicit prerequisites (e.g., "large prefill chunks gated on prior data-parallel KV-memory relief") and hardware sign-reversal observations, indexed in Markdown KB by (accelerator, base engine, model family, workload), retrieved on demand to avoid cross-platform negative transfer.

### 3.3 Co-designed trustworthy runtime

**A. Zero-trust modification boundary + end-to-end lossless gate**
- **Editable Engine Zone:** only (1) operator kernels, (2) execution graphs/speculative decoding logic, (3) batching/scheduling policies, (4) distributed parallelism/collective configuration.
- **Read-Only Anchor:** frozen model checkpoints, benchmark traffic harness/timers, external API/decoding length contracts, golden reference outputs. Patches touching these or inserting early-exit shortcuts rejected on CPU at zero GPU cost.
- Background CPU workers overlap sandbox checks and JIT compilation for candidate `k+1` behind GPU evaluation of candidate `k`.
- **Two-level end-to-end fidelity gate** (after flushing prefix caches and freezing greedy temperature=0 golden outputs over long-context/multi-turn/multimodal prompts; hardware concurrency noise floor self-calibrated from single-request vs batched teacher-forced log-probs):
  1. **Strict byte-exact fast path:** generated token IDs and UTF-8 bytes must match golden reference exactly; required for host/scheduler/cache-control edits (`Δp̄ = 0`).
  2. **Teacher-forced distribution alignment:** for low-precision kernels/static graphs/parallel reductions where FP non-associativity can flip near-ties, compare candidate teacher-forced log-probs at every frozen reference token; require mean and P95 token-prob shift plus reference-weighted log-likelihood divergence within pre-calibrated same-binary concurrency floor (`Δp̄ ≤ ε_cal`). Violation triggers atomic rollback before full traffic sweeps.

**B. Multi-agent verification scheduling**
- Duration-aware **Shortest-Job-First (SJF) with linear aging**: estimates verification duration from AST modification scope; prioritizes fast Tier-1 (~1 s) and Tier-2 (~10 s) hot evaluations ahead of heavy Tier-3 (~30 s) topology reboots; aging prevents starvation of heavy tasks.
- Concurrent specialist agents think continuously while peers benchmark on shared cluster.

**C. RSI-adapted serving engine (three-tier hot-swap + resident cache)**
- Targeted secondary development atop **SGLang** (ZMQ control hooks), **vLLM**, and **vLLM-Ascend** (collective worker RPC extensions) with dynamic AST symbol rebinding, selective graph recapture, C-speed invocation counters.
- Automated AST scope router maps candidate to lightest safe tier:
  - **Tier-1 Policy Live Refresh (~1 s, zero restart):** runtime scheduling knobs (batch token budgets, prefill chunks, admission thresholds, routing policies) outside captured graphs update live in worker memory.
  - **Tier-2 Code & Graph Swap (~10 s, zero restart):** kernels, attention backends, speculative verification logic, model-layer methods broadcast across ranks and atomically rebound in place; selectively recapture affected graphs while preserving resident weights and KV pools.
  - **Tier-3 Cached Topology Reboot (~30 s, zero disk I/O):** structural TP/DP/EP, memory partition, draft-model mounting, or fault recovery triggers worker reboot; workers reattach to persistent shared-memory resident weight tensors via zero-copy IPC handles and compiled graphs/kernel binaries in <1 s.
- Invocation counters abort uninvoked dead-branch edits after golden fidelity probe.
- Closing note: per-trial verification latency cut up to **90%**; startup+graph warmup collapsed by nearly two orders of magnitude; end-to-end trial wall-clock compressed nearly **8×**; avg per-trial engine occupation reduced well below cold restart.

**Repository implementation (from README/technical report map):** ~ Python ≥3.9 standard-library-only control plane, scheduler, TUI, Web Observatory (port 8899); hot-swap runtime patches for SGLang/vLLM/vLLM-Ascend; 8 per-scenario lossless optimized engine release packages; no third-party pip dependencies for control plane; Apache-2.0. CLI: `./redrsi-serve doctor` → `./redrsi-serve start --model ...`; `evolve` runs outer-loop trajectory audit/knowledge-base distillation.

---

## 4. RedRSI-Serve: evaluation hardware, models, baselines

**Clusters (paper Table 2):**

| Cluster | Accelerators | Memory/device | Interconnect | Base engine | Models evaluated |
| --- | --- | --- | --- | --- | --- |
| GPU-HM | 8× High-Memory GPU | High-cap HBM | High-BW fabric | SGLang | DS-V4.1 (685B), Qwen-Next |
| Hopper-H800 | 8× NVIDIA H800 | 80 GB HBM3 | NVSwitch | SGLang, vLLM | Qwen-27B, Qwen-Next, Qwen-Flash |
| Ascend-910C | 16× Ascend 910C | 64 GB HBM | HCCS mesh | vLLM-Ascend | DS-V4.1 (685B) |
| Ascend-950DT | 16× Ascend 950DT | 96 GB HBM | 4-node HCCS | vLLM-Ascend | Qwen-VL |
| Hopper-H20-8x | 8× NVIDIA H20 | 141 GB HBM3e | NVSwitch | SGLang | DS-V4.1 (685B) |
| Hopper-H20-4x | 4× NVIDIA H20 | 141 GB HBM3e | NVSwitch | SGLang | Hy4-Flash |

- **Precision:** GPU clusters serve FP8 checkpoints; Ascend NPUs run W4A8/W8A8 mixed-precision weights with BF16 attention/LM heads.
- **Models:** hybrid Gated DeltaNet (GDN) linear-attention MoE (`Qwen-27B`, `Qwen-Next`, `Qwen-Flash`), multimodal VLM `Qwen-VL`, large sparse MoE with mHC `DS-V4.1` (685B), compact sparse MoE `Hy4-Flash`.
- **Base engines:** SGLang (v0.5.22 mostly), vLLM (v0.34.0), vLLM-Ascend (v0.32.0rc1 / v0.8.5rc1 / v0.34.0rc1 depending on scenario).
- **Controlled baselines:** all agentic arms driven by identical frozen DeepSeek inner solver from identical unmodified out-of-the-box engine baseline (1.00×), no access to RedRSI hot-swap hooks/resident caches for baselines:
  - **Direct-Goal:** free-action coding agent with raw source files and black-box cold-restart evals.
  - **Sequential:** single-agent structured loop with cold-restart evaluations under same fidelity gate.
  - **Human Expert** reference on deployments where manual tuning exists.
- **Metrics:** verified lossless throughput (tok/s), P50 end-to-end latency, active accelerator evaluation duty cycle, E2E fidelity (`Δp̄`), trials per budget, speedup vs baseline.

---

## 5. RedRSI-Serve: reported results

### 5.1 Controlled online serving (Table 3, matched wall-clock up to 5 h)

| Cluster / Model / Base engine | Method | Base tok/s | Optimized tok/s | Speedup | P50 latency (s) | Trials | Dev. Busy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8× H800, Qwen-27B, SGLang v0.5.22 | Direct-Goal | 1083.4 | 1083.4 | 1.00× | 19.65 | 3 | 4.6% |
| | Sequential | 1078.1 | 4150.7 | 3.85× | 11.45 | 9 | 24.8% |
| | **RedRSI-Serve** | 1069.6 | **5059.3** | **4.73×** | **4.86** | **36** | **38.8%** |
| 8× H800, Qwen-27B, vLLM v0.34.0 | Direct-Goal | 1002.9 | 1002.9 | 1.00× | 11.35 | 1 | 0.0% |
| | Sequential | 1003.0 | 1003.0 | 1.00× | 11.33 | 10 | 4.4% |
| | **RedRSI-Serve** | 991.1 | **1294.7** | **1.31×** | 8.04 | 30 | 17.1% |
| 16× Ascend 910C, DS-V4.1, vLLM-Ascend | Direct-Goal | 78.9 | 78.9 | 1.00× | 49.80 | 3 | 2.1% |
| | Sequential | 76.9 | 168.2 | 2.19× | 27.30 | 11 | 17.1% |
| | **RedRSI-Serve** | 85.1 | **228.8** | **2.69×** | 27.08 | 59 | 46.8% |
| 8× H800, Qwen-Next, SGLang v0.5.22 | Direct-Goal | 1454.1 | 1919.1 | 1.32× | 4.27 | 3 | 6.0% |
| | Sequential | 1444.0 | 2516.2 | 1.74× | 2.97 | 13 | 31.7% |
| | **RedRSI-Serve** | 1436.6 | **2742.9** | **1.91×** | 2.84 | 96 | 96.3% |
| 4× H20, Hy4-Flash, SGLang v0.5.22 | Direct-Goal | 718.1 | 718.1 | 1.00× | 16.92 | 1 | 0.0% |
| | Sequential | 718.1 | 826.0 | 1.15× | 13.45 | 10 | 21.4% |
| | **RedRSI-Serve** | 717.8 | **949.2** | **1.32×** | 11.52 | 64 | 31.5% |
| 8× H20, DS-V4.1, SGLang v0.5.22 | Direct-Goal | 710.6 | 710.6 | 1.00× | 16.40 | 3 | 4.8% |
| | Sequential | 710.6 | 724.3 | 1.02× | 15.88 | 9 | 22.8% |
| | **RedRSI-Serve** | 709.5 | **898.6** | **1.27×** | 11.62 | 84 | 70.3% |

Notes from paper: Direct-Goal stalls on distributed NPU/vLLM deployments and stays flat 75–110 min on single-node GPUs; Sequential captures early gains but exhausts budget on compute-bound H20 deployments. RedRSI-Serve compounds data-parallel attention + multi-step speculative verification + custom sparse-attention indexers in best cases.

### 5.2 High-concurrency batch throughput (Table 4)

| Cluster | Model | Base engine | Base tok/s | Optimized tok/s | Speedup | Dev. Busy | E2E fidelity Δp̄ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16× Ascend 910C | DS-V4.1 | vLLM-Ascend | 96.3 | **429.7** | **4.46×** | 45.0% | 0.0149 (Pass within calibrated floor) |
| 8× GPU-HM | DS-V4.1 | SGLang | 1125.9 | **4605.9** | **4.10×** | 68.4% | 0.0000 (byte-exact) |
| 8× NVIDIA H20 | DS-V4.1 | SGLang | 504.3 | **1026.1** | **2.03×** | 61.2% | 0.0000 |
| 8× NVIDIA H800 | Qwen-Next | SGLang | 1245.0 | **2229.6** | **1.79×** | 49.0% | 0.0000 |
| 16× Ascend 950DT | Qwen-VL | vLLM-Ascend | 1612.1 | **2353.4** | **1.46×** | 62.9% | 0.0000 |
| 4× NVIDIA H20 | Hy4-Flash | SGLang | 594.9 | **854.4** | **1.44×** | 37.2% | 0.0000 |

### 5.3 Long-horizon from-scratch optimization on Ascend 950DT

- Setup: 16× Ascend 950DT, Qwen-VL multimodal agent serving, ~40K average input tokens, full native vision resolution with zero token pruning, >2,000 evaluation prompts, all four strict latency SLOs, 4-node **12P:4D prefill–decode disaggregated** cluster.
- Trajectory: **0.50 → 9.60 QPS** across 5 stages and 23 accepted lossless milestones (paper says "160 rounds" in README note; Figure 13 caption says 23 accepted milestones; main text mentions strictly non-decreasing frontiers across 160–476 rounds).
- Result: **19.2× vs initial bring-up**, **3.0× vs human-expert baseline (3.20 QPS)**.
- Reported enabling changes: asymmetric 12P:4D PD disaggregation, multi-replica TP×DP×EP sharding, eliminating sequence-parallel activation copies and multi-megabyte ZMQ multimodal IPC serialization, two-request prefill co-batching, in-place 2D Triton hyper-connection kernels, fused gated norms, host DDR5 shared ViT embedding caching, anti-interference deep-turn routing.
- GPU long-horizon examples: 476-round kernel/topology co-evolution on 8× GPU-HM DS-V4.1; 200-round multi-turn multimodal agent serving on 8× H800 Qwen-Flash.

### 5.4 Efficiency/containment claims

- Active accelerator utilization +1.5×–3.9× (2.5× average) vs sequential; up to 5.8× faster convergence.
- 100% crash-free completion; pre-GPU sandbox checks filter ~half of invalid/out-of-bounds edits at zero accelerator cost; transactional rollback contains remaining faults.
- Per-trial verification latency cut up to 90%; trial wall-clock ~8× shorter; startup+graph-warmup overhead reduced nearly two orders of magnitude.
- Outer meta-evolution and knowledge base ablations reduce token cost and wall-clock time; exact per-experiment numbers are in figures/tables rather than summarized here.

---

## 6. FleetRSI: what it is and how it works

FleetRSI addresses scaling the RSI optimization loop itself. It is the companion predecessor/adjacent paper from Xiaohongshu/SJTU/PKU (some shared authors, e.g., Yifei Liu, Junyi Chen, Weihang Chen, Juntong Wu) and is the source of the 55× and 35.9% numbers in the tweet. RedRSI-Serve and FleetRSI are separate systems; FleetRSI builds on **RSInfer** (hot-swappable serving engine) and modified SGLang, while RedRSI-Serve builds on SGLang/vLLM/vLLM-Ascend with its own runtime.

### 6.1 Problem/motivation

Serial RSI loops (e.g., ADRS, AutoKernel, EvoEngineer) take 41.6–54.5 hours per deployment in representative runs W1–W4; parallel agents with statically pinned GPUs leave GPUs idle during LLM reasoning/code synthesis (average GPU utilization **4.1%** on W4); stateless FaaS/container pools force engine cold restarts (66%–86% of measurement window on W1–W3; one engine load 340 s on W2; even with hot-swapping, cold restarts 38.5% of median eval time on 27B model).

### 6.2 Architecture: disaggregated RSI

Three layers:
1. **Agent Exploration Layer (GPU-free):** macro planning + concurrent code/config search in private git worktrees pinned to trunk snapshots.
2. **Orchestration Layer:** control plane persisting trunk revisions, merge queue, GPU-UUID/port ownership in local SQLite (WAL); lease scheduling/priority/liveness.
3. **GPU Resource Layer:** physical multi-node accelerators exposed via short-lived declarative **testbed leases** (execution mode `engine` or `bare_gpu`, GPU count/topology, engine commit, launch config, workload, timeout). `analyze`, `implement`, `decide` and CPU-only parts of `profile`/`validate`/`measure` happen outside GPU leases.

Three mechanisms:

- **C1 Decoupled trunk-level planning + snapshot-pinned optimization:** planner runs once per trunk update interval (configured commit count/time), emits orthogonal macro directions/weights/perspectives based on trunk profile + KB + outcome summaries; orchestrator deterministically maps idle agent slots to directions between planning passes; workers pin baseline worktree and consult sibling-claim summaries (files/config keys claimed) to avoid overlapping edits. Bounded local rounds per task; winners enter merge queue.
- **C2 Speculative trunk integration:** CPU pre-check for three-way patch conflicts, semantic config-key clashes, no-op deltas; conflicting-but-individually-applicable candidates fork parallel branches and pick winner by measured perf. Non-conflicting leading candidates `C1..CW` form cumulative prefix chains `P0=T`, `Pk=P{k-1}+Ck`; prefixes dispatched concurrently on isolated leased GPU groups; each prefix is **gated strictly against its immediate predecessor** `P{k-1}` (must be monotonic; throughput increase or latency decrease; near-noise-band differences trigger paired in-place verification on same GPU group). Failed link → cooperative cancellation of dependent suffixes, reclaim devices, re-stage remaining eligible candidates on updated trunk; conflicting/regressing-but-correct candidates enter bounded async repair restricted to touched files, with retry cap. Ordering by normalized local gain; window `W = max(1, min(G_free, W_max))` adapts to free GPUs.
- **C3 Stateful resident engine reuse + affinity batching:** each physical GPU group tracked as bare devices or resident hot-swappable engine pinned to deployment fingerprint (code baseline, launch config, loaded weights). Hot-swap boundary: source edits/mutable config passing pre-check update in place preserving weights. Cold boundary: GPU count, parallel topology, process-start env changes force teardown/rebuild. Scheduler classifies pending leases by mode/fingerprint within bounded lookahead and batches compatible serving tests onto matching resident engines. Lazy migration: new trunk revision doesn't restart fleet; resident groups migrate in place when an arriving lease requests compatible revision. Trunk validation has highest queue priority. Isolation: exclusive GPU-group/port ownership per lease, drain request queues, flush prefix caches, audit post-run transitions, rollback to clean baseline, quarantine faulty groups; **assumes agents are non-malicious** (buggy/crashing edits possible) and targets single-user controlled clusters, not untrusted multi-tenant.

### 6.3 Implementation and testbed

- ~**39K lines of Python across 57 modules**; targets RSInfer natively and SGLang with minimal hot-swap modifications; multi-node clusters.
- Coding agents assisted implementation/testing under human review; architecture/mechanisms/evaluation designed and verified by authors.
- Testbed: **8-node cluster, each with 8× 96 GB NVIDIA H20 GPUs = 64 GPUs total**.
- Model/workload: **BF16 Qwen3.8-27B** (51.75 GiB weights), Stage-0 baseline **221.5 tok/s/GPU**; formal benchmark 64 concurrent requests of 1,536 input + 192 output tokens, deterministic seed.
- Golden gate before admission: **4 × 48-request exact greedy token-ID and text** parity with zero runtime errors.
- External baselines: stock **SGLang v0.5.17** 211.5 tok/s/GPU and SGLang+MTP 226.9 tok/s/GPU.
- Agentic baselines/ablations: Static Multi-Agent (8A/64G, 8 independent single-loop agents pinned to dedicated 8-GPU nodes), Single-Agent Native (1A/8G serial loop on one node); ablations Centralized Dispatch, Serial FIFO Integration, Cold-Start + FIFO.

### 6.4 FleetRSI reported results

- **One-hour end-to-end (128 agents, 64 GPUs, RSInfer):** verified trunk throughput reaches **287.5 tok/s/GPU** in 1 hour — **+29.8% vs Stage-0**, **+35.9% vs stock SGLang** (211.5), **+26.7% vs SGLang+MTP** (226.9).
- **Convergence to 285 tok/s/GPU:** **22.3 min** vs **35.2 min** for fastest static multi-agent worker = **1.58× wall-clock speedup** (saves 12.9 min). Static isolation had wide variance: best worker 286.8 tok/s/GPU, three nodes ≤234.3, one node hit target at 37.9 min; 8-node mean 265.8. Single-Agent Native reached 234.0 after 1 hour, 2.69× lag, plateau 234.5 even at 123.7 min.
- **Verified evaluations in hour:** **204** vs 58 combined across eight static nodes (**3.5×**) and 6 for Single-Agent Native (**34.0×**).
- **GPU lease occupancy in hour:** mean **49.0%**, up to **100%** during parallel waves, vs 5.8% Static and 5.4% Single-Agent Native (8.4×/9.0×).
- **Agent scaling on fixed 8 GPUs (40 min, 1→16 agents):** verified throughput 4.5 → 30.0 (8 agents) → **49.5 evals/h (16 agents)** = **11.0×** with no extra hardware; lease occupancy 10.0% → 81.4% (peak 86.1%); mean GPU busy 3.0% → 25.2% (8.4×). Median GPU queue wait <0.1 s through 8 agents; 30.0 s at 16 agents (saturated).
- **Joint GPU+agent scaling (2 agents/GPU, 40 min):** 8→16→64 GPUs gives **49.5 → 67.5 → 247.5 evals/h** = 5.0× over single-node and **55.0× over 1A/8G**; cumulative evals 33/45/165 vs 3. (This is the source of the "55× more verified evaluation throughput" tweet claim: relative to the single-agent 8-GPU baseline.)
- **Control plane overhead:** SHA-256 single-flight config dedup eliminates 18.8% duplicates at 8 agents, 24.1% at 16, 42.7% at 32, 49.7% at 128; coordinator CPU 1.8% → 34.1% mean / 37.6% peak at 128 agents, 543 MiB RSS, zero rate-limit errors; **99.6% resident weight reuse**.
- **Trunk planning ablation (32 agents, 16 GPUs, 30 min):** 90% workers ramping in 87.7 s and 32 active steady workers vs Centralized Dispatch 5.9 active (5.5× lower); GPU occupancy 67.5% vs 14.7% (4.6×); 40 vs 6 verified evals = 6.7×; mean VRAM residency 83.7% vs 40.4%; hardware GPU busy 22.4% vs 4.3%; coordinator CPU 8.0% vs 20.2%.
- **Speculative integration ablation (W_max=16, live width 10; 128 agents, 64 GPUs, 1 h vs Serial FIFO):** Serial FIFO queue climbs to 117 items, avg 106.3 over 30–60 min, 116 unresolved at 1 h, median wait 44.0 min (tail 50.0 min); occupancy 21.2% then 10.5% vs FleetRSI 34.6%/32.7%; FleetRSI resolves 76 vs 24 integration candidates/h (3.2×), publishes 21 vs 11 upgrades (1.9×). Speculation cost: accepted prefix validations 4.53% and final rejections 1.41% of 83,113 leased GPU-seconds; cancelled suffixes/retests 877 GPU-seconds = 1.06% cluster time.
- **Affinity/resident reuse ablation (64 agents, 32 GPUs, 30 min, Triton/CUDA operator patches):** warm-hit median engine switch latency **30.7 s vs 112.1 s** (3.65× lower; eliminates 81.4 s of 107.8 s cold start/teardown, preserves 100% GPU-resident weights); steady window 12–30 min: 73.7% evaluations land on warm engines at 30.9 s vs 111.7 s cold-FIFO; cold fallbacks ~104 s. VRAM 71.8% ± 5.1% vs 43.3% ± 13.8% sawtooth (2.7× lower volatility). Warm leases finish 261.5 s vs 291.4 s median; 106 vs 103 verified operator evals in 30 min, 253 vs 240 evals/h steady state; eliminates 38.5% cold-restart tax.

### 6.5 FleetRSI results summary

| Claim in tweet | Paper value | Caveat |
| --- | --- | --- |
| 55× verified eval throughput | 55.0× over 1A/8G baseline (49.5→247.5 evals/h at 64 GPUs, or 4.5 baseline vs 247.5; paper says 247.5 vs 4.5 = 55×) | Relative to single-agent 8-GPU baseline; 5.0× over own 8-GPU FleetRSI pool |
| 35.9% faster than stock SGLang in one hour | 287.5 vs 211.5 tok/s/GPU (+35.9%) within 1 h | BF16 Qwen3.8-27B on 8×8 H20, 128 agents, RSInfer, 64 concurrent reqs of 1536 in/192 out; stock SGLang v0.5.17 |
| Up to 86% GPU pool occupancy | Peak 86.1% during agent scaling on 8 GPUs; 49% mean over 1 h at 64 GPUs/128 agents; 100% during waves | Peak vs mean |
| 1.58× faster than static multi-agent RSI | 22.3 vs 35.2 min to 285 tok/s/GPU | One-hour run on 64 H20s |

---

## 7. Caveats and limitations

### RedRSI-Serve

1. **Benchmark context limits generalization.** The 4.73× headline is specific to 8× H800 Qwen-27B SGLang in a 5-hour matched budget; other controlled results range from 1.27× to 2.69×, and on 8× H800 vLLM the gain is only 1.31×. It is not "up to 4.73× on any stack."
2. **Fidelity ≠ universal quality guarantee.** The gate enforces byte-exact outputs for host/scheduler edits and teacher-forced shift within a calibrated hardware noise floor for low-precision kernels/NPU reductions. Some NPU results allow `Δp̄` up to 0.0057 intermediate commits and 0.0149 on 16× Ascend 910C final promoted engine; these are calibrated "lossless within noise floor" rather than bit-exact. For the 950DT long-horizon run, paper reports >2,000 evaluation prompts with lossless task accuracy under four latency SLOs.
3. **Human-expert baseline details.** 3.0× vs human-expert throughput uses a cited human expert baseline of 3.20 QPS on a specific 16× Ascend 950DT Qwen-VL 12P:4D deployment, ~40K context, full vision resolution; results depend heavily on that baseline and workload.
4. **Agent/LLM dependencies.** Inner solver is DeepSeek; outer auditors are Gemini/Codex. Results are tied to those models' capabilities/costs; the paper does not report dollar API costs in the summary sections reviewed. The OpenEvolve/RSI cost side (tokens, API spend) matters in practice.
5. **Evaluation uses a single-user controlled cluster.** Sandbox is write-ACL/controller-level, not container/VM isolation; untrusted multi-tenant use requires stronger isolation (FleetRSI paper makes this explicit for its own lease isolation; RedRSI paper describes engine-only write sandbox and rollback).
6. **Some numbers are from figures/appendices** (e.g., "nearly 90% less verification time", Pareto token/wall-clock gains) and could not all be independently recomputed from the text extraction; the repo claims reproduce with release packages and scripts (`run_3way_ablation.py`, `verify_lossless.py`), but that was not run here.
7. **Long-horizon 950DT result is a different benchmark than the controlled 3-way ablations.** README notes the report's 19.2× is on a 4-node 12P:4D disaggregated cluster with ~40K avg context, while `run_3way_ablation.py` runs a single-pool synthetic long-context benchmark for functional/throughput verification. Do not conflate the two.
8. **Hardware coverage is vendor-specific:** NVIDIA H800/H20/GPU-HM and Huawei Ascend 910C/950DT; results may not transfer to other accelerators (B200/H100/MI300X/etc.) or models.

### FleetRSI

1. **Narrow evaluation setup:** one 8-node cluster of 8× H20 (64 GPUs), one BF16 Qwen3.8-27B model, one fixed benchmark (64 concurrent requests, 1536 input/192 output), RSInfer as default engine with minimally modified SGLang hot-swap. Generalization to larger models/multi-hundred-billion parameters is discussed as future motivation (cold restart tax "prohibitive" there) but not experimentally shown.
2. **"55×" is relative to a weak baseline:** 1A/8G single-agent setup, not a strong production baseline. Against its own 8-GPU FleetRSI pool it's 5×; against static 8-agent 64-GPU it's 3.5× (204 vs 58).
3. **35.9% improvement** is vs stock SGLang v0.5.17 at one hour on one model/workload; SGLang+MTP narrows it to +26.7%; not a permanent/general serving speedup and depends on agent search budget.
4. **Safety/isolation assumption:** explicitly assumes non-malicious agents and single-user controlled clusters; lease-level isolation trades container/VM isolation for warm-state reuse; untrusted multi-tenant needs stronger isolation at cost.
5. **Control-plane scaling limits:** single coordinator, SQLite WAL; at 128 agents coordinator CPU average 34.1% / peak 37.6%, RSS 543 MiB; larger fleets may need sharded coordination (not evaluated beyond 128 agents/64 GPUs).
6. **Speculation overhead under mismatch:** cancels/retests cost ~1.06% of GPU-seconds in tested run but could grow if local gains are noisy or trunk drift is high; window control/ordering mitigates but not eliminated.
7. **Long-term evolutionary monotonicity:** verified monotonic trunk evolution in tested runs, but RSI agents can still generate buggy/crashing/incompatible edits (rollback/repair handles them); requires golden correctness gates and careful worktree/measurement isolation.
8. **No direct RedRSI-Serve vs FleetRSI comparison** in either paper/README found; they are related systems with overlapping authors and complementary mechanisms (RedRSI focuses on dual-loop workflow evolution + lossless runtime/hot-swap across GPU/NPU; FleetRSI focuses on disaggregated agent-GPU scheduling and speculative integration for scaling the RSI loop). Do not merge their numbers.

---

## 8. Catalog relevance

Categories from the catalog taxonomy that fit this topic:

- **`inference-serving-kernels`** — primary fit. Automatically optimizing serving engines: kernels/attention backends, graph capture/speculative decoding, batching/scheduling policies, collectives, prefill–decode disaggregation (including 12P:4D on Ascend 950DT), hot-swap execution tiers, and production online/batch serving benchmarks.
- **`rl-distillation-agents`** — primary/secondary fit. Multi-agent RSI loops with domain-specialist agents, trajectory auditing, workflow meta-evolution, hardware-scoped experience memory, sandboxed agent editing, verification task scheduling, speculative integration, and agentic tooling around serving engines. This is agent-harness/agent-workflow work rather than RL training, but squarely within the category's agent trajectories/harnesses/sandboxes scope.
- **`evaluation-benchmarking`** — secondary fit. Strict lossless fidelity gates (byte-exact + teacher-forced distribution alignment), golden references, controlled 3-arm ablations (Direct-Goal / Sequential / RedRSI-Serve), matched wall-clock budgets, and honest measurement of accelerator duty cycle and throughput/latency.
- **`kv-cache-long-context`** — secondary/contributing fit. KV-cache pools, prefix-cache flushing before measurement, prefill–decode disaggregation, long-context multimodal 950DT workload (~40K input), PD ratio changes, and memory-headroom effects on topology choices.
- **`quantization-low-precision`** — minor/contributing fit. FP8 checkpoints on GPUs, W4A8/W8A8 mixed precision on Ascend NPUs, low-precision kernels under teacher-forced noise-floor fidelity gates. Low-bit quantization is not the optimization target, but precision interacts with the lossless gate.
- **`attention-sequence`** — minor/contributing fit. Sparse-attention indexers, MLA/GDN/hybrid linear attention models, speculative decoding/verification, graph capture; RedRSI explicitly synthesizes kernels and sparse-attention indexers and restructures attention/PD topology.
- **`architecture-moe`** — minor/contributing fit. Workloads dominated by MoE models (DS-V4.1 685B sparse MoE, Qwen hybrid GDN MoE, Hy4-Flash), MoE routing/expert parallelization and collective interactions; optimization targets architecture-specific kernels/graphs.
- **`distributed-training`** — adjacent only. Parallel topology (TP/DP/EP), collective communication, multi-node process groups, and PD disaggregation are central to serving runtime optimization but the catalog category scope is training-time distributed training; treat as adjacent, not primary.

Not applicable:

- `training-optimization` — foundation model weights are explicitly frozen; no pretraining/optimizer/LR work.
- `data-curation` — no training-data curation; only frozen evaluation prompts/traffic harnesses.

---

## 9. Bottom line

Both papers are real, detailed, open-source-backed technical reports from Xiaohongshu's RAI Studio and collaborators, and the tweets' headline numbers match claims in the papers. However, the two systems/claims must be kept separate: **RedRSI-Serve** reports up to **4.73×** controlled online serving speedup, **4.46×** batch throughput, **19.2×** long-horizon from-scratch speedup (3.0× human-expert) on 16× Ascend 950DT, and up to **90%** lower per-trial verification latency; **FleetRSI** reports **55×** verified evaluation throughput vs a single-agent baseline, up to **86%** peak GPU occupancy, **1.58×** faster convergence than static multi-agent RSI, and **35.9%** faster than stock SGLang in one hour on 64× H20 with Qwen3.8-27B. The engineering core — trustworthy lossless gates, hot-swappable engines with resident weights, concurrent specialist agents, and disaggregated agent/GPU scheduling — is directly relevant to automated inference-infrastructure optimization, with the main caveats being narrow model/cluster bounties per scenario, dependence on frontier LLM agents, extensive tuning/engineering effort, and single-tenant safety assumptions.
