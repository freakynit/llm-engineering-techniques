# Harness/Model Co-Design via Programmable Latent Context (Activation Contexts)

**Paper:** *Harness/Model Co-Design at the Architectural Level via Programmable Latent Context*
**Authors:** Amadou Latyr Ngom, Tim Kraska (MIT CSAIL)
**arXiv:** [2612.15697](https://arxiv.org/abs/2612.15697) (v1, submitted 9 Dec 2026; cs.AI / cs.LG)
**Status:** arXiv preprint; not peer-reviewed as of 2026-12-15. No public code repository found.
**Tweet source:** [@omarsar0, 2026-12-15](https://x.com/omarsar0/status/2132199382548394262)
**Researched:** 2026-12-15

---

## TL;DR

The paper argues that today's harness/model interface is artificially narrow: a harness can only hand the model tokens (text, plus image/audio tokens for multimodal models), so long trajectories must be summarized, subagents can only return final answers, and retrieval can only show a few passages.

It proposes **Activation Contexts (ACs)**: a new typed content part in the completions API. The harness names a trained encoder and an input (a trajectory, a document set, a subagent run). The encoder converts that input into latent values that are written directly into a **frozen** reader model as one of:

1. **input-layer embeddings**,
2. **hidden-layer residuals** at selected layers, or
3. **all-layer key/value pairs** injected into the KV cache.

The model stays frozen in the headline experiments; only the encoder (and optionally a small reader LoRA) is trained. Across four workloads, ACs preserve information that text compaction would lose, at roughly 10× fewer tokens. The strongest results are:

- HotpotQA retrieval QA: **58.0% vs 54.4%** text accuracy at k=100, using **1.3k vs 12.1k tokens**; matches text at k=200 with **~19× fewer tokens**.
- LongHealth corpus compression: **79.5%** (matching the full 60k-token context) at **0.5M training tokens**, **81.5%** at 1M, at 10× compression; Cartridges reaches **69%** after ~100M training tokens.
- Agent trajectory compaction on Long Code Arena: **69.5%** solve rate vs **69.0%** from the full prefix, with **17.6k vs 18.1k** continuation tokens; **5.6× faster** than text summarization (1.09 s vs 6.16 s).
- Multi-agent synthesis on DeepMath-103K: **86.6%** correct-run selection on mixed problems vs **76.5–77.2%** for text-based synthesis.

The main catch: this is **white-box infrastructure research**. It needs access to the reader's internals, a custom or extended inference engine, and a separately trained encoder per reader/model. It is not an API-level trick you can bolt onto a closed model.

---

## 1. Tweet claims vs. what the paper actually says

Legend: ✅ verified in the primary source · ⚠️ partly true / needs qualification · ❌ not supported or not verifiable.

| Tweet claim | Verdict | What the paper says |
|---|---|---|
| "Brilliant paper from MIT CSAIL" | ✅ | Authors are at MIT CSAIL (Ngom and Kraska). |
| "An agent harness can only pass information to the model as text tokens." | ⚠️ | The paper says harnesses communicate via **text or audiovisual token channels**. For text-only models, the practical statement is correct; multimodal models already accept image/audio embeddings. |
| "Context space is limited, so the harness has to cut. Long trajectories get summarized, subagents send back only their final answers, and retrieval returns only a few passages." | ✅ | This is exactly the motivation in §1 and §2.1. |
| "Small trained sub-models turn that information into the model's internal representations and write it in directly as input embeddings, hidden-layer residuals, or KV pairs." | ✅ | The three write modes are Input Embeddings, Hidden Residuals, and All-Layer KVs. "Small" is relative: ablations use 0.6B–4B encoders; the All-Layer KV encoder is a copy of the reader with a different LoRA adapter. |
| "The LLM stays frozen, and only these small sub-models are trained." | ⚠️ | True for the headline experiments and the recommended recipe in most cases. But the paper also supports a joint LoRA adapter on the reader, and its own ablation shows Input Embeddings can fail with a fully frozen reader unless the reader is adapted. |
| "Retrieval QA matches or beats text accuracy with 9 to 19× fewer tokens." | ✅ | 58.0% vs 54.4% at k=100 with 1.3k vs 12.1k tokens; AC at k=100 matches text at k=200 with ~19× fewer tokens. |
| "On LongHealth, it matches the full corpus (79.5%) with 10× fewer tokens and reaches 81.5% with more training. Cartridges reach 69% at the same size." | ✅ | 79.5% at 0.5M training tokens, 81.5% at 1M, 10× compression. Cartridges is reported at 69% after 100M training tokens (paper reuses AM's reported number). |
| "Resuming a compacted agent trajectory keeps the full context's information and compacts 5.6× faster than text summaries." | ✅ | 69.5% vs 69.0% solve rate; 5.6× faster (1.09 s vs 6.16 s on an RTX PRO 6000). Note the text summary actually had a slightly higher solve rate (70.5%) but needed more continuation tokens. |
| "Reading subagent trajectories as activations, an agent picks a correct run on 86.6% of mixed DeepMath problems, against about 77% for text synthesis." | ✅ | 86.6% vs 76.5% (full text), 76.6% (results + summaries), 77.2% (results only); majority vote 69.5%. |
| "Chat with Paper" link | ❌ | A shortened URL in the tweet; not resolvable/verifiable here. Not part of the technical claim. |

**Bottom line:** the tweet is a broadly accurate summary of the abstract and introduction. The main nuance it flattens is that "the model stays frozen" is a headline experimental setting, not an absolute requirement, and that the method is not deployable against a closed API.

---

## 2. The problem the paper targets

A standard harness talks to a model through a completions interface:

- The harness sends a trajectory: a list of messages with roles (`system`, `user`, `assistant`, `tool`) and typed content parts (`text`, `image`, ...).
- The model replies with the next assistant message, possibly including tool calls.
- The harness executes tools and appends results.

All harness behaviors are built on this interface:

- **Compaction:** ask for a text summary of the trajectory and replace the trajectory with the summary.
- **Subagents:** fork or start a new trajectory, then place only the subagent's final answer in the parent trajectory.
- **Retrieval:** place selected documents in a tool or user message.

Every one of these is a lossy text bottleneck. The paper's claim is that this is not a fundamental limit of harness/model co-design but a limit of the **channel**. Existing co-design work (post-training, RL on harness trajectories, harness search) changes prompts, code, or weights but leaves the channel fixed.

---

## 3. Mechanism

### 3.1 The new interface primitive

The completions API gains a new content part type, `activation_context`, which names:

- an **AC encoder** (or an encoder-free AC), and
- an input value the encoder can read: messages, documents, or a subagent trajectory.

The model that receives the AC is called the **reader**. An AC occupies `m = ceil(r * n)` rows of the reader's sequence, where `n` is the input token count and `r` is the compression ratio. At `r = 0.1`, a 60k-token document becomes 6k rows.

The encoder returns an `ACWrite` containing whichever of these the write mode needs:

- `embeds`: `[m, d]` input embeddings,
- `residuals`: layer → `[m, d]` hidden-state residuals,
- `kvs`: layer → `(A_K, A_V)` key/value pairs.

### 3.2 Three write modes

Let the reader have `L` layers, and let `h^l` be the hidden states entering layer `l` (`h^1` is the input embeddings). Each layer computes keys `K^l` and values `V^l` from `h^l`.

| Mode | What is written | Reader prefill? | Expressiveness |
|---|---|---|---|
| **Input Embeddings** | `h^1_ac = A^1` | Yes, `m` rows | Weakest; equivalent to Hidden Residuals with no selected layers |
| **Hidden Residuals** | `h^1_ac = A^1`, and `h^l_ac += A^l` at selected layers | Yes, `m` rows | Middle; adds per-layer steering |
| **All-Layer KVs** | `(K^l_ac, V^l_ac) = (A^l_K, A^l_V)` for every layer | No, reader skips prefill of the rows | Strongest; directly sets what later positions attend to |

Key properties:

- The three modes are nested in expressiveness: Input Embeddings ⊂ Hidden Residuals ⊂ All-Layer KVs.
- All-Layer KVs require the encoder to produce keys and values in the shape of **every** reader layer. The paper uses a copy of the reader with a different LoRA adapter.
- All-Layer KVs require a **pure attention reader**. Hybrid readers with recurrent layers (the paper cites Qwen3.5) carry rows through recurrent state that KVs cannot set.
- Non-uniform KVs (different row counts per layer) give a better representation in corpus compression but are harder to integrate because inference-engine caches assume the same number of positions in every layer.

### 3.3 Encoders and training

An AC encoder is typically a pretrained language model with a LoRA adapter that reads the input plus `m` summary positions. Small heads map the encoder's final states at those positions into:

- the reader's input space (`A^1`), and
- for Hidden Residuals, each selected layer's residual space (`A^l`).

Residual heads are zero-initialized, so a new Hidden Residuals encoder initially behaves like an Input Embeddings encoder.

Training has two phases:

1. **General reconstruction:** train with `y = c`, so the reader learns to recover the original input from its AC. The paper says this is necessary for Input Embeddings and Hidden Residuals; without it they stall near the no-context floor (~21%). All-Layer KVs can learn the task without reconstruction (67.0%).
2. **Task phase:** train on the harness's own data, with `y` an answer or a continuation of the trajectory.

If the reader carries a LoRA adapter, the paper adds a KL penalty that keeps the reader unchanged on text-only calls, to avoid degrading normal behavior. Encoder-free ACs are also supported: the written values themselves are the trainable parameters, initialized with a closed-form Attention Matching fit and refined by gradient descent. This is useful for a fixed document corpus reused across many queries.

### 3.4 Engine and KV-cache correctness

- Input Embeddings and Hidden Residuals are supported through **vLLM**: vLLM already accepts input embeddings, and the authors added a plugin for per-layer residual writes.
- All-Layer KVs use a **custom engine**.
- An AC part is encoded once when its message is first submitted, and its writes are applied during the initial prefill. Later turns reuse the cached entries like text-token KV entries.
- Writes never modify positions already in the cache. To re-compact a longer history, the harness adds a **new** AC part and truncates the old trajectory.
- Encoder outputs are cached by input and encoder version. When RL updates an encoder, the version changes and cached outputs are invalidated.

### 3.5 How it relates to prior work

The paper positions ACs as a generalization of several existing lines:

- **Multimodal encoders:** models such as Flamingo and Qwen3-VL attach side-encoder outputs to the language model, usually at the input stream, sometimes at hidden layers. ACs apply the same idea to harness-owned data (trajectories, documents, subagent runs) rather than a sensory modality.
- **Context compressors:** ICAE, xRAG, gist tokens, and LLoCO compress text into tokens/vectors or per-layer state. Each fixes the encoder, what is compressed, and where the result is written. ACs let the harness choose these per part and per turn.
- **Trained/fitted KV caches:** Prefix-Tuning, Cartridges, and Attention Matching learn or fit compact KVs for a fixed task or document. This is a special case of All-Layer KVs, but offline and without an online encoder. ACs add online encoding and allow refinement of the fitted values.
- **Latent multi-agent communication:** Cache-to-Cache and related methods pass KV caches or hidden states between models, derived from the sender's internal state. In the AC synthesis experiment, the harness-declared encoder reads each subagent's **full trajectory**, so the subagents themselves run unchanged.
- **Harness design and post-training:** automated harness search, agent post-training, and joint weight/prompt optimization all keep the token interface. ACs are complementary: the reader can still carry a LoRA adapter, and the harness can still be searched or trained.

The novelty claim is therefore not "latent context is new" but "the harness/model interface should expose latent context as a first-class, programmable content type with multiple write depths." That framing is what enables the four workloads to share one mechanism.

---

## 4. Reported results

All headline experiments keep the reader frozen. Unless noted, the reader is Qwen3.5-9B and the encoder is an adapted Qwen3.5-2B with a 10× compression target.

### 4.1 Retrieval QA (HotpotQA)

**Setup:** 1,000 randomly sampled validation questions (799 bridge, 201 comparison), a corpus of 509,315 passages, single-hop BM25 retrieval, thinking disabled. Baselines get the top-k passages as text.

| Arm | k | Accuracy | Reader input tokens |
|---|---:|---:|---:|
| No context | — | 24.0% | — |
| Gold context (ceiling) | — | 71.7% | — |
| Text | 20 | 48.7% | — |
| Text | 100 | 54.4% | 12.1k |
| Text | 200 | 57.6% | 24.6k |
| **AC** | **100** | **58.0%** | **1.3k** |
| **AC** | **200** | **60.5%** | **2.6k** |
| 2B selector → 9B text | 100 | 44.3% | same budget as AC |
| 2B selector → 9B text | 200 | 46.6% | same budget as AC |

- AC at k=100 already matches text at k=200 with **~19× fewer tokens**.
- The gains over text are +3.6 points (k=100) and +2.9 points (k=200).
- With **ideal recall** (gold documents inserted into the top-k), ACs match text at every k while using **7.2–9.5× fewer tokens**: 68.9% vs 67.9% (k=20), 67.1% vs 66.4% (k=100), 66.5% vs 66.2% (k=200).
- Time to first token is **1.9× faster** than text at k=200 and **1.2× faster** than the selector baseline.

The selector baseline matters: simply having a small model pick a tenth of the passages and passing them as text is **~14 points worse** than ACs at the same token budget.

### 4.2 Latent corpus compression (LongHealth)

**Setup:** four aggregated 60k-token documents, each containing five 12k-token documents; all 400 original questions; Qwen3-4B-Instruct-2507 reader; 10× compression (6k rows per aggregated document).

| Arm | Accuracy | Training tokens |
|---|---:|---:|
| Full 60k text | 79.5% | — |
| Gold 12k context | 83.8% | — |
| Attention Matching (non-uniform) | 75.3% | — |
| **AC KV non-uniform (start)** | **75.8%** | 0 (closed-form fit) |
| **AC KV non-uniform** | **79.5%** | **0.5M** |
| **AC KV non-uniform** | **81.5%** | **1M** |
| Cartridges | 69% | ~100M (100–150M per AM) |
| AC KV uniform | 55.8% start → 75.8% | 2.3M |
| AC input-only | 36.3% start → 46.8% | 2.3M (not converged) |
| AC input + residuals | 36.3% start → 58.0% | 2.3M (not converged) |

Takeaways:

- Non-uniform all-layer KVs are the best variant: they match the full-context reference with **0.5M** training tokens and beat it with 1M.
- Uniform KVs need more training but still beat Cartridges (75.8% vs 69%) with far fewer training tokens.
- Input-only and input+residual variants start much lower and have not converged; the write mode matters.

### 4.3 Agent trajectory compaction (Long Code Arena)

**Setup:** Long Code Arena Bug Localization; first 200 evaluation tasks that a single agent finishes within 20k–50k tokens; trajectories cut at ~20k tokens; the agent must resume from either a text summary or an AC vector. The continuation is interrupted after 50k additional tokens. Same Qwen3.5-9B agent for all arms; 10× compression; Hidden Residuals from a Qwen3.5-2B encoder.

| Resume context | Solve rate | Continuation tokens (overall) | P75 continuation tokens |
|---|---:|---:|---:|
| No context | 63.0% | 32.3k | — |
| Full prefix (reference) | 69.0% | 18.1k | 28.9k |
| Text summary | 70.5% | 21.1k | 33.4k |
| **AC (10×)** | **69.5%** | **17.6k** | **27.7k** |

- ACs preserve the full-context information in the sense that the agent solves as many tasks with no extra continuation-token penalty.
- On the hardest quarter of tasks (P75), ACs need **fewer** continuation tokens than even the full context (27.7k vs 28.9k) and far fewer than the summary (33.4k).
- Computing the AC is **5.6× faster** than generating the text summary: **1.09 s vs 6.16 s** on an RTX PRO 6000.

### 4.4 Multi-agent synthesis (DeepMath-103K)

**Setup:** math problems of difficulty ≥ 7; three independent Qwen3.5-9B runs per problem; 1,709 test problems, 1,124 of them "Mixed" (one or two of the three runs are correct). The synthesizer is a frozen Qwen3.5-9B. Baselines see the runs as text (full runs, summaries, or results only). AC synthesis sees each run's AC vectors followed by its final answer and must pick the correct agent.

| Method (Mixed problems) | Accuracy |
|---|---:|
| Majority vote | 69.5% |
| Text synthesis, results only | 77.2% |
| Text synthesis, results + summaries | 76.6% |
| Text synthesis, full runs | 76.5% |
| **AC synthesis** | **86.6%** |
| LoRA-tuned reader, full text (reference) | 88.3% |

Breakdowns:

- **k=1 (only one run correct):** AC 71.5% vs 52.6–57.3% for textual synthesis; majority vote 12.2%.
- **Two wrong runs agree:** AC 73.7% vs 49.5–54.9% textual; majority vote 0%.
- **k=2 (two runs correct):** AC 94.2% vs 86.3–88.5% textual.
- **All 1,709 problems:** AC 74.4% vs 68.2–68.6% textual.
- The two-step training (reading questions about a single run, then picking the correct run) accounts for **6.9 points** of the Mixed result (79.7% without it).
- **Cost:** 1.45 s per AC synthesis vs 43.6 s for full-text synthesis and 89.5 s for results+summaries, i.e. **30–60× faster** because AC synthesis generates no reasoning. A textual pick is also fast (2.4 s) but only reaches 65.3%.

The paper notes the remaining gap to a LoRA-tuned reader on full text is 1.7 points, mostly on k=1, and that ACs turn the reader into a decision model without training the reader itself.

### 4.5 Training and ablation highlights

Controlled HotpotQA setting: gold documents placed among the top-20 BM25 results, Qwen3-4B-Instruct-2507 reader, 200 dev questions (1,000 for the reader-adaptation ablation), 10× compression.

| Question | Result |
|---|---|
| Reconstruction first? | With the full recipe, all three write modes reach **68.5%**, vs **53.0%** untuned reader on text and **70.5%** text + reader LoRA. Without reconstruction, Input Embeddings and Hidden Residuals stall near **21%**; All-Layer KVs still learn the task (**67.0%**). |
| Can the reader stay frozen? | Yes, with enough task data: All-Layer KVs **75.2%**, Hidden Residuals **73.8%**, vs **75.7%** for text + reader LoRA (trained on ~90k questions). Input Embeddings are the exception: with a frozen reader they stay near the no-context floor (~20%); with the reader trained they reach **73.5%**. |
| Does encoder size matter? | Yes. 0.6B and 1.7B Input-Embedding encoders reach **60.0%** and **66.0%** vs **68.5%** for the 4B encoder, all above the untuned text reader. |
| Time to first token | 0.6B / 1.7B encoders: **48 / 65 ms** vs **81 ms** for text. A 4B encoder is slower than text at short context (**114–117 ms**). Precomputed All-Layer KVs reach first token in **26 ms**. |

The practical recipe from the paper:

- Use **reconstruction first** for input/hidden writes.
- Prefer **All-Layer KVs** when the reader is a pure attention model and the engine supports it.
- Use **Hidden Residuals** when you can extend vLLM but cannot rewrite the KV cache.
- Use **Input Embeddings** only if you are willing to adapt the reader or have enough data/encoder capacity.
- Keep the encoder small if latency matters; otherwise a reader-sized encoder buys accuracy.

---

## 5. Caveats and open questions

1. **Preprint, not peer-reviewed.** arXiv v1, 9 Dec 2026. No public code, model weights, or reproduction package was found. Third-party coverage describes it as paper-stage and notes that training cost, cross-task generalization, and harness integration remain unvalidated ([AITOP](https://aitop.news/item/73063), [Tiwen](https://tiwen.com/news/en/tech/mit-csail-agent-token.html)).
2. **White-box requirement.** The method needs access to the reader's input embeddings, hidden states, or KV cache. It cannot be used with a closed API model. All-Layer KVs need a custom engine; Hidden Residuals need a vLLM plugin.
3. **Reader compatibility.** All-Layer KVs only work for pure attention readers. Hybrid recurrent/attention models (e.g., Qwen3.5 per the paper) cannot accept KV writes into recurrent state. Non-uniform KVs complicate cache management.
4. **Per-reader encoders.** The encoder is trained against a specific reader's representation space. A new reader or a substantially different checkpoint likely requires retraining; encoder outputs are versioned and cached, so updates invalidate caches. Portability across model families is not demonstrated (this is an inference, not a paper claim).
5. **"Frozen model" is a headline setting, not a universal recipe.** The paper supports reader LoRA, and its own ablation shows Input Embeddings can fail without reader adaptation. The abstract's "only its inputs are trained" is accurate for the main experiments but not the full design space.
6. **Limited evaluation breadth.** One benchmark per workload: HotpotQA (single-hop retrieval), LongHealth (400 questions, four aggregated documents), Long Code Arena (200 tasks), DeepMath-103K (difficulty ≥ 7). Readers are Qwen3.5-9B / Qwen3-4B-Instruct-2507; encoders are 0.6B–4B. Results may not transfer to other model families, domains, or context lengths.
7. **Comparison fairness nuances.** Cartridges numbers are reused from Attention Matching's report rather than rerun; textual synthesis is sampled five times and averaged; AC synthesis averages six run orderings; the LCA test set is the first 200 qualifying tasks. These are reasonable choices but mean the comparisons are not all identically executed.
8. **Training cost is real.** The method avoids reader fine-tuning in many settings, but still requires a reconstruction phase plus task training, an encoder (possibly reader-sized), and in some cases a reader LoRA. The paper reports training tokens for corpus compression but not a full dollar/GPU-hour budget for every workload.
9. **Auditability and safety are not studied.** Latent writes are not human-readable. A harness could in principle hide information in activations, and a poisoned encoder or corpus could inject behavior that is hard to inspect. The paper does not evaluate interpretability, adversarial robustness, or data-governance implications.
10. **AI usage disclosure.** The paper discloses that the core idea and experiment design were human, but implementation was AI-generated and hyperparameter search was run by AI agents. This is transparent, but relevant when assessing reproducibility.

---

## 6. Practical implications

**Good fit:**

- You control the inference stack (self-hosted vLLM or custom engine) and can add a content-part type.
- You repeatedly pass large, stable corpora and want to avoid paying prefill every time (encoder-free ACs).
- You have long agent trajectories and want compaction that preserves more than a text summary.
- You run multiple subagents and want the synthesizer to see their reasoning, not just final answers.
- You already use prefix caching and want a compression layer that still participates in the KV cache.

**Poor fit:**

- You only have a closed model API.
- Your reader is a hybrid recurrent model and you need All-Layer KVs.
- Your contexts are short, or your encoder would be as large as the reader and latency-bound.
- You cannot retrain/re-version encoders when the reader changes.
- You need human-auditable context for compliance.

**Evaluation advice (my synthesis, not the paper's):**

- Measure both **accuracy** and **tokens to complete the task**, not just per-call input tokens. The compaction experiment shows why: a summary can have a similar solve rate but force the agent to spend more continuation tokens.
- Compare against strong baselines: text at the same token budget, a selector that picks a subset and passes it as text, and a reader LoRA on text.
- Test the hardest quantile separately. ACs' advantage grows on P75 tasks and on k=1 synthesis problems.
- Treat encoder version as part of the cache key and as part of the evaluation configuration.

---

## 7. Catalog relevance

The task asks which of the catalog's ten subject categories fit. This section is my mapping, not the paper's.

| Category | Fit | Why |
|---|---|---|
| `kv-cache-long-context` | **Primary** | The core mechanism writes directly into the KV cache; the paper deals with cache correctness, compaction, prefix reuse, non-uniform KV layouts, and offline-fitted KVs. |
| `inference-serving-kernels` | **Primary** | Requires a vLLM plugin or custom engine; reports TTFT, prefill cost, encoder batching, cache versioning, and synthesis latency. |
| `attention-sequence` | **Secondary** | All-Layer KVs are consumed through attention; the work builds on Attention Matching and changes what positions attend to. It is not a new attention algorithm, but the representation is attention-state-centric. |
| `rl-distillation-agents` | **Secondary** | The motivating setting is agent harnesses: trajectory compaction, subagent trajectory reading, multi-agent synthesis. The engine description mentions RL weight exchange and rollout support. |
| `evaluation-benchmarking` | **Secondary** | The paper contributes an evaluation template across four workloads with accuracy/token/latency trade-offs, including hardest-quantile analysis and synthesis pick accuracy. |
| `training-optimization` | Weak / not primary | There is a training recipe (reconstruction then task tuning, KL penalty, encoder-free fitting), but the contribution is not an optimizer, LR schedule, or scaling law. |
| `quantization-low-precision` | Not a fit | No low-precision training or serving contribution. |
| `distributed-training` | Not a fit | No TP/PP/EP/CP, sharding, or cluster-recovery contribution. |
| `architecture-moe` | Not a fit | No MoE routing/experts/residual-stream architecture change. Hidden Residuals touch internal layers but not the architecture category's subject. |
| `data-curation` | Not a fit | Uses existing corpora (HotpotQA, LongHealth, LCA, DeepMath) but does not contribute data filtering, synthesis, or curriculum methods. |

**Existing catalog techniques worth cross-referencing:**

- `87` Write-Back Prefix Cache for Long-Horizon Rollouts — adjacent cache-reuse concern for agent rollouts.
- `223` Agent-Aware KV Session Retention and Branch-Reference-Counted Eviction — adjacent subagent/compaction cache lifecycle.
- `56` State-Aware Prefix Caching for Hybrid Recurrent and Global Attention — directly relevant to the paper's caveat that hybrid readers cannot accept All-Layer KVs.
- `58` Cache-Aware Session Affinity and Serving Admission Budgets — serving-side counterpart to AC caching/versioning.
- `65` Multi-Harness Training for Agent Generalization — the post-training alternative the paper contrasts itself with.
- `98` Gateway-Based Integration of Unmodified Agent Harnesses — relevant if ACs were exposed through a gateway rather than a new API part.
- `129` Controlled Cross-Harness Agent Evaluation — evaluation discipline for harness changes.
- `93` Prefix-Shared Tree Attention for Agent Trajectory Training — another way to exploit shared trajectory prefixes; complementary, not competing.
- `180`–`182` (compressed/sparse attention and indexer techniques) — adjacent long-context compression family, though ACs compress into latent KV/embeddings rather than sparsifying attention.

**Decision groups / lifecycle (optional):**

- Decision group `serving-state-topology` (inference state, caching, scheduling, serving topology) is the closest fit.
- Decision group `attention-position-longrange` is secondary because ACs change what long-range state is visible, though not via positional encoding or attention sparsity.
- Lifecycle: `prototype-infrastructure` / `small-controlled-studies` for the method itself; `serving-validation` for deployment.

---

## 8. Sources

**Primary**

1. Ngom, A. L., & Kraska, T. *Harness/Model Co-Design at the Architectural Level via Programmable Latent Context.* arXiv:2612.15697v1, 9 Dec 2026. https://arxiv.org/abs/2612.15697
2. Full HTML (methods, experiments, ablations, related work, conclusion): https://arxiv.org/html/2612.15697v1
3. DOI: https://doi.org/10.48550/arXiv.2612.15697

**Tweet / coverage**

4. elvis (@omarsar0), X post, 2026-12-15: https://x.com/omarsar0/status/2132199382548394262
5. AITOP, "MIT CSAIL Paper Introduces Activation Contexts for Agent Harnesses," 2026-12-13: https://aitop.news/item/73063
6. Tiwen News, "MIT CSAIL proposes Activation Contexts: agents save up to 19x tokens," 2026-12-14: https://tiwen.com/news/en/tech/mit-csail-agent-token.html
7. DAIR.AI Academy paper page: https://academy.dair.ai/papers/harness-model-co-design-at-the-architectural-level-via-programmable-latent-conte-2612.15697
8. MIT Data Systems Group publications (author affiliation): https://dsg.csail.mit.edu/publications/

**Background referenced by the paper (selected)**

9. Kwon et al., vLLM: https://arxiv.org/abs/2309.06180
10. Eyuboglu et al., Cartridges: https://arxiv.org/abs/2506.06266
11. Zweiger et al., "Fast KV Compaction via Attention Matching": https://arxiv.org/abs/2602.16284
12. Li & Liang, Prefix-Tuning: https://arxiv.org/abs/2101.00190
13. Hu et al., LoRA: https://arxiv.org/abs/2106.09685

---

## 9. Verification status summary

| Item | Status |
|---|---|
| Paper exists and is by MIT CSAIL authors | ✅ verified on arXiv |
| Tweet's numeric claims | ✅ all match the abstract/results |
| "Model stays frozen" | ⚠️ true for headline experiments; reader LoRA is supported and sometimes needed |
| Public code / weights | ❌ none found as of 2026-12-15 |
| Peer review | ❌ preprint only |
| Generalization beyond Qwen readers / four benchmarks | ⚠️ not established; authors' own scope is limited |
| Production readiness | ❌ research prototype; custom engine/plugin required |
