# Technique categorization

This document is the source of truth for assigning categories to techniques in
`techniques.sqlite3`. It is written for human editors and for LLM agents that
backfill or update category assignments.

It defines:

- the current category vocabulary,
- how to choose categories for a technique,
- how to resolve overlapping categories,
- when and how to add a new category.

The database category tables are defined in `SCHEMA.md` and are created with
the rest of the schema. They might be empty until a categorization pass has 
already run at least once. This document defines what belongs in them.

## Core rules

1. **Use existing categories first.** A technique must use one or more
   categories from the vocabulary below whenever they can represent its primary
   contribution. Do not create a new category for convenience, extra precision,
   or a one-off concept.
2. **Assign 1 to 5 categories per technique.** Prefer 1 to 3. Use 4 or 5 only
   when the technique genuinely spans several areas.
3. **Order categories by relevance.** The first category is the primary
   category. Later categories are secondary. Preserve this order when storing
   assignments.
4. **Do not assign the same category twice** to one technique.
5. **Categorize the technique, not its context.** Do not create categories for
   source reports, citation formats, file types, publication years, or other
   row metadata.
6. **Use the smallest adequate set.** If one category captures the main
   contribution and another only describes an implementation detail, use one.
7. **Adding a category is an exception.** Add one only when no combination of
   existing categories can represent the row without materially distorting it.
   Follow the process in [Adding a new category](#adding-a-new-category).
8. **Document every new category here.** If a new category is introduced, update
   this file in the same change. A category that exists only in the database is
   not valid.

## How to categorize a row

1. Read the row's `title`, `summary`, and `detail`.
2. Identify the technique's primary lever: what does it change, and where does
   that change take effect?
3. Match that lever against the category definitions. Start with the most
   specific category, then add adjacent categories only when the technique
   genuinely depends on them.
4. Check the "Excludes" notes and the boundary rules to avoid double-counting.
5. Write the categories in relevance order, primary first.
6. Validate the result with the checklist at the end of this document.

## Category vocabulary

The initial vocabulary has 10 categories. Treat that as the target size, not as
a quota to fill. Keep the taxonomy small and stable. Add a category only under
the exception rule above.

### Quick reference

| # | Slug | Name | Primary scope |
| --- | --- | --- | --- |
| 1 | `attention-sequence` | Attention & Sequence Modeling | How tokens attend, how attention is routed or sparsified, and how position or recurrence is represented. |
| 2 | `architecture-moe` | Model Architecture & Mixture-of-Experts | Model components other than attention math, including MoE routing, experts, activations, residual streams, and embeddings. |
| 3 | `kv-cache-long-context` | KV Cache & Long-Context Memory | How KV state is stored, compressed, shared, moved, reused, or recovered across long contexts. |
| 4 | `training-optimization` | Training Optimization & Stability | How training converges, scales, and remains numerically stable. |
| 5 | `quantization-low-precision` | Quantization & Low-Precision Numerics | Lower-precision representation and execution of weights, activations, caches, or state. |
| 6 | `distributed-training` | Distributed Training & Cluster Infrastructure | Coordinating compute, memory, communication, and failure recovery across devices or nodes during training. |
| 7 | `inference-serving-kernels` | Inference Serving, Kernels & Compilation | How a trained model is scheduled, executed, or compiled for inference. |
| 8 | `data-curation` | Data Curation & Synthetic Data | Selecting, generating, filtering, formatting, or packing training data. |
| 9 | `rl-distillation-agents` | RL, Distillation & Agent Training | Post-training objectives, rewards, rollouts, distillation, and the data or environments used to train agents. |
| 10 | `evaluation-benchmarking` | Evaluation & Benchmarking | Measuring, comparing, or validating model or agent behavior. |

### 1. `attention-sequence` - Attention & Sequence Modeling

**Use when:** the technique changes how tokens attend to each other, how
attention is routed or sparsified, or how sequence position or recurrence is
represented.

**Includes:**

- attention variants and changes to heads, query/key/value layout, or attention
  output projection,
- sparse, block-sparse, compressed, and hybrid attention,
- indexers, block scoring, top-k selection, and attention routing,
- positional encoding, including partial and multidimensional RoPE,
- recurrent and hybrid sequence layers,
- attention sinks, attention normalization, and attention-logit stability,
- vision attention mechanisms when attention is the main contribution.

**Excludes:**

- KV cache storage, tiering, transfer, or recovery: use
  `kv-cache-long-context`,
- serving schedules and kernel implementation: use
  `inference-serving-kernels`,
- MoE routing and expert computation: use `architecture-moe`,
- optimizer or schedule changes: use `training-optimization`.

**Examples:**

- Block-Sparse Attention with Shared Routing and Independent Compute Tiles
- Partial Rotary Position Encoding with Rotary-Free Values
- Hybrid Recurrent Attention with Periodic Global Attention
- Learned Denominator-Only Attention Sinks

### 2. `architecture-moe` - Model Architecture & Mixture-of-Experts

**Use when:** the main contribution is a model component other than attention
math, including a change to MoE routing, expert computation, or the shape and
flow of hidden representations.

**Includes:**

- MoE routing, expert choice, routing biases, and load balancing inside the
  model,
- expert design and expert activation functions,
- residual streams and hyper-connections,
- normalization layers and embedding or memory modules,
- multimodal encoder initialization, token layout, and token compression,
- model width, layer layout, and parameterization changes.

**Excludes:**

- distributed expert placement or replication: use `distributed-training`,
- expert-serving kernels: use `inference-serving-kernels`,
- attention mechanisms: use `attention-sequence`,
- optimizer changes: use `training-optimization`.

**Examples:**

- Latent Expert Dispatch with Post-Aggregation Normalization
- SiTU-GLU for Bounded Expert Activations
- Hash Routing in Early MoE Layers
- Sinkhorn-Constrained Multistream Residual Mixing
- Engram Hashed N-Gram Conditional Memory

### 3. `kv-cache-long-context` - KV Cache & Long-Context Memory

**Use when:** the main contribution is how KV state is stored, compressed,
shared, moved, reused, or recovered, especially across long contexts.

**Includes:**

- KV sharing, compression, and derived index keys,
- cache quantization and low-precision cache formats,
- cache tiering, offload, and SSD or host-memory backing,
- prefix caching, paged caching, eviction, replay, and recovery,
- context extension where memory layout or cache behavior is the main lever,
- cache-aware memory layout for long-context training or serving.

**Excludes:**

- attention score computation: use `attention-sequence`,
- generic serving schedules: use `inference-serving-kernels` unless cache
  lifetime is the main point,
- distributed cache communication: use `distributed-training` when the
  communication pattern is the main contribution.

**Examples:**

- SSD-Backed KV Cache with Lookahead-Driven Asynchronous Reads
- State-Aware Prefix Caching for Hybrid Recurrent and Global Attention
- FP4 Main KV Cache with Post-RoPE Quantization
- Heterogeneous Paged KV with Fixed Request State

### 4. `training-optimization` - Training Optimization & Stability

**Use when:** the main contribution is how training converges, scales, or
remains numerically stable.

**Includes:**

- optimizers such as Muon and AdamW,
- learning-rate schedules, warmup, decay, and scaling-law studies,
- initialization and parameter-update rules,
- loss and gradient stability, outlier control, and rollback strategies,
- checkpoint merging and model selection when used for training,
- training objectives and auxiliary losses, including multi-token prediction,
- numerical precision issues that affect training convergence.

**Excludes:**

- quantization formats and calibration: use `quantization-low-precision`,
- distributed execution and communication: use `distributed-training`,
- RL objectives, rewards, and rollout algorithms: use
  `rl-distillation-agents`.

**Examples:**

- RMS-Matched Muon Updates and Optimizer Assignment
- Newton–Schulz Schedule for Small Singular Values in Muon
- AdamW Epsilon for Damping Drift from Softmax Residuals
- MoE Stability Monitoring with Layerwise Routing and Residual Norms

### 5. `quantization-low-precision` - Quantization & Low-Precision Numerics

**Use when:** the main contribution is representing weights, activations,
caches, or recurrent state in lower precision, or keeping low-precision
execution numerically consistent.

**Includes:**

- FP4, FP8, NVFP4, and mixed-precision schemes,
- post-training quantization and quantization-aware training,
- weight-scale calibration and precision selection,
- stochastic rounding and low-precision accumulation,
- quantized KV or recurrent-state caches when precision is the main lever,
- precision parity across training, rollout, and serving,
- precision-controlled kernels and bitwise validation.

**Excludes:**

- general optimizer stability: use `training-optimization`,
- kernel scheduling or compilation where precision is incidental: use
  `inference-serving-kernels`,
- KV cache lifetime or tiering where precision is incidental: use
  `kv-cache-long-context`.

**Examples:**

- NVFP4 Pretraining with Selective High Precision
- Sensitivity-Guided Mixed-Precision PTQ
- Stochastic Rounding for Quantized Recurrent SSM Caches
- Shared Quantization Scheme Across Training, Rollout, and Serving

### 6. `distributed-training` - Distributed Training & Cluster Infrastructure

**Use when:** the main contribution is coordinating compute, memory,
communication, or failure recovery across devices or nodes during training.

**Includes:**

- tensor, pipeline, expert, and context parallelism for training,
- communication overlap, gradient sharding, and optimizer sharding,
- checkpointing, restart, failure diagnosis, and recovery,
- rank assignment, placement, NUMA, and NVLink topology,
- orchestration, launch control planes, and distributed job management,
- host or cluster placement for training workloads.

**Excludes:**

- model-level MoE routing: use `architecture-moe`,
- inference serving parallelism and scheduling: use
  `inference-serving-kernels`,
- agent sandbox runtime design: use `rl-distillation-agents` unless cluster
  placement is the main contribution.

**Examples:**

- Pipeline Gradient Sharding with CPU Accumulation
- Peer-to-Peer Assembly for Distributed Muon
- Asynchronous Checkpointing with Pinned Host Memory
- NVLink-Domain-Aware Expert-Parallel Rank Assignment

### 7. `inference-serving-kernels` - Inference Serving, Kernels & Compilation

**Use when:** the main contribution is how a trained model is scheduled,
executed, or compiled for inference.

**Includes:**

- prefill and decode execution, including disaggregation and role switching,
- request scheduling, admission control, and cache-aware routing,
- speculative decoding and draft-length control,
- tensor, expert, and pipeline parallelism for serving,
- persistent, fused, and megakernel implementations,
- kernel code generation, compilation, and layout lowering,
- batch-invariant decode, deterministic execution, and decode memory
  management.

**Excludes:**

- training-time communication and parallelism: use `distributed-training`,
- attention math where the contribution is the algorithm rather than the
  kernel: use `attention-sequence`,
- KV storage policy where serving is incidental: use
  `kv-cache-long-context`.

**Examples:**

- Persistent Megakernels and In-Kernel Tensor-Parallel Communication
- Fused Tensor-Parallel Projections for Small-Batch Decoding
- DSpark Markov Drafting and Confidence-Scheduled Verification
- Workload-Guided Tensor and Expert Parallel Serving

### 8. `data-curation` - Data Curation & Synthetic Data

**Use when:** the main contribution is selecting, generating, filtering,
formatting, or packing training data.

**Includes:**

- pretraining data mixtures, quality filters, and diversity controls,
- synthetic question generation and answer enrichment,
- domain-specific data construction and evidence enrichment,
- curricula and data-order changes,
- document packing, conversation packing, and sample-level masking,
- SFT data construction, translation, and multilingual safety data,
- mining or synthesizing tasks for training data.

**Excludes:**

- RL rewards, objectives, and rollout algorithms: use
  `rl-distillation-agents`,
- evaluation benchmark construction: use `evaluation-benchmarking`,
- agent environment design: use `rl-distillation-agents` unless the data is
  the main artifact.

**Examples:**

- Data-Mixture Scaling Ladders and Low-Information Filtering
- Task-Seeded Answer-Enriched Synthetic Pretraining
- Streaming Best-Fit Conversation Packing
- Whole-Object Translation for Structured Multilingual SFT

### 9. `rl-distillation-agents` - RL, Distillation & Agent Training

**Use when:** the main contribution is a post-training objective, reward,
rollout or training loop, distillation method, or the data and environment used
to train agents.

**Includes:**

- reinforcement-learning algorithms, losses, and policy optimization,
- reward design, baselines, abstention, and preference modeling for training,
- asynchronous RL, staleness control, and partial rollouts,
- supervised fine-tuning and reasoning-budget training,
- on-policy distillation, teacher routing, and teacher scoring,
- agent trajectories, harness integration, and multi-harness training,
- task generation and environment design for agent training,
- sandboxes, rollout recovery, and agent-training infrastructure.

**Excludes:**

- pure data construction or filtering: use `data-curation`,
- pure evaluation or benchmarking: use `evaluation-benchmarking`,
- distributed execution details where agent training is not the point: use
  `distributed-training`,
- attention or kernel mechanics where training is incidental: use
  `attention-sequence` or `inference-serving-kernels`.

**Examples:**

- Clipped Importance Sampling Policy Optimization
- Multi-Teacher On-Policy Distillation with Sampled-Token Scoring
- Agent Trajectory Cleaning with Turn-Level Loss Masks
- Checkpointable MicroVM Sandboxes for Agent Rollouts

### 10. `evaluation-benchmarking` - Evaluation & Benchmarking

**Use when:** the main contribution is measuring, comparing, or validating model
or agent behavior.

**Includes:**

- benchmark design, task selection, and scoring rubrics,
- held-out evaluation gates and model-selection criteria,
- agent and workflow evaluation, including cross-harness comparisons,
- long-context evaluation, retrieval sweeps, and corpus question answering,
- coding, writing, mathematical, and proof evaluation,
- validation of agent-designed kernels or systems,
- evaluation data construction when measurement is the purpose.

**Excludes:**

- training-time diagnostics used only for optimization: use
  `training-optimization`,
- data generated for training: use `data-curation`,
- reward models used to train a policy: use `rl-distillation-agents` unless
  evaluation is the main contribution.

**Examples:**

- Base Model Evaluation with Held-Out Bits per Byte
- Controlled Cross-Harness Agent Evaluation
- Contest Rating Estimation from Sampled Submission Sequences
- Paired Writing Evaluation with Separate Adherence and Quality

## Boundary rules

Use these rules when a technique appears to belong to more than one category.
When two categories still both apply after the rule, assign both.

- **Attention math vs. KV storage.** If the technique changes how attention
  scores or selects tokens, use `attention-sequence`. If it changes where or how
  KV state is stored, moved, or recovered, use `kv-cache-long-context`.
  Compressed-attention techniques can legitimately use both.
- **Model architecture vs. distributed placement.** Model-level routing,
  experts, activations, and residual streams belong to `architecture-moe`.
  Where those experts or ranks are placed across devices belongs to
  `distributed-training`.
- **Training vs. serving.** If the technique changes how the model is trained,
  start with `training-optimization`, `distributed-training`, or
  `rl-distillation-agents`. If it changes how a trained model runs, start with
  `inference-serving-kernels`. Quantization and kernels can legitimately span
  both.
- **Data vs. post-training.** Constructing, filtering, translating, or packing
  data belongs to `data-curation`. Reward design, objectives, optimizers, and
  rollout algorithms belong to `rl-distillation-agents`.
- **Evaluation vs. training diagnostics.** Measurement, comparison, and release
  gates belong to `evaluation-benchmarking`. Training-time probes used only to
  improve optimization belong to `training-optimization`. A probe that is also a
  release gate can use both.
- **Quantization vs. the subsystem being optimized.** Use
  `quantization-low-precision` when lower precision is the main lever, and add
  the subsystem category when the technique is specific to attention, KV cache,
  serving, or training.
- **Agent training vs. agent evaluation.** Training environments, trajectories,
  harnesses, and task generation belong to `rl-distillation-agents`. Benchmarks
  and scoring procedures belong to `evaluation-benchmarking`.
- **Algorithm vs. kernel.** If the contribution is a new computation or
  selection rule, use the algorithmic category. If the contribution is how that
  computation is scheduled, fused, or compiled, use
  `inference-serving-kernels`.

## Multi-label examples

| Technique | Categories | Why |
| --- | --- | --- |
| SSD-Backed KV Cache with Lookahead-Driven Asynchronous Reads | `kv-cache-long-context`, `inference-serving-kernels` | Cache lifetime and storage are central, and the technique is specific to serving reads. |
| Dynamic Expert Replication and Load Balancing in Pipeline Training | `architecture-moe`, `training-optimization`, `distributed-training` | Expert placement, training load balance, and pipeline execution all matter. |
| Checkpointable MicroVM Sandboxes for Agent Rollouts | `rl-distillation-agents`, `distributed-training` | The environment supports agent training, and host-level operation is part of the technique. |
| FP4 Main KV Cache with Post-RoPE Quantization | `quantization-low-precision`, `kv-cache-long-context` | The main lever is precision, applied to KV cache storage. |
| Quantization-Aware Low-Precision Sparse Indexing | `attention-sequence`, `quantization-low-precision` | The technique changes indexer selection and trains it under low precision. |
| Evaluating Sparse Routing Against Dense Attention | `evaluation-benchmarking`, `attention-sequence` | The contribution is measurement, applied to a sparse-attention method. |
| Tuning Speculative Draft Length for Rollout Tail Latency | `inference-serving-kernels`, `rl-distillation-agents` | Draft-length tuning is a decode-serving concern used to improve RL rollout latency. |
| Per-Head Query and Key–Value RMSNorm for Logit Stability | `attention-sequence`, `architecture-moe`, `training-optimization` | The change is an attention normalization, a model component, and a stability measure. |

## Adding a new category

The vocabulary is closed by default and open by exception.

Before adding a category, confirm all of the following:

- No existing category, or combination of at most five existing categories,
  captures the technique's primary contribution. "Adequate" means a reader
  filtering by the existing categories would still find the technique and
  understand why it belongs there.
- The concept is likely to recur. It should cover at least two or three current
  rows, or there should be a clear expectation of future rows. A single
  technique does not justify a category.
- The concept is not a narrower version of an existing category. Prefer
  multi-tagging with existing categories for cross-cutting work. For example,
  do not add "MoE Routing" when `architecture-moe` already covers it, and do not
  add "Speculative Decoding" when `inference-serving-kernels` covers it.
- The new category has a clear boundary against every existing category and
  would be useful as a filter for readers, not just as an internal label.
- The category name is specific enough to guide assignment. Avoid vague buckets
  such as "misc", "other", "advanced", "optimization", or "systems".

If a new category is justified:

1. Add a new numbered entry to the category vocabulary in this file.
2. Give it a stable kebab-case slug. Do not rename or reuse an existing slug.
3. Include a short definition plus **Use when**, **Includes**, **Excludes**, and
   **Examples**.
4. Add the category to the quick-reference table.
5. Add a row to the change log. Include the date, slug, reason, and
   representative techniques in the existing columns.
6. Introduce it in the database in the same change. Never let the database use
   a category that is absent from this file.

If a category becomes obsolete, keep its slug reserved for history and document
the replacement mapping. Do not silently delete it or reassign its slug to a new
concept.

### Template for a new category

```markdown
### N. `new-category-slug` - New Category Name

**Use when:** the technique's primary contribution is ...

**Includes:**

- ...
- ...

**Excludes:**

- ...: use `existing-category`
- ...: use `existing-category`

**Examples:**

- Technique title
- Technique title
```

## Database structure

The database includes the category tables below. They are part of schema
version 2, are created with the rest of the schema by
`search_techniques.py build`, and are initially empty. This section documents
the actual contract for writing assignments.

Use a lookup table and a join table rather than storing category names inside
`techniques`:

```sql
CREATE TABLE categories (
    id   INTEGER PRIMARY KEY,
    slug TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL
) STRICT;

CREATE TABLE technique_categories (
    technique_id INTEGER NOT NULL REFERENCES techniques(id) ON DELETE CASCADE,
    category_id  INTEGER NOT NULL REFERENCES categories(id),
    ordinal      INTEGER NOT NULL CHECK (ordinal BETWEEN 1 AND 5),
    PRIMARY KEY (technique_id, category_id),
    UNIQUE (technique_id, ordinal)
) STRICT;

CREATE INDEX technique_categories_by_category
    ON technique_categories (category_id, technique_id);

CREATE TRIGGER technique_categories_max_five
BEFORE INSERT ON technique_categories
WHEN (SELECT COUNT(*) FROM technique_categories WHERE technique_id = NEW.technique_id) >= 5
BEGIN
    SELECT RAISE(ABORT, 'a technique may have at most 5 categories');
END;

CREATE TRIGGER technique_categories_max_five_update
BEFORE UPDATE OF technique_id ON technique_categories
WHEN NEW.technique_id <> OLD.technique_id
 AND (SELECT COUNT(*) FROM technique_categories WHERE technique_id = NEW.technique_id) >= 5
BEGIN
    SELECT RAISE(ABORT, 'a technique may have at most 5 categories');
END;
```

- `categories.slug` is the stable key. `categories.name` mirrors the display
  name in the quick-reference table and can change.
- Add a `categories` row only after adding the category to this document. A
  category that exists only in the database is not valid.
- `ordinal` starts at 1 for the primary category and preserves relevance order.
  The `CHECK` constraint limits it to 1 through 5.
- The triggers enforce the upper bound of five categories. The database does
  not enforce a minimum, so the categorization pass must ensure every technique
  has at least one category.
- The uniqueness constraints prevent duplicate categories and duplicate
  ordinals for the same technique.
- Deleting a technique cascades to its category links. A `categories` row that
  is still referenced cannot be deleted; retain obsolete slugs for history and
  document any replacement mapping.
- A rebuild from `techniques.md` replaces the database and creates these tables
  empty. Reapply category assignments after a rebuild, or extend the build to
  carry them over.

Update this file whenever the category vocabulary changes, including any
definition clarification that affects assignment decisions.

## Backfill workflow

When categorizing existing rows:

1. Read rows in `id` order, in batches. Use `title`, `summary`, and `detail`.
2. Assign categories from this vocabulary, primary category first.
3. Validate that each row has 1 to 5 unique categories and that every slug is
   documented here.
4. If a new category is genuinely required, add it to this file in the same
   change before or alongside the database write.
5. Insert any new `categories` rows, then write all `technique_categories`
   rows in one transaction with `PRAGMA foreign_keys = ON`.
6. Run the validation queries below and spot-check ambiguous rows against the
   boundary rules.
7. Do not change `title`, `summary`, `detail`, or `embedding` as part of a
   categorization-only pass.

Validation queries:

```sql
-- Every technique must have at least one category.
SELECT t.id, t.slug
FROM techniques AS t
LEFT JOIN technique_categories AS tc ON tc.technique_id = t.id
WHERE tc.technique_id IS NULL;

-- No technique may have more than five categories.
SELECT technique_id, COUNT(*) AS category_count
FROM technique_categories
GROUP BY technique_id
HAVING category_count > 5;

-- Category distribution, useful for spotting an accidental new bucket.
SELECT c.slug, COUNT(*) AS technique_count
FROM technique_categories AS tc
JOIN categories AS c ON c.id = tc.category_id
GROUP BY c.slug
ORDER BY technique_count DESC, c.slug;
```

## Checklist before writing assignments

- [ ] The technique has 1 to 5 categories.
- [ ] The primary category is first.
- [ ] No category appears twice on the same technique.
- [ ] Every slug is documented in this file.
- [ ] The assignment follows the boundary rules where categories overlap.
- [ ] Any new category is documented here with a definition, quick-reference
      entry, and change-log entry.
- [ ] The pass did not modify technique text or embeddings.

## Change log

| Date | Version | Change | Reason |
| --- | --- | --- | --- |
| 2026-12-07 | 1 | Added the initial 10-category vocabulary and assignment rules. | Initial categorization pass for the 219 existing techniques. |
| 2026-12-07 | 2 | Added the `categories` and `technique_categories` tables, index, and five-category triggers. The tables are empty; no assignments were added. | Make the documented category structure available in SQLite. |
