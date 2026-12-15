# LLM Engineering Techniques — Agent Guide

This repository is a local, deterministic planning system and searchable catalog (`techniques.sqlite3`, schema v3) for a coding agent designing, training, evaluating, and serving an LLM. Database tables, SQL patterns, and write transactions live separately in [`SCHEMA.md`](SCHEMA.md).

## Workspace map

- `techniques.sqlite3` — 270 techniques with full detail, 768-d L2-normalized embeddings, 844 citations across 319 resources, 10 categories, 15 decision groups, 11 lifecycle stages, per-technique planning guidance, 406 relationship edges, and 3 explicit external requirements.
- `SCHEMA.md` — SQLite schema (v2 + v3), SQL query recipes, and transactional update rules.
- `planner.py` — offline planning engine (`load_catalog`, `normalize_spec`, `plan`); usable directly in Python or via HTTP.
- `search_techniques.py` — CLI keyword (BM25/FTS5) and local CPU semantic search.
- `server.py` — local web UI (`http://127.0.0.1:8000`) and read-only JSON/planning HTTP API.
- `sources-15-dec-2026/` — cited research dossiers (one `README.md` per topic: DeepEP tail-signal stride, Infire RDMA hand-off, Activation Contexts, SoloSpec, LoopMax, latent sparse attention, QAD, NanoQuant, TipSweep, MoE top-k calibration, reward-signal audits, multi-agent vs single-agent, mixed-chip pools, RedRSI-Serve/FleetRSI, post-training RL guide, π²-Flow, DeepSeek style forensics), each cross-linked to its arXiv, GitHub, Hugging Face or vendor URLs.
- `source-*/` — cited LLM technical reports (Markdown and/or PDF). Web sources include [Seppia at 21a81fd](https://github.com/sfumato-ai/seppia/tree/21a81fd80afcd753911ef3d6288c83e8aa9ed01f), cited by commit-pinned file and line range. The Qwen4-35B-A3B and Inkling-2-Mini entries cite [Tenyak](https://github.com/shantanugoel/tenyak/tree/a308cd0ec24b2295ef65eca9300f8b561b6c096f), [llama.cpp](https://github.com/ggml-org/llama.cpp/pull/34412) and [mlx-serve](https://github.com/ddalcu/mlx-serve/tree/a5819e2b7cf397242709fbaa5326977a97357c57). Code citations pin commits and line ranges. Benchmark results published only in pull requests link to their descriptions or comments. The `qwen4_fast` entries cite [chenwainuo/qwen4_fast at d0e0fcf](https://github.com/chenwainuo/qwen4_fast/tree/d0e0fcf5b2a9223b30fd09f659c98610007fe9f5) by commit-pinned file and line range (README, BENCHMARKS, BENCHMARK_REPORT, AGENTS gates, PLE docs, serve/prefix-cache/CPU-MoE/SamLookup sources).
- `tests/fixtures/` & `tests/test_planning.py` — example specs (dense scratch, long-context MoE, checkpoint post-training, infeasible serving, underspecified, edge cases) and end-to-end checks.

## Using the catalog as a planner

### 1. Generate a plan (Python or HTTP)

Direct Python (preferred for agents; no server required):

```python
import sqlite3
from contextlib import closing
import planner

with closing(sqlite3.connect("file:techniques.sqlite3?mode=ro", uri=True)) as db:
    db.row_factory = sqlite3.Row
    catalog = planner.load_catalog(db)

result = planner.plan(spec, catalog)  # raises planner.SpecError on invalid spec
```

HTTP API (`python3 server.py --port 8000`):

- `POST /api/plan` — JSON spec (≤256 KiB) → structured plan (`400` with `{"errors":[...]}` on bad JSON/fields/units/IDs).
- `GET /api/catalog` — totals, sources, categories, decision groups (primary counts), lifecycle stages, relationship types, `mapping_version`.
- `GET /api/techniques` — filter/search via `q`, `mode=keyword|semantic`, `sort=relevance|title`, `source`, `category`, `decision_group`, `lifecycle_stage` (`400` on unknown slug).
- `GET /api/technique?slug=...` — full text, citations, categories, decision groups, lifecycle stages, `planning_guidance`, `relationships_out`/`relationships_in`.
- `GET /api/source?path=...&anchor=...` / `GET /api/pdf?path=...` — fetch cited report section or PDF.

### 2. Search and verify against source reports

```sh
# BM25 keyword search (default matches any term; --fts-query enables FTS5 phrases/AND/field filters)
python3 search_techniques.py search 'indexer warmup' --source source-3 --limit 5
python3 search_techniques.py search 'detail:"KL gradient"' --fts-query

# Semantic search (requires .venv + local Jina model)
.venv/bin/python search_techniques.py search 'convert a dense checkpoint to sparse attention' --mode semantic
```

Before adopting a recommended technique, inspect its `planning_guidance` (`problem`, `mechanism`, `inputs`, `implementation`, `outputs`, `costs`, `failure_modes`, `sensitivity`, `baseline`, `success_criteria`, `diagnostics`, `fallback`, `confidence`, `evidence_notes`), its relationship edges, and the cited section/page in `source-*/`.

### 3. Planner spec contract

Preserve **missing ≠ `false` ≠ unconstrained** — omit unknown fields rather than guessing. See `tests/fixtures/*.json` for working examples.

| Field | Allowed values / units |
| --- | --- |
| `starting_point` | `from_scratch` (default), `continued_pretraining`, `checkpoint_adaptation`, `post_training`, `serving_only` |
| `architecture` | `dense`, `moe`, `open` (`architecture_frozen: bool` for frozen checkpoints) |
| `total_parameters_billions`, `active_parameters_billions` | Positive numbers; `active <= total`; must match when `architecture="dense"` |
| `context_length_tokens`, `max_generation_tokens` | Positive numbers |
| `intended_use`, `target_capabilities` | Free text / list (used to gate post-training and detect underspecified specs) |
| `modalities` | List, default `["text"]`; vision activates on `image`/`video`/`vision` |
| `evaluation_suites`, `quality_floors` | Acceptance criteria (missing prompts baseline/holdout reminder) |
| `training_hardware`, `serving_hardware` | `{device_count, memory_gib_per_device, supported_precision[]}` |
| `target_precision` | `bf16`, `fp16`, `fp32`, `fp8`, `int8`, `int4`, `fp4`, `nvfp4` |
| `offload_allowed`, `quantization_allowed` | Booleans |
| `training_budget` / `time_budget` | `{amount > 0, unit}` — `usd|gpu_hours|flops` / `hours|days|weeks` |
| `priority`, `measured_bottlenecks`, `profile_available`, `speculative_decoding`, `available_teachers` | Gate signals (`priority`: e.g. `latency`, `throughput`) |
| `required_technique_ids`, `excluded_technique_ids`, `already_implemented_ids` | Lists of integer technique IDs (`required` and `excluded` must not overlap) |

Planner behavior & statuses:

- **Statuses:** `valid` | `conditional` (non-blocking missing inputs/assumptions listed) | `needs_input` (both `intended_use` and `target_capabilities` missing → returns evaluation spine + prioritized questions) | `blocked` (excluded prerequisite, unconditional conflict, or hard `requires` cycle, with `smallest_useful_changes`) | `infeasible` (proven lower bound violated).
- **Feasibility bound:** Weight-only lower bound `total_params_B * 1e9 * bytes_per_param / 1024^3` (excludes KV cache, activations, optimizer/runtime). MoE `active_parameters_billions` never substitutes for resident `total_parameters_billions`. Exceeding available device memory with `offload_allowed: false` and `quantization_allowed: false` returns `infeasible` plus minimal relaxations.
- **Pruning gates:** Low-bit requires non-bf16/fp16/fp32 `target_precision` or `quantization_allowed=true`; kernels require `measured_bottlenecks`/`profile_available` or (`priority` ∈ `latency|throughput` and `context >= 32768` or `total_params >= 20B`); speculative decoding requires `speculative_decoding=true` or (`priority="latency"` and `max_generation_tokens >= 512`); distillation requires `available_teachers`; sparse/long-context attention requires `context_length_tokens >= 16384` (when specified); vision/MoE/post-training follow modalities, architecture, capabilities, and `starting_point`.
- **Ordering:** Deterministic Kahn topological sort over `requires` + `precedes` (tie-broken by `technique_id`), outputting `parallel_level` for concurrent batches.

## Catalog taxonomy & reasoning rules

### Three orthogonal lenses (do not conflate)

| Lens | Question answered | Cardinality | Table |
| --- | --- | --- | --- |
| Categories (10) | What is the subject area? | 1–5 per technique (`ordinal` 1 = primary) | `technique_categories` |
| Decision groups (15) | What engineering decision does it change? | Exactly 1 primary + ≤2 secondary | `technique_groups` |
| Lifecycle stages (11) | When is it decided / implemented / validated? | Multiple, with `role` ∈ `decide|implement|validate` | `technique_stages` |

### Lifecycle stages & branching

```text
define-workload -> baseline-evaluation-setup -> feasibility-exploration
  -> baseline-design-freeze -> prototype-infrastructure -> small-controlled-studies
  -> pretraining-continued-training -> context-modality-adaptation
  -> post-training -> serving-validation -> final-comparison-release
```

- Evaluation spans all stages; reserve the final holdout at `baseline-evaluation-setup`.
- Checkpoint adaptation preserves frozen architecture unless an explicit conversion path exists (`checkpoint-conversion-path`).
- Serving-only skips training stages. Decide native multimodality at stages 3–5, not bolted on. Validate aggressive deployment quantization at stage 6 (training impact) and stage 10 (serving).

### Decision groups (15)

| # | Slug | Decision answered |
| --- | --- | --- |
| 1 | `evaluation-quality-transfer-cost` | How will quality, transfer, cost, and correctness be evaluated? |
| 2 | `pretraining-data-curriculum` | Which pretraining data, curriculum, scaling studies, and checkpoint selection strategy? |
| 3 | `multimodal-vision` | How will images and video be represented, trained, and processed? |
| 4 | `attention-position-longrange` | How will the model represent positions, attend, and retain long-range information? |
| 5 | `backbone-moe-stability` | Which backbone, residual paths, experts, routing, and stability controls? |
| 6 | `optimization-gradients` | How will parameters be optimized and gradients accumulated or exchanged? |
| 7 | `precision-lowbit` | Where can precision be reduced safely across training and inference? |
| 8 | `distributed-training-recovery` | How will distributed training fit, scale, recover, and resume? |
| 9 | `kernels-compiler-bottlenecks` | Which kernels and compiler optimizations address measured bottlenecks? |
| 10 | `sft-tasks-verifiers` | Which demonstrations, tasks, verifiers, interfaces, and SFT data teach target behaviors? |
| 11 | `policy-reward-reasoning-budget` | Which policy optimization, reward, and reasoning-budget methods? |
| 12 | `distillation-teachers` | How should teachers be selected and knowledge distilled? |
| 13 | `rollouts-sandboxes-async` | How will rollouts, sandboxes, and asynchronous training operate? |
| 14 | `speculative-decoding` | When is speculative decoding worthwhile and how is state restored? |
| 15 | `serving-state-topology` | How will inference state, caching, scheduling, and serving topology be managed? |

### Relationship types (8)

| Slug | Direction | Symmetric | Meaning |
| --- | --- | --- | --- |
| `requires` | dependent → prerequisite | no | Hard prerequisite; **must be acyclic**. |
| `benefits_from` | beneficiary → helper | no | Helpful co-technique or diagnostic aid, not a hard requirement. |
| `precedes` | earlier → later | no | Soft ordering constraint between stages/steps. |
| `validates` | test → technique tested | no | Measurement or probe that verifies the target technique. |
| `fallback_for` | fallback → recovered technique | no | Recovery/fallback option when target fails. |
| `alternative_to` | competing approaches | yes | Stored once (`from_id < to_id`), expanded both ways. |
| `conflicts_with` | incompatible in scope/conditions | yes | Stored once (`from_id < to_id`), expanded both ways. |
| `complements` | worth evaluating together | yes | Stored once (`from_id < to_id`), expanded both ways. |

### External requirements & evidence honesty

- **Explicit catalog gaps (`external_requirements`):** `tokenizer-design`, `data-rights-and-split-integrity`, `checkpoint-conversion-path`. Handle these explicitly in plans; never invent technique IDs for them.
- **Missing edge ≠ incompatible:** An absent relationship edge means *compatibility unknown*.
- **IDs are not order:** Never infer sequence or priority from neighboring technique IDs.
- **No fabricated or transferred numbers:** `evidence_status` is `reported` (traced to source citations), `inferred` (engineering judgment), or `unknown`. Quantitative claims remain bound to their source model, hardware, and workload — never transfer speedups across conditions or invent missing thresholds/hyperparameters.

## Maintaining and updating the catalog

Always open write connections with `PRAGMA foreign_keys = ON` and follow the transaction/embedding/integrity rules in [`SCHEMA.md`](SCHEMA.md).

> **Rebuild warning:** `search_techniques.py build` recreates a schema-v2 DB from scratch and wipes all category assignments and v3 planning tables. Always use targeted transactional updates directly on `techniques.sqlite3` (re-embedding `title + "\n\n" + summary + "\n\n" + detail` whenever text changes).

### Subject categories (10 — closed by default)

Assign **1–5 unique categories** per technique (prefer 1–3, smallest adequate set), ordered by relevance (`ordinal = 1` primary). Categorize the technique's primary lever, not its source report or context. Add a new category only if no combination of ≤5 existing slugs fits and the concept recurs across ≥2–3 rows; document it here and insert it in `categories` in the same change. Never rename or reuse obsolete slugs.

| Slug | Primary scope |
| --- | --- |
| `attention-sequence` | Token attention math, sparse/hybrid/block routing, indexers, positional encoding, recurrence, attention sinks/logit stability. |
| `architecture-moe` | Non-attention model components: MoE routing/experts/load balancing, activations, residual streams, norms, embeddings, multimodal encoders. |
| `kv-cache-long-context` | KV state storage, compression, sharing, quantization, tiering/offload, paging, prefix caching, recovery. |
| `training-optimization` | Optimizers (Muon, AdamW), LR schedules, scaling laws, init, gradient/loss stability, checkpoint merging, auxiliary objectives (e.g. MTP). |
| `quantization-low-precision` | FP4/FP8/NVFP4/mixed precision, PTQ/QAT, calibration, stochastic rounding, train/rollout/serve precision parity. |
| `distributed-training` | Training-time TP/PP/EP/CP, comm overlap, gradient/optimizer sharding, checkpointing/recovery, rank/NVLink placement, job control planes. |
| `inference-serving-kernels` | Prefill/decode scheduling & disaggregation, speculative decoding, serving parallelism, fused/megakernels, kernel compilation, deterministic decode. |
| `data-curation` | Pretraining mixtures, filtering, synthetic data generation, curricula, packing/masking, SFT/multilingual data construction. |
| `rl-distillation-agents` | RL algorithms/losses, rewards, async rollouts, reasoning-budget training, distillation/teachers, agent trajectories/harnesses/sandboxes. |
| `evaluation-benchmarking` | Benchmark design, held-out gates, scoring rubrics, cross-harness/long-context/coding/math/kernel evaluation. |

**Boundary rules when categories overlap** (assign both only if both genuinely apply):
1. *Attention math vs. KV storage:* scoring/token selection → `attention-sequence`; cache storage/movement/recovery → `kv-cache-long-context`.
2. *Model architecture vs. distributed placement:* model-level routing/experts → `architecture-moe`; cross-device placement/replication → `distributed-training`.
3. *Training vs. serving:* training changes → `training-optimization` / `distributed-training` / `rl-distillation-agents`; serving execution → `inference-serving-kernels`.
4. *Data vs. post-training:* constructing/filtering/packing data → `data-curation`; rewards/objectives/rollouts → `rl-distillation-agents`.
5. *Evaluation vs. diagnostics:* release gates/benchmarks → `evaluation-benchmarking`; optimization-only training probes → `training-optimization`.
6. *Quantization vs. subsystem:* low precision as main lever → `quantization-low-precision` + specific subsystem when coupled.
7. *Agent training vs. evaluation:* environments/trajectories/harnesses → `rl-distillation-agents`; benchmarks/scoring → `evaluation-benchmarking`.
8. *Algorithm vs. kernel:* new computation/selection rule → algorithmic category; scheduling/fusion/compilation → `inference-serving-kernels`.

### Planning metadata & verification

- `techniques.sqlite3` is the single source of truth for both v2 content/categories/citations and v3 planning tables (`technique_groups`, `technique_stages`, `technique_guidance`, `technique_relationships`).
- When adding or updating techniques, write directly to `techniques.sqlite3` inside a transaction with `PRAGMA foreign_keys = ON`. Assign `decision_groups` by the *decision changed* (not subject category): exactly 1 primary + ≤2 secondary. Respect edge direction invariants above (symmetric types stored once with `from_technique_id < to_technique_id`) and keep `requires` acyclic.
- Verify after any edit:

```sh
python3 tests/test_planning.py          # end-to-end DB + HTTP + planner + invariant tests
```

### Optional: local semantic search setup

The DB ships with embeddings from `jinaai/jina-embeddings-v2-base-en` (pinned revision `322d4d7e2f35e84137961a65af894fda0385eb7a`). To enable semantic search or re-embed edited techniques:

```sh
python3 -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements.txt huggingface_hub
hf download jinaai/jina-embeddings-v2-base-en model-w-mean-pooling.onnx tokenizer.json \
  --revision 322d4d7e2f35e84137961a65af894fda0385eb7a --local-dir models/jina-embeddings-v2-base-en
```
