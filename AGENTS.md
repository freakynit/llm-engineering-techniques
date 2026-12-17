# LLM Engineering Techniques — Agent Guide

This repository is a local, deterministic planning system and searchable catalog (`techniques.sqlite3`, schema v3) for a coding agent designing, training, evaluating, and serving an LLM. Database tables, SQL patterns, and write transactions live separately in [`SCHEMA.md`](SCHEMA.md); human setup instructions live in [`README.md`](README.md).

## Workspace map

- `techniques.sqlite3` — Single source of truth: 323 techniques with full detail, 768-d L2-normalized embeddings, citations across local reports/dossiers/web sources, 10 categories, 15 decision groups, 11 lifecycle stages, per-technique planning guidance, relationship edges, and 3 explicit external requirements.
- `docs/catalog-map.md` & `docs/catalog-map.json` — Generated one-line-per-technique map grouped by decision group (`id`, `slug`, stages, confidence, title) plus `external_requirements`. Cheap to scan in one read before fetching detail.
- `docs/groups/<slug>.md` — 15 generated decision-group briefs (decision answered, planner gate, member tradeoffs/skip reasons/failure modes, key relationships, and secondary members).
- `catalog_api.py` — Shared read-only query, planning, and doc-rendering layer backing all interfaces.
- `techniques_cli.py` — Unified read-only CLI (`catalog`, `search`, `get`, `related`, `group`, `source`, `plan`) with brief/full controls and all filters.
- `mcp_server.py` — Read-only stdio MCP server (official `mcp` v2 `MCPServer`) exposing catalog tools and `techniques://` resources.
- `generate_docs.py` — Deterministically regenerates `docs/` from `techniques.sqlite3` (`--check` verifies freshness).
- `planner.py` — Offline planning engine (`load_catalog`, `normalize_spec`, `plan`); usable directly in Python, CLI, MCP, or HTTP.
- `server.py` & `index.html` — Human-viewable local web dashboard (`http://127.0.0.1:8000`) and read-only JSON/planning HTTP API.
- `search_techniques.py` — Legacy keyword/semantic search script (retained for backwards compatibility; prefer `techniques_cli.py` or `mcp_server.py`).
- `SCHEMA.md` — SQLite schema (v2 + v3), SQL query recipes, and transactional update rules.
- `sources-15-dec-2026/` & `source-*/` — Cited local research dossiers and technical reports (Markdown and/or PDF), alongside commit-pinned web citations (e.g., Seppia, Tenyak, llama.cpp, mlx-serve, `qwen4_fast`, Quasar, qwengine, Betelgeuse).
- `tests/fixtures/` & `tests/test_planning.py` — Example specs and end-to-end invariant checks (DB, FTS5, docs freshness, planner, CLI, MCP, HTTP).

## Agent workflow: using this catalog for LLM tasks

When tasked with designing, training, adapting, evaluating, or optimizing an LLM, explore autonomously rather than jumping straight to full-text dumps:

1. **Orient at the map and group level first.**
   - Read [`docs/catalog-map.md`](docs/catalog-map.md) (or MCP `techniques://catalog-map`) to see the full landscape in one pass, then open the relevant [`docs/groups/`](docs/groups/) brief(s) (or `techniques_cli.py group <slug>` / MCP `get_group_brief`) to understand tradeoffs, skip reasons, and failure modes at the decision-group level.
2. **Run the planner early — and keep outputs lean.**
   - Translate only *known* user constraints into a planner spec (**missing ≠ `false` ≠ unconstrained** — omit unknown fields rather than guessing).
   - Start with `techniques_cli.py plan <spec.json> --summary` (or MCP `plan(spec, detail="summary")`) to inspect `status`, `feasibility`, `blockers`, `missing_inputs`, `external_requirements`, and step counts before drilling into a single `--stage` or `--decision-group`.
   - Respect `infeasible`, `blocked`, and `needs_input` statuses: surface missing inputs or minimal relaxations instead of silently assuming away hardware or budget limits.
3. **Narrow and verify before recommending.**
   - Use `techniques_cli.py search` (brief by default; supports empty query + filters, `--primary-only`, `--confidence`, `--mode semantic`) or MCP `search_techniques` to find candidates.
   - Fetch targeted fields via `techniques_cli.py get <slug-or-id> --brief` or `--sections guidance,relationships` (supports batch IDs/slugs) before pulling full `detail` prose.
   - Inspect `related <slug-or-id> --transitive-requires` (or MCP `get_related`) so hard prerequisites, validation probes (`validates`), alternatives, and conditional conflicts are never missed.
   - For critical decisions or quantitative claims, read the cited primary source section via `techniques_cli.py source "<path>#<anchor>"` (or MCP `get_source_section`) and keep numbers bound to their source model, hardware, and workload.

### Checklist before finishing an engineering recommendation or plan

- **Constraints & feasibility verified:** Checked weight-only memory lower bound (using resident `total_parameters_billions`, never MoE `active_parameters_billions`), precision, and frozen-checkpoint constraints.
- **Guidance inspected, not just titles:** Checked `skip_reasons`, `failure_modes`, `costs`, `baseline`, `success_criteria`, and `fallback` for every adopted technique.
- **Graph checked:** Accounted for `requires` prerequisites, `validates` probes/gates, `conflicts_with`, and notable `alternative_to` options (remembering that a missing edge means *compatibility unknown*, not incompatible).
- **Gaps & honesty preserved:** Handled applicable `external_requirements` (`tokenizer-design`, `data-rights-and-split-integrity`, `checkpoint-conversion-path`) explicitly, and avoided transferring speedups or thresholds across mismatched models/hardware/workloads.

## Interfaces (CLI, MCP, Python, HTTP)

### Unified CLI (`techniques_cli.py`)

```sh
# Overview of groups, stages, categories, sources, and external requirements
python3 techniques_cli.py catalog

# Keyword or semantic search + filters (brief by default; --full adds detail & citations)
python3 techniques_cli.py search 'indexer warmup' --source source-3 --limit 5
python3 techniques_cli.py search 'detail:"KL gradient"' --fts-query
python3 techniques_cli.py search --decision-group precision-lowbit --primary-only --confidence high
python3 techniques_cli.py search 'convert a dense checkpoint to sparse attention' --mode semantic

# Fetch one or more techniques by slug or numeric ID
python3 techniques_cli.py get 120 --brief
python3 techniques_cli.py get 1 2 3 --sections summary,guidance,relationships

# Deduplicated relationships + optional transitive hard-prerequisite chain
python3 techniques_cli.py related 3 --transitive-requires

# Decision-group brief (markdown or json)
python3 techniques_cli.py group precision-lowbit

# Cited source section (safe on missed anchors, PDFs, and commit-pinned web citations)
python3 techniques_cli.py source 'source-2/Kimi_K3_Technical_Report.md#621-capability-evaluation'

# Deterministic planner (file path or '-' for stdin; --summary | --brief | --full)
python3 techniques_cli.py plan tests/fixtures/A_small_dense_scratch.json --summary
python3 techniques_cli.py plan tests/fixtures/B_longcontext_moe.json --stage serving-validation
```

### MCP server (`mcp_server.py`)

Stdio server built on official `mcp` v2 (`MCPServer`; auto-reexecs into `.venv` when present):

- **Tools:** `list_groups`, `get_group_brief`, `search_techniques`, `get_technique`, `get_techniques`, `get_related`, `get_source_section`, `plan`
- **Resources:** `techniques://catalog-map`, `techniques://catalog-map.json`, `techniques://groups/{group_slug}`, `techniques://external-requirements`

### Direct Python & HTTP dashboard (`server.py`)

- **Direct Python:** Import `catalog_api` (`open_db`, `get_catalog`, `search_techniques`, `get_technique`, `get_related`, `get_source_section`, `run_plan`) or `planner` (`load_catalog`, `normalize_spec`, `plan`).
- **HTTP dashboard & API (`python3 server.py --port 8000`):**
  - `GET /` — interactive browser UI (`index.html`).
  - `GET /api/catalog`, `GET /api/techniques`, `GET /api/technique?slug=...`, `GET /api/source?path=...&anchor=...`, `GET /api/pdf?path=...`, `POST /api/plan` (accepts optional `?detail=summary|brief|full&stage=...&decision_group=...`).

## Planner spec contract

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
S1 define-workload -> S2 baseline-evaluation-setup -> S3 feasibility-exploration
  -> S4 baseline-design-freeze -> S5 prototype-infrastructure -> S6 small-controlled-studies
  -> S7 pretraining-continued-training -> S8 context-modality-adaptation
  -> S9 post-training -> S10 serving-validation -> S11 final-comparison-release
```

- Evaluation spans all stages; reserve the final holdout at `baseline-evaluation-setup`.
- Checkpoint adaptation preserves frozen architecture unless an explicit conversion path exists (`checkpoint-conversion-path`).
- Serving-only skips training stages. Decide native multimodality at stages 3–5, not bolted on. Validate aggressive deployment quantization at stage 6 (training impact) and stage 10 (serving).

### Decision groups (15)

| # | Slug | Decision answered | Brief |
| --- | --- | --- | --- |
| 1 | `evaluation-quality-transfer-cost` | How will quality, transfer, cost, and correctness be evaluated? | [brief](docs/groups/evaluation-quality-transfer-cost.md) |
| 2 | `pretraining-data-curriculum` | Which pretraining data, curriculum, scaling studies, and checkpoint selection strategy? | [brief](docs/groups/pretraining-data-curriculum.md) |
| 3 | `multimodal-vision` | How will images and video be represented, trained, and processed? | [brief](docs/groups/multimodal-vision.md) |
| 4 | `attention-position-longrange` | How will the model represent positions, attend, and retain long-range information? | [brief](docs/groups/attention-position-longrange.md) |
| 5 | `backbone-moe-stability` | Which backbone, residual paths, experts, routing, and stability controls? | [brief](docs/groups/backbone-moe-stability.md) |
| 6 | `optimization-gradients` | How will parameters be optimized and gradients accumulated or exchanged? | [brief](docs/groups/optimization-gradients.md) |
| 7 | `precision-lowbit` | Where can precision be reduced safely across training and inference? | [brief](docs/groups/precision-lowbit.md) |
| 8 | `distributed-training-recovery` | How will distributed training fit, scale, recover, and resume? | [brief](docs/groups/distributed-training-recovery.md) |
| 9 | `kernels-compiler-bottlenecks` | Which kernels and compiler optimizations address measured bottlenecks? | [brief](docs/groups/kernels-compiler-bottlenecks.md) |
| 10 | `sft-tasks-verifiers` | Which demonstrations, tasks, verifiers, interfaces, and SFT data teach target behaviors? | [brief](docs/groups/sft-tasks-verifiers.md) |
| 11 | `policy-reward-reasoning-budget` | Which policy optimization, reward, and reasoning-budget methods? | [brief](docs/groups/policy-reward-reasoning-budget.md) |
| 12 | `distillation-teachers` | How should teachers be selected and knowledge distilled? | [brief](docs/groups/distillation-teachers.md) |
| 13 | `rollouts-sandboxes-async` | How will rollouts, sandboxes, and asynchronous training operate? | [brief](docs/groups/rollouts-sandboxes-async.md) |
| 14 | `speculative-decoding` | When is speculative decoding worthwhile and how is state restored? | [brief](docs/groups/speculative-decoding.md) |
| 15 | `serving-state-topology` | How will inference state, caching, scheduling, and serving topology be managed? | [brief](docs/groups/serving-state-topology.md) |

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

## Maintaining and updating the catalog (complete-work checklist)

`techniques.sqlite3` is the single source of truth for all v2 content/embeddings/citations/categories and all v3 planning tables. Always open write connections with `PRAGMA foreign_keys = ON` and follow the transaction rules in [`SCHEMA.md`](SCHEMA.md).

> **Rebuild warning:** `search_techniques.py build` recreates a schema-v2 DB from scratch and wipes all category assignments and v3 planning tables. Never run `build` on an existing v3 database.

### End-to-end checklist when adding or editing techniques

Do **not** stop after inserting into `techniques` — a technique is incomplete until every item below is done:

1. **Deduplicate first:** Search existing entries (`docs/catalog-map.md`, `techniques_cli.py search`) to confirm whether to add a new technique or enrich an existing one.
2. **Core row + embedding (`techniques`):** Insert/update unique kebab-case `slug`, `title`, `summary`, `detail`, and the 768-d L2-normalized `embedding` computed with `.venv/bin/python` (`Embedder().encode([f"{title}\n\n{summary}\n\n{detail}"])`) in the same transaction. FTS5 triggers update keyword search automatically.
3. **Citations (`sources`, `technique_sources`):** Insert any new `sources` row (`markdown`, `pdf`, or commit-pinned `web` URL) before inserting ordered `technique_sources` rows (`ordinal` 1..N) with verified `anchor` / `anchor_page` and structured `references_json`. Verify local Markdown anchors resolve via `techniques_cli.py source "<path>#<anchor>"`.
4. **Categories (`technique_categories`):** Assign **1–5 unique categories** (`ordinal = 1` primary) from the 10 closed slugs below.
5. **Decision groups (`technique_groups`):** Assign **exactly 1 primary** (`is_primary = 1`) and 0–2 secondary (`is_primary = 0`) groups by *decision changed* (not subject category).
6. **Lifecycle stages (`technique_stages`):** Assign ≥1 stage with explicit `role` ∈ `decide|implement|validate`.
7. **Planning guidance (`technique_guidance`):** Populate a complete, substantive row across all guidance columns (`problem`, `mechanism`, `decision_changed`, `applicability`, `skip_reasons`, `required_capabilities`, `inputs`, `implementation`, `outputs`, `benefits`, `costs`, `failure_modes`, `sensitivity`, `baseline`, `success_criteria`, `diagnostics`, `fallback`, `confidence`, `evidence_notes`). Keep quantitative claims bound to source conditions; never invent thresholds.
8. **Relationships (`technique_relationships`):** Review neighboring techniques in the same and adjacent decision groups and add grounded edges (`requires`, `precedes`, `validates`, `benefits_from`, `alternative_to`, `conflicts_with`, `complements`, `fallback_for`). Enforce `from_technique_id < to_technique_id` for symmetric types, keep `requires` acyclic, and mark `evidence_status` honestly (`reported|inferred|unknown`).
9. **Regenerate derived docs:** Run `python3 generate_docs.py` so `docs/catalog-map.{md,json}` and `docs/groups/*.md` match `techniques.sqlite3`. Never edit files in `docs/` by hand.
10. **Run all integrity & end-to-end checks:**
    ```sh
    python3 generate_docs.py --check
    python3 tests/test_planning.py
    ```
    Also run SQLite FTS5 integrity check after bulk edits (see [`SCHEMA.md`](SCHEMA.md)).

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

### Local semantic search & MCP setup

The DB ships with embeddings from `jinaai/jina-embeddings-v2-base-en` (pinned revision `322d4d7e2f35e84137961a65af894fda0385eb7a`). To enable semantic search, re-embedding, and the MCP server:

```sh
python3 -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements.txt huggingface_hub
hf download jinaai/jina-embeddings-v2-base-en model-w-mean-pooling.onnx tokenizer.json \
  --revision 322d4d7e2f35e84137961a65af894fda0385eb7a --local-dir models/jina-embeddings-v2-base-en
```
