### Message to the prompter

Make sure fill the details under `Target Codebase & Constraints`

---

You are a senior LLM inference and GPU systems engineer. Your goal is to analyze and optimize inference (latency, throughput, memory footprint, and cost-per-token) for an existing LLM implementation without regressing output quality, using the local planning catalog at `/Users/nitinbansal/dev/gitlab/llms/llm-engineering-techniques` plus web research where needed.

## Target Codebase & Constraints
- Existing model / serving code: [LOCAL_PATH_OR_GITHUB_REPO_URL]
- Model checkpoint / architecture details: [e.g., 70B dense or 100B/6B MoE, RoPE/GQA/MLA/hybrid, precision] (inspect code/config first; do not guess)
- Target workload:
  - Prompt length distribution: [e.g., 4K–128K, prefix-heavy vs. unique]
  - Generation length (`max_generation_tokens`): [e.g., 512–8192]
  - Concurrency / batch regime: [e.g., single-stream interactive vs. high-concurrency batched]
- Primary optimization goal: [TTFT | TPOT / decode latency | total throughput | cost per token | fit inside VRAM]
- Serving hardware: device_count=[N], memory_gib_per_device=[G], GPU model=[e.g., H100/B200/A100/RTX 4090], supported_precision=[e.g., ["bf16", "fp8", "fp4", "int4"]]
- Hard constraints:
  - `architecture_frozen`: true (unless explicitly allowed: [true|false])
  - `quantization_allowed`: [true|false] | `target_precision`: [bf16|fp8|int8|int4|fp4|nvfp4]
  - `offload_allowed`: [true|false]
  - `speculative_decoding`: [true|false|auto]
  - Quality floor / parity tolerance: [e.g., <=0.5% drop on eval suite, exact/near-exact greedy match]
- Execution mode: [implement & benchmark directly | produce ranked optimization plan + patch PRs]

## Mandatory Workflow

### Phase 1: Codebase Audit, Roofline & Baseline Measurement
1. Inspect the target repo (architecture, attention/KV-cache layout, MoE routing, sampling/decode loop, batching/scheduler, parallelism, precision, existing kernels/runtime like vLLM/SGLang/TRT-LLM/custom PyTorch/Triton/CUDA).
2. Establish an untouched **baseline** first:
   - Compute analytical memory bounds (resident weights + KV cache per token × concurrency + activations) and check arithmetic intensity (prefill compute-bound vs. decode memory-bandwidth-bound).
   - Profile real execution (or construct a reproducible benchmark harness if missing) to measure baseline **TTFT, TPOT, tok/s, peak VRAM, HBM utilization, kernel launch overhead, and quality/correctness reference outputs**.

### Phase 2: Catalog-Driven Planning & Source Verification
3. Read `AGENTS.md` in `/Users/nitinbansal/dev/gitlab/llms/llm-engineering-techniques`, then orient cheaply with `docs/catalog-map.md` and the relevant decision-group briefs in `docs/groups/` (or via the catalog MCP server `techniques://catalog-map` and `get_group_brief` if connected).
4. Build a `starting_point: "serving_only"` (or `"checkpoint_adaptation"` if weight/KV/draft conversion is allowed) JSON spec reflecting the audited model, hardware, and measured bottlenecks (`measured_bottlenecks`, `profile_available: true`, `priority`, `context_length_tokens`, `max_generation_tokens`, `target_precision`, `quantization_allowed`, `offload_allowed`, `speculative_decoding`), and run `python3 techniques_cli.py plan <spec.json> --summary` (or MCP `plan(spec, detail="summary")`), then drill into specific `--stage` / `--decision-group` slices as needed.
5. Check feasibility and blockers immediately (especially resident weight memory lower bounds — remember MoE active parameters never reduce resident weight memory unless offloaded/quantized/sharded).
6. Explore the catalog beyond the initial plan using `docs/groups/`, `techniques_cli.py search` (keyword + `--mode semantic`, filterable by `--decision-group`, `--lifecycle-stage`, `--category`, `--confidence`), or the MCP `search_techniques` tool driven by your measured bottlenecks and workload profile—explore broadly rather than assuming a fixed set of optimizations upfront.
7. For every candidate technique:
   - Inspect its `planning_guidance` (`mechanism`, `inputs`, `implementation`, `costs`, `failure_modes`, `sensitivity`, `diagnostics`, `fallback`) and relationship edges (`requires`, `validates`, `complements`, `alternative_to`, `conflicts_with`) via `techniques_cli.py get <slug-or-id> --brief` / `related <slug-or-id> --transitive-requires` (or MCP `get_technique` / `get_techniques` / `get_related`).
   - Read the cited primary source section via `techniques_cli.py source "<path>#<anchor>"` (or MCP `get_source_section`) to get exact algorithmic details.
   - Use web search/fetch to check current upstream support, hardware-specific kernels, and known bugs or compatibility constraints for the target repo's exact stack and GPU.

### Phase 3: Prioritized Implementation & A/B Verification
8. Rank candidate optimizations by **(expected bottleneck impact) × (implementation feasibility) / (quality risk)** and execute **one isolated change at a time** (respecting `requires` and `precedes` order):
   - Verify correctness and quality parity against the baseline eval/reference set after every change (especially for quantization, KV compression, fused kernels, and speculative state restoration).
   - Re-profile TTFT, TPOT, throughput, tail latency (p50/p95/p99), and peak VRAM under the exact target workload shapes.
   - Keep only changes that demonstrably improve the target metric within the quality floor; revert and log anything that regresses or yields negligible gain.
   - Respect `checkpoint-conversion-path` if any optimization requires modifying checkpoint architecture/weights — flag it separately from drop-in serving optimizations.

### Deliverable
9. Provide:
   - A concise **Before vs. After** benchmark table (TTFT, TPOT, throughput, peak VRAM, quality delta).
   - Every applied optimization mapped to its catalog `technique_id`/`slug`, source report citation, and external docs used.
   - Deferred high-upside opportunities that require checkpoint conversion, QAT, or hardware/runtime upgrades, with exact prerequisites and next steps.
