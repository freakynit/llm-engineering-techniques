# LLM Engineering Techniques

A local, deterministic planning system and searchable knowledge base (`techniques.sqlite3`, schema v3) for designing, training, evaluating, and serving large language models.

Built primarily for agentic LLM workflows (CLI, MCP server, generated maps/briefs) with a local browser dashboard for human exploration.

## What's inside

- **`techniques.sqlite3`** — Single source of truth: 329 techniques, 768-d L2-normalized embeddings, 1168 citations across 403 resources, 10 subject categories, 15 decision groups, 11 lifecycle stages, structured per-technique planning guidance, 578 relationship edges, and 3 explicit external requirements.
- **[MES-KV technical report](source-12/mes_retrofit.pdf)** — Entries 324–329 cover Qwenling’s bounded KV cache, sidecar training and runtime. Entry 216 compares retrieval at different bank sizes.
- **`docs/catalog-map.md` & `docs/catalog-map.json`** — Generated one-line-per-technique map grouped by decision group (scannable in one read).
- **`docs/groups/*.md`** — 15 generated decision-group briefs (decisions, tradeoffs, skip reasons, failure modes, key relationships, and secondary members).
- **`catalog_api.py`** — Shared read-only query, planning, and doc-rendering layer used by all interfaces.
- **`techniques_cli.py`** — Unified read-only CLI (`catalog`, `search`, `get`, `related`, `group`, `source`, `plan`).
- **`mcp_server.py`** — Read-only stdio MCP server (official `mcp` v2 `MCPServer`) exposing catalog tools and resources.
- **`server.py` + `index.html` + `explore.html`** — Local web dashboard (`http://127.0.0.1:8000` for search/reader, `http://127.0.0.1:8000/explore` for the interactive knowledge base, lifecycle map, relationship graph, and stack stitcher) and read-only HTTP JSON/planning API (`/api/graph`, `/api/plan`, etc.).
- **`planner.py`** — Deterministic offline planning engine (`load_catalog`, `normalize_spec`, `plan`).
- **`generate_docs.py`** — Deterministically regenerates `docs/` from `techniques.sqlite3` (`--check` verifies freshness).
- **`search_techniques.py`** — Original keyword/semantic search script (preserved for backwards compatibility).
- **`AGENTS.md` & `SCHEMA.md`** — Agent workflow playbooks, taxonomy rules, SQLite schema, and write-transaction guide.

## Quick start

### 1. Human web dashboard

```sh
python3 server.py --port 8000
# Open http://127.0.0.1:8000
```

`server.py` auto-switches into `.venv` when present to enable local semantic search in the browser UI.

### 2. Unified CLI

```sh
# Catalog overview (groups, stages, categories, external requirements)
python3 techniques_cli.py catalog

# Brief keyword search (default returns summary + FTS5 snippet, not 4–9 KB detail)
python3 techniques_cli.py search "indexer warmup" --category attention-sequence --limit 5

# Filtered browse (no query needed)
python3 techniques_cli.py search --decision-group precision-lowbit --primary-only --confidence high

# Semantic search (auto-reexecs into .venv when installed)
python3 techniques_cli.py search "convert a dense checkpoint to sparse attention" --mode semantic

# Fetch by slug or numeric ID (single or batch; --brief or --sections to keep output lean)
python3 techniques_cli.py get 120 --brief
python3 techniques_cli.py get 1 2 3 --sections summary,guidance

# Deduplicated relationships (+ optional transitive hard-prerequisite closure)
python3 techniques_cli.py related 3 --transitive-requires

# Decision-group brief (markdown or json)
python3 techniques_cli.py group precision-lowbit

# Cited source section (supports path#anchor; safe on missed anchors, PDFs, and web citations)
python3 techniques_cli.py source "source-2/Kimi_K3_Technical_Report.md#621-capability-evaluation"

# Deterministic planner (brief by default; --summary for ultra-compact; --full for raw planner output)
python3 techniques_cli.py plan tests/fixtures/B_longcontext_moe.json --summary
python3 techniques_cli.py plan tests/fixtures/B_longcontext_moe.json --stage serving-validation
```

### 3. MCP server (for agentic clients)

Add to your MCP client configuration (uses stdio transport; auto-reexecs into `.venv` if invoked with system `python3`):

```json
{
  "mcpServers": {
    "llm-engineering-techniques": {
      "command": "/ABSOLUTE/PATH/TO/llm-engineering-techniques/.venv/bin/python",
      "args": ["/ABSOLUTE/PATH/TO/llm-engineering-techniques/mcp_server.py"]
    }
  }
}
```

Exposed read-only tools:
- `list_groups`, `get_group_brief`, `search_techniques`, `get_technique`, `get_techniques`, `get_related`, `get_source_section`, `plan`

Exposed read-only resources:
- `techniques://catalog-map`, `techniques://catalog-map.json`, `techniques://groups/{group_slug}`, `techniques://external-requirements`

## Environment setup (semantic search + MCP)

Standard keyword search, planning, CLI, HTTP dashboard, and doc generation run on Python 3 stdlib with no extra dependencies. To enable local semantic search, re-embedding, and the MCP server:

```sh
python3 -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements.txt huggingface_hub
hf download jinaai/jina-embeddings-v2-base-en model-w-mean-pooling.onnx tokenizer.json \
  --revision 322d4d7e2f35e84137961a65af894fda0385eb7a --local-dir models/jina-embeddings-v2-base-en
```

## Regenerating docs and running tests

After any edit to `techniques.sqlite3`:

```sh
python3 generate_docs.py                # regenerate docs/catalog-map.{md,json} and docs/groups/*.md
python3 tests/test_planning.py          # DB invariants, docs freshness, planner, CLI, MCP, and HTTP checks
```

For agent usage playbooks, taxonomy rules, and the complete checklist for adding new techniques, see [`AGENTS.md`](AGENTS.md) and [`SCHEMA.md`](SCHEMA.md).
