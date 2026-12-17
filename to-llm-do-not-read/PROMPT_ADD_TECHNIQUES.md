### Message to the prompter

Fill in `Source(s)` below before sending.

---

Add new LLM engineering techniques, tricks, and empirical findings to this repository's catalog (`techniques.sqlite3`) from the source(s) below.

## Source(s)
- [URL / GitHub repo / arXiv link / local PDF or Markdown path]
- Optional notes: [any scope preferences or omit]

## Required Workflow (Follow Strictly in Order)

### 1. Read Repo Rules First
- Read `AGENTS.md` and `SCHEMA.md` completely before touching any file.
- **Never** run `search_techniques.py build` (it wipes categories and all schema-v3 planning tables).
- If cloning a remote repo temporarily, clone it outside the workspace (e.g., `/tmp/` or a scratch directory), never inside this repo.

### 2. Extract & Audit Against the Existing Catalog
- Thoroughly inspect the source (report/paper sections, docs, code, patches, benchmarks, and documented pitfalls).
- If the source ships a technical report PDF or Markdown, save it into the next `source-<N>/` folder and cite exact sections/pages (`source-<N>/...#page=...`). For repo-only or web-only material, cite exact web URLs (mixing local report citations and web URLs when helpful).
- Before creating any new technique, **check `docs/catalog-map.md` and search the catalog** (`python3 techniques_cli.py search ...` in both keyword and `--mode semantic`, or SQL/MCP) for duplicates or overlaps:
  - **Merge/update existing entries** when the source extends, operationalizes, or adds a critical pitfall or counterexample to an existing technique.
  - **Create new entries** only for genuinely distinct techniques.
- If anything about scope or source storage is ambiguous, **ask me before editing the database**.

### 3. Follow Taxonomy, Schema & Evidence Rules
For every **new** technique:
- **Text:** Write clear, concrete `title`, `summary`, and `detail` (Markdown). Keep quantitative claims bound to their source model, hardware, and workload—never fabricate numbers or transfer speedups across conditions.
- **Categories (`technique_categories`):** Assign 1–3 (max 5) existing slugs from `AGENTS.md` in relevance order (`ordinal = 1` primary). Do not invent new categories unless the `AGENTS.md` criteria are met.
- **Decision groups (`technique_groups`):** Assign **1 primary** (`is_primary = 1`) + 0–2 secondary (`is_primary = 0`) from the groups in `AGENTS.md`, based on the *engineering decision changed*.
- **Lifecycle stages (`technique_stages`):** Assign applicable stages with `role` ∈ `decide | implement | validate`.
- **Planning guidance (`technique_guidance`):** Fill all 19 columns substantively (`problem`, `mechanism`, `decision_changed`, `applicability`, `skip_reasons`, `required_capabilities`, `inputs`, `implementation`, `outputs`, `benefits`, `costs`, `failure_modes`, `sensitivity`, `baseline`, `success_criteria`, `diagnostics`, `fallback`, `confidence`, `evidence_notes`).
- **Relationships (`technique_relationships`):** Link to relevant existing and new techniques using the 8 relationship types:
  - Symmetric types (`alternative_to`, `conflicts_with`, `complements`): store **once** with `from_technique_id < to_technique_id`.
  - Hard prerequisites (`requires`): **must remain acyclic** (no cycles, no self-edges).
  - Set `evidence_status` honestly (`reported | inferred | unknown`).

### 4. Apply Updates Atomically to `techniques.sqlite3`
- Write directly to `techniques.sqlite3` in a single Python script using `.venv/bin/python` with `PRAGMA foreign_keys = ON`.
- **Embeddings:** For **every new AND every edited** technique, compute its 768-d L2-normalized embedding with `Embedder().encode([title + "\n\n" + summary + "\n\n" + detail])` from `search_techniques.py` and write it in the same transaction.
- Insert new `sources` rows before inserting `technique_sources` citations (`anchor`, `anchor_page`, `references_json`). Verify every local Markdown anchor resolves via `python3 techniques_cli.py source "<path>#<anchor>"`.
- Update `technique_guidance` for any merged/updated existing techniques when new failure modes or evidence were added.

### 5. Regenerate Docs & Update References
- Regenerate `docs/catalog-map.md`, `docs/catalog-map.json`, and `docs/groups/*.md` by running `python3 generate_docs.py` (never edit files under `docs/` by hand).
- Update source notes/totals in `SCHEMA.md` (and `AGENTS.md`/`README.md` only if a new notable source collection or workflow change was added).
- Update `to-llm-do-not-read/` prompt files only if the workflow itself changes (keep prompts non-steering—do not hardcode lists of techniques or categories).

### 6. Mandatory Verification (Do Not Skip)
Run and confirm all pass before finishing:
1. SQLite integrity: `PRAGMA integrity_check` (`ok`), `PRAGMA foreign_key_check` (empty), and FTS5 integrity check (`INSERT INTO techniques_fts(techniques_fts, rank) VALUES ('integrity-check', 1)`).
2. Docs freshness: `python3 generate_docs.py --check`.
3. End-to-end test suite: `python3 tests/test_planning.py` (`ALL CHECKS PASSED` — verifies DB invariants, docs freshness, unified CLI, MCP server, planner, and HTTP dashboard).
4. Smoke test keyword and semantic search (`python3 techniques_cli.py search ...` and `--mode semantic`), `techniques_cli.py get <slug> --brief`, `techniques_cli.py related <slug> --transitive-requires`, and `techniques_cli.py plan <spec.json> --summary` on a relevant spec to verify the new techniques surface properly.
5. Check `git status` to ensure no temporary/cloned files leaked into the workspace.
