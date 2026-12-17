"""Shared read-only query, planning, and doc-generation layer for the techniques catalog.

Used by server.py (HTTP dashboard/API), techniques_cli.py (unified CLI),
mcp_server.py (FastMCP stdio server), and generate_docs.py (docs/ artifacts).
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sqlite3
import sys
from collections import defaultdict, deque
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote

import planner
from search_techniques import (
    DATABASE,
    MODEL_DIR,
    MODEL_FILE,
    ROOT,
    SOURCE_FILTER,
    Embedder,
    citation_rows,
    search_semantic as _search_semantic_raw,
)

SYMMETRIC_REL_TYPES = {"alternative_to", "conflicts_with", "complements"}
VALID_SECTIONS = frozenset({"summary", "detail", "guidance", "relationships", "sources", "taxonomy"})
BRIEF_SECTIONS = frozenset({"summary", "taxonomy", "guidance"})
VALID_CONFIDENCES = frozenset({"high", "medium", "low"})

# Concise human/agent summary of planner.py gating rules per decision group.
GROUP_PLANNER_GATES = {
    "evaluation-quality-transfer-cost": "Always active (baseline evaluation spine, even on underspecified specs).",
    "pretraining-data-curriculum": "Active for from_scratch and continued_pretraining; skipped for checkpoint_adaptation, post_training, and serving_only.",
    "multimodal-vision": "Active only when modalities includes image, video, or vision.",
    "attention-position-longrange": "Active for from_scratch/continued_pretraining (skipped for frozen checkpoint_adaptation); sparse/long-context entries gate on context_length_tokens >= 16384 when specified.",
    "backbone-moe-stability": "Active for from_scratch/continued_pretraining; skipped for frozen checkpoints or dense architecture (except non-MoE entries).",
    "optimization-gradients": "Active for training starting points; skipped for serving_only.",
    "precision-lowbit": "Gated on non-bf16/fp16/fp32 target_precision or quantization_allowed=true (otherwise conditional branch).",
    "distributed-training-recovery": "Active for pretraining/checkpoint adaptation; skipped for post_training and serving_only.",
    "kernels-compiler-bottlenecks": "Gated on measured_bottlenecks/profile_available, or priority in {latency, throughput} with context >= 32768 or total_parameters >= 20B.",
    "sft-tasks-verifiers": "Active for post_training; for from_scratch, gated on target_capabilities/intended_use mentioning agent/coding/chat/reason/instruction/tool; skipped for serving_only.",
    "policy-reward-reasoning-budget": "Active for post_training; for from_scratch, gated on capability signals; skipped for serving_only.",
    "distillation-teachers": "Gated on available_teachers being provided; skipped for serving_only.",
    "rollouts-sandboxes-async": "Active for post_training; for from_scratch, gated on capability signals; skipped for serving_only.",
    "speculative-decoding": "Gated on speculative_decoding=true or (priority='latency' and max_generation_tokens >= 512).",
    "serving-state-topology": "Active across workflows when serving/deployment is in scope.",
}


class CatalogError(Exception):
    """Structured error shared across HTTP, CLI, and MCP adapters."""

    def __init__(self, message: str, *, code: str = "bad_request", http_status: int = 400, details=None):
        super().__init__(message)
        self.code = code
        self.http_status = http_status
        self.details = details


def has_embedding_dependencies() -> bool:
    return all(importlib.util.find_spec(name) for name in ("numpy", "onnxruntime", "tokenizers"))


def semantic_available() -> bool:
    return has_embedding_dependencies() and MODEL_FILE.is_file() and (MODEL_DIR / "tokenizer.json").is_file()


def venv_python() -> Path:
    venv = ROOT / ".venv"
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def reexec_into_venv(script_path: Path, argv: list[str]) -> None:
    """Re-exec under .venv if available and current interpreter lacks .venv packages."""
    executable = venv_python()
    venv = ROOT / ".venv"
    if Path(sys.prefix).resolve() != venv.resolve() and executable.is_file():
        os.execv(str(executable), [str(executable), str(Path(script_path).resolve()), *argv])


@contextmanager
def open_db(database: Path | str = DATABASE):
    db_path = Path(database).resolve()
    if not db_path.is_file():
        raise CatalogError(f"Database not found: {db_path}", code="not_found", http_status=404)
    conn = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def _has_planning_tables(db: sqlite3.Connection) -> bool:
    return db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='decision_groups'"
    ).fetchone() is not None


def category_map(db: sqlite3.Connection) -> dict[int, list[dict]]:
    categories: dict[int, list[dict]] = {}
    for row in db.execute(
        """
        SELECT tc.technique_id, c.slug, c.name
        FROM technique_categories AS tc
        JOIN categories AS c ON c.id = tc.category_id
        ORDER BY tc.technique_id, tc.ordinal
        """
    ):
        categories.setdefault(row["technique_id"], []).append(
            {"slug": row["slug"], "name": row["name"]}
        )
    return categories


def group_map(db: sqlite3.Connection) -> dict[int, list[dict]]:
    groups: dict[int, list[dict]] = {}
    if not _has_planning_tables(db):
        return groups
    for row in db.execute(
        """
        SELECT tg.technique_id, g.slug, g.name, tg.is_primary
        FROM technique_groups AS tg
        JOIN decision_groups AS g ON g.id = tg.group_id
        ORDER BY tg.technique_id, tg.is_primary DESC, g.ordinal, g.slug
        """
    ):
        groups.setdefault(row["technique_id"], []).append(
            {"slug": row["slug"], "name": row["name"], "is_primary": bool(row["is_primary"])}
        )
    return groups


def stage_map(db: sqlite3.Connection) -> dict[int, list[dict]]:
    stages: dict[int, list[dict]] = {}
    if not _has_planning_tables(db):
        return stages
    for row in db.execute(
        """
        SELECT ts.technique_id, s.slug, s.name, s.ordinal, ts.role
        FROM technique_stages AS ts
        JOIN lifecycle_stages AS s ON s.id = ts.stage_id
        ORDER BY ts.technique_id, s.ordinal, ts.role
        """
    ):
        stages.setdefault(row["technique_id"], []).append(
            {"stage": row["slug"], "name": row["name"], "ordinal": row["ordinal"], "role": row["role"]}
        )
    return stages


def confidence_map(db: sqlite3.Connection) -> dict[int, str | None]:
    if not _has_planning_tables(db):
        return {}
    return {
        row["technique_id"]: row["confidence"]
        for row in db.execute("SELECT technique_id, confidence FROM technique_guidance")
    }


def get_catalog(db: sqlite3.Connection, *, semantic: bool | None = None) -> dict:
    sources = [
        dict(row)
        for row in db.execute(
            """
            SELECT s.source_key, MIN(s.title) AS title, COUNT(DISTINCT ts.technique_id) AS count
            FROM sources s
            JOIN technique_sources ts ON ts.source_path = s.path
            GROUP BY s.source_key
            ORDER BY CASE WHEN s.source_key LIKE 'source-%'
                          THEN CAST(substr(s.source_key, 8) AS REAL) END NULLS LAST, s.source_key
            """
        )
    ]
    categories = [
        dict(row)
        for row in db.execute(
            """
            SELECT c.slug, c.name, COUNT(DISTINCT tc.technique_id) AS count
            FROM categories AS c
            LEFT JOIN technique_categories AS tc ON tc.category_id = c.id
            GROUP BY c.id
            ORDER BY c.id
            """
        )
    ]
    total = db.execute("SELECT COUNT(*) FROM techniques").fetchone()[0]
    result = {
        "total": total,
        "sources": sources,
        "categories": categories,
        "semantic": semantic_available() if semantic is None else bool(semantic),
    }
    if _has_planning_tables(db):
        result["decision_groups"] = [
            {
                **dict(r),
                "planner_gate": GROUP_PLANNER_GATES.get(r["slug"], ""),
            }
            for r in db.execute(
                """
                SELECT g.slug, g.name, g.description, g.inclusion, g.ordinal,
                       COUNT(tg.technique_id) AS count,
                       (SELECT COUNT(*) FROM technique_groups tg2
                        WHERE tg2.group_id = g.id AND tg2.is_primary = 0) AS secondary_count
                FROM decision_groups g
                LEFT JOIN technique_groups tg ON tg.group_id = g.id AND tg.is_primary = 1
                GROUP BY g.id
                ORDER BY g.ordinal
                """
            )
        ]
        result["lifecycle_stages"] = [
            {**dict(r), "code": f"S{r['ordinal']}"}
            for r in db.execute(
                "SELECT slug, name, description, ordinal FROM lifecycle_stages ORDER BY ordinal"
            )
        ]
        result["relationship_types"] = [
            dict(r)
            for r in db.execute(
                "SELECT slug, name, symmetric, description FROM relationship_types ORDER BY slug"
            )
        ]
        result["external_requirements"] = [
            dict(r)
            for r in db.execute(
                """
                SELECT e.slug, e.title, e.description, s.slug AS stage_slug
                FROM external_requirements e
                LEFT JOIN lifecycle_stages s ON s.id = e.stage_id
                ORDER BY COALESCE(s.ordinal, 999), e.slug
                """
            )
        ]
        mv = db.execute("SELECT value FROM planning_meta WHERE key='mapping_version'").fetchone()
        result["mapping_version"] = int(mv[0]) if mv else None
        result["relationships_count"] = db.execute(
            "SELECT COUNT(*) FROM technique_relationships"
        ).fetchone()[0]
    else:
        result["decision_groups"] = []
        result["lifecycle_stages"] = []
        result["relationship_types"] = []
        result["external_requirements"] = []
        result["mapping_version"] = None
        result["relationships_count"] = 0
    return result


def _search_keyword_rows(db: sqlite3.Connection, query: str, source: str | None, *, fts_query: bool = False):
    match_expr = query
    if not fts_query:
        terms = re.findall(r"[^\W_]+", query, flags=re.UNICODE)
        if not terms:
            return []
        match_expr = " OR ".join(f'"{term}"' for term in dict.fromkeys(terms))
    try:
        rows = db.execute(
            f"""
            SELECT t.id, t.slug, t.title, t.summary, t.detail,
                   bm25(techniques_fts, 4.0, 2.0, 1.0) AS bm25,
                   snippet(techniques_fts, 2, '«', '»', '…', 24) AS snippet
            FROM techniques_fts
            JOIN techniques AS t ON t.id = techniques_fts.rowid
            WHERE techniques_fts MATCH ? AND {SOURCE_FILTER}
            ORDER BY bm25, t.id
            """,
            (match_expr, source, source),
        ).fetchall()
    except sqlite3.OperationalError as exc:
        raise CatalogError(f"Invalid FTS5 query: {exc}", code="bad_request", http_status=400) from exc
    return rows


def search_techniques(
    db: sqlite3.Connection,
    *,
    query: str = "",
    mode: str = "keyword",
    source: str | None = None,
    category: str | None = None,
    decision_group: str | None = None,
    primary_only: bool = False,
    lifecycle_stage: str | None = None,
    confidence: str | None = None,
    sort: str = "relevance",
    limit: int | None = None,
    fts_query: bool = False,
    include_detail: bool = False,
    embedder=None,
) -> dict:
    norm_mode = "keyword" if mode in ("keyword", "bm25") else mode
    if norm_mode not in ("keyword", "semantic") or sort not in ("relevance", "title"):
        raise CatalogError("Unknown search mode or sort order.", code="bad_request", http_status=400)
    query = (query or "").strip()
    if len(query) > 1000:
        raise CatalogError("Search queries can contain up to 1,000 characters.", code="bad_request", http_status=400)
    if fts_query and norm_mode != "keyword":
        raise CatalogError("--fts-query requires keyword/BM25 search.", code="bad_request", http_status=400)
    if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit < 1):
        raise CatalogError("limit must be a positive integer.", code="bad_request", http_status=400)
    if confidence is not None:
        confidence = confidence.strip().lower()
        if confidence not in VALID_CONFIDENCES:
            raise CatalogError(
                f"Unknown confidence {confidence!r}. Must be one of: high, medium, low.",
                code="bad_request",
                http_status=400,
            )

    if category:
        if not db.execute("SELECT 1 FROM categories WHERE slug = ?", (category,)).fetchone():
            raise CatalogError("Unknown category.", code="bad_request", http_status=400)
    has_planning = _has_planning_tables(db)
    if decision_group:
        if not has_planning or not db.execute(
            "SELECT 1 FROM decision_groups WHERE slug = ?", (decision_group,)
        ).fetchone():
            raise CatalogError("Unknown decision group.", code="bad_request", http_status=400)
    if lifecycle_stage:
        if not has_planning or not db.execute(
            "SELECT 1 FROM lifecycle_stages WHERE slug = ?", (lifecycle_stage,)
        ).fetchone():
            raise CatalogError("Unknown lifecycle stage.", code="bad_request", http_status=400)

    # Fetch source_keys per technique once (avoids N+1 queries)
    source_keys_map: dict[int, list[str]] = {}
    for row in db.execute(
        """
        SELECT ts.technique_id, s.source_key
        FROM technique_sources ts
        JOIN sources s ON s.path = ts.source_path
        ORDER BY ts.technique_id, ts.ordinal
        """
    ):
        lst = source_keys_map.setdefault(row["technique_id"], [])
        if row["source_key"] not in lst:
            lst.append(row["source_key"])

    if query:
        total = db.execute("SELECT COUNT(*) FROM techniques").fetchone()[0]
        if norm_mode == "semantic":
            try:
                enc = embedder() if callable(embedder) else embedder
                if enc is None:
                    if not semantic_available():
                        raise CatalogError(
                            "The local embedding model or its Python dependencies are unavailable. Keyword search is available.",
                            code="unavailable",
                            http_status=503,
                        )
                    enc = Embedder()
                raw_rows = _search_semantic_raw(db, query, source, total, embedder=enc)
            except CatalogError:
                raise
            except (ImportError, OSError, ValueError) as exc:
                raise CatalogError(
                    f"Semantic search unavailable: {exc}", code="unavailable", http_status=503
                ) from exc
            items = [
                {
                    "id": row["id"],
                    "slug": row["slug"],
                    "title": row["title"],
                    "summary": row["summary"],
                    "source_keys": source_keys_map.get(row["id"], []),
                    "cosine_similarity": round(row["cosine_similarity"], 4),
                    **({"detail": row["detail"], "sources": row["sources"]} if include_detail else {}),
                }
                for row in raw_rows
            ]
        else:
            raw_rows = _search_keyword_rows(db, query, source, fts_query=fts_query)
            items = []
            for row in raw_rows:
                item = {
                    "id": row["id"],
                    "slug": row["slug"],
                    "title": row["title"],
                    "summary": row["summary"],
                    "source_keys": source_keys_map.get(row["id"], []),
                    "bm25": round(float(row["bm25"]), 4),
                    "snippet": row["snippet"],
                }
                if include_detail:
                    item["detail"] = row["detail"]
                    item["sources"] = citation_rows(db, row["id"])
                items.append(item)
    else:
        raw_rows = db.execute(
            f"SELECT t.id, t.slug, t.title, t.summary, t.detail FROM techniques t WHERE {SOURCE_FILTER}",
            (source, source),
        ).fetchall()
        items = []
        for row in raw_rows:
            item = {
                "id": row["id"],
                "slug": row["slug"],
                "title": row["title"],
                "summary": row["summary"],
                "source_keys": source_keys_map.get(row["id"], []),
            }
            if include_detail:
                item["detail"] = row["detail"]
                item["sources"] = citation_rows(db, row["id"])
            items.append(item)

    cats = category_map(db)
    groups = group_map(db)
    stages = stage_map(db)
    confs = confidence_map(db)

    allowed_group_ids = None
    if decision_group:
        sql = (
            "SELECT technique_id FROM technique_groups tg "
            "JOIN decision_groups g ON g.id = tg.group_id WHERE g.slug = ?"
        )
        if primary_only:
            sql += " AND tg.is_primary = 1"
        allowed_group_ids = {r[0] for r in db.execute(sql, (decision_group,))}

    allowed_stage_ids = None
    if lifecycle_stage:
        allowed_stage_ids = {
            r[0]
            for r in db.execute(
                """
                SELECT technique_id FROM technique_stages ts
                JOIN lifecycle_stages st ON st.id = ts.stage_id
                WHERE st.slug = ?
                """,
                (lifecycle_stage,),
            )
        }

    filtered = []
    for item in items:
        tid = item["id"]
        item_cats = cats.get(tid, [])
        if category and not any(c["slug"] == category for c in item_cats):
            continue
        if allowed_group_ids is not None and tid not in allowed_group_ids:
            continue
        if allowed_stage_ids is not None and tid not in allowed_stage_ids:
            continue
        item_conf = confs.get(tid)
        if confidence and (item_conf or "").lower() != confidence:
            continue
        item_groups = groups.get(tid, [])
        item["categories"] = item_cats
        item["primary_decision_group"] = next(
            (g["slug"] for g in item_groups if g["is_primary"]), None
        )
        item["decision_groups"] = [g["slug"] for g in item_groups]
        item["lifecycle_stages"] = [f"S{s['ordinal']}:{s['stage']}" for s in stages.get(tid, [])]
        item["confidence"] = item_conf
        filtered.append(item)

    if not query or sort == "title":
        filtered.sort(key=lambda row: (row["title"].casefold(), row["slug"]))

    total_matches = len(filtered)
    sliced = filtered[:limit] if limit is not None else filtered
    return {"items": sliced, "count": total_matches, "returned": len(sliced)}


def resolve_technique_row(db: sqlite3.Connection, identifier: int | str) -> sqlite3.Row:
    row = None
    if isinstance(identifier, int) and not isinstance(identifier, bool):
        row = db.execute(
            "SELECT id, slug, title, summary, detail FROM techniques WHERE id = ?",
            (identifier,),
        ).fetchone()
    elif isinstance(identifier, str):
        ident = identifier.strip()
        if ident.isdigit():
            row = db.execute(
                "SELECT id, slug, title, summary, detail FROM techniques WHERE id = ?",
                (int(ident),),
            ).fetchone()
        if row is None:
            row = db.execute(
                "SELECT id, slug, title, summary, detail FROM techniques WHERE slug = ?",
                (ident,),
            ).fetchone()
    if row is None:
        raise CatalogError(f"Technique not found: {identifier!r}", code="not_found", http_status=404)
    return row


def _normalize_sections(sections) -> set[str]:
    if sections is None or sections == "all" or sections == "full":
        return set(VALID_SECTIONS)
    if sections == "brief":
        return set(BRIEF_SECTIONS)
    if isinstance(sections, str):
        parts = [p.strip() for p in sections.split(",") if p.strip()]
    else:
        parts = [str(p).strip() for p in sections if str(p).strip()]
    parsed = set(parts)
    if "all" in parsed or "full" in parsed:
        return set(VALID_SECTIONS)
    if "brief" in parsed:
        parsed.discard("brief")
        parsed |= BRIEF_SECTIONS
    unknown = sorted(parsed - VALID_SECTIONS)
    if unknown:
        raise CatalogError(
            f"Unknown section(s): {', '.join(unknown)}. Valid: {', '.join(sorted(VALID_SECTIONS))}, brief, full.",
            code="bad_request",
            http_status=400,
        )
    return parsed


def pdf_url(source_path: str, page: int | None = None) -> str:
    return f"/api/pdf?path={quote(source_path, safe='')}" + (f"#page={page}" if page else "")


def companion_pdf(path: Path) -> Path | None:
    candidate = path.with_suffix(".pdf").resolve()
    if candidate.is_relative_to(ROOT) and candidate.is_file():
        return candidate
    return None


def _relationships_for_technique(db: sqlite3.Connection, technique_id: int, *, deduplicate_symmetric: bool):
    if not _has_planning_tables(db):
        return [] if deduplicate_symmetric else ([], [])

    primary_groups = {
        r["technique_id"]: r["slug"]
        for r in db.execute(
            """
            SELECT tg.technique_id, g.slug
            FROM technique_groups tg
            JOIN decision_groups g ON g.id = tg.group_id
            WHERE tg.is_primary = 1
            """
        )
    }

    def _edge(r, direction):
        return {
            "direction": direction,
            "technique_id": r["other_id"],
            "slug": r["other_slug"],
            "title": r["other_title"],
            "primary_decision_group": primary_groups.get(r["other_id"]),
            "type": r["rel_type"],
            "scope": r["scope"],
            "conditions": r["conditions"],
            "rationale": r["rationale"],
            "evidence_status": r["evidence_status"],
            "evidence_refs": r["evidence_refs"],
        }

    out_rows = db.execute(
        """
        SELECT t.id AS other_id, t.slug AS other_slug, t.title AS other_title,
               tr.rel_type, tr.scope, tr.conditions, tr.rationale,
               tr.evidence_status, tr.evidence_refs
        FROM technique_relationships tr
        JOIN techniques t ON t.id = tr.to_technique_id
        WHERE tr.from_technique_id = ?
        ORDER BY tr.rel_type, t.id
        """,
        (technique_id,),
    ).fetchall()
    in_rows = db.execute(
        """
        SELECT t.id AS other_id, t.slug AS other_slug, t.title AS other_title,
               tr.rel_type, tr.scope, tr.conditions, tr.rationale,
               tr.evidence_status, tr.evidence_refs
        FROM technique_relationships tr
        JOIN techniques t ON t.id = tr.from_technique_id
        WHERE tr.to_technique_id = ?
        ORDER BY tr.rel_type, t.id
        """,
        (technique_id,),
    ).fetchall()

    if deduplicate_symmetric:
        edges = []
        seen = set()
        for r in out_rows:
            direction = "symmetric" if r["rel_type"] in SYMMETRIC_REL_TYPES else "outgoing"
            key = (r["rel_type"], r["other_id"], direction)
            if key not in seen:
                seen.add(key)
                edges.append(_edge(r, direction))
        for r in in_rows:
            direction = "symmetric" if r["rel_type"] in SYMMETRIC_REL_TYPES else "incoming"
            key = (r["rel_type"], r["other_id"], direction)
            if key not in seen:
                seen.add(key)
                edges.append(_edge(r, direction))
        edges.sort(key=lambda e: (e["type"], e["direction"], e["technique_id"]))
        return edges

    # Preserve exact HTTP /api/technique shape (symmetric mirrors in both lists)
    out_list = [_edge(r, "outgoing") for r in out_rows]
    in_list = [_edge(r, "incoming") for r in in_rows]
    extra_in = [{**e, "direction": "incoming_symmetric"} for e in out_list if e["type"] in SYMMETRIC_REL_TYPES]
    extra_out = [
        {**e, "direction": "outgoing_symmetric"}
        for e in in_list
        if e["type"] in SYMMETRIC_REL_TYPES and e["direction"] == "incoming"
    ]
    return out_list + extra_out, in_list + extra_in


def get_technique(
    db: sqlite3.Connection,
    identifier: int | str,
    *,
    sections=None,
    http_urls: bool = False,
) -> dict:
    row = resolve_technique_row(db, identifier)
    wanted = _normalize_sections(sections)
    payload: dict = {"id": row["id"], "slug": row["slug"], "title": row["title"]}

    if "summary" in wanted:
        payload["summary"] = row["summary"]
    if "detail" in wanted:
        payload["detail"] = row["detail"]

    if "taxonomy" in wanted:
        categories = [
            dict(category)
            for category in db.execute(
                """
                SELECT c.slug, c.name
                FROM technique_categories AS tc
                JOIN categories AS c ON c.id = tc.category_id
                WHERE tc.technique_id = ?
                ORDER BY tc.ordinal
                """,
                (row["id"],),
            )
        ]
        payload["categories"] = categories
        if _has_planning_tables(db):
            grows = [
                dict(r)
                for r in db.execute(
                    """
                    SELECT g.slug, g.name, tg.is_primary
                    FROM technique_groups tg
                    JOIN decision_groups g ON g.id = tg.group_id
                    WHERE tg.technique_id = ?
                    ORDER BY tg.is_primary DESC, g.slug
                    """,
                    (row["id"],),
                )
            ]
            payload["decision_groups"] = [
                {"slug": g["slug"], "name": g["name"], "is_primary": bool(g["is_primary"])}
                for g in grows
            ]
            payload["primary_decision_group"] = next(
                (g["slug"] for g in grows if g["is_primary"]), None
            )
            payload["lifecycle_stages"] = [
                {"stage": r["slug"], "role": r["role"], "name": r["name"]}
                for r in db.execute(
                    """
                    SELECT s.slug, s.name, ts.role
                    FROM technique_stages ts
                    JOIN lifecycle_stages s ON s.id = ts.stage_id
                    WHERE ts.technique_id = ?
                    ORDER BY s.ordinal, ts.role
                    """,
                    (row["id"],),
                )
            ]
        else:
            payload["decision_groups"] = []
            payload["primary_decision_group"] = None
            payload["lifecycle_stages"] = []

    if "sources" in wanted:
        citations = citation_rows(db, row["id"])
        if http_urls:
            for citation in citations:
                if citation["format"] == "markdown":
                    params = (
                        f"path={quote(citation['source_path'], safe='')}"
                        f"&anchor={quote(citation['anchor'] or '', safe='')}"
                    )
                    citation["reader_url"] = f"/api/source?{params}"
                elif citation["format"] == "pdf":
                    citation["reader_url"] = pdf_url(citation["source_path"], citation["anchor_page"])
        payload["sources"] = citations

    if "guidance" in wanted:
        if _has_planning_tables(db):
            grow = db.execute(
                "SELECT * FROM technique_guidance WHERE technique_id = ?", (row["id"],)
            ).fetchone()
            payload["planning_guidance"] = (
                {k: grow[k] for k in grow.keys() if k != "technique_id"} if grow else None
            )
        else:
            payload["planning_guidance"] = None

    if "relationships" in wanted:
        if http_urls:
            rel_out, rel_in = _relationships_for_technique(db, row["id"], deduplicate_symmetric=False)
            payload["relationships_out"] = rel_out
            payload["relationships_in"] = rel_in
        else:
            payload["relationships"] = _relationships_for_technique(
                db, row["id"], deduplicate_symmetric=True
            )

    return payload


def get_techniques(db: sqlite3.Connection, identifiers: list[int | str], *, sections=None) -> dict:
    if not identifiers:
        raise CatalogError("At least one technique slug or ID is required.", code="bad_request", http_status=400)
    wanted = _normalize_sections(sections)
    items = []
    missing = []
    seen_ids = set()
    for ident in identifiers:
        try:
            item = get_technique(db, ident, sections=wanted, http_urls=False)
        except CatalogError as exc:
            if exc.code == "not_found":
                missing.append(ident)
                continue
            raise
        if item["id"] not in seen_ids:
            seen_ids.add(item["id"])
            items.append(item)
    return {"items": items, "count": len(items), "missing": missing}


def get_related(
    db: sqlite3.Connection,
    identifier: int | str,
    *,
    rel_types: list[str] | None = None,
    transitive_requires: bool = False,
) -> dict:
    row = resolve_technique_row(db, identifier)
    allowed_types = None
    if rel_types:
        valid_types = {
            r[0] for r in db.execute("SELECT slug FROM relationship_types")
        } if _has_planning_tables(db) else set()
        normalized = [t.strip() for t in rel_types if t.strip()]
        unknown = [t for t in normalized if t not in valid_types]
        if unknown:
            raise CatalogError(
                f"Unknown relationship type(s): {', '.join(unknown)}. Valid: {', '.join(sorted(valid_types))}.",
                code="bad_request",
                http_status=400,
            )
        allowed_types = set(normalized)

    pg_row = db.execute(
        """
        SELECT g.slug FROM technique_groups tg
        JOIN decision_groups g ON g.id = tg.group_id
        WHERE tg.technique_id = ? AND tg.is_primary = 1
        """,
        (row["id"],),
    ).fetchone() if _has_planning_tables(db) else None

    edges = _relationships_for_technique(db, row["id"], deduplicate_symmetric=True)
    if allowed_types is not None:
        edges = [e for e in edges if e["type"] in allowed_types]

    counts: dict[str, int] = defaultdict(int)
    for edge in edges:
        counts[edge["type"]] += 1

    result = {
        "technique": {
            "id": row["id"],
            "slug": row["slug"],
            "title": row["title"],
            "primary_decision_group": pg_row["slug"] if pg_row else None,
        },
        "count": len(edges),
        "by_type": dict(sorted(counts.items())),
        "relationships": edges,
    }

    if transitive_requires and _has_planning_tables(db):
        req_edges = defaultdict(list)
        tech_info = {
            r["id"]: (r["slug"], r["title"])
            for r in db.execute("SELECT id, slug, title FROM techniques")
        }
        for r in db.execute(
            "SELECT from_technique_id, to_technique_id, rationale FROM technique_relationships WHERE rel_type='requires'"
        ):
            req_edges[r["from_technique_id"]].append((r["to_technique_id"], r["rationale"]))

        visited = {row["id"]}
        queue = deque([(row["id"], 0)])
        chain = []
        while queue:
            curr_id, depth = queue.popleft()
            curr_slug = tech_info[curr_id][0]
            for dep_id, rationale in sorted(req_edges.get(curr_id, []), key=lambda x: x[0]):
                if dep_id not in visited:
                    visited.add(dep_id)
                    dep_slug, dep_title = tech_info[dep_id]
                    chain.append(
                        {
                            "technique_id": dep_id,
                            "slug": dep_slug,
                            "title": dep_title,
                            "depth": depth + 1,
                            "required_by_slug": curr_slug,
                            "rationale": rationale,
                        }
                    )
                    queue.append((dep_id, depth + 1))
        result["transitive_requires"] = chain

    return result


def list_markdown_headings(markdown: str) -> list[dict]:
    """Return heading metadata with GitHub-style anchors in document order."""
    lines = markdown.splitlines(keepends=True)
    used: set[str] = set()
    fence = None
    headings = []
    for position, line in enumerate(lines):
        match = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)", line)
        if fence:
            if match and match[1][0] == fence[0] and len(match[1]) >= len(fence) and not match[2].strip():
                fence = None
            continue
        if match:
            fence = match[1]
            continue
        heading = re.match(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*$", line)
        if heading:
            depth = len(heading[1])
            label = re.sub(r"[ \t]+#+$", "", heading[2]).strip()
            base = re.sub(r"[^\w -]", "", label.lower()).replace(" ", "-")
            slug = base
            suffix = 0
            while slug in used:
                suffix += 1
                slug = f"{base}-{suffix}"
            used.add(slug)
            headings.append({"line": position + 1, "level": depth, "anchor": slug, "title": label})
    return headings


def markdown_section(markdown: str, anchor: str) -> str | None:
    """Find a heading by its GitHub-style ID and return it with its subsections."""
    lines = markdown.splitlines(keepends=True)
    used: set[str] = set()
    fence = None
    start = None
    level = 0
    for position, line in enumerate(lines):
        match = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)", line)
        if fence:
            if match and match[1][0] == fence[0] and len(match[1]) >= len(fence) and not match[2].strip():
                fence = None
            continue
        if match:
            fence = match[1]
            continue
        heading = re.match(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*$", line)
        if heading:
            depth = len(heading[1])
            if start is not None and depth <= level:
                return "".join(lines[start:position]).strip()
            label = re.sub(r"[ \t]+#+$", "", heading[2])
            base = re.sub(r"[^\w -]", "", label.lower()).replace(" ", "-")
            slug = base
            suffix = 0
            while slug in used:
                suffix += 1
                slug = f"{base}-{suffix}"
            used.add(slug)
            if slug == anchor:
                start, level = position, depth
    return "".join(lines[start:]).strip() if start is not None else None


def local_source(db: sqlite3.Connection, source_path: str):
    row = db.execute(
        "SELECT path, source_key, title, format FROM sources WHERE path = ? AND format IN ('markdown', 'pdf')",
        (source_path,),
    ).fetchone()
    if row is None:
        raise CatalogError("Source not found.", code="not_found", http_status=404)
    path = (ROOT / row["path"]).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        raise CatalogError("The source file is unavailable.", code="not_found", http_status=404)
    return row, path


def get_source_section(
    db: sqlite3.Connection,
    path_or_target: str,
    anchor: str | None = None,
    *,
    max_chars: int | None = None,
    offset: int = 0,
    fallback_full: bool = False,
    http_urls: bool = False,
) -> dict:
    if offset < 0:
        raise CatalogError("offset must be >= 0.", code="bad_request", http_status=400)
    if max_chars is not None and max_chars < 1:
        raise CatalogError("max_chars must be a positive integer.", code="bad_request", http_status=400)

    source_path = (path_or_target or "").strip()
    if anchor is None and "#" in source_path:
        source_path, _, anchor = source_path.partition("#")
    anchor = (anchor or "").strip()

    row = db.execute(
        "SELECT path, source_key, title, format FROM sources WHERE path = ?",
        (source_path,),
    ).fetchone()
    if row is None:
        raise CatalogError(f"Source not found: {source_path!r}", code="not_found", http_status=404)

    fmt = row["format"]
    if fmt == "web":
        if http_urls:
            raise CatalogError("Source not found.", code="not_found", http_status=404)
        target = f"{row['path']}#{anchor}" if anchor else row["path"]
        return {
            "format": "web",
            "path": row["path"],
            "source_key": row["source_key"],
            "title": row["title"],
            "anchor": anchor or None,
            "target": target,
            "note": "External web source; inspect the commit-pinned URL directly.",
        }

    file_path = (ROOT / row["path"]).resolve()
    if not file_path.is_relative_to(ROOT) or not file_path.is_file():
        raise CatalogError("The source file is unavailable.", code="not_found", http_status=404)

    if fmt == "pdf":
        if http_urls:
            raise CatalogError("This source is available as a PDF.", code="bad_request", http_status=400)
        page_match = re.fullmatch(r"page=(\d+)", anchor)
        return {
            "format": "pdf",
            "path": row["path"],
            "local_path": str(file_path),
            "source_key": row["source_key"],
            "title": row["title"],
            "anchor": anchor or None,
            "page": int(page_match[1]) if page_match else None,
            "note": "Local PDF source; read the cited page from local_path.",
        }

    content = file_path.read_text(encoding="utf-8")
    section = markdown_section(content, anchor) if anchor else content
    section_found = section is not None

    if not section_found and not fallback_full:
        headings = list_markdown_headings(content)
        tokens = [tok for tok in re.split(r"[-_\W]+", anchor.lower()) if len(tok) >= 2]
        suggestions = [
            h for h in headings
            if anchor.lower() in h["anchor"]
            or (tokens and any(tok in h["anchor"] or tok in h["title"].lower() for tok in tokens))
        ][:20]
        if not suggestions:
            suggestions = headings[:25]
        return {
            "format": "markdown",
            "path": row["path"],
            "source_key": row["source_key"],
            "title": row["title"],
            "anchor": anchor,
            "section_found": False,
            "markdown": None,
            "suggested_anchors": suggestions,
            "note": "Anchor not found; full file omitted to protect context. Retry with one of suggested_anchors or empty anchor with max_chars.",
        }

    text = section if section is not None else content
    total_chars = len(text)
    if offset or max_chars is not None:
        end = offset + max_chars if max_chars is not None else total_chars
        sliced = text[offset:end]
        truncated = end < total_chars
        next_offset = end if truncated else None
    else:
        sliced = text
        truncated = False
        next_offset = None

    payload = {
        "format": "markdown",
        "path": row["path"],
        "source_key": row["source_key"],
        "title": row["title"],
        "anchor": anchor or None,
        "markdown": sliced,
        "section_found": section_found,
        "total_chars": total_chars,
        "offset": offset,
        "truncated": truncated,
        "next_offset": next_offset,
    }
    if http_urls:
        payload["full_url"] = f"/api/source?path={quote(source_path, safe='')}"
        payload["pdf_url"] = pdf_url(source_path) if companion_pdf(file_path) else None
    else:
        comp = companion_pdf(file_path)
        payload["companion_pdf"] = comp.relative_to(ROOT).as_posix() if comp else None
    return payload


def run_plan(
    db: sqlite3.Connection,
    spec: dict,
    *,
    catalog: dict | None = None,
    detail: str = "brief",
    stage: str | None = None,
    decision_group: str | None = None,
    include_exclusions: bool = True,
) -> dict:
    if detail not in ("summary", "brief", "full"):
        raise CatalogError("detail must be 'summary', 'brief', or 'full'.", code="bad_request", http_status=400)
    cat = catalog if catalog is not None else planner.load_catalog(db)

    if stage:
        valid_stages = {s["slug"] for s in cat.get("stages", [])}
        if stage not in valid_stages:
            raise CatalogError(f"Unknown lifecycle stage: {stage!r}", code="bad_request", http_status=400)
    if decision_group:
        valid_groups = {g["slug"] for g in cat.get("groups", [])}
        if decision_group not in valid_groups:
            raise CatalogError(
                f"Unknown decision group: {decision_group!r}", code="bad_request", http_status=400
            )

    try:
        full = planner.plan(spec, cat)
    except planner.SpecError as exc:
        raise CatalogError(
            "Invalid specification.", code="bad_request", http_status=400, details=exc.errors
        ) from exc

    if detail == "full" and not stage and not decision_group and include_exclusions:
        return full

    techs = cat["techniques"]
    all_steps = full["recommended"]["steps"]
    steps_by_stage: dict[str, int] = defaultdict(int)
    steps_by_group: dict[str, int] = defaultdict(int)
    for step in all_steps:
        steps_by_stage[step["stage"]] += 1
        pg = techs.get(step["technique_id"], {}).get("primary_group")
        if pg:
            steps_by_group[pg] += 1

    filtered_steps = all_steps
    if stage:
        filtered_steps = [st for st in filtered_steps if st["stage"] == stage]
    if decision_group:
        filtered_steps = [
            st
            for st in filtered_steps
            if techs.get(st["technique_id"], {}).get("primary_group") == decision_group
            or decision_group in techs.get(st["technique_id"], {}).get("groups", [])
        ]

    if detail == "summary":
        out_steps = [
            {
                "step_id": st["step_id"],
                "technique_id": st["technique_id"],
                "slug": st["slug"],
                "stage": st["stage"],
                "parallel_level": st["parallel_level"],
            }
            for st in filtered_steps
        ]
    elif detail == "brief":
        out_steps = [
            {
                "step_id": st["step_id"],
                "order": st["order"],
                "technique_id": st["technique_id"],
                "slug": st["slug"],
                "title": st["title"],
                "primary_group": techs.get(st["technique_id"], {}).get("primary_group"),
                "stage": st["stage"],
                "parallel_level": st["parallel_level"],
                "dependencies": st["dependencies"],
                "reason": st["reason"],
            }
            for st in filtered_steps
        ]
    else:
        out_steps = filtered_steps

    # Resolve slugs on alternatives and conflicts for immediate agent usability
    alternatives = [
        {
            **alt,
            "selected_slug": techs.get(alt["selected"], {}).get("slug"),
            "alternative_slug": techs.get(alt["alternative"], {}).get("slug"),
        }
        for alt in full.get("alternatives", [])
    ]
    conflicts = [
        {
            **c,
            "a_slug": techs.get(c["a"], {}).get("slug"),
            "b_slug": techs.get(c["b"], {}).get("slug"),
        }
        for c in full.get("conflicts", [])
    ]

    exclusions_payload = []
    if include_exclusions:
        if detail in ("summary", "brief"):
            grouped: dict[str, list[str]] = defaultdict(list)
            for ex in full.get("exclusions", []):
                grouped[ex["reason"]].append(ex["slug"])
            exclusions_payload = [
                {
                    "reason": reason,
                    "count": len(slugs),
                    "sample_slugs": slugs[:8],
                }
                for reason, slugs in sorted(grouped.items(), key=lambda kv: (-len(kv[1]), kv[0]))
            ]
        else:
            exclusions_payload = full.get("exclusions", [])

    return {
        "status": full["status"],
        "detail": detail,
        "mapping_version": full["mapping_version"],
        "filters": {"stage": stage, "decision_group": decision_group},
        "summary_counts": {
            "total_steps": len(all_steps),
            "returned_steps": len(out_steps),
            "excluded_count": len(full.get("exclusions", [])),
            "steps_by_stage": dict(steps_by_stage),
            "steps_by_group": dict(steps_by_group),
        },
        "missing_inputs": full["missing_inputs"],
        "blockers": full["blockers"],
        "feasibility": full["feasibility"],
        "notes": full["notes"],
        "recommended": {
            "baseline": full["recommended"]["baseline"],
            "technique_ids": [st["technique_id"] for st in out_steps],
            "steps": out_steps,
        },
        "alternatives": alternatives,
        "conflicts": conflicts,
        "exclusions": exclusions_payload,
        "external_requirements": full["external_requirements"],
        "smallest_useful_changes": full["smallest_useful_changes"],
        "uncertainty": full["uncertainty"],
    }


def build_catalog_map_data(db: sqlite3.Connection) -> dict:
    """Build deterministic structured data for docs/catalog-map.{md,json}."""
    cat = get_catalog(db, semantic=False)
    cats = category_map(db)
    groups = group_map(db)
    stages = stage_map(db)
    confs = confidence_map(db)

    techs = []
    by_group: dict[str, list[dict]] = defaultdict(list)
    for row in db.execute("SELECT id, slug, title FROM techniques ORDER BY id"):
        tid = row["id"]
        t_groups = groups.get(tid, [])
        primary = next((g["slug"] for g in t_groups if g["is_primary"]), None)
        secondary = [g["slug"] for g in t_groups if not g["is_primary"]]
        t_stages = stages.get(tid, [])
        stage_codes = list(dict.fromkeys(f"S{s['ordinal']}" for s in t_stages))
        entry = {
            "id": tid,
            "slug": row["slug"],
            "title": row["title"],
            "primary_group": primary,
            "secondary_groups": secondary,
            "categories": [c["slug"] for c in cats.get(tid, [])],
            "stages": [{"code": f"S{s['ordinal']}", "stage": s["stage"], "role": s["role"]} for s in t_stages],
            "stage_codes": stage_codes,
            "confidence": confs.get(tid),
        }
        techs.append(entry)
        if primary:
            by_group[primary].append(entry)

    grouped_sections = []
    for g in cat["decision_groups"]:
        grouped_sections.append(
            {
                "ordinal": g["ordinal"],
                "slug": g["slug"],
                "name": g["name"],
                "description": g["description"],
                "planner_gate": g["planner_gate"],
                "primary_count": len(by_group.get(g["slug"], [])),
                "secondary_count": g["secondary_count"],
                "brief_path": f"groups/{g['slug']}.md",
                "techniques": by_group.get(g["slug"], []),
            }
        )

    return {
        "mapping_version": cat["mapping_version"],
        "total_techniques": cat["total"],
        "relationships_count": cat["relationships_count"],
        "stages": cat["lifecycle_stages"],
        "external_requirements": cat["external_requirements"],
        "groups": grouped_sections,
        "techniques": techs,
    }


def render_catalog_map_markdown(data: dict) -> str:
    conf_short = {"high": "H", "medium": "M", "low": "L"}
    stage_legend = " · ".join(f"`{s['code']}` {s['slug']}" for s in data["stages"])
    lines = [
        "# Techniques Catalog Map",
        "",
        "<!-- Generated by generate_docs.py from techniques.sqlite3. Do not edit by hand. -->",
        "",
        (
            f"**{data['total_techniques']} techniques** across **{len(data['groups'])} decision groups** "
            f"and **{data['relationships_count']} relationship edges** (mapping v{data['mapping_version']}). "
            "Scan titles here, open a decision-group brief for tradeoffs/failure modes, then fetch full detail via "
            "`techniques_cli.py get <slug>` or MCP `get_technique`."
        ),
        "",
        f"**Stage legend:** {stage_legend}",
        "",
        "**Confidence tag:** `H` high · `M` medium · `L` low",
        "",
        "## Decision Groups",
        "",
        "| # | Decision group | Primary | Secondary | Brief |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for g in data["groups"]:
        lines.append(
            f"| {g['ordinal']} | [{g['slug']}](#{g['ordinal']}-{g['slug']}) | "
            f"{g['primary_count']} | {g['secondary_count']} | [brief]({g['brief_path']}) |"
        )
    lines.append("")

    for g in data["groups"]:
        lines.append(f"## {g['ordinal']}. {g['slug']}")
        lines.append("")
        lines.append(f"*{g['name']}* ([group brief]({g['brief_path']}))")
        lines.append("")
        for t in g["techniques"]:
            stages_str = ",".join(t["stage_codes"])
            conf = conf_short.get((t["confidence"] or "").lower(), "?")
            lines.append(f"- `{t['id']}` `{t['slug']}` [{stages_str} · {conf}] — {t['title']}")
        lines.append("")

    if data["external_requirements"]:
        lines.append("## Explicit External Requirements (Catalog Gaps)")
        lines.append("")
        lines.append("Handle these explicitly in plans; never invent technique IDs for them.")
        lines.append("")
        for ext in data["external_requirements"]:
            stage_note = f" (stage: `{ext['stage_slug']}`)" if ext.get("stage_slug") else ""
            lines.append(f"- **`{ext['slug']}`** — {ext['title']}{stage_note}: {ext['description']}")
        lines.append("")

    return "\n".join(lines)


def build_group_brief_data(db: sqlite3.Connection, group_slug: str) -> dict:
    if not _has_planning_tables(db):
        raise CatalogError("Planning tables unavailable.", code="unavailable", http_status=503)
    grow = db.execute(
        "SELECT id, slug, name, ordinal, description, inclusion FROM decision_groups WHERE slug = ?",
        (group_slug,),
    ).fetchone()
    if grow is None:
        raise CatalogError(f"Unknown decision group: {group_slug!r}", code="not_found", http_status=404)

    stages = stage_map(db)
    primary_of = {
        r["technique_id"]: r["slug"]
        for r in db.execute(
            """
            SELECT tg.technique_id, g.slug
            FROM technique_groups tg
            JOIN decision_groups g ON g.id = tg.group_id
            WHERE tg.is_primary = 1
            """
        )
    }

    primary_rows = db.execute(
        """
        SELECT t.id, t.slug, t.title, t.summary,
               g.decision_changed, g.applicability, g.skip_reasons,
               g.benefits, g.costs, g.failure_modes, g.confidence
        FROM technique_groups tg
        JOIN techniques t ON t.id = tg.technique_id
        LEFT JOIN technique_guidance g ON g.technique_id = t.id
        WHERE tg.group_id = ? AND tg.is_primary = 1
        ORDER BY t.id
        """,
        (grow["id"],),
    ).fetchall()

    primary_members = []
    primary_ids = set()
    stage_coverage: dict[str, int] = defaultdict(int)
    for r in primary_rows:
        tid = r["id"]
        primary_ids.add(tid)
        t_stages = stages.get(tid, [])
        codes = list(dict.fromkeys(f"S{s['ordinal']}" for s in t_stages))
        for s in t_stages:
            stage_coverage[f"S{s['ordinal']} {s['stage']}"] += 1
        primary_members.append(
            {
                "id": tid,
                "slug": r["slug"],
                "title": r["title"],
                "stage_codes": codes,
                "confidence": r["confidence"],
                "decision_changed": r["decision_changed"] or "",
                "applicability": r["applicability"] or "",
                "skip_reasons": r["skip_reasons"] or "",
                "benefits": r["benefits"] or "",
                "costs": r["costs"] or "",
                "failure_modes": r["failure_modes"] or "",
            }
        )

    secondary_rows = db.execute(
        """
        SELECT t.id, t.slug, t.title
        FROM technique_groups tg
        JOIN techniques t ON t.id = tg.technique_id
        WHERE tg.group_id = ? AND tg.is_primary = 0
        ORDER BY t.id
        """,
        (grow["id"],),
    ).fetchall()
    secondary_members = [
        {
            "id": r["id"],
            "slug": r["slug"],
            "title": r["title"],
            "primary_group": primary_of.get(r["id"]),
        }
        for r in secondary_rows
    ]

    # Collect high-signal relationships touching primary members
    key_rel_types = ("requires", "alternative_to", "conflicts_with", "validates", "precedes")
    placeholders = ",".join("?" for _ in key_rel_types)
    rel_rows = db.execute(
        f"""
        SELECT tr.from_technique_id, t1.slug AS from_slug,
               tr.to_technique_id, t2.slug AS to_slug,
               tr.rel_type, tr.conditions, tr.rationale, tr.evidence_status
        FROM technique_relationships tr
        JOIN techniques t1 ON t1.id = tr.from_technique_id
        JOIN techniques t2 ON t2.id = tr.to_technique_id
        WHERE tr.rel_type IN ({placeholders})
        ORDER BY tr.rel_type, tr.from_technique_id, tr.to_technique_id
        """,
        key_rel_types,
    ).fetchall()

    relationships_by_type: dict[str, list[dict]] = defaultdict(list)
    for r in rel_rows:
        f_in = r["from_technique_id"] in primary_ids
        t_in = r["to_technique_id"] in primary_ids
        if not (f_in or t_in):
            continue
        relationships_by_type[r["rel_type"]].append(
            {
                "from_id": r["from_technique_id"],
                "from_slug": r["from_slug"],
                "from_group": primary_of.get(r["from_technique_id"]),
                "to_id": r["to_technique_id"],
                "to_slug": r["to_slug"],
                "to_group": primary_of.get(r["to_technique_id"]),
                "cross_group": not (f_in and t_in),
                "conditions": r["conditions"] or "",
                "rationale": r["rationale"] or "",
                "evidence_status": r["evidence_status"] or "",
            }
        )

    return {
        "ordinal": grow["ordinal"],
        "slug": grow["slug"],
        "name": grow["name"],
        "description": grow["description"],
        "inclusion": grow["inclusion"],
        "planner_gate": GROUP_PLANNER_GATES.get(grow["slug"], ""),
        "primary_count": len(primary_members),
        "secondary_count": len(secondary_members),
        "stage_coverage": dict(sorted(stage_coverage.items(), key=lambda kv: int(kv[0].split()[0][1:]))),
        "primary_members": primary_members,
        "secondary_members": secondary_members,
        "relationships": {k: relationships_by_type.get(k, []) for k in key_rel_types},
    }


def _one_line(text: str) -> str:
    return " ".join((text or "").split())


def render_group_brief_markdown(data: dict) -> str:
    lines = [
        f"# {data['ordinal']}. {data['slug']}",
        "",
        "<!-- Generated by generate_docs.py from techniques.sqlite3. Do not edit by hand. -->",
        "",
        f"**Decision answered:** {data['name']}",
        "",
        f"**Scope:** {data['description']}",
        "",
        f"**Inclusion rule:** {data['inclusion']}",
        "",
    ]
    if data["planner_gate"]:
        lines.append(f"**Planner gate:** {data['planner_gate']}")
        lines.append("")

    stage_str = ", ".join(f"`{k}` ({v})" for k, v in data["stage_coverage"].items())
    lines.append(
        f"**Members:** {data['primary_count']} primary · {data['secondary_count']} secondary · "
        "[Back to catalog map](../catalog-map.md)"
    )
    if stage_str:
        lines.append("")
        lines.append(f"**Stage coverage:** {stage_str}")
    lines.append("")

    lines.append("## Primary Techniques")
    lines.append("")
    for m in data["primary_members"]:
        stages_str = ",".join(m["stage_codes"])
        conf = m["confidence"] or "unknown"
        lines.append(f"### `{m['id']}` `{m['slug']}` — {m['title']} (`{stages_str}` · `{conf}`)")
        if m["decision_changed"]:
            lines.append(f"- **Decision:** {_one_line(m['decision_changed'])}")
        if m["costs"]:
            lines.append(f"- **Costs/tradeoffs:** {_one_line(m['costs'])}")
        if m["skip_reasons"]:
            lines.append(f"- **Skip when:** {_one_line(m['skip_reasons'])}")
        if m["failure_modes"]:
            lines.append(f"- **Failure modes:** {_one_line(m['failure_modes'])}")
        lines.append("")

    lines.append("## Key Relationships")
    lines.append("")
    rel_labels = [
        ("requires", "Hard prerequisites (`requires`)", "→ requires →"),
        ("conflicts_with", "Conflicts (`conflicts_with`)", "↔ conflicts with ↔"),
        ("alternative_to", "Alternatives (`alternative_to`)", "↔ alternative to ↔"),
        ("validates", "Validation & probes (`validates`)", "→ validates →"),
        ("precedes", "Ordering (`precedes`)", "→ precedes →"),
    ]
    any_rels = False
    for rel_key, heading, arrow in rel_labels:
        edges = data["relationships"].get(rel_key, [])
        if not edges:
            continue
        any_rels = True
        lines.append(f"### {heading}")
        lines.append("")
        for e in edges:
            cross = ""
            if e["cross_group"]:
                other_g = e["to_group"] if e["from_group"] == data["slug"] else e["from_group"]
                cross = f" *(cross-group: [{other_g}]({other_g}.md))*"
            cond = f" [when: {_one_line(e['conditions'])}]" if e["conditions"] else ""
            rat = f" — {_one_line(e['rationale'])}" if e["rationale"] else ""
            lines.append(
                f"- `{e['from_id']}` `{e['from_slug']}` {arrow} `{e['to_id']}` `{e['to_slug']}`"
                f"{cross}{cond}{rat} (`{e['evidence_status']}`)"
            )
        lines.append("")
    if not any_rels:
        lines.append("_No explicit `requires`, `conflicts_with`, `alternative_to`, `validates`, or `precedes` edges touch this group's primary members. Remember: missing edge means compatibility unknown._")
        lines.append("")

    if data["secondary_members"]:
        lines.append("## Also Relevant (Secondary Membership)")
        lines.append("")
        for s in data["secondary_members"]:
            pg = s["primary_group"]
            pg_link = f"[{pg}]({pg}.md)" if pg else "none"
            lines.append(f"- `{s['id']}` `{s['slug']}` *(primary: {pg_link})*")
        lines.append("")

    return "\n".join(lines)


def get_graph(db: sqlite3.Connection) -> dict:
    """Return a complete, lightweight graph + taxonomy snapshot for the /explore UI."""
    catalog = get_catalog(db)
    categories = category_map(db)
    groups = group_map(db)
    stages = stage_map(db)
    confidences = confidence_map(db)

    decision_changed: dict[int, str] = {}
    if _has_planning_tables(db):
        for row in db.execute(
            "SELECT technique_id, decision_changed FROM technique_guidance WHERE decision_changed IS NOT NULL"
        ):
            decision_changed[row["technique_id"]] = row["decision_changed"]

    source_keys: dict[int, list[str]] = defaultdict(list)
    for row in db.execute(
        """
        SELECT DISTINCT ts.technique_id, s.source_key
        FROM technique_sources ts
        JOIN sources s ON s.path = ts.source_path
        ORDER BY ts.technique_id, s.source_key
        """
    ):
        source_keys[row["technique_id"]].append(row["source_key"])

    nodes = []
    for row in db.execute("SELECT id, slug, title, summary FROM techniques ORDER BY id"):
        tid = row["id"]
        tgroups = groups.get(tid, [])
        primary = next((g["slug"] for g in tgroups if g["is_primary"]), None)
        secondary = [g["slug"] for g in tgroups if not g["is_primary"]]
        nodes.append(
            {
                "id": tid,
                "slug": row["slug"],
                "title": row["title"],
                "summary": row["summary"],
                "confidence": confidences.get(tid),
                "decision_changed": decision_changed.get(tid, ""),
                "categories": [c["slug"] for c in categories.get(tid, [])],
                "primary_group": primary,
                "secondary_groups": secondary,
                "stages": [
                    {"stage": s["stage"], "ordinal": s["ordinal"], "role": s["role"]}
                    for s in stages.get(tid, [])
                ],
                "source_keys": source_keys.get(tid, []),
            }
        )

    edges = []
    if _has_planning_tables(db):
        for row in db.execute(
            """
            SELECT from_technique_id, to_technique_id, rel_type, scope,
                   conditions, rationale, evidence_status
            FROM technique_relationships
            ORDER BY rel_type, from_technique_id, to_technique_id
            """
        ):
            edges.append(
                {
                    "from_id": row["from_technique_id"],
                    "to_id": row["to_technique_id"],
                    "type": row["rel_type"],
                    "symmetric": row["rel_type"] in SYMMETRIC_REL_TYPES,
                    "scope": row["scope"],
                    "conditions": row["conditions"],
                    "rationale": row["rationale"],
                    "evidence_status": row["evidence_status"],
                }
            )

    return {
        "total": catalog["total"],
        "mapping_version": catalog["mapping_version"],
        "relationships_count": len(edges),
        "categories": catalog["categories"],
        "decision_groups": catalog["decision_groups"],
        "lifecycle_stages": catalog["lifecycle_stages"],
        "relationship_types": catalog["relationship_types"],
        "external_requirements": catalog["external_requirements"],
        "sources": catalog["sources"],
        "nodes": nodes,
        "edges": edges,
    }
