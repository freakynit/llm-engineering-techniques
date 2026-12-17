#!/usr/bin/env python3
"""Unified read-only CLI for searching, inspecting, and planning with the techniques catalog."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import catalog_api
from search_techniques import DATABASE


def _print_json(payload) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="techniques_cli.py",
        description="Unified read-only CLI over techniques.sqlite3 (search, get, related, group, catalog, source, plan).",
    )
    parser.add_argument("--database", type=Path, default=DATABASE, help="Path to techniques.sqlite3")
    sub = parser.add_subparsers(dest="command", required=True)

    # catalog
    sub.add_parser("catalog", help="Show catalog overview, taxonomy, counts, and external requirements")

    # search
    p_search = sub.add_parser("search", help="Keyword/semantic search and filtered browse (brief by default)")
    p_search.add_argument("query", nargs="?", default="", help="Search query (optional when filters are given)")
    p_search.add_argument("--mode", choices=("keyword", "bm25", "semantic"), default="keyword")
    p_search.add_argument("--source", help="Filter by source_key (e.g. source-3, github.com)")
    p_search.add_argument("--category", help="Filter by category slug")
    p_search.add_argument("--decision-group", help="Filter by decision group slug")
    p_search.add_argument("--primary-only", action="store_true", help="With --decision-group, match primary membership only")
    p_search.add_argument("--lifecycle-stage", help="Filter by lifecycle stage slug")
    p_search.add_argument("--confidence", choices=("high", "medium", "low"), help="Filter by guidance confidence")
    p_search.add_argument("--sort", choices=("relevance", "title"), default="relevance")
    p_search.add_argument("--limit", type=int, default=10, help="Max items to return (default: 10)")
    p_search.add_argument("--fts-query", action="store_true", help="Interpret query as raw FTS5 syntax")
    out_group = p_search.add_mutually_exclusive_group()
    out_group.add_argument("--brief", action="store_true", help="Return summary + snippet + metadata (default)")
    out_group.add_argument("--full", action="store_true", help="Include full detail prose and citations")

    # get
    p_get = sub.add_parser("get", help="Fetch one or more techniques by slug or numeric ID")
    p_get.add_argument("identifiers", nargs="+", help="One or more technique slugs or integer IDs")
    get_mode = p_get.add_mutually_exclusive_group()
    get_mode.add_argument("--full", action="store_true", help="Return all fields (default)")
    get_mode.add_argument("--brief", action="store_true", help="Return summary + taxonomy + planning_guidance only")
    get_mode.add_argument(
        "--sections",
        help="Comma-separated sections: summary,detail,guidance,relationships,sources,taxonomy",
    )

    # related
    p_rel = sub.add_parser("related", help="List deduplicated relationships for a technique")
    p_rel.add_argument("identifier", help="Technique slug or integer ID")
    p_rel.add_argument(
        "--type",
        dest="rel_types",
        action="append",
        help="Filter by relationship type (repeatable or comma-separated)",
    )
    p_rel.add_argument(
        "--transitive-requires",
        action="store_true",
        help="Include transitive hard-prerequisite closure",
    )

    # group
    p_grp = sub.add_parser("group", help="Show a decision-group brief")
    p_grp.add_argument("slug", help="Decision group slug")
    p_grp.add_argument("--format", choices=("md", "json"), default="md", help="Output format (default: md)")

    # source
    p_src = sub.add_parser("source", help="Fetch a cited source section (supports path#anchor)")
    p_src.add_argument("target", help="Source path or path#anchor (markdown, pdf, or web)")
    p_src.add_argument("--anchor", help="Heading anchor (overrides #fragment in target)")
    p_src.add_argument("--offset", type=int, default=0, help="Character offset for pagination (default: 0)")
    src_len = p_src.add_mutually_exclusive_group()
    src_len.add_argument("--max-chars", type=int, default=24000, help="Max characters to return (default: 24000)")
    src_len.add_argument("--full", action="store_true", help="Return full section without truncation")

    # plan
    p_plan = sub.add_parser("plan", help="Generate a deterministic plan from a JSON spec file (or '-' for stdin)")
    p_plan.add_argument("spec_path", help="Path to JSON spec file, or '-' to read from stdin")
    plan_mode = p_plan.add_mutually_exclusive_group()
    plan_mode.add_argument("--summary", action="store_true", help="Ultra-compact plan overview + step IDs")
    plan_mode.add_argument("--brief", action="store_true", help="Compact plan with slim steps and grouped exclusions (default)")
    plan_mode.add_argument("--full", action="store_true", help="Full planner.plan() response")
    p_plan.add_argument("--stage", help="Filter returned steps to one lifecycle stage slug")
    p_plan.add_argument("--decision-group", help="Filter returned steps to one decision group slug")
    p_plan.add_argument("--no-exclusions", action="store_true", help="Omit exclusions list")

    return parser


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = _build_parser()
    args = parser.parse_args(raw_argv)

    # Auto-switch into .venv when semantic mode needs embedding dependencies
    if args.command == "search" and args.mode == "semantic" and not catalog_api.has_embedding_dependencies():
        catalog_api.reexec_into_venv(Path(__file__), raw_argv)

    try:
        with catalog_api.open_db(args.database) as db:
            if args.command == "catalog":
                _print_json(catalog_api.get_catalog(db))
                return 0

            if args.command == "search":
                has_filter = any(
                    [
                        args.source,
                        args.category,
                        args.decision_group,
                        args.lifecycle_stage,
                        args.confidence,
                    ]
                )
                if not args.query.strip() and not has_filter:
                    parser.error("Provide a search query or at least one filter (--source/--category/--decision-group/--lifecycle-stage/--confidence).")
                result = catalog_api.search_techniques(
                    db,
                    query=args.query,
                    mode=args.mode,
                    source=args.source,
                    category=args.category,
                    decision_group=args.decision_group,
                    primary_only=args.primary_only,
                    lifecycle_stage=args.lifecycle_stage,
                    confidence=args.confidence,
                    sort=args.sort,
                    limit=args.limit,
                    fts_query=args.fts_query,
                    include_detail=bool(args.full),
                )
                _print_json(result)
                return 0

            if args.command == "get":
                sections = args.sections if args.sections else ("brief" if args.brief else "full")
                if len(args.identifiers) == 1:
                    _print_json(catalog_api.get_technique(db, args.identifiers[0], sections=sections))
                else:
                    _print_json(catalog_api.get_techniques(db, args.identifiers, sections=sections))
                return 0

            if args.command == "related":
                rel_types = None
                if args.rel_types:
                    rel_types = [part.strip() for raw in args.rel_types for part in raw.split(",") if part.strip()]
                _print_json(
                    catalog_api.get_related(
                        db,
                        args.identifier,
                        rel_types=rel_types,
                        transitive_requires=args.transitive_requires,
                    )
                )
                return 0

            if args.command == "group":
                data = catalog_api.build_group_brief_data(db, args.slug)
                if args.format == "json":
                    _print_json(data)
                else:
                    print(catalog_api.render_group_brief_markdown(data))
                return 0

            if args.command == "source":
                max_chars = None if args.full else args.max_chars
                result = catalog_api.get_source_section(
                    db,
                    args.target,
                    args.anchor,
                    max_chars=max_chars,
                    offset=args.offset,
                    fallback_full=False,
                )
                _print_json(result)
                return 0

            if args.command == "plan":
                raw_text = (
                    sys.stdin.read()
                    if args.spec_path == "-"
                    else Path(args.spec_path).read_text(encoding="utf-8")
                )
                try:
                    spec = json.loads(raw_text)
                except json.JSONDecodeError as exc:
                    raise catalog_api.CatalogError(f"Malformed JSON spec: {exc}", code="bad_request") from exc
                detail = "summary" if args.summary else ("full" if args.full else "brief")
                result = catalog_api.run_plan(
                    db,
                    spec,
                    detail=detail,
                    stage=args.stage,
                    decision_group=args.decision_group,
                    include_exclusions=not args.no_exclusions,
                )
                _print_json(result)
                return 0

    except catalog_api.CatalogError as exc:
        err = {"error": str(exc), "code": exc.code}
        if exc.details is not None:
            err["errors"] = exc.details
        print(json.dumps(err, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
