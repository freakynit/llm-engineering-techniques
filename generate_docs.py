#!/usr/bin/env python3
"""Generate deterministic docs/catalog-map.{md,json} and docs/groups/*.md from techniques.sqlite3.

Usage:
    python3 generate_docs.py            # write/update docs/
    python3 generate_docs.py --check    # exit 1 if docs/ is stale or missing files
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import catalog_api
from search_techniques import DATABASE, ROOT


def build_expected_files(database: Path) -> dict[Path, str]:
    """Return relative-path -> UTF-8 content mapping for all generated docs."""
    files: dict[Path, str] = {}
    with catalog_api.open_db(database) as db:
        map_data = catalog_api.build_catalog_map_data(db)
        files[Path("catalog-map.md")] = catalog_api.render_catalog_map_markdown(map_data)
        files[Path("catalog-map.json")] = json.dumps(map_data, ensure_ascii=False, indent=2) + "\n"
        for group in map_data["groups"]:
            brief_data = catalog_api.build_group_brief_data(db, group["slug"])
            files[Path("groups") / f"{group['slug']}.md"] = (
                catalog_api.render_group_brief_markdown(brief_data)
            )
    return files


def check_docs(out_dir: Path, expected: dict[Path, str]) -> list[str]:
    problems: list[str] = []
    for rel, content in sorted(expected.items()):
        target = out_dir / rel
        if not target.is_file():
            problems.append(f"missing: {target}")
            continue
        actual = target.read_text(encoding="utf-8")
        if actual != content:
            problems.append(f"stale: {target}")

    groups_dir = out_dir / "groups"
    expected_group_files = {p.name for p in expected if p.parent == Path("groups")}
    if groups_dir.is_dir():
        for existing in sorted(groups_dir.glob("*.md")):
            if existing.name not in expected_group_files:
                problems.append(f"unexpected: {existing}")
    return problems


def write_docs(out_dir: Path, expected: dict[Path, str]) -> int:
    (out_dir / "groups").mkdir(parents=True, exist_ok=True)
    for rel, content in sorted(expected.items()):
        target = out_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    # Remove obsolete group markdown files if a group were ever removed
    expected_group_files = {p.name for p in expected if p.parent == Path("groups")}
    for existing in (out_dir / "groups").glob("*.md"):
        if existing.name not in expected_group_files:
            existing.unlink()
    return len(expected)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DATABASE, help="Path to techniques.sqlite3")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "docs", help="Output directory (default: docs/)")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify generated files match techniques.sqlite3 without writing",
    )
    args = parser.parse_args(argv)

    expected = build_expected_files(args.database)
    if args.check:
        problems = check_docs(args.out_dir, expected)
        if problems:
            print("Generated docs are out of sync with techniques.sqlite3:", file=sys.stderr)
            for item in problems:
                print(f"  - {item}", file=sys.stderr)
            print("Run: python3 generate_docs.py", file=sys.stderr)
            return 1
        print(f"Generated docs up to date ({len(expected)} files in {args.out_dir}).")
        return 0

    count = write_docs(args.out_dir, expected)
    print(f"Generated {count} files in {args.out_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
