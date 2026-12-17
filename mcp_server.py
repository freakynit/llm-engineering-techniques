#!/usr/bin/env python3
"""Read-only MCP server (stdio) for the LLM Engineering Techniques catalog and planner.

Run with:
    .venv/bin/python mcp_server.py
    (or python3 mcp_server.py — auto-reexecs into .venv when present)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from pathlib import Path
from typing import Literal

sys.dont_write_bytecode = True

import catalog_api
from search_techniques import DATABASE, Embedder

# Auto-reexec into .venv if mcp is not installed in the caller's Python.
try:
    from mcp.server.mcpserver import MCPServer
    from mcp.types import ToolAnnotations
    from pydantic import BaseModel, ConfigDict, Field
except ImportError:
    catalog_api.reexec_into_venv(Path(__file__), sys.argv[1:])
    raise

import planner

READ_ONLY_TOOL = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)

Precision = Literal["bf16", "fp16", "fp32", "fp8", "int8", "int4", "fp4", "nvfp4"]
StartingPoint = Literal[
    "from_scratch",
    "continued_pretraining",
    "checkpoint_adaptation",
    "post_training",
    "serving_only",
]
Architecture = Literal["dense", "moe", "open"]
SectionName = Literal["summary", "detail", "guidance", "relationships", "sources", "taxonomy"]
RelType = Literal[
    "requires",
    "benefits_from",
    "precedes",
    "validates",
    "fallback_for",
    "alternative_to",
    "conflicts_with",
    "complements",
]


class HardwareSpec(BaseModel):
    model_config = ConfigDict(extra="allow")
    device_count: int | None = Field(default=None, description="Number of accelerators/devices.")
    memory_gib_per_device: float | None = Field(default=None, description="Memory per device in GiB.")
    supported_precision: list[Precision] | None = Field(
        default=None, description="Precisions supported natively by the hardware."
    )


class TrainingBudget(BaseModel):
    amount: float = Field(..., description="Positive numeric budget amount.")
    unit: Literal["usd", "gpu_hours", "flops"]


class TimeBudget(BaseModel):
    amount: float = Field(..., description="Positive numeric time budget.")
    unit: Literal["hours", "days", "weeks"]


class PlanSpec(BaseModel):
    """Planner input spec. Omit unknown fields rather than guessing (missing != false)."""

    model_config = ConfigDict(extra="allow")

    starting_point: StartingPoint | None = Field(
        default=None,
        description="Workflow entry point (planner defaults to 'from_scratch' when omitted).",
    )
    architecture: Architecture | None = None
    architecture_frozen: bool | None = Field(
        default=None, description="Set true for checkpoints whose backbone cannot be redesigned."
    )
    total_parameters_billions: float | None = Field(
        default=None, description="Total resident parameters in billions (required for weight lower bound)."
    )
    active_parameters_billions: float | None = Field(
        default=None, description="Active parameters per token in billions (<= total; equals total for dense)."
    )
    context_length_tokens: int | None = None
    max_generation_tokens: int | None = None
    intended_use: str | None = None
    target_capabilities: list[str] | str | None = None
    modalities: list[str] | None = Field(
        default=None, description="Defaults to ['text']; include 'image'/'video'/'vision' for multimodal."
    )
    evaluation_suites: list[str] | str | None = None
    quality_floors: dict | list | str | None = None
    training_hardware: HardwareSpec | None = None
    serving_hardware: HardwareSpec | None = None
    target_precision: Precision | None = None
    offload_allowed: bool | None = None
    quantization_allowed: bool | None = None
    training_budget: TrainingBudget | None = None
    time_budget: TimeBudget | None = None
    priority: str | None = Field(default=None, description="E.g. 'latency', 'throughput', 'quality'.")
    measured_bottlenecks: list[str] | str | None = None
    profile_available: bool | None = None
    speculative_decoding: bool | None = None
    available_teachers: list[str] | bool | None = None
    required_technique_ids: list[int] | None = None
    excluded_technique_ids: list[int] | None = None
    already_implemented_ids: list[int] | None = None


class _RuntimeState:
    """Caches catalog (mtime-validated) and Embedder across MCP calls."""

    def __init__(self, database: Path):
        self.database = Path(database).resolve()
        self._lock = threading.Lock()
        self._embedder = None
        self._catalog = None
        self._catalog_sig = None

    def get_embedder(self):
        with self._lock:
            if self._embedder is None:
                if not catalog_api.semantic_available():
                    raise catalog_api.CatalogError(
                        "Local embedding model or dependencies unavailable; use mode='keyword'.",
                        code="unavailable",
                        http_status=503,
                    )
                self._embedder = Embedder()
            return self._embedder

    def get_planner_catalog(self, db):
        stat = os.stat(self.database)
        sig = (stat.st_mtime_ns, stat.st_size)
        with self._lock:
            if self._catalog is None or self._catalog_sig != sig:
                self._catalog = planner.load_catalog(db)
                self._catalog_sig = sig
            return self._catalog


def create_server(database: Path = DATABASE) -> MCPServer:
    state = _RuntimeState(database)
    mcp = MCPServer(
        name="llm-engineering-techniques",
        instructions=(
            "Read-only catalog and deterministic planner for LLM engineering techniques. "
            "Start with techniques://catalog-map or list_groups / get_group_brief to orient, "
            "use search_techniques (brief by default) to narrow candidates, then inspect full "
            "planning_guidance, relationships, and cited source sections before recommending techniques. "
            "Use plan(detail='summary'|'brief') and filter by stage/decision_group to keep context lean."
        ),
    )

    @mcp.tool(annotations=READ_ONLY_TOOL)
    def list_groups() -> dict:
        """Return catalog overview: decision groups (with planner gates & counts), lifecycle stages, categories, relationship types, sources, and external requirements."""
        with catalog_api.open_db(state.database) as db:
            return catalog_api.get_catalog(db)

    @mcp.tool(annotations=READ_ONLY_TOOL)
    def get_group_brief(
        group_slug: str,
        format: Literal["markdown", "json"] = "markdown",
    ) -> str | dict:
        """Return a decision-group brief with member techniques, tradeoffs, skip reasons, failure modes, key relationships, and secondary members."""
        with catalog_api.open_db(state.database) as db:
            data = catalog_api.build_group_brief_data(db, group_slug)
            if format == "json":
                return data
            return catalog_api.render_group_brief_markdown(data)

    @mcp.tool(annotations=READ_ONLY_TOOL)
    def search_techniques(
        query: str = "",
        mode: Literal["keyword", "semantic"] = "keyword",
        source: str | None = None,
        category: str | None = None,
        decision_group: str | None = None,
        primary_only: bool = False,
        lifecycle_stage: str | None = None,
        confidence: Literal["high", "medium", "low"] | None = None,
        sort: Literal["relevance", "title"] = "relevance",
        limit: int = 10,
        fts_query: bool = False,
        include_detail: bool = False,
    ) -> dict:
        """Search or filter techniques. Returns compact snippets and metadata by default; set include_detail=True only when needed."""
        if not query.strip() and not any(
            [source, category, decision_group, lifecycle_stage, confidence]
        ):
            raise ValueError(
                "Provide a query or at least one filter (source, category, decision_group, lifecycle_stage, confidence)."
            )
        with catalog_api.open_db(state.database) as db:
            return catalog_api.search_techniques(
                db,
                query=query,
                mode=mode,
                source=source,
                category=category,
                decision_group=decision_group,
                primary_only=primary_only,
                lifecycle_stage=lifecycle_stage,
                confidence=confidence,
                sort=sort,
                limit=limit,
                fts_query=fts_query,
                include_detail=include_detail,
                embedder=state.get_embedder,
            )

    @mcp.tool(annotations=READ_ONLY_TOOL)
    def get_technique(
        identifier: int | str,
        view: Literal["brief", "full"] = "full",
        sections: list[SectionName] | None = None,
    ) -> dict:
        """Fetch a single technique by slug or numeric ID. Use view='brief' or sections=[...] to omit long detail prose."""
        selected = sections if sections is not None else view
        with catalog_api.open_db(state.database) as db:
            return catalog_api.get_technique(db, identifier, sections=selected, http_urls=False)

    @mcp.tool(annotations=READ_ONLY_TOOL)
    def get_techniques(
        identifiers: list[int | str],
        view: Literal["brief", "full"] = "brief",
        sections: list[SectionName] | None = None,
    ) -> dict:
        """Batch-fetch multiple techniques by slug or numeric ID in one call (brief by default)."""
        selected = sections if sections is not None else view
        with catalog_api.open_db(state.database) as db:
            return catalog_api.get_techniques(db, identifiers, sections=selected)

    @mcp.tool(annotations=READ_ONLY_TOOL)
    def get_related(
        identifier: int | str,
        rel_types: list[RelType] | None = None,
        transitive_requires: bool = False,
    ) -> dict:
        """List deduplicated relationship edges for a technique (slug or numeric ID), optionally including transitive hard prerequisites."""
        with catalog_api.open_db(state.database) as db:
            return catalog_api.get_related(
                db,
                identifier,
                rel_types=rel_types,
                transitive_requires=transitive_requires,
            )

    @mcp.tool(annotations=READ_ONLY_TOOL)
    def get_source_section(
        path_or_target: str,
        anchor: str | None = None,
        max_chars: int = 24000,
        offset: int = 0,
    ) -> dict:
        """Fetch a cited source section (supports 'path#anchor'). Returns suggested anchors if a Markdown anchor misses, or locator metadata for PDF/web citations."""
        with catalog_api.open_db(state.database) as db:
            return catalog_api.get_source_section(
                db,
                path_or_target,
                anchor=anchor,
                max_chars=max_chars,
                offset=offset,
                fallback_full=False,
                http_urls=False,
            )

    @mcp.tool(annotations=READ_ONLY_TOOL)
    def plan(
        spec: PlanSpec,
        detail: Literal["summary", "brief", "full"] = "brief",
        stage: str | None = None,
        decision_group: str | None = None,
        include_exclusions: bool = True,
    ) -> dict:
        """Run the deterministic LLM engineering planner. Omit unknown spec fields; use detail='summary' or filter by stage/decision_group to keep output compact."""
        spec_dict = spec.model_dump(exclude_none=True)
        with catalog_api.open_db(state.database) as db:
            cat = state.get_planner_catalog(db)
            return catalog_api.run_plan(
                db,
                spec_dict,
                catalog=cat,
                detail=detail,
                stage=stage,
                decision_group=decision_group,
                include_exclusions=include_exclusions,
            )

    @mcp.resource(
        "techniques://catalog-map",
        name="catalog-map",
        title="Techniques Catalog Map (Markdown)",
        description="Compact one-line-per-technique map grouped by decision group with stage codes, confidence tags, and external requirements.",
        mime_type="text/markdown",
    )
    def catalog_map_md() -> str:
        with catalog_api.open_db(state.database) as db:
            return catalog_api.render_catalog_map_markdown(catalog_api.build_catalog_map_data(db))

    @mcp.resource(
        "techniques://catalog-map.json",
        name="catalog-map-json",
        title="Techniques Catalog Map (JSON)",
        description="Structured catalog map of all techniques, groups, stages, and external requirements.",
        mime_type="application/json",
    )
    def catalog_map_json() -> str:
        with catalog_api.open_db(state.database) as db:
            return json.dumps(catalog_api.build_catalog_map_data(db), ensure_ascii=False, indent=2)

    @mcp.resource(
        "techniques://groups/{group_slug}",
        name="decision-group-brief",
        title="Decision-Group Brief",
        description="Generated brief for one decision group: member techniques, tradeoffs, skip reasons, failure modes, and key relationships.",
        mime_type="text/markdown",
    )
    def group_brief_resource(group_slug: str) -> str:
        with catalog_api.open_db(state.database) as db:
            return catalog_api.render_group_brief_markdown(
                catalog_api.build_group_brief_data(db, group_slug)
            )

    @mcp.resource(
        "techniques://external-requirements",
        name="external-requirements",
        title="Explicit External Requirements (Catalog Gaps)",
        description="Explicit catalog gaps that must be handled outside technique IDs.",
        mime_type="application/json",
    )
    def external_requirements_resource() -> str:
        with catalog_api.open_db(state.database) as db:
            cat = catalog_api.get_catalog(db, semantic=False)
            return json.dumps(cat["external_requirements"], ensure_ascii=False, indent=2)

    return mcp


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DATABASE, help="Path to techniques.sqlite3")
    args = parser.parse_args(argv)
    server = create_server(args.database)
    server.run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
