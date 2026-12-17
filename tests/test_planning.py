"""End-to-end checks over DB, docs, CLI, MCP, planner, and HTTP dashboard/API.

Run: python3 tests/test_planning.py   (or .venv/bin/python tests/test_planning.py)
"""
import asyncio
import importlib.util
import json
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import catalog_api
import generate_docs

PORT = 18765


def http(method, path, body=None, raw=False):
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            raw_bytes = r.read() or b"{}"
            try:
                return r.status, json.loads(raw_bytes)
            except Exception:
                return r.status, {"raw": raw_bytes.decode("utf-8", "replace")[:200]}
    except urllib.error.HTTPError as e:
        raw_bytes = e.read() or b"{}"
        try:
            return e.code, json.loads(raw_bytes)
        except Exception:
            return e.code, {"raw": raw_bytes.decode("utf-8", "replace")[:200]}


def fixture(name):
    return json.loads((ROOT / "tests" / "fixtures" / f"{name}.json").read_text())


def run_cli(*args, stdin_text=None, expect_ok=True):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "techniques_cli.py"), *args],
        cwd=ROOT,
        input=stdin_text,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if expect_ok:
        assert proc.returncode == 0, f"CLI failed ({args}): {proc.stderr}"
    else:
        assert proc.returncode != 0, f"CLI unexpectedly succeeded ({args})"
    return proc


def check_planner_units():
    # relevant() must stand alone (regression: it once used a loop variable instead of t["id"])
    import planner

    catalog = {
        "techniques": {
            "1": {
                "id": 1,
                "slug": "t1",
                "primary_group": "attention-position-longrange",
                "groups": [],
                "stages": [],
                "secondaries": set(),
                "out": [],
                "inc": [],
            }
        },
        "stages": [],
        "groups": [],
        "relationships": {"out": {}, "in": {}},
    }
    out = planner.plan({"starting_point": "serving_only", "architecture": "dense"}, catalog)
    assert out["status"] in ("valid", "conditional", "needs_input")


def check_db():
    db = sqlite3.connect(f"file:{ROOT / 'techniques.sqlite3'}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
        tech_count = db.execute("SELECT COUNT(*) FROM techniques").fetchone()[0]
        cite_count = db.execute("SELECT COUNT(*) FROM technique_sources").fetchone()[0]
        assert tech_count >= 286
        assert cite_count >= 900
        assert (
            db.execute(
                "SELECT COUNT(*) FROM techniques t WHERE NOT EXISTS "
                "(SELECT 1 FROM technique_categories tc WHERE tc.technique_id=t.id)"
            ).fetchone()[0]
            == 0
        )
        assert (
            db.execute(
                "SELECT COUNT(*) FROM techniques t WHERE NOT EXISTS "
                "(SELECT 1 FROM technique_groups tg WHERE tg.technique_id=t.id AND tg.is_primary=1)"
            ).fetchone()[0]
            == 0
        )
        assert (
            db.execute(
                "SELECT COUNT(*) FROM techniques t WHERE NOT EXISTS "
                "(SELECT 1 FROM technique_guidance g WHERE g.technique_id=t.id)"
            ).fetchone()[0]
            == 0
        )
        assert (
            db.execute(
                "SELECT COUNT(*) FROM techniques t WHERE NOT EXISTS "
                "(SELECT 1 FROM technique_stages s WHERE s.technique_id=t.id)"
            ).fetchone()[0]
            == 0
        )
        assert (
            db.execute(
                "SELECT COUNT(*) FROM technique_relationships WHERE from_technique_id=to_technique_id"
            ).fetchone()[0]
            == 0
        )
        assert (
            db.execute(
                "SELECT COUNT(*) FROM technique_relationships "
                "WHERE rel_type IN ('alternative_to','conflicts_with','complements') "
                "AND from_technique_id > to_technique_id"
            ).fetchone()[0]
            == 0
        )
        # Ensure `requires` graph is acyclic
        req_adj = {}
        for r in db.execute(
            "SELECT from_technique_id, to_technique_id FROM technique_relationships WHERE rel_type='requires'"
        ):
            req_adj.setdefault(r["from_technique_id"], []).append(r["to_technique_id"])
        state = {}

        def dfs(node):
            state[node] = 1
            for nxt in req_adj.get(node, []):
                st = state.get(nxt, 0)
                assert st != 1, f"Cycle detected in requires graph at {nxt}"
                if st == 0:
                    dfs(nxt)
            state[node] = 2

        for start in list(req_adj):
            if state.get(start, 0) == 0:
                dfs(start)

        rels = db.execute("SELECT COUNT(*) FROM technique_relationships").fetchone()[0]
        print(f"DB checks passed; techniques: {tech_count}, citations: {cite_count}, relationships: {rels}")
    finally:
        db.close()


def check_generated_docs():
    expected = generate_docs.build_expected_files(ROOT / "techniques.sqlite3")
    problems = generate_docs.check_docs(ROOT / "docs", expected)
    assert not problems, f"Generated docs out of date: {problems}"
    assert (ROOT / "docs" / "catalog-map.md").is_file()
    assert (ROOT / "docs" / "catalog-map.json").is_file()
    assert len(list((ROOT / "docs" / "groups").glob("*.md"))) == 15
    print(f"Generated docs check passed ({len(expected)} files up to date)")


def check_cli():
    cat = json.loads(run_cli("catalog").stdout)
    assert cat["total"] >= 286 and len(cat["decision_groups"]) == 15 and len(cat["external_requirements"]) == 3

    # Brief search by default (no detail prose, includes snippet)
    sr = json.loads(run_cli("search", "indexer warmup", "--category", "attention-sequence", "--limit", "3").stdout)
    assert sr["count"] >= 1 and sr["returned"] <= 3
    assert "detail" not in sr["items"][0] and "snippet" in sr["items"][0]

    # Full search includes detail + sources
    sr_full = json.loads(run_cli("search", "indexer warmup", "--limit", "1", "--full").stdout)
    assert "detail" in sr_full["items"][0] and "sources" in sr_full["items"][0]

    # Filter-only browse (no query) + primary-only + confidence
    browse_all = json.loads(run_cli("search", "--decision-group", "precision-lowbit", "--limit", "100").stdout)
    browse_pri = json.loads(
        run_cli("search", "--decision-group", "precision-lowbit", "--primary-only", "--limit", "100").stdout
    )
    # Derive the expected primary count from the DB so adding techniques never breaks this check.
    with catalog_api.open_db() as db:
        expected_primary = db.execute(
            "SELECT COUNT(*) FROM technique_groups tg JOIN decision_groups g ON g.id=tg.group_id "
            "WHERE g.slug='precision-lowbit' AND tg.is_primary=1"
        ).fetchone()[0]
    assert expected_primary > 0
    assert browse_all["count"] > browse_pri["count"] == expected_primary

    # Get single by numeric ID (--brief) and batch by mixed ID + slug
    t1 = json.loads(run_cli("get", "1", "--brief").stdout)
    assert t1["id"] == 1 and "planning_guidance" in t1 and "detail" not in t1
    batch = json.loads(run_cli("get", "1", t1["slug"], "120", "--sections", "summary,guidance").stdout)
    assert batch["count"] == 2 and batch["missing"] == []

    # Related deduplicates symmetric edges + supports transitive requires
    rel = json.loads(run_cli("related", "3", "--transitive-requires").stdout)
    assert rel["technique"]["id"] == 3 and "transitive_requires" in rel
    seen_sym = set()
    for e in rel["relationships"]:
        if e["direction"] == "symmetric":
            key = (e["type"], e["technique_id"])
            assert key not in seen_sym
            seen_sym.add(key)

    # Group brief
    grp_md = run_cli("group", "precision-lowbit").stdout
    assert "# 7. precision-lowbit" in grp_md
    grp_json = json.loads(run_cli("group", "precision-lowbit", "--format", "json").stdout)
    assert grp_json["primary_count"] == expected_primary

    # Source lookup: markdown hit, markdown miss (no full-file dump), pdf, web
    src_ok = json.loads(
        run_cli("source", "source-2/Kimi_K3_Technical_Report.md#621-capability-evaluation").stdout
    )
    assert src_ok["format"] == "markdown" and src_ok["section_found"] is True and src_ok["markdown"]
    src_miss = json.loads(
        run_cli("source", "source-2/Kimi_K3_Technical_Report.md#definitely-not-a-heading").stdout
    )
    assert src_miss["section_found"] is False and src_miss["markdown"] is None and src_miss["suggested_anchors"]

    with catalog_api.open_db() as db:
        pdf_row = db.execute("SELECT path FROM sources WHERE format='pdf' LIMIT 1").fetchone()
        web_row = db.execute("SELECT path FROM sources WHERE format='web' LIMIT 1").fetchone()
    if pdf_row:
        src_pdf = json.loads(run_cli("source", f"{pdf_row['path']}#page=2").stdout)
        assert src_pdf["format"] == "pdf" and src_pdf["page"] == 2
    if web_row:
        src_web = json.loads(run_cli("source", web_row["path"]).stdout)
        assert src_web["format"] == "web" and src_web["target"] == web_row["path"]

    # Plan: summary, brief with stage filter, stdin, and invalid spec error
    p_sum = json.loads(run_cli("plan", "tests/fixtures/B_longcontext_moe.json", "--summary").stdout)
    assert p_sum["status"] == "valid" and p_sum["detail"] == "summary"
    p_stage = json.loads(
        run_cli("plan", "-", "--stage", "serving-validation", stdin_text=(ROOT / "tests/fixtures/B_longcontext_moe.json").read_text()).stdout
    )
    assert p_stage["summary_counts"]["returned_steps"] <= p_stage["summary_counts"]["total_steps"]
    assert all(st["stage"] == "serving-validation" for st in p_stage["recommended"]["steps"])
    run_cli("plan", "tests/fixtures/edge_invalid_precision.json", expect_ok=False)
    print("CLI checks passed")


def check_mcp():
    venv_py = catalog_api.venv_python()
    if importlib.util.find_spec("mcp") is None:
        if venv_py.is_file():
            proc = subprocess.run(
                [str(venv_py), "-c", "import sys; sys.path.insert(0, 'tests'); import test_planning; test_planning._check_mcp_inprocess()"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert proc.returncode == 0, f"MCP checks failed in .venv: {proc.stderr}\n{proc.stdout}"
            print(proc.stdout.strip())
            return
        print("MCP checks skipped (mcp package not installed)")
        return
    _check_mcp_inprocess()


def _check_mcp_inprocess():
    import mcp_server

    srv = mcp_server.create_server(ROOT / "techniques.sqlite3")

    async def _run():
        tools = await srv.list_tools()
        tool_names = {t.name for t in tools}
        expected_tools = {
            "list_groups",
            "get_group_brief",
            "search_techniques",
            "get_technique",
            "get_techniques",
            "get_related",
            "get_source_section",
            "plan",
        }
        assert expected_tools.issubset(tool_names), f"Missing MCP tools: {expected_tools - tool_names}"

        res_groups = await srv.call_tool("list_groups", {})
        assert not res_groups.is_error
        groups_data = json.loads(res_groups.content[0].text)
        assert len(groups_data["decision_groups"]) == 15

        res_search = await srv.call_tool(
            "search_techniques", {"query": "indexer warmup", "limit": 3}
        )
        assert not res_search.is_error
        search_data = json.loads(res_search.content[0].text)
        assert search_data["count"] >= 1 and "detail" not in search_data["items"][0]

        res_get = await srv.call_tool("get_technique", {"identifier": 120, "view": "brief"})
        assert not res_get.is_error and json.loads(res_get.content[0].text)["id"] == 120

        res_batch = await srv.call_tool("get_techniques", {"identifiers": [1, 120], "view": "brief"})
        assert not res_batch.is_error and json.loads(res_batch.content[0].text)["count"] == 2

        res_rel = await srv.call_tool("get_related", {"identifier": 3, "transitive_requires": True})
        assert not res_rel.is_error and "transitive_requires" in json.loads(res_rel.content[0].text)

        res_src = await srv.call_tool(
            "get_source_section",
            {"path_or_target": "source-2/Kimi_K3_Technical_Report.md#nonexistent-anchor"},
        )
        src_data = json.loads(res_src.content[0].text)
        assert src_data["section_found"] is False and src_data["markdown"] is None

        res_plan = await srv.call_tool(
            "plan",
            {"spec": fixture("A_small_dense_scratch"), "detail": "summary"},
        )
        assert not res_plan.is_error
        plan_data = json.loads(res_plan.content[0].text)
        assert plan_data["status"] in ("valid", "conditional") and plan_data["detail"] == "summary"

        # Resources
        cmap = list(await srv.read_resource("techniques://catalog-map"))
        assert "# Techniques Catalog Map" in cmap[0].content
        gb = list(await srv.read_resource("techniques://groups/precision-lowbit"))
        assert "# 7. precision-lowbit" in gb[0].content
        ext = list(await srv.read_resource("techniques://external-requirements"))
        assert len(json.loads(ext[0].content)) == 3

    asyncio.run(_run())
    print("MCP checks passed (8 tools + 4 resources)")


def check_api():
    st, cat = http("GET", "/api/catalog")
    assert st == 200 and cat["mapping_version"] == 1 and len(cat["decision_groups"]) == 15
    assert len(cat["lifecycle_stages"]) == 11 and cat["total"] >= 286
    st, lst = http("GET", "/api/techniques?decision_group=attention-position-longrange&limit=5")
    assert st == 200 and lst["count"] >= 20 and len(lst["items"]) == 5
    st, lst2 = http("GET", "/api/techniques?lifecycle_stage=serving-validation")
    assert st == 200 and lst2["count"] > 0
    st, bad = http("GET", "/api/techniques?decision_group=nope")
    assert st == 400
    st, one = http("GET", "/api/techniques?q=indexer+warmup&category=attention-sequence")
    assert st == 200
    slug = one["items"][0]["slug"]
    st, det = http("GET", f"/api/technique?slug={slug}")
    assert st == 200 and det["planning_guidance"] and det["primary_decision_group"] and ("relationships_out" in det)
    st, src = http("GET", "/api/source?path=source-2%2FKimi_K3_Technical_Report.md&anchor=621-capability-evaluation")
    assert st == 200 and src["section_found"] is True and src["markdown"]
    # contrasting specs
    _, a = http("POST", "/api/plan", fixture("A_small_dense_scratch"))
    _, b = http("POST", "/api/plan", fixture("B_longcontext_moe"))
    _, c = http("POST", "/api/plan", fixture("C_coding_checkpoint_posttrain"))
    _, d = http("POST", "/api/plan", fixture("D_serving_contradiction"))
    _, e = http("POST", "/api/plan", fixture("E_underspecified_best_model"))
    assert a["status"] in ("valid", "conditional") and 120 in a["recommended"]["technique_ids"]
    assert d["status"] == "infeasible" and d["feasibility"]["weight_lower_bound_gib"] > 13.0
    assert e["status"] == "needs_input" and e["missing_inputs"]
    assert len(a["recommended"]["technique_ids"]) != len(b["recommended"]["technique_ids"])
    # compact plan over HTTP
    st, b_sum = http("POST", "/api/plan?detail=summary", fixture("B_longcontext_moe"))
    assert st == 200 and b_sum["detail"] == "summary"
    # no step precedes hard prerequisite in A
    pos = {t: i for i, t in enumerate(a["recommended"]["technique_ids"])}
    for s in a["recommended"]["steps"]:
        for dep in s["dependencies"]:
            assert pos[dep] < pos[s["technique_id"]]
    # parallel levels exist
    assert any(s["parallel_level"] == 0 for s in a["recommended"]["steps"])
    # failures
    st, _ = http("POST", "/api/plan", b"{not json")
    assert st == 400
    st, err = http("POST", "/api/plan", fixture("edge_invalid_precision"))
    assert st == 400 and err["errors"]
    st, err = http("POST", "/api/plan", fixture("edge_unknown_technique"))
    assert st == 400
    st, blk = http("POST", "/api/plan", fixture("edge_excluded_prereq"))
    assert any(x["code"] == "excluded_prerequisite" for x in blk["blockers"])
    # existing behavior: home + explore + graph + bm25
    st, _h = http("GET", "/")
    assert st == 200
    st, exp = http("GET", "/explore")
    assert st == 200 and "Knowledge Base" in exp.get("raw", "")
    st, graph = http("GET", "/api/graph")
    assert st == 200 and graph["total"] == len(graph["nodes"]) and len(graph["edges"]) == graph["relationships_count"]
    assert len(graph["decision_groups"]) == 15 and len(graph["lifecycle_stages"]) == 11
    assert graph["nodes"][0]["primary_group"] and isinstance(graph["nodes"][0]["stages"], list)
    st, kw = http("GET", "/api/techniques?q=KL+gradient")
    assert st == 200 and kw["count"] >= 1
    print(
        "HTTP checks passed",
        {
            "A": len(a["recommended"]["technique_ids"]),
            "B": len(b["recommended"]["technique_ids"]),
            "C": len(c["recommended"]["technique_ids"]),
            "D_status": d["status"],
            "E_steps": len(e["recommended"]["technique_ids"]),
        },
    )


def main():
    check_planner_units()
    check_db()
    check_generated_docs()
    check_cli()
    check_mcp()
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "server.py"), "--port", str(PORT)],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(50):
            try:
                http("GET", "/api/catalog")
                break
            except Exception:
                time.sleep(0.3)
        check_api()
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
