"""End-to-end checks over HTTP + DB + planner invariants. Run: python3 -m pytest tests -q  OR  python3 tests/test_planning.py"""
import json, os, sqlite3, subprocess, sys, time, urllib.request, urllib.error
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
PORT = 18765
def http(method, path, body=None, raw=False):
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read() or b"{}"
            try: return r.status, json.loads(raw)
            except Exception: return r.status, {"raw": raw.decode("utf-8", "replace")[:200]}
    except urllib.error.HTTPError as e:
        raw = e.read() or b"{}"
        try: return e.code, json.loads(raw)
        except Exception: return e.code, {"raw": raw.decode("utf-8", "replace")[:200]}
def fixture(name): return json.loads((ROOT/"tests"/"fixtures"/f"{name}.json").read_text())
def check_api():
    st, cat = http("GET", "/api/catalog"); assert st == 200 and cat["mapping_version"] == 1 and len(cat["decision_groups"]) == 15
    assert len(cat["lifecycle_stages"]) == 11 and cat["total"] == 270
    st, lst = http("GET", "/api/techniques?decision_group=attention-position-longrange&limit=5")
    assert st == 200 and lst["count"] >= 20
    st, lst2 = http("GET", "/api/techniques?lifecycle_stage=serving-validation")
    assert st == 200 and lst2["count"] > 0
    st, bad = http("GET", "/api/techniques?decision_group=nope"); assert st == 400
    st, one = http("GET", "/api/techniques?q=indexer+warmup&category=attention-sequence")
    assert st == 200
    slug = one["items"][0]["slug"]
    st, det = http("GET", f"/api/technique?slug={slug}")
    assert st == 200 and det["planning_guidance"] and det["primary_decision_group"] and ("relationships_out" in det)
    # contrasting specs
    _, a = http("POST", "/api/plan", fixture("A_small_dense_scratch"))
    _, b = http("POST", "/api/plan", fixture("B_longcontext_moe"))
    _, c = http("POST", "/api/plan", fixture("C_coding_checkpoint_posttrain"))
    _, d = http("POST", "/api/plan", fixture("D_serving_contradiction"))
    _, e = http("POST", "/api/plan", fixture("E_underspecified_best_model"))
    assert a["status"] in ("valid","conditional") and 120 in a["recommended"]["technique_ids"]
    assert d["status"] == "infeasible" and d["feasibility"]["weight_lower_bound_gib"] > 13.0
    assert e["status"] == "needs_input" and e["missing_inputs"]
    assert len(a["recommended"]["technique_ids"]) != len(b["recommended"]["technique_ids"])
    # no step precedes hard prerequisite in A
    pos = {t:i for i,t in enumerate(a["recommended"]["technique_ids"])}
    for s in a["recommended"]["steps"]:
        for dep in s["dependencies"]: assert pos[dep] < pos[s["technique_id"]]
    # parallel levels exist
    assert any(s["parallel_level"] == 0 for s in a["recommended"]["steps"])
    # failures
    st, _ = http("POST", "/api/plan", b"{not json"); assert st == 400
    st, err = http("POST", "/api/plan", fixture("edge_invalid_precision")); assert st == 400 and err["errors"]
    st, err = http("POST", "/api/plan", fixture("edge_unknown_technique")); assert st == 400
    st, blk = http("POST", "/api/plan", fixture("edge_excluded_prereq"))
    assert any(x["code"] == "excluded_prerequisite" for x in blk["blockers"])
    # existing behavior: home + bm25
    st, _h = http("GET", "/"); assert st == 200
    st, kw = http("GET", "/api/techniques?q=KL+gradient"); assert st == 200 and kw["count"] >= 1
    print("HTTP checks passed", {"A": len(a["recommended"]["technique_ids"]), "B": len(b["recommended"]["technique_ids"]), "C": len(c["recommended"]["technique_ids"]), "D_status": d["status"], "E_steps": len(e["recommended"]["technique_ids"])})
def check_planner_units():
    # relevant() must stand alone (regression: it once used a loop variable instead of t["id"])
    sys.path.insert(0, str(ROOT))
    import planner
    catalog = {"techniques": {"1": {"id": 1, "slug": "t1", "primary_group": "attention-position-longrange",
                                    "groups": [], "stages": [], "secondaries": set(), "out": [], "inc": []}},
               "stages": [], "groups": [], "relationships": {"out": {}, "in": {}}}
    out = planner.plan({"starting_point": "serving_only", "architecture": "dense"}, catalog)
    assert out["status"] in ("valid", "conditional", "needs_input")
def check_db():
    db = sqlite3.connect(f"file:{ROOT/'techniques.sqlite3'}?mode=ro", uri=True); db.row_factory = sqlite3.Row
    assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert not db.execute("PRAGMA foreign_key_check").fetchall()
    assert db.execute("SELECT COUNT(*) FROM techniques").fetchone()[0] == 270
    assert db.execute("SELECT COUNT(*) FROM technique_sources").fetchone()[0] == 844
    assert db.execute("SELECT COUNT(*) FROM techniques t WHERE NOT EXISTS (SELECT 1 FROM technique_groups tg WHERE tg.technique_id=t.id AND tg.is_primary=1)").fetchone()[0] == 0
    assert db.execute("SELECT COUNT(*) FROM techniques t WHERE NOT EXISTS (SELECT 1 FROM technique_guidance g WHERE g.technique_id=t.id)").fetchone()[0] == 0
    assert db.execute("SELECT COUNT(*) FROM techniques t WHERE NOT EXISTS (SELECT 1 FROM technique_stages s WHERE s.technique_id=t.id)").fetchone()[0] == 0
    assert db.execute("SELECT COUNT(*) FROM technique_relationships WHERE from_technique_id=to_technique_id").fetchone()[0] == 0
    rels = db.execute("SELECT COUNT(*) FROM technique_relationships").fetchone()[0]
    print("DB checks passed; relationships:", rels)
def main():
    check_planner_units()
    check_db()
    proc = subprocess.Popen([sys.executable, str(ROOT/"server.py"), "--port", str(PORT)], cwd=ROOT,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try: http("GET", "/api/catalog"); break
            except Exception: time.sleep(0.3)
        check_api()
    finally:
        proc.terminate(); proc.wait(timeout=10)
    print("ALL CHECKS PASSED")
if __name__ == "__main__": main()
