"""Additive schema-v3 planning migration, idempotent import, backup/rollback/export.

Usage:
  python3 planning_migrate.py backup  [--db techniques.sqlite3] [--out backups/pre-v3.sqlite3]
  python3 planning_migrate.py apply   [--db techniques.sqlite3] [--data planning_data] [--backup backups/pre-v3.sqlite3]
  python3 planning_migrate.py rollback [--db techniques.sqlite3] [--backup backups/pre-v3.sqlite3]
  python3 planning_migrate.py export  [--db techniques.sqlite3] [--out technique_map.json]
  python3 planning_migrate.py validate [--db techniques.sqlite3]
Rollback restores the verified pre-migration backup (original techniques/categories/citations preserved).
"""
import argparse, glob, hashlib, json, shutil, sqlite3, sys
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SYMMETRIC = {"alternative_to", "conflicts_with", "complements"}

DDL = """
CREATE TABLE IF NOT EXISTS decision_groups (
  id INTEGER PRIMARY KEY, slug TEXT UNIQUE NOT NULL, name TEXT NOT NULL,
  ordinal INTEGER NOT NULL, description TEXT NOT NULL, inclusion TEXT NOT NULL) STRICT;
CREATE TABLE IF NOT EXISTS lifecycle_stages (
  id INTEGER PRIMARY KEY, slug TEXT UNIQUE NOT NULL, name TEXT NOT NULL,
  ordinal INTEGER NOT NULL, description TEXT NOT NULL) STRICT;
CREATE TABLE IF NOT EXISTS relationship_types (
  slug TEXT PRIMARY KEY, name TEXT NOT NULL, symmetric INTEGER NOT NULL CHECK (symmetric IN (0,1)),
  description TEXT NOT NULL) STRICT;
CREATE TABLE IF NOT EXISTS technique_groups (
  technique_id INTEGER NOT NULL REFERENCES techniques(id) ON DELETE CASCADE,
  group_id INTEGER NOT NULL REFERENCES decision_groups(id) ON DELETE CASCADE,
  is_primary INTEGER NOT NULL CHECK (is_primary IN (0,1)),
  PRIMARY KEY (technique_id, group_id)) STRICT;
CREATE UNIQUE INDEX IF NOT EXISTS one_primary_group ON technique_groups(technique_id) WHERE is_primary=1;
CREATE INDEX IF NOT EXISTS technique_groups_by_group ON technique_groups(group_id, technique_id);
CREATE TABLE IF NOT EXISTS technique_stages (
  technique_id INTEGER NOT NULL REFERENCES techniques(id) ON DELETE CASCADE,
  stage_id INTEGER NOT NULL REFERENCES lifecycle_stages(id) ON DELETE CASCADE,
  role TEXT NOT NULL CHECK (role IN ('decide','implement','validate')),
  PRIMARY KEY (technique_id, stage_id, role)) STRICT;
CREATE INDEX IF NOT EXISTS technique_stages_by_stage ON technique_stages(stage_id, technique_id);
CREATE TABLE IF NOT EXISTS technique_guidance (
  technique_id INTEGER PRIMARY KEY REFERENCES techniques(id) ON DELETE CASCADE,
  problem TEXT NOT NULL, mechanism TEXT NOT NULL, decision_changed TEXT NOT NULL,
  applicability TEXT NOT NULL, skip_reasons TEXT NOT NULL, required_capabilities TEXT NOT NULL,
  inputs TEXT NOT NULL, implementation TEXT NOT NULL, outputs TEXT NOT NULL,
  benefits TEXT NOT NULL, costs TEXT NOT NULL, failure_modes TEXT NOT NULL,
  sensitivity TEXT NOT NULL, baseline TEXT NOT NULL, success_criteria TEXT NOT NULL,
  diagnostics TEXT NOT NULL, fallback TEXT NOT NULL,
  confidence TEXT NOT NULL CHECK (confidence IN ('high','medium','low')),
  evidence_notes TEXT NOT NULL) STRICT;
CREATE TABLE IF NOT EXISTS technique_relationships (
  id INTEGER PRIMARY KEY,
  from_technique_id INTEGER NOT NULL REFERENCES techniques(id) ON DELETE CASCADE,
  to_technique_id INTEGER NOT NULL REFERENCES techniques(id) ON DELETE CASCADE,
  rel_type TEXT NOT NULL REFERENCES relationship_types(slug),
  scope TEXT NOT NULL DEFAULT '', conditions TEXT NOT NULL DEFAULT '',
  rationale TEXT NOT NULL, evidence_status TEXT NOT NULL CHECK (evidence_status IN ('reported','inferred','unknown')),
  evidence_refs TEXT NOT NULL DEFAULT '',
  CHECK (from_technique_id <> to_technique_id),
  UNIQUE (from_technique_id, to_technique_id, rel_type)) STRICT;
CREATE INDEX IF NOT EXISTS rel_from ON technique_relationships(from_technique_id, rel_type);
CREATE INDEX IF NOT EXISTS rel_to ON technique_relationships(to_technique_id, rel_type);
CREATE TABLE IF NOT EXISTS external_requirements (
  slug TEXT PRIMARY KEY, title TEXT NOT NULL, description TEXT NOT NULL,
  stage_id INTEGER REFERENCES lifecycle_stages(id)) STRICT;
CREATE TABLE IF NOT EXISTS planning_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL) STRICT;
"""

def connect(path, read_only=False):
    uri = f"file:{Path(path).resolve()}?mode=ro" if read_only else f"file:{Path(path).resolve()}?mode=rw"
    db = sqlite3.connect(uri, uri=True); db.row_factory = sqlite3.Row
    if not read_only: db.execute("PRAGMA foreign_keys=ON")
    return db

def do_backup(db_path, out):
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists(): out.unlink()
    with closing(connect(db_path, True)) as src, closing(sqlite3.connect(out)) as dst:
        src.backup(dst)
    with closing(connect(out, True)) as v:
        ok = v.execute("PRAGMA integrity_check").fetchone()[0]
        n = v.execute("SELECT COUNT(*) FROM techniques").fetchone()[0]
    print(json.dumps({"backup": str(out), "integrity": ok, "techniques": n})); return out

def load_records(data_dir):
    data_dir = Path(data_dir); recs = {}
    voc = json.loads((data_dir/"vocabulary.json").read_text())
    for f in sorted(glob.glob(str(data_dir/"batch_*"))):
        rows = []
        if f.endswith(".jsonl"): rows = [json.loads(l) for l in open(f) if l.strip()]
        elif f.endswith(".json"): rows = json.load(open(f))
        for r in rows:
            if r["id"] in recs: raise ValueError(f"duplicate record id {r['id']} in {f}")
            recs[r["id"]] = r
    return voc, recs

def canonical_edges(recs):
    """Dedup symmetric edges to (min,max,type); keep richest rationale."""
    edges = {}
    for tid, r in recs.items():
        for e in r.get("relationships", []):
            frm, to, typ = tid, int(e["to"]), e["type"]
            if frm == to: raise ValueError(f"self-edge {frm}")
            if typ in SYMMETRIC and frm > to: frm, to = to, frm
            key = (frm, to, typ)
            if key not in edges: edges[key] = (frm, to, e)
    return list(edges.values())

def apply_all(db_path, data_dir, backup_out=None):
    voc, recs = load_records(data_dir)
    with closing(connect(db_path)) as db:
        ids = {r[0] for r in db.execute("SELECT id FROM techniques")}
        missing = sorted(ids - set(recs)); extra = sorted(set(recs) - ids)
        if missing or extra: raise ValueError(f"coverage mismatch missing={missing} extra={extra}")
        with db:
            db.executescript(DDL)
            for g in voc["decision_groups"]:
                db.execute("INSERT INTO decision_groups(slug,name,ordinal,description,inclusion) VALUES(?,?,?,?,?) ON CONFLICT(slug) DO UPDATE SET name=excluded.name,ordinal=excluded.ordinal,description=excluded.description,inclusion=excluded.inclusion",
                           (g["slug"],g["name"],g["ordinal"],g["description"],g["inclusion"]))
            for s in voc["lifecycle_stages"]:
                db.execute("INSERT INTO lifecycle_stages(slug,name,ordinal,description) VALUES(?,?,?,?) ON CONFLICT(slug) DO UPDATE SET name=excluded.name,ordinal=excluded.ordinal,description=excluded.description",
                           (s["slug"],s["name"],s["ordinal"],s["description"]))
            for t in voc["relationship_types"]:
                db.execute("INSERT INTO relationship_types VALUES(?,?,?,?) ON CONFLICT(slug) DO UPDATE SET name=excluded.name,symmetric=excluded.symmetric,description=excluded.description",
                           (t["slug"],t["name"],t["symmetric"],t["description"]))
            gmap = {r["slug"]:r["id"] for r in db.execute("SELECT id,slug FROM decision_groups")}
            smap = {r["slug"]:r["id"] for r in db.execute("SELECT id,slug FROM lifecycle_stages")}
            for er in voc.get("external_requirements",[]):
                db.execute("INSERT INTO external_requirements VALUES(?,?,?,?) ON CONFLICT(slug) DO UPDATE SET title=excluded.title,description=excluded.description,stage_id=excluded.stage_id",
                           (er["slug"],er["title"],er["description"],smap.get(er.get("stage_slug"))))
            # idempotent replace of planning rows only
            db.execute("DELETE FROM technique_relationships"); db.execute("DELETE FROM technique_guidance")
            db.execute("DELETE FROM technique_groups"); db.execute("DELETE FROM technique_stages")
            gcols = ["problem","mechanism","decision_changed","applicability","skip_reasons","required_capabilities","inputs","implementation","outputs","benefits","costs","failure_modes","sensitivity","baseline","success_criteria","diagnostics","fallback","confidence","evidence_notes"]
            for tid, r in sorted(recs.items()):
                db.execute("INSERT INTO technique_groups VALUES(?,?,1)", (tid, gmap[r["primary_group"]]))
                for sg in r.get("secondary_groups",[]):
                    if sg == r["primary_group"]: raise ValueError(f"id {tid} secondary==primary")
                    db.execute("INSERT INTO technique_groups VALUES(?,?,0)", (tid, gmap[sg]))
                seen=set()
                for st in r["stages"]:
                    k=(tid,st["stage"],st["role"])
                    if k in seen: continue
                    seen.add(k); db.execute("INSERT INTO technique_stages VALUES(?,?,?)",(tid,smap[st["stage"]],st["role"]))
                g = r["guidance"]
                db.execute(f"INSERT INTO technique_guidance(technique_id,{','.join(gcols)}) VALUES({','.join('?'*20)})",
                           (tid, *[g[c] for c in gcols]))
            for frm,to,e in canonical_edges(recs):
                db.execute("INSERT INTO technique_relationships(from_technique_id,to_technique_id,rel_type,scope,conditions,rationale,evidence_status,evidence_refs) VALUES(?,?,?,?,?,?,?,?)",
                           (frm,to,e["type"],e.get("scope",""),e.get("conditions",""),e["rationale"],e["evidence_status"],e.get("evidence_refs","")))
            db.execute("INSERT INTO planning_meta VALUES('mapping_version','1') ON CONFLICT(key) DO UPDATE SET value=excluded.value")
            db.execute("INSERT INTO planning_meta VALUES('schema_version','3') ON CONFLICT(key) DO UPDATE SET value=excluded.value")
            db.execute("PRAGMA user_version=3")
    print(json.dumps({"applied": len(recs), "edges": len(canonical_edges(recs)), "user_version": 3}))

def build_export(db_path):
    with closing(connect(db_path, True)) as db:
        mv = db.execute("SELECT value FROM planning_meta WHERE key='mapping_version'").fetchone()
        groups = [dict(r) for r in db.execute("SELECT * FROM decision_groups ORDER BY ordinal,slug")]
        stages = [dict(r) for r in db.execute("SELECT * FROM lifecycle_stages ORDER BY ordinal,slug")]
        rtypes = [dict(r) for r in db.execute("SELECT * FROM relationship_types ORDER BY slug")]
        ext = [dict(r) for r in db.execute("SELECT e.slug,e.title,e.description,s.slug AS stage_slug FROM external_requirements e LEFT JOIN lifecycle_stages s ON s.id=e.stage_id ORDER BY e.slug")]
        techs = {}
        for t in db.execute("SELECT id,slug,title FROM techniques ORDER BY id"):
            techs[t["id"]] = {"id":t["id"],"slug":t["slug"],"title":t["title"],"groups":[],"primary_group":None,"stages":[],"guidance":None,"relationships_out":[],"relationships_in":[]}
        for r in db.execute("SELECT tg.technique_id,tg.is_primary,g.slug FROM technique_groups tg JOIN decision_groups g ON g.id=tg.group_id ORDER BY tg.technique_id,tg.is_primary DESC,g.slug"):
            techs[r["technique_id"]]["groups"].append(r["slug"])
            if r["is_primary"]: techs[r["technique_id"]]["primary_group"]=r["slug"]
        for r in db.execute("SELECT ts.technique_id,ts.role,s.slug FROM technique_stages ts JOIN lifecycle_stages s ON s.id=ts.stage_id ORDER BY ts.technique_id,s.ordinal,ts.role"):
            techs[r["technique_id"]]["stages"].append({"stage":r["slug"],"role":r["role"]})
        for r in db.execute("SELECT * FROM technique_guidance"):
            techs[r["technique_id"]]["guidance"]={k:r[k] for k in r.keys() if k!="technique_id"}
        for r in db.execute("SELECT * FROM technique_relationships ORDER BY from_technique_id,to_technique_id,rel_type"):
            e={"from_id":r["from_technique_id"],"to_id":r["to_technique_id"],"from_slug":techs[r["from_technique_id"]]["slug"],"to_slug":techs[r["to_technique_id"]]["slug"],"type":r["rel_type"],"scope":r["scope"],"conditions":r["conditions"],"rationale":r["rationale"],"evidence_status":r["evidence_status"],"evidence_refs":r["evidence_refs"]}
            techs[r["from_technique_id"]]["relationships_out"].append(e); techs[r["to_technique_id"]]["relationships_in"].append(e)
        return {"mapping_version": int(mv[0]) if mv else None, "decision_groups":groups, "lifecycle_stages":stages,
                "relationship_types":rtypes, "external_requirements":ext, "techniques":[techs[k] for k in sorted(techs)],
                "counts":{"techniques":len(techs),"relationships":db.execute("SELECT COUNT(*) FROM technique_relationships").fetchone()[0]}}

def do_export(db_path, out):
    data = build_export(db_path); text = json.dumps(data, ensure_ascii=False, sort_keys=True, indent=1)+"\n"
    Path(out).write_text(text)
    print(json.dumps({"export":str(out),"sha256":hashlib.sha256(text.encode()).hexdigest(),"techniques":data["counts"]["techniques"],"relationships":data["counts"]["relationships"]}))
    return data

def validate(db_path):
    with closing(connect(db_path, True)) as db:
        out={}
        out["integrity"]=db.execute("PRAGMA integrity_check").fetchone()[0]
        out["fk"]=len(db.execute("PRAGMA foreign_key_check").fetchall())
        out["user_version"]=db.execute("PRAGMA user_version").fetchone()[0]
        out["techniques"]=db.execute("SELECT COUNT(*) FROM techniques").fetchone()[0]
        out["citations"]=db.execute("SELECT COUNT(*) FROM technique_sources").fetchone()[0]
        out["no_primary"]=db.execute("SELECT COUNT(*) FROM techniques t WHERE NOT EXISTS (SELECT 1 FROM technique_groups tg WHERE tg.technique_id=t.id AND tg.is_primary=1)").fetchone()[0]
        out["multi_primary"]=db.execute("SELECT COUNT(*) FROM (SELECT technique_id FROM technique_groups WHERE is_primary=1 GROUP BY technique_id HAVING COUNT(*)>1)").fetchone()[0]
        out["no_guidance"]=db.execute("SELECT COUNT(*) FROM techniques t WHERE NOT EXISTS (SELECT 1 FROM technique_guidance g WHERE g.technique_id=t.id)").fetchone()[0]
        out["no_stages"]=db.execute("SELECT COUNT(*) FROM techniques t WHERE NOT EXISTS (SELECT 1 FROM technique_stages s WHERE s.technique_id=t.id)").fetchone()[0]
        out["self_edges"]=db.execute("SELECT COUNT(*) FROM technique_relationships WHERE from_technique_id=to_technique_id").fetchone()[0]
        out["dup_edges"]=db.execute("SELECT COUNT(*) FROM (SELECT 1 FROM technique_relationships GROUP BY from_technique_id,to_technique_id,rel_type HAVING COUNT(*)>1)").fetchone()[0]
        try: out["fts"]=db.execute("SELECT COUNT(*) FROM techniques_fts").fetchone()[0]
        except Exception as e: out["fts"]=str(e)
    print(json.dumps(out,indent=1)); return out

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="cmd",required=True)
    for n in ("backup","apply","rollback","export","validate"):
        sp=sub.add_parser(n); sp.add_argument("--db",default=str(ROOT/"techniques.sqlite3"))
        if n in ("backup","rollback"): sp.add_argument("--out",default=str(ROOT/"backups"/"pre-v3.sqlite3")); sp.add_argument("--backup",default=str(ROOT/"backups"/"pre-v3.sqlite3"))
        if n=="apply": sp.add_argument("--data",default=str(ROOT/"planning_data")); sp.add_argument("--backup",default=str(ROOT/"backups"/"pre-v3.sqlite3"))
        if n=="export": sp.add_argument("--out",default=str(ROOT/"technique_map.json"))
    a=p.parse_args()
    if a.cmd=="backup": do_backup(a.db,a.out)
    elif a.cmd=="apply":
        bk=Path(a.backup)
        if not bk.exists(): do_backup(a.db,bk)
        apply_all(a.db,a.data)
    elif a.cmd=="rollback":
        src=Path(a.backup)
        if not src.exists(): p.exit(1,f"backup not found: {src}\n")
        with closing(connect(src,True)) as v:
            assert v.execute("PRAGMA integrity_check").fetchone()[0]=="ok"
        shutil.copy2(src,a.db); print(json.dumps({"rolled_back_from":str(src),"db":a.db}))
    elif a.cmd=="export": do_export(a.db,a.out)
    elif a.cmd=="validate": validate(a.db)

if __name__=="__main__": main()
