"""Reusable, offline planning logic independent of HTTP (future MCP adapter calls this).

Input spec: documented JSON, explicit units. PlanResponse fields are machine-readable.
Rules are local/inspectable, derived from curated metadata loaded via load_catalog().
No universal technique scores; no speedups transferred across conditions.
"""
import copy, math
from collections import defaultdict

SYMMETRIC = {"alternative_to", "conflicts_with", "complements"}
GROUP_FOR_STAGE_SKIP = {
    # starting_point -> groups to skip by default (with reason), unless edges/requirements pull in
    "serving_only": {"pretraining-data-curriculum", "optimization-gradients", "distributed-training-recovery", "policy-reward-reasoning-budget", "distillation-teachers", "multimodal-vision", "rollouts-sandboxes-async"},
    "post_training": {"pretraining-data-curriculum", "distributed-training-recovery"},
    "checkpoint_adaptation": {"pretraining-data-curriculum"},
}
PRECISION_BYTES = {  # weight bytes/param for lower-bound feasibility (optimistic)
    "bf16": 2.0, "fp16": 2.0, "fp32": 4.0, "fp8": 1.0, "int8": 1.0, "int4": 0.5, "fp4": 0.5, "nvfp4": 0.5,
}
STAGE_ORDER = ["define-workload","baseline-evaluation-setup","feasibility-exploration","baseline-design-freeze",
  "prototype-infrastructure","small-controlled-studies","pretraining-continued-training","context-modality-adaptation",
  "post-training","serving-validation","final-comparison-release"]

class SpecError(ValueError):
    def __init__(self, errors): super().__init__("; ".join(errors)); self.errors = errors

def load_catalog(db):
    """Load planning catalog from a read-only sqlite connection (row_factory Row)."""
    techs = {}
    for r in db.execute("SELECT id,slug,title FROM techniques ORDER BY id"):
        techs[r["id"]] = {"id": r["id"], "slug": r["slug"], "title": r["title"],
                          "groups": [], "primary_group": None, "stages": [], "guidance": None,
                          "out": [], "inc": []}
    for r in db.execute("SELECT tg.technique_id,tg.is_primary,g.slug FROM technique_groups tg JOIN decision_groups g ON g.id=tg.group_id"):
        techs[r["technique_id"]]["groups"].append(r["slug"])
        if r["is_primary"]: techs[r["technique_id"]]["primary_group"] = r["slug"]
    for r in db.execute("SELECT ts.technique_id,ts.role,s.slug FROM technique_stages ts JOIN lifecycle_stages s ON s.id=ts.stage_id ORDER BY s.ordinal"):
        techs[r["technique_id"]]["stages"].append({"stage": r["slug"], "role": r["role"]})
    for r in db.execute("SELECT * FROM technique_guidance"):
        techs[r["technique_id"]]["guidance"] = {k: r[k] for k in r.keys() if k != "technique_id"}
    for r in db.execute("SELECT * FROM technique_relationships"):
        e = {"from_id": r["from_technique_id"], "to_id": r["to_technique_id"], "type": r["rel_type"],
             "scope": r["scope"], "conditions": r["conditions"], "rationale": r["rationale"],
             "evidence_status": r["evidence_status"], "evidence_refs": r["evidence_refs"]}
        techs[r["from_technique_id"]]["out"].append(e); techs[r["to_technique_id"]]["inc"].append(e)
    groups = [dict(r) for r in db.execute("SELECT slug,name,description,inclusion,ordinal FROM decision_groups ORDER BY ordinal")]
    stages = [dict(r) for r in db.execute("SELECT slug,name,description,ordinal FROM lifecycle_stages ORDER BY ordinal")]
    rtypes = [dict(r) for r in db.execute("SELECT slug,name,symmetric,description FROM relationship_types ORDER BY slug")]
    ext = [dict(r) for r in db.execute("SELECT e.slug,e.title,e.description,s.slug stage_slug FROM external_requirements e LEFT JOIN lifecycle_stages s ON s.id=e.stage_id")]
    mv = db.execute("SELECT value FROM planning_meta WHERE key='mapping_version'").fetchone()
    return {"techniques": techs, "groups": groups, "stages": stages, "relationship_types": rtypes,
            "external_requirements": ext, "mapping_version": int(mv[0]) if mv else None}

def _is_num(x): return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
def _expand_edges(catalog):
    """Return directed expanded edges (symmetric types duplicated reversed)."""
    edges = []
    seen = set()
    for t in catalog["techniques"].values():
        for e in t["out"]:
            key = (e["from_id"], e["to_id"], e["type"])
            if key not in seen: seen.add(key); edges.append(e)
            if e["type"] in SYMMETRIC:
                rev = dict(e); rev["from_id"], rev["to_id"] = e["to_id"], e["from_id"]
                k2 = (rev["from_id"], rev["to_id"], rev["type"])
                if k2 not in seen: seen.add(k2); edges.append(rev)
    return edges

def normalize_spec(spec, catalog):
    """Validate + normalize. Raises SpecError with predictable field errors."""
    if not isinstance(spec, dict): raise SpecError(["spec must be a JSON object"])
    errors = []; s = copy.deepcopy(spec)
    sp = s.get("starting_point", "from_scratch")
    if sp not in ("from_scratch","continued_pretraining","checkpoint_adaptation","post_training","serving_only"):
        errors.append(f"starting_point: unsupported value {sp!r}")
    arch = s.get("architecture")
    if arch is not None and arch not in ("dense","moe","open"): errors.append(f"architecture: unsupported value {arch!r}")
    for k in ("total_parameters_billions","active_parameters_billions","context_length_tokens","max_generation_tokens"):
        if k in s and s[k] is not None and not (_is_num(s[k]) and s[k] > 0): errors.append(f"{k}: must be a positive number")
    if _is_num(s.get("total_parameters_billions")) and _is_num(s.get("active_parameters_billions")):
        if s["active_parameters_billions"] > s["total_parameters_billions"]:
            errors.append("active_parameters_billions must not exceed total_parameters_billions")
        if arch == "dense" and s["total_parameters_billions"] != s["active_parameters_billions"]:
            errors.append("architecture='dense' contradicts total != active parameters")
    hw = s.get("serving_hardware") or {}
    thw = s.get("training_hardware") or {}
    for nm, h in (("serving_hardware", hw), ("training_hardware", thw)):
        if not isinstance(h, dict): errors.append(f"{nm}: must be an object"); continue
        for k in ("device_count","memory_gib_per_device"):
            if k in h and h[k] is not None and not (_is_num(h[k]) and h[k] > 0): errors.append(f"{nm}.{k}: must be a positive number")
        if h.get("supported_precision") is not None:
            if not isinstance(h["supported_precision"], list): errors.append(f"{nm}.supported_precision: must be a list")
            else:
                for p in h["supported_precision"]:
                    if p not in PRECISION_BYTES: errors.append(f"{nm}.supported_precision: unsupported precision {p!r}")
    prec = s.get("target_precision")
    if prec is not None and prec not in PRECISION_BYTES: errors.append(f"target_precision: unsupported value {prec!r}")
    for k in ("required_technique_ids","excluded_technique_ids"):
        if k in s and s[k] is not None:
            if not isinstance(s[k], list) or any(not isinstance(x,int) or isinstance(x,bool) for x in s[k]):
                errors.append(f"{k}: must be a list of integer technique IDs"); continue
            unknown = [x for x in s[k] if x not in catalog["techniques"]]
            if unknown: errors.append(f"{k}: unknown technique IDs {unknown}")
    if isinstance(s.get("required_technique_ids"), list) and isinstance(s.get("excluded_technique_ids"), list):
        both = sorted(set(s["required_technique_ids"]) & set(s["excluded_technique_ids"]))
        if both: errors.append(f"technique IDs both required and excluded: {both}")
    for k in ("training_budget","time_budget"):
        b = s.get(k)
        if b is not None:
            if not isinstance(b, dict) or not _is_num(b.get("amount")) or b.get("amount",0) <= 0:
                errors.append(f"{k}: requires positive numeric 'amount'")
            elif k=="training_budget" and b.get("unit") not in ("usd","gpu_hours","flops"):
                errors.append("training_budget.unit: must be one of usd|gpu_hours|flops")
            elif k=="time_budget" and b.get("unit") not in ("hours","days","weeks"):
                errors.append("time_budget.unit: must be one of hours|days|weeks")
    if s.get("offload_allowed") is not None and not isinstance(s["offload_allowed"], bool):
        errors.append("offload_allowed: must be boolean")
    if s.get("quantization_allowed") is not None and not isinstance(s["quantization_allowed"], bool):
        errors.append("quantization_allowed: must be boolean")
    if errors: raise SpecError(errors)
    # defaults preserving missing vs false/unconstrained
    s.setdefault("starting_point", "from_scratch")
    s.setdefault("modalities", ["text"] if "modalities" not in s else s["modalities"])
    s.setdefault("already_implemented_ids", [])
    s.setdefault("required_technique_ids", []); s.setdefault("excluded_technique_ids", [])
    return s

def weight_lower_bound_gib(params_b, precision):
    bpp = PRECISION_BYTES.get(precision)
    return None if bpp is None else params_b * 1e9 * bpp / (1024**3)

def plan(spec, catalog):
    s = normalize_spec(spec, catalog)
    techs = catalog["techniques"]; edges = _expand_edges(catalog)
    out_edges = defaultdict(list); in_edges = defaultdict(list)
    for e in edges: out_edges[e["from_id"]].append(e); in_edges[e["to_id"]].append(e)
    missing = []; assumptions = []; blockers = []; notes = []
    def ask(field, why):
        if s.get(field) is None: missing.append({"field": field, "why": why})
    # --- materially missing inputs (prioritized) ---
    if not s.get("intended_use") and not s.get("target_capabilities"):
        missing.append({"field": "intended_use", "why": "Without target capabilities, group relevance cannot be scored; plan stays conditional."})
    if s.get("serving_hardware") is None and s.get("starting_point") in ("serving_only","post_training"):
        ask("serving_hardware", "Serving feasibility (memory/latency) cannot be checked without device count and memory per device.")
    if s.get("total_parameters_billions") is None:
        ask("total_parameters_billions", "Memory/compute lower bounds need total parameters; MoE active params alone understate resident weights.")
    if s.get("context_length_tokens") is None and s.get("max_generation_tokens") is None:
        ask("context_length_tokens", "Long-context and KV-cache decisions need target context/generation lengths.")
    if s.get("target_precision") is None and s.get("serving_hardware"):
        ask("target_precision", "Precision choice drives quantization applicability and memory bounds.")
    if not s.get("evaluation_suites") and not s.get("quality_floors"):
        ask("evaluation_suites", "No acceptance criteria: baseline/holdout steps are required before tuning claims.")
    # modality relevance
    modalities = s.get("modalities") or ["text"]
    has_vision = any(m in ("image","video","vision") for m in modalities)
    # --- feasibility: resident-weight lower bound (proven infeasibility only) ---
    feas = {}
    tp = s.get("total_parameters_billions"); prec = s.get("target_precision")
    hw = s.get("serving_hardware") or {}
    if tp and prec and hw.get("memory_gib_per_device") and hw.get("device_count"):
        lb = weight_lower_bound_gib(tp, prec)
        total_mem = hw["memory_gib_per_device"] * hw["device_count"] if not s.get("shard_weights_across_devices", True) else hw["memory_gib_per_device"] * hw["device_count"]
        # conservative per-device bound if weights must fit one device when count==1 or no sharding stated
        single = hw.get("device_count") == 1
        avail = hw["memory_gib_per_device"] if single else total_mem
        feas = {"weight_lower_bound_gib": round(lb,3), "available_gib_for_bound": avail, "precision": prec,
                "formula": "params_billions*1e9*bytes_per_param/1024^3 (weights only; excludes KV cache, activations, optimizer/comm/runtime)",
                "basis": "single-device" if single else "aggregate-device (assumes weights shardable; verify serving stack)"}
        if lb > avail and s.get("offload_allowed") is False and s.get("quantization_allowed") is False:
            blockers.append({"code":"proven_infeasible_weight_memory",
              "message": f"Weight-only lower bound {lb:.2f} GiB at {prec} exceeds {avail:g} GiB available with offload and quantization both disallowed.",
              "calculations": feas,
              "relaxations": ["allow quantization (e.g. fp8/int4) lowering bytes/param", "allow offload/host tiering", "reduce total parameters or context/KV budget", "add serving devices / shard weights"]})
        elif lb > avail:
            notes.append(f"Weight lower bound {lb:.2f} GiB exceeds {avail:g} GiB: must quantize, offload, shard or shrink before this can serve.")
    # --- selection ---
    excluded = set(s.get("excluded_technique_ids") or []); required = set(s.get("required_technique_ids") or [])
    already = set(s.get("already_implemented_ids") or [])
    skip_groups = GROUP_FOR_STAGE_SKIP.get(s.get("starting_point","from_scratch"), set()).copy()
    if not has_vision: skip_groups.add("multimodal-vision")
    if s.get("architecture") == "dense": notes.append("Dense choice: MoE-specific techniques retained only if already implemented; serving MoE topology skipped.")
    if s.get("architecture") == "moe": skip_groups.discard("backbone-moe-stability")
    selected = set(required); reasons = {i: "explicitly required by spec" for i in required}
    # baseline spine always: evaluation setup + feasibility
    for tid, t in techs.items():
        if s.get("starting_point") == "from_scratch" and tid == 120:
            selected.add(tid); reasons[tid] = "baseline held-out evaluation spine"
    if s.get("starting_point") in ("post_training","checkpoint_adaptation") and not has_vision:
        pass
    # relevancy by groups relevant to spec signals
    def relevant(t):
        g = t["primary_group"]
        if g in skip_groups and t["id"] not in required: return False, f"primary group {g} skipped for starting_point={s.get('starting_point')}/modalities"
        if g == "multimodal-vision" and not has_vision: return False, "no image/video modality in spec"
        if g == "backbone-moe-stability" and s.get("architecture")=="dense" and t["id"] not in (140,) : return False, "dense architecture; MoE component not applicable"
        return True, ""
    excluded_reasons = {}
    for tid in sorted(excluded): excluded_reasons[tid] = "explicitly excluded by spec"; selected.discard(tid)
    # candidate pool with documented pruning gates (no universal scores; required/prereq expansion below can re-add)
    lowbit_target = prec not in (None, "bf16", "fp16", "fp32") or s.get("quantization_allowed") is True
    want_post = bool(s.get("target_capabilities")) and any(c in str(s.get("target_capabilities")).lower() or c in str(s.get("intended_use","")).lower() for c in ("agent","coding","chat","reason","instruction","tool"))
    want_kernels = bool(s.get("measured_bottlenecks") or s.get("profile_available")) or (s.get("priority") in ("throughput","latency") and ((s.get("context_length_tokens") or 0) >= 32768 or (tp or 0) >= 20))
    want_speculative = s.get("speculative_decoding") is True or (s.get("priority") == "latency" and (s.get("max_generation_tokens") or 0) >= 512)
    teachers = s.get("available_teachers")
    has_teachers = bool(teachers) if not isinstance(teachers, bool) else teachers
    long_ctx = (s.get("context_length_tokens") or 0) >= 16384
    def gate_reason(t):
        gname = t["primary_group"]; text = (t["title"] + " " + ((t.get("guidance") or {}).get("mechanism",""))).lower()
        if gname == "precision-lowbit" and not lowbit_target and t["id"] not in required: return "precision target is bf16/fp32-class and quantization not allowed; low-bit techniques are a conditional branch"
        if gname == "kernels-compiler-bottlenecks" and not want_kernels and t["id"] not in required: return "kernels gated on measured bottlenecks / large-workload priority; profile first"
        if gname == "speculative-decoding" and not want_speculative and t["id"] not in required: return "speculative decoding not requested and no latency/generation signal; evaluate later against serving baseline"
        if gname == "distillation-teachers" and not has_teachers and t["id"] not in required: return "no teacher availability in spec; distillation branch dormant until teachers/verifiers exist"
        if gname in ("sft-tasks-verifiers","policy-reward-reasoning-budget","rollouts-sandboxes-async") and s.get("starting_point") == "from_scratch" and not want_post and t["id"] not in required: return "post-training branch not indicated by capabilities/intended use; baseline pretraining path first"
        if s.get("architecture") == "dense" and gname == "backbone-moe-stability" and ("moe" in text or "expert" in text or "routing" in text) and t["id"] not in required: return "dense architecture; MoE/expert component not applicable"
        if gname == "attention-position-longrange" and not long_ctx and any(w in text for w in ("sparse","long-context","long context","1m context","262144","recurrent state for long")) and t["id"] not in required and s.get("context_length_tokens"): return "short target context; sparse/long-context variant is a conditional branch"
        return ""
    underspecified = not s.get("intended_use") and not s.get("target_capabilities")
    pool = set(required)
    if underspecified:
        for tid,t in techs.items():
            if tid in excluded: continue
            if t["primary_group"] == "evaluation-quality-transfer-cost": pool.add(tid)
    elif s.get("starting_point") in ("from_scratch","continued_pretraining","checkpoint_adaptation"):
        for tid,t in techs.items():
            if tid in excluded: continue
            ok,_ = relevant(t)
            if not ok: continue
            if gate_reason(t): excluded_reasons[tid] = gate_reason(t); continue
            if t["primary_group"] in ("attention-position-longrange","backbone-moe-stability","pretraining-data-curriculum","optimization-gradients","precision-lowbit","distributed-training-recovery","kernels-compiler-bottlenecks","evaluation-quality-transfer-cost","serving-state-topology","speculative-decoding","sft-tasks-verifiers","policy-reward-reasoning-budget","distillation-teachers","rollouts-sandboxes-async"):
                if s.get("starting_point")=="checkpoint_adaptation" and t["primary_group"] in ("backbone-moe-stability","attention-position-longrange"):
                    excluded_reasons[tid] = "frozen checkpoint architecture; backbone/attention redesign needs explicit conversion path"; continue
                pool.add(tid)
    elif s.get("starting_point") == "serving_only":
        for tid,t in techs.items():
            if tid in excluded: continue
            ok,_ = relevant(t)
            if not ok: continue
            if gate_reason(t): excluded_reasons[tid] = gate_reason(t); continue
            if t["primary_group"] in ("serving-state-topology","speculative-decoding","precision-lowbit","kernels-compiler-bottlenecks","evaluation-quality-transfer-cost"):
                pool.add(tid)
    elif s.get("starting_point") in ("post_training",):
        for tid,t in techs.items():
            if tid in excluded: continue
            ok,_ = relevant(t)
            if not ok: continue
            if gate_reason(t): excluded_reasons[tid] = gate_reason(t); continue
            if t["primary_group"] in ("sft-tasks-verifiers","policy-reward-reasoning-budget","distillation-teachers","rollouts-sandboxes-async","serving-state-topology","speculative-decoding","precision-lowbit","evaluation-quality-transfer-cost","kernels-compiler-bottlenecks"):
                pool.add(tid)
    pool -= excluded
    # frozen architecture: backbone redesign techniques excluded with reason
    if s.get("starting_point") in ("checkpoint_adaptation","post_training","serving_only") and s.get("architecture_frozen"):
        for tid in list(pool):
            if techs[tid]["primary_group"] == "backbone-moe-stability":
                pool.discard(tid); excluded_reasons[tid] = "architecture frozen by checkpoint; requires explicit conversion path (external requirement checkpoint-conversion-path)"
    # prerequisite expansion (hard requires only), respecting alternatives
    expanded = set(pool); frontier = list(pool); changed=True
    while changed:
        changed=False
        for tid in list(expanded):
            for e in out_edges.get(tid,[]):
                if e["type"]=="requires":
                    dep=e["to_id"]
                    if dep in excluded:
                        blockers.append({"code":"excluded_prerequisite","message":f"Technique {tid} ({techs[tid]['slug']}) requires excluded technique {dep} ({techs[dep]['slug']}).","rationale":e["rationale"]}); continue
                    if dep not in expanded and dep not in already:
                        # if dep has alternatives providing same capability, still mark unknown alternatives
                        expanded.add(dep); reasons.setdefault(dep,f"hard prerequisite of {tid}: {e['rationale']}"); changed=True
                    elif dep in already:
                        notes.append(f"Prerequisite {dep} for {tid} already implemented.")
    selected = expanded - already
    # conflicts among selected
    conflicts=[]
    for a in sorted(selected):
        for e in out_edges.get(a,[]):
            if e["type"]=="conflicts_with" and e["to_id"] in selected and a < e["to_id"]:
                # only hard-block if conditions empty or spec signals match crudely: record as blocker with conditions
                conflicts.append({"a":a,"b":e["to_id"],"scope":e.get("scope"),"conditions":e.get("conditions"),"rationale":e.get("rationale"),"evidence_status":e.get("evidence_status")})
    hard_conflicts=[c for c in conflicts if not c["conditions"]]
    if hard_conflicts and not required:
        blockers.append({"code":"conflicting_techniques","message":"Selected set contains unconditional conflicts; drop one side.","conflicts":hard_conflicts})
    elif conflicts:
        notes.append(f"{len(conflicts)} conditional conflict(s) need scope check: {conflicts[:3]}")
    # ordering: topo by requires (+precedes soft), cycle detect
    deps=defaultdict(set)
    for e in edges:
        if e["from_id"] in selected and e["to_id"] in selected:
            if e["type"]=="requires": deps[e["from_id"]].add(e["to_id"])
            elif e["type"]=="precedes": deps[e["to_id"]].add(e["from_id"])  # from precedes to => to depends on from
    # Kahn deterministic (id tie-break)
    order=[]; remaining=set(selected); indeg={i:0 for i in selected}
    graph=defaultdict(list)
    for n,ds in deps.items():
        for d in ds:
            if d in selected: graph[d].append(n); indeg[n]+=1
    ready=sorted([n for n in selected if indeg[n]==0])
    while ready:
        n=ready.pop(0); order.append(n); remaining.discard(n)
        for m in sorted(graph[n]):
            indeg[m]-=1
            if indeg[m]==0:
                ready.append(m); ready.sort()
    cycle = sorted(remaining)
    if cycle: blockers.append({"code":"hard_prerequisite_cycle","message":f"Cycle among techniques {cycle}; break a requires edge or choose alternative provider.","technique_ids":cycle})
    # status
    if blockers and any(b["code"]=="proven_infeasible_weight_memory" for b in blockers): status="infeasible"
    elif blockers: status="blocked"
    elif missing and not s.get("intended_use") and not s.get("target_capabilities"): status="needs_input"
    elif missing: status="conditional"
    else: status="valid"
    # steps grouped by earliest decide/validate stage; parallel batches = same topo level
    level={}
    for n in order:
        ds=[d for d in deps.get(n,[]) if d in selected]
        level[n]=0 if not ds else max(level.get(d,0) for d in ds)+1
    steps=[]
    stage_rank={x["slug"]:i for i,x in enumerate(catalog["stages"])}
    for idx,n in enumerate(order,1):
        t=techs[n]; g=t.get("guidance") or {}
        st = t["stages"][0]["stage"] if t["stages"] else "define-workload"
        steps.append({"step_id": f"step-{idx:03d}", "order": idx, "technique_id": n, "slug": t["slug"], "title": t["title"],
          "stage": st, "parallel_level": level.get(n,0), "dependencies": sorted(set(deps.get(n,[])) & selected),
          "reason": reasons.get(n) or g.get("decision_changed","selected by applicability rules"),
          "required_inputs": g.get("inputs",""), "implementation_action": g.get("implementation",""),
          "expected_artifact": g.get("outputs",""), "success_criteria": g.get("success_criteria",""),
          "fallback": g.get("fallback",""), "evidence_status": "reported" if g.get("confidence") else "unknown"})
    # key exclusions sample (deterministic, capped reasoning list)
    exclusions=[{"technique_id":tid,"slug":techs[tid]["slug"],"reason":excluded_reasons.get(tid,"not applicable under current spec rules")} for tid in sorted(excluded_reasons)]
    for tid in sorted(pool-selected)[:0]: pass
    alternatives=[]
    for e in edges:
        if e["type"]=="alternative_to" and e["from_id"] in selected and e["to_id"] not in selected:
            alternatives.append({"selected":e["from_id"],"alternative":e["to_id"],"rationale":e.get("rationale"),"evidence_status":e.get("evidence_status")})
    # minimal relaxations for excluded-prerequisite blockers
    relax=[]
    for b in blockers:
        if b["code"]=="excluded_prerequisite": relax.append("Remove the excluded prerequisite from excluded_technique_ids, choose a technique without that requirement, or implement the prerequisite capability-abstractly.")
        if b["code"]=="proven_infeasible_weight_memory": relax += b.get("relaxations",[])
    resp={"status":status,"mapping_version":catalog.get("mapping_version"),"normalized_spec":s,
      "assumptions":assumptions,"missing_inputs":missing,"blockers":blockers,"feasibility":feas,"notes":notes,
      "recommended":{"baseline":"See step-001.. evaluation spine; matched dense/baseline-first, short high-value experiment list (no universal technique score).","technique_ids":order,"steps":steps},
      "alternatives":alternatives[:20],"exclusions":exclusions,"conflicts":conflicts,
      "uncertainty":["Missing edge = compatibility unknown, not incompatible.","Quantitative claims retain source model/hardware/workload in technique detail; planner transfers no speedups across conditions."],
      "external_requirements":catalog.get("external_requirements",[]),
      "smallest_useful_changes":sorted(set(relax)),
      "tie_breaking":"deterministic: Kahn topological order, ready set sorted by technique id; symmetric edges stored once (min,max) and expanded both ways."}
    return resp
