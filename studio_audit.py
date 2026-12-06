"""Reconcile review, model checkpoint and evaluation provenance for the active studio."""
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3

from discovery import ROOT, digest
from full_ai_run import versions
from golden_ai import PROMPT_VERSION, model_identity
from golden_data import DATA, SOURCE, load_csv
from golden_reporting import compare
from golden_schema import QUESTIONS, SCHEMA_VERSION

MANIFEST=DATA/"canonical_manifest.json"

def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else ""

def read(path):
    return json.loads(path.read_text(encoding="utf8")) if path.is_file() else {}

def compatible_checkpoint(directory=DATA):
    """Resolve previous successful/failed batches by their current content-derived cache keys."""
    inventory=load_csv(directory/"review_inventory.csv")
    eligible={r["review_id"]:r for r in inventory if r["eligibility"]=="Eligible"}
    progress=read(directory/"ai_processing_progress.json")
    model=progress.get("model","")
    path=directory/"golden_state.sqlite"
    if not path.is_file() or not model or progress.get("prompt_version")!=PROMPT_VERSION:
        return eligible,{},progress
    fingerprint=model_identity(model)
    keys={versions(record,model,fingerprint):rid for rid,record in eligible.items()}
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True,timeout=10)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='full_six'").fetchone():
            return eligible,{},progress
        saved=db.execute("SELECT cache_key,payload,finished_at FROM full_six").fetchall()
    result={}
    for key,payload,finished_at in saved:
        rid=keys.get(key)
        if not rid:
            continue
        core,extra,status=json.loads(payload)
        if {r["question_id"] for r in core}!=set(QUESTIONS):
            continue
        if any(r.get("review_id")!=rid or r.get("model")!=model or
               r.get("prompt_version")!=PROMPT_VERSION or r.get("schema_version")!=SCHEMA_VERSION for r in core):
            continue
        if any(r.get("review_id")!=rid or r.get("model")!=model or r.get("prompt_version")!=PROMPT_VERSION for r in extra):
            continue
        result[rid]=(core,extra,status,finished_at)
    return eligible,result,progress

def validate_inputs(directory=DATA):
    inventory=load_csv(directory/"review_inventory.csv")
    ids={r["review_id"]:r for r in inventory}
    cleaning=read(directory/"cleaning_manifest.json")
    content_digest=digest([(r["review_id"],r["original_review"],r["eligibility"]) for r in inventory])
    excluded=Counter(r["exclusion_reason"] for r in inventory if r["eligibility"]!="Eligible")
    if (len(ids)!=len(inventory) or len(ids)!=cleaning.get("raw") or
        sum(excluded.values())!=cleaning.get("excluded") or dict(excluded)!=cleaning.get("exclusion_reasons")
        or content_digest!=cleaning.get("corpus_fingerprint")):
        raise ValueError("Active inventory and eligibility manifest do not reconcile")
    golden=load_csv(directory/"golden_dataset.csv")
    human=load_csv(directory/"golden_human_labels.csv")
    if len(golden)!=20 or len({r["review_id"] for r in golden})!=20:
        raise ValueError("The frozen Golden Dataset must contain 20 distinct review IDs")
    if any(r["review_id"] not in ids or ids[r["review_id"]]["eligibility"]!="Eligible" or
           ids[r["review_id"]]["original_review"]!=r["original_review"] for r in golden):
        raise ValueError("Frozen review text or eligibility conflicts with the active corpus")
    expected={(r["review_id"],q) for r in golden for q in QUESTIONS}
    actual={(r["review_id"],r["question_id"]) for r in human if r.get("schema_version")==SCHEMA_VERSION}
    if len(human)!=120 or actual!=expected:
        raise ValueError("The frozen human annotations do not reconcile with the six-question schema")
    return inventory,cleaning,golden,human

def evaluation_versions(directory, golden,human):
    paths=[directory/"golden_ai_labels.csv",*(directory/"golden_evaluation_history").glob("*.csv")]
    checked={}
    golden_ids={r["review_id"] for r in golden}
    for path in paths:
        ai=load_csv(path)
        if not ai or any(r.get("schema_version")!=SCHEMA_VERSION or r["review_id"] not in golden_ids for r in ai):
            continue
        identity=digest(sorted((r["review_id"],r["question_id"],r["answer"],r["processing_status"]) for r in ai),
                        ai[0]["prompt_version"],ai[0]["model"])
        if identity in checked:
            continue
        _,summary=compare(golden,human,ai)
        checked[identity]=dict(summary,artifact=str(path.relative_to(directory)),evaluation_id=identity[:12],
            schema_version=SCHEMA_VERSION,dataset_sha256=file_sha(directory/"golden_dataset.csv"),
            evaluation_method="Exact label sets / comparable assessments")
    return list(checked.values())

def snapshot(directory=DATA):
    inventory,cleaning,gold,human=validate_inputs(directory)
    eligible,checkpoint,progress=compatible_checkpoint(directory)
    counts=Counter(p[2] for p in checkpoint.values())
    evals=evaluation_versions(directory,gold,human)
    sources=Counter(r["source"] for r in eligible.values())
    hard_excluded=[dict(input_id=r["input_id"],reason=r["exclusion_reason"]) for r in inventory if r["review_id"] not in eligible]
    baseline=[r for r in load_csv(directory/"full_rules_labels.csv") if r.get("schema_version")==SCHEMA_VERSION]
    baseline_ids={r["review_id"] for r in baseline if r["review_id"] in eligible}
    return dict(dataset_version=cleaning["version"],dataset_hash=cleaning["corpus_fingerprint"],
        source_workbook_sha256=file_sha(SOURCE),inventory_sha256=file_sha(directory/"review_inventory.csv"),
        raw=len(inventory),eligible=len(eligible),exclusions=hard_excluded,manual_flags=cleaning["manual_review"],
        full_ai_complete=counts["Success"],partial=counts["Partial"],failed=counts["Failed"],
        with_valid_core_fields=sum(any(r["processing_status"]=="AI classified" for r in core) for core,_,_,_ in checkpoint.values()),
        unattempted=len(eligible)-len(checkpoint),rules_covered=len(baseline_ids),source_coverage=dict(sources),
        classification_count=counts["Success"],failed_record_count=counts["Failed"],
        model_version=progress.get("model"),prompt_version=progress.get("prompt_version"),schema_version=SCHEMA_VERSION,
        model_configuration_fingerprint=model_identity(progress["model"]) if progress.get("model") else None,
        golden_version=file_sha(directory/"golden_dataset.csv"),human_sha256=file_sha(directory/"golden_human_labels.csv"),
        evaluation_version=evals[0]["evaluation_id"] if evals else None,evaluation_versions=evals,
        generation_timestamp=datetime.now(timezone.utc).isoformat(),checkpoint_timestamp=max((r[3] for r in checkpoint.values()),default=""),
        research_artifacts={name:{"sha256":file_sha(directory/name),
             "generated_at":datetime.fromtimestamp((directory/name).stat().st_mtime,timezone.utc).isoformat()}
             for name in ("research_findings.json","opportunity_prioritisation.csv","research_summary.md") if (directory/name).is_file()},
        previous_export_attempts=progress.get("attempts_this_run",0),classification_complete=counts["Success"]==len(eligible),
        progress_state=progress.get("state","Unavailable"))

def write_audit(directory=DATA,output=ROOT/"outputs"):
    manifest=snapshot(directory)
    output.mkdir(parents=True,exist_ok=True)
    (directory/"canonical_manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf8")
    legacy=read(ROOT/"output"/"manifest.json")
    versions=manifest["evaluation_versions"]
    reproduced=[r for r in versions if r["comparable"] and round(100*r["strict_agreement"])==85]
    lines=["# Data and AI audit","",f"Generated {manifest['generation_timestamp']} from the active workbook inventory and compatible checkpoints.","",
           "## Active scope","",f"- {manifest['raw']} raw reviews, {manifest['eligible']} eligible, {len(manifest['exclusions'])} excluded.",
           f"- Source coverage: {manifest['source_coverage']}.",
           f"- Inventory SHA-256: {manifest['inventory_sha256']}.",
           f"- Golden SHA-256: {manifest['golden_version']}. Manual label SHA-256: {manifest['human_sha256']}.",
           f"- The earlier manifest counted {legacy.get('raw')} raw and {legacy.get('eligible')} eligible. "
           f"Its exclusions were {legacy.get('exclusions')}. The 830 figure was an eligible count. "
           "The active policy retains generic, otherwise valid reviews and removes explicit InstaHelp variants. "
           "The separate output_v2 scope counts research-eligible and experience-only records separately.","",
           "### Excluded records",""]
    lines.extend(f"- {r['input_id']} — {r['reason']}" for r in manifest["exclusions"])
    lines += ["","## Classification compatibility","",
              f"- {manifest['full_ai_complete']} complete, {manifest['partial']} partial, {manifest['failed']} failed, "
              f"{manifest['unattempted']} unattempted. {manifest['with_valid_core_fields']} attempted reviews have usable six-question fields.",
              f"- Latest verified checkpoint: {manifest['checkpoint_timestamp']}. Last progress export covered {manifest['previous_export_attempts']} attempts.",
              "- Reviewed checkpoint keys include original text, stable ID, model, prompt and schema. Legacy rule output, development trials and the ten-question archive are historical.",
              "- Complete records have successful six-question and additional-field responses. Partial records may contribute individually validated fields. "
              "The rules baseline does not count as AI completion.",
              "- The ten-question archive cannot be evaluated against the current six-question human assessments.",
              "- Research uses the active six-question rules baseline and compatible, evidence-bearing AI fields. Additional AI fields are unvalidated. "
              "Opportunity rankings are preliminary while full coverage is incomplete.","","## Reproduced agreement",""]
    for result in versions:
        agreement=f"{result['strict_agreement']:.1%}" if result['strict_agreement'] is not None else "Insufficient Evidence"
        lines.append(f"- {result['evaluation_stage']} · {result['model']} · {result['prompt_version']} · {result['schema_version']} · "
                     f"{result['exact_matches']}/{result['comparable']} comparable exact = {agreement}. "
                     f"Artifact {result['artifact']}; frozen dataset {result['dataset_sha256'][:12]}.")
    lines += ["",("An approximately 85% overall score was reproduced in the listed compatible artifacts." if reproduced else
                  "An approximately 85% overall strict agreement is not reproducible from the available compatible six-question evaluations. "
                  "Per-question agreement, quote linkage, informative agreement and end-to-end coverage use different denominators."),
              "The initial run remains independent. The later prompt used the same sample and is post-correction performance.","",
              "## Interpretation","","Public reviews cannot establish the 90-day eligible repeat rate. "
              "Recovery events remain research evidence and are excluded from qualifying repeat counts."]
    (output/"DATA_AND_AI_AUDIT.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    return manifest

if __name__=="__main__":
    result=write_audit()
    print(json.dumps({key:result[key] for key in ("raw","eligible","full_ai_complete","partial","failed","unattempted","evaluation_version")}))

