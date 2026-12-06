"""Run resumable AI processing after the golden evaluation has been exported."""
import argparse
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

from discovery import digest, models
from golden_ai import EXTRAS, EXTRA_COLUMNS, EXPORT_COLUMNS, PROMPT_VERSION, classify, extract_extra, model_identity
from golden_data import DATA, atomic_csv, load_csv
from golden_review import db_connect
from golden_schema import FIELD_NAMES, SCHEMA_VERSION

def stamp():
    return datetime.now(timezone.utc).isoformat()

def versions(review, model, fingerprint):
    return digest(review["review_id"],review["original_review"],review["source"],review["evidence_type"],
                  model,fingerprint,SCHEMA_VERSION,EXTRAS)

def export(path, review_lookup, results, model, begin, attempts, finished):
    core,extras,wide,failures=[],[],[],[]
    for rid,(labels,additional,status) in results.items():
        core.extend(labels)
        extras.extend(additional)
        review=review_lookup[rid]
        if status!="Success":
            failures.append(dict(review_id=rid,input_id=review["input_id"],status=status,
                error="; ".join(dict.fromkeys(row["error"] for row in labels+additional if row.get("error")))))
        wide.append(dict(review_id=rid,input_id=review["input_id"],source=review["source"],
            feedback_date=review["feedback_date"],rating=review["rating"],original_review=review["original_review"],
            status=status,model=model,prompt_version=PROMPT_VERSION,schema_version=SCHEMA_VERSION,
            **{row["field"]:row["answer"] for row in labels},
            supporting_classifications=json.dumps(labels,ensure_ascii=False),
            additional_intelligence=json.dumps(additional,ensure_ascii=False)))
    atomic_csv(path/"full_ai_labels.csv",core,EXPORT_COLUMNS)
    atomic_csv(path/"full_ai_additional.csv",extras,EXTRA_COLUMNS)
    atomic_csv(path/"ai_classified_reviews.csv",wide,["review_id","input_id","source","feedback_date","rating","original_review",
        "status","model","prompt_version","schema_version",*FIELD_NAMES.values(),
        "supporting_classifications","additional_intelligence"])
    atomic_csv(path/"ai_failed_classifications.csv",failures,["review_id","input_id","status","error"])
    speed=attempts/max(1,monotonic()-begin)
    remaining=len(review_lookup)-len(results)
    progress=dict(state="Batch finished" if finished else "Running",model=model,prompt_version=PROMPT_VERSION,
        eligible=len(review_lookup),successful=len(results)-len(failures),failed=len(failures),remaining=remaining,
        attempts_this_run=attempts,reviews_per_minute=round(speed*60,2),
        estimated_minutes_unattempted=round(remaining/speed/60,1) if speed else None,updated_at=stamp())
    target=path/"ai_processing_progress.json"
    temporary=target.with_suffix(".tmp")
    temporary.write_text(json.dumps(progress,indent=2),encoding="utf8")
    temporary.replace(target)
    print(json.dumps(progress),flush=True)

def run(path,model,timeout,limit=None,retry_failed=False):
    review_lookup={r["review_id"]:r for r in load_csv(path/"review_inventory.csv") if r["eligibility"]=="Eligible"}
    summary=json.loads((path/"golden_evaluation_summary.json").read_text(encoding="utf8"))
    if summary["human_assessments"]!=120 or summary["model"]!=model or summary["prompt_version"]!=PROMPT_VERSION:
        raise ValueError("Evaluate the complete frozen human sample against this model and prompt before processing the full corpus")
    if model not in models():
        raise ValueError(f"Model {model} is not installed in the local Ollama instance")
    begin=monotonic()
    fingerprint=model_identity(model)
    keys={rid:versions(review,model,fingerprint) for rid,review in review_lookup.items()}
    with closing(db_connect(path)) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS full_six (
            cache_key TEXT PRIMARY KEY, payload TEXT NOT NULL, finished_at TEXT NOT NULL)""")
        results={}
        for rid,key in keys.items():
            old=db.execute("SELECT payload FROM full_six WHERE cache_key=?",(key,)).fetchone()
            if old:
                results[rid]=json.loads(old[0])
        ordinal=0
        export(path,review_lookup,results,model,begin,ordinal,False)
        for rid,review in review_lookup.items():
            existing=results.get(rid)
            if existing and (existing[2]=="Success" or not retry_failed):
                continue
            if limit is not None and ordinal>=limit:
                break
            labels=classify(review,db,model,timeout,"Full corpus following golden evaluation")
            additional=extract_extra(review,db,model,timeout)
            success=all(r["processing_status"]=="AI classified" for r in labels+additional)
            state="Success" if success else "Partial" if any(
                r["processing_status"]=="AI classified" for r in labels+additional) else "Failed"
            results[rid]=(labels,additional,state)
            db.execute("INSERT OR REPLACE INTO full_six VALUES (?,?,?)",(keys[rid],json.dumps(results[rid],ensure_ascii=False),stamp()))
            db.commit()
            ordinal+=1
            print(f"{review['input_id']}: {state}",flush=True)
            if ordinal==1 or ordinal%5==0:
                export(path,review_lookup,results,model,begin,ordinal,False)
        export(path,review_lookup,results,model,begin,ordinal,True)
        if len(results)==len(review_lookup) and path.resolve()==DATA.resolve():
            from discovery_reports import export_reports

            export_reports(path)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--directory",type=Path,default=DATA)
    parser.add_argument("--model",default="qwen2.5:3b")
    parser.add_argument("--timeout",type=int,default=25)
    parser.add_argument("--limit",type=int)
    parser.add_argument("--retry-failed",action="store_true")
    args=parser.parse_args()
    run(args.directory,args.model,args.timeout,args.limit,args.retry_failed)

