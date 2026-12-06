"""Build the allowlisted Community Cloud release from the local research workspace."""
import json
from collections import Counter
from pathlib import Path
import re

from cloud_runtime import PUBLIC_DATA, PUBLIC_REPORTS
from customer_research import add_signals
from discovery_reports import rank_opportunities, report_research, serialize_opportunities
from discovery_v2 import language
from golden_data import DATA, atomic_csv, load_csv
from golden_schema import OPTIONS
from project_evidence import COLUMNS, OUTPUTS, read_json
from research_platform import PUBLIC_QUOTES
from retention_app import FINDINGS, read_corpus
from studio_audit import file_sha, snapshot

PUBLIC_URLS = {
    "Google Play":"https://play.google.com/store/apps/details?id=com.urbanclap.urbanclap",
    "Kaggle archive":"https://www.kaggle.com/datasets/prajwaldongre/urban-company-customer-service-reviews",
    "Reddit":"https://www.reddit.com/",
}
ID_PATTERN = re.compile(r"(?:UC|PC)-\d{3,5}\Z")
SAFE_TAG = re.compile(r"[\w][\w &/(),.'+·–\-]{0,99}\Z")
CORE = dict(zip(("service_category","customer_expectations","satisfaction","decision_drivers",
                 "repeat_behaviour","alternative_providers"),OPTIONS.values()))

def safe_labels(row):
    value=row["label"]
    if row["field"] in CORE:
        return value in CORE[row["field"]]
    # These labels come from the trusted rules taxonomy, never from unconstrained AI text.
    return row["method"]=="Rules baseline" and bool(SAFE_TAG.fullmatch(value)) and not re.search(r"\d{5,}",value)

def release_rows(records,grouped):
    public={}
    output={}
    for stable,(review,fields) in records.items():
        alias=review["input_id"]
        if not ID_PATTERN.fullmatch(alias) or alias in public:
            raise ValueError("Every review needs a unique public alias")
        original=review["original_review"]
        approved=[q for q in PUBLIC_QUOTES.get(alias,()) if q in original]
        record={key:review[key] for key in ("source","feedback_date","rating","evidence_type","ai_status")}
        record.update(review_id=alias,input_id=alias,source_url=PUBLIC_URLS[review["source"]],
            original_review="\n".join(approved))
        available={}
        rows=[]
        quote_numbers={}
        for item in grouped.get(stable,[]):
            if not safe_labels(item):
                continue
            field,label=item["field"],item["label"]
            available.setdefault(field,set()).add(label)
            quote=item.get("evidence","")
            verified=bool(quote and quote in original)
            excerpt=next((q for q in approved if q in quote),"") if verified else ""
            evidence_key=quote_numbers.setdefault(quote,len(quote_numbers)+1) if verified else None
            rows.append(dict(review_id=alias,field=field,label=label,evidence=excerpt,
                evidence_verified=verified,evidence_key=evidence_key,method=item["method"],claim=item["claim"]))
        for key in ("source","rating"):
            available[key]=fields.get(key,{"Unknown"})
        available["language"]={language(original)}
        available["evidence_status"]={r["claim"] for r in rows if r["evidence_verified"]} or {"Unknown"}
        public[alias]=(record,available)
        output[alias]=rows
    return public,output

def json_file(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")

def write_bundle(directory=PUBLIC_DATA):
    reports=directory/"reports"
    reports.mkdir(parents=True,exist_ok=True)
    manifest=snapshot()
    records,grouped=add_signals(*read_corpus(()))
    public,findings=release_rows(records,grouped)
    statuses=Counter(r["ai_status"] for r,_ in public.values())
    if len(public)!=manifest["eligible"] or any(statuses[label]!=manifest[key] for label,key in {
        "Success":"full_ai_complete","Partial":"partial","Failed":"failed","Unattempted":"unattempted"
    }.items()):
        raise RuntimeError("Checkpoint advanced during export. Rerun to capture a consistent snapshot.")
    compact=dict(dataset_hash=manifest["dataset_hash"],
        reviews=[dict(record=r,fields={key:sorted(values) for key,values in labels.items()}) for r,labels in public.values()],
        findings=findings)
    (directory/"corpus.json").write_text(json.dumps(compact,ensure_ascii=False,separators=(",",":")),encoding="utf-8")
    for file in ("cleaning_manifest.json","golden_evaluation_summary.json","golden_initial_evaluation_summary.json"):
        json_file(directory/file,read_json(DATA/file))
    comparisons=load_csv(OUTPUTS/"HUMAN_AI_COMPARISON.csv")
    columns=["input_id","question_id","human_answer","ai_answer","status","error_category"]
    atomic_csv(directory/"golden_comparison.csv",comparisons,columns)
    atomic_csv(reports/"HUMAN_AI_COMPARISON.csv",comparisons,columns)
    cases=load_csv(DATA/"ai_correction_examples.csv")
    atomic_csv(directory/"ai_correction_examples.csv",cases,
               ["input_id","question_id","finding","human_answer","ai_answer","interpretation"])
    saved=read_json(OUTPUTS/"AI_EVIDENCE_LOG.json") or []
    # Avoid trusting arbitrary free text from historical entries even if the private log was edited.
    safe_events=[]
    for event in saved:
        clean={field:event.get(field,"") for field in COLUMNS}
        for field in ("original_ai_output","human_recommendation","human_rationale","revised_output"):
            clean[field]="[Private project record]" if clean[field] else ""
        if clean["actor_type"]=="HUMAN" and clean["activity_category"]!="Historical contribution":
            clean["description"]="Editor decision recorded."
            clean["subject"]=""
        clean["source_references"]=""
        safe_events.append(clean)
    json_file(reports/"AI_EVIDENCE_LOG.json",safe_events)
    atomic_csv(reports/"AI_EVIDENCE_LOG.csv",safe_events,COLUMNS)
    atomic_csv(reports/"PROJECT_DECISION_HISTORY.csv",[r for r in safe_events if r["actor_type"]=="HUMAN"],COLUMNS)
    for file in ("AI_EVIDENCE_LOG.md","HUMAN_CONTRIBUTIONS.md","AI_CORRECTION_CASES.md","GOLDEN_SET_EVALUATION.json"):
        path=OUTPUTS/file
        if path.exists():
            (reports/file).write_bytes(path.read_bytes())
    rows=[r for values in findings.values() for r in values]
    opportunities=serialize_opportunities(rank_opportunities(public,rows))
    if opportunities:
        atomic_csv(reports/"opportunity_prioritisation.csv",opportunities,list(opportunities[0]))
    json_file(reports/"research_findings.json",report_research(public,rows,FINDINGS))
    audit=["# Public dataset and AI audit","",
        f"Packaged from {manifest['raw']} raw reviews, with {manifest['eligible']} eligible after {len(manifest['exclusions'])} exclusions.",
        f"Sources: {', '.join(f'{source} ({n})' for source,n in manifest['source_coverage'].items())}.",
        f"AI checkpoint: {manifest['full_ai_complete']} complete, {manifest['partial']} partial, "
        f"{manifest['failed']} failed, {manifest['unattempted']} unattempted.",
        f"Checkpoint recorded at {manifest['checkpoint_timestamp']}.",
        "The earlier 830 count describes eligible reviews under an older cleaning policy.",
        "The public bundle keeps approved excerpts and derived review metadata. Full source text and annotations stay local.",
        "Public reviews cannot establish the actual 90-day repeat rate.","",
        "## Reproduced evaluation versions",""]
    for record in manifest["evaluation_versions"]:
        agreement=f"{record['strict_agreement']:.1%}" if record["strict_agreement"] is not None else "Unavailable"
        audit.append(f"- {record['evaluation_stage']} · {record['exact_matches']}/{record['comparable']} comparable exact matches · {agreement}.")
    (reports/"DATA_AND_AI_AUDIT.md").write_text("\n".join(audit)+"\n",encoding="utf-8")
    manifest["research_artifacts"]={f"reports/{name}":{"sha256":file_sha(reports/name)} for name in
        ("research_findings.json","opportunity_prioritisation.csv","DATA_AND_AI_AUDIT.md")}
    json_file(directory/"canonical_manifest.json",manifest)
    print(f"Packaged {len(public)} eligible reviews, {sum(bool(r['original_review']) for r,_ in public.values())} "
          f"with approved excerpts, {len(opportunities)} opportunities, and {len(safe_events)} evidence events.")

if __name__=="__main__":
    write_bundle()

