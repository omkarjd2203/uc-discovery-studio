"""Append-only project evidence, revisions and redacted submission exports."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
from pathlib import Path

from golden_data import DATA, SOURCE, atomic_csv, load_csv
from golden_schema import OPTIONS, QUESTIONS
from discovery import ROOT, digest

OUTPUTS=ROOT/"outputs"
TOKEN_FILE=DATA/".editor-token"
COLUMNS=["event_id","recorded_at","occurred_at","actor_type","activity_category","activity_type","description",
         "original_ai_output","human_recommendation","human_rationale","decision_status","revised_output",
         "evidence_review_ids","source_references","artifact_references","dataset_version","model_version","prompt_version",
         "linked_previous_event_id","verification_status","subject"]
DECISIONS={"Proposed","Accepted","Modified","Rejected","Pending Review","Implemented"}
VERIFICATIONS={"System Verified","Human Confirmed","User Reported","Pending Confirmation"}
HISTORY=[
    ("Fresh dataset","Requested research using a fresh review dataset.","data/review_inventory.csv"),
    ("InstaHelp scope","Requested exclusion of InstaHelp feedback.","data/cleaning_audit.csv"),
    ("Random golden sample","Requested a random 20-review validation set.","data/golden_dataset.csv"),
    ("Six-question taxonomy","Reduced manual validation from ten questions to six.","golden_schema.py"),
    ("Option consolidation","Requested consolidated classification options.","golden_schema.py"),
    ("Evidence-only annotation","Removed comment inputs and retained supporting evidence.","golden_app.py"),
    ("Manual validation completion","Reported manually reviewing all 20 frozen reviews.","data/golden_human_labels.csv"),
    ("Independent evaluation","Requested an independent comparison of human and AI labels.","data/golden_initial_evaluation_summary.json"),
    ("Design reference","Provided UC Studio as a design benchmark.","aaa.pdf"),
    ("Grounded research chat","Requested a dataset-grounded chatbot and suggested questions.",""),
    ("Contribution tracking","Requested an append-only record of human contributions and AI corrections.",""),
    ("Dashboard feedback","Expressed dissatisfaction with an earlier discovery dashboard.",""),
    ("Agreement challenge","Asked to reconcile the displayed agreement with a recollection of approximately 85%.","outputs/DATA_AND_AI_AUDIT.md"),
    ("Hybrid studio direction","Selected Hybrid AI Discovery Studio as the research product direction.","research_platform.py"),
]
SOURCE_DETAILS={
    "Google Play":("https://play.google.com/store/apps/details?id=com.urbanclap.urbanclap","Newest public app reviews","Convenience sample and short posting window"),
    "Kaggle archive":("https://www.kaggle.com/datasets/prajwaldongre/urban-company-customer-service-reviews","Included archive records","Historical source and geography not verified"),
    "Reddit":("","Conversation summaries recorded in the workbook","Summaries are not verbatim customer reviews"),
}

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def editor_token():
    configured=os.getenv("UC_EDITOR_TOKEN","")
    public=os.getenv("UC_PUBLIC","").lower() in {"1","true","yes"}
    if public:
        return ""
    if configured:
        return configured
    return TOKEN_FILE.read_text(encoding="utf8").strip() if TOKEN_FILE.exists() else ""

def editor_authenticated(candidate):
    expected=editor_token()
    return bool(expected and candidate and hmac.compare_digest(expected.encode(),candidate.encode()))

def open_db(directory=DATA):
    directory.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(directory/"project_evidence.sqlite",timeout=20)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS events(event_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
    for operation in ("UPDATE","DELETE"):
        db.execute(f"""CREATE TRIGGER IF NOT EXISTS no_{operation.lower()} BEFORE {operation} ON events
                    BEGIN SELECT RAISE(ABORT,'Evidence Log is append-only'); END""")
    return db

def read_json(path):
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else {}

def dataset_version(directory=DATA):
    return read_json(directory/"cleaning_manifest.json").get("corpus_fingerprint","Unavailable")

def record_event(activity,kinds,description,*,directory=DATA,key=None,**values):
    actor,category=kinds
    decision=values.get("decision_status","Implemented")
    verification=values.get("verification_status","System Verified")
    if actor not in {"AI","HUMAN","SYSTEM"} or decision not in DECISIONS or verification not in VERIFICATIONS:
        raise ValueError("Invalid actor, decision or verification")
    event={field:"" for field in COLUMNS}
    event.update(event_id=digest(activity,key)[:24] if key is not None else secrets.token_hex(12),
                 recorded_at=utc_now(),actor_type=actor,activity_category=category,activity_type=activity,
                 description=description,decision_status=decision,verification_status=verification,
                 dataset_version=dataset_version(directory))
    event.update({k:v for k,v in values.items() if k in COLUMNS and k not in {"event_id","recorded_at","actor_type"}})
    with closing(open_db(directory)) as db,db:
        db.execute("INSERT OR IGNORE INTO events VALUES (?,?)",(event["event_id"],json.dumps(event,ensure_ascii=False)))
    return event["event_id"]

def events(directory=DATA):
    with closing(open_db(directory)) as db:
        return [json.loads(payload) for payload, in db.execute("SELECT payload FROM events ORDER BY rowid")]

def bootstrap(directory=DATA):
    for label,description,artifact in HISTORY:
        if directory!=DATA and not (directory/Path(artifact).name).exists():
            continue
        record_event(label,("HUMAN","Historical contribution"),description,directory=directory,key=f"history:{label}",
            verification_status="User Reported",artifact_references=artifact,decision_status="Accepted")
    by_source={}
    for row in load_csv(directory/"review_inventory.csv"):
        by_source[row["source"]]=by_source.get(row["source"],0)+1
    for source,n in by_source.items():
        url,method,limits=SOURCE_DETAILS.get(source,("","Workbook import","Collection details unavailable"))
        record_event("Source collection",("SYSTEM","Data collection"),f"{source} · {n} rows in current workbook. {method}. {limits}.",
            directory=directory,key=f"{dataset_version(directory)}:{source}",source_references=url,
            artifact_references="Urban_Company_Reviews.xlsx",subject=source)
    if directory==DATA and SOURCE.exists():
        import pandas as pd
        try:
            notes=pd.read_excel(SOURCE,sheet_name="Collection notes",keep_default_na=False)
            match=notes.loc[notes.iloc[:,0].astype(str).str.strip().str.casefold().eq("collected")]
            collected=datetime.strptime(str(match.iloc[0,1]).strip(),"%d %B %Y").date().isoformat() if not match.empty else ""
        except (ValueError,IndexError):
            collected=""
        if collected:
            record_event("Workbook collection date",("SYSTEM","Data collection"),
                "Recorded the collection date stated in the source workbook.",
                directory=directory,key=f"{dataset_version(directory)}:{collected}",occurred_at=collected,
                artifact_references="Urban_Company_Reviews.xlsx · Collection notes")
    cleaning=read_json(directory/"cleaning_manifest.json")
    if cleaning:
        record_event("Eligibility reconciliation",("SYSTEM","Data preparation"),
            f"{cleaning['raw']} raw · {cleaning['excluded']} excluded · {cleaning['eligible']} eligible.",
            directory=directory,key=dataset_version(directory),original_ai_output=cleaning["exclusion_reasons"],
            artifact_references="data/cleaning_audit.csv")
    golden=load_csv(directory/"golden_dataset.csv")
    human=load_csv(directory/"golden_human_labels.csv")
    if len(golden)==20 and len({(r["review_id"],r["question_id"]) for r in human})==120:
        record_event("Validation artifacts verified",("SYSTEM","Human validation"),"20 distinct frozen reviews and 120 saved manual assessments.",
            directory=directory,key=digest([(r["review_id"],r["question_id"],r["answer"],r["evidence"]) for r in human]),
            artifact_references="data/golden_dataset.csv; data/golden_human_labels.csv")
    for stem in ["golden_initial","golden_post_correction"]:
        path=directory/f"{stem}_evaluation_summary.json"
        result=read_json(path)
        if result:
            record_event("Golden evaluation",("AI","Evaluation"),
                f"{result['evaluation_stage']}: {result['exact_matches']} exact matches on {result['comparable']} comparable fields.",
                directory=directory,key=digest(result),original_ai_output={k:result[k] for k in
                    ("exact_matches","comparable","failed","strict_agreement","informative_agreement","multi_label_f1")},
                artifact_references=f"data/{stem}_evaluation_summary.json",model_version=result["model"],
                prompt_version=result["prompt_version"])
    for row in load_csv(directory/"golden_comparison.csv"):
        if row["status"] not in {"Mismatch","Partial match","AI failed","AI partial"}:
            continue
        subject=f"{row['input_id']} {row['question_id']}"
        record_event("Classification comparison",("SYSTEM","Human–AI disagreement"),
            f"{subject} · {row['status']}. Awaiting adjudication.",
            directory=directory,key=digest(row),subject=subject,evidence_review_ids=row["input_id"],
            original_ai_output={"answer":row["ai_answer"],"evidence":row["ai_evidence"],"review":row["original_review"]},
            human_recommendation={"recorded_answer":row["human_answer"],"evidence":row["human_evidence"]},
            verification_status="Pending Confirmation",decision_status="Pending Review",
            artifact_references="data/golden_comparison.csv")
    progress=read_json(directory/"ai_processing_progress.json")
    if progress and progress.get("successful",0)+progress.get("failed",0):
        record_event("Full-corpus checkpoint",("AI","Classification"),
            f"{progress['successful']} complete · {progress['failed']} failed or partial · {progress['remaining']} unattempted.",
            directory=directory,key=digest(progress),occurred_at=progress.get("updated_at",""),
            model_version=progress.get("model",""),prompt_version=progress.get("prompt_version",""),
            artifact_references="data/ai_processing_progress.json; data/ai_failed_classifications.csv")
    for file,activity in [("research_findings.json","Research synthesis"),("opportunity_prioritisation.csv","Evidence grouping and prioritisation")]:
        path=directory/file
        if path.exists():
            record_event(activity,("SYSTEM","Research"),"Generated from eligible review evidence and the available classification snapshot.",
                directory=directory,key=hashlib.sha256(path.read_bytes()).hexdigest(),artifact_references=f"data/{file}")
    record_event("Review-data limitations",("SYSTEM","Research limitations"),
        "Public feedback is self-selected, with sparse cohort, timing and customer context. Opportunity impact remains a hypothesis.",
        directory=directory,key="review-limitations",artifact_references="data/research_summary.md")
    audit=read_json(directory/"canonical_manifest.json")
    if audit:
        record_event("Active artifact provenance audit",("SYSTEM","Data preparation"),
            "Reconciled inventory, compatible checkpoints, frozen assessments and historical evaluation denominators.",
            directory=directory,key=digest(audit["dataset_hash"],audit["evaluation_version"],audit["checkpoint_timestamp"]),
            artifact_references="outputs/DATA_AND_AI_AUDIT.md; data/canonical_manifest.json",
            model_version=audit.get("model_version",""),prompt_version=audit.get("prompt_version",""))

def add_intervention(subject,original,decision,change,rationale,evidence,*,directory=DATA):
    if decision not in {"Accepted","Modified","Rejected"} or not rationale.strip():
        raise ValueError("Select a decision and provide a rationale.")
    if decision=="Modified" and not change:
        raise ValueError("Describe the recommended change.")
    prior=record_event("Output captured",("SYSTEM","Research output"),f"Original output for {subject}.",
          directory=directory,key=digest(subject,original),subject=subject,original_ai_output=original,
          verification_status="Pending Confirmation",decision_status="Proposed")
    return record_event("Human intervention",("HUMAN","Intervention"),f"Human review of {subject}.",
        directory=directory,subject=subject,original_ai_output=original,human_recommendation=change,human_rationale=rationale,
        decision_status=decision,evidence_review_ids=evidence,linked_previous_event_id=prior,
        verification_status="Human Confirmed",occurred_at=utc_now())

def apply_revision(event_id,directory=DATA):
    prior=next((r for r in events(directory) if r["event_id"]==event_id and r["activity_type"]=="Human intervention"),None)
    if not prior or prior["decision_status"]!="Modified":
        raise ValueError("Only a saved modification can be applied.")
    return record_event("Applied revision",("HUMAN","Revision"),f"Applied recorded recommendation for {prior['subject']}.",
        directory=directory,key=event_id,subject=prior["subject"],original_ai_output=prior["original_ai_output"],
        human_rationale=prior["human_rationale"],revised_output=prior["human_recommendation"],
        decision_status="Implemented",verification_status="Human Confirmed",linked_previous_event_id=event_id,occurred_at=utc_now())

def score_overrides(directory=DATA):
    selected={}
    for row in events(directory):
        if row["activity_type"]=="Opportunity score decision":
            selected[row["subject"]]=row
    return selected

def save_score(subject,original,scores,decision,rationale,directory=DATA):
    if len(scores)!=4 or any(type(n) is not int or not 1<=n<=3 for n in scores) or not rationale.strip():
        raise ValueError("Provide four scores from 1 to 3 and a rationale.")
    if decision not in {"Accepted","Modified","Rejected"}:
        raise ValueError("Choose a supported decision.")
    parent=record_event("Opportunity version",("SYSTEM","Opportunity"),f"Computed score for {subject}.",
        directory=directory,key=digest(subject,original),subject=subject,original_ai_output=original,decision_status="Proposed")
    return record_event("Opportunity score decision",("HUMAN","Opportunity scoring"),f"Recorded an editor decision for {subject}.",
        directory=directory,subject=subject,original_ai_output=original,human_recommendation=scores,
        human_rationale=rationale,decision_status=decision,verification_status="Human Confirmed",
        linked_previous_event_id=parent,occurred_at=utc_now())

def safe_text(value):
    return re.sub(r"https?://\S+|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|(?:\+?\d[\s()-]*){8,}|"
                  r"(?i:\b(?:api[_ -]?key|password|token|secret)\b\s*[:=]\s*\S+)", "[redacted]",str(value))

def public_event(event):
    row=dict(event)
    # Free-form notes and model payloads can contain private details. Publish their provenance, not their contents.
    for key in ("original_ai_output","human_recommendation","human_rationale","revised_output"):
        value=row[key]
        if row["activity_type"]=="Opportunity score decision" and key=="human_recommendation" and isinstance(value,list):
            continue
        row[key]="[Private project record]" if value else ""
    if row["activity_type"] in {"Imported project decision","Chatbot answer"}:
        row["description"]="Project decision recorded." if row["actor_type"]=="HUMAN" else "Dataset-grounded answer recorded."
        row["subject"]=""
    if row["activity_category"] in {"Intervention","Revision","Opportunity scoring","Opportunity"}:
        row["description"]=row["activity_type"]+" recorded."
        row["subject"]=""
    row["description"]=safe_text(row["description"])
    row["evidence_review_ids"]=", ".join(re.findall(r"\b(?:UC-\d+|PC-\d+)\b",str(row["evidence_review_ids"])))
    if row["activity_type"]!="Source collection":
        row["source_references"]=""
    return row

def export_evidence(directory=DATA,output=OUTPUTS):
    bootstrap(directory)
    output.mkdir(parents=True,exist_ok=True)
    selected=[public_event(row) for row in events(directory)]
    atomic_csv(output/"AI_EVIDENCE_LOG.csv",selected,COLUMNS)
    (output/"AI_EVIDENCE_LOG.json").write_text(json.dumps(selected,indent=2,ensure_ascii=False),encoding="utf8")
    decisions=[r for r in selected if r["actor_type"]=="HUMAN"]
    atomic_csv(output/"PROJECT_DECISION_HISTORY.csv",decisions,COLUMNS)
    metrics=read_json(directory/"golden_evaluation_summary.json")
    initial=read_json(directory/"golden_initial_evaluation_summary.json")
    (output/"GOLDEN_SET_EVALUATION.json").write_text(json.dumps(dict(initial=initial,current=metrics),indent=2,ensure_ascii=False),encoding="utf8")
    compar=load_csv(directory/"golden_comparison.csv")
    compar_cols=["input_id","question_id","human_answer","ai_answer","status","error_category"]
    atomic_csv(output/"HUMAN_AI_COMPARISON.csv",compar,compar_cols)
    examples=load_csv(directory/"ai_correction_examples.csv")
    cases=["# AI correction cases","",
           "These examples compare recorded human and AI labels. An unresolved disagreement is not an adjudication.",""]
    for row in examples:
        cases += [f"## {row['input_id']} · {row['question_id']} · {safe_text(row['finding'])}",
            f"- Human: {row['human_answer']}",
            f"- AI: {row['ai_answer']}",
            f"- Interpretation: {safe_text(row['interpretation'])}",""]
    (output/"AI_CORRECTION_CASES.md").write_text("\n".join(cases),encoding="utf8")
    activity=lambda entries:[f"- {e['occurred_at'] or 'Occurrence date unavailable'} · {e['description']} · {e['verification_status']}"
                              for e in entries]
    (output/"HUMAN_CONTRIBUTIONS.md").write_text("\n".join(["# Human contributions","",*activity(decisions)]),encoding="utf8")
    source_entries=[e for e in selected if e["activity_category"]=="Data collection"]
    cleaning=read_json(directory/"cleaning_manifest.json")
    main=["# AI Evidence Log","",
          "## Project objective","","Increase completion of another eligible Urban Company service booking within 90 days.","",
          "## Model and prompt","","Local Ollama. Golden results and prompt versions are archived in GOLDEN_SET_EVALUATION.json.","",
          "## Sources and collection","",*activity(source_entries),"",
          "## Cleaning and sampling","",
          f"{cleaning.get('raw',0)} raw, {cleaning.get('excluded',0)} excluded, {cleaning.get('eligible',0)} eligible. "
          "The frozen random sample uses seed 42 and contains 20 reviews.","",
          "## Human validation and schema","",
          "The reviewer supplied one answer set and exact supporting evidence per question. AI answers were held apart.",
          *[f"- {q} {name} Options: {', '.join(OPTIONS[q])}." for q,name in QUESTIONS.items()],"",
          "## Initial and revised evaluation",""]
    for item in (initial,metrics):
        if item:
            main += [f"- {item['evaluation_stage']}: {item['exact_matches']}/{item['comparable']} comparable exact matches; "
                     f"{item['failed']} failed assessments.",
                     *[f"  - {q['question_id']}: {q['exact_matches']}/{q['ai_assessments']} exact." for q in item["questions"]]]
    main += ["","## Failure and correction cases","","See AI_CORRECTION_CASES.md and HUMAN_AI_COMPARISON.csv.","",
             "## Original versus revised findings and opportunity decisions","",
             "Private research notes are retained in the editor view. Revision and scoring events are preserved in PROJECT_DECISION_HISTORY.csv.","",
             "## Limitations","","Exact quotation linkage is not semantic accuracy. Public review evidence cannot estimate 90-day repeat retention.","",
             "## Activity timeline","",*activity(selected)]
    (output/"AI_EVIDENCE_LOG.md").write_text("\n".join(main),encoding="utf8")
    return selected

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--init-editor",action="store_true")
    args=parser.parse_args()
    if args.init_editor and not TOKEN_FILE.exists():
        TOKEN_FILE.write_text(secrets.token_urlsafe(24),encoding="utf8")
        print("Local editor token stored in data/.editor-token.")
    print(f"Exported {len(export_evidence())} evidence events.")

