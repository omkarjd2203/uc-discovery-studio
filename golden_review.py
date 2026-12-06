"""Persistent blind assessments and metric computation."""
import json
import sqlite3
from collections import Counter
from contextlib import closing

from golden_data import DATA, atomic_csv
from golden_schema import ABSENCE, FIELD_NAMES, QUESTIONS, SCHEMA_VERSION, UNKNOWN, normalized_labels

LABEL_COLUMNS = ["review_id","input_id","question_id","field","answer","evidence","processing_status",
                 "model","prompt_version","schema_version","annotations","error"]

def db_connect(directory=DATA):
    directory.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(directory/"golden_state.sqlite",timeout=30)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS human_six (review_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS ai (cache_key TEXT PRIMARY KEY, payload TEXT NOT NULL)")
    db.execute("""CREATE TABLE IF NOT EXISTS adjudication_six
        (review_id TEXT, question_id TEXT, judgment TEXT NOT NULL, PRIMARY KEY(review_id,question_id))""")
    return db

def human_row(review,question,labels,evidence):
    labels=normalized_labels(question,labels)
    evidence=evidence.strip()
    original=review["original_review"]
    if evidence and evidence not in original and any(
        quote not in original for quote in evidence.splitlines() if quote.strip()
    ):
        if set(labels).issubset(ABSENCE):
            raise ValueError(f"{question}: leave evidence blank when the review does not mention the answer.")
        if question=="Q5":
            raise ValueError("Q5: quote what the customer says about booking again or returning. "
                             "If the review does not say, choose Unknown and leave evidence blank.")
        raise ValueError(f"{question}: paste exact text from the original review")
    if not evidence and not set(labels).issubset(ABSENCE):
        raise ValueError(f"{question}: include an exact supporting excerpt")
    return dict(review_id=review["review_id"],input_id=review["input_id"],question_id=question,
        field=FIELD_NAMES[question],answer=json.dumps(labels,ensure_ascii=False),evidence=evidence,
        processing_status="Human assessed",schema_version=SCHEMA_VERSION,model="",prompt_version="",annotations="",error="")

def read_human(db):
    return [row for payload, in db.execute("SELECT payload FROM human_six ORDER BY review_id")
                for row in json.loads(payload)]

def human_labels(directory=DATA):
    with closing(db_connect(directory)) as db:
        return read_human(db)

def save_human(review,assessments,directory=DATA):
    if set(assessments)!=set(QUESTIONS):
        raise ValueError("Answer all six questions before saving")
    rows,errors=[],[]
    for q in QUESTIONS:
        try:
            rows.append(human_row(review,q,*assessments[q]))
        except ValueError as exc:
            errors.append(str(exc))
    if errors:
        raise ValueError("\n".join(errors))
    with closing(db_connect(directory)) as db,db:
        db.execute("INSERT OR REPLACE INTO human_six VALUES (?,?)",(review["review_id"],json.dumps(rows,ensure_ascii=False)))
        atomic_csv(directory/"golden_human_labels.csv",read_human(db),LABEL_COLUMNS)

def save_adjudication(review_id,question,judgment,directory=DATA):
    with closing(db_connect(directory)) as db,db:
        db.execute("INSERT OR REPLACE INTO adjudication_six VALUES (?,?,?)",(review_id,question,judgment))

def adjudications(directory=DATA):
    with closing(db_connect(directory)) as db:
        return {(rid,q):value for rid,q,value in db.execute("SELECT * FROM adjudication_six")}

def evaluation(human,ai,reviews,judgments=None):
    judgments=judgments or {}
    records={r["review_id"]:r for r in reviews}
    truth={(r["review_id"],r["question_id"]):r for r in human if r.get("schema_version")==SCHEMA_VERSION}
    pred={(r["review_id"],r["question_id"]):r for r in ai if r.get("schema_version")==SCHEMA_VERSION}
    totals,by_question,by_review=Counter(),Counter(),Counter()
    comparisons=[]
    for rid,review in records.items():
        for q in QUESTIONS:
            h,p=truth.get((rid,q)),pred.get((rid,q))
            success=p and p["processing_status"]=="AI classified"
            result="Human pending"
            if p and not success:
                result=p["processing_status"]
            elif h and success:
                gold,guess=set(json.loads(h["answer"])),set(json.loads(p["answer"]))
                same=gold==guess
                result="Match" if same else "Mismatch"
                for counter,key in [(totals,None),(by_question,q),(by_review,rid)]:
                    counter[(key,"pairs") if key else "pairs"]+=1
                    counter[(key,"matches") if key else "matches"]+=same
                if not (gold==guess=={UNKNOWN}):
                    totals["non_unknown_pairs"]+=1
                    totals["non_unknown_matches"]+=same
                totals["unknown_agreement"]+=(UNKNOWN in gold)==(UNKNOWN in guess)
                totals["gold_unknown"]+=gold=={UNKNOWN}
                totals["both_unknown"]+=gold==guess=={UNKNOWN}
                if q=="Q5":
                    totals["repeat_pairs"]+=1
                    totals["repeat_matches"]+=same
                    totals["repeat_observed"]+=gold!={UNKNOWN}
                    totals["repeat_observed_matches"]+=same and gold!={UNKNOWN}
                if q in {"Q2","Q4","Q6"}:
                    g,x=gold-ABSENCE,guess-ABSENCE
                    totals["tp"]+=len(g&x)
                    totals["fp"]+=len(x-g)
                    totals["fn"]+=len(g-x)
                for item in json.loads(p.get("annotations") or "[]"):
                    if item["answer"] in ABSENCE:
                        continue
                    totals["quotes"]+=1
                    totals["exact_quotes"]+=bool(item["evidence"] and item["evidence"] in review["original_review"])
                if (rid,q) in judgments:
                    totals["judged"]+=1
                    totals["supported"]+=judgments[rid,q]=="Supports answer"
            elif h:
                result="AI pending"
            comparisons.append(dict(review=review,question=q,human=h,ai=p,result=result))
    complete=[rid for rid in records if by_review[rid,"pairs"]==len(QUESTIONS)]
    return dict(totals=totals,table=comparisons,planned=len(records)*len(QUESTIONS),
        review_pairs=len(complete),review_matches=sum(by_review[rid,"matches"]==len(QUESTIONS) for rid in complete),
        questions=[dict(Question=q,Matched=by_question[q,"matches"],Paired=by_question[q,"pairs"]) for q in QUESTIONS])

