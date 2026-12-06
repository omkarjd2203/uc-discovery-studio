"""Reproducible six-question comparisons and evidence-grounding reports."""
import argparse
from collections import Counter
import json
from pathlib import Path

from golden_data import DATA, atomic_csv, load_csv
from golden_schema import ABSENCE, QUESTIONS, SCHEMA_VERSION, UNKNOWN

COLUMNS=["review_id","input_id","original_review","question_id","question","human_answer","ai_answer",
         "human_evidence","ai_evidence","status","reason","recommended_correction","error_category"]
CATEGORIES=["Service categorisation","Customer expectation","Sentiment interpretation","Decision driver",
            "Repeat behaviour","Alternative provider"]

def rate(n,d):
    return n/d if d else None

def compare(golden,human,ai):
    known={r["review_id"]:r for r in golden}
    gold={(r["review_id"],r["question_id"]):r for r in human if r.get("schema_version")==SCHEMA_VERSION}
    predictions={(r["review_id"],r["question_id"]):r for r in ai if r.get("schema_version")==SCHEMA_VERSION}
    total=Counter()
    labels=Counter()
    confusion=Counter()
    by_q={q:Counter() for q in QUESTIONS}
    completed=Counter()
    comparisons=[]
    for rid,review in known.items():
        for q in QUESTIONS:
            human_row=gold.get((rid,q),{})
            ai_row=predictions.get((rid,q),{})
            h=set(json.loads(human_row.get("answer","[]")))
            a=set(json.loads(ai_row.get("answer","[]")))
            status="Human pending" if not h else "AI pending"
            reason=""
            recommendation=""
            category=""
            by_q[q]["human"]+=bool(h)
            if ai_row.get("processing_status") and ai_row["processing_status"]!="AI classified":
                status=ai_row["processing_status"]
                reason=ai_row.get("error") or "Model output was unavailable or invalid."
                category="Unsupported evidence or invalid output" if "evidence" in reason or "Invalid" in reason else "Processing failure"
                recommendation="Retry failed inference and verify the output format and evidence reference."
            elif h and a and ai_row["processing_status"]=="AI classified":
                by_q[q]["ai"]+=1
                exact=h==a
                hg,ag=h-ABSENCE,a-ABSENCE
                partial=not exact and q in {"Q2","Q4","Q6"} and bool(hg&ag)
                status="Exact match" if exact else "Partial match" if partial else "Mismatch"
                total["comparable"]+=1
                total["exact"]+=exact
                total["partial"]+=partial
                by_q[q]["exact"]+=exact
                by_q[q]["partial"]+=partial
                by_q[q]["mismatch"]+=not exact
                completed[rid,"paired"]+=1
                completed[rid,"exact"]+=exact
                if hg:
                    total["informative"]+=1
                    total["informative_exact"]+=exact
                if h=={UNKNOWN}:
                    total["unknown_human"]+=1
                    total["unknown_exact"]+=exact
                total["unknown_status"]+=(h=={UNKNOWN})==(a=={UNKNOWN})
                if q=="Q5":
                    confusion[next(iter(h)),next(iter(a))]+=1
                    total["repeat_known"]+=bool(hg)
                    total["repeat_known_exact"]+=bool(hg) and exact
                if q in {"Q2","Q4","Q6"}:
                    total["tp"]+=len(hg&ag)
                    total["fp"]+=len(ag-hg)
                    total["fn"]+=len(hg-ag)
                annotations=json.loads(ai_row.get("annotations") or "[]")
                for label in ag:
                    total["claims"]+=1
                    quotes=[i.get("evidence","") for i in annotations if i.get("answer")==label]
                    total["associated"]+=any(quotes)
                    total["grounded"]+=any(quotes) and all(quote and quote in review["original_review"] for quote in quotes)
                if not exact:
                    for label in h-a:
                        labels[q,label,"Missing from AI"]+=1
                    for label in a-h:
                        labels[q,label,"Added by AI"]+=1
                    missing=", ".join(sorted(h-a))
                    extra=", ".join(sorted(a-h))
                    category="Excessive Unknown" if a=={UNKNOWN} and hg else CATEGORIES[int(q[1:])-1]
                    reason=f"Human-only: {missing or 'none'}. AI-only: {extra or 'none'}."
                    recommendation=("Check whether the excerpt supports the human classification and preserve supported labels."
                        if q!="Q5" else "Establish an actual separate booking or explicit future intent from the review. Otherwise retain Unknown.")
            comparisons.append(dict(review_id=rid,input_id=review["input_id"],original_review=review["original_review"],
                question_id=q,question=QUESTIONS[q],human_answer=human_row.get("answer",""),ai_answer=ai_row.get("answer",""),
                human_evidence=human_row.get("evidence",""),ai_evidence=ai_row.get("evidence",""),
                status=status,reason=reason,recommended_correction=recommendation,error_category=category))
    exact_reviews=[rid for rid in known if completed[rid,"paired"]==len(QUESTIONS)]
    q_stats=[dict(question_id=q,question=QUESTIONS[q],human_assessments=v["human"],ai_assessments=v["ai"],
        exact_matches=v["exact"],partial_matches=v["partial"],mismatches=v["mismatch"],
        agreement=rate(v["exact"],v["ai"])) for q,v in by_q.items()]
    first=next(iter(predictions.values()),{})
    summary=dict(model=first.get("model"),prompt_version=first.get("prompt_version"),
        evaluation_stage=first.get("evaluation_stage"),planned=len(golden)*len(QUESTIONS),
        human_reviews=sum(all((rid,q) in gold for q in QUESTIONS) for rid in known),
        ai_reviews_with_valid_fields=len({r["review_id"] for r in predictions.values() if r["processing_status"]=="AI classified"}),
        ai_reviews=len(exact_reviews),human_assessments=len(gold),comparable=total["comparable"],
        exact_matches=total["exact"],mismatches=total["comparable"]-total["exact"],
        partial_matches=total["partial"],failed=sum(r["status"] in {"AI failed","AI partial"} for r in comparisons),
        pending=sum(r["status"]=="AI pending" for r in comparisons),
        strict_agreement=rate(total["exact"],total["comparable"]),
        end_to_end=rate(total["exact"],len(comparisons)),
        informative_agreement=rate(total["informative_exact"],total["informative"]),
        informative_count=total["informative"],informative_matches=total["informative_exact"],
        exact_review_agreement=rate(sum(completed[rid,"exact"]==len(QUESTIONS) for rid in exact_reviews),len(exact_reviews)),
        multi_label_precision=rate(total["tp"],total["tp"]+total["fp"]),
        multi_label_recall=rate(total["tp"],total["tp"]+total["fn"]),
        multi_label_f1=rate(2*total["tp"],2*total["tp"]+total["fp"]+total["fn"]),
        unknown_agreement=rate(total["unknown_status"],total["comparable"]),
        human_unknown_recall=rate(total["unknown_exact"],total["unknown_human"]),
        repeat_agreement=q_stats[4]["agreement"],repeat_informative_agreement=rate(total["repeat_known_exact"],total["repeat_known"]),
        evidence_grounding_rate=rate(total["grounded"],total["claims"]),
        selected_label_evidence_rate=rate(total["associated"],total["claims"]),
        evidence_claims=total["claims"],grounded_claims=total["grounded"],
        questions=q_stats,repeat_confusion=[dict(human=h,ai=a,count=n) for (h,a),n in confusion.items()],
        mismatched_labels=[dict(question=q,label=label,direction=direction,count=n) for (q,label,direction),n in labels.most_common()])
    return comparisons,summary

def run_report(directory=DATA,ai_file=None,prefix="golden"):
    compared,summary=compare(load_csv(directory/"golden_dataset.csv"),load_csv(directory/"golden_human_labels.csv"),
        load_csv(ai_file or directory/"golden_ai_labels.csv"))
    atomic_csv(directory/f"{prefix}_comparison.csv",compared,COLUMNS)
    (directory/f"{prefix}_evaluation_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf8")
    return summary

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--ai-file",type=Path)
    parser.add_argument("--prefix",default="golden")
    args=parser.parse_args()
    print(json.dumps(run_report(ai_file=args.ai_file,prefix=args.prefix),ensure_ascii=True))

