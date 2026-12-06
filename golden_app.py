"""Six-question blind review and quality views."""
import json

import pandas as pd
import streamlit as st

from discovery import digest
from golden_data import DATA, SIZE, atomic_csv, load_csv
from golden_review import adjudications, evaluation, human_labels, save_adjudication, save_human
from golden_schema import OPTIONS, QUESTIONS, SCHEMA_VERSION, SINGLE

def download(path,label):
    if path.exists():
        st.download_button(label,path.read_bytes(),path.name,"text/csv")

def meta(review):
    return " · ".join(str(value) for value in [
        review.get("input_id") or review["review_id"],review.get("source"),review.get("feedback_date"),
        f"Rating {review['rating']}" if review.get("rating","") not in {"","nan"} else "Unrated",
        "Conversation summary" if review.get("evidence_type")=="Public conversation" else "",
    ] if value)

def human_validation():
    st.subheader("Human Validation")
    sample=load_csv(DATA/"golden_dataset.csv")
    if len(sample)!=SIZE:
        st.error("A frozen 20-review sample is unavailable. Run python golden_data.py.")
        return
    saved=human_labels()
    prior={(r["review_id"],r["question_id"]):r for r in saved}
    completed={r["review_id"] for r in sample if all((r["review_id"],q) in prior for q in QUESTIONS)}
    assessment_count=sum((r["review_id"],q) in prior for r in sample for q in QUESTIONS)
    first=next((i for i,r in enumerate(sample) if r["review_id"] not in completed),0)
    index=min(st.session_state.get("six_position",first),SIZE-1)
    review=sample[index]
    rid=review["review_id"]
    st.progress(len(completed)/SIZE,text=f"{len(completed)} of 20 reviews completed · {assessment_count} of 120 assessments")
    left,right=st.columns(2)
    with left:
        download(DATA/"golden_dataset.csv","Download frozen sample")
    with right:
        path=DATA/"golden_human_labels.csv"
        if path.exists():
            download(path,"Download Human Labels")
        else:
            st.download_button("Download Human Labels",b"",disabled=True,help="Save an assessment to enable the download.")
    st.markdown(f"**Review {index+1} of 20**")
    st.caption(meta(review))
    st.text(review["original_review"])
    st.caption("Copy exact words from the review for supported answers. Leave evidence blank for Unknown or None Explicitly Mentioned.")
    with st.form(f"six_form_{rid}"):
        assessment={}
        for q,question in QUESTIONS.items():
            old=prior.get((rid,q),{})
            labels=json.loads(old.get("answer","[]"))
            col,evidence=st.columns([1,1])
            if q in SINGLE:
                value=col.selectbox(f"{q}. {question}",OPTIONS[q],
                    index=OPTIONS[q].index(labels[0]) if labels else None,key=f"six_answer_{rid}_{q}")
                selection=[value] if value else []
            else:
                selection=col.multiselect(f"{q}. {question}",OPTIONS[q],default=labels,key=f"six_answer_{rid}_{q}")
            quote=evidence.text_area(f"{q} supporting evidence",value=old.get("evidence",""),height=72,
                                     key=f"six_evidence_{rid}_{q}",help={
                                         "Q5":"An unhappy review alone does not establish return intent. Choose Unknown if return behaviour is unstated.",
                                         "Q6":"If no alternative is mentioned, select None Explicitly Mentioned and leave this field blank.",
                                     }.get(q))
            assessment[q]=(selection,quote)
        p,s,n=st.columns(3)
        previous=p.form_submit_button("Previous",disabled=index==0)
        save=s.form_submit_button("Save")
        advance=n.form_submit_button("Save & Next",type="primary")
    if previous:
        st.session_state.six_position=index-1
        st.rerun()
    if save or advance:
        if any(not answers for answers,_ in assessment.values()):
            st.error("Choose an answer for every question, including Unknown or None Explicitly Mentioned when appropriate.")
            return
        try:
            save_human(review,assessment)
        except ValueError as exc:
            for message in str(exc).splitlines():
                st.error(message)
        else:
            if advance:
                remaining=[i for i,r in enumerate(sample) if i!=index and r["review_id"] not in completed]
                st.session_state.six_position=next((i for i in remaining if i>index),remaining[0] if remaining else index)
            else:
                st.session_state.six_position=index
            st.rerun()

def ratio(n,d):
    return f"{n/d:.1%} ({n}/{d})" if d else "Insufficient Evidence"

def quality():
    st.subheader("Golden Dataset & AI Quality")
    sample=load_csv(DATA/"golden_dataset.csv")
    pending={r["review_id"] for r in sample}-{r["review_id"] for r in human_labels()}
    ai=[r for r in load_csv(DATA/"golden_ai_labels.csv") if r.get("schema_version")==SCHEMA_VERSION]
    statuses={r["review_id"]:r["processing_status"] for r in ai}
    if statuses:
        st.dataframe(pd.Series(list(statuses.values())).value_counts().rename("Golden reviews"),width="stretch")
    st.caption("Six-question validation covers the controlled fields only. Additional intelligence and hypotheses are unvalidated.")
    if not sample or pending:
        st.info(f"AI answers and comparisons unlock after all {len(sample) or SIZE} human reviews are saved.")
        return
    download(DATA/"golden_ai_labels.csv","Download AI classifications")
    result=evaluation(human_labels(),ai,sample,adjudications())
    t=result["totals"]
    if ai:
        st.caption(f"{ai[0]['model']} · {ai[0]['prompt_version']} · "
                   f"{ai[0].get('evaluation_stage') or 'Independent validation'}")
    st.caption(f"{t['pairs']} of {result['planned']} assessments have a successful paired classification.")
    rows=[
        ("Overall agreement on successfully paired assessments",ratio(t["matches"],t["pairs"])),
        ("Confirmed matches across all 120 assessments",ratio(t["matches"],result["planned"])),
        ("Agreement excluding pairs where both answers are Unknown",ratio(t["non_unknown_matches"],t["non_unknown_pairs"])),
        ("Exact review agreement",ratio(result["review_matches"],result["review_pairs"])),
        ("Multi-label precision",ratio(t["tp"],t["tp"]+t["fp"])),
        ("Multi-label recall",ratio(t["tp"],t["tp"]+t["fn"])),
        ("Multi-label F1",ratio(2*t["tp"],2*t["tp"]+t["fp"]+t["fn"])),
        ("Known or Unknown agreement",ratio(t["unknown_agreement"],t["pairs"])),
        ("Unknown recall",ratio(t["both_unknown"],t["gold_unknown"])),
        ("Exact evidence linkage",ratio(t["exact_quotes"],t["quotes"])),
        ("Human-adjudicated evidence support",ratio(t["supported"],t["judged"])),
        ("Repeat behaviour agreement",ratio(t["repeat_matches"],t["repeat_pairs"])),
        ("Repeat behaviour agreement when human answer is known",ratio(t["repeat_observed_matches"],t["repeat_observed"])),
    ]
    st.dataframe(pd.DataFrame(rows,columns=["Measure","Result"]),hide_index=True,width="stretch")
    questions=pd.DataFrame(result["questions"])
    questions["Agreement"]=[ratio(x.Matched,x.Paired) for x in questions.itertuples()]
    st.dataframe(questions,hide_index=True,width="stretch")
    def answer(row):
        return ", ".join(json.loads(row["answer"])) if row else ""
    comparisons=result["table"]
    table=pd.DataFrame([{"Review ID":r["review"]["input_id"] or r["review"]["review_id"],
        "Question":r["question"],"Human answer":answer(r["human"]),"AI answer":answer(r["ai"]),
        "Human evidence":(r["human"] or {}).get("evidence",""),"AI evidence":(r["ai"] or {}).get("evidence",""),
        "Result":r["result"]} for r in comparisons])
    if ai:
        run_id=digest([(row["review_id"],row["question_id"],row["prompt_version"],row["model"],
                        row["answer"],row["processing_status"]) for row in ai])[:20]
        history=DATA/"golden_evaluation_history"/"paired"/f"{run_id}.csv"
        if not history.exists():
            atomic_csv(history,table.to_dict("records"),list(table.columns))
    st.caption("A failed model call or rejected extraction is a processing failure. Exact evidence linkage checks whether each excerpt occurs in the original.")
    st.dataframe(table,hide_index=True,width="stretch")
    st.download_button("Download comparison",table.to_csv(index=False),"golden_comparison.csv")
    flagged=[r for r in comparisons if r["result"] in {"Mismatch","AI failed","AI partial"}]
    failures=sum(r["result"] in {"AI failed","AI partial"} for r in flagged)
    if failures:
        st.warning(f"{failures} assessments have failed or partial AI output. Inspect the failure reason below.")
    corrected=[r for r in flagged if r["result"]=="Mismatch"]
    if corrected:
        st.write("**Examples where the human assessment differed**")
        for case in corrected[:3]:
            st.write(f"{meta(case['review'])} · {case['question']} · Human {answer(case['human'])} · AI {answer(case['ai'])}")
    if flagged:
        item=st.selectbox("Inspect a disagreement or failure",range(len(flagged)),
            format_func=lambda i:f"{meta(flagged[i]['review'])} · {flagged[i]['question']} · {flagged[i]['result']}")
        case=flagged[item]
        st.text(case["review"]["original_review"])
        for name,row in [("Human",case["human"]),("AI",case["ai"])]:
            st.write(f"**{name}** · {answer(row)}")
            st.text((row or {}).get("evidence",""))
            if (row or {}).get("error"):
                st.caption(row["error"])
    candidates=[r for r in comparisons if r["ai"] and r["ai"]["processing_status"]=="AI classified" and r["ai"]["evidence"]]
    if candidates:
        i=st.selectbox("Adjudicate AI supporting evidence",range(len(candidates)),
            format_func=lambda j:f"{meta(candidates[j]['review'])} · {candidates[j]['question']}")
        chosen=candidates[i]
        st.text(chosen["review"]["original_review"])
        st.write(answer(chosen["ai"]))
        st.text(chosen["ai"]["evidence"])
        with st.form("six_evidence_adjudication"):
            verdict=st.radio("Does the evidence support the selected labels?",["Supports answer","Does not support answer"])
            if st.form_submit_button("Save evidence judgment"):
                save_adjudication(chosen["review"]["review_id"],chosen["question"],verdict)
                st.rerun()

def audit():
    st.subheader("Data Cleaning Audit")
    path=DATA/"cleaning_manifest.json"
    if not path.exists():
        st.info("Run python golden_data.py to generate the cleaning audit.")
        return
    report=json.loads(path.read_text(encoding="utf8"))
    reasons=report["exclusion_reasons"]
    metrics={"Raw reviews":report["raw"],"InstaHelp exclusions":reasons.get("InstaHelp or mixed InstaHelp",0),
        "Duplicate exclusions":reasons.get("Exact duplicate",0),
        "Irrelevant exclusions":reasons.get("Clearly irrelevant or partner-only",0),"Eligible":report["eligible"]}
    for col,(label,value) in zip(st.columns(5),metrics.items()):
        col.metric(label,value)
    rows=pd.DataFrame(load_csv(DATA/"cleaning_audit.csv"))
    st.write(f"**Manual flags** · {report['manual_review']}")
    flagged=rows[rows.exclusion_reason.ne("")|rows.manual_review.ne("")]
    st.dataframe(flagged,hide_index=True,width="stretch")
    if not flagged.empty:
        rid=st.selectbox("Inspect original feedback",flagged.review_id.tolist(),
                         format_func=lambda rid:flagged.set_index("review_id").loc[rid,"input_id"] or rid)
        record=next((row for row in load_csv(DATA/"review_inventory.csv") if row["review_id"]==rid),None)
        if record:
            st.text(record["original_review"])
    download(DATA/"cleaning_audit.csv","Download cleaning audit")

