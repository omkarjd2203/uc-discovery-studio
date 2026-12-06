"""Blind-safe dashboard for the versioned golden evaluation."""
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from golden_app import download, ratio
from golden_data import DATA, load_csv
from golden_schema import OPTIONS, QUESTIONS
from golden_review import human_labels
from project_evidence import OUTPUTS, export_evidence, record_event, utc_now
from cloud_runtime import cloud_mode, PUBLIC_DATA, PUBLIC_REPORTS

if cloud_mode():
    DATA,OUTPUTS=PUBLIC_DATA,PUBLIC_REPORTS

def pct(value):
    return f"{value:.1%}" if value is not None else "Insufficient evidence"

def evaluation_dashboard(public=False,allow_editor=False,on_intervention=None):
    st.subheader("Golden Dataset & AI Evaluation")
    if not public and len({row["review_id"] for row in human_labels()})!=20:
        st.info("Evaluation unlocks after all 20 human assessments are saved.")
        return
    target=DATA/"golden_evaluation_summary.json"
    if not target.exists():
        st.info("The model evaluation report is being prepared.")
        return
    summary=json.loads(target.read_text(encoding="utf8"))
    st.caption(f"{summary['evaluation_stage']} · {summary['model']} · {summary['prompt_version']}")
    values=[
        ("Human-reviewed records",summary["human_reviews"]),("Fully AI-classified records",summary["ai_reviews"]),
        ("Comparable assessments",f"{summary['comparable']}/{summary['planned']}"),
        ("Exact matches",summary["exact_matches"]),("Strict mismatches",summary["mismatches"]),
        ("Strict agreement",pct(summary["strict_agreement"])),
        ("Informative agreement",pct(summary["informative_agreement"])),
        ("Multi-label F1",pct(summary["multi_label_f1"])),
        ("Exact quote grounding",pct(summary["evidence_grounding_rate"])),
    ]
    for index in range(0,len(values),3):
        for column,(label,value) in zip(st.columns(3),values[index:index+3]):
            column.metric(label,value)
    st.caption(f"End-to-end confirmed matches: {pct(summary['end_to_end'])} of all {summary['planned']} assessments. "
               f"{summary['failed']} failed or partial outputs and {summary['pending']} pending.")
    st.caption("Exact quote grounding checks that each substantive label has an excerpt in the original. "
               "Semantic correctness requires review of how the excerpt supports the label.")
    left,right=st.columns(2)
    if summary["comparable"]:
        chart=pd.DataFrame({"Status":["Exact match","Partial match","Other mismatch"],
            "Assessments":[summary["exact_matches"],summary["partial_matches"],summary["mismatches"]-summary["partial_matches"]]})
        left.plotly_chart(px.pie(chart,names="Status",values="Assessments",hole=.55,title="Comparable assessments"),width="stretch")
    question_table=pd.DataFrame(summary["questions"])
    valid=question_table.dropna(subset=["agreement"])
    if not valid.empty:
        bar=px.bar(valid,x="agreement",y="question_id",orientation="h",title="Strict agreement by question",
                   hover_data=["exact_matches","ai_assessments"])
        bar.update_xaxes(tickformat=".0%",range=[0,1])
        right.plotly_chart(bar,width="stretch")
    question_table["agreement"]=question_table["agreement"].map(lambda x:pct(x) if pd.notna(x) else "Insufficient evidence")
    st.dataframe(question_table.drop(columns="question_id"),hide_index=True,width="stretch")
    st.subheader("Repeat behaviour confusion matrix")
    labels=OPTIONS["Q5"]
    confusion=pd.DataFrame(0,index=labels,columns=labels)
    for cell in summary["repeat_confusion"]:
        confusion.loc[cell["human"],cell["ai"]]=cell["count"]
    st.plotly_chart(px.imshow(confusion,text_auto=True,labels=dict(x="AI",y="Human",color="Assessments"),
                             color_continuous_scale="Blues"),width="stretch")
    rows=pd.DataFrame(load_csv(DATA/"golden_comparison.csv"))
    if rows.empty:
        return
    if "review_id" not in rows:
        rows=rows.assign(review_id=rows["input_id"])
    dimensions={(r["review_id"],r["question_id"]):json.loads(r["human_answer"] or "[]")
                for r in rows.to_dict("records")}
    status,q,service,repeat=st.columns(4)
    statuses=["All assessments","Exact match","Partial match","Mismatch","AI failed","AI partial","AI pending"]
    state=status.selectbox("Match status",statuses)
    question=q.selectbox("Question",["All",*QUESTIONS],format_func=lambda key:QUESTIONS.get(key,key))
    category=service.selectbox("Human service category",["All",*OPTIONS["Q1"]])
    behavior=repeat.selectbox("Human repeat behaviour",["All",*OPTIONS["Q5"]])
    selected=rows
    if state!="All assessments":
        selected=selected[selected.status.eq(state)]
    if question!="All":
        selected=selected[selected.question_id.eq(question)]
    if category!="All":
        selected=selected[selected.review_id.map(lambda rid:category in dimensions.get((rid,"Q1"),[]))]
    if behavior!="All":
        selected=selected[selected.review_id.map(lambda rid:behavior in dimensions.get((rid,"Q5"),[]))]
    st.write(f"**{len(selected)} of {len(rows)} assessments**")
    columns=["input_id","question_id","human_answer","ai_answer","status"]
    if not public:
        columns.extend(["human_evidence","ai_evidence"])
    st.dataframe(selected[columns],
                 hide_index=True,width="stretch")
    if not selected.empty:
        choices=selected.reset_index(drop=True)
        i=st.selectbox("Open original assessment",range(len(choices)),
            format_func=lambda i:f"{choices.iloc[i].input_id} · {choices.iloc[i].question_id} · {choices.iloc[i].status}")
        item=choices.iloc[i]
        if not public:
            st.text(item.original_review)
        st.caption(item.get("reason",item.get("error_category","")))
        if item.get("recommended_correction"):
            st.write(item["recommended_correction"])
        if allow_editor and not public:
            with st.form("golden_adjudication_editor"):
                disposition=st.selectbox("Adjudication",["Human answer confirmed","AI answer confirmed",
                    "Both interpretations reasonable","Insufficient evidence","Requires further review"])
                rationale=st.text_area("Reason for adjudication")
                if st.form_submit_button("Save adjudication"):
                    event=record_event("Golden assessment adjudication",("HUMAN","Adjudication"),
                        f"Reviewed {item.input_id} {item.question_id}.",subject=f"{item.input_id} {item.question_id}",
                        original_ai_output={"answer":item.ai_answer,"evidence":item.ai_evidence},
                        human_recommendation={"original_human_answer":item.human_answer,"verdict":disposition},
                        human_rationale=rationale,decision_status="Accepted",verification_status="Human Confirmed",
                        evidence_review_ids=item.input_id,occurred_at=utc_now(),
                        artifact_references="data/golden_comparison.csv")
                    export_evidence()
                    st.success(f"Adjudication {event} saved. The evaluation inputs remain unchanged.")
            if on_intervention:
                on_intervention(f"Classification comparison {item.input_id} {item.question_id}",
                    {"human":item.human_answer,"AI":item.ai_answer},f"eval_{item.input_id}_{item.question_id}",item.input_id)
    st.subheader("AI error analysis")
    counts=rows[rows.error_category.ne("")].error_category.value_counts()
    st.dataframe(counts.rename("Assessments"),width="stretch")
    if summary["mismatched_labels"]:
        st.dataframe(pd.DataFrame(summary["mismatched_labels"]).head(12),hide_index=True,width="stretch")
    st.caption("A disagreement can reflect incomplete evidence, ambiguity or a labelling difference. Review the original before treating it as an AI error.")
    for item in load_csv(DATA/"ai_correction_examples.csv"):
        with st.expander(f"{item['input_id']} · {item['question_id']} · {item['finding']}"):
            if not public:
                st.text(item["original_review"])
            st.write(f"**Human** · {item['human_answer']}" + ("" if public else f" · {item['human_evidence']}"))
            st.write(f"**AI** · {item['ai_answer']}" + ("" if public else f" · {item['ai_evidence']}"))
            st.write(item["interpretation"])
    initial=DATA/"golden_initial_evaluation_summary.json"
    if initial.exists():
        baseline=json.loads(initial.read_text(encoding="utf8"))
        st.caption(f"Initial independent strict agreement {pct(baseline['strict_agreement'])} on "
                   f"{baseline['comparable']} comparable fields. Any later run uses this same sample.")
        download(initial,"Download initial evaluation summary")
    audit=DATA/"canonical_manifest.json"
    if audit.exists():
        provenance=json.loads(audit.read_text(encoding="utf8"))
        versions=provenance["evaluation_versions"]
        st.subheader("Evaluation version history")
        st.dataframe(pd.DataFrame([{
            "Stage":row["evaluation_stage"],"Dataset":row["dataset_sha256"][:12],
            "Model":row["model"],"Prompt":row["prompt_version"],"Schema":row["schema_version"],
            "Exact matches":row["exact_matches"],"Denominator":row["comparable"],
            "Strict agreement":pct(row["strict_agreement"]),
        } for row in versions]),hide_index=True,width="stretch")
        if not any(row["strict_agreement"] is not None and round(row["strict_agreement"]*100)==85 for row in versions):
            st.info("Approximately 85% overall strict agreement could not be reproduced from the available compatible evaluations.")
        st.caption("Informative agreement, per-question agreement and quote linkage have separate denominators.")
        download(OUTPUTS/"DATA_AND_AI_AUDIT.md","Download data and AI audit")
    if public:
        for name in ("HUMAN_AI_COMPARISON.csv","GOLDEN_SET_EVALUATION.json","AI_CORRECTION_CASES.md"):
            download(OUTPUTS/name,f"Download {name}")
        return
    for name,label in [("golden_dataset.csv","Download frozen Golden Dataset"),("golden_comparison.csv","Download complete comparison"),
                       ("golden_evaluation_summary.json","Download evaluation summary"),("golden_ai_labels.csv","Download AI labels"),
                       ("golden_human_labels.csv","Download original human labels"),("ai_correction_examples.csv","Download correction examples")]:
        download(DATA/name,label)

