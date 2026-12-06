"""Interactive Urban Company research workspace."""
from collections import defaultdict
import html
import json
import math
import os
import re
from urllib.parse import urlparse

import pandas as pd
import plotly.express as px
import streamlit as st

from discovery import RQ, models
from discovery_reports import rank_opportunities, report_research
from discovery_v2 import language
from engine_chat import SUGGESTIONS, answer, hosted_model, persisted_index, relevance
from evaluation_dashboard import evaluation_dashboard
from golden_app import human_validation
from golden_data import DATA, load_csv
from golden_schema import ABSENCE, UNKNOWN
from project_evidence import (OUTPUTS, add_intervention, apply_revision, dataset_version, editor_authenticated, events,
    export_evidence, public_event, read_json, record_event, save_score, score_overrides, utc_now)
from retention_app import FILES, FINDINGS, read_corpus
from customer_research import add_signals, panel as customer_research_panel
from studio_audit import snapshot as audit_snapshot
from cloud_runtime import cloud_mode, has_evidence, load_snapshot, PUBLIC_DATA, PUBLIC_REPORTS

if cloud_mode():
    DATA,OUTPUTS=PUBLIC_DATA,PUBLIC_REPORTS

PAGES=["Overview","Customer Research","Customer Journey","Opportunities","Evidence Explorer","AI Validation","Evidence Log"]
FILTERS={"service_category":"Service","service_subcategory":"Subservice","city":"City","source":"Source",
    "rating":"Rating","language":"Language","satisfaction":"Satisfaction","repeat_behaviour":"Repeat behaviour",
    "customer_expectations":"Expectations","customer_pain_points":"Pain points","alternative_providers":"Alternatives","unmet_needs":"Unmet needs",
    "service_requirement_trigger":"Service trigger","decision_drivers":"Decision drivers","actual_observed":"Actual repeat behaviour",
    "future_observed":"Future intention","customer_journey_stage":"Journey stage","evidence_status":"Evidence status"}
JOURNEY=["Anchor booking completed","New household service requirement arises","Urban Company is considered",
    "Customer identifies the appropriate service","Customer confirms the booking","Professional completes the service",
    "Eligible repeat booking completed"]
STAGE_TAGS=[
    {"post-service","warranty","follow-up","refund","support"},{"need identification","future service requirement","equipment breakdown","preventive"},
    {"provider consideration","local vendor","professional continuity"},{"service discovery","service selection","service selection confusion"},
    {"booking","slot selection","price evaluation"},{"service delivery","incomplete work","late arrival","quality"},
    {"repeat booking","reported repeat"},
]
OUTCOMES=["Confidence in completed service","Recognise and express the next service need","Consider Urban Company for the next need",
          "Find a suitable service","Confirm a suitable booking","Complete the service as promised","Complete an eligible follow-on booking"]
GUARDRAILS=["Customer satisfaction","Cancellation rate","Redo and warranty rate","Refund rate","Notification opt-out rate",
            "Eligible repeat completion","Contribution or average order value"]
PUBLIC_QUOTES={
    "UC-0125":("She is really very good. Definitely I will call her again",),
    "UC-0552":("some charges are high.",),
    "UC-0363":("slot is not visible before paying booking fee",),
    "UC-0115":("worst company no support",),
    "UC-0109":("The prices and the service everything is good.", "you get an unhelpful AI bot"),
    "UC-0677":("There are hidden cost.",),
}
CSS="""
<style>
.stApp{background:#F7F8FA;color:#142033}
[data-testid=stMainBlockContainer]{max-width:1350px;padding:2.25rem 3rem 5rem}
[data-testid=stHeader]{background:transparent}
[data-testid=stMetric]{background:#FFFFFF;border:1px solid #E2E8F0;border-radius:12px;padding:14px 18px}
[data-testid=stVerticalBlockBorderWrapper]{border-radius:16px;background:#fff}
[data-testid=stBaseButton-primary],[data-testid=stBaseButton-primaryFormSubmit]{background:#2563EB;border-color:#2563EB}
[data-testid=stButtonGroup] button[aria-selected=true],[data-testid=stButtonGroup] button[aria-pressed=true]{
 color:#1b5592;background:#eaf2ff;border-color:#7ca4d2}
h1,h2,h3{color:#152843;letter-spacing:-.027em}
.mast{padding:.6rem 0 1rem;margin-bottom:.4rem;border-bottom:1px solid #dce6f2;font-weight:800;color:#153b68;font-size:1.15rem}
.hero{background:#FFFFFF;border:1px solid #E2E8F0;border-radius:15px;padding:1.8rem 2.4rem;margin:.8rem 0}
.hero h1{font-size:clamp(2rem,5vw,3.25rem);margin:0;padding:0;max-width:780px;color:#142b4b}
.hero p{max-width:800px;color:#64748B;font-size:1.04rem;margin:1rem 0 0;line-height:1.55}
.eyebrow{font-size:.76rem;letter-spacing:.13em;text-transform:uppercase;color:#255da7;font-weight:750;margin-bottom:.6rem}
.badge{display:inline-block;background:#eef4fd;color:#285380;padding:4px 9px;border-radius:30px;margin-right:5px;font-size:.8rem}
.badge.good{background:#e9f7ef;color:#15803D}.badge.bad{background:#fff1ef;color:#DC2626}
.caption-quote{color:#223b55;line-height:1.55;white-space:pre-wrap}
@media(max-width:820px){[data-testid=stMainBlockContainer]{padding:1.3rem 1rem 3rem}
[data-testid=stHorizontalBlock]{flex-wrap:wrap}[data-testid=stColumn]{min-width:155px}
.hero{padding:1.35rem}.hero p{font-size:.96rem}}
</style>
"""

def remote():
    return cloud_mode() or os.getenv("UC_PUBLIC","").lower() in {"1","true","yes"}

def editor():
    return not remote() and st.session_state.get("uc_editor",False)

def activate(page,record_id=None,question=None,opportunity_id=None,research_area=None):
    st.session_state.platform_nav=page
    if record_id:
        st.session_state.open_review=record_id
    if question:
        st.session_state.queued_question=question
    if opportunity_id:
        st.session_state.platform_opportunity=opportunity_id
    if research_area:
        st.session_state.customer_research_area=research_area
        st.session_state.open_research_area=research_area

def chip(question,key):
    st.button(question,key=key,on_click=lambda:st.session_state.update(queued_question=question))

@st.cache_resource
def index_for(versions):
    records,_=read_corpus(versions)
    return persisted_index(records)

@st.cache_data(ttl=30)
def active_audit():
    return audit_snapshot()

@st.cache_data
def research_snapshot(versions):
    if cloud_mode():
        return load_snapshot()
    records,grouped=read_corpus(versions)
    enriched={rid:(record,dict(fields,language={language(record["original_review"])})) for rid,(record,fields) in records.items()}
    return add_signals(enriched,grouped)

@st.cache_data(ttl=90)
def available_models():
    return models()

def quote_for(review,quote=None):
    original=review["original_review"]
    if not remote():
        return original if quote is None else (quote if quote in original else "")
    approved=[value for value in PUBLIC_QUOTES.get(review["input_id"],()) if value in original]
    if quote is None:
        return "\n".join(approved)
    return next((value for value in approved if value in quote),"")

def public_corpus(records,grouped):
    if not remote() or cloud_mode():
        return records,grouped
    # Public statistics use the controlled/rules values, while open quotes are explicitly approved excerpts.
    permitted={rid:[r for r in rows if r["method"]=="Rules baseline" or r["claim"]=="Six-question field"]
               for rid,rows in grouped.items()}
    clean={}
    for rid,(original,fields) in records.items():
        supported=defaultdict(set)
        for row in permitted.get(rid,[]):
            supported[row["field"]].add(row["label"])
        for field in ("source","rating","language"):
            supported[field]=fields.get(field,{UNKNOWN})
        supported["evidence_status"]={r["claim"] for r in permitted.get(rid,[]) if r["evidence"]} or {UNKNOWN}
        clean[rid]=(original,dict(supported))
    return clean,permitted

def filter_corpus(records):
    state=st.session_state.get("applied_platform_filters",{})
    clear_clicked=False
    with st.expander("Filter reviews",expanded=False):
        with st.form("shared_platform_filters"):
            draft={}
            for i,(field,label) in enumerate(FILTERS.items()):
                if i%4==0:
                    columns=st.columns(4)
                choices={item for _,vals in records.values() for item in vals.get(field,{UNKNOWN})}
                draft[field]=columns[i%4].multiselect(label,sorted(choices|{UNKNOWN}),
                    default=[value for value in state.get(field,[]) if value in choices|{UNKNOWN}],key=f"platform_{field}")
            left,right=st.columns(2)
            from datetime import date
            first=left.date_input("Date from",value=date.fromisoformat(state["date_from"]) if state.get("date_from") else None,
                                  key="platform_date_from")
            last=right.date_input("Date to",value=date.fromisoformat(state["date_to"]) if state.get("date_to") else None,
                                  key="platform_date_to")
            apply=st.form_submit_button("Apply Filters",type="primary")
            clear_clicked=st.form_submit_button("Clear All Filters")
        if apply:
            if first and last and first>last:
                st.error("The end date must be on or after the start date.")
            else:
                state={**{key:value for key,value in draft.items() if value},
                      "date_from":first.isoformat() if first else "","date_to":last.isoformat() if last else ""}
                st.session_state.applied_platform_filters=state
    if clear_clicked:
        st.session_state.applied_platform_filters={}
        for name in [*FILTERS,"date_from","date_to"]:
            st.session_state.pop(f"platform_{name}",None)
        st.rerun()
    using={f:values for f,values in state.items() if f in FILTERS}
    first,last=state.get("date_from"),state.get("date_to")
    active=dict(using)
    if first:
        active["Date from"]=first
    if last:
        active["Date to"]=last
    selected={rid:(r,v) for rid,(r,v) in records.items() if
              all(not values or set(values)&v.get(field,{UNKNOWN}) for field,values in using.items()) and
              (not first or r["feedback_date"]>=first) and
              (not last or r["feedback_date"] and r["feedback_date"]<=last)}
    return selected,active

def intervention(subject,original,key,evidence=""):
    if not editor():
        return
    with st.expander("Record Human Intervention"):
        st.text(str(original))
        with st.form(f"intervention_{key}"):
            decision=st.selectbox("Decision",["Accepted","Modified","Rejected"])
            recommendation=st.text_area("Recommended change")
            rationale=st.text_area("Rationale")
            ids=st.text_input("Supporting review IDs",value=evidence)
            submitted=st.form_submit_button("Save Intervention")
        if submitted:
            try:
                event=add_intervention(subject,original,decision,recommendation,rationale,ids)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.session_state[f"saved_{key}"]=event
                export_evidence()
                st.success(f"Intervention {event} saved.")
        saved=st.session_state.get(f"saved_{key}")
        if saved and any(r["event_id"]==saved and r["decision_status"]=="Modified" for r in events()):
            if st.button("Apply Correction",key=f"apply_{key}"):
                revision=apply_revision(saved)
                export_evidence()
                st.success(f"Revision {revision} created. The original is preserved.")

def cite(record,quote,key):
    shown=quote_for(record,quote)
    if shown:
        st.text(shown)
    st.button(f"Open {record['input_id'] or record['review_id']}",key=key,
              on_click=activate,args=("Evidence Explorer",record["review_id"]))

def search_chat(selected,grouped,index,active):
    history=st.session_state.setdefault("engine_conversation",[])
    with st.form("engine_chat_submit",clear_on_submit=True):
        field,button=st.columns([6,1],vertical_alignment="bottom")
        question=field.text_input("Ask the Engine",placeholder="Ask anything about Urban Company customer behaviour...")
        submitted=button.form_submit_button("Ask",type="primary",width="stretch")
        local=st.checkbox("Local model-assisted ordering",value=False) if not remote() else cloud_mode() and bool(hosted_model())
    queued=st.session_state.pop("queued_question",None)
    request=(question if submitted else queued) or ""
    if request.strip():
        result=answer(request.strip(),selected,grouped,index,FINDINGS,
                      previous=history[-1]["response"] if history else None,local=local)
        history.append(dict(question=request.strip(),response=result,filters=active))
        if not remote():
            record_event("Chatbot answer",("AI" if result["mode"].startswith("Local") else "SYSTEM","Research query"),
                "Completed a scoped research answer with verified corpus counts.",subject=result["intent"],
                original_ai_output=result["facts"],evidence_review_ids=",".join(r["review_id"] for r in result["evidence"]),
                decision_status="Implemented",artifact_references="engine_chat.py",occurred_at=utc_now())
    if not history:
        st.caption("Dataset query and semantic retrieval. "+("Hosted AI configured. Verified dataset facts are used."
            if cloud_mode() and hosted_model() else "Public preview uses the deterministic response mode." if remote()
            else "Optional local model ordering preserves calculated facts and citations."))
        if not remote():
            installed=available_models()
            st.caption("Local Ollama models available · "+", ".join(installed) if installed else
                       "Local inference unavailable. Dataset-query mode is active.")
        return
    clear,download=st.columns([1,2])
    def new_chat():
        st.session_state.engine_conversation=[]
    clear.button("New Chat",on_click=new_chat)
    safe_history=history if not remote() else [{"question":turn["question"],"answer":turn["response"]["answer"],
        "facts":turn["response"]["facts"],"evidence_review_ids":[r["review_id"] for r in turn["response"]["evidence"]]} for turn in history]
    download.download_button("Download conversation",json.dumps(safe_history,ensure_ascii=False,indent=2),
                             "engine_conversation.json","application/json")
    for i,turn in enumerate(history[-12:]):
        item=turn["response"]
        with st.container(border=True):
            st.text(turn["question"])
            st.markdown(f"**{item['answer']}**")
            for fact in item["facts"]:
                st.write(f"• {fact}")
            st.caption(f"{item['mode']} · {item['searched']} searched · {item['matched']} matched · {len(item['evidence'])} evidence records")
            fingerprint=read_json(DATA/"canonical_manifest.json").get("dataset_hash","") if cloud_mode() else dataset_version()
            st.caption(f"Dataset {fingerprint[:12]} · Filters {turn['filters']|item['query_filters'] or 'None'}")
            if item.get("report")=="accuracy":
                st.button("Open AI Validation",key=f"chat_accuracy_{i}",on_click=activate,args=("AI Validation",))
            with st.expander("View Supporting Reviews"):
                for j,ref in enumerate(item["evidence"]):
                    if ref["record_id"] in selected:
                        cite(selected[ref["record_id"]][0],ref["quote"],f"chat_cite_{i}_{j}")
                    else:
                        st.caption(ref["review_id"])
            st.write(f"**Product implication** · {item['implication']}")
            st.caption(item["limitation"])
            safe_answer=dict(question=turn["question"],answer=item["answer"],facts=item["facts"],
                             matching_reviews=item["matched"],scope=item["searched"],
                             filters=turn["filters"]|item["query_filters"],
                             evidence=item["evidence"] if not remote() else
                             [{"review_id":r["review_id"],"source":r["source"]} for r in item["evidence"]])
            st.download_button("Download Answer",json.dumps(safe_answer,indent=2,ensure_ascii=False),
                               "discovery_answer.json","application/json",key=f"download_answer_{i}")
            if i==len(history[-12:])-1:
                for j,prompt in enumerate(item["followups"]):
                    chip(prompt,f"chat_follow_{j}")
                intervention("Chatbot response",item["facts"],f"chat_{i}",",".join(r["review_id"] for r in item["evidence"]))

def label_line(values):
    return " · ".join(sorted(values or {UNKNOWN}))

def review_card(record,fields,rows,key):
    rid=record["review_id"]
    with st.container(border=True):
        st.markdown(f"**{record['input_id'] or rid}** · {record['source']}")
        sat=label_line(fields.get("satisfaction"))
        badges=[(f"{record['rating']} ★","") if record["rating"] not in {"","nan"} else ("Unrated",""),
                (label_line(fields.get("language")),""),(sat,"good" if sat=="Satisfied" else "bad" if sat=="Dissatisfied" else "")]
        st.markdown("".join(f'<span class="badge {style}">{html.escape(value)}</span>' for value,style in badges),unsafe_allow_html=True)
        st.caption(" · ".join(filter(None,[record["feedback_date"],label_line(fields.get("service_category")),
            label_line(fields.get("service_subcategory")),label_line(fields.get("city"))])))
        visible=quote_for(record)
        st.text(visible or "Original review is available in the private workspace. Public preview shows approved excerpts.")
        if record["evidence_type"]=="Public conversation":
            st.caption("Conversation summary")
        if (not remote() or cloud_mode()) and urlparse(record["source_url"]).scheme in {"http","https"}:
            st.link_button("Open collection source" if cloud_mode() else "Open source",record["source_url"])
        for name in ("repeat_behaviour","customer_expectations","customer_pain_points","alternative_providers"):
            value=fields.get(name,set())
            if value and not value.issubset(ABSENCE):
                st.write(f"**{name.replace('_',' ').capitalize()}** · {label_line(value)}")
        with st.expander("Classification evidence"):
            for item in rows:
                if item["label"] in ABSENCE or not item["evidence"]:
                    continue
                st.write(f"**{item['label']}** · {item['method']} · {item['claim']}")
                excerpt=quote_for(record,item["evidence"])
                if excerpt:
                    st.text(excerpt)
            if visible:
                st.caption("Copy review evidence")
                st.code(visible,language=None)
        if record["input_id"]:
            st.button("Ask AI about this review",key=f"ask_{key}",on_click=lambda:st.session_state.update(
                queued_question=f"What evidence is supported in review {record['input_id']}?"))
        intervention(f"Review classification {record['input_id']}",[r["label"] for r in rows],key,record["input_id"])

def voice(records,selected,grouped,index):
    pinned=st.session_state.get("open_review")
    if pinned in records:
        st.subheader("Supporting review")
        st.button("Close supporting review",on_click=lambda:st.session_state.pop("open_review",None))
        review_card(*records[pinned],grouped.get(pinned,[]),f"pinned_{pinned}")
    st.subheader("Customer Voice")
    a,b,c=st.columns([3,1,1])
    query=a.text_input("Search original reviews and IDs",placeholder="Search gas refill, same professional, or an ID")
    mode=b.selectbox("Search mode",["Keyword","Semantic"])
    order=c.selectbox("Sort",["Relevance","Newest","Highest rating","Lowest rating"])
    keys=list(selected)
    if query.strip():
        if mode=="Keyword":
            query_words=query.casefold().split()
            keys=[rid for rid in selected if all(word in (selected[rid][0]["input_id"]+" "+
                  quote_for(selected[rid][0])).casefold() for word in query_words)]
        else:
            keys=relevance(query,index,set(selected))
    if order=="Newest":
        keys.sort(key=lambda rid:selected[rid][0]["feedback_date"],reverse=True)
    if order in {"Highest rating","Lowest rating"}:
        def rank(rid):
            value=selected[rid][0]["rating"]
            return (value in {"","nan"},(-1 if order=="Highest rating" else 1)*float(value)
                    if value not in {"","nan"} else 0)
        keys.sort(key=rank)
    st.caption(f"{len(keys)} matching reviews")
    if not keys:
        st.info("Insufficient Evidence in the selected scope.")
        return
    page=st.number_input("Page",min_value=1,max_value=max(1,math.ceil(len(keys)/9)),step=1)
    cols=st.columns(3)
    for i,rid in enumerate(keys[(page-1)*9:page*9]):
        with cols[i%3]:
            review_card(*selected[rid],grouped.get(rid,[]),f"feed_{rid}")
    data=[dict(review_id=selected[rid][0]["input_id"],source=selected[rid][0]["source"],excerpt=quote_for(selected[rid][0])) for rid in keys]
    st.download_button("Download filtered evidence",pd.DataFrame(data).to_csv(index=False),"customer_voice.csv")

def ranked_evidence(records,rows,fields):
    groups=defaultdict(dict)
    for row in rows:
        if row["field"] in fields and has_evidence(row) and row["label"] not in ABSENCE:
            groups[row["label"]].setdefault(row["review_id"],row)
    return sorted(groups.items(),key=lambda item:(-len(item[1]),item[0]))

def mini_evidence(title,items,records,key):
    st.subheader(title)
    if not items:
        st.info("Insufficient Evidence")
    for i,(label,items_by_id) in enumerate(items[:3]):
        with st.expander(f"{label} · {len(items_by_id)} reviews"):
            for j,(rid,row) in enumerate(list(items_by_id.items())[:3]):
                cite(records[rid][0],row["evidence"],f"mini_{key}_{i}_{j}")

def overview(records,rows,results,opps):
    cleaning=read_json(DATA/"cleaning_manifest.json")
    score=read_json(DATA/"golden_evaluation_summary.json")
    manifest=read_json(DATA/"canonical_manifest.json")
    count=sum(r.get("ai_status")=="Success" for r,_ in records.values())
    contributions=read_json(OUTPUTS/"AI_EVIDENCE_LOG.json") or []
    people=sum(row["actor_type"]=="HUMAN" for row in contributions)
    metrics=[("Raw customer reviews",cleaning.get("raw",0)),("Eligible in scope",len(records)),
        ("AI-classified in scope",f"{count}/{len(records)}"),("Sources in scope",len({r["source"] for r,_ in records.values()})),
        ("Golden Dataset",cleaning.get("golden_count",0)),("Human assessments",score.get("human_assessments",0)),
        ("Human–AI agreement",f"{score['strict_agreement']:.1%}" if score.get("strict_agreement") is not None else "Pending"),
        ("Evidence-supported opportunities",len(opps)),("Recorded human contributions",people)]
    for index in range(0,len(metrics),4):
        for col,(label,value) in zip(st.columns(4),metrics[index:index+4]):
            col.metric(label,value)
    if score.get("comparable"):
        st.caption(f"Agreement · {score['exact_matches']}/{score['comparable']} comparable exact matches = "
                   f"{score['strict_agreement']:.1%} · {score['evaluation_stage']} · {manifest.get('evaluation_version','unversioned')}")
    st.subheader("Research signals with the most supporting reviews")
    for i,item in enumerate([r for r in sorted(results,key=lambda r:-r["supporting_reviews"]) if r["supporting_reviews"]][:5]):
        with st.expander(f"{item['question_id']} · {item['supporting_reviews']} supported reviews"):
            st.write(item["finding"])
            st.caption(f"{item['supporting_reviews']}/{item['denominator']} · {item['share']:.1%} · {item['evidence_strength']}")
            st.write(item["business_relevance"])
            refs={record["input_id"] or rid:record for rid,(record,_) in records.items()}
            for j,evidence in enumerate(item["quotes"]):
                if evidence["review_id"] in refs:
                    cite(refs[evidence["review_id"]],evidence["quote"],f"overview_finding_{i}_{j}")
            first=next((refs[review_id]["review_id"] for review_id in item["review_ids"] if review_id in refs),None)
            if first:
                st.button("View Evidence",key=f"overview_research_{i}",on_click=activate,args=("Evidence Explorer",first))
    panels=st.columns(4)
    for col,title,fields,key,lens in [(panels[0],"Expectations and motivations",{"customer_expectations","post_service_expectations"},"expect","Expectations & needs"),
        (panels[1],"Explicit repeat barriers",{"explicit_retention_barriers"},"repeat","Return drivers & barriers"),
        (panels[2],"Alternative providers",{"alternative_providers"},"alt","Alternatives & off-app"),
        (panels[3],"Recurring unmet needs",{"unmet_needs"},"needs","Unmet needs")]:
        with col:
            items=ranked_evidence(records,rows,fields)
            mini_evidence(title,[(label,group) for label,group in items if len(group)>=2 or key in {"expect","repeat"}],records,key)
            st.button("Open analysis",key=f"overview_lens_{key}",on_click=activate,args=("Customer Research",None,None,None,lens))
    st.subheader("Leading opportunity hypotheses")
    for col,item in zip(st.columns(3),opps[:3]):
        with col.container(border=True):
            st.write(f"**{item['opportunity']}**")
            st.caption(f"{item['supporting_reviews']}/{item['denominator']} reviews · {item['score']}/81")
            st.write(item["problem"])
            st.caption(f"{item['segment']} · Confidence {item['confidence']}/3")
            st.write(item["product_outcome"])
            st.button("View Opportunity",key=f"overview_op_{item['opportunity_id']}",
                      on_click=activate,args=("Opportunities",None,None,item["opportunity_id"]))
    st.info("Public reviews cannot establish the actual 90-day repeat rate. Timing and customer context are sparse. "
            "Additional AI-only fields and proposed product outcomes remain unvalidated.")
    intervention("Research summary",[r["finding"] for r in results],"research_summary")

def journey(records,rows):
    st.subheader("Customer Journey")
    st.write("**Business metric** · Customers completing another qualifying booking within 90 days ÷ eligible anchor customers.")
    st.caption("Exclude InstaHelp, redos, warranty claims and refunded bookings from the qualifying numerator.")
    stage=st.radio("Journey stage",range(len(JOURNEY)),format_func=lambda i:JOURNEY[i],horizontal=True)
    stage_evidence=[r for r in rows if (r["field"] in {"customer_journey_stage","customer_pain_points",
        "service_requirement_trigger","post_service_expectations"} and any(tag in r["label"].casefold() for tag in STAGE_TAGS[stage])) or
         (stage==6 and r["field"]=="actual_repeat_booking" and re.search(r"complet",r["evidence"],re.I))]
    unique={r["review_id"] for r in stage_evidence}
    st.metric("Reviews with supporting stage evidence",len(unique))
    st.caption(f"{len(unique)} of {len(records)} in scope. These counts describe evidence coverage.")
    st.write(f"**Product outcome** · {OUTCOMES[stage]}")
    linked=[r for r in rows if r["review_id"] in unique]
    for title,fields,key in [
        ("Motivation and expectation",{"service_requirement_trigger","customer_expectations","post_service_expectations"},"need"),
        ("Observed behaviour",{"actual_observed","future_observed","alternative_action"},"behaviour"),
        ("Observed friction",{"customer_pain_points","customer_journey_stage"},"friction"),
        ("Existing workaround",{"existing_workarounds","off_app_behaviour"},"workaround")]:
        mini_evidence(title,ranked_evidence(records,linked,fields),records,f"journey_{stage}_{key}")
    with st.expander("Journey stage versus reported friction"):
        pain=ranked_evidence(records,rows,{"customer_pain_points"})[:7]
        if pain:
            stage_members=[{r["review_id"] for r in rows if r["field"]=="customer_journey_stage" and
                any(tag in r["label"].casefold() for tag in tags)} for tags in STAGE_TAGS]
            grid=pd.DataFrame([[len(set(mapping)&ids) for _,mapping in pain] for ids in stage_members],
                              index=JOURNEY,columns=[label for label,_ in pain])
            st.plotly_chart(px.imshow(grid,text_auto=True,color_continuous_scale="Blues",
                labels={"color":"Distinct reviews"}),width="stretch")
        else:
            st.info("Insufficient Evidence.")
        st.caption("Counts show review co-occurrence within each stage. They do not measure conversions or drop-offs.")
    related=[item for item in rank_opportunities(records,rows) if set(item["evidence"])&unique]
    for item in related[:3]:
        st.caption(f"{item['opportunity']} · product controllability {item['controllability']}/3")
        st.button(f"View opportunity · {item['opportunity']}",key=f"journey_op_{stage}_{item['opportunity_id']}",
                  on_click=activate,args=("Opportunities",None,None,item["opportunity_id"]))
    from behaviour_v2 import behaviour
    windows=defaultdict(set)
    window_names=["Days 1–30","Days 31–60","Days 61–90","Beyond 90 days"]
    for row in rows:
        if row["field"] in {"repeat_behaviour","time_between_bookings","actual_repeat_booking"} and row["evidence"]:
            for band in behaviour(row["evidence"]).get("actual_repeat_time_window",()):
                windows[band.replace("-", "–")].add(row["review_id"])
    known=set().union(*windows.values())
    with st.expander("Observed 90-day timing",expanded=True):
        for col,(name,n) in zip(st.columns(5),[(name,len(windows[name])) for name in window_names]+[("Timing unknown",len(records)-len(known))]):
            col.metric(name,n)
        st.caption("Timing requires evidence of elapsed time between a completed anchor and a completed repeat. Posting dates and service frequency are excluded.")

def findings_view(records,reports):
    st.subheader("Research Findings")
    by_input={r["input_id"] or rid:r for rid,(r,_) in records.items()}
    for item in reports:
        key=item["question_id"]
        with st.container(border=True):
            st.caption(key)
            st.markdown(f"### {RQ[key]}")
            st.write(item["finding"])
            st.caption(f"{item['supporting_reviews']}/{item['denominator']} reviews · {item['share']:.1%} · {item['evidence_strength']}")
            with st.expander("Supporting evidence and limitations"):
                for i,ref in enumerate(item["quotes"]):
                    if ref["review_id"] in by_input:
                        cite(by_input[ref["review_id"]],ref["quote"],f"finding_{key}_{i}")
                for title in ("contradictory_evidence","business_relevance","limit","primary_research"):
                    st.write(f"**{title.replace('_',' ').capitalize()}** · {item[title]}")
                ids={rid for rid,(r,_) in records.items() if (r["input_id"] or rid) in item["review_ids"]}
                categories=defaultdict(int)
                for rid in ids:
                    for label in records[rid][1].get("service_category",{UNKNOWN}):
                        categories[label]+=1
                if categories:
                    st.write("**Evidence by category** · "+" · ".join(f"{k} {v}" for k,v in sorted(categories.items())))
                st.caption("Interview prompt: What happened when you next needed this service, and what did you do?")
            st.button("Ask Follow-up",key=f"ask_follow_{key}",on_click=lambda key=key:
                      st.session_state.update(queued_question=RQ[key]))
            intervention(key,item["finding"],f"finding_{key}",",".join(item["review_ids"][:5]))

def opportunities(records,items):
    st.subheader("Opportunities")
    if not items:
        st.info("Insufficient Evidence for recurring opportunities.")
        return
    saved={} if remote() else score_overrides()
    decisions=events() if not remote() else read_json(OUTPUTS/"AI_EVIDENCE_LOG.json")
    revisions={}
    for event in decisions or []:
        if event["activity_type"]=="Applied revision" and event["subject"].startswith("opportunity:") and isinstance(event["revised_output"],dict):
            revisions[event["subject"].split(":",1)[1]]=event["revised_output"]
    computed=[]
    for rank,item in enumerate(items,1):
        override=saved.get(item["opportunity_id"])
        score=math.prod(override["human_recommendation"]) if override and override["decision_status"]!="Rejected" else None
        computed.append(dict(Rank=rank,Opportunity=item["opportunity"],Segment=item["segment"],Reviews=item["supporting_reviews"],
                       Reach=item["reach"],Impact=item["impact"],Confidence=item["confidence"],
                       Controllability=item["controllability"],Evidence_score=item["score"],Human_score=score,
                       Decision=override["decision_status"] if override else "Pending Review"))
    st.dataframe(pd.DataFrame(computed),hide_index=True,width="stretch")
    approved=pd.DataFrame([r for r in computed if r["Human_score"] is not None])
    if not approved.empty:
        st.write("**Human-adjusted ranking**")
        columns=["Opportunity","Human_score","Evidence_score","Decision"]
        st.dataframe(approved.sort_values(["Human_score","Evidence_score"],ascending=False)[columns],
                     hide_index=True,width="stretch")
    st.caption("Evidence and human scores use Reach × Impact × Confidence × Product Controllability. Review reach is a proxy.")
    for col,item in zip(st.columns(3),items[:3]):
        with col.container(border=True):
            st.write(f"**{item['opportunity']}**")
            st.caption(f"{item['supporting_reviews']} of {item['denominator']} reviews · {item['share']:.1%} · {item['score']}/81")
            st.write(item["problem"])
            st.caption(f"{item['segment']} · {item['journey_stage']} · confidence {item['confidence']}/3")
            st.write(item["product_outcome"])
    with st.expander("Compare opportunities and inspect the impact matrix"):
        keys={item["opportunity_id"]:item for item in items}
        chosen=st.multiselect("Compare up to three opportunities",list(keys),
            format_func=lambda key:keys[key]["opportunity"],max_selections=3)
        for col,key in zip(st.columns(3),chosen):
            with col:
                candidate=keys[key]
                st.write(f"**{candidate['opportunity']}**")
                st.caption(f"{candidate['score']}/81 · {candidate['supporting_reviews']} reviews")
                st.write(candidate["product_outcome"])
                st.write(candidate["impact_reason"])
        plot=pd.DataFrame(computed)
        st.plotly_chart(px.scatter(plot,x="Controllability",y="Impact",size="Reviews",hover_name="Opportunity",
                                   labels={"Impact":"Estimated impact","Controllability":"Product controllability"},
                                   range_x=[.6,3.4],range_y=[.6,3.4]),width="stretch")
    lookup={item["opportunity_id"]:item for item in items}
    if st.session_state.get("platform_opportunity") not in lookup:
        st.session_state.platform_opportunity=items[0]["opportunity_id"]
    selected_key=st.selectbox("Select opportunity evidence",list(lookup),format_func=lambda key:lookup[key]["opportunity"],
                              key="platform_opportunity")
    item=lookup[selected_key]
    selection=list(lookup).index(selected_key)
    human_revision=revisions.get(selected_key)
    if human_revision:
        st.markdown("**Applied human research revision**")
        for key,value in human_revision.items():
            st.write(f"**{key.capitalize()}** · {value}")
        st.caption("The original evidence-derived opportunity is preserved below.")
    for field in ("problem","segment","journey_stage","customer_need","workaround","hypothesis","product_outcome","dependencies","primary_research"):
        st.write(f"**{field.replace('_',' ').capitalize()}** · {item[field]}")
    st.write(f"**Customer scenario** · Reviewers in {item['segment']} report friction around the {item['journey_stage'].lower()} stage.")
    st.write(f"**Contradictory evidence** · {item['contradictory']}")
    st.write(f"**Potential impact on repeat** · {item['impact_hypothesis']}")
    st.write(f"**Suggested experiment direction** · Measure {item['product_outcome'].rstrip('.').lower()} in a pilot "
             "and link the result to qualifying follow-on bookings.")
    with st.expander("View Evidence",expanded=True):
        for i,(rid,row) in enumerate(item["evidence"].items()):
            cite(records[rid][0],row["evidence"],f"op_cite_{i}")
    with st.expander("Scoring breakdown"):
        for field in ("reach","impact","confidence","controllability"):
            st.write(f"**{field.capitalize()} {item[field]}/3** · {item[field+'_reason']}")
    chip(f"What evidence supports the {item['opportunity']} opportunity?",f"ask_op_{selection}")
    if editor():
        with st.expander("Edit opportunity or record a research decision"):
            with st.form(f"opportunity_research_{selection}"):
                title=st.text_input("Revised title",value=(human_revision or {}).get("title",item["opportunity"]))
                segment=st.text_input("Revised target segment",value=(human_revision or {}).get("segment",item["segment"]))
                problem=st.text_area("Revised problem statement",value=(human_revision or {}).get("problem",item["problem"]))
                hypothesis=st.text_area("Revised root-cause hypothesis",value=(human_revision or {}).get("hypothesis",item["hypothesis"]))
                note=st.text_area("Rationale for the revision or decision")
                revise=st.form_submit_button("Save and apply a versioned revision")
                further=st.form_submit_button("Mark for further research")
                preferred=st.form_submit_button("Select preferred opportunity")
            if revise or further or preferred:
                if not note.strip():
                    st.error("Provide a rationale for the opportunity decision.")
                else:
                    subject=f"opportunity:{selected_key}"
                    if revise:
                        original={"title":item["opportunity"],**{key:item[key] for key in ("segment","problem","hypothesis")}}
                        revision=add_intervention(subject,original,"Modified",
                            dict(title=title,segment=segment,problem=problem,hypothesis=hypothesis),note,
                            ",".join(item["review_ids"][:5]))
                        apply_revision(revision)
                    else:
                        record_event("Opportunity preference" if preferred else "Research needed",("HUMAN","Opportunity"),
                            "Saved an opportunity decision.",subject=subject,original_ai_output=item["opportunity"],
                            human_rationale=note,decision_status="Accepted" if preferred else "Pending Review",
                            verification_status="Human Confirmed",occurred_at=utc_now())
                    export_evidence()
                    st.rerun()
        with st.form(f"opportunity_score_{selection}"):
            decisions=st.radio("Product decision",["Accepted","Modified","Rejected"],horizontal=True)
            score_fields=("reach","impact","confidence","controllability")
            scores=[col.select_slider(f.capitalize(),[1,2,3],value=item[f]) for col,f in zip(st.columns(4),score_fields)]
            rationale=st.text_area("Rationale for this decision")
            submitted=st.form_submit_button("Save Opportunity Decision")
        if submitted:
            try:
                save_score(item["opportunity_id"],{f:item[f] for f in score_fields},scores,decisions,rationale)
            except ValueError as exc:
                st.error(str(exc))
            else:
                export_evidence()
                st.rerun()
    intervention(item["opportunity"],item["problem"],f"opp_{selection}",",".join(item["review_ids"][:5]))

def evidence_log():
    st.subheader("Evidence Log")
    saved=events() if not remote() else read_json(OUTPUTS/"AI_EVIDENCE_LOG.json")
    if not saved:
        st.info("The Evidence Log export is unavailable.")
        return
    evaluation=read_json(DATA/"golden_evaluation_summary.json")
    metrics=[("AI activities",sum(r["actor_type"]=="AI" for r in saved)),
        ("Human contributions",sum(r["actor_type"]=="HUMAN" for r in saved)),
        ("Human-validated reviews",evaluation.get("human_reviews",0)),
        ("Manual assessments",evaluation.get("human_assessments",0)),
        ("Human interventions",sum(r["activity_type"]=="Human intervention" for r in saved)),
        ("Applied revisions",sum(r["activity_type"]=="Applied revision" for r in saved)),
        ("Accepted recommendations",sum(r["activity_type"] in {"Human intervention","Opportunity score decision"} and r["decision_status"]=="Accepted" for r in saved)),
        ("Modified or rejected",sum(r["activity_type"] in {"Human intervention","Opportunity score decision"} and r["decision_status"] in {"Modified","Rejected"} for r in saved))]
    for i in range(0,len(metrics),4):
        for col,(name,value) in zip(st.columns(4),metrics[i:i+4]):
            col.metric(name,value)
    if editor():
        with st.expander("Import a relevant historical decision"):
            with st.form("historical_decision"):
                description=st.text_area("Decision or recommendation")
                rationale=st.text_area("Recorded rationale, if available")
                date=st.date_input("Date, if known",value=None)
                source=st.text_input("Artifact or conversation reference")
                if st.form_submit_button("Save historical decision"):
                    if description.strip():
                        record_event("Imported project decision",("HUMAN","Historical contribution"),description,
                            occurred_at=date.isoformat() if date else "",human_rationale=rationale,source_references=source,
                            verification_status="User Reported",decision_status="Pending Review")
                        export_evidence()
                        st.rerun()
    views=["Activity timeline","Human contributions","AI activity","Human–AI disagreements","Original versus revised",
        "Product decisions","Opportunity scoring","Dataset and prompt versions"]
    view=st.selectbox("Evidence view",views)
    if view=="Human–AI disagreements":
        disagreements=[r for r in load_csv(DATA/"golden_comparison.csv") if r["status"] in {"Mismatch","Partial match","AI failed","AI partial"}]
        selected=[{k:r[k] for k in ("input_id","question_id","human_answer","ai_answer","status")} for r in disagreements]
        st.dataframe(pd.DataFrame(selected),hide_index=True,width="stretch")
    groups={
        "Human contributions":lambda row:row["actor_type"]=="HUMAN",
        "AI activity":lambda row:row["actor_type"]=="AI",
        "Human–AI disagreements":lambda row:row["activity_category"] in {"Adjudication","Human–AI disagreement"},
        "Original versus revised":lambda row:row["activity_category"] in {"Revision","Intervention"},
        "Product decisions":lambda row:row["actor_type"]=="HUMAN" and row["activity_category"] in {"Intervention","Opportunity scoring","Revision","Historical contribution"},
        "Opportunity scoring":lambda row:row["activity_category"]=="Opportunity scoring",
        "Dataset and prompt versions":lambda row:row["activity_category"] in {"Data preparation","Evaluation","Classification"},
    }
    view_rows=[r for r in saved if groups.get(view,lambda _:True)(r)]
    columns=st.columns(4)
    choices={
        key:columns[i%4].multiselect(key.replace("_"," ").title(),sorted({r[key] for r in view_rows if r[key]}),key=f"log_{key}")
        for i,key in enumerate(("actor_type","activity_category","decision_status","verification_status"))
    }
    left,right=st.columns(2)
    first=left.date_input("Recorded from",value=None)
    search=right.text_input("Opportunity or review ID").casefold()
    view_rows=[r for r in view_rows if all(not selected or r[key] in selected for key,selected in choices.items()) and
        (not first or r["recorded_at"][:10]>=first.isoformat()) and (not search or search in
          (r["subject"]+" "+r["description"]+" "+str(r["evidence_review_ids"])).casefold())]
    st.caption(f"{len(view_rows)} matching events")
    if view_rows:
        table_keys=["recorded_at","occurred_at","actor_type","activity_type","description","decision_status","verification_status"]
        st.dataframe(pd.DataFrame(view_rows)[table_keys],hide_index=True,width="stretch")
        pick=st.selectbox("Inspect event",range(len(view_rows)),format_func=lambda i:f"{view_rows[i]['activity_type']} · {view_rows[i]['event_id'][:8]}")
        current=view_rows[pick] if editor() or remote() else public_event(view_rows[pick])
        for field in ("original_ai_output","human_recommendation","human_rationale","revised_output","artifact_references","linked_previous_event_id"):
            if current[field]:
                st.write(f"**{field.replace('_',' ').capitalize()}**")
                st.text(str(current[field]))
        if editor() and current["verification_status"]=="User Reported":
            if st.button("Confirm historical contribution"):
                record_event("Human confirmation",("HUMAN","Historical confirmation"),"Editor confirmed the linked project record.",
                    key=current["event_id"],linked_previous_event_id=current["event_id"],subject=current["activity_type"],
                    verification_status="Human Confirmed",occurred_at=utc_now())
                export_evidence()
                st.rerun()
    st.write("**Read-only submission exports**")
    if (OUTPUTS/"DATA_AND_AI_AUDIT.md").exists():
        st.download_button("Data and AI audit",(OUTPUTS/"DATA_AND_AI_AUDIT.md").read_bytes(),"DATA_AND_AI_AUDIT.md")
    if (DATA/"canonical_manifest.json").exists():
        st.download_button("Canonical research manifest",(DATA/"canonical_manifest.json").read_bytes(),"canonical_manifest.json")
    if not remote():
        with st.expander("Full-corpus AI processing"):
            from analytics_sections import processing_status

            processing_status()
    for name in ("AI_EVIDENCE_LOG.md","AI_EVIDENCE_LOG.csv","AI_EVIDENCE_LOG.json","HUMAN_CONTRIBUTIONS.md",
                 "HUMAN_AI_COMPARISON.csv","GOLDEN_SET_EVALUATION.json","AI_CORRECTION_CASES.md","PROJECT_DECISION_HISTORY.csv"):
        path=OUTPUTS/name
        if path.exists():
            st.download_button(name,path.read_bytes(),name,key=f"log_export_{name}")
    if not remote():
        with st.expander("Detailed research and cleaning audit"):
            st.markdown("[Open earlier workspace](?view=details)")
            st.markdown("[Open validation archive](?view=archive)")

def accuracy():
    evaluation_dashboard(public=remote(),allow_editor=editor(),on_intervention=intervention)
    st.subheader("Proposed experiment guardrails")
    st.write("These are proposed measurement criteria for a future pilot.")
    for item in GUARDRAILS:
        st.write(f"• {item}")

def auth():
    if remote():
        return
    with st.popover("Editor access"):
        if editor():
            st.caption("Authorised project editor")
            if st.button("Sign out"):
                st.session_state.uc_editor=False
                st.rerun()
        else:
            with st.form("editor_login",clear_on_submit=True):
                token=st.text_input("Editor token",type="password")
                if st.form_submit_button("Unlock editor tools"):
                    if editor_authenticated(token):
                        st.session_state.uc_editor=True
                        st.rerun()
                    else:
                        st.error("The editor token was not recognised.")
            st.caption("The local token is stored in data/.editor-token.")

def main():
    st.set_page_config(page_title="Urban Company · Repeat Research",layout="wide")
    st.markdown(CSS,unsafe_allow_html=True)
    st.markdown('<div class="mast">Urban Company · Hybrid AI Discovery Studio</div>',unsafe_allow_html=True)
    nav,tools=st.columns([6,1])
    if st.session_state.get("platform_nav") not in PAGES:
        st.session_state.platform_nav="Evidence Log" if st.query_params.get("view")=="evidence" else "Overview"
    page=nav.segmented_control("Research workspace",PAGES,key="platform_nav",label_visibility="collapsed") or "Overview"
    with tools:
        auth()
        if page!="Overview":
            st.button("Ask the Engine",key="launch_engine",on_click=lambda:st.session_state.update(
                platform_chat=not st.session_state.get("platform_chat",False)))
    if st.query_params.get("view")=="validation" and editor():
        human_validation()
        return
    sources=("corpus.json",) if cloud_mode() else (*FILES,"ai_processing_progress.json")
    versions=tuple((DATA/f).stat().st_mtime_ns if (DATA/f).exists() else 0 for f in sources)
    records,grouped=research_snapshot(versions)
    records,grouped=public_corpus(records,grouped)
    selected,active=filter_corpus(records)
    scope_complete=sum(r.get("ai_status")=="Success" for r,_ in selected.values())
    complete=sum(r.get("ai_status")=="Success" for r,_ in records.values())
    st.caption(f"{len(selected):,} of {len(records):,} eligible reviews in scope · {scope_complete} fully AI-classified in scope · {complete} overall")
    if active:
        st.caption("Active filters · "+" · ".join(f"{field}: {', '.join(value) if isinstance(value,list) else value}" for field,value in active.items()))
    if not remote() and page in {"Overview","AI Validation"}:
        audit=active_audit()
        if not audit["classification_complete"]:
            st.warning(f"Preliminary research · {audit['full_ai_complete']}/{audit['eligible']} fully classified · "
                       f"{audit['partial']} partial · {audit['failed']} failed · {audit['unattempted']} unattempted")
    elif complete<len(records) and page in {"Overview","Customer Research","Opportunities","Customer Journey"}:
        st.caption("Preliminary research · rules baseline and compatible AI fields available in the current snapshot.")
    if page=="Overview":
        st.markdown('<section class="hero"><div class="eyebrow">Urban Company customer research</div>'
            '<h1>Understand why customers return. Discover why they don’t.</h1>'
            '<p>An AI-powered discovery studio exploring Urban Company customer behaviour, repeat-booking barriers and evidence-backed product opportunities.</p>'
            '</section>',unsafe_allow_html=True)
    launch=page=="Overview" or st.session_state.get("platform_chat") or st.session_state.get("queued_question")
    if launch:
        index=index_for(versions) if not remote() else public_index(versions)
        search_chat(selected,grouped,index,active)
        if page=="Overview" and not st.session_state.get("engine_conversation"):
            choices=["Why do customers stop booking again?","Why do customers choose local providers?",
                     "What separates returners from non-returners?","What are the biggest unmet customer needs?",
                     "Which product opportunity should we prioritise?"]
            columns=st.columns(3)
            for i,question in enumerate(choices):
                with columns[i%3]:
                    chip(question,f"overview_starter_{i}")
        with st.expander("Suggested question library"):
            group=st.selectbox("Question topics",list(SUGGESTIONS))
            for i,q in enumerate(SUGGESTIONS[group]):
                chip(q,f"starter_{group}_{i}")
    rows=[r for rid in selected for r in grouped.get(rid,())]
    if page=="Overview":
        overview(selected,rows,report_research(selected,rows,FINDINGS),rank_opportunities(selected,rows))
    elif page=="Evidence Explorer":
        voice(records,selected,grouped,index_for(versions) if not remote() else public_index(versions))
    elif page=="Customer Journey":
        journey(selected,rows)
    elif page=="Customer Research":
        staged=st.session_state.pop("open_research_area",None)
        if staged:
            st.session_state.customer_research_area=staged
        customer_research_panel(selected,rows,report_research(selected,rows,FINDINGS),findings_view,cite,ranked_evidence,mini_evidence)
    elif page=="Opportunities":
        opportunities(selected,rank_opportunities(selected,rows))
    elif page=="AI Validation":
        accuracy()
    else:
        evidence_log()

@st.cache_resource
def public_index(versions):
    if cloud_mode():
        base,grouped=load_snapshot()
        indexed={rid:(dict(record,original_review=record["original_review"]+" "+" ".join(
            row["label"] for row in grouped.get(rid,[]))),fields) for rid,(record,fields) in base.items()}
        return persisted_index(indexed,directory=None)
    base,_=read_corpus(versions)
    permitted=defaultdict(list)
    for row in load_csv(DATA/"full_rules_labels.csv"):
        permitted[row["review_id"]].extend(json.loads(row["answer"]))
    for row in load_csv(DATA/"full_rules_additional.csv"):
        if row["answer"] not in ABSENCE:
            permitted[row["review_id"]].append(row["answer"])
    safe={rid:(dict(record,original_review=quote_for(record)+" "+" ".join(permitted[rid])),fields)
        for rid,(record,fields) in base.items()}
    return persisted_index(safe,name="engine_public_index.npz")


