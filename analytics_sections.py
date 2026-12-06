"""Retention analysis, evidence drill-down and methodology views."""
import json
from collections import Counter

import pandas as pd
import plotly.express as px
import streamlit as st

from discovery_reports import rank_opportunities, serialize_opportunities
from golden_app import download
from golden_data import DATA, load_csv
from golden_schema import OPTIONS, SCHEMA_VERSION

JOURNEY=["Completed anchor booking","New household service need arises","Urban Company is considered",
         "Appropriate service is identified","Booking is confirmed","Service is completed"]

def experience_heatmap(records,rows,show_original):
    grid=pd.DataFrame(0,index=OPTIONS["Q3"],columns=OPTIONS["Q5"])
    for _,values in records.values():
        satisfaction=next(iter(values.get("satisfaction",{"Unknown"})))
        booking=next(iter(values.get("repeat_behaviour",{"Unknown"})))
        grid.loc[satisfaction,booking]+=1
    st.plotly_chart(px.imshow(grid,text_auto=True,labels=dict(x="Repeat behaviour",y="Satisfaction",color="Reviews"),
        color_continuous_scale="Blues"),width="stretch")
    st.caption(f"{len(records)} distinct reviews. Booked Again and Did Not Book Again represent reported behaviour. "
               "Willing and Unwilling describe future intent.")
    left,right=st.columns(2)
    s=left.selectbox("Satisfaction to inspect",["All",*grid.index])
    b=right.selectbox("Repeat group to inspect",list(grid.columns))
    ids={rid for rid,(_,values) in records.items() if b in values.get("repeat_behaviour",{"Unknown"}) and
         (s=="All" or s in values.get("satisfaction",{"Unknown"}))}
    st.write(f"**{len(ids)} of {len(records)} reviews in this group**")
    show_original(records,[r for r in rows if r["review_id"] in ids and r["field"] in {"repeat_behaviour","satisfaction"}],"satisfaction_repeat")

def opportunity_panel(records,rows,show_original,total):
    opportunities=rank_opportunities(records,rows)
    if not opportunities:
        st.info("Insufficient Evidence for recurring opportunities in this scope.")
        return
    st.caption(f"{'Full eligible dataset' if len(records)==total else 'Rankings recalculated in filtered segment'} · "
               f"{len(records)} reviews. Scores multiply four factors on a 1–3 scale. Maximum 81.")
    table=pd.DataFrame(serialize_opportunities(opportunities))
    st.dataframe(table[["rank","opportunity","supporting_reviews","reach","impact","confidence","controllability","score"]],
                 hide_index=True,width="stretch")
    st.download_button("Download ranking in this scope",table.to_csv(index=False),"opportunity_prioritisation.csv")
    index=st.selectbox("Inspect an opportunity",range(len(opportunities)),
                       format_func=lambda i:f"{opportunities[i]['opportunity']} · {opportunities[i]['score']}/81")
    o=opportunities[index]
    for label,key in [("Customer problem","problem"),("Target segment","segment"),("Journey stage","journey_stage"),
        ("Customer need","customer_need"),("Contrasting evidence","contradictory"),("Existing workaround","workaround"),
        ("Root-cause hypothesis","hypothesis"),("Product outcome","product_outcome"),("Potential business impact","impact_hypothesis"),
        ("Operational dependencies","dependencies"),("Primary research","primary_research")]:
        st.markdown(f"**{label}** · {o[key]}")
    st.caption(f"{o['supporting_reviews']} of {o['denominator']} eligible reviews · {o['share']:.1%}")
    with st.expander("Scoring rationale",expanded=True):
        for label in ("reach","impact","confidence","controllability"):
            st.write(f"**{label.title()} {o[label]}/3** · {o[label+'_reason']}")
    show_original(records,list(o["evidence"].values()),"ranked_opportunity")

def journey_panel(records,rows,show_original):
    opportunities=rank_opportunities(records,rows)
    stage=st.radio("Diagnostic journey",JOURNEY,horizontal=True)
    st.caption("This is a diagnostic sequence. Public reviews cannot establish stage conversions or actual 90-day retention.")
    scoped=[o for o in opportunities if o["journey_stage"]==stage]
    if not scoped:
        st.info("Insufficient Evidence for this stage.")
        return
    for o in scoped:
        st.write(f"**{o['opportunity']}** · {o['supporting_reviews']} of {len(records)} reviews")
        st.caption(f"{o['controllability_reason']} {o['impact_hypothesis']}")
    index=st.selectbox("Open barrier evidence",range(len(scoped)),format_func=lambda i:scoped[i]["opportunity"])
    show_original(records,list(scoped[index]["evidence"].values()),"journey")

@st.fragment(run_every="20s")
def processing_status():
    progress=DATA/"ai_processing_progress.json"
    if progress.exists():
        p=json.loads(progress.read_text(encoding="utf8"))
        st.write(f"**{p['state']}** · {p['successful']} successful · {p['failed']} failed or partial · {p['remaining']} unattempted")
        st.caption(f"{p['model']} · {p['prompt_version']} · {p['reviews_per_minute']} attempts/minute · "
                   f"Estimated remaining minutes {p['estimated_minutes_unattempted']} · updated {p['updated_at']}")

def methodology():
    st.subheader("AI Methodology & Evidence Log")
    cleaning=json.loads((DATA/"cleaning_manifest.json").read_text(encoding="utf8"))
    st.write(f"{cleaning['raw']} original reviews. {cleaning['eligible']} eligible after {cleaning['excluded']} exclusions.")
    rows=load_csv(DATA/"review_inventory.csv")
    st.dataframe(pd.Series(Counter(r["source"] for r in rows)).rename("Original reviews"),width="stretch")
    st.write("The sample contains 20 eligible reviews drawn once with seed 42. Human assessments use the six shared fields. "
             "Additional extracted fields, opportunity hypotheses and retention impacts are outside that exercise.")
    st.caption(f"Schema {SCHEMA_VERSION}. Quotes are linked to the original review. Exact linkage does not guarantee semantic support.")
    processing_status()
    for name,label in [
        ("cleaned_eligible_reviews.csv","Cleaned eligible dataset"),("ai_classified_reviews.csv","AI-classified reviews"),
        ("ai_failed_classifications.csv","Failed classifications"),("ai_evidence_log.jsonl","AI Evidence Log"),
        ("golden_ai_cached_responses.jsonl","Golden structured response cache"),
        ("ai_correction_examples.csv","Correction examples"),("research_findings.json","Research findings"),
        ("research_summary.md","Research summary"),("opportunity_prioritisation.csv","Opportunity prioritisation"),
        ("satisfaction_repeat_behaviour.csv","Satisfaction and repeat behaviour"),
        ("journey_barriers.csv","Journey barriers"),
    ]:
        download(DATA/name,f"Download {label}")

