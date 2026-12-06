import json
import os
from contextlib import closing
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from discovery import CONFIG, FIELDS, ROOT, RQ, STAGES, TAXONOMY, breakdown, connect, matching_ids, opportunities, cohort_retention, normalize, redact, opportunity_map

public = os.getenv("UC_PUBLIC", "").lower() in {"1", "true", "yes"}
if public or os.getenv("DISCOVERY_VIEW", "v2") != "legacy":
    from research_platform import main as platform_main

    if not public and st.session_state.get("uc_editor", False) and st.query_params.get("view") == "archive":
        from workspace_v2 import main
    elif not public and st.session_state.get("uc_editor", False) and st.query_params.get("view") == "details":
        from studio_app import main
    else:
        main = platform_main

    main()
    st.stop()

st.set_page_config(page_title="Urban Company Discovery", layout="wide")
PAGES = [
    "Executive Overview", "Data Pipeline and Cleaning", "Research Question Explorer", "Customer Behaviour",
    "Returners vs Non-returners", "Where UC Wins", "Where UC Loses", "Local Vendor Intelligence",
    "Customer Expectations", "Unmet Needs", "Opportunity Intelligence", "Business Metric Decomposition",
    "Evidence Explorer", "AI Methodology and Validation",
]
OUT = Path(os.getenv("DISCOVERY_OUTPUT",str(ROOT/"output")))
st.sidebar.title("Urban Company")
page=st.sidebar.radio("Research workspace",PAGES)
st.title(page)
if not (OUT/"manifest.json").exists():
    st.info("Run python discovery.py to generate the research dataset.")
    st.stop()


@st.cache_data
def load(version):
    with pd.ExcelFile(OUT/"04_classified_dataset.xlsx") as book:
        return {n:book.parse(n,keep_default_na=False) for n in book.sheet_names}


data=load((OUT/"04_classified_dataset.xlsx").stat().st_mtime_ns)
master,labels,evidence,excluded=(data[key] for key in ["Master","Labels","Research evidence","Excluded"])
manifest=json.loads((OUT/"manifest.json").read_text(encoding="utf8"))
def query(sql, parameters=()):
    with closing(connect(OUT/"state.sqlite")) as connection:
        with connection:
            return connection.execute(sql,parameters).fetchall()


history=pd.DataFrame(query("SELECT id,record_id,recorded_at,payload FROM validation ORDER BY id"),
                     columns=["id","record_id","recorded_at","payload"])
master["Human validation status"]="Validation pending"
for rid, rows in history.groupby("record_id"):
    events=[json.loads(payload) for payload in rows.payload]
    state="Human corrected" if any(event.get("status")=="Human corrected" for event in events) else "Human validated"
    master.loc[master.record_id.eq(rid),"Human validation status"]=state
    latest={event["field"]:event for event in events}
    for field,event in latest.items():
        value=event["human"]
        if field in FIELDS:
            master.loc[master.record_id.eq(rid),field]=value
            labels=labels[~(labels.record_id.eq(rid)&labels.field.eq(field))]
            if value!="Unknown":
                entries=[{"record_id":rid,"field":field,"label":name,"quote":event.get("quote",""),
                          "evidence_type":"Explicit customer statement","confidence":"","reason":"Human correction"}
                         for name in value.split(" | ")]
                labels=pd.concat([labels,pd.DataFrame(entries)],ignore_index=True)

filter_fields=["source","city","state","service_category","subservice","customer_type","household_type",
 "acquisition_channel","rating","language","research_question_id","relevance_level","actual_repeat_status",
 "repeat_booking_timeline","repeat_booking_outcome","repeat_booking_type","future_booking_intention",
 "next_service_requirement","preferred_provider","actual_next_provider","provider_switching","satisfaction",
 "pain_point","motivation","service_need_trigger","off_app_behaviour","post_service_expectation","unmet_need",
 "journey_stage","evidence_type","Human validation status"]
filter_fields+= [field for field in FIELDS if field not in filter_fields]
filter_evidence=evidence.copy()
filter_evidence.loc[~filter_evidence.relevant.astype(bool),"research_question_id"]=""
filter_evidence["AI confidence"]=pd.to_numeric(filter_evidence.confidence,errors="coerce").map(
    lambda value:"Unknown" if pd.isna(value) else "High" if value>=.8 else "Medium" if value>=.5 else "Low")
filter_fields.append("AI confidence")
filter_evidence["Classification evidence type"]=filter_evidence.evidence_type
filter_fields.append("Classification evidence type")

saved=dict(query("SELECT name,payload FROM presets"))
with st.sidebar:
    with st.expander("Filters",expanded=False):
        if st.button("Reset filters"):
            for field in [*filter_fields,"date_filter","date_end"]:
                st.session_state.pop("filter_"+field,None)
            st.rerun()
        preset=st.selectbox("Saved presets",["Choose a preset",*saved])
        if preset in saved and st.button("Apply preset"):
            values=json.loads(saved[preset])
            from datetime import date
            for field in filter_fields:
                st.session_state["filter_"+field]=values.get(field,[])
            for key in ["date_filter","date_end"]:
                st.session_state["filter_"+key]=date.fromisoformat(values[key]) if values.get(key) else None
            st.rerun()
        selected={}
        for field in filter_fields:
            if field not in master and field not in filter_evidence:
                continue
            table=master if field in master else filter_evidence
            values=table[field].replace("","Unknown").fillna("Unknown").astype(str).str.split(" | ",regex=False).explode()
            options=sorted(set(values))
            if not options:
                continue
            widget="filter_"+field
            if widget in st.session_state:
                st.session_state[widget]=[v for v in st.session_state[widget] if v in options]
            selected[field]=st.multiselect(field.replace("_"," ").capitalize(),options,key=widget)
        start=st.date_input("Start date",value=None,key="filter_date_filter")
        end=st.date_input("End date",value=None,key="filter_date_end")
        name=st.text_input("Preset name")
        if st.button("Save preset") and name.strip():
            query("INSERT OR REPLACE INTO presets VALUES (?,?)",(name,json.dumps(dict(selected,date_filter=start.isoformat() if start else None,date_end=end.isoformat() if end else None))))
            st.rerun()

allowed=matching_ids(master,labels,filter_evidence,selected)
shown=master[master.record_id.isin(allowed)]
dates=shown.feedback_date.astype(str)
if start:
    shown=shown[dates.ge(start.isoformat())]
if end:
    shown=shown[shown.feedback_date.astype(str).ne("")&shown.feedback_date.astype(str).le(end.isoformat())]
tags=labels[labels.record_id.isin(shown.record_id)]
ev=evidence[evidence.record_id.isin(shown.record_id)]
scope=", ".join(f"{field.replace('_',' ')} = {', '.join(values)}" for field,values in selected.items() if values)
scope=scope or "All evidence"
if start or end:
    scope+=f" | Dates {start or 'any'} to {end or 'any'}"
st.caption(f"{len(shown):,} of {len(master):,} eligible records · {scope}")
st.sidebar.download_button("Export filtered records",shown.to_csv(index=False),"filtered_records.csv","text/csv")


def chart(field, subset=None, label=None):
    subset=shown if subset is None else subset
    counts=breakdown(subset,field)
    if counts.empty:
        st.info(f"No evidence matches {label or field.replace('_',' ')}.")
        return
    title=label or field.replace("_"," ").capitalize()
    unknown=int(counts.loc[counts.label.isin(["Unknown",""]),"records"].sum())
    fig=px.bar(counts.head(18).sort_values("records"),x="records",y="label",orientation="h",
               title=title,hover_data=["denominator","percent"],color_discrete_sequence=["#007F73"])
    fig.update_layout(yaxis_title=None,xaxis_title="Unique supporting records",height=max(280,min(620,len(counts)*33+125)))
    st.plotly_chart(fig,width="stretch",key="chart_"+title)
    st.caption(f"Denominator {len(subset):,} records · Unknown {unknown:,} · {scope}. Multi-label percentages may exceed 100%.")
    with st.expander("Supporting evidence"):
        choice=st.selectbox("Label",counts.label,key="drill_"+title)
        rows=subset[subset[field].replace("","Unknown").fillna("Unknown").astype(str).str.split(" | ",regex=False).map(lambda values:choice in values)]
        show_evidence(rows)


def show_evidence(rows):
    st.dataframe(rows.reindex(columns=["record_id","input_id","original_review","source","source_url","feedback_date",
                                       "service_category","city","actual_repeat_status","future_booking_intention","Human validation status"]),
                 column_config={"source_url":st.column_config.LinkColumn("Source URL")},hide_index=True,width="stretch")


def matrix(x,y,title):
    rows=shown[["record_id",x,y]].copy()
    for f in [x,y]:
        rows[f]=rows[f].replace("","Unknown").fillna("Unknown").str.split(" | ",regex=False)
        rows=rows.explode(f)
    if rows.empty:
        st.info("No records match the filters.")
        return
    table=rows.groupby([y,x]).record_id.nunique().unstack(fill_value=0)
    st.plotly_chart(px.imshow(table,title=title,text_auto=True,color_continuous_scale="Teal"),width="stretch")
    unknown=rows.loc[rows[x].eq("Unknown")|rows[y].eq("Unknown"),"record_id"].nunique()
    st.caption(f"Denominator {shown.record_id.nunique()} · Unknown in either dimension {unknown} · {scope}. Cells count unique records.")
    with st.expander("Matrix supporting records"):
        a=st.selectbox(x,table.columns,key=f"matrix_{x}_{y}_x")
        b=st.selectbox(y,table.index,key=f"matrix_{x}_{y}_y")
        show_evidence(shown[shown.record_id.isin(rows.loc[rows[x].eq(a)&rows[y].eq(b),"record_id"])])


def has(frame,field,value):
    return frame[field].fillna("").str.split(" | ",regex=False).map(lambda values:value in values)


def validation_editor(record, split, form_id):
    rid=record.record_id
    with st.form(form_id):
        field=st.selectbox("Classification field",FIELDS)
        label=st.text_input("Independent label, or Unknown to reject. Separate multiple labels with |")
        quote=st.text_input("Supporting excerpt")
        note=st.text_area("Research note")
        if not st.form_submit_button("Save classification"):
            return
    values=[v.strip() for v in label.split("|") if v.strip()]
    if not values:
        st.error("Enter a label or Unknown.")
        return
    if field in TAXONOMY and any(v!="Unknown" and v not in TAXONOMY[field] for v in values):
        st.error("Allowed values: "+", ".join(TAXONOMY[field]))
        return
    if values!=["Unknown"] and (not quote.strip() or normalize(quote) not in redact(normalize(record.original_review))):
        st.error("Enter an exact supporting excerpt.")
        return
    baseline=data["Master"].loc[data["Master"].record_id.eq(rid),field]
    baseline=baseline.iloc[0] if len(baseline) else "Unknown"
    past=history.loc[history.record_id.eq(rid),"payload"]
    corrections=json.loads(past.iloc[-1]).get("corrections",{}) if len(past) else {}
    corrections[field]=" | ".join(values)
    payload={"note":note,"field":field,"human":" | ".join(values),"baseline":baseline,
             "corrections":corrections,"quote":quote,"split":split,
             "status":"Human validated" if set(values)==set(baseline.split(" | ")) else "Human corrected"}
    query("INSERT INTO validation(record_id,payload) VALUES (?,?)",(rid,json.dumps(payload)))
    st.rerun()


if page==PAGES[0]:
    cols=st.columns(4)
    cols[0].metric("Eligible evidence",len(shown))
    cols[1].metric("Explicit repeat reported",int(has(shown,"actual_repeat_status","Repeat booking reported").sum()))
    cols[2].metric("Future intention stated",int(shown.future_booking_intention.ne("Unknown").sum()))
    cols[3].metric("Human reviewed records",int(shown["Human validation status"].ne("Validation pending").sum()))
    st.info("Public feedback can describe booking decisions. Linked booking history is required for a measured 90-day retention rate.")
    chart("source")
    chart("service_category")
elif page==PAGES[1]:
    audit=data["Audit"]
    fig=go.Figure(go.Waterfall(x=["Raw",*audit.exclusion_reason.tolist(),"Eligible"],
        measure=["absolute",*(["relative"]*len(audit)),"total"],
        y=[manifest["raw"],*(-audit.records).tolist(),0]))
    st.plotly_chart(fig,width="stretch")
    st.caption(f"Pipeline denominator {manifest['raw']} source rows · Eligible unknown service {int(master.service_category.eq('Unknown').sum())} · Entire input, before research filters.")
    st.dataframe(audit,hide_index=True)
    show_evidence(excluded)
elif page==PAGES[2]:
    q=st.selectbox("Research question",list(RQ),format_func=lambda q:f"{q} · {RQ[q]}")
    covered=(ev.loc[ev.relevant.astype(bool)].groupby(["research_question_id","relevance_level"]).record_id.nunique()
             .rename("records").reset_index())
    if not covered.empty:
        st.plotly_chart(px.bar(covered,x="research_question_id",y="records",color="relevance_level",barmode="group"),width="stretch")
    st.caption(f"Denominator {len(shown)} · Unsupported or pending for {q}: {len(shown)-ev.loc[ev.relevant.astype(bool)&ev.research_question_id.eq(q),'record_id'].nunique()} · {scope}")
    qev=ev[ev.research_question_id.eq(q)&ev.relevant.astype(bool)]
    st.dataframe(qev,hide_index=True)
    show_evidence(shown[shown.record_id.isin(qev.record_id)])
elif page==PAGES[3]:
    for field in ["actual_repeat_status","future_booking_intention","repeat_booking_timeline","service_need_trigger","decision_behaviour","actual_next_provider"]:
        chart(field)
    matrix("decision_behaviour","service_need_trigger","Customer decision matrix")
    matrix("actual_repeat_status","city","City and reported behaviour")
elif page==PAGES[4]:
    repeat=has(shown,"actual_repeat_status","Repeat booking reported")
    no_repeat=has(shown,"actual_repeat_status","No repeat booking reported explicitly")
    dissatisfied=has(shown,"satisfaction","Dissatisfied")
    satisfied=has(shown,"satisfaction","Satisfied")
    choice=st.radio("Comparison groups",["Reported returners","Explicit non-returners","Satisfied, explicitly did not return",
        "Satisfied, negative or conditional intention","Dissatisfied, reported a repeat"],horizontal=True)
    conditions=[repeat,no_repeat,satisfied&no_repeat,satisfied&(has(shown,"future_booking_intention","Will not return")|has(shown,"future_booking_intention","Conditional return")),dissatisfied&repeat]
    idx=["Reported returners","Explicit non-returners","Satisfied, explicitly did not return","Satisfied, negative or conditional intention","Dissatisfied, reported a repeat"].index(choice)
    st.write({"Reported repeat":int(repeat.sum()),"Explicit non-return":int(no_repeat.sum()),"Unknown":int(shown.actual_repeat_status.eq("Unknown").sum())})
    subset=shown[conditions[idx]]
    for field in ["motivation","pain_point","reason_for_returning","reason_for_not_returning","existing_vendor_relationship","post_service_expectation"]:
        chart(field,subset)
    show_evidence(subset)
elif page==PAGES[5]:
    for field in ["reason_for_returning","motivation","preferred_provider","satisfaction"]:
        chart(field)
elif page==PAGES[6]:
    for field in ["reason_for_not_returning","provider_switching","pain_point","issue_resolution_status"]:
        chart(field)
    matrix("pain_point","service_category","Service category and pain point")
elif page==PAGES[7]:
    for field in ["preferred_provider","actual_next_provider","existing_vendor_relationship","off_app_behaviour","reason_for_choosing_local"]:
        chart(field)
    matrix("actual_next_provider","pain_point","Provider and barriers")
elif page==PAGES[8]:
    for field in ["post_service_expectation","issue_resolution_status","same_professional_preference","next_service_category","next_service_requirement"]:
        chart(field)
elif page in [PAGES[9],PAGES[10],PAGES[11]]:
    weights=CONFIG["weights"]
    if page==PAGES[10]:
        with st.expander("Prioritization weights"):
            weights={k:st.slider(k.capitalize(),0.1,5.0,float(v),.1) for k,v in weights.items()}
    opp=opportunities(shown,tags,ev,weights)
    if page==PAGES[9]:
        chart("unmet_need")
        chart("emerging_need")
        st.caption("Taxonomy groups use explicit need labels and emerging need wording.")
        cluster_file=OUT/"09_unmet_needs.xlsx"
        with pd.ExcelFile(cluster_file) as cluster_book:
            if "Semantic clusters" in cluster_book.sheet_names:
                clusters=cluster_book.parse("Semantic clusters")
                visible=set(shown.record_id)
                clusters["supporting_record_ids"]=clusters.supporting_record_ids.map(
                    lambda ids:", ".join(rid for rid in ids.split(", ") if rid in visible))
                clusters["supporting_records"]=clusters.supporting_record_ids.map(lambda ids:len(ids.split(", ")) if ids else 0)
                clusters=clusters[clusters.supporting_records.gt(0)]
                st.dataframe(clusters.drop(columns=["quotes","service_categories","customer_segments"]),hide_index=True)
                st.caption(f"Semantic groups use an embedding model. Filtered denominator {len(shown)} ? {scope}.")
                if not clusters.empty:
                    idx=st.selectbox("Inspect semantic cluster",clusters.index,format_func=lambda i:clusters.loc[i,"cluster"])
                    show_evidence(shown[shown.record_id.isin(clusters.loc[idx,"supporting_record_ids"].split(", "))])
    if page==PAGES[11]:
        st.markdown("\n".join(f"{i}. {stage}" for i,stage in enumerate(STAGES,1)))
        st.caption("Qualitative journey. Demand timing can be external. No conversion percentages are estimated.")
        journey=opportunity_map(tags)
        stage=st.selectbox("Journey stage",STAGES)
        stage_rows=journey[journey.stage.eq(stage)]
        st.dataframe(stage_rows,hide_index=True)
        ids={rid for row in stage_rows.record_ids for rid in row.split(", ")}
        if ids:
            with st.expander("Stage evidence"):
                show_evidence(shown[shown.record_id.isin(ids)])
        with st.expander("Calculate from linked booking data"):
            file=st.file_uploader("Linked bookings CSV",type=["csv"])
            as_of=st.date_input("Observation end")
            st.caption("Uses each customer's earliest eligible completed booking and a full 90-day observation window.")
            if file:
                try:
                    st.dataframe(cohort_retention(pd.read_csv(file),as_of),hide_index=True)
                except ValueError as error:
                    st.error(str(error))
    if opp.empty:
        st.info("No supported opportunities match these filters.")
    else:
        if page==PAGES[10]:
            st.plotly_chart(px.scatter(opp,x="evidence_count",y="score",hover_name="opportunity",color="product_controllability"),width="stretch")
        st.caption(f"Denominator {len(shown)} · Without a classified need {len(shown)-tags.loc[tags.field.isin(['unmet_need','emerging_need']),'record_id'].nunique()} · {scope}")
        st.dataframe(opp,hide_index=True)
        chosen=st.selectbox("Inspect opportunity",opp.opportunity)
        ids=opp.loc[opp.opportunity.eq(chosen),"supporting_record_ids"].iloc[0].split(", ")
        show_evidence(shown[shown.record_id.isin(ids)])
elif page==PAGES[12]:
    search=st.text_input("Search review or record ID")
    narrower=shown[shown.original_review.str.contains(search,case=False,regex=False)|shown.title.str.contains(search,case=False,regex=False)|shown.record_id.str.contains(search,regex=False)]
    show_evidence(narrower)
    chosen=st.selectbox("Inspect record",["",*narrower.record_id])
    if chosen:
        st.write(shown.loc[shown.record_id.eq(chosen),"original_review"].iloc[0])
        st.dataframe(tags[tags.record_id.eq(chosen)],hide_index=True)
        st.dataframe(ev[ev.record_id.eq(chosen)],hide_index=True)
        st.download_button("Download record evidence",ev[ev.record_id.eq(chosen)].to_csv(index=False),"record_evidence.csv")
        with st.expander("Correct, reject or annotate evidence"):
            validation_editor(shown[shown.record_id.eq(chosen)].iloc[0],"Exploratory","evidence_validation")
else:
    st.write(manifest)
    st.caption("Confidence expresses model assessment. For conversation summaries, quotes are exact excerpts of the supplied paraphrase.")
    sample=pd.read_excel(OUT/"11_human_validation.xlsx",sheet_name="Sample",keep_default_na=False)
    split=st.radio("Sample split",["Development","Held-out"],horizontal=True)
    sample=sample[sample.split.eq(split)]
    if any(selected.values()) or start or end:
        sample=sample[sample.record_id.isin(shown.record_id)]
    pool=pd.concat([master,excluded],ignore_index=True)
    chosen=st.selectbox("Blind validation record",["",*sample.record_id])
    if chosen:
        record=pool[pool.record_id.eq(chosen)].iloc[0]
        st.write(record.original_review)
        validation_editor(record,split,"blind_validation")
        if chosen in set(history.record_id):
            st.dataframe(data["Labels"][data["Labels"].record_id.eq(chosen)],hide_index=True)
    if history.empty:
        st.info("No human annotations submitted. Agreement metrics are pending.")
    if manifest.get("ai_processed",0):
        st.caption("Unsupported quotes block a model result. See the processing export for quote validation failures.")
    if not history.empty:
        events=pd.DataFrame([dict(record_id=r.record_id,**json.loads(r.payload)) for r in history.itertuples()])
        latest=events.drop_duplicates(["record_id","field"],keep="last")
        latest=latest.assign(agreement=latest.apply(lambda r:set(r.human.split(" | "))==set(r.baseline.split(" | ")),axis=1))
        st.dataframe(latest.groupby(["split","field"]).agreement.agg(observations="size",agreement="mean"))
        truth=latest.human.map(lambda v:set(v.split(" | "))-{"Unknown"})
        predicted=latest.baseline.map(lambda v:set(v.split(" | "))-{"Unknown"})
        detailed=latest.assign(tp=[len(a&b) for a,b in zip(truth,predicted)],
                               fp=[len(b-a) for a,b in zip(truth,predicted)],
                               fn=[len(a-b) for a,b in zip(truth,predicted)])
        metrics=detailed.groupby(["split","field"])[["tp","fp","fn"]].sum()
        metrics["precision"]=metrics.tp/(metrics.tp+metrics.fp).where(lambda n:n>0)
        metrics["recall"]=metrics.tp/(metrics.tp+metrics.fn).where(lambda n:n>0)
        st.dataframe(metrics)
        retention=detailed[detailed.field.eq("actual_repeat_status")]
        if len(retention):
            false_labels=int(retention.fp.sum())
            total_labels=int((retention.tp+retention.fp).sum())
            st.write(f"False retention labels: {false_labels} of {total_labels} reviewed predicted labels.")
        st.dataframe(latest.loc[~latest.agreement,["record_id","field","baseline","human","note"]],hide_index=True)
        st.download_button("Download correction history",events.to_csv(index=False),"validation_history.csv")
