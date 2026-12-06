"""Streamlit research workspace backed by the verified output snapshot."""
import json
from contextlib import closing
import os
from pathlib import Path
import sqlite3
from urllib.parse import urlparse

import pandas as pd
import streamlit as st

from discovery import cohort_retention, connect
from discovery_v2 import ROOT, RQ, UNKNOWN, norms
from research_v2 import ask_records, coverage, evidence_scope, filter_ids, opportunities

OUT = Path(os.getenv("DISCOVERY_OUTPUT", str(ROOT/"output_v2")))
PAGES = ["Executive Discovery","Voice of Customer","Customer Journey","Where UC Wins","Where UC Loses",
         "Return Behaviour","Local Vendor Intelligence","Unmet Needs","Opportunities","Evidence and Accuracy"]
PRIMARY = {
    "sentiment":"Sentiment", "language":"Language", "service_category":"Service category",
    "friction_category":"Friction category", "friction_subcategory":"Specific friction",
    "retention_signal":"Retention signal", "actual_repeat_status":"Customer behaviour",
    "provider_preference":"Provider preference", "journey_stage":"Journey stage",
    "actual_repeat_time_window":"Actual repeat time window", "research_question_id":"Research question",
    "relevance_level":"Evidence relevance",
}
ADVANCED = {
    "city":"City", "source":"Source", "feedback_date":"Date", "rating":"Rating", "customer_type":"Customer type",
    "household_type":"Household type", "acquisition_channel":"Acquisition channel", "motivation":"Motivation",
    "post_service_expectation":"Post-service expectation", "unmet_need":"Unmet need", "evidence_type":"Evidence type",
    "validation_status":"Human validation status",
}
QUICK = {
    "All":{}, "Positive":{"sentiment":["Positive"]}, "Negative":{"sentiment":["Negative"]},
    "Hinglish":{"language":["Hinglish"]}, "English":{"language":["English"]},
    "Local vendor":{"retention_signal":["Alternative provider signal"]},
    "Return intention":{"future_intention":["Positive","Negative","Conditional"]},
    "Repeat behaviour":{"actual_repeat_status":["Reported repeat","Explicit non-repeat"]},
}
FIELDS_TO_REVIEW = {
    "service_category":"Service category", "sentiment":"Sentiment", "friction_subcategory":"Specific friction",
    "provider_preference":"Provider behaviour", "actual_next_provider":"Actual provider behaviour",
    "future_intention":"Return intention", "actual_repeat_status":"Actual repeat status",
    "research_question_id":"Research relevance", "quote_correctness":"Supporting quote correctness",
}
INSUFFICIENT = "Insufficient evidence for this analysis."

@st.cache_data
def load(snapshot, modified):
    with closing(sqlite3.connect(snapshot)) as db:
        frames = {name:pd.read_sql_query(f"SELECT * FROM {name}",db).fillna("") for name in
                  ["master","removed","tags","friction","evidence","sample"]}
        frames["manifest"] = json.loads(db.execute("SELECT payload FROM manifest").fetchone()[0])
    return frames

def state_query(sql, values=()):
    with closing(connect(OUT/"state.sqlite")) as db, db:
        return db.execute(sql,values).fetchall()

def history():
    entries = []
    for path, source in [(ROOT/"output"/"state.sqlite","Previous"),(OUT/"state.sqlite","v2")]:
        if not path.exists():
            continue
        try:
            with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro",uri=True)) as db:
                for rid, created, payload in db.execute("SELECT record_id,recorded_at,payload FROM validation ORDER BY id"):
                    entries.append(dict(record_id=rid, date=created, version=source, **json.loads(payload)))
        except sqlite3.OperationalError:
            continue
    return entries

def reset():
    for field in [*PRIMARY,*ADVANCED,"future_intention"]:
        st.session_state.pop("filter_"+field,None)
    for key in ("search", "quick", "cohort"):
        st.session_state.pop(key,None)

def option_label(field,value):
    if field == "research_question_id" and value in RQ:
        return f"{value} · {RQ[value]}"
    return value

def filter_bar(master,evidence,page):
    preset_entries = dict(state_query("SELECT name,payload FROM presets"))
    with st.expander("Filter presets"):
        name = st.selectbox("Saved filters",["",*preset_entries])
        if name and st.button("Apply preset"):
            reset()
            for key,value in json.loads(preset_entries[name]).items():
                st.session_state[key] = value
        new = st.text_input("Preset name")
        if st.button("Save preset") and new.strip():
            values = {key:value for key,value in st.session_state.items() if key.startswith("filter_") or key in {"search","quick","cohort"}}
            state_query("INSERT OR REPLACE INTO presets VALUES (?,?)",(new.strip(),json.dumps(values)))
            st.rerun()
    top = st.columns([3,2,1])
    search = top[0].text_input("Search feedback",key="search",placeholder="Price, slot, gas, local or same professional")
    view = top[1].selectbox("Record view",["Research eligible","General experience","Excluded","All records"],key="cohort")
    top[2].button("Reset filters",on_click=reset)
    ids_tiers = {"Research eligible":["A","B"],"General experience":["C"],"Excluded":["D"],"All records":["A","B","C","D"]}
    base = master[master.tier.isin(ids_tiers[view])]
    current = {field:st.session_state.get("filter_"+field,[]) for field in [*PRIMARY,*ADVANCED]}
    quick = QUICK[st.segmented_control("Quick filters",list(QUICK),default="All",selection_mode="single",key="quick") or "All"] if page=="Voice of Customer" else {}
    def combine(a,b):
        return {**a, **{f:[v for v in values if v in a[f]] or ["\x00"] if a.get(f) else values for f,values in b.items()}}
    for group in (PRIMARY,ADVANCED):
        context = st.expander("Advanced filters") if group is ADVANCED else st.container()
        with context:
            cols = st.columns(4)
            for index,(field,label) in enumerate(group.items()):
                others = combine({k:v for k,v in current.items() if k!=field}, {k:v for k,v in quick.items() if k!=field})
                ids = filter_ids(base,evidence,others,search)
                frame = evidence_scope(evidence,ids,others) if field in ["research_question_id","relevance_level"] else base[base.record_id.isin(ids)]
                values = {item for value in frame[field] for item in norms(value)}
                choices = sorted(values.union(current[field]),key=lambda value:(value==UNKNOWN,value.casefold()))
                current[field] = cols[index%4].multiselect(label,choices,key="filter_"+field,
                    format_func=lambda value, f=field: option_label(f,value))
    selected = combine(current,quick)
    ids = filter_ids(base,evidence,selected,search)
    shown = base[base.record_id.isin(ids)].copy()
    count = sum(bool(values) for values in selected.values()) + bool(search.strip())
    row = st.columns([2,1])
    row[0].caption(f"{len(shown):,} filtered records · {count} active filters")
    export = shown.drop(columns=["original_review","source_metadata","source_record_id"],errors="ignore").copy()
    for field in export.select_dtypes(include=["object","str"]):
        export[field] = export[field].map(lambda value: "'" + value if isinstance(value,str)
            and value.lstrip().startswith(("=","+","-","@")) else value)
    row[1].download_button("Download filtered records",export.to_csv(index=False),"filtered_records.csv","text/csv")
    return shown,evidence_scope(evidence,ids,selected)

def chart(frame,field,title,include_unknown=False):
    st.subheader(title)
    eligible = frame[frame.tier.isin(["A","B"])]
    known = coverage(frame,field)
    st.caption(f"{len(eligible)} filtered eligible records · {known} known · {len(frame)-known} unknown · "
               f"{known/len(frame):.1%} coverage" if len(frame) else "0 filtered records")
    if not known:
        st.info(INSUFFICIENT)
        return
    rows = frame[["record_id",field]].copy()
    rows["label"] = rows[field].map(norms)
    counts = rows.explode("label").groupby("label").record_id.nunique().sort_values(ascending=False)
    if not include_unknown:
        counts = counts.drop(index=UNKNOWN,errors="ignore")
    table = counts.head(12).rename("Records").to_frame()
    if len(frame)>=10:
        table["Share of known records"] = [f"{n/known:.1%}" if label!=UNKNOWN else "—" for label,n in table.Records.items()]
        eligible_counts = rows[rows.record_id.isin(eligible.record_id)].explode("label").groupby("label").record_id.nunique()
        table["Share of filtered eligible records"] = [f"{eligible_counts.get(label,0)/len(eligible):.1%}" if len(eligible) else "—" for label in table.index]
        st.bar_chart(table.Records, horizontal=True, sort="-Records", height=min(320,35*len(table)+55))
    st.dataframe(table,width="stretch")

def citation(record):
    return f"{record.get('input_id') or record['record_id']} · {record['source']}"

def quote_list(rows, master, max_items=5):
    lookup = master.set_index("record_id").to_dict("index")
    for row in rows.drop_duplicates("record_id").head(max_items).to_dict("records"):
        record = lookup.get(row["record_id"])
        if record is None:
            continue
        st.caption(citation(dict(record,record_id=row["record_id"])) +
                   (" · Conversation summary" if record["evidence_type"]=="Public conversation" else ""))
        st.text(row.get("quote") or row.get("friction_quote") or record["analysis_text"])

def review_form(record, scope, key, prior):
    rid = record["record_id"]
    with st.form(key):
        annotations = {field:st.text_input(label,placeholder="Enter reviewed value or leave blank")
                       for field,label in FIELDS_TO_REVIEW.items()}
        note = st.text_area("Reviewer notes or corrected supporting excerpt")
        submit = st.form_submit_button("Save human annotation")
    if submit:
        marked = {field:value.strip() for field,value in annotations.items() if value.strip()}
        if not marked and not note.strip():
            st.info("Add a field assessment or reviewer note.")
        else:
            state_query("INSERT INTO validation(record_id,payload) VALUES (?,?)",(rid,json.dumps(
                {"split":scope,"annotations":marked,"notes":note,"status":"Human annotated"})))
            st.success("Human annotation saved.")
    if prior and scope != "Held-out v2":
        st.caption(f"{len(prior)} saved validation events")

def cards(frame,tags,evidence,annotations, key):
    if frame.empty:
        st.info(INSUFFICIENT)
        return
    page_size = 12
    page = st.number_input("Card page",min_value=1,max_value=max(1,(len(frame)+page_size-1)//page_size),step=1,key=f"page_{key}")
    cols = st.columns(3)
    for index,record in enumerate(frame.iloc[(page-1)*page_size:page*page_size].to_dict("records")):
        rid = record["record_id"]
        with cols[index%3].container(border=True):
            st.markdown("**"+citation(record)+"**")
            metadata = [record.get(k,UNKNOWN) for k in ("sentiment","language","service_category","city")]
            if record.get("rating") not in ("",UNKNOWN):
                metadata.insert(0,f"★ {record['rating']}/5")
            metadata.append("Conversation summary" if record["evidence_type"]=="Public conversation" else record["evidence_type"])
            st.caption(" · ".join(str(v) for v in metadata if v not in ("",UNKNOWN)))
            themes = [v for field in ("friction_subcategory","positive_value") for v in norms(record[field]) if v!=UNKNOWN]
            if themes:
                st.write(" · ".join(dict.fromkeys(themes)))
            excerpt = record["analysis_text"] or record["text"]
            st.text(excerpt[:300]+("…" if len(excerpt)>300 else ""))
            behaviour = [record[field] for field in ("actual_repeat_status","future_intention","actual_repeat_time_window") if record[field]!=UNKNOWN]
            if behaviour:
                st.caption(" · ".join(behaviour))
            link = record.get("source_url") or ""
            if urlparse(link).scheme in {"http","https"}:
                st.link_button("Open source",link)
            with st.expander("Evidence and review"):
                st.text(record["text"])
                matched = tags[tags.record_id.eq(rid)][["field","label","quote","reason","method"]]
                if not matched.empty:
                    st.dataframe(matched,hide_index=True,width="stretch")
                relevant = evidence[evidence.record_id.eq(rid) & evidence.relevant.astype(bool)]
                if not relevant.empty:
                    st.dataframe(relevant[["research_question_id","relevance_level","claim_type","insight","quote"]],hide_index=True,width="stretch")
                review_form(record,"Exploratory",f"{key}_{rid}",[a for a in annotations if a["record_id"]==rid])

def research_panel(frame,evidence,questions):
    key = st.selectbox("Research question to inspect",questions,format_func=lambda q:option_label("research_question_id",q))
    rows = evidence[evidence.research_question_id.eq(key)&evidence.relevant.astype(bool)]
    eligible = frame[frame.tier.isin(["A","B"])]
    n = rows.record_id.nunique()
    cols = st.columns(3)
    cols[0].metric("Supported records",n)
    cols[1].metric("Direct records",rows[rows.relevance_level.eq("DIRECT")].record_id.nunique())
    cols[2].metric("Indirect records",rows[rows.relevance_level.eq("INDIRECT")].record_id.nunique())
    st.caption(f"{n} of {len(eligible)} filtered eligible records · records may support both relevance levels")
    if rows.empty:
        st.info(INSUFFICIENT)
    else:
        st.markdown("**What we know**")
        themes = rows.groupby(["field","insight"]).record_id.nunique().sort_values(ascending=False).head(10)
        st.dataframe(themes.rename("Records").reset_index(),hide_index=True)
        subset = eligible[eligible.record_id.isin(rows.record_id)]
        categories = subset.assign(category=subset.service_category.map(norms)).explode("category")
        st.dataframe(categories.groupby("category").record_id.nunique().rename("Supporting records"),width="stretch")
        quote_list(rows.sort_values("relevance_level"),eligible)
    st.markdown("**What remains unknown**")
    st.write({
        "RQ1":"The data does not establish how common these expectations are among all bookings.",
        "RQ2":"The next need and elapsed time are usually unreported.",
        "RQ3":"Many reviews leave actual provider choice and the order of bookings unstated.",
        "RQ4":"Return intentions and complaints provide limited evidence of what customers did next.",
        "RQ5":"Most reviews do not describe off-app actions or their outcomes.",
        "RQ6":"There are no linked booking cohorts from which to estimate comparative return rates.",
        "RQ7":"Sparse city, household and acquisition context limits subgroup comparisons.",
        "RQ8":"Whether the expressed needs persist and whether a proposed change would resolve them require further research.",
    }[key])

def ask(frame,evidence,tags):
    with st.expander("Ask the Engine",expanded=True):
        question = st.text_input("Research question in English or Hinglish",placeholder="What are the top pricing problems?")
        if not question.strip():
            return
        matches, criteria = ask_records(question,frame,evidence)
        if matches.empty:
            st.info(INSUFFICIENT)
            return
        st.write(f"{len(matches)} of {len(frame)} filtered records match the retrieval criteria.")
        if criteria:
            st.caption("Evidence groups used · " + " · ".join(", ".join(values) for values in criteria.values()))
        supported = tags[tags.record_id.isin(matches.record_id)]
        if "friction_category" in criteria:
            values = set(criteria["friction_category"])
            from friction_v2 import FRICTION
            supported = supported[supported.label.isin({tag for cat in values for tag in FRICTION[cat]})]
        elif "actual_repeat_status" in criteria:
            supported = supported[supported.field.eq("actual_repeat_status")]
        elif "research_question_id" in criteria:
            supported = evidence[evidence.record_id.isin(matches.record_id)&evidence.research_question_id.eq("RQ8")&evidence.relevant.astype(bool)].rename(columns={"insight":"label"})
        elif criteria.get("retention_signal")==["Professional continuity signal"]:
            supported = supported[supported.field.isin(["provider_preference","future_intention","friction_subcategory"])]
        elif criteria.get("retention_signal")==["Alternative provider signal"]:
            supported = supported[supported.field.isin(["actual_next_provider","provider_preference","workaround","motivation","friction_subcategory"])]
        elif "journey_stage" in criteria:
            supported = supported[supported.field.isin(["post_service_expectation","unmet_need","friction_subcategory"])]
        else:
            supported = supported[supported.field.isin(["friction_subcategory","future_intention","unmet_need","positive_value"])]
        if not supported.empty:
            totals = supported.groupby("label").record_id.nunique().sort_values(ascending=False)
            st.dataframe(totals.head(8).rename("Supporting records"),width="stretch")
            quote_list(supported[supported.label.isin(totals.head(8).index)],matches,6)
        else:
            quote_list(matches.assign(quote=matches.analysis_text),matches,6)
        st.caption("These counts describe matched feedback. The excerpts remain the basis for interpretation.")

def field_validation(frame,sample,annotations,tags,evidence):
    selected = sample[sample.record_id.isin(frame.record_id)]
    held_out = set(sample.record_id)
    events = {entry["record_id"]:entry for entry in annotations
              if entry.get("split")=="Held-out v2" and entry["record_id"] in held_out}
    st.caption(f"{len(events)} of {len(sample)} independent sample records annotated")
    if not events:
        st.info("Field accuracy awaits independent human annotations.")
    else:
        accepted = []
        indexed = frame.set_index("record_id").to_dict("index")
        for rid, entry in events.items():
            if rid not in indexed:
                continue
            for field, label in entry.get("annotations",{}).items():
                if field == "research_question_id":
                    predicted = set(evidence.loc[evidence.record_id.eq(rid) & evidence.relevant.astype(bool),field])
                elif field == "quote_correctness":
                    result = label.casefold()
                    predicted = {"correct"} if result in {"correct","incorrect"} and rid in set(tags.record_id) else set()
                else:
                    predicted = set(norms(indexed[rid].get(field)))
                accepted.append(dict(Field=FIELDS_TO_REVIEW.get(field,field), Matches={v.casefold() for v in predicted or {UNKNOWN}}==
                                     {v.casefold() for v in norms(label)}))
        if accepted:
            st.dataframe(pd.DataFrame(accepted).groupby("Field").Matches.agg(Reviewed="size",Matched="sum"),width="stretch")
    if not selected.empty:
        rid = st.selectbox("Independent validation record",["",*selected.record_id],format_func=lambda v:
            v if not v else selected.set_index("record_id").loc[v,"input_id"] or v)
        if rid:
            record = frame[frame.record_id.eq(rid)].iloc[0].to_dict()
            st.text(record["text"])
            st.caption("Enter exact labels separated by |. Use Unknown when unsupported. For quote correctness, enter Correct or Incorrect after checking supporting excerpts.")
            with st.expander("Supporting excerpts for quote check"):
                quote_list(tags[tags.record_id.eq(rid)],frame)
            review_form(record,"Held-out v2","heldout_"+rid,[])

def main():
    st.set_page_config(page_title="Urban Company Discovery",layout="wide")
    st.markdown("""<style>
    .stApp { background: #f7f8fa; color: #172437; }
    [data-testid="stHeader"] { background: #f7f8fa; }
    [data-testid="stMainBlockContainer"] { padding-top: 2.5rem; max-width: 1560px; }
    [data-testid="stVerticalBlockBorderWrapper"] { background: white; border-radius: 12px; }
    [data-testid="stMetric"] { background: white; border: 1px solid #dce4ec; border-radius: 10px; padding: 12px 16px; }
    [data-testid="stText"] { white-space: pre-wrap; overflow-wrap: anywhere; }
    @media (max-width: 850px) {
      [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
      [data-testid="stColumn"] { min-width: 215px; }
    }
    </style>""",unsafe_allow_html=True)
    st.title("Urban Company Discovery")
    snapshot = OUT/"dashboard.sqlite"
    if not snapshot.exists():
        st.error(f"Discovery snapshot missing from {OUT}. Generate it with python discovery.py.")
        return
    data = load(str(snapshot),snapshot.stat().st_mtime_ns)
    manifest = data["manifest"]
    st.caption(f"Research workspace · {OUT.name} · v{manifest['version']} · {manifest['model']} · "
               f"{manifest['ai_processed']} AI processed · {manifest['rules_only']} used rules")
    page = st.selectbox("Workspace",PAGES)
    annotations = history()
    master = pd.concat([data["master"],data["removed"]],ignore_index=True).fillna("")
    statuses = {entry["record_id"]:"Human annotated" for entry in annotations}
    master["validation_status"] = master.record_id.map(statuses).fillna("Validation pending")
    shown, evidence = filter_bar(master,data["evidence"],page)
    tags = data["tags"][data["tags"].record_id.isin(shown.record_id)]
    friction = data["friction"][data["friction"].record_id.isin(shown.record_id)]
    unknown = st.toggle("Include Unknown values")
    st.divider()
    if page=="Executive Discovery":
        cols = st.columns(4)
        counts = [("Research eligible",shown.tier.isin(["A","B"]).sum()),
                  ("Records with research evidence",evidence[evidence.relevant.astype(bool)].record_id.nunique()),
                  ("Reported repeat",shown.actual_repeat_status.eq("Reported repeat").sum()),
                  ("Return intention",coverage(shown,"future_intention"))]
        for col,(label,value) in zip(cols,counts):
            col.metric(label,int(value))
        ask(shown,evidence,tags)
        keys = st.session_state.get("filter_research_question_id") or list(RQ)
        research_panel(shown,evidence,keys)
        chart(shown,"friction_subcategory","Customer friction",unknown)
    elif page=="Voice of Customer":
        cards(shown,tags,evidence,annotations,"voice")
    elif page=="Customer Journey":
        chart(shown,"journey_stage","Where evidence appears in the journey",unknown)
        chart(shown,"actual_repeat_time_window","Observed repeat timing",unknown)
        quote_list(friction,shown)
    elif page in {"Where UC Wins","Where UC Loses","Local Vendor Intelligence","Unmet Needs"}:
        themes = {"Where UC Wins":("positive_value","Customer value"),"Where UC Loses":("friction_subcategory","Customer friction"),
                  "Local Vendor Intelligence":("retention_signal","Alternative provider signal"),"Unmet Needs":("unmet_need","Explicit unmet needs")}
        field,title = themes[page]
        scoped = shown[shown[field].map(lambda v:("Alternative provider signal" in norms(v)) if page=="Local Vendor Intelligence" else
                                       any(item!=UNKNOWN for item in norms(v)))]
        if page=="Local Vendor Intelligence":
            chart(shown,"actual_next_provider","Reported provider actions",unknown)
            chart(shown,"provider_preference","Stated provider preferences",unknown)
        else:
            chart(shown,field,title,unknown)
        if page=="Unmet Needs":
            chart(shown,"post_service_expectation","Post-service expectations",unknown)
        cards(scoped,tags,evidence,annotations,page)
    elif page=="Return Behaviour":
        for field,label in [("actual_repeat_status","Reported repeat behaviour"),("future_intention","Future intention"),
                            ("repeat_booking_outcome","Reported booking outcome"),("recovery_event","Service recovery events"),
                            ("customer_relationship","Customer relationship")]:
            chart(shown,field,label,unknown)
        subset = shown[shown.actual_repeat_status.ne(UNKNOWN) | shown.future_intention.ne(UNKNOWN)]
        cards(subset,tags,evidence,annotations,"behaviour")
        with st.expander("Analyse a separate booking cohort"):
            file = st.file_uploader("Booking cohort CSV",type="csv")
            as_of = st.date_input("Observation cutoff")
            if file:
                try:
                    st.dataframe(cohort_retention(pd.read_csv(file),as_of),hide_index=True)
                except (KeyError,ValueError) as exc:
                    st.error(str(exc))
    elif page=="Opportunities":
        entries = opportunities(shown,friction,evidence)
        if not entries:
            st.info(INSUFFICIENT)
        for entry in entries:
            with st.expander(f"{entry['opportunity']} · {entry['supporting_records']} records"):
                st.write(f"{entry['friction_share']:.1f}% of {entry['eligible_denominator']} filtered eligible records. "
                         "Records can carry more than one tag.")
                for field in ["source_distribution","category_distribution","customer_expectation","workaround","root_cause_hypothesis",
                    "affected_journey_stage","product_controllability","product_outcome","proposed_intervention","evidence_strength","limitations"]:
                    st.markdown(f"**{field.replace('_',' ').capitalize()}**")
                    st.write(entry[field])
                st.text(entry["quotes"])
    else:
        cols = st.columns(4)
        for col,key,label in zip(cols,["rules_only","ai_processed","ai_failed","ai_pending"],
                                 ["Rules used","AI processed","AI failures","AI pending"]):
            col.metric(label,manifest[key])
        st.caption("Run-level processing counts")
        if manifest.get("ai_development"):
            st.subheader("Ollama development checks")
            st.dataframe(pd.DataFrame(manifest["ai_development"]),hide_index=True,width="stretch")
        st.dataframe(pd.DataFrame(manifest["before_after"]),hide_index=True,width="stretch")
        st.caption("Before and after coverage uses the research-eligible population for each version.")
        field_validation(shown,data["sample"],annotations,tags,evidence_scope(data["evidence"],set(shown.record_id),{}))
        st.download_button("Download human validation history",pd.DataFrame(annotations).to_csv(index=False),"validation_history.csv")
        for filename,label in [("04_classified_dataset.xlsx","Classified workbook"),("12_ai_evidence_log.xlsx","Processing and quarantine"),
                               ("11_human_validation.xlsx","Validation sample")]:
            file = OUT/filename
            st.download_button(label,file.read_bytes(),filename)

