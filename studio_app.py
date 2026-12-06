"""Opportunity-first interface for the local Urban Company research project."""
import html
import json
from urllib.parse import urlparse

import pandas as pd
import streamlit as st

from discovery_v2 import norms
from golden_data import DATA
from studio_intelligence import POSITIVE, THEMES, apply_current_inventory, corpus_evidence, latent_index, opportunity_rows, question_scope, retrieve
from workspace_v2 import OUT, load

CSS = """
<style>
.stApp {background:#f4f6fa;color:#17253b}
[data-testid=stHeader] {background:transparent}
[data-testid=stMainBlockContainer] {max-width:1400px;padding:2rem 3rem 4rem}
[data-testid=stMetric] {background:white;border:1px solid #e0e6ef;padding:16px 18px;border-radius:13px}
button[kind=segmented_controlActive] {color:#1a507d;border-color:#4b7aa8;background:#e8f1fb}
.hero {background:#172a43;color:white;padding:28px 32px;border-radius:17px;margin-bottom:14px}
.hero h1 {color:white;font-size:2.15rem;letter-spacing:-.04em;margin:0;padding:0}
.hero p {font-size:1rem;color:#cbdaef;margin:.55rem 0 0}
.op {background:#fff;border:1px solid #dfe7f0;border-radius:14px;padding:18px 20px;min-height:230px}
.op .route {color:#365777;font-weight:650;font-size:.82rem}
.op h3 {margin:.4rem 0;padding:0;font-size:1.16rem;color:#172a43}
.op p {margin:.5rem 0;color:#465670;font-size:.93rem}
.op strong {font-size:1.14rem;color:#172a43}
.op small {font-size:.82rem;color:#576987}
.bar {height:6px;background:#e6edf6;border-radius:6px;margin:.8rem 0}
.fill {background:#2b689f;height:6px;border-radius:6px}
.quotation {background:white;border:1px solid #e2e8f1;border-left:4px solid #658eb8;border-radius:9px;margin:.45rem 0;padding:12px 16px}
.quotation blockquote {color:#17253b;padding:0;border:0;margin:6px 0;white-space:pre-wrap}
.quotation small {color:#49627e;font-weight:600}
@media (max-width:800px) {
 [data-testid=stMainBlockContainer] {padding:1rem}
 [data-testid=stHorizontalBlock] {flex-wrap:wrap}
 [data-testid=stColumn] {min-width:235px}
}
</style>
"""
def e(value):
    return html.escape(str(value))

def csv_bytes(frame):
    safe = frame.copy()
    for field in safe.select_dtypes(include=["object","str"]):
        safe[field] = safe[field].map(lambda value:"'"+value if isinstance(value,str)
            and value.lstrip().startswith(("=","+","-","@")) else value)
    return safe.to_csv(index=False)

@st.cache_resource
def intelligence(snapshot, modified, inventory_modified=0):
    data = load(snapshot,modified)
    master = pd.concat([data["master"],data["removed"]],ignore_index=True).fillna("")
    master = apply_current_inventory(master,DATA)
    evidence = corpus_evidence(master,data["friction"],data["tags"])
    retained = master[master.tier.isin(["A","B","C"])]
    manifest_path=DATA/"cleaning_manifest.json"
    manifest=json.loads(manifest_path.read_text(encoding="utf8")) if manifest_path.exists() else data["manifest"]
    return master,evidence,latent_index(retained,evidence),manifest

def reset():
    for key in ("studio_sources","studio_services","studio_ratings","studio_search","studio_view"):
        st.session_state.pop(key,None)

def scope(master,page):
    with st.container(border=True):
        a,b,c,d = st.columns([1.25,1.6,1,0.65])
        sources = a.multiselect("Source", sorted(master.source.unique()),key="studio_sources",
            placeholder="All sources")
        services = b.multiselect("Service",sorted({s for v in master.service_category for s in norms(v)}),
            key="studio_services",placeholder="All services")
        view = c.selectbox("Scope",["All retained feedback","Research eligible","General experience","Excluded rows","Entire workbook"],key="studio_view")
        d.button("Reset filters",on_click=reset)
        with st.expander("Search and rating filters",expanded=page=="Review explorer"):
            x,y = st.columns([3,1.3])
            search = x.text_input("Find text or record ID",placeholder="e.g. gas refill, technician or UC-0552",key="studio_search")
            ratings = y.multiselect("Stars",["5","4","3","2","1","Unrated"],key="studio_ratings",
                placeholder="All ratings")
    tiers = {
        "All retained feedback":"ABC", "Research eligible":"AB", "General experience":"C",
        "Excluded rows":"D", "Entire workbook":"ABCD",
    }
    result = master[master.tier.isin(list(tiers[view]))]
    if sources:
        result = result[result.source.isin(sources)]
    if services:
        result = result[result.service_category.map(lambda v:bool(set(norms(v)) & set(services)))]
    if ratings:
        def rating_name(value):
            return "Unrated" if str(value).casefold() in {"","unknown","nan"} else str(int(float(value)))
        result = result[result.rating.map(rating_name).isin(ratings)]
    if search.strip():
        searchable = result[["text","input_id"]].astype(str).agg(" ".join,axis=1).str.casefold()
        for word in search.casefold().split():
            result = result[searchable.reindex(result.index).str.contains(word,regex=False)]
    st.caption(f"{len(result):,} matching records · {result.tier.isin(list('ABC')).sum():,} retained")
    return result

def representative(evidence,records,limit=4):
    table = evidence.merge(records[["record_id","source","input_id","service_category","evidence_type","source_url"]],on="record_id")
    table = table[table.quote.str.len().ge(18)].copy()
    table["rank"] = (table.quote.str.len().clip(upper=220)-110).abs()
    table["rank"] += table.evidence_type.eq("Public conversation")*30
    table = table.sort_values(["rank","input_id"])
    diverse = table.drop_duplicates("source").head(limit)
    return pd.concat([diverse,table.loc[~table.index.isin(diverse.index)]]).drop_duplicates("record_id").head(limit)

def citation(row):
    return f"{row.input_id or row.record_id} · {row.source}" + (" · Conversation summary" if row.evidence_type=="Public conversation" else "")

def quotes(evidence,records,limit=4):
    for row in representative(evidence,records,limit).itertuples():
        url = row.source_url
        source = f' · <a href="{e(url)}" target="_blank" rel="noopener">Source</a>' if urlparse(url).scheme in {"http","https"} else ""
        st.markdown(f'<div class="quotation"><small>{e(citation(row))}{source}</small>'
                    f'<blockquote>{e(row.quote)}</blockquote></div>',unsafe_allow_html=True)

def open_opportunity(key):
    st.session_state.focus_opportunity = key
    st.session_state.studio_page = "Opportunities"

def overview(records,evidence,ranked,manifest):
    cols = st.columns(4)
    problem_ids = set(evidence.loc[evidence.kind.eq("Opportunity"),"record_id"])
    for col,label,value in zip(cols,["Feedback in scope","Records with a specific issue or request","Recurring opportunities","Sources in scope"],
            [len(records),len(problem_ids),len(ranked),records.source.nunique()]):
        col.metric(label,f"{value:,}")
    if not ranked:
        st.info("Insufficient evidence for recurring opportunities in this view.")
        return
    st.subheader("Highest-reach opportunities")
    st.caption("Ranked by unique supporting records. One record can support several opportunities.")
    columns = st.columns(3)
    max_count = ranked[0]["n"]
    for col, item in zip(columns,ranked[:3]):
        theme = item["theme"]
        with col:
            st.markdown(f'<div class="op"><div class="route">{e(theme.stage)}</div><h3>{e(theme.name)}</h3>'
                        f'<div class="bar"><div class="fill" style="width:{100*item["n"]/max_count:.1f}%"></div></div>'
                        f'<strong>{item["n"]}</strong> supporting records <small>· {item["share"]:.1%} of scope</small>'
                        f'<p>{e(theme.action)}</p></div>',unsafe_allow_html=True)
            st.button("View evidence and measure",key=f"jump_{item['key']}",on_click=open_opportunity,args=(item["key"],))
    top = ranked[0]
    source_top = []
    for source, group in records.groupby("source"):
        if len(group) < 20:
            continue
        scoped = opportunity_rows(group,evidence[evidence.record_id.isin(group.record_id)])
        if scoped:
            leader = scoped[0]
            source_top.append(f"**{source}** · {leader['theme'].name.lower()} ({leader['n']} of {len(group)} retained records)")
    if source_top:
        st.markdown("**What leads within each source**")
        for finding in source_top:
            st.write(finding)
    a,b = st.columns([1.6,1])
    with a:
        st.subheader("What customers describe")
        quotes(top["evidence"],records,3)
    with b:
        st.subheader("What customers value")
        kinds = evidence[evidence.kind.eq("Strength")]
        positives = kinds.groupby("topic").record_id.nunique().sort_values(ascending=False)
        if positives.empty:
            st.info("Insufficient evidence for positive themes in this view.")
        else:
            for field,n in positives.items():
                st.write(f"**{field}** · {n} records")
            quotes(kinds[kinds.topic.eq(positives.index[0])],records,1)
    with st.expander("Workbook coverage and interpretation"):
        st.write(f"All {manifest['raw']} workbook rows are represented. "
                 f"{manifest['raw']-manifest['excluded']} are retained and {manifest['excluded']} are excluded.")
        st.write("The sources cover different periods and use convenience sampling. Review counts describe this workbook. "
                 "They do not establish customer-wide issue rates, changes over time or causal effects.")
        src = records.assign(date=pd.to_datetime(records.feedback_date,errors="coerce"))
        profile = src.groupby("source").agg(records=("record_id","nunique"),first_review=("date","min"),last_review=("date","max"))
        st.dataframe(profile,width="stretch")

def opportunity_view(records,ranked):
    if not ranked:
        st.info("Insufficient evidence for recurring opportunities in this view.")
        return
    lookup = {item["key"]:item for item in ranked}
    keys = list(lookup)
    focus = st.session_state.pop("focus_opportunity",None)
    if focus in keys:
        st.session_state["opportunity_choice"] = focus
    selector,body = st.columns([1,2.15])
    with selector:
        key = st.radio("Prioritized opportunities",keys,key="opportunity_choice",
                       format_func=lambda k:f"{THEMES[k].name} · {lookup[k]['n']}")
        st.caption("Priority uses supporting record count, then source breadth. Product impact requires testing.")
    item = lookup[key]
    theme = item["theme"]
    with body:
        st.caption(f"{theme.stage} · {theme.owner}")
        st.subheader(theme.name)
        st.write(theme.problem)
        one,two = st.columns(2)
        one.metric("Supporting records",item["n"])
        two.metric("Share of retained feedback",f"{item['share']:.1%}",help=f"{item['n']} out of {item['denominator']} retained records in scope")
        st.markdown("**Proposed improvement**")
        st.write(theme.action)
        st.markdown("**Measure in a pilot**")
        st.write(theme.measure)
        st.markdown("**Customer evidence**")
        quotes(item["evidence"],records,5)
        with st.expander("Source and service breakdown",expanded=True):
            src = pd.DataFrame([dict(Source=s,Supporting=n,Scope_records=item["source_bases"][s]) for s,n in item["sources"].items()])
            st.dataframe(src,hide_index=True,width="stretch")
            st.caption(f"{item['unknown_category']} supporting records have no identified service category.")
            if item["categories"]:
                st.dataframe(pd.Series(item["categories"],name="Supporting records"),width="stretch")
        st.caption("The proposed change and pilot measure are product hypotheses. The supporting count reflects observed feedback.")
        matches = item["evidence"].merge(records[["record_id","input_id","source","source_url"]],on="record_id")
        st.download_button("Download supporting evidence",csv_bytes(matches),"supporting_evidence.csv")

def evidence_view(records,evidence):
    theme = st.selectbox("Evidence theme",["All feedback",*THEMES,*POSITIVE],
        format_func=lambda value:THEMES[value].name if value in THEMES else value)
    if theme != "All feedback":
        records = records[records.record_id.isin(evidence.loc[evidence.topic.eq(theme),"record_id"])]
    st.caption(f"{len(records)} records")
    if records.empty:
        st.info("No records match the current filters.")
        return
    view = records[["input_id","source","rating","sentiment","service_category","tier","text"]]
    table = st.dataframe(view.rename(columns={"input_id":"Record","text":"Feedback"}),hide_index=True,
        width="stretch",height=405,on_select="rerun",selection_mode="single-row",
        column_config={"Feedback":st.column_config.TextColumn(width="large")})
    if table.selection.rows:
        record = records.iloc[table.selection.rows[0]]
        st.subheader(record.input_id or record.record_id)
        st.caption(f"{record.source} · {record.service_category} · " +
                   ("Conversation summary" if record.evidence_type=="Public conversation" else record.evidence_type))
        st.text(record.text)
        url = record.source_url
        if urlparse(url).scheme in {"http","https"}:
            st.link_button("Open original source",url)
        if record.exclusion_reason:
            st.caption(record.exclusion_reason)
        topics = evidence.loc[evidence.record_id.eq(record.record_id),"topic"]
        if len(topics):
            st.write(" · ".join(THEMES[key].name if key in THEMES else key for key in topics))
    st.download_button("Download filtered feedback",csv_bytes(view),"filtered_feedback.csv")

def ask_view(records,evidence,ranked,index):
    st.subheader("Ask the evidence")
    st.caption("Search the review corpus using local semantic retrieval. Answers cite matching feedback and use current filter counts.")
    q = st.text_input("What do you want to understand?",placeholder="Why do customers complain about the price after booking?")
    if not q.strip():
        st.write("Try **Why can’t customers reach support?** or **Same technician dobara book karne mein kya dikkat hai?**")
        return
    scoped,services = question_scope(q,records)
    if services:
        st.caption("Service scope · " + ", ".join(sorted(services)))
        records = scoped
        evidence = evidence[evidence.record_id.isin(records.record_id)]
        ranked = opportunity_rows(records,evidence)
    ids,topics = retrieve(q,index,records,evidence)
    if not ids:
        st.info("Insufficient evidence for that question in the current scope.")
        return
    matching = [item for item in ranked if item["key"] in topics] if topics else (ranked[:3] if services else [])
    if matching:
        for item in matching:
            st.markdown(f"**{item['theme'].name}** · {item['n']} of {item['denominator']} retained records")
            st.write(item["theme"].problem)
            st.caption("Possible improvement")
            st.write(item["theme"].action)
            quotes(item["evidence"],records,2)
    else:
        st.write("Related feedback. The corpus has insufficient evidence for a reliable aggregate answer to this wording.")
        quotes(records[records.record_id.isin(ids)].assign(quote=lambda r:r.analysis_text.str.slice(0,420)),records,6)

def main():
    st.set_page_config(page_title="Urban Company · Customer Intelligence",layout="wide")
    st.markdown(CSS,unsafe_allow_html=True)
    st.markdown('<section class="hero"><h1>Customer Intelligence</h1>'
                '<p>Urban Company · Customer evidence and product opportunities</p></section>',
                unsafe_allow_html=True)
    nav,archive = st.columns([4,1])
    if "studio_page" not in st.session_state:
        st.session_state.studio_page = "Human Validation" if st.query_params.get("view")=="validation" else "Retention research"
    page = nav.segmented_control("Workspace",["Retention research","Human Validation","Overview","Opportunities",
        "Review explorer","Ask the data"],key="studio_page",label_visibility="collapsed") or "Retention research"
    archive.markdown("[Research archive](?view=archive)")
    if page=="Human Validation":
        from golden_app import human_validation

        human_validation()
        return
    if page=="Retention research":
        from retention_app import main as retention_research

        retention_research()
        return
    snapshot = OUT/"dashboard.sqlite"
    if not snapshot.exists():
        st.error("Run python discovery.py to generate the classified research snapshot.")
        return
    inventory=DATA/"review_inventory.csv"
    master,evidence,index,manifest = intelligence(str(snapshot),snapshot.stat().st_mtime_ns,
        inventory.stat().st_mtime_ns if inventory.exists() else 0)
    records = scope(master,page)
    retained = records[records.tier.isin(["A","B","C"])]
    evidence = evidence[evidence.record_id.isin(retained.record_id)]
    ranked = opportunity_rows(retained,evidence)
    if page=="Overview":
        overview(retained,evidence,ranked,manifest)
    elif page=="Opportunities":
        opportunity_view(retained,ranked)
    elif page=="Review explorer":
        evidence_view(records,evidence)
    else:
        ask_view(retained,evidence,ranked,index)

