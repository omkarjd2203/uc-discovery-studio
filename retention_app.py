"""Unified retention research dashboard backed by six core fields and separate intelligence."""
import json
import re
from collections import defaultdict

import pandas as pd
import streamlit as st

from discovery import RQ
from golden_app import audit, download, meta, ratio
from golden_data import DATA, load_csv
from golden_schema import ABSENCE, FIELD_NAMES, QUESTIONS, SCHEMA_VERSION, UNKNOWN
from analytics_sections import experience_heatmap, journey_panel, methodology, opportunity_panel
from evaluation_dashboard import evaluation_dashboard
from discovery_reports import rank_opportunities, report_research
from studio_audit import compatible_checkpoint

SECTIONS={
    "Executive Overview":(),
    "Customer Expectations & Needs":("customer_expectations","service_requirement_trigger","unmet_needs","post_service_expectations"),
    "Customer Experience & Pain Points":("satisfaction","decision_drivers","customer_pain_points","positive_experience_drivers","negative_experience_drivers"),
    "Repeat-Booking Behaviour":("repeat_behaviour","time_between_bookings","repeat_category"),
    "Alternative Providers & Off-app Behaviour":("alternative_providers","existing_workarounds"),
    "Customer Segmentation":("service_category","service_subcategory","city","household_type","acquisition_channel","service_frequency"),
    "Business Metric Decomposition":(),
    "Opportunity Intelligence":(),
    "Research Findings":(),
    "Evidence Explorer":(),
    "Golden Dataset & AI Evaluation":(),
    "AI Methodology & Evidence Log":(),
    "Data Cleaning Audit":(),
}
FILTERS={
    "service_category":"Service category","service_subcategory":"Service subcategory","city":"City","source":"Source",
    "rating":"Rating","satisfaction":"Satisfaction","customer_expectations":"Customer expectations",
    "decision_drivers":"Decision drivers","repeat_behaviour":"Repeat behaviour","alternative_providers":"Alternative providers",
    "unmet_needs":"Unmet needs",
    "service_requirement_trigger":"Service trigger","customer_journey_stage":"Journey stage",
    "evidence_status":"Evidence status",
}
FINDINGS={
    "RQ1":(("post_service_expectations",),"Ask customers after completion what would make follow-up, warranty and support satisfactory."),
    "RQ2":(("service_requirement_trigger","service_frequency"),"Use service diaries and interviews to capture when needs arise and how urgent they are."),
    "RQ3":(("alternative_providers","existing_workarounds"),"Follow customers through a subsequent service need to distinguish consideration from actual provider choice."),
    "RQ4":(("repeat_behaviour","decision_drivers","explicit_retention_drivers","explicit_retention_barriers"),"Interview customers after their next actual booking decision and verify it against consented booking history."),
    "RQ5":(("alternative_providers","existing_workarounds"),"Ask customers to document referrals, off-app contact and bookings in a service diary."),
    "RQ6":(("repeat_behaviour","decision_drivers"),"Compare verified returners with customers who had another eligible need and chose an alternative."),
    "RQ7":(("service_category","city","household_type","acquisition_channel"),"Recruit comparable groups with known city, household and acquisition channel."),
    "RQ8":(("unmet_needs",),"Validate recurring needs with task interviews and test whether interventions change eligible repeat behaviour."),
}
EXTRAS={"service_subcategory","city","household_type","acquisition_channel","service_requirement_trigger",
        "service_frequency","time_between_bookings","repeat_category","post_service_expectations",
        "positive_experience_drivers","negative_experience_drivers","customer_pain_points","unmet_needs",
        "existing_workarounds","customer_journey_stage","root_cause_hypotheses","potential_product_opportunities"}

FILES=("review_inventory.csv","full_rules_labels.csv","full_ai_labels.csv","full_rules_additional.csv","full_ai_additional.csv")

EXTRA_CUES={
    "post_service_expectations":r"warrant|follow.up|after (?:the )?(?:service|repair)|resolve|fix the issue|customer support|refund",
    "service_requirement_trigger":r"needed|because|breakdown|stopped working|maintenance|emergency|occasion|festival",
    "service_timing":r"\b(?:same day|next day|tomorrow|urgent|\d+\s*(?:hours?|days?|weeks?|months?))\b",
    "service_frequency":r"every|weekly|monthly|yearly|annually|once (?:a|per)|twice (?:a|per)",
    "city":r"\b(?:live|living|stay|staying|based|booked|served|located)\b.{0,34}\b(?:in|at|near)\b",
    "household_type":r"\b(?:live alone|living alone|shared flat|family of|household of)\b",
    "acquisition_channel":r"found|discovered|heard about|recommended|referred|first saw",
    "unmet_needs":r"\b(?:want|need|expect|should|wish|unable|cannot|couldn.t|would like)\b",
    "explicit_retention_drivers":r"because|due to|since|reason",
    "explicit_retention_barriers":r"because|due to|since|reason",
    "existing_workarounds":r"\b(?:i|we|customer|poster)\b.{0,65}\b(?:called|fixed|hired|used|looked|asked|went|booked)\b",
    "off_app_behaviour":r"\blocal\b|whatsapp|neighbou?r|family|friend|independent|myself|ourselves|directly",
}

def admissible_extra(row,original):
    """Keep uncorroborated free-text model fields out of research aggregation."""
    quote=row["evidence"]
    field=row["field"]
    if row["answer"] in ABSENCE or not quote or quote not in original:
        return False
    cue=EXTRA_CUES.get(field)
    if cue and not re.search(cue,quote,re.I):
        return False
    if field=="post_service_expectations" and not re.search(
        r"\b(?:should|expect(?:ed|s)?|want|need|wish|must|promised|asked|please)\b",quote,re.I
    ):
        return False
    return True

@st.cache_data
def read_corpus(versions):
    inventory,checkpoint,_=compatible_checkpoint(DATA)
    rows={rid:dict(row,ai_status=checkpoint[rid][2] if rid in checkpoint else "Unattempted")
          for rid,row in inventory.items()}
    core={}
    for is_ai,batch in [(False,load_csv(DATA/FILES[1])),
                        (True,[row for core_rows,_,_,_ in checkpoint.values() for row in core_rows])]:
        for row in batch:
            if row.get("schema_version")!=SCHEMA_VERSION or row["review_id"] not in rows:
                continue
            if not is_ai or row["processing_status"]=="AI classified":
                core[row["review_id"],row["field"]]=row
    extra={}
    for is_ai,batch in [(False,load_csv(DATA/FILES[3])),
                        (True,[row for _,extra_rows,_,_ in checkpoint.values() for row in extra_rows])]:
        grouped=defaultdict(list)
        for row in batch:
            if row["review_id"] in rows and (not is_ai or row["processing_status"]=="AI classified"
                and admissible_extra(row,rows[row["review_id"]]["original_review"])):
                grouped[row["review_id"],row["field"]].append(row)
        if not is_ai:
            extra.update(grouped)
        else:
            for key,items in grouped.items():
                existing=[r for r in extra.get(key,[]) if r["answer"] not in ABSENCE]
                seen={(r["answer"],r["evidence"]) for r in existing}
                extra[key]=existing+[r for r in items if (r["answer"],r["evidence"]) not in seen]
    findings=defaultdict(list)
    values=defaultdict(lambda:defaultdict(set))
    for (rid,field),row in core.items():
        for label in json.loads(row["answer"]):
            values[rid][field].add(label)
        for label in json.loads(row["answer"]):
            per_label=[item["evidence"] for item in json.loads(row["annotations"] or "[]") if item["answer"]==label]
            findings[rid].append(dict(review_id=rid,field=field,label=label,evidence="\n".join(dict.fromkeys(per_label)),
                method=row["processing_status"],claim="Six-question field"))
    for (rid,field),evidence in extra.items():
        for row in evidence:
            answer=row["answer"] or UNKNOWN
            values[rid][field].add(answer)
            findings[rid].append(dict(review_id=rid,field=field,label=answer,evidence=row["evidence"],
                method=row["processing_status"],claim=row["claim_type"]))
    return {rid:(r,{**dict(values[rid]),"source":{r["source"] or UNKNOWN},
                    "evidence_status":{item["claim"] for item in findings[rid] if item["evidence"]} or {UNKNOWN},
                    "rating":{r["rating"] if r["rating"] not in {"","nan"} else UNKNOWN}}) for rid,r in rows.items()},dict(findings)

def reset_filters():
    for name in [*FILTERS,"from","to","search"]:
        st.session_state.pop("six_filter_"+name,None)

def filtered(records):
    filters={}
    with st.expander("Global filters",expanded=True):
        cols=st.columns(4)
        for i,(field,label) in enumerate(FILTERS.items()):
            values={v for _,meta_fields in records.values() for v in meta_fields.get(field,{UNKNOWN})}
            filters[field]=cols[i%4].multiselect(label,[*sorted(values-{UNKNOWN}),UNKNOWN],key=f"six_filter_{field}")
        x,y,z,r=st.columns([1,1,2,1])
        first=x.date_input("Date from",value=None,key="six_filter_from")
        last=y.date_input("Date to",value=None,key="six_filter_to")
        query=z.text_input("Find original review or ID",key="six_filter_search").strip().casefold()
        r.button("Clear All Filters",on_click=reset_filters)
    selected={}
    for rid,(row,fields) in records.items():
        if any(chosen and not set(chosen)&fields.get(field,{UNKNOWN}) for field,chosen in filters.items()):
            continue
        date=row["feedback_date"]
        if (first and (not date or date<first.isoformat())) or (last and (not date or date>last.isoformat())):
            continue
        if query and query not in (row["original_review"]+" "+row["input_id"]+" "+rid).casefold():
            continue
        selected[rid]=(row,fields)
    st.caption(f"{len(selected):,} filtered eligible reviews · {len(records):,} eligible overall")
    return selected

def show_original(records,rows,key):
    by_id=defaultdict(list)
    for row in rows:
        by_id[row["review_id"]].append(row)
    if not by_id:
        st.info("Insufficient Evidence")
        return
    rid=st.selectbox("Open original review",list(by_id),key=f"six_open_{key}",
                     format_func=lambda rid:meta(records[rid][0]))
    review=records[rid][0]
    st.text(review["original_review"])
    if review["source_url"].startswith(("https://","http://")):
        st.link_button("Open source",review["source_url"])
    tags=[{k:r[k] for k in ("field","label","evidence","method","claim")} for r in by_id[rid] if r.get("label")]
    if tags:
        st.dataframe(pd.DataFrame(tags),hide_index=True,width="stretch")
    if any(r["field"] in EXTRAS for r in by_id[rid] if r.get("field")):
        st.caption("Additional intelligence is outside human validation. Hypotheses require testing.")

def topics(records,findings,fields,key,include_unknown=False):
    groups=defaultdict(list)
    for row in findings:
        label=row["label"]
        if row["field"] in fields and (include_unknown or label not in ABSENCE):
            groups[row["field"],label].append(row)
    if not groups:
        st.info("Insufficient Evidence")
        return
    counts={k:len({r["review_id"] for r in rows}) for k,rows in groups.items()}
    keys=sorted(groups,key=lambda k:(-counts[k],k))
    st.dataframe(pd.DataFrame([{"Field":field.replace("_"," ").capitalize(),"Finding":label,"Reviews":counts[field,label],
        "Scope":len(records),"Share":ratio(counts[field,label],len(records))} for field,label in keys]),
        hide_index=True,width="stretch")
    st.caption("Counts use distinct review IDs and may overlap across labels.")
    pick=st.selectbox("Drill into a finding",keys,key=f"six_topic_{key}",format_func=lambda x:f"{x[1]} · {counts[x]} reviews")
    show_original(records,groups[pick],key)

def research(records,rows):
    key=st.selectbox("Research question",list(RQ),format_func=lambda k:RQ[k])
    fields,gap=FINDINGS[key]
    report=next(r for r in report_research(records,rows,{key:(fields,gap)}) if r["question_id"]==key)
    st.markdown(f"**Executive finding** · {report['finding']}")
    st.caption(f"{report['supporting_reviews']} of {report['denominator']} eligible reviews · "
               f"{report['share']:.1%} · {report['evidence_strength']}")
    evidence=[r for r in rows if r["field"] in fields and r["label"] not in ABSENCE]
    if key in {"RQ4","RQ6"}:
        actual={rid for rid,(_,fields) in records.items() if fields.get("repeat_behaviour",set())&{"Booked Again","Did Not Book Again"}}
        evidence=[r for r in evidence if r["review_id"] in actual]
        if key=="RQ4":
            import re
            evidence=[r for r in evidence if r["field"]=="decision_drivers" and re.search(
                r"\b(?:booked|returned|used|did not book|didn.t book).{0,30}\b(?:again|back)?\b.{0,16}\bbecause\b",
                r["evidence"],re.I)]
        if key=="RQ6":
            patterns={name:sum(name in fields.get("repeat_behaviour",set()) for _,fields in records.values())
                      for name in ("Booked Again","Did Not Book Again")}
            st.write(" · ".join(f"{label} {n}" for label,n in patterns.items()))
            if not all(patterns.values()):
                st.info("Insufficient Evidence for a comparison between actual returners and non-returners.")
    if key=="RQ7":
        covered={field:sum(bool(values.get(field,set())-{UNKNOWN}) for _,values in records.values()) for field in fields}
        st.dataframe(pd.DataFrame([{"Field":f,"Known":n,"Scope":len(records)} for f,n in covered.items()]),hide_index=True)
        st.caption("Sparse context prevents reliable comparisons across all requested segments.")
    if key in {"RQ3","RQ5"}:
        st.caption("Alternatives can reflect consideration or use. Consult the original wording before drawing a behavioural conclusion.")
    count=len({r["review_id"] for r in evidence})
    st.metric("Reviews supporting this question",count)
    st.caption(f"{count} of {len(records)} eligible reviews in current scope. Review data is self-selected and cannot establish population behaviour or causation.")
    topics(records,evidence,fields,f"research_{key}")
    st.write(f"**Primary research gap** · {gap}")

def main():
    st.subheader("Retention Research")
    page=st.selectbox("Research section",list(SECTIONS),key="six_section")
    if page=="Data Cleaning Audit":
        audit()
        return
    if page=="Golden Dataset & AI Evaluation":
        st.markdown("[Open blind Human Validation](?view=validation)")
        evaluation_dashboard()
        return
    if page=="AI Methodology & Evidence Log":
        methodology()
        return
    versions=tuple((DATA/f).stat().st_mtime_ns if (DATA/f).exists() else 0 for f in FILES)
    corpus,findings=read_corpus(versions)
    if not corpus:
        st.info("Generate the cleaning inventory and six-question rules baseline first.")
        return
    records=filtered(corpus)
    rows=[r for rid in records for r in findings.get(rid,())]
    if page=="Executive Overview":
        repeat=sum("Booked Again" in o.get("repeat_behaviour",set()) for _,o in records.values())
        intention=sum(bool(o.get("repeat_behaviour",set())&{"Willing to Return","Unwilling to Return"}) for _,o in records.values())
        cleaning=json.loads((DATA/"cleaning_manifest.json").read_text(encoding="utf8"))
        progress=DATA/"ai_processing_progress.json"
        p=json.loads(progress.read_text(encoding="utf8")) if progress.exists() else {}
        ranked=rank_opportunities(records,rows)
        metrics=[("Raw reviews",cleaning["raw"]),("InstaHelp excluded",cleaning["exclusion_reasons"].get("InstaHelp or mixed InstaHelp",0)),
            ("Other exclusions",cleaning["excluded"]-cleaning["exclusion_reasons"].get("InstaHelp or mixed InstaHelp",0)),
            ("Eligible in scope",len(records)),("Explicit repeat bookings",repeat),("Stated future intentions",intention),
            ("Frozen golden reviews",cleaning["golden_count"]),("Evidence-supported opportunities in scope",len(ranked))]
        evaluation_path=DATA/"golden_evaluation_summary.json"
        if evaluation_path.exists():
            from evaluation_dashboard import pct
            e=json.loads(evaluation_path.read_text(encoding="utf8"))
            metrics.extend([("Strict golden agreement",pct(e["strict_agreement"])),
                            ("Informative golden agreement",pct(e["informative_agreement"]))])
        metrics.append(("Full corpus AI classified",f"{p.get('successful',0)}/{len(corpus)}"))
        for index in range(0,len(metrics),4):
            for col,(label,value) in zip(st.columns(4),metrics[index:index+4]):
                col.metric(label,value)
        if ranked:
            st.write("**Leading opportunities in the selected scope**")
            for item in ranked[:3]:
                st.write(f"{item['opportunity']} · {item['supporting_reviews']} of {len(records)} reviews · {item['score']}/81")
        st.caption("Review counts describe the selected sample. They do not estimate the eligible 90-day repeat-booking rate.")
        ai=load_csv(DATA/"full_ai_labels.csv")
        complete={r["review_id"] for r in ai if r.get("schema_version")==SCHEMA_VERSION and r["processing_status"]=="AI classified"}
        errors={r["review_id"] for r in ai if r.get("schema_version")==SCHEMA_VERSION and r["processing_status"] in {"AI partial","AI failed"}}
        st.caption(f"AI coverage in scope · {len((complete-errors)&records.keys())} processed · {len(errors&records.keys())} with errors. Other fields use the labelled rules baseline.")
        if errors&records.keys():
            with st.expander("View AI errors"):
                st.dataframe(pd.DataFrame([{"Review ID":r["input_id"],"Field":r["field"],"Error":r["error"]} for r in ai
                    if r["review_id"] in errors&records.keys() and r["error"]]),hide_index=True,width="stretch")
        topics(records,rows,("repeat_behaviour","decision_drivers","unmet_needs"),"overview")
    elif page=="Evidence Explorer":
        known={r["review_id"] for r in rows}
        blank=[dict(review_id=rid,field="",label="",evidence="",method="",claim="") for rid in records if rid not in known]
        show_original(records,rows+blank,"explorer")
        download(DATA/"full_rules_labels.csv","Download six-question rules results")
        download(DATA/"full_rules_additional.csv","Download additional rules fields")
        download(DATA/"full_ai_labels.csv","Download full AI classifications")
        download(DATA/"full_ai_additional.csv","Download AI-only additional intelligence")
    elif page=="Opportunity Intelligence":
        opportunity_panel(records,rows,show_original,len(corpus))
    elif page=="Business Metric Decomposition":
        journey_panel(records,rows,show_original)
    elif page=="Research Findings":
        research(records,rows)
    else:
        if page=="Repeat-Booking Behaviour":
            experience_heatmap(records,rows,show_original)
        unknown=st.toggle("Include Unknown outcomes and no mentioned alternatives")
        topics(records,rows,SECTIONS[page],page,unknown)

