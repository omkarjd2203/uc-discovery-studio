"""Review-level analytics and independent behavioural signals for the studio."""
from collections import defaultdict
import re

import pandas as pd
import plotly.express as px
import streamlit as st

from behaviour_v2 import behaviour
from golden_ai import repeat_label, spans
from golden_schema import ABSENCE, OPTIONS, UNKNOWN
from cloud_runtime import has_evidence

ACTUAL={"Booked Again","Did Not Book Again"}
INTENT={"Willing to Return","Unwilling to Return"}
LENSES={
    "Expectations & needs":("customer_expectations","post_service_expectations"),
    "Service triggers & timing":("service_requirement_trigger","service_timing","service_frequency"),
    "Satisfaction":("satisfaction",),
    "Pain points":("customer_pain_points","negative_experience_drivers"),
    "Repeat behaviour":("actual_observed","future_observed"),
    "Return drivers & barriers":("explicit_retention_drivers","explicit_retention_barriers"),
    "Alternatives & off-app":("alternative_providers","alternative_action","specific_alternative_providers","off_app_behaviour","existing_workarounds"),
    "Customer segments":("service_category","service_subcategory","city","household_type","acquisition_channel","service_frequency","source"),
    "Unmet needs":("unmet_needs",),
    "Research questions":(),
}
SEGMENTS={"service_category":"Service category","service_subcategory":"Service subcategory","city":"City",
          "household_type":"Household type","acquisition_channel":"Acquisition channel","service_frequency":"Service frequency",
          "satisfaction":"Satisfaction","actual_observed":"Actual repeat behaviour","future_observed":"Future intention","source":"Source"}

def separate_behaviour(record):
    """Recognise explicit events independently of the frozen single-select answer."""
    parts=spans(record["original_review"])
    results=defaultdict(dict)
    for i,quote in enumerate(parts):
        context=" ".join(parts[max(0,i-2):i])
        label=repeat_label(quote,record,context)
        if label in ACTUAL:
            results["actual_observed"][label]=quote
        if label in INTENT:
            results["future_observed"][label]=quote
        signals=behaviour(quote,record["source"],record["evidence_type"]=="Public conversation")
        future=signals.get("future_intention",set())
        if "Positive" in future:
            results["future_observed"]["Willing to Return"]=quote
        if "Negative" in future:
            results["future_observed"]["Unwilling to Return"]=quote
        if "Conditional" in future:
            results["future_observed"]["Conditional intention"]=quote
        if re.search(r"\b(?:local (?:vendor|technician|plumber|provider|electrician)|competitor|whatsapp|neighbou?r|family|friend|myself|ourselves|direct professional)\b",quote,re.I):
            if re.search(r"\b(?:booked|hired|called|used|asked|contacted|did it|fixed it)\b",quote,re.I) and not re.search(
                r"\b(?:will|might|would|could|if|never|didn.t|did not|haven.t)\b",quote,re.I
            ):
                results["alternative_action"]["Actually used or contacted"]=quote
            elif re.search(r"\b(?:will|would|next time|plan to)\b",quote,re.I):
                results["alternative_action"]["Future intention"]=quote
            elif re.search(r"\b(?:consider|prefer|recommendation|suggest|could|thinking)\b",quote,re.I):
                results["alternative_action"]["Considered"]=quote
            else:
                results["alternative_action"]["Mentioned"]=quote
    return results

def add_signals(records,grouped):
    updated={}
    expanded={}
    for rid,(review,fields) in records.items():
        evidence=separate_behaviour(review)
        updated[rid]=(review,dict(fields,**{field:set(values) for field,values in evidence.items()}))
        expanded[rid]=list(grouped.get(rid,[]))+[
            dict(review_id=rid,field=field,label=label,evidence=quote,method="Rules baseline",claim="Explicit separately checked signal")
            for field,labels in evidence.items() for label,quote in labels.items()]
    return updated,expanded

def table_rows(records,rows,fields):
    grouped=defaultdict(dict)
    for row in rows:
        if row["field"] in fields and row["label"] not in ABSENCE and has_evidence(row):
            grouped[row["field"],row["label"]].setdefault(row["review_id"],row)
    return sorted(grouped.items(),key=lambda item:(-len(item[1]),item[0]))

def cross_tab(records,first,second,labels=None,limit=9):
    groups=defaultdict(set)
    categories=defaultdict(set)
    for rid,(_,values) in records.items():
        for a in values.get(first,{UNKNOWN}):
            categories[a].add(rid)
            for b in values.get(second,{UNKNOWN}):
                groups[a,b].add(rid)
    keys=sorted(categories,key=lambda a:(a==UNKNOWN,-len(categories[a]),a))[:limit]
    columns=labels or sorted({b for a,b in groups})
    return pd.DataFrame([[len(groups[a,b]) for b in columns] for a in keys],index=keys,columns=columns)

def visible_heatmap(frame,x,y):
    if frame.empty:
        st.info("Insufficient Evidence.")
        return
    st.plotly_chart(px.imshow(frame,color_continuous_scale="Blues",labels={"x":x,"y":y,"color":"Distinct reviews"},
                             text_auto=True),width="stretch")

def panel(records,rows,reports,render_findings,cite,ranked_evidence,mini_evidence):
    lens=st.selectbox("Research area",list(LENSES),key="customer_research_area")
    if lens=="Research questions":
        render_findings(records,reports)
        return
    total=len(records)
    fields=LENSES[lens]
    st.caption(f"{total:,} eligible reviews in the research scope. Counts use distinct review IDs. Multi-label findings can overlap.")
    if lens=="Satisfaction":
        counts={label:sum(label in v.get("satisfaction",{UNKNOWN}) for _,v in records.values()) for label in OPTIONS["Q3"]}
        st.plotly_chart(px.bar(x=list(counts.values()),y=list(counts),orientation="h",
                              labels={"x":"Reviews","y":"Classified satisfaction"}),width="stretch")
        dimension=st.selectbox("Compare satisfaction by",["service_category","source","city","rating"],
            format_func=lambda s:s.replace("_"," ").capitalize())
        visible_heatmap(cross_tab(records,dimension,"satisfaction",OPTIONS["Q3"]),"Satisfaction",dimension.replace("_"," "))
        count_scope=st.selectbox("Open evidence for satisfaction",list(counts))
        if count_scope==UNKNOWN:
            st.caption(f"{counts[UNKNOWN]} Unknown reviews. Open individual records in Evidence Explorer.")
        else:
            mini_evidence(count_scope,[(count_scope,{r["review_id"]:r for r in rows if r["field"]=="satisfaction" and
                r["label"]==count_scope and has_evidence(r)})],records,"research_satisfaction")
    elif lens=="Pain points":
        top=table_rows(records,rows,fields)
        labels=list(dict.fromkeys(label for (_,label),_ in top[:8]))
        visible_heatmap(cross_tab(records,"service_category","customer_pain_points",labels),"Recurring pain","Service")
        st.caption("A complaint can describe service friction without establishing that a customer stopped returning.")
    elif lens=="Repeat behaviour":
        a,b=st.columns(2)
        for col,field,labels in [(a,"actual_observed",[*sorted(ACTUAL),UNKNOWN]),(b,"future_observed",[*sorted(INTENT),"Conditional intention",UNKNOWN])]:
            with col:
                for label in labels:
                    n=sum(label in fields_available.get(field,{UNKNOWN}) for _,fields_available in records.values())
                    st.write(f"**{label}** · {n} of {total}")
        visible_heatmap(cross_tab(records,"satisfaction","actual_observed",[*sorted(ACTUAL),UNKNOWN]),"Actual behaviour","Satisfaction")
        st.caption("Separate signals can overlap within a review. A reported booking does not establish a qualifying completed repeat within 90 days.")
    elif lens=="Customer segments":
        export=[]
        for field,label in SEGMENTS.items():
            n=sum(bool(v.get(field,set())-ABSENCE) for _,v in records.values())
            export.append(dict(Segment=label,Known=n,Unknown=total-n,Scope=total))
        st.dataframe(pd.DataFrame(export),hide_index=True,width="stretch")
        dimension=st.selectbox("Compare groups",list(SEGMENTS),format_func=lambda f:SEGMENTS[f])
        visible_heatmap(cross_tab(records,dimension,"satisfaction",OPTIONS["Q3"]),"Satisfaction",SEGMENTS[dimension])
        st.caption("Single-digit or sparsely covered segments are exploratory.")
    elif lens=="Expectations & needs":
        visible_heatmap(cross_tab(records,"service_category","customer_expectations"),"General expectations","Service")
        st.caption("General expectations and post-completion expectations are reported separately.")
    elif lens=="Service triggers & timing":
        visible_heatmap(cross_tab(records,"service_category","service_requirement_trigger"),"Observed trigger","Service")
        st.caption("Service frequency describes the need. It does not measure time since a previous booking.")
    elif lens=="Return drivers & barriers":
        actual_counts={label:sum(label in values.get("actual_observed",set()) for _,values in records.values()) for label in ACTUAL}
        st.caption("Actual behaviour groups · "+ " · ".join(f"{label}: {n}" for label,n in sorted(actual_counts.items())))
        if min(actual_counts.values())<5:
            st.info("Insufficient Evidence for a reliable comparison between actual returners and non-returners.")
        st.caption("Future intention appears separately from reported behaviour. General complaints remain in Pain points.")
    ranked=table_rows(records,rows,fields)
    if lens=="Unmet needs":
        ranked=[item for item in ranked if len(item[1])>=2]
    if not ranked:
        st.info("Insufficient Evidence for a supported finding in this view.")
        return
    formatted=[]
    for (field,label),evidence in ranked:
        categories={s for rid in evidence for s in records[rid][1].get("service_category",{UNKNOWN})}
        direct=sum(bool(records[rid][1].get("explicit_retention_barriers",set())-{UNKNOWN}) for rid in evidence)
        formatted.append({"Field":field.replace("_"," ").capitalize(),"Finding":label,"Reviews":len(evidence),"Scope":total,
                          "Share":f"{len(evidence)/total:.1%}" if total else "—",
                          "Affected categories":", ".join(sorted(categories)),"Explicit barrier overlap":direct,
                          "Evidence strength":"Recurring" if len(evidence)>=2 else "Single report"})
    st.dataframe(pd.DataFrame(formatted),hide_index=True,width="stretch")
    picked=st.selectbox("Open supporting evidence",range(len(ranked)),format_func=lambda i:f"{ranked[i][0][1]} · {len(ranked[i][1])} reviews")
    (field,label),support=ranked[picked]
    for i,(rid,row) in enumerate(list(support.items())[:12]):
        cite(records[rid][0],row["evidence"],f"customer_research_{lens}_{i}")

