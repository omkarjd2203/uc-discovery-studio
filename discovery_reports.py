"""Evidence-linked opportunity ranking and research exports."""
import json
from collections import Counter, defaultdict

from golden_data import DATA, atomic_csv, load_csv
from golden_schema import ABSENCE
from cloud_runtime import has_evidence
from studio_intelligence import THEMES

STAGES={
    "Appointment and delivery":"Service is completed",
    "After service":"Completed anchor booking",
    "Price and booking":"Booking is confirmed",
    "Repeat service":"Urban Company is considered",
    "Product ownership":"Completed anchor booking",
}
CONTROLS={"price":3,"support":2,"appointment":1,"refund":3,"slots":2,"app":3,"continuity":2,"repair":2,
          "product":2,"execution":1}
ACTUAL={"Booked Again","Did Not Book Again"}

def rank_opportunities(records,findings):
    groups=defaultdict(dict)
    lookup={tag:key for key,theme in THEMES.items() for tag in theme.tags}
    for row in findings:
        if row["field"] not in {"customer_pain_points","unmet_needs"} or not has_evidence(row) or row["review_id"] not in records:
            continue
        issue=row["label"]
        if issue in ABSENCE:
            continue
        key=lookup.get(issue,issue)
        groups[key].setdefault(row["review_id"],row)
    output=[]
    for key,evidence in groups.items():
        if len(evidence)<2:
            continue
        issue=THEMES.get(key)
        ids=list(evidence)
        values=[records[rid] for rid in ids]
        sources={review["source"] for review,_ in values}
        segments=Counter(value for _,fields in values for value in fields.get("service_category",()) if value not in ABSENCE)
        reach=3 if len(ids)>=15 and len(segments)>=2 else 2 if len(ids)>=5 else 1
        related_paths=[row for row in findings if row["review_id"] in evidence and row["field"] in
            {"explicit_retention_drivers","explicit_retention_barriers"} and row["label"] not in ABSENCE and has_evidence(row)]
        behaviours=[rid for rid in ids if records[rid][1].get("repeat_behaviour",set())&ACTUAL]
        intent=[rid for rid in ids if "Unwilling to Return" in records[rid][1].get("repeat_behaviour",set())]
        direct={r["review_id"] for r in related_paths if r["review_id"] in behaviours and
                ((r.get("evidence_key") is not None and r["evidence_key"]==evidence[r["review_id"]].get("evidence_key")) or
                 (r["evidence"] and r["evidence"]==evidence[r["review_id"]]["evidence"]))}
        impact=3 if len(direct)>=2 else 2 if behaviours or intent else 1
        confidence=3 if len(sources)>1 and len(ids)>=8 else 2 if len(ids)>=4 or len(sources)>1 else 1
        control=CONTROLS.get(key,1)
        workarounds=sorted({value for _,fields in values for value in fields.get("existing_workarounds",()) if value not in ABSENCE})
        positives=[rid for rid in ids if "Satisfied" in records[rid][1].get("satisfaction",())]
        chosen=sorted(evidence.values(),key=lambda row:abs(len(row["evidence"])-125))[:4]
        output.append(dict(opportunity_id=key,opportunity=issue.name if issue else key,
            problem=issue.problem if issue else key,
            segment=", ".join(f"{s} ({n})" for s,n in segments.most_common(3)) or "Service segment insufficient",
            journey_stage=STAGES.get(issue.stage,"Stage requires investigation") if issue else "Stage requires investigation",
            customer_need=issue.name if issue else f"Reduce the reported issue: {key.lower()}.",
            supporting_reviews=len(ids),denominator=len(records),share=len(ids)/len(records),
            review_ids=[records[rid][0]["input_id"] or rid for rid in ids],
            quotes=[dict(review_id=records[row["review_id"]][0]["input_id"] or row["review_id"],quote=row["evidence"],
                         source=records[row["review_id"]][0]["source"]) for row in chosen],
            contradictory=f"{len(positives)} supporting reviews also contain positive overall satisfaction; inspect the originals."
                if positives else "No contrasting overall satisfaction in the supporting group. Check positive cases in primary research.",
            workaround=", ".join(workarounds) or "Insufficient Evidence",
            hypothesis="Investigate whether this reported failure reflects a policy, product workflow or operational dependency.",
            product_outcome=issue.measure if issue else "Reduce observed instances of this problem in a monitored pilot.",
            impact_hypothesis="Test effects on eligible 90-day repeat behaviour using linked booking cohorts.",
            dependencies=issue.owner if issue else "Owner and operating dependencies to be established",
            primary_research="Interview customers with the reported problem, then follow their next eligible service need.",
            reach=reach,impact=impact,confidence=confidence,controllability=control,score=reach*impact*confidence*control,
            reach_reason=f"{len(ids)} supporting reviews across {len(segments)} observed service categories. Review reach proxy.",
            impact_reason=f"{len(direct)} directly linked actual decisions, {len(behaviours)} actual behaviour and "
                f"{len(intent)} negative-intent records overlap. Causal impact is unmeasured.",
            confidence_reason=f"{len(ids)} distinct review IDs across {len(sources)} sources. Human accuracy does not transfer to additional fields.",
            controllability_reason={1:"Operational or external dependency needs review.",2:"Product can address part of the journey. Delivery depends on operations.",
                3:"A product workflow can directly change the experience."}[control],
            evidence=evidence))
    return sorted(output,key=lambda x:(-x["score"],-x["supporting_reviews"],x["opportunity"]))

def serialize_opportunities(opportunities):
    return [{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v
              for k,v in o.items() if k!="evidence"}|{"rank":i} for i,o in enumerate(opportunities,1)]

def report_research(records,rows,mapping):
    output=[]
    for key,(fields,gap) in mapping.items():
        useful=[r for r in rows if r["field"] in fields and r["label"] not in ABSENCE and has_evidence(r)]
        if key=="RQ4":
            useful=[r for r in useful if r["field"] in {"explicit_retention_drivers","explicit_retention_barriers"}]
        if key=="RQ6":
            eligible={rid for rid,(_,fields) in records.items() if fields.get("repeat_behaviour",set())&ACTUAL}
            useful=[r for r in useful if r["review_id"] in eligible]
        groups=defaultdict(set)
        for item in useful:
            groups[item["label"]].add(item["review_id"])
        if key=="RQ8":
            groups={label:ids for label,ids in groups.items() if len(ids)>=2}
            useful=[r for r in useful if r["label"] in groups]
        ids={r["review_id"] for r in useful}
        ranked=sorted(groups,key=lambda label:(-len(groups[label]),label))
        finding="; ".join(f"{label} ({len(groups[label])})" for label in ranked[:4]) if ids else "Insufficient Evidence"
        if key=="RQ6" and len({label for label in groups if label in ACTUAL})<2:
            finding="Insufficient Evidence for a comparison of actual returners and non-returners"
        examples=[]
        for label in ranked[:4]:
            row=next(r for r in useful if r["label"]==label)
            record=records[row["review_id"]][0]
            examples.append(dict(review_id=record["input_id"] or row["review_id"],source=record["source"],quote=row["evidence"]))
        flag="Small group" if len(ids)<5 else "Recurring in this review sample"
        output.append(dict(question_id=key,finding=finding,supporting_reviews=len(ids),denominator=len(records),
            share=len(ids)/len(records) if records else 0,review_ids=[records[rid][0]["input_id"] or rid for rid in sorted(ids)],
            quotes=examples,evidence_strength=flag,contradictory_evidence="Inspect source and experience variation. A lack of contradictory reviews is not confirmation.",
            business_relevance="Use these reports to frame hypotheses about barriers to an eligible follow-on booking.",
            limit="Public feedback is a convenience sample. Actual eligible bookings and mature cohorts are unavailable.",
            primary_research=gap))
    return output

def export_reports(path=DATA):
    from retention_app import FINDINGS, read_corpus
    records,grouped=read_corpus(())
    rows=[row for findings in grouped.values() for row in findings]
    opportunities=rank_opportunities(records,rows)
    result=serialize_opportunities(opportunities)
    if result:
        atomic_csv(path/"opportunity_prioritisation.csv",result,list(result[0]))
    findings=report_research(records,rows,FINDINGS)
    (path/"research_findings.json").write_text(json.dumps(findings,indent=2,ensure_ascii=False),encoding="utf8")
    eligible=[record for record,_ in records.values()]
    if eligible:
        atomic_csv(path/"cleaned_eligible_reviews.csv",eligible,list(eligible[0]))
    behaviour=Counter((next(iter(fields.get("satisfaction",{"Unknown"}))),
                       next(iter(fields.get("repeat_behaviour",{"Unknown"})))) for _,fields in records.values())
    breakdown=[dict(satisfaction=satisfaction,repeat_behaviour=repeat,n=n,denominator=len(records),
                    fraction=rate) for (satisfaction,repeat),n in behaviour.items() for rate in [n/len(records)]]
    atomic_csv(path/"satisfaction_repeat_behaviour.csv",breakdown,
               ["satisfaction","repeat_behaviour","n","denominator","fraction"])
    by_stage=[dict(stage=o["journey_stage"],opportunity=o["opportunity"],reviews=o["supporting_reviews"],
                   denominator=o["denominator"],controllability=o["controllability_reason"],hypothesis=o["impact_hypothesis"])
              for o in opportunities]
    atomic_csv(path/"journey_barriers.csv",by_stage,["stage","opportunity","reviews","denominator","controllability","hypothesis"])
    items=["# Urban Company research summary","",
           f"Scope: {len(records)} eligible reviews. This report uses the rules baseline and any completed AI fields available at export.",
           "Review evidence does not measure the actual 90-day repeat rate.","","## Research findings",""]
    items += [f"- {r['question_id']} · {r['finding']} · {r['supporting_reviews']}/{r['denominator']} reviews." for r in findings]
    items += ["","## Leading opportunity hypotheses",""]
    items += [f"- {o['opportunity']} · {o['supporting_reviews']}/{o['denominator']} reviews · {o['score']}/81. {o['primary_research']}"
              for o in opportunities[:3]]
    current=path/"golden_evaluation_summary.json"
    if current.exists():
        e=json.loads(current.read_text(encoding="utf8"))
        items += ["","## Golden Dataset evaluation","",
                  f"- {e['evaluation_stage']} on {e['human_reviews']} frozen human-reviewed records.",
                  f"- {e['exact_matches']} exact matches across {e['comparable']} comparable assessments. "
                  f"{e['failed']} fields failed or were partial.",
                  f"- Informative answers: {e['informative_matches']}/{e['informative_count']} matched.",
                  f"- Quote linkage: {e['grounded_claims']}/{e['evidence_claims']} substantive AI labels. "
                  "Quote linkage does not establish semantic correctness.",
                  "- Repeat history and eligibility should be verified with linked cohort data before using the findings for retention measurement."]
    progress=path/"ai_processing_progress.json"
    if progress.exists():
        p=json.loads(progress.read_text(encoding="utf8"))
        items += ["","## Full-corpus processing","",
                  f"- Checkpoint: {p['successful']} successful, {p['failed']} failed or partial, "
                  f"{p['remaining']} unattempted of {p['eligible']} eligible reviews.",
                  f"- Checkpoint recorded at {p['updated_at']}. Refresh the report after classification completes."]
    (path/"research_summary.md").write_text("\n".join(items)+"\n",encoding="utf8")

if __name__=="__main__":
    export_reports()

