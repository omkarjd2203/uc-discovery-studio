"""Shared filtering, opportunity summaries and evidence retrieval."""
import re

from rapidfuzz.fuzz import ratio

from discovery_v2 import RQ, UNKNOWN, norms

EVIDENCE_FILTERS = {"research_question_id", "relevance_level"}

def filter_ids(master, evidence, selected, search=""):
    ids = set(master.record_id)
    matches = evidence
    for field, values in selected.items():
        if not values:
            continue
        values = set(values)
        if field in EVIDENCE_FILTERS:
            matches = matches[matches[field].map(lambda value: bool(values.intersection(norms(value))))]
        elif field in master:
            ids &= set(master.loc[master[field].map(lambda value: bool(values.intersection(norms(value)))), "record_id"])
    if any(selected.get(field) for field in EVIDENCE_FILTERS):
        ids &= set(matches.record_id)
    if search.strip():
        terms = [phrase or word for phrase,word in re.findall(r'"([^"]+)"|(\S+)',search.casefold())]
        search_text = master[["input_id", "record_id", "analysis_text", "friction_subcategory",
                              "positive_value", "service_category"]].fillna("").agg(" ".join, axis=1).str.casefold()
        for term in terms:
            ids &= set(master.loc[search_text.str.contains(term, regex=False), "record_id"])
    return ids

def evidence_scope(evidence, ids, selected):
    visible = evidence[evidence.record_id.isin(ids)]
    for field in EVIDENCE_FILTERS:
        if selected.get(field):
            visible = visible[visible[field].isin(selected[field])]
    return visible

def coverage(frame, field):
    return int(frame[field].map(lambda value: any(v != UNKNOWN for v in norms(value))).sum())

INTERVENTIONS = {
    "Pricing": ("Show the itemized total before confirmation and require approval for changes.", "Fewer unexpected price changes during booking or delivery.", "Price components may be introduced after the customer evaluates the quote.", "High"),
    "Availability": ("Show bookable slots before payment and refresh availability at confirmation.", "Customers can evaluate timing before committing.", "Capacity may be concealed or out of sync with displayed availability.", "High"),
    "Reliability": ("Confirm professional allocation and notify customers promptly about changes.", "Fewer missed visits and unexplained schedule changes.", "Allocation changes may not trigger timely customer updates.", "High"),
    "Service quality": ("Add category-specific completion checks and a clear issue reopening path.", "More visible completion and repair accountability.", "Service checks may miss incomplete work or recurring faults.", "Medium"),
    "Trust": ("Provide written estimates, diagnostic rationale and approval for scope changes.", "Customers can assess diagnosis and approve changes.", "Recommendations and charges may lack supporting details.", "Medium"),
    "Professional continuity": ("Offer rebooking from service history when the professional is available.", "Customers can request a familiar professional.", "Booking history may offer limited access to a previous professional.", "High"),
    "Post-service": ("Give customers a tracked human escalation path and visible recovery status.", "Customers can track complaints and reach support when needed.", "Support or recovery routes may obscure next steps and ownership.", "High"),
    "Repeat convenience": ("Show service history and offer an opt-in maintenance reminder.", "Customers can find and repeat a previous service.", "Past bookings or recommended service intervals may be hard to find.", "High"),
    "Local competition": ("Test faster slot matching and clearer diagnostic and price comparisons.", "Customers can compare service terms before choosing a provider.", "Local providers may offer speed, familiarity or price advantages.", "Medium"),
    "Awareness and discovery": ("Explain inclusions and offer help choosing the right service.", "Customers can identify and compare applicable services.", "Category descriptions may omit information needed for selection.", "High"),
}
SPECIFIC = {
    "Slot visibility before payment": "Show live appointment slots before collecting the booking fee.",
    "Hidden add-ons": "Itemize mandatory and optional add-ons before the customer confirms.",
    "Checkout price mismatch": "Keep the quote and checkout total synchronized and explain changes inline.",
    "Inaccessible human support": "Offer a human handoff for unresolved bot interactions and publish case status.",
    "Refund friction": "Show refund eligibility, issued date and status in the booking timeline.",
    "Warranty friction": "Show warranty terms and open a prefilled warranty claim from service history.",
    "Recurring problem after repair": "Let customers reopen the original repair with the fault and prior diagnosis attached.",
    "Last-minute cancellation": "Add an allocation confirmation deadline and a replacement slot when a booking is cancelled.",
}

def opportunities(master, friction, evidence):
    eligible = master[master.tier.isin(["A", "B"])]
    m = eligible.set_index("record_id")
    friction = friction[friction.record_id.isin(m.index)]
    direct = set(evidence.loc[evidence.relevance_level.eq("DIRECT") &
        evidence.field.isin(["actual_repeat_status","actual_next_provider","reason_for_returning","reason_for_not_returning"]), "record_id"])
    output = []
    for (category, tag), rows in friction.groupby(["friction_category","friction_subcategory"]):
        ids = list(rows.record_id.unique())
        n = len(ids)
        if n < 2:
            continue
        subset = m.loc[ids]
        cats = subset.service_category.str.split(" | ", regex=False).explode().value_counts()
        sources = subset.source.value_counts()
        cat_count = len(cats.drop(index=UNKNOWN, errors="ignore"))
        direct_count = len(direct.intersection(ids))
        explicit_impact = int(subset.future_intention.ne(UNKNOWN).sum())
        intervention, outcome, hypothesis, control = INTERVENTIONS.get(category,
            ("Review the examples and test a focused intervention.", "Reduce the cited friction.", "Root cause requires investigation.", "Undetermined"))
        share = 100*n/len(eligible)
        output.append(dict(friction_category=category, opportunity=tag, supporting_records=n,
            eligible_denominator=len(eligible), friction_share=round(share,2),
            source_distribution=", ".join(f"{k} ({v})" for k,v in sources.items()),
            category_distribution=", ".join(f"{k} ({v})" for k,v in cats.items()),
            affected_journey_stage=" | ".join(sorted(set(rows.journey_stage))),
            customer_expectation=" | ".join(sorted({item for value in subset.post_service_expectation for item in norms(value)} - {UNKNOWN})) or UNKNOWN,
            workaround=" | ".join(sorted({item for value in subset.workaround for item in norms(value)} - {UNKNOWN})) or UNKNOWN,
            root_cause_hypothesis=hypothesis, product_controllability=control,
            product_outcome=outcome, proposed_intervention=SPECIFIC.get(tag,intervention),
            direct_behaviour_context_records=direct_count, return_intention_context_records=explicit_impact,
            evidence_strength="Recurring reports plus behavioural context" if direct_count else "Recurring feedback",
            limitations="Feedback is self-selected. Behaviour elsewhere in the same record does not establish causation.",
            quotes="\n".join(f"{m.loc[row.record_id,'input_id'] or row.record_id} · {m.loc[row.record_id,'source']} · {row.friction_quote}"
                for row in rows.drop_duplicates("record_id").head(3).itertuples()),
            priority=round(share + 3*direct_count/n + 2*explicit_impact/n + min(cat_count,4) + {"High":2,"Medium":1}.get(control,0),2)))
    return sorted(output, key=lambda row: (-row["priority"], row["opportunity"]))

QUERY_GROUPS = [
    (r"\b(?:stop|churn|quit|leave|band|chhod|chod)\b", {"future_intention":["Negative"], "retention_signal":["Potential retention friction"]}),
    (r"\b(?:price|pricing|fees|charges|cost|mehenga|mahanga|daam|paise)\b", {"friction_category":["Pricing"]}),
    (r"\b(?:local|vendor|dukaan|wala)\b", {"retention_signal":["Alternative provider signal"]}),
    (r"\b(?:repair ke baad|after repair|expect(?:ations?)?|warranty|refund|baad)\b", {"journey_stage":["Post-service"]}),
    (r"\b(?:same professional|same technician|same person|wahi|usi|rebook\w*)\b", {"retention_signal":["Professional continuity signal"]}),
    (r"\b(?:unmet|needs?|zaroorat|jarurat|chahiye)\b", {"research_question_id":["RQ8"]}),
    (r"\b(?:actual repeat|repeat evidence|repeat behaviour|dobara book kiya)\b", {"actual_repeat_status":["Reported repeat","Explicit non-repeat"]}),
    (r"\b(?:ac|air conditioning|air conditioner)\b", {"service_category":["AC & Appliance Repair"]}),
]
STOP = set("a an the what which where how do does about of in is are to using say says say customers customer most top why might UC uc kya ka ke ki hai hain aur batao".split())

def ask_records(question, master, evidence):
    query = question.casefold()
    criteria = {}
    for pattern, filters in QUERY_GROUPS:
        if re.search(pattern, query):
            criteria.update(filters)
    if criteria.get("future_intention") == ["Negative"]:
        negative = filter_ids(master, evidence, {"future_intention":["Negative"]})
        potential = filter_ids(master, evidence, {"retention_signal":["Potential retention friction"]})
        others = {k:v for k,v in criteria.items() if k not in {"future_intention","retention_signal"}}
        ids = (negative | potential) & filter_ids(master, evidence, others)
    elif criteria:
        ids = filter_ids(master, evidence, criteria)
        if "service_category" in criteria and re.search(r"pain|problem|friction|dikkat", query):
            ids &= set(master.loc[master.friction_subcategory.ne(UNKNOWN), "record_id"])
    else:
        terms = [word for word in re.findall(r"\w+", query) if word not in STOP and len(word)>2]
        ids = set()
        if terms:
            for row in master.itertuples():
                words = set(re.findall(r"\w+", row.analysis_text.casefold()))
                if all(term in words or (len(term)>=5 and any(ratio(term, word)>=87 for word in words)) for term in terms):
                    ids.add(row.record_id)
    return master[master.record_id.isin(ids)], criteria

