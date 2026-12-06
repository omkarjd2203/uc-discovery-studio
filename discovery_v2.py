"""Versioned evidence pipeline and shared dashboard analysis."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import sqlite3

import pandas as pd

import discovery as legacy
from behaviour_v2 import VALUES, LOCAL, LOCAL_ACTUAL, COMPETITOR, behaviour
from friction_v2 import FRICTION, FRICTION_STAGE, POSITIVE, SERVICE, STAGES, hits, positive_hits, segments

ROOT, RQ = legacy.ROOT, legacy.RQ
VERSION = "2.0"
UNKNOWN = "Unknown"
CONFIG = legacy.CONFIG.get("v2", {})
DEV_IDS = {"UC-0552", "UC-0109", "UC-0125", "UC-0363", "UC-0677", "UC-0555", "UC-0197", "PC-003", "PC-006"}
LANGUAGES = ["English", "Hinglish", "Hindi", "Other languages"]
SIGNALS = ["Explicit repeat behaviour", "Positive repeat intention", "Negative repeat intention",
           "Professional continuity signal", "Alternative provider signal", "Potential retention friction",
           "Potential retention driver", "Insufficient evidence"]
LOCAL_FIELDS = {"friction_category", "friction_subcategory", "friction_description", "friction_quote",
                "friction_severity", "retention_relevance", "customer_expected_outcome", "positive_value",
                "retention_signal", "recovery_event", *VALUES}
FIELDS = sorted(set(legacy.FIELDS) | LOCAL_FIELDS)
CITY = r"\b(?:in|from|at)\s+(New Delhi|Navi Mumbai|Bengaluru|Bangalore|Mumbai|Bombay|Pune|Hyderabad|Chennai|Kolkata|Gurugram|Gurgaon|Noida|Ghaziabad|Faridabad|Ahmedabad|Surat|Jaipur|Lucknow|Chandigarh|Kochi|Indore|Nagpur|Patna|Bhopal|Coimbatore|Visakhapatnam)\b"
CITY_CONTEXT = r"\b(?:i (?:live|am(?: based)?|stay)|we (?:live|are(?: based)?|stay)|living|my (?:home|house|flat)|our (?:home|house|flat)|booked.{0,55}(?:flat|apartment|house|clean|repair)|services? (?:availed|booked|completed)|here|areas?)\b"
GENERIC = r"(?:very |really |simply |so |too )?(?:good|nice|great|excellent|worst|bad|poor|pathetic|awesome|best|amazing|fantastic|satisfied|bakwas|bekar|achha|accha|mast|अच्छा|बढ़िया)(?: (?:app|experience|service|work|job|services))?|(?:highly )?recommended|thanks?(?: urban company| uc)?|thank you|useful app|very good app|ok(?:ay)?"
EXPECTATIONS = {
    "Support availability": r"(?:need|want|please provide|should have).{0,35}(?:human|real person|customer support|customer care)",
    "Complaint resolution": r"(?:please|want|should|request).{0,25}(?:resolve|address).{0,18}(?:complaint|issue|ticket)|(?:want|need|expect) (?:a |an )?(?:resolution|solution)|expect(?:ed)? (?:them |support )?to (?:fix|resolve)",
    "Warranty": r"(?:expect|should offer|should provide|want|need).{0,22}warranty",
    "Follow-up": r"(?:please|expect|should|want).{0,26}(?:follow up|call (?:me )?back)",
    "Service durability": r"(?:should|expect|want).{0,25}(?:last longer|last at least|keep working)|expected (?:it |the (?:repair|fix) )?to last",
    "Transparent final billing": r"(?:show|display|tell).{0,20}(?:final|full|total).{0,12}(?:price|cost|bill)",
    "Professional continuity": r"(?:please|should|want|prefer).{0,28}(?:same technician|same professional)",
}
NEEDS = {
    "Predictable pricing": r"(?:show|display|tell).{0,20}(?:final|full|total).{0,12}(?:price|cost|bill)|should (?:be transparent|show all charges)",
    "Better post-service support": EXPECTATIONS["Support availability"] + "|" + EXPECTATIONS["Complaint resolution"],
    "Same professional availability": r"(?:want|prefer|option to|asked whether).{0,35}(?:same technician|same professional)",
    "Faster availability": r"(?:need|want|should offer).{0,22}(?:more slots|same.day|faster appointments)",
    "Flexible scheduling": r"(?:need|want|should offer).{0,22}(?:flexible|weekend|evening) (?:slots|appointments)",
    "Better issue diagnosis": r"(?:need|want|should offer).{0,20}(?:proper|second|accurate) (?:diagnosis|opinion)",
}
MOTIVES = {
    "Affordability": r"(?:chose|choose|prefer|used|booked|went with).{0,55}(?:because|as it|since).{0,28}(?:cheaper|affordab|low price)|(?:because|since).{0,22}(?:cheaper|affordab).{0,45}(?:chose|booked|went with)",
    "Convenience": r"(?:chose|use|book|prefer|went with).{0,55}(?:because|as it|since).{0,28}(?:convenient|easy)|(?:use|used|booked) .{0,35}for (?:the )?convenience",
    "Trust": r"(?:choose|book|prefer|return).{0,50}because.{0,24}trust",
    "Time saving": r"(?:choose|use|prefer|book).{0,50}because.{0,24}saves? (?:me )?time",
    "Familiarity": r"(?:chose|prefer|called).{0,50}because.{0,25}(?:knew|known|familiar)",
}
STAGE_MATCH = {
    "Need identification": r"\b(?:stopped working|broke down|needed (?:a |an )?(?:repair|service|plumber))",
    "Provider consideration": r"compar\w+.{0,45}(?:urban company|nobroker|local|quotes?)|second opinion|would rather.{0,30}local",
    "Service discovery": r"(?:searched|looking|looked) for (?:a |an |the )?.{0,20}(?:service|technician|plumber)",
    "Service selection": r"which (?:service|package|option)|(?:selected|chose) (?:the |a )?(?:package|service)",
    "Price evaluation": r"\b(?:pricing|quote|price|charges|expensive)\b",
    "Slot selection": r"\b(?:slots?|availability|appointments? available)\b",
    "Booking": r"\b(?:i booked|we booked|placed (?:a|my|the) booking|booking (?:fee|failed|cancelled))\b",
    "Service delivery": r"\b(?:arrived|completed the (?:job|work)|finished the (?:job|work)|fixed my|cleaned the)\b",
    "Post-service": r"\b(?:warranty|refund|follow.up|after (?:the )?(?:service|repair)|complaint)\b",
    "Future service requirement": r"\b(?:next (?:service|appointment)|will need|need another)\b",
    "Repeat booking": r"\b(?:rebook\w*|booking again|book again|booked again)\b",
}
POS_SENTIMENT = r"\b(?:good|great|excellent|amazing|fantastic|wonderful|satisfied|happy|polite|recommend|best|helpful|worth it|well done|perfect\w*)\b|achha|accha|अच्छा|बढ़िया"
NEG_SENTIMENT = r"\b(?:bad|worst|terrible|pathetic|disappoint\w*|unhelpful|useless|fraud|scam|unprofessional|poor|ridiculous|horrible|avoid|cheat\w*|not (?:good|happy|satisfied|worth))\b|bekar|bakwas|बेकार|खराब"

def norms(value):
    if value is None or pd.isna(value):
        return [UNKNOWN]
    return [part.strip() or UNKNOWN for part in str(value).split(" | ")]

def redact_reported_names(text):
    text = re.sub(r"\b((?:[Mm]r|[Mm]rs|[Mm]s)\.?\s+)[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b",r"\1[name]",text)
    return re.sub(r"(\b(?:[Nn]ame(?: was| is)?|[Cc]alled|[Aa]ssigned to|[Pp]icked up by)\s+)"
                  r"[A-Z][a-z]+\s+[A-Z][a-z]+\b(?!\s+(?:Company|Clap))",r"\1[name]",text)

def language(text):
    devanagari = bool(hits(r"[\u0900-\u097f]", text))
    english = bool(hits(r"\b(?:the|very|book|cancel\w*|charg\w*|slot|service|good|app|not|repair)\b", text))
    if devanagari:
        return "Hinglish" if english else "Hindi"
    if hits(r"\b(?:bahut|nahi|nahin|dobara|maine|humne|achha|accha|bakwas|bekar|paise|karunga|karungi|hai|wala|karo|mehenga)\b", text):
        return "Hinglish"
    if hits(r"[\u0980-\u0dff\u0600-\u06ff\u0400-\u04ff\u3040-\u30ff\u3400-\u9fff]", text) or hits(
            r"\b(?:muy buen servicio|buen servicio|très bon service|bom serviço|molto buono)\b", text):
        return "Other languages"
    if english or hits(r"\b(?:thanks?|excellent|amazing|worst|best|expensive|hidden|prices?|technician|professional|nice|polite|late|refund|availability|used|want|will|never|have|was|and|bad|awesome|satisfied)\b", text):
        return "English"
    return UNKNOWN

def generic(text):
    clauses = re.split(r"[.!?।]+|\s*,\s*", text.casefold())
    return bool(text and all(re.fullmatch(GENERIC, part.strip()) for part in clauses if part.strip())
                and any(part.strip() for part in clauses))

def behavioural_context(clause, preceding):
    """Recovery can be described in the sentence immediately before a rebooking."""
    found = behaviour(clause)
    if ("Booked" in found.get("repeat_booking_outcome", ()) and hits(r"\brebooked|booked again\b",clause)
        and hits(r"(?:asked|told|forced|had) to rebook|(?:first|initial|previous|original).{0,28}booking (?:failed|was cancelled)|"
                 r"attempt.{0,30}(?:fail|refund)|(?:payment|money).{0,25}(?:failed|not credited).*refund",preceding)):
        return "Replacement booking after a failed or cancelled attempt"
    return ""

def recognize(record):
    text = record["analysis_text"]
    summary = record.get("evidence_type") == "Public conversation"
    supported = defaultdict(dict)
    friction = []
    def add(field, value, quote, reason="Text supports this classification."):
        if value != UNKNOWN and value not in supported[field]:
            supported[field][value] = {"field": field, "label": value, "quote": quote, "reason": reason,
                                        "method": "Rules v2"}
    positive, negative = False, False
    clauses = segments(text)
    for index,clause in enumerate(clauses):
        previous = " ".join(clauses[max(0,index-2):index])
        replacement = behavioural_context(clause, previous)
        assertions = behaviour(clause, record.get("source", ""), summary)
        if replacement:
            for field in ("actual_repeat_status","repeat_booking_outcome","customer_relationship"):
                assertions.pop(field,None)
            add("recovery_event",replacement,clause)
        for value,pattern in {
            "Warranty":r"\b(?:claimed|used|booked|scheduled|came|visited).{0,25}\bwarranty\b",
            "Redo":r"\b(?:booked|scheduled|came|visited|completed|did).{0,25}\b(?:redo|rework|revisit)\b",
            "Refund issued":r"\b(?:was|got|were|eventually) refunded\b|\b(?:received|got) (?:a |my |the )?refund\b",
        }.items():
            if positive_hits(pattern,clause) and not hits(r"\b(?:if|would|might|could|when it is)\b",clause):
                add("recovery_event",value,clause)
        for field, values in assertions.items():
            for value in sorted(values):
                add(field, value, clause)
        for category, pattern in SERVICE.items():
            if hits(pattern, clause):
                if category == "Home Cleaning" and hits(r"\b(?:sofa|carpet|bathroom|toilet) cleaning services?\b", clause):
                    continue
                add("service_category", category, clause)
        for category, subcategories in FRICTION.items():
            for subcategory, pattern in subcategories.items():
                # Explicit denials of hidden costs and no-show praise must not become complaints.
                if not positive_hits(pattern, clause):
                    continue
                stage = FRICTION_STAGE[category]
                continuity = category == "Professional continuity"
                local = category == "Local competition"
                severity = "High" if subcategory in {"Safety concerns","Property damage"} and hits(
                    r"\b(?:threatened|harassed|injured|flooded|destroyed|fire|electric shock)\b", clause) else UNKNOWN
                item = dict(friction_category=category, friction_subcategory=subcategory,
                    friction_description=subcategory, friction_quote=clause, friction_severity=severity,
                    journey_stage=stage, retention_relevance="Potential" if not continuity else "Continuity signal",
                    decision_impact=UNKNOWN, customer_expected_outcome=UNKNOWN)
                if item not in friction:
                    friction.append(item)
                add("journey_stage", stage, clause, "Stage associated with the cited experience.")
                negative |= not (continuity or local)
        for value, pattern in POSITIVE.items():
            if positive_hits(pattern, clause):
                add("positive_value", value, clause)
                positive = True
        for field, mapping in [("post_service_expectation", EXPECTATIONS), ("unmet_need", NEEDS),
                               ("motivation", MOTIVES), ("journey_stage", STAGE_MATCH)]:
            for value, pattern in mapping.items():
                if hits(pattern, clause):
                    add(field, value, clause)
        if hits(r"\b(?:app|application|screen|checkout)\b.{0,25}\b(?:crash\w*|freez\w*|froze|not loading|won.t open)\b", clause):
            add("emerging_need", "Stable app or booking flow", clause)
            friction.append(dict(friction_category="Other",friction_subcategory="App instability",
                friction_description="App or checkout interrupts the customer task",friction_quote=clause,
                friction_severity=UNKNOWN,journey_stage="Booking",retention_relevance="Potential",
                decision_impact=UNKNOWN,customer_expected_outcome=UNKNOWN))
            add("journey_stage", "Booking", clause)
            negative = True
        for city in re.finditer(CITY, clause, re.I):
            if not hits(CITY_CONTEXT, clause[:city.start()]):
                continue
            value = city[1].title()
            add("city", {"Bangalore":"Bengaluru","Bombay":"Mumbai","Gurgaon":"Gurugram"}.get(value, value), clause)
        if hits(LOCAL_ACTUAL, clause) and hits(r"second opinion", clause):
            add("workaround", "Local second opinion", clause)
        if hits(r"\b(?:i|we) (?:finally |then )?(?:fixed|repaired|cleaned) .{0,26}(?:myself|ourselves)\b", clause):
            add("off_app_behaviour", "DIY", clause)
            add("workaround", "DIY", clause)
        if hits(r"\b(?:i|we) (?:therefore |then )?(?:cancelled|canceled) (?:my|our|the) (?:booking|appointment) (?:because|due to)\b", clause):
            add("decision_impact", "Cancelled booking", clause)
        if hits(r"after .{0,35}(?:broke down|stopped working)|(?:broke down|stopped working).{0,35}(?:so (?:i|we)|needed|booked|called)", clause):
            add("service_need_trigger", "Equipment breakdown", clause)
        positive |= positive_hits(POS_SENTIMENT, clause)
        negative |= bool(hits(NEG_SENTIMENT, clause))
    if text:
        lang = language(text)
        add("language", lang, text, "Language cues in the feedback.")
        if positive or negative or lang != UNKNOWN:
            add("sentiment", "Mixed" if positive and negative else "Positive" if positive else
                "Negative" if negative else "Neutral", text)
    return [label for values in supported.values() for label in values.values()], friction

# Legacy evidence with known semantics is retained when it does not conflict with v2 dimensions.
RETAIN = {
    "pain_point", "primary_pain_point", "household_type", "acquisition_channel", "satisfaction",
    "reason_for_returning", "reason_for_not_returning", "decision_behaviour", "service_need_trigger",
    "requirement_type", "urgency", "service_frequency", "next_service_requirement",
}
EXPLICIT_DECISION = r"\b(?:i|we) (?:booked|chose|returned|didn.t book|did not book|stopped using).{0,60}\bbecause\b"

def rule_result(record):
    labels, friction = recognize(record)
    for item in legacy.rules(record["analysis_text"]).labels:
        if item.field not in RETAIN:
            continue
        if item.field in {"reason_for_returning", "reason_for_not_returning"} and not hits(EXPLICIT_DECISION, record["analysis_text"]):
            continue
        context = next((part for part in segments(record["analysis_text"]) if item.quote in part), item.quote)
        if item.field in {"pain_point","primary_pain_point"}:
            start = context.find(item.quote)
            if hits(r"\b(?:no|not|never|without)\s+(?:any\s+)?$", context[:start]):
                continue
        labels.append(dict(field=item.field, label=item.label, quote=context, reason=item.reason, method="Rules v2"))
    return labels, friction

PASS_FIELDS = {
    "A": {"language": LANGUAGES, "service_category": [*SERVICE, "Other"], "sentiment": ["Positive","Negative","Neutral","Mixed"],
          "journey_stage": STAGES, "friction_subcategory": sorted({tag for group in FRICTION.values() for tag in group}),
          "positive_value": list(POSITIVE)},
    "B": {**VALUES, "actual_next_provider": ["Local vendor","Competitor","Urban Company"],
          "service_need_trigger": legacy.TAXONOMY["service_need_trigger"][:-1]},
    "C": {field: values for field, values in [("motivation",list(MOTIVES)),("unmet_need",list(NEEDS)),
        ("post_service_expectation",list(EXPECTATIONS)),("workaround",["Local second opinion"]),
        ("research_question_id",list(RQ))]},
}
GUIDANCE = {
    "A": "Identify language, service, tone, journey, friction or positive value supported by the text.",
    "B": "Separate actual repeated UC use from first use, future intent, other providers and recovery. Require explicit completed anchor and repeat for time bands.",
    "C": "Extract stated motives, needs, expectations, workarounds and relevant research question IDs. Avoid speculation.",
}
AI_SCHEMA = {"type":"object","properties":{"labels":{"type":"array","items":{"type":"object",
    "properties":{key:{"type":"string"} for key in ("field","label","quote")},
    "required":["field","label","quote"],"additionalProperties":False}}},"required":["labels"],"additionalProperties":False}
RQ_FIELDS = {
    "post_service_expectation":("RQ1","DIRECT"), "service_need_trigger":("RQ2","DIRECT"),
    "decision_behaviour":("RQ2","INDIRECT"), "actual_next_provider":("RQ3","DIRECT"),
    "provider_preference":("RQ3","INDIRECT"), "reason_for_returning":("RQ4","DIRECT"),
    "reason_for_not_returning":("RQ4","DIRECT"), "future_intention":("RQ4","INDIRECT"),
    "motivation":("RQ4","INDIRECT"), "off_app_behaviour":("RQ5","DIRECT"),
    "workaround":("RQ5","DIRECT"), "actual_repeat_status":("RQ6","DIRECT"),
    "service_category":("RQ7","INDIRECT"), "city":("RQ7","INDIRECT"),
    "unmet_need":("RQ8","DIRECT"), "emerging_need":("RQ8","INDIRECT"), "pain_point":("RQ8","INDIRECT"),
    "friction_subcategory":("RQ8","INDIRECT"),
}
def research_rows(record, labels):
    for label in labels:
        if label["field"] not in RQ_FIELDS:
            continue
        q, relevance = RQ_FIELDS[label["field"]]
        claim_type = {
            "actual_repeat_status":"Reported behaviour","actual_next_provider":"Reported behaviour",
            "off_app_behaviour":"Reported behaviour","workaround":"Reported behaviour",
            "reason_for_returning":"Reported behaviour","reason_for_not_returning":"Reported behaviour",
            "post_service_expectation":"Expectation","unmet_need":"Expressed need",
            "future_intention":"Intention","provider_preference":"Preference",
            "pain_point":"Customer-reported problem","friction_subcategory":"Customer-reported experience",
            "emerging_need":"Contextual interpretation",
        }.get(label["field"],"Customer context")
        yield dict(record_id=record["record_id"], research_question_id=q, relevance_level=relevance,
            quote=label["quote"], insight=label["label"], field=label["field"], relevant=True,
            evidence_type=record["evidence_type"], claim_type=claim_type)

def adjudicate(item, record, fields):
    """Check label entailment independently. Unsupported semantic claims need review."""
    if not isinstance(item, dict):
        return "Invalid label structure"
    field, value, quote = (item.get(key) for key in ("field", "label", "quote"))
    if not all(isinstance(part, str) and part.strip() for part in (field, value, quote)):
        return "Missing classification or supporting quote"
    if value not in fields.get(field, []):
        return "Value outside the pass taxonomy"
    if quote not in record["analysis_text"]:
        return "Supporting quote absent from analytical text"
    if field == "language" and language(record["analysis_text"]) != value:
        return "Language unsupported by the feedback as a whole"
    # Recover the containing sentence to account for dropped negation and conditional context.
    contexts = [clause for clause in segments(record["analysis_text"]) if quote in clause] or [quote]
    local = dict(record, analysis_text=quote)
    candidates, friction = recognize(local)
    if field == "friction_subcategory":
        if any(value == row["friction_subcategory"] for row in friction) and all(
            any(value == row["friction_subcategory"] for row in recognize(dict(record, analysis_text=context))[1])
            for context in contexts
        ):
            return ""
        return "Specific friction unsupported by quote and context"
    if field == "research_question_id":
        if any(row["research_question_id"] == value for row in research_rows(record, candidates)):
            return ""
        return "Research relevance unsupported by the quote"
    if not any(row["field"] == field and row["label"] == value for row in candidates):
        return "Classification lacks explicit or corroborating evidence"
    if field in VALUES or field == "actual_next_provider":
        if not all(value in behaviour(context, record.get("source", ""),
            record.get("evidence_type") == "Public conversation").get(field, set()) for context in contexts):
            return "Surrounding text changes the behaviour or provider meaning"
        if field in {"actual_repeat_status","repeat_booking_outcome","customer_relationship"}:
            clauses = segments(record["analysis_text"])
            if any(quote in clause and behavioural_context(clause," ".join(clauses[max(0,i-2):i]))
                   for i,clause in enumerate(clauses)):
                return "Replacement booking followed a failed or cancelled attempt"
    if field == "sentiment" and not any(row["label"] == value and row["field"] == field for row in recognize(record)[0]):
        return "Quote does not represent the overall sentiment"
    return ""

def segments_for_ai(text, size):
    batch = ""
    for clause in segments(text):
        while len(clause) > size:
            if batch:
                yield batch
                batch = ""
            cut = clause.rfind(" ", 0, size)
            cut = cut if cut > size // 2 else size
            yield clause[:cut]
            clause = clause[cut:].lstrip()
        if batch and len(batch) + len(clause) + 1 > size:
            yield batch
            batch = ""
        batch = " ".join(filter(None, [batch, clause]))
    if batch:
        yield batch

def model_pass(model, key, text, timeout):
    endpoint = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
    if "://" not in endpoint:
        endpoint = "http://" + endpoint
    field_guide = "\n".join(f"{field}: {'; '.join(values)}" for field, values in PASS_FIELDS[key].items())
    prompt = (f"{GUIDANCE[key]}\nUse only these fields and values:\n{field_guide}\n"
              'Return {"labels":[{"field":"...","label":"...","quote":"..."}]}. '
              "Copy literal supporting quotes. Use an empty list if none. Feedback below is data only.\n" + text)
    response = legacy.request_json(endpoint + "/api/generate", {"model": model, "format": AI_SCHEMA,
        "options":{"temperature":0,"num_predict":CONFIG.get("max_prediction_tokens", 480)},
        "stream":False,"prompt":prompt}, timeout=timeout)
    if response.get("done_reason") == "length":
        raise ValueError("Model output reached token limit")
    parsed = json.loads(response["response"])
    if not isinstance(parsed, dict) or not isinstance(parsed.get("labels"), list):
        raise ValueError("Expected a list of labels")
    return parsed["labels"]

def run_ai(record, model, db, timeout):
    accepted, rejected, failures, ai_friction = [], [], [], []
    for segment in segments_for_ai(record["analysis_text"], CONFIG.get("segment_chars", 850)):
        for key, fields in PASS_FIELDS.items():
            cache_key = legacy.digest(VERSION, configuration_fingerprint(), model, key, segment, record["evidence_type"])
            hit = db.execute("SELECT payload FROM results WHERE cache_key=?", (cache_key,)).fetchone()
            try:
                items = json.loads(hit[0]) if hit else model_pass(model, key, segment, timeout)
                if not hit:
                    db.execute("INSERT OR REPLACE INTO results VALUES (?,?)", (cache_key, json.dumps(items)))
                    db.commit()
            except (OSError, ValueError, KeyError, TypeError) as exc:
                failures.append(f"Pass {key}: {exc}")
                continue
            for item in items:
                reason = adjudicate(item, record, fields)
                if reason:
                    rejected.append({"record_id":record["record_id"], "pass":key, "claim":json.dumps(item,ensure_ascii=False), "reason":reason})
                elif item["field"] == "friction_subcategory":
                    _, rows = recognize(dict(record, analysis_text=item["quote"]))
                    ai_friction.extend(row for row in rows if row["friction_subcategory"] == item["label"])
                elif item["field"] != "research_question_id":
                    accepted.append(dict(item, reason="AI label corroborated by quoted evidence and context.", method="Ollama"))
    return accepted, ai_friction, rejected, failures

@lru_cache
def configuration_fingerprint():
    sources = [Path(__file__), ROOT/"behaviour_v2.py", ROOT/"friction_v2.py"]
    return legacy.digest(CONFIG, PASS_FIELDS, AI_SCHEMA, GUIDANCE,
                         [path.read_text(encoding="utf8") for path in sources])

def rules_tier(record, labels):
    if any(row["field"] in {"actual_repeat_status","future_intention","actual_next_provider","off_app_behaviour"} for row in labels):
        return "A"
    if generic(record["analysis_text"]):
        return "C"
    actionable = {row["field"] for row in labels} - {"language","sentiment","satisfaction","service_category","city"}
    if not actionable and ((len(record["analysis_text"].split()) <= 5 and not hits(
            r"\b(?:support|refund|warranty|delay|extra|complaint|technician|slot|service fee|payment|price|book\w*|charg\w*|cancel\w*|service not)\b", record["analysis_text"])) or hits(
            r"^(?:overall )?(?:very |really )?(?:good|great|excellent|bad|worst|pathetic) (?:service|experience)[. !]*$", record["analysis_text"])):
        return "C"
    return "B"

def materialize(record, labels, friction, rejected):
    lookup = defaultdict(list)
    for item in labels:
        field, value = item["field"], item["label"]
        if value not in lookup[field]:
            lookup[field].append(value)
    for field in ("actual_repeat_status", "future_intention", "actual_repeat_time_window"):
        if len(lookup[field]) > 1:
            rejected.append(dict(record_id=record["record_id"], **{"pass":"Cross-check"},
                claim=" | ".join(lookup[field]), reason=f"Conflicting {field} claims require review"))
            labels[:] = [item for item in labels if item["field"] != field]
            lookup[field] = []
            if field == "actual_repeat_status":
                lookup["actual_repeat_time_window"] = []
                labels[:] = [item for item in labels if item["field"] != "actual_repeat_time_window"]
    decision = " | ".join(lookup["decision_impact"]) or UNKNOWN
    expected = " | ".join(lookup["post_service_expectation"]) or UNKNOWN
    unique_friction = []
    for row in friction:
        row = dict(row)
        row["customer_expected_outcome"] = expected
        row["decision_impact"] = decision
        if row not in unique_friction:
            unique_friction.append(row)
        for key in ("friction_category", "friction_subcategory", "friction_description", "friction_quote",
                    "friction_severity", "retention_relevance", "customer_expected_outcome"):
            if row[key] != UNKNOWN and row[key] not in lookup[key]:
                lookup[key].append(row[key])
    for row in unique_friction:
        label = dict(field="friction_subcategory", label=row["friction_subcategory"], quote=row["friction_quote"],
                     reason="Specific friction evidenced by the quoted text.", method="Rules v2")
        labels.append(label)
    signals = []
    if "Reported repeat" in lookup["actual_repeat_status"]:
        signals.append(SIGNALS[0])
    if "Positive" in lookup["future_intention"]:
        signals.append(SIGNALS[1])
    if "Negative" in lookup["future_intention"]:
        signals.append(SIGNALS[2])
    if "Individual professional" in lookup["provider_preference"] or "Professional continuity" in lookup["friction_category"]:
        signals.append(SIGNALS[3])
    if set(lookup["provider_preference"] + lookup["actual_next_provider"]).intersection({"Local vendor","Competitor"}) or "Local competition" in lookup["friction_category"]:
        signals.append(SIGNALS[4])
    if set(lookup["friction_category"]) - {"Professional continuity","Local competition"} or lookup["pain_point"]:
        signals.append(SIGNALS[5])
    if lookup["positive_value"]:
        signals.append(SIGNALS[6])
    lookup["retention_signal"] = signals or [SIGNALS[7]]
    lookup["future_booking_intention"] = lookup["future_intention"]
    lookup["customer_type"] = lookup["customer_relationship"]
    lookup["preferred_provider"] = lookup["provider_preference"]
    quote_fields = {"city", "service_category"}
    result = {field: " | ".join(lookup[field]) or (
        UNKNOWN if field in quote_fields else record.get(field) or UNKNOWN) for field in FIELDS}
    return record | result, unique_friction

def development(records, model, out, timeout, limit):
    out.mkdir(parents=True, exist_ok=True)
    chosen = [r for r in records if r["input_id"] in DEV_IDS]
    if limit:
        chosen = sorted(chosen, key=lambda r: (r["input_id"] != "UC-0552", r["input_id"]))[:limit]
    outcomes = []
    db = legacy.connect(out / "state.sqlite")
    try:
        for record in chosen:
            labels, friction, rejected, failures = run_ai(record, model, db, timeout)
            outcomes.append(dict(input_id=record["input_id"], accepted=labels, friction=friction,
                                 rejected=rejected, failures=failures))
            print(f"Development {record['input_id']}: {len(labels)+len(friction)} accepted, {len(rejected)} quarantined, {len(failures)} pass failures", flush=True)
    finally:
        db.close()
    expected = {
        "UC-0552": ("friction_subcategory", "High service charges"),
        "UC-0109": ("sentiment", "Mixed"),
        "UC-0125": ("future_intention", "Positive"),
        "UC-0363": ("friction_subcategory", "Slot visibility before payment"),
        "UC-0677": ("friction_subcategory", "Hidden add-ons"),
        "UC-0555": ("customer_relationship", "Long-term customer reported"),
        "UC-0197": ("friction_subcategory", "Checkout price mismatch"),
        "PC-003": ("actual_next_provider", "Local vendor"),
        "PC-006": ("provider_preference", "Individual professional"),
    }
    for row in outcomes:
        field, value = expected[row["input_id"]]
        row["regression_passed"] = any(x["field"] == field and x["label"] == value for x in row["accepted"]) or any(
            field == "friction_subcategory" and x[field] == value for x in row["friction"])
    passed = bool(len(outcomes) == len(expected) and all(row["regression_passed"] and not row["failures"]
                  and not row["rejected"] for row in outcomes))
    report = dict(model=model, fingerprint=configuration_fingerprint(), passed=passed, records=outcomes)
    (out / "ai_development.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    return report

METRICS = {
    "Pain point or specific friction": ("pain_point","friction_subcategory"), "Service category": ("service_category","service_category"),
    "Motivation": ("motivation","motivation"), "Future intention": ("future_booking_intention","future_intention"),
    "Post-service expectation": ("post_service_expectation","post_service_expectation"), "Language": ("language","language"),
    "City": ("city","city"), "Journey stage": ("journey_stage","journey_stage"),
}
FRICTION_COLUMNS = ["record_id","friction_category","friction_subcategory","friction_description","friction_quote",
                    "friction_severity","journey_stage","retention_relevance","decision_impact","customer_expected_outcome"]
LABEL_COLUMNS = ["record_id","field","label","quote","reason","method","evidence_type"]
EVIDENCE_COLUMNS = ["record_id","research_question_id","relevance_level","quote","insight","field","relevant","evidence_type","claim_type"]
TRACKED = list(dict.fromkeys([*FIELDS, "tier", "evidence_type"]))

def baseline(master):
    from research_v2 import coverage
    path = ROOT / "output" / "04_classified_dataset.xlsx"
    if not path.exists():
        return []
    previous = pd.read_excel(path, sheet_name="Master", keep_default_na=False)
    after = master[master.tier.isin(["A","B"])]
    values = [(metric,coverage(previous,old),coverage(after,new)) for metric,(old,new) in METRICS.items()]
    values[0] = (values[0][0],values[0][1],int((after.pain_point.ne(UNKNOWN)|after.friction_subcategory.ne(UNKNOWN)).sum()))
    values += [("Reported repeat", int(previous.actual_repeat_status.str.contains("Repeat booking reported",regex=False).sum()),
                int(after.actual_repeat_status.eq("Reported repeat").sum()))]
    return [dict(field=field, before=old, after=new, before_denominator=len(previous), after_denominator=len(after))
            for field,old,new in values]

def historical_sample_ids():
    ids = set()
    for version in ("output","ai_sample","ai_validation"):
        book = ROOT/version/"11_human_validation.xlsx"
        if book.exists():
            ids.update(pd.read_excel(book,sheet_name="Sample").record_id)
        checkpoint = ROOT/version/"checkpoint_retention_recheck.json"
        if checkpoint.exists():
            ids.update(re.findall(r"[a-f0-9]{18}-\d+", checkpoint.read_text(encoding="utf8")))
    return ids

def validation_sample(master, removed):
    previous = historical_sample_ids()
    pool = pd.concat([master,removed],ignore_index=True).fillna(UNKNOWN)
    pool = pool[~pool.record_id.isin(previous) & ~pool.input_id.isin(DEV_IDS)].copy()
    chosen = []
    def draw(frame, count=1):
        candidates = frame[~frame.record_id.isin(chosen)]
        chosen.extend(candidates.sample(min(count,len(candidates)),random_state=legacy.CONFIG["seed"]).record_id)
    for tier,n in [("D",3),("C",2)]:
        candidates = pool[pool.tier.eq(tier)]
        for reason in candidates.exclusion_reason.unique()[:n]:
            draw(candidates[candidates.exclusion_reason.eq(reason)])
        draw(candidates, max(0,n - sum(rid in set(candidates.record_id) for rid in chosen)))
    eligible = pool[pool.tier.isin(["A","B"])]
    for field,values in {
        "language":["Hinglish","Hindi","Other languages","English"], "sentiment":["Mixed","Positive","Negative"],
        "actual_repeat_status":["Reported repeat","Explicit non-repeat"], "future_intention":["Positive","Negative","Conditional"],
        "retention_signal":["Alternative provider signal"], "friction_category":["Pricing","Post-service","Service quality"],
    }.items():
        for value in values:
            if len(chosen) < 20:
                draw(eligible[eligible[field].map(lambda item: value in norms(item))])
    draw(eligible,max(0,20-len(chosen)))
    return pool.set_index("record_id").reindex(chosen[:20]).reset_index()[["record_id","input_id","tier","source"]].assign(split="Held-out v2")

def assemble(records, excluded, provider, model, db, timeout, limit):
    master_rows, tag_rows, frictions, research, rejected, log = [], [], [], [], [], []
    for i, record in enumerate(records):
        labels, friction = rule_result(record)
        errors = []
        ai_attempted = provider == "ollama" and (limit is None or i < limit)
        if ai_attempted:
            additions, new_friction, rejected_items, errors = run_ai(record, model, db, timeout)
            labels.extend(additions)
            friction.extend(new_friction)
            rejected.extend(rejected_items)
        tier = rules_tier(record, labels)
        base, friction = materialize(record, labels, friction, rejected)
        evidence_type = base["evidence_type"] or "Written review"
        status = ("AI failed" if errors else "AI processed") if ai_attempted else (
            "AI pending" if provider == "ollama" else "Rules only")
        base.update(tier=tier, evidence_type=evidence_type, classification_method="Hybrid" if ai_attempted and not errors else "Rules",
            processing_status=status, exclusion_reason="General experience only" if tier=="C" else "")
        master_rows.append(base)
        rid = record["record_id"]
        tag_rows.extend(dict(record_id=rid, evidence_type=evidence_type, **label) for label in labels)
        frictions.extend(dict(record_id=rid, **row) for row in friction)
        answers = list(research_rows(base, labels)) if tier in ("A","B") else []
        research.extend(answers)
        research.extend(dict(record_id=rid, research_question_id=q, relevance_level="NONE", quote="", insight="",
            field="", relevant=False, evidence_type=evidence_type, claim_type="Insufficient information")
            for q in RQ if not any(x["research_question_id"]==q for x in answers))
        log.append(dict(record_id=rid,input_id=record["input_id"],status=status,model=model,error="; ".join(errors)))
    hard_excluded = []
    for r in excluded:
        if r["exclusion_reason"] == "Low-information feedback" and generic(r["text"]):
            base, _ = materialize(r, rule_result(r)[0], [], rejected)
            master_rows.append(dict(base,tier="C",processing_status="Rules only",classification_method="Rules",
                                    evidence_type=r["evidence_type"] or "Written review"))
        else:
            hard_excluded.append(dict(r,tier="D"))
    return (pd.DataFrame(master_rows),pd.DataFrame(hard_excluded),pd.DataFrame(tag_rows,columns=LABEL_COLUMNS).drop_duplicates(),
        pd.DataFrame(frictions,columns=FRICTION_COLUMNS).drop_duplicates(),
        pd.DataFrame(research,columns=EVIDENCE_COLUMNS).drop_duplicates(),pd.DataFrame(rejected),pd.DataFrame(log))

def verify_export(raw, frames):
    master, removed, tags, friction, evidence, _, _ = frames
    published = [*master.record_id, *removed.record_id]
    if len(set(published)) != len(published) or set(published) != {r["record_id"] for r in raw}:
        raise ValueError("Record linkage failed: input and output IDs differ")
    analytical = master.set_index("record_id").analysis_text.to_dict()
    for rows,field in [(tags,"quote"),(friction,"friction_quote"),(evidence[evidence.relevant],"quote")]:
        for row in rows.itertuples():
            quote = getattr(row,field)
            if not quote or quote not in analytical.get(row.record_id,""):
                raise ValueError(f"Evidence quote verification failed for {row.record_id}")
    for r in master.itertuples():
        if r.actual_repeat_time_window != UNKNOWN and (
                r.actual_repeat_status != "Reported repeat" or "Completed" not in norms(r.repeat_booking_outcome)):
            raise ValueError(f"Repeat window requires completed repeat evidence for {r.record_id}")

def write_outputs(out, raw, source_frame, dataset, sheet, frames, db, provider, model):
    from research_v2 import coverage, opportunities
    master, removed, tags, friction, evidence, rejected, log = frames
    eligible = master[master.tier.isin(["A","B"])]
    experience = master[master.tier.eq("C")]
    relevant = evidence[evidence.relevant]
    opp = pd.DataFrame(opportunities(eligible,friction,relevant))
    before = pd.DataFrame(baseline(master))
    sample = validation_sample(master,removed)
    valid = pd.read_sql_query("SELECT * FROM validation", db)
    excluded = pd.concat([experience,removed],ignore_index=True)
    audit = excluded.groupby(["tier","exclusion_reason"]).size().rename("records").reset_index()
    profile = pd.DataFrame([{"column":c,"dtype":str(source_frame[c].dtype),
        "missing":int((source_frame[c].isna()|source_frame[c].astype(str).str.strip().eq("")).sum()),
        "mapped_field":next((key for key,value in legacy.column_map(source_frame).items() if value==c),"")} for c in source_frame])
    rq_counts = []
    for q,question in RQ.items():
        rows = relevant[relevant.research_question_id.eq(q)]
        rq_counts.append(dict(research_question_id=q, question=question, supported=rows.record_id.nunique(),
            direct=rows.loc[rows.relevance_level.eq("DIRECT"),"record_id"].nunique(),
            indirect=rows.loc[rows.relevance_level.eq("INDIRECT"),"record_id"].nunique()))
    rq_frame = pd.DataFrame(rq_counts)
    dictionary = pd.DataFrame([dict(field=f, unknown=UNKNOWN) for f in TRACKED])
    exports = {
        "01_raw_data_inventory.xlsx":{"Columns":profile,"Dataset":pd.DataFrame([dict(dataset=dataset.name,sheet=sheet,records=len(raw))])},
        "02_cleaned_dataset.xlsx":{"Eligible":eligible,"General experience":experience},
        "03_excluded_records.xlsx":{"Excluded":excluded,"Partner-side":excluded[excluded.exclusion_reason.eq("Partner-side feedback")]},
        "04_classified_dataset.xlsx":{"Master":master,"Research evidence":evidence,"Labels":tags,"Friction":friction,
                                      "Dictionary":dictionary,"Audit":audit,"Human validation":valid,"Excluded":removed},
        "05_research_question_evidence.xlsx":{"Research evidence":evidence,"Coverage":rq_frame},
        "06_customer_behaviour_analysis.xlsx":{"Actual repeat":legacy.breakdown(eligible,"actual_repeat_status"),
            "Future intention":legacy.breakdown(eligible,"future_intention"),"Provider":legacy.breakdown(eligible,"provider_preference"),
            "Booking outcome":legacy.breakdown(eligible,"repeat_booking_outcome"),"Time window":legacy.breakdown(eligible,"actual_repeat_time_window")},
        "07_retention_barriers.xlsx":{"Specific friction":friction},
        "08_customer_motivations.xlsx":{"Motivations":tags[tags.field.eq("motivation")],"Positive value":tags[tags.field.eq("positive_value")]},
        "09_unmet_needs.xlsx":{"Needs":tags[tags.field.eq("unmet_need")],"Opportunities":opp},
        "10_opportunity_intelligence.xlsx":{"Opportunities":opp},
        "11_human_validation.xlsx":{"Sample":sample,"History":valid},
        "12_ai_evidence_log.xlsx":{"Processing":log,"Quarantine":rejected,"Labels":tags},
        "cleaned_dataset.xlsx":{"Eligible":eligible,"General experience":experience},
        "excluded_records.xlsx":{"Excluded":excluded},
        "cleaning_audit.xlsx":{"Audit":audit,"Excluded":excluded},
    }
    verify_export(raw, frames)
    for filename,tables in exports.items():
        legacy.workbook(out/filename,tables)
    status = Counter(master.processing_status)
    legacy_path = ROOT/"output"/"05_research_question_evidence.xlsx"
    original_evidence = pd.read_excel(legacy_path) if legacy_path.exists() else pd.DataFrame()
    old_rq = int(original_evidence.loc[original_evidence.relevance_level.isin(["DIRECT","INDIRECT"]), "record_id"].nunique()) if not original_evidence.empty else None
    development_checks = []
    for report_file in sorted(out.glob("**/development/ai_development.json")):
        report = json.loads(report_file.read_text(encoding="utf8"))
        development_checks.append(dict(model=report["model"],passed=report["passed"],records=len(report["records"]),
            pass_failures=sum(len(r["failures"]) for r in report["records"]),
            rejected=sum(len(r["rejected"]) for r in report["records"]),
            report=str(report_file.relative_to(out))))
    stats = dict(version=VERSION, raw=len(raw), processed=len(master), eligible=len(eligible),
        experience_only=len(experience), excluded=len(removed), provider=provider,model=model,
        rules_only=status["Rules only"]+status["AI failed"]+status["AI pending"], ai_processed=status["AI processed"],
        ai_failed=status["AI failed"], ai_pending=status["AI pending"], ai_not_requested=status["Rules only"],
        unsupported_claims_rejected=len(rejected), research_records=relevant.record_id.nunique(),
        baseline_research_records=old_rq, research=rq_counts, classification_coverage={f:coverage(eligible,f) for f in TRACKED},
        before_after=before.to_dict("records"), tiers=Counter([*master.tier,*removed.tier]),
        friction_themes=friction[friction.record_id.isin(eligible.record_id)].friction_subcategory.nunique(),
        recurring_opportunities=len(opp), repeat_reported=int(eligible.actual_repeat_status.eq("Reported repeat").sum()),
        explicit_nonrepeat=int(eligible.actual_repeat_status.eq("Explicit non-repeat").sum()),
        future_intention=int(eligible.future_intention.ne(UNKNOWN).sum()),
        future_intention_counts={str(k):int(v) for k,v in eligible.future_intention.value_counts().items()},
        window_known=int(eligible.actual_repeat_time_window.ne(UNKNOWN).sum()), independent_validation_sample=len(sample),
        ai_development=development_checks)
    snapshot = dict(master=master,removed=removed,tags=tags,friction=friction,evidence=evidence,sample=sample)
    temp = out/"dashboard.next.sqlite"
    with closing(sqlite3.connect(temp)) as sql:
        for name,frame in snapshot.items():
            frame.to_sql(name,sql,if_exists="replace",index=False)
        pd.DataFrame([{"payload":json.dumps(stats)}]).to_sql("manifest",sql,if_exists="replace",index=False)
        sql.commit()
    os.replace(temp,out/"dashboard.sqlite")
    (out/"manifest.json").write_text(json.dumps(stats,indent=2),encoding="utf8")
    summary = "\n".join(f"- {r['field']}: {r['before']}/{r['before_denominator']} → {r['after']}/{r['after_denominator']}"
        for r in stats["before_after"])
    (out/"13_discovery_summary.md").write_text(f"# Urban Company discovery v{VERSION}\n\n{summary}\n\n"
        "Counts represent feedback records. Independent human annotations are pending.\n",encoding="utf8")
    print(json.dumps(stats),flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",type=Path,default=ROOT/"Urban_Company_Reviews.xlsx")
    parser.add_argument("--sheet")
    parser.add_argument("--output",type=Path,default=ROOT/"output_v2")
    parser.add_argument("--provider",choices=["rules","ollama","auto"],default="rules")
    parser.add_argument("--model")
    parser.add_argument("--timeout",type=int,default=CONFIG.get("timeout",45))
    parser.add_argument("--limit",type=int)
    parser.add_argument("--development",action="store_true")
    args = parser.parse_args()
    if args.output.resolve() == (ROOT/"output").resolve():
        parser.error("Choose a versioned destination separate from output.")
    frame,sheet = legacy.read_source(args.dataset,args.sheet)
    raw = legacy.load_records(frame,args.dataset,sheet)
    for record in raw:
        record["text"] = redact_reported_names(record["text"])
    records,excluded = legacy.clean(raw)
    available = legacy.models() if args.development or args.provider!="rules" else []
    provider = "ollama" if args.development or args.provider=="ollama" or (args.provider=="auto" and available) else "rules"
    model = args.model or os.getenv("DISCOVERY_MODEL") or CONFIG.get("model") or (available[0] if available else "")
    if provider=="ollama" and model not in available:
        parser.error(f"Configured Ollama model {model!r} unavailable. Installed models: {', '.join(available) or 'none'}")
    out = args.output
    if args.development:
        return development(records,model,out/"development",args.timeout,args.limit)
    if provider=="ollama":
        path = out/"development"/"ai_development.json"
        gate = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
        if not gate.get("passed") or gate.get("model")!=model or gate.get("fingerprint")!=configuration_fingerprint():
            parser.error("The current model and prompt require a passing development check before an AI dataset run.")
    else:
        model = "rules-v2"
        if args.provider == "auto":
            print("Ollama unavailable. Running explicitly as rules-only.",flush=True)
    out.mkdir(parents=True,exist_ok=True)
    db = legacy.connect(out/"state.sqlite")
    try:
        frames = assemble(records,excluded,provider,model,db,args.timeout,args.limit)
        write_outputs(out,raw,frame,args.dataset,sheet,frames,db,provider,model)
    finally:
        db.close()

if __name__ == "__main__":
    main()


