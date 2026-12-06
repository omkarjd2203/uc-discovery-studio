"""Corpus-wide research and grounded retrieval for the existing discovery engine."""
from dataclasses import dataclass
import re

import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from discovery_v2 import norms
from friction_v2 import positive_hits

@dataclass(frozen=True)
class Theme:
    name: str
    stage: str
    problem: str
    action: str
    measure: str
    owner: str
    patterns: tuple[str, ...]
    tags: tuple[str, ...] = ()

THEMES = {
    "support": Theme("Reach a person and resolve the issue","After service",
        "Customers describe getting stuck with bots, unanswered contacts or cases closed before resolution.",
        "Offer human handoff from a stuck case and show its owner, next update and resolution status.",
        "Track time to human response and the share of closed cases reopened within seven days.","Support",
        (r"(?:only|just|stuck with|unhelpful|again an) (?:an? )?(?:ai |automated )?(?:chat ?bot|ai reply)",
         r"(?:no|no way|unable|can.t|cannot|impossible|difficult|couldn.t).{0,50}(?:reach|contact|connect|get through|talk|speak).{0,35}(?:customer care|support|human|agent|person|anyone|urban company)",
         r"(?:poor|bad|worst|pathetic|terrible|unresponsive|useless) (?:response from |customer )?(?:support|customer care)",
         r"(?:support|customer care|complaint|ticket).{0,55}(?:no response|unreachable|never responded|no update|closed without|unresolved)",
         r"(?:support|customer care).{0,30}(?:didn.t|did not|don.t|doesn.t).{0,15}(?:respond|reply|help|answer)",
         r"no (?:customer care|helpline|support|phone) (?:number|available)|no way.{0,30}contact (?:uc|urban company)"),
        ("Inaccessible human support","Unresolved complaint","Lack of follow-up")),
    "price": Theme("Make the total price predictable","Price and booking",
        "Customers describe high or unexpected charges, changes between quote and checkout, or unclear inclusions.",
        "Show an itemized total and scope before payment. Require explicit approval for any on-site price change.",
        "Track quote-to-final price changes and pricing complaints per completed booking.","Pricing",
        (r"(?:very |too |extremely )expensive|overpriced|rip.?off|no value for money",
         r"charg\w+ (?:me |us )?(?:just |almost |nearly )?(?:double|triple|extra|more)",
         r"(?:pay|charg\w+).{0,25}extra.{0,45}(?:not mentioned|on top|wasn.t told|without|for (?:cloth|gas|parts?))",
         r"(?:after|at) (?:booking|checkout).{0,40}(?:extra|hidden|different|increased).{0,12}(?:price|cost|fee|charge)"),
        ("Price creep","Hidden add-ons","Unexpected consumable charges","Checkout price mismatch",
         "Unexpected inspection fees","High service charges","Lack of price transparency")),
    "slots": Theme("Offer slots customers can actually book","Price and booking",
        "Customers report no suitable slot, limited availability, or a requirement to pay before seeing times.",
        "Expose live slots before payment and offer a waitlist for the requested area and service.",
        "Track slot-search success and the share of users who see a slot before payment.","Marketplace",
        (r"(?:can.t|cannot|don.t|couldn.t|didn.t|unable to) (?:get|find|see|book).{0,22}(?:slots?|available time)",
         r"(?:slots?|dates?|times?) (?:are |were |is )?(?:not available|fully booked)|no slots?\b",
         r"(?:book|pay).{0,34}before.{0,25}(?:slot|availability)"),
        ("Weekend slot scarcity","No immediate availability","Slot visibility before payment","Professional unavailable")),
    "appointment": Theme("Keep booking promises","Appointment and delivery",
        "Customers report late arrivals, visits that never happened, and repeated or late changes to confirmed appointments.",
        "Confirm allocation, expose arrival status and provide an immediate replacement when a booking falls through.",
        "Track on-time arrival, no-show rate and customer rescheduling effort per confirmed booking.","Operations",
        (r"(?:professional|technician|cleaner|agent|partner|guy|team|he|she).{0,17}(?:didn.t|did not|never) (?:come|show|arrive|turn up)",
         r"(?:kept|keep|again|multiple times).{0,20}(?:re.?schedul|rearrang|cancell)",
         r"(?:was|were|arrived|came).{0,24}(?:hours?|minutes?) late",
         r"(?:they|professional|company|technician|uc).{0,25}cancel\w+.{0,26}(?:my booking|the booking|last moment|after waiting)"),
        ("Silent rescheduling","Professional no-show","Late arrival","Repeated schedule changes","Last-minute cancellation",
         "Unstable professional allocation")),
    "execution": Theme("Deliver the scope customers paid for","Appointment and delivery",
        "Customers describe work cut short, skipped inclusions, damage, or a professional unable to do the job.",
        "Show the scope and exceptions on the job card, then require a completion checklist and evidence for skipped work.",
        "Track scope-related complaints and same-issue revisits by service category.","Service quality",
        (r"(?:didn.t|did not|never|without) (?:clean|finish|complete|repair|fix) (?:the|it|properly|my|our)",
         r"(?:not|never) (?:done|cleaned|repaired|completed) properly|left .{0,25}without completing",
         r"(?:instead of|only did|only cleaned|only dusted).{0,50}(?:clean|repair|included|booked|paid)",
         r"took .{0,18}less than.{0,20}(?:promised|scheduled|paid for)"),
        ("Incomplete work","Scope and delivery mismatch","Inconsistent quality","Property damage","Lack of professional expertise")),
    "repair": Theme("Make repeat faults easy to reopen","After service",
        "Some repairs are followed by recurring faults, unattended warranty requests or repeat visits with no lasting fix.",
        "Add a same-fault reopening flow that carries the original diagnosis, parts and warranty details into the next visit.",
        "Track same-fault callbacks, time to durable resolution and warranty claim completion.","Repairs",
        (r"(?:issue|problem|fault|leak).{0,23}(?:still persists|not solved|not (?:fixed|resolved)|came back|recurred)",
         r"(?:warranty|guarantee).{0,50}(?:refus|denied|no response|not respond|not solved|not working|not honour)",
         r"(?:after|since) (?:the )?(?:repair|service).{0,45}(?:broke|leak|not work|stopped working)"),
        ("Recurring problem after repair","Warranty friction","Lack of repair accountability","Service durability concerns")),
    "refund": Theme("Make refunds traceable","After service",
        "Customers report delayed, incomplete or missing refunds after payment, cancellation or a dispute.",
        "Show the expected amount, payment route, reason and status directly on the booking.",
        "Track refund completion time, partial-refund disputes and contacts per refund request.","Payments",
        (r"(?:haven.t|have not|didn.t|did not|never) (?:yet )?(?:get|got|receive|received|refund).{0,24}\brefund",
         r"(?:refund|refunded).{0,28}(?:partial|short|still pending|not received|not credited|refused|denied)",
         r"(?:money|payment).{0,35}(?:not refunded|not credited|still waiting|never returned)",
         r"(?:waiting|waited).{0,24}(?:my |a |the )?refund"),
        ("Refund friction",)),
    "continuity": Theme("Make it easy to book the same professional","Repeat service",
        "Customers ask for familiar professionals or describe having to start over when the professional changes.",
        "Add a request-from-history option that shows the previous professional’s availability and the fallback choice.",
        "Track same-professional request success and the experience of customers offered a fallback.","Marketplace",
        (r"(?:want|need|prefer|request|rebook|book|choose).{0,20}same (?:technician|professional|person|beautician)",
         r"(?:will|would|definitely).{0,20}call (?:him|her) again"),
        ("Same-professional rebooking","Preference for familiar professional","Professional inconsistency")),
    "diagnosis": Theme("Make technical recommendations credible","Appointment and delivery",
        "Customers question diagnoses or seek a local second opinion when a replacement seems unnecessary.",
        "Record diagnostic evidence and provide options for repair versus replacement before asking for approval.",
        "Track disputes about recommended replacements and the share of estimates with diagnostic evidence.","Trust and quality",
        (r"(?:told|asked|insisted).{0,22}(?:buy|replace).{0,40}(?:working fine|not needed|no need|unnecessary)",
         r"(?:second opinion|local technician).{0,70}(?:needed replac|nothing wrong|fixed it|was working)"),
        ("Unnecessary part replacement","Diagnosis credibility","Local second opinion")),
    "app": Theme("Unblock booking and account tasks","Price and booking",
        "Customers describe app errors, payment flows that fail and booking changes they cannot complete themselves.",
        "Instrument booking and payment failures and prioritize self-service edits for repeated booking changes.",
        "Track recoverable checkout failures and successful self-service rescheduling.","Product",
        (r"(?:\bapp\b|booking screen|application|checkout).{0,33}(?:crash|freeze|not (?:working|loading)|blank|won.t open)",
         r"(?:payment|amount|money).{0,35}(?:deducted|debited).{0,40}(?:booking failed|not booked|not (?:reflected|credited))",
         r"(?:can.t|cannot|unable to|does not allow).{0,35}(?:cancel|reschedul|bulk booking|change.{0,12}booking)"),
        ("App instability","Difficult repeat booking")),
    "product": Theme("Give purifier buyers a clear support path","Product ownership",
        "Some records concern purifier purchases, installation or product faults rather than a marketplace service booking.",
        "Give purchased-product owners a dedicated installation and warranty case path linked to the model and order.",
        "Track time from product delivery to installation and time to resolve early product faults.","Product support",
        (r"(?:bought|purchased|ordered).{0,55}(?:native|water purifi\w*|purifier).{0,65}(?:leak|fault|install|issue|not working|problem)",
         r"(?:native|water purifi\w*).{0,35}(?:leak|not working|defective|fault|installation delay)",
         r"(?:native|purifier).{0,75}(?:flipkart|amazon).{0,65}(?:issue|install|problem|support)",
         r"(?:installation|warranty|leak|defective|not working).{0,42}(?:new|recently purchased|native|purifier)",
         r"(?:purchased|ordered|bought).{0,30}(?:urban company native|native water purifier)")),
}
POSITIVE = {
    "Skilled or effective service": (r"(?:skilled|knowledgeable|well.?trained|expert).{0,24}(?:professional|technician|staff)",
        r"(?:did|done) (?:a |an )?(?:great|excellent|fantastic|really good) job|(?:fixed|repaired) (?:it|my|our|the).{0,25}(?:well|quickly|perfectly)"),
    "Respectful service": (r"(?:polite|courteous|respectful|gentle).{0,20}(?:technician|professional|staff|behavio[u]?r)",
        r"(?:was|were) (?:very |really |extremely )?(?:polite|courteous|respectful|friendly)"),
    "Convenience and speed": (r"(?:easy|convenient|quick|simple|hassle.free) (?:booking|to book|service)",
        r"(?:on time|ahead of time).{0,30}(?:finished|completed|good|professional)|(?:arrived|came) (?:right |exactly )?on time"),
    "Clean or thorough work": (r"(?:spotless|sparkling clean|thorough (?:cleaning|job)|clean and hygienic)",),
}
POSITIVE_TAGS = {
    "Professional expertise":"Skilled or effective service","Successful repair":"Skilled or effective service",
    "Effective issue resolution":"Skilled or effective service","Polite professional behaviour":"Respectful service",
    "Convenient booking":"Convenience and speed","Time saving":"Convenience and speed",
    "Clean and hygienic execution":"Clean or thorough work",
}
COLUMNS = ["record_id","topic","quote","kind","evidence_method"]

def apply_current_inventory(master, directory):
    """Use the authoritative eligibility audit while keeping existing non-golden evidence."""
    from golden_data import load_csv

    inventory = load_csv(directory/"review_inventory.csv")
    if not inventory:
        return master
    original = master.set_index("record_id").to_dict("index")
    rows = []
    for review in inventory:
        prior = original.get(review["record_id"],{})
        row = dict(review,**{k:v for k,v in prior.items() if k not in review})
        if review["eligibility"]=="Excluded":
            row["tier"] = "D"
        elif prior.get("tier") in {"A","B","C"}:
            row["tier"] = prior["tier"]
        else:
            row["tier"] = "C"
        row["analysis_text"] = prior.get("analysis_text") or review["text"]
        row["service_category"] = prior.get("service_category") or "Unknown"
        row["sentiment"] = prior.get("sentiment") or "Unknown"
        rows.append(row)
    return pd.DataFrame(rows).fillna("")

def snippets(text):
    return [m.group().strip() for m in re.finditer(r"[^.!?;।]+(?:[.!?;।]+|$)",text) if m.group().strip()]

def corpus_evidence(master,friction,labels):
    """Scan every retained review and index only literal, attributable evidence."""
    active = master[master.tier.isin(["A","B","C"])].set_index("record_id")
    found = {}
    exact = {}
    for item in friction.itertuples():
        for key,theme in THEMES.items():
            if item.friction_subcategory in theme.tags:
                exact.setdefault((item.record_id,key),item.friction_quote)
    for item in labels[labels.field.eq("positive_value")].itertuples():
        if item.label in POSITIVE_TAGS:
            exact.setdefault((item.record_id,POSITIVE_TAGS[item.label]),item.quote)
    for rid,row in active.iterrows():
        text = row.analysis_text
        for clause in snippets(text):
            for key,theme in THEMES.items():
                if (rid,key) not in found and any(positive_hits(pattern,clause) for pattern in theme.patterns):
                    found[rid,key] = (rid,key,clause,"Opportunity","Corpus scan")
            for key,patterns in POSITIVE.items():
                if (rid,key) not in found and any(positive_hits(p,clause) for p in patterns):
                    found[rid,key] = (rid,key,clause,"Strength","Corpus scan")
        for key in [*THEMES,*POSITIVE]:
            if (rid,key) not in found and (quote:=exact.get((rid,key))) and quote in text:
                found[rid,key] = (rid,key,quote,"Opportunity" if key in THEMES else "Strength","Existing evidence")
        if (rid,"product") in found:
            # Purchase alone provides product context. Confirm the reported problem in the same review.
            issue = re.search(r"\b(?:leak\w*|defective|fault\w*|not (?:working|installed|responding)|"
                              r"delayed|delay in installation|installation pending|no support)\b",text,re.I)
            if not issue:
                del found[rid,"product"]
            else:
                context = next((clause for clause in snippets(text) if issue.group() in clause),None)
                if context:
                    found[rid,"product"] = (rid,"product",context,"Opportunity","Corpus scan")
    result = pd.DataFrame(found.values(),columns=COLUMNS)
    if any(row.quote not in active.loc[row.record_id,"analysis_text"] for row in result.itertuples()):
        raise ValueError("An excerpt could not be linked to the classified text")
    return result

def opportunity_rows(records,evidence):
    denominator = records.record_id.nunique()
    if not denominator:
        return []
    opportunities = evidence[evidence.kind.eq("Opportunity")]
    counts = []
    for key,group in opportunities.groupby("topic"):
        ids = set(group.record_id)
        support = records[records.record_id.isin(ids)]
        if len(support)<2:
            continue
        source_counts = support.source.value_counts().to_dict()
        categories = support.assign(service=support.service_category.map(norms)).explode("service")
        categories = categories[categories.service.ne("Unknown")].service.value_counts().to_dict()
        sources = records.source.value_counts()
        counts.append(dict(key=key,n=len(support),denominator=denominator,share=len(support)/denominator,
            sources=source_counts, source_bases={s:int(sources[s]) for s in source_counts},
            categories=categories, unknown_category=int(support.service_category.eq("Unknown").sum()),
            evidence=group, theme=THEMES[key]))
    return sorted(counts,key=lambda row:(-row["n"],-len(row["sources"]),row["key"]))

ALIASES = {
    "support":r"support|customer care|human|bot|agent|shikayat|complaint|madad",
    "price":r"pric|fee|charg|expensive|cost|paise|daam|meh[ea]nga|mahang",
    "slots":r"\bslot|availability|availab|samay|appointment time",
    "appointment":r"cancel|delay|late|no.show|didn.t come|reschedul|visit",
    "execution":r"scope|delivery|quality|incomplete|damage|cleaning ka|adhura",
    "repair":r"warra?nty|same fault|repair ke baad|after repair|durab|fault",
    "refund":r"refund|money back|paise wapas|partial refund",
    "continuity":r"same (?:tech|person|pro)|wahi|usi |rebook|familiar",
    "diagnosis":r"diagnos|second opinion|local|replacement|replace",
    "app":r"checkout|crash|payment fail|app error|account|bulk",
    "product":r"purifier|native|installation",
}
def query_topics(question):
    return [topic for topic,pattern in ALIASES.items() if re.search(pattern,question,re.I)]

QUERY_SCOPE = {
    "AC & Appliance Repair":r"\b(?:ac|air conditioner|washing machine|fridge|refrigerator|geyser)\b",
    "Salon & Grooming":r"\b(?:salon|waxing|facial|beautician|haircut|pedicure)\b",
    "Bathroom Cleaning":r"\b(?:bathroom|toilet) clean",
    "Sofa & Carpet Cleaning":r"\b(?:sofa|carpet|rug) clean",
    "Home Cleaning":r"\b(?:home|house|deep|kitchen) clean",
    "Water Purifier Services":r"\b(?:water purifier|aquaguard|ro filter)\b",
    "Plumbing":r"\bplumb",
}

def question_scope(question, records):
    services = {service for service,pattern in QUERY_SCOPE.items() if re.search(pattern,question,re.I)}
    if not services:
        return records,services
    return records[records.service_category.map(lambda value:bool(services.intersection(norms(value))))],services

def latent_index(records,evidence):
    """Fit latent semantic features on the full review corpus using local text only."""
    docs = records.set_index("record_id").analysis_text.fillna("").astype(str)
    annotated = {rid:" ".join(THEMES[topic].name if topic in THEMES else topic for topic in grp.topic)
                 for rid,grp in evidence.groupby("record_id")}
    texts = [f"{text} {annotated.get(rid,'')}" for rid,text in docs.items()]
    vectorizer = TfidfVectorizer(ngram_range=(1,2),min_df=2 if len(texts)>=10 else 1,
                                 stop_words="english",sublinear_tf=True)
    try:
        matrix = vectorizer.fit_transform(texts)
    except ValueError:
        return None
    components = min(48,matrix.shape[1]-1,matrix.shape[0]-1)
    svd = TruncatedSVD(n_components=components,random_state=17) if components>0 else None
    return list(docs.index),vectorizer,matrix,svd,normalize(svd.fit_transform(matrix)) if svd else None

def retrieve(question, index, records, evidence, limit=8):
    eligible = set(records.record_id)
    topics = query_topics(question)
    topic_evidence = evidence[evidence.topic.isin(topics)] if topics else evidence
    matching = set(topic_evidence.record_id)
    if index is None:
        return [rid for rid in records.record_id if topics and rid in matching][:limit],topics
    ids, vectorizer,matrix, svd, latent = index
    tokens = vectorizer.transform([question])
    lexical = (matrix @ tokens.T).toarray().ravel()
    semantic = (latent @ normalize(svd.transform(tokens)).T).ravel() if svd else lexical
    relevance = {rid:0.63*lexical[i]+0.37*semantic[i] for i,rid in enumerate(ids) if rid in eligible}
    return [rid for rid in sorted(relevance,key=lambda rid:(-(rid in matching),-relevance[rid]))
            if (topics and rid in matching) or relevance[rid]>=0.10][:limit],topics

def export_analysis():
    import os
    from pathlib import Path
    from contextlib import closing
    import sqlite3

    from discovery import ROOT, workbook
    from golden_data import DATA

    directory = Path(os.getenv("DISCOVERY_OUTPUT",ROOT/"output_v2"))
    with closing(sqlite3.connect(directory/"dashboard.sqlite")) as db:
        frames = {name:pd.read_sql_query(f"SELECT * FROM {name}",db).fillna("") for name in
                  ["master","removed","friction","tags"]}
    records = pd.concat([frames["master"],frames["removed"]],ignore_index=True).fillna("")
    records = apply_current_inventory(records,DATA)
    active = records[records.tier.isin(["A","B","C"])]
    evidence = corpus_evidence(records,frames["friction"],frames["tags"])
    road = []
    for item in opportunity_rows(active,evidence):
        theme = item["theme"]
        road.append(dict(opportunity=theme.name,stage=theme.stage,problem=theme.problem,proposal=theme.action,
            measure=theme.measure,owner=theme.owner,supporting_records=item["n"],retained_base=item["denominator"],
            share_pct=round(100*item["share"],2),sources="; ".join(f"{s}: {n} of {item['source_bases'][s]}"
            for s,n in item["sources"].items())))
    indexed = evidence.assign(topic=evidence.topic.map(lambda key:THEMES[key].name if key in THEMES else key))
    citation_data = records[["record_id","input_id","source","evidence_type","source_url"]]
    covered = set(evidence.record_id)
    profile = records.groupby(["source","tier"]).size().rename("records").reset_index()
    inventory = records[["record_id","input_id","source","feedback_date","rating","tier","exclusion_reason","service_category"]].copy()
    inventory["specific_evidence_indexed"] = inventory.record_id.isin(covered)
    workbook(directory/"14_customer_intelligence.xlsx",{"Opportunities":pd.DataFrame(road),
        "Supporting evidence":indexed.merge(citation_data,on="record_id",validate="many_to_one"),
        "Source coverage":profile,"Record inventory":inventory})

if __name__ == "__main__":
    export_analysis()

