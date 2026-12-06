"""Auditable eligibility policy and immutable simple-random validation sample."""
import argparse
import csv
import json
import os
import random
import re
import tempfile
import time
import unicodedata
from pathlib import Path

from discovery import ROOT, digest, load_records, read_source, scope

DATA = ROOT / "data"
SOURCE = ROOT / "Urban_Company_Reviews.xlsx"
SEED = 42
SIZE = 20
POLICY = "golden-cleaning-v1"
INSTAHELP = re.compile(r"\binsta[\s_\-\u2010-\u2015]*h[e3]lp\b|\binsta[\s_-]*maids?\b",re.I)
INSTANT_BOOKING = re.compile(r"\b(?:instant help (?:book|service|is worse)|book\w* (?:an? )?instant help)\b",re.I)
AMBIGUOUS = re.compile(r"\b(?:maid|domestic help|house help|hourly cleaning|quick housekeeping|instant help|quick service housekeeping)\b",re.I)
PARTNER = re.compile(r"\b(?:i (?:am|work as) (?:an? )?(?:uc |urban company )?(?:partner|professional)|my partner account|partner onboarding|partner app)\b",re.I)
SPAM = re.compile(r"\b(?:earn money daily|click here to earn|buy followers|use my referral code|limited time offer contact)\b",re.I)
IRRELEVANT = re.compile(r"\b(?:unrelated to urban company|wrong app review|wrong company review)\b",re.I)

def atomic_csv(path, rows, columns):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile("w",encoding="utf-8-sig",newline="",dir=path.parent,delete=False) as handle:
        temporary = Path(handle.name)
        writer = csv.DictWriter(handle,fieldnames=columns,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    try:
        for attempt in range(5):
            try:
                os.replace(temporary,path)
                break
            except PermissionError:
                if attempt==4:
                    raise
                time.sleep(0.05*(attempt+1))
    finally:
        temporary.unlink(missing_ok=True)

def load_csv(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig",newline="") as handle:
        return list(csv.DictReader(handle))

REVIEW_COLUMNS = ["review_id","record_id","input_id","input_row","source","source_record_id","feedback_date",
                  "rating","title","original_review","text","source_url","evidence_type","source_metadata",
                  "eligibility","exclusion_reason","manual_review","duplicate_of"]
AUDIT_COLUMNS = ["review_id","input_id","source","eligibility","exclusion_reason","manual_review","duplicate_of"]

def duplicate_key(text):
    return " ".join(unicodedata.normalize("NFKC",text).casefold().split())

def clean_reviews(source=SOURCE, sheet=None):
    frame,sheet = read_source(source,sheet)
    raw = load_records(frame,source,sheet)
    # Keep the original engine's stable record identifier and the workbook's readable ID as an alias.
    rows = []
    seen = {}
    ranked = sorted(raw,key=lambda r:(not bool(r["source_url"]),r["input_row"]))
    for row in ranked:
        text = row["original_review"]
        category,_ = scope(row["text"])
        key = duplicate_key(text)
        duplicate_of = ""
        manual = ""
        reason = ""
        reviewed_text = row["text"]+" "+row["title"]
        insta = bool(INSTAHELP.search(reviewed_text) or INSTANT_BOOKING.search(reviewed_text)) or category=="InstaHelp only"
        if category=="Mixed":
            manual = "Mixed InstaHelp and core service"
        elif not insta and AMBIGUOUS.search(reviewed_text):
            manual = "Possible InstaHelp or domestic-help reference"
        elif insta and category=="Core or unspecified" and len(row["text"])>180:
            manual = "Check for other services alongside the InstaHelp reference"
        if not key:
            reason = "Empty review"
        elif insta or category=="Mixed":
            reason = "InstaHelp or mixed InstaHelp"
        elif SPAM.search(text):
            reason = "Spam or promotion"
        elif IRRELEVANT.search(text) or PARTNER.search(text):
            reason = "Clearly irrelevant or partner-only"
        elif key in seen:
            duplicate_of = seen[key]
            reason = "Exact duplicate"
        else:
            seen[key] = row["record_id"]
        rows.append(dict(row,review_id=row["record_id"],eligibility="Excluded" if reason else "Eligible",
                         exclusion_reason=reason,manual_review=manual,duplicate_of=duplicate_of))
    return sorted(rows,key=lambda row:int(row["input_row"]))

def prepare(directory=DATA, source=SOURCE, sheet=None):
    rows = clean_reviews(source,sheet)
    eligible = [r for r in rows if r["eligibility"]=="Eligible"]
    golden = directory/"golden_dataset.csv"
    existing = load_csv(golden)
    if golden.exists():
        ids = [r["review_id"] for r in existing]
        if len(ids)!=SIZE or len(set(ids))!=SIZE:
            raise ValueError("The frozen golden dataset must contain 20 distinct rows")
        by_id = {r["review_id"]:r for r in eligible}
        if any(rid not in by_id for rid in ids):
            raise ValueError("The frozen golden dataset no longer matches the eligible corpus")
        if any(row["original_review"]!=by_id[row["review_id"]]["original_review"] for row in existing):
            raise ValueError("The frozen golden review text differs from the current source")
    elif len(eligible)<SIZE:
        directory.mkdir(parents=True,exist_ok=True)
    else:
        selected = random.Random(SEED).sample(eligible,SIZE)
        atomic_csv(golden,[dict(golden_order=i,**r) for i,r in enumerate(selected,1)],["golden_order",*REVIEW_COLUMNS])
    atomic_csv(directory/"review_inventory.csv",rows,REVIEW_COLUMNS)
    atomic_csv(directory/"cleaning_audit.csv",rows,AUDIT_COLUMNS)
    reasons = {}
    for row in rows:
        reason = row["exclusion_reason"]
        if reason:
            reasons[reason] = reasons.get(reason,0)+1
    summary = dict(version=POLICY,raw=len(rows),eligible=len(eligible),excluded=len(rows)-len(eligible),
        exclusion_reasons=reasons,manual_review=sum(bool(r["manual_review"]) for r in rows),
        golden_count=len(load_csv(golden)),seed=SEED,source_file=source.name,
        corpus_fingerprint=digest([(r["review_id"],r["original_review"],r["eligibility"]) for r in rows]))
    (directory/"cleaning_manifest.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    return summary

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",type=Path,default=SOURCE)
    parser.add_argument("--sheet")
    parser.add_argument("--directory",type=Path,default=DATA)
    args=parser.parse_args()
    result=prepare(args.directory,args.dataset,args.sheet)
    print(json.dumps(result,indent=2))
    if result["golden_count"]<SIZE:
        raise SystemExit("Fewer than 20 eligible reviews. No golden dataset was fabricated.")

