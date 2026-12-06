import json
import random

import pandas as pd
import pytest

from golden_ai import parse_answer, repeat_label
from golden_data import DATA, clean_reviews, load_csv, prepare
from golden_review import evaluation, human_labels, save_human
from golden_schema import QUESTIONS, SCHEMA_VERSION

def test_cleaning_eligibility_and_duplicates(tmp_path):
    path=tmp_path/"reviews.csv"
    pd.DataFrame({"Review text":["Good"," Good ","Insta-Help service is late","Insta Help booking",
        "AC repair was good. InstaHelp was bad.","Used a house maid elsewhere","Too expensive","","Buy followers"],
        "Source":["Test"]*9}).to_csv(path,index=False)
    rows=clean_reviews(path)
    assert sum(row["exclusion_reason"]=="Exact duplicate" for row in rows)==1
    assert sum(row["exclusion_reason"]=="InstaHelp or mixed InstaHelp" for row in rows)==3
    assert any(row["manual_review"] and row["eligibility"]=="Eligible" for row in rows)
    assert any(row["original_review"]=="Good" and row["eligibility"]=="Eligible" for row in rows)
    assert {row["exclusion_reason"] for row in rows} >= {"Empty review","Spam or promotion"}

def test_frozen_sample_matches_random_draw(tmp_path):
    stats=prepare(tmp_path)
    first=load_csv(tmp_path/"golden_dataset.csv")
    eligible=[r for r in load_csv(tmp_path/"review_inventory.csv") if r["eligibility"]=="Eligible"]
    actual=load_csv(DATA/"golden_dataset.csv")
    assert stats["golden_count"]==len(first)==len(actual)==20
    expected=[r["review_id"] for r in random.Random(42).sample(eligible,20)]
    assert [r["review_id"] for r in first]==[r["review_id"] for r in actual]==expected
    prepare(tmp_path)
    assert load_csv(tmp_path/"golden_dataset.csv")==first

def test_human_roundtrip_no_invented_evidence(tmp_path):
    review=dict(review_id="one",input_id="UC-TEST",original_review="Excellent service.")
    values={q:([], "") for q in QUESTIONS}
    values["Q3"]=(["Satisfied"],"invented")
    with pytest.raises(ValueError,match="exact text"):
        save_human(review,values,tmp_path)
    values["Q3"]=(["Satisfied"],"Excellent service.")
    save_human(review,values,tmp_path)
    assert len(human_labels(tmp_path))==6
    values["Q3"]=(["Unknown"], "")
    save_human(review,values,tmp_path)
    assert len(human_labels(tmp_path))==6
    assert next(r for r in human_labels(tmp_path) if r["question_id"]=="Q3")["answer"]=='["Unknown"]'

def test_repeat_guard():
    original="Will definitely call her again."
    good,bad=parse_answer(dict.fromkeys(QUESTIONS,[])|{"Q5":[["Booked Again",1],["Willing to Return",1]]},
                          [original],{"original_review":original})
    assert [r["answer"] for r in good]==["Willing to Return"]
    assert len(bad["Q5"])==1
    assert repeat_label("I booked again under warranty.",{}) is None
    assert repeat_label("I booked AC service again.",{})=="Booked Again"
    assert repeat_label("I have used UC for years.",{}) is None

def test_exclusive_absence_alternative(tmp_path):
    values={q:([], "") for q in QUESTIONS}
    values["Q6"]=(["DIY","None Explicitly Mentioned"],"I repaired it myself.")
    with pytest.raises(ValueError,match="single answer"):
        save_human(dict(review_id="one",input_id="UC-TEST",original_review="I repaired it myself."),values,tmp_path)

def test_evaluation_uses_paired_fields_and_excludes_pending():
    def row(q,value,status="AI classified"):
        return dict(review_id="a",question_id=q,answer=json.dumps([value]),processing_status=status,
                    annotations="[]",evidence="",schema_version=SCHEMA_VERSION)
    scored=evaluation([row("Q2","Post-service Support"),row("Q5","Unknown")],
        [row("Q2","Quality & Reliability"),row("Q5","Unknown","AI pending")],
        [dict(review_id="a",original_review="It was good.")])
    assert scored["totals"]["pairs"]==1
    assert scored["totals"]["matches"]==0
    assert scored["totals"]["fp"]==scored["totals"]["fn"]==1
    assert scored["review_pairs"]==0

