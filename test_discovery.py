from pathlib import Path

import pandas as pd
import pytest

from discovery import (
    Evidence, Extraction, Label, analysis_tables, breakdown, clean, cohort_retention,
    connect, load_records, matching_ids, normalize, process, rules, scope, verify,
)


def samples(*texts):
    return load_records(pd.DataFrame({"Review text": texts}), Path("example.xlsx"), "Test")


@pytest.mark.parametrize("review, field, expected", [
    ("Good service", "actual_repeat_status", None),
    ("Excellent technician, will book again", "actual_repeat_status", None),
    ("Excellent technician, will book again", "future_booking_intention", "Will return"),
    ("Never booking again", "actual_repeat_status", None),
    ("Never booking again", "future_booking_intention", "Will not return"),
    ("My local plumber is cheaper", "provider_switching", None),
    ("My local plumber is cheaper", "motivation", "Affordability"),
    ("I booked AC servicing again after two months", "actual_repeat_status", "Repeat booking reported"),
    ("I booked AC servicing again after two months", "repeat_booking_outcome", None),
    ("I booked AC servicing again after two months", "repeat_booking_timeline", "31 to 60 days"),
    ("The second booking was completed after 45 days", "repeat_booking_outcome", "Completed"),
    ("The second booking was completed after 45 days", "repeat_booking_timeline", "31 to 60 days"),
    ("Booked again under warranty", "repeat_booking_outcome", "Redo or warranty"),
    ("I did not book again", "actual_repeat_status", "No repeat booking reported explicitly"),
])
def test_behaviour(review, field, expected):
    found = {item.label for item in rules(review).labels if item.field == field}
    assert found == ({expected} if expected else set())


def test_cleaning():
    text = "I booked an electrician because the switch stopped working last Saturday."
    good, bad = clean(samples(text, text, text.replace("Saturday","Sunday"), "Good", "Nice app",
                              "Too expensive", "No slots available", "Booked again", "👍",
                              "Insta Help staff arrived late", "I booked AC servicing; InstaHelp arrived late."))
    assert len(good) + len(bad) == 11
    assert {r["exclusion_reason"] for r in bad} >= {"Exact text duplicate", "Low-information feedback", "InstaHelp only"}
    assert {"Too expensive", "No slots available", "Booked again"} <= {r["text"] for r in good}
    assert scope("I booked AC servicing; InstaHelp arrived late.")[0] == "Mixed"


def test_near_duplicate():
    text = "I booked a plumber to replace an old leaking kitchen tap. The plumber arrived late but finished the job after an hour."
    kept, removed = clean(samples(text, text.replace("an hour","one hour")))
    assert len(kept) == len(removed) == 1
    assert removed[0]["exclusion_reason"] == "Near duplicate"
    assert removed[0]["duplicate_group_id"] == kept[0]["record_id"]


def test_quotes_and_counts():
    text = normalize("<br>Too expensive and no slots available.")
    result = verify(rules(text),text)
    assert len([label for label in result.labels if label.field == "pain_point"]) == 2
    invalid=Extraction(labels=[Label(field="city",label="Mumbai",quote="Mumbai",confidence=.8,
                       evidence_type="Explicit customer statement",reason="Claim")],evidence=[])
    with pytest.raises(ValueError,match="Unsupported"):
        verify(invalid,text)
    records=samples(text,"Booked again")
    for r in records:
        r["analysis_text"]=r["text"]
    master,tags,ev=analysis_tables(records,[(r,rules(r["text"]),"processed") for r in records],"rules",[])
    assert set(matching_ids(master,tags,ev,{"pain_point":["High pricing","Unavailable slots"]}))=={records[0]["record_id"]}
    assert not matching_ids(master,tags,ev,{"pain_point":["High pricing"],"actual_repeat_status":["Repeat booking reported"]})
    assert breakdown(master,"pain_point").denominator.eq(2).all()
    assert len(set(ev.research_question_id))==8


def test_checkpoint(tmp_path):
    db=connect(tmp_path/"test.sqlite")
    rows,_=clean(samples("Too expensive","Booked again"))
    first,_=process(rows,db,"rules","rules",limit=1)
    second,_=process(rows,db,"rules","rules")
    assert len(first)==1
    assert sorted(status for _,_,status in second)==["cached","processed"]
    db.close()


def test_missing_columns_and_empty():
    with pytest.raises(ValueError,match="review-text"):
        load_records(pd.DataFrame({"Other":[]}),Path("bad.csv"),"CSV")
    assert clean(samples()) == ([],[])
    master,_,_=analysis_tables([],[],"rules",[])
    assert breakdown(master,"city").empty


def test_cohort_exclusions_and_window():
    rows=pd.DataFrame([
        ("a","1","2026-01-01","Cleaning","Completed",False,False,False),
        ("a","2","2026-01-20","Cleaning","Completed",False,True,False),
        ("a","3","2026-01-25","Cleaning","Completed",False,False,True),
        ("a","4","2026-01-30","InstaHelp","Completed",False,False,False),
        ("a","5","2026-04-02","Cleaning","Completed",False,False,False),
        ("b","6","2026-01-01","Cleaning","Completed",False,False,False),
        ("b","7","2026-04-01","Cleaning","Completed",False,False,False),
        ("c","8","2026-04-30","Cleaning","Completed",False,False,False),
    ],columns=["customer_id","booking_id","completed_at","category","status","is_redo","is_warranty","is_refunded"])
    got=cohort_retention(rows,"2026-05-01").iloc[0]
    assert got.eligible_customers==2 and got.repeat_customers==1


def test_optional_semantic_groups(monkeypatch):
    import discovery
    rows,_=clean(samples("No slots available","No slots available tomorrow"))
    master,tags,_=analysis_tables(rows,[(r,rules(r["analysis_text"]),"processed") for r in rows],"rules",[])
    monkeypatch.setattr(discovery,"request_json",lambda url,payload: {"embeddings":[[1.0,0.0]]*len(payload["input"])})
    groups=discovery.semantic_need_clusters(master,tags,"test-embedding")
    assert groups.supporting_records.to_list()==[2]


def test_research_filters_apply_to_same_evidence_row():
    master=pd.DataFrame({"record_id":["a","b"]})
    evidence=pd.DataFrame({"record_id":["a","a","b"],
        "research_question_id":["RQ1","RQ2","RQ1"],"relevance_level":["INDIRECT","DIRECT","DIRECT"]})
    assert matching_ids(master,pd.DataFrame(),evidence,{"research_question_id":["RQ1"],"relevance_level":["DIRECT"]})=={"b"}


@pytest.mark.parametrize("field,value,quote", [
    ("actual_repeat_status","No repeat booking reported explicitly","I don't like the overall company."),
    ("actual_repeat_status","Repeat booking reported","I will book again."),
    ("future_booking_intention","Will not return","A frequent customer mentioned rebooking a good one."),
])
def test_retention_claims_require_explicit_support(field, value, quote):
    result=Extraction(labels=[Label(field=field,label=value,quote=quote,confidence=.9,
                        evidence_type="Explicit customer statement",reason="Model classification")],evidence=[])
    with pytest.raises(ValueError,match="No explicit statement"):
        verify(result,quote)
