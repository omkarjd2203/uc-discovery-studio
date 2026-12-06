"""Regression tests for evidence integrity, public-mode privacy and grounded query calculations."""
import json
import sqlite3
from contextlib import closing

import pytest

from engine_chat import answer, route
from golden_data import DATA, load_csv
from project_evidence import add_intervention, apply_revision, bootstrap, editor_authenticated, events, open_db, public_event, record_event, save_score, score_overrides

def test_append_only_historical_and_human_revisions(tmp_path):
    record_event("Test baseline",("SYSTEM","Research"),"Recorded original.",directory=tmp_path,key="stable")
    record_event("Test baseline",("SYSTEM","Research"),"Recorded original.",directory=tmp_path,key="stable")
    assert len(events(tmp_path))==1
    intervention=add_intervention("finding","Original","Modified","New output","Private reason","UC-0001",directory=tmp_path)
    applied=apply_revision(intervention,tmp_path)
    assert applied==apply_revision(intervention,tmp_path)
    by_id={row["event_id"]:row for row in events(tmp_path)}
    assert by_id[intervention]["original_ai_output"]=="Original"
    assert by_id[applied]["linked_previous_event_id"]==intervention
    assert by_id[applied]["revised_output"]=="New output"
    with closing(open_db(tmp_path)) as db:
        with pytest.raises(sqlite3.IntegrityError,match="append-only"):
            db.execute("DELETE FROM events")

def test_score_adjustment_preserves_original_and_public_export_masks_notes(tmp_path):
    with pytest.raises(ValueError,match="rationale"):
        save_score("price",{"reach":1},[3,2,1,2],"Modified","",tmp_path)
    save_score("price",{"reach":1},[3,2,1,2],"Modified","Contact private@example.com.",tmp_path)
    logged=score_overrides(tmp_path)["price"]
    assert logged["original_ai_output"]=={"reach":1}
    assert logged["human_recommendation"]==[3,2,1,2]
    payload=json.dumps(public_event(logged))
    assert "private@example.com" not in payload
    assert "[3, 2, 1, 2]" in payload

def test_public_mode_never_uses_local_editor_token(monkeypatch):
    monkeypatch.setenv("UC_PUBLIC","1")
    monkeypatch.delenv("UC_EDITOR_TOKEN",raising=False)
    assert not editor_authenticated("any-token")

def test_hinglish_chat_counts_unique_records_and_links_exact_quotes():
    reviews=load_csv(DATA/"golden_dataset.csv")[:2]
    records={row["review_id"]:(row,{"service_category":{"Unknown"}}) for row in reviews}
    rid=reviews[0]["review_id"]
    row=dict(review_id=rid,field="customer_pain_points",label="Support",
             evidence=reviews[0]["original_review"][:33])
    result=answer("Sabse important customer pain points kya hain?",records,{rid:[row,row]},([],None,None),{})
    assert result["searched"]==2 and result["matched"]==1
    assert result["facts"]==["Support · 1 of 2 eligible reviews."]
    assert result["evidence"][0]["record_id"]==rid
    assert result["evidence"][0]["quote"] in reviews[0]["original_review"]
    assert route("Customers UC ko dobara book kyun nahi karte?")=="repeat"
    assert route("दोबारा बुक क्यों नहीं करते?")=="repeat"

def test_unsupported_chat_returns_insufficient_evidence():
    result=answer("Which planet orbits fastest?",{}, {},([],None,None),{})
    assert result["answer"]=="Insufficient Evidence."
    assert not result["facts"] and not result["evidence"]

def test_exact_praise_does_not_support_post_service_expectation():
    from retention_app import admissible_extra

    praise="she is very dignified lady thank you so much"
    row={"field":"post_service_expectations","answer":praise,"evidence":praise}
    assert not admissible_extra(row,praise)
    statement="I expect a follow-up after the repair."
    assert admissible_extra(dict(row,answer="Expected follow-up",evidence=statement),statement)

