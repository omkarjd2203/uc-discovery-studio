"""Regression tests for provenance, explicit behavioural signals and scoped comparisons."""
from customer_research import separate_behaviour
from engine_chat import answer
from golden_data import DATA, load_csv
from studio_audit import compatible_checkpoint, evaluation_versions, validate_inputs

def test_active_scope_and_evaluation_versions_reconcile():
    inventory,cleaning,gold,human=validate_inputs(DATA)
    assert len(inventory)==cleaning["raw"]
    assert cleaning["raw"]-cleaning["excluded"]==cleaning["eligible"]
    assert len(gold)==20 and len(human)==120
    versions=evaluation_versions(DATA,gold,human)
    assert {(r["exact_matches"],r["comparable"]) for r in versions} >= {(38,80),(60,115)}
    eligible,checkpoint,_=compatible_checkpoint(DATA)
    assert set(checkpoint).issubset(eligible)
    assert all(len(v[0])==6 for v in checkpoint.values())

def test_independent_actual_and_future_signals_preserved():
    review={"original_review":"I booked AC service again. I will not use UC again.",
            "source":"Google Play","evidence_type":"Written review"}
    results=separate_behaviour(review)
    assert "Booked Again" in results["actual_observed"]
    assert "Unwilling to Return" in results["future_observed"]

def test_recovery_does_not_satisfy_actual_repeat():
    review={"original_review":"I booked again under warranty.","source":"Google Play","evidence_type":"Written review"}
    assert not separate_behaviour(review).get("actual_observed")

def test_question_id_and_direct_review_lookup_use_original():
    review=load_csv(DATA/"golden_dataset.csv")[0]
    rid=review["review_id"]
    records={rid:(review,{"service_category":{"Appliance & AC Repair"}})}
    evidence={"review_id":rid,"field":"service_requirement_trigger","label":"Breakdown",
              "evidence":review["original_review"][:20]}
    groups={rid:[evidence]}
    index=([],None,None)
    mapped={"RQ2":(("service_requirement_trigger",),"Follow-up")}
    result=answer("Answer RQ2",records,groups,index,mapped)
    assert result["intent"]=="research_question"
    assert result["matched"]==1
    record_answer=answer(f"What evidence supports review {review['input_id']}?",records,groups,index,mapped)
    assert record_answer["intent"]=="review" and record_answer["evidence"][0]["record_id"]==rid

