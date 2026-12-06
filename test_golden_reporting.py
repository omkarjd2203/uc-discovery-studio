import json

from golden_reporting import compare
from golden_schema import SCHEMA_VERSION

def label(q,answers,status="AI classified",annotations=()):
    return dict(review_id="r1",question_id=q,answer=json.dumps(answers),evidence="",
                processing_status=status,schema_version=SCHEMA_VERSION,annotations=json.dumps(annotations))

def test_sets_failures_and_informative_denominators():
    human=[label("Q2",["Quality & Reliability","Post-service Support"]),label("Q4",["Price","Customer Support"]),
           label("Q5",["Unknown"]),label("Q6",["None Explicitly Mentioned"])]
    ai=[label("Q2",["Post-service Support","Quality & Reliability"],annotations=[
            {"answer":"Post-service Support","evidence":"support"},{"answer":"Quality & Reliability","evidence":"quality"}]),
        label("Q4",["Price"],annotations=[{"answer":"Price","evidence":"invented"}]),
        label("Q5",["Unknown"],status="AI failed"),label("Q6",["None Explicitly Mentioned"])]
    rows,result=compare([dict(review_id="r1",input_id="UC-1",original_review="The quality and support were good.")],human,ai)
    assert result["planned"]==6
    assert result["comparable"]==3 and result["exact_matches"]==2 and result["failed"]==1
    assert result["mismatches"]==result["partial_matches"]==1
    assert result["informative_agreement"]==1/2
    assert result["end_to_end"]==2/6
    assert result["evidence_grounding_rate"]==2/3
    assert next(r for r in rows if r["question_id"]=="Q5")["status"]=="AI failed"

def test_rank_uses_multiplication_and_distinct_records():
    from discovery_reports import rank_opportunities
    records={rid:({"source":source,"input_id":rid},{"service_category":{"Cleaning"}})
             for rid,source in [("a","Google Play"),("b","Kaggle archive")]}
    rows=[dict(review_id=rid,field="customer_pain_points",label="Hidden add-ons",evidence="Hidden charges.")
          for rid in ("a","a","b")]
    result=rank_opportunities(records,rows)[0]
    assert result["supporting_reviews"]==2
    assert result["score"]==result["reach"]*result["impact"]*result["confidence"]*result["controllability"]
    assert result["denominator"]==2

def test_full_run_resumes_without_reclassifying_completed_review(tmp_path, monkeypatch):
    import full_ai_run as runner
    from golden_ai import PROMPT_VERSION, answer_rows
    from golden_data import DATA, atomic_csv, load_csv

    eligible=[r for r in load_csv(DATA/"review_inventory.csv") if r["eligibility"]=="Eligible"][:2]
    atomic_csv(tmp_path/"review_inventory.csv",eligible,list(eligible[0]))
    (tmp_path/"golden_evaluation_summary.json").write_text(json.dumps({
        "human_assessments":120,"model":"test-local","prompt_version":PROMPT_VERSION}),encoding="utf8")
    attempted=[]
    def classify(review,db,model,timeout,stage):
        attempted.append(review["review_id"])
        return answer_rows(review,[],{},model,PROMPT_VERSION,stage)
    monkeypatch.setattr(runner,"models",lambda:["test-local"])
    monkeypatch.setattr(runner,"classify",classify)
    monkeypatch.setattr(runner,"extract_extra",lambda *args:[])
    runner.run(tmp_path,"test-local",1,limit=1)
    runner.run(tmp_path,"test-local",1)
    runner.run(tmp_path,"test-local",1)
    assert attempted==[r["review_id"] for r in eligible]
    report=json.loads((tmp_path/"ai_processing_progress.json").read_text())
    assert report["successful"]==2 and report["remaining"]==0

