import pandas as pd
import pytest

from behaviour_v2 import behaviour
from discovery_v2 import DEV_IDS, ROOT, adjudicate, materialize, recognize, rule_result, legacy, segments_for_ai
from research_v2 import ask_records, filter_ids

@pytest.fixture(scope="module")
def development_records():
    path = ROOT/"Urban_Company_Reviews.xlsx"
    frame,sheet = legacy.read_source(path)
    records,_ = legacy.clean(legacy.load_records(frame,path,sheet))
    found = {r["input_id"]:r for r in records if r["input_id"] in DEV_IDS}
    assert found.keys() == DEV_IDS
    return found

@pytest.mark.parametrize("rid,field,value",[
    ("UC-0552","friction_subcategory","High service charges"),
    ("UC-0109","friction_subcategory","Inaccessible human support"),
    ("UC-0109","sentiment","Mixed"),
    ("UC-0125","future_intention","Positive"),
    ("UC-0125","provider_preference","Individual professional"),
    ("UC-0125","actual_repeat_status","Unknown"),
    ("UC-0363","friction_subcategory","Slot visibility before payment"),
    ("UC-0677","friction_subcategory","Hidden add-ons"),
    ("UC-0677","friction_subcategory","Lack of price transparency"),
    ("UC-0555","customer_relationship","Long-term customer reported"),
    ("UC-0555","actual_repeat_status","Reported repeat"),
    ("UC-0555","actual_repeat_time_window","Unknown"),
    ("UC-0555","friction_subcategory","Repeated schedule changes"),
    ("UC-0197","friction_subcategory","Checkout price mismatch"),
    ("PC-003","actual_next_provider","Local vendor"),
    ("PC-003","friction_subcategory","Local second opinion"),
    ("PC-003","evidence_type","Public conversation"),
    ("PC-006","journey_stage","Provider consideration"),
    ("PC-006","provider_preference","Individual professional"),
    ("PC-006","actual_repeat_status","Unknown"),
])
def test_actual_data_examples(development_records,rid,field,value):
    record = development_records[rid]
    labels,friction = rule_result(record)
    result,_ = materialize(record,labels,friction,[])
    assert value in result[field].split(" | ")

@pytest.mark.parametrize("review,field,value",[
    ("I have used UC for years.","customer_relationship","Long-term customer reported"),
    ("Regular customer for two years.","actual_repeat_status","Reported repeat"),
    ("I used to book regularly.","actual_repeat_status","Reported repeat"),
    ("I have had multiple services.","actual_repeat_status","Reported repeat"),
    ("I would rather call a local plumber.","provider_preference","Local vendor"),
    ("Never using this app again.","future_intention","Negative"),
    ("I never booked again.","actual_repeat_status","Explicit non-repeat"),
    ("I will book again if the price drops.","future_intention","Conditional"),
    ("I will be using the recordings against them in consumer court.","future_intention",None),
    ("I booked again under warranty.","repeat_booking_outcome","Redo or warranty"),
    ("I booked again under warranty.","actual_repeat_status",None),
    ("If I booked again, I'd ask for another person.","actual_repeat_status",None),
    ("I called a local technician again.","actual_repeat_status",None),
    ("I booked AC service again after 40 days.","actual_repeat_time_window",None),
    ("My second booking was completed 45 days after my first completed booking.","actual_repeat_time_window","Days 31-60"),
    ("Maine AC dobara book kiya.","actual_repeat_status","Reported repeat"),
    ("मैंने फिर से बुक किया।","actual_repeat_status","Reported repeat"),
    ("Dobara book nahi karunga.","future_intention","Negative"),
    ("मैं दोबारा बुक नहीं करूंगा।","future_intention","Negative"),
])
def test_behaviour_guards(review,field,value):
    assert behaviour(review).get(field,set()) == ({value} if value else set())

@pytest.mark.parametrize("review,expected",[
    ("Maine dobara book kiya. Charges bahut high hain.","Hinglish"),
    ("सेवा बहुत खराब थी।","Hindi"),
    ("Très bon service.","Other languages"),
])
def test_language(review,expected):
    labels,_ = recognize({"analysis_text":review})
    assert any(row["field"]=="language" and row["label"]==expected for row in labels)

def test_quote_entailment_and_negation():
    fields = {"actual_repeat_status":["Reported repeat"],"future_intention":["Positive"]}
    record = {"analysis_text":"I said I booked again if the service changed. I will call her again."}
    assert adjudicate(dict(field="actual_repeat_status",label="Reported repeat",quote="I booked again"),record,fields)
    assert not adjudicate(dict(field="future_intention",label="Positive",quote="I will call her again."),record,fields)
    assert adjudicate(dict(field="future_intention",label="Positive",quote="I will book tomorrow."),record,fields)

def test_negated_friction():
    _,friction = recognize({"analysis_text":"There were no hidden charges and the service was good."})
    assert not friction

def test_replacement_booking_after_failed_payment():
    record = {"record_id":"one","analysis_text":"My payment was refunded and I was asked to rebook. When I rebooked, I had to pay upfront."}
    labels,friction = recognize(record)
    row,_ = materialize(record,labels,friction,[])
    assert row["actual_repeat_status"]=="Unknown"
    assert "Replacement booking" in row["recovery_event"]

def test_contradictions_preserve_valid_labels():
    record = {"record_id":"one","analysis_text":"I booked again. I did not book again. Too expensive."}
    labels,friction = recognize(record)
    rejected = []
    row,_ = materialize(record,labels,friction,rejected)
    assert row["actual_repeat_status"]=="Unknown"
    assert row["friction_subcategory"]=="High service charges"
    assert len(rejected)==1

def test_filter_or_and_empty_values():
    frame = pd.DataFrame([
        dict(record_id="1", sentiment="Positive | Mixed", language="", input_id="A",analysis_text="gas repair slot",
             friction_subcategory="A", positive_value="",service_category="Unknown"),
        dict(record_id="2", sentiment="Negative", language="English", input_id="B",analysis_text="gas repair price",
             friction_subcategory="B", positive_value="",service_category="Unknown"),
    ])
    evidence = pd.DataFrame([("1","RQ1","INDIRECT"),("1","RQ2","DIRECT"),("2","RQ1","DIRECT")],
                            columns=["record_id","research_question_id","relevance_level"])
    assert filter_ids(frame,evidence,{"sentiment":["Mixed","Negative"],"language":["Unknown"]},"gas slot")=={"1"}
    assert filter_ids(frame,evidence,{"research_question_id":["RQ1"],"relevance_level":["DIRECT"]})=={"2"}
    assert ask_records("gas repair",frame,evidence)[0].record_id.to_list()==["1","2"]

def test_segment_size_and_record_text():
    text = " ".join(["First sentence."]*20)
    parts = list(segments_for_ai(text,60))
    assert all(len(part)<=60 for part in parts)
    assert " ".join(parts)==text

