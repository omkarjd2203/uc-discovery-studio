import pandas as pd
import pytest

from studio_intelligence import corpus_evidence, latent_index, opportunity_rows, question_scope, retrieve

@pytest.fixture
def corpus():
    records = pd.DataFrame([
        ("a","B","Google Play","AC & Appliance Repair","It has become difficult to reach Customer care."),
        ("b","B","Kaggle archive","Home Cleaning","He came half an hour late. The worst customer support."),
        ("c","C","Google Play","Unknown","Excellent service."),
        ("d","D","Google Play","Unknown","The worst customer support."),
        ("e","B","Google Play","Water Purifier Services","I purchased an Urban Company Native water purifier. The unit developed a severe leak."),
        ("f","B","Google Play","AC & Appliance Repair","The refrigerator screen went blank."),
    ], columns=["record_id","tier","source","service_category","analysis_text"])
    labels = pd.DataFrame(columns=["field"])
    frictions = pd.DataFrame(columns=["record_id","friction_subcategory","friction_quote"])
    return records, corpus_evidence(records,frictions,labels)

def test_scope_and_linked_quotes(corpus):
    records,evidence = corpus
    assert "d" not in set(evidence.record_id)
    assert "app" not in set(evidence.topic)
    assert "product" in set(evidence[evidence.record_id.eq("e")].topic)
    index = records.set_index("record_id").analysis_text
    assert all(row.quote in index[row.record_id] for row in evidence.itertuples())
    active = records[records.tier.ne("D")]
    top = opportunity_rows(active,evidence)[0]
    assert (top["key"],top["n"],top["denominator"])==("support",2,5)
    assert top["source_bases"]=={"Google Play":4,"Kaggle archive":1}

def test_query_stays_in_service_and_source_scope(corpus):
    records,evidence = corpus
    active = records[records.tier.ne("D")]
    index = latent_index(active,evidence)
    scoped,services = question_scope("What about AC support?",active)
    assert services=={"AC & Appliance Repair"}
    ids,topics = retrieve("What about AC support?",index,scoped,evidence)
    assert ids[:1]==["a"]
    assert set(ids)<=set(scoped.record_id)
    assert topics==["support"]

