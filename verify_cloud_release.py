"""Smoke-test a clean Community Cloud checkout without private inputs."""
import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT=Path(__file__).resolve().parent

def verify():
    manifest=json.loads((ROOT/"public_data/canonical_manifest.json").read_text(encoding="utf-8"))
    app=AppTest.from_file(str(ROOT/"streamlit_app.py"),default_timeout=90).run()
    assert not app.exception,[e.message for e in app.exception]
    assert not any(b.label=="Save Intervention" for b in app.button)
    assert any(m.label=="Eligible in scope" and m.value==str(manifest["eligible"]) for m in app.metric)
    assert any("deterministic" in c.value for c in app.caption)
    app.text_input[0].set_value("What evidence is supported in review UC-0552?")
    next(b for b in app.button if b.label=="Ask").click().run()
    assert not app.exception,[e.message for e in app.exception]
    assert any("UC-0552" in b.label for b in app.button)
    app.multiselect(key="platform_source").set_value(["Google Play"])
    next(b for b in app.button if b.label=="Apply Filters").click().run()
    google=manifest["source_coverage"]["Google Play"]
    assert any(f"{google:,} of {manifest['eligible']:,}" in c.value for c in app.caption)
    for page in ("Customer Research","Customer Journey","Opportunities","Evidence Explorer","AI Validation","Evidence Log","Overview"):
        app.get("button_group")[0].set_value(page).run()
        assert not app.exception,(page,[e.message for e in app.exception])
        if page=="AI Validation":
            expected=manifest["evaluation_versions"][0]
            assert any(m.value==f"{expected['comparable']}/{expected['planned']}" for m in app.metric)
        if page=="Evidence Log":
            assert len(app.get("download_button"))>=8
        if page=="Opportunities":
            assert any(w.label=="Select opportunity evidence" for w in app.selectbox)
        if page=="Customer Research":
            app.selectbox(key="customer_research_area").set_value("Research questions").run()
            assert not app.exception
            assert sum(w.label=="Ask Follow-up" for w in app.button)==8
        print(f"{page} passed",flush=True)
    next(b for b in app.button if b.label=="Clear All Filters").click().run()
    assert any(f"{manifest['eligible']:,} of {manifest['eligible']:,}" in c.value for c in app.caption)
    print("Cloud snapshot, chatbot citations, filters, evaluation and downloads verified.",flush=True)

if __name__=="__main__":
    verify()

