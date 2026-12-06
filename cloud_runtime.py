"""Paths for the standalone, read-only Community Cloud snapshot."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PUBLIC_DATA = ROOT / "public_data"
PUBLIC_REPORTS = PUBLIC_DATA / "reports"

def cloud_mode():
    return os.getenv("UC_CLOUD") == "1"

def data_path(name):
    return (PUBLIC_DATA if cloud_mode() else ROOT / "data") / name

def report_path(name):
    return (PUBLIC_REPORTS if cloud_mode() else ROOT / "outputs") / name

def load_snapshot():
    payload = json.loads((PUBLIC_DATA / "corpus.json").read_text(encoding="utf-8"))
    records = {r["record"]["review_id"]:(r["record"],{key:set(values) for key,values in r["fields"].items()})
               for r in payload["reviews"]}
    return records, payload["findings"]

def has_evidence(row):
    """Public rows may retain audited support without publishing the excerpt."""
    return bool(row.get("evidence") or row.get("evidence_verified"))

