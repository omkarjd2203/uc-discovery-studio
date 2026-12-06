# Urban Company Discovery Engine

This local Streamlit workspace turns the selected workbook or CSV into auditable qualitative research. The source workbook is read-only. Output includes original text and source metadata, so review those fields before sharing the exports.

## Run locally

For Streamlit Community Cloud use `streamlit_app.py` with Python 3.14 and the sanitized
`public_data/` release snapshot. See [DEPLOYMENT.md](DEPLOYMENT.md) for the exact settings,
artifact refresh process and local public-mode checks. The private local editor remains
available through `app.py`.

```powershell
python -m pip install -r requirements.txt
python discovery.py --dataset Urban_Company_Reviews.xlsx --sheet Reviews
python -m streamlit run app.py --server.headless true --server.port 8501
python -m pytest -q
```

The Hybrid AI Discovery Studio opens on **Overview**. Customer Research contains the analytical lenses and eight project questions. Shared filters are applied explicitly and remain active across research pages. The Ask the Engine launcher combines deterministic corpus queries with a local semantic index. On the local workspace, **Editor access** uses the token in `data/.editor-token` or the `UC_EDITOR_TOKEN` environment variable. Generate the local token and refresh submission artifacts with `python project_evidence.py --init-editor`. Keep it private.

`python studio_audit.py` verifies the frozen review and annotation scope, reconciles compatible SQLite checkpoints, and reproduces the historical six-question evaluations. It writes `data/canonical_manifest.json` and `outputs/DATA_AND_AI_AUDIT.md`. After regenerating the research outputs with `python discovery_reports.py`, rerun the audit to record the current output digests.

Set `UC_PUBLIC=1` on the public Streamlit instance. This disables editor controls and local-model calls, restricts public review text to approved excerpts, and serves redacted Evidence Log exports. The link `?view=evidence` opens the read-only log. Public mode does not expose the original workbook, local app, human-label file, or model endpoint. Host this read-only instance behind an HTTPS endpoint for external access.

Open http://localhost:8501. Use `--dataset` and `--sheet` to select another input. The default dataset is Urban_Company_Reviews.xlsx and the default destination is output_v2. Set `DISCOVERY_OUTPUT` before launching the dashboard to select another v2 snapshot. The original workflow is available with `python discovery.py --legacy` and `DISCOVERY_VIEW=legacy` for the original dashboard.

The workspace opens on Retention Research, including the eleven research sections and shared corpus filters. The earlier opportunity overview and Ask the data remain available. The Research archive opens the earlier detailed research and validation views.

Run `python studio_intelligence.py` after updating the classified snapshot to refresh the Customer Intelligence workbook, including the opportunity backlog, evidence excerpts, and row inventory.

## Golden dataset and 90-day repeat research

```powershell
python golden_data.py
python golden_ai.py --scope rules
python golden_ai.py --scope golden --model qwen2.5:3b
python golden_reporting.py
python full_ai_run.py --model qwen2.5:3b
python discovery_reports.py
```

The cleaning pass records eligibility decisions from the original workbook and preserves the random 20-review sample drawn with seed 42 in `data/golden_dataset.csv`. The **Human Validation** tab provides six shared questions with an answer and exact supporting evidence for each. Human labels remain separate from AI labels. The earlier ten-question results are in `data/archive_golden_10`.

The golden AI command resumes from per-span checkpoints. Full AI classification uses the evaluated model and prompt, writes checkpoints per review and publishes throughput in `data/ai_processing_progress.json`. Restart with the same model and prompt to resume. Use `--retry-failed` to revisit failed or partial reviews while retaining successful results. Additional fields are exported separately and remain outside human validation. The evaluation view distinguishes the initial run from post-correction performance and reports the comparable and planned denominators. Observed public-review frequencies do not establish 90-day retention.

## Local AI, sampling and resume

```powershell
ollama list
python discovery.py --development --model qwen2.5:3b --limit 2 --timeout 45
python discovery.py --development --model qwen2.5:3b
python discovery.py --provider ollama --model qwen2.5:3b
```

The limited command is a smoke test. The full development suite must pass for that model and pipeline version before a dataset-wide AI run can start. Use the same model and output directory to reuse successful pass checkpoints in SQLite. Failed passes can be retried. Configure the timeout with `--timeout` or the v2 section of config.json. The active dashboard displays whether it is using rules or hybrid output. `--provider auto` discovers Ollama models and uses rules when none are reachable.

Copy `.env.example` to `.env` to configure the local Ollama endpoint. The three extraction passes send redacted analytical text to Ollama. The earlier OpenAI-compatible workflow remains available through `--legacy`.

## Evidence and metric

- The record view distinguishes direct behavioural evidence, actionable experiences, general experiences and excluded records. Research counts use eligible record IDs. Public conversations are displayed as conversation summaries.
- Unknown fields reflect evidence gaps. Failed and pending AI passes are tracked separately. The near-duplicate pass compares long, lexically similar text and may miss paraphrases.
- The evidence gate checks each model claim against both its quoted text and the surrounding context. Rejected claims and reasons are available in development reports or the processing export. The independent sample requires human annotations before reporting agreement.
- The decision and opportunity views describe this convenience sample. Supporting counts are unique records. Multi-label percentages can exceed 100 percent. Opportunity scores use configurable weights and qualitative assumptions.
- The qualitative opportunity map is the default. The booking upload expects customer_id, booking_id, completed_at, category, status, is_redo, is_warranty, and is_refunded. Earliest eligible completion anchors each customer. A fully observed anchor can qualify for a repeat through day 90. Same-day repeats require distinct timestamps. Blank eligibility flags are treated as insufficient.
- The validation workspace persists classifications and correction history in SQLite. Agreement is pending until humans contribute labels.

## Outputs

The versioned output contains inventory, cleaning and exclusion workbooks, classified records and supporting evidence, analytical and validation exports, the evidence log and a run summary. The application reads the dashboard SQLite snapshot and stores annotation history in the state database. The manifest includes before-and-after coverage and processing counts.
