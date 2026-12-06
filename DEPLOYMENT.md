# Streamlit Community Cloud release

The Community Cloud entrypoint is **streamlit_app.py**, at the repository root. It opens the existing Streamlit research UI in read-only mode. The original **app.py** remains the local editor entrypoint.

## Release preparation

1. On the private workstation run `python build_public_snapshot.py` from the project root. This packages the current compatible classification checkpoint and preserves the evaluation denominators from the frozen sample. Review the generated release before uploading.
2. Upload the root Python source files, `config.json`, `taxonomy.json`, `requirements.txt`, `.streamlit/config.toml`, `.gitignore`, the documentation and all files under `public_data/`. Those files contain the portable public research snapshot and reports.
3. Exclude `data/`, `outputs/`, `output/`, `output_v2/`, backups, trial runs, the original workbook, private conversations, SQLite state, locally cached models and credentials. They remain on the private workstation. The project ignore rules also exclude `.env` variants, virtual environments and local caches.
4. The public review feed carries approved verbatim excerpts for selected reviews, with stable public aliases and source provenance. Other reviews have public metadata and evidence-linked classifications with their original wording held locally. The bundle retains the verified evidence indicator, so suppressing an excerpt does not remove its review from analysis.

## Local launch

```powershell
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py --server.port 8503
```

Use Python **3.14**. Keep **app.py** for local editing.

```powershell
python -m streamlit run app.py --server.port 8501
```

No Linux system packages are required.

## Community Cloud settings

| Setting | Value |
|---|---|
| Repository | `omkarjd2203/uc-discovery-studio` |
| Branch | `main` |
| Main file path | `streamlit_app.py` |
| Python in Advanced settings | `3.14` |
| Secrets | Leave blank for deterministic research queries |
| Custom subdomain | Optional |

The repository was checked before staging and had no default branch or commits. Upload and deploy only after approval.

The cloud app consumes the checked-in snapshot. It does not connect to local Ollama, start classification, write durable edit records, or require an external API. Completed, partial, failed and unattempted classification counts describe the packaged checkpoint.

## Optional hosted model

To use an already provisioned OpenAI-compatible provider, add these optional settings to Community Cloud Secrets. Set the URL to its HTTPS chat-completions endpoint.

```toml
UC_HOSTED_CHAT_URL = "https://provider.example/v1/chat/completions"
UC_HOSTED_CHAT_MODEL = "your-existing-model-name"
UC_HOSTED_CHAT_API_KEY = "your-existing-provider-key"
```

Aggregates and citations remain deterministic. A validated hosted response can reorder the supplied facts. A missing or failed hosted call leaves the deterministic answer available. The UI identifies the mode used.

## Refreshing the public snapshot

For a later release, finish or checkpoint processing locally, regenerate the local reports, rebuild the public snapshot, and review the changed artifacts before uploading. The baseline source, frozen sample, manual annotations and local Evidence Log remain unchanged. Public sessions are read-only and may be restarted by the host.

