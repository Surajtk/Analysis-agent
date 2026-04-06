# Analysis agent

A **Streamlit** chat application that answers questions about tabular data using an **OpenAI** tool-calling agent. It ships with a **Formula 1** dataset and supports **uploading your own** CSV, **Excel (.xlsx)**, or ZIP archives (multiple tables). The UI shows schema, inferred relationships, an **automatic analysis plan** (heuristic profile and suggested steps), dataset health, chat history, and structure-based suggested questions (no extra LLM calls for those). The agent receives a compact **data contract** (table names, dtypes, join hints) in its system prompt so answers stay grounded in the loaded files.

---

## Project description

The agent loads data into **pandas** `DataFrame`s and exposes tools to run **SQL** (via **DuckDB** over in-memory frames) or **Python/pandas** code, optionally returning **Plotly** charts. The LLM must use tools for factual answers; prompts are grounded in the active dataset.

**Single agent mode**

All datasets (including the bundled **F1 sample** and anything you upload) use the **same tools**: `execute_sql_query` (DuckDB) and `execute_pandas_code` (pandas). The built-in sample is loaded from `data/f1/` under the id `sample_f1`; uploads live under `uploads/` (see `config.BUILTIN_DATASET_ID`).

---

## Features

- **Chat** with streaming status, optional “fix last user message”, and **session history** (popover).
- **Data Source**: **Sample: F1 racing** (bundled tables) or saved uploads; **rename** (display name in UI) and **remove from list** (registry soft-delete; on-disk files unchanged).
- **Uploads**: CSV (delimiter sniffing), **.xlsx** (per sheet → table), ZIP of CSV/xlsx, or multiple files → **one bundle** with a manifest when multi-table.
- **Sidebar**: dynamic **schema**, **relationships** (shared column names), **analysis plan** (nulls, dupes, join hints, suggested steps), **dataset health**, **query history** (tool calls).
- **Data contract**: appended to the system prompt each turn (schema + join hints) so the model stays grounded; the sidebar **analysis plan** is separate and uses **no LLM** (pure heuristics).
- **Suggested questions**: generated from column types, data-quality hints, and detected joins (**no** separate model call).
- **Export**: HTML report of the conversation.
- **Theming**: light “Data Studio” style via injected CSS (see `analysis-agent.py`).

---

## Source code layout

```
Analysis-agent/          # at repository root
├── analysis-agent.py                 # Streamlit UI, session state, sidebar, chat
├── agent.py               # OpenAI client, system prompts, run_agent / run_agent_stream
├── tools.py               # DuckDB SQL, pandas execution, Plotly charts, tool schemas
├── data_loader.py         # F1 load, uploads, bundles, registry, schema/heuristics
├── config.py              # Paths, models, env, suggested-question templates
├── reporting.py           # HTML export for chat transcript
├── memory.py              # Optional session memory stub (not wired in Streamlit)
├── demo_queries.py        # Example script-style usage of the agent
├── requirements.txt       # Python dependencies (see below)
├── .env.sample            # Example environment file (copy to .env)
├── .streamlit/
│   └── config.toml        # Streamlit theme accent
├── data/
│   └── f1/                # Bundled F1 CSVs (see Dataset section)
└── uploads/               # User uploads + registry.json (created at runtime)
```

---

## Setup

### 1. Python environment

Use **Python 3.10+** (3.11 works well).

```bash
cd Analysis-agent
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. API key

Create a `.env` file in this directory (do not commit real keys):

```bash
cp .env.sample .env
# Edit .env and set:
# OPENAI_API_KEY=sk-...
```

`config.py` loads variables with `python-dotenv`.

### 3. Optional: Streamlit credentials

Not required for local use. For deployment, follow [Streamlit secrets](https://docs.streamlit.io/develop/concepts/connections/secrets-management) if you prefer not to use `.env`.

---

## How to run (step-by-step)

1. Activate the virtual environment (see above).
2. Ensure `.env` contains a valid `OPENAI_API_KEY`.
3. From **`Analysis-agent/`** at the repo root (the folder that contains `analysis-agent.py`):

```bash
streamlit run analysis-agent.py
```

4. Open the URL shown in the terminal (usually `http://localhost:8501`).
5. Under **Data Source**, choose **Sample: F1 racing** or a **saved upload**; pick **Fast** or **Deep** model; ask a question or use suggested prompts when the chat is empty.

**CLI smoke test:** run `python demo_queries.py` from `Analysis-agent/` to exercise the agent without Streamlit (see script header for usage).

---

## Dataset information

### Included F1 data

The repo includes **Ergast-derived-style** F1 tables under:

`data/f1/`

Typical files: `races.csv`, `results.csv`, `drivers.csv`, `constructors.csv`, `lap_times.csv`, `pit_stops.csv`, `circuits.csv`, `driver_standings.csv`, `constructor_standings.csv`, and others (`qualifying.csv`, `sprint_results.csv`, etc., depending on what was packaged).

Paths are resolved from `config.py` relative to the app directory, so running from another working directory still finds `data/f1/` when you start Streamlit from the project folder or use the same package root.

### Custom data

- **Single CSV** → normalized and stored as `uploads/<sanitized_name>.csv`.
- **Single-sheet Excel (.xlsx)** → one table, same path pattern as a single CSV.
- **Multi-sheet .xlsx, ZIP (CSV and/or .xlsx), or multiple files in one upload** → `uploads/bundles/<bundle_id>/` with one CSV per table/sheet and `manifest.json`.
- **UI metadata** (upload time, hidden flag, display name) lives in `uploads/registry.json`.

You can swap in alternate F1 CSVs under `data/f1/`; keep **table and column names** consistent with what the bundled sample expects if you want existing F1-specific suggested prompts and season filters to behave predictably. The agent always uses the same **generic** SQL/pandas tools for every dataset.

---

## Dependencies (`requirements.txt`)

| Package | Role |
|---------|------|
| `streamlit` | Web UI |
| `pandas` | Tables |
| `openai` | Chat + tool calls |
| `python-dotenv` | Load `.env` |
| `duckdb` | SQL over DataFrames |
| `plotly` | Charts in tools / UI |
| `openpyxl` | Read `.xlsx` uploads (pandas) |

Install with:

```bash
pip install -r requirements.txt
```

---

## Supporting documentation

- **Tool behavior**: see docstrings and helpers in `tools.py` (`execute_sql_query`, `execute_pandas_code`, chart helpers).
- **Agent loop**: `agent.py` (`run_agent`, `run_agent_stream`).
- **Upload & registry**: `data_loader.py` (`save_uploaded_files`, `load_saved_dataset`, `read_csv_flexible`, `build_data_contract_text`, `build_analysis_plan`, registry functions).
- **Streamlit options**: `.streamlit/config.toml`.

---

## Troubleshooting

| Issue | Suggestion |
|-------|------------|
| `OPENAI_API_KEY` missing | Ensure `.env` exists next to `config.py` and contains the key. |
| Upload not showing | Run `streamlit run` from `Analysis-agent/` (repo root) or ensure `UPLOADS_DIR` resolves (see `config.py`). |
| Wrong dataset after upload | Select the new source in **Data Source**; registry drives visibility. |
| Plotly duplicate ID | Keys are set on `st.plotly_chart` in `analysis-agent.py` — use latest `analysis-agent.py`. |
| Excel upload fails | Ensure `openpyxl` is installed (`pip install -r requirements.txt`). Legacy `.xls` is not supported. |

---

## License / attribution

F1-related naming and data are for educational/demo use; verify licensing for any dataset you redistribute.
