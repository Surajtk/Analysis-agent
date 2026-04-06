import io
import json
import re
import shutil
import time
import uuid
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st
from config import DATA_PATH, UPLOADS_DIR

MAX_CONTRACT_CHARS = 8000


def read_csv_flexible(path_or_bytes: Path | bytes) -> pd.DataFrame:
    """Read CSV with delimiter sniffing and tolerant parsing for messy exports."""
    if isinstance(path_or_bytes, Path):
        try:
            return pd.read_csv(
                path_or_bytes, sep=None, engine="python", on_bad_lines="skip"
            )
        except Exception:
            return pd.read_csv(
                path_or_bytes, encoding_errors="replace", on_bad_lines="skip"
            )
    buf = io.BytesIO(path_or_bytes)
    try:
        return pd.read_csv(buf, sep=None, engine="python", on_bad_lines="skip")
    except Exception:
        buf.seek(0)
        return pd.read_csv(buf, encoding_errors="replace", on_bad_lines="skip")


def read_excel_bytes_to_tables(raw: bytes) -> dict[str, pd.DataFrame]:
    """Load all sheets from an Excel workbook (.xlsx)."""
    return pd.read_excel(io.BytesIO(raw), sheet_name=None, engine="openpyxl")


@st.cache_data
def load_data() -> dict[str, pd.DataFrame]:
    """Load all F1 CSVs once and cache them."""
    return {
        "results": read_csv_flexible(Path(f"{DATA_PATH}results.csv")),
        "drivers": read_csv_flexible(Path(f"{DATA_PATH}drivers.csv")),
        "races": read_csv_flexible(Path(f"{DATA_PATH}races.csv")),
        "constructors": read_csv_flexible(Path(f"{DATA_PATH}constructors.csv")),
        "lap_times": read_csv_flexible(Path(f"{DATA_PATH}lap_times.csv")),
        "pit_stops": read_csv_flexible(Path(f"{DATA_PATH}pit_stops.csv")),
        "circuits": read_csv_flexible(Path(f"{DATA_PATH}circuits.csv")),
        "driver_standings": read_csv_flexible(Path(f"{DATA_PATH}driver_standings.csv")),
        "constructor_standings": read_csv_flexible(
            Path(f"{DATA_PATH}constructor_standings.csv")
        ),
    }


# ── Persistent upload management ──────────────────────────

def get_upload_dir() -> Path:
    """Return the uploads directory, creating it if needed."""
    path = Path(UPLOADS_DIR)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _registry_path() -> Path:
    return get_upload_dir() / "registry.json"


def load_registry() -> dict:
    """UI registry: upload times and soft-delete flags (does not remove files on disk)."""
    p = _registry_path()
    if not p.exists():
        return {"datasets": {}}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"datasets": {}}


def save_registry(reg: dict) -> None:
    _registry_path().write_text(
        json.dumps(reg, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _collect_disk_dataset_ids_with_mtime() -> list[tuple[str, float]]:
    """(dataset_id, mtime) for every bundle and root CSV on disk."""
    upload_dir = get_upload_dir()
    out: list[tuple[str, float]] = []
    bundles_root = upload_dir / "bundles"
    if bundles_root.is_dir():
        for d in bundles_root.iterdir():
            if d.is_dir() and (d / "manifest.json").exists():
                out.append((d.name, (d / "manifest.json").stat().st_mtime))
    for f in upload_dir.glob("*.csv"):
        out.append((f.stem, f.stat().st_mtime))
    return out


def sync_registry_from_disk() -> None:
    """Ensure every on-disk dataset has a registry row (uploaded_at from file mtime if new)."""
    reg = load_registry()
    datasets = reg.setdefault("datasets", {})
    for dataset_id, mtime in _collect_disk_dataset_ids_with_mtime():
        if dataset_id not in datasets:
            datasets[dataset_id] = {
                "uploaded_at": datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat(),
                "hidden": False,
            }
    save_registry(reg)


def register_dataset_on_upload(dataset_id: str) -> None:
    """Call after a successful save; records upload time and makes the dataset visible."""
    reg = load_registry()
    now = datetime.now(timezone.utc).isoformat()
    entry = reg.setdefault("datasets", {}).setdefault(dataset_id, {})
    entry["uploaded_at"] = now
    entry["hidden"] = False
    save_registry(reg)


def soft_delete_dataset_from_ui(dataset_id: str) -> None:
    """Hide dataset from the Data Source list; CSV files are not deleted."""
    reg = load_registry()
    ds = reg.setdefault("datasets", {}).setdefault(dataset_id, {})
    ds["hidden"] = True
    if "uploaded_at" not in ds:
        ds["uploaded_at"] = datetime.now(timezone.utc).isoformat()
    save_registry(reg)


def format_dataset_upload_time(dataset_id: str) -> str:
    """Short label for UI, local timezone."""
    iso = load_registry().get("datasets", {}).get(dataset_id, {}).get("uploaded_at")
    if not iso:
        return ""
    try:
        s = iso.replace("Z", "+00:00") if iso.endswith("Z") else iso
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone().strftime("%b %d, %Y %H:%M")
    except (ValueError, OSError, TypeError):
        return str(iso)[:19]


def get_saved_dataset_names() -> list[str]:
    """
    Return visible dataset ids for the Data Source list, newest upload first.
    Soft-deleted (hidden) datasets are omitted; files remain on disk.
    """
    sync_registry_from_disk()
    reg = load_registry()
    datasets = reg.setdefault("datasets", {})
    disk_ids = {did for did, _ in _collect_disk_dataset_ids_with_mtime()}
    visible = [
        did
        for did in disk_ids
        if not datasets.get(did, {}).get("hidden", False)
    ]

    def sort_key(did: str) -> str:
        return datasets.get(did, {}).get("uploaded_at") or ""

    visible.sort(key=sort_key, reverse=True)
    return visible


def get_dataset_display_label(dataset_id: str) -> str:
    """Human-readable label: registry override, then bundle manifest, else id."""
    reg = load_registry().get("datasets", {}).get(dataset_id, {})
    override = reg.get("display_name")
    if override and str(override).strip():
        return str(override).strip()
    upload_dir = get_upload_dir()
    manifest = upload_dir / "bundles" / dataset_id / "manifest.json"
    if manifest.exists():
        try:
            label = json.loads(manifest.read_text(encoding="utf-8")).get("label")
            if label:
                return str(label)
        except (json.JSONDecodeError, OSError, TypeError):
            pass
    return dataset_id


def set_dataset_display_name(dataset_id: str, display_name: str) -> None:
    """Set UI-only display name (does not rename files on disk). Empty string clears override."""
    reg = load_registry()
    entry = reg.setdefault("datasets", {}).setdefault(dataset_id, {})
    name = (display_name or "").strip()
    if name:
        entry["display_name"] = name
    else:
        entry.pop("display_name", None)
    save_registry(reg)


def _sanitise_name(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]", "_", raw).lower().strip("_") or "dataset"


def _load_bundle_dir(bundle_dir: Path) -> dict[str, pd.DataFrame]:
    """Load all tables from a bundle directory (ZIP or multi-CSV upload)."""
    manifest_path = bundle_dir / "manifest.json"
    tables_order: list[str] = []
    if manifest_path.exists():
        try:
            tables_order = json.loads(manifest_path.read_text(encoding="utf-8")).get(
                "tables", []
            )
        except (json.JSONDecodeError, OSError, TypeError):
            tables_order = []
    out: dict[str, pd.DataFrame] = {}
    if tables_order:
        for t in tables_order:
            p = bundle_dir / f"{t}.csv"
            if p.exists():
                out[t] = read_csv_flexible(p)
    if not out:
        for p in sorted(bundle_dir.glob("*.csv")):
            stem = p.stem
            out[stem] = read_csv_flexible(p)
    return out


def save_uploaded_files(uploaded_files: list) -> list[str]:
    """
    Write uploaded files to disk so they persist across browser refreshes.
    - One CSV or one-sheet Excel → one table at uploads root.
    - Multi-sheet Excel, ZIP (CSV/xlsx), or multiple files → one bundle under uploads/bundles/.
    CSVs are re-saved with sniffed delimiters for consistent reloads.
    """
    upload_dir = get_upload_dir()
    uploaded_files = list(uploaded_files)
    if not uploaded_files:
        return []

    def _bundle_unique_stem(base: str, used: set[str]) -> str:
        b = _sanitise_name(base)
        if b not in used:
            used.add(b)
            return b
        n = 2
        while f"{b}_{n}" in used:
            n += 1
        out = f"{b}_{n}"
        used.add(out)
        return out

    def _save_excel_to_bundle(
        bundle_dir: Path,
        raw: bytes,
        file_label: str,
        used: set[str],
        tables_out: list[str],
    ) -> None:
        try:
            xl = read_excel_bytes_to_tables(raw)
        except Exception:
            return
        if not xl:
            return
        if len(xl) == 1:
            df = next(iter(xl.values()))
            stem = _bundle_unique_stem(file_label, used)
            df.to_csv(bundle_dir / f"{stem}.csv", index=False)
            tables_out.append(stem)
        else:
            for sheet_name, df in xl.items():
                stem = _bundle_unique_stem(str(sheet_name), used)
                df.to_csv(bundle_dir / f"{stem}.csv", index=False)
                tables_out.append(stem)

    # Single file (not a zip archive) → flat CSV or bundle if multi-sheet Excel
    if len(uploaded_files) == 1 and not uploaded_files[0].name.lower().endswith(".zip"):
        f = uploaded_files[0]
        ln = f.name.lower()
        f.seek(0)
        raw = f.read()

        if ln.endswith(".csv"):
            df = read_csv_flexible(raw)
            name = _sanitise_name(f.name.rsplit(".", 1)[0])
            df.to_csv(upload_dir / f"{name}.csv", index=False)
            mp = upload_dir / f".batch_{name}.json"
            if mp.exists():
                mp.unlink()
            register_dataset_on_upload(name)
            return [name]

        if ln.endswith(".xlsx"):
            try:
                xl = read_excel_bytes_to_tables(raw)
            except Exception:
                return []
            if not xl:
                return []
            file_label = f.name.rsplit(".", 1)[0]
            if len(xl) == 1:
                df = next(iter(xl.values()))
                name = _sanitise_name(file_label)
                df.to_csv(upload_dir / f"{name}.csv", index=False)
                mp = upload_dir / f".batch_{name}.json"
                if mp.exists():
                    mp.unlink()
                register_dataset_on_upload(name)
                return [name]
            bundles_root = upload_dir / "bundles"
            bundles_root.mkdir(parents=True, exist_ok=True)
            bundle_id = (
                f"bundle_{int(time.time())}_{uuid.uuid4().hex[:8]}_{_sanitise_name(file_label)}"
            )
            bd = bundles_root / bundle_id
            bd.mkdir(parents=True, exist_ok=True)
            used: set[str] = set()
            tables_seen: list[str] = []
            for sheet_name, df in xl.items():
                stem = _bundle_unique_stem(str(sheet_name), used)
                df.to_csv(bd / f"{stem}.csv", index=False)
                tables_seen.append(stem)
            uploaded_at = datetime.now(timezone.utc).isoformat()
            (bd / "manifest.json").write_text(
                json.dumps(
                    {
                        "tables": tables_seen,
                        "label": f.name,
                        "uploaded_at": uploaded_at,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            register_dataset_on_upload(bundle_id)
            return [bundle_id]

        return []

    # ZIP and/or multiple files → one bundle
    bundles_root = upload_dir / "bundles"
    bundles_root.mkdir(parents=True, exist_ok=True)
    label_parts: list[str] = []
    tables_seen: list[str] = []

    zip_names = [f.name for f in uploaded_files if f.name.lower().endswith(".zip")]
    label_hint = zip_names[0] if len(zip_names) == 1 else "multi_upload"
    bundle_id = (
        f"bundle_{int(time.time())}_{uuid.uuid4().hex[:8]}_{_sanitise_name(label_hint)}"
    )
    bd = bundles_root / bundle_id
    bd.mkdir(parents=True, exist_ok=True)
    used_names: set[str] = set()

    def _ingest_zip(zf: zipfile.ZipFile) -> None:
        for member in zf.namelist():
            if member.endswith("/"):
                continue
            if any(part.startswith((".", "__")) for part in member.split("/")):
                continue
            basename = member.split("/")[-1]
            low = basename.lower()
            raw = zf.read(member)
            if low.endswith(".csv"):
                try:
                    df = read_csv_flexible(raw)
                except Exception:
                    continue
                stem = _bundle_unique_stem(basename.rsplit(".", 1)[0], used_names)
                df.to_csv(bd / f"{stem}.csv", index=False)
                tables_seen.append(stem)
            elif low.endswith(".xlsx"):
                _save_excel_to_bundle(
                    bd, raw, basename.rsplit(".", 1)[0], used_names, tables_seen
                )

    for f in uploaded_files:
        f.seek(0)
        if f.name.lower().endswith(".zip"):
            label_parts.append(f.name)
            with zipfile.ZipFile(io.BytesIO(f.read())) as zf:
                _ingest_zip(zf)
        elif f.name.lower().endswith(".xlsx"):
            label_parts.append(f.name)
            _save_excel_to_bundle(
                bd, f.read(), f.name.rsplit(".", 1)[0], used_names, tables_seen
            )
        else:
            label_parts.append(f.name)
            try:
                df = read_csv_flexible(f.read())
            except Exception:
                continue
            stem = _bundle_unique_stem(f.name.rsplit(".", 1)[0], used_names)
            df.to_csv(bd / f"{stem}.csv", index=False)
            tables_seen.append(stem)

    if not tables_seen:
        if bd.exists():
            shutil.rmtree(bd, ignore_errors=True)
        return []

    tables = list(dict.fromkeys(tables_seen))
    label = (
        label_parts[0]
        if len(label_parts) == 1
        else ", ".join(label_parts[:3]) + ("…" if len(label_parts) > 3 else "")
    )
    uploaded_at = datetime.now(timezone.utc).isoformat()
    (bd / "manifest.json").write_text(
        json.dumps(
            {"tables": tables, "label": label, "uploaded_at": uploaded_at},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    register_dataset_on_upload(bundle_id)
    return [bundle_id]


def load_saved_dataset(name: str) -> dict[str, pd.DataFrame]:
    """
    Load persisted CSV(s) from the uploads dir.
    - Bundles (uploads/bundles/<id>/) load all tables from that upload (ZIP / multi-file).
    - Legacy .batch_*.json at root still ties multiple flat CSVs together.
    NOT cached — cache would return stale data right after a new file is saved.
    """
    upload_dir = get_upload_dir()
    bundle_dir = upload_dir / "bundles" / name
    if bundle_dir.is_dir() and (bundle_dir / "manifest.json").exists():
        return _load_bundle_dir(bundle_dir)

    manifest_path = upload_dir / f".batch_{name}.json"
    if manifest_path.exists():
        try:
            names = json.loads(manifest_path.read_text(encoding="utf-8")).get("names", [])
            if names and name in names:
                return load_saved_datasets(names)
        except (json.JSONDecodeError, OSError, TypeError):
            pass
    path = upload_dir / f"{name}.csv"
    if not path.exists():
        return {}
    return {name: read_csv_flexible(path)}


def load_saved_datasets(names: list[str]) -> dict[str, pd.DataFrame]:
    """
    Load multiple persisted CSVs (e.g. one ZIP with many tables).
    Skips missing files; returns {} if nothing could be read.
    """
    out: dict[str, pd.DataFrame] = {}
    seen: set[str] = set()
    upload_dir = get_upload_dir()
    for name in names:
        if name in seen:
            continue
        seen.add(name)
        path = upload_dir / f"{name}.csv"
        if path.exists():
            out[name] = read_csv_flexible(path)
    return out


def load_uploaded_data(uploaded_files: list) -> dict[str, pd.DataFrame]:
    """Parse uploaded CSV files into a data dict keyed by sanitised filename."""
    data = {}
    for f in uploaded_files:
        name = f.name.rsplit(".", 1)[0]
        name = re.sub(r"[^a-zA-Z0-9_]", "_", name).lower().strip("_")
        f.seek(0)
        data[name] = read_csv_flexible(f.read())
    return data


_TABLE_ICONS = ["📋", "📊", "📈", "📉", "🗂️", "📁", "📌", "📍", "📎", "🧾"]


def build_dynamic_schema(data: dict) -> dict:
    """Build a schema dict from whatever DataFrames are loaded."""
    schema = {}
    for i, (name, df) in enumerate(data.items()):
        num_cols = df.select_dtypes(include="number").columns.tolist()
        cat_cols = df.select_dtypes(include="object").columns.tolist()
        type_hint = ""
        if num_cols:
            type_hint += f"{len(num_cols)} numeric"
        if cat_cols:
            type_hint += f"{', ' if type_hint else ''}{len(cat_cols)} text"
        schema[name] = {
            "icon": _TABLE_ICONS[i % len(_TABLE_ICONS)],
            "desc": f"{len(df):,} rows · {len(df.columns)} cols ({type_hint})",
            "key_cols": df.columns.tolist(),
        }
    return schema


def detect_relationships(data: dict) -> list[tuple]:
    """
    Detect foreign-key-style relationships by finding column names shared
    across two or more tables. Returns list of (table_a, table_b, col, prefill_q).
    Zero LLM calls — purely structural.
    """
    col_to_tables: dict[str, list] = defaultdict(list)
    for table_name, df in data.items():
        for col in df.columns:
            col_to_tables[col].append(table_name)

    rels = []
    seen: set = set()
    for col, tables in col_to_tables.items():
        if len(tables) >= 2:
            for i in range(len(tables)):
                for j in range(i + 1, len(tables)):
                    key = tuple(sorted([tables[i], tables[j]])) + (col,)
                    if key not in seen:
                        seen.add(key)
                        prefill = (
                            f"Show a joined sample of {tables[i]} and "
                            f"{tables[j]} on {col}"
                        )
                        rels.append((tables[i], tables[j], col, prefill))
    return rels


def build_data_contract_text(data: dict) -> str:
    """Compact structured schema summary for the LLM system prompt (no extra LLM cost)."""
    if not data:
        return ""
    lines: list[str] = []
    lines.append(
        "Authoritative schema only — do not assume columns or tables not listed below. "
        "Use tools to discover values; do not invent facts."
    )
    for tname, df in list(data.items())[:15]:
        nrows = len(df)
        ncols = len(df.columns)
        cols_preview = []
        for c in list(df.columns)[:60]:
            cols_preview.append(f"{c}({df[c].dtype})")
        col_str = ", ".join(cols_preview[:40])
        if len(df.columns) > 40:
            col_str += " …"
        lines.append(f"- Table `{tname}`: {nrows:,} rows, {ncols} columns.")
        lines.append(f"  Columns: {col_str}")
    rels = detect_relationships(data)
    if rels:
        lines.append("Likely join keys (same column name in multiple tables):")
        for a, b, col, _ in rels[:10]:
            lines.append(f"  - `{col}` ↔ `{a}` and `{b}`")
    lines.append(
        "Use only these table names in SQL/pandas. If unsure, run a LIMIT preview first."
    )
    text = "\n".join(lines)
    if len(text) > MAX_CONTRACT_CHARS:
        text = text[:MAX_CONTRACT_CHARS] + "\n[...truncated]"
    return text


def build_analysis_plan(data: dict) -> dict:
    """Heuristic profile and suggested analysis steps — no LLM calls."""
    if not data:
        return {"tables": [], "join_hints": [], "warnings": [], "steps": []}
    join_hints: list[str] = []
    for a, b, col, _ in detect_relationships(data)[:12]:
        join_hints.append(f"`{a}` ↔ `{b}` via `{col}`")
    tables: list[dict] = []
    warnings: list[str] = []
    for tname, df in list(data.items())[:20]:
        n = len(df)
        if n == 0:
            warnings.append(f"Table `{tname}` is empty.")
            tables.append({
                "name": tname,
                "rows": 0,
                "cols": len(df.columns),
                "null_pct": None,
                "duplicate_rows": None,
                "worst_null_cols": [],
            })
            continue
        null_pct = float(df.isnull().mean().mean() * 100)
        dupes = int(df.duplicated().sum())
        worst = df.isnull().mean().nlargest(3)
        worst_cols = [f"{c} (~{v * 100:.0f}% null)" for c, v in worst.items() if v > 0]
        if null_pct > 25:
            warnings.append(f"`{tname}`: high missing values overall (~{null_pct:.0f}%).")
        if dupes > 0 and dupes / n > 0.05:
            warnings.append(
                f"`{tname}`: {dupes:,} duplicate rows ({dupes / n * 100:.1f}%)."
            )
        tables.append({
            "name": tname,
            "rows": n,
            "cols": len(df.columns),
            "null_pct": round(null_pct, 1),
            "duplicate_rows": dupes,
            "worst_null_cols": worst_cols,
        })
    steps: list[str] = []
    if len(data) > 1:
        steps.append("Confirm join keys with a small join or COUNT on key overlap.")
    steps.append("Preview each table (LIMIT 5) or summarize dtypes and null counts.")
    if join_hints:
        steps.append("Validate joins on the detected keys above (referential integrity).")
    steps.append("For numerics, check summaries and outliers before drawing conclusions.")
    for w in warnings[:4]:
        steps.append(f"Data quality: {w}")
    return {
        "tables": tables,
        "join_hints": join_hints,
        "warnings": warnings,
        "steps": steps,
    }


def _add_unique(questions: list[str], seen: set, q: str) -> None:
    if q and q not in seen:
        seen.add(q)
        questions.append(q)


def build_suggested_questions(data: dict) -> list[str]:
    """
    Dataset-aware suggested questions — pure heuristics (column names, dtypes,
    detected joins). No LLM or external API calls.
    """
    if not data:
        return []

    questions: list[str] = []
    seen: set[str] = set()

    _add_unique(questions, seen, "Give me a summary of all available tables")

    # Joins inferred from shared column names (same as Relationships panel)
    for a, b, col, _pref in detect_relationships(data)[:4]:
        _add_unique(
            questions,
            seen,
            f"Join {a} and {b} on `{col}` and show 15 sample rows with key columns",
        )

    # Per-table heuristics (column name keywords + dtypes)
    _money_kw = ("price", "amount", "revenue", "cost", "salary", "budget", "fee")
    _geo_kw = ("lat", "lon", "lng", "latitude", "longitude")
    _repo_kw = ("star", "fork", "watch", "repo", "commit", "issue")
    _id_kw = ("user_id", "customer_id", "order_id", "session_id", "account_id")
    _qty_kw = ("qty", "quantity", "units", "volume")
    _pct_kw = ("pct", "percent", "percentage", "rate")

    for table_name, df in list(data.items())[:6]:
        num_cols = df.select_dtypes(include="number").columns.tolist()
        cat_cols = df.select_dtypes(include="object").columns.tolist()
        bool_cols = df.select_dtypes(include="bool").columns.tolist()
        date_cols = [
            c for c in df.columns
            if any(k in c.lower() for k in ("date", "year", "time", "month", "day"))
        ]

        for c in df.columns:
            cl = c.lower()
            if any(k in cl for k in _money_kw) and c in num_cols:
                _add_unique(
                    questions,
                    seen,
                    f"What are the total and average of `{c}` in {table_name}?",
                )
                break
        for c in df.columns:
            cl = c.lower()
            if any(k in cl for k in _geo_kw):
                _add_unique(
                    questions,
                    seen,
                    f"Plot or list `{c}` distribution for {table_name} (if coordinates, summarize ranges)",
                )
                break
        for c in df.columns:
            if any(k in c.lower() for k in _repo_kw) and c in num_cols:
                _add_unique(
                    questions,
                    seen,
                    f"Top 15 rows in {table_name} by `{c}`",
                )
                break
        for c in df.columns:
            cl = c.lower()
            if any(k in cl for k in _id_kw):
                _add_unique(
                    questions,
                    seen,
                    f"How many distinct `{c}` values are in {table_name}, and what are the top counts?",
                )
                break
        for c in df.columns:
            cl = c.lower()
            if any(k in cl for k in _qty_kw) and c in num_cols:
                _add_unique(
                    questions,
                    seen,
                    f"What are the total and basic distribution of `{c}` in {table_name}?",
                )
                break
        for c in df.columns:
            cl = c.lower()
            if any(k in cl for k in _pct_kw) and c in num_cols:
                _add_unique(
                    questions,
                    seen,
                    f"Summarize `{c}` in {table_name} (min, median, max, and any outliers)",
                )
                break

        if num_cols:
            _add_unique(
                questions,
                seen,
                f"Show top 10 rows in {table_name} ordered by `{num_cols[0]}` descending",
            )
        if cat_cols:
            c0 = cat_cols[0]
            _add_unique(
                questions,
                seen,
                f"How many distinct `{c0}` values are in {table_name}, and what are the counts?",
            )
            if len(cat_cols) >= 2 and num_cols:
                _add_unique(
                    questions,
                    seen,
                    f"Average `{num_cols[0]}` by `{c0}` in {table_name}",
                )
        if len(num_cols) >= 2:
            _add_unique(
                questions,
                seen,
                f"Scatter or compare `{num_cols[0]}` vs `{num_cols[1]}` in {table_name}",
            )
        if date_cols and num_cols:
            _add_unique(
                questions,
                seen,
                f"How does `{num_cols[0]}` change over `{date_cols[0]}` in {table_name}?",
            )
        if bool_cols:
            _add_unique(
                questions,
                seen,
                f"Count true vs false for `{bool_cols[0]}` in {table_name}",
            )

        low_card = [c for c in cat_cols if df[c].nunique() <= 20 and df[c].nunique() > 1]
        if low_card and num_cols:
            _add_unique(
                questions,
                seen,
                f"Bar chart of average `{num_cols[0]}` by `{low_card[0]}` in {table_name}",
            )

    for tname, df in list(data.items())[:4]:
        if len(df) > 1:
            dup = int(df.duplicated().sum())
            if dup > 0 and dup / len(df) > 0.05:
                _add_unique(
                    questions,
                    seen,
                    f"How many duplicate rows are in `{tname}` and what columns define uniqueness?",
                )
                break
    for tname, df in list(data.items())[:4]:
        if df.empty or not len(df.columns):
            continue
        worst = df.isnull().mean().nlargest(1)
        if worst.empty:
            continue
        col, frac = worst.index[0], float(worst.iloc[0])
        if frac > 0.15:
            _add_unique(
                questions,
                seen,
                f"What share of `{tname}` rows have `{col}` missing, and how does that affect aggregates?",
            )
            break

    return questions[:14]


def compute_kpis(data: dict, year: int = None) -> dict:
    """Compute sidebar KPI metrics, optionally filtered by season year."""
    results = data["results"].copy()
    races = data["races"].copy()
    drivers = data["drivers"]
    constructors = data["constructors"]

    if year:
        race_ids = races[races["year"] == year]["raceId"]
        results = results[results["raceId"].isin(race_ids)]
        races = races[races["year"] == year]

    wins = (
        results[results["positionOrder"] == 1]
        .merge(drivers[["driverId", "forename", "surname"]], on="driverId")
        .assign(full_name=lambda d: d["forename"] + " " + d["surname"])
    )

    if wins.empty:
        top_driver = top_constructor = "N/A"
        top_wins = 0
    else:
        top_driver = wins.groupby("full_name").size().idxmax()
        top_wins = int(wins.groupby("full_name").size().max())
        top_constructor = (
            results[results["positionOrder"] == 1]
            .merge(constructors[["constructorId", "name"]], on="constructorId")
            .groupby("name")
            .size()
            .idxmax()
        )

    return {
        "Races": races["raceId"].nunique(),
        "Drivers Active": results["driverId"].nunique(),
        "Most Wins (Driver)": f"{top_driver} - {top_wins} wins",
        "Top Constructor": top_constructor,
    }


def compute_kpis_generic(data: dict) -> dict:
    """Compute basic KPI metrics for any uploaded dataset."""
    kpis = {}
    kpis["Tables"] = len(data)
    total_rows = sum(len(df) for df in data.values())
    kpis["Total Rows"] = f"{total_rows:,}"
    total_cols = sum(len(df.columns) for df in data.values())
    kpis["Total Columns"] = total_cols
    all_nulls = sum(df.isnull().sum().sum() for df in data.values())
    total_cells = sum(df.size for df in data.values())
    null_pct = round(all_nulls / total_cells * 100, 1) if total_cells else 0
    kpis["Data Coverage"] = f"{100 - null_pct}%"
    return kpis
