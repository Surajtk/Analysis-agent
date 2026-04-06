import hashlib
import json
from datetime import datetime

import pandas as pd
import streamlit as st
import plotly.io as pio

from data_loader import (
    load_data,
    compute_kpis,
    compute_kpis_generic,
    load_uploaded_data,
    build_dynamic_schema,
    detect_relationships,
    build_suggested_questions,
    build_data_contract_text,
    build_analysis_plan,
    get_saved_dataset_names,
    get_dataset_display_label,
    save_uploaded_files,
    load_saved_dataset,
    soft_delete_dataset_from_ui,
    format_dataset_upload_time,
    set_dataset_display_name,
)
from agent import run_agent, run_agent_stream
from config import (
    SUGGESTED_QUESTIONS_TEMPLATE,
    FAST_MODEL,
    DEEP_MODEL,
    BUILTIN_DATASET_ID,
)
from reporting import generate_report_html
from tools import get_generic_tool_schemas

st.set_page_config(page_title="Analysis agent", layout="wide")


def _get_css(theme: str) -> str:
    if theme == "dark":
        return """
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@500;600;700&family=Inter:wght@300;400;500;600&display=swap');
/* ── Base backgrounds ─────────────────────────────────── */
body, .stApp { background-color: #0D1117 !important; }
.main .block-container { padding-top: 1.2rem; background-color: #0D1117 !important; }
[data-testid="stAppViewContainer"] { background-color: #0D1117 !important; }
[data-testid="stSidebar"] { background-color: #161B22 !important; border-right: 1px solid #30363D !important; }
[data-testid="stHeader"] { background-color: #0D1117 !important; border-bottom: 1px solid #30363D !important; }
/* ── Chat input bottom bar ────────────────────────────── */
[data-testid="stBottom"] { background-color: #0D1117 !important; }
[data-testid="stBottom"] > div { background-color: #161B22 !important; border-top: 1px solid #30363D !important; }
.stChatInput, [data-testid="stChatInput"] { background-color: #161B22 !important; }
[data-testid="stChatInputTextArea"] { background-color: #21262D !important; color: #E6EDF3 !important; }
/* Chat send button */
[data-testid="stChatInputSubmitButton"] > button,
[data-testid="stChatInputSubmitButton"] button { background-color: #E10600 !important; color: #ffffff !important; border: none !important; border-radius: 6px !important; }
/* ── Typography ───────────────────────────────────────── */
.stApp, p, li { font-family: 'Inter', sans-serif !important; color: #E6EDF3 !important; }
.stMarkdown p, .stMarkdown li { font-family: 'Inter', sans-serif !important; color: #E6EDF3 !important; }
h1, h2, h3, h4 { font-family: 'Rajdhani', sans-serif !important; color: #ffffff !important; letter-spacing: 0.5px; }
[data-testid="stCaptionContainer"] > p, .stCaption p { color: #8B949E !important; }
a { color: #E10600 !important; }
code { background-color: #21262D !important; color: #79C0FF !important; border-radius: 4px !important; padding: 1px 5px !important; font-size: 0.85em !important; }
/* ── Buttons ──────────────────────────────────────────── */
.stButton > button,
[data-testid="stBaseButton-secondary"],
[data-testid="stPopoverButton"] > button { background-color: #21262D !important; color: #E6EDF3 !important; border: 1px solid #30363D !important; border-radius: 6px !important; transition: border-color 0.15s, color 0.15s, background-color 0.15s !important; }
.stButton > button:hover,
[data-testid="stBaseButton-secondary"]:hover,
[data-testid="stPopoverButton"] > button:hover { border-color: #E10600 !important; color: #E10600 !important; background-color: #1a0808 !important; }
[data-testid="baseButton-primary"],
[data-testid="stBaseButton-primary"] { background-color: #E10600 !important; color: #fff !important; border: none !important; border-radius: 6px !important; }
[data-testid="baseButton-primary"]:hover,
[data-testid="stBaseButton-primary"]:hover { background-color: #bf0400 !important; }
/* Popover panel */
[data-testid="stPopover"] { background-color: #161B22 !important; border: 1px solid #30363D !important; }
/* ── Metrics ──────────────────────────────────────────── */
[data-testid="stMetric"] { background-color: #161B22 !important; border: 1px solid #30363D !important; border-top: 3px solid #E10600 !important; border-radius: 8px !important; padding: 14px 16px !important; }
[data-testid="stMetricValue"] { font-family: 'Rajdhani', sans-serif !important; font-size: 2rem !important; font-weight: 700 !important; color: #ffffff !important; }
[data-testid="stMetricLabel"] p { color: #8B949E !important; font-size: 0.75rem !important; text-transform: uppercase; letter-spacing: 0.6px; }
/* ── Chat messages ────────────────────────────────────── */
[data-testid="stChatMessage"] { background-color: #161B22 !important; border: 1px solid #30363D !important; border-radius: 10px !important; margin-bottom: 8px !important; }
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) { border-left: 3px solid #E10600 !important; }
/* ── Misc components ──────────────────────────────────── */
[data-testid="stExpander"] { background-color: #161B22 !important; border: 1px solid #30363D !important; border-radius: 8px !important; }
[data-testid="stSelectbox"] > div > div { background-color: #21262D !important; border-color: #30363D !important; color: #E6EDF3 !important; }
hr, [data-testid="stDivider"] hr { border-color: #30363D !important; }
[data-testid="stStatus"] { background-color: #161B22 !important; border-color: #30363D !important; }
[data-testid="stDataFrame"] { border: 1px solid #30363D !important; border-radius: 6px; }
[data-testid="stSidebar"] h3 { color: #E10600 !important; font-family: 'Rajdhani', sans-serif !important; font-size: 0.85rem !important; text-transform: uppercase !important; letter-spacing: 1px !important; }
[data-testid="stRadio"] label p { color: #E6EDF3 !important; }
"""
    else:
        return """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
/* ── Base backgrounds ─────────────────────────────────── */
body, .stApp { background-color: #F8FAFC !important; }
.main .block-container { padding-top: 1.2rem; background-color: #F8FAFC !important; }
[data-testid="stAppViewContainer"] { background-color: #F8FAFC !important; }
[data-testid="stSidebar"] { background-color: #FFFFFF !important; border-right: 1px solid #E2E8F0 !important; }
[data-testid="stHeader"] { background-color: #F8FAFC !important; border-bottom: 1px solid #E2E8F0 !important; }
/* ── Chat input bottom bar ────────────────────────────── */
[data-testid="stBottom"] { background-color: #F8FAFC !important; }
[data-testid="stBottom"] > div { background-color: #FFFFFF !important; border-top: 1px solid #E2E8F0 !important; }
.stChatInput, [data-testid="stChatInput"] { background-color: #FFFFFF !important; }
[data-testid="stChatInputTextArea"] { background-color: #FFFFFF !important; color: #0F172A !important; }
/* Chat send button */
[data-testid="stChatInputSubmitButton"] > button,
[data-testid="stChatInputSubmitButton"] button { background-color: #2563EB !important; color: #ffffff !important; border: none !important; border-radius: 6px !important; }
/* ── Typography ───────────────────────────────────────── */
.stApp, p, li { font-family: 'Inter', sans-serif !important; color: #0F172A !important; }
.stMarkdown p, .stMarkdown li { font-family: 'Inter', sans-serif !important; color: #0F172A !important; }
h1, h2, h3, h4 { font-family: 'Inter', sans-serif !important; color: #0F172A !important; font-weight: 700 !important; }
[data-testid="stCaptionContainer"] > p, .stCaption p { color: #64748B !important; }
a { color: #2563EB !important; }
code { background-color: #F1F5F9 !important; color: #1E40AF !important; border-radius: 4px !important; padding: 1px 5px !important; font-size: 0.85em !important; }
/* ── Buttons ──────────────────────────────────────────── */
.stButton > button,
[data-testid="stBaseButton-secondary"],
[data-testid="stPopoverButton"] > button { background-color: #FFFFFF !important; color: #0F172A !important; border: 1px solid #E2E8F0 !important; border-radius: 6px !important; transition: border-color 0.15s, color 0.15s, background-color 0.15s !important; }
.stButton > button:hover,
[data-testid="stBaseButton-secondary"]:hover,
[data-testid="stPopoverButton"] > button:hover { border-color: #2563EB !important; color: #2563EB !important; background-color: #EFF6FF !important; }
[data-testid="baseButton-primary"],
[data-testid="stBaseButton-primary"] { background-color: #2563EB !important; color: #fff !important; border: none !important; border-radius: 6px !important; }
[data-testid="baseButton-primary"]:hover,
[data-testid="stBaseButton-primary"]:hover { background-color: #1D4ED8 !important; }
/* Popover panel */
[data-testid="stPopover"] { background-color: #FFFFFF !important; border: 1px solid #E2E8F0 !important; }
/* ── Metrics ──────────────────────────────────────────── */
[data-testid="stMetric"] { background-color: #FFFFFF !important; border: 1px solid #E2E8F0 !important; border-top: 3px solid #2563EB !important; border-radius: 8px !important; padding: 14px 16px !important; box-shadow: 0 1px 3px rgba(0,0,0,0.06) !important; }
[data-testid="stMetricValue"] { font-size: 1.8rem !important; font-weight: 700 !important; color: #0F172A !important; }
[data-testid="stMetricLabel"] p { color: #64748B !important; font-size: 0.75rem !important; text-transform: uppercase; letter-spacing: 0.6px; }
/* ── Chat messages ────────────────────────────────────── */
[data-testid="stChatMessage"] { background-color: #FFFFFF !important; border: 1px solid #E2E8F0 !important; border-radius: 10px !important; margin-bottom: 8px !important; box-shadow: 0 1px 2px rgba(0,0,0,0.04) !important; }
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) { border-left: 3px solid #2563EB !important; }
/* ── Misc components ──────────────────────────────────── */
[data-testid="stExpander"] { background-color: #FFFFFF !important; border: 1px solid #E2E8F0 !important; border-radius: 8px !important; box-shadow: 0 1px 2px rgba(0,0,0,0.04) !important; }
[data-testid="stSelectbox"] > div > div { background-color: #FFFFFF !important; border-color: #E2E8F0 !important; color: #0F172A !important; }
hr, [data-testid="stDivider"] hr { border-color: #E2E8F0 !important; }
[data-testid="stStatus"] { background-color: #FFFFFF !important; border-color: #E2E8F0 !important; }
[data-testid="stDataFrame"] { border: 1px solid #E2E8F0 !important; border-radius: 6px; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }
[data-testid="stSidebar"] h3 { color: #2563EB !important; font-size: 0.85rem !important; text-transform: uppercase !important; letter-spacing: 0.5px !important; font-weight: 700 !important; }
[data-testid="stRadio"] label p { color: #0F172A !important; }
"""


# ── Load built-in F1 data ─────────────────────────────────
f1_data = load_data()
all_years = sorted(f1_data["races"]["year"].unique(), reverse=True)

# ── Session state init ────────────────────────────────────
_DEFAULTS = {
    "messages": [],
    "last_year": None,
    "charts": {},
    "tool_history": [],
    "data_mode": f"dataset:{BUILTIN_DATASET_ID}",
    "editing_last": False,
    "chat_sessions": [],
    "session_id": datetime.now().isoformat(),
    "theme": "light",
    "upload_processed": False,
    "pending_dataset_delete": None,
}
for key, val in _DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = val

# Legacy session keys → unified dataset:… mode
_dm = st.session_state.data_mode
if _dm == "f1":
    st.session_state.data_mode = f"dataset:{BUILTIN_DATASET_ID}"
elif _dm.startswith("upload:"):
    st.session_state.data_mode = "dataset:" + _dm.replace("upload:", "", 1)

st.markdown(f"<style>{_get_css(st.session_state.theme)}</style>", unsafe_allow_html=True)


def _save_current_session():
    msgs = st.session_state.messages
    if not msgs:
        return
    first_user = next((m["content"] for m in msgs if m["role"] == "user"), "Chat")
    name = first_user[:45] + ("…" if len(first_user) > 45 else "")
    existing_ids = {s["id"] for s in st.session_state.chat_sessions}
    if st.session_state.session_id in existing_ids:
        for s in st.session_state.chat_sessions:
            if s["id"] == st.session_state.session_id:
                s["messages"] = list(msgs)
                s["charts"] = dict(st.session_state.charts)
                s["tool_history"] = list(st.session_state.tool_history)
        return
    st.session_state.chat_sessions.append({
        "id": st.session_state.session_id,
        "name": name,
        "messages": list(msgs),
        "charts": dict(st.session_state.charts),
        "tool_history": list(st.session_state.tool_history),
        "data_mode": st.session_state.data_mode,
        "ts": datetime.now().strftime("%b %d, %H:%M"),
    })
    st.session_state.chat_sessions = st.session_state.chat_sessions[-20:]


def _start_new_chat():
    _save_current_session()
    st.session_state.messages = []
    st.session_state.charts = {}
    st.session_state.last_year = None
    st.session_state.tool_history = []
    st.session_state.editing_last = False
    st.session_state.session_id = datetime.now().isoformat()


def _restore_session(session: dict):
    _save_current_session()
    st.session_state.messages = list(session["messages"])
    st.session_state.charts = dict(session["charts"])
    st.session_state.tool_history = list(session["tool_history"])
    st.session_state.data_mode = session["data_mode"]
    st.session_state.editing_last = False
    st.session_state.session_id = session["id"]
    st.session_state.last_year = None


# ── Resolve active dataset (built-in sample or saved upload) ──
_mode = st.session_state.data_mode
if _mode == "f1":
    _mode = f"dataset:{BUILTIN_DATASET_ID}"
    st.session_state.data_mode = _mode
_ds_id = _mode.replace("dataset:", "").replace("upload:", "")
is_sample_f1 = _ds_id == BUILTIN_DATASET_ID
if is_sample_f1:
    data = f1_data
else:
    data = load_saved_dataset(_ds_id)
    if not data:
        st.session_state.data_mode = f"dataset:{BUILTIN_DATASET_ID}"
        data = f1_data
        is_sample_f1 = True

# ── Top bar ───────────────────────────────────────────────
top_left, top_hist, top_new = st.columns([4, 1, 1])
with top_left:
    st.markdown("## Analysis agent")

with top_hist:
    sessions = st.session_state.chat_sessions
    label = f"History ({len(sessions)})" if sessions else "History"
    with st.popover(label, width="stretch"):
        if not sessions:
            st.caption("No saved chats yet.")
        else:
            for session in reversed(sessions):
                col_name, col_restore = st.columns([4, 1])
                with col_name:
                    _mid = session["data_mode"].replace("dataset:", "").replace("upload:", "")
                    if _mid == BUILTIN_DATASET_ID or session["data_mode"] == "f1":
                        mode_tag = "F1 sample"
                    else:
                        mode_tag = get_dataset_display_label(_mid)
                    st.markdown(f"**{session['name']}**")
                    st.caption(f"{session['ts']} · {mode_tag} · {len(session['messages'])} msgs")
                with col_restore:
                    if st.button("↩", key=f"restore_{session['id']}"):
                        _restore_session(session)
                        st.rerun()
                st.divider()

with top_new:
    if st.button("New Chat", width="stretch", type="primary"):
        _start_new_chat()
        st.rerun()

# ── Controls row ──────────────────────────────────────────
ctrl1, ctrl2, ctrl3 = st.columns([2, 2, 2])
with ctrl1:
    if is_sample_f1:
        selected_year = st.selectbox(
            "Season",
            options=["All time"] + list(all_years),
            index=0,
            label_visibility="collapsed",
        )
        year_filter = None if selected_year == "All time" else int(selected_year)
    else:
        year_filter = None
        st.caption(f"**{len(data)} table(s)** loaded")
with ctrl2:
    model_choice = st.radio(
        "Model",
        options=["Fast (gpt-4o-mini)", "Deep (gpt-4o)"],
        index=0,
        horizontal=True,
        label_visibility="collapsed",
    )
    selected_model = FAST_MODEL if "Fast" in model_choice else DEEP_MODEL
with ctrl3:
    if is_sample_f1:
        min_year = int(f1_data["races"]["year"].min())
        max_year = int(f1_data["races"]["year"].max())
        st.caption(f"Dataset: **{min_year}–{max_year}**")
    else:
        total_rows = sum(len(df) for df in data.values())
        st.caption(f"Total rows: **{total_rows:,}**")
    if st.session_state.messages:
        st.caption(f"{len(st.session_state.messages)} messages")

# ── KPI row ───────────────────────────────────────────────
if data:
    if is_sample_f1:
        kpis = compute_kpis(data, year_filter)
    else:
        kpis = compute_kpis_generic(data)
    kpi_cols = st.columns(len(kpis))
    for col, (lbl, value) in zip(kpi_cols, kpis.items()):
        col.metric(label=lbl, value=value)

st.divider()

# ── Tools & schema (SQL + pandas for every dataset) ────────
active_tool_schemas = get_generic_tool_schemas(data) if data else []
data_contract_text = build_data_contract_text(data) if data else ""
analysis_plan = build_analysis_plan(data) if data else {}
schema = build_dynamic_schema(data)
relationships = detect_relationships(data)
suggested_qs = build_suggested_questions(data) if data else []
if is_sample_f1:
    _y = str(year_filter) if year_filter else "2021"
    _templ = [q.format(year=_y) for q in SUGGESTED_QUESTIONS_TEMPLATE]
    _seen_sq = set(suggested_qs)
    for _q in reversed(_templ):
        if _q not in _seen_sq:
            _seen_sq.add(_q)
            suggested_qs.insert(0, _q)
    suggested_qs = suggested_qs[:14]

# ── Sidebar ───────────────────────────────────────────────
with st.sidebar:

    # Data Source
    st.markdown("### Data Source")
    saved_names = get_saved_dataset_names()
    _BUILTIN_RADIO = "__builtin_sample_f1__"
    source_ids = [_BUILTIN_RADIO] + saved_names

    _cur_ds = st.session_state.data_mode.replace("dataset:", "").replace("upload:", "")
    _sel_upload_id = (
        _cur_ds
        if _cur_ds != BUILTIN_DATASET_ID and _cur_ds in saved_names
        else None
    )
    if saved_names:
        if _sel_upload_id and _sel_upload_id in saved_names:
            _hdr1, _hdr2 = st.columns([4, 1])
            with _hdr1:
                st.caption("Saved datasets")
            with _hdr2:
                _sid = _sel_upload_id
                _kb = hashlib.sha256(_sid.encode()).hexdigest()[:16]
                _rn_key = f"ds_rename_{_kb}"
                with st.popover("✏", help="Rename or remove this dataset"):
                    _cur_lbl = get_dataset_display_label(_sid)
                    st.text_input(
                        "Display name",
                        value=_cur_lbl,
                        key=_rn_key,
                        label_visibility="collapsed",
                        placeholder="Name shown in the list",
                    )
                    if st.button("Save name", key=f"save_name_{_kb}", width="stretch"):
                        set_dataset_display_name(_sid, str(st.session_state.get(_rn_key, "")))
                        if _rn_key in st.session_state:
                            del st.session_state[_rn_key]
                        st.rerun()
                    st.divider()
                    if st.button("Remove from list", key=f"rm_ds_{_kb}", width="stretch"):
                        st.session_state.pending_dataset_delete = _sid
                        st.rerun()
        else:
            st.caption("Saved datasets")

    if st.session_state.pending_dataset_delete:
        _pid = st.session_state.pending_dataset_delete
        st.warning(f"Remove **{get_dataset_display_label(_pid)}** from your saved list?")
        _c_yes, _c_no = st.columns(2)
        with _c_yes:
            if st.button("Yes, remove", type="primary", key="confirm_dataset_remove"):
                soft_delete_dataset_from_ui(_pid)
                st.session_state.pending_dataset_delete = None
                if st.session_state.data_mode.replace("dataset:", "").replace("upload:", "") == _pid:
                    st.session_state.data_mode = f"dataset:{BUILTIN_DATASET_ID}"
                st.rerun()
        with _c_no:
            if st.button("Cancel", key="cancel_dataset_remove"):
                st.session_state.pending_dataset_delete = None
                st.rerun()

    _cur_for_idx = st.session_state.data_mode.replace("dataset:", "").replace("upload:", "")
    if _cur_for_idx == BUILTIN_DATASET_ID or st.session_state.data_mode == "f1":
        current_source_idx = 0
    else:
        current_source_idx = (
            source_ids.index(_cur_for_idx) if _cur_for_idx in source_ids else 0
        )

    # Key must track data_mode so programmatic switches (upload) don't keep stale selection.
    _ds_key = "ds_" + st.session_state.data_mode.replace(":", "_")
    selected_source = st.radio(
        "Source",
        options=source_ids,
        index=current_source_idx,
        label_visibility="collapsed",
        key=_ds_key,
        format_func=lambda x: (
            "📊 Sample: F1 racing"
            if x == _BUILTIN_RADIO
            else f"📋 {get_dataset_display_label(x)}"
        ),
    )
    if selected_source == _BUILTIN_RADIO:
        new_mode = f"dataset:{BUILTIN_DATASET_ID}"
    else:
        new_mode = f"dataset:{selected_source}"

    if new_mode != st.session_state.data_mode:
        _save_current_session()
        st.session_state.data_mode = new_mode
        st.session_state.messages = []
        st.session_state.charts = {}
        st.session_state.tool_history = []
        st.session_state.last_year = None
        st.session_state.editing_last = False
        st.session_state.session_id = datetime.now().isoformat()
        st.rerun()

    # Upload new dataset
    with st.expander("⊕ Upload new dataset"):
        st.caption(
            "**CSV** (any delimiter), **Excel .xlsx** (one sheet = one table; multiple sheets = one bundle), "
            "or **ZIP** with CSV/xlsx inside — saved as one or more tables. "
            "Several files at once → one bundle. Use **Ctrl / ⌘** to select multiple files."
        )
        uploaded_files = st.file_uploader(
            "CSV, Excel, or ZIP",
            type=["csv", "zip", "xlsx"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )
        if uploaded_files and not st.session_state.upload_processed:
            with st.spinner("Saving dataset(s)…"):
                saved = save_uploaded_files(uploaded_files)
            if saved:
                st.success(
                    f"Saved dataset: **{get_dataset_display_label(saved[0])}** "
                    f"(`{saved[0]}`)"
                )
                st.session_state.upload_processed = True
                _save_current_session()
                st.session_state.data_mode = f"dataset:{saved[0]}"
                st.session_state.messages = []
                st.session_state.charts = {}
                st.session_state.tool_history = []
                st.session_state.last_year = None
                st.session_state.editing_last = False
                st.session_state.session_id = datetime.now().isoformat()
                st.rerun()
            else:
                st.warning("No loadable tables found (supported: CSV, .xlsx, ZIP with those).")
        elif not uploaded_files:
            st.session_state.upload_processed = False

    st.divider()

    # Data Schema
    st.markdown("### Data Schema")
    for table_name, meta in schema.items():
        row_count = len(data[table_name])
        with st.expander(f"{meta['icon']} **{table_name}** · {row_count:,} rows"):
            st.caption(meta["desc"])
            display_cols = meta["key_cols"][:12]
            st.markdown(" · ".join(f"`{c}`" for c in display_cols))
            if len(meta["key_cols"]) > 12:
                st.caption(f"+ {len(meta['key_cols']) - 12} more columns")
            st.dataframe(
                data[table_name][display_cols].head(3),
                width="stretch",
                hide_index=True,
            )

    st.divider()

    # Relationships
    st.markdown("### Relationships")
    if relationships:
        rel_labels = [f"{a} → {b} via {key}" for a, b, key, _ in relationships]
        chosen_rel = st.selectbox(
            "Explore a join",
            options=["— pick one —"] + rel_labels,
            label_visibility="collapsed",
            key=f"rel_select_{st.session_state.data_mode}",
        )
        if chosen_rel != "— pick one —":
            rel_idx = rel_labels.index(chosen_rel)
            prefill_q = relationships[rel_idx][3]
            st.caption(f"💡 _{prefill_q}_")
            if st.button("Ask this →", key="rel_ask", width="stretch"):
                st.session_state.pending_input = prefill_q
                st.rerun()
    else:
        st.caption("No shared columns detected between tables.")

    st.divider()

    # Automatic analysis plan (heuristic, no LLM)
    with st.expander("📋 Analysis plan (automatic)"):
        st.caption("Profile and suggested steps from your data — no extra model calls.")
        if analysis_plan.get("warnings"):
            st.markdown("**Warnings**")
            for w in analysis_plan["warnings"][:8]:
                st.markdown(f"- {w}")
        if analysis_plan.get("join_hints"):
            st.markdown("**Join hints**")
            for h in analysis_plan["join_hints"][:10]:
                st.markdown(f"- {h}")
        if analysis_plan.get("tables"):
            rows = []
            for t in analysis_plan["tables"][:12]:
                rows.append({
                    "Table": t["name"],
                    "Rows": f"{t['rows']:,}" if t.get("rows") is not None else "—",
                    "Null %": f"{t['null_pct']}%" if t.get("null_pct") is not None else "—",
                    "Dup rows": t.get("duplicate_rows") if t.get("duplicate_rows") is not None else "—",
                })
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        if analysis_plan.get("steps"):
            st.markdown("**Suggested steps**")
            for s in analysis_plan["steps"][:12]:
                st.markdown(f"- {s}")

    st.divider()

    # Dataset Health
    with st.expander("📊 Dataset Health"):
        st.caption("Null % across key columns per table")
        health_rows = []
        for table_name, meta in schema.items():
            df = data[table_name]
            cols_to_check = [c for c in meta["key_cols"] if c in df.columns]
            null_pct = round(df[cols_to_check].isnull().mean().mean() * 100, 1) if cols_to_check else 0
            health_rows.append({
                "Table": table_name,
                "Rows": f"{len(df):,}",
                "Cols": str(len(df.columns)),
                "Null %": f"{null_pct}%",
            })
        st.dataframe(pd.DataFrame(health_rows), width="stretch", hide_index=True)
        st.caption("Unique entity counts")
        for table_name, df in data.items():
            id_cols = [c for c in df.columns if c.lower().endswith("id")]
            if id_cols:
                counts = ", ".join(f"`{c}`: {df[c].nunique()}" for c in id_cols[:3])
                st.markdown(f"**{table_name}** — {counts}")

    # Query History
    if st.session_state.tool_history:
        with st.expander(f"Query History ({len(st.session_state.tool_history)})"):
            for entry in reversed(st.session_state.tool_history[-15:]):
                st.markdown(f"**`{entry['tool']}`**")
                st.caption(entry["label"])

    # Export
    if st.session_state.messages:
        st.divider()
        report_html = generate_report_html(st.session_state.messages)
        st.download_button(
            label="Export Report",
            data=report_html,
            file_name="analysis_report.html",
            mime="text/html",
            width="stretch",
        )

# ── Suggested questions (shown when chat is empty) ────────
if not st.session_state.messages and suggested_qs:
    st.markdown("#### Try asking:")
    st.caption("Generated from column types and detected table links in your data.")
    col_a, col_b = st.columns(2)
    for i, q in enumerate(suggested_qs):
        col = col_a if i % 2 == 0 else col_b
        if col.button(q, key=f"sq_{i}", width="stretch"):
            st.session_state.pending_input = q
            st.rerun()

# ── Chat input ────────────────────────────────────────────
user_input = st.chat_input(
    "Ask a question about the data…"
    if not is_sample_f1
    else "e.g. Who won Monaco in 2019?"
)

if "pending_input" in st.session_state:
    prompt = st.session_state.pop("pending_input")
elif user_input:
    prompt = user_input
else:
    prompt = None

# ── Auto season snapshot (F1 only) ────────────────────────
if is_sample_f1 and year_filter and year_filter != st.session_state.last_year:
    st.session_state.last_year = year_filter
    with st.spinner(f"Loading {year_filter} season snapshot..."):
        auto_insight, _ = run_agent(
            user_query=(
                f"Give me a 2-sentence summary of the most interesting story "
                f"from the {year_filter} F1 season based on the data."
            ),
            history=[],
            data=data,
            year_context=year_filter,
            model=selected_model,
            tool_schemas=active_tool_schemas,
            data_contract=data_contract_text or None,
        )
    st.session_state.messages.append({
        "role": "assistant",
        "content": f"**{year_filter} Season Snapshot:** {auto_insight}",
    })

# ── Render chat history ───────────────────────────────────
last_user_idx = next(
    (i for i in range(len(st.session_state.messages) - 1, -1, -1)
     if st.session_state.messages[i]["role"] == "user"),
    None,
)

for idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        is_last_user = (msg["role"] == "user" and idx == last_user_idx)

        if is_last_user and st.session_state.editing_last:
            edited_text = st.text_area(
                "Edit your message",
                value=msg["content"],
                key="edit_input",
                label_visibility="collapsed",
            )
            btn_col, cancel_col, _ = st.columns([1, 1, 4])
            with btn_col:
                if st.button("Resubmit", type="primary", key="resubmit_btn"):
                    st.session_state.messages = st.session_state.messages[:idx]
                    for k in list(st.session_state.charts.keys()):
                        if int(k.split("_")[1]) >= idx:
                            del st.session_state.charts[k]
                    st.session_state.editing_last = False
                    st.session_state.pending_input = edited_text
                    st.rerun()
            with cancel_col:
                if st.button("Cancel", key="cancel_edit_btn"):
                    st.session_state.editing_last = False
                    st.rerun()
        else:
            st.markdown(msg["content"])
            if is_last_user and not st.session_state.editing_last:
                if st.button("✏️ Fix", key=f"fix_{idx}"):
                    st.session_state.editing_last = True
                    st.rerun()

        chart_key = f"chart_{idx}"
        if chart_key in st.session_state.charts:
            for fig_i, fig_json in enumerate(st.session_state.charts[chart_key]):
                fig = pio.from_json(fig_json)
                st.plotly_chart(fig, width="stretch", key=f"pchart_{idx}_{fig_i}")

# ── Handle new prompt ─────────────────────────────────────
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        response = None
        trace = []
        chart_figs = []
        step_counter = 0

        def _tool_label(name):
            if name == "execute_sql_query":
                return f"`{name}` [SQL]"
            if name == "execute_pandas_code":
                return f"`{name}` [Python]"
            return f"`{name}`"

        with st.status("Thinking...", expanded=True) as status:
            for event in run_agent_stream(
                user_query=prompt,
                history=st.session_state.messages[:-1],
                data=data,
                year_context=year_filter,
                model=selected_model,
                tool_schemas=active_tool_schemas,
                data_contract=data_contract_text or None,
            ):
                if event["event"] == "tool_start":
                    step_counter += 1
                    label = _tool_label(event["tool"])
                    status.update(label=f"Step {step_counter} — calling {event['tool']}...")
                    status.markdown(f"**Step {step_counter}** — {label}")
                    args_preview = json.dumps(event["args"], indent=2)
                    if len(args_preview) > 300:
                        args_preview = args_preview[:300] + "..."
                    status.code(args_preview, language="json")

                elif event["event"] == "tool_result":
                    step = event["step"]
                    result = step["result"]
                    preview_text = result.get("summary", result.get("content", ""))
                    preview = (preview_text[:300] + "...") if len(preview_text) > 300 else preview_text
                    status.caption(f"Result: {preview}")

                    if isinstance(result, dict) and result.get("type") == "chart":
                        chart_figs.append(result["plotly_json"])

                    args = step.get("args", {})
                    arg_summary = ", ".join(f"{k}={repr(v)[:40]}" for k, v in args.items())
                    st.session_state.tool_history.append({
                        "tool": step["tool"],
                        "label": arg_summary or "(no args)",
                    })
                    trace.append(step)

                elif event["event"] == "done":
                    response = event["response"]
                    trace = event["trace"]

            if trace:
                status.update(
                    label=f"Analysis complete ({len(trace)} tool calls)",
                    state="complete",
                    expanded=False,
                )
            else:
                status.update(label="Done", state="complete", expanded=False)

        st.markdown(response)

        msg_idx = len(st.session_state.messages)
        for fig_i, fig_json in enumerate(chart_figs):
            fig = pio.from_json(fig_json)
            st.plotly_chart(fig, width="stretch", key=f"pchart_{msg_idx}_{fig_i}")
        if chart_figs:
            st.session_state.charts[f"chart_{msg_idx}"] = chart_figs

    st.session_state.messages.append({"role": "assistant", "content": response})
    _save_current_session()

# ── Export report (prompt-triggered) ──────────────────────
if st.session_state.messages:
    last_msg = st.session_state.messages[-1].get("content", "").lower()
    if any(kw in last_msg for kw in ["export", "pdf", "report", "download", "save conversation"]):
        report_html = generate_report_html(st.session_state.messages)
        st.download_button(
            label="Download Conversation Report (HTML)",
            data=report_html,
            file_name="analysis_report.html",
            mime="text/html",
        )
