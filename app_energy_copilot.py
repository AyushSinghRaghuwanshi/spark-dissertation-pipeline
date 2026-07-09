"""
SPARK Energy Operations Co-Pilot
================================
Engineer-facing, read-only operational replay dashboard for the SPARK 2024
multi-machine energy pipeline (NB01 -> NB02 -> NB03 -> NB05 -> NB04 -> NB06).

- Reads ONLY existing CSV / JSON / MD / TXT notebook outputs.
- Does NOT retrain anything, write files, or connect to live plant systems.
- Main tabs use operational language; technical detail for dissertation /
  examiner audit lives in the Technical Audit tab.
- Engineer Handover Note: optionally uses a local LLM (Ollama) constrained
  to the evidence packet; falls back to a deterministic template. The app
  always runs without Ollama.
- Non-causal wording throughout: equipment is "associated with high-energy
  periods" and is a "candidate for engineering investigation".

Run:
    pip install streamlit plotly pandas numpy
    streamlit run app_energy_copilot.py

Version: grounded-LLM handover note layer (optional local Ollama, validated).
"""

import json
import re
import socket
import urllib.request
import urllib.error
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Optional local LLM configuration (never required)
# ---------------------------------------------------------------------------
USE_LOCAL_LLM = False              # default state of the tab toggle (off)
# Local LLM is enabled app-side by default so that turning the toggle ON in the
# UI actually attempts a local Ollama call. Set to False only to hard-disable.
LOCAL_LLM_ENABLED = True
OLLAMA_ENDPOINT = "http://localhost:11434"   # local only; no cloud APIs
LOCAL_LLM_MODEL = "llama3.1:8b"              # configurable; not a hard requirement
LLM_TIMEOUT_SECONDS = 45
LLM_HEALTHCHECK_TIMEOUT = 5
# Back-compat aliases (used by the original generation helpers)
OLLAMA_MODEL = LOCAL_LLM_MODEL
OLLAMA_URL = OLLAMA_ENDPOINT.rstrip("/") + "/api/generate"

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SPARK Energy Operations Co-Pilot",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent

# Muted, industrial colour palette
C_LINE = "#3d5a80"      # steel blue
C_ACCENT = "#5c7f99"
C_BAND = "rgba(61,90,128,0.12)"
C_WATCH = "#b8860b"     # muted amber
C_ACTION = "#9e2a2b"    # muted red
C_NEUTRAL = "#6b705c"
C_TEXT = "#2b2d42"
C_NORMAL = "#3f7d5c"     # muted green (Normal state, presentation only)
C_NAVY = "#1c2c42"       # dark navy (hero / headings)
C_INK = "#243447"        # charcoal ink for body headings

# State -> (badge background, text colour) for presentation badges. This is a
# display palette only; it does not affect any classification thresholds or
# STATE_INFO logic used elsewhere.
STATE_BADGE = {
    "Normal": (C_NORMAL, "#eef4ef"),
    "Watch": (C_WATCH, "#fbf4e3"),
    "Action": (C_ACTION, "#fbeceb"),
    "Unavailable": ("#7c8798", "#eef1f5"),
}

# ---------------------------------------------------------------------------
# Presentation layer: restrained industrial CSS + small HTML card helpers.
# These render UI chrome only. No analytical values are computed here; every
# figure shown in a card is passed in from the existing logic unchanged.
# ---------------------------------------------------------------------------
APP_CSS = """
<style>
:root {
  --ink:#111827; --ink2:#1f2937; --muted:#64748b; --line:#e5e7eb;
  --bg:#f7f8fa; --panel:#ffffff; --panel2:#fbfcfe; --sidebar:#f1f4f7;
  --steel:#35618a; --steel-soft:#e7eef5; --accent:#c2703a;
  --ok:#16a34a; --warn:#d9840b; --act:#dc2626;
  --shadow:0 1px 2px rgba(17,24,39,.05); --shadow-h:0 6px 20px rgba(17,24,39,.10);
  --radius:12px; --radius-sm:9px;
}
.stApp { background:var(--bg); }
header[data-testid="stHeader"]{ background:transparent; height:0; }
.block-container{ padding-top:.7rem; padding-bottom:2.4rem; max-width:1240px; }
html, body, [class*="css"]{ font-family:-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  color:var(--ink); }
h1,h2,h3,h4{ color:var(--ink); letter-spacing:.1px; }
a { color:var(--steel); }

/* ---------- Hero header ---------- */
.spark-hero, .app-hero {
  background:linear-gradient(180deg,#ffffff 0%, #f8fbfe 100%);
  border:1px solid var(--line); border-radius:var(--radius);
  padding:18px 24px 18px 26px; margin:2px 0 16px 0; box-shadow:var(--shadow);
  position:relative; overflow:hidden; }
.spark-hero::before, .app-hero::before{ content:""; position:absolute;
  left:0; top:0; bottom:0; width:5px;
  background:linear-gradient(180deg, var(--steel) 0%, #5b86a8 100%); }
.spark-hero h1, .hero-title{ font-size:1.62rem; font-weight:740; margin:0 0 4px 0;
  color:var(--ink); line-height:1.14; }
.spark-hero .sub, .hero-subtitle{ color:var(--muted); font-size:.95rem;
  margin-bottom:11px; font-weight:500; }
.spark-hero .meta{ color:#94a3b8; font-size:.78rem; margin-top:10px;
  border-top:1px dashed var(--line); padding-top:8px; }

/* ---------- Section headers inside tabs ---------- */
.section-title{ font-size:1.12rem; font-weight:700; color:var(--ink); margin:6px 0 2px 0; }
.section-subtitle{ color:var(--muted); font-size:.86rem; margin:0 0 12px 0;
  padding-bottom:9px; border-bottom:1px solid var(--line); }
.spark-sec{ font-size:.72rem; text-transform:uppercase; letter-spacing:.7px;
  color:var(--muted); font-weight:800; margin:12px 0 4px 0; }

/* ---------- Badges (colour + explicit text) ---------- */
.spark-badge, .status-badge{ display:inline-block; padding:3px 11px; border-radius:999px;
  font-size:.72rem; font-weight:700; letter-spacing:.2px; margin:1px 6px 1px 0;
  border:1px solid transparent; white-space:nowrap; vertical-align:middle; }
.spark-badge--replay,.badge-neutral{ background:var(--steel-soft); color:#2c5170; border-color:#d3e0ec; }
.spark-badge--readonly{ background:#fdeceb; color:#b23b38; border-color:#f4d0ce; }
.spark-badge--ok,.badge-pass,.badge-passed,.readiness-high,.alert-normal{
  background:#e7f4ec; color:#15733f; border-color:#cde9d7; }
.badge-warning,.badge-fallback,.readiness-moderate,.alert-watch,.badge-human-validation{
  background:#fdf1de; color:#96610a; border-color:#f2ddb4; }
.badge-action,.badge-fail,.badge-failed,.readiness-low,.alert-action{
  background:#fdeaea; color:#b3211f; border-color:#f4cccb; }
.badge-llm,.badge-local-llm{ background:#e2efee; color:#1c6b66; border-color:#c9e3e0; }
.badge-hosted-llm{ background:#ece9f6; color:#574a8c; border-color:#d9d1ee; }
.badge-deterministic{ background:var(--steel-soft); color:#2c5170; border-color:#d3e0ec; }

/* ---------- Card system ---------- */
.spark-card, .metric-card, .status-card, .evidence-card, .recommendation-card,
.source-card, .audit-card, .limitation-card {
  background:var(--panel); border:1px solid var(--line); border-radius:var(--radius);
  box-shadow:var(--shadow);
  transition:transform .16s ease, box-shadow .16s ease, border-color .16s ease; }
.spark-card:hover, .metric-card:hover, .evidence-card:hover,
.recommendation-card:hover, .status-card:hover {
  transform:translateY(-2px); box-shadow:var(--shadow-h); border-color:#cfd8e2; }

/* Responsive metric grid */
.spark-grid, .responsive-grid{ display:grid;
  grid-template-columns:repeat(auto-fit, minmax(240px, 1fr)); gap:14px;
  margin:8px 0 8px 0; }
.spark-card{ padding:14px 16px; }
.spark-card .k{ font-size:.68rem; text-transform:uppercase; letter-spacing:.6px;
  color:var(--muted); margin-bottom:7px; font-weight:800; }
.spark-card .v{ font-size:1.42rem; font-weight:720; color:var(--ink); line-height:1.14;
  overflow-wrap:anywhere; word-break:break-word; }
.spark-card .s{ font-size:.76rem; color:var(--muted); margin-top:5px; line-height:1.35; }
.spark-card--accent{ border-top:3px solid var(--steel); }
.spark-card--normal{ border-top:3px solid var(--ok); }
.spark-card--watch { border-top:3px solid var(--warn); }
.spark-card--action{ border-top:3px solid var(--act); }

/* Prominent Evidence Readiness card */
.readiness-card{ display:flex; align-items:center; gap:18px; flex-wrap:wrap;
  background:linear-gradient(180deg,#ffffff,#fbfcff);
  border:1px solid var(--line); border-left:5px solid var(--steel);
  border-radius:var(--radius); padding:14px 20px; margin:8px 0 4px 0;
  box-shadow:var(--shadow); }
.readiness-card .score{ font-size:2rem; font-weight:780; color:var(--ink); line-height:1; }
.readiness-card .score small{ font-size:.9rem; color:var(--muted); font-weight:600; }
.readiness-card .body{ flex:1 1 260px; min-width:220px; }
.readiness-card .lab{ font-weight:700; color:var(--ink); font-size:.98rem; margin-bottom:2px; }
.readiness-card .mean{ color:var(--muted); font-size:.82rem; line-height:1.4; }

/* Status banner */
.spark-banner{ border-radius:var(--radius); padding:12px 16px; margin:8px 0 2px 0;
  font-size:.92rem; border:1px solid var(--line); border-left:5px solid var(--steel);
  background:var(--panel); box-shadow:var(--shadow); overflow-wrap:anywhere; }
.spark-banner .dot{ font-weight:800; }

/* Recommendation card */
.recommendation-card{ padding:14px 16px; margin:8px 0; border-left:4px solid var(--steel); }
.recommendation-card .rc-t{ font-weight:720; color:var(--ink); font-size:.98rem; margin-bottom:6px; }
.recommendation-card .rc-lab{ font-size:.68rem; text-transform:uppercase; letter-spacing:.5px;
  color:var(--muted); font-weight:800; margin-top:8px; }
.recommendation-card .rc-txt{ font-size:.86rem; color:var(--ink2); line-height:1.5; overflow-wrap:anywhere; }
.recommendation-card .rc-bound{ margin-top:8px; padding-top:8px; border-top:1px dashed var(--line);
  font-size:.8rem; color:#8a6610; }

/* Handover note (report card) */
.spark-note, .note-card{ background:var(--panel2); border:1px solid var(--line);
  border-left:5px solid var(--steel); border-radius:var(--radius);
  padding:18px 20px; font-family:"SFMono-Regular",Menlo,Consolas,monospace;
  font-size:.85rem; white-space:pre-wrap; color:var(--ink2); line-height:1.65;
  box-shadow:var(--shadow); overflow-wrap:anywhere; }

/* Source / provenance + generic annotation card */
.spark-annot, .source-card{ background:var(--panel); border:1px solid var(--line);
  border-radius:var(--radius-sm); padding:11px 13px; font-size:.8rem; color:#3b434e;
  line-height:1.5; margin-bottom:8px; overflow-wrap:anywhere;
  transition:box-shadow .16s ease, border-color .16s ease; }
.spark-annot:hover{ border-color:#cfd8e2; box-shadow:var(--shadow); }

/* ---------- Streamlit component polish ---------- */
.stTabs [data-baseweb="tab-list"]{ gap:4px; border-bottom:1px solid var(--line);
  padding-bottom:2px; margin-bottom:6px; }
.stTabs [data-baseweb="tab-panel"]{ padding-top:10px; }
.stTabs [data-baseweb="tab"]{ padding:9px 15px; font-size:.9rem; font-weight:600;
  color:var(--muted); border-radius:8px 8px 0 0; transition:color .15s ease, background .15s ease; }
.stTabs [data-baseweb="tab"]:hover{ color:var(--steel); background:#eef3f8; }
.stTabs [aria-selected="true"]{ color:var(--steel) !important; font-weight:720;
  border-bottom:2px solid var(--steel); }

div[data-testid="stExpander"]{ border-radius:var(--radius-sm); margin-bottom:6px;
  transition:box-shadow .16s ease; }
div[data-testid="stExpander"] details{ border-radius:var(--radius-sm);
  border:1px solid var(--line); background:var(--panel); }
div[data-testid="stExpander"]:hover{ box-shadow:var(--shadow); }
div[data-testid="stExpander"] summary{ font-weight:650; font-size:.9rem; }
div[data-testid="stExpander"] summary:hover{ color:var(--steel); }

div[data-testid="stVerticalBlockBorderWrapper"]{ border-radius:var(--radius);
  transition:transform .16s ease, box-shadow .16s ease, border-color .16s ease; }
div[data-testid="stVerticalBlockBorderWrapper"]:hover{ transform:translateY(-1px);
  box-shadow:var(--shadow-h); border-color:#cfd8e2; }

div[data-testid="stButton"] > button{ border-radius:9px; font-weight:650;
  border:1px solid var(--line); transition:transform .12s ease, box-shadow .15s ease, filter .15s ease; }
div[data-testid="stButton"] > button:hover{ transform:translateY(-1px);
  box-shadow:var(--shadow-h); }
div[data-testid="stButton"] > button[kind="primary"]{ background:var(--steel);
  border-color:var(--steel); }

div[data-testid="stDataFrame"]{ border:1px solid var(--line); border-radius:var(--radius-sm);
  overflow:auto; box-shadow:var(--shadow); }
div[data-testid="stMetricValue"]{ font-weight:720; color:var(--ink); }
div[data-testid="stTable"] table{ font-size:.85rem; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"]{ background:var(--sidebar); border-right:1px solid var(--line); }
div[data-testid="stSidebarHeader"]{ padding-top:.25rem !important; padding-bottom:0 !important;
  height:auto !important; min-height:0 !important; }
div[data-testid="stSidebarNav"]{ padding-top:0 !important; }
section[data-testid="stSidebar"] > div,
section[data-testid="stSidebar"] > div > div:first-child,
div[data-testid="stSidebarContent"],
div[data-testid="stSidebarUserContent"],
section[data-testid="stSidebar"] .block-container{ padding-top:.5rem !important; }
section[data-testid="stSidebar"] .block-container{ padding-bottom:1rem !important; padding-left:.9rem; padding-right:.9rem; }
section[data-testid="stSidebar"] .block-container > div:first-child{ margin-top:0 !important; }
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3{ font-size:1rem; }
section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] .stMarkdown{ font-size:.85rem; }
section[data-testid="stSidebar"] .spark-sec{ margin-top:12px; padding-top:8px;
  border-top:1px solid var(--line); }

/* ---------- Responsive ---------- */
@media (max-width: 900px){
  .block-container{ padding-left:.7rem; padding-right:.7rem; }
  .spark-grid, .responsive-grid{ grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); }
  .spark-hero h1, .hero-title{ font-size:1.32rem; }
  .stTabs [data-baseweb="tab"]{ padding:7px 10px; font-size:.84rem; }
  .readiness-card .score{ font-size:1.7rem; }
}
@media (max-width: 700px){
  .spark-grid, .responsive-grid{ grid-template-columns:1fr 1fr; }
  .spark-hero h1, .hero-title{ font-size:1.1rem; }
  .spark-hero .sub, .hero-subtitle{ font-size:.84rem; }
  .spark-badge, .status-badge{ font-size:.68rem; padding:2px 8px; }
  .spark-note, .note-card{ font-size:.8rem; padding:14px 15px; }
  div[data-testid="stDataFrame"]{ overflow-x:auto; }
  .section-title{ font-size:1rem; }
}
@media (max-width: 480px){
  .spark-grid, .responsive-grid{ grid-template-columns:1fr; }
  .readiness-card{ padding:12px 14px; }
}

/* Selected-event summary strip */
.summary-strip{ display:flex; flex-wrap:wrap; background:var(--panel);
  border:1px solid var(--line); border-radius:var(--radius); box-shadow:var(--shadow);
  margin:4px 0 14px 0; overflow:hidden; }
.summary-strip .cell{ flex:1 1 160px; min-width:140px; padding:11px 18px;
  border-right:1px solid var(--line); }
.summary-strip .cell:last-child{ border-right:none; }
.summary-strip .cl{ font-size:.63rem; text-transform:uppercase; letter-spacing:.6px;
  color:var(--muted); font-weight:800; margin-bottom:3px; }
.summary-strip .cv{ font-size:.95rem; font-weight:700; color:var(--ink); overflow-wrap:anywhere; }

/* Priority review candidate — wide card, no ugly wrapping */
.priority-card{ background:linear-gradient(180deg,#ffffff,#fafcff);
  border:1px solid var(--line); border-left:5px solid var(--steel);
  border-radius:var(--radius); box-shadow:var(--shadow); padding:16px 20px;
  margin:10px 0 4px 0; transition:transform .16s ease, box-shadow .16s ease; }
.priority-card:hover{ transform:translateY(-2px); box-shadow:var(--shadow-h); }
.priority-card .pc-lab{ font-size:.66rem; text-transform:uppercase; letter-spacing:.6px;
  color:var(--muted); font-weight:800; }
.priority-card .machine-name{ font-size:1.4rem; font-weight:740; color:var(--ink);
  line-height:1.15; overflow-wrap:anywhere; word-break:break-word; margin:3px 0 7px 0; }
.priority-card .pc-txt{ font-size:.85rem; color:var(--ink2); line-height:1.5; overflow-wrap:anywhere; }
.priority-card .pc-bound{ margin-top:9px; padding-top:8px; border-top:1px dashed var(--line);
  font-size:.8rem; color:#8a6610; }

/* Extra responsive breakpoints (per spec) */
@media (max-width: 1100px){
  .spark-grid, .responsive-grid{ grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); }
}
@media (max-width: 760px){
  .spark-grid, .responsive-grid{ grid-template-columns:1fr; }
  .summary-strip .cell{ flex:1 1 100%; border-right:none; border-bottom:1px solid var(--line); }
  .summary-strip .cell:last-child{ border-bottom:none; }
  .priority-card .machine-name{ font-size:1.2rem; }
}

/* ============ Equipment investigation board ============ */
.equipment-grid{ display:grid; grid-template-columns:repeat(auto-fit, minmax(420px, 1fr));
  gap:16px; margin-top:10px; }
.equip-summary{ display:flex; flex-wrap:wrap; background:var(--panel); border:1px solid var(--line);
  border-radius:var(--radius); box-shadow:var(--shadow); overflow:hidden; margin:6px 0 4px 0; }
.equip-summary .cell{ flex:1 1 170px; min-width:150px; padding:10px 16px; border-right:1px solid var(--line); }
.equip-summary .cell:last-child{ border-right:none; }
.equip-summary .cl{ font-size:.63rem; text-transform:uppercase; letter-spacing:.6px; color:var(--muted); font-weight:800; margin-bottom:3px; }
.equip-summary .cv{ font-size:.92rem; font-weight:700; color:var(--ink); overflow-wrap:anywhere; }
.equip-card{ background:var(--panel); border:1px solid var(--line); border-radius:var(--radius);
  box-shadow:var(--shadow); overflow:hidden; border-left:5px solid var(--steel);
  transition:transform .16s ease, box-shadow .16s ease; display:flex; flex-direction:column; }
.equip-card:hover{ transform:translateY(-2px); box-shadow:var(--shadow-h); }
.equip-card.prio-high{ border-left-color:var(--warn); }
.equip-card.prio-medium{ border-left-color:var(--steel); }
.equip-card.prio-low{ border-left-color:#9aa4b1; }
.equip-head{ padding:13px 16px 11px 16px; border-bottom:1px solid var(--line);
  background:linear-gradient(180deg,#ffffff,#fbfcfe); }
.equip-rank{ display:inline-block; font-size:.8rem; font-weight:800; color:#fff; background:var(--steel);
  border-radius:7px; padding:1px 9px; margin-right:9px; vertical-align:middle; }
.equip-name{ font-size:1.14rem; font-weight:730; color:var(--ink); vertical-align:middle;
  overflow-wrap:anywhere; word-break:break-word; }
.equip-head .equip-badges{ margin-top:9px; }
.evi-pills{ display:flex; flex-wrap:wrap; gap:6px; padding:11px 16px 2px 16px; }
.evi-pill{ font-size:.68rem; font-weight:700; color:#35617f; background:var(--steel-soft);
  border:1px solid #d3e0ec; border-radius:999px; padding:2px 10px; white-space:nowrap; }
.equip-body{ padding:8px 16px 14px 16px; flex:1; }
.why-lab{ font-size:.7rem; text-transform:uppercase; letter-spacing:.5px; color:var(--muted);
  font-weight:800; margin:6px 0 4px 0; }
.why-panel{ background:#f9fafb; border:1px solid var(--line); border-radius:8px; padding:8px 12px; }
.why-panel ul{ margin:0; padding-left:17px; } .why-panel li{ font-size:.81rem; color:var(--ink2);
  line-height:1.4; margin:2px 0; }
.checks-box{ background:#fdf6e8; border:1px solid #f0e0bb; border-radius:8px; padding:9px 12px; margin-top:11px; }
.checks-box .ct{ font-size:.7rem; text-transform:uppercase; letter-spacing:.5px; color:#8a6610;
  font-weight:800; margin-bottom:4px; }
.checks-box ul{ margin:0; padding-left:17px; } .checks-box li{ font-size:.81rem; color:#5c4a22;
  line-height:1.4; margin:2px 0; }
.equip-bound{ margin-top:11px; font-size:.75rem; color:var(--muted);
  border-top:1px dashed var(--line); padding-top:8px; }
/* priority + evidence badges */
.priority-high{ background:#fdf1de; color:#96610a; border-color:#f2ddb4; }
.priority-medium{ background:var(--steel-soft); color:#2c5170; border-color:#d3e0ec; }
.priority-low{ background:#eef1f4; color:#5b6675; border-color:#dde2e8; }
.evidence-strong{ background:#e7f4ec; color:#15733f; border-color:#cde9d7; }
.evidence-moderate{ background:#fdf1de; color:#96610a; border-color:#f2ddb4; }
.evidence-weak{ background:#eef1f4; color:#5b6675; border-color:#dde2e8; }
@media (max-width: 900px){ .equipment-grid{ grid-template-columns:1fr; }
  .equip-summary .cell{ flex:1 1 100%; border-right:none; border-bottom:1px solid var(--line); }
  .equip-summary .cell:last-child{ border-bottom:none; } }
</style>
"""


def _esc(text):
    """Minimal HTML escaping for values placed inside card markup."""
    return (str(text).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;"))


def state_badge(state):
    """Presentation-only status pill for a Normal/Watch/Action label."""
    bg, fg = STATE_BADGE.get(state, STATE_BADGE["Unavailable"])
    return (f'<span class="spark-badge" style="background:{bg};color:{fg};'
            f'border-color:{bg}">{_esc(state)}</span>')


def metric_card(label, value, sub=None, kind="accent"):
    """Build one metric-card HTML block (value is passed in, never computed)."""
    sub_html = f'<div class="s">{_esc(sub)}</div>' if sub else ""
    return (f'<div class="spark-card spark-card--{kind}">'
            f'<div class="k">{_esc(label)}</div>'
            f'<div class="v">{_esc(value)}</div>{sub_html}</div>')


def render_metric_grid(cards):
    """Render a responsive row of metric cards from a list of HTML blocks."""
    st.markdown('<div class="spark-grid">' + "".join(cards) + "</div>",
                unsafe_allow_html=True)


def section_header(title, subtitle=None):
    """Consistent in-tab section title + short subtitle (presentation only)."""
    sub = f'<div class="section-subtitle">{_esc(subtitle)}</div>' if subtitle else ""
    st.markdown(f'<div class="section-title">{_esc(title)}</div>{sub}',
                unsafe_allow_html=True)


def readiness_card(score, label, meaning, boundary, kind="accent"):
    """Prominent Evidence Readiness card (values passed in, never computed)."""
    _k = {"normal": "readiness-high", "watch": "readiness-moderate",
          "action": "readiness-low"}.get(kind, "badge-neutral")
    st.markdown(
        '<div class="readiness-card">'
        f'<div class="score">{_esc(score)}<small>/100</small></div>'
        '<div class="body">'
        f'<div class="lab">Evidence readiness '
        f'<span class="status-badge {_k}">{_esc(label)}</span></div>'
        f'<div class="mean">{_esc(meaning)} <b>Boundary:</b> {_esc(boundary)}</div>'
        '</div></div>', unsafe_allow_html=True)


def recommendation_card(recommendation, evidence, why, boundary, badge_html=""):
    """Polished evidence-backed recommendation card (presentation only)."""
    st.markdown(
        '<div class="recommendation-card">'
        f'<div class="rc-t">{_esc(recommendation)} {badge_html}</div>'
        f'<div class="rc-lab">Evidence basis</div>'
        f'<div class="rc-txt">{_esc(evidence)}</div>'
        f'<div class="rc-lab">Why recommended</div>'
        f'<div class="rc-txt">{_esc(why)}</div>'
        f'<div class="rc-bound">Boundary: {_esc(boundary)}</div>'
        '</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Wording guardrails (used to scan imported/generated text; dashboard-authored
# text uses association wording only)
# ---------------------------------------------------------------------------
BANNED_PATTERNS = {
    "caused": r"\bcaused\b",
    "responsible for": r"\bresponsible\s+for\b",
    "faulty": r"\bfaulty\b",
    "failed": r"\bfailed\b",
    "defective": r"\bdefective\b",
    "root cause": r"\broot\s+cause\b",
}


def scan_banned_words(text: str) -> list:
    if not text:
        return []
    return [label for label, pat in BANNED_PATTERNS.items()
            if re.search(pat, text, flags=re.IGNORECASE)]


# ---------------------------------------------------------------------------
# Robust file discovery + safe readers
# ---------------------------------------------------------------------------
def find_file(patterns):
    if isinstance(patterns, (str, Path)):
        patterns = [patterns]
    for pattern in patterns:
        direct = BASE_DIR / pattern
        if direct.is_file():
            return direct
    for pattern in patterns:
        name = Path(pattern).name
        matches = [
            m for m in sorted(BASE_DIR.glob(f"**/{name}"))
            if m.is_file() and ".ipynb_checkpoints" not in m.parts
        ]
        if matches:
            return matches[0]
    return None


@st.cache_data(show_spinner=False)
def safe_read_csv(path_str):
    if not path_str:
        return None
    try:
        return pd.read_csv(path_str)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def safe_read_json(path_str):
    if not path_str:
        return None
    try:
        with open(path_str, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def safe_read_text(path_str):
    if not path_str:
        return None
    try:
        return Path(path_str).read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None


FILE_SPECS = {
    "model_comparison": ["outputs/multimachine_2024/model_comparison_2024.csv"],
    "forecast_metrics": ["outputs/NB06_forecast_2024/forecast_metrics.csv"],
    "early_warning": ["outputs/NB06_forecast_2024/early_warning_h60_test.csv"],
    "forecast_h30": ["outputs/NB06_forecast_2024/forecast_h30_test.csv"],
    "he_threshold": ["outputs/NB06_forecast_2024/he_threshold.csv"],
    "run_summary": ["outputs/NB06_forecast_2024/run_summary.json"],
    "triangulation": ["outputs/NB05_validation_2024/driver_triangulation_2024.csv"],
    "ablation": ["outputs/NB05_validation_2024/ablation_results_2024.csv"],
    "power_share": [
        "outputs/NB03_machine_relationships_2024/power_share_normalised_attribution_2024.csv",
        "outputs/multimachine_2024/power_share_normalised_attribution_2024.csv",
    ],
    "evidence_packet": ["outputs/NB06_forecast_2024/nb06_engineer_evidence_packet.json"],
    "summary_selected": ["outputs/NB06_forecast_2024/nb06_engineer_summary_selected.md"],
    "summary_validation": ["outputs/NB06_forecast_2024/nb06_engineer_summary_validation.csv"],
    "llm_prompt": ["outputs/NB06_forecast_2024/nb06_llm_prompt.txt"],
    # Transparency / decision-support outputs (NB06 §15-17, NB04 ablation)
    "evidence_readiness": ["outputs/NB06_forecast_2024/evidence_readiness_score_2024.csv"],
    "evidence_readiness_md": ["outputs/NB06_forecast_2024/evidence_readiness_score_summary_2024.md"],
    "ds_ablation": ["outputs/NB06_forecast_2024/decision_support_ablation_2024.csv"],
    "ds_ablation_md": ["outputs/NB06_forecast_2024/decision_support_ablation_summary_2024.md"],
    "rec_trace": ["outputs/NB06_forecast_2024/recommendation_evidence_trace_2024.csv"],
    "rec_trace_md": ["outputs/NB06_forecast_2024/recommendation_evidence_trace_summary_2024.md"],
    "hall_eval": ["outputs/NB06_forecast_2024/hallucination_control_eval_2024.csv"],
    "hall_eval_md": ["outputs/NB06_forecast_2024/hallucination_control_eval_summary_2024.md"],
    # Final methodology checks (NB06 §18-20)
    "expert_protocol_md": ["outputs/NB06_forecast_2024/expert_review_evaluation_protocol_2024.md"],
    "failure_cases": ["outputs/NB06_forecast_2024/failure_case_analysis_2024.csv"],
    "failure_cases_md": ["outputs/NB06_forecast_2024/failure_case_analysis_summary_2024.md"],
    "rec_schema": ["outputs/NB06_forecast_2024/recommendation_schema_validation_2024.csv"],
    "rec_schema_md": ["outputs/NB06_forecast_2024/recommendation_schema_validation_summary_2024.md"],
}

PATHS = {key: find_file(specs) for key, specs in FILE_SPECS.items()}


def _p(key):
    return str(PATHS[key]) if PATHS[key] else None


model_comparison = safe_read_csv(_p("model_comparison"))
forecast_metrics = safe_read_csv(_p("forecast_metrics"))
early_warning = safe_read_csv(_p("early_warning"))
forecast_h30 = safe_read_csv(_p("forecast_h30"))
he_threshold_df = safe_read_csv(_p("he_threshold"))
run_summary = safe_read_json(_p("run_summary"))
triangulation = safe_read_csv(_p("triangulation"))
ablation = safe_read_csv(_p("ablation"))
power_share = safe_read_csv(_p("power_share"))
evidence_packet = safe_read_json(_p("evidence_packet"))
summary_selected = safe_read_text(_p("summary_selected"))
summary_validation = safe_read_csv(_p("summary_validation"))
llm_prompt = safe_read_text(_p("llm_prompt"))
# Transparency / decision-support outputs (read-only; graceful None if missing)
evidence_readiness = safe_read_csv(_p("evidence_readiness"))
evidence_readiness_md = safe_read_text(_p("evidence_readiness_md"))
ds_ablation = safe_read_csv(_p("ds_ablation"))
ds_ablation_md = safe_read_text(_p("ds_ablation_md"))
rec_trace = safe_read_csv(_p("rec_trace"))
rec_trace_md = safe_read_text(_p("rec_trace_md"))
hall_eval = safe_read_csv(_p("hall_eval"))
hall_eval_md = safe_read_text(_p("hall_eval_md"))
expert_protocol_md = safe_read_text(_p("expert_protocol_md"))
failure_cases = safe_read_csv(_p("failure_cases"))
failure_cases_md = safe_read_text(_p("failure_cases_md"))
rec_schema = safe_read_csv(_p("rec_schema"))
rec_schema_md = safe_read_text(_p("rec_schema_md"))


def _ers_first():
    """First evidence-readiness row as a dict, or None. Presentation helper."""
    if evidence_readiness is not None and len(evidence_readiness):
        return evidence_readiness.iloc[0].to_dict()
    return None

if early_warning is not None and "timestamp" in early_warning.columns:
    early_warning = early_warning.copy()
    early_warning["timestamp"] = pd.to_datetime(early_warning["timestamp"], utc=True)
    early_warning = early_warning.sort_values("timestamp").reset_index(drop=True)

if forecast_h30 is not None and "timestamp" in forecast_h30.columns:
    forecast_h30 = forecast_h30.copy()
    forecast_h30["timestamp"] = pd.to_datetime(forecast_h30["timestamp"], utc=True)
    forecast_h30 = forecast_h30.sort_values("timestamp").reset_index(drop=True)

HE_THRESHOLD_W = None
if he_threshold_df is not None and "threshold_W" in he_threshold_df.columns and len(he_threshold_df):
    HE_THRESHOLD_W = float(he_threshold_df["threshold_W"].iloc[0])
elif run_summary and "early_warning" in run_summary:
    HE_THRESHOLD_W = run_summary["early_warning"].get("threshold_W")


# ---------------------------------------------------------------------------
# Threshold consequences (FIX 1): computed from the loaded held-out replay
# ---------------------------------------------------------------------------
_EW_PROBS = None
_EW_ACTUAL = None
if early_warning is not None and "peak_prob_next60" in early_warning.columns:
    _EW_PROBS = early_warning["peak_prob_next60"].to_numpy(dtype=float)
    if "actual_peak" in early_warning.columns:
        _EW_ACTUAL = early_warning["actual_peak"].to_numpy(dtype=int)


@st.cache_data(show_spinner=False)
def threshold_consequences(threshold: float):
    """Recall / precision / alert-rate at a threshold on the held-out
    2024 test replay. Division-by-zero guarded: undefined values are None
    (rendered as 'n/a'), never NaN. Returns None if the replay file is
    unavailable."""
    if _EW_PROBS is None or len(_EW_PROBS) == 0:
        return None
    alerts = _EW_PROBS >= threshold
    n_alerts = int(alerts.sum())
    out = {"alert_rate": n_alerts / len(_EW_PROBS),
           "recall": None, "precision": None}
    if _EW_ACTUAL is not None:
        pos = _EW_ACTUAL == 1
        n_pos = int(pos.sum())
        n_hit = int((alerts & pos).sum())
        if n_pos > 0:
            out["recall"] = n_hit / n_pos
        if n_alerts > 0:
            out["precision"] = n_hit / n_alerts
    return out


def consequence_line(label, threshold):
    """One-line plain-language consequence annotation for a threshold."""
    c = threshold_consequences(float(threshold))
    if c is None:
        return (f"At {label} >= {threshold:.0%}: consequence figures "
                "unavailable (early-warning replay file not loaded).")
    parts = []
    if c["recall"] is not None:
        parts.append(f"catches {c['recall']:.0%} of real peaks")
    else:
        parts.append("recall n/a (no actual peaks in the replay)")
    if c["precision"] is not None:
        if c["precision"] > 0:
            parts.append(f"~1 in {max(round(1 / c['precision']), 1)} "
                         "alerts is a true peak")
        else:
            parts.append("no true peaks among alerts at this level")
    else:
        parts.append("precision n/a (no alerts at this level)")
    parts.append(f"alerts on {c['alert_rate']:.1%} of minutes")
    return (f"At {label} >= {threshold:.0%}: " + "; ".join(parts)
            + " (held-out 2024 test period).")


# ---------------------------------------------------------------------------
# Domain helpers
# ---------------------------------------------------------------------------
def classify_warning_state(prob, watch_threshold, act_threshold):
    """Map a peak-risk probability to Normal / Watch / Action."""
    if prob is None or (isinstance(prob, float) and np.isnan(prob)):
        return "Unavailable"
    if prob >= act_threshold:
        return "Action"
    if prob >= watch_threshold:
        return "Watch"
    return "Normal"


STATE_INFO = {
    "Normal": (C_NEUTRAL, "No immediate action. Continue routine monitoring."),
    "Watch": (C_WATCH, "Elevated risk. Review flagged equipment and recent load trend."),
    "Action": (C_ACTION, "High risk. Prioritise review of flagged equipment."),
    "Unavailable": ("#888888", "Risk value unavailable for this timestamp."),
}

SUGGESTED_CHECKS = {
    "pump": [
        "Review duty cycling and simultaneous starts with other large loads.",
        "Compare behaviour during flagged windows with the normal baseline.",
    ],
    "oven": [
        "Review heat-up scheduling and overlap with other high-load equipment.",
        "Check thermal cycle timing against the production plan.",
    ],
    "solder": [
        "Review reflow/solder heat-up scheduling and overlap with other loads.",
        "Check zone temperature ramp timing against the production plan.",
    ],
    "default": [
        "Compare behaviour during flagged windows with the normal baseline.",
        "Cross-check activity against maintenance and production schedules.",
    ],
}


def suggested_checks_for(machine):
    name = machine.lower()
    for key, checks in SUGGESTED_CHECKS.items():
        if key != "default" and key in name:
            return checks
    return SUGGESTED_CHECKS["default"]


EQUIPMENT_LIMITATION = (
    "Candidate for engineering investigation, not a confirmed physical cause. "
    "Engineering validation required."
)


def evidence_strength_label(ec):
    ec = int(ec) if pd.notna(ec) else 0
    if ec >= 4:
        return "Strong (4 of 4 criteria)"
    if ec == 3:
        return "Moderate (3 of 4 criteria)"
    if ec >= 1:
        return f"Limited ({ec} of 4 criteria)"
    return "Minimal (0 of 4 criteria)"


def association_label(r):
    if pd.isna(r):
        return None
    if r >= 0.4:
        return f"High load association during high-energy periods (r = {r:.2f})"
    if r >= 0.15:
        return f"Moderate load association during high-energy periods (r = {r:.2f})"
    if r > 0.05:
        return f"Mild load association during high-energy periods (r = {r:.2f})"
    return None


def why_flagged(row):
    """Plain-language reasons derived from triangulation columns."""
    reasons = []
    ec = int(row.get("evidence_count", 0) or 0)
    if ec >= 4:
        reasons.append("Strong repeated association with high-energy periods "
                       "across all independent evidence criteria.")
    elif ec == 3:
        reasons.append("Repeated association with high-energy periods across "
                       "most independent evidence criteria.")
    elif ec >= 1:
        reasons.append("Some association with high-energy periods in the "
                       "evidence review.")
    rank = row.get("shap_rank", np.nan)
    if pd.notna(rank) and rank <= 5:
        reasons.append("Appears consistently in system evidence for "
                       "high-energy periods.")
    assoc = association_label(row.get("he_corr_r", np.nan))
    if assoc:
        reasons.append(assoc + " compared with normal periods.")
    flag = row.get("attribution_flag", None)
    if isinstance(flag, str):
        if flag == "over-represented":
            reasons.append("Contributes more during high-energy periods than "
                           "its normal share of total load would suggest.")
        elif flag == "power-share-consistent":
            reasons.append("Large observed contributor to total load "
                           "(consistent with its normal share).")
    return reasons or ["Flagged at low confidence in the evidence review."]


def build_machine_priority_table(tri_df, power_df=None):
    """Rank equipment: evidence_count desc -> shap_rank asc -> he_corr_r desc.

    Power-share attribution is supporting context only.
    """
    if tri_df is None or "machine" not in tri_df.columns:
        return None
    df = tri_df.copy()
    for col in ["evidence_count", "shap_rank", "he_corr_r"]:
        if col not in df.columns:
            df[col] = np.nan
    df = df.sort_values(
        by=["evidence_count", "shap_rank", "he_corr_r"],
        ascending=[False, True, False],
        na_position="last",
    ).reset_index(drop=True)

    def priority(row):
        ec = row.get("evidence_count", 0) or 0
        r = row.get("he_corr_r", np.nan)
        if ec >= 4:
            return "High"
        if ec == 3:
            return "Medium"
        if ec >= 1 and pd.notna(r) and r > 0.05:
            return "Low"
        return "Not prioritised"

    df["priority"] = df.apply(priority, axis=1)

    if power_df is not None and "machine" in power_df.columns:
        keep = [c for c in ["machine", "mean_P_W", "power_share", "attribution_flag"]
                if c in power_df.columns]
        df = df.merge(power_df[keep], on="machine", how="left")
    return df


def simple_interpretation(prob, watch_thr, act_thr, trend_delta):
    """Practical one-line reading of the selected event."""
    if prob is None or np.isnan(prob):
        return "Risk value unavailable for this timestamp."
    if prob >= act_thr:
        return "Requires review — risk is at Action level."
    if prob >= watch_thr:
        if act_thr - prob <= 0.05:
            return "Near threshold — risk is close to the Action level."
        return "Requires attention — risk is at Watch level."
    if trend_delta is not None and trend_delta > 0.02:
        return "Risk increasing — below Watch level but trending upward."
    return "No immediate action — risk is below the Watch level."


# ---------------------------------------------------------------------------
# Engineer handover note (deterministic templates + optional local LLM)
# ---------------------------------------------------------------------------
NOTE_TYPES = [
    "Shift handover",
    "Maintenance review",
    "Energy manager summary",
    "Alert explanation",
]


def _fmt_prob(p):
    return f"{p:.1%}" if p is not None and not np.isnan(p) else "unavailable"


NOT_AVAILABLE = "not available in the replay outputs"


def build_llm_evidence_packet(ts, prob, state, actual, threshold_w,
                              recent_load, equipment_rows, reduction_pct,
                              watch_thr, act_thr):
    """Compact, structured evidence packet for note generation.

    Contains ONLY values already loaded from existing notebook outputs.
    Missing values are marked explicitly so neither the LLM nor the
    deterministic template can invent them.
    """
    def val(v, fmt=None):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return NOT_AVAILABLE
        return fmt.format(v) if fmt else v

    outcome = NOT_AVAILABLE
    if actual is not None:
        outcome = ("a high-energy period occurred within the next 60 minutes"
                   if actual == 1 else
                   "no high-energy period occurred within the next 60 minutes")

    return {
        "event_timestamp": val(ts),
        "alert_status": state,
        "risk_probability_next_60_min": (
            _fmt_prob(prob) if prob is not None and not np.isnan(prob)
            else NOT_AVAILABLE),
        "watch_level": f"{watch_thr:.0%}",
        "action_level": f"{act_thr:.0%}",
        "held_out_actual_outcome": outcome,
        "operational_HE_threshold": val(threshold_w, "{:,.0f} W"),
        "recent_total_load": val(recent_load, "{:,.0f} W"),
        "equipment_to_review": [
            {
                "equipment": e["name"],
                "investigation_priority": e["priority"],
                "evidence_strength": e.get("evidence_strength", NOT_AVAILABLE),
                "suggested_checks": e["checks"],
            }
            for e in equipment_rows[:3]
        ] or [{"equipment": NOT_AVAILABLE,
               "investigation_priority": NOT_AVAILABLE,
               "evidence_strength": NOT_AVAILABLE,
               "suggested_checks": []}],
        "what_if_assumption": (
            f"{reduction_pct}% assumed observed-load adjustment for selected "
            "equipment; planning estimate only, not a causal intervention "
            "estimate"
        ),
        "limitations": [
            "Read-only replay of held-out 2024 test-period outputs; "
            "not live data.",
            "Association only, not causation; equipment items are candidates "
            "for engineering investigation, not confirmed physical causes.",
            "Engineering validation required before any action.",
        ],
    }


def deterministic_note(note_type, packet):
    """Deterministic, evidence-grounded handover note tailored per note type.

    Built ONLY from the evidence packet (no invented numbers). Each note type
    differs in audience framing, structure and level of detail, while always
    keeping the required sections (Status / What happened / Equipment to review /
    Recommended checks / Limitations) so it passes validation.
    """
    eq = packet["equipment_to_review"]
    titles = {
        "Shift handover": "SHIFT HANDOVER — ENERGY ALERT",
        "Maintenance review": "MAINTENANCE REVIEW — ENERGY ALERT",
        "Energy manager summary": "ENERGY MANAGER SUMMARY — ENERGY ALERT",
        "Alert explanation": "ALERT EXPLANATION — ENERGY ALERT",
    }
    framing = {
        "Shift handover": "For the incoming shift: current alert state and what "
                          "to keep watching.",
        "Maintenance review": "For maintenance engineering: equipment review "
                              "priorities and suggested first checks.",
        "Energy manager summary": "For energy management: a high-level risk, load "
                                  "and threshold summary.",
        "Alert explanation": "Explains why this replay case is at its current "
                             "alert level.",
    }
    lines = [titles.get(note_type, "ENERGY ALERT HANDOVER NOTE"), ""]
    if framing.get(note_type):
        lines += [framing[note_type], ""]

    # Status (all types)
    lines.append("Status:")
    lines.append(f"{packet['alert_status']}-level energy alert for replay "
                 f"timestamp {packet['event_timestamp']}.")
    lines.append("")

    # What happened (energy-manager / shift / alert-explanation include the load line)
    lines.append("What happened:")
    lines.append(
        "The system identified a "
        f"{packet['risk_probability_next_60_min']} probability of a high-energy "
        "period within the next 60 minutes "
        f"(Watch level {packet['watch_level']}, Action level "
        f"{packet['action_level']}).")
    if note_type in ("Shift handover", "Energy manager summary", "Alert explanation"):
        lines.append(f"Recent total load: {packet['recent_total_load']} against "
                     "an operational threshold of "
                     f"{packet['operational_HE_threshold']}.")
    lines.append(f"Replay outcome: {packet['held_out_actual_outcome']}.")
    lines.append("")

    # Alert explanation: dedicated 'why this level' section up front
    if note_type == "Alert explanation":
        lines.append("Why this alert level:")
        lines.append(
            "The next-60-minute risk value "
            f"({packet['risk_probability_next_60_min']}) is compared against the "
            f"Watch ({packet['watch_level']}) and Action ({packet['action_level']}) "
            "review levels configured in the dashboard. Normal, Watch and Action "
            "are review labels only; they do not control machines.")
        lines.append("")

    # Equipment to review (granularity varies by audience)
    lines.append("Equipment to review:")
    if note_type == "Energy manager summary":
        lines.append(
            ", ".join(f"{e['equipment']} "
                      f"({str(e['investigation_priority']).lower()} priority)"
                      for e in eq) + ".")
    elif note_type == "Maintenance review":
        for i, e in enumerate(eq, 1):
            lines.append(
                f"{i}. {e['equipment']} — "
                f"{str(e['investigation_priority']).lower()} investigation "
                f"priority; evidence strength: {e['evidence_strength']}.")
    else:  # Shift handover / Alert explanation
        for i, e in enumerate(eq, 1):
            lines.append(f"{i}. {e['equipment']} — "
                         f"{str(e['investigation_priority']).lower()} "
                         "investigation priority.")
    lines.append("")

    # Recommended checks (fuller for maintenance; summarised for energy manager)
    lines.append("Recommended checks:")
    if note_type == "Energy manager summary":
        lines.append("- Prioritise engineering review of the equipment above; "
                     "detailed equipment checks are provided in the maintenance "
                     "review note.")
    else:
        n_checks = 2 if note_type == "Maintenance review" else 1
        seen = set()
        for e in eq:
            for chk in e["suggested_checks"][:n_checks]:
                if chk not in seen:
                    lines.append(f"- {chk}")
                    seen.add(chk)
        if not seen:
            lines.append(f"- {NOT_AVAILABLE}")
    lines.append("")

    # Type-specific closing section
    if note_type == "Shift handover":
        lines.append("Carry forward to next shift:")
        lines.append("- Keep monitoring the flagged equipment and the recent "
                     "load trend; escalate for engineering review if risk stays "
                     "at or above the Action level.")
        lines.append("")
    elif note_type in ("Maintenance review", "Energy manager summary"):
        lines.append("Planning note:")
        lines.append(f"What-if review: {packet['what_if_assumption']}.")
        lines.append("")

    # Limitations (all types)
    lines.append("Limitations:")
    for lim in packet["limitations"]:
        lines.append(f"- {lim}")
    return "\n".join(lines)


def build_grounded_llm_prompt(evidence_packet, note_type):
    """Grounded prompt: structured evidence in, constrained note out."""
    return (
        "You are drafting a short factual engineering note for an industrial "
        "energy dashboard.\n"
        "Rules:\n"
        "- Use ONLY the evidence packet below. Do not invent numbers, "
        "equipment, events, or explanations.\n"
        "- Do not mention any data that is not in the evidence packet.\n"
        f"- If a value is marked '{NOT_AVAILABLE}', state exactly that.\n"
        "- Do not state or imply that any equipment caused the event, and do "
        "not infer defects or malfunctions.\n"
        "- Never use these terms: caused, responsible for, faulty, failed, "
        "defective, root cause.\n"
        "- Describe equipment only as 'associated with high-energy periods' "
        "and as 'candidates for engineering investigation'.\n"
        "- Use concise engineer-facing language. Maximum 220 words.\n"
        "- Include the limitations from the evidence packet.\n"
        "- Follow this exact section format:\n"
        "ENERGY ALERT HANDOVER NOTE\n"
        "Status:\n...\n"
        "What happened:\n...\n"
        "Equipment to review:\n1. ...\n2. ...\n3. ...\n"
        "Recommended checks:\n- ...\n- ...\n"
        "Planning note:\n...\n"
        "Limitations:\n...\n\n"
        f"Note type: {note_type}\n\n"
        "EVIDENCE PACKET (JSON):\n"
        + json.dumps(evidence_packet, indent=2)
    )


_NUM_TOKEN_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def normalise_number(tok):
    """Set of normalised forms for one numeric token (commas stripped,
    float/int forms unified). Conservative: if parsing fails, only the
    raw cleaned token is returned, so anything ambiguous will not match
    the permitted set and the note is rejected (fallback served)."""
    cleaned = str(tok).strip().rstrip(".").replace(",", "")
    forms = {cleaned}
    try:
        f = float(cleaned)
        forms.add(f"{f:g}")
        if f == int(f):
            forms.add(str(int(f)))
    except (ValueError, OverflowError):
        pass
    return forms


def extract_numeric_tokens(text):
    """Raw numeric tokens in a text (ints, decimals, thousands-separated;
    % / W units are adjacent text and never captured)."""
    return _NUM_TOKEN_RE.findall(str(text))


def packet_permitted_numbers(evidence_packet):
    """All normalised numeric forms occurring anywhere in the evidence
    packet (keys and values, recursive), plus note-type-independent
    constants: list indices 1-3 and the fixed 60-minute horizon."""
    permitted = set()

    def _walk(obj):
        if isinstance(obj, dict):
            for _k, _v in obj.items():
                for _t in extract_numeric_tokens(_k):
                    permitted.update(normalise_number(_t))
                _walk(_v)
        elif isinstance(obj, (list, tuple)):
            for _v in obj:
                _walk(_v)
        elif isinstance(obj, bool) or obj is None:
            pass
        elif isinstance(obj, (int, float)):
            permitted.update(normalise_number(repr(obj)))
            permitted.update(normalise_number(f"{obj:g}"))
        else:
            for _t in extract_numeric_tokens(obj):
                permitted.update(normalise_number(_t))

    _walk(evidence_packet)
    for _c in ("1", "2", "3", "60"):
        permitted.update(normalise_number(_c))
    return permitted


REQUIRED_NOTE_SECTIONS = ["status", "what happened", "equipment to review",
                          "recommended checks", "limitations"]


def validate_handover_note(text, evidence_packet=None):
    """Validate a generated note. Returns (ok, issues).

    Checks: no restricted causal wording; required sections present;
    and (when the evidence packet is supplied) numeric grounding — every
    numeric token in the note must appear in the evidence packet, or the
    note is rejected with "ungrounded number: <token>". Rejection is the
    safe direction: the deterministic fallback is always correct, so a
    false rejection costs nothing while a false acceptance would break
    the no-hallucination guarantee.

    Numeric-grounding unit tests (executed in development; kept here as
    the reference behaviour):
      (a) deterministic_note(t, packet) passes for every note type;
      (b) altering one digit of any grounded number in that note fails
          with "ungrounded number: <token>";
      (c) a note containing only packet numbers passes.
    """
    issues = []
    if not text or not text.strip():
        return False, ["empty output"]
    banned = scan_banned_words(text)
    if banned:
        issues.append("restricted causal wording: " + ", ".join(banned))
    low = text.lower()
    missing = [s for s in REQUIRED_NOTE_SECTIONS if s not in low]
    if missing:
        issues.append("missing sections: " + ", ".join(missing))
    if evidence_packet is not None:
        permitted = packet_permitted_numbers(evidence_packet)
        seen = set()
        for tok in extract_numeric_tokens(text):
            if tok in seen:
                continue
            seen.add(tok)
            if not (normalise_number(tok) & permitted):
                issues.append(f"ungrounded number: {tok}")
    return (not issues), issues


def check_local_llm_status(model_name=None, endpoint=None):
    """Diagnose local LLM availability via Ollama's GET /api/tags (local only).

    Returns structured metadata; never raises. Used only to report status —
    it does not change any generation or validation logic.
    """
    model = model_name or LOCAL_LLM_MODEL
    endpoint = (endpoint or OLLAMA_ENDPOINT).rstrip("/")
    info = {
        "ollama_reachable": False,
        "endpoint": endpoint,
        "available_models": [],
        "configured_model": model,
        "configured_model_available": False,
        "local_llm_enabled_by_config": bool(LOCAL_LLM_ENABLED),
        "status": None,
        "message": None,
    }
    if not LOCAL_LLM_ENABLED:
        info["status"] = "disabled_by_config"
        info["message"] = ("Local LLM is disabled by dashboard configuration "
                           "(LOCAL_LLM_ENABLED = False).")
        return info
    try:
        req = urllib.request.Request(endpoint + "/api/tags")
        with urllib.request.urlopen(req, timeout=LLM_HEALTHCHECK_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name") for m in data.get("models", []) if m.get("name")]
        info["ollama_reachable"] = True
        info["available_models"] = models
        _base = lambda n: str(n).split(":")[0]
        avail = (model in models) or any(_base(m) == _base(model) for m in models)
        info["configured_model_available"] = bool(avail)
        if avail:
            info["status"] = "ready"
            info["message"] = "Local LLM is available."
        elif models:
            info["status"] = "model_missing"
            info["message"] = (
                f"Ollama is running, but the configured model '{model}' is not "
                f"installed. Installed models: {', '.join(models)}. "
                f"Run: ollama pull {model}")
        else:
            info["status"] = "model_missing"
            info["message"] = (
                "Ollama is running, but no local models are installed. "
                f"Run: ollama pull {model}")
    except Exception as exc:
        info["ollama_reachable"] = False
        info["status"] = "endpoint_unreachable"
        info["message"] = (
            f"Ollama endpoint could not be reached at {endpoint}. Start Ollama "
            f"(e.g. `ollama serve`) or check the endpoint. [{type(exc).__name__}]")
    return info


def call_local_llm_diag(prompt, model_name, endpoint=None, timeout=None):
    """Call local Ollama POST /api/generate. Returns (text_or_None, error_or_None).

    Never raises; distinguishes timeout / connection / empty-response errors so
    the reason can be reported exactly. Local only — no cloud APIs.
    """
    endpoint = (endpoint or OLLAMA_ENDPOINT).rstrip("/")
    timeout = timeout or LLM_TIMEOUT_SECONDS
    url = endpoint + "/api/generate"
    try:
        payload = json.dumps({
            "model": model_name, "prompt": prompt, "stream": False,
            "options": {"temperature": 0.2, "num_predict": 400},
        }).encode("utf-8")
        req = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        text = (out.get("response") or "").strip()
        if not text:
            return None, "Local LLM returned an empty response."
        return text, None
    except socket.timeout:
        return None, f"Local LLM request timed out after {timeout} seconds."
    except urllib.error.HTTPError as exc:
        return None, (f"Local LLM generation failed: HTTP {exc.code} "
                      f"({getattr(exc, 'reason', 'error')}).")
    except urllib.error.URLError as exc:
        return None, f"Local LLM generation failed: {getattr(exc, 'reason', exc)}."
    except Exception as exc:
        return None, f"Local LLM generation failed: {type(exc).__name__}."


def call_local_llm(prompt, model_name):
    """Call a local Ollama instance. Returns text or None. Never raises.

    Local only — no cloud APIs. Any problem (not running, timeout, bad
    response) returns None so the caller falls back deterministically.
    """
    try:
        payload = json.dumps({
            "model": model_name,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": 400},
        }).encode("utf-8")
        req = urllib.request.Request(
            OLLAMA_URL, data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=LLM_TIMEOUT_SECONDS) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        text = (out.get("response") or "").strip()
        return text or None
    except Exception:
        return None


def generate_handover_note_with_optional_llm(note_type, evidence_packet,
                                             use_llm, model_name):
    """Return (note_text, source_label, validation_issues).

    Sources: 'local LLM' (validated LLM output), 'guardrail fallback'
    (LLM responded but output was rejected), 'deterministic fallback'
    (LLM off, unavailable, timed out, or empty). Never raises; never
    requires Ollama.
    """
    def _fallback(source, issues):
        det = deterministic_note(note_type, evidence_packet)
        _ok, _iss = validate_handover_note(det, evidence_packet)
        # The deterministic note is built only from packet values, so it
        # must always pass its own validation (incl. numeric grounding).
        assert _ok, f"deterministic note failed self-validation: {_iss}"
        return det, source, issues

    if use_llm:
        prompt = build_grounded_llm_prompt(evidence_packet, note_type)
        text = call_local_llm(prompt, model_name)
        if text:
            ok, issues = validate_handover_note(text, evidence_packet)
            if ok:
                return text, "local LLM", []
            return _fallback("guardrail fallback", issues)
    return _fallback("deterministic fallback", [])


def generate_handover_note_with_provenance(note_type, evidence_packet,
                                           use_llm, model_name=None,
                                           endpoint=None):
    """Generate a handover note and return (note, source, issues, metadata).

    Orchestrates the local-LLM path with exact diagnostics (endpoint / model /
    generation / validation), reusing the UNCHANGED primitives: check_local_llm_
    status, call_local_llm_diag, validate_handover_note, deterministic_note. The
    finally displayed note is always either a validated local-LLM note or the
    deterministic evidence-grounded fallback; an unvalidated LLM note is never
    returned. Never raises.
    """
    model_name = model_name or LOCAL_LLM_MODEL
    endpoint = endpoint or OLLAMA_ENDPOINT
    meta = {
        "note_type": note_type,
        "final_note_source": None,
        "final_note_source_label": None,
        "llm_requested": bool(use_llm),
        "llm_attempted": False,
        "llm_available": None,
        "llm_validation_passed": None,
        "validation_status": "passed",     # the SERVED note always passes
        "validation_message": None,
        "fallback_used": False,
        "fallback_reason": "",
        "configured_model": model_name,
        "endpoint": endpoint.rstrip("/"),
        "llm_status": None,
        "evidence_packet_used": evidence_packet is not None,
        "generated_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    def _deterministic():
        det = deterministic_note(note_type, evidence_packet)
        _ok, _iss = validate_handover_note(det, evidence_packet)
        assert _ok, f"deterministic note failed self-validation: {_iss}"
        return det

    def _serve_deterministic(source_key, label, reason, **extra):
        note = _deterministic()
        meta.update(final_note_source=source_key, final_note_source_label=label,
                    fallback_reason=reason, **extra)
        return note, "deterministic fallback", meta.get("_issues", []), meta

    # Case 1 — toggle OFF
    if not use_llm:
        return _serve_deterministic(
            "deterministic_fallback", "Deterministic fallback",
            "Local LLM mode was disabled by the user.",
            fallback_used=False)

    # Case 2 — toggle ON but disabled by dashboard configuration
    if not LOCAL_LLM_ENABLED:
        return _serve_deterministic(
            "deterministic_fallback", "Deterministic fallback",
            "Local LLM is disabled by dashboard configuration.",
            llm_attempted=False, fallback_used=True)

    meta["llm_attempted"] = True
    status = check_local_llm_status(model_name, endpoint)
    meta["llm_status"] = status["status"]

    # Case 3 — Ollama endpoint not reachable
    if status["status"] == "endpoint_unreachable" or not status["ollama_reachable"]:
        return _serve_deterministic(
            "deterministic_fallback", "Deterministic fallback",
            status["message"], llm_available=False, fallback_used=True)

    # Case 4 — reachable but configured model missing
    if not status["configured_model_available"]:
        return _serve_deterministic(
            "deterministic_fallback", "Deterministic fallback",
            status["message"], llm_available=False, fallback_used=True)

    # Model available — attempt generation
    prompt = build_grounded_llm_prompt(evidence_packet, note_type)
    text, gen_err = call_local_llm_diag(prompt, model_name, endpoint)
    if text is None:
        return _serve_deterministic(
            "deterministic_fallback", "Deterministic fallback",
            gen_err or "Local LLM generation failed.",
            llm_available=True, fallback_used=True)

    ok, issues = validate_handover_note(text, evidence_packet)
    if ok:
        # Case 6 — LLM succeeded and passed validation
        meta.update(final_note_source="local_llm", final_note_source_label="Local LLM",
                    llm_available=True, llm_validation_passed=True, fallback_used=False,
                    fallback_reason=("The local LLM generated the note and the "
                                     "output passed evidence-grounding and safety "
                                     "validation."))
        return text, "local LLM", [], meta

    # Case 5 — LLM produced output but validation rejected it -> serve deterministic
    note = _deterministic()
    meta.update(final_note_source="fallback_after_rejected_llm",
                final_note_source_label="Fallback after rejected LLM output",
                llm_available=True, llm_validation_passed=False, fallback_used=True,
                validation_message=("; ".join(issues) if issues
                                    else "local LLM output rejected by validation"),
                fallback_reason=("Local LLM output failed validation, so the "
                                 "deterministic evidence-grounded fallback note "
                                 "was served."))
    return note, "guardrail fallback", issues, meta


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(APP_CSS, unsafe_allow_html=True)

# Replay-period context is read straight from the already-loaded early_warning
# frame (display only; no analytics recomputed here).
_period_txt = ""
if (early_warning is not None and "timestamp" in early_warning.columns
        and len(early_warning)):
    try:
        _p0 = early_warning["timestamp"].min()
        _p1 = early_warning["timestamp"].max()
        _period_txt = f"{_p0:%d %b %Y} – {_p1:%d %b %Y}"
    except Exception:
        _period_txt = ""

_hero_meta = "Held-out 2024 test-period replay"
if _period_txt:
    _hero_meta += f" · {_period_txt}"
if HE_THRESHOLD_W:
    _hero_meta += f" · operational threshold {HE_THRESHOLD_W:,.0f} W"

st.markdown(
    '<div class="spark-hero">'
    '<h1>SPARK Energy Operations Co-Pilot</h1>'
    '<div class="sub">Next-60-minute energy-alert review and equipment '
    'investigation for the SPARK multi-machine plant.</div>'
    '<span class="spark-badge spark-badge--replay">Held-out 2024 replay</span>'
    '<span class="spark-badge spark-badge--readonly">Read-only · not plant '
    'control</span>'
    '<span class="spark-badge spark-badge--ok">Association-based review</span>'
    f'<div class="meta">{_esc(_hero_meta)}</div>'
    '</div>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.header("Operations controls")
st.sidebar.caption(
    "Select a replay case and choose how readily alerts are raised."
)

st.sidebar.subheader("Alert mode")
SENSITIVITY_PRESETS = {
    "Standard": (0.10, 0.30),
    "More sensitive": (0.05, 0.20),
    "Less sensitive": (0.20, 0.50),
}
def _preset_label(name):
    """Operational label for each alert mode (internal keys unchanged)."""
    return {
        "Standard": "Standard — balanced review",
        "More sensitive": "Sensitive — catches more events",
        "Less sensitive": "Conservative — fewer alerts",
        "Custom": "Custom",
    }.get(name, name)


sensitivity = st.sidebar.selectbox(
    "Alert mode",
    ["Standard", "More sensitive", "Less sensitive", "Custom"],
    index=0,
    format_func=_preset_label,
    label_visibility="collapsed",
    help="How readily an alert is raised. See 'Show alert-mode evidence' "
         "below for the measured behaviour.",
)
if sensitivity == "Custom":
    watch_thr = st.sidebar.slider(
        "Watch setting", 0.01, 0.50, 0.10, 0.01,
        help="Risk value at or above which the alert becomes Watch.",
    )
    act_thr = st.sidebar.slider(
        "Action setting", 0.05, 0.95, 0.30, 0.01,
        help="Risk value at or above which the alert becomes Action.",
    )
    if act_thr <= watch_thr:
        st.sidebar.warning("Action setting should exceed the Watch setting; "
                           "Action takes precedence where they overlap.")
else:
    watch_thr, act_thr = SENSITIVITY_PRESETS[sensitivity]

# Compact current-setting summary (always visible, plain-language).
_mode_behaviour = {
    "Standard": "balanced review mode",
    "More sensitive": "earlier, more sensitive alerts",
    "Less sensitive": "fewer, higher-confidence alerts",
    "Custom": "custom settings",
}.get(sensitivity, "custom settings")
st.sidebar.markdown('<div class="spark-sec">Current setting</div>',
                    unsafe_allow_html=True)
st.sidebar.markdown(
    '<div class="spark-annot">'
    f'<b>Action: {act_thr:.0%}</b> &nbsp;|&nbsp; <b>Watch: {watch_thr:.0%}</b>'
    f'<br>{_esc(_mode_behaviour)}</div>',
    unsafe_allow_html=True,
)
st.sidebar.caption("Lower Action settings raise alerts earlier but create "
                   "more false alarms.")

# Detailed, dynamically computed behaviour lives in an expander. This reuses
# the FIX-1 threshold_consequences calculation unchanged; only the wording
# location moved off the always-visible panel.
with st.sidebar.expander("Show alert-mode evidence"):
    def _cons_bullets(label, thr):
        _c = threshold_consequences(float(thr))
        if _c is None:
            st.markdown(f"- {label} {thr:.0%}: evidence unavailable "
                        "(replay not loaded).")
            return
        if _c["recall"] is not None:
            st.markdown(f"- {label} {thr:.0%} catches "
                        f"{_c['recall']:.0%} of real peaks")
        if _c["precision"] is not None:
            st.markdown(f"- Around {_c['precision']:.0%} of {label} alerts "
                        "are true peaks")
        st.markdown(f"- Alerts occur in {_c['alert_rate']:.1%} of minutes")
    _cons_bullets("Action", act_thr)
    _cons_bullets("Watch", watch_thr)
    _rs_pos = (((run_summary or {}).get("early_warning", {})
                .get("pos_rate") or {}).get("test"))
    if _rs_pos is not None:
        st.caption(f"High-energy periods are rare — about {_rs_pos:.1%} of "
                   "minutes in the held-out 2024 replay. Full model metrics "
                   "are in the Technical Audit tab.")
    st.caption("Changes only the alert label, not the replay risk value.")

st.sidebar.subheader("Replay case")
selected_ts = None
selected_prob = None
selected_actual = None

if early_warning is not None and {"timestamp", "peak_prob_next60"}.issubset(early_warning.columns):
    ew = early_warning
    has_actual = "actual_peak" in ew.columns

    mode_options = []
    if has_actual and (ew["actual_peak"] == 1).any():
        mode_options.append("Confirmed high-energy case")
    mode_options.append("Highest alert case")
    if has_actual and (ew["actual_peak"] == 0).any():
        mode_options.append("False alarm review case")
    mode_options.append("Choose manually")

    # Defaults to "Confirmed high-energy case" when confirmed cases exist,
    # otherwise to "Highest alert case" (first list entry either way).
    _CASE_LABELS = {
        "Confirmed high-energy case": "Confirmed high-energy event",
        "Highest alert case": "Highest-risk replay",
        "False alarm review case": "False-alert review",
        "Choose manually": "Manual timestamp",
    }
    mode = st.sidebar.radio("Replay case", mode_options, index=0,
                            format_func=lambda m: _CASE_LABELS.get(m, m),
                            label_visibility="collapsed")

    if mode == "Highest alert case":
        row = ew.loc[ew["peak_prob_next60"].idxmax()]
    elif mode == "Confirmed high-energy case":
        sub = ew[ew["actual_peak"] == 1]
        row = sub.loc[sub["peak_prob_next60"].idxmax()]
    elif mode == "False alarm review case":
        sub = ew[ew["actual_peak"] == 0]
        row = sub.loc[sub["peak_prob_next60"].idxmax()]
    else:
        dates = ew["timestamp"].dt.date.unique()
        sel_date = st.sidebar.selectbox("Date (2024 test period)", dates,
                                        index=len(dates) // 2)
        day_rows = ew[ew["timestamp"].dt.date == sel_date]
        times = day_rows["timestamp"].dt.strftime("%H:%M").tolist()
        sel_time = st.sidebar.selectbox("Time (UTC)", times,
                                        index=len(times) // 2)
        row = day_rows.iloc[times.index(sel_time)]

    selected_ts = row["timestamp"]
    selected_prob = float(row["peak_prob_next60"])
    selected_actual = int(row["actual_peak"]) if has_actual else None

    # Compact selected-case summary
    _label = classify_warning_state(selected_prob, watch_thr, act_thr)
    if selected_actual == 1:
        _outcome = "high-energy period followed"
    elif selected_actual == 0:
        _outcome = "no high-energy period followed"
    else:
        _outcome = "not available"
    st.sidebar.markdown('<div class="spark-sec">Selected timestamp</div>',
                        unsafe_allow_html=True)
    st.sidebar.markdown(
        '<div class="spark-annot">'
        f'<b>{selected_ts.strftime("%Y-%m-%d %H:%M UTC")}</b><br>'
        f'Next-60-min risk: <b>{_esc(_fmt_prob(selected_prob))}</b><br>'
        f'Replay outcome: {_esc(_outcome)}<br>'
        f'Alert label: {state_badge(_label)}'
        '</div>',
        unsafe_allow_html=True,
    )
else:
    st.sidebar.warning("Early-warning replay file not found — case "
                       "selection unavailable.")

st.sidebar.caption(
    "Wording policy: equipment findings are associations with high-energy "
    "periods and candidates for engineering investigation. No causal claims."
)

# Shared derived state
warning_state = classify_warning_state(selected_prob, watch_thr, act_thr)
state_color, state_advice = STATE_INFO[warning_state]

# Short limitation notes are always shown in the main tabs; detailed
# limitations live in Technical Audit.
show_limitations = True

# Defaults for controls that now live inside tabs (overridden there).
use_local_llm = USE_LOCAL_LLM
reduction_pct = 10

priority_table = build_machine_priority_table(triangulation, power_share)
if priority_table is not None:
    review_rows = priority_table[priority_table["priority"] != "Not prioritised"]
else:
    review_rows = None

top_equipment = []
if review_rows is not None:
    for _, r in review_rows.head(6).iterrows():
        top_equipment.append({
            "name": r["machine"],
            "priority": r["priority"],
            "evidence_strength": evidence_strength_label(r["evidence_count"]),
            "checks": suggested_checks_for(r["machine"]),
        })

recent_load = None
if (forecast_h30 is not None and selected_ts is not None
        and {"timestamp", "actual"}.issubset(forecast_h30.columns)):
    exact = forecast_h30[forecast_h30["timestamp"] == selected_ts]
    if len(exact):
        recent_load = float(exact["actual"].iloc[0])

# Risk trend over the 30 minutes before the event (for interpretation line)
trend_delta = None
if early_warning is not None and selected_ts is not None:
    prev = early_warning[
        (early_warning["timestamp"] >= selected_ts - pd.Timedelta(minutes=30))
        & (early_warning["timestamp"] < selected_ts)
    ]["peak_prob_next60"]
    if len(prev):
        trend_delta = selected_prob - float(prev.mean())

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
(tab_ops, tab_alert, tab_equipment, tab_whatif,
 tab_handover, tab_audit) = st.tabs([
    "Operations Overview",
    "Alert Review",
    "Equipment Review",
    "What-if Review",
    "Engineer Handover Note",
    "Technical Audit",
])

# ===========================================================================
# TAB 1 — Operations Overview
# ===========================================================================
with tab_ops:
    section_header(
        "Operations Overview",
        "Current state of the selected replay case — what is happening, how "
        "serious it is, and what to review first.")

    _state_kind = {"Normal": "normal", "Watch": "watch",
                   "Action": "action"}.get(warning_state, "accent")
    _ACTION_SHORT = {
        "Normal": "Routine monitoring",
        "Watch": "Review load & equipment",
        "Action": "Prioritise review",
        "Unavailable": "n/a",
    }
    _ACTION_FULL = {
        "Normal": "Continue routine monitoring. No immediate action required.",
        "Watch": "Review the recent load trend and the flagged equipment below.",
        "Action": "Prioritise engineering review of the flagged equipment "
                  "below. No automatic machine control.",
        "Unavailable": "Risk value unavailable for this timestamp.",
    }
    if top_equipment:
        _te_val = top_equipment[0]["name"]
        _te_sub = f"Priority: {top_equipment[0]['priority']}"
    else:
        _te_val, _te_sub = "n/a", "ranking file not loaded"
    # Short plain-language reason the top item is on the review queue.
    _top_reason = None
    if review_rows is not None and len(review_rows):
        _rz = why_flagged(review_rows.iloc[0])
        _top_reason = _rz[0] if _rz else None
    _ts_short = (selected_ts.strftime("%d %b %Y · %H:%M UTC")
                 if selected_ts is not None else "n/a")

    # Evidence Readiness Score (read-only, from NB06 §15 output). Match the
    # current alert state; fall back to the highest-readiness row as a
    # representative for flagged events. None -> graceful message below.
    _ers_row = None
    if evidence_readiness is not None and len(evidence_readiness):
        _m = evidence_readiness[
            evidence_readiness.get("alert_state").astype(str) == warning_state]
        _ers_row = (_m.iloc[0] if len(_m)
                    else evidence_readiness.sort_values(
                        "evidence_readiness_score", ascending=False).iloc[0]).to_dict()
    _ers_cards = []
    if _ers_row is not None:
        _sc = float(_ers_row["evidence_readiness_score"])
        _lab = str(_ers_row["evidence_readiness_label"])
        _short = ("High readiness" if _sc >= 80 else "Moderate readiness"
                  if _sc >= 60 else "Low readiness" if _sc >= 40
                  else "Insufficient evidence")
        _ek = ("normal" if _sc >= 80 else "watch" if _sc >= 60 else "action")
        _ers_cards = [metric_card("Evidence readiness", f"{_sc:.0f}/100",
                                  sub=_short + " for engineering review", kind=_ek)]

    # Compact selected-event summary strip (structure before the metric cards).
    if selected_actual == 1:
        _outcome_s = "high-energy period followed"
    elif selected_actual == 0:
        _outcome_s = "no high-energy period followed"
    else:
        _outcome_s = "not available"
    _ers_s = (f"{float(_ers_row['evidence_readiness_score']):.0f}/100"
              if _ers_row is not None else "n/a")
    st.markdown(
        '<div class="summary-strip">'
        f'<div class="cell"><div class="cl">Selected timestamp</div>'
        f'<div class="cv">{_esc(_ts_short)}</div></div>'
        f'<div class="cell"><div class="cl">Alert state</div>'
        f'<div class="cv">{state_badge(warning_state)}</div></div>'
        f'<div class="cell"><div class="cl">Risk · next 60 min</div>'
        f'<div class="cv">{_esc(_fmt_prob(selected_prob))}</div></div>'
        f'<div class="cell"><div class="cl">Replay outcome</div>'
        f'<div class="cv">{_esc(_outcome_s)}</div></div>'
        f'<div class="cell"><div class="cl">Evidence readiness</div>'
        f'<div class="cv">{_esc(_ers_s)}</div></div>'
        '</div>', unsafe_allow_html=True)

    render_metric_grid([
        metric_card("Current state", warning_state, sub=_ts_short,
                    kind=_state_kind),
        metric_card("Risk · next 60 min", _fmt_prob(selected_prob),
                    sub="chance of a high-energy period", kind="accent"),
        metric_card("Immediate action", _ACTION_SHORT.get(warning_state, "n/a"),
                    sub=f"alert mode: Watch {watch_thr:.0%} / Action "
                        f"{act_thr:.0%}", kind=_state_kind),
        metric_card("Recent load",
                    f"{recent_load:,.0f} W" if recent_load is not None else "n/a",
                    sub="latest observed total", kind="accent"),
        metric_card("High-energy threshold",
                    f"{HE_THRESHOLD_W:,.0f} W" if HE_THRESHOLD_W else "n/a",
                    sub="operational definition", kind="accent"),
    ] + _ers_cards)

    # Priority review candidate in a dedicated wide card (avoids ugly wrapping
    # of long machine names in the metric grid).
    if top_equipment:
        _pri = top_equipment[0]["priority"]
        _pbk = {"High": "readiness-low", "Medium": "readiness-moderate",
                "Low": "badge-neutral"}.get(_pri, "badge-neutral")
        st.markdown(
            '<div class="priority-card">'
            '<div class="pc-lab">Priority review candidate</div>'
            f'<div class="machine-name">{_esc(_te_val)}</div>'
            f'<div class="pc-txt"><b>Priority:</b> '
            f'<span class="status-badge {_pbk}">{_esc(_pri)}</span></div>'
            '<div class="pc-txt" style="margin-top:6px"><b>Evidence:</b> '
            'supported by convergent driver-triangulation, SHAP / high-energy '
            'correlation, and the recommendation evidence trace.</div>'
            '<div class="pc-bound">Boundary: review priority only — '
            'association-based evidence, not confirmed causality. Human-in-the-'
            'loop validation required.</div>'
            '</div>', unsafe_allow_html=True)
    else:
        st.info("Equipment ranking file not found — priority candidate "
                "unavailable.")

    st.markdown(
        f'<div class="spark-banner" style="border-left:4px solid {state_color}">'
        f'<span class="dot" style="color:{state_color}">&#9679; {_esc(warning_state)}'
        f'</span> &nbsp;<b>Immediate action:</b> '
        f'{_esc(_ACTION_FULL.get(warning_state, state_advice))}</div>',
        unsafe_allow_html=True,
    )
    if _top_reason:
        st.markdown(
            '<div class="spark-annot" style="margin-top:6px">'
            f'<b>Why flagged:</b> {_esc(_top_reason)}</div>',
            unsafe_allow_html=True,
        )
    if _ers_row is not None:
        readiness_card(
            f"{float(_ers_row['evidence_readiness_score']):.0f}",
            str(_ers_row["evidence_readiness_label"]),
            "The available risk, uncertainty, machine-evidence and guardrail "
            "outputs are sufficient to support engineering review.",
            "not diagnostic confidence, not confirmed causality, and not a "
            "machine-fault probability. Human-in-the-loop validation required.",
            kind=_state_kind)
    else:
        st.info("Evidence readiness output not found. Run NB06 Section 15 to "
                "generate this transparency layer.")
    if selected_ts is not None:
        st.caption(f"Selected case: "
                   f"{selected_ts.strftime('%Y-%m-%d %H:%M UTC')}.")
        if selected_actual == 1:
            st.caption("Review note: A high-energy period followed within "
                       "the replay window.")
        elif selected_actual == 0 and warning_state in ("Watch", "Action"):
            st.caption("Review note: A high-alert case where no high-energy "
                       "period followed — useful for reviewing how the "
                       "current alert mode behaves.")
        elif selected_actual is None:
            st.caption("Review note: Replay outcome is not available in the "
                       "loaded outputs.")

    st.divider()
    st.subheader("Alert status guide")
    st.table(pd.DataFrame([
        {"Status": "Normal",
         "Meaning": "Risk is below the Watch threshold.",
         "Suggested response": "Continue routine monitoring."},
        {"Status": "Watch",
         "Meaning": "Risk has crossed the early-review threshold.",
         "Suggested response": "Review recent load trend and flagged "
                               "equipment."},
        {"Status": "Action",
         "Meaning": "Risk has crossed the priority-review threshold.",
         "Suggested response": "Prioritise engineering review. No automatic "
                               "machine control."},
    ]))
    st.caption(
        "Normal, Watch and Action are dashboard review labels. They do not "
        "control machines and do not prove equipment causation."
    )

    st.divider()
    st.subheader("Equipment to review")
    if top_equipment:
        cols = st.columns(3)
        for i, e in enumerate(top_equipment[:3]):
            with cols[i]:
                with st.container(border=True):
                    st.markdown(f"**{e['name']}**")
                    st.markdown(f"Investigation priority: **{e['priority']}**")
                    st.caption(e["checks"][0])
    else:
        st.warning("Equipment ranking file not found — review list unavailable.")

    if show_limitations:
        st.caption(
            "Equipment items are associated with high-energy periods and are "
            "candidates for engineering investigation — not confirmed causes."
        )

# ===========================================================================
# TAB 2 — Alert Review
# ===========================================================================
with tab_alert:
    section_header("Alert Review — held-out 2024 replay",
                   "Why the event was flagged, the risk timeline and the "
                   "load forecast around the selected replay case.")

    if selected_ts is None:
        st.warning("Early-warning replay file unavailable — no events to review.")
    else:
        st.markdown(
            f"**{simple_interpretation(selected_prob, watch_thr, act_thr, trend_delta)}**"
        )
        st.caption(
            f"Event {selected_ts.strftime('%Y-%m-%d %H:%M UTC')} · "
            f"next-60-min risk {_fmt_prob(selected_prob)} · alert state "
            f"{warning_state}."
        )
        # Operational note on how the current alert mode behaves (same FIX-1
        # threshold_consequences calculation, operational wording).
        st.markdown('<div class="spark-annot"><b>How this alert mode behaves:</b> '
                    + _esc(consequence_line("Action", act_thr)) + '</div>',
                    unsafe_allow_html=True)

        with st.expander("Why is this event flagged?"):
            st.markdown(
                "This replay case is flagged because the calibrated early-warning "
                "layer estimated elevated high-energy risk within the review "
                "horizon. The Evidence Readiness Score summarises whether the "
                "available risk signal, uncertainty output, machine-evidence and "
                "validation checks are sufficient to support engineering review."
            )
            _outcome_txt = ("a high-energy period followed within 60 minutes"
                            if selected_actual == 1 else
                            "no high-energy period followed within 60 minutes"
                            if selected_actual == 0 else "not available")
            st.markdown(
                f"- **Alert state:** {warning_state}\n"
                f"- **Risk · next 60 min:** {_fmt_prob(selected_prob)}\n"
                f"- **Operational threshold:** "
                f"{f'{HE_THRESHOLD_W:,.0f} W' if HE_THRESHOLD_W else 'n/a'}\n"
                f"- **Recent load:** "
                f"{f'{recent_load:,.0f} W' if recent_load is not None else 'n/a'}\n"
                f"- **Evidence readiness:** "
                + (f"{float(_ers_row['evidence_readiness_score']):.0f}/100 "
                   f"({_ers_row['evidence_readiness_label']})"
                   if _ers_row is not None else "not available (run NB06 Section 15)")
                + f"\n- **Actual replay outcome:** {_outcome_txt}"
            )
            st.caption(
                "**Boundary:** this is an alert for review, not an automatic "
                "diagnosis or control decision. Association-based evidence; "
                "human-in-the-loop validation required."
            )

        window = pd.Timedelta(hours=3)
        ew_win = early_warning[
            (early_warning["timestamp"] >= selected_ts - window)
            & (early_warning["timestamp"] <= selected_ts + window)
        ]
        if len(ew_win):
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=ew_win["timestamp"], y=ew_win["peak_prob_next60"],
                mode="lines", name="Next-60-min risk",
                line=dict(color=C_LINE, width=2),
            ))
            if "actual_peak" in ew_win.columns:
                he_pts = ew_win[ew_win["actual_peak"] == 1]
                if len(he_pts):
                    fig.add_trace(go.Scatter(
                        x=he_pts["timestamp"], y=he_pts["peak_prob_next60"],
                        mode="markers",
                        name="High-energy period followed (replay)",
                        marker=dict(color=C_ACTION, size=6, symbol="x"),
                    ))
            fig.add_hline(y=watch_thr, line_dash="dash", line_color=C_WATCH,
                          annotation_text=f"Watch {watch_thr:.0%}")
            fig.add_hline(y=act_thr, line_dash="dash", line_color=C_ACTION,
                          annotation_text=f"Action {act_thr:.0%}")
            fig.add_vline(x=selected_ts, line_dash="dot", line_color=C_TEXT)
            fig.update_layout(
                title="Risk timeline (±3 h around selected event)",
                yaxis_title="Risk (next 60 min)", xaxis_title="Time (UTC)",
                height=380, margin=dict(t=50),
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, width="stretch")

        if forecast_h30 is not None and {"timestamp", "actual", "forecast",
                                         "lower", "upper"}.issubset(forecast_h30.columns):
            fc_win = forecast_h30[
                (forecast_h30["timestamp"] >= selected_ts - window)
                & (forecast_h30["timestamp"] <= selected_ts + window)
            ]
            if len(fc_win):
                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(
                    x=fc_win["timestamp"], y=fc_win["upper"],
                    mode="lines", line=dict(width=0), showlegend=False,
                    hoverinfo="skip",
                ))
                fig2.add_trace(go.Scatter(
                    x=fc_win["timestamp"], y=fc_win["lower"],
                    mode="lines", line=dict(width=0), fill="tonexty",
                    fillcolor=C_BAND, name="Expected range (90%)",
                ))
                fig2.add_trace(go.Scatter(
                    x=fc_win["timestamp"], y=fc_win["actual"],
                    mode="lines", name="Actual load",
                    line=dict(color=C_TEXT, width=2),
                ))
                fig2.add_trace(go.Scatter(
                    x=fc_win["timestamp"], y=fc_win["forecast"],
                    mode="lines", name="Load forecast (30 min)",
                    line=dict(color=C_LINE, width=2, dash="dash"),
                ))
                if HE_THRESHOLD_W:
                    fig2.add_hline(y=HE_THRESHOLD_W, line_dash="dash",
                                   line_color=C_ACTION,
                                   annotation_text="Operational threshold")
                fig2.add_vline(x=selected_ts, line_dash="dot",
                               line_color=C_TEXT)
                fig2.update_layout(
                    title="Load forecast around selected event",
                    yaxis_title="Power (W)", xaxis_title="Time (UTC)",
                    height=400, margin=dict(t=50),
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig2, width="stretch")
            else:
                st.info("Load forecast values unavailable around this "
                        "timestamp; showing risk timeline only.")
        else:
            st.info("Load forecast values unavailable; showing risk "
                    "timeline only.")

        if show_limitations:
            st.caption(
                "Replay of held-out 2024 outputs. Alert labels depend on the "
                "alert sensitivity chosen in the sidebar."
            )

# ===========================================================================
# TAB 3 — Equipment Review
# ===========================================================================
with tab_equipment:
    section_header("Equipment Review",
                   "Ranked candidates associated with high-energy periods, "
                   "each with its evidence, suggested checks and limitation.")
    st.markdown(
        '<span class="spark-badge" style="background:#eef2f6;color:#3d5a80;'
        'border-color:#cdd7e2">Association-based</span>'
        '<span class="spark-badge" style="background:#fbf4e3;color:#8a6608;'
        'border-color:#e6d3a3">Engineering validation required</span>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Ranked by combined evidence strength. Items are associated with "
        "high-energy periods — candidates for engineering investigation, "
        "not confirmed causes."
    )

    if review_rows is None:
        st.warning("Equipment ranking file not found — review unavailable.")
    else:
        _all = review_rows.reset_index(drop=True)
        # Optional display-only filters (do NOT change ranking or evidence).
        _fc1, _fc2 = st.columns([1, 1])
        with _fc1:
            _pf = st.selectbox("Show priority", ["All", "High", "Medium", "Low"],
                               index=0, key="equip_prio_filter")
        with _fc2:
            _maxn = min(len(_all), 6)
            _topn = st.slider("Show top N candidates", 1, max(_maxn, 1),
                              min(6, max(_maxn, 1)), key="equip_topn")
        _view = _all if _pf == "All" else _all[_all["priority"].astype(str) == _pf]
        _view = _view.head(_topn)

        # Top summary strip
        _top_name = str(_all.iloc[0]["machine"]) if len(_all) else "n/a"
        st.markdown(
            '<div class="equip-summary">'
            f'<div class="cell"><div class="cl">Top candidate</div>'
            f'<div class="cv">{_esc(_top_name)}</div></div>'
            f'<div class="cell"><div class="cl">Candidates shown</div>'
            f'<div class="cv">{len(_view)} of {len(_all)}</div></div>'
            '<div class="cell"><div class="cl">Evidence type</div>'
            '<div class="cv">Association-based</div></div>'
            '<div class="cell"><div class="cl">Validation</div>'
            '<div class="cv">Engineering review required</div></div>'
            '</div>', unsafe_allow_html=True)

        def _prio_class(pr):
            return {"High": "prio-high", "Medium": "prio-medium",
                    "Low": "prio-low"}.get(str(pr), "prio-medium")
        def _prio_badge(pr):
            k = {"High": "priority-high", "Medium": "priority-medium",
                 "Low": "priority-low"}.get(str(pr), "priority-medium")
            return f'<span class="status-badge {k}">{_esc(pr)} priority</span>'
        def _ev_badges(ec):
            lab = evidence_strength_label(ec)             # e.g. "Strong (4 of 4 criteria)"
            word = lab.split(" ")[0]
            k = {"Strong": "evidence-strong", "Moderate": "evidence-moderate"}.get(
                word, "evidence-weak")
            n = int(ec) if pd.notna(ec) else 0
            return (f'<span class="status-badge {k}">{_esc(word)} evidence</span>'
                    f'<span class="status-badge badge-neutral">{n}/4 criteria</span>')
        def _pills(r):
            out = []
            if pd.notna(r.get("shap_rank")):
                out.append(f'Model evidence · SHAP #{int(r["shap_rank"])}')
            if pd.notna(r.get("he_corr_r")) and float(r["he_corr_r"]) > 0.05:
                out.append(f'HE association · r={float(r["he_corr_r"]):.2f}')
            if pd.notna(r.get("attribution_flag")):
                out.append(f'Power-share · {_esc(str(r["attribution_flag"]))}')
            cat = r.get("final_driver_category")
            if pd.notna(cat) and str(cat).strip():
                out.append(_esc(str(cat)))
            out.append("Review checklist")
            return "".join(f'<span class="evi-pill">{_esc(x)}</span>' for x in out)

        _cards = []
        for i, (_, r) in enumerate(_view.iterrows(), 1):
            _why = "".join(f"<li>{_esc(x)}</li>" for x in why_flagged(r))
            _chk = "".join(f"<li>{_esc(x)}</li>" for x in suggested_checks_for(r["machine"]))
            # recommendation trace (evidence basis / why / boundary) if available
            _rec_html = ""
            if rec_trace is not None and "machine" in rec_trace.columns:
                _mm = rec_trace[rec_trace["machine"].astype(str) == str(r["machine"])]
                if len(_mm):
                    _tr = _mm.iloc[0]
                    _rec_html = (
                        '<div class="why-lab">Recommendation trace</div>'
                        '<div class="why-panel">'
                        f'<div style="font-size:.81rem;color:#1f2937;line-height:1.45">'
                        f'<b>Evidence basis:</b> {_esc(str(_tr.get("evidence_used","")))}<br>'
                        f'<b>Why recommended:</b> {_esc(str(_tr.get("why_recommended","")))}'
                        '</div></div>')
            _boundary = (str(_mm.iloc[0].get("limitation")) if (rec_trace is not None
                         and "machine" in rec_trace.columns
                         and len(rec_trace[rec_trace["machine"].astype(str) == str(r["machine"])]))
                         else EQUIPMENT_LIMITATION)
            _cards.append(
                f'<div class="equip-card {_prio_class(r["priority"])}">'
                '<div class="equip-head">'
                f'<span class="equip-rank">#{i}</span>'
                f'<span class="equip-name">{_esc(r["machine"])}</span>'
                '<div class="equip-badges">'
                f'{_prio_badge(r["priority"])}{_ev_badges(r.get("evidence_count"))}'
                '</div></div>'
                f'<div class="evi-pills">{_pills(r)}</div>'
                '<div class="equip-body">'
                '<div class="why-lab">Why this equipment is recommended</div>'
                f'<div class="why-panel"><ul>{_why}</ul></div>'
                f'{_rec_html}'
                '<div class="checks-box"><div class="ct">Suggested first checks '
                '(rule-based)</div><ul>' + _chk + '</ul></div>'
                f'<div class="equip-bound"><b>Boundary:</b> {_esc(_boundary)}</div>'
                '</div></div>')
        st.markdown('<div class="equipment-grid">' + "".join(_cards) + "</div>",
                    unsafe_allow_html=True)
        if rec_trace is None:
            st.caption("Detailed recommendation trace not available; showing "
                       "driver-evidence summary.")
        st.caption(
            "Equipment with no supporting evidence criteria and weak or "
            "negative association is intentionally not listed. Suggested checks "
            "are rule-based prompts linked to equipment type; association-based "
            "evidence, not confirmed causality — engineering validation required."
        )
# ===========================================================================
# TAB 4 — What-if Review
# ===========================================================================
with tab_whatif:
    section_header("What-if Review",
                   "Planning-estimate only — an approximate observed-load "
                   "change under an assumed adjustment. Not a causal effect.")
    st.markdown(
        '<span class="spark-badge" style="background:#eef2f6;color:#3d5a80;'
        'border-color:#cdd7e2">Planning estimate</span>'
        '<span class="spark-badge" style="background:#eef2f6;color:#8a3a3a;'
        'border-color:#e2c3c3">Not a causal intervention</span>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Estimated observed-load change under an assumed adjustment. "
        "Planning estimate only — engineering validation required. This does "
        "not state that adjusting equipment will prevent high-energy periods."
    )
    reduction_pct = st.slider(
        "Planning adjustment (%)", 0, 20, 10, 1,
        help="Assumed observed-load adjustment for the selected equipment. "
             "Planning estimate only — not a causal intervention estimate.",
    )
    st.caption("This affects only the estimated observed-load change shown "
               "in this tab.")
    st.markdown(
        '<div class="spark-annot"><b>Boundary:</b> planning estimate only; '
        'not a causal effect and not a guaranteed saving. The equipment is '
        'prioritised by machine-level evidence, and the what-if figure is a '
        'planning calculation from 2024 mean observed power. Engineering '
        'validation is required before any action.</div>',
        unsafe_allow_html=True,
    )

    mean_power_available = (
        power_share is not None
        and {"machine", "mean_P_W"}.issubset(power_share.columns)
    )

    if not mean_power_available:
        st.info(
            "Equipment-level power values unavailable in dashboard outputs; "
            "re-export event-level equipment power from the pipeline if "
            "detailed what-if values are required."
        )
    else:
        ps = power_share.set_index("machine")
        candidate_pool = [e["name"] for e in top_equipment if e["name"] in ps.index]
        selected_machines = st.multiselect(
            "Equipment for the assumed adjustment",
            options=candidate_pool,
            default=candidate_pool[:2],
        )
        st.caption(
            f"Planning adjustment: {reduction_pct}%. Values use 2024 mean "
            "observed power per equipment item (approximate)."
        )

        rows = []
        for m in selected_machines:
            mean_w = float(ps.loc[m, "mean_P_W"])
            est = mean_w * reduction_pct / 100.0
            pct_thr = (est / HE_THRESHOLD_W * 100.0) if HE_THRESHOLD_W else np.nan
            rows.append({
                "Equipment": m,
                "Mean observed power 2024 (W)": round(mean_w, 1),
                "Assumed adjustment": f"-{reduction_pct}%",
                "Estimated observed-load change (W)": round(-est, 1),
                "Share of threshold": (f"{pct_thr:.2f}%"
                                       if not np.isnan(pct_thr) else "n/a"),
                "Note": "Planning estimate only; engineering validation required.",
            })
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            total = sum(-r["Estimated observed-load change (W)"] for r in rows)
            st.metric(
                "Combined estimated observed-load change",
                f"-{total:,.0f} W",
                help="Simple sum of per-item estimates; interactions between "
                     "equipment are not included.",
            )
        else:
            st.info("Select at least one equipment item above.")

        if show_limitations:
            st.caption(
                "Hypothetical calculation based on 2024 averages. Not a "
                "causal intervention estimate; does not account for process "
                "constraints, equipment interactions, or production "
                "requirements."
            )

# ===========================================================================
# TAB 5 — Engineer Handover Note
# ===========================================================================
with tab_handover:
    section_header("Engineer Handover Note",
                   "An evidence-grounded review note with full source and "
                   "validation transparency. Deterministic by default.")
    st.caption(
        "A deterministic, evidence-grounded note built from the ML evidence "
        "packet (early-warning risk, SHAP / driver-triangulation equipment "
        "ranking). This default path is a template, not AI-generated text. An "
        "optional local-LLM rewrite can be enabled below; when used, its output "
        "is validated before display and rejected to the deterministic note if "
        "it fails."
    )

    if selected_ts is None:
        st.info("Select an event in the sidebar to generate a handover note.")
    else:
        note_type = st.selectbox("Note type", NOTE_TYPES, index=0)
        use_local_llm = st.toggle(
            "Use local LLM for this note if available", value=USE_LOCAL_LLM,
            help="Optional. Uses a local Ollama instance constrained to the "
                 "structured evidence packet built from loaded outputs.",
        )
        st.caption(
            "Turning this on attempts a local LLM rewrite. If the LLM is "
            "unavailable or the output fails validation, the dashboard "
            "automatically serves the deterministic evidence-grounded fallback."
        )

        # ---- Local LLM Status (live diagnostic; only checked when toggle ON) ----
        selected_llm_model = LOCAL_LLM_MODEL
        if use_local_llm:
            _llm_status = check_local_llm_status(LOCAL_LLM_MODEL, OLLAMA_ENDPOINT)
            with st.container(border=True):
                st.markdown("**Local LLM status**")
                st.markdown(f"- Endpoint: `{_llm_status['endpoint']}`")
                st.markdown("- Endpoint reachable: "
                            + ("Yes" if _llm_status["ollama_reachable"] else "No"))
                if _llm_status["available_models"]:
                    _models = _llm_status["available_models"]
                    _default = (LOCAL_LLM_MODEL if LOCAL_LLM_MODEL in _models
                                else _models[0])
                    selected_llm_model = st.selectbox(
                        "Local LLM model", _models,
                        index=_models.index(_default),
                        help="Installed Ollama models detected at the endpoint.")
                else:
                    st.markdown(f"- Configured model: `{LOCAL_LLM_MODEL}`")
                _st = _llm_status["status"]
                if _st == "ready":
                    st.success("Ready — " + _llm_status["message"])
                elif _st == "disabled_by_config":
                    st.warning(_llm_status["message"])
                else:
                    st.warning("Reason: " + str(_llm_status["message"]))
                    if _st == "endpoint_unreachable":
                        st.caption("Fix: start Ollama with `ollama serve`.")
                    elif _st == "model_missing":
                        st.caption(f"Fix: run `ollama pull {LOCAL_LLM_MODEL}`.")
                st.caption("The deterministic evidence-grounded fallback is always "
                           "available and is served whenever the local LLM is not.")

        if st.button("Generate Engineer Handover Note", type="primary"):
            packet = build_llm_evidence_packet(
                ts=selected_ts.strftime("%Y-%m-%d %H:%M UTC"),
                prob=selected_prob,
                state=warning_state,
                actual=selected_actual,
                threshold_w=HE_THRESHOLD_W,
                recent_load=recent_load,
                equipment_rows=top_equipment,
                reduction_pct=reduction_pct,
                watch_thr=watch_thr,
                act_thr=act_thr,
            )
            with st.spinner("Preparing note..."):
                note_text, source, issues, note_meta = (
                    generate_handover_note_with_provenance(
                        note_type, packet, use_local_llm, selected_llm_model,
                        endpoint=OLLAMA_ENDPOINT,
                    )
                )
            st.session_state["handover_note"] = note_text
            st.session_state["handover_source"] = source
            st.session_state["handover_issues"] = issues
            st.session_state["handover_meta"] = note_meta
            st.session_state["handover_packet"] = packet
            st.session_state["handover_type"] = note_type

        if "handover_note" in st.session_state:
            src = st.session_state.get("handover_source", "n/a")
            if src == "guardrail fallback":
                st.warning(
                    "Guardrail fallback used — the local LLM output did not "
                    "pass validation and was replaced by the deterministic "
                    "note. Details in Technical Audit."
                )
            _src_colors = {
                "local LLM": (C_NORMAL, "#eef4ef"),
                "guardrail fallback": (C_WATCH, "#fbf4e3"),
                "deterministic fallback": (C_ACCENT, "#eef2f6"),
            }
            _sbg, _sfg = _src_colors.get(src, (C_ACCENT, "#eef2f6"))
            st.markdown('<div class="spark-note">'
                        + _esc(st.session_state["handover_note"])
                        + '</div>', unsafe_allow_html=True)
            st.markdown(
                '<div style="margin-top:8px">'
                '<span class="spark-sec" style="display:inline">Source</span> '
                f'<span class="spark-badge" style="background:{_sbg};'
                f'color:{_sfg};border-color:{_sbg}">{_esc(src)}</span> '
                '<span class="spark-badge" style="background:#eef2f6;'
                'color:#3f7d5c;border-color:#cdd7e2">Validated · '
                'numeric-grounded</span></div>',
                unsafe_allow_html=True,
            )
            st.caption(
                "The note is generated only from structured evidence "
                "already produced by the notebooks."
            )

            # ---- Note Generation Source (provenance transparency) ----
            _meta = st.session_state.get("handover_meta") or {}
            _yn = lambda b: ("Yes" if b else "No") if isinstance(b, bool) else "n/a"
            with st.container(border=True):
                st.markdown("**Note Generation Source**")
                _gen = _meta.get("final_note_source_label", src)
                _gk = {"local_llm": (C_NORMAL, "#eef4ef"),
                       "fallback_after_rejected_llm": (C_WATCH, "#fbf4e3"),
                       "deterministic_fallback": (C_ACCENT, "#eef2f6")}
                _gbg, _gfg = _gk.get(_meta.get("final_note_source"),
                                     (C_ACCENT, "#eef2f6"))
                st.markdown(
                    'Generated by: '
                    f'<span class="spark-badge" style="background:{_gbg};'
                    f'color:{_gfg};border-color:{_gbg}">{_esc(_gen)}</span>',
                    unsafe_allow_html=True)
                _vlab = "Passed" if _meta.get("validation_status") == "passed" else "n/a"
                st.markdown(
                    f"- **Local LLM requested:** {_yn(_meta.get('llm_requested'))}\n"
                    f"- **Local LLM attempted:** {_yn(_meta.get('llm_attempted'))}\n"
                    f"- **Validation status (served note):** {_vlab}\n"
                    f"- **Fallback used:** {_yn(_meta.get('fallback_used'))}\n"
                    f"- **Evidence packet used:** {_yn(_meta.get('evidence_packet_used'))}"
                )
                if _meta.get("final_note_source") == "fallback_after_rejected_llm":
                    st.markdown(f"- **LLM validation:** Failed")
                    if _meta.get("validation_message"):
                        st.markdown("- **Rejected issue:** "
                                    f"{_esc(str(_meta['validation_message']))}")
                if _meta.get("fallback_reason"):
                    st.markdown(f"**Reason:** {_esc(_meta['fallback_reason'])}")
                st.caption(
                    "Boundary: this note supports human-in-the-loop engineering "
                    "review only. It is evidence-grounded and constrained to the "
                    "evidence packet — not automatic diagnosis, not confirmed "
                    "causality, and not plant control. An unvalidated local LLM "
                    "note is never shown as the final note."
                )

            with st.expander("Evidence and Safety Trace", expanded=True):
                st.markdown(f"- **Note source:** {src}")
                st.markdown("- **Evidence packet status:** "
                            + ("loaded" if evidence_packet is not None
                               else "not found"))
                _vpass = None
                if summary_validation is not None and len(summary_validation):
                    _vpass = all(str(v).strip().lower() == "true"
                                 for v in summary_validation.iloc[0].to_dict().values())
                st.markdown("- **Validation status:** "
                            + ("all guardrail checks pass" if _vpass
                               else "one or more checks did not pass" if _vpass is not None
                               else "validation output not found"))
                st.markdown("- **Numeric grounding:** every number in a generated "
                            "note must appear in the evidence packet, or the note "
                            "is rejected and the deterministic fallback served.")
                st.markdown("- **Restricted wording check:** generated wording is "
                            "scanned against the non-causal wording policy before "
                            "display.")
                if hall_eval is not None and len(hall_eval):
                    st.markdown(
                        "- **Guardrail summary:** the handover-note layer has been "
                        "evaluated using controlled error injection. Numeric "
                        "perturbations, fabricated numeric values, restricted "
                        "causal wording and structural omissions were detected in "
                        "the tested cases. Negative controls identify residual "
                        "risks such as slot-level numeric misuse, paraphrased "
                        "causal meaning and unsupported entity substitution."
                    )
                    try:
                        _cols = [c for c in ["injection_id", "class",
                                 "expected_detectable", "n_injected", "detected",
                                 "detection_rate"] if c in hall_eval.columns]
                        st.dataframe(hall_eval[_cols], width="stretch",
                                     hide_index=True)
                    except Exception:
                        pass
                else:
                    st.caption("Guardrail evaluation output not found "
                               "(hallucination_control_eval_2024.csv).")
                st.caption(
                    "**Boundary:** this evaluation does not prove all "
                    "hallucinations are impossible. It measures specific tested "
                    "guardrail behaviour and supports human-in-the-loop review. "
                    "The note is a draft; engineering validation required."
                )
            st.download_button(
                "Download note (.txt)",
                st.session_state["handover_note"],
                file_name=(
                    "handover_note_"
                    + selected_ts.strftime("%Y%m%d_%H%M") + ".txt"
                ),
                mime="text/plain",
            )
        else:
            st.info("Choose a note type and select Generate to produce a "
                    "handover note for the selected event.")

    if show_limitations:
        st.caption(
            "Notes are drafts for engineering review. They restate loaded "
            "replay evidence only and require validation before use."
        )

# ===========================================================================
# TAB 6 — Technical Audit
# ===========================================================================
with tab_audit:
    section_header("Technical Audit — Evidence & Limitations",
                   "Model performance, transparency layers and final "
                   "methodology checks, grouped in expanders for examiners.")
    st.caption(
        "Dissertation / examiner detail. This tab contains the modelling "
        "terminology intentionally kept out of the operational tabs."
    )

    # --- Model performance ---
    with st.expander("Prediction model performance (held-out 2024 test set)",
                     expanded=True):
        lgbm_pr = lgbm_roc = pers_pr = None
        if model_comparison is not None and "model" in model_comparison.columns:
            mc = model_comparison.set_index("model")
            if "LightGBM" in mc.index:
                lgbm_pr = mc.loc["LightGBM", "pr_auc"]
                lgbm_roc = mc.loc["LightGBM", "roc_auc"]
            if "Persistence" in mc.index:
                pers_pr = mc.loc["Persistence", "pr_auc"]

        ew_pr = ew_roc = None
        if run_summary and "early_warning" in run_summary:
            ew_model = run_summary["early_warning"].get("model", {})
            ew_pr = ew_model.get("pr_auc")
            ew_roc = ew_model.get("roc_auc")

        def fmt(v):
            return f"{v:.4f}" if v is not None else "n/a"

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("LightGBM PR-AUC", fmt(lgbm_pr))
        c2.metric("LightGBM ROC-AUC", fmt(lgbm_roc))
        c3.metric("Persistence PR-AUC", fmt(pers_pr))
        c4.metric("Early-warning PR-AUC / ROC-AUC",
                  f"{fmt(ew_pr)} / {fmt(ew_roc)}",
                  help="NB06 60-min early-warning model. Test positive rate "
                       "0.72% — PR-AUC is the informative metric; ROC-AUC is "
                       "inflated by class imbalance.")

        if model_comparison is not None and {"model", "pr_auc"}.issubset(model_comparison.columns):
            order = ["Persistence", "LR", "RF", "LightGBM"]
            mc_plot = model_comparison[model_comparison["model"].isin(order)].copy()
            mc_plot["model"] = pd.Categorical(mc_plot["model"],
                                              categories=order, ordered=True)
            mc_plot = mc_plot.sort_values("model")
            fig = go.Figure(go.Bar(
                x=mc_plot["model"].astype(str), y=mc_plot["pr_auc"],
                marker_color=[C_NEUTRAL, C_ACCENT, C_ACCENT, C_LINE][: len(mc_plot)],
                text=[f"{v:.4f}" for v in mc_plot["pr_auc"]],
                textposition="outside",
            ))
            fig.update_layout(
                yaxis_title="PR-AUC", xaxis_title="Model", height=360,
                margin=dict(t=30), plot_bgcolor="rgba(0,0,0,0)",
                yaxis_range=[0, min(1.0, mc_plot["pr_auc"].max() * 1.25)],
            )
            st.plotly_chart(fig, width="stretch")
            st.dataframe(model_comparison, width="stretch")
        else:
            st.warning("model_comparison_2024.csv not found.")

    # --- Forecast metrics / ablation / triangulation ---
    with st.expander("Load-forecast metrics (15/30/60 min)"):
        if forecast_metrics is not None:
            st.dataframe(forecast_metrics, width="stretch")
            st.caption("Split conformal prediction, 90% target coverage; "
                       "coverage is marginal, not regime-conditional.")
        else:
            st.warning("forecast_metrics.csv not found.")

    with st.expander("Feature-group ablation (NB05)"):
        if ablation is not None:
            st.dataframe(ablation, width="stretch")
        else:
            st.warning("ablation_results_2024.csv not found.")

    with st.expander("Driver triangulation table (NB05, incl. SHAP columns)"):
        if priority_table is not None:
            st.dataframe(priority_table, width="stretch")
            st.caption("Ranking: evidence_count desc → shap_rank asc → "
                       "he_corr_r desc. Power-share attribution is "
                       "supporting context only.")
        else:
            st.warning("driver_triangulation_2024.csv not found.")

    with st.expander("Power-share normalised attribution (supporting context)"):
        if power_share is not None:
            st.dataframe(power_share, width="stretch")
        else:
            st.warning("power_share_normalised_attribution_2024.csv not found.")

    # --- Pipeline summary + guardrails ---
    with st.expander("Pipeline engineer summary (NB06 output, read-only)"):
        if summary_selected:
            if re.search(r"deterministic template", summary_selected[:400],
                         flags=re.IGNORECASE):
                st.caption("Summary source label in file: deterministic "
                           "template (Ollama disabled or unavailable).")
            st.markdown(summary_selected)
        else:
            st.warning("nb06_engineer_summary_selected.md not found.")

    with st.expander("Guardrail validation (NB06) and wording scan"):
        if summary_validation is not None and len(summary_validation):
            checks = summary_validation.iloc[0].to_dict()
            all_pass = all(str(v).strip().lower() == "true"
                           for v in checks.values())
            if all_pass:
                st.success(f"All {len(checks)} NB06 guardrails pass.")
            else:
                st.warning("One or more NB06 guardrails did not pass.")
            st.dataframe(summary_validation, width="stretch")
        else:
            st.warning("nb06_engineer_summary_validation.csv not found.")
        if summary_selected:
            found = scan_banned_words(summary_selected)
            if found:
                st.warning("Imported summary contains restricted causal "
                           "wording: " + ", ".join(found))
            else:
                st.caption("Dashboard wording scan: no restricted causal "
                           "wording found in the imported summary.")

    with st.expander("Prompt audit — NB06 LLM prompt file"):
        if llm_prompt:
            found_p = scan_banned_words(llm_prompt)
            if found_p:
                st.warning("Restricted causal wording present in prompt "
                           "file: " + ", ".join(found_p))
            st.code(llm_prompt, language="text")
        else:
            st.info("nb06_llm_prompt.txt not found.")

    # --- Source files ---
    with st.expander("Source files loaded / missing", expanded=False):
        rows = []
        for key, specs in FILE_SPECS.items():
            path = PATHS[key]
            if path is not None:
                try:
                    mtime = datetime.fromtimestamp(path.stat().st_mtime)
                    modified = mtime.strftime("%Y-%m-%d %H:%M")
                    size_kb = round(path.stat().st_size / 1024, 1)
                except OSError:
                    modified, size_kb = "unknown", "n/a"
                rows.append({"Output": key, "Status": "loaded",
                             "Path": str(path.relative_to(BASE_DIR)),
                             "Modified": modified, "Size (KB)": size_kb})
            else:
                rows.append({"Output": key, "Status": "MISSING",
                             "Path": " | ".join(specs),
                             "Modified": "—", "Size (KB)": "—"})
        files_df = pd.DataFrame(rows)
        st.dataframe(files_df, width="stretch", hide_index=True)
        n_missing = (files_df["Status"] == "MISSING").sum()
        if n_missing:
            st.warning(f"{n_missing} expected output file(s) missing — "
                       "affected sections degrade gracefully.")
        else:
            st.success("All expected pipeline outputs located.")

    with st.expander("Handover Note Provenance"):
        st.markdown(
            "The dashboard exposes the provenance of each handover note. After "
            "generation, the interface reports whether the final note was "
            "produced by the optional local LLM or by the deterministic "
            "evidence-grounded fallback, whether LLM generation was attempted, "
            "whether validation passed, and whether fallback was triggered. This "
            "prevents users from mistaking deterministic evidence templates for "
            "unrestricted LLM output."
        )
        st.markdown(
            "- The **deterministic fallback** is the default safe path.\n"
            "- The **local LLM** is optional and off by default.\n"
            "- The **final note source** is shown after generation, in the "
            "Note Generation Source panel on the Engineer Handover Note tab.\n"
            "- **Validation status** and any **fallback reason** are exposed.\n"
            "- The system is evidence-grounded and human-in-the-loop; an "
            "unvalidated local LLM note is never served as the final note."
        )
        _lm = st.session_state.get("handover_meta")
        if _lm:
            st.markdown("Last note provenance metadata:")
            st.json(_lm, expanded=False)
        else:
            st.caption("No handover note generated yet in this session.")

    with st.expander("Handover note generation (technical)"):
        st.markdown(
            f"- `USE_LOCAL_LLM` default: `{USE_LOCAL_LLM}` (current setting "
            f"in the Engineer Handover Note tab: `{use_local_llm}`)\n"
            f"- `OLLAMA_MODEL`: `{OLLAMA_MODEL}`\n"
            f"- `OLLAMA_URL`: `{OLLAMA_URL}` (local only; no cloud APIs)\n"
            f"- `LLM_TIMEOUT_SECONDS`: `{LLM_TIMEOUT_SECONDS}`\n"
            "- Behaviour: the optional local LLM receives a grounded prompt "
            "containing only a structured evidence packet built from loaded "
            "outputs. If the LLM is disabled, unavailable, times out, or "
            "returns empty output, the deterministic template is used "
            "(source: deterministic fallback). If the LLM responds but the "
            "output does not pass validation, it is discarded and the "
            "deterministic template is used (source: guardrail fallback).\n"
            "- Validation: restricted causal wording scan (caused, "
            "responsible for, faulty, failed, defective, root cause), "
            "required-section check (status, what happened, equipment to "
            "review, recommended checks, limitations), and numeric "
            "grounding: any number in the generated note that does not "
            "appear in the evidence packet rejects the note.\n"
            "- No open-ended chat: there is no free-text input to the LLM; "
            "the only user inputs are the note type and the replay "
            "selections."
        )
        st.markdown(
            "Last note source: "
            f"`{st.session_state.get('handover_source', 'none generated yet')}`"
        )
        last_issues = st.session_state.get("handover_issues") or []
        if last_issues:
            st.warning("Last validation issues: " + "; ".join(last_issues))
        if st.session_state.get("handover_packet"):
            st.markdown("Evidence packet used for the last note:")
            st.json(st.session_state["handover_packet"], expanded=False)
            st.markdown("Grounded prompt for the last note (audit copy):")
            st.code(
                build_grounded_llm_prompt(
                    st.session_state["handover_packet"],
                    st.session_state.get("handover_type", NOTE_TYPES[0]),
                ),
                language="text",
            )

    st.markdown("#### Transparency and Decision-Support Evidence")

    with st.expander("1. Evidence Readiness Formula"):
        st.markdown("This score measures **review readiness, not diagnostic "
                    "confidence.**")
        st.markdown(
            "Component weights (0-100 total):\n"
            "- Risk signal strength: 20\n"
            "- Forecast / uncertainty support: 15\n"
            "- Machine evidence strength: 25\n"
            "- SHAP-correlation / triangulation agreement: 15\n"
            "- Handover guardrail validation: 15\n"
            "- Data / output availability: 10"
        )
        if evidence_readiness_md:
            st.markdown(evidence_readiness_md)
        else:
            st.info("evidence_readiness_score_summary_2024.md not found "
                    "(run NB06 Section 15).")

    with st.expander("2. Decision-Support Ablation"):
        st.caption("What each layer adds beyond risk prediction.")
        if ds_ablation is not None:
            st.dataframe(ds_ablation, width="stretch", hide_index=True)
        elif ds_ablation_md:
            st.markdown(ds_ablation_md)
        else:
            st.info("decision_support_ablation_2024.csv not found "
                    "(run NB04 / NB06 ablation section).")

    with st.expander("3. Recommendation Evidence Trace"):
        st.caption("Auditable: every recommendation carries evidence and a "
                   "limitation.")
        if rec_trace is not None:
            st.dataframe(rec_trace, width="stretch", hide_index=True)
        else:
            st.info("recommendation_evidence_trace_2024.csv not found "
                    "(run NB06 Section 16).")

    with st.expander("4. Guardrail Reliability Evaluation"):
        if hall_eval is not None:
            st.dataframe(hall_eval, width="stretch", hide_index=True)
            st.caption("Controlled error-injection results: detection rate per "
                       "class, clean-note over-rejection, and negative-control "
                       "blind spots. Measured guardrail behaviour, not a proof "
                       "that all hallucinations are impossible.")
        elif hall_eval_md:
            st.markdown(hall_eval_md)
        else:
            st.info("hallucination_control_eval_2024.csv not found "
                    "(run NB06 Section 14).")

    st.markdown("#### Final Methodology Checks")

    with st.expander("Expert-style review protocol (evaluation design)"):
        st.caption("Lightweight expert-style evaluation design (protocol only — "
                   "no participant data are fabricated).")
        if expert_protocol_md:
            st.markdown(expert_protocol_md)
        else:
            st.info("expert_review_evaluation_protocol_2024.md not found "
                    "(run NB06 Part 1).")

    with st.expander("Failure-case analysis and residual risk"):
        st.caption("Where prediction, attribution, recommendation and guardrail "
                   "layers can fail or become less informative.")
        if failure_cases is not None:
            st.dataframe(failure_cases, width="stretch", hide_index=True)
        elif failure_cases_md:
            st.markdown(failure_cases_md)
        else:
            st.info("failure_case_analysis_2024.csv not found (run NB06 Part 2).")

    with st.expander("Recommendation schema validation"):
        if rec_schema is not None:
            _n = len(rec_schema)
            _pass = int(rec_schema["schema_pass"].sum()) if "schema_pass" in rec_schema.columns else 0
            st.markdown(f"**Pass rate: {_pass}/{_n} "
                        f"({(_pass/_n if _n else 0):.0%})** — every displayed "
                        "recommendation must carry a prompt, evidence, a reason "
                        "and a limitation.")
            st.dataframe(rec_schema, width="stretch", hide_index=True)
            if _n and _pass < _n:
                st.warning("Some recommendations failed schema validation — see "
                           "the validation_message column.")
        elif rec_schema_md:
            st.markdown(rec_schema_md)
        else:
            st.info("recommendation_schema_validation_2024.csv not found "
                    "(run NB06 Part 3).")

    with st.expander("Known limitations"):
        # Early-warning metrics pulled dynamically from already-loaded
        # run_summary outputs; numbers are omitted (never invented) when a
        # value is not available in the loaded outputs.
        _kl_ew = (run_summary or {}).get("early_warning", {})
        _kl_pos = (_kl_ew.get("pos_rate") or {}).get("test")
        _kl_model = _kl_ew.get("model") or {}
        _kl_pr = _kl_model.get("pr_auc")
        _kl_roc = _kl_model.get("roc_auc")
        _kl_metric_bits = []
        if _kl_pos is not None:
            _kl_metric_bits.append(f"loaded test-period positive rate "
                                   f"{_kl_pos:.2%}")
        if _kl_pr is not None:
            _kl_metric_bits.append(f"early-warning PR-AUC {_kl_pr:.3f} "
                                   "(the informative metric in this rare-event "
                                   "setting)")
        if _kl_roc is not None:
            _kl_metric_bits.append(f"ROC-AUC {_kl_roc:.3f} is inflated by "
                                   "class imbalance")
        _kl_early_warning = (
            "- Early-warning performance depends on rare-event prevalence: "
            + "; ".join(_kl_metric_bits) + ".\n"
            if _kl_metric_bits else
            "- Early-warning performance depends on rare-event prevalence; "
            "alert rates, recall and precision are estimated from the loaded "
            "test-period outputs and may change under live deployment.\n"
        )
        st.markdown(
            "- Held-out 2024 replay prototype — all values come from "
            "held-out 2024 test-period notebook outputs. Probabilities and "
            "thresholds depend on the selected test period and may change "
            "under live deployment.\n"
            "- Association, not causation — equipment rankings identify "
            "statistical and electrical association with high-energy "
            "periods; they do not establish physical origin.\n"
            "- Not connected to live plant systems and no machine control — "
            "the dashboard is read-only.\n"
            "- Equipment recommendations require engineering validation.\n"
            + _kl_early_warning +
            "- LLM/template notes are constrained to the evidence packet and "
            "loaded replay values; they cannot introduce new measurements.\n"
            "- What-if values are hypothetical observed-load calculations "
            "based on 2024 mean equipment power, not causal intervention "
            "estimates.\n"
            "- Handover note source: local LLM (Ollama, optional) with "
            "deterministic fallback; generated wording is scanned against "
            "the non-causal wording policy before display."
        )

st.caption(
    "SPARK Energy Operations Co-Pilot — read-only replay prototype using "
    "held-out 2024 test-period outputs. Not connected to live plant systems; "
    "does not control machines. Findings are investigation priorities "
    "requiring engineering validation."
)
