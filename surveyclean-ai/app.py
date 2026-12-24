"""SurveyClean AI - B2B Psychometric & Survey Audit SaaS."""

from __future__ import annotations

import html
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Resolve shared/licensing.py cleanly from either repo root or app directory
APP_DIR = Path(__file__).resolve().parent
MICRO_SAAS_DIR = APP_DIR.parent
if str(MICRO_SAAS_DIR) not in sys.path:
    sys.path.insert(0, str(MICRO_SAAS_DIR))
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from core import (  # noqa: E402
    DEMO_CONSTRUCTS,
    DEMO_ITEM_LABELS,
    DEMO_REVERSE_ITEMS,
    AuditResult,
    generate_demo_survey,
    generate_pdf_appendix,
    infer_default_constructs,
    run_psychometric_audit,
)
from shared.licensing import render_license_sidebar  # noqa: E402

st.set_page_config(
    page_title="SurveyClean AI | Psychometric Survey Audit",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)

ACCENT = "#38BDF8"
BG_CANVAS = "#0B0E14"
BG_SURFACE = "#121620"
BG_ELEVATED = "#181E2C"
BORDER_HAIRLINE = "#232B3D"
BORDER_STRONG = "#334155"
TEXT_PRIMARY = "#F1F5F9"
TEXT_SECONDARY = "#94A3B8"
TEXT_MUTED = "#7A869E"
COLOR_EMERALD = "#22C55E"
COLOR_AMBER = "#F59E0B"
COLOR_CRIMSON = "#EF4444"
COLOR_INDIGO = "#818CF8"

PLOTLY_CONFIG = {"displayModeBar": False}

MIN_SURVEY_ROWS = 30
EXPECTED_SURVEY_COLUMNS = (
    "respondent_id, completion_seconds (optional), and at least 2 numeric Likert-scale question columns "
    "(for example: USE_1, USE_2, ..., USE_6_R — add _R to reverse-coded items)"
)
EXAMPLE_SURVEY_ROW = (
    "RSP-00001, 244.3, 4, 4, 5, 2   (respondent ID, time in seconds, numeric answers on your scale)"
)

SURVEYCLEAN_ICON_SVG = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<rect x="3" y="3" width="18" height="18" rx="4" stroke="#38BDF8" stroke-width="1.75"/>'
    '<path d="M7.5 8.5H16.5M7.5 12H12.5M7.5 15.5H10.5" stroke="#94A3B8" stroke-width="1.75" stroke-linecap="round"/>'
    '<path d="M13.5 14.75L15.25 16.5L18.25 13" stroke="#38BDF8" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600&family=Fira+Sans:wght@400;500;600;700&display=swap');

:root {
    --bg-canvas: #0B0E14;
    --bg-surface: #121620;
    --bg-elevated: #181E2C;
    --border-hairline: #232B3D;
    --border-strong: #334155;
    --text-primary: #F1F5F9;
    --text-secondary: #94A3B8;
    --text-muted: #7A869E;
    --accent: #38BDF8;
    --accent-soft: rgba(56, 189, 248, 0.12);
    --accent-border: rgba(56, 189, 248, 0.35);
    --emerald: #22C55E;
    --amber: #F59E0B;
    --crimson: #EF4444;
    --font-ui: 'Fira Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    --font-mono: 'Fira Code', ui-monospace, SFMono-Regular, Menlo, monospace;
}

html, body, .stApp {
    background-color: var(--bg-canvas);
    color: var(--text-primary);
    font-family: var(--font-ui);
    caret-color: var(--accent);
}

.stApp > header {
    background-color: rgba(11, 14, 20, 0.88);
    border-bottom: 1px solid var(--border-hairline);
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1420px;
}

::selection {
    background: rgba(56, 189, 248, 0.28);
    color: #F8FAFC;
}

::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: var(--bg-canvas); }
::-webkit-scrollbar-thumb { background: var(--border-hairline); border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: var(--border-strong); }

*:focus-visible {
    outline: 2px solid var(--accent) !important;
    outline-offset: 2px !important;
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
        scroll-behavior: auto !important;
    }
}

h1, h2, h3, h4, .stMarkdown p, label {
    font-family: var(--font-ui);
}
h2, h3 {
    color: var(--text-primary);
    font-weight: 600;
    letter-spacing: -0.015em;
}
.stCaption, [data-testid="stCaptionContainer"] {
    color: var(--text-secondary) !important;
}

section[data-testid="stSidebar"] {
    background-color: #0E121B;
    border-right: 1px solid var(--border-hairline);
}
section[data-testid="stSidebar"] hr {
    border-color: var(--border-hairline);
}

/* Command Header */
.cmd-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    background-color: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 10px;
    padding: 0.9rem 1.2rem;
    margin-bottom: 0.85rem;
}
.cmd-brand {
    display: flex;
    align-items: center;
    gap: 0.85rem;
    min-width: 0;
}
.cmd-icon {
    width: 38px;
    height: 38px;
    border-radius: 8px;
    background-color: var(--bg-elevated);
    border: 1px solid var(--border-hairline);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.cmd-title {
    margin: 0;
    padding: 0;
    font-family: var(--font-ui);
    font-size: 1.38rem;
    font-weight: 600;
    line-height: 1.2;
    letter-spacing: -0.02em;
    color: var(--text-primary);
}
.cmd-subtitle {
    margin: 0.18rem 0 0 0;
    font-family: var(--font-ui);
    font-size: 0.86rem;
    line-height: 1.35;
    color: var(--text-secondary);
}
.status-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.3rem 0.7rem;
    border-radius: 6px;
    background-color: var(--bg-elevated);
    border: 1px solid var(--border-hairline);
    font-family: var(--font-mono);
    font-size: 0.74rem;
    font-weight: 500;
    font-variant-numeric: tabular-nums;
    color: var(--text-secondary);
    white-space: nowrap;
    flex-shrink: 0;
}
.status-dot {
    width: 7px;
    height: 7px;
    border-radius: 999px;
    background-color: var(--text-muted);
}
.status-dot.pro { background-color: var(--emerald); }

/* 3-Column Plain-English Guide Banner */
.guide-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0;
    background-color: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 10px;
    overflow: hidden;
    margin: 0 0 1.05rem 0;
}
.guide-cell {
    padding: 0.85rem 1.05rem;
    border-right: 1px solid var(--border-hairline);
    min-width: 0;
}
.guide-cell:last-child { border-right: none; }
.guide-heading {
    font-family: var(--font-ui);
    font-size: 0.74rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--accent);
    margin-bottom: 0.32rem;
}
.guide-text {
    font-family: var(--font-ui);
    font-size: 0.83rem;
    line-height: 1.48;
    color: var(--text-primary);
}
.guide-text strong {
    color: var(--text-primary);
    font-weight: 600;
}
.guide-note {
    margin-top: 0.28rem;
    font-family: var(--font-ui);
    font-size: 0.78rem;
    color: var(--text-secondary);
}

/* Hairline-ruled KPI telemetry strip */
.kpi-strip {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    background-color: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 10px;
    overflow: hidden;
    margin: 0.4rem 0 1.15rem 0;
}
.kpi-cell {
    padding: 0.85rem 1.05rem;
    border-right: 1px solid var(--border-hairline);
    min-width: 0;
}
.kpi-cell:last-child { border-right: none; }
.kpi-label {
    font-family: var(--font-ui);
    font-size: 0.72rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-secondary);
    margin-bottom: 0.3rem;
}
.kpi-value {
    font-family: var(--font-mono);
    font-size: 1.52rem;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    line-height: 1.15;
    color: var(--text-primary);
}
.kpi-sub {
    font-family: var(--font-mono);
    font-size: 0.73rem;
    font-variant-numeric: tabular-nums;
    margin-top: 0.22rem;
    color: var(--text-muted);
}
.kpi-sub.good { color: var(--emerald); }
.kpi-sub.warn { color: var(--amber); }
.kpi-sub.bad  { color: var(--crimson); }
.kpi-sub.info { color: var(--accent); }
.kpi-desc {
    font-family: var(--font-ui);
    font-size: 0.74rem;
    line-height: 1.38;
    color: var(--text-secondary);
    margin-top: 0.35rem;
}

/* Chart Action Callout Box */
.sl-callout {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 8px;
    padding: 0.78rem 1.0rem;
    margin: 0.45rem 0 1.05rem 0;
}
.sl-callout-title {
    font-family: var(--font-ui);
    font-size: 0.73rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--accent);
    margin-bottom: 0.25rem;
}
.sl-callout-body {
    font-family: var(--font-ui);
    font-size: 0.84rem;
    line-height: 1.48;
    color: var(--text-primary);
}
.sl-callout-body strong {
    font-weight: 600;
    color: var(--text-primary);
}

/* Source indicator note */
.source-note {
    display: inline-block;
    font-family: var(--font-mono);
    font-size: 0.75rem;
    font-variant-numeric: tabular-nums;
    color: var(--text-secondary);
    background-color: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 6px;
    padding: 0.25rem 0.65rem;
    margin-bottom: 0.55rem;
}

/* Sidebar tier summary */
.tier-summary {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 8px;
    padding: 0.6rem 0.78rem;
    margin-top: 0.5rem;
    font-family: var(--font-ui);
    font-size: 0.79rem;
    line-height: 1.42;
    color: var(--text-secondary);
}
.tier-summary strong { color: var(--text-primary); }

@media (max-width: 900px) {
    .cmd-header { flex-direction: column; align-items: flex-start; }
    .guide-grid { grid-template-columns: 1fr; }
    .guide-cell { border-right: none; border-bottom: 1px solid var(--border-hairline); }
    .guide-cell:last-child { border-bottom: none; }
    .kpi-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .kpi-cell { border-bottom: 1px solid var(--border-hairline); }
}

/* Native secondary metrics */
div[data-testid="stMetric"] {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 8px;
    padding: 0.75rem 0.95rem;
}
div[data-testid="stMetricLabel"] p {
    font-family: var(--font-ui) !important;
    font-size: 0.72rem !important;
    font-weight: 500 !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--text-secondary) !important;
}
div[data-testid="stMetricValue"] {
    font-family: var(--font-mono) !important;
    font-size: 1.3rem !important;
    font-weight: 600 !important;
    font-variant-numeric: tabular-nums !important;
    color: var(--text-primary) !important;
}

/* Diagnostic cards */
.diag-card {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 8px;
    padding: 0.9rem 1.05rem;
    margin-bottom: 0.65rem;
    transition: border-color 140ms ease;
}
.diag-card:hover { border-color: var(--border-strong); }
.diag-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.4rem;
}
.diag-item {
    font-family: var(--font-mono);
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--text-primary);
}
.diag-badge {
    display: inline-block;
    padding: 0.14rem 0.5rem;
    border-radius: 5px;
    font-family: var(--font-ui);
    font-size: 0.72rem;
    font-weight: 600;
    background-color: rgba(245, 158, 11, 0.12);
    color: var(--amber);
    border: 1px solid rgba(245, 158, 11, 0.34);
}
.diag-stats {
    font-family: var(--font-mono);
    font-size: 0.76rem;
    font-variant-numeric: tabular-nums;
    color: var(--text-secondary);
}
.diag-wording {
    font-family: var(--font-ui);
    font-size: 0.82rem;
    color: var(--text-secondary);
    font-style: italic;
    margin-bottom: 0.3rem;
}
.diag-body {
    font-family: var(--font-ui);
    font-size: 0.88rem;
    line-height: 1.45;
    color: var(--text-primary);
}

/* Plotly chart wrapper */
div[data-testid="stPlotlyChart"] {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 10px;
    padding: 0.35rem 0.45rem;
}

/* Expanders & controls */
div[data-testid="stExpander"] details {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 10px;
}
div[data-testid="stExpander"] summary {
    font-family: var(--font-ui);
    font-weight: 600;
    color: var(--text-primary);
}
div[data-testid="stFileUploaderDropzone"] {
    background-color: var(--bg-surface);
    border: 1px dashed var(--border-strong);
    border-radius: 10px;
}

/* Tabs */
button[data-baseweb="tab"] {
    font-family: var(--font-ui) !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    color: var(--text-secondary) !important;
    padding: 0.55rem 0.9rem !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--text-primary) !important;
    font-weight: 600 !important;
}
div[data-baseweb="tab-list"] {
    border-bottom: 1px solid var(--border-hairline) !important;
    gap: 0.3rem;
}
div[data-baseweb="tab-highlight"] {
    background-color: var(--accent) !important;
    height: 2px !important;
}

/* Buttons */
button[kind="primary"] {
    background-color: var(--accent) !important;
    color: #081018 !important;
    border: 1px solid var(--accent) !important;
    font-family: var(--font-ui) !important;
    font-weight: 600 !important;
    border-radius: 7px !important;
    transition: opacity 140ms ease, background-color 140ms ease;
}
button[kind="primary"]:hover { opacity: 0.92; }
button[kind="secondary"] {
    background-color: var(--bg-elevated) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-hairline) !important;
    font-family: var(--font-ui) !important;
    font-weight: 500 !important;
    border-radius: 7px !important;
}
button[kind="secondary"]:hover { border-color: var(--border-strong) !important; }

/* Dataframe chrome */
div[data-testid="stDataFrame"] {
    border: 1px solid var(--border-hairline);
    border-radius: 8px;
    overflow: hidden;
}

/* Alerts */
div[data-testid="stAlert"] {
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border-hairline) !important;
    border-radius: 8px !important;
    color: var(--text-primary) !important;
}

/* Glossary rows */
.glossary-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.65rem;
}
.glossary-item {
    background-color: var(--bg-elevated);
    border: 1px solid var(--border-hairline);
    border-radius: 8px;
    padding: 0.65rem 0.85rem;
}
.glossary-term {
    font-family: var(--font-ui);
    font-size: 0.84rem;
    font-weight: 600;
    color: var(--accent);
    margin-bottom: 0.2rem;
}
.glossary-def {
    font-family: var(--font-ui);
    font-size: 0.81rem;
    line-height: 1.44;
    color: var(--text-secondary);
}
@media (max-width: 900px) {
    .glossary-grid { grid-template-columns: 1fr; }
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _style_plotly_fig(
    fig: go.Figure,
    title: Optional[str] = None,
    height: int = 340,
    show_legend: bool = False,
) -> go.Figure:
    """Apply the unified Operate-mode dark obsidian styling to Plotly figures."""
    layout_kwargs: Dict[str, object] = dict(
        height=height,
        paper_bgcolor=BG_SURFACE,
        plot_bgcolor=BG_SURFACE,
        font=dict(family="Fira Sans, sans-serif", color=TEXT_PRIMARY, size=12),
        hoverlabel=dict(
            bgcolor=BG_ELEVATED,
            bordercolor=BORDER_STRONG,
            font=dict(family="Fira Code, monospace", color=TEXT_PRIMARY, size=11),
        ),
        showlegend=show_legend,
        margin=dict(l=48, r=24, t=48 if title else 24, b=44),
        xaxis=dict(
            gridcolor=BORDER_HAIRLINE,
            linecolor=BORDER_HAIRLINE,
            zerolinecolor=BORDER_HAIRLINE,
            tickfont=dict(family="Fira Code, monospace", size=11, color=TEXT_SECONDARY),
            title_font=dict(family="Fira Sans, sans-serif", size=12, color=TEXT_SECONDARY),
        ),
        yaxis=dict(
            gridcolor=BORDER_HAIRLINE,
            linecolor=BORDER_HAIRLINE,
            zerolinecolor=BORDER_HAIRLINE,
            tickfont=dict(family="Fira Code, monospace", size=11, color=TEXT_SECONDARY),
            title_font=dict(family="Fira Sans, sans-serif", size=12, color=TEXT_SECONDARY),
        ),
    )
    if title:
        layout_kwargs["title"] = dict(
            text=title,
            font=dict(family="Fira Sans, sans-serif", size=14, color=TEXT_PRIMARY),
            x=0.01,
            xanchor="left",
        )
    fig.update_layout(**layout_kwargs)
    return fig


def _render_guide_banner() -> None:
    """Render the plain-English 3-column guide banner below the header."""
    st.markdown(
        '<div class="guide-grid">'
        '<div class="guide-cell">'
        '<div class="guide-heading">What Problem This Solves</div>'
        '<div class="guide-text">Bad survey responses (rushed clicks, all-3s, or contradictions) and confusing questions silently corrupt executive dashboards. This tool removes noisy rows and flags weak questions before you report results.</div>'
        "</div>"
        '<div class="guide-cell">'
        '<div class="guide-heading">What Data Goes In</div>'
        '<div class="guide-text">A CSV or Excel file with a <strong>respondent ID</strong>, optional <strong>completion time in seconds</strong>, and numeric <strong>rating-scale columns</strong> (e.g., 1 to 5).</div>'
        '<div class="guide-note">A realistic 2,500-row NGO/UX survey is pre-loaded below so you can explore right away.</div>'
        "</div>"
        '<div class="guide-cell">'
        '<div class="guide-heading">What You Get Out</div>'
        '<div class="guide-text">A <strong>cleaned dataset</strong> free of fake responses, a plain-English <strong>Question Rewrite Coach</strong>, reliability scores proving your survey is trustworthy, and an exportable <strong>PDF Statistical Appendix</strong> (Pro).</div>'
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )


def _render_chart_callout(title: str, shows: str, action: str) -> None:
    """Render a full-1px-bordered dark slate callout explaining a chart and next action."""
    st.markdown(
        '<div class="sl-callout">'
        f'<div class="sl-callout-title">{html.escape(title)}</div>'
        '<div class="sl-callout-body">'
        f'<strong>What it shows:</strong> {html.escape(shows)} '
        f'<strong>What to do:</strong> {html.escape(action)}'
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )


def _render_kpi_strip(items: Sequence[Tuple[str, str, str, str, str]]) -> None:
    """Render a cohesive hairline-ruled KPI telemetry strip with plain-English notes.

    Each tuple is (label, value, sub_text, sub_tone, plain_desc).
    """
    cells: List[str] = []
    for label, value, sub_text, sub_tone, plain_desc in items:
        sub_cls = f"kpi-sub {sub_tone}".strip()
        sub_html = f'<div class="{sub_cls}">{html.escape(sub_text)}</div>' if sub_text else ""
        desc_html = f'<div class="kpi-desc">{html.escape(plain_desc)}</div>' if plain_desc else ""
        cells.append(
            '<div class="kpi-cell">'
            f'<div class="kpi-label">{html.escape(label)}</div>'
            f'<div class="kpi-value">{html.escape(value)}</div>'
            f"{sub_html}"
            f"{desc_html}"
            "</div>"
        )
    st.markdown(f'<div class="kpi-strip">{"".join(cells)}</div>', unsafe_allow_html=True)


def _load_uploaded_file(uploaded_file) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Safely load and validate a user-uploaded CSV or Excel survey file."""
    name = str(uploaded_file.name).lower()
    try:
        if name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        elif name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(uploaded_file)
        else:
            return None, (
                f"Unsupported file type for '{uploaded_file.name}'. Please upload a .csv, .xlsx, or .xls file.\n\n"
                f"Expected columns: {EXPECTED_SURVEY_COLUMNS}\n"
                f"Example row: {EXAMPLE_SURVEY_ROW}"
            )
    except pd.errors.EmptyDataError:
        return None, (
            "The uploaded file appears to be empty (no columns or rows found).\n\n"
            f"Expected columns: {EXPECTED_SURVEY_COLUMNS}\n"
            f"Example row: {EXAMPLE_SURVEY_ROW}"
        )
    except pd.errors.ParserError:
        return None, (
            "Could not parse the spreadsheet structure. Check that commas, quotes, and column headers are clean "
            "(try re-saving as a standard UTF-8 CSV).\n\n"
            f"Expected columns: {EXPECTED_SURVEY_COLUMNS}\n"
            f"Example row: {EXAMPLE_SURVEY_ROW}"
        )
    except UnicodeDecodeError:
        return None, (
            "File text encoding could not be read. Please export your spreadsheet as a UTF-8 CSV (.csv) and try again.\n\n"
            f"Expected columns: {EXPECTED_SURVEY_COLUMNS}\n"
            f"Example row: {EXAMPLE_SURVEY_ROW}"
        )
    except Exception:
        return None, (
            f"We could not open '{uploaded_file.name}'. Please verify it is a valid, unencrypted CSV or Excel file.\n\n"
            f"Expected columns: {EXPECTED_SURVEY_COLUMNS}\n"
            f"Example row: {EXAMPLE_SURVEY_ROW}"
        )

    if df.empty or len(df.columns) < 3:
        return None, (
            f"Found only {len(df)} row(s) and {len(df.columns)} column(s). "
            f"Survey audits require at least {MIN_SURVEY_ROWS} rows and 3 columns.\n\n"
            f"Expected columns: {EXPECTED_SURVEY_COLUMNS}\n"
            f"Example row: {EXAMPLE_SURVEY_ROW}"
        )

    if len(df) < MIN_SURVEY_ROWS:
        return None, (
            f"Only {len(df)} row(s) found. Please upload at least {MIN_SURVEY_ROWS} survey responses "
            "so reliability and factor checks are mathematically meaningful.\n\n"
            f"Expected columns: {EXPECTED_SURVEY_COLUMNS}\n"
            f"Example row: {EXAMPLE_SURVEY_ROW}"
        )

    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if len(numeric_cols) < 2:
        return None, (
            "Found fewer than 2 numeric columns. Rating-scale answers must be stored as numbers "
            "(e.g., 1 to 5), not text labels like 'Strongly Agree'.\n\n"
            f"Expected columns: {EXPECTED_SURVEY_COLUMNS}\n"
            f"Example row: {EXAMPLE_SURVEY_ROW}"
        )

    return df, None


def _validate_audit_selection(
    df: pd.DataFrame,
    item_cols: List[str],
    parsed_constructs: Dict[str, List[str]],
) -> Optional[str]:
    """Validate selected item columns before invoking the psychometric engine."""
    if len(item_cols) < 2:
        return (
            "Select at least 2 numeric rating-scale question columns under 'Column Mapper & Quality Thresholds'.\n\n"
            f"Example row: {EXAMPLE_SURVEY_ROW}"
        )
    non_numeric = [c for c in item_cols if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        return (
            f"These selected question columns are not numeric: {', '.join(non_numeric)}. "
            "Convert text ratings (like 'Agree') to numbers (like 4) before running the audit.\n\n"
            f"Example row: {EXAMPLE_SURVEY_ROW}"
        )
    if not parsed_constructs:
        return (
            "Define at least one topic group in 'Construct Grouping' using the format: "
            "GroupName: col1, col2, col3"
        )
    return None


def _parse_construct_text(raw_text: str, valid_items: List[str]) -> Dict[str, List[str]]:
    valid_set = set(valid_items)
    parsed: Dict[str, List[str]] = {}
    for line in raw_text.splitlines():
        if ":" not in line:
            continue
        name, rhs = line.split(":", 1)
        cols = [c.strip() for c in rhs.split(",") if c.strip() in valid_set]
        if name.strip() and cols:
            parsed[name.strip()] = cols
    return parsed or infer_default_constructs(valid_items)


def _format_construct_text(constructs: Dict[str, List[str]]) -> str:
    return "\n".join(f"{k}: {', '.join(v)}" for k, v in constructs.items())


def _alpha_gauge_fig(construct: str, value: float) -> go.Figure:
    safe_val = 0.0 if np.isnan(value) else max(0.0, min(1.0, float(value)))
    bar_color = (
        COLOR_EMERALD
        if safe_val >= 0.80
        else (ACCENT if safe_val >= 0.70 else (COLOR_AMBER if safe_val >= 0.60 else COLOR_CRIMSON))
    )
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=safe_val,
            number={
                "valueformat": ".3f",
                "font": {"family": "Fira Code, monospace", "color": TEXT_PRIMARY, "size": 24},
            },
            title={
                "text": (
                    f"{html.escape(construct)}<br>"
                    f"<span style='font-size:0.78em;color:{TEXT_SECONDARY}'>Cronbach's alpha (target >= 0.70)</span>"
                ),
                "font": {"family": "Fira Sans, sans-serif", "size": 13, "color": TEXT_PRIMARY},
            },
            gauge={
                "axis": {
                    "range": [0, 1],
                    "tickcolor": BORDER_STRONG,
                    "tickfont": {"family": "Fira Code, monospace", "color": TEXT_SECONDARY, "size": 10},
                },
                "bar": {"color": bar_color, "thickness": 0.72},
                "bgcolor": BG_CANVAS,
                "borderwidth": 1,
                "bordercolor": BORDER_HAIRLINE,
                "steps": [
                    {"range": [0, 0.60], "color": "rgba(239, 68, 68, 0.16)"},
                    {"range": [0.60, 0.70], "color": "rgba(245, 158, 11, 0.16)"},
                    {"range": [0.70, 0.85], "color": "rgba(56, 189, 248, 0.14)"},
                    {"range": [0.85, 1.00], "color": "rgba(34, 197, 94, 0.16)"},
                ],
                "threshold": {
                    "line": {"color": TEXT_PRIMARY, "width": 2},
                    "thickness": 0.78,
                    "value": 0.70,
                },
            },
        )
    )
    fig.update_layout(
        height=224,
        margin=dict(l=18, r=18, t=54, b=10),
        paper_bgcolor=BG_SURFACE,
        font=dict(family="Fira Sans, sans-serif", color=TEXT_PRIMARY),
    )
    return fig


def _render_glossary() -> None:
    """Render the expandable plain-English glossary at the bottom of the app."""
    terms = [
        ("Cronbach's Alpha", "A 0-to-1 consistency score showing whether questions in the same topic get similar answers from the same person. Aim for 0.70 or higher (0.80+ is strong); below 0.60 means rewrite or drop weak items."),
        ("KMO (Sampling Adequacy)", "A 0-to-1 check asking whether your sample has enough shared pattern to group questions into themes. 0.80+ is strong, 0.60-0.79 is usable, and below 0.60 means you need more responses or clearer questions."),
        ("Bartlett's Test (Chi-Square)", "Confirms your survey questions actually correlate with one another rather than acting like random noise. A larger Chi-Square number with a tiny p-value means grouping analysis is justified."),
        ("EFA (Exploratory Factor Analysis)", "An automatic grouping method that checks which questions travel together in respondents' minds — confirming your survey really measures the topics you intended."),
        ("Varimax Rotation", "A cleanup step that makes the factor table easier to read so each question connects strongly to one main topic instead of splitting weakly across several."),
        ("Factor Loading", "A score from -1 to +1 showing how strongly a question belongs to a topic column. Strong items sit above 0.50 on one topic and below 0.32 on all others."),
        ("Cross-Loading", "A warning flag when one question ties to two different topics at the same time — usually because it asks two things in one sentence ('easy and trustworthy')."),
        ("Eigenvalue & Scree Plot", "Measures how much total survey information each hidden topic captures. The Kaiser rule suggests keeping topics with eigenvalues above 1.0 (above the dashed line on the Scree Plot)."),
        ("Speeder", "Someone who finished the survey much faster than a human can carefully read the questions (below your seconds cutoff)."),
        ("Straight-Liner", "Someone who clicked nearly the same rating (e.g., all 3s or all 4s) on every question, creating a near-zero Standard Deviation (SD)."),
        ("Contradictory Responder", "Someone who gave opposite answers to a normal question and a reverse-coded question on the same topic (e.g., agreed the app is 'easy' AND agreed it is 'confusing')."),
        ("Reverse-Coded Item", "A negatively worded question (often tagged with _R) added to catch inattentive respondents. The tool automatically flips its score before checking consistency."),
        ("Construct (Topic Group)", "A single idea or theme your survey measures using several related questions — for example, Trust, Usability, or Impact."),
        ("Likert Scale", "A numbered rating scale such as 1 = Strongly Disagree to 5 = Strongly Agree. Answers must be exported as numbers for automated auditing."),
        ("Standard Deviation (SD)", "How spread out one person's ratings are. SD = 0 means they clicked the exact same number for every single question."),
        ("Item-Total Correlation", "Checks whether one question moves in the same direction as the rest of its group. Below 0.30 means the question may be off-topic or confusing."),
    ]
    cards = "".join(
        '<div class="glossary-item">'
        f'<div class="glossary-term">{html.escape(term)}</div>'
        f'<div class="glossary-def">{html.escape(defn)}</div>'
        "</div>"
        for term, defn in terms
    )
    with st.expander("Plain-English Glossary (Zero Math Required)"):
        st.caption("Hover any chart or metric for quick context, or use this cheat sheet before presenting results to stakeholders.")
        st.markdown(f'<div class="glossary-grid">{cards}</div>', unsafe_allow_html=True)


def _render_results(result: AuditResult, is_pro: bool, project_title: str) -> None:
    c = result.summary_counts
    removal_pct = (c["removed"] / max(c["total"], 1)) * 100.0

    _render_kpi_strip(
        [
            (
                "Uploaded Responses",
                f"{c['total']:,}",
                "raw input rows",
                "",
                "Total completed forms analyzed before quality screening.",
            ),
            (
                "Clean Retained",
                f"{c['clean']:,}",
                f"-{removal_pct:.1f}% removed",
                "good" if removal_pct < 25 else "warn",
                "Trustworthy responses kept. Under 15-20% removed is typical; over 30% signals panel or bot issues.",
            ),
            (
                "Speeders",
                f"{c['speeders']:,}",
                "below time cutoff",
                "warn" if c["speeders"] > 0 else "good",
                "People finishing too fast to read carefully. Good: near 0%. Red flag: above 10%.",
            ),
            (
                "Straight-liners",
                f"{c['straightliners']:,}",
                "low answer variety",
                "warn" if c["straightliners"] > 0 else "good",
                "People clicking nearly identical scores (e.g., all 3s). Good: under 5%.",
            ),
            (
                "Contradictory",
                f"{c['contradictory']:,}",
                "reverse-pair gap",
                "bad" if c["contradictory"] > 0 else "good",
                "People disagreeing with themselves on flipped question pairs. Good: under 5%.",
            ),
        ]
    )

    tab_rel, tab_efa, tab_items, tab_data = st.tabs(
        ["Reliability Gauges", "EFA & Scree Plot", "Rewrite Coach", "Cleaned Data & Export"]
    )

    with tab_rel:
        st.subheader("Construct Reliability (Cleaned vs. Raw Cronbach's Alpha)")
        if not result.construct_stats.empty:
            cols = st.columns(min(4, len(result.construct_stats)))
            for idx, (_, row) in enumerate(result.construct_stats.iterrows()):
                alpha_val = float(row["Cleaned Alpha"]) if pd.notna(row["Cleaned Alpha"]) else float("nan")
                with cols[idx % len(cols)]:
                    st.plotly_chart(
                        _alpha_gauge_fig(str(row["Construct"]), alpha_val),
                        width="stretch",
                        config=PLOTLY_CONFIG,
                    )
            _render_chart_callout(
                "What These Reliability Gauges Show & What To Do",
                "Each gauge scores one survey topic from 0 to 1 based on whether related questions move together consistently. The white tick sits at 0.70 — the minimum bar for dependable reporting.",
                "Green (0.80+) or blue (0.70-0.79) means safe to report to leadership. Amber (0.60-0.69) or red (below 0.60) means open the 'Rewrite Coach' tab and fix or remove the weakest question before re-fielding.",
            )
            st.dataframe(result.construct_stats, width="stretch", hide_index=True)

        breakdown = pd.DataFrame(
            {
                "Category": ["Clean", "Speeder", "Straight-liner", "Contradictory"],
                "Count": [c["clean"], c["speeders"], c["straightliners"], c["contradictory"]],
            }
        )
        fig_bar = px.bar(
            breakdown,
            x="Category",
            y="Count",
            color="Category",
            color_discrete_map={
                "Clean": COLOR_EMERALD,
                "Speeder": COLOR_AMBER,
                "Straight-liner": COLOR_INDIGO,
                "Contradictory": COLOR_CRIMSON,
            },
        )
        fig_bar.update_traces(
            marker_line_width=0,
            hovertemplate="%{x}: %{y:,} responses<extra></extra>",
        )
        _style_plotly_fig(
            fig_bar,
            title="Response Screening Breakdown (one respondent can trigger multiple flags)",
            height=300,
            show_legend=False,
        )
        st.plotly_chart(fig_bar, width="stretch", config=PLOTLY_CONFIG)
        _render_chart_callout(
            "What This Chart Shows & What To Do",
            "Compares trustworthy responses (green) against three types of low-effort or careless answers. A single bad respondent can appear in more than one flagged bar.",
            "If orange/purple/red bars exceed 20% of your sample, tighten recruitment quality, add a mid-survey attention check, or raise your panel vendor standards before your next wave.",
        )

    with tab_efa:
        st.subheader("Exploratory Factor Analysis (Do Your Questions Group Cleanly?)")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "KMO Sampling Adequacy",
            f"{result.kmo:.3f}" if not np.isnan(result.kmo) else "N/A",
            help="0-to-1 check on whether your responses have enough shared pattern for topic grouping. Good: >= 0.80. Acceptable: 0.60-0.79. Red flag: < 0.60.",
        )
        k1.caption("Good: >= 0.80 · Red flag: < 0.60")

        k2.metric(
            "Bartlett Chi-Square",
            f"{result.bartlett_chi2:.1f}" if not np.isnan(result.bartlett_chi2) else "N/A",
            help="Tests whether questions correlate with each other rather than behaving randomly. Higher values mean stronger, non-random topic structure.",
        )
        k2.caption("Higher = stronger shared topic signal")

        k3.metric(
            "Suggested Topics (Kaiser)",
            str(result.suggested_n_factors),
            help="Count of distinct themes scoring an eigenvalue above 1.0. Ideally matches the number of topics you designed into your survey.",
        )
        k3.caption("Compare against your planned topic count")

        k4.metric(
            "Factor Engine",
            result.efa_engine.replace("_", " "),
            help="Statistical method used to rotate and extract clean topic groupings (CPU-only, reproducible).",
        )
        k4.caption("Statistical method powering the matrix below")

        left, right = st.columns([1.35, 1.0])
        with left:
            load_vals = result.loadings_df.to_numpy(dtype=float)
            fig_heat = go.Figure(
                data=go.Heatmap(
                    z=load_vals,
                    x=list(result.loadings_df.columns),
                    y=list(result.loadings_df.index),
                    zmin=-1.0,
                    zmax=1.0,
                    colorscale=[
                        [0.0, COLOR_CRIMSON],
                        [0.5, BG_ELEVATED],
                        [1.0, ACCENT],
                    ],
                    text=np.round(load_vals, 2),
                    texttemplate="%{text}",
                    textfont=dict(family="Fira Code, monospace", size=10, color=TEXT_PRIMARY),
                    hovertemplate="%{y} | %{x}: %{z:.3f}<extra></extra>",
                    colorbar=dict(
                        title=dict(text="Loading", font=dict(family="Fira Sans, sans-serif", size=11, color=TEXT_SECONDARY)),
                        tickfont=dict(family="Fira Code, monospace", size=10, color=TEXT_SECONDARY),
                        outlinecolor=BORDER_HAIRLINE,
                        outlinewidth=1,
                    ),
                )
            )
            _style_plotly_fig(
                fig_heat,
                title="Varimax-Rotated Factor Loading Matrix",
                height=max(420, 26 * len(result.loadings_df)),
            )
            fig_heat.update_layout(yaxis=dict(autorange="reversed"), margin=dict(l=76, r=24, t=48, b=40))
            st.plotly_chart(fig_heat, width="stretch", config=PLOTLY_CONFIG)
            _render_chart_callout(
                "What This Heatmap Shows & What To Do",
                "Each row is a survey question and each column is a hidden theme. Bright blue cells (0.50+) show a strong match; red cells show an opposite direction (often an un-flipped reverse-coded question).",
                "Look for one bright cell per row and muted cells everywhere else. If a row lights up under two columns, split that double-barreled question in two before running your next survey.",
            )

        with right:
            eigs = result.eigenvalues[: min(16, len(result.eigenvalues))]
            scree_df = pd.DataFrame({"Component": list(range(1, len(eigs) + 1)), "Eigenvalue": eigs})
            fig_scree = go.Figure()
            fig_scree.add_trace(
                go.Scatter(
                    x=scree_df["Component"],
                    y=scree_df["Eigenvalue"],
                    mode="lines+markers",
                    line=dict(color=ACCENT, width=2.25),
                    marker=dict(size=7, color=ACCENT, line=dict(color=BG_CANVAS, width=1)),
                    name="Eigenvalue",
                    hovertemplate="Component %{x}: %{y:.2f}<extra></extra>",
                )
            )
            fig_scree.add_hline(
                y=1.0,
                line_dash="dash",
                line_color=COLOR_AMBER,
                line_width=1.5,
                annotation_text="Kaiser cutoff (1.0)",
                annotation_font=dict(family="Fira Code, monospace", size=10, color=COLOR_AMBER),
            )
            _style_plotly_fig(
                fig_scree,
                title="Scree Plot (How Many Distinct Topics Exist?)",
                height=390,
            )
            fig_scree.update_layout(xaxis_title="Factor / Component", yaxis_title="Eigenvalue")
            st.plotly_chart(fig_scree, width="stretch", config=PLOTLY_CONFIG)
            _render_chart_callout(
                "What This Scree Plot Shows & What To Do",
                "Plots how much real signal each topic captures, from largest to smallest. Points sitting above the amber dashed line (1.0) represent genuine distinct themes in your data.",
                "Count the dots above the dashed line and compare to 'EFA Factors' in the mapper above. If they differ, adjust 'EFA Factors' to match the curve's elbow and inspect the heatmap again.",
            )

    with tab_items:
        st.subheader("Plain-English Item Diagnostics & Rewrite Coach")
        st.caption(
            "Every question is checked automatically for low signal or overlap between two topics. "
            "Fix flagged items first — they are the #1 cause of muddy survey scores."
        )
        if result.flagged_items:
            st.warning(f"{len(result.flagged_items)} item(s) flagged for review before publishing your final report.")
            for item in result.flagged_items:
                item_name = html.escape(str(item["Item"]))
                diag_flag = html.escape(str(item["Diagnostic Flag"]))
                prim_factor = html.escape(str(item["Primary Factor"]))
                guidance = html.escape(str(item["Rewrite Guidance"]))
                label_hint = DEMO_ITEM_LABELS.get(str(item["Item"]), "")
                hint_html = (
                    f'<div class="diag-wording">Wording: {html.escape(label_hint)}</div>'
                    if label_hint
                    else ""
                )
                card_html = (
                    '<div class="diag-card">'
                    '<div class="diag-head">'
                    f'<span class="diag-item">{item_name}</span>'
                    f'<span class="diag-badge">{diag_flag}</span>'
                    f'<span class="diag-stats">Primary: {prim_factor} ({item["Primary |Loading|"]:.2f}) '
                    f'| Secondary: {item["Secondary |Loading|"]:.2f}</span>'
                    "</div>"
                    f"{hint_html}"
                    f'<div class="diag-body">{guidance}</div>'
                    "</div>"
                )
                st.markdown(card_html, unsafe_allow_html=True)
        else:
            st.success("All items passed loading and item-total thresholds cleanly.")

        st.dataframe(result.item_diagnostics, width="stretch", hide_index=True)

    with tab_data:
        st.subheader("Cleaned Survey Export & Statistical Appendix")
        if is_pro:
            st.success("Pro license active: full cleaned dataset CSV and PDF Statistical Appendix unlocked.")
            col_a, col_b = st.columns(2)
            with col_a:
                csv_bytes = result.cleaned_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label=f"Download Full Cleaned CSV ({result.clean_rows:,} rows)",
                    data=csv_bytes,
                    file_name="surveyclean_cleaned_data.csv",
                    mime="text/csv",
                    type="primary",
                    width="stretch",
                )
            with col_b:
                pdf_bytes = generate_pdf_appendix(result, project_title=project_title)
                st.download_button(
                    label="Download PDF Statistical Appendix",
                    data=pdf_bytes,
                    file_name="surveyclean_statistical_appendix.pdf",
                    mime="application/pdf",
                    width="stretch",
                )
            st.caption(f"Previewing first 250 of {result.clean_rows:,} cleaned rows.")
            st.dataframe(result.cleaned_df.head(250), width="stretch", hide_index=True)
        else:
            st.info(
                "Free tier shows full diagnostics and the **top 100 cleaned rows**. "
                "Activate a Pro license key in the sidebar to download the "
                f"full {result.clean_rows:,}-row cleaned CSV and the PDF Statistical Appendix."
            )
            st.dataframe(result.cleaned_df.head(100), width="stretch", hide_index=True)


def main() -> None:
    # Auto-load the built-in demo dataset on first visit (never overwrites user uploads)
    if "survey_df" not in st.session_state:
        st.session_state["survey_df"] = generate_demo_survey(n_rows=2500, seed=42)
        st.session_state["survey_source"] = "demo"
        st.session_state.pop("survey_audit_result", None)

    with st.sidebar:
        st.markdown("### SurveyClean AI")
        st.caption("Upload your own CSV/Excel export or explore the pre-loaded 2,500-row benchmark.")
        project_title = st.text_input(
            "Audit Report Title",
            value="NGO Platform UX Psychometric Audit",
            help="Appears on the cover of your exported PDF Statistical Appendix.",
        )
        st.caption("Changes the heading printed on your executive PDF report.")

        st.markdown(
            '<div class="tier-summary"><strong>Free vs. Pro:</strong> Free includes full charts, reliability gauges, '
            "rewrite advice, and the top 100 clean rows. Pro unlocks the full cleaned CSV download and PDF Statistical Appendix.</div>",
            unsafe_allow_html=True,
        )

    license_status = render_license_sidebar(
        app_key="surveyclean-ai",
        product_name="SurveyClean AI Pro",
        price_label="$19/audit or $49/mo",
        unlocked_perks="full cleaned CSV export + PDF Statistical Appendix",
    )

    tier_label = "TIER: PRO" if license_status.is_pro else "TIER: FREE"
    dot_class = "status-dot pro" if license_status.is_pro else "status-dot"
    header_html = (
        '<div class="cmd-header">'
        '<div class="cmd-brand">'
        f'<div class="cmd-icon">{SURVEYCLEAN_ICON_SVG}</div>'
        '<div>'
        '<h1 class="cmd-title">SurveyClean AI</h1>'
        '<p class="cmd-subtitle">Spot fake or rushed survey answers, check question reliability, and get plain-English rewrite tips.</p>'
        "</div>"
        "</div>"
        f'<div class="status-chip"><span class="{dot_class}"></span>{tier_label}</div>'
        "</div>"
    )
    st.markdown(header_html, unsafe_allow_html=True)

    _render_guide_banner()

    col_up, col_demo = st.columns([2.2, 1.0])
    with col_up:
        uploaded = st.file_uploader(
            "Upload your survey CSV or Excel file (optional — demo is already loaded)",
            type=["csv", "xlsx", "xls"],
            help=f"Required: {EXPECTED_SURVEY_COLUMNS}",
        )
        st.caption("Accepts standard exports from Google Forms, Qualtrics, SurveyMonkey, KoboToolbox, or Excel.")
    with col_demo:
        st.write("")
        if st.button(
            "Reload Demo Dataset (2,500 rows)",
            type="secondary",
            width="stretch",
            help="Discards any custom upload and resets to the built-in 2,500-row NGO/UX benchmark survey.",
        ):
            st.session_state["survey_df"] = generate_demo_survey(n_rows=2500, seed=42)
            st.session_state["survey_source"] = "demo"
            st.session_state.pop("survey_audit_result", None)
        st.caption("Restores the built-in sample survey and re-runs every check.")

    if uploaded is not None:
        token = f"{uploaded.name}:{uploaded.size}"
        if st.session_state.get("survey_source") != token:
            loaded_df, err_msg = _load_uploaded_file(uploaded)
            if err_msg is not None:
                st.error(err_msg)
            else:
                st.session_state["survey_df"] = loaded_df
                st.session_state["survey_source"] = token
                st.session_state.pop("survey_audit_result", None)
                st.success(f"Loaded '{uploaded.name}' ({len(loaded_df):,} rows, {len(loaded_df.columns)} columns).")

    df: pd.DataFrame = st.session_state["survey_df"]
    is_demo = st.session_state.get("survey_source") == "demo"
    source_label = "ACTIVE DATA: Built-in Demo NGO/UX Survey (2,500 rows)" if is_demo else f"ACTIVE DATA: Custom Upload ({len(df):,} rows)"
    st.markdown(f'<div class="source-note">{html.escape(source_label)}</div>', unsafe_allow_html=True)

    all_cols = list(df.columns)
    numeric_cols = [c for c in all_cols if pd.api.types.is_numeric_dtype(df[c])]

    with st.expander("Column Mapper & Quality Thresholds (Customize Rules)", expanded=not is_demo):
        st.caption("Already configured automatically for the demo dataset. Adjust only if you upload your own file or want stricter cleaning rules.")
        c1, c2, c3 = st.columns(3)
        default_id = "respondent_id" if "respondent_id" in all_cols else all_cols[0]
        id_col = c1.selectbox(
            "Respondent ID column",
            options=all_cols,
            index=all_cols.index(default_id),
            help="Unique ID column used to label rows in the cleaned export.",
        )
        c1.caption("Labels each row so you can trace flagged respondents.")

        time_options = ["(None)"] + numeric_cols
        default_time = "completion_seconds" if "completion_seconds" in numeric_cols else "(None)"
        time_choice = c2.selectbox(
            "Completion time column (seconds)",
            options=time_options,
            index=time_options.index(default_time),
            help="Optional duration column used to detect respondents who rushed through the survey.",
        )
        c2.caption("Choose '(None)' if your file does not record finish time.")
        time_col = None if time_choice == "(None)" else time_choice

        scale_preset = c3.selectbox(
            "Likert Scale Range",
            options=["1 - 5", "1 - 7", "0 - 10"],
            index=0,
            help="Lowest and highest possible rating numbers on your survey questions.",
        )
        c3.caption("Sets the exact midpoint used to flip reverse-coded items.")
        scale_min, scale_max = [float(x.strip()) for x in scale_preset.split("-")]

        default_items = [c for c in numeric_cols if c != time_col]
        if is_demo:
            demo_flat = [c for cols in DEMO_CONSTRUCTS.values() for c in cols if c in df.columns]
            default_items = demo_flat

        item_cols = st.multiselect(
            "Likert Scale Item Columns",
            options=all_cols,
            default=default_items,
            help="Select all numeric rating-scale question columns to audit together.",
        )
        st.caption("Include every question scored on the rating scale above; exclude IDs and demographics.")

        default_rev = (
            [c for c in DEMO_REVERSE_ITEMS if c in item_cols]
            if is_demo
            else [c for c in item_cols if str(c).upper().endswith("_R")]
        )
        reverse_cols = st.multiselect(
            "Reverse-Coded Items",
            options=item_cols,
            default=default_rev,
            help="Negatively worded questions (e.g., 'The app is confusing') where a high score means a bad experience.",
        )
        st.caption("Selected questions are flipped automatically so 'high' always means positive.")

        default_construct_map = DEMO_CONSTRUCTS if is_demo else infer_default_constructs(item_cols)
        construct_text = st.text_area(
            "Construct Grouping (one per line: TopicName: item1, item2, ...)",
            value=_format_construct_text(default_construct_map),
            height=115,
            help="Maps which survey questions belong to each topic so Cronbach's alpha is scored per topic.",
        )
        st.caption("Group related questions under a plain topic label to get one reliability gauge per topic.")

        t1, t2, t3, t4 = st.columns(4)
        speeder_sec = t1.slider(
            "Speeder cutoff (sec)",
            min_value=10,
            max_value=300,
            value=60,
            step=5,
            help="Anyone finishing faster than this many seconds is flagged and removed as a speeder.",
        )
        t1.caption("Move right to enforce a stricter reading-time rule (removes more rushers).")

        straight_sd = t2.slider(
            "Straight-liner max SD",
            min_value=0.0,
            max_value=0.60,
            value=0.25,
            step=0.05,
            help="Flags respondents whose ratings vary less than this Standard Deviation across the survey.",
        )
        t2.caption("Move right to catch respondents clicking almost the same number repeatedly.")

        contra_diff = t3.slider(
            "Contradiction gap",
            min_value=1.0,
            max_value=4.0,
            value=2.0,
            step=0.25,
            help="Flags anyone whose average score on normal vs. flipped questions differs by more than this gap.",
        )
        t3.caption("Move left to flag milder self-contradictions; move right to only drop extreme ones.")

        parsed_constructs = _parse_construct_text(construct_text, item_cols)
        max_k = max(1, len(item_cols) - 1)
        default_k = max(1, min(len(parsed_constructs), max_k))
        n_factors = t4.number_input(
            "EFA Factors",
            min_value=1,
            max_value=max_k,
            value=default_k,
            step=1,
            help="Number of distinct topic columns shown in the Factor Loading heatmap.",
        )
        t4.caption("Set this to the number of themes your survey was built to measure.")

    auto_run = is_demo and "survey_audit_result" not in st.session_state
    clicked_run = st.button(
        "Re-run Psychometric Audit" if "survey_audit_result" in st.session_state else "Run Psychometric Audit",
        type="primary",
        help="Re-screens every response and updates all gauges, charts, and rewrite advice using the settings above.",
    )

    if clicked_run or auto_run:
        sel_err = _validate_audit_selection(df, item_cols, parsed_constructs)
        if sel_err is not None:
            st.error(sel_err)
        else:
            try:
                with st.spinner("Screening responders, computing Cronbach's alpha, and running Varimax EFA..."):
                    result = run_psychometric_audit(
                        df=df,
                        id_col=id_col,
                        time_col=time_col,
                        item_cols=item_cols,
                        reverse_cols=reverse_cols,
                        constructs=parsed_constructs,
                        scale_min=scale_min,
                        scale_max=scale_max,
                        speeder_seconds=float(speeder_sec),
                        straightline_std=float(straight_sd),
                        contra_diff_threshold=float(contra_diff),
                        n_factors=int(n_factors),
                    )
                st.session_state["survey_audit_result"] = result
            except Exception as exc:
                st.error(
                    f"Could not complete the audit with these column settings ({exc}). "
                    "Verify that all selected item columns contain valid numbers and try again.\n\n"
                    f"Expected columns: {EXPECTED_SURVEY_COLUMNS}\n"
                    f"Example row: {EXAMPLE_SURVEY_ROW}"
                )

    if "survey_audit_result" in st.session_state:
        _render_results(st.session_state["survey_audit_result"], license_status.is_pro, project_title)

    st.markdown("---")
    _render_glossary()


if __name__ == "__main__":
    main()
