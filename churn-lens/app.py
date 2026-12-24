"""ChurnLens - Behavioral Churn & Onboarding Diagnostic SaaS."""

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

APP_DIR = Path(__file__).resolve().parent
MICRO_SAAS_DIR = APP_DIR.parent
if str(MICRO_SAAS_DIR) not in sys.path:
    sys.path.insert(0, str(MICRO_SAAS_DIR))
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from core import (  # noqa: E402
    DEFAULT_BEHAVIORAL_LABELS,
    build_action_plan_markdown,
    compute_km_curve,
    discover_aha_moments,
    generate_action_plan_pdf,
    generate_demo_saas_cohort,
    prepare_cohort_df,
    train_churn_model_and_shap,
)
from shared.licensing import render_license_sidebar  # noqa: E402

st.set_page_config(
    page_title="ChurnLens | Behavioral Retention Diagnostic",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="expanded",
)

ACCENT = "#818CF8"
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
COLOR_SKY = "#38BDF8"

PLOTLY_CONFIG = {"displayModeBar": False}

MIN_COHORT_ROWS = 30
EXPECTED_CHURN_COLUMNS = (
    "user_id, signup_date, last_active_date, churned (0 = retained, 1 = churned), "
    "and at least 1 numeric early-activity column (e.g., core_actions_day1, integrations_connected, team_invites_sent)"
)
EXAMPLE_CHURN_ROW = (
    "USR-000001, 2025-07-14, 2025-07-23, 1, 2, 1, 0   (ID, signup date, last active date, churned flag, event counts)"
)

CHURNLENS_ICON_SVG = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<rect x="3" y="3" width="18" height="18" rx="4" stroke="#818CF8" stroke-width="1.75"/>'
    '<path d="M6.5 8H10V11.5H13.5V15H17.5" stroke="#818CF8" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/>'
    '<circle cx="17.5" cy="15" r="1.5" fill="#22C55E"/>'
    '<path d="M6.5 17H17.5" stroke="#94A3B8" stroke-width="1.25" stroke-linecap="round" stroke-opacity="0.55"/>'
    "</svg>"
)

AHA_ICON_SVG = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<circle cx="12" cy="12" r="8.5" stroke="#818CF8" stroke-width="1.75"/>'
    '<circle cx="12" cy="12" r="3" stroke="#22C55E" stroke-width="1.75"/>'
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
    --accent: #818CF8;
    --accent-soft: rgba(129, 140, 248, 0.12);
    --accent-border: rgba(129, 140, 248, 0.35);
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

::selection { background: rgba(129, 140, 248, 0.30); color: #F8FAFC; }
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

h1, h2, h3, h4, .stMarkdown p, label { font-family: var(--font-ui); }
h2, h3 { color: var(--text-primary); font-weight: 600; letter-spacing: -0.015em; }
.stCaption, [data-testid="stCaptionContainer"] { color: var(--text-secondary) !important; }

section[data-testid="stSidebar"] {
    background-color: #0E121B;
    border-right: 1px solid var(--border-hairline);
}
section[data-testid="stSidebar"] hr { border-color: var(--border-hairline); }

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
.cmd-brand { display: flex; align-items: center; gap: 0.85rem; min-width: 0; }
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
.status-dot { width: 7px; height: 7px; border-radius: 999px; background-color: var(--text-muted); }
.status-dot.pro { background-color: var(--emerald); }

/* 3-Column Plain-English Guide Banner */
.guide-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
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
.guide-text strong { color: var(--text-primary); font-weight: 600; }
.guide-note { margin-top: 0.28rem; font-family: var(--font-ui); font-size: 0.78rem; color: var(--text-secondary); }

/* KPI strip */
.kpi-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    background-color: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 10px;
    overflow: hidden;
    margin: 0.4rem 0 1rem 0;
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

/* Primary signal readout panel */
.aha-panel {
    background-color: var(--bg-surface);
    border: 1px solid var(--accent-border);
    border-radius: 10px;
    padding: 0.95rem 1.2rem;
    margin: 0.25rem 0 1.15rem 0;
}
.aha-row { display: flex; align-items: center; gap: 0.55rem; margin-bottom: 0.3rem; }
.aha-tag {
    font-family: var(--font-ui);
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--accent);
}
.aha-headline {
    font-family: var(--font-ui);
    font-size: 1.12rem;
    font-weight: 600;
    line-height: 1.35;
    color: var(--text-primary);
}
.aha-highlight {
    font-family: var(--font-mono);
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    color: var(--emerald);
}
.aha-meta {
    margin-top: 0.35rem;
    font-family: var(--font-mono);
    font-size: 0.76rem;
    font-variant-numeric: tabular-nums;
    color: var(--text-secondary);
}
.aha-explain {
    margin-top: 0.3rem;
    font-family: var(--font-ui);
    font-size: 0.80rem;
    color: var(--text-secondary);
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
.sl-callout-body strong { font-weight: 600; color: var(--text-primary); }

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

/* Glossary */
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
.glossary-term { font-family: var(--font-ui); font-size: 0.84rem; font-weight: 600; color: var(--accent); margin-bottom: 0.2rem; }
.glossary-def { font-family: var(--font-ui); font-size: 0.81rem; line-height: 1.44; color: var(--text-secondary); }

@media (max-width: 900px) {
    .cmd-header { flex-direction: column; align-items: flex-start; }
    .guide-grid { grid-template-columns: 1fr; }
    .guide-cell { border-right: none; border-bottom: 1px solid var(--border-hairline); }
    .guide-cell:last-child { border-bottom: none; }
    .kpi-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .kpi-cell { border-bottom: 1px solid var(--border-hairline); }
    .glossary-grid { grid-template-columns: 1fr; }
}

div[data-testid="stPlotlyChart"] {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 10px;
    padding: 0.35rem 0.45rem;
}
div[data-testid="stExpander"] details {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 10px;
}
div[data-testid="stExpander"] summary { font-family: var(--font-ui); font-weight: 600; color: var(--text-primary); }
div[data-testid="stFileUploaderDropzone"] {
    background-color: var(--bg-surface);
    border: 1px dashed var(--border-strong);
    border-radius: 10px;
}
button[data-baseweb="tab"] {
    font-family: var(--font-ui) !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    color: var(--text-secondary) !important;
    padding: 0.55rem 0.9rem !important;
}
button[data-baseweb="tab"][aria-selected="true"] { color: var(--text-primary) !important; font-weight: 600 !important; }
div[data-baseweb="tab-list"] { border-bottom: 1px solid var(--border-hairline) !important; gap: 0.3rem; }
div[data-baseweb="tab-highlight"] { background-color: var(--accent) !important; height: 2px !important; }
button[kind="primary"] {
    background-color: var(--accent) !important;
    color: #0B0E14 !important;
    border: 1px solid var(--accent) !important;
    font-family: var(--font-ui) !important;
    font-weight: 600 !important;
    border-radius: 7px !important;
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
div[data-testid="stDataFrame"] { border: 1px solid var(--border-hairline); border-radius: 8px; overflow: hidden; }
div[data-testid="stAlert"] {
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border-hairline) !important;
    border-radius: 8px !important;
    color: var(--text-primary) !important;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _style_plotly_fig(
    fig: go.Figure,
    title: Optional[str] = None,
    height: int = 380,
    show_legend: bool = True,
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
        margin=dict(l=52, r=24, t=54 if title else 24, b=46),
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
        '<div class="guide-text">Teams guess why new users leave during onboarding. This app pinpoints the exact early habit that predicts who stays long-term and highlights which accounts are at risk today.</div>'
        "</div>"
        '<div class="guide-cell">'
        '<div class="guide-heading">What Data Goes In</div>'
        '<div class="guide-text">A CSV with <strong>user_id</strong>, <strong>signup_date</strong>, <strong>last_active_date</strong>, <strong>churned</strong> (1 = left, 0 = stayed), and numeric <strong>early-activity counts</strong> (e.g., invites sent, integrations connected).</div>'
        '<div class="guide-note">A realistic 10,000-user SaaS cohort is pre-loaded so every chart works immediately.</div>'
        "</div>"
        '<div class="guide-cell">'
        '<div class="guide-heading">What You Get Out</div>'
        '<div class="guide-text">Your #1 <strong>Aha! Moment</strong> rule, survival curves, ranked <strong>churn risk drivers</strong>, and a downloadable <strong>30-Day Retention Action Plan PDF</strong> plus scored risk CSV (Pro).</div>'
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
    """Render a cohesive hairline-ruled KPI telemetry strip with plain-English notes."""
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


def _load_and_validate_cohort(uploaded_file) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Safely load a CSV or Excel cohort file with friendly validation messages."""
    name = str(uploaded_file.name).lower()
    try:
        if name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        elif name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(uploaded_file)
        else:
            return None, (
                f"Unsupported file format '{uploaded_file.name}'. Please upload a .csv, .xlsx, or .xls file.\n\n"
                f"Expected columns: {EXPECTED_CHURN_COLUMNS}\n"
                f"Example row: {EXAMPLE_CHURN_ROW}"
            )
    except pd.errors.EmptyDataError:
        return None, (
            "The uploaded file is empty (no rows or headers found).\n\n"
            f"Expected columns: {EXPECTED_CHURN_COLUMNS}\n"
            f"Example row: {EXAMPLE_CHURN_ROW}"
        )
    except pd.errors.ParserError:
        return None, (
            "Could not parse the file structure. Check commas and column headers (export as standard UTF-8 CSV).\n\n"
            f"Expected columns: {EXPECTED_CHURN_COLUMNS}\n"
            f"Example row: {EXAMPLE_CHURN_ROW}"
        )
    except UnicodeDecodeError:
        return None, (
            "Could not decode text characters. Please re-save your file as UTF-8 CSV and upload again.\n\n"
            f"Expected columns: {EXPECTED_CHURN_COLUMNS}\n"
            f"Example row: {EXAMPLE_CHURN_ROW}"
        )
    except Exception:
        return None, (
            f"Unable to read '{uploaded_file.name}'. Confirm it is a valid, unencrypted CSV or Excel file.\n\n"
            f"Expected columns: {EXPECTED_CHURN_COLUMNS}\n"
            f"Example row: {EXAMPLE_CHURN_ROW}"
        )

    if len(df) < MIN_COHORT_ROWS:
        return None, (
            f"Found only {len(df)} row(s). Churn diagnostics need at least {MIN_COHORT_ROWS} users "
            "to compare retained vs. churned groups reliably.\n\n"
            f"Expected columns: {EXPECTED_CHURN_COLUMNS}\n"
            f"Example row: {EXAMPLE_CHURN_ROW}"
        )

    if len(df.columns) < 5:
        return None, (
            f"Found only {len(df.columns)} column(s). At least 5 columns are required "
            "(user ID, signup date, last active date, churned flag, and at least one numeric activity count).\n\n"
            f"Expected columns: {EXPECTED_CHURN_COLUMNS}\n"
            f"Example row: {EXAMPLE_CHURN_ROW}"
        )

    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if len(numeric_cols) < 2:
        return None, (
            "Found fewer than 2 numeric columns. Make sure 'churned' is 0/1 and early product actions "
            "are stored as numbers.\n\n"
            f"Expected columns: {EXPECTED_CHURN_COLUMNS}\n"
            f"Example row: {EXAMPLE_CHURN_ROW}"
        )

    return df, None


def _validate_cohort_mapping(
    df: pd.DataFrame,
    user_col: str,
    signup_col: str,
    active_col: str,
    churn_col: str,
    feature_cols: List[str],
) -> Optional[str]:
    """Validate selected columns before running survival and churn modeling."""
    if len({user_col, signup_col, active_col, churn_col}) < 4:
        return (
            "Each role (User ID, Signup Date, Last Active Date, Churned Flag) must be mapped to a different column.\n\n"
            f"Example row: {EXAMPLE_CHURN_ROW}"
        )
    if not feature_cols:
        return (
            "Select at least 1 numeric column under 'Behavioral Event Count Features' so the model can discover "
            "Aha! Moments and churn risk drivers.\n\n"
            f"Example row: {EXAMPLE_CHURN_ROW}"
        )
    non_num = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(df[c])]
    if non_num:
        return (
            f"These feature columns are not numeric: {', '.join(non_num)}. "
            "Select numeric event counts only.\n\n"
            f"Example row: {EXAMPLE_CHURN_ROW}"
        )
    s_dates = pd.to_datetime(df[signup_col], errors="coerce")
    a_dates = pd.to_datetime(df[active_col], errors="coerce")
    if s_dates.notna().sum() < MIN_COHORT_ROWS or a_dates.notna().sum() < MIN_COHORT_ROWS:
        return (
            f"Dates in '{signup_col}' or '{active_col}' could not be read. "
            "Use standard date formatting like YYYY-MM-DD (for example: 2025-07-14).\n\n"
            f"Example row: {EXAMPLE_CHURN_ROW}"
        )
    churn_vals = pd.to_numeric(df[churn_col], errors="coerce").dropna()
    if churn_vals.nunique() < 2:
        return (
            f"Column '{churn_col}' must contain both 0 (still active) and 1 (churned) values so we can compare "
            "stayers against leavers.\n\n"
            f"Example row: {EXAMPLE_CHURN_ROW}"
        )
    return None


def _plot_km_curves(curves: List[pd.DataFrame], title: str) -> go.Figure:
    palette = [
        (ACCENT, "rgba(129, 140, 248, 0.12)"),
        (COLOR_EMERALD, "rgba(34, 197, 94, 0.12)"),
        (COLOR_AMBER, "rgba(245, 158, 11, 0.12)"),
        (COLOR_SKY, "rgba(56, 189, 248, 0.12)"),
    ]
    fig = go.Figure()
    for idx, cdf in enumerate(curves):
        color, fill_color = palette[idx % len(palette)]
        group_name = str(cdf["group"].iloc[0])
        fig.add_trace(
            go.Scatter(
                x=cdf["day"],
                y=cdf["survival"] * 100.0,
                mode="lines",
                line=dict(color=color, width=2.4, shape="hv"),
                name=group_name,
                hovertemplate="Day %{x}: %{y:.1f}% retained<extra>" + html.escape(group_name) + "</extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=pd.concat([cdf["day"], cdf["day"].iloc[::-1]]),
                y=pd.concat([cdf["ci_upper"] * 100.0, cdf["ci_lower"].iloc[::-1] * 100.0]),
                fill="toself",
                fillcolor=fill_color,
                line=dict(color="rgba(0,0,0,0)"),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    _style_plotly_fig(fig, title=title, height=390, show_legend=len(curves) > 1)
    fig.update_layout(
        xaxis_title="Days Since Signup",
        yaxis_title="Retention Rate (%)",
        yaxis=dict(range=[0, 102]),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(family="Fira Sans, sans-serif", size=11, color=TEXT_SECONDARY),
        ),
    )
    return fig


def _render_glossary() -> None:
    """Render the expandable plain-English glossary at the bottom of the app."""
    terms = [
        ("Kaplan-Meier Survival Curve", "Shows the percentage of users who are still active at each day after signup. A flat, high line is great; a steep early drop means users are quitting during onboarding."),
        ("Retention Rate", "The share of users from a starting group who have not churned by a given day. Higher is better."),
        ("Observed Churn Rate", "Percentage of accounts in your uploaded dataset marked as churned (1). Under 15-25% is healthy for mature B2B SaaS; over 35% signals an urgent onboarding or value leak."),
        ("Aha! Moment", "The specific early product milestone (e.g., connecting 2 integrations or sending 3 invites) where users who hit it stay dramatically longer than those who miss it."),
        ("Lift Multiplier (x)", "How many times more likely users are to stay if they hit an Aha! Moment versus missing it. A 2.0x lift means double the retention rate."),
        ("Gap (pp / Percentage Points)", "Raw percentage-point difference in retention between users who reached a milestone and those who did not (e.g., 70% minus 40% = 30 pp)."),
        ("Reach (%)", "Share of your total cohort who currently achieve the milestone. Low reach paired with high lift is your biggest growth opportunity."),
        ("Log-Rank p-Value", "Checks whether the gap between two survival curves could happen by pure chance. Below 0.05 means the difference is real; tiny numbers like 1e-12 mean very high confidence."),
        ("Evaluation Horizon (Days)", "Which day after signup (Day 7, Day 30, Day 60, etc.) is used to judge whether early habits actually drove users to stick around."),
        ("XGBoost (Churn Classifier)", "A machine-learning model that scans every user's early behavior to score their probability of leaving (0% to 100%)."),
        ("ROC-AUC", "A 0.50-to-1.00 accuracy score measuring how well the churn model separates future leavers from stayers. 0.50 is coin-flip guessing; 0.70+ is solid; 0.80+ is strong."),
        ("SHAP Driver & Mean |SHAP|", "Breaks down which early actions pushed the churn risk score up or down for every user. Higher Mean |SHAP| means that behavior matters more overall."),
        ("Beeswarm Plot", "Each dot is one user. Dots on the right push risk higher (more likely to churn); dots on the left pull risk down (more likely to stay). Color shows low (blue) vs. high (red) activity count."),
        ("High-Risk Tier", "Users scored by the model as having the highest probability of cancelling — the shortlist your customer success team should contact first."),
    ]
    cards = "".join(
        '<div class="glossary-item">'
        f'<div class="glossary-term">{html.escape(term)}</div>'
        f'<div class="glossary-def">{html.escape(defn)}</div>'
        "</div>"
        for term, defn in terms
    )
    with st.expander("Plain-English Glossary (Zero Math Required)"):
        st.caption("Plain-English explanations for every metric, curve, and model output on this page.")
        st.markdown(f'<div class="glossary-grid">{cards}</div>', unsafe_allow_html=True)


def main() -> None:
    # Auto-load demo cohort on first visit (never overwrites user uploads)
    if "churn_raw_df" not in st.session_state:
        st.session_state["churn_raw_df"] = generate_demo_saas_cohort(n_users=10000, seed=42)
        st.session_state["churn_source"] = "demo"
        st.session_state.pop("churn_results", None)

    with st.sidebar:
        st.markdown("### ChurnLens")
        st.caption("Upload a user cohort CSV or explore the pre-loaded 10,000-user SaaS benchmark.")
        product_title = st.text_input(
            "Product / Cohort Name",
            value="Acme B2B SaaS Q4 Cohort",
            help="Title displayed on the Executive Retention Action Plan and exported PDF memo.",
        )
        st.caption("Labels your downloadable action plan for board or team sharing.")

        horizon_day = st.slider(
            "Aha! Moment Evaluation Horizon (Days)",
            min_value=7,
            max_value=90,
            value=30,
            step=7,
            help="Day after signup used to compare retention lift between users who hit a milestone and those who missed it.",
        )
        st.caption("Move left for short-trial apps (Day 7-14); move right for monthly/quarterly B2B retention (Day 30-90).")

        st.markdown(
            '<div class="tier-summary"><strong>Free vs. Pro:</strong> Free includes all survival curves, Aha! Moment discovery, '
            "SHAP drivers, and top 20 at-risk users. Pro unlocks the full 30-Day PDF Action Plan and complete scored risk CSV.</div>",
            unsafe_allow_html=True,
        )

    license_status = render_license_sidebar(
        app_key="churn-lens",
        product_name="ChurnLens Pro",
        price_label="$29/report or $79/mo",
        unlocked_perks="downloadable Executive Retention Action Plan PDF + full risk CSV",
    )

    tier_label = "TIER: PRO" if license_status.is_pro else "TIER: FREE"
    dot_class = "status-dot pro" if license_status.is_pro else "status-dot"
    header_html = (
        '<div class="cmd-header">'
        '<div class="cmd-brand">'
        f'<div class="cmd-icon">{CHURNLENS_ICON_SVG}</div>'
        '<div>'
        '<h1 class="cmd-title">ChurnLens</h1>'
        '<p class="cmd-subtitle">Pinpoint which onboarding habits keep users subscribed and see exactly who is at risk of leaving.</p>'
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
            "Upload your SaaS activity CSV or Excel file (optional — demo is already loaded)",
            type=["csv", "xlsx", "xls"],
            help=f"Required: {EXPECTED_CHURN_COLUMNS}",
        )
        st.caption("Needs user ID, signup date, last active date, churned flag (0/1), and numeric early-activity columns.")
    with col_demo:
        st.write("")
        if st.button(
            "Reload Demo Dataset (10,000 users)",
            type="secondary",
            width="stretch",
            help="Clears any custom upload and restores the built-in 10,000-user SaaS cohort.",
        ):
            st.session_state["churn_raw_df"] = generate_demo_saas_cohort(n_users=10000, seed=42)
            st.session_state["churn_source"] = "demo"
            st.session_state.pop("churn_results", None)
        st.caption("Restores the built-in cohort and refreshes every chart.")

    if uploaded is not None:
        token = f"{uploaded.name}:{uploaded.size}"
        if st.session_state.get("churn_source") != token:
            loaded_df, err_msg = _load_and_validate_cohort(uploaded)
            if err_msg is not None:
                st.error(err_msg)
            else:
                st.session_state["churn_raw_df"] = loaded_df
                st.session_state["churn_source"] = token
                st.session_state.pop("churn_results", None)
                st.success(f"Loaded '{uploaded.name}' ({len(loaded_df):,} users, {len(loaded_df.columns)} columns).")

    raw_df: pd.DataFrame = st.session_state["churn_raw_df"]
    is_demo = st.session_state.get("churn_source") == "demo"
    source_label = "ACTIVE DATA: Built-in Demo SaaS Cohort (10,000 users)" if is_demo else f"ACTIVE DATA: Custom Upload ({len(raw_df):,} users)"
    st.markdown(f'<div class="source-note">{html.escape(source_label)}</div>', unsafe_allow_html=True)

    cols = list(raw_df.columns)

    with st.expander("Cohort Column Mapping (Customize If Uploading Your Own Data)", expanded=not is_demo):
        st.caption("Pre-mapped for the demo cohort. Match each column below if your CSV uses different header names.")
        c1, c2, c3, c4 = st.columns(4)
        user_col = c1.selectbox(
            "User ID",
            cols,
            index=cols.index("user_id") if "user_id" in cols else 0,
            help="Unique account or customer identifier carried into the exported risk list.",
        )
        c1.caption("Identifies each customer row.")

        signup_col = c2.selectbox(
            "Signup Date",
            cols,
            index=cols.index("signup_date") if "signup_date" in cols else min(1, len(cols) - 1),
            help="Date the user created their account (e.g., 2025-07-14).",
        )
        c2.caption("Start clock for retention curves.")

        active_col = c3.selectbox(
            "Last Active Date",
            cols,
            index=cols.index("last_active_date") if "last_active_date" in cols else min(2, len(cols) - 1),
            help="Most recent date the user logged in or performed an action.",
        )
        c3.caption("End clock measuring customer lifespan.")

        churn_col = c4.selectbox(
            "Churned Flag (0/1)",
            cols,
            index=cols.index("churned") if "churned" in cols else min(3, len(cols) - 1),
            help="1 means the customer cancelled or went inactive; 0 means still active.",
        )
        c4.caption("1 = left, 0 = still retained.")

        excluded = {user_col, signup_col, active_col, churn_col}
        numeric_candidates = [c for c in cols if c not in excluded and pd.api.types.is_numeric_dtype(raw_df[c])]
        feature_cols = st.multiselect(
            "Behavioral Event Count Features",
            options=numeric_candidates,
            default=numeric_candidates,
            help="Numeric early-usage actions scanned to discover Aha! Moments and rank churn drivers.",
        )
        st.caption("Keep actions you can actually encourage during onboarding (e.g., invites, templates, integrations).")

    auto_run = is_demo and "churn_results" not in st.session_state
    clicked_run = st.button(
        "Re-run Retention & Churn Diagnostic" if "churn_results" in st.session_state else "Run Retention & Churn Diagnostic",
        type="primary",
        help="Recomputes survival curves, Aha! Moment thresholds, and SHAP churn risk drivers with your current horizon and columns.",
    )

    if clicked_run or auto_run:
        map_err = _validate_cohort_mapping(raw_df, user_col, signup_col, active_col, churn_col, feature_cols)
        if map_err is not None:
            st.error(map_err)
        else:
            try:
                with st.spinner("Fitting Kaplan-Meier survival curves, scanning Aha! Moment thresholds, and training churn model..."):
                    cohort_df = prepare_cohort_df(raw_df, user_col, signup_col, active_col, churn_col)
                    km_overall = compute_km_curve(cohort_df["_duration_days"], cohort_df["_event_churned"], "Overall Cohort")
                    aha_df = discover_aha_moments(cohort_df, feature_cols, horizon_day=horizon_day)
                    model_res = train_churn_model_and_shap(cohort_df, feature_cols, seed=42)

                    km_split = []
                    if not aha_df.empty:
                        top = aha_df.iloc[0]
                        vals = pd.to_numeric(cohort_df[top["feature"]], errors="coerce")
                        mask_hi = vals >= float(top["threshold"])
                        mask_lo = vals < float(top["threshold"])
                        if mask_hi.sum() >= 10 and mask_lo.sum() >= 10:
                            km_split = [
                                compute_km_curve(
                                    cohort_df.loc[mask_hi, "_duration_days"],
                                    cohort_df.loc[mask_hi, "_event_churned"],
                                    f"Hit: {top['rule']}",
                                ),
                                compute_km_curve(
                                    cohort_df.loc[mask_lo, "_duration_days"],
                                    cohort_df.loc[mask_lo, "_event_churned"],
                                    f"Below: {top['rule']}",
                                ),
                            ]

                    action_md = build_action_plan_markdown(len(cohort_df), aha_df, model_res, product_title)
                    st.session_state["churn_results"] = {
                        "cohort_size": len(cohort_df),
                        "km_overall": km_overall,
                        "km_split": km_split,
                        "aha_df": aha_df,
                        "model_res": model_res,
                        "action_md": action_md,
                    }
            except Exception as exc:
                st.error(
                    f"Could not complete the retention diagnostic ({exc}). "
                    "Check your date format (YYYY-MM-DD), 0/1 churn flag, and numeric feature columns.\n\n"
                    f"Expected columns: {EXPECTED_CHURN_COLUMNS}\n"
                    f"Example row: {EXAMPLE_CHURN_ROW}"
                )

    if "churn_results" in st.session_state:
        res = st.session_state["churn_results"]
        aha_df: pd.DataFrame = res["aha_df"]
        model_res = res["model_res"]
        high_risk_n = int((model_res.scored_df["risk_tier"] == "High Risk").sum())

        if not aha_df.empty:
            top_aha = aha_df.iloc[0]
            aha_kpi_val = f"{top_aha['lift_multiplier']:.2f}x"
            aha_kpi_sub = f"Day-{int(top_aha['horizon_day'])} retention lift"
            aha_kpi_tone = "good"
        else:
            aha_kpi_val = "N/A"
            aha_kpi_sub = "no positive threshold"
            aha_kpi_tone = ""

        _render_kpi_strip(
            [
                (
                    "Cohort Users",
                    f"{res['cohort_size']:,}",
                    "evaluated accounts",
                    "",
                    "Total unique accounts included in survival and churn scoring.",
                ),
                (
                    "Observed Churn Rate",
                    f"{model_res.churn_rate * 100:.1f}%",
                    "historical event rate",
                    "bad" if model_res.churn_rate > 0.35 else "warn",
                    "Share of users who already cancelled. Under 25% is healthy; over 35% signals urgent friction.",
                ),
                (
                    "#1 Aha! Lift",
                    aha_kpi_val,
                    aha_kpi_sub,
                    aha_kpi_tone,
                    "How much more likely users are to stay if they hit your top early habit (above 1.5x is meaningful).",
                ),
                (
                    "Classifier ROC-AUC",
                    f"{model_res.roc_auc:.3f}",
                    f"{high_risk_n:,} high-risk",
                    "info",
                    "Model accuracy spotting leavers vs. stayers. 0.50 = random; 0.70+ = solid; 0.80+ = strong.",
                ),
            ]
        )

        if not aha_df.empty:
            top_aha = aha_df.iloc[0]
            rule_safe = html.escape(str(top_aha["rule"]))
            aha_html = (
                '<div class="aha-panel">'
                f'<div class="aha-row">{AHA_ICON_SVG}<span class="aha-tag">#1 Behavioral Aha! Moment</span></div>'
                '<div class="aha-headline">'
                f'Users with <span class="aha-highlight">{rule_safe}</span> retain at '
                f'<span class="aha-highlight">{top_aha["lift_multiplier"]:.2f}x</span> '
                f'the rate on Day {int(top_aha["horizon_day"])}'
                "</div>"
                '<div class="aha-meta">'
                f'{top_aha["retention_above"]*100:.1f}% retained vs. {top_aha["retention_below"]*100:.1f}% below threshold '
                f'&middot; Reach: {top_aha["share_above_pct"]:.1f}% ({int(top_aha["n_above"]):,} users) '
                f'&middot; log-rank p = {top_aha["p_value"]:.2e}'
                "</div>"
                '<div class="aha-explain">'
                "<strong>In plain English:</strong> Guide new signups toward this milestone first during onboarding. "
                "Low Reach % with high Lift means big untapped retention upside; p below 0.05 means this pattern is real, not luck."
                "</div>"
                "</div>"
            )
            st.markdown(aha_html, unsafe_allow_html=True)

        tab_km, tab_aha, tab_shap, tab_plan = st.tabs(
            ["Kaplan-Meier Retention", "Aha! Threshold Sweep", "SHAP Churn Drivers", "Action Plan & Export"]
        )

        with tab_km:
            if res["km_split"]:
                st.plotly_chart(
                    _plot_km_curves(res["km_split"], "Kaplan-Meier Retention Split by #1 Aha! Moment"),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                )
                _render_chart_callout(
                    "What This Chart Shows & What To Do",
                    "Compares survival over time for users who reached your #1 Aha! Moment versus those who did not. A wider gap between the two lines means the habit strongly protects against churn.",
                    "Make reaching this milestone step 1 of your onboarding checklist, welcome email, and in-app walkthrough — especially before the steepest early drop-off day.",
                )
            st.plotly_chart(
                _plot_km_curves([res["km_overall"]], "Overall Cohort Kaplan-Meier Survival Curve"),
                width="stretch",
                config=PLOTLY_CONFIG,
            )
            _render_chart_callout(
                "What This Chart Shows & What To Do",
                "Tracks the percentage of all signups still active each day after joining. Shaded bands show statistical confidence.",
                "Spot where the curve bends steeply downward (often Day 7-21). Schedule proactive check-ins or automated nudges 2 to 3 days before that cliff.",
            )

        with tab_aha:
            st.subheader("Ranked Behavioral Threshold Candidates")
            if aha_df.empty:
                st.info("No positive-lift behavioral threshold met the minimum sample-share filter. Try adjusting the Horizon slider in the sidebar.")
            else:
                fig_lift = px.bar(
                    aha_df.sort_values("lift_multiplier", ascending=True),
                    x="lift_multiplier",
                    y="rule",
                    orientation="h",
                    color="abs_diff_pp",
                    color_continuous_scale=[[0.0, "#312E81"], [0.5, ACCENT], [1.0, COLOR_EMERALD]],
                    labels={
                        "lift_multiplier": "Retention Lift Multiplier (x)",
                        "rule": "Threshold Rule",
                        "abs_diff_pp": "Gap (pp)",
                    },
                )
                fig_lift.update_traces(
                    marker_line_width=0,
                    hovertemplate="%{y}: %{x:.2f}x lift<extra></extra>",
                )
                _style_plotly_fig(
                    fig_lift,
                    title="Retention Lift Multiplier Across Discovered Behavioral Thresholds",
                    height=max(320, 44 * len(aha_df)),
                    show_legend=False,
                )
                fig_lift.update_layout(
                    coloraxis_colorbar=dict(
                        title=dict(text="Gap (pp)", font=dict(family="Fira Sans, sans-serif", size=11, color=TEXT_SECONDARY)),
                        tickfont=dict(family="Fira Code, monospace", size=10, color=TEXT_SECONDARY),
                    ),
                )
                st.plotly_chart(fig_lift, width="stretch", config=PLOTLY_CONFIG)
                _render_chart_callout(
                    "What This Chart Shows & What To Do",
                    "Ranks every tested habit by how much it multiplies retention. Longer green bars mean both high lift multiplier and a large percentage-point gap in staying active.",
                    "Pick 1 or 2 top bars that your product team can influence in Week 1 and A/B test a guided setup flow that helps more users cross those exact counts.",
                )

                display_aha = aha_df[
                    ["rule", "horizon_day", "retention_above", "retention_below", "lift_multiplier", "share_above_pct", "p_value"]
                ].copy()
                display_aha["retention_above"] = (display_aha["retention_above"] * 100).round(1).astype(str) + "%"
                display_aha["retention_below"] = (display_aha["retention_below"] * 100).round(1).astype(str) + "%"
                display_aha["p_value"] = display_aha["p_value"].map(lambda p: f"{p:.2e}")
                st.dataframe(display_aha, width="stretch", hide_index=True)

        with tab_shap:
            st.subheader(f"Churn Risk Drivers ({model_res.model_name} | {model_res.shap_engine})")
            left, right = st.columns([1.0, 1.25])
            with left:
                imp_plot = model_res.importance_df.sort_values("mean_abs_shap", ascending=True)
                fig_imp = px.bar(
                    imp_plot,
                    x="mean_abs_shap",
                    y="label",
                    orientation="h",
                    color="direction",
                    color_discrete_map={
                        "Increases churn risk": COLOR_CRIMSON,
                        "Reduces churn risk (Retains)": COLOR_EMERALD,
                        "Mixed / nonlinear": ACCENT,
                    },
                    labels={"mean_abs_shap": "Mean |SHAP| Impact", "label": "Feature"},
                )
                fig_imp.update_traces(marker_line_width=0)
                _style_plotly_fig(
                    fig_imp,
                    title="Global Feature Importance (Mean |SHAP|)",
                    height=395,
                    show_legend=True,
                )
                fig_imp.update_layout(
                    legend=dict(
                        orientation="h",
                        yanchor="top",
                        y=-0.20,
                        x=0,
                        title=dict(text=""),
                        font=dict(family="Fira Sans, sans-serif", size=11, color=TEXT_SECONDARY),
                    ),
                    margin=dict(l=52, r=20, t=48, b=82),
                )
                st.plotly_chart(fig_imp, width="stretch", config=PLOTLY_CONFIG)
                _render_chart_callout(
                    "What This Chart Shows & What To Do",
                    "Ranks which behaviors have the biggest overall impact on whether a user stays (green) or leaves (red). Longer bars matter more.",
                    "Start by reducing top red drivers (like early support tickets) and accelerating top green drivers (like completed onboarding actions).",
                )

            with right:
                if not model_res.shap_sample_df.empty:
                    rng = np.random.default_rng(7)
                    df_bee = model_res.shap_sample_df.copy()
                    feat_order = list(model_res.importance_df["label"].head(6))[::-1]
                    y_map = {name: i for i, name in enumerate(feat_order)}
                    df_bee["y_jitter"] = df_bee["feature_label"].map(y_map) + rng.uniform(-0.24, 0.24, size=len(df_bee))
                    fig_bee = px.scatter(
                        df_bee,
                        x="shap_value",
                        y="y_jitter",
                        color="feature_norm",
                        color_continuous_scale=[[0.0, COLOR_SKY], [0.5, ACCENT], [1.0, COLOR_CRIMSON]],
                        hover_data={
                            "feature_label": True,
                            "feature_raw": True,
                            "shap_value": ":.3f",
                            "y_jitter": False,
                            "feature_norm": False,
                        },
                        labels={
                            "shap_value": "SHAP Value (+ Higher Churn Risk)",
                            "feature_norm": "Feature (Norm)",
                        },
                    )
                    fig_bee.update_traces(marker=dict(size=6, opacity=0.78))
                    fig_bee.add_vline(x=0, line_dash="dash", line_color=BORDER_STRONG, line_width=1.4)
                    _style_plotly_fig(
                        fig_bee,
                        title="SHAP Beeswarm Summary (Top 6 Drivers)",
                        height=395,
                        show_legend=False,
                    )
                    fig_bee.update_layout(
                        yaxis=dict(
                            tickmode="array",
                            tickvals=list(range(len(feat_order))),
                            ticktext=feat_order,
                            title="",
                        ),
                        coloraxis_colorbar=dict(
                            title=dict(text="Value", font=dict(family="Fira Sans, sans-serif", size=11, color=TEXT_SECONDARY)),
                            tickfont=dict(family="Fira Code, monospace", size=10, color=TEXT_SECONDARY),
                        ),
                    )
                    st.plotly_chart(fig_bee, width="stretch", config=PLOTLY_CONFIG)
                    _render_chart_callout(
                        "What This Beeswarm Shows & What To Do",
                        "Each dot is one user. Dots right of 0 raise churn risk; dots left of 0 lower it. Blue dots mean low activity count; red dots mean high activity count.",
                        "When blue dots sit far to the right, low usage of that feature is hurting retention. Target those specific users with in-app prompts or outreach.",
                    )

            st.dataframe(model_res.importance_df, width="stretch", hide_index=True)

        with tab_plan:
            st.subheader("Executive Retention Action Plan")
            if license_status.is_pro:
                st.success("Pro license active: full Markdown + PDF Action Plan and scored user risk CSV unlocked.")
                st.markdown(res["action_md"])
                b1, b2, b3 = st.columns(3)
                with b1:
                    pdf_bytes = generate_action_plan_pdf(res["cohort_size"], aha_df, model_res, product_title)
                    st.download_button(
                        "Download Action Plan (PDF)",
                        data=pdf_bytes,
                        file_name="churn_lens_action_plan.pdf",
                        mime="application/pdf",
                        type="primary",
                        width="stretch",
                    )
                with b2:
                    st.download_button(
                        "Download Action Plan (Markdown)",
                        data=res["action_md"].encode("utf-8"),
                        file_name="churn_lens_action_plan.md",
                        mime="text/markdown",
                        width="stretch",
                    )
                with b3:
                    st.download_button(
                        "Download Scored Users CSV",
                        data=model_res.scored_df.to_csv(index=False).encode("utf-8"),
                        file_name="churn_lens_user_risk_scores.csv",
                        mime="text/csv",
                        width="stretch",
                    )
            else:
                preview = "\n".join(res["action_md"].splitlines()[:18])
                st.markdown(preview)
                st.info(
                    "Free tier shows the Action Plan preview above. Activate a valid Pro license key in the sidebar "
                    "to unlock the full **30-Day Execution Sprint**, **PDF Action Plan**, "
                    "and **Scored User Risk CSV**."
                )
                st.caption("Top 20 highest-risk users (preview):")
                st.dataframe(
                    model_res.scored_df.sort_values("churn_risk_prob", ascending=False).head(20),
                    width="stretch",
                    hide_index=True,
                )

    st.markdown("---")
    _render_glossary()


if __name__ == "__main__":
    main()
