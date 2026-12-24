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

/* Browser surfaces */
::selection {
    background: rgba(56, 189, 248, 0.28);
    color: #F8FAFC;
}

::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}
::-webkit-scrollbar-track {
    background: var(--bg-canvas);
}
::-webkit-scrollbar-thumb {
    background: var(--border-hairline);
    border-radius: 4px;
}
::-webkit-scrollbar-thumb:hover {
    background: var(--border-strong);
}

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

/* Typography */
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

/* Sidebar */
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
    margin-bottom: 1.1rem;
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
.status-dot.pro {
    background-color: var(--emerald);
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
.kpi-cell:last-child {
    border-right: none;
}
.kpi-label {
    font-family: var(--font-ui);
    font-size: 0.72rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-secondary);
    margin-bottom: 0.32rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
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
    font-size: 0.74rem;
    font-variant-numeric: tabular-nums;
    margin-top: 0.25rem;
    color: var(--text-muted);
}
.kpi-sub.good { color: var(--emerald); }
.kpi-sub.warn { color: var(--amber); }
.kpi-sub.bad  { color: var(--crimson); }
.kpi-sub.info { color: var(--accent); }

@media (max-width: 900px) {
    .cmd-header {
        flex-direction: column;
        align-items: flex-start;
    }
    .kpi-strip {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .kpi-cell {
        border-bottom: 1px solid var(--border-hairline);
    }
}

/* Native secondary metrics (EFA tab) */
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

/* Surface framing for diagnostic cards (full 1px border, no side bar) */
.diag-card {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 8px;
    padding: 0.9rem 1.05rem;
    margin-bottom: 0.65rem;
    transition: border-color 140ms ease;
}
.diag-card:hover {
    border-color: var(--border-strong);
}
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

/* Tabs: underline command style */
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
button[kind="primary"]:hover {
    opacity: 0.92;
}
button[kind="secondary"] {
    background-color: var(--bg-elevated) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-hairline) !important;
    font-family: var(--font-ui) !important;
    font-weight: 500 !important;
    border-radius: 7px !important;
}
button[kind="secondary"]:hover {
    border-color: var(--border-strong) !important;
}

/* Dataframe chrome */
div[data-testid="stDataFrame"] {
    border: 1px solid var(--border-hairline);
    border-radius: 8px;
    overflow: hidden;
}

/* Alerts with clean full hairline border */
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


def _render_kpi_strip(items: Sequence[Tuple[str, str, str, str]]) -> None:
    """Render a cohesive hairline-ruled KPI telemetry strip.

    Each tuple is (label, value, sub_text, sub_tone) where sub_tone is one of
    '', 'good', 'warn', 'bad', or 'info'.
    """
    cells: List[str] = []
    for label, value, sub_text, sub_tone in items:
        sub_cls = f"kpi-sub {sub_tone}".strip()
        sub_html = f'<div class="{sub_cls}">{html.escape(sub_text)}</div>' if sub_text else ""
        cells.append(
            '<div class="kpi-cell">'
            f'<div class="kpi-label">{html.escape(label)}</div>'
            f'<div class="kpi-value">{html.escape(value)}</div>'
            f"{sub_html}"
            "</div>"
        )
    st.markdown(f'<div class="kpi-strip">{"".join(cells)}</div>', unsafe_allow_html=True)


def _load_uploaded_file(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)
    raise ValueError("Unsupported file type. Upload a .csv, .xlsx, or .xls file.")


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
                    f"<span style='font-size:0.78em;color:{TEXT_SECONDARY}'>Cronbach's alpha</span>"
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


def _render_results(result: AuditResult, is_pro: bool, project_title: str) -> None:
    c = result.summary_counts
    removal_pct = (c["removed"] / max(c["total"], 1)) * 100.0

    _render_kpi_strip(
        [
            ("Uploaded Responses", f"{c['total']:,}", "input cohort", ""),
            ("Clean Retained", f"{c['clean']:,}", f"-{removal_pct:.1f}% removed", "good" if removal_pct < 25 else "warn"),
            ("Speeders", f"{c['speeders']:,}", "below time cutoff", "warn" if c["speeders"] > 0 else "good"),
            ("Straight-liners", f"{c['straightliners']:,}", "low response variance", "warn" if c["straightliners"] > 0 else "good"),
            ("Contradictory", f"{c['contradictory']:,}", "reverse-pair gap", "bad" if c["contradictory"] > 0 else "good"),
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
            title="Response Screening Breakdown (Non-mutually exclusive flags)",
            height=300,
            show_legend=False,
        )
        st.plotly_chart(fig_bar, width="stretch", config=PLOTLY_CONFIG)

    with tab_efa:
        st.subheader("Exploratory Factor Analysis (Varimax Rotation)")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("KMO Sampling Adequacy", f"{result.kmo:.3f}" if not np.isnan(result.kmo) else "N/A")
        k2.metric("Bartlett Chi-Square", f"{result.bartlett_chi2:.1f}" if not np.isnan(result.bartlett_chi2) else "N/A")
        k3.metric("Kaiser Factors (>1.0)", str(result.suggested_n_factors))
        k4.metric("EFA Engine", result.efa_engine.replace("_", " "))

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
                title="Scree Plot (Correlation Matrix Eigenvalues)",
                height=390,
            )
            fig_scree.update_layout(xaxis_title="Factor / Component", yaxis_title="Eigenvalue")
            st.plotly_chart(fig_scree, width="stretch", config=PLOTLY_CONFIG)

    with tab_items:
        st.subheader("Plain-English Item Diagnostics & Rewrite Coach")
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
                "Enter a valid Pro license key in the sidebar to download the "
                f"full {result.clean_rows:,}-row cleaned CSV and the PDF Statistical Appendix."
            )
            st.dataframe(result.cleaned_df.head(100), width="stretch", hide_index=True)


def main() -> None:
    with st.sidebar:
        st.markdown("### SurveyClean AI")
        st.caption("Upload a survey file or launch the built-in 2,500-row NGO/UX benchmark.")
        project_title = st.text_input("Audit Report Title", value="NGO Platform UX Psychometric Audit")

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
        '<p class="cmd-subtitle">Automated psychometric screening, Cronbach\'s alpha reliability, and Varimax EFA for survey exports.</p>'
        "</div>"
        "</div>"
        f'<div class="status-chip"><span class="{dot_class}"></span>{tier_label}</div>'
        "</div>"
    )
    st.markdown(header_html, unsafe_allow_html=True)

    col_up, col_demo = st.columns([2.2, 1.0])
    with col_up:
        uploaded = st.file_uploader("Upload CSV or Excel survey export", type=["csv", "xlsx", "xls"])
    with col_demo:
        st.write("")
        st.write("")
        if st.button("Load Demo NGO/UX Survey (2,500 rows)", type="primary", width="stretch"):
            st.session_state["survey_df"] = generate_demo_survey(n_rows=2500, seed=42)
            st.session_state["survey_source"] = "demo"
            st.session_state.pop("survey_audit_result", None)

    if uploaded is not None:
        try:
            loaded = _load_uploaded_file(uploaded)
            token = f"{uploaded.name}:{uploaded.size}"
            if st.session_state.get("survey_source") != token:
                st.session_state["survey_df"] = loaded
                st.session_state["survey_source"] = token
                st.session_state.pop("survey_audit_result", None)
        except Exception as exc:
            st.error(f"Could not read file: {exc}")
            return

    if "survey_df" not in st.session_state:
        st.info("Upload a CSV/Excel survey export above, or click **Load Demo NGO/UX Survey (2,500 rows)** to run an instant audit.")
        return

    df: pd.DataFrame = st.session_state["survey_df"]
    is_demo = st.session_state.get("survey_source") == "demo"
    all_cols = list(df.columns)
    numeric_cols = [c for c in all_cols if pd.api.types.is_numeric_dtype(df[c])]

    with st.expander("Column Mapper & Quality Thresholds", expanded=True):
        c1, c2, c3 = st.columns(3)
        default_id = "respondent_id" if "respondent_id" in all_cols else all_cols[0]
        id_col = c1.selectbox("Respondent ID column", options=all_cols, index=all_cols.index(default_id))

        time_options = ["(None)"] + numeric_cols
        default_time = "completion_seconds" if "completion_seconds" in numeric_cols else "(None)"
        time_choice = c2.selectbox(
            "Completion time column (seconds)",
            options=time_options,
            index=time_options.index(default_time),
        )
        time_col = None if time_choice == "(None)" else time_choice

        scale_preset = c3.selectbox("Likert Scale Range", options=["1 - 5", "1 - 7", "0 - 10"], index=0)
        scale_min, scale_max = [float(x.strip()) for x in scale_preset.split("-")]

        default_items = [c for c in numeric_cols if c != time_col]
        if is_demo:
            demo_flat = [c for cols in DEMO_CONSTRUCTS.values() for c in cols if c in df.columns]
            default_items = demo_flat

        item_cols = st.multiselect("Likert Scale Item Columns", options=all_cols, default=default_items)
        default_rev = (
            [c for c in DEMO_REVERSE_ITEMS if c in item_cols]
            if is_demo
            else [c for c in item_cols if str(c).upper().endswith("_R")]
        )
        reverse_cols = st.multiselect("Reverse-Coded Items", options=item_cols, default=default_rev)

        default_construct_map = DEMO_CONSTRUCTS if is_demo else infer_default_constructs(item_cols)
        construct_text = st.text_area(
            "Construct Grouping (one per line: ConstructName: item1, item2, ...)",
            value=_format_construct_text(default_construct_map),
            height=115,
        )

        t1, t2, t3, t4 = st.columns(4)
        speeder_sec = t1.slider("Speeder cutoff (sec)", min_value=10, max_value=300, value=60, step=5)
        straight_sd = t2.slider("Straight-liner max SD", min_value=0.0, max_value=0.60, value=0.25, step=0.05)
        contra_diff = t3.slider("Contradiction gap", min_value=1.0, max_value=4.0, value=2.0, step=0.25)
        parsed_constructs = _parse_construct_text(construct_text, item_cols)
        default_k = max(1, min(len(parsed_constructs), max(1, len(item_cols) - 1)))
        n_factors = t4.number_input(
            "EFA Factors",
            min_value=1,
            max_value=max(1, len(item_cols) - 1),
            value=default_k,
            step=1,
        )

    if st.button("Run Psychometric Audit", type="primary"):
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
            st.error(f"Audit failed: {exc}")

    if "survey_audit_result" in st.session_state:
        _render_results(st.session_state["survey_audit_result"], license_status.is_pro, project_title)


if __name__ == "__main__":
    main()
