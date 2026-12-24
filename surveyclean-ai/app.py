"""SurveyClean AI - B2B Psychometric & Survey Audit SaaS."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict, List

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
    page_icon="S",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background: radial-gradient(circle at top right, rgba(34,211,238,0.08), transparent 45%), #0B1120;
    }
    .hero-card {
        background: linear-gradient(135deg, rgba(17,24,39,0.95), rgba(15,23,42,0.92));
        border: 1px solid rgba(34,211,238,0.28);
        border-radius: 14px;
        padding: 1.4rem 1.7rem;
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        color: #F8FAFC;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        color: #94A3B8;
        font-size: 1rem;
        margin-top: 0.35rem;
    }
    .pill {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        background: rgba(34,211,238,0.14);
        color: #22D3EE;
        border: 1px solid rgba(34,211,238,0.32);
        margin-right: 0.4rem;
    }
    div[data-testid="stMetric"] {
        background: rgba(17,24,39,0.88);
        border: 1px solid rgba(148,163,184,0.16);
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
    }
    .advice-card {
        background: rgba(30,41,59,0.72);
        border-left: 4px solid #F59E0B;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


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
    bar_color = "#10B981" if safe_val >= 0.80 else ("#22D3EE" if safe_val >= 0.70 else ("#F59E0B" if safe_val >= 0.60 else "#EF4444"))
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=safe_val,
            number={"valueformat": ".3f", "font": {"color": "#F8FAFC", "size": 26}},
            title={"text": f"{construct}<br><span style='font-size:0.75em;color:#94A3B8'>Cronbach's alpha</span>", "font": {"size": 14, "color": "#E2E8F0"}},
            gauge={
                "axis": {"range": [0, 1], "tickcolor": "#64748B", "tickfont": {"color": "#94A3B8", "size": 10}},
                "bar": {"color": bar_color},
                "bgcolor": "#0F172A",
                "borderwidth": 1,
                "bordercolor": "#334155",
                "steps": [
                    {"range": [0, 0.60], "color": "rgba(239,68,68,0.18)"},
                    {"range": [0.60, 0.70], "color": "rgba(245,158,11,0.18)"},
                    {"range": [0.70, 0.85], "color": "rgba(34,211,238,0.16)"},
                    {"range": [0.85, 1.00], "color": "rgba(16,185,129,0.18)"},
                ],
                "threshold": {"line": {"color": "#F8FAFC", "width": 2}, "thickness": 0.75, "value": 0.70},
            },
        )
    )
    fig.update_layout(
        height=230,
        margin=dict(l=18, r=18, t=55, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#F1F5F9"),
    )
    return fig


def _render_results(result: AuditResult, is_pro: bool, project_title: str) -> None:
    c = result.summary_counts
    removal_pct = (c["removed"] / max(c["total"], 1)) * 100.0

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Uploaded Responses", f"{c['total']:,}")
    m2.metric("Clean Retained", f"{c['clean']:,}", f"-{removal_pct:.1f}% removed")
    m3.metric("Speeders", f"{c['speeders']:,}")
    m4.metric("Straight-liners", f"{c['straightliners']:,}")
    m5.metric("Contradictory", f"{c['contradictory']:,}")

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
                    st.plotly_chart(_alpha_gauge_fig(str(row["Construct"]), alpha_val), width="stretch")
            st.dataframe(result.construct_stats, width="stretch", hide_index=True)

        # Response quality breakdown chart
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
                "Clean": "#10B981",
                "Speeder": "#F59E0B",
                "Straight-liner": "#EC4899",
                "Contradictory": "#EF4444",
            },
            title="Response Screening Breakdown (Non-mutually exclusive flags)",
        )
        fig_bar.update_layout(
            height=300,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.55)",
            font=dict(color="#E2E8F0"),
            showlegend=False,
        )
        st.plotly_chart(fig_bar, width="stretch")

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
                    colorscale="RdBu",
                    text=np.round(load_vals, 2),
                    texttemplate="%{text}",
                    textfont={"size": 10},
                    colorbar={"title": "Loading"},
                )
            )
            fig_heat.update_layout(
                title="Varimax-Rotated Factor Loading Matrix",
                height=max(420, 26 * len(result.loadings_df)),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15,23,42,0.55)",
                font=dict(color="#E2E8F0"),
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig_heat, width="stretch")

        with right:
            eigs = result.eigenvalues[: min(16, len(result.eigenvalues))]
            scree_df = pd.DataFrame({"Component": list(range(1, len(eigs) + 1)), "Eigenvalue": eigs})
            fig_scree = go.Figure()
            fig_scree.add_trace(
                go.Scatter(
                    x=scree_df["Component"],
                    y=scree_df["Eigenvalue"],
                    mode="lines+markers",
                    line=dict(color="#22D3EE", width=2.5),
                    marker=dict(size=8, color="#22D3EE"),
                    name="Eigenvalue",
                )
            )
            fig_scree.add_hline(y=1.0, line_dash="dash", line_color="#F59E0B", annotation_text="Kaiser cutoff (1.0)")
            fig_scree.update_layout(
                title="Scree Plot (Correlation Matrix Eigenvalues)",
                xaxis_title="Factor / Component",
                yaxis_title="Eigenvalue",
                height=380,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15,23,42,0.55)",
                font=dict(color="#E2E8F0"),
            )
            st.plotly_chart(fig_scree, width="stretch")

    with tab_items:
        st.subheader("Plain-English Item Diagnostics & Rewrite Coach")
        if result.flagged_items:
            st.warning(f"{len(result.flagged_items)} item(s) flagged for review before publishing your final report.")
            for item in result.flagged_items:
                label_hint = DEMO_ITEM_LABELS.get(str(item["Item"]), "")
                hint_html = f"<div style='color:#94A3B8;font-size:0.86rem;margin-top:0.2rem;'><i>Wording: {label_hint}</i></div>" if label_hint else ""
                st.markdown(
                    f"""
                    <div class="advice-card">
                        <strong style="color:#FBBF24;">{item['Item']}</strong>
                        <span class="pill" style="margin-left:0.4rem;">{item['Diagnostic Flag']}</span>
                        <span style="color:#CBD5E1;font-size:0.88rem;">
                            Primary: {item['Primary Factor']} ({item['Primary |Loading|']:.2f}) |
                            Secondary: {item['Secondary |Loading|']:.2f}
                        </span>
                        {hint_html}
                        <div style="color:#F1F5F9;margin-top:0.35rem;">{item['Rewrite Guidance']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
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
                )
            with col_b:
                pdf_bytes = generate_pdf_appendix(result, project_title=project_title)
                st.download_button(
                    label="Download PDF Statistical Appendix",
                    data=pdf_bytes,
                    file_name="surveyclean_statistical_appendix.pdf",
                    mime="application/pdf",
                )
            st.caption(f"Previewing first 250 of {result.clean_rows:,} cleaned rows.")
            st.dataframe(result.cleaned_df.head(250), width="stretch", hide_index=True)
        else:
            st.info(
                "Free tier shows full diagnostics and the **top 100 cleaned rows**. "
                "Enter a Pro license key in the sidebar (`SPACETANK-PRO-2026` for demo) to download the "
                f"full {result.clean_rows:,}-row cleaned CSV and the PDF Statistical Appendix."
            )
            st.dataframe(result.cleaned_df.head(100), width="stretch", hide_index=True)


def main() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <span class="pill">B2B Psychometrics</span>
            <span class="pill">Cronbach's alpha + Varimax EFA</span>
            <span class="pill">fpdf2 Appendix</span>
            <h1 class="hero-title">SurveyClean AI</h1>
            <p class="hero-sub">
                Catch speeders, straight-liners, contradictory responders, weak items, and broken constructs in seconds.
                Turn messy CSV/Excel exports into publication-ready psychometric audits.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("## SurveyClean AI")
        st.caption("Upload a survey file or launch the built-in 2,500-row NGO/UX benchmark.")
        project_title = st.text_input("Audit Report Title", value="NGO Platform UX Psychometric Audit")

    license_status = render_license_sidebar(
        app_key="surveyclean-ai",
        product_name="SurveyClean AI Pro",
        price_label="$19/audit or $49/mo",
        unlocked_perks="full cleaned CSV export + PDF Statistical Appendix",
    )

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
        time_choice = c2.selectbox("Completion time column (seconds)", options=time_options, index=time_options.index(default_time))
        time_col = None if time_choice == "(None)" else time_choice

        scale_preset = c3.selectbox("Likert Scale Range", options=["1 - 5", "1 - 7", "0 - 10"], index=0)
        scale_min, scale_max = [float(x.strip()) for x in scale_preset.split("-")]

        default_items = [c for c in numeric_cols if c != time_col]
        if is_demo:
            demo_flat = [c for cols in DEMO_CONSTRUCTS.values() for c in cols if c in df.columns]
            default_items = demo_flat

        item_cols = st.multiselect("Likert Scale Item Columns", options=all_cols, default=default_items)
        default_rev = [c for c in DEMO_REVERSE_ITEMS if c in item_cols] if is_demo else [c for c in item_cols if str(c).upper().endswith("_R")]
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
        n_factors = t4.number_input("EFA Factors", min_value=1, max_value=max(1, len(item_cols) - 1), value=default_k, step=1)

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
