"""Churn Lens - Behavioral Churn & Onboarding Diagnostic SaaS."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import List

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
    page_title="Churn Lens | Behavioral Retention Diagnostic",
    page_icon="C",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background: radial-gradient(circle at top left, rgba(167,139,250,0.10), transparent 45%), #090D1A;
    }
    .hero-card {
        background: linear-gradient(135deg, rgba(19,25,43,0.96), rgba(15,23,42,0.94));
        border: 1px solid rgba(167,139,250,0.34);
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
    .aha-banner {
        background: linear-gradient(90deg, rgba(124,58,237,0.22), rgba(16,185,129,0.18));
        border: 1px solid rgba(167,139,250,0.45);
        border-radius: 12px;
        padding: 1rem 1.3rem;
        margin: 0.8rem 0 1.2rem 0;
    }
    .pill {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        background: rgba(167,139,250,0.16);
        color: #C4B5FD;
        border: 1px solid rgba(167,139,250,0.35);
        margin-right: 0.4rem;
    }
    div[data-testid="stMetric"] {
        background: rgba(19,25,43,0.9);
        border: 1px solid rgba(148,163,184,0.16);
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _plot_km_curves(curves: List[pd.DataFrame], title: str) -> go.Figure:
    palette = ["#A78BFA", "#10B981", "#F59E0B", "#38BDF8"]
    fig = go.Figure()
    for idx, cdf in enumerate(curves):
        color = palette[idx % len(palette)]
        group_name = str(cdf["group"].iloc[0])
        fig.add_trace(
            go.Scatter(
                x=cdf["day"],
                y=cdf["survival"] * 100.0,
                mode="lines",
                line=dict(color=color, width=2.8, shape="hv"),
                name=group_name,
                hovertemplate="%{x} days: %{y:.1f}% retained<extra>" + group_name + "</extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=pd.concat([cdf["day"], cdf["day"].iloc[::-1]]),
                y=pd.concat([cdf["ci_upper"] * 100.0, cdf["ci_lower"].iloc[::-1] * 100.0]),
                fill="toself",
                fillcolor="rgba(167,139,250,0.10)" if idx == 0 else ("rgba(16,185,129,0.10)" if idx == 1 else "rgba(245,158,11,0.10)"),
                line=dict(color="rgba(0,0,0,0)"),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    fig.update_layout(
        title=title,
        xaxis_title="Days Since Signup",
        yaxis_title="Retention Rate (%)",
        yaxis=dict(range=[0, 102]),
        height=400,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.55)",
        font=dict(color="#E2E8F0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def main() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <span class="pill">Survival Analysis</span>
            <span class="pill">Aha! Moment Discovery</span>
            <span class="pill">XGBoost + SHAP</span>
            <h1 class="hero-title">Churn Lens</h1>
            <p class="hero-sub">
                Pinpoint the exact onboarding action that multiplies retention, model churn risk with XGBoost &amp; SHAP,
                and export an executive retention sprint plan in minutes.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("## Churn Lens")
        st.caption("Upload a SaaS user cohort CSV or explore the 10,000-user demo cohort.")
        product_title = st.text_input("Product / Cohort Name", value="Acme B2B SaaS Q4 Cohort")
        horizon_day = st.slider("Aha! Moment Evaluation Horizon (Days)", min_value=7, max_value=90, value=30, step=7)

    license_status = render_license_sidebar(
        app_key="churn-lens",
        product_name="Churn Lens Pro",
        price_label="$29/report or $79/mo",
        unlocked_perks="downloadable Executive Retention Action Plan PDF + full risk CSV",
    )

    col_up, col_demo = st.columns([2.2, 1.0])
    with col_up:
        uploaded = st.file_uploader("Upload SaaS activity CSV (user_id, signup_date, last_active_date, churned, event counts)", type=["csv"])
    with col_demo:
        st.write("")
        st.write("")
        if st.button("Load Demo SaaS Cohort (10,000 users)", type="primary", width="stretch"):
            st.session_state["churn_raw_df"] = generate_demo_saas_cohort(n_users=10000, seed=42)
            st.session_state["churn_source"] = "demo"
            st.session_state.pop("churn_results", None)

    if uploaded is not None:
        try:
            loaded = pd.read_csv(uploaded)
            token = f"{uploaded.name}:{uploaded.size}"
            if st.session_state.get("churn_source") != token:
                st.session_state["churn_raw_df"] = loaded
                st.session_state["churn_source"] = token
                st.session_state.pop("churn_results", None)
        except Exception as exc:
            st.error(f"Could not read CSV: {exc}")
            return

    if "churn_raw_df" not in st.session_state:
        st.info("Upload a SaaS cohort CSV above, or click **Load Demo SaaS Cohort (10,000 users)** to run an instant diagnostic.")
        return

    raw_df: pd.DataFrame = st.session_state["churn_raw_df"]
    cols = list(raw_df.columns)

    with st.expander("Cohort Column Mapping", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        user_col = c1.selectbox("User ID", cols, index=cols.index("user_id") if "user_id" in cols else 0)
        signup_col = c2.selectbox("Signup Date", cols, index=cols.index("signup_date") if "signup_date" in cols else min(1, len(cols) - 1))
        active_col = c3.selectbox("Last Active Date", cols, index=cols.index("last_active_date") if "last_active_date" in cols else min(2, len(cols) - 1))
        churn_col = c4.selectbox("Churned Flag (0/1)", cols, index=cols.index("churned") if "churned" in cols else min(3, len(cols) - 1))

        excluded = {user_col, signup_col, active_col, churn_col}
        numeric_candidates = [c for c in cols if c not in excluded and pd.api.types.is_numeric_dtype(raw_df[c])]
        feature_cols = st.multiselect(
            "Behavioral Event Count Features",
            options=numeric_candidates,
            default=numeric_candidates,
        )

    auto_run = st.session_state.get("churn_source") == "demo" and "churn_results" not in st.session_state
    clicked_run = st.button("Run Retention & Churn Diagnostic", type="primary")
    if clicked_run or auto_run:
        try:
            with st.spinner("Fitting Kaplan-Meier survival curves, scanning Aha! Moment thresholds, and training XGBoost + SHAP..."):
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
                            compute_km_curve(cohort_df.loc[mask_hi, "_duration_days"], cohort_df.loc[mask_hi, "_event_churned"], f"Hit: {top['rule']}"),
                            compute_km_curve(cohort_df.loc[mask_lo, "_duration_days"], cohort_df.loc[mask_lo, "_event_churned"], f"Below: {top['rule']}"),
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
            st.error(f"Diagnostic failed: {exc}")
            return

    if "churn_results" not in st.session_state:
        return

    res = st.session_state["churn_results"]
    aha_df: pd.DataFrame = res["aha_df"]
    model_res = res["model_res"]
    high_risk_n = int((model_res.scored_df["risk_tier"] == "High Risk").sum())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Cohort Users", f"{res['cohort_size']:,}")
    m2.metric("Observed Churn Rate", f"{model_res.churn_rate * 100:.1f}%")
    if not aha_df.empty:
        top_aha = aha_df.iloc[0]
        m3.metric("#1 Aha! Lift", f"{top_aha['lift_multiplier']:.2f}x", f"Day-{int(top_aha['horizon_day'])}")
    else:
        m3.metric("#1 Aha! Lift", "N/A")
    m4.metric("Classifier ROC-AUC", f"{model_res.roc_auc:.3f}", f"{high_risk_n:,} high-risk")

    if not aha_df.empty:
        top_aha = aha_df.iloc[0]
        st.markdown(
            f"""
            <div class="aha-banner">
                <div style="font-size:0.82rem;text-transform:uppercase;letter-spacing:0.06em;color:#C4B5FD;font-weight:700;">
                    #1 Behavioral Aha! Moment Discovered
                </div>
                <div style="font-size:1.35rem;font-weight:800;color:#F8FAFC;margin-top:0.2rem;">
                    Users with <span style="color:#34D399;">{top_aha['rule']}</span> retain at
                    <span style="color:#34D399;">{top_aha['lift_multiplier']:.2f}x</span> the rate on Day {int(top_aha['horizon_day'])}
                </div>
                <div style="color:#CBD5E1;font-size:0.92rem;margin-top:0.2rem;">
                    {top_aha['retention_above']*100:.1f}% retained vs. {top_aha['retention_below']*100:.1f}% below threshold
                    &bull; Reach: {top_aha['share_above_pct']:.1f}% ({int(top_aha['n_above']):,} users)
                    &bull; log-rank p = {top_aha['p_value']:.2e}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    tab_km, tab_aha, tab_shap, tab_plan = st.tabs(
        ["Kaplan-Meier Retention", "Aha! Threshold Sweep", "SHAP Churn Drivers", "Action Plan & Export"]
    )

    with tab_km:
        if res["km_split"]:
            st.plotly_chart(_plot_km_curves(res["km_split"], "Kaplan-Meier Retention Split by #1 Aha! Moment"), width="stretch")
        st.plotly_chart(_plot_km_curves([res["km_overall"]], "Overall Cohort Kaplan-Meier Survival Curve"), width="stretch")

    with tab_aha:
        st.subheader("Ranked Behavioral Threshold Candidates")
        if aha_df.empty:
            st.info("No positive-lift behavioral threshold met the minimum sample-share filter.")
        else:
            fig_lift = px.bar(
                aha_df.sort_values("lift_multiplier", ascending=True),
                x="lift_multiplier",
                y="rule",
                orientation="h",
                color="abs_diff_pp",
                color_continuous_scale="Viridis",
                labels={"lift_multiplier": "Retention Lift Multiplier (x)", "rule": "Threshold Rule", "abs_diff_pp": "Gap (pp)"},
                title="Retention Lift Multiplier Across Discovered Behavioral Thresholds",
            )
            fig_lift.update_layout(
                height=max(320, 44 * len(aha_df)),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15,23,42,0.55)",
                font=dict(color="#E2E8F0"),
            )
            st.plotly_chart(fig_lift, width="stretch")
            display_aha = aha_df[["rule", "horizon_day", "retention_above", "retention_below", "lift_multiplier", "share_above_pct", "p_value"]].copy()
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
                    "Increases churn risk": "#EF4444",
                    "Reduces churn risk (Retains)": "#10B981",
                    "Mixed / nonlinear": "#A78BFA",
                },
                labels={"mean_abs_shap": "Mean |SHAP| Impact", "label": "Feature"},
                title="Global Feature Importance (Mean |SHAP|)",
            )
            fig_imp.update_layout(
                height=390,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15,23,42,0.55)",
                font=dict(color="#E2E8F0"),
                legend=dict(orientation="h", yanchor="bottom", y=-0.28, x=0),
            )
            st.plotly_chart(fig_imp, width="stretch")

        with right:
            if not model_res.shap_sample_df.empty:
                # Use scatter with jitter for clean continuous color mapping on normalized feature value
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
                    color_continuous_scale="Plasma",
                    hover_data={"feature_label": True, "feature_raw": True, "shap_value": ":.3f", "y_jitter": False, "feature_norm": False},
                    labels={"shap_value": "SHAP Value (+ Higher Churn Risk)", "feature_norm": "Feature Value (Norm)"},
                    title="SHAP Beeswarm Summary (Top 6 Drivers)",
                )
                fig_bee.update_traces(marker=dict(size=6, opacity=0.75))
                fig_bee.add_vline(x=0, line_dash="dash", line_color="#64748B")
                fig_bee.update_layout(
                    height=390,
                    yaxis=dict(tickmode="array", tickvals=list(range(len(feat_order))), ticktext=feat_order, title=""),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(15,23,42,0.55)",
                    font=dict(color="#E2E8F0"),
                )
                st.plotly_chart(fig_bee, width="stretch")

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
                )
            with b2:
                st.download_button(
                    "Download Action Plan (Markdown)",
                    data=res["action_md"].encode("utf-8"),
                    file_name="churn_lens_action_plan.md",
                    mime="text/markdown",
                )
            with b3:
                st.download_button(
                    "Download Scored Users CSV",
                    data=model_res.scored_df.to_csv(index=False).encode("utf-8"),
                    file_name="churn_lens_user_risk_scores.csv",
                    mime="text/csv",
                )
        else:
            preview = "\n".join(res["action_md"].splitlines()[:18])
            st.markdown(preview)
            st.info(
                "Free tier shows the Action Plan preview above. Enter a Pro license key in the sidebar "
                "(`SPACETANK-PRO-2026` for demo) to unlock the full **30-Day Execution Sprint**, **PDF Action Plan**, "
                "and **Scored User Risk CSV**."
            )
            st.caption("Top 20 highest-risk users (preview):")
            st.dataframe(
                model_res.scored_df.sort_values("churn_risk_prob", ascending=False).head(20),
                width="stretch",
                hide_index=True,
            )


if __name__ == "__main__":
    main()
