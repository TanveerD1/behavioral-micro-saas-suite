"""Core survival analysis, Aha! Moment discovery, XGBoost/SHAP modeling, and PDF export for Churn Lens."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple
import unicodedata

from fpdf import FPDF
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

DEFAULT_BEHAVIORAL_LABELS: Dict[str, str] = {
    "core_actions_day1": "Core Actions (Day 1)",
    "integrations_connected": "Integrations Connected",
    "team_invites_sent": "Team Invites Sent",
    "templates_used_week1": "Templates Used (Week 1)",
    "reports_exported_week1": "Reports Exported (Week 1)",
    "support_tickets_week1": "Support Tickets (Week 1)",
    "onboarding_steps_done": "Onboarding Steps Completed",
    "session_minutes_day1": "Active Minutes (Day 1)",
}


def sanitize_pdf_text(text: object) -> str:
    """Sanitize arbitrary text to Latin-1/ASCII for fpdf2 core fonts."""
    raw = str(text if text is not None else "")
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u2026": "...",
        "\u2265": ">=",
        "\u2264": "<=",
        "\u00d7": "x",
        "\u2192": "->",
    }
    for src, dst in replacements.items():
        raw = raw.replace(src, dst)
    normalized = unicodedata.normalize("NFKD", raw)
    encoded = normalized.encode("latin-1", "ignore").decode("latin-1")
    return re.sub(r"[^\x20-\x7E\xA0-\xFF\n]", "", encoded)


def generate_demo_saas_cohort(n_users: int = 10000, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic 10,000-user SaaS cohort with an engineered Day-1 Aha! Moment."""
    rng = np.random.default_rng(seed)
    base_date = pd.Timestamp("2025-07-01")
    signup_offsets = rng.integers(0, 150, size=n_users)
    signup_dates = base_date + pd.to_timedelta(signup_offsets, unit="D")
    analysis_end = base_date + pd.Timedelta(days=180)
    max_obs_days = (analysis_end - signup_dates).days

    plans = rng.choice(["Free", "Starter", "Pro", "Team"], size=n_users, p=[0.42, 0.28, 0.20, 0.10])
    channels = rng.choice(["Organic", "Product Hunt", "Paid Search", "Referral", "Content"], size=n_users, p=[0.30, 0.12, 0.26, 0.18, 0.14])

    # Behavioral counts (realistic skew + clear nonlinear jump around core_actions_day1 >= 3)
    plan_boost = np.select([plans == "Free", plans == "Starter", plans == "Pro", plans == "Team"], [0.0, 0.6, 1.3, 1.9], default=0.0)
    core_actions_day1 = np.clip(rng.poisson(lam=1.8 + 0.55 * plan_boost, size=n_users), 0, 18)
    integrations_connected = np.clip(rng.poisson(lam=0.55 + 0.35 * plan_boost, size=n_users), 0, 8)
    team_invites_sent = np.clip(rng.poisson(lam=0.35 + 0.75 * (plans == "Team") + 0.25 * (plans == "Pro"), size=n_users), 0, 15)
    templates_used_week1 = np.clip(rng.poisson(lam=1.1 + 0.35 * plan_boost, size=n_users), 0, 12)
    reports_exported_week1 = np.clip(rng.poisson(lam=0.7 + 0.25 * plan_boost, size=n_users), 0, 10)
    support_tickets_week1 = np.clip(rng.poisson(lam=0.45, size=n_users), 0, 6)
    onboarding_steps_done = np.clip(np.rint(1.4 + 0.75 * core_actions_day1 + rng.normal(0, 1.1, size=n_users)), 0, 6).astype(int)
    session_minutes_day1 = np.clip(np.rint(rng.gamma(shape=2.1, scale=6.0, size=n_users) + 3.8 * core_actions_day1), 1, 180).astype(int)

    # Log-hazard of churn: big retention jump at core_actions_day1 >= 3 and integrations_connected >= 1
    aha_hit = (core_actions_day1 >= 3).astype(float)
    integ_hit = (integrations_connected >= 1).astype(float)
    invite_hit = (team_invites_sent >= 2).astype(float)
    friction = (support_tickets_week1 >= 3).astype(float)

    log_hazard = (
        -2.75
        - 1.45 * aha_hit
        - 0.55 * integ_hit
        - 0.48 * invite_hit
        - 0.16 * np.minimum(onboarding_steps_done, 6)
        - 0.12 * np.minimum(templates_used_week1, 6)
        + 0.78 * friction
        - 0.32 * (plans == "Pro").astype(float)
        - 0.42 * (plans == "Team").astype(float)
        + rng.normal(0.0, 0.30, size=n_users)
    )
    daily_hazard = np.exp(log_hazard)
    time_to_churn = np.clip(np.ceil(rng.exponential(1.0 / np.maximum(daily_hazard, 1e-5))), 1, 365).astype(int)

    churned = (time_to_churn <= max_obs_days).astype(int)
    observed_duration = np.where(churned == 1, time_to_churn, max_obs_days)
    observed_duration = np.maximum(observed_duration, 1)
    last_active_dates = signup_dates + pd.to_timedelta(observed_duration, unit="D")

    return pd.DataFrame(
        {
            "user_id": [f"USR-{i + 1:06d}" for i in range(n_users)],
            "signup_date": signup_dates.strftime("%Y-%m-%d"),
            "last_active_date": last_active_dates.strftime("%Y-%m-%d"),
            "churned": churned,
            "plan": plans,
            "acquisition_channel": channels,
            "core_actions_day1": core_actions_day1,
            "integrations_connected": integrations_connected,
            "team_invites_sent": team_invites_sent,
            "templates_used_week1": templates_used_week1,
            "reports_exported_week1": reports_exported_week1,
            "support_tickets_week1": support_tickets_week1,
            "onboarding_steps_done": onboarding_steps_done,
            "session_minutes_day1": session_minutes_day1,
        }
    )


def prepare_cohort_df(
    df: pd.DataFrame,
    user_col: str,
    signup_col: str,
    last_active_col: str,
    churned_col: str,
) -> pd.DataFrame:
    """Standardize uploaded cohort columns and compute tenure duration in days."""
    out = df.copy()
    signup_dt = pd.to_datetime(out[signup_col], errors="coerce")
    active_dt = pd.to_datetime(out[last_active_col], errors="coerce")
    duration = (active_dt - signup_dt).dt.days
    out["_duration_days"] = duration.clip(lower=1)

    churn_raw = out[churned_col]
    if pd.api.types.is_bool_dtype(churn_raw):
        out["_event_churned"] = churn_raw.astype(int)
    elif pd.api.types.is_numeric_dtype(churn_raw):
        out["_event_churned"] = (pd.to_numeric(churn_raw, errors="coerce").fillna(0) > 0).astype(int)
    else:
        mapped = churn_raw.astype(str).str.strip().str.lower().isin({"1", "true", "yes", "churned", "y"})
        out["_event_churned"] = mapped.astype(int)

    out["_user_id"] = out[user_col].astype(str)
    out = out.dropna(subset=["_duration_days", "_event_churned"]).reset_index(drop=True)
    return out


def compute_km_curve(durations: Sequence[float], events: Sequence[int], label: str) -> pd.DataFrame:
    """Fit Kaplan-Meier survival function and return plotting dataframe."""
    kmf = KaplanMeierFitter()
    kmf.fit(durations=durations, event_observed=events, label=label)
    surv = kmf.survival_function_.reset_index()
    surv.columns = ["day", "survival"]
    ci = kmf.confidence_interval_survival_function_.reset_index()
    surv["ci_lower"] = ci.iloc[:, 1].to_numpy()
    surv["ci_upper"] = ci.iloc[:, 2].to_numpy()
    surv["group"] = label
    return surv


def discover_aha_moments(
    cohort_df: pd.DataFrame,
    feature_cols: Sequence[str],
    min_share: float = 0.12,
    horizon_day: int = 30,
) -> pd.DataFrame:
    """Sweep behavioral feature thresholds to rank retention lift multipliers."""
    rows = []
    n_total = len(cohort_df)
    if n_total < 30:
        return pd.DataFrame()

    # Check if horizon_day exceeds max observed duration
    max_day = int(cohort_df["_duration_days"].max())
    eff_horizon = min(horizon_day, max(7, int(np.percentile(cohort_df["_duration_days"], 80))))
    if eff_horizon > max_day:
        eff_horizon = max_day

    for feat in feature_cols:
        vals = pd.to_numeric(cohort_df[feat], errors="coerce")
        valid_mask = vals.notna()
        if valid_mask.sum() < 30:
            continue
        uniq = np.sort(vals[valid_mask].unique())
        if len(uniq) < 2:
            continue

        if len(uniq) <= 15:
            candidates = uniq[1:]
        else:
            candidates = np.unique(np.round(np.percentile(vals[valid_mask], [20, 30, 40, 50, 60, 70, 80]), 2))

        best_row = None
        best_score = -1.0
        for thr in candidates:
            above_mask = valid_mask & (vals >= thr)
            below_mask = valid_mask & (vals < thr)
            n_above = int(above_mask.sum())
            n_below = int(below_mask.sum())
            if min(n_above, n_below) < max(20, int(min_share * n_total)):
                continue

            # Retention at horizon using Kaplan-Meier (accounts for right censoring)
            km_a = KaplanMeierFitter().fit(cohort_df.loc[above_mask, "_duration_days"], cohort_df.loc[above_mask, "_event_churned"])
            km_b = KaplanMeierFitter().fit(cohort_df.loc[below_mask, "_duration_days"], cohort_df.loc[below_mask, "_event_churned"])
            ret_above = float(km_a.predict(eff_horizon))
            ret_below = float(km_b.predict(eff_horizon))

            # Avoid division by zero / degenerate negative-driver features
            if ret_above <= ret_below:
                continue
            lift = ret_above / max(ret_below, 0.01)
            lr = logrank_test(
                cohort_df.loc[above_mask, "_duration_days"],
                cohort_df.loc[below_mask, "_duration_days"],
                event_observed_A=cohort_df.loc[above_mask, "_event_churned"],
                event_observed_B=cohort_df.loc[below_mask, "_event_churned"],
            )
            p_val = float(lr.p_value)
            # Rank by practical retention lift weighted by balanced cohort reach
            balance = min(n_above, n_below) / max(n_total, 1)
            score = lift * (0.6 + balance) * (ret_above - ret_below + 0.1)
            if score > best_score:
                best_score = score
                thr_fmt = int(thr) if float(thr).is_integer() else round(float(thr), 2)
                pretty_name = DEFAULT_BEHAVIORAL_LABELS.get(feat, feat.replace("_", " ").title())
                best_row = {
                    "feature": feat,
                    "label": pretty_name,
                    "threshold": float(thr),
                    "rule": f"{pretty_name} >= {thr_fmt}",
                    "horizon_day": int(eff_horizon),
                    "retention_above": round(ret_above, 4),
                    "retention_below": round(ret_below, 4),
                    "lift_multiplier": round(lift, 2),
                    "abs_diff_pp": round((ret_above - ret_below) * 100.0, 1),
                    "n_above": n_above,
                    "share_above_pct": round((n_above / n_total) * 100.0, 1),
                    "p_value": p_val,
                }
        if best_row is not None:
            rows.append(best_row)

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["lift_multiplier", "abs_diff_pp"], ascending=False).reset_index(drop=True)


@dataclass
class ChurnModelResult:
    """Artifacts from training the churn classifier and computing SHAP drivers."""

    model_name: str
    shap_engine: str
    roc_auc: float
    pr_auc: float
    churn_rate: float
    importance_df: pd.DataFrame
    shap_sample_df: pd.DataFrame
    scored_df: pd.DataFrame
    feature_cols: List[str] = field(default_factory=list)


def train_churn_model_and_shap(
    cohort_df: pd.DataFrame,
    feature_cols: Sequence[str],
    seed: int = 42,
) -> ChurnModelResult:
    """Train a lightweight XGBoost churn classifier (with fallback) and compute SHAP values."""
    cols = list(feature_cols)
    if len(cols) < 2:
        raise ValueError("Select at least 2 numeric behavioral features to train the churn model.")

    X = cohort_df[cols].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median(numeric_only=True)).fillna(0.0)
    y = cohort_df["_event_churned"].astype(int).to_numpy()

    if len(np.unique(y)) < 2:
        raise ValueError("Churned column must contain both retained (0) and churned (1) users.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y
    )

    model_name = "xgboost"
    try:
        from xgboost import XGBClassifier

        model = XGBClassifier(
            n_estimators=140,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=2,
            tree_method="hist",
        )
        model.fit(X_train, y_train)
    except Exception:
        try:
            from lightgbm import LGBMClassifier

            model = LGBMClassifier(
                n_estimators=140,
                max_depth=4,
                learning_rate=0.06,
                random_state=seed,
                n_jobs=2,
                verbose=-1,
            )
            model.fit(X_train, y_train)
            model_name = "lightgbm_fallback"
        except Exception:
            from sklearn.ensemble import HistGradientBoostingClassifier

            model = HistGradientBoostingClassifier(
                max_iter=120,
                max_depth=4,
                learning_rate=0.07,
                random_state=seed,
            )
            model.fit(X_train, y_train)
            model_name = "sklearn_hgb_fallback"

    test_probs = model.predict_proba(X_test)[:, 1]
    roc = float(roc_auc_score(y_test, test_probs))
    pr_auc = float(average_precision_score(y_test, test_probs))

    # Sample up to 600 rows from test set for crisp, fast SHAP plotting
    sample_size = min(600, len(X_test))
    X_sample = X_test.sample(n=sample_size, random_state=seed).reset_index(drop=True)

    shap_engine = "shap_tree_explainer"
    shap_matrix: Optional[np.ndarray] = None
    try:
        import shap

        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_sample)
        if isinstance(sv, list):
            sv = sv[1] if len(sv) > 1 else sv[0]
        sv_arr = np.asarray(sv, dtype=float)
        if sv_arr.ndim == 3:
            sv_arr = sv_arr[:, :, 1]
        if sv_arr.shape == X_sample.shape:
            shap_matrix = sv_arr
    except Exception:
        shap_matrix = None

    if shap_matrix is None:
        # Clean fallback: model-native pred_contribs (XGBoost) or finite-difference sensitivity
        if model_name == "xgboost":
            try:
                import xgboost as xgb

                dmat = xgb.DMatrix(X_sample)
                contribs = model.get_booster().predict(dmat, pred_contribs=True)
                shap_matrix = np.asarray(contribs[:, :-1], dtype=float)
                shap_engine = "xgboost_pred_contribs"
            except Exception:
                shap_matrix = None

    if shap_matrix is None:
        shap_engine = "permutation_sensitivity_fallback"
        base_prob = model.predict_proba(X_sample)[:, 1]
        rng = np.random.default_rng(seed)
        shap_matrix = np.zeros_like(X_sample.to_numpy(dtype=float))
        for j, col in enumerate(cols):
            X_perm = X_sample.copy()
            X_perm[col] = rng.permutation(X_perm[col].to_numpy())
            perm_prob = model.predict_proba(X_perm)[:, 1]
            shap_matrix[:, j] = base_prob - perm_prob

    mean_abs = np.mean(np.abs(shap_matrix), axis=0)
    mean_signed_corrs = []
    for j, col in enumerate(cols):
        xv = X_sample[col].to_numpy(dtype=float)
        sv_col = shap_matrix[:, j]
        if np.std(xv) <= 1e-12 or np.std(sv_col) <= 1e-12:
            mean_signed_corrs.append(0.0)
        else:
            corr = float(np.corrcoef(xv, sv_col)[0, 1])
            mean_signed_corrs.append(0.0 if math.isnan(corr) else corr)

    imp_rows = []
    for j, col in enumerate(cols):
        corr = mean_signed_corrs[j]
        direction = "Increases churn risk" if corr > 0.08 else ("Reduces churn risk (Retains)" if corr < -0.08 else "Mixed / nonlinear")
        imp_rows.append(
            {
                "feature": col,
                "label": DEFAULT_BEHAVIORAL_LABELS.get(col, col.replace("_", " ").title()),
                "mean_abs_shap": float(mean_abs[j]),
                "direction_corr": round(corr, 3),
                "direction": direction,
            }
        )
    importance_df = pd.DataFrame(imp_rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    # Compact long-form sample for directional SHAP scatter/strip chart (top 6 features)
    top_feats = list(importance_df["feature"].head(6))
    sample_long_rows = []
    sub_idx = np.linspace(0, len(X_sample) - 1, num=min(250, len(X_sample)), dtype=int)
    for feat in top_feats:
        j = cols.index(feat)
        fv = X_sample[feat].to_numpy(dtype=float)[sub_idx]
        fmin, fmax = float(np.min(fv)), float(np.max(fv))
        f_norm = (fv - fmin) / max(fmax - fmin, 1e-9)
        label = DEFAULT_BEHAVIORAL_LABELS.get(feat, feat.replace("_", " ").title())
        for val_raw, val_norm, sh in zip(fv, f_norm, shap_matrix[sub_idx, j]):
            sample_long_rows.append(
                {
                    "feature_label": label,
                    "shap_value": float(sh),
                    "feature_norm": float(val_norm),
                    "feature_raw": float(val_raw),
                }
            )
    shap_sample_df = pd.DataFrame(sample_long_rows)

    all_probs = model.predict_proba(X)[:, 1]
    scored_df = cohort_df[["_user_id", "_duration_days", "_event_churned"]].copy()
    scored_df.columns = ["user_id", "tenure_days", "churned"]
    scored_df["churn_risk_prob"] = np.round(all_probs, 4)
    scored_df["risk_tier"] = pd.cut(
        scored_df["churn_risk_prob"],
        bins=[-0.01, 0.30, 0.60, 1.01],
        labels=["Low Risk", "Medium Risk", "High Risk"],
    ).astype(str)

    return ChurnModelResult(
        model_name=model_name,
        shap_engine=shap_engine,
        roc_auc=roc,
        pr_auc=pr_auc,
        churn_rate=float(np.mean(y)),
        importance_df=importance_df,
        shap_sample_df=shap_sample_df,
        scored_df=scored_df,
        feature_cols=cols,
    )


def build_action_plan_markdown(
    cohort_size: int,
    aha_df: pd.DataFrame,
    model_result: ChurnModelResult,
    product_title: str = "SaaS Cohort",
) -> str:
    """Create a structured Executive Retention Action Plan in Markdown."""
    top_aha = aha_df.iloc[0].to_dict() if not aha_df.empty else None
    top_drivers = model_result.importance_df.head(4).to_dict(orient="records")
    high_risk_count = int((model_result.scored_df["risk_tier"] == "High Risk").sum())
    high_risk_pct = (high_risk_count / max(len(model_result.scored_df), 1)) * 100.0

    lines = [
        f"# Executive Retention Action Plan: {product_title}",
        "",
        "## Cohort Snapshot",
        f"- **Users Analyzed:** {cohort_size:,}",
        f"- **Observed Churn Rate:** {model_result.churn_rate * 100:.1f}%",
        f"- **Model Performance:** ROC-AUC `{model_result.roc_auc:.3f}` | PR-AUC `{model_result.pr_auc:.3f}` (`{model_result.model_name}`)",
        f"- **At-Risk Users (High Risk >= 60%):** {high_risk_count:,} ({high_risk_pct:.1f}%)",
        "",
    ]

    if top_aha:
        lines.extend(
            [
                "## #1 Behavioral \"Aha!\" Moment",
                f"- **Winning Threshold:** `{top_aha['rule']}`",
                f"- **Day-{top_aha['horizon_day']} Retention Lift:** **{top_aha['lift_multiplier']:.2f}x** "
                f"({top_aha['retention_above'] * 100:.1f}% vs. {top_aha['retention_below'] * 100:.1f}%)",
                f"- **Current Reach:** {top_aha['share_above_pct']:.1f}% of users hit this threshold ({top_aha['n_above']:,} users).",
                f"- **Statistical Significance:** log-rank p = `{top_aha['p_value']:.2e}`",
                "",
            ]
        )

    lines.append("## Top SHAP Churn & Retention Drivers")
    for idx, drv in enumerate(top_drivers, start=1):
        lines.append(
            f"{idx}. **{drv['label']}** (mean |SHAP| = `{drv['mean_abs_shap']:.3f}`) - {drv['direction']}"
        )

    lines.extend(
        [
            "",
            "## 30-Day Onboarding Execution Sprint",
        ]
    )
    if top_aha:
        lines.extend(
            [
                f"1. **Days 1-7 (Activation Funnel):** Redesign the first-run checklist to push every new signup to `{top_aha['rule']}` in their first session. Remove non-essential settings steps.",
                f"2. **Days 8-14 (Lifecycle Triggers):** Send a targeted in-app + email nudge at Hour 18 to users still below `{top_aha['rule']}`, linking straight to a 1-click template.",
            ]
        )
    else:
        lines.append("1. **Days 1-14 (Activation Instrumentation):** Instrument Day-1 core actions and re-run threshold discovery after collecting 30 days of events.")

    lines.extend(
        [
            f"3. **Days 15-21 (Save Playbook):** Route the {high_risk_count:,} High-Risk accounts into automated CSM/founder outreach before Day-14 churn cliff.",
            "4. **Days 22-30 (Holdout Experiment):** A/B test the new onboarding flow against control (50/50 split) measuring Day-30 Kaplan-Meier survival lift.",
            "",
            "*Generated by Churn Lens - Behavioral Retention Diagnostics.*",
        ]
    )
    return "\n".join(lines)


class _ActionPlanPDF(FPDF):
    def header(self) -> None:
        self.set_fill_color(9, 13, 26)
        self.rect(0, 0, 210, 20, style="F")
        self.set_text_color(167, 139, 250)
        self.set_font("helvetica", "B", 11)
        self.set_xy(12, 6)
        self.cell(0, 8, sanitize_pdf_text("Churn Lens - Executive Retention Action Plan"))
        self.ln(18)

    def footer(self) -> None:
        self.set_y(-13)
        self.set_font("helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 8, sanitize_pdf_text(f"Generated by Churn Lens | Page {self.page_no()}"), align="C")


def generate_action_plan_pdf(
    cohort_size: int,
    aha_df: pd.DataFrame,
    model_result: ChurnModelResult,
    product_title: str = "SaaS Cohort",
) -> bytes:
    """Render a Latin-1 sanitized Executive Retention Action Plan PDF via fpdf2."""
    pdf = _ActionPlanPDF()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    pdf.set_text_color(15, 23, 42)
    pdf.set_font("helvetica", "B", 18)
    pdf.cell(0, 10, sanitize_pdf_text(f"Retention Diagnostic: {product_title}"), new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("helvetica", "", 10)
    pdf.set_text_color(71, 85, 105)
    high_risk_n = int((model_result.scored_df["risk_tier"] == "High Risk").sum())
    pdf.cell(
        0,
        6,
        sanitize_pdf_text(
            f"Cohort N = {cohort_size:,} | Churn Rate = {model_result.churn_rate * 100:.1f}% | "
            f"ROC-AUC = {model_result.roc_auc:.3f} | High-Risk Users = {high_risk_n:,}"
        ),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(5)

    # Aha! Moment Highlight
    if not aha_df.empty:
        top = aha_df.iloc[0]
        pdf.set_fill_color(243, 240, 255)
        pdf.set_draw_color(167, 139, 250)
        pdf.set_font("helvetica", "B", 12)
        pdf.set_text_color(76, 29, 149)
        pdf.cell(0, 8, sanitize_pdf_text("1. #1 Behavioral Aha! Moment"), new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(15, 23, 42)
        pdf.set_font("helvetica", "", 10)
        summary = (
            f"Threshold: {top['rule']} | Day-{int(top['horizon_day'])} Retention Lift: {top['lift_multiplier']:.2f}x "
            f"({top['retention_above'] * 100:.1f}% vs. {top['retention_below'] * 100:.1f}%). "
            f"Currently reached by {top['share_above_pct']:.1f}% of users (log-rank p = {top['p_value']:.2e})."
        )
        pdf.multi_cell(0, 6.5, sanitize_pdf_text(summary), border=1, fill=True, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(5)

    # Top SHAP Drivers table
    pdf.set_font("helvetica", "B", 12)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 8, sanitize_pdf_text("2. Top Churn Drivers (SHAP Importance)"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_fill_color(15, 23, 42)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("helvetica", "B", 9)
    pdf.cell(72, 7, sanitize_pdf_text("Feature"), border=1, fill=True)
    pdf.cell(32, 7, sanitize_pdf_text("Mean |SHAP|"), border=1, fill=True, align="C")
    pdf.cell(28, 7, sanitize_pdf_text("Corr w/ Churn"), border=1, fill=True, align="C")
    pdf.cell(53, 7, sanitize_pdf_text("Effect Direction"), border=1, fill=True, align="C", new_x="LMARGIN", new_y="NEXT")

    pdf.set_text_color(15, 23, 42)
    pdf.set_font("helvetica", "", 8.5)
    for _, row in model_result.importance_df.head(8).iterrows():
        pdf.cell(72, 7, sanitize_pdf_text(row["label"])[:36], border=1)
        pdf.cell(32, 7, sanitize_pdf_text(f"{row['mean_abs_shap']:.4f}"), border=1, align="C")
        pdf.cell(28, 7, sanitize_pdf_text(f"{row['direction_corr']:+.2f}"), border=1, align="C")
        pdf.cell(53, 7, sanitize_pdf_text(row["direction"])[:28], border=1, align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)

    # 30-Day Execution Plan
    pdf.set_font("helvetica", "B", 12)
    pdf.cell(0, 8, sanitize_pdf_text("3. 30-Day Onboarding Execution Sprint"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("helvetica", "", 9.5)
    plan_md = build_action_plan_markdown(cohort_size, aha_df, model_result, product_title)
    sprint_lines = [ln for ln in plan_md.splitlines() if ln.strip().startswith(("1.", "2.", "3.", "4."))]
    for ln in sprint_lines:
        clean_ln = ln.replace("**", "").replace("`", "")
        pdf.multi_cell(0, 6, sanitize_pdf_text(clean_ln), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1.5)

    raw_bytes = pdf.output()
    return bytes(raw_bytes) if not isinstance(raw_bytes, bytes) else raw_bytes
