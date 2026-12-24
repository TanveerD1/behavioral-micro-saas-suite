"""Core psychometric cleaning, reliability, EFA, and PDF reporting engine for SurveyClean AI."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple
import unicodedata

from fpdf import FPDF
import numpy as np
import pandas as pd
from scipy import stats


DEMO_CONSTRUCTS: Dict[str, List[str]] = {
    "Usability": ["USE_1", "USE_2", "USE_3", "USE_4", "USE_5", "USE_6_R"],
    "Trust": ["TRS_1", "TRS_2", "TRS_3", "TRS_4", "TRS_5_R", "TRS_6"],
    "Impact_Clarity": ["IMP_1", "IMP_2", "IMP_3", "IMP_4", "IMP_5_R", "IMP_6"],
    "Advocacy": ["ADV_1", "ADV_2", "ADV_3", "ADV_4", "ADV_5_R", "ADV_6"],
}

DEMO_REVERSE_ITEMS: List[str] = ["USE_6_R", "TRS_5_R", "IMP_5_R", "ADV_5_R"]

DEMO_ITEM_LABELS: Dict[str, str] = {
    "USE_1": "Finding the right workflow on the portal is effortless.",
    "USE_2": "Forms load reliably and save my progress clearly.",
    "USE_3": "Navigation menus match how our team thinks about tasks.",
    "USE_4": "I can complete core reporting steps without external help.",
    "USE_5": "Error messages explain clearly how to fix input issues.",
    "USE_6_R": "(Rev) Completing routine submissions feels confusing and slow.",
    "TRS_1": "I trust this platform to handle sensitive beneficiary data safely.",
    "TRS_2": "Permissions and data-sharing rules are transparent.",
    "TRS_3": "Program recommendations feel unbiased and evidence-based.",
    "TRS_4": "Support resolves privacy or account issues promptly.",
    "TRS_5_R": "(Rev) I worry that exported reports expose confidential details.",
    "TRS_6": "Our team relies on the platform's numbers for donor reviews.",
    "IMP_1": "Dashboards make program outcomes easy to understand.",
    "IMP_2": "Metrics clearly distinguish outputs from long-term impact.",
    "IMP_3": "Visual summaries help leadership prioritize interventions.",
    "IMP_4": "Quarterly comparisons highlight what truly changed.",
    "IMP_5_R": "(Rev) The KPI definitions feel vague and inconsistent.",
    "IMP_6": "This tool helps me both trust numbers and navigate menus easily.",
    "ADV_1": "I would recommend this platform to peer NGO teams.",
    "ADV_2": "I intend to keep using this platform next fiscal year.",
    "ADV_3": "I speak positively about our experience with stakeholders.",
    "ADV_4": "This tool is worth our annual budget allocation.",
    "ADV_5_R": "(Rev) I would switch away immediately if a free option appeared.",
    "ADV_6": "Even on cloudy days the office plant looks green.",
}


def sanitize_pdf_text(text: object) -> str:
    """Sanitize arbitrary text to pure printable Latin-1/ASCII for fpdf2 core fonts."""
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
        "\u03b1": "alpha",
        "\u03c7": "chi",
        "\u00b2": "^2",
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


def generate_demo_survey(n_rows: int = 2500, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic 24-item, 4-construct NGO/UX Likert survey with quality issues."""
    rng = np.random.default_rng(seed)

    # Correlated latent factor covariance matrix (realistic survey constructs)
    cov = np.array(
        [
            [1.00, 0.32, 0.28, 0.36],
            [0.32, 1.00, 0.30, 0.40],
            [0.28, 0.30, 1.00, 0.34],
            [0.36, 0.40, 0.34, 1.00],
        ]
    )
    latents = rng.multivariate_normal(np.zeros(4), cov, size=n_rows)

    all_items: List[str] = []
    for cols in DEMO_CONSTRUCTS.values():
        all_items.extend(cols)

    loadings: Dict[str, np.ndarray] = {}
    for idx, (_construct, cols) in enumerate(DEMO_CONSTRUCTS.items()):
        for col in cols:
            vec = np.zeros(4)
            vec[idx] = 0.80 if col not in DEMO_REVERSE_ITEMS else -0.76
            loadings[col] = vec

    # Inject one realistic cross-loading item and one weak/unrelated item
    loadings["IMP_6"] = np.array([0.48, 0.46, 0.38, 0.08])
    loadings["ADV_6"] = np.array([0.05, 0.03, 0.04, 0.14])

    data: Dict[str, object] = {
        "respondent_id": [f"RSP-{i + 1:05d}" for i in range(n_rows)],
        "cohort": rng.choice(["Field Ops", "Program Leads", "M&E Analysts", "Donors"], size=n_rows, p=[0.32, 0.28, 0.24, 0.16]),
        "region": rng.choice(["North America", "Europe", "South Asia", "East Africa", "LATAM"], size=n_rows),
        "completion_seconds": np.clip(rng.lognormal(mean=5.35, sigma=0.36, size=n_rows), 75, 1400).round(1),
    }

    matrix = np.zeros((n_rows, len(all_items)), dtype=float)
    for j, col in enumerate(all_items):
        signal = latents @ loadings[col]
        noise_scale = float(np.sqrt(max(0.18, 1.0 - np.sum(loadings[col] ** 2))))
        raw_score = 3.25 + 1.05 * signal + rng.normal(0.0, 0.95 * noise_scale, size=n_rows)
        if col in DEMO_REVERSE_ITEMS:
            raw_score = 6.0 - (3.25 + 1.05 * (-signal) + rng.normal(0.0, 0.95 * noise_scale, size=n_rows))
        matrix[:, j] = np.clip(np.rint(raw_score), 1, 5)

    # Inject ~6% speeders (very short completion times + noisy responses)
    n_speeders = int(0.06 * n_rows)
    speeder_idx = rng.choice(n_rows, size=n_speeders, replace=False)
    comp_times = np.array(data["completion_seconds"], dtype=float)
    comp_times[speeder_idx] = rng.uniform(18.0, 54.0, size=n_speeders).round(1)
    matrix[speeder_idx, :] = rng.integers(1, 6, size=(n_speeders, len(all_items)))
    data["completion_seconds"] = comp_times

    # Inject ~5% straight-liners (zero variance across all Likert items)
    remaining = np.setdiff1d(np.arange(n_rows), speeder_idx)
    n_straight = int(0.05 * n_rows)
    straight_idx = rng.choice(remaining, size=n_straight, replace=False)
    straight_vals = rng.choice([1, 3, 4, 5], size=n_straight, p=[0.1, 0.45, 0.25, 0.2])
    for row_i, val in zip(straight_idx, straight_vals):
        matrix[row_i, :] = val

    # Inject ~4% contradictory responders (strongly agree on BOTH positive and reverse-coded items)
    remaining2 = np.setdiff1d(remaining, straight_idx)
    n_contra = int(0.04 * n_rows)
    contra_idx = rng.choice(remaining2, size=n_contra, replace=False)
    for row_i in contra_idx:
        for col_j, col_name in enumerate(all_items):
            if col_name in DEMO_REVERSE_ITEMS:
                matrix[row_i, col_j] = rng.choice([4, 5])
            else:
                matrix[row_i, col_j] = rng.choice([4, 5])

    # Inject small realistic item-level missingness (~0.8%)
    miss_mask = rng.random(matrix.shape) < 0.008
    matrix[miss_mask] = np.nan

    for j, col in enumerate(all_items):
        data[col] = matrix[:, j]

    return pd.DataFrame(data)


def infer_default_constructs(item_cols: Sequence[str]) -> Dict[str, List[str]]:
    """Infer construct groupings from column prefixes when possible."""
    groups: Dict[str, List[str]] = {}
    for col in item_cols:
        prefix = re.split(r"[_\-\s]", str(col).strip())[0].upper()
        if not prefix:
            prefix = "SCALE"
        groups.setdefault(prefix, []).append(col)
    return {k: v for k, v in groups.items() if len(v) >= 2} or {"Overall_Scale": list(item_cols)}


def reverse_code_items(
    df: pd.DataFrame,
    item_cols: Sequence[str],
    reverse_cols: Sequence[str],
    scale_min: float,
    scale_max: float,
) -> pd.DataFrame:
    """Return numeric item matrix with reverse-coded columns flipped."""
    numeric = df[list(item_cols)].apply(pd.to_numeric, errors="coerce").copy()
    rev_set = set(reverse_cols)
    for col in item_cols:
        if col in rev_set:
            numeric[col] = (scale_min + scale_max) - numeric[col]
    return numeric


def cronbach_alpha(matrix_df: pd.DataFrame) -> float:
    """Compute standardized-free raw Cronbach's alpha on complete cases."""
    clean = matrix_df.dropna(how="any")
    if clean.shape[0] < 5 or clean.shape[1] < 2:
        return float("nan")
    arr = clean.to_numpy(dtype=float)
    item_vars = np.var(arr, axis=0, ddof=1)
    total_var = float(np.var(np.sum(arr, axis=1), ddof=1))
    k = arr.shape[1]
    if total_var <= 1e-12:
        return 0.0
    return float((k / (k - 1.0)) * (1.0 - float(np.sum(item_vars)) / total_var))


def item_total_correlations(matrix_df: pd.DataFrame) -> Dict[str, float]:
    """Compute corrected item-total Pearson correlations for each item."""
    clean = matrix_df.dropna(how="any")
    result: Dict[str, float] = {}
    if clean.shape[0] < 5 or clean.shape[1] < 2:
        return {col: float("nan") for col in matrix_df.columns}
    arr = clean.to_numpy(dtype=float)
    total = np.sum(arr, axis=1)
    for idx, col in enumerate(clean.columns):
        rest = total - arr[:, idx]
        if np.std(arr[:, idx]) <= 1e-12 or np.std(rest) <= 1e-12:
            result[col] = 0.0
        else:
            corr = float(np.corrcoef(arr[:, idx], rest)[0, 1])
            result[col] = 0.0 if math.isnan(corr) else corr
    return result


def compute_kmo_bartlett(corr: np.ndarray, n_obs: int) -> Tuple[float, float, float]:
    """Pure NumPy/SciPy Kaiser-Meyer-Olkin MSA and Bartlett's test of sphericity."""
    p = corr.shape[0]
    if p < 2 or n_obs <= p + 2:
        return float("nan"), float("nan"), float("nan")

    # Regularize slightly if near-singular
    eps = 1e-6
    corr_reg = corr.copy()
    np.fill_diagonal(corr_reg, 1.0)
    try:
        inv_corr = np.linalg.inv(corr_reg)
    except np.linalg.LinAlgError:
        inv_corr = np.linalg.pinv(corr_reg + eps * np.eye(p))

    diag_inv = np.sqrt(np.maximum(np.diag(inv_corr), 1e-12))
    partial = -inv_corr / np.outer(diag_inv, diag_inv)
    np.fill_diagonal(partial, 0.0)
    corr_off = corr_reg.copy()
    np.fill_diagonal(corr_off, 0.0)

    sum_r2 = float(np.sum(corr_off ** 2))
    sum_p2 = float(np.sum(partial ** 2))
    kmo = sum_r2 / (sum_r2 + sum_p2) if (sum_r2 + sum_p2) > 0 else float("nan")

    sign, logdet = np.linalg.slogdet(corr_reg)
    if sign <= 0:
        eigvals = np.maximum(np.linalg.eigvalsh(corr_reg), 1e-8)
        logdet = float(np.sum(np.log(eigvals)))
    chi_sq = -(n_obs - 1.0 - (2.0 * p + 5.0) / 6.0) * logdet
    chi_sq = max(0.0, float(chi_sq))
    dof = p * (p - 1) / 2.0
    p_val = float(stats.chi2.sf(chi_sq, dof))
    return float(kmo), chi_sq, p_val


def varimax_rotation(phi: np.ndarray, gamma: float = 1.0, q: int = 50, tol: float = 1e-6) -> np.ndarray:
    """Orthogonal Varimax rotation implemented in pure NumPy."""
    p, k = phi.shape
    if k <= 1:
        return phi.copy()
    rotation = np.eye(k)
    d_prev = 0.0
    for _ in range(q):
        lam = phi @ rotation
        u, s, vt = np.linalg.svd(
            phi.T @ (lam ** 3 - (gamma / p) * lam @ np.diag(np.sum(lam ** 2, axis=0)))
        )
        rotation = u @ vt
        d_curr = float(np.sum(s))
        if d_prev != 0.0 and d_curr / d_prev < 1.0 + tol:
            break
        d_prev = d_curr
    return phi @ rotation


def run_varimax_efa(
    coded_df: pd.DataFrame,
    n_factors: int,
) -> Tuple[pd.DataFrame, np.ndarray, float, float, float, str]:
    """Run Varimax EFA with factor_analyzer first, falling back cleanly to NumPy/SciPy."""
    clean = coded_df.dropna(how="any")
    cols = list(clean.columns)
    n_obs, p = clean.shape
    if n_obs < max(15, p + 2) or p < 3:
        empty_loadings = pd.DataFrame(np.zeros((p, 1)), index=cols, columns=["F1"])
        return empty_loadings, np.ones(p), float("nan"), float("nan"), float("nan"), "insufficient_data"

    n_factors = max(1, min(int(n_factors), p - 1))
    arr = clean.to_numpy(dtype=float)
    std = np.std(arr, axis=0, ddof=1)
    keep_mask = std > 1e-10
    if int(np.sum(keep_mask)) < 3:
        empty_loadings = pd.DataFrame(np.zeros((p, 1)), index=cols, columns=["F1"])
        return empty_loadings, np.ones(p), float("nan"), float("nan"), float("nan"), "constant_items"

    corr = np.corrcoef(arr[:, keep_mask], rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)
    active_cols = [c for c, ok in zip(cols, keep_mask) if ok]
    n_factors = max(1, min(n_factors, len(active_cols) - 1))

    # Try factor_analyzer first; sklearn 1.9 / numpy 2.x incompatibilities fall back seamlessly
    try:
        from factor_analyzer import FactorAnalyzer
        from factor_analyzer.factor_analyzer import calculate_bartlett_sphericity, calculate_kmo

        fa_input = pd.DataFrame(arr[:, keep_mask], columns=active_cols)
        _kmo_all, kmo_model = calculate_kmo(fa_input)
        chi_sq, p_val = calculate_bartlett_sphericity(fa_input)
        fa = FactorAnalyzer(n_factors=n_factors, rotation="varimax", method="principal")
        fa.fit(fa_input)
        loadings_mat = np.asarray(fa.loadings_, dtype=float)
        eigenvalues, _ = fa.get_eigenvalues()
        eigenvalues = np.asarray(eigenvalues, dtype=float)
        engine = "factor_analyzer"
    except Exception:
        kmo_model, chi_sq, p_val = compute_kmo_bartlett(corr, n_obs)
        eigvals, eigvecs = np.linalg.eigh(corr)
        order = np.argsort(eigvals)[::-1]
        eigenvalues = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]
        top_vals = eigenvalues[:n_factors]
        top_vecs = eigvecs[:, :n_factors]
        raw_loadings = top_vecs * np.sqrt(np.maximum(top_vals, 0.0))
        loadings_mat = varimax_rotation(raw_loadings)
        engine = "numpy_scipy_varimax_fallback"

    # Flip sign of each factor so largest absolute loading is positive for readability
    for k in range(loadings_mat.shape[1]):
        idx_max = int(np.argmax(np.abs(loadings_mat[:, k])))
        if loadings_mat[idx_max, k] < 0:
            loadings_mat[:, k] *= -1.0

    factor_names = [f"Factor {i + 1}" for i in range(loadings_mat.shape[1])]
    loadings_df = pd.DataFrame(loadings_mat, index=active_cols, columns=factor_names)
    return loadings_df, eigenvalues, float(kmo_model), float(chi_sq), float(p_val), engine


@dataclass
class AuditResult:
    """Complete output of a SurveyClean AI psychometric audit."""

    raw_rows: int
    clean_rows: int
    removed_rows: int
    flagged_df: pd.DataFrame
    cleaned_df: pd.DataFrame
    summary_counts: Dict[str, int]
    construct_stats: pd.DataFrame
    item_diagnostics: pd.DataFrame
    loadings_df: pd.DataFrame
    eigenvalues: np.ndarray
    kmo: float
    bartlett_chi2: float
    bartlett_p: float
    efa_engine: str
    suggested_n_factors: int
    scale_min: float
    scale_max: float
    flagged_items: List[Dict[str, object]] = field(default_factory=list)


def _rewrite_advice(item: str, issue: str, primary_factor: str, secondary_factor: str, max_loading: float) -> str:
    if issue == "Cross-loading":
        return (
            f"Split '{item}' into two single-concept questions: it pulls strongly on both "
            f"{primary_factor} and {secondary_factor}. Remove compound clauses like 'and' or 'both'."
        )
    if issue == "Weak loading":
        return (
            f"Rewrite or drop '{item}' (peak |loading| = {max_loading:.2f} < 0.40). "
            f"Anchor the wording to a concrete behavior tied directly to {primary_factor}."
        )
    if issue == "Low item-total correlation":
        return (
            f"Check whether '{item}' is ambiguously phrased or mistakenly reverse-coded. "
            f"Low corrected item-total correlation drags down construct Cronbach's alpha."
        )
    return "Item performs cleanly; retain in final scale."


def run_psychometric_audit(
    df: pd.DataFrame,
    id_col: str,
    time_col: Optional[str],
    item_cols: Sequence[str],
    reverse_cols: Sequence[str],
    constructs: Dict[str, List[str]],
    scale_min: float = 1.0,
    scale_max: float = 5.0,
    speeder_seconds: float = 60.0,
    straightline_std: float = 0.25,
    contra_diff_threshold: float = 2.0,
    n_factors: Optional[int] = None,
) -> AuditResult:
    """Execute end-to-end data quality filtering, reliability, EFA, and item coaching."""
    if len(item_cols) < 3:
        raise ValueError("Please select at least 3 Likert item columns to run an audit.")

    work = df.copy()
    raw_items = work[list(item_cols)].apply(pd.to_numeric, errors="coerce")
    coded_all = reverse_code_items(work, item_cols, reverse_cols, scale_min, scale_max)

    # 1. Speeder detection
    if time_col and time_col in work.columns:
        comp_sec = pd.to_numeric(work[time_col], errors="coerce")
        is_speeder = comp_sec < float(speeder_seconds)
    else:
        comp_sec = pd.Series(np.nan, index=work.index)
        is_speeder = pd.Series(False, index=work.index)

    # 2. Straight-liner detection (low SD across raw responses with >= 3 answered items)
    answered_count = raw_items.notna().sum(axis=1)
    row_sd = raw_items.std(axis=1, ddof=0)
    is_straightliner = (answered_count >= 3) & (row_sd <= float(straightline_std))

    # 3. Contradictory responder detection (raw positive vs raw reverse-coded inside same construct)
    is_contra = pd.Series(False, index=work.index)
    rev_set = set(reverse_cols)
    contra_checks = []
    for _cname, citems in constructs.items():
        pos_items = [c for c in citems if c in item_cols and c not in rev_set]
        rev_items = [c for c in citems if c in item_cols and c in rev_set]
        if pos_items and rev_items:
            pos_mean = raw_items[pos_items].mean(axis=1)
            rev_raw_mean = raw_items[rev_items].mean(axis=1)
            # Contradiction: agreeing with both positive AND reverse-coded raw wording (or disagreeing with both)
            same_extreme_high = (pos_mean >= scale_max - 1.1) & (rev_raw_mean >= scale_max - 1.1)
            same_extreme_low = (pos_mean <= scale_min + 1.1) & (rev_raw_mean <= scale_min + 1.1)
            # Also check coded discrepancy exceeding threshold
            coded_pos = coded_all[pos_items].mean(axis=1)
            coded_rev = coded_all[rev_items].mean(axis=1)
            large_gap = (coded_pos - coded_rev).abs() >= float(contra_diff_threshold) + 0.6
            contra_checks.append(same_extreme_high | same_extreme_low | large_gap)
    if contra_checks:
        combined = pd.concat(contra_checks, axis=1)
        is_contra = combined.any(axis=1)

    flag_reasons: List[str] = []
    for sp, st_line, co in zip(is_speeder, is_straightliner, is_contra):
        reasons = []
        if bool(sp):
            reasons.append("Speeder")
        if bool(st_line):
            reasons.append("Straight-liner")
        if bool(co):
            reasons.append("Contradictory")
        flag_reasons.append(", ".join(reasons) if reasons else "Clean")

    flagged_df = work.copy()
    flagged_df["flag_speeder"] = is_speeder.fillna(False).to_numpy()
    flagged_df["flag_straightliner"] = is_straightliner.fillna(False).to_numpy()
    flagged_df["flag_contradictory"] = is_contra.fillna(False).to_numpy()
    flagged_df["audit_status"] = flag_reasons
    flagged_df["response_sd"] = row_sd.round(3)
    if time_col and time_col in work.columns:
        flagged_df["completion_sec_num"] = comp_sec.round(1)

    keep_mask = ~(flagged_df["flag_speeder"] | flagged_df["flag_straightliner"] | flagged_df["flag_contradictory"])
    cleaned_df = work.loc[keep_mask].copy().reset_index(drop=True)
    coded_clean = coded_all.loc[keep_mask].copy().reset_index(drop=True)

    # 4. Construct reliability (Cronbach's alpha)
    construct_rows = []
    item_to_construct: Dict[str, str] = {}
    item_itc_map: Dict[str, float] = {}
    for cname, citems in constructs.items():
        valid_citems = [c for c in citems if c in coded_clean.columns]
        if len(valid_citems) < 2:
            continue
        for c in valid_citems:
            item_to_construct[c] = cname
        sub_clean = coded_clean[valid_citems]
        sub_raw = coded_all[valid_citems]
        alpha_clean = cronbach_alpha(sub_clean)
        alpha_raw = cronbach_alpha(sub_raw)
        itcs = item_total_correlations(sub_clean)
        item_itc_map.update(itcs)
        mean_score = float(sub_clean.mean(axis=1).mean())
        sd_score = float(sub_clean.mean(axis=1).std(ddof=1))

        if math.isnan(alpha_clean):
            rating = "Insufficient data"
        elif alpha_clean >= 0.85:
            rating = "Excellent"
        elif alpha_clean >= 0.70:
            rating = "Acceptable"
        elif alpha_clean >= 0.60:
            rating = "Questionable"
        else:
            rating = "Poor"

        construct_rows.append(
            {
                "Construct": cname,
                "Items": len(valid_citems),
                "Raw Alpha": round(alpha_raw, 3) if not math.isnan(alpha_raw) else None,
                "Cleaned Alpha": round(alpha_clean, 3) if not math.isnan(alpha_clean) else None,
                "Alpha Gain": round(alpha_clean - alpha_raw, 3) if (not math.isnan(alpha_clean) and not math.isnan(alpha_raw)) else None,
                "Mean": round(mean_score, 2),
                "SD": round(sd_score, 2),
                "Reliability Tier": rating,
            }
        )
    construct_stats = pd.DataFrame(construct_rows)

    # 5. EFA
    kaiser_guess = max(1, min(len(constructs) if constructs else 2, len(item_cols) - 1))
    chosen_factors = kaiser_guess if n_factors is None else max(1, min(int(n_factors), len(item_cols) - 1))
    loadings_df, eigenvalues, kmo, bartlett_chi2, bartlett_p, efa_engine = run_varimax_efa(
        coded_clean, n_factors=chosen_factors
    )
    suggested_n = int(np.sum(eigenvalues > 1.0)) if len(eigenvalues) else chosen_factors
    suggested_n = max(1, suggested_n)

    # 6. Item diagnostics & rewrite coaching
    item_rows = []
    flagged_items: List[Dict[str, object]] = []
    for col in item_cols:
        itc = item_itc_map.get(col, float("nan"))
        if col in loadings_df.index:
            abs_loads = loadings_df.loc[col].abs().sort_values(ascending=False)
            primary_factor = str(abs_loads.index[0])
            primary_val = float(abs_loads.iloc[0])
            secondary_factor = str(abs_loads.index[1]) if len(abs_loads) > 1 else "-"
            secondary_val = float(abs_loads.iloc[1]) if len(abs_loads) > 1 else 0.0
            communality = float(np.sum(loadings_df.loc[col].to_numpy(dtype=float) ** 2))
        else:
            primary_factor, secondary_factor = "-", "-"
            primary_val, secondary_val, communality = 0.0, 0.0, 0.0

        is_cross = (len(loadings_df.columns) > 1) and (secondary_val >= 0.32) and ((primary_val - secondary_val) < 0.20)
        is_weak = primary_val < 0.40
        is_low_itc = (not math.isnan(itc)) and (itc < 0.30)

        if is_cross:
            issue = "Cross-loading"
        elif is_weak:
            issue = "Weak loading"
        elif is_low_itc:
            issue = "Low item-total correlation"
        else:
            issue = "OK"

        advice = _rewrite_advice(col, issue, primary_factor, secondary_factor, primary_val)
        row = {
            "Item": col,
            "Construct": item_to_construct.get(col, "Unassigned"),
            "Reverse Coded": "Yes" if col in rev_set else "No",
            "Primary Factor": primary_factor,
            "Primary |Loading|": round(primary_val, 3),
            "Secondary |Loading|": round(secondary_val, 3),
            "Communality": round(communality, 3),
            "Item-Total r": round(itc, 3) if not math.isnan(itc) else None,
            "Diagnostic Flag": issue,
            "Rewrite Guidance": advice,
        }
        item_rows.append(row)
        if issue != "OK":
            flagged_items.append(row)

    item_diagnostics = pd.DataFrame(item_rows)

    summary_counts = {
        "total": int(len(work)),
        "clean": int(keep_mask.sum()),
        "removed": int((~keep_mask).sum()),
        "speeders": int(flagged_df["flag_speeder"].sum()),
        "straightliners": int(flagged_df["flag_straightliner"].sum()),
        "contradictory": int(flagged_df["flag_contradictory"].sum()),
        "flagged_items": int(len(flagged_items)),
    }

    return AuditResult(
        raw_rows=int(len(work)),
        clean_rows=int(keep_mask.sum()),
        removed_rows=int((~keep_mask).sum()),
        flagged_df=flagged_df,
        cleaned_df=cleaned_df,
        summary_counts=summary_counts,
        construct_stats=construct_stats,
        item_diagnostics=item_diagnostics,
        loadings_df=loadings_df,
        eigenvalues=eigenvalues,
        kmo=kmo,
        bartlett_chi2=bartlett_chi2,
        bartlett_p=bartlett_p,
        efa_engine=efa_engine,
        suggested_n_factors=suggested_n,
        scale_min=scale_min,
        scale_max=scale_max,
        flagged_items=flagged_items,
    )


class _AppendixPDF(FPDF):
    def header(self) -> None:
        self.set_fill_color(11, 17, 32)
        self.rect(0, 0, 210, 20, style="F")
        self.set_text_color(34, 211, 238)
        self.set_font("helvetica", "B", 11)
        self.set_xy(12, 6)
        self.cell(0, 8, sanitize_pdf_text("SurveyClean AI - Statistical Psychometric Appendix"))
        self.ln(18)

    def footer(self) -> None:
        self.set_y(-13)
        self.set_font("helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 8, sanitize_pdf_text(f"Generated by SurveyClean AI | Page {self.page_no()}"), align="C")


def generate_pdf_appendix(result: AuditResult, project_title: str = "Survey Psychometric Audit") -> bytes:
    """Build a downloadable Latin-1 safe PDF Statistical Appendix using fpdf2."""
    pdf = _AppendixPDF()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    pdf.set_text_color(15, 23, 42)
    pdf.set_font("helvetica", "B", 18)
    pdf.cell(0, 10, sanitize_pdf_text(project_title), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("helvetica", "", 10)
    pdf.set_text_color(71, 85, 105)
    pdf.cell(
        0,
        6,
        sanitize_pdf_text(
            f"Raw N = {result.raw_rows:,} | Clean N = {result.clean_rows:,} | "
            f"Removed = {result.removed_rows:,} ({(result.removed_rows / max(result.raw_rows, 1)) * 100:.1f}%)"
        ),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(4)

    # Executive Summary box
    pdf.set_fill_color(241, 245, 249)
    pdf.set_draw_color(203, 213, 225)
    pdf.set_font("helvetica", "B", 12)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 8, sanitize_pdf_text("1. Data Quality Screening Summary"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("helvetica", "", 10)
    c = result.summary_counts
    summary_rows = [
        ("Total Uploaded Responses", f"{c['total']:,}"),
        ("Speeders Flagged", f"{c['speeders']:,}"),
        ("Straight-liners Flagged", f"{c['straightliners']:,}"),
        ("Contradictory Responders Flagged", f"{c['contradictory']:,}"),
        ("Final Retained Clean Sample", f"{c['clean']:,}"),
        ("KMO Sampling Adequacy", f"{result.kmo:.3f}" if not math.isnan(result.kmo) else "N/A"),
        ("Bartlett Chi-Square (p-value)", f"{result.bartlett_chi2:.1f} (p = {result.bartlett_p:.2e})" if not math.isnan(result.bartlett_chi2) else "N/A"),
        ("Kaiser Suggested Factors (Eigenvalue > 1)", f"{result.suggested_n_factors}"),
        ("EFA Computation Engine", result.efa_engine),
    ]
    for label, val in summary_rows:
        pdf.set_font("helvetica", "B", 9)
        pdf.cell(95, 7, sanitize_pdf_text(label), border=1, fill=True)
        pdf.set_font("helvetica", "", 9)
        pdf.cell(90, 7, sanitize_pdf_text(val), border=1, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)

    # Construct Reliability table
    pdf.set_font("helvetica", "B", 12)
    pdf.cell(0, 8, sanitize_pdf_text("2. Construct Reliability (Cronbach's Alpha)"), new_x="LMARGIN", new_y="NEXT")
    headers = [("Construct", 48), ("Items", 16), ("Raw Alpha", 24), ("Clean Alpha", 26), ("Gain", 20), ("Mean/SD", 26), ("Tier", 25)]
    pdf.set_fill_color(15, 23, 42)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("helvetica", "B", 8)
    for text, width in headers:
        pdf.cell(width, 7, sanitize_pdf_text(text), border=1, fill=True, align="C")
    pdf.ln()

    pdf.set_text_color(15, 23, 42)
    pdf.set_font("helvetica", "", 8)
    for _, row in result.construct_stats.iterrows():
        raw_a = f"{row['Raw Alpha']:.3f}" if pd.notna(row["Raw Alpha"]) else "N/A"
        cln_a = f"{row['Cleaned Alpha']:.3f}" if pd.notna(row["Cleaned Alpha"]) else "N/A"
        gain_a = f"{row['Alpha Gain']:+.3f}" if pd.notna(row["Alpha Gain"]) else "N/A"
        ms = f"{row['Mean']:.2f} / {row['SD']:.2f}"
        pdf.cell(48, 7, sanitize_pdf_text(row["Construct"])[:24], border=1)
        pdf.cell(16, 7, sanitize_pdf_text(row["Items"]), border=1, align="C")
        pdf.cell(24, 7, sanitize_pdf_text(raw_a), border=1, align="C")
        pdf.cell(26, 7, sanitize_pdf_text(cln_a), border=1, align="C")
        pdf.cell(20, 7, sanitize_pdf_text(gain_a), border=1, align="C")
        pdf.cell(26, 7, sanitize_pdf_text(ms), border=1, align="C")
        pdf.cell(25, 7, sanitize_pdf_text(row["Reliability Tier"])[:14], border=1, align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)

    # Flagged Items section
    pdf.set_font("helvetica", "B", 12)
    pdf.cell(0, 8, sanitize_pdf_text("3. Flagged Items & Rewrite Recommendations"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("helvetica", "", 9)
    if not result.flagged_items:
        pdf.multi_cell(0, 6, sanitize_pdf_text("No weak-loading, cross-loading, or low item-total items were flagged under the current thresholds."))
    else:
        for item in result.flagged_items:
            line = (
                f"* {item['Item']} [{item['Diagnostic Flag']}] "
                f"(Primary: {item['Primary Factor']} {item['Primary |Loading|']:.2f}, "
                f"Secondary: {item['Secondary |Loading|']:.2f}): {item['Rewrite Guidance']}"
            )
            pdf.multi_cell(0, 5.5, sanitize_pdf_text(line), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1.5)
    pdf.ln(4)

    # Methodology Notes
    pdf.set_font("helvetica", "B", 12)
    pdf.cell(0, 8, sanitize_pdf_text("4. Methodology Notes"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("helvetica", "", 9)
    notes = (
        "1. Quality Filtering: Speeders are removed based on the minimum completion-time threshold. "
        "Straight-liners are identified via low within-respondent standard deviation across raw Likert responses "
        "(minimum 3 answered items). Contradictory responders are flagged when positive and reverse-coded items "
        "within the same construct receive conflicting responses on the raw scale.\n"
        "2. Reliability: Reverse-coded items are transformed as (scale_min + scale_max - score) prior to computing "
        "raw Cronbach's alpha on complete cases per construct.\n"
        "3. Factor Analysis: Exploratory Factor Analysis uses Varimax orthogonal rotation on standardized correlation "
        "matrices of cleaned complete cases. Items with primary |loading| < 0.40 are flagged as weak; items with "
        "secondary |loading| >= 0.32 and loading gap < 0.20 are flagged as cross-loading.\n"
        "4. Interpretation Caveat: Automated screening highlights statistical anomalies. Review flagged wording "
        "qualitatively with domain stakeholders before permanently dropping survey questions."
    )
    pdf.multi_cell(0, 5.5, sanitize_pdf_text(notes))

    raw_bytes = pdf.output()
    return bytes(raw_bytes) if not isinstance(raw_bytes, bytes) else raw_bytes
