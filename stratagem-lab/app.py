"""Stratagem Lab — Space Marine 2 True Solo Absolute & Weekly Hard Stratagem Calculator.

UI/UX rebuilt from MASTER.md (UI/UX Pro Max + Impeccable Operate-mode telemetry workstation).
"""

from __future__ import annotations

import html
from pathlib import Path
import sys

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
    ENEMY_PROFILES,
    TRUE_SOLO_PRESET_LIBRARY,
    WEAPON_PRESETS,
    BuildMetrics,
    StratagemModifiers,
    calculate_build_metrics,
    evaluate_all_presets,
    export_loadout_json,
    export_loadout_markdown,
    get_preset_by_id,
)
from shared.licensing import render_license_sidebar  # noqa: E402

st.set_page_config(
    page_title="Stratagem Lab | SpaceTankPlays",
    page_icon="SL",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Design Tokens (synced with MASTER.md)
# ---------------------------------------------------------------------------
CLASS_COLORS = {
    "Sniper": "#38BDF8",
    "Vanguard": "#22C55E",
    "Assault": "#E5A93C",
}

PLOT_BG = "#121620"
GRID_COLOR = "#232B3D"
TEXT_PRIMARY = "#F1F5F9"
TEXT_SECONDARY = "#94A3B8"
ACCENT_BRASS = "#E5A93C"
STATUS_GOOD = "#22C55E"
STATUS_WARN = "#F59E0B"
STATUS_DANGER = "#EF4444"

AUSPEX_ICON_SVG = """
<svg width="28" height="28" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <rect x="2" y="2" width="24" height="24" rx="5" stroke="#E5A93C" stroke-width="1.5" fill="#181E2C"/>
  <circle cx="14" cy="14" r="6.5" stroke="#E5A93C" stroke-width="1.4"/>
  <circle cx="14" cy="14" r="1.8" fill="#E5A93C"/>
  <line x1="14" y1="4.5" x2="14" y2="9.5" stroke="#E5A93C" stroke-width="1.4" stroke-linecap="round"/>
  <line x1="14" y1="18.5" x2="14" y2="23.5" stroke="#E5A93C" stroke-width="1.4" stroke-linecap="round"/>
  <line x1="4.5" y1="14" x2="9.5" y2="14" stroke="#E5A93C" stroke-width="1.4" stroke-linecap="round"/>
  <line x1="18.5" y1="14" x2="23.5" y2="14" stroke="#E5A93C" stroke-width="1.4" stroke-linecap="round"/>
</svg>
""".strip()

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600;700&family=Fira+Sans:wght@400;500;600;700&display=swap');

:root {
    --bg-canvas: #0B0E14;
    --bg-sidebar: #0E121B;
    --bg-surface: #121620;
    --bg-elevated: #181E2C;
    --border-subtle: #232B3D;
    --border-strong: #334059;
    --text-primary: #F1F5F9;
    --text-secondary: #94A3B8;
    --text-muted: #64748B;
    --accent-brass: #E5A93C;
    --accent-brass-dim: rgba(229, 169, 60, 0.12);
    --series-sniper: #38BDF8;
    --series-vanguard: #22C55E;
    --series-assault: #E5A93C;
    --status-good: #22C55E;
    --status-warn: #F59E0B;
    --status-danger: #EF4444;
    --status-danger-bg: rgba(239, 68, 68, 0.10);
    --font-ui: 'Fira Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    --font-data: 'Fira Code', ui-monospace, SFMono-Regular, Menlo, monospace;
}

/* Global browser surfaces */
html, body, .stApp {
    background-color: var(--bg-canvas) !important;
    color: var(--text-primary) !important;
    font-family: var(--font-ui) !important;
    caret-color: var(--accent-brass);
}
::selection {
    background: rgba(229, 169, 60, 0.28);
    color: #FFFFFF;
}
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: var(--bg-canvas); }
::-webkit-scrollbar-thumb { background: var(--border-strong); border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent-brass); }

/* Keep container balanced and clean */
.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1380px !important;
}

/* Sidebar refinement */
section[data-testid="stSidebar"] {
    background-color: var(--bg-sidebar) !important;
    border-right: 1px solid var(--border-subtle) !important;
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 0.9rem !important;
    padding-bottom: 1rem !important;
}
section[data-testid="stSidebar"] hr {
    margin: 0.65rem 0 !important;
}
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    font-family: var(--font-ui) !important;
    font-size: 0.92rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.01em !important;
    color: var(--text-primary) !important;
    margin-bottom: 0.35rem !important;
}

/* Command header bar (no eyebrow pill stack, no gradient text) */
.sl-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 1rem;
    padding: 0.95rem 1.25rem;
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    margin-bottom: 0.85rem;
}
.sl-brand {
    display: flex;
    align-items: center;
    gap: 0.85rem;
}
.sl-brand h1 {
    font-family: var(--font-ui) !important;
    font-size: 1.55rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em !important;
    line-height: 1.15 !important;
    color: var(--text-primary) !important;
    margin: 0 !important;
    padding: 0 !important;
}
.sl-subtitle {
    margin: 0.18rem 0 0 0;
    font-size: 0.87rem;
    color: var(--text-secondary);
}
.sl-target-readout {
    display: flex;
    align-items: center;
    gap: 0.9rem;
    background: var(--bg-elevated);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 0.55rem 0.9rem;
}
.sl-readout-item {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    line-height: 1.2;
}
.sl-readout-divider {
    width: 1px;
    height: 26px;
    background: var(--border-subtle);
}
.sl-readout-label {
    font-size: 0.70rem;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.sl-readout-val {
    font-family: var(--font-data);
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--text-primary);
    font-variant-numeric: tabular-nums;
}
.sl-readout-val.alert { color: #FCA5A5; }
.sl-readout-val.brass { color: var(--accent-brass); }

/* Modifier status bar (full 1px border, never one-sided bar) */
.sl-mod-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem 1rem;
    padding: 0.6rem 1rem;
    border-radius: 8px;
    font-size: 0.84rem;
    margin-bottom: 1.15rem;
    transition: background-color 160ms ease, border-color 160ms ease;
}
.sl-mod-bar.nominal {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    color: var(--text-secondary);
}
.sl-mod-bar.danger {
    background: var(--status-danger-bg);
    border: 1px solid rgba(239, 68, 68, 0.38);
    color: #FECACA;
}
.sl-mod-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
}
.sl-chip {
    display: inline-flex;
    align-items: center;
    padding: 0.16rem 0.55rem;
    border-radius: 5px;
    font-family: var(--font-data);
    font-size: 0.74rem;
    font-weight: 500;
    background: rgba(239, 68, 68, 0.16);
    border: 1px solid rgba(239, 68, 68, 0.35);
    color: #FECACA;
}
.sl-chip-ok {
    background: rgba(34, 197, 94, 0.12);
    border: 1px solid rgba(34, 197, 94, 0.32);
    color: #86EFAC;
}

/* Section headers */
.sl-section-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 1rem;
    margin: 0.4rem 0 0.55rem 0;
}
.sl-section-title {
    font-size: 0.96rem;
    font-weight: 600;
    color: var(--text-primary);
    letter-spacing: -0.01em;
}
.sl-section-meta {
    font-size: 0.80rem;
    color: var(--text-secondary);
}

/* Hairline-ruled Telemetry Strip (single cohesive bar, not 5 glowing boxes) */
.sl-telemetry-strip {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    overflow: hidden;
    margin: 1rem 0 1.25rem 0;
}
.sl-tele-cell {
    padding: 0.95rem 1.1rem;
    border-right: 1px solid var(--border-subtle);
    transition: background-color 150ms ease;
}
.sl-tele-cell:last-child { border-right: none; }
.sl-tele-cell:hover { background: var(--bg-elevated); }
.sl-tele-label {
    font-size: 0.74rem;
    font-weight: 500;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.35rem;
}
.sl-tele-value {
    font-family: var(--font-data);
    font-size: 1.48rem;
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
}
.sl-tele-sub {
    margin-top: 0.32rem;
    font-family: var(--font-data);
    font-size: 0.76rem;
    color: var(--text-secondary);
    font-variant-numeric: tabular-nums;
}
.sl-rating-good { color: #4ADE80 !important; }
.sl-rating-warn { color: #FBBF24 !important; }
.sl-rating-bad { color: #F87171 !important; }

/* Build note strip */
.sl-note-line {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.6rem;
    font-size: 0.83rem;
    color: var(--text-secondary);
    padding: 0.45rem 0.75rem;
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 7px;
    margin-top: 0.1rem;
    margin-bottom: 0.75rem;
}
.sl-slot-tag {
    font-family: var(--font-data);
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0.12rem 0.48rem;
    border-radius: 4px;
    background: var(--accent-brass-dim);
    border: 1px solid rgba(229, 169, 60, 0.32);
    color: var(--accent-brass);
}

/* Comparison delta banner */
.sl-winner-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.75rem;
    padding: 0.72rem 1rem;
    background: rgba(34, 197, 94, 0.09);
    border: 1px solid rgba(34, 197, 94, 0.30);
    border-radius: 8px;
    color: #DCFCE7;
    font-size: 0.88rem;
    margin-top: 0.85rem;
}
.sl-winner-bar strong { color: #86EFAC; }
.sl-mono { font-family: var(--font-data); font-variant-numeric: tabular-nums; }

/* Tabs refined */
button[data-baseweb="tab"] {
    font-family: var(--font-ui) !important;
    font-size: 0.88rem !important;
    font-weight: 600 !important;
    color: var(--text-secondary) !important;
    padding: 0.65rem 1.05rem !important;
    transition: color 150ms ease !important;
    cursor: pointer !important;
}
button[data-baseweb="tab"]:hover { color: var(--text-primary) !important; }
button[data-baseweb="tab"][aria-selected="true"] { color: var(--accent-brass) !important; }
div[data-baseweb="tab-highlight"] { background-color: var(--accent-brass) !important; }
div[data-baseweb="tab-border"] { background-color: var(--border-subtle) !important; }

/* Input focus rings & contrast */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: var(--bg-surface) !important;
    border-color: var(--border-subtle) !important;
    border-radius: 7px !important;
    transition: border-color 150ms ease !important;
}
div[data-baseweb="select"] > div:hover,
div[data-baseweb="input"] > div:hover {
    border-color: var(--border-strong) !important;
}
button:focus-visible, input:focus-visible, [tabindex="0"]:focus-visible {
    outline: 2px solid var(--accent-brass) !important;
    outline-offset: 2px !important;
}

/* Calibration footer */
.sl-footer {
    margin-top: 1.75rem;
    padding-top: 0.9rem;
    border-top: 1px solid var(--border-subtle);
    font-size: 0.79rem;
    line-height: 1.5;
    color: var(--text-secondary);
}

/* Responsive breakdown for tablet & mobile */
@media (max-width: 1024px) {
    .sl-telemetry-strip { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .sl-tele-cell { border-bottom: 1px solid var(--border-subtle); }
}
@media (max-width: 680px) {
    .sl-telemetry-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .sl-header { padding: 0.85rem 0.95rem; }
    .sl-target-readout { width: 100%; justify-content: space-between; }
    .sl-readout-item { align-items: flex-start; }
}

/* Reduced motion compliance */
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        transition-duration: 0.01ms !important;
        animation-duration: 0.01ms !important;
    }
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _preset_label(preset) -> str:
    return f"{preset.marine_class} — {preset.name}"


def _short_chart_label(marine_class: str, weapon_name: str) -> str:
    """Compact Y-axis labels so horizontal bar charts breathe cleanly on desktop & narrow panes."""
    short = (
        weapon_name
        .replace("Heroic ", "")
        .replace("Battle-Cant Heavy Bolt Pistol (Melee/Dive)", "HBP (Dive)")
        .replace("Battle-Cant Heavy Bolt Pistol", "HBP")
        .replace("Combi-Flamer Bolt Carbine", "Combi-Flamer")
        .replace("Salamanders Power Sword", "Power Sword")
        .replace("Argent Edge (Combat Knife)", "Argent Edge")
        .replace("Wings of Flame Build (Jetpack Slam)", "Wings of Flame")
    )
    return f"{marine_class} · {short}"


def _rating_css_class(rating: str) -> str:
    if rating == "S-Tier Solo":
        return "sl-rating-good"
    if rating in {"High Risk (Tight Parry)", "Ammo Starved"}:
        return "sl-rating-bad"
    return "sl-rating-warn"


def _apply_chart_theme(fig: go.Figure, title: str, height: int = 360) -> go.Figure:
    """Apply unified MASTER.md telemetry chart styling to every Plotly figure."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(family="Fira Sans, sans-serif", size=14, color=TEXT_PRIMARY),
            x=0.0,
            xanchor="left",
            y=0.96,
            yanchor="top",
        ),
        height=height,
        margin=dict(l=10, r=18, t=68, b=36),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=PLOT_BG,
        font=dict(family="Fira Sans, sans-serif", size=12, color=TEXT_PRIMARY),
        hoverlabel=dict(
            bgcolor="#181E2C",
            bordercolor="#334059",
            font=dict(family="Fira Code, monospace", size=12, color=TEXT_PRIMARY),
        ),
        legend=dict(
            title_text="",
            orientation="h",
            yanchor="bottom",
            y=1.04,
            xanchor="right",
            x=1.0,
            font=dict(family="Fira Sans, sans-serif", size=11, color=TEXT_SECONDARY),
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    fig.update_xaxes(
        gridcolor=GRID_COLOR,
        zerolinecolor=GRID_COLOR,
        tickfont=dict(family="Fira Code, monospace", size=11, color=TEXT_SECONDARY),
        title_font=dict(family="Fira Sans, sans-serif", size=11.5, color=TEXT_SECONDARY),
    )
    fig.update_yaxes(
        gridcolor=GRID_COLOR,
        zerolinecolor=GRID_COLOR,
        tickfont=dict(family="Fira Sans, sans-serif", size=11, color=TEXT_PRIMARY),
        title_font=dict(family="Fira Sans, sans-serif", size=11.5, color=TEXT_SECONDARY),
    )
    return fig


def _render_telemetry_strip(m: BuildMetrics) -> None:
    """Render the unified hairline-ruled 5-column combat telemetry readout."""
    ammo_val = "Infinite" if m.is_melee else f"{m.kills_per_full_ammo:.1f} kills"
    rating_cls = _rating_css_class(m.survival_rating)
    safe_rating = html.escape(m.survival_rating)
    ammo_sub = "Melee sustain" if m.is_melee else f"{m.effective_ammo} rds · {safe_rating}"
    stk_unit = "hit" if m.shots_to_kill_realistic == 1 else "hits"
    stag_unit = "hit" if m.stagger_hits == 1 else "hits"

    st.markdown(
        f"""
        <div class="sl-telemetry-strip" role="region" aria-label="Combat Breakpoint Telemetry">
            <div class="sl-tele-cell">
                <div class="sl-tele-label">Realistic STK</div>
                <div class="sl-tele-value">{m.shots_to_kill_realistic} <span style="font-size:0.85rem;color:#94A3B8;font-weight:500;">{stk_unit}</span></div>
                <div class="sl-tele-sub">Optimal weakspot: {m.shots_to_kill_optimal}</div>
            </div>
            <div class="sl-tele-cell">
                <div class="sl-tele-label">Time-to-Kill</div>
                <div class="sl-tele-value">{m.ttk_seconds:.2f}<span style="font-size:0.85rem;color:#94A3B8;font-weight:500;">s</span></div>
                <div class="sl-tele-sub">{m.effective_enemy_hp:,.0f} effective HP</div>
            </div>
            <div class="sl-tele-cell">
                <div class="sl-tele-label">Stagger Breakpoint</div>
                <div class="sl-tele-value">{m.stagger_hits} <span style="font-size:0.85rem;color:#94A3B8;font-weight:500;">{stag_unit}</span></div>
                <div class="sl-tele-sub">{m.stagger_time_sec:.2f}s to stagger</div>
            </div>
            <div class="sl-tele-cell">
                <div class="sl-tele-label">Sustained DPS</div>
                <div class="sl-tele-value">{m.sustained_dps:.1f}</div>
                <div class="sl-tele-sub">Burst ceiling: {m.burst_dps:.1f}</div>
            </div>
            <div class="sl-tele-cell">
                <div class="sl-tele-label">Reserve Sustain</div>
                <div class="sl-tele-value {rating_cls}">{ammo_val}</div>
                <div class="sl-tele-sub {rating_cls}">{safe_rating if m.is_melee else ammo_sub}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    # Sidebar — Target archetype, Weekly Hard Stratagems, Pro License
    with st.sidebar:
        st.markdown("## Target & Modifiers")
        enemy_name = st.selectbox("Enemy Archetype", options=list(ENEMY_PROFILES.keys()), index=0)
        enemy_profile = ENEMY_PROFILES[enemy_name]
        st.caption(enemy_profile.notes)

        st.markdown("---")
        st.markdown("### Weekly Hard Stratagems")
        mod_half_ammo = st.toggle("-50% Ammo", value=False)
        mod_hp_75 = st.toggle("+75% Enemy Health", value=False)
        mod_parry = st.toggle("Parry Window Reduction", value=False)
        mod_regen = st.toggle("Reduced Medicae/Armor Regen", value=False)

        modifiers = StratagemModifiers(
            half_ammo=mod_half_ammo,
            enemy_hp_plus_75=mod_hp_75,
            parry_window_reduced=mod_parry,
            reduced_medicae_armor=mod_regen,
        )

    license_status = render_license_sidebar(
        app_key="stratagem-lab",
        product_name="Stratagem Lab Pro Supporter",
        price_label="$9 lifetime supporter key",
        unlocked_perks="Build A vs B comparison, True Solo preset library & JSON/Markdown loadout card",
    )

    # Optional Pro Stratagem Preset Library override
    if license_status.is_pro:
        with st.sidebar:
            st.markdown("---")
            st.markdown("### True Solo Preset Library")
            preset_choice = st.selectbox(
                "Modifier preset",
                options=list(TRUE_SOLO_PRESET_LIBRARY.keys()),
                index=0,
                label_visibility="collapsed",
            )
            if st.button("Apply Preset", width="stretch"):
                modifiers = TRUE_SOLO_PRESET_LIBRARY[preset_choice]
                st.session_state["active_mod_preset"] = preset_choice
            if "active_mod_preset" in st.session_state and not any(
                [mod_half_ammo, mod_hp_75, mod_parry, mod_regen]
            ):
                modifiers = TRUE_SOLO_PRESET_LIBRARY[st.session_state["active_mod_preset"]]

    active_mods = modifiers.active_labels()
    eff_hp_preview = enemy_profile.base_hp * (1.75 if modifiers.enemy_hp_plus_75 else 1.0)
    mod_count_cls = "alert" if active_mods else "brass"

    # Compact command header bar (authored inline SVG + H1 + right readout)
    st.markdown(
        f"""
        <header class="sl-header">
            <div class="sl-brand">
                {AUSPEX_ICON_SVG}
                <div>
                    <h1>Stratagem Lab</h1>
                    <p class="sl-subtitle">Space Marine 2 True Solo Absolute &amp; Weekly Hard Stratagem breakpoints — SpaceTankPlays</p>
                </div>
            </div>
            <div class="sl-target-readout" aria-label="Active target summary">
                <div class="sl-readout-item">
                    <span class="sl-readout-label">Target</span>
                    <span class="sl-readout-val">{html.escape(enemy_name)}</span>
                </div>
                <div class="sl-readout-divider"></div>
                <div class="sl-readout-item">
                    <span class="sl-readout-label">Effective HP</span>
                    <span class="sl-readout-val">{eff_hp_preview:,.0f}</span>
                </div>
                <div class="sl-readout-divider"></div>
                <div class="sl-readout-item">
                    <span class="sl-readout-label">Stratagems</span>
                    <span class="sl-readout-val {mod_count_cls}">{len(active_mods)} active</span>
                </div>
            </div>
        </header>
        """,
        unsafe_allow_html=True,
    )

    # Full-border modifier status bar
    if active_mods:
        chips_html = "".join(f'<span class="sl-chip">{html.escape(lbl)}</span>' for lbl in active_mods)
        st.markdown(
            f"""
            <div class="sl-mod-bar danger" role="status">
                <span><strong>Weekly Hard Stratagem Active</strong> — combat math adjusted live</span>
                <div class="sl-mod-chips">{chips_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="sl-mod-bar nominal" role="status">
                <span><strong>Standard Absolute Baseline</strong> — toggle Weekly Hard Stratagems in the sidebar to stress-test reserves and stagger.</span>
                <div class="sl-mod-chips"><span class="sl-chip sl-chip-ok">1.00x HP</span><span class="sl-chip sl-chip-ok">1.00x Ammo</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Loadout Control Deck
    label_to_id = {_preset_label(p): p.preset_id for p in WEAPON_PRESETS}
    all_labels = list(label_to_id.keys())

    st.markdown(
        '<div class="sl-section-head"><span class="sl-section-title">Primary Loadout (Build A)</span>'
        '<span class="sl-section-meta">Patch-editable baseline calibration values</span></div>',
        unsafe_allow_html=True,
    )

    sel_col, dmg_col, perk_col, hs_col = st.columns([2.2, 1.0, 1.15, 1.15])
    with sel_col:
        build_a_label = st.selectbox("Weapon / Class Preset", options=all_labels, index=1)
        preset_a = get_preset_by_id(label_to_id[build_a_label])
    with dmg_col:
        base_dmg_a = st.number_input(
            "Base Damage",
            min_value=1.0,
            max_value=1000.0,
            value=float(preset_a.base_damage),
            step=2.0,
        )
    with perk_col:
        perk_bonus_a = st.slider(
            "Perk Bonus (%)",
            min_value=0,
            max_value=120,
            value=int(preset_a.perk_bonus_pct),
            step=5,
        )
    with hs_col:
        enemy_hs_default = float(enemy_profile.base_weakspot_mult + preset_a.headshot_mult_bonus)
        hs_mult_a = st.slider(
            "Weakspot Mult (x)",
            min_value=1.0,
            max_value=4.0,
            value=min(4.0, enemy_hs_default),
            step=0.05,
        )

    acc_col, ws_col, ammo_col = st.columns([1.2, 1.2, 0.8])
    with acc_col:
        acc_a = st.slider("Accuracy (%)", min_value=20, max_value=100, value=int(preset_a.default_accuracy_pct), step=2)
    with ws_col:
        ws_a = st.slider(
            "Weakspot Hit Rate (%)",
            min_value=0,
            max_value=100,
            value=int(preset_a.default_weakspot_pct),
            step=5,
        )
    with ammo_col:
        ammo_a = st.number_input(
            "Total Ammo",
            min_value=1,
            max_value=999,
            value=int(preset_a.total_ammo),
            step=1,
            disabled=preset_a.is_melee,
        )

    st.markdown(
        f'<div class="sl-note-line"><span class="sl-slot-tag">{html.escape(preset_a.slot.upper())}</span>'
        f'<span>{html.escape(preset_a.ammo_efficiency_note)}</span></div>',
        unsafe_allow_html=True,
    )

    metrics_a = calculate_build_metrics(
        preset=preset_a,
        enemy_name=enemy_name,
        modifiers=modifiers,
        base_damage_override=base_dmg_a,
        headshot_mult_override=hs_mult_a,
        perk_bonus_pct=float(perk_bonus_a),
        accuracy_pct=float(acc_a),
        weakspot_pct=float(ws_a),
        ammo_override=int(ammo_a),
    )

    _render_telemetry_strip(metrics_a)

    # Full preset benchmark dataframe
    all_df = evaluate_all_presets(enemy_name=enemy_name, modifiers=modifiers)
    all_df["Short Label"] = [
        _short_chart_label(str(mc), str(wn))
        for mc, wn in zip(all_df["marine_class"], all_df["weapon_name"])
    ]
    class_order = {"marine_class": ["Sniper", "Vanguard", "Assault"]}

    tab_charts, tab_matrix, tab_compare, tab_export = st.tabs(
        ["Breakpoint Charts", "Loadout Matrix", "Pro: Build A vs B", "Pro: Loadout Card"]
    )

    with tab_charts:
        c_left, c_right = st.columns(2)
        with c_left:
            stk_sorted = all_df.sort_values("shots_to_kill_realistic", ascending=True)
            fig_stk = px.bar(
                stk_sorted,
                x="shots_to_kill_realistic",
                y="Short Label",
                orientation="h",
                color="marine_class",
                color_discrete_map=CLASS_COLORS,
                category_orders=class_order,
                custom_data=["weapon_name"],
                labels={"shots_to_kill_realistic": "Realistic Hits to Kill", "Short Label": "", "marine_class": "Class"},
            )
            fig_stk.update_traces(
                marker_line_width=0,
                hovertemplate="<b>%{customdata[0]}</b><br>Realistic STK: %{x} hits<extra></extra>",
            )
            _apply_chart_theme(fig_stk, f"Shots-to-Kill vs. {enemy_name}", height=365)
            st.plotly_chart(fig_stk, width="stretch", config={"displayModeBar": False})

        with c_right:
            stag_sorted = all_df.sort_values("stagger_hits", ascending=True)
            fig_stag = px.bar(
                stag_sorted,
                x="stagger_hits",
                y="Short Label",
                orientation="h",
                color="marine_class",
                color_discrete_map=CLASS_COLORS,
                category_orders=class_order,
                custom_data=["weapon_name"],
                labels={"stagger_hits": "Hits to Stagger", "Short Label": "", "marine_class": "Class"},
            )
            fig_stag.update_traces(
                marker_line_width=0,
                hovertemplate="<b>%{customdata[0]}</b><br>Stagger Breakpoint: %{x} hits<extra></extra>",
            )
            _apply_chart_theme(fig_stag, f"Stagger Breakpoints vs. {enemy_name}", height=365)
            st.plotly_chart(fig_stag, width="stretch", config={"displayModeBar": False})

        ordered = all_df.sort_values("sustained_dps", ascending=False)
        fig_dps = go.Figure()
        fig_dps.add_trace(
            go.Bar(
                name="Sustained DPS",
                x=ordered["Short Label"],
                y=ordered["sustained_dps"],
                marker_color=ACCENT_BRASS,
                customdata=ordered["weapon_name"],
                hovertemplate="<b>%{customdata}</b><br>Sustained: %{y:.1f} DPS<extra></extra>",
            )
        )
        fig_dps.add_trace(
            go.Bar(
                name="Burst DPS",
                x=ordered["Short Label"],
                y=ordered["burst_dps"],
                marker_color="#38BDF8",
                customdata=ordered["weapon_name"],
                hovertemplate="<b>%{customdata}</b><br>Burst: %{y:.1f} DPS<extra></extra>",
            )
        )
        fig_dps.update_layout(barmode="group", bargap=0.26, bargroupgap=0.08, yaxis_title="Damage / Second")
        _apply_chart_theme(fig_dps, f"Sustained vs. Burst DPS ({enemy_name})", height=355)
        fig_dps.update_xaxes(tickangle=-14, tickfont=dict(family="Fira Sans, sans-serif", size=11, color=TEXT_SECONDARY))
        st.plotly_chart(fig_dps, width="stretch", config={"displayModeBar": False})

        ranged_df = all_df[~all_df["is_melee"]].copy()
        if not ranged_df.empty:
            ranged_sorted = ranged_df.sort_values("total_reserve_damage", ascending=True)
            fig_ammo = px.bar(
                ranged_sorted,
                x="total_reserve_damage",
                y="Short Label",
                orientation="h",
                color="marine_class",
                color_discrete_map=CLASS_COLORS,
                category_orders=class_order,
                custom_data=["kills_per_full_ammo", "effective_ammo", "weapon_name"],
                labels={"total_reserve_damage": "Adjusted Reserve Damage", "Short Label": "", "marine_class": "Class"},
            )
            fig_ammo.update_traces(
                hovertemplate="<b>%{customdata[2]}</b><br>Reserve Damage: %{x:,.0f}<br>Kills/Reserve: %{customdata[0]:.1f} (%{customdata[1]} ammo)<extra></extra>",
            )
            _apply_chart_theme(fig_ammo, "Ammo-Sustained Total Reserve Damage (Ranged)", height=310)
            st.plotly_chart(fig_ammo, width="stretch", config={"displayModeBar": False})

    with tab_matrix:
        st.markdown(
            f'<div class="sl-section-head"><span class="sl-section-title">All SpaceTankPlays Presets vs. {html.escape(enemy_name)}</span>'
            '<span class="sl-section-meta">Sorted by Time-to-Kill (ascending)</span></div>',
            unsafe_allow_html=True,
        )
        matrix = all_df.sort_values("ttk_seconds", ascending=True).copy()
        display_df = pd.DataFrame(
            {
                "Class": matrix["marine_class"].astype(str),
                "Weapon": matrix["weapon_name"].astype(str),
                "STK": matrix["shots_to_kill_realistic"].astype(int),
                "TTK (s)": matrix["ttk_seconds"].round(2),
                "Stagger Hits": matrix["stagger_hits"].astype(int),
                "Sustained DPS": matrix["sustained_dps"].round(1),
                "Burst DPS": matrix["burst_dps"].round(1),
                "Kills / Reserve": [
                    "Infinite" if bool(is_m) else f"{float(k):.1f}"
                    for is_m, k in zip(matrix["is_melee"], matrix["kills_per_full_ammo"])
                ],
                "True Solo Rating": matrix["survival_rating"].astype(str),
            }
        )
        st.dataframe(
            display_df,
            width="stretch",
            hide_index=True,
            column_config={
                "STK": st.column_config.NumberColumn("STK", format="%d"),
                "TTK (s)": st.column_config.NumberColumn("TTK (s)", format="%.2f"),
                "Stagger Hits": st.column_config.NumberColumn("Stagger Hits", format="%d"),
                "Sustained DPS": st.column_config.NumberColumn("Sustained DPS", format="%.1f"),
                "Burst DPS": st.column_config.NumberColumn("Burst DPS", format="%.1f"),
            },
        )

    with tab_compare:
        if not license_status.is_pro:
            st.info(
                "Unlock side-by-side **Build A vs Build B** comparison and the **True Solo modifier preset library** "
                "with a $9 lifetime Supporter key in the sidebar (demo key: `SPACETANK-PRO-2026`)."
            )
        else:
            st.markdown(
                '<div class="sl-section-head"><span class="sl-section-title">Side-by-Side Build A vs. Build B</span>'
                '<span class="sl-section-meta">Compare any two weapons under active Stratagem modifiers</span></div>',
                unsafe_allow_html=True,
            )
            cb_sel, cb_dmg, cb_perk, cb_acc = st.columns([2.2, 1.0, 1.1, 1.1])
            with cb_sel:
                build_b_label = st.selectbox("Select Build B Preset", options=all_labels, index=5)
                preset_b = get_preset_by_id(label_to_id[build_b_label])
            with cb_dmg:
                base_dmg_b = st.number_input(
                    "Build B Damage",
                    min_value=1.0,
                    max_value=1000.0,
                    value=float(preset_b.base_damage),
                    step=2.0,
                )
            with cb_perk:
                perk_b = st.slider(
                    "Build B Perk (%)",
                    min_value=0,
                    max_value=120,
                    value=int(preset_b.perk_bonus_pct),
                    step=5,
                )
            with cb_acc:
                acc_b = st.slider(
                    "Build B Accuracy (%)",
                    min_value=20,
                    max_value=100,
                    value=int(preset_b.default_accuracy_pct),
                    step=2,
                )

            metrics_b = calculate_build_metrics(
                preset=preset_b,
                enemy_name=enemy_name,
                modifiers=modifiers,
                base_damage_override=base_dmg_b,
                perk_bonus_pct=float(perk_b),
                accuracy_pct=float(acc_b),
            )
            st.session_state["stratagem_build_b"] = metrics_b

            comp_df = pd.DataFrame(
                [
                    {"Metric": "Weapon", "Build A": f"{metrics_a.marine_class} — {metrics_a.weapon_name}", "Build B": f"{metrics_b.marine_class} — {metrics_b.weapon_name}"},
                    {"Metric": "Realistic STK", "Build A": f"{metrics_a.shots_to_kill_realistic} {'hit' if metrics_a.shots_to_kill_realistic == 1 else 'hits'}", "Build B": f"{metrics_b.shots_to_kill_realistic} {'hit' if metrics_b.shots_to_kill_realistic == 1 else 'hits'}"},
                    {"Metric": "Time-to-Kill", "Build A": f"{metrics_a.ttk_seconds:.2f} s", "Build B": f"{metrics_b.ttk_seconds:.2f} s"},
                    {"Metric": "Stagger Breakpoint", "Build A": f"{metrics_a.stagger_hits} {'hit' if metrics_a.stagger_hits == 1 else 'hits'}", "Build B": f"{metrics_b.stagger_hits} {'hit' if metrics_b.stagger_hits == 1 else 'hits'}"},
                    {"Metric": "Sustained DPS", "Build A": f"{metrics_a.sustained_dps:.1f}", "Build B": f"{metrics_b.sustained_dps:.1f}"},
                    {"Metric": "Burst DPS", "Build A": f"{metrics_a.burst_dps:.1f}", "Build B": f"{metrics_b.burst_dps:.1f}"},
                    {
                        "Metric": "Kills / Full Reserve",
                        "Build A": "Infinite" if metrics_a.is_melee else f"{metrics_a.kills_per_full_ammo:.1f}",
                        "Build B": "Infinite" if metrics_b.is_melee else f"{metrics_b.kills_per_full_ammo:.1f}",
                    },
                    {"Metric": "True Solo Rating", "Build A": metrics_a.survival_rating, "Build B": metrics_b.survival_rating},
                ]
            )
            st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
            st.dataframe(comp_df, width="stretch", hide_index=True)

            delta_dps = metrics_a.sustained_dps - metrics_b.sustained_dps
            winner = "Build A" if delta_dps >= 0 else "Build B"
            win_weapon = metrics_a.weapon_name if delta_dps >= 0 else metrics_b.weapon_name
            st.markdown(
                f"""
                <div class="sl-winner-bar">
                    <span>Sustained DPS Advantage: <strong>{winner}</strong> ({html.escape(win_weapon)})</span>
                    <span class="sl-mono"><strong>+{abs(delta_dps):.1f} DPS</strong> vs. {html.escape(enemy_name)}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_export:
        if not license_status.is_pro:
            st.info(
                "Unlock downloadable **JSON & Markdown loadout cards** with a $9 lifetime Supporter key "
                "in the sidebar (demo key: `SPACETANK-PRO-2026`)."
            )
        else:
            metrics_b_saved = st.session_state.get("stratagem_build_b")
            card_md = export_loadout_markdown(metrics_a, metrics_b_saved)
            card_json = export_loadout_json(metrics_a, metrics_b_saved)
            st.code(card_md, language="markdown", wrap_lines=True)
            d1, d2 = st.columns(2)
            with d1:
                st.download_button(
                    "Download Loadout Card (Markdown)",
                    data=card_md.encode("utf-8"),
                    file_name="spacetank_loadout_card.md",
                    mime="text/markdown",
                    type="primary",
                    width="stretch",
                )
            with d2:
                st.download_button(
                    "Download Loadout Card (JSON)",
                    data=card_json.encode("utf-8"),
                    file_name="spacetank_loadout_card.json",
                    mime="application/json",
                    width="stretch",
                )

    st.markdown(
        """
        <footer class="sl-footer">
            <strong>Calibration Notice:</strong> Base weapon damage, stagger, fire rate, ammo reserves, and enemy health pools are
            baseline community calibration figures for <em>Warhammer 40,000: Space Marine 2</em>. All damage, perk, multiplier,
            accuracy, and ammo controls above are patch-editable.
        </footer>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
