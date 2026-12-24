"""Stratagem Lab - Space Marine 2 Build, TTK & Stagger Breakpoint Calculator."""

from __future__ import annotations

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
    StratagemModifiers,
    calculate_build_metrics,
    evaluate_all_presets,
    export_loadout_json,
    export_loadout_markdown,
    get_preset_by_id,
)
from shared.licensing import render_license_sidebar  # noqa: E402

st.set_page_config(
    page_title="Stratagem Lab | SpaceTankPlays TTK Calculator",
    page_icon="S",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background: radial-gradient(circle at top right, rgba(245,158,11,0.10), transparent 42%), #0A0B0F;
    }
    .hero-card {
        background: linear-gradient(135deg, rgba(20,22,30,0.98), rgba(15,17,24,0.95));
        border: 1px solid rgba(245,158,11,0.38);
        border-radius: 14px;
        padding: 1.4rem 1.7rem;
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        color: #FEF3C7;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        color: #9CA3AF;
        font-size: 1rem;
        margin-top: 0.35rem;
    }
    .pill {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        background: rgba(245,158,11,0.15);
        color: #FBBF24;
        border: 1px solid rgba(245,158,11,0.35);
        margin-right: 0.4rem;
    }
    .mod-alert {
        background: rgba(127,29,29,0.28);
        border: 1px solid rgba(239,68,68,0.45);
        border-radius: 10px;
        padding: 0.65rem 1rem;
        color: #FECACA;
        font-size: 0.9rem;
        margin-bottom: 1rem;
    }
    div[data-testid="stMetric"] {
        background: rgba(20,22,30,0.92);
        border: 1px solid rgba(245,158,11,0.18);
        border-radius: 12px;
        padding: 0.85rem 1rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _preset_label(preset) -> str:
    return f"[{preset.marine_class}] {preset.name}"


def main() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <span class="pill">SpaceTankPlays</span>
            <span class="pill">SM2 True Solo Absolute</span>
            <span class="pill">Weekly Hard Stratagems</span>
            <h1 class="hero-title">Stratagem Lab</h1>
            <p class="hero-sub">
                Dial in Shots-to-Kill (STK), stagger breakpoints, and ammo-sustained DPS across Sniper, Vanguard,
                and Assault loadouts under Weekly Hard Stratagem modifiers.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("## Target & Modifiers")
        enemy_name = st.selectbox("Enemy Archetype", options=list(ENEMY_PROFILES.keys()), index=0)
        st.caption(ENEMY_PROFILES[enemy_name].notes)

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

    # Pro modifier preset library override
    if license_status.is_pro:
        with st.expander("Pro: True Solo Modifier Preset Library", expanded=False):
            preset_choice = st.selectbox("Load Stratagem Preset", options=list(TRUE_SOLO_PRESET_LIBRARY.keys()), index=0)
            if st.button("Apply Selected Modifier Preset"):
                modifiers = TRUE_SOLO_PRESET_LIBRARY[preset_choice]
                st.session_state["active_mod_preset"] = preset_choice
            if "active_mod_preset" in st.session_state and not any([mod_half_ammo, mod_hp_75, mod_parry, mod_regen]):
                modifiers = TRUE_SOLO_PRESET_LIBRARY[st.session_state["active_mod_preset"]]

    active_mods = modifiers.active_labels()
    if active_mods:
        st.markdown(
            f"<div class='mod-alert'><strong>Active Stratagem Modifiers:</strong> {' &bull; '.join(active_mods)}</div>",
            unsafe_allow_html=True,
        )

    # Build A controls
    label_to_id = {_preset_label(p): p.preset_id for p in WEAPON_PRESETS}
    all_labels = list(label_to_id.keys())

    col_sel, col_stats = st.columns([1.2, 1.8])
    with col_sel:
        build_a_label = st.selectbox("Primary Build / Weapon Preset (Build A)", options=all_labels, index=1)
        preset_a = get_preset_by_id(label_to_id[build_a_label])
        st.caption(f"Slot: **{preset_a.slot}** | {preset_a.ammo_efficiency_note}")

    with col_stats:
        s1, s2, s3 = st.columns(3)
        base_dmg_a = s1.number_input("Base Damage (Patch-Editable)", min_value=1.0, max_value=1000.0, value=float(preset_a.base_damage), step=2.0)
        perk_bonus_a = s2.slider("Perk Damage Bonus (%)", min_value=0, max_value=120, value=int(preset_a.perk_bonus_pct), step=5)
        enemy_hs_default = float(ENEMY_PROFILES[enemy_name].base_weakspot_mult + preset_a.headshot_mult_bonus)
        hs_mult_a = s3.slider("Headshot / Weakspot Mult", min_value=1.0, max_value=4.0, value=min(4.0, enemy_hs_default), step=0.05)

        s4, s5, s6 = st.columns(3)
        acc_a = s4.slider("Accuracy (%)", min_value=20, max_value=100, value=int(preset_a.default_accuracy_pct), step=2)
        ws_a = s5.slider("Weakspot Hit Rate (%)", min_value=0, max_value=100, value=int(preset_a.default_weakspot_pct), step=5)
        ammo_a = s6.number_input("Base Total Ammo", min_value=1, max_value=999, value=int(preset_a.total_ammo), step=1, disabled=preset_a.is_melee)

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

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Realistic STK", f"{metrics_a.shots_to_kill_realistic} hits", f"Optimal: {metrics_a.shots_to_kill_optimal}")
    m2.metric("Time-to-Kill", f"{metrics_a.ttk_seconds:.2f} s", f"{metrics_a.effective_enemy_hp:.0f} eff HP")
    m3.metric("Stagger Breakpoint", f"{metrics_a.stagger_hits} hits", f"{metrics_a.stagger_time_sec:.2f} s")
    m4.metric("Sustained DPS", f"{metrics_a.sustained_dps:.1f}", f"Burst: {metrics_a.burst_dps:.1f}")
    ammo_kpi = "Infinite" if metrics_a.is_melee else f"{metrics_a.kills_per_full_ammo:.1f} kills"
    m5.metric("Ammo Sustain", ammo_kpi, metrics_a.survival_rating)

    # All-preset benchmark dataframe
    all_df = evaluate_all_presets(enemy_name=enemy_name, modifiers=modifiers)
    all_df["Short Label"] = all_df["marine_class"] + " | " + all_df["weapon_name"].str.replace("Heroic ", "", regex=False)

    tab_charts, tab_compare, tab_export = st.tabs(
        ["STK, Stagger & DPS Charts", "Pro: Build A vs Build B", "Pro: Loadout Card Export"]
    )

    with tab_charts:
        c_left, c_right = st.columns(2)
        with c_left:
            fig_stk = px.bar(
                all_df.sort_values("shots_to_kill_realistic", ascending=True),
                x="shots_to_kill_realistic",
                y="Short Label",
                orientation="h",
                color="marine_class",
                color_discrete_map={"Sniper": "#38BDF8", "Vanguard": "#34D399", "Assault": "#F59E0B"},
                labels={"shots_to_kill_realistic": "Realistic Shots / Hits to Kill", "Short Label": "Loadout"},
                title=f"Shots-to-Kill (STK) vs. {enemy_name}",
            )
            fig_stk.update_layout(
                height=390,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(17,19,26,0.65)",
                font=dict(color="#F3F4F6"),
            )
            st.plotly_chart(fig_stk, width="stretch")

        with c_right:
            fig_stag = px.bar(
                all_df.sort_values("stagger_hits", ascending=True),
                x="stagger_hits",
                y="Short Label",
                orientation="h",
                color="stagger_time_sec",
                color_continuous_scale="YlOrRd",
                labels={"stagger_hits": "Hits to Stagger", "Short Label": "Loadout", "stagger_time_sec": "Time (s)"},
                title=f"Stagger Breakpoint Thresholds vs. {enemy_name}",
            )
            fig_stag.update_layout(
                height=390,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(17,19,26,0.65)",
                font=dict(color="#F3F4F6"),
            )
            st.plotly_chart(fig_stag, width="stretch")

        fig_dps = go.Figure()
        ordered = all_df.sort_values("sustained_dps", ascending=False)
        fig_dps.add_trace(go.Bar(name="Sustained DPS", x=ordered["Short Label"], y=ordered["sustained_dps"], marker_color="#F59E0B"))
        fig_dps.add_trace(go.Bar(name="Burst DPS", x=ordered["Short Label"], y=ordered["burst_dps"], marker_color="#38BDF8"))
        fig_dps.update_layout(
            barmode="group",
            title=f"Effective Sustained vs. Burst DPS ({enemy_name})",
            yaxis_title="Damage per Second",
            height=360,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(17,19,26,0.65)",
            font=dict(color="#F3F4F6"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_dps, width="stretch")

        # Ammo-sustained total damage chart (ranged weapons)
        ranged_df = all_df[~all_df["is_melee"]].copy()
        if not ranged_df.empty:
            fig_ammo = px.bar(
                ranged_df.sort_values("total_reserve_damage", ascending=True),
                x="total_reserve_damage",
                y="Short Label",
                orientation="h",
                color="kills_per_full_ammo",
                color_continuous_scale="Tealgrn",
                labels={"total_reserve_damage": "Total Reserve Damage (Adjusted for Accuracy & Ammo)", "Short Label": "Ranged Weapon", "kills_per_full_ammo": "Kills/Reserve"},
                title="Ammo-Sustained Total Reserve Damage (Ranged Weapons)",
            )
            fig_ammo.update_layout(
                height=300,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(17,19,26,0.65)",
                font=dict(color="#F3F4F6"),
            )
            st.plotly_chart(fig_ammo, width="stretch")

    with tab_compare:
        if not license_status.is_pro:
            st.info(
                "Unlock **Build A vs Build B custom comparison** and the **True Solo modifier preset library** "
                "with a $9 lifetime Supporter key in the sidebar (demo key: `SPACETANK-PRO-2026`)."
            )
        else:
            st.subheader("Side-by-Side Build A vs. Build B Comparison")
            build_b_label = st.selectbox("Select Build B Preset", options=all_labels, index=5)
            preset_b = get_preset_by_id(label_to_id[build_b_label])
            b1, b2, b3 = st.columns(3)
            base_dmg_b = b1.number_input("Build B Base Damage", min_value=1.0, max_value=1000.0, value=float(preset_b.base_damage), step=2.0)
            perk_b = b2.slider("Build B Perk Bonus (%)", min_value=0, max_value=120, value=int(preset_b.perk_bonus_pct), step=5)
            acc_b = b3.slider("Build B Accuracy (%)", min_value=20, max_value=100, value=int(preset_b.default_accuracy_pct), step=2)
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
                    {
                        "Metric": "Weapon",
                        "Build A": f"{metrics_a.marine_class} - {metrics_a.weapon_name}",
                        "Build B": f"{metrics_b.marine_class} - {metrics_b.weapon_name}",
                    },
                    {"Metric": "Realistic STK", "Build A": str(metrics_a.shots_to_kill_realistic), "Build B": str(metrics_b.shots_to_kill_realistic)},
                    {"Metric": "Time-to-Kill (s)", "Build A": f"{metrics_a.ttk_seconds:.2f}", "Build B": f"{metrics_b.ttk_seconds:.2f}"},
                    {"Metric": "Stagger Hits", "Build A": str(metrics_a.stagger_hits), "Build B": str(metrics_b.stagger_hits)},
                    {"Metric": "Sustained DPS", "Build A": f"{metrics_a.sustained_dps:.1f}", "Build B": f"{metrics_b.sustained_dps:.1f}"},
                    {"Metric": "Burst DPS", "Build A": f"{metrics_a.burst_dps:.1f}", "Build B": f"{metrics_b.burst_dps:.1f}"},
                    {
                        "Metric": "Kills per Full Reserve",
                        "Build A": "Infinite" if metrics_a.is_melee else f"{metrics_a.kills_per_full_ammo:.1f}",
                        "Build B": "Infinite" if metrics_b.is_melee else f"{metrics_b.kills_per_full_ammo:.1f}",
                    },
                    {"Metric": "True Solo Rating", "Build A": metrics_a.survival_rating, "Build B": metrics_b.survival_rating},
                ]
            )
            st.dataframe(comp_df, width="stretch", hide_index=True)

            delta_dps = metrics_a.sustained_dps - metrics_b.sustained_dps
            winner = "Build A" if delta_dps >= 0 else "Build B"
            st.success(f"Sustained DPS Edge: **{winner}** (+{abs(delta_dps):.1f} DPS vs. {enemy_name})")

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
            st.markdown(card_md)
            d1, d2 = st.columns(2)
            with d1:
                st.download_button(
                    "Download Loadout Card (Markdown)",
                    data=card_md.encode("utf-8"),
                    file_name="spacetank_loadout_card.md",
                    mime="text/markdown",
                    type="primary",
                )
            with d2:
                st.download_button(
                    "Download Loadout Card (JSON)",
                    data=card_json.encode("utf-8"),
                    file_name="spacetank_loadout_card.json",
                    mime="application/json",
                )

    st.markdown("---")
    st.caption(
        "Calibration Notice: Base weapon damage, stagger, fire rate, ammo reserves, and enemy health pools are "
        "baseline community calibration figures for Warhammer 40,000: Space Marine 2. All Build A/B damage, perk, "
        "multiplier, accuracy, and ammo values are editable above to keep pace with future balance patches."
    )


if __name__ == "__main__":
    main()
