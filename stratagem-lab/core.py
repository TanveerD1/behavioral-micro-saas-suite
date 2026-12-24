"""Core TTK, Shots-to-Kill, stagger breakpoint, and loadout export engine for Stratagem Lab."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from typing import Dict, List, Optional

import pandas as pd


@dataclass(frozen=True)
class EnemyProfile:
    """Baseline community calibration profile for Space Marine 2 enemy archetypes."""

    name: str
    base_hp: float
    stagger_threshold: float
    base_weakspot_mult: float
    notes: str


ENEMY_PROFILES: Dict[str, EnemyProfile] = {
    "Majoris": EnemyProfile(
        name="Majoris",
        base_hp=320.0,
        stagger_threshold=115.0,
        base_weakspot_mult=2.0,
        notes="Tyranid Warrior / Rubric Marine baseline Absolute calibration.",
    ),
    "Extremis": EnemyProfile(
        name="Extremis",
        base_hp=920.0,
        stagger_threshold=280.0,
        base_weakspot_mult=1.85,
        notes="Lictor / Zoanthrope / Terminator baseline Absolute calibration.",
    ),
    "Terminus": EnemyProfile(
        name="Terminus",
        base_hp=4200.0,
        stagger_threshold=780.0,
        base_weakspot_mult=1.65,
        notes="Carnifex / Helbrute / Neurothrope boss baseline calibration.",
    ),
}


@dataclass(frozen=True)
class WeaponPreset:
    """Community-calibrated weapon/build baseline stats (user-editable in UI)."""

    preset_id: str
    marine_class: str
    name: str
    slot: str
    base_damage: float
    fire_rate_rps: float
    mag_size: int
    total_ammo: int
    reload_sec: float
    headshot_mult_bonus: float
    stagger_per_hit: float
    perk_bonus_pct: float
    default_accuracy_pct: float
    default_weakspot_pct: float
    ammo_efficiency_note: str
    is_melee: bool = False


WEAPON_PRESETS: List[WeaponPreset] = [
    WeaponPreset(
        preset_id="sniper_combi_flamer",
        marine_class="Sniper",
        name="Heroic Combi-Flamer Bolt Carbine",
        slot="Primary",
        base_damage=24.0,
        fire_rate_rps=9.5,
        mag_size=40,
        total_ammo=280,
        reload_sec=1.9,
        headshot_mult_bonus=0.25,
        stagger_per_hit=9.5,
        perk_bonus_pct=15.0,
        default_accuracy_pct=78.0,
        default_weakspot_pct=42.0,
        ammo_efficiency_note="High horde/flamer burst pressure; watch reserves on -50% Ammo.",
    ),
    WeaponPreset(
        preset_id="sniper_las_fusil",
        marine_class="Sniper",
        name="Heroic Las Fusil",
        slot="Primary",
        base_damage=168.0,
        fire_rate_rps=0.95,
        mag_size=6,
        total_ammo=24,
        reload_sec=2.1,
        headshot_mult_bonus=0.50,
        stagger_per_hit=86.0,
        perk_bonus_pct=20.0,
        default_accuracy_pct=86.0,
        default_weakspot_pct=65.0,
        ammo_efficiency_note="Cloak-cancel weakspot monster; excels vs Majoris/Extremis.",
    ),
    WeaponPreset(
        preset_id="sniper_hbp",
        marine_class="Sniper",
        name="Heroic Battle-Cant Heavy Bolt Pistol",
        slot="Secondary",
        base_damage=52.0,
        fire_rate_rps=3.4,
        mag_size=10,
        total_ammo=90,
        reload_sec=1.6,
        headshot_mult_bonus=0.35,
        stagger_per_hit=26.0,
        perk_bonus_pct=15.0,
        default_accuracy_pct=84.0,
        default_weakspot_pct=55.0,
        ammo_efficiency_note="Gun-strike & panic sidearm with strong crisp stagger.",
    ),
    WeaponPreset(
        preset_id="sniper_argent_edge",
        marine_class="Sniper",
        name="Argent Edge (Combat Knife)",
        slot="Melee",
        base_damage=66.0,
        fire_rate_rps=2.1,
        mag_size=999,
        total_ammo=999,
        reload_sec=0.0,
        headshot_mult_bonus=0.0,
        stagger_per_hit=42.0,
        perk_bonus_pct=20.0,
        default_accuracy_pct=92.0,
        default_weakspot_pct=10.0,
        ammo_efficiency_note="Infinite sustain melee fallback for True Solo ammo droughts.",
        is_melee=True,
    ),
    WeaponPreset(
        preset_id="vanguard_hbp",
        marine_class="Vanguard",
        name="Battle-Cant Heavy Bolt Pistol (Melee/Dive)",
        slot="Secondary",
        base_damage=50.0,
        fire_rate_rps=3.6,
        mag_size=10,
        total_ammo=96,
        reload_sec=1.5,
        headshot_mult_bonus=0.25,
        stagger_per_hit=27.0,
        perk_bonus_pct=25.0,
        default_accuracy_pct=80.0,
        default_weakspot_pct=40.0,
        ammo_efficiency_note="Grapnel-dive finisher loop paired with close-range gun-strikes.",
    ),
    WeaponPreset(
        preset_id="assault_power_sword",
        marine_class="Assault",
        name="Salamanders Power Sword",
        slot="Melee",
        base_damage=78.0,
        fire_rate_rps=1.65,
        mag_size=999,
        total_ammo=999,
        reload_sec=0.0,
        headshot_mult_bonus=0.0,
        stagger_per_hit=58.0,
        perk_bonus_pct=20.0,
        default_accuracy_pct=90.0,
        default_weakspot_pct=0.0,
        ammo_efficiency_note="Wide cleave + reliable Majoris stagger loop; unaffected by ammo cuts.",
        is_melee=True,
    ),
    WeaponPreset(
        preset_id="assault_hbp",
        marine_class="Assault",
        name="Battle-Cant Heavy Bolt Pistol",
        slot="Secondary",
        base_damage=50.0,
        fire_rate_rps=3.5,
        mag_size=10,
        total_ammo=90,
        reload_sec=1.6,
        headshot_mult_bonus=0.25,
        stagger_per_hit=25.0,
        perk_bonus_pct=15.0,
        default_accuracy_pct=82.0,
        default_weakspot_pct=45.0,
        ammo_efficiency_note="Consistent airborne/ground-pound follow-up sidearm.",
    ),
    WeaponPreset(
        preset_id="assault_wings_of_flame",
        marine_class="Assault",
        name="Wings of Flame Build (Jetpack Slam)",
        slot="Signature",
        base_damage=215.0,
        fire_rate_rps=0.72,
        mag_size=999,
        total_ammo=999,
        reload_sec=0.0,
        headshot_mult_bonus=0.0,
        stagger_per_hit=145.0,
        perk_bonus_pct=30.0,
        default_accuracy_pct=88.0,
        default_weakspot_pct=0.0,
        ammo_efficiency_note="High-stagger dodge/slam burn cycle; watch Parry Window Reduction.",
        is_melee=True,
    ),
]


@dataclass(frozen=True)
class StratagemModifiers:
    """Active Weekly Hard Stratagem challenge modifiers."""

    half_ammo: bool = False
    enemy_hp_plus_75: bool = False
    parry_window_reduced: bool = False
    reduced_medicae_armor: bool = False

    def active_labels(self) -> List[str]:
        labels = []
        if self.half_ammo:
            labels.append("-50% Ammo")
        if self.enemy_hp_plus_75:
            labels.append("+75% Enemy Health")
        if self.parry_window_reduced:
            labels.append("Parry Window Reduction")
        if self.reduced_medicae_armor:
            labels.append("Reduced Medicae/Armor Regen")
        return labels


TRUE_SOLO_PRESET_LIBRARY: Dict[str, StratagemModifiers] = {
    "Standard Absolute (No Stratagem)": StratagemModifiers(),
    "Weekly Hard: Ammo Starvation": StratagemModifiers(half_ammo=True, enemy_hp_plus_75=True),
    "Weekly Hard: No-Mistake Glass Cannon": StratagemModifiers(parry_window_reduced=True, reduced_medicae_armor=True),
    "True Solo Gauntlet (All 4 Active)": StratagemModifiers(
        half_ammo=True,
        enemy_hp_plus_75=True,
        parry_window_reduced=True,
        reduced_medicae_armor=True,
    ),
}


@dataclass
class BuildMetrics:
    """Computed combat breakpoints for a weapon preset + tuning configuration."""

    preset_id: str
    marine_class: str
    weapon_name: str
    enemy_name: str
    effective_enemy_hp: float
    effective_ammo: int
    dmg_per_body_hit: float
    dmg_per_weakspot_hit: float
    avg_dmg_per_hit: float
    shots_to_kill_optimal: int
    shots_to_kill_realistic: int
    ttk_seconds: float
    stagger_hits: int
    stagger_time_sec: float
    sustained_dps: float
    burst_dps: float
    total_reserve_damage: float
    kills_per_full_ammo: float
    survival_rating: str
    notes: str
    is_melee: bool = False
    active_modifiers: List[str] = field(default_factory=list)


def get_preset_by_id(preset_id: str) -> WeaponPreset:
    for p in WEAPON_PRESETS:
        if p.preset_id == preset_id:
            return p
    return WEAPON_PRESETS[0]


def calculate_build_metrics(
    preset: WeaponPreset,
    enemy_name: str,
    modifiers: StratagemModifiers,
    base_damage_override: Optional[float] = None,
    headshot_mult_override: Optional[float] = None,
    perk_bonus_pct: Optional[float] = None,
    accuracy_pct: Optional[float] = None,
    weakspot_pct: Optional[float] = None,
    ammo_override: Optional[int] = None,
) -> BuildMetrics:
    """Calculate STK, TTK, stagger breakpoints, effective DPS, and ammo sustain."""
    enemy = ENEMY_PROFILES[enemy_name]
    base_dmg = float(base_damage_override if base_damage_override is not None else preset.base_damage)
    perk_pct = float(perk_bonus_pct if perk_bonus_pct is not None else preset.perk_bonus_pct)
    acc = max(0.10, min(1.0, float(accuracy_pct if accuracy_pct is not None else preset.default_accuracy_pct) / 100.0))
    ws_rate = max(0.0, min(1.0, float(weakspot_pct if weakspot_pct is not None else preset.default_weakspot_pct) / 100.0))
    hs_mult = float(headshot_mult_override if headshot_mult_override is not None else (enemy.base_weakspot_mult + preset.headshot_mult_bonus))

    hp_mult = 1.75 if modifiers.enemy_hp_plus_75 else 1.0
    eff_hp = enemy.base_hp * hp_mult

    raw_ammo = int(ammo_override if ammo_override is not None else preset.total_ammo)
    eff_ammo = raw_ammo if preset.is_melee else max(1, int(math.floor(raw_ammo * (0.5 if modifiers.half_ammo else 1.0))))

    dmg_mult = 1.0 + (perk_pct / 100.0)
    dmg_body = max(1.0, base_dmg * dmg_mult)
    dmg_weak = max(dmg_body, dmg_body * (1.0 if preset.is_melee else hs_mult))
    avg_dmg_hit = dmg_body * (1.0 - ws_rate) + dmg_weak * ws_rate

    stk_opt = int(math.ceil(eff_hp / max(dmg_weak, 1.0)))
    expected_dmg_per_shot_fired = avg_dmg_hit * acc
    stk_real = int(math.ceil(eff_hp / max(expected_dmg_per_shot_fired, 1.0)))

    # Reload penalty in TTK and sustained DPS
    if preset.is_melee or preset.reload_sec <= 0.0:
        reloads_needed = 0
        sustained_dps = expected_dmg_per_shot_fired * preset.fire_rate_rps
    else:
        reloads_needed = max(0, (stk_real - 1) // max(preset.mag_size, 1))
        cycle_time = (preset.mag_size / max(preset.fire_rate_rps, 0.05)) + preset.reload_sec
        sustained_dps = (preset.mag_size * expected_dmg_per_shot_fired) / max(cycle_time, 0.1)

    ttk_sec = (max(0, stk_real - 1) / max(preset.fire_rate_rps, 0.05)) + reloads_needed * preset.reload_sec
    burst_dps = avg_dmg_hit * preset.fire_rate_rps

    # Parry window & armor regen modifiers penalize risky melee uptime slightly for survival note
    stagger_eff = preset.stagger_per_hit * (1.0 + (perk_pct / 200.0))
    stagger_threshold_eff = enemy.stagger_threshold * (1.15 if modifiers.enemy_hp_plus_75 else 1.0)
    stagger_hits = int(math.ceil(stagger_threshold_eff / max(stagger_eff * acc, 1.0)))
    stagger_time = max(0.0, (stagger_hits - 1) / max(preset.fire_rate_rps, 0.05))

    if preset.is_melee:
        total_reserve_dmg = float("inf")
        kills_per_ammo = float("inf")
    else:
        total_reserve_dmg = eff_ammo * expected_dmg_per_shot_fired
        kills_per_ammo = total_reserve_dmg / max(eff_hp, 1.0)

    # Qualitative True Solo survival rating
    if preset.is_melee and modifiers.parry_window_reduced and modifiers.reduced_medicae_armor:
        survival_rating = "High Risk (Tight Parry)"
    elif (not preset.is_melee) and modifiers.half_ammo and kills_per_ammo < 3.5:
        survival_rating = "Ammo Starved"
    elif ttk_sec <= 4.5 or stagger_hits <= 3:
        survival_rating = "S-Tier Solo"
    elif ttk_sec <= 8.5:
        survival_rating = "Viable Solo"
    else:
        survival_rating = "Sustained Grind"

    return BuildMetrics(
        preset_id=preset.preset_id,
        marine_class=preset.marine_class,
        weapon_name=preset.name,
        enemy_name=enemy_name,
        effective_enemy_hp=round(eff_hp, 1),
        effective_ammo=eff_ammo,
        dmg_per_body_hit=round(dmg_body, 1),
        dmg_per_weakspot_hit=round(dmg_weak, 1),
        avg_dmg_per_hit=round(avg_dmg_hit, 1),
        shots_to_kill_optimal=stk_opt,
        shots_to_kill_realistic=stk_real,
        ttk_seconds=round(ttk_sec, 2),
        stagger_hits=stagger_hits,
        stagger_time_sec=round(stagger_time, 2),
        sustained_dps=round(sustained_dps, 1),
        burst_dps=round(burst_dps, 1),
        total_reserve_damage=round(total_reserve_dmg, 1) if math.isfinite(total_reserve_dmg) else 999999.0,
        kills_per_full_ammo=round(kills_per_ammo, 2) if math.isfinite(kills_per_ammo) else 999.0,
        survival_rating=survival_rating,
        notes=preset.ammo_efficiency_note,
        is_melee=preset.is_melee,
        active_modifiers=modifiers.active_labels(),
    )


def evaluate_all_presets(
    enemy_name: str,
    modifiers: StratagemModifiers,
    perk_bonus_override: Optional[float] = None,
) -> pd.DataFrame:
    """Compute comparison table across all preloaded SpaceTankPlays presets."""
    rows = []
    for preset in WEAPON_PRESETS:
        m = calculate_build_metrics(
            preset=preset,
            enemy_name=enemy_name,
            modifiers=modifiers,
            perk_bonus_pct=perk_bonus_override if perk_bonus_override is not None else preset.perk_bonus_pct,
        )
        rows.append(asdict(m))
    return pd.DataFrame(rows)


def export_loadout_json(build_a: BuildMetrics, build_b: Optional[BuildMetrics] = None) -> str:
    """Export loadout configuration & calculated breakpoints to JSON."""
    payload = {
        "tool": "Stratagem Lab (SpaceTankPlays)",
        "calibration_note": "Base weapon stats are community calibration figures editable for patch updates.",
        "build_a": asdict(build_a),
    }
    if build_b is not None:
        payload["build_b"] = asdict(build_b)
    return json.dumps(payload, indent=2)


def export_loadout_markdown(build_a: BuildMetrics, build_b: Optional[BuildMetrics] = None) -> str:
    """Export a clean shareable Markdown loadout card."""
    mods = ", ".join(build_a.active_modifiers) if build_a.active_modifiers else "None (Standard Absolute)"
    lines = [
        "# SpaceTankPlays - Stratagem Lab Loadout Card",
        f"**Target Archetype:** {build_a.enemy_name} ({build_a.effective_enemy_hp:.0f} effective HP)",
        f"**Active Modifiers:** {mods}",
        "",
        f"## Build A: {build_a.marine_class} - {build_a.weapon_name}",
        f"- **Realistic Shots-to-Kill:** {build_a.shots_to_kill_realistic} (Optimal Weakspot: {build_a.shots_to_kill_optimal})",
        f"- **Time-to-Kill (TTK):** {build_a.ttk_seconds:.2f}s",
        f"- **Stagger Breakpoint:** {build_a.stagger_hits} hits ({build_a.stagger_time_sec:.2f}s)",
        f"- **Sustained DPS:** {build_a.sustained_dps:.1f} | **Burst DPS:** {build_a.burst_dps:.1f}",
        f"- **Reserve Kills:** {'Infinite (Melee/Ability)' if build_a.is_melee else f'{build_a.kills_per_full_ammo:.1f} kills ({build_a.effective_ammo} ammo)'}",
        f"- **True Solo Rating:** `{build_a.survival_rating}`",
    ]
    if build_b is not None:
        lines.extend(
            [
                "",
                f"## Build B: {build_b.marine_class} - {build_b.weapon_name}",
                f"- **Realistic Shots-to-Kill:** {build_b.shots_to_kill_realistic} (Optimal Weakspot: {build_b.shots_to_kill_optimal})",
                f"- **Time-to-Kill (TTK):** {build_b.ttk_seconds:.2f}s",
                f"- **Stagger Breakpoint:** {build_b.stagger_hits} hits ({build_b.stagger_time_sec:.2f}s)",
                f"- **Sustained DPS:** {build_b.sustained_dps:.1f} | **Burst DPS:** {build_b.burst_dps:.1f}",
                f"- **Reserve Kills:** {'Infinite (Melee/Ability)' if build_b.is_melee else f'{build_b.kills_per_full_ammo:.1f} kills ({build_b.effective_ammo} ammo)'}",
                f"- **True Solo Rating:** `{build_b.survival_rating}`",
            ]
        )
    lines.extend(
        [
            "",
            "*Note: Base weapon and enemy stats are baseline community calibration figures editable inside Stratagem Lab for patch updates.*",
        ]
    )
    return "\n".join(lines)
