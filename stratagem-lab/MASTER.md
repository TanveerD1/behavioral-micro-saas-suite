# Stratagem Lab — Design System & Impeccable Audit (`MASTER.md`)

**Surface Mode:** `Operate` (precision dark-room telemetry workstation)  
**Product Context:** *Warhammer 40,000: Space Marine 2* True Solo Absolute & Weekly Hard Stratagem combat calculator (`SpaceTankPlays`).  
**Sources Combined:** `.agents/skills/ui-ux-pro-max` (`gaming telemetry analytics tactical dark dashboard`, `--density 7 --variance 6 --motion 3`) + `.agent/skills/impeccable` (`craft-floor.md`, `audit.md`, `critique.md`, `polish.md`).

---

## 1. Aesthetic Direction — *Tactical Auspex Telemetry Workstation*

A restrained, high-contrast dark instrument built for fast reading between True Solo runs—not generic AI "hero box + glowing pill badges." Surfaces step cleanly by luminance (`#0B0E14` → `#121620` → `#181E2C`) separated by crisp 1px hairlines (`#262F42`). Brass (`#E5A93C`) serves as the single primary accent for active controls and Assault/highlight telemetry; emerald (`#22C55E`), sky (`#38BDF8`), and crimson (`#EF4444`) carry strictly semantic meaning (status, class series, and active Stratagem penalties).

---

## 2. Color System & Semantic Tokens

| Token | Hex | Role & Contrast Target |
|---|---|---|
| `--bg-canvas` | `#0B0E14` | Primary page background (matte dark slate, zero decorative radial glow soup) |
| `--bg-sidebar` | `#0E121B` | Sidebar surface, subtly recessed from main canvas |
| `--bg-surface` | `#121620` | Control deck, telemetry cells, chart framing surface |
| `--bg-elevated` | `#181E2C` | Hover states, active segmented inputs, header readout chip |
| `--border-subtle` | `#232B3D` | Hairline structural dividers and inactive borders |
| `--border-strong` | `#334059` | Interactive control borders & focus ring framing |
| `--text-primary` | `#F1F5F9` | Primary headings, labels, telemetry values (contrast `> 15:1` on canvas) |
| `--text-secondary` | `#94A3B8` | Supporting captions, notes, axis ticks (`> 5.8:1` on canvas, WCAG AA pass) |
| `--text-muted` | `#64748B` | Subtle table headers / patch notice footnotes |
| `--accent-brass` | `#E5A93C` | Primary CTA, focus ring, Assault series, active tab indicator |
| `--accent-brass-dim` | `rgba(229, 169, 60, 0.12)` | Subtle brass tint for active highlights |
| `--series-sniper` | `#38BDF8` | Sniper class telemetry & Burst DPS bar |
| `--series-vanguard` | `#22C55E` | Vanguard class telemetry & `S-Tier Solo` semantic state |
| `--series-assault` | `#E5A93C` | Assault class telemetry & Sustained DPS bar |
| `--status-warn` | `#F59E0B` | `Viable Solo` / moderate caution state |
| `--status-danger` | `#EF4444` | Active Hard Stratagem penalties, `Ammo Starved`, `High Risk` |
| `--status-danger-bg` | `rgba(239, 68, 68, 0.10)` | Full-bordered subtle danger banner tint |

---

## 3. Typography Pairing

- **UI & Headings:** `Fira Sans` (`400, 500, 600, 700`) — crisp humanist grotesque engineered for dense analytics interfaces.
- **Data & Telemetry:** `Fira Code` (`400, 500, 600, 700`, `font-variant-numeric: tabular-nums`) — used strictly for combat numbers (`STK`, `TTK`, `DPS`, stagger hits, reserve ammo, chart tick labels, and numeric table columns), never as ornamental body text.
- **Type Scale:**
  - Page title (`H1`): `1.65rem` / `700` / `-0.02em` tracking / `1.2` line-height (zero kicker/eyebrow pills above it!).
  - Section headers (`H2`/`H3`): `1.05rem` / `600` / `-0.01em` tracking / `1.3` line-height.
  - Telemetry primary value: `1.55rem` / `700` / `Fira Code` / `tabular-nums`.
  - Body & control labels: `0.875rem` / `400–500` / `1.5` line-height.
  - Micro captions / footnotes: `0.78rem` / `400` / `--text-secondary`.

---

## 4. Spacing Scale & Component Rules

- **Spacing Scale:** `4px` base (`0.25rem`, `0.5rem`, `0.75rem`, `1rem`, `1.25rem`, `1.5rem`, `2rem`). Dense yet breathable dashboard rhythm (`--density 7`).
- **Command Header Bar:** Single horizontal bar with crisp inline SVG auspex reticle mark + `Stratagem Lab` H1 + concise 1-line subtitle on left; live compact target status summary (`Majoris · 320 HP` / `0 Mods`) on right. Zero rounded pill stacks above the heading.
- **Modifier Status Banner:** Renders cleanly as a full-border subtle tint (`1px solid`, zero one-sided thick accent bars). Shows crimson alert tint only when Stratagem penalties are active; neutral recessed status otherwise.
- **Control Deck:** Primary weapon selector + patch-editable stats cleanly grouped in a flat recessed panel with clear visual separation between *Damage & Weakspot* and *Accuracy & Reserves*.
- **KPI Telemetry Strip:** 5 equal columns connected inside a single hairline-ruled strip (`1px` internal separators rather than 5 separate glowing rounded boxes). Clear label → monospace value → semantic status/delta line.
- **Plotly Charts:** Unified transparent paper, `#121620` plot area, `#232B3D` hairline gridlines, `Fira Sans` titles & `Fira Code` tick numerals, clean hover tooltips (`#181E2C`), bottom-clipped or horizontal top legends, zero redundant modebar clutter (`displayModeBar: False` or minimal hover).
- **Browser Surfaces:** Custom dark scrollbars, brass text selection highlight, crisp `:focus-visible` outlines, smooth `150ms ease` transitions, and `@media (prefers-reduced-motion: reduce)` compliance.
- **Zero Emoji Icons:** Authored inline SVG reticle mark in header; crisp text labels everywhere else.

---

## 5. Impeccable Audit of Incumbent `stratagem-lab/app.py`

### Implementation Integrity Verdict: **FAIL (Generic AI Streamlit Boilerplate)**
The incumbent UI wraps standard Streamlit widgets inside a dark radial-glow box with stacked pill badges above the title, default sans-serif typography, five disconnected rounded amber-glow metric cards, and raw unstyled Plotly figures lacking grid/hover/typography cohesion.

### Audit Health Score (Incumbent UI)

| # | Dimension | Score | Key Finding |
|---|---|---|---|
| 1 | Accessibility | 2/4 | Low-contrast `#9CA3AF` captions on dark cards, no custom `:focus-visible` ring, no `prefers-reduced-motion` guard, and raw red alert banner text lacks hierarchy |
| 2 | Performance | 3/4 | Lightweight client bundle, but renders 4 large Plotly figures simultaneously on initial load with default modebars |
| 3 | Theming | 1/4 | Hard-coded inline rgba colors scattered across CSS & charts; no CSS variable tokens; default `Source Sans` system font instead of purposeful pairing |
| 4 | Responsive Design | 2/4 | `st.columns(5)` and nested `st.columns(3)` pack controls tightly on medium/laptop screens; horizontal bar chart labels wrap/clip narrowly |
| 5 | Implementation Integrity | 1/4 | Classic AI boilerplate: 3 rounded eyebrow pills stacked above H1, radial amber glow halo, unstyled `stMetric` box soup, no Build Matrix data table, mismatched Plotly colorscales (`YlOrRd` / `Tealgrn`) |
| **Total** | | **9/20** | **Poor — Complete UI Redesign Warranted** |

### Concrete Findings Addressed in Rebuild
- **[P1] Eyebrow Pill Stack & Generic Hero Card:** Three pill badges stacked above `<h1>Stratagem Lab</h1>` violate `craft-floor.md` eyebrow ban and waste ~180px of above-the-fold vertical space. **Fix:** Compact single-row command bar with inline SVG reticle, H1, concise subtitle, and right-aligned live target HP readout.
- **[P1] Disconnected Font & Unaligned Numerals:** Uses Streamlit's default platform font across prose and numbers, causing visual jitter when sliders move. **Fix:** `Fira Sans` (UI) + `Fira Code` (`tabular-nums` strictly on combat metrics, chart ticks, and table values).
- **[P1] Disjointed Plotly Theme & Colorscales:** Four charts mix unrelated palettes (`#38BDF8`/`#34D399`/`#F59E0B`, `YlOrRd`, `Tealgrn`), raw transparent gutters, unformatted hover templates, and cluttering modebars. **Fix:** Unified `_apply_chart_theme()` helper with shared palette tokens, crisp `Fira Code` ticks, informative hover templates, and minimal gridlines.
- **[P2] Dense Control Nesting:** `col_stats` nests two rows of 3 sliders beside the weapon dropdown, creating uneven baselines and crowding the Build A notes. **Fix:** Clean horizontal selector row with inline loadout slot/note summary, followed by a balanced 6-column tuning strip (two logical groups: *Offense* and *Handling/Reserves*).
- **[P2] Missing Scannable Full-Preset Matrix:** Users comparing all 8 builds have to visually bounce across 4 separate bar charts. **Fix:** Add a dedicated `Loadout Matrix` tab with formatted monospace numbers, survival rating badges, and quick sorting.
- **[P2] Raw Alert Banner & Default Sidebar:** Active Stratagems appear in a flat pink-red box; sidebar lacks tight visual rhythm and separator clarity. **Fix:** Cohesive full-bordered modifier strip showing active penalty chips and concise impact summary (e.g., `1.75× HP · 0.50× Ammo`).
- **[P3] Keyboard/Focus & Motion Hygiene:** Add `:focus-visible` brass outline, custom dark scrollbar, `::selection` theming, and `prefers-reduced-motion` support.
