# Stratagem Lab (SpaceTankPlays)

Gaming Build, TTK & Stagger Breakpoint Calculator for *Warhammer 40,000: Space Marine 2* True Solo Absolute and Weekly Hard Stratagem players.

## What It Does
- Pre-loaded class & weapon presets:
  - **Sniper**: Heroic Combi-Flamer Bolt Carbine, Heroic Las Fusil, Heroic Battle-Cant Heavy Bolt Pistol, Argent Edge (Combat Knife)
  - **Vanguard**: Battle-Cant Heavy Bolt Pistol (Melee/Dive setup)
  - **Assault**: Salamanders Power Sword, Battle-Cant Heavy Bolt Pistol, Wings of Flame build
- Interactive tuning for enemy archetype (`Majoris`, `Extremis`, `Terminus`), headshot multiplier, perk damage bonus %, accuracy %, weakspot hit rate %, and **Weekly Hard Stratagem Modifiers**:
  - `-50% Ammo`
  - `+75% Enemy Health`
  - `Parry Window Reduction`
  - `Reduced Medicae/Armor Regen`
- Transparent editable base weapon stat overrides for instant community patch updates.
- Live Plotly visualizations: **Shots-to-Kill (STK)** comparison, **Stagger Breakpoint Thresholds**, and **Effective DPS / Ammo-Sustained Damage**.
- **Pro Supporter ($9 lifetime)**: side-by-side custom Build A vs Build B comparison, True Solo modifier preset library, and downloadable JSON + Markdown loadout cards.

## Run Locally
```powershell
streamlit run micro-saas/stratagem-lab/app.py
```

## Licensing & Secrets Configuration
Pro Supporter features are validated server-side against the **LemonSqueezy Licenses API** (`POST https://api.lemonsqueezy.com/v1/licenses/validate`). Configure these keys in Streamlit Community Cloud **Settings -> Secrets** (or a gitignored `.streamlit/secrets.toml` / environment variables):
- `LEMONSQUEEZY_STORE_ID` *(required to enable Pro unlock)*
- `LEMONSQUEEZY_PRODUCT_ID_STRATAGEM_LAB` *(recommended)*
- `LEMONSQUEEZY_API_KEY` *(optional Bearer token)*
- `LEMONSQUEEZY_CHECKOUT_URL_STRATAGEM_LAB` *(optional buy button)*

When secrets are not configured, the app safely runs in **Free tier** mode.
