# Churn Lens

Lightweight Behavioral Churn & Onboarding Diagnostic SaaS built with Streamlit, Lifelines, XGBoost, SHAP, Plotly, and `fpdf2`.

## What It Does
- Upload SaaS user activity CSV (`user_id`, `signup_date`, `last_active_date`, `churned`, plus numeric behavioral event counts) or load the **Demo SaaS Cohort (10,000 users, seed 42)**.
- Renders interactive **Kaplan-Meier survival/retention curves** (`lifelines` + Plotly), overall and segmented by the discovered behavioral threshold.
- Sweeps numeric behavioral features to find the **#1 behavioral "Aha! Moment" threshold** with retention lift multiplier, survival rates, sample counts, and statistical significance.
- Trains a lightweight **XGBoost churn classifier** (with graceful fallback to LightGBM or GradientBoosting if XGBoost is unavailable) and visualizes **SHAP churn drivers** (Plotly horizontal bar chart + beeswarm-style signed impact summary).
- Generates an **Executive Retention Action Plan**: Markdown preview on Free tier; full Markdown + styled PDF export (`fpdf2`) on Pro tier.

## Run Locally
```powershell
streamlit run micro-saas/churn-lens/app.py
```

## Demo Pro License Key
```text
SPACETANK-PRO-2026
```

Live license validation uses LemonSqueezy (`POST https://api.lemonsqueezy.com/v1/licenses/validate`). Set `LEMONSQUEEZY_API_KEY` as an environment variable if your store uses authenticated API requests.
