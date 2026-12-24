# SurveyClean AI

B2B Psychometric & Survey Audit SaaS built with Streamlit, Plotly, SciPy, and `fpdf2`.

## What It Does
- Upload CSV/Excel survey exports or launch the **Demo NGO/UX Survey (2,500 rows, 24 items, 4 constructs, seed 42)**.
- Map ID, completion time, Likert items, reverse-coded items, and construct groups interactively.
- Detects **speeders**, **straight-liners**, and **contradictory responders** with configurable thresholds.
- Computes **Cronbach's alpha** reliability gauges per construct (plus corrected item-total correlations).
- Runs **Exploratory Factor Analysis (EFA)** with KMO, Bartlett's test of sphericity, scree plot, and Varimax-rotated factor loading heatmap (with a pure NumPy/SciPy fallback if `factor_analyzer` is incompatible with installed `scikit-learn`/`numpy`).
- Flags weak-loading and cross-loading items with plain-English rewrite guidance.
- **Free tier**: full diagnostics + preview of top 100 cleaned rows.
- **Pro tier ($19/audit or $49/mo)**: full cleaned CSV download + downloadable PDF Statistical Appendix (`fpdf2`).

## Run Locally
```powershell
streamlit run micro-saas/surveyclean-ai/app.py
```

## Licensing & Secrets Configuration
Pro features are validated server-side against the **LemonSqueezy Licenses API** (`POST https://api.lemonsqueezy.com/v1/licenses/validate`). Configure these keys in Streamlit Community Cloud **Settings -> Secrets** (or a gitignored `.streamlit/secrets.toml` / environment variables):
- `LEMONSQUEEZY_STORE_ID` *(required to enable Pro unlock)*
- `LEMONSQUEEZY_PRODUCT_ID_SURVEYCLEAN_AI` *(recommended)*
- `LEMONSQUEEZY_API_KEY` *(optional Bearer token)*
- `LEMONSQUEEZY_CHECKOUT_URL_SURVEYCLEAN_AI` *(optional buy button)*

When secrets are not configured, the app safely runs in **Free tier** mode.
