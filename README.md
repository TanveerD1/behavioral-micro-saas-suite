# Behavioral Micro-SaaS Suite

Two production-ready, CPU-only B2B Streamlit + Plotly + FPDF2 applications sharing server-side LemonSqueezy license verification (`shared/licensing.py`).

## Included Apps

| App | Main File Path | Purpose |
| --- | --- | --- |
| **SurveyClean AI** | `surveyclean-ai/app.py` | B2B psychometric & survey sanitization SaaS (speeders, straight-liners, Cronbach's α, EFA, PDF Statistical Appendix) |
| **ChurnLens** | `churn-lens/app.py` | Behavioral churn, Kaplan-Meier survival, Aha! Moment detector, XGBoost + SHAP drivers, Retention Action Plan PDF |

## Secrets Configuration (Streamlit Cloud / Local `.streamlit/secrets.toml`)

No hardcoded keys or bypasses exist in source control. Configure these keys in **Streamlit Community Cloud -> Settings -> Secrets** (or a gitignored `.streamlit/secrets.toml` / environment variables):

```toml
LEMONSQUEEZY_STORE_ID = "your-store-id"
LEMONSQUEEZY_API_KEY = "your-api-key" # optional for public validate endpoint
LEMONSQUEEZY_PRODUCT_ID_SURVEYCLEAN_AI = "product-id"
LEMONSQUEEZY_PRODUCT_ID_CHURN_LENS = "product-id"
# Optional checkout buttons:
# LEMONSQUEEZY_CHECKOUT_URL_SURVEYCLEAN_AI = "https://..."
# LEMONSQUEEZY_CHECKOUT_URL_CHURN_LENS = "https://..."
```

When secrets are absent, all apps safely run in **Free tier** mode.

## Local Quickstart

```bash
pip install -r requirements.txt
streamlit run surveyclean-ai/app.py
streamlit run churn-lens/app.py
```
