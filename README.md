# Behavioral Micro-SaaS Suite

Three production-ready, CPU-only Streamlit + Plotly + FPDF2 applications sharing modular LemonSqueezy license verification (`shared/licensing.py`).

## Included Apps

| App | Main File Path | Purpose | Pro Demo Key |
| --- | --- | --- | --- |
| **SurveyClean AI** | `surveyclean-ai/app.py` | B2B psychometric & survey sanitization SaaS (speeders, straight-liners, Cronbach's α, EFA, PDF Statistical Appendix) | `SPACETANK-PRO-2026` |
| **ChurnLens** | `churn-lens/app.py` | Behavioral churn, Kaplan-Meier survival, Aha! Moment detector, XGBoost + SHAP drivers, Retention Action Plan PDF | `SPACETANK-PRO-2026` |
| **StratagemLab** | `stratagem-lab/app.py` | *Warhammer 40,000: Space Marine 2* True Solo Absolute & Weekly Hard Stratagem TTK/stagger calculator (SpaceTankPlays) | `SPACETANK-PRO-2026` |

## Local Quickstart

```bash
pip install -r requirements.txt
streamlit run surveyclean-ai/app.py
streamlit run churn-lens/app.py
streamlit run stratagem-lab/app.py
```

## Streamlit Community Cloud Deployment

Deploy any app directly from `TanveerD1/behavioral-micro-saas-suite` (`main` branch) by specifying its main file path:
- `surveyclean-ai/app.py`
- `churn-lens/app.py`
- `stratagem-lab/app.py`
