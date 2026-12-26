# EdgeEval Studio — AI Observability & Continuous LLM Evaluation

A real-time LLM observability, automated guardrail evaluation, trace waterfall inspection, and CI/CD release gating dashboard.

## Features
- **Automated Evaluator Engine (`evaluator.py`)**: Detects prompt injection, PII leakage (emails, phones, SSNs, API keys), toxicity, hallucination/faithfulness grounding, and answer completeness.
- **Persistent Trace Storage**: Automatically saves every evaluation run and trace span in a local SQLite database (`edgeeval.db`).
- **Observability Dashboard**: 6 KPI cards, Quality Heatmap, Score Distribution, Run Cadence, filterable Failures Table, and interactive Trace & Span Waterfall Inspector.
- **CI/CD Quality Gate**: Real-time `RELEASE APPROVED` / `BLOCKED` release gate with configurable sliders.
- **A/B Prompt Regression Arena**: Side-by-side comparison of baseline `v1` vs candidate `v2` prompts.
- **Red-Team Security Suite**: One-click adversarial evaluation runner.

## Quick Start (VS Code)
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy Free on Streamlit Community Cloud
1. Push this folder (`app.py`, `evaluator.py`, `requirements.txt`) to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io), select your repository and `app.py`, and click **Deploy**.
