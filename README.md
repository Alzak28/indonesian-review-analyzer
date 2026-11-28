# Indonesian Review Analyzer

An Indonesian marketplace review analyzer built with Python and Streamlit that classifies each review's **sentiment** (`positive`, `neutral`, `negative`) and **complaint topics** (`product quality`, `shipping`, `packaging`, `price`, `service`, `other`), and compares a TF-IDF + Logistic Regression baseline against an LLM.

## Current Status: Day 1 Complete
- **Dataset:** [`AIbnuHibban/e-commerce-sentiment-bahasa-indonesia`](https://huggingface.co/datasets/AIbnuHibban/e-commerce-sentiment-bahasa-indonesia) (MIT License) — see [docs/data_and_license.md](docs/data_and_license.md).
- **Labeling Rules:** Defined in [docs/labeling_rules.md](docs/labeling_rules.md).
- **Repository Setup:** `.gitignore`, `.env.example`, `requirements.txt`, and folder structure (`data/`, `docs/`, `src/`) initialized.

## Setup
1. Create and activate a Python virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and add your API key (`.env` is gitignored and must never be committed):
   ```powershell
   Copy-Item .env.example .env
   ```
