# Indonesian Review Analyzer

Sellers get more Indonesian marketplace reviews than they can read and star ratings alone don't explain what went wrong, so this app helps small online sellers and product owners (as well as hiring teams reviewing the demo) turn raw customer reviews into clear sentiment labels and top complaint topics.

- **Live Demo:** _[Add your Streamlit Community Cloud URL here after deploying]_
- **Screenshot:** _[Add a screenshot of the dashboard after deploying, e.g. `docs/screenshot.png`]_

---

## Features (MVP — P0)

- **F1 — Analyze One Review:** Paste a single Indonesian or mixed-English review and get its predicted sentiment, complaint topics, and confidence score.
- **F2 — Upload CSV:** Upload a review CSV (auto-detects `comment` / `review` / `ulasan` columns), anonymizes PII in memory, skips/reports empty or invalid rows, and caches duplicate reviews per session.
- **F3 — Sentiment Classification:** `positive`, `neutral`, or `negative`.
- **F4 — Multi-Label Complaint Topics:** `product quality`, `shipping`, `packaging`, `price`, `service`, `other` (or empty when no specific aspect is mentioned).
- **F5 — Top Complaints Dashboard:** Bar chart of complaint topics among negative reviews plus interactive filters by sentiment and topic.
- **Demo Guardrails:** Caps CSV uploads at 50 rows per batch and 60 uncached LLM API requests per session with clear limit messages.

---

## Data & Anti-Leakage Setup

- **Source:** [`AIbnuHibban/e-commerce-sentiment-bahasa-indonesia`](https://huggingface.co/datasets/AIbnuHibban/e-commerce-sentiment-bahasa-indonesia) (21,840 Indonesian e-commerce reviews).
- **License:** **MIT License** (see [docs/data_and_license.md](docs/data_and_license.md)).
- **Labeled Dataset:** **400 reviews** total — **300 training reviews** (`data/processed/train_labels.csv`) and **100 test reviews** (`data/processed/test_labels.csv`), labeled according to [docs/labeling_rules.md](docs/labeling_rules.md).
- **Keeping the Test Set Separate:**
  - Raw reviews were cleaned, deduplicated, and PII-anonymized (names, phone numbers, emails, and addresses masked) before splitting.
  - The 100 test reviews were labeled **100% manually** without LLM label suggestions.
  - Test reviews were excluded from baseline training and from the 8 few-shot examples in the LLM prompt, and verified for zero overlap with `src/check_split_overlap.py`.

---

## Model Comparison (Test Set, N = 100)

| Metric | Baseline (TF-IDF + LogReg) | LLM (`gemini-3.5-flash-lite`, few-shot) | PRD Target |
|---|---:|---:|---|
| **Sentiment macro-F1** | 0.8646 | **0.8673** | >= 0.75 |
| **Sentiment accuracy** | 0.8700 | **0.8800** | - |
| **Topic micro-F1** | 0.6108 | **0.7135** | >= 0.60 |
| **Topic macro-F1** | 0.4963 | **0.5409** | - |
| **Time per review** | **1.92 ms** (0.0019 s) | 578.99 ms (0.5790 s) | < 5.0 s |
| **Cost per 1,000 reviews** | **$0.0000** | $0.1076 | Reported |
| **Wrong rows (sentiment or topics)** | 48 / 100 | **44 / 100** | - |

### Why the LLM Won
Although both models achieved nearly identical sentiment macro-F1 (`0.8673` vs. `0.8646`), **`gemini-3.5-flash-lite` beat the baseline by +0.1027 on topic micro-F1 (`0.7135` vs. `0.6108`)**. It handled multi-label reviews and Indonesian slang/mixed-English phrasing much better (improving F1 on `product quality` from `0.6571` to `0.7727`, `packaging` from `0.3077` to `0.4286`, and `service` from `0.8095` to `0.8636`), while still running in `~0.58 s/review` (well under the 5 s target) at `~$0.11` per 1,000 reviews. Across the 35 reviews where the two models disagreed, the LLM achieved an exact match on 11 reviews vs. 7 for the baseline.

---

## Error Analysis (`gemini-3.5-flash-lite` on Test Set)

Below are 7 real wrong predictions from `results/llm_wrong_predictions.csv`:

| Review ID | Review Text | True Label | Predicted Label | Pattern |
|---|---|---|---|---|
| `rev_1197` | `"Barang oke deh sih"` | `neutral`, `[]` | `positive`, `["product quality"]` | Mild/ambiguous praise (`oke deh sih`) over-predicted as positive + topic |
| `rev_0177` | `"Desain oke, fungsional, harga bersahabat, tapi material agak cheap feeling"` | `positive`, `["price"]` | `neutral`, `["price", "product quality"]` | Mixed praise + mild critique shifted sentiment to neutral |
| `rev_0037` | `"Produk ori tapi packingnya kurang rapi"` | `negative`, `["packaging"]` | `neutral`, `["packaging", "product quality"]` | Polite/positive opener (`Produk ori`) masked the tie-breaker complaint |
| `rev_0050` | `"Barang sesuai ekspektasi, cuma garansi cuma sebulan"` | `positive`, `["product quality"]` | `neutral`, `["product quality"]` | Minor caveat pulled positive review into neutral |
| `rev_2462` | `"Dari segi kualitas standard"` | `negative`, `["product quality", "service", "shipping"]` | `neutral`, `["product quality"]` | Short, under-specified text lacking explicit topic keywords |
| `rev_4840` | `"Wow, senang banget ditipu!"` | `negative`, `["service"]` | `negative`, `["product quality", "service"]` | Sarcasm sentiment caught, but extra `product quality` topic added |
| `rev_6480` | `"Kok jadi gini sih, zonk banget"` | `positive`, `["price", "product quality"]` | `negative`, `["product quality"]` | Dataset ground-truth noise vs. slang `zonk` (disappointing) |

### Key Error Patterns
1. **Neutral vs. Positive boundary:** Colloquial Indonesian hedges (`oke deh sih`, `lumayan`, `memadai`) and mixed reviews often blur `neutral` and `positive`.
2. **Topic over-prediction on general reviews:** The LLM sometimes tags `product quality` on general praise or complaints where the human label left topics empty (`[]`).
3. **Rare `other` topic:** The `other` topic had 5 test examples and 0 predicted by the LLM (`0.0` F1).

---

## Limitations

- **Small dataset:** Only 300 training and 100 test reviews were labeled.
- **Indonesian slang & mixed English:** Marketplace abbreviations (`bgt`, `ga`, `ori`, `zonk`) and code-switching still cause occasional boundary errors.
- **Sarcasm:** Sarcastic praise followed by a complaint can still confuse topic boundaries or pull sentiment toward `neutral`.
- **Single domain:** Evaluated only on Indonesian e-commerce product reviews; results may not generalize to other domains (e.g., app store or restaurant reviews).

---

## Run Locally

1. **Clone and create a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Configure your API key:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env` and set `LLM_API_KEY=<your_gemini_api_key>`.
3. **Run the app:**
   ```powershell
   streamlit run src/app.py
   ```
   You can upload [`sample_reviews.csv`](sample_reviews.csv) (15 anonymized sample rows, including 1 empty row to demonstrate bad-row handling) to test the CSV upload and dashboard.
4. **Run unit tests:**
   ```powershell
   python -m unittest discover -s tests -v
   ```

---

## What Was Not Built

- **P1 Features (deferred):**
  - `F6`: Export classified results to CSV
  - `F7`: Flag low-confidence predictions and allow manual label correction
  - `F8`: Weekly complaint trend chart when review dates are present
- **Stretch Goal:** Fine-tuned IndoBERT model.

---

## Note on AI Assistance

AI coding tools (Antigravity) assisted with writing and structuring the application code, unit tests, and documentation. All labeling rules, manual test-set labeling, model evaluation checks, and final review decisions were performed by the author.
