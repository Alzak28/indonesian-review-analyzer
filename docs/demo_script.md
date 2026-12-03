# 60–90 Second Demo Script

**Goal:** Show a working end-to-end walkthrough of the Indonesian Review Analyzer using `sample_reviews.csv`.

1. **0:00–0:15 | Intro & Problem**
   - Open the live Streamlit app.
   - Say: *"Indonesian online sellers receive hundreds of reviews, and star ratings alone don't tell them what went wrong. This app uses a few-shot Gemini LLM (`gemini-3.5-flash-lite`)—chosen over a TF-IDF + Logistic Regression baseline after beating it by +10 points on topic micro-F1—to classify sentiment and complaint topics."*

2. **0:15–0:35 | Tab 1: Analyze One Review (F1)**
   - Stay on **Analyze One Review (F1)**.
   - Paste or type: `Barang bagus tapi pengiriman lama bgt dan kardus penyok. Hubungi 081234567890.`
   - Click **Analyze Review**.
   - Point out the three metrics (**Sentiment**, **Topics**, **Confidence**) and the **Anonymized text** caption showing `[PHONE]` masked before the API call.

3. **0:35–0:55 | Tab 2: Upload CSV (F2)**
   - Click **Upload CSV (F2)**.
   - Upload `sample_reviews.csv` (15 rows).
   - Point out that `comment` is auto-detected as the review column.
   - Click **Process CSV**.
   - Highlight the summary metrics (**14 Analyzed Reviews**, **1 Bad / Empty Row**, **API Calls**, **Cache Hits**) and briefly expand **View 1 bad or empty rows** to show row 15 was caught cleanly.

4. **0:55–1:20 | Tab 3: Complaints Dashboard (F5)**
   - Click **Complaints Dashboard (F5)**.
   - Show the **Top Complaint Topics (Negative Reviews)** bar chart (`product quality`, `shipping`, `packaging`, `service`, `price`).
   - Use **Filter by sentiment** (e.g., keep only `negative`) and **Filter by topic** (e.g., select `shipping` and `packaging`) to show the filtered source reviews table updating live.
   - Wrap up: *"All data stays in session memory, PII is masked before any API call, and the code, metrics, and error analysis are in the GitHub README."*
