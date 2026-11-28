# Labeling Rules — Indonesian Review Analyzer

These rules govern how the **400 sampled marketplace reviews** (**300 train**, **100 test**) are labeled for **sentiment** (F3) and **complaint topics** (F4).

---

## 1. Split & Anti-Leakage Rules
- **Test set (100 reviews):** Must be labeled **100% manually** without LLM label suggestions. Test reviews must never be used for training, hyperparameter tuning, or few-shot prompt examples.
- **Training set (300 reviews):** An LLM may suggest initial labels, but every row must be **reviewed and corrected by a human** before training.
- **Anonymization (Day 2):** Remove/mask customer names, phone numbers, and street/shipping addresses before saving processed data or publishing anything.

---

## 2. Sentiment Labels (F3 — Single-Label)
Assign exactly one label per review based on the **review text** (not blindly copying the star rating, as users sometimes leave 5 stars with a complaint or 1 star by mistake):

| Label | Definition | Examples / Edge Cases |
|---|---|---|
| `positive` | Expresses overall satisfaction, praise, or recommendation. | *"Barang bagus, pengiriman cepat, seller ramah."* / *"Mantap sesuai deskripsi."* |
| `neutral` | Factual, mixed/balanced without clear overall polarity, or non-committal. | *"Barang sudah sampai."* / *"Lumayan sih, pengiriman agak lama tapi barang oke."* (when praise and complaint are equally balanced) |
| `negative` | Expresses dissatisfaction, frustration, complaint, or disappointment (including sarcasm). | *"Katanya original tapi pas datang tipis banget."* / *"Bagus banget sih, baru dipakai sehari langsung rusak :)"* (sarcasm → `negative`) |

**Tie-breaker:** If a review contains a clear complaint about the product or order even with a polite opener (e.g., *"Makasih min, cuma barangnya pecah pas sampai"*), label it `negative`.

---

## 3. Complaint Topics (F4 — Multi-Label)
A review can have **zero, one, or multiple** topics. Positive-only reviews with no complaint may have an empty topic list (or `other` only if a general non-complaint topic applies — for complaint analysis, only tag topics that are actually mentioned, or tag the topic being complained about).

> **Important:** Tag a topic whenever the review expresses a **complaint or issue** about that aspect. (If a review is purely positive and has no complaint, leave complaint topics empty `[]`.)

| Topic | Include When Review Mentions Issues With... | Exclude / Distinguish |
|---|---|---|
| `product quality` | Defects, broken/damaged item (not clearly transit-caused), wrong size/color/variant sent, poor material, fake/not as described, expired, doesn't work. | Damage clearly blamed on courier/box crushing → also tag `packaging` or `shipping`. |
| `shipping` | Late delivery, slow courier, lost/stuck tracking, courier attitude, wrong delivery address handling by courier. | Slow seller dispatch/chat response before shipping → `service`. |
| `packaging` | Thin/no bubble wrap, torn/wet/dented box, leaking bottle due to poor wrapping, missing seal. | Product itself is defective inside intact packaging → `product quality`. |
| `price` | Too expensive, not worth the price (*overpriced*), hidden fees, mismatch between price and quality/quantity. | General product quality complaint without mentioning cost/value → `product quality`. |
| `service` | Unresponsive/rude seller chat, slow order processing/dispatch by seller, refused return/refund, misleading seller promises. | Courier delivery speed → `shipping`. |
| `other` | Any complaint that does not fit the 5 categories above (e.g., app/checkout promo voucher issue, missing freebie/bonus not core to product, unclear complaint). | Use sparingly; if a topic fits one of the 5 core topics, prefer the specific topic. |

### Multi-Label Examples
1. *"Barangnya bagus sih tapi packingnya cuma plastik tipis, jadi penyok dusnya dan kurirnya lama banget."*
   - Sentiment: `negative` (or `neutral` if balanced; here two clear complaints → `negative`)
   - Topics: `["packaging", "shipping"]`
2. *"Harga segini kualitasnya murahan banget, chat admin juga gak dibales."*
   - Sentiment: `negative`
   - Topics: `["price", "product quality", "service"]`
3. *"Mantap barang ori, pengiriman cepet, packing aman!"*
   - Sentiment: `positive`
   - Topics: `[]` (no complaints)
4. *"Barang sesuai pesanan, cuma kurirnya agak lama."*
   - Sentiment: `neutral`
   - Topics: `["shipping"]`

---

## 4. Handling Indonesian Slang, Abbreviations & Mixed English
- Common marketplace abbreviations: `brg` (barang), `yg` (yang), `gak`/`ga`/`gk`/`tdk` (tidak), `bgt` (banget), `ori` (original), `kw` (knockoff/fake), `cepet` (cepat), `lama`/`lemot` (slow), `rekomen` (recommended), `zonk` (disappointing).
- Mixed Indonesian/English (e.g., *"packingnya aman, worth the price, cuma delivery agak slow"*) is in scope and labeled normally.
