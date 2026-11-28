# Dataset Selection & License Verification

## Chosen Dataset
- **Name:** `AIbnuHibban/e-commerce-sentiment-bahasa-indonesia`
- **Source:** Hugging Face Datasets (`https://huggingface.co/datasets/AIbnuHibban/e-commerce-sentiment-bahasa-indonesia`)
- **Domain:** Indonesian marketplace / e-commerce product reviews (including colloquialisms, mixed Indonesian/English, and sarcasm).
- **Size:** 21,840 rows (well above the 400 reviews required for 300 train + 100 test).
- **Schema / Fields:**
  - `comment` (`string`): Customer review text.
  - `rating` (`int64`): Star rating from 1 to 5.
  - `sentiment` (`string`): `positive`, `neutral`, or `negative`.
  - `category` (`string`): Product category metadata.

## License Verification
- **Declared License:** **MIT License** (as listed on the Hugging Face dataset card).
- **Permitted Use:** Commercial and non-commercial use, modification, distribution, and private use are permitted under the MIT License, provided the original copyright and permission notice are included.
- **Compliance & Privacy Notes:**
  - Per the PRD quality requirement, all personal identifiable information (names, phone numbers, and addresses) will be stripped/anonymized during Day 2 before storing or publishing processed data.
  - Only the 400 sampled and anonymized reviews (300 train, 100 test) will be used for modeling and evaluation; raw un-anonymized data in `data/raw/` is excluded from Git via `.gitignore`.
