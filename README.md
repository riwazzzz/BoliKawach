# BoliKawach 🛡️

**A hybrid ML system that detects offensive Nepali & Romanized Nepali text using fuzzy lexicon matching + a Random Forest classifier, built to power a real-time browser extension warning before you post.**

[![Live API](https://img.shields.io/badge/API-Live-brightgreen)](https://bolikawach.onrender.com/health)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)

---

## What is BoliKawach?

*Boli* (बोली) means speech. *Kawach* (कवच) means shield or armor. BoliKawach is a real-time offensive language detection system for Nepali and Romanized Nepali text. It scans comments on social media platforms and warns users before they post something harmful.

Online harassment is rampant on Nepali Facebook, YouTube, and TikTok, but English-only moderation tools completely miss Nepali slurs, especially when written in Roman script (Romanized Nepali). BoliKawach was built to address this gap.

---

## Who is this for?

BoliKawach was built with real people in mind, not just as a technical exercise.

**Young people new to social media**: teenagers opening their first Facebook or Instagram account are immediately exposed to hate speech, slurs, and vulgar language they may not even recognize. BoliKawach flags these words in real time before they become normalized.

**Parents and older generations**: someone's parents scrolling Facebook may not know that a comment on their post contains a Nepali slang slur or a vulgar term. BoliKawach surfaces that context for people who aren't familiar with internet language.

**People who don't speak the language**: Nepali social media is multilingual. If someone comments on your post in Romanized Nepali and you don't speak Nepali, you have no way of knowing if it's offensive. BoliKawach bridges that gap.

## How it works

BoliKawach uses a **hybrid scoring approach**: two signals combined into one final severity score:

```
User types a comment
        ↓
Extension captures text
        ↓
API scores each word using two methods:
   [1] Fuzzy Lexicon Matcher: checks against 1,018 labeled Nepali words
   [2] Random Forest Classifier: predicts severity from character patterns
   Final score = max(lexicon_score, classifier_score)
        ↓
If max severity ≥ 3 → Warning shown inline
```

**Why `max()` and not average?** One genuinely bad word should flag the whole comment regardless of surrounding clean words. Averaging would dilute the signal.

**Why two methods?** The lexicon is precise for known words. The classifier generalizes to unseen words the lexicon doesn't cover. Together they cover more ground than either alone.

---

## Project structure

```
BoliKawach/
├── API/                                # Browser extension
│   ├── icons/                          # Extension icons
│   ├── background.js                   # Relays text to the API
│   ├── facebook.js                     # Content script for Facebook
│   ├── instagram.js                    # Content script for Instagram
│   ├── youtube.js                      # Content script for YouTube
│   ├── popup.html                      # Extension popup UI
│   ├── popup.js                        # Popup logic
│   ├── popup.css                       # Popup styling
│   ├── logo.png                        # Extension logo
│   └── manifest.json                   # Extension configuration
├── Boli_Kawach_EDA.ipynb               # Full EDA notebook
├── 02_train_final_classifier.py        # Trains and saves the Random Forest model
├── lexicon_matcher.py                  # Fuzzy matching against the taboo lexicon
├── hybrid_scorer.py                    # Combines both signals into one score
├── app.py                              # FastAPI server + Gradio UI
├── requirements.txt                    # Python dependencies
├── nepali_hate_speech_cleaned.csv      # Cleaned dataset (1,018 entries)
├── offensiveness_classifier.joblib     # Trained model (saved)
└── README.md
```

---

## Dataset

**Source:** [Nepali Hate Speech Collection : Kaggle](https://www.kaggle.com/datasets/mohanbhandari/nepali-hate-speech-collection)

The dataset contains Nepali and Romanized Nepali words/phrases labeled with:

| Column | Description |
|---|---|
| `RawRom` | Word in Roman script (e.g. "balatkar") |
| `RawNep` | Word in Devanagari script (e.g. "बलात्कार") |
| `NormRom` | Normalized Romanized form |
| `NormNep` | Normalized Devanagari form |
| `Offensiveness` | Severity score 1–5 |
| `IsTaboo` | Binary flag (found to be redundant: exactly equal to Offensiveness == 5) |
| `Class` | Semantic category (Race, Politics, Vulgar, Animal, etc.) |

**After cleaning:** 1,077 → 1,018 rows (55 exact duplicates dropped, conflicting-label entries merged by max severity, 1 missing value backfilled).

**Key EDA findings:**
- `IsTaboo` is fully determined by `Offensiveness == 5` : dropped as a separate target
- 78% of entries are single words: this is a **word-level lexicon**, not sentence-level data
- 3 words (`dhoti`, `lando`, `puti`) have conflicting categories due to genuine polysemy: merged by taking max severity
- `balatkar` (rape) was mislabeled as Offensiveness 1: corrected to 5 before training

---

## ML Pipeline

### Feature Engineering

Since 78% of entries are single words, **character n-grams** carry more signal than word-level features. TF-IDF with `analyzer='char_wb'` and `ngram_range=(2,4)` slices each word into overlapping 2–4 character chunks.

Why char n-grams?
- Handles inconsistent Romanized Nepali spelling ("khate" vs "khaate" share most character chunks)
- Captures morphological roots across related words ("balatkar", "balatkari", "balatkara")
- Generalizes to unseen words through shared subword patterns

### Model Comparison (5-fold Stratified CV)

| Model | Macro-F1 | MAE |
|---|---|---|
| Logistic Regression | 0.471 | 1.054 |
| Linear SVM | 0.492 | 1.015 |
| **Random Forest** | **0.509** | **0.942** |

**Random Forest won** on both metrics. It handles non-linear patterns in the feature space better than linear models, and its ensemble nature makes it more robust to label noise in the dataset.

**Why Macro-F1?** Accuracy is misleading with class imbalance. Macro-F1 treats all 5 severity classes equally regardless of size : the rare classes matter as much as the common ones for a safety tool.

**Why MAE alongside F1?** Predicting severity 4 when truth is 5 is a much smaller mistake than predicting 1. MAE (Mean Absolute Error) captures this ordinal property : lower MAE means mistakes are at least nearby on the severity scale.

### Fuzzy Lexicon Matching

Uses [rapidfuzz](https://github.com/maxbachmann/RapidFuzz) to match incoming words against the normalized lexicon (`NormRom`) with a similarity threshold of 85/100.

Matching against `NormRom` (834 unique values) rather than `RawRom` (948 unique values) means one comparison per canonical concept rather than redundant comparisons against near-duplicate raw spellings.

```
"balatkar"  → exact match,  severity 5, score 100
"balatkaar" → fuzzy match,  severity 5, score 94  ← catches the typo
"namaste"   → no match                             ← correctly ignored
```

### Hybrid Scoring Rules

```python
# per token
token_score = max(lexicon_score, classifier_score)

# classifier only counts if confident enough
clf_score = raw_pred if confidence >= 0.5 else 0

# bigrams checked against lexicon only
# (classifier was trained on single words: bigram inputs are out-of-distribution)

# common English words skip the classifier entirely
if token in COMMON_ENGLISH_WORDS:
    check_classifier = False

# comment-level
final_score = max(token_scores)
flagged = final_score >= 3
```

---

## API

Live at: **[https://bolikawach.onrender.com](https://bolikawach.onrender.com)**

### Endpoints

**`GET /health`**
```json
{"status": "ok", "model": "bolikawach-v1"}
```

**`POST /check`**

Request:
```json
{"text": "yo balatkar jasto kura ho"}
```

Response:
```json
{"flagged": true, "max_score": 5, "trigger": "balatkar"}
```

Interactive docs: [https://bolikawach.onrender.com/docs](https://bolikawach.onrender.com/docs)

> **Note:** Hosted on Render free tier, the server sleeps after 15 minutes of inactivity. The first request after sleep takes 30–60 seconds to wake up.

---

## Browser Extension

The extension was built by Shreyana Adhikari as a companion to this project. It runs on Facebook, Instagram, and YouTube — scanning comments in real time and showing an inline warning banner when offensive content is detected.

Each platform has its own dedicated content script because Facebook, Instagram, and YouTube all use different HTML structures and comment box implementations.

**Flow:**

```
User types → platform content script captures text (debounced 700ms)
           → background.js sends POST to /check
           → API returns {flagged, max_score, trigger}
           → inline warning banner shown if flagged
```

**Extension files:**

| File | Purpose |
|---|---|
| `manifest.json` | Extension config — permissions, matched sites, script declarations |
| `background.js` | Service worker — relays text to the API, handles responses |
| `facebook.js` | Content script for Facebook |
| `instagram.js` | Content script for Instagram |
| `youtube.js` | Content script for YouTube |
| `popup.html/js/css` | The extension popup that appears when you click the icon |
| `logo.png` + `icons/` | Extension branding |

---

## Run locally

```bash
# Clone the repo
git clone https://github.com/riwazzzz/BoliKawach.git
cd BoliKawach

# Install dependencies
pip install -r requirements.txt

# Train the model (generates offensiveness_classifier.joblib)
python 02_train_final_classifier.py

# Test the hybrid scorer
python hybrid_scorer.py

# Start the API server
uvicorn app:app --reload
# Visit http://127.0.0.1:8000/docs to test
```

---

## Limitations

This is a student research project, not a production moderation system.

- **Word-level only**: the dataset is a labeled word lexicon, not sentence-level comments. The system detects offensive words but does not model sentence context, sarcasm, or implied hate speech without explicit slurs.
- **Romanized Nepali only**: comments written in Devanagari script are not currently processed by the classifier (Devanagari characters are outside the Roman `[a-zA-Z]` tokenizer range).
- **1,018 word vocabulary**: words not in the lexicon and not sharing character patterns with training data may be missed.
- **Label noise**: the source dataset had at least one confirmed mislabeling (`balatkar` rated severity 1, corrected to 5). Other errors may exist.

---

## What a production version would need

- Sentence-level annotated dataset (e.g., NEHate: 13,505 labeled Nepali tweets)
- Fine-tuned multilingual transformer (MuRIL or XLM-RoBERTa) for context-aware classification
- Devanagari tokenization support
- GPU compute for training

---

## Tech stack

| Layer | Technology |
|---|---|
| ML | scikit-learn (Random Forest, TF-IDF) |
| Fuzzy matching | rapidfuzz |
| API | FastAPI + Uvicorn |
| UI | Gradio |
| Deployment | Render.com |
| Extension | Manifest V3 (Chrome/Brave/Firefox) |
| Data | pandas, numpy |
| Visualization | matplotlib, seaborn |

---

---

## Team:

Riwaz Mahat  
Shreyana Adhikari   

---

## License

MIT: see [LICENSE](LICENSE)
