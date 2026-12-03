
<div align="center">

<img src="logo_circle.png" alt="Viveka Logo" width="160" />

# Viveka — Arabic Fake News Classification Arena
**A full-stack Arabic misinformation detection platform comparing 7 classical NLP + SVM pipelines against fine-tuned AraBERT, wrapped in an interactive Gradio control room and a secured FastAPI REST API.**

[![Live App](https://img.shields.io/badge/🤗%20Live%20Space-Eyadzz%2FViveka-FFD21E?style=flat-square)](https://huggingface.co/spaces/Eyadzz/Viveka)
[![Model Hub](https://img.shields.io/badge/🤗%20Models-Eyadzz%2FViveka-blue?style=flat-square)](https://huggingface.co/Eyadzz/Viveka)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Gradio](https://img.shields.io/badge/Frontend-Gradio-FF7C00?logo=gradio&logoColor=white)](https://www.gradio.app/)
[![HuggingFace Transformers](https://img.shields.io/badge/Transformers-AraBERTv02-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/aubmindlab/bert-base-arabertv02-twitter)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-SVM-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Gensim](https://img.shields.io/badge/Gensim-Embeddings-2C5BB4)](https://radimrehurek.com/gensim/)

</div>

---

## Live Deployment

| Resource | Link |
|---|---|
| 🌐 **Live Gradio App** | [huggingface.co/spaces/Eyadzz/Viveka](https://huggingface.co/spaces/Eyadzz/Viveka) |
| 🤗 **Pretrained Models (HF Hub)** | [huggingface.co/Eyadzz/Viveka](https://huggingface.co/Eyadzz/Viveka) |
| 📓 **Training & Experimentation Notebook** | [`SRC/notebook/notebook.ipynb`](./SRC/notebook/notebook.ipynb) |

---

## What is Viveka?

**Viveka** is an end-to-end Arabic fake news detection system built to classify Arabic news claims as **True (`0` — حقيقي)** or **Fake (`1` — مزيف)** and benchmark classical statistical/embedding NLP approaches head-to-head against a modern Arabic transformer in real time.

It consists of three integrated layers:

- **Research & Training Pipeline (`SRC/notebook/notebook.ipynb`)** — Exploratory data analysis, data-leakage removal, a head-to-head comparison between **CAMeL Tools Lemmatization** and **ISRI Stemming**, 7 classical vectorization/embedding methods paired with SVMs, and fine-tuned **AraBERTv02-Twitter**.
- **Interactive Gradio Arena (`app.py`)** — An Arabic-first UI featuring single-claim arena analysis across all 8 models, batch CSV/text evaluation, live **on-the-fly retraining**, model status monitoring, and one-click reset to notebook defaults.
- **Secured FastAPI Backend (`main.py`)** — Production REST API with `X-API-Key` authentication, Arabic text validation, single-model & 8-model arena endpoints, background SVM training, and automatic artifact syncing from Hugging Face Hub.

---

## Features

| Feature | Detail |
|---|---|
| ⚔️ **8-Model Arena** | Compares BoW, TF-IDF, Word2Vec (Skip-gram & CBOW), Doc2Vec (DM & DBOW), FastText, and AraBERT simultaneously |
| 🧹 **Shared Preprocessing Cache** | Cleans and stems Arabic text **once** per request and reuses the result across all 7 classical models |
| ⚡ **Single-Model Fast Routes** | Dedicated `/predict/{method}` and `/predict-batch/{method}` endpoints when only one model is needed |
| 🔁 **On-the-Fly Training & Reset** | Retrain any of the 8 models live via UI or API on custom data, or reset back to `notebook_default` |
| 🛡️ **Arabic Input Validation** | Enforces ≥ 60% Arabic characters and 3–300 words per text before inference or training |
| 🤗 **Zero-Setup Artifact Sync** | Automatically downloads all pretrained vectorizers, embeddings, SVMs, and AraBERT weights from `Eyadzz/Viveka` on startup |
| 🔐 **API Key Security** | All FastAPI endpoints are protected via `X-API-Key` header verification with CORS enabled |

---

## Dataset & Exploratory Data Analysis

Viveka is trained on the **[Arabic Fake News Dataset](https://huggingface.co/datasets/HeshamHaroon/Arabic_fake_news_dataset)** (Hesham Haroon, 2023), collected from the Egyptian fact-checking platform **متصدقش (Matsda2sh)**.

### Dataset Preparation
- Raw records contain `link`, `fakes` (list of false claims), and `trues` (list of verified facts/corrections).
- Exploding `fakes` (`label = 1`) and `trues` (`label = 0`) and concatenating them produced **6,267 rows**.
- Dropping `139` null texts yielded **6,128 clean samples** with a balanced class distribution:
  - **True (`0`)**: `50.98%`
  - **Fake (`1`)**: `49.02%`
- Split **80% / 20%** stratified (`random_state=42`): **4,902 training** samples and **1,226 test** samples.

### Data Leakage Discovery & Fix
EDA uncovered severe label-leaking formatting artifacts from the source platform:

| Pattern | Presence in Fake (`1`) | Presence in True (`0`) |
|---|---|---|
| `الإدعاء` | **99.67%** | 0.99% |
| Numbers (`\d`) | 40.01% | 84.38% |
| Newlines (`\n`) | 99.57% | 89.88% |

To prevent models from memorizing dataset boilerplate instead of genuine linguistic cues, the regex `r'الإدعاء|الكلام|غير صحيح'` is stripped from all texts prior to training and inference.

---

## Text Preprocessing Pipelines

Two preprocessing strategies were built and benchmarked in [`notebook.ipynb`](./SRC/notebook/notebook.ipynb):

1. **Common Cleaning (Applied to all models)**
   - Remove leakage phrases (`الإدعاء|الكلام|غير صحيح`)
   - Strip non-Arabic characters, emojis, and punctuation (`[^\u0600-\u06FF0-9\s]`)
   - Collapse whitespace and newlines (`\s+` → single space)
   - Remove NLTK Arabic stopwords + dialectal additions (`{'ده', 'دي', 'كده', 'اللي', 'ان', 'او'}`)
   - Normalize character elongation (`(.)\1{2,}` → single character)
   - Tokenize with `nltk.tokenize.word_tokenize`

2. **Morphological Reduction (Quality vs. Production Trade-off)**
   - **Quality Pipeline (Lemmatization)** — Uses **CAMeL Tools** (`calima-egy-r13` Egyptian Arabic morphological analyzer + `dediac_ar`). Achieves slightly higher F1 (+0.41% to +2.48%), at the cost of a 67.3 MB morphology database and slower per-request analysis.
   - **Production Pipeline (ISRI Stemming — Deployed)** — Uses NLTK's `ISRIStemmer` wrapped in a custom scikit-learn `ArabicTextProcessor` (`BaseEstimator`, `TransformerMixin`). Requires no external database and processes text in **~5.3 ms** (single) / **~2.2 ms** (4-text batch).

3. **AraBERT Input**
   - Uses cleaned raw text (`text_raw`) **without** stopword removal or stemming, preserving full syntactic context for `aubmindlab/bert-base-arabertv02-twitter` (`max_length=128`).

---

## Models & Feature Engineering

### 7 Classical Pipelines (Vectorization / Embeddings + SVM)
All classical models use `sklearn.svm.SVC(random_state=42, probability=True)`:

| Method | Feature Extractor | Key Hyperparameters | SVM Kernel & Params |
|---|---|---|---|
| `bow` | `CountVectorizer` | `max_df=0.9, min_df=2, ngram_range=(1,2), max_features=5000` | `linear`, `C=1.0` |
| `tfidf` | `TfidfVectorizer` | `max_df=0.9, min_df=2, ngram_range=(1,2), max_features=5000` | `rbf`, `C=0.98, gamma=0.15` |
| `skip_gram` | Gensim `Word2Vec` (`sg=1`) | `vector_size=200, window=5, min_count=2, epochs=20, negative=10` | `rbf`, `C=0.98, gamma=0.15` |
| `word2vec` | Gensim `Word2Vec` CBOW (`sg=0`) | `vector_size=200, window=5, min_count=2, epochs=20, negative=10` | `rbf`, `C=0.98, gamma=0.15` |
| `dm` | Gensim `Doc2Vec` (`dm=1`) | `vector_size=200, window=5, min_count=10, epochs=20` | `rbf`, `C=0.98, gamma=0.15` |
| `dbow` | Gensim `Doc2Vec` (`dm=0, dbow_words=0`) | `vector_size=200, window=5, min_count=10, epochs=20` | `rbf`, `C=0.98, gamma=0.15` |
| `fasttext` | Gensim `FastText` (`sg=1`) | `vector_size=200, window=5, min_count=2, epochs=20` | `rbf`, `C=0.98, gamma=0.15` |

> **Note on GloVe:** GloVe was evaluated and excluded because `glove_python_binary` is unsupported on modern Python versions and `spaCy` does not provide an official Arabic model with pretrained vectors.

### Transformer Pipeline (AraBERT)
- **Base Checkpoint:** `aubmindlab/bert-base-arabertv02-twitter` (`num_labels=2`)
- **Training Config:** `epochs=5`, `batch_size=16`, `max_length=128`, `load_best_model_at_end=True`, `metric_for_best_model='f1_macro'`
- **Best Checkpoint:** Epoch 2 (`Train Loss: 0.0394`, `Val Loss: 0.0516`)

---

## Benchmark Results

### Classification Performance (Test Set — 1,226 Samples)

| Model | Pipeline | Train Acc (%) | Test Acc (%) | Test F1 Macro (%) |
|---|---|---:|---:|---:|
| **AraBERTv02-Twitter** | Cleaned Raw Text | — | **98.94%** | **98.94%** |
| **Doc2Vec DBOW + SVM** | Quality (Lemmatization) | 98.61% | 95.84% | 95.84% |
| **Doc2Vec DBOW + SVM** | Production (ISRI Stemming) | 98.53% | **95.27%** | **95.27%** |
| **TF-IDF + SVM** | Quality (Lemmatization) | 97.37% | 95.27% | 95.26% |
| **TF-IDF + SVM** | Production (ISRI Stemming) | 97.12% | 94.86% | 94.85% |
| **Word2Vec CBOW + SVM** | Quality (Lemmatization) | 98.23% | 95.02% | 95.02% |
| **Word2Vec CBOW + SVM** | Production (ISRI Stemming) | 97.92% | 93.39% | 93.39% |
| **FastText + SVM** | Quality (Lemmatization) | 94.51% | 92.90% | 92.87% |
| **FastText + SVM** | Production (ISRI Stemming) | 92.53% | 90.46% | 90.39% |
| **Word2Vec Skip-gram + SVM** | Quality (Lemmatization) | 94.76% | 92.41% | 92.38% |
| **Word2Vec Skip-gram + SVM** | Production (ISRI Stemming) | 92.90% | 91.19% | 91.14% |
| **Bag of Words + SVM** | Quality (Lemmatization) | 99.69% | 91.60% | 91.59% |
| **Bag of Words + SVM** | Production (ISRI Stemming) | 99.67% | 89.15% | 89.15% |
| **Doc2Vec DM + SVM** | Quality (Lemmatization) | 95.96% | 89.15% | 89.15% |
| **Doc2Vec DM + SVM** | Production (ISRI Stemming) | 97.80% | 88.25% | 88.22% |

### Production Inference Latency (ISRI Stemming)

Measured in [`notebook.ipynb`](./SRC/notebook/notebook.ipynb) (preprocessing shared once across all 7 classical models):

| Stage / Model | Single Text (s) | 4-Text Batch (s) |
|---|---:|---:|
| Preprocessing + ISRI Stemming | `0.0053s` | `0.0022s` |
| `bow` | `0.0188s` | `0.0266s` |
| `tfidf` | `0.0588s` | `0.1106s` |
| `skip_gram` | `0.0058s` | `0.0039s` |
| `word2vec` | `0.0055s` | `0.0039s` |
| `dm` | `0.0078s` | `0.0116s` |
| `dbow` | `0.0105s` | `0.0078s` |
| `fasttext` | `0.0058s` | `0.0039s` |
| `arabert` | `1.0437s` | `0.0988s` |
| **Total (All 8 Models)** | **`1.1619s`** | **`0.2693s`** (`0.0673s`/text) |

---

## Project Structure

```text
.
├── app.py                              # Gradio UI control room (4 Arabic tabs + ZeroGPU support)
├── main.py                             # FastAPI backend (routes, X-API-Key auth, CORS)
├── requirements.txt                    # Pinned Python dependencies
├── .env.example                        # Environment variable template
├── logo.png                            # Viveka original brand logo
├── logo_circle.png                     # Circular glowing logo for README
└── SRC/
    ├── notebook/
    │   └── notebook.ipynb              # Full EDA, preprocessing, training, & benchmarking notebook
    ├── controlers/
    │   ├── ClassicalTrainer.py         # Manages 7 classical feature extractors + SVMs + background training
    │   └── BertTrainer.py              # Manages AraBERT inference (ZeroGPU) & 1-epoch CPU fine-tuning
    ├── helpers/
    │   ├── config.py                   # Paths, method lists, env config, BERT checkpoint
    │   └── download_models.py          # Auto-downloads artifacts from Eyadzz/Viveka on HF Hub
    ├── models/
    │   ├── request.py                  # Pydantic request schemas (TrainingData, TestingData, QueryText, ResetRequest)
    │   └── response.py                 # Pydantic response schemas (ArenaPrediction, ArenaStatus, MethodPrediction...)
    └── processors/
        ├── text_processor.py           # ArabicTextProcessor (regex cleaning, stopwords, ISRIStemmer)
        └── validators.py               # Arabic-only (>=60%) & word-count (3–300) constraints
```

---

## Installation & Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/Viveka.git
cd Viveka
```

### 2. Create a virtual environment & install dependencies

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install gradio              # Required to run app.py locally
```

### 3. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env`:

```env
APP_NAME="Viveka"
VERSION="1.0.0"
SECRET_KEY_TOKEN="your-strong-secret-key"
```

> **Note:** On first run, `download_models_if_needed()` automatically downloads all pretrained classical models, vectorizers, embeddings, and AraBERT weights from [`Eyadzz/Viveka`](https://huggingface.co/Eyadzz/Viveka) into `SRC/assets/storage/`.

---

## Running the Services

### Gradio Control Room (UI)

```bash
python app.py
```

The Gradio interface includes 4 interactive tabs:
1. **تحليل خبر** — Single news claim classification across all 8 models with consensus verdict and per-model confidence & latency.
2. **تحليل مجموعة** — Batch classification via multi-line text or CSV upload (up to `50` items per batch) with downloadable results.
3. **تدريب مباشر (On-the-Fly)** — Retrain any individual model live from custom text/CSV pairs, or reset one/all models back to the notebook baseline.
4. **حالة النماذج** — Inspect live readiness, classes, source (`notebook_default` vs `on_the_fly`), and evaluation metrics for all 8 models.

### FastAPI REST API

```bash
uvicorn main:app --reload
```

- **API Base:** `http://127.0.0.1:8000`
- **Swagger UI:** `http://127.0.0.1:8000/docs`

---

## API Reference

All endpoints require the `X-API-Key` header matching `SECRET_KEY_TOKEN`.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Health check returning `App_Name` and `Version` |
| `GET` | `/status` | Live status, source, classes, and evaluation metrics for all 8 models |
| `POST` | `/predict` | Classify a single Arabic text across all 8 models + timings |
| `POST` | `/predict/{method}` | Fast single-text prediction using one specific model |
| `POST` | `/predict-batch` | Classify a list of Arabic texts across all 8 models |
| `POST` | `/predict-batch/{method}` | Fast batch prediction using one specific model |
| `POST` | `/train` | On-the-fly training (`arabert` runs synchronously; classical SVMs train in a background thread) |
| `POST` | `/use-default-model` | Reset a specific `method` (or `"all"`) back to the notebook-trained default |

Supported `method` values: `bow`, `tfidf`, `skip_gram`, `word2vec`, `dm`, `dbow`, `fasttext`, `arabert`.

### Example Request (`POST /predict`)

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-strong-secret-key" \
  -d '{"text": "عاجل: شرب الماء الساخن مع الليمون يقضي نهائياً على جميع الفيروسات في ساعتين"}'
```

### Input Validation Rules
Every text sent to `/predict*` or `/train` is validated by `validators.py`:
- Must not be empty.
- Must contain **3 to 300 words**.
- At least **60%** of alphabetic characters must be Arabic (`\u0600-\u06FF`).
- Violations return `HTTP 422` with a descriptive Arabic error message.

---

<div align="center">
<sub>Viveka · Built with FastAPI, Gradio, AraBERTv02, scikit-learn &amp; Gensim · Hosted on <a href="https://huggingface.co/spaces/Eyadzz/Viveka">Hugging Face Spaces</a></sub>
</div>
