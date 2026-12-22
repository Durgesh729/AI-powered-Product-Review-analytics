<div align="center"><img width="100%" src="https://capsule-render.vercel.app/api?type=venom&height=240&text=REVIEW%20INTELLIGENCE&fontSize=42&fontColor=ffffff&color=0:090979,50:2457C5,100:00D4FF&stroke=00D4FF&strokeWidth=1&animation=twinkling&desc=AI-powered%20Product%20Review%20Analytics&descAlignY=70&descSize=17" /><a href="#">
  <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=19&duration=2600&pause=900&color=00D4FF&center=true&vCenter=true&width=850&height=55&lines=Turn+thousands+of+reviews+into+clear+insights.;Discover+what+customers+love+and+what+needs+work.;Ask+questions.+Find+evidence.+Make+better+decisions.;NLP+%7C+Machine+Learning+%7C+RAG+%7C+Generative+AI" alt="Animated project tagline" />
</a>

# AI-Powered Product Review Analytics & Intelligent Insights System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![Frontend](https://img.shields.io/badge/UI-HTML5%20%2F%20CSS3%20%2F%20Vanilla%20JS-E34F26.svg)](https://developer.mozilla.org/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-F7931E.svg)](https://scikit-learn.org/)
[![Transformers](https://img.shields.io/badge/NLP-HuggingFace%20Transformers-FFD21E.svg)](https://huggingface.co/)

An end-to-end **NLP, Generative AI, and RAG** analytics system that transforms raw e-commerce customer review CSV datasets into sentiment intelligence, aspect-level diagnostics, complaint clusters, evidence-grounded executive reports, and interactive review Q&A.

---

## 1. Project Overview

Originally developed as a Multi-Domain Product Feedback Sentiment Classifier (FastAPI + HTML5/CSS3/Vanilla JS + TF-IDF + Logistic Regression trained across 31 Amazon product categories), this project has been upgraded into a modular **AI-Powered Product Review Analytics & Intelligent Insights System**. It preserves the **FastAPI + HTML5 + CSS3 + Vanilla JS** technology stack while delivering a two-stage user flow: a dark aurora-styled **ReviewPulse Landing Page** that transitions smoothly into a streamlined **6-Tab Analytics Workspace** featuring CSV ingestion, multi-model sentiment classification, Aspect-Based Sentiment Analysis (ABSA), NMF complaint/topic extraction, an 8-section Generative AI executive report, and a hybrid-retrieval RAG chatbot.

---

## 2. Problem Statement

E-commerce teams and product analysts receive thousands of unstructured reviews spanning hardware quality, battery endurance, delivery, packaging, and customer support. Coarse star ratings or single-label sentiment classifiers hide *which specific product features* succeed or fail, fail to surface emerging complaint clusters, and cannot answer natural-language product questions grounded strictly in real customer evidence without hallucinating.

---

## 3. Objectives

- Guide users from a clean **Landing Page** directly into an interactive analytics workflow with minimal UI clutter and responsive hover/motion feedback.
- Ingest product review CSV files (built-in samples or custom uploads) with automatic column detection, deduplication, and preprocessing audit logs.
- Classify sentiment (**Positive**, **Negative**, **Neutral**) using an out-of-domain verification gate, calibrated classical ML (`predict_proba`), lexicon baselines, hybrid fusion, and optional local neural embeddings without misrepresenting heuristic scores as probabilities.
- Extract granular and canonical **Aspect-Based Sentiment** across 10 key product dimensions.
- Discover recurring **Customer Complaints** and latent topics using taxonomy extraction, n-grams, and Non-negative Matrix Factorization (NMF).
- Generate strictly grounded **8-Section Executive AI Reports** and **RAG Chatbot Answers** backed by verbatim `[REV-xxxxx]` citations, with transparent local NLP fallbacks when no external LLM API key is set.

---

## 4. Features

| Area | Capabilities |
|---|---|
| **Landing Page & Workspace Flow** | Dark aurora **ReviewPulse** landing page (`Home`, `Preview`, `Capabilities`, `Get Started`) with an interactive floating dashboard preview that transitions smoothly into the 6-tab analytics studio and auto-loads sample analytics. |
| **Data Ingestion & Preprocessing** | Sample dataset picker or CSV upload, sample row limit selector, automatic column detection, NaN removal, normalized deduplication, context-preserving text cleaning, date/rating normalization, dataset stats, and collapsible preprocessing audit log. |
| **Multi-Model Sentiment Analysis** | Domain validation gate, Multi-Domain TF-IDF (1–3 n-gram) + Logistic Regression (`predict_proba`), VADER/Lexicon baseline (compound polarity score), calibrated ML + Lexicon hybrid verdict, `all-MiniLM-L6-v2` neural support on single-review inspection, temporal flow chart, and rating-aligned review table. |
| **Aspect-Based Sentiment (ABSA)** | Clause-level parsing across 10 canonical aspects (`Product quality`, `Price/value`, `Battery`, `Design`, `Performance`, `Delivery`, `Customer service`, `Durability`, `Connectivity`, `Packaging`) + granular sub-aspects + live single-review ABSA extractor. |
| **Complaint & Topic Extraction** | Complaint phrase taxonomy, priority/severity scoring (`High`, `Medium`, `Low`), critical n-grams, and TF-IDF + NMF topic clustering. |
| **Generative AI Summarization** | Single unified **8-Section Executive Report** (`Executive Summary`, `Overall Customer Sentiment`, `Customer Appreciation and Product Strengths`, `Customer Dissatisfaction and Product Weaknesses`, `Recurring Customer Complaints`, `Aspect-Based Analysis`, `Business Recommendations`, `Final Conclusion`) with standalone HTML export. |
| **RAG Review Chatbot** | Word-window review chunking, dense embeddings (`all-MiniLM-L6-v2` or TF-IDF/SVD fallback), FAISS / NumPy cosine vector store, hybrid dense + lexical retrieval, relevance threshold guardrail, and separated answer + collapsible verbatim `[REV-xxxxx]` evidence cards. |
| **Web Interface & API** | Decoupled landing page + 6-tab **HTML5/CSS3/Vanilla JS Analytics Dashboard** served over **FastAPI REST API** (`app/main.py`, `app/templates/index.html`, `app/static/`) with preserved `/api/predict/single` and `/api/predict/batch` endpoints. |

---

## 5. Tech Stack

- **Language & Core Data**: Python 3.10+, Pandas, NumPy, Joblib
- **Traditional & Statistical NLP**: NLTK, Scikit-Learn (`TfidfVectorizer`, `LogisticRegression`, `MultinomialNB`, `NMF`), Regex Valence/Negation Lexicon
- **Deep Learning & Embeddings**: PyTorch, HuggingFace Transformers (`sentence-transformers/all-MiniLM-L6-v2` on CPU, with automatic TF-IDF/SVD dense fallback if `transformers` is absent)
- **Vector Retrieval**: FAISS (`IndexFlatIP`, optional) / NumPy Exact L2-Normalized Cosine Index + TF-IDF Hybrid Scoring
- **Generative AI Providers**: Provider-agnostic REST client (`requests`) supporting **Google Gemini**, **Groq**, **OpenAI-compatible APIs**, **Local Ollama**, and **Local Extractive NLP Fallback**
- **Backend & Frontend UI**: FastAPI, Uvicorn, HTML5, CSS3 (Dark Glassmorphism, Aurora Gradient Orbs, Keyframe & Hover Animations), Vanilla JavaScript, Zero-Dependency SVG/CSS Charts, Matplotlib & Seaborn (for offline training/report artifacts)
- **Testing & Config**: Pytest, `python-dotenv`, FastAPI `TestClient`

---

## 6. Architecture

```mermaid
flowchart TD
    L["ReviewPulse Landing Page<br/>(Hero + Interactive Preview)"] -->|"Enter Studio"| A["Sample Selector / CSV Upload<br/>(src/data_ingestion.py)"]
    A --> B["Domain Validation & Multi-Model Sentiment<br/>(src/domain_validation.py, src/prediction.py, src/sentiment_engine.py)"]
    A --> C["Clause-Level ABSA<br/>(src/aspect_analysis.py)"]
    A --> D["Complaint & NMF Topic Extraction<br/>(src/complaint_extraction.py)"]
    A --> E["Chunking + Embeddings + Vector Store<br/>(src/embeddings.py, src/vector_store.py)"]

    B & C & D --> F["8-Section Executive Report<br/>(prompts/summary_prompt_v3_evidence.txt, src/summarization.py, src/llm_client.py)"]
    E --> G["Hybrid RAG Chatbot + Grounding Guardrail<br/>(src/rag_pipeline.py)"]

    B & C & D & F & G --> H["FastAPI REST Backend (app/main.py)<br/>& 6-Tab Dark Analytics Dashboard"]
```

### Project Directory Layout

```text
AI-powered-Product-Review-analytics/
├── .env.example                     # Environment variable template (no hardcoded secrets)
├── requirements.txt
├── README.md
├── amazon_reviews.csv               # Built-in 4,915-row dated Amazon product review sample
│
├── app/
│   ├── main.py                      # FastAPI REST API serving landing/dashboard UI & inference endpoints
│   ├── session_store.py             # Thread-safe workspace state & JSON-safe Pandas serialization
│   ├── templates/index.html         # Landing page + 6-tab responsive HTML5 analytics workspace
│   └── static/
│       ├── styles.css               # Dark NovaPulse glassmorphic theme, aurora waves & hover animations
│       └── app.js                   # Landing-to-workspace flow, API client, dark SVG charts & UI logic
│
├── src/
│   ├── data_ingestion.py            # CSV loading, column detection, deduplication, audit log
│   ├── preprocessing.py             # Negation-preserving tokenization, stopword filter, lemmatization
│   ├── domain_validation.py         # Product-feedback scope gate (filters health/weather/trivia)
│   ├── prediction.py                # SentimentPredictor (aligned raw vs lemmatized feature modes)
│   ├── sentiment_engine.py          # Multi-model sentiment (LogReg, Lexicon, Hybrid, MiniLM) & trends
│   ├── aspect_analysis.py           # 10-aspect ABSA with clause splitting + optional LLM ABSA
│   ├── complaint_extraction.py      # Complaint taxonomy, priority scoring, critical n-grams, NMF topics
│   ├── embeddings.py                # Local all-MiniLM-L6-v2 embedder + TF-IDF/SVD dense fallback
│   ├── vector_store.py              # FAISS IndexFlatIP / NumPy cosine store with persistence
│   ├── rag_pipeline.py              # Hybrid retrieval, relevance threshold guardrail, grounded Q&A
│   ├── llm_client.py                # Gemini / Groq / OpenAI / Ollama REST client + fallback
│   ├── summarization.py             # 8-section grounded executive insight generator
│   ├── evaluation.py                # Offline supervised model benchmarking & confusion matrices
│   ├── genai_evaluation.py          # GenAI rubric checks & optional LLM judge
│   ├── prompt_experiments.py        # Offline prompt strategy comparison module
│   └── ...                          # Original multi-domain training & audit scripts (preserved)
│
├── prompts/                         # Prompt templates (summary v1–v3, role, few-shot, RAG, ABSA, judge)
├── utils/
│   ├── config.py
│   └── helpers.py
├── data/                            # Cleaned corpora & unseen/holdout benchmarks
├── models/                          # Serialized multi-domain & legacy sklearn artifacts
├── reports/                         # Pre-computed multi-domain audit & evaluation reports
└── tests/                           # Pytest verification suite
```

---

## 7. Installation Instructions

```bash
# 1. Clone or open the repository
cd "AI-powered-Product-Review-analytics"

# 2. (Recommended) Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 8. Environment Configuration

All API keys are optional. Without any key, the system runs fully locally using pre-trained Scikit-Learn models, built-in lexicon baselines, local embeddings (with automatic TF-IDF/SVD fallback when `transformers` is omitted), and clearly labeled deterministic extractive NLP fallbacks.

```bash
copy .env.example .env   # Windows (or `cp .env.example .env` on Linux/macOS)
```

Supported variables in `.env`:
- `LLM_PROVIDER`: `auto | gemini | groq | openai | ollama | fallback`
- `GEMINI_API_KEY`, `GEMINI_MODEL` (default `gemini-2.0-flash`)
- `GROQ_API_KEY`, `GROQ_MODEL` (default `llama-3.1-8b-instant`)
- `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL`
- `OLLAMA_BASE_URL`, `OLLAMA_MODEL`

Never commit `.env` or hardcode secrets in source files.

---

## 9. How to Run the Project

### Option A: Launch the Landing Page, 6-Tab Analytics Dashboard & FastAPI Server

```bash
python app/main.py
# Or: uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser. Interactive Swagger API docs are also available at **http://127.0.0.1:8000/docs**.

Key REST endpoints:
- Core & Preserved Inference: `GET /`, `GET /api/health`, `POST /api/predict/single`, `POST /api/predict/batch`, `GET /api/download/{filename}`
- Analytics Dashboard APIs: `GET /api/datasets/samples`, `POST /api/dataset/inspect`, `POST /api/dataset/analyze`, `POST /api/absa/single`, `POST /api/insights/summarize`, `POST /api/insights/judge`, `POST /api/rag/warmup`, `POST /api/rag/ask`

### Option B: Run Automated Tests & Parity Verification

```bash
python -m pytest -v
python -u -m src.api_verification
```

### Option C: Re-run Multi-Domain Training & Audit Pipeline (Optional, uses `train.csv`)

```bash
python src/run_pipeline.py
```

---

## 10. Dataset Format

The ingestion engine automatically detects common column names:

- **Required**: Review text column (`review_body`, `reviewText`, `review_text`, `text`, `review`, `comment`, `feedback`).
- **Optional metadata**:
  - Title/Summary (`review_title`, `summary`, `title`)
  - Star rating (`stars`, `overall`, `rating`, `score`)
  - Product / ID (`product_name`, `product_id`, `asin`)
  - Category / Domain (`product_category`, `category`, `domain`)
  - Date (`reviewTime`, `review_date`, `date`, `unixReviewTime`)
  - Explicit Sentiment Label (`sentiment`, `expected_sentiment`, `label`)

Included sample datasets: `amazon_reviews.csv` (4,915 dated SanDisk reviews), `data/unseen_multidomain_test.csv` (136 labeled multi-domain benchmark reviews), `data/holdout_test.csv` (20 sanity examples), and `data/augmented_reviews.csv`.

---

## 11. Dashboard Pages (User Flow & UI Guide)

Open **http://127.0.0.1:8000** to follow the two-stage flow:

- **Landing Page (`ReviewPulse`)**: Minimal dark aurora hero, interactive glowing dashboard preview, and 3 capability cards. Clicking **Get Started**, **Start Analyzing**, or the preview enters the live workspace and runs initial dataset analysis automatically.
- **Analytics Workspace (6 Sidebar Tabs)**:
  1. **Overview**: KPI cards (Total Reviews, Average Rating, Positive/Negative/Neutral %), Top Product Aspects, Top Complaints, and collapsible Preprocessing Audit Log.
  2. **Sentiment Analysis**: Sentiment distribution SVG chart, Sentiment by Star Rating, Sentiment Flow Over Time area chart, Single Review Inspector, and filterable Review Sentiment Table.
  3. **Aspect Analysis**: 10-aspect stacked sentiment breakdown, Most Appreciated vs Most Criticized features, Aspect Statistics table, and Live Aspect Extractor.
  4. **Customer Complaints**: Priority-ranked complaint bars and recurring complaint summary table.
  5. **AI Insights**: Unified **8-section** evidence-grounded Executive Report with standalone HTML report download (`Download Report`).
  6. **Ask Your Reviews**: Hybrid-retrieval RAG chatbot displaying generated answers separately from collapsible verbatim `[REV-xxxxx]` supporting review cards and similarity scores.

*(Add PNG captures of your browser session into `outputs/screenshots/` if presenting on GitHub.)*

---

## 12. AI/ML Methodology (Component Breakdown)

| Component | Paradigm Used | Implementation Details |
|---|---|---|
| Domain Validation & Text Cleaning | **Traditional NLP** | Regex patterns, HTML/URL stripping, contraction expansion, negation-preserving stopwords (`src/domain_validation.py`, `src/preprocessing.py`). |
| Lexicon Baseline | **Traditional NLP** | VADER / built-in valence lexicon with negation window & contrastive conjunction (`but`) weighting (`LexiconSentimentAnalyzer`). |
| Primary Multi-Domain Sentiment | **Supervised Classical ML** | `TfidfVectorizer(ngram_range=(1,3), min_df=2, max_features=50000)` + `LogisticRegression(class_weight='balanced')` trained on 169,455 train+val rows (`src/model_training.py`, `src/prediction.py`). |
| Aspect Sentiment (ABSA) | **Traditional NLP + Optional LLM** | Contrastive clause splitting + 10-aspect / sub-aspect lexicons + clause polarity cues, with optional LLM JSON extraction (`src/aspect_analysis.py`). |
| Complaint & Topic Modeling | **Traditional NLP + Unsupervised ML** | Regex complaint taxonomy + TF-IDF n-grams + Non-negative Matrix Factorization (`NMF`) (`src/complaint_extraction.py`). |
| Neural Embeddings & Fallback | **Transformers / Fallback** | Local `sentence-transformers/all-MiniLM-L6-v2` (384-d mean-pooled L2-normalized embeddings via PyTorch/Transformers) with automatic TF-IDF/SVD dense fallback (`src/embeddings.py`, `src/sentiment_engine.py`). |
| RAG Chatbot | **RAG + Vector DB + LLM / Fallback** | Overlapping word chunks -> dense embeddings -> FAISS / NumPy cosine store -> Hybrid retrieval (75% dense + 25% TF-IDF) -> threshold check -> Gemini/Groq/OpenAI/Ollama or grounded extractive fallback (`src/rag_pipeline.py`). |
| Executive Summarization | **Generative AI + Prompt Engineering** | Evidence-grounded `v3_evidence` template (`prompts/summary_prompt_v3_evidence.txt`) producing an 8-section report with deterministic local fallback (`src/summarization.py`). |

---

## 13. Model Evaluation Methodology

### Multi-Domain Sentiment Model (Held-Out Test Split — `reports/MULTI_DOMAIN_MODEL_EVALUATION.txt`)
- Evaluated on **29,904 unseen test reviews** partitioned by `product_id` (verified **0% product overlap** across Train/Val/Test):
  - **Accuracy**: `76.69%`
  - **Macro Precision / Recall / F1**: `0.7350` / `0.7389` / `0.7343` *(vs Legacy Model B Macro F1 `0.5657`)*
  - **Per-Class F1**: Negative `0.8081`, Neutral `0.5338` *(13x gain over `0.0408`)*, Positive `0.8610`
- Evaluated on the **135-example 0%-overlap multi-domain manual benchmark** (`data/unseen_multidomain_test.csv`): `68.15%` Accuracy, `0.6372` Macro F1.

### Programmatic & GenAI Evaluation Modules (`pytest` Verified)
- **Supervised Model Evaluation (`src/evaluation.py`)**: Refuses to fabricate metrics if ground-truth labels are absent; distinguishes star-rating-derived proxy labels from explicit human annotations.
- **GenAI Evaluation (`src/genai_evaluation.py`)**: Scores outputs on a 1–5 scale across Relevance, Factual Consistency, Evidence Coverage, Hallucination Risk, Completeness, and Answer Quality using deterministic citation/number verification and optional LLM-as-a-Judge (`POST /api/insights/judge`, explicitly marked *NOT Ground Truth*).

---

## 14. Limitations

1. **Star-Rating Proxy Noise**: Mapping 3-star ratings to Neutral introduces natural ambiguity when reviews express mixed praise and complaints.
2. **Bag-of-N-Grams Boundaries**: Static TF-IDF classifiers struggle with sarcasm, subtle double negatives, or long-range discourse compared to fine-tuned cross-encoders.
3. **Rule-Based ABSA Scope**: Clause-based ABSA relies on curated domain lexicons; implicit product mentions without keywords require an external LLM for open-vocabulary recall.
4. **LLM Availability & Latency**: External LLM features depend on user-supplied API keys or a running Ollama instance; offline environments rely on the transparent extractive NLP fallback.
5. **RAG Index Cap**: Default interactive indexing caps at 800 stratified reviews in `app/main.py` to preserve responsive CPU latency on large CSV uploads.

---

## 15. Future Improvements

- Fine-tune a lightweight DeBERTa/DistilBERT sequence classifier on the 199k multi-domain dataset for higher Neutral-class F1.
- Add persistent ChromaDB / Qdrant vector collections for multi-product cross-session comparison.
- Add human-annotated gold evaluation sets for ABSA spans and RAG faithfulness benchmarks (RAGAS-style ground-truth triplets).
- Containerize the FastAPI + HTML5/CSS3/JS application via Docker for one-command cloud deployment.
