# 📄 SmartDoc — AI-Powered Document Analyzer

> Classify, analyze, and semantically search documents using a three-layer ML pipeline: traditional ML, semantic embeddings, and LLM-powered insight extraction.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green.svg)](https://fastapi.tiangolo.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-orange.svg)](https://scikit-learn.org/)
[![sentence-transformers](https://img.shields.io/badge/sentence--transformers-2.7-purple.svg)](https://www.sbert.net/)

---

## 🎯 What It Does

SmartDoc takes any document (resume, news article, legal text, email, research paper) and:

1. **Classifies** it into one of 7 categories using TF-IDF + LinearSVC
2. **Extracts insights** using an LLM (Claude or GPT-4o-mini) with structured prompt engineering
3. **Enables semantic search** — find documents by meaning, not just keywords

---

## 🛠️ Tech Stack

| Layer | Technology | Why |
|---|---|---|
| Backend API | FastAPI | Async, auto-generates /docs, production-ready |
| ML Classifier | scikit-learn (TF-IDF + LinearSVC) | Fast, interpretable, great for text |
| Semantic Search | sentence-transformers + FAISS | Meaning-aware similarity, runs on CPU |
| LLM Analysis | Anthropic Claude / OpenAI GPT-4o-mini | Structured insight extraction via prompt engineering |
| Frontend | Streamlit | Python-native UI, easy to demo |
| Storage | FAISS index + SQLite | Lightweight, no external database needed |

---

## 🚀 Quick Start

### 1. Clone and set up the environment

```bash
git clone https://github.com/yourusername/smartdoc.git
cd smartdoc

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Configure your API key

```bash
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY or OPENAI_API_KEY
```

### 3. Train the classifier

```bash
python scripts/train_classifier.py
```

This downloads the BBC News dataset (~2,200 articles) and trains the classifier. Takes ~30 seconds.

### 4. Start the API

```bash
uvicorn api.main:app --reload --port 8000
# API docs: http://localhost:8000/docs
```

### 5. Start the frontend

```bash
streamlit run frontend/app.py
# UI: http://localhost:8501
```

---

## 📁 Project Structure

```
smartdoc/
├── api/                    # FastAPI backend
│   ├── main.py             # App factory, lifespan, middleware
│   ├── models.py           # Pydantic request/response schemas
│   └── routes/
│       ├── classify.py     # POST /classify/text, /classify/file
│       ├── analyze.py      # POST /analyze/document
│       └── search.py       # POST /search/similar
├── ml/                     # Machine learning modules
│   ├── preprocessor.py     # Text cleaning pipeline
│   ├── classifier.py       # TF-IDF + LinearSVC classifier
│   ├── embeddings.py       # sentence-transformers + FAISS vector store
│   └── llm_analyzer.py     # Prompt engineering + LLM integration
├── frontend/
│   └── app.py              # Streamlit UI
├── scripts/
│   └── train_classifier.py # Training script
├── tests/
│   ├── test_classifier.py  # ML unit tests
│   └── test_api.py         # API integration tests
├── config/
│   └── settings.py         # Centralised pydantic-settings config
├── data/
│   ├── models/             # Saved .pkl and .faiss files
│   └── processed/          # Cleaned datasets
├── notebooks/              # EDA and training notebooks
├── .env.example
├── requirements.txt
└── Makefile
```

---

## 🧠 ML Architecture

### 1. Document Classification (TF-IDF + SVM)

**TF-IDF** converts text to numerical features by weighting words by how distinctive they are to a document vs. the whole corpus. **LinearSVC** finds the optimal hyperplane to separate categories in this feature space.

Why not a neural classifier? For small datasets (<50k docs), TF-IDF+SVM is often more accurate than fine-tuning a transformer, and 100× faster to train. It's also fully explainable — you can inspect which words contributed most to each prediction.

**Categories:** `resume` · `news_article` · `legal_document` · `scientific_paper` · `email` · `blog_post` · `financial_report`

### 2. Semantic Embeddings (sentence-transformers)

`all-MiniLM-L6-v2` maps text to 384-dimensional vectors where semantic similarity corresponds to geometric proximity. Unlike TF-IDF, this understands that "software developer" and "programmer" are related.

Embeddings are stored in a **FAISS flat index** for sub-millisecond similarity search.

### 3. LLM Analysis (Prompt Engineering)

The system prompt + few-shot example constrain the LLM to return structured JSON, enabling reliable downstream parsing. Key techniques:
- **System prompt** sets the role and output schema
- **Few-shot example** shows the model exactly what output format is wanted
- **Low temperature (0.2)** ensures deterministic, parseable JSON
- **Graceful fallback** — if no LLM API is configured, the app still works

---

## 🔌 API Reference

Start the server and visit **`http://localhost:8000/docs`** for the full interactive API documentation.

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Check API and model status |
| `/classify/text` | POST | Classify document text |
| `/classify/file` | POST | Upload and classify a PDF or .txt |
| `/analyze/document` | POST | Full pipeline: classify + embed + LLM analyze |
| `/search/similar` | POST | Find semantically similar documents |

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

---

## 📈 Extending This Project

Ideas to make it even more impressive:

- [ ] Add a PostgreSQL database instead of in-memory storage
- [ ] Implement re-ranking of search results using a cross-encoder model
- [ ] Add authentication (JWT tokens) to the FastAPI API
- [ ] Deploy to Railway, Render, or AWS Lightsail
- [ ] Add a confidence threshold — flag low-confidence predictions for human review
- [ ] Add multi-language support using `paraphrase-multilingual-MiniLM-L12-v2`

---

## 📚 What I Learned Building This

- How to build a production-style ML pipeline with separation of concerns
- How TF-IDF vectorisation and SVM classification work mathematically
- How semantic embeddings enable meaning-aware search with FAISS
- Prompt engineering patterns for reliable structured LLM output
- FastAPI lifespan pattern for loading ML models efficiently
- Writing tests for ML code (preprocessing, model save/load, API endpoints)

---

## License

MIT — free to use, fork, and learn from.
