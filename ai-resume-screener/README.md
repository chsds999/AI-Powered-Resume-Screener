# AI-Powered Resume Screener (Local, Open-Source)

A production-style **resume vs. job description** screener that computes a **match score**, highlights **missing keywords**, and generates **suggested bullet points** from gaps. 
Runs locally—no external APIs—using **FastAPI** + **scikit-learn TF‑IDF** for cosine similarity and keyword coverage.

> Demo stack: FastAPI backend, zero-dependency HTML frontend, cosine-similarity scoring with TF‑IDF, explainable outputs.

## Features
- **Match Score (0–100)**: Cosine similarity between resume and job description with TF‑IDF.
- **Keyword Coverage**: Extracts top **missing keywords** from the JD that are underrepresented in the resume.
- **Suggested Resume Bullets**: Auto-generates draft bullets to close gaps.
- **Explainability**: Shows overlapping n‑grams and weighted terms.
- **Simple Frontend**: Paste resume & JD, click Screen.

## Quick Start

### 1) Backend
```bash
cd backend
python -m venv .venv && source .venv/bin/activate  # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Backend starts on **http://127.0.0.1:8000**

### 2) Frontend (static file)
Simply open `frontend/index.html` in your browser.
- Or serve it from a tiny server: `python -m http.server 8080` (then open http://127.0.0.1:8080/frontend/index.html).

> The frontend assumes backend on http://127.0.0.1:8000. Update the constant `API_BASE` in `index.html` if you change ports.

## API

`POST /api/screen`
```json
{
  "resume_text": "your resume text here...",
  "job_text": "job description text here..."
}
```
**Response:**
```json
{
  "match_score": 78.4,
  "missing_keywords": ["kubernetes", "grpc", "redis"],
  "top_overlaps": ["distributed systems", "microservices", "observability"],
  "suggested_bullets": [
    "Implemented Kubernetes-based autoscaling and rolling updates to improve service reliability and cut deployment MTTR by 30%.",
    "Introduced gRPC for inter-service communication, reducing P99 latency by 25% via efficient serialization and connection pooling."
  ]
}
```

## Tests
```bash
pytest -q
```

## Notes
- This project is intentionally **explainable**. We prefer transparent TF‑IDF + cosine to demonstrate logic.
- To extend with true semantic search: swap TF‑IDF with a sentence-transformer and a vector DB (e.g., FAISS, Pinecone).