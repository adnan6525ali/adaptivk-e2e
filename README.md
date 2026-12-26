# AdaptiveK-RAG — End-to-End Adaptive Retrieval RAG


## Live Demo
- **Frontend (Streamlit):** https://adaptivk-frontend.onrender.com
- **Backend API (FastAPI Docs):** https://adaptivk-e2e.onrender.com/docs

![AdaptiveK-RAG Live Demo](results/figures/live_demo.png)

## Overview
AdaptiveK-RAG is a complete Retrieval-Augmented Generation (RAG) system that uses Reinforcement Learning (LinUCB contextual bandit) and LangGraph to dynamically choose the number of retrieved passages (`k ∈ {0, 1, 3, 5, 10}`) for each query.

- **Simple questions** → fewer passages (`k=1`)
- **Comparison/analytical questions** → more passages (`k=3` or `k=5`)

## Architecture
User → Streamlit UI → FastAPI + LangGraph → Cloudflare Workers AI (BGE-base-en-v1.5 embeddings) → FAISS + BM25 → LinUCB RL Agent → Groq LLM → Answer

## Tech Stack
- **Backend:** FastAPI, LangGraph, LangChain, Groq (`openai/gpt-oss-120b`)
- **RL Component:** LinUCB (8-d state: 7 query/retrieval signals + bias)
- **Retrieval:** FAISS + BM25 + Cloudflare Workers AI `@cf/baai/bge-base-en-v1.5`
- **Frontend:** Streamlit
- **Cloud:** Render (two free web services)

## Project Structure
- `backend/app.py` — FastAPI + LangGraph pipeline + RL agent
- `frontend/app.py` — Streamlit chat UI with manual `k` override
- `data/` — FAISS index, BM25 index, corpus, splits
- `models/` — Trained LinUCB model + scaler
- `results/` — BM25 scaling stats + evaluation outputs

## Local Run
```bash
pip install -r backend/requirements.txt
uvicorn backend.app:app --host 0.0.0.0 --port 8000

# In another terminal
pip install -r frontend/requirements.txt
streamlit run frontend/app.py