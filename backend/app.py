import os
import json
import pickle
import numpy as np
import requests
import faiss
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Literal

# ==========================================
# Define LinUCB so pickle can read the model
# ==========================================
class LinUCB:
    def __init__(self, d, n_arms, alpha, reg=1.0):
        self.alpha = alpha
        self.Ainv = np.stack([np.eye(d) / reg for _ in range(n_arms)])
        self.b = np.zeros((n_arms, d))

    def theta(self):
        return np.einsum("aij,aj->ai", self.Ainv, self.b)

    def select(self, x, explore=True):
        th = self.theta()
        mean = th @ x
        if not explore:
            return int(np.argmax(mean))
        bonus = np.sqrt(np.einsum("i,aij,j->a", x, self.Ainv, x))
        return int(np.argmax(mean + self.alpha * bonus))

# ==========================================
# Load Data & Models
# ==========================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(dotenv_path=os.path.join(BASE_DIR, ".env"))
app = FastAPI(title="Adaptive RAG API")

print("Loading models and indexes...")

faiss_index = faiss.read_index(os.path.join(BASE_DIR, "data/faiss_index.bin"))

with open(os.path.join(BASE_DIR, "data/bm25_index.pkl"), "rb") as f:
    bm = pickle.load(f)
bm25 = bm["bm25"] if isinstance(bm, dict) else bm

with open(os.path.join(BASE_DIR, "data/corpus.json"), "r") as f:
    corpus = json.load(f)

class LinUCBUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "LinUCB" and module in {"__main__", "backend.app"}:
            return LinUCB
        return super().find_class(module, name)

with open(os.path.join(BASE_DIR, "models/linucb_model.pkl"), "rb") as f:
    linucb_model = LinUCBUnpickler(f).load()

with open(os.path.join(BASE_DIR, "models/scaler_params.pkl"), "rb") as f:
    scaler = pickle.load(f)
mu, sd = scaler["mu"], scaler["sd"]

bm25_all = np.load(os.path.join(BASE_DIR, "results/bm25_top1.npy"))
p95 = np.percentile(bm25_all[:2000], 95)

SIGNAL_COUNT = 7
if linucb_model.Ainv.ndim != 3 or linucb_model.Ainv.shape[1] != SIGNAL_COUNT + 1:
    raise ValueError(f"LinUCB context dim must be 8, found {linucb_model.Ainv.shape}")

signal_mu = np.asarray(mu[-SIGNAL_COUNT:], dtype=np.float64)
signal_sd = np.asarray(sd[-SIGNAL_COUNT:], dtype=np.float64)
if np.any(signal_sd == 0):
    raise ValueError("Scaler has a zero standard deviation for a query signal")

# ==========================================
# Free Gemini Embedding API (768-d, matches FAISS)
# ==========================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY is required")

def get_query_embedding(text: str) -> np.ndarray:
    # Try stable text-embedding-004 first; fallback to gemini-embedding-001 with 768 dims
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"text-embedding-004:embedContent?key={GEMINI_API_KEY}"
    )
    payload = {
        "model": "models/text-embedding-004",
        "content": {"parts": [{"text": text}]},
    }
    r = requests.post(url, json=payload, timeout=30)

    if r.status_code != 200:
        url2 = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-embedding-001:embedContent?key={GEMINI_API_KEY}"
        )
        payload2 = {
            "model": "models/gemini-embedding-001",
            "content": {"parts": [{"text": text}]},
            "outputDimensionality": 768,
        }
        r = requests.post(url2, json=payload2, timeout=30)
        r.raise_for_status()

    data = r.json()
    vec = np.asarray(data["embedding"]["values"], dtype=np.float32).reshape(-1)

    if vec.shape[0] != faiss_index.d:
        raise ValueError(f"Embedding dim {vec.shape[0]} != FAISS dim {faiss_index.d}")

    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec

K_VALUES = [0, 1, 3, 5, 10]

# ==========================================
# LangGraph Setup
# ==========================================
class RAGState(TypedDict):
    query: str
    embedding: List[float]
    state_vector: List[float]
    chosen_k: int
    retrieval_k: int | None
    documents: List[str]
    answer: str

def extract_features_node(state: RAGState):
    query = state["query"]
    q_emb = get_query_embedding(query)

    D, I = faiss_index.search(np.array([q_emb], dtype=np.float32), 10)
    dense_scores = D[0]

    bm25_scores = bm25.get_scores(query.lower().split())
    bm25_top1 = bm25_scores.max() if len(bm25_scores) > 0 else 0.0

    p = np.exp((dense_scores - dense_scores.max()) / 0.05)
    p /= p.sum()
    words = query.split()
    CUES = {
        "and", "both", "than", "same", "older", "younger",
        "compare", "which", "either", "first", "earlier", "later"
    }

    signals = [
        min(len(words) / 50.0, 1.0),
        float(dense_scores[0]),
        float(dense_scores[0] - dense_scores[4]),
        float(-(p * np.log(p + 1e-12)).sum() / np.log(10)),
        float(bm25_top1 / p95),
        float(any(w.lower().strip("?,.") in CUES for w in words)),
        min(sum(w[:1].isupper() for w in words[1:]) / 10.0, 1.0),
    ]

    state_vector = (np.asarray(signals, dtype=np.float64) - signal_mu) / signal_sd
    state_vector = np.append(state_vector, 1.0)

    return {"embedding": q_emb.tolist(), "state_vector": state_vector.tolist()}

def rl_agent_node(state: RAGState):
    retrieval_k = state.get("retrieval_k")
    if retrieval_k is None:
        x = np.array(state["state_vector"])
        chosen_arm = linucb_model.select(x, explore=False)
        chosen_k = K_VALUES[chosen_arm]
    else:
        chosen_k = retrieval_k
    print(f"RL Agent selected k={chosen_k}")
    return {"chosen_k": chosen_k}

def retriever_node(state: RAGState):
    k = state["chosen_k"]
    if k == 0:
        return {"documents": []}

    q_emb = np.array([state["embedding"]], dtype=np.float32)
    D, I = faiss_index.search(q_emb, k)
    docs = [corpus[idx]["text"] for idx in I[0]]
    return {"documents": docs}

def generator_node(state: RAGState):
    query = state["query"]
    docs = state["documents"]

    if not docs:
        return {
            "answer": "I don't know. (RL Agent chose k=0, no documents retrieved)."
        }

    context = "\n\n".join(docs)
    prompt = (
        f"Answer the question based ONLY on the following context:\n\n"
        f"{context}\n\nQuestion: {query}\nAnswer:"
    )

    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
    response = llm.invoke(prompt)
    return {"answer": response.content}

workflow = StateGraph(RAGState)
workflow.add_node("extract_features", extract_features_node)
workflow.add_node("rl_agent", rl_agent_node)
workflow.add_node("retriever", retriever_node)
workflow.add_node("generator", generator_node)

workflow.set_entry_point("extract_features")
workflow.add_edge("extract_features", "rl_agent")
workflow.add_edge("rl_agent", "retriever")
workflow.add_edge("retriever", "generator")
workflow.add_edge("generator", END)

rag_app = workflow.compile()

# ==========================================
# FastAPI Endpoint
# ==========================================
class QueryRequest(BaseModel):
    question: str
    retrieval_k: Literal[0, 1, 3, 5, 10] | None = None

@app.post("/ask")
async def ask_question(request: QueryRequest):
    initial_state = {
        "query": request.question,
        "retrieval_k": request.retrieval_k,
    }
    result = rag_app.invoke(initial_state)
    return {
        "answer": result["answer"],
        "chosen_k": result["chosen_k"],
        "retrieved_docs": len(result["documents"]),
    }

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)