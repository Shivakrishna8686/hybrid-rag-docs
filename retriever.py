import json
import os
import re
import sqlite3
from pathlib import Path
from dotenv import load_dotenv
import numpy as np
from openai import OpenAI
from rank_bm25 import BM25Okapi

load_dotenv()

DB_PATH = Path("./data/rag.db").resolve()
EMBED_MODEL = os.environ.get("EMBED_MODEL", "gemini-embedding-2")
RRF_K = 60
STOPWORDS = {
    "a", "an", "and", "are", "be", "do", "for", "how", "i", "in",
    "is", "it", "of", "on", "or", "the", "to", "we", "what", "when", "with",
}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9/_-]+", text.lower()) if t not in STOPWORDS]


class HybridRetriever:
    def __init__(self, db_path: Path = DB_PATH, client: OpenAI | None = None):
        self.db_path = db_path
        self.client = client or OpenAI()
        self.chunks: list[dict] = []
        self.embeddings: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.bm25: BM25Okapi | None = None
        self._load()

    def _load(self) -> None:
        with sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT id, source, section, text, embedding_json FROM chunks ORDER BY id"
            ).fetchall()

        if not rows:
            raise RuntimeError("No chunks found in database. Run ingest.py first.")

        vecs = []
        tokenized_corpus = []
        for r in rows:
            self.chunks.append({
                "id": r["id"],
                "source": r["source"],
                "section": r["section"],
                "text": r["text"],
            })
            vecs.append(json.loads(r["embedding_json"]))
            tokenized_corpus.append(tokenize(r["text"]))

        mat = np.array(vecs, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        self.embeddings = mat / np.clip(norms, 1e-12, None)
        self.bm25 = BM25Okapi(tokenized_corpus)

    def _embed_query(self, query: str) -> np.ndarray:
        resp = self.client.embeddings.create(model=EMBED_MODEL, input=query)
        q = np.array(resp.data[0].embedding, dtype=np.float32)
        return q / max(float(np.linalg.norm(q)), 1e-12)

    def search(self, query: str, top_k: int = 3, mode: str = "hybrid") -> list[dict]:
        """Search chunks using 'bm25', 'vector', or 'hybrid' (RRF)."""
        n = len(self.chunks)

        # 1. BM25 scores — only rank chunks with an actual positive keyword match
        q_tokens = tokenize(query)
        bm25_scores = self.bm25.get_scores(q_tokens) if q_tokens else np.zeros(n)
        bm25_order = [int(i) for i in np.argsort(bm25_scores)[::-1] if bm25_scores[i] > 0]
        bm25_ranks = {idx: rank for rank, idx in enumerate(bm25_order, start=1)}

        # 2. Vector cosine similarity & ranking
        if mode == "bm25":
            vec_scores = np.zeros(n, dtype=np.float32)
            vec_ranks: dict[int, int] = {}
        else:
            q_vec = self._embed_query(query)
            vec_scores = self.embeddings @ q_vec
            vec_order = np.argsort(vec_scores)[::-1]
            vec_ranks = {int(idx): rank for rank, idx in enumerate(vec_order, start=1)}

        # 3. Fuse scores cleanly (zero-score BM25 gets 0 RRF credit)
        results = []
        for idx, ch in enumerate(self.chunks):
            if mode == "bm25":
                score = float(bm25_scores[idx])
            elif mode == "vector":
                score = float(vec_scores[idx])
            else:
                rrf_bm25 = (1.0 / (RRF_K + bm25_ranks[idx])) if idx in bm25_ranks else 0.0
                rrf_vec = (1.0 / (RRF_K + vec_ranks[idx])) if idx in vec_ranks else 0.0
                score = rrf_bm25 + rrf_vec

            results.append({
                **ch,
                "score": round(score, 5),
                "bm25_rank": bm25_ranks.get(idx),
                "vector_rank": vec_ranks.get(idx),
                "cosine": round(float(vec_scores[idx]), 4),
            })

        results.sort(key=lambda item: item["score"], reverse=True)
        return results[:top_k]


if __name__ == "__main__":
    retriever = HybridRetriever()
    demo_queries = [
        "HTTP 429 Retry-After",            # Exact keyword match
        "how do we undo a broken release", # Pure semantic paraphrase
    ]
    for q in demo_queries:
        print(f"\n=== Query: {q!r} ===")
        for hit in retriever.search(q, top_k=3, mode="hybrid"):
            print(
                f"  {hit['source']}#{hit['section']:<16} "
                f"rrf={hit['score']:.5f}  bm25_rank={hit['bm25_rank']}  "
                f"vec_rank={hit['vector_rank']}  cosine={hit['cosine']:.4f}"
            )