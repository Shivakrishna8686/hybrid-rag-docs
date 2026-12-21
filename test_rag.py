import json
import sqlite3
import numpy as np
import pytest

import ingest
import retriever as ret_mod
import ask


class FakeRetriever(ret_mod.HybridRetriever):
    """Offline retriever using deterministic 3D unit vectors (no API calls)."""

    def __init__(self, db_path, query_vectors: dict[str, list[float]]):
        self._query_vectors = query_vectors
        super().__init__(db_path=db_path, client=object())

    def _embed_query(self, query: str) -> np.ndarray:
        vec = np.array(self._query_vectors[query], dtype=np.float32)
        return vec / max(float(np.linalg.norm(vec)), 1e-12)


@pytest.fixture
def sample_rag_db(tmp_path):
    db_path = tmp_path / "rag.db"
    rows = [
        ("auth.md", "Authentication", "Bearer tokens expire after 60 minutes.", [1.0, 0.0, 0.0]),
        ("deployments.md", "Deployments", "Platform rolls back on failed /healthz.", [0.0, 1.0, 0.0]),
        ("rate-limits.md", "Rate Limits", "Returns HTTP 429 with Retry-After header.", [0.0, 0.0, 1.0]),
    ]
    with sqlite3.connect(db_path) as conn:
        ingest.init_db(conn)
        for src, sec, txt, vec in rows:
            conn.execute(
                "INSERT INTO chunks (source, section, text, embedding_json) VALUES (?, ?, ?, ?)",
                (src, sec, txt, json.dumps(vec)),
            )
    return db_path


def test_split_markdown_respects_headings_and_overlap():
    md = "# Section One\n" + ("alpha " * 90) + "\n## Section Two\nShort section text here."
    chunks = ingest.split_markdown("guide.md", md)
    assert len(chunks) >= 3
    assert chunks[0]["section"] == "Section One"
    assert chunks[-1]["section"] == "Section Two"


def test_tokenize_strips_stopwords():
    tokens = ret_mod.tokenize("How do we undo a broken release?")
    assert "a" not in tokens
    assert "how" not in tokens
    assert "broken" in tokens
    assert "release" in tokens


def test_zero_bm25_score_does_not_beat_vector_match(sample_rag_db):
    # Query has zero keyword overlap with any doc, but aligns with deployments.md vector
    q = "undo broken release"
    r = FakeRetriever(sample_rag_db, {q: [0.1, 0.99, 0.1]})
    hits = r.search(q, top_k=3, mode="hybrid")

    assert hits[0]["source"] == "deployments.md"
    assert hits[0]["bm25_rank"] is None
    assert hits[0]["vector_rank"] == 1


def test_exact_keyword_boosts_hybrid_rank(sample_rag_db):
    q = "HTTP 429 Retry-After"
    r = FakeRetriever(sample_rag_db, {q: [0.2, 0.2, 0.95]})
    hits = r.search(q, top_k=3, mode="hybrid")

    assert hits[0]["source"] == "rate-limits.md"
    assert hits[0]["bm25_rank"] == 1
    assert hits[0]["vector_rank"] == 1


def test_relevance_gate_refuses_off_topic_without_llm(sample_rag_db):
    q = "company remote work policy"
    # Equal low cosine (~0.577) won't trigger gate, so use an orthogonal/weak vector (~0.3)
    r = FakeRetriever(sample_rag_db, {q: [0.2, 0.2, 0.2]})
    # Force cosine below MIN_COSINE_WITHOUT_BM25 (0.55) by adding a 4th dummy axis mismatch
    r.embeddings = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32
    )
    # Cosine of [0.2, 0.2, 0.2] normalized is 1/sqrt(3) = 0.577; make it negative/orthogonal:
    r._query_vectors[q] = [-1.0, -1.0, -1.0]

    # Passing client=None proves no LLM API call is attempted when gate refuses
    res = ask.answer_question(q, r, client=None)
    assert res["refused_by_gate"] is True
    assert "don't have enough information" in res["answer"].lower()