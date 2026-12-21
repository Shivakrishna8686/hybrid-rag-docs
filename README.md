# hybrid-rag-docs

![CI](https://github.com/Shivakrishna8686/hybrid-rag-docs/actions/workflows/ci.yml/badge.svg)

A pure-Python **Hybrid RAG (BM25 + Vector + RRF)** documentation assistant with inline `[source#section]` citations, a two-layer hallucination/refusal defense, an automated retrieval + LLM-as-judge faithfulness eval suite, and offline `pytest` CI.

## Architecture

- **`ingest.py`** — Heading-aware markdown chunking with sliding-window overlap, embedded via `gemini-embedding-2` (3072 dims) into SQLite (`data/rag.db`).
- **`retriever.py`** — Hybrid search combining **BM25** (`rank-bm25`) and **cosine similarity** (`numpy`) via **Reciprocal Rank Fusion (RRF)**, with stopword filtering and zero-score BM25 suppression so empty keyword matches never override strong semantic hits.
- **`ask.py`** — Grounded Q&A enforcing inline `[file#section]` citations, a pre-LLM cosine similarity refusal gate, and a strict fallback refusal prompt.
- **`eval_rag.py` & `rag_evals.json`** — Evaluates Retrieval `Recall@1` (`bm25` vs. `vector` vs. `hybrid`), citation accuracy, out-of-scope refusals, and **LLM-as-a-Judge faithfulness**.
- **`test_rag.py`** — 5 offline `pytest` unit tests covering chunking, stopword stripping, RRF ranking, and the zero-LLM refusal gate.

## Quickstart

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```

Copy `.env.example` to `.env`, add your API key, then index and query:

```bash
python ingest.py
python ask.py
python eval_rag.py
```

## Eval Benchmark (`gemini-embedding-2` + `gemini-3.5-flash-lite`)

| Metric | Result |
| :--- | :--- |
| BM25 `Recall@1` | 3/4 (missed semantic paraphrase) |
| Vector `Recall@1` | **4/4** |
| Hybrid (RRF) `Recall@1` | **4/4** |
| End-to-End Citations, Refusals & Faithfulness | **6/6 passed** |