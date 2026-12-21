from pathlib import Path
from typing import Literal
from pydantic import Field
from mcp.server.mcpserver import MCPServer

from retriever import HybridRetriever

mcp = MCPServer("hybrid-rag-docs")
DB_PATH = Path(__file__).resolve().parent / "data" / "rag.db"
_retriever: HybridRetriever | None = None


def get_retriever() -> HybridRetriever:
    """Lazy-load SQLite vectors and BM25 index on first tool call."""
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever(db_path=DB_PATH)
    return _retriever


@mcp.tool()
def search_docs(
    query: str = Field(
        min_length=2,
        max_length=200,
        description="Question or keywords to search across the indexed markdown docs.",
    ),
    top_k: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Number of ranked chunks to return (1-5).",
    ),
    mode: Literal["hybrid", "bm25", "vector"] = Field(
        default="hybrid",
        description="Search mode. Use 'hybrid' (BM25 + vector + RRF) unless exact keyword matching is requested.",
    ),
) -> list[dict]:
    """Search indexed documentation using Hybrid RAG (BM25 + vector cosine + RRF). Read-only."""
    hits = get_retriever().search(query=query, top_k=top_k, mode=mode)
    return [
        {
            "citation": f"[{h['source']}#{h['section']}]",
            "score": h["score"],
            "cosine": h["cosine"],
            "bm25_rank": h["bm25_rank"],
            "text": h["text"],
        }
        for h in hits
    ]


if __name__ == "__main__":
    mcp.run()