import os
from dotenv import load_dotenv
from openai import OpenAI
from retriever import HybridRetriever

load_dotenv()

MODEL = os.environ.get("MODEL", "gemini-3.5-flash-lite")
MIN_COSINE_WITHOUT_BM25 = 0.55

SYSTEM_PROMPT = (
    "You are a strict documentation assistant. Answer ONLY using the provided "
    "context chunks. Never use outside knowledge.\n"
    "Rules:\n"
    "1. Cite every factual claim inline using the exact tag shown in brackets, "
    "e.g. [auth.md#Authentication].\n"
    "2. If the provided context does not contain the answer, reply EXACTLY with: "
    "I don't have enough information in the docs to answer that.\n"
    "3. Keep answers concise (1-3 sentences)."
)


def answer_question(
    question: str,
    retriever: HybridRetriever,
    client: OpenAI | None = None,
    top_k: int = 2,
) -> dict:
    client = client or OpenAI()
    hits = retriever.search(question, top_k=top_k, mode="hybrid")

    # Relevance floor: if nothing matched BM25 AND top cosine is weak, refuse immediately
    top = hits[0] if hits else None
    if not top or (top["bm25_rank"] is None and top["cosine"] < MIN_COSINE_WITHOUT_BM25):
        return {
            "question": question,
            "answer": "I don't have enough information in the docs to answer that.",
            "sources": hits,
            "refused_by_gate": True,
        }

    context_blocks = [
        f"[{h['source']}#{h['section']}]\n{h['text']}"
        for h in hits
    ]
    user_prompt = (
        "Context:\n"
        + "\n\n".join(context_blocks)
        + f"\n\nQuestion: {question}"
    )

    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    answer = (resp.choices[0].message.content or "").strip()
    return {
        "question": question,
        "answer": answer,
        "sources": hits,
        "refused_by_gate": False,
    }


if __name__ == "__main__":
    retriever = HybridRetriever()
    client = OpenAI()

    questions = [
        "What happens when I exceed the API rate limit and how should I retry?",
        "How do we undo a broken release?",
        "What is the company's remote work policy?",  # Should refuse cleanly
    ]

    for q in questions:
        res = answer_question(q, retriever, client)
        print(f"\nQ: {q}")
        print(f"A: {res['answer']}")
        print(
            "   Top hit:",
            f"{res['sources'][0]['source']} (cosine={res['sources'][0]['cosine']}, "
            f"refused_by_gate={res['refused_by_gate']})",
        )