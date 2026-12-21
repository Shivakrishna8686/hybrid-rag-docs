import json
import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from retriever import HybridRetriever
from ask import answer_question

load_dotenv()

MODEL = os.environ.get("MODEL", "gemini-3.5-flash-lite")
REFUSAL_PHRASE = "don't have enough information"

JUDGE_PROMPT = (
    "You are a strict RAG faithfulness judge. Given a Context and an Answer, "
    "check whether EVERY factual claim in the Answer is directly supported by the Context.\n"
    'Respond with valid JSON only: {"faithful": true or false, "reason": "short explanation"}'
)


def judge_faithfulness(client: OpenAI, context: str, answer: str) -> tuple[bool, str]:
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nAnswer:\n{answer}"},
        ],
    )
    raw = (resp.choices[0].message.content or "{}").strip()
    try:
        data = json.loads(raw)
        return bool(data.get("faithful", False)), str(data.get("reason", ""))
    except json.JSONDecodeError:
        return False, f"Invalid judge JSON: {raw}"


def main():
    cases = json.loads(Path("rag_evals.json").read_text(encoding="utf-8"))
    client = OpenAI()
    retriever = HybridRetriever(client=client)

    answerable = [c for c in cases if not c["should_refuse"]]

    # --- Part 1: Retrieval Recall@1 across all 3 search modes ---
    print("=== Part 1: Retrieval Recall@1 (BM25 vs Vector vs Hybrid) ===")
    for mode in ("bm25", "vector", "hybrid"):
        hits_at_1 = 0
        for c in answerable:
            top = retriever.search(c["question"], top_k=1, mode=mode)[0]
            if top["source"] == c["expected_source"]:
                hits_at_1 += 1
        print(f"  mode={mode:<7} Recall@1 = {hits_at_1}/{len(answerable)}")

    # --- Part 2: End-to-End Citation, Refusal, and LLM-as-Judge Faithfulness ---
    print("\n=== Part 2: End-to-End Groundedness & Refusal Evals ===")
    passed = 0
    for c in cases:
        res = answer_question(c["question"], retriever, client=client, top_k=2)
        ans = res["answer"]
        failures = []

        if c["should_refuse"]:
            if REFUSAL_PHRASE not in ans.lower():
                failures.append("expected refusal, but model answered")
        else:
            if REFUSAL_PHRASE in ans.lower():
                failures.append("unexpected refusal")
            if c["expected_citation"] not in ans:
                failures.append(f"missing citation {c['expected_citation']}")

            context = "\n\n".join(h["text"] for h in res["sources"])
            faithful, reason = judge_faithfulness(client, context, ans)
            if not faithful:
                failures.append(f"unfaithful: {reason}")

        ok = len(failures) == 0
        if ok:
            passed += 1
        badge = "PASS" if ok else "FAIL"
        gate = "gate" if res["refused_by_gate"] else "llm "
        print(f"  [{badge}] {c['id']:<28} ({gate})  {'; '.join(failures) if failures else 'ok'}")

    print(f"\nSummary: {passed}/{len(cases)} end-to-end RAG evals passed (model={MODEL})")


if __name__ == "__main__":
    main()