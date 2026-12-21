import requests
from config import GROQ_API_KEY, GROQ_MODEL
from retriever import search

def generate(query: str, top_k: int = 3) -> dict:
    """
    Full pipeline: retrieve → build cited prompt → LLM → answer + citations.
    """
    # Step 1: Retrieve with reranking
    results = search(query, top_k=top_k, rerank=True)

    if not results:
        return {"answer": "No relevant chunks found.", "citations": []}

    # Step 2: Build cited context
    context_parts = []
    for i, r in enumerate(results, 1):
        context_parts.append(f"[{i}] (source: {r['source']}, chunk: {r['chunk_id']}, relevance: {r['score']})\n{r['text']}")

    cited_context = "\n\n".join(context_parts)

    prompt = f"""You are a precise assistant. Answer the question using ONLY the provided context.
Cite your sources inline using bracketed numbers like [1], [2] that correspond to the numbered context blocks.
If the context doesn't contain the answer, say so clearly.

Context:
{cited_context}

Question: {query}

Answer (with citations):"""

    # Step 3: Call Groq
    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        },
        json={
            "model": GROQ_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "max_tokens": 1024
        },
        timeout=30
    )
    resp.raise_for_status()
    answer = resp.json()["choices"][0]["message"]["content"]

    # Step 4: Build citation list
    citations = [
        {
            "ref": i,
            "source": r["source"],
            "chunk_id": r["chunk_id"],
            "score": r["score"],
            "snippet": r["text"][:100] + "..."
        }
        for i, r in enumerate(results, 1)
    ]

    return {"answer": answer, "citations": citations}


# --- Test ---
if __name__ == "__main__":
    q = "What is Law 1 of the 48 Laws of Power?"
    print(f"Q: {q}\n")

    result = generate(q)
    print(f"A: {result['answer']}\n")
    print("Citations:")
    for c in result["citations"]:
        print(f"  [{c['ref']}] {c['source']} | {c['chunk_id']} | score={c['score']}")
        print(f"      {c['snippet']}")   