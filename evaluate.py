import json
import time
from retriever import search
from generator import generate

def load_queries(path="eval_queries.json"):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def check_answer(answer: str, keywords: list[str]) -> bool:
    """All keywords must appear (case-insensitive)."""
    a = answer.lower()
    return all(kw.lower() in a for kw in keywords)

def check_citation(answer: str, expected_source: str, citations: list[dict]) -> bool:
    """Did the LLM cite a chunk from the correct source file?"""
    if not citations:
        return False
    return citations[0]["source"] == expected_source

def check_source(results: list[dict], expected_source: str) -> bool:
    """Did the top retrieved result come from the expected file?"""
    if not results:
        return False
    return results[0]["source"] == expected_source

def run_eval():
    queries = load_queries()
    results = []

    for q in queries:
        query = q["query"]
        expected_kw = q["expected_keywords"]
        expected_source = q.get("expected_source", "")

        # --- Reranked pipeline (full: retrieve + LLM) ---
        t0 = time.time()
        result_rerank = generate(query, top_k=3)
        time_rerank = time.time() - t0

        # --- Retrieval A/B ---
        results_basic = search(query, top_k=3, rerank=False)
        results_rerank = search(query, top_k=3, rerank=True)

        # Retrieval metrics (source-based)
        hit_rerank = check_source(results_rerank, expected_source)
        hit_basic = check_source(results_basic, expected_source)

        # MRR based on source match
        rr = 0.0
        for rank, r in enumerate(results_rerank, 1):
            if r["source"] == expected_source:
                rr = 1.0 / rank
                break

        # Answer + citation metrics
        answer_correct = check_answer(result_rerank["answer"], expected_kw)
        citation_correct = check_citation(
            result_rerank["answer"], expected_source, result_rerank["citations"]
        )

        results.append({
            "query": query,
            "hit_rerank": hit_rerank,
            "hit_basic": hit_basic,
            "mrr_rerank": rr,
            "answer_correct": answer_correct,
            "citation_correct": citation_correct,
            "latency_ms": round(time_rerank * 1000),
        })

    # --- Report ---
    n = len(results)
    print(f"\n{'='*70}")
    print(f"EVAL RESULTS  ({n} queries)")
    print(f"{'='*70}\n")

    print(f"{'Metric':<30} {'Reranked':>10} {'Basic':>10}")
    print(f"{'-'*52}")
    print(f"{'Hit Rate @3 (source)':<30} {sum(r['hit_rerank'] for r in results)/n:>10.2f} {sum(r['hit_basic'] for r in results)/n:>10.2f}")
    print(f"{'MRR':<30} {sum(r['mrr_rerank'] for r in results)/n:>10.3f} {'—':>10}")
    print(f"{'Answer Correct':<30} {sum(r['answer_correct'] for r in results)/n:>10.2f} {'—':>10}")
    print(f"{'Citation Correct':<30} {sum(r['citation_correct'] for r in results)/n:>10.2f} {'—':>10}")
    print(f"{'Avg Latency (ms)':<30} {sum(r['latency_ms'] for r in results)/n:>10.0f} {'—':>10}")

    print(f"\n{'='*70}")
    print("PER-QUERY DETAIL")
    print(f"{'='*70}\n")

    for i, r in enumerate(results, 1):
        flags = []
        if not r["hit_rerank"]: flags.append("MISS")
        if not r["answer_correct"]: flags.append("WRONG_ANSWER")
        if not r["citation_correct"]: flags.append("BAD_CITE")
        status = " ".join(flags) if flags else "PASS"

        print(f"[{i}] {r['query'][:50]}")
        print(f"    hit_rerank={r['hit_rerank']}  hit_basic={r['hit_basic']}  "
              f"mrr={r['mrr_rerank']:.2f}  latency={r['latency_ms']}ms  [{status}]")
        print()

    delta_hit = sum(r["hit_rerank"] for r in results)/n - sum(r["hit_basic"] for r in results)/n
    print(f"Reranker lift (Hit Rate): {delta_hit:+.2f}")
    print(f"{'='*70}")


if __name__ == "__main__":
    run_eval()   