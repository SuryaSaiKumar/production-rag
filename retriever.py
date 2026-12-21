import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
import os, glob ,re
import re

CHROMA_DIR = "./chroma_db"
KB_DIR = "./kb"

# --- Reranker (loaded once, cached) ---
_reranker = None

def _get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker

# --- Index (loaded once, cached) ---
_index_cache = None

def _get_index():
    global _index_cache
    if _index_cache is None:
        _index_cache = build_index()
    return _index_cache

def load_kb():
    chunks = []
    for filepath in glob.glob(os.path.join(KB_DIR, "*.txt")):
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()
        # Try JSON object splitting first (for structured Q&A files)
        objects = re.findall(r'\{[^{}]*\}', text)
        if len(objects) > 1:
            for obj in objects:
                chunks.append({"text": obj, "source": os.path.basename(filepath)})
        else:
            # Fallback: word-based chunking (for plain prose)
            words = text.split()
            i = 0
            while i < len(words):
                chunk = " ".join(words[i:i+300])
                chunks.append({"text": chunk, "source": os.path.basename(filepath)})
                i += 250
    return chunks   
def build_index():
    chunks = load_kb()
    print(f"KB: {len(chunks)} chunks from {len(glob.glob(os.path.join(KB_DIR, '*.txt')))} files")

    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection("knowledge_base")
    except:
        pass
    col = client.get_or_create_collection("knowledge_base", embedding_function=ef)

    ids = [f"doc_{i}" for i in range(len(chunks))]
    docs = [c["text"] for c in chunks]
    metadatas = [{"source": c["source"]} for c in chunks]
    col.add(ids=ids, documents=docs, metadatas=metadatas)

    tokenized = [c["text"].lower().split() for c in chunks]
    bm25 = BM25Okapi(tokenized)

    return col, bm25, chunks

def search(query: str, top_k: int = 3, rerank: bool = True) -> list[dict]:
    """
    Hybrid search (BM25 + vector) → top 10 → cross-encoder rerank → top_k.
    Set rerank=False to get basic RAG (for A/B comparison).
    """
    col, bm25, chunks = _get_index()

    # Step 1: Hybrid retrieval (top 10 candidates)
    retrieve_k = 10 if rerank else top_k

    vec_results = col.query(query_texts=[query], n_results=retrieve_k)
    vec_ids = vec_results["ids"][0]
    vec_dists = vec_results["distances"][0]

    query_tokens = query.lower().split()
    bm25_scores = bm25.get_scores(query_tokens)
    bm25_top = sorted(range(len(bm25_scores)), key=lambda x: -bm25_scores[x])[:retrieve_k]

    all_ids = list(set(vec_ids + [f"doc_{i}" for i in bm25_top]))
    merged = []
    for doc_id in all_ids:
        idx = int(doc_id.split("_")[1])
        v_score = 1.0 - vec_dists[vec_ids.index(doc_id)] if doc_id in vec_ids else 0.0
        b_score = bm25_scores[idx] / (max(bm25_scores) + 1e-10)
        merged.append((doc_id, 0.5 * v_score + 0.5 * b_score))

    merged.sort(key=lambda x: -x[1])
    candidates = merged[:retrieve_k]

    # Step 2: Rerank with cross-encoder
    if rerank:
        reranker = _get_reranker()
        pairs = [(query, chunks[int(doc_id.split("_")[1])]["text"]) for doc_id, _ in candidates]
        scores = reranker.predict(pairs)

        reranked = sorted(zip(candidates, scores), key=lambda x: -x[1])
        final = [(doc_id, float(score)) for (doc_id, _), score in reranked[:top_k]]
    else:
        final = candidates[:top_k]

    # Step 3: Build results
    results = []
    for doc_id, score in final:
        idx = int(doc_id.split("_")[1])
        results.append({
            "text": chunks[idx]["text"],
            "source": chunks[idx]["source"],
            "chunk_id": doc_id,
            "score": round(score, 4)
        })
    return results

# --- Test ---
if __name__ == "__main__":
    print("Testing with reranking...")
    results = search("What is Law 1 of the 48 Laws of Power?", top_k=3, rerank=True)
    for i, r in enumerate(results):
        print(f"\n[{i+1}] {r['chunk_id']} | {r['source']} | score: {r['score']}")
        print(f"    {r['text'][:120]}...")

    print("\n\nTesting WITHOUT reranking (basic RAG)...")
    results_basic = search("What is Law 1 of the 48 Laws of Power?", top_k=3, rerank=False)
    for i, r in enumerate(results_basic):
        print(f"\n[{i+1}] {r['chunk_id']} | {r['source']} | score: {r['score']}")
        print(f"    {r['text'][:120]}...")   