import numpy as np
import ollama
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

# -------------------------------------------------------------------
# 1. Cosine Similarity Function
# -------------------------------------------------------------------
def cosine_similarity(v1, v2):
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    if norm_v1 == 0 or norm_v2 == 0:
        return 0.0
    return dot_product / (norm_v1 * norm_v2)

# -------------------------------------------------------------------
# 2. HyDE Generator Function
# -------------------------------------------------------------------
def generate_hypothetical_document(query):
    """Generates a domain-constrained hypothetical answer preserving entities."""
    prompt = f"""You are generating a hypothetical resume bullet point for a Java Backend Developer specializing in Spring Boot, Microservices, PostgreSQL, and Kafka.
If the question mentions specific company names, project names, or tools, ensure you preserve those exact names in your response.
Question: {query}
Answer:"""
    
    response = ollama.generate(model="llama3.2", prompt=prompt)
    return response['response'].strip()

# -------------------------------------------------------------------
# 3. Reciprocal Rank Fusion (RRF)
# -------------------------------------------------------------------
def reciprocal_rank_fusion(bm25_ranks, vector_ranks, k=60):
    """Merges two ranked lists using RRF scoring."""
    rrf_scores = {}
    
    # Process BM25 ranks
    for rank, doc_idx in enumerate(bm25_ranks):
        if doc_idx not in rrf_scores:
            rrf_scores[doc_idx] = 0.0
        rrf_scores[doc_idx] += 1.0 / (k + (rank + 1))
        
    # Process Vector ranks
    for rank, doc_idx in enumerate(vector_ranks):
        if doc_idx not in rrf_scores:
            rrf_scores[doc_idx] = 0.0
        rrf_scores[doc_idx] += 1.0 / (k + (rank + 1))
        
    # Sort documents by accumulated RRF score descending
    sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return [doc_idx for doc_idx, score in sorted_docs]

# -------------------------------------------------------------------
# 4. Load and Chunk PDF
# -------------------------------------------------------------------
print("Loading PDF and creating chunks...")
loader = PyPDFLoader("Arati J Immediate Joiner.pdf")
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)
chunks = text_splitter.split_documents(documents)
chunk_texts = [chunk.page_content for chunk in chunks]

# -------------------------------------------------------------------
# 5. Build BM25 Index & Vector Embeddings
# -------------------------------------------------------------------
print("Building BM25 Index (Lexical Search)...")
tokenized_corpus = [text.lower().split() for text in chunk_texts]
bm25 = BM25Okapi(tokenized_corpus)

print("Loading Embedding Model & Vectorizing Chunks...")
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
document_embeddings = np.array(embedding_model.embed_documents(chunk_texts))

print("Loading Cross-Encoder Re-Ranker Model...")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

print("\n--- Phase 3B Pipeline Ready! ---")

# -------------------------------------------------------------------
# 6. Main Query Execution Loop
# -------------------------------------------------------------------
while True:
    query = input("\nAsk a question about the resume (or type 'quit'): ")
    if query.lower() in ['quit', 'exit']:
        break

    # --- A. BM25 Search ---
    tokenized_query = query.lower().split()
    bm25_scores = bm25.get_scores(tokenized_query)
    bm25_ranked_indices = np.argsort(bm25_scores)[::-1]

    # --- B. HyDE + Blended Vector Search ---
    print("\n[HyDE] Generating hypothetical document...")
    hypo_doc = generate_hypothetical_document(query)
    
    raw_query_vec = np.array(embedding_model.embed_query(query))
    hyde_vec = np.array(embedding_model.embed_query(hypo_doc))
    blended_vector = (0.7 * raw_query_vec) + (0.3 * hyde_vec)

    vector_sims = [cosine_similarity(blended_vector, doc_vec) for doc_vec in document_embeddings]
    vector_ranked_indices = np.argsort(vector_sims)[::-1]

    # --- C. Reciprocal Rank Fusion (RRF) ---
    merged_candidate_indices = reciprocal_rank_fusion(bm25_ranked_indices, vector_ranked_indices)
    top_candidates = merged_candidate_indices[:15]  # Select top 15 candidates for re-ranking

    # --- D. Cross-Encoder Re-Ranking ---
    print("🔄 Running Cross-Encoder Re-Ranker on candidate pool...")
    cross_encoder_inputs = [[query, chunk_texts[idx]] for idx in top_candidates]
    rerank_scores = reranker.predict(cross_encoder_inputs)

    # Sort top candidates by Cross-Encoder logit score
    reranked_results = sorted(zip(top_candidates, rerank_scores), key=lambda x: x[1], reverse=True)
    final_top_indices = [idx for idx, score in reranked_results[:5]]

    print("\n📊 --- FINAL RE-RANKED RESULTS ---")
    retrieved_context = ""
    for rank, (idx, score) in enumerate(reranked_results[:5]):
        snippet = chunk_texts[idx].replace('\n', ' ')[:100]
        print(f" Rank [{rank+1}] | Re-Ranker Score: {score:.4f} | Snippet: {snippet}...")
        retrieved_context += f"{chunk_texts[idx]}\n\n"
    print("-----------------------------------")

    # --- E. Final Response Generation ---
    final_prompt = f"""Use the following retrieved context to answer the question concisely and accurately. 
If the information is not in the context, explicitly state that you don't know.

Context:
{retrieved_context}

Question: {query}
Answer:"""

    print("\n💡 Final Answer Generating...")
    final_response = ollama.generate(model="llama3.2", prompt=final_prompt)
    print("\n💡 Answer:\n" + final_response['response'])
    print("\n============================================================")