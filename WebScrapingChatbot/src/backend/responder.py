# responder.py

from groq import Groq  # Groq API for accessing fast LLMs like LLaMA 3
from sentence_transformers import SentenceTransformer, CrossEncoder  # For dense embedding + reranking
import chromadb  # Vector database
import tiktoken  # Tokenizer (same as OpenAI)
from rank_bm25 import BM25Okapi  # Sparse retrieval method
import numpy as np  # Used for sorting scores


# --- Initialize core components ---
embedder = SentenceTransformer("all-MiniLM-L6-v2")  # Fast, light embedding model
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")  # Pairwise reranker for relevance sorting
chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection("web_text")  # Same Chroma collection from indexer.py


# --- Token truncation helper ---
def truncate_to_tokens(text, max_tokens=3000):
    """
    Ensures the context fits within LLM input limits.
    Uses TikToken for OpenAI-style token counting.
    """
    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(text)
    return enc.decode(tokens[:max_tokens])


# --- BM25 tokenizer ---
def bm25_tokenize(text):
    """
    Basic tokenization for sparse search (BM25).
    Can be replaced with a more robust tokenizer if needed.
    """
    return text.lower().split()


# --- Hybrid Search Logic ---
def hybrid_search(query, top_k=20):
    """
    Combines sparse (BM25) and dense (vector) retrieval methods.
    Deduplicates the merged results.
    """

    # Step 1: Load all documents from ChromaDB
    all_data = collection.get(include=["documents"])
    all_docs = all_data["documents"]
    if not all_docs:
        return []

    # Step 2: Sparse retrieval using BM25
    tokenized_corpus = [bm25_tokenize(doc) for doc in all_docs]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_scores = bm25.get_scores(bm25_tokenize(query))  # BM25 returns relevance scores
    top_sparse_indices = np.argsort(bm25_scores)[-top_k:][::-1]  # Top-K most relevant
    sparse_docs = [all_docs[i] for i in top_sparse_indices]

    # Step 3: Dense retrieval using vector similarity
    query_embedding = embedder.encode(query).tolist()
    dense_results = collection.query(query_embeddings=[query_embedding], n_results=top_k)
    dense_docs = dense_results["documents"][0]

    # Step 4: Merge sparse and dense docs, remove duplicates
    merged = []
    seen = set()
    for doc in sparse_docs + dense_docs:
        if doc not in seen:
            seen.add(doc)
            merged.append(doc)

    return merged[:top_k]  # Limit final list to top-K


# --- Ask the LLM with context ---
def ask_groq_bot(query, api_key, top_k=7, retrieval_k=20):
    """
    Main function to generate an answer using retrieved knowledge base chunks and Groq's LLM.
    Steps:
    - Hybrid retrieval
    - Cross-encoder reranking
    - Truncate context
    - LLM prompt creation
    - LLM chat completion
    """
    client = Groq(api_key=api_key)

    # Step 1: Retrieve relevant documents using hybrid search
    retrieved_docs = hybrid_search(query, top_k=retrieval_k)
    if not retrieved_docs:
        return "❌ No relevant content found in the knowledge base."

    # Step 2: Rerank documents using CrossEncoder for higher relevance precision
    if len(retrieved_docs) > 1:
        pairs = [(query, doc) for doc in retrieved_docs]
        scores = reranker.predict(pairs)  # Predict pairwise relevance
        reranked = sorted(zip(retrieved_docs, scores), key=lambda x: x[1], reverse=True)
        top_chunks = [doc for doc, _ in reranked[:top_k]]
    else:
        top_chunks = retrieved_docs  # If only 1 doc, no reranking needed

    # Step 3: Prepare final context (with token-safe limit)
    context = "\n\n".join(top_chunks)
    safe_context = truncate_to_tokens(context, max_tokens=3000)

    # Step 4: Prompt for the LLM (retrieve-then-read pattern)
    prompt = f"""Use the context below to answer the user's question.

Context:
{safe_context}

Question: {query}
Answer:"""

    # Step 5: Ask Groq's LLaMA model
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",  # Ultra-fast open model on Groq infra
        messages=[{
            "role": "system", 
            "content": ("You are a sp chatbot ,You are a virtual ai assistant answers users query according to the provided context. "
            "You never hallucinate. If the context is insufficient, contact spsoftglobal.com for more information."
            "Be concise, clear, and accurate."
            "Act like a human while answering the question."
            "Your response should be in natural language.")
            },
            {"role": "user", 
            "content": prompt
            }
       ],
        temperature=0.5,
        max_completion_tokens=1024,  
    )

    return response.choices[0].message.content.strip()