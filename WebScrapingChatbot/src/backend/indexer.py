# indexer.py
import chromadb
import uuid
import re
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter

#"llama-3.1-8b-instant"

# --- Init ---
chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection("web_text")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# --- Optional: Clean visible text ---
def clean_text(raw_text: str) -> str:
    text = re.sub(r"\s+", " ", raw_text)         # collapse multiple spaces
    text = text.replace(". ", ".\n")             # help sentence split
    return text.strip()

# --- Chunking ---
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,#1000,#1350
    chunk_overlap=200,#100,#180
    separators=["\n\n", "\n", ".", "!", "?", " "]
)

# --- Indexing logic ---
def index_to_chroma(results):
    print(f"indexing pages of : {len(results)}")
    for url, data in results.items():
        raw_text = data["text"].strip()
        if not raw_text:
            continue

        cleaned_text = clean_text(raw_text)
        chunks = text_splitter.split_text(cleaned_text)

        for i, chunk in enumerate(chunks):
            embedding = embedder.encode(chunk).tolist()
            collection.add(
                documents=[chunk],
                metadatas=[{
                    "source": url,
                    "chunk_index": i
                }],
                ids=[f"{url}::chunk_{i}"],
                embeddings=[embedding]
            )
        print(f"✅ Indexed {len(chunks)} chunks from {url}")
