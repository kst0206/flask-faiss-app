

import fitz  # PyMuPDF
import numpy as np
import faiss
import pickle
from sentence_transformers import SentenceTransformer

PDF_PATH = "data/tesla-owner-manual.pdf"
INDEX_FILE = "data/faiss_index.bin"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

def load_pdf_text(path):
    doc = fitz.open(path)
    pages = []
    for page_num, page in enumerate(doc):
        text = page.get_text()
        pages.append((page_num, text))
    return pages

def chunk_text(text, size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return chunks

def create_index():
    print("🔄 Loading PDF...")
    pages = load_pdf_text(PDF_PATH)
    texts = []
    metadata = []

    for page_num, page_text in pages:
        for chunk in chunk_text(page_text, CHUNK_SIZE, CHUNK_OVERLAP):
            texts.append(chunk)
            metadata.append({"page": page_num})

    print(f"📄 Total Chunks: {len(texts)}")

    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
 
    # Build FAISS index
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    print("texts", len(texts[170]))
    print("texts", texts[170])


    faiss.write_index(index, INDEX_FILE)
    with open("data/metadata.pkl", "wb") as f:
        pickle.dump({"texts": texts, "metadata": metadata}, f)



    print("✅ Index built and saved!")

if __name__ == "__main__":
    create_index()
