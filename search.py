import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

INDEX_FILE = "data/faiss_index.bin"
METADATA_FILE = "data/metadata.pkl"

model = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index(INDEX_FILE)

with open(METADATA_FILE, "rb") as f:
    data = pickle.load(f)

texts = data["texts"]
metadata = data["metadata"]

def search(query, k=3):
    embedding = model.encode([query], convert_to_numpy=True)
    distances, indices = index.search(embedding, k)
    results = []
    for idx, dist in zip(indices[0], distances[0]):
        results.append({
            "chunk": texts[idx],
            "page": metadata[idx]["page"],
            "score": float(dist)
        })
    return results

if __name__ == "__main__":
    while True:
        q = input("\n❓ Ask something (or type 'exit'): ")
        if q.lower() == "exit":
            break

        results = search(q)
        print("\n🔎 Top Matches:")
        for r in results:
            print(f"\n📄 Page {r['page']} (Score: {r['score']:.4f}):\n{r['chunk']}")
