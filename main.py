from flask import Flask, request, jsonify
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
import os

INDEX_FILE = os.path.join("data", "faiss_index.bin")
METADATA_FILE = os.path.join("data", "metadata.pkl")

print("🔄 Loading model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

print("🔄 Loading FAISS index (memory-mapped)...")
index = faiss.read_index(INDEX_FILE, faiss.IO_FLAG_MMAP)

print("🔄 Loading metadata...")
with open(METADATA_FILE, "rb") as f:
    data = pickle.load(f)

texts = data["texts"]
metadata = data["metadata"]

app = Flask(__name__)

@app.route("/search", methods=["POST"])
def search_endpoint():
    body = request.get_json()
    query = body.get("query", "")
    k = int(body.get("k", 3))

    if not query:
        return jsonify({"error": "Query is required"}), 400

    embedding = model.encode([query], convert_to_numpy=True)
    distances, indices = index.search(embedding, k)

    results = []
    for idx, dist in zip(indices[0], distances[0]):
        results.append({
            "page": metadata[idx]["page"],
            "text": texts[idx],
            "score": float(dist)
        })

    return jsonify({"query": query, "results": results})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050, debug=True)
