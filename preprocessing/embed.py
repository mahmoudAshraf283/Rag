import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

# Load chunks
with open("chunks.txt", "r", encoding="utf-8") as f:
    chunks = [line.strip() for line in f if line.strip()]

# Encode
embeddings = model.encode(chunks, convert_to_numpy=True)

# Save
np.save("embeddings.npy", embeddings)
print(f"✅ Saved {len(embeddings)} embeddings to embeddings.npy")
