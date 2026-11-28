
import sys
from pathlib import Path
import numpy as np
import faiss

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Load generated embeddings
data = np.load(
    PROJECT_ROOT / "data/processed/product_embeddings.npz"
)

embeddings = data["embeddings"].astype("float32")
product_ids = data["product_ids"]

print("Embeddings shape:", embeddings.shape)
print("Products:", len(product_ids))

# Normalize vectors
faiss.normalize_L2(embeddings)

# Create FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)

# Add vectors
index.add(embeddings)

# Save index
output_path = PROJECT_ROOT / "vector_store/products.index"
output_path.parent.mkdir(parents=True, exist_ok=True)

faiss.write_index(index, str(output_path))

# Save corresponding product IDs
np.save(
    PROJECT_ROOT / "vector_store/product_ids.npy",
    product_ids
)

print("\nFAISS index created successfully!")
print("Vectors stored:", index.ntotal)
print("Index dimension:", index.d)
print("Saved:", output_path)
