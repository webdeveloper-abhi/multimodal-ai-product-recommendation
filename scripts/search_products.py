
import sys
from pathlib import Path

import faiss
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load FAISS index
index = faiss.read_index(
    str(PROJECT_ROOT / "vector_store/products.index")
)

# Load product IDs
product_ids = np.load(
    PROJECT_ROOT / "vector_store/product_ids.npy"
)

# Load CLIP encoder
sys.path.insert(0, str(PROJECT_ROOT))

from backend.models.clip_encoder import CLIPEncoder

clip = CLIPEncoder()

# Select an existing product image as query
image_dir = PROJECT_ROOT / "data/raw/fashion/images"
query_image = next(image_dir.glob("*.jpg"))

print("Query image:", query_image.name)

# Generate query embedding
query_embedding = clip.encode_image(str(query_image))
query_embedding = np.asarray(
    [query_embedding], dtype="float32"
)

faiss.normalize_L2(query_embedding)

# Search top 5 similar products
distances, indices = index.search(query_embedding, 5)

print("\nTop 5 similar products:\n")

for rank, (score, idx) in enumerate(
    zip(distances[0], indices[0]), start=1
):
    print(
        f"Rank: {rank} | "
        f"Product ID: {product_ids[idx]} | "
        f"Similarity: {score:.4f}"
    )
