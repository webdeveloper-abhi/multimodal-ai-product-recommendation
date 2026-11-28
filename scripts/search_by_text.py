
import sys
from pathlib import Path

import faiss
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.models.clip_encoder import CLIPEncoder
from backend.services.catalog_service import CatalogService

# Load FAISS index
index = faiss.read_index(
    str(PROJECT_ROOT / "vector_store/products.index")
)

product_ids = np.load(
    PROJECT_ROOT / "vector_store/product_ids.npy"
)

# Load catalog
catalog = CatalogService(
    PROJECT_ROOT / "data/raw/fashion/styles.csv"
)
catalog.load_catalog()

# Load CLIP
clip = CLIPEncoder()

# User text query
query_text = "Black casual shoes for men"

# Encode text
query_embedding = clip.encode_text(query_text)
query_embedding = np.asarray(
    [query_embedding], dtype="float32"
)

faiss.normalize_L2(query_embedding)

# Search
distances, indices = index.search(query_embedding, 5)

print("\n===== TEXT-BASED RECOMMENDATIONS =====\n")

for rank, (score, idx) in enumerate(
    zip(distances[0], indices[0]), start=1
):
    product_id = str(product_ids[idx])
    product = catalog.get_product(product_id)

    if product:
        print(f"Rank: {rank}")
        print("Name:", product["name"])
        print("Category:", product["category"])
        print("Article type:", product["article_type"])
        print("Colour:", product["color"])
        print("Similarity:", round(float(score), 4))
        print("-" * 45)
