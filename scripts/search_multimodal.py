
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

# Initialize CLIP
clip = CLIPEncoder()

# Inputs
image_path = PROJECT_ROOT / "data/raw/fashion/images/10000.jpg"
caption = "A white casual skirt for women"

# Encode image and text
image_embedding = clip.encode_image(str(image_path))
text_embedding = clip.encode_text(caption)

# Weighted fusion
image_weight = 0.7
text_weight = 0.3

query_embedding = (
    image_weight * image_embedding
    + text_weight * text_embedding
)

# Normalize fused vector
query_embedding = np.asarray(
    [query_embedding],
    dtype="float32"
)

faiss.normalize_L2(query_embedding)

# Search
distances, indices = index.search(query_embedding, 10)

print("\n===== MULTIMODAL RECOMMENDATIONS =====\n")

count = 0

for score, idx in zip(distances[0], indices[0]):

    if idx == -1:
        continue

    product_id = str(product_ids[idx])

    # Exclude original query product
    if product_id == image_path.stem:
        continue

    product = catalog.get_product(product_id)

    if product is None:
        continue

    count += 1

    print(f"Rank: {count}")
    print("Product ID:", product_id)
    print("Name:", product["name"])
    print("Category:", product["category"])
    print("Article type:", product["article_type"])
    print("Colour:", product["color"])
    print("Similarity:", round(float(score), 4))
    print("-" * 45)

    if count == 5:
        break
