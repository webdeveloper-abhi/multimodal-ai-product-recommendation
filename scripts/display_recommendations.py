
import sys
from pathlib import Path

import faiss
import numpy as np

# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT))

IMAGE_DIR = PROJECT_ROOT / "data/raw/fashion/images"
INDEX_PATH = PROJECT_ROOT / "vector_store/products.index"
IDS_PATH = PROJECT_ROOT / "vector_store/product_ids.npy"
CSV_PATH = PROJECT_ROOT / "data/raw/fashion/styles.csv"

# --------------------------------------------------
# 2. Import project modules
# --------------------------------------------------

from backend.models.clip_encoder import CLIPEncoder
from backend.services.catalog_service import CatalogService

# --------------------------------------------------
# 3. Load FAISS index
# --------------------------------------------------

print("Loading FAISS index...")

index = faiss.read_index(str(INDEX_PATH))

product_ids = np.load(IDS_PATH)

print("FAISS vectors:", index.ntotal)
print("Product IDs:", len(product_ids))

# --------------------------------------------------
# 4. Load product catalog
# --------------------------------------------------

print("\nLoading product catalog...")

catalog = CatalogService(CSV_PATH)
catalog.load_catalog()

# --------------------------------------------------
# 5. Select query image
# --------------------------------------------------

query_image = IMAGE_DIR / "10000.jpg"

if not query_image.exists():
    raise FileNotFoundError(
        f"Query image not found: {query_image}"
    )

print("\nQuery image:", query_image.name)

# --------------------------------------------------
# 6. Generate CLIP image embedding
# --------------------------------------------------

print("\nLoading CLIP model...")

clip = CLIPEncoder()

print("Generating image embedding...")

query_embedding = clip.encode_image(str(query_image))

query_embedding = np.asarray(
    [query_embedding],
    dtype="float32"
)

faiss.normalize_L2(query_embedding)

# --------------------------------------------------
# 7. Search similar products
# --------------------------------------------------

print("\nSearching similar products...")

# Fetch one extra result because we exclude the query itself
search_count = min(10, index.ntotal)

distances, indices = index.search(
    query_embedding,
    search_count
)

# --------------------------------------------------
# 8. Display recommendations
# --------------------------------------------------

print("\n========== RECOMMENDED PRODUCTS ==========\n")

recommendation_count = 0
top_k = 5

for score, idx in zip(distances[0], indices[0]):

    if idx == -1:
        continue

    product_id = str(product_ids[idx])

    # Exclude the original query product
    if product_id == query_image.stem:
        continue

    product = catalog.get_product(product_id)

    if product is None:
        continue

    recommendation_count += 1

    image_path = IMAGE_DIR / f"{product_id}.jpg"

    print(f"Rank: {recommendation_count}")
    print("Product ID:", product_id)
    print("Name:", product["name"])
    print("Category:", product["category"])
    print("Subcategory:", product["subcategory"])
    print("Article type:", product["article_type"])
    print("Colour:", product["color"])
    print("Gender:", product["gender"])
    print("Similarity:", round(float(score), 4))
    print("Image:", image_path)
    print("-" * 55)

    if recommendation_count == top_k:
        break

if recommendation_count == 0:
    print("No recommendations found.")

print("\nTotal recommendations:", recommendation_count)
