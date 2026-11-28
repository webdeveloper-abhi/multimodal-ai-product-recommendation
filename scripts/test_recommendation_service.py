
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.recommendation_service import (
    RecommendationService
)

# Initialize engine
recommender = RecommendationService()

recommender.initialize(
    PROJECT_ROOT / "data/processed/product_embeddings.npz"
)

# --------------------------------------------------
# Test 1: Image-only recommendation
# --------------------------------------------------

print("\n========== IMAGE-ONLY SEARCH ==========")

results = recommender.recommend(
    image_path=PROJECT_ROOT / "data/raw/fashion/images/10000.jpg",
    top_k=5
)

for product in results:
    print(
        product["name"],
        "|",
        product["color"],
        "|",
        round(product["similarity"], 4)
    )

# --------------------------------------------------
# Test 2: Text-only recommendation
# --------------------------------------------------

print("\n========== TEXT-ONLY SEARCH ==========")

results = recommender.recommend(
    caption="Black casual shoes for men",
    top_k=5
)

for product in results:
    print(
        product["name"],
        "|",
        product["color"],
        "|",
        round(product["similarity"], 4)
    )

# --------------------------------------------------
# Test 3: Multimodal recommendation
# --------------------------------------------------

print("\n========== MULTIMODAL SEARCH ==========")

results = recommender.recommend(
    image_path=PROJECT_ROOT / "data/raw/fashion/images/10000.jpg",
    caption="A white casual skirt for women",
    image_weight=0.7,
    text_weight=0.3,
    top_k=5
)

for product in results:
    print(
        product["name"],
        "|",
        product["color"],
        "|",
        round(product["similarity"], 4)
    )

# --------------------------------------------------
# Test 4: Metadata filtering
# --------------------------------------------------

print("\n========== FILTERED SEARCH ==========")

results = recommender.recommend(
    caption="Casual fashion clothing",
    category="Apparel",
    color="White",
    top_k=5
)

for product in results:
    print(
        product["name"],
        "|",
        product["category"],
        "|",
        product["color"],
        "|",
        round(product["similarity"], 4)
    )
