
from backend.services.recommendation_service import RecommendationService


# Initialize recommendation engine
recommender = RecommendationService()

# Load embeddings and build FAISS index
recommender.initialize(
    "data/processed/product_embeddings.npz"
)

# Test image + text recommendation
results = recommender.recommend(
    image_path="data/processed/test.jpg",
    caption="Casual fashionable clothing",
    top_k=5
)

print("\nRecommended products:\n")

for index, product in enumerate(results, start=1):

    print(f"\nRank {index}")
    print("Product ID:", product["id"])
    print("Name:", product["name"])
    print("Category:", product["category"])
    print("Color:", product["color"])
    print("Similarity:", round(product["similarity"], 4))
