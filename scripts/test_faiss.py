
import faiss
import numpy as np

# Create sample product embeddings
np.random.seed(42)

product_embeddings = np.random.random(
    (5, 512)
).astype("float32")

# Normalize vectors for cosine similarity
faiss.normalize_L2(product_embeddings)

# Create FAISS index
dimension = 512

index = faiss.IndexFlatIP(dimension)

# Add product embeddings
index.add(product_embeddings)

print("Total vectors stored:", index.ntotal)

# Generate a query vector
query_embedding = np.random.random(
    (1, 512)
).astype("float32")

faiss.normalize_L2(query_embedding)

# Search for top 3 similar products
distances, indices = index.search(
    query_embedding,
    3
)

print("\nSearch results:")

for i in range(3):
    print(
        f"Product ID: {indices[0][i]}, "
        f"Similarity: {distances[0][i]:.4f}"
    )
