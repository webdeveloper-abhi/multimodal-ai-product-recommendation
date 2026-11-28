
import faiss
import numpy as np


class VectorSearch:

    def __init__(self, dimension=512):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.product_ids = None

    def build_index(self, embeddings, product_ids):

        embeddings = np.asarray(
            embeddings,
            dtype="float32"
        )

        faiss.normalize_L2(embeddings)

        self.index.add(embeddings)

        self.product_ids = np.asarray(product_ids)

        print("FAISS index created!")
        print("Total products:", self.index.ntotal)

    def search(self, query_embedding, top_k=5):

        query_embedding = np.asarray(
            [query_embedding],
            dtype="float32"
        )

        faiss.normalize_L2(query_embedding)

        distances, indices = self.index.search(
            query_embedding,
            top_k
        )

        results = []

        for score, idx in zip(distances[0], indices[0]):

            if idx == -1:
                continue

            results.append({
                "product_id": str(self.product_ids[idx]),
                "similarity": float(score)
            })

        return results
