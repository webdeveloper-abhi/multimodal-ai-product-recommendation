
import numpy as np
from pathlib import Path

from backend.models.clip_encoder import CLIPEncoder
from backend.services.vector_search import VectorSearch
from backend.services.catalog_service import CatalogService


class RecommendationService:

    def __init__(self):
        self.clip = CLIPEncoder()

        self.vector_search = VectorSearch(dimension=512)

        self.catalog = CatalogService(
            "data/raw/fashion/styles.csv"
        )

        self.is_initialized = False

    # --------------------------------------------------
    # 1. Initialize recommendation engine
    # --------------------------------------------------

    def initialize(self, embedding_file):

        data = np.load(embedding_file)

        embeddings = data["embeddings"].copy()
        product_ids = data["product_ids"]

        if len(embeddings) == 0:
            raise ValueError("No product embeddings found.")

        if len(embeddings) != len(product_ids):
            raise ValueError(
                "Embedding count and product ID count do not match."
            )

        self.vector_search.build_index(
            embeddings,
            product_ids
        )

        self.catalog.load_catalog()

        self.is_initialized = True

        print("Recommendation engine ready!")

    # --------------------------------------------------
    # 2. Normalize metadata values for filtering
    # --------------------------------------------------

    @staticmethod
    def matches_filter(product_value, filter_value):

        if filter_value is None:
            return True

        if product_value is None:
            return False

        return (
            str(product_value).strip().lower()
            == str(filter_value).strip().lower()
        )

    # --------------------------------------------------
    # 3. Generate image + text query embedding
    # --------------------------------------------------

    def generate_query_embedding(
        self,
        image_path=None,
        caption=None,
        image_weight=0.7,
        text_weight=0.3
    ):

        if not image_path and not caption:
            raise ValueError(
                "Provide an image, a caption, or both."
            )

        if image_path and caption:

            if image_weight < 0 or text_weight < 0:
                raise ValueError("Weights cannot be negative.")

            if image_weight + text_weight == 0:
                raise ValueError("At least one weight must be positive.")

            image_embedding = self.clip.encode_image(
                str(image_path)
            )

            text_embedding = self.clip.encode_text(
                caption
            )

            query = (
                image_weight * image_embedding
                + text_weight * text_embedding
            )

        elif image_path:

            query = self.clip.encode_image(
                str(image_path)
            )

        else:

            query = self.clip.encode_text(
                caption
            )

        query = np.asarray(
            [query],
            dtype="float32"
        )

        norm = np.linalg.norm(query)

        if norm == 0:
            raise ValueError("Generated query embedding is zero.")

        query /= norm

        return query

    # --------------------------------------------------
    # 4. Main recommendation function
    # --------------------------------------------------

    def recommend(
        self,
        image_path=None,
        caption=None,
        top_k=5,
        category=None,
        color=None,
        article_type=None,
        image_weight=0.7,
        text_weight=0.3,
        exclude_product_id=None
    ):

        if not self.is_initialized:
            raise RuntimeError(
                "Initialize the recommendation engine first."
            )

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        # Automatically exclude the query product
        if image_path and exclude_product_id is None:
            exclude_product_id = Path(image_path).stem

        # Generate query vector
        query = self.generate_query_embedding(
            image_path=image_path,
            caption=caption,
            image_weight=image_weight,
            text_weight=text_weight
        )

        # --------------------------------------------------
        # Search all indexed products
        # --------------------------------------------------

        total_products = self.vector_search.index.ntotal

        if total_products == 0:
            return []

        distances, indices = (
            self.vector_search.index.search(
                query,
                total_products
            )
        )

        recommendations = []

        # --------------------------------------------------
        # Apply metadata filters
        # --------------------------------------------------

        for score, idx in zip(
            distances[0],
            indices[0]
        ):

            if idx == -1:
                continue

            product_id = str(
                self.vector_search.product_ids[idx]
            )

            # Exclude original uploaded product
            if (
                exclude_product_id is not None
                and product_id == str(exclude_product_id)
            ):
                continue

            product = self.catalog.get_product(
                product_id
            )

            if product is None:
                continue

            # Category filter
            if not self.matches_filter(
                product["category"],
                category
            ):
                continue

            # Colour filter
            if not self.matches_filter(
                product["color"],
                color
            ):
                continue

            # Article type filter
            if not self.matches_filter(
                product["article_type"],
                article_type
            ):
                continue

            # Add similarity score
            result = product.copy()

            result["similarity"] = float(score)

            recommendations.append(result)

            if len(recommendations) == top_k:
                break

        return recommendations
