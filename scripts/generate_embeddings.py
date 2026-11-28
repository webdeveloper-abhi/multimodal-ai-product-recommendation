import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.embedding_service import EmbeddingService


def main():
    image_dir = (
        PROJECT_ROOT / "data" / "raw" / "fashion" / "images"
    )

    output_file = (
        PROJECT_ROOT / "data" / "processed" /
        "product_embeddings.npz"
    )

    service = EmbeddingService()

    # None means process ALL available images
    service.generate_embeddings(
        image_dir=image_dir,
        output_file=output_file,
        max_images=None
    )


if __name__ == "__main__":
    main()