from pathlib import Path

import numpy as np

from backend.models.clip_encoder import CLIPEncoder


class EmbeddingService:
    def __init__(self):
        self.clip = CLIPEncoder()

    def generate_embeddings(
        self,
        image_dir,
        output_file,
        max_images=None
    ):
        image_dir = Path(image_dir)

        if not image_dir.exists():
            raise FileNotFoundError(
                f"Image directory not found: {image_dir}"
            )

        # Collect all supported image files
        image_paths = sorted(
            path for path in image_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in [".jpg", ".jpeg", ".png"]
        )

        # Apply a limit only when explicitly provided
        if max_images is not None:
            image_paths = image_paths[:max_images]

        total_images = len(image_paths)

        if total_images == 0:
            raise RuntimeError("No images found in the dataset.")

        embeddings = []
        product_ids = []

        print("=" * 50)
        print("CLIP EMBEDDING GENERATION")
        print("=" * 50)
        print("Total images selected:", total_images)
        print("Processing device:", self.clip.device)

        for index, image_path in enumerate(image_paths, start=1):
            try:
                embedding = self.clip.encode_image(str(image_path))

                embeddings.append(embedding)
                product_ids.append(image_path.stem)

            except Exception as error:
                print(
                    f"Skipping {image_path.name}: {error}"
                )

            # Show progress every 100 images
            if index % 100 == 0 or index == total_images:
                successful = len(embeddings)

                print(
                    f"Processed: {index}/{total_images} "
                    f"| Successful: {successful}"
                )

        if not embeddings:
            raise RuntimeError(
                "No embeddings were generated successfully."
            )

        # Convert embeddings to float32
        embeddings = np.asarray(
            embeddings,
            dtype="float32"
        )

        product_ids = np.asarray(product_ids)

        # Create output directory if necessary
        output_file = Path(output_file)
        output_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # Save embeddings and corresponding product IDs
        np.savez_compressed(
            output_file,
            embeddings=embeddings,
            product_ids=product_ids
        )

        print("\n" + "=" * 50)
        print("EMBEDDING GENERATION COMPLETED")
        print("=" * 50)
        print("Total images:", total_images)
        print("Successful embeddings:", len(embeddings))
        print("Failed images:", total_images - len(embeddings))
        print("Embedding shape:", embeddings.shape)
        print("Saved file:", output_file)