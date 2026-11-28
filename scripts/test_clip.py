
import numpy as np

from backend.models.clip_encoder import CLIPEncoder

clip = CLIPEncoder()

image_path = "data/processed/test.jpg"

# Generate image embedding
image_embedding = clip.encode_image(image_path)

# Different candidate captions
captions = [
    "A person wearing fashionable clothes",
    "A person wearing a black leather jacket",
    "A person wearing a red dress",
    "A person wearing a white shirt",
    "A person wearing blue jeans"
]

print("\nImage-text similarity results:\n")

results = []

for caption in captions:

    text_embedding = clip.encode_text(caption)

    similarity = np.dot(
        image_embedding,
        text_embedding
    )

    results.append((caption, float(similarity)))

# Sort by similarity
results.sort(key=lambda x: x[1], reverse=True)

for caption, score in results:
    print(f"{score:.4f}  |  {caption}")

print("\nBest matching caption:")
print(results[0][0])
