import torch

from PIL import Image
from transformers import CLIPModel, CLIPProcessor


class CLIPEncoder:
    def __init__(self):
        # Automatically select GPU if available
        self.device = (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model_name = "openai/clip-vit-base-patch32"

        print("Loading CLIP model...")
        print("Selected device:", self.device)

        self.processor = CLIPProcessor.from_pretrained(
            self.model_name
        )

        self.model = CLIPModel.from_pretrained(
            self.model_name
        )

        self.model.to(self.device)
        self.model.eval()

        print("CLIP model loaded successfully!")

    def encode_image(self, image_path):
        image = Image.open(image_path).convert("RGB")

        inputs = self.processor(
            images=image,
            return_tensors="pt"
        )

        # Move input tensors to selected device
        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():
            vision_outputs = self.model.vision_model(
                pixel_values=inputs["pixel_values"]
            )

            features = self.model.visual_projection(
                vision_outputs.pooler_output
            )

        # Normalize embedding
        features = features / features.norm(
            dim=-1,
            keepdim=True
        )

        return features.cpu().numpy()[0]

    def encode_text(self, text):
        inputs = self.processor(
            text=[text],
            return_tensors="pt",
            padding=True,
            truncation=True
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():
            text_outputs = self.model.text_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"]
            )

            features = self.model.text_projection(
                text_outputs.pooler_output
            )

        # Normalize embedding
        features = features / features.norm(
            dim=-1,
            keepdim=True
        )

        return features.cpu().numpy()[0]