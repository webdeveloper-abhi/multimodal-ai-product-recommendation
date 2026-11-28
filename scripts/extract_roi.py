
import cv2
from pathlib import Path

from backend.models.object_detector import ObjectDetector

detector = ObjectDetector()

image_path = "data/processed/test.jpg"
output_dir = Path("data/processed/rois")
output_dir.mkdir(parents=True, exist_ok=True)

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(image_path)

detections = detector.detect(image_path)

for index, item in enumerate(detections):

    x1, y1, x2, y2 = map(int, item["bbox"])

    # Extract the region of interest
    roi = image[y1:y2, x1:x2]

    output_path = output_dir / f"person_{index + 1}.jpg"

    cv2.imwrite(str(output_path), roi)

    print(f"Saved: {output_path}")

print("ROI extraction completed!")
