
import cv2

from backend.models.object_detector import ObjectDetector

# Initialize YOLO
detector = ObjectDetector()

image_path = "data/processed/test.jpg"

# Run object detection
detections = detector.detect(image_path)

# Load original image
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(f"Could not load image: {image_path}")

# Draw bounding boxes
for item in detections:

    x1, y1, x2, y2 = map(int, item["bbox"])

    label = f'{item["class"]}: {item["confidence"]:.2f}'

    # Draw rectangle
    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        3
    )

    # Draw label
    cv2.putText(
        image,
        label,
        (x1, max(y1 - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

# Save output
output_path = "data/processed/detection_result.jpg"

cv2.imwrite(output_path, image)

print("Detected objects:", len(detections))
print("Output saved at:", output_path)
