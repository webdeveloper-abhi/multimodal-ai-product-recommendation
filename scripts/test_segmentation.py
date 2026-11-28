
import cv2
from ultralytics import SAM

from backend.models.object_detector import ObjectDetector

image_path = "data/processed/test.jpg"

# 1. Detect objects using YOLO
detector = ObjectDetector()
detections = detector.detect(image_path)

if not detections:
    raise RuntimeError("YOLO did not detect any objects.")

# 2. Extract bounding boxes
boxes = [item["bbox"] for item in detections]

print("Bounding boxes:", boxes)

# 3. Load MobileSAM
sam = SAM("mobile_sam.pt")

# 4. Segment detected objects using bounding boxes
results = sam.predict(
    source=image_path,
    bboxes=boxes,
    device="cpu",
    imgsz=640,
    verbose=False
)

# 5. Load original image
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(image_path)

# 6. Save individual segmentation masks and transparent cutouts
if results[0].masks is None:
    raise RuntimeError("SAM did not generate any masks.")

masks = results[0].masks.data.cpu().numpy()

for index, mask in enumerate(masks):

    # Convert mask to 8-bit image
    mask = (mask > 0).astype("uint8") * 255

    # Resize mask if necessary
    if mask.shape != image.shape[:2]:
        mask = cv2.resize(
            mask,
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

    # Save binary mask
    cv2.imwrite(
        f"data/processed/mask_{index + 1}.png",
        mask
    )

    # Apply mask as alpha channel
    bgra = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = mask

    # Save transparent object image
    cv2.imwrite(
        f"data/processed/segmented_{index + 1}.png",
        bgra
    )

# 7. Save visualization
visualization = results[0].plot()

cv2.imwrite(
    "data/processed/segmentation_result.jpg",
    visualization
)

print("Segmentation completed!")
print("Number of masks:", len(masks))
