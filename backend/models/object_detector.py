from ultralytics import YOLO


class ObjectDetector:

    def __init__(self, model_name="yolo11n.pt"):
        self.model = YOLO(model_name)

    def detect(self, image_path, confidence=0.25):

        results = self.model.predict(
            source=image_path,
            conf=confidence,
            verbose=False
        )

        detections = []

        for result in results:
            for box in result.boxes:

                class_id = int(box.cls[0])

                detections.append({
                    "class": self.model.names[class_id],
                    "confidence": float(box.conf[0]),
                    "bbox": box.xyxy[0].tolist()
                })

        return detections