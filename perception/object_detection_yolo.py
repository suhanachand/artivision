from ultralytics import YOLO

class YoloObjectDetector:
    def __init__(self, model_path="yolov8n.pt", hazard_labels=None):
        self.model = YOLO(model_path)
        self.hazard_labels = hazard_labels or ["ditch", "hole", "stairs", "car", "bus"]

    def detect(self, frame):
        results = self.model(frame)[0]
        objects = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            label = results.names[cls_id]
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            is_hazard = label in self.hazard_labels
            objects.append({
                "id": f"obj_{len(objects)+1}",
                "label": label,
                "confidence": conf,
                "bbox": [x1, y1, x2, y2],
                "is_hazard": is_hazard
            })
        return objects
