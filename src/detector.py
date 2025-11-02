

---

# 4) `src/detector.py`  
(Handles model load + inference; returns normalized detections)
```python
# src/detector.py
from ultralytics import YOLO
import numpy as np

class Detector:
    def __init__(self, model_path="yolov8n.pt", conf_thresh=0.35):
        """
        model_path: model file or model alias. yolov8n.pt will be downloaded by ultralytics if not present.
        conf_thresh: confidence threshold to keep predictions
        """
        self.model = YOLO(model_path)
        self.conf_thresh = conf_thresh

    def predict(self, frame):
        """
        frame: BGR numpy array (as OpenCV uses)
        returns: list of detections, each detection is dict:
          {"label": str, "conf": float, "bbox": [x1,y1,x2,y2], "center": (cx,cy), "area": area}
        """
        # Ultralytics accepts BGR; return result
        results = self.model(frame, imgsz=640, verbose=False)  # batch size 1
        detections = []
        if len(results) == 0:
            return detections
        res = results[0]
        boxes = res.boxes
        if boxes is None:
            return detections
        for b in boxes:
            conf = float(b.conf.cpu().numpy()) if hasattr(b, "conf") else float(b.conf)
            if conf < self.conf_thresh:
                continue
            cls = int(b.cls.cpu().numpy()) if hasattr(b, "cls") else int(b.cls)
            label = self.model.names.get(cls, str(cls))
            xyxy = b.xyxy.cpu().numpy().tolist()[0] if hasattr(b.xyxy, "cpu") else b.xyxy.tolist()
            x1, y1, x2, y2 = [int(x) for x in xyxy]
            w = x2 - x1
            h = y2 - y1
            cx = x1 + w // 2
            cy = y1 + h // 2
            area = w * h
            detections.append({
                "label": label,
                "conf": conf,
                "bbox": [x1, y1, x2, y2],
                "center": (cx, cy),
                "area": area,
                "w": w, "h": h
            })
        return detections
