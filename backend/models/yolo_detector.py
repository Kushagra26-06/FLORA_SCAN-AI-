"""
YOLO Detector for Plant Disease Region Detection
"""

import sys
from pathlib import Path
from ultralytics import YOLO
import yaml

# Add parent directory to path for config import
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    CHECKPOINTS_DIR, LOGS_DIR, YOLOConfig, PROCESSED_DIR
)


class YOLODetector:
    """YOLO-based detector for plant disease regions"""

    def __init__(self):
        self.device = "cuda" if YOLOConfig.IMAGE_SIZE > 0 else "cpu"
        self.model = None
        self.data_yaml = PROCESSED_DIR / "yolo" / "data.yaml"

    def load_model(self, model_path=None):
        """Load or initialize YOLO model"""
        if model_path and Path(model_path).exists():
            self.model = YOLO(model_path)
            print(f"Loaded existing model: {model_path}")
        else:
            self.model = YOLO(YOLOConfig.MODEL_NAME)
            print(f"Initialized new model: {YOLOConfig.MODEL_NAME}")

    def train(self):
        """Train YOLO model"""
        if not self.data_yaml.exists():
            raise FileNotFoundError(f"Data YAML not found: {self.data_yaml}")

        print("Starting YOLO training...")
        print(f"Data config: {self.data_yaml}")
        print(f"Epochs: {YOLOConfig.EPOCHS}")
        print(f"Image size: {YOLOConfig.IMAGE_SIZE}")
        print(f"Batch size: {YOLOConfig.BATCH_SIZE}")

        results = self.model.train(
            data=str(self.data_yaml),
            epochs=YOLOConfig.EPOCHS,
            imgsz=YOLOConfig.IMAGE_SIZE,
            batch=YOLOConfig.BATCH_SIZE,
            lr0=YOLOConfig.LEARNING_RATE,
            device=self.device,
            project=str(CHECKPOINTS_DIR / "yolo"),
            name="plant_detector",
            exist_ok=True,
            patience=20,
            save=True,
            plots=True
        )

        # Save the best model
        best_model_path = CHECKPOINTS_DIR / "yolo" / "plant_detector" / "weights" / "best.pt"
        if best_model_path.exists():
            final_path = CHECKPOINTS_DIR / "yolo_best.pt"
            import shutil
            shutil.copy(best_model_path, final_path)
            print(f"Best model saved to: {final_path}")

        return results

    def validate(self):
        """Validate YOLO model"""
        print("Validating YOLO model...")
        metrics = self.model.val(
            data=str(self.data_yaml),
            split="val",
            device=self.device
        )
        return metrics

    def predict(self, image_path, conf_threshold=0.5):
        """Predict on a single image"""
        if self.model is None:
            self.load_model(CHECKPOINTS_DIR / "yolo_best.pt")

        results = self.model(
            image_path,
            conf=conf_threshold,
            device=self.device
        )

        predictions = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                predictions.append({
                    "class_id": int(box.cls[0]),
                    "class_name": result.names[int(box.cls[0])],
                    "confidence": float(box.conf[0]),
                    "bbox": box.xyxy[0].tolist()  # [x1, y1, x2, y2]
                })

        return {
            "image_path": image_path,
            "detections": predictions,
            "num_detections": len(predictions)
        }

    def export_model(self, format="onnx"):
        """Export model for deployment"""
        export_path = self.model.export(format=format)
        print(f"Model exported to: {export_path}")
        return export_path


if __name__ == "__main__":
    detector = YOLODetector()
    detector.load_model()
    detector.train()
    detector.validate()
