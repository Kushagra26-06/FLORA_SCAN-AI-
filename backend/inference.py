"""
Unified Inference Pipeline - Integrates all models for comprehensive plant analysis
"""

import sys
import torch
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
import json
from typing import Dict, Optional
import pandas as pd

# Add parent directory to path for config import
sys.path.insert(0, str(Path(__file__).parent))
from config import (
    CHECKPOINTS_DIR, PROCESSED_DIR, PLANT_SPECIES, PLANT_CATEGORIES,
    SEVERITY_LEVELS, RISK_LEVELS, INFERENCE_CONFIDENCE_THRESHOLD
)


class PlantAnalyzer:
    """Unified analyzer combining all models"""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # Model placeholders
        self.efficientnet = None
        self.binary_classifier = None
        self.yolo = None
        self.unet = None
        self.severity_model = None
        self.risk_model = None

        # Load all models
        self.load_models()

    def load_models(self):
        """Load all trained models"""
        print("Loading models...")

        # Load EfficientNet
        try:
            from models.efficientnet_classifier import EfficientNetTrainer
            # Get number of classes from label mapping
            with open(PROCESSED_DIR / "classification" / "label_mapping.json", "r") as f:
                label_mapping = json.load(f)
            num_classes = len(label_mapping)

            self.efficientnet = EfficientNetTrainer(num_classes=num_classes)
            self.efficientnet.load_checkpoint("best_model.pth")
            print("  [OK] EfficientNet loaded")
        except Exception as e:
            print(f"  [X] EfficientNet not loaded: {e}")

        # Load Binary Health Classifier (healthy vs diseased)
        try:
            binary_ckpt = CHECKPOINTS_DIR / "binary_best_model.pth"
            if binary_ckpt.exists():
                from models.binary_classifier import BinaryTrainer
                self.binary_classifier = BinaryTrainer()
                self.binary_classifier.load_checkpoint("binary_best_model.pth")
                print("  [OK] Binary health classifier loaded")
        except Exception as e:
            print(f"  [X] Binary health classifier not loaded: {e}")

        # Skip YOLO and U-Net for now (not trained)
        print("  [SKIP] YOLO (not trained)")
        print("  [SKIP] U-Net (not trained)")

        # Load ML models
        try:
            from models.ml_models import SeverityClassifier, RiskPredictor
            self.severity_model = SeverityClassifier()
            self.severity_model.load(CHECKPOINTS_DIR / "severity_model.pkl")
            print("  [OK] Severity model loaded")

            self.risk_model = RiskPredictor()
            self.risk_model.load(CHECKPOINTS_DIR / "risk_model.pkl")
            print("  [OK] Risk model loaded")
        except Exception as e:
            print(f"  [X] ML models not loaded: {e}")

        print("Model loading complete!")

    def is_plant_image(self, image_path: str) -> tuple[bool, float]:
        """
        Check if image appears to be a plant using green color detection.
        Returns (is_plant, green_ratio)
        """
        img = cv2.imread(image_path)
        if img is None:
            return False, 0.0

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # Define green color range in HSV (expanded for diseased leaves)
        # Green typically has Hue around 60-120 in HSV (0-180 scale)
        # Expanded range to include yellow-green and brownish-green
        lower_green = np.array([25, 30, 30])
        upper_green = np.array([95, 255, 255])
        
        # Create mask for green pixels
        green_mask = cv2.inRange(hsv, lower_green, upper_green)
        
        # Calculate ratio of green pixels
        green_pixels = np.count_nonzero(green_mask)
        total_pixels = img.shape[0] * img.shape[1]
        green_ratio = green_pixels / total_pixels
        
        # Consider it a plant if at least 5% of pixels are green (lowered for diseased leaves)
        is_plant = green_ratio >= 0.05
        
        return is_plant, green_ratio

    def extract_features(self, image_path: str) -> Dict:
        """Extract features for ML models"""
        img = cv2.imread(image_path)
        if img is None:
            return None

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # Color statistics
        mean_hsv = np.mean(hsv, axis=(0, 1))
        std_hsv = np.std(hsv, axis=(0, 1))

        # Texture (using simple gradient)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_mag = np.sqrt(grad_x**2 + grad_y**2)

        return {
            "mean_h": float(mean_hsv[0]),
            "mean_s": float(mean_hsv[1]),
            "mean_v": float(mean_hsv[2]),
            "std_h": float(std_hsv[0]),
            "std_s": float(std_hsv[1]),
            "std_v": float(std_hsv[2]),
            "gradient_mean": float(np.mean(gradient_mag)),
            "gradient_std": float(np.std(gradient_mag)),
        }

    def analyze(self, image_path: str) -> Dict:
        """Run complete analysis on an image"""
        print(f"\nAnalyzing: {image_path}")

        result = {
            "image_path": image_path,
            "plant_info": {},
            "classification": {},
            "detection": {"skipped": True, "reason": "YOLO not trained"},
            "segmentation": {"skipped": True, "reason": "U-Net not trained"},
            "severity": {},
            "risk": {},
            "visible_parts": [],
            "suitable_for_analysis": True,
            "recommendations": []
        }

        # First check: Green color detection to filter non-plant images
        is_plant, green_ratio = self.is_plant_image(image_path)
        print(f"Green color detection: {green_ratio:.2%} green pixels")
        
        if not is_plant:
            result["classification"] = {
                "error": "not_plant",
                "message": "Image does not appear to be a plant. Please upload a valid plant image.",
                "green_ratio": green_ratio
            }
            result["plant_info"] = {
                "species": "unknown",
                "category": "unknown",
                "health_status": "unknown",
                "confidence": 0.0
            }
            result["suitable_for_analysis"] = False
            result["visible_parts"] = []
            result["recommendations"] = [{
                "priority": "high",
                "action": "Upload a valid plant image",
                "description": "The uploaded image does not contain sufficient green content characteristic of plants. Please upload a clear image of a plant leaf."
            }]
            return result

        # 1. Classification (EfficientNet + Binary Health Classifier)
        binary_result = None
        if self.binary_classifier:
            try:
                binary_result = self.binary_classifier.predict(image_path)
            except Exception as e:
                print(f"Binary classification error: {e}")

        if self.efficientnet:
            try:
                class_result = self.efficientnet.predict(image_path)
                if binary_result:
                    class_result["health"] = binary_result["health"]
                    class_result["confidence"] = binary_result["confidence"]
                    class_result["binary_probabilities"] = binary_result["all_probabilities"]

                confidence = class_result.get("confidence", 0)
                
                # Reject if confidence is below threshold (likely not a plant image)
                if confidence < INFERENCE_CONFIDENCE_THRESHOLD:
                    result["classification"] = {
                        "error": "low_confidence",
                        "message": "Image does not appear to be a valid plant image. Confidence too low.",
                        "confidence": confidence,
                        "threshold": INFERENCE_CONFIDENCE_THRESHOLD
                    }
                    result["plant_info"] = {
                        "species": "unknown",
                        "category": "unknown",
                        "health_status": "unknown",
                        "confidence": confidence
                    }
                    result["suitable_for_analysis"] = False
                    result["visible_parts"] = []
                    result["recommendations"] = [{
                        "priority": "high",
                        "action": "Upload a valid plant image",
                        "description": "The uploaded image does not match any known plant species in our database. Please upload a clear image of a plant leaf."
                    }]
                    return result
                
                result["classification"] = class_result
                result["plant_info"] = {
                    "species": class_result["species"],
                    "category": PLANT_CATEGORIES.get(class_result["species"], "unknown"),
                    "health_status": class_result["health"],
                    "confidence": class_result["confidence"]
                }
            except Exception as e:
                print(f"Classification error: {e}")
                result["classification"]["error"] = str(e)

        # 2. Detection (YOLO) - skipped
        # 3. Segmentation (U-Net) - skipped

        # 4. Extract features for ML models
        features = self.extract_features(image_path)
        if features:
            # Add species and health from classification
            if result["classification"]:
                features["species"] = result["classification"]["species"]
                features["health"] = result["classification"]["health"]
            else:
                # Default values if classification failed
                features["species"] = "unknown"
                features["health"] = "unknown"

            # 5. Severity Assessment (Random Forest)
            if self.severity_model and self.severity_model.fitted:
                try:
                    severity_result = self.severity_model.predict(features)
                    result["severity"] = severity_result
                except Exception as e:
                    print(f"Severity error: {e}")
                    # Fallback: estimate severity from confidence
                    result["severity"] = self.estimate_severity(class_result)
            else:
                # Estimate severity from confidence
                result["severity"] = self.estimate_severity(class_result)

            # 6. Risk Prediction (XGBoost)
            if self.risk_model and self.risk_model.fitted:
                try:
                    risk_result = self.risk_model.predict(features)
                    result["risk"] = risk_result
                except Exception as e:
                    print(f"Risk prediction error: {e}")
                    # Fallback: estimate risk from confidence and health
                    result["risk"] = self.estimate_risk(class_result)
            else:
                # Estimate risk from confidence and health
                result["risk"] = self.estimate_risk(class_result)

        # 7. Determine visible parts (simplified - based on classification)
        result["visible_parts"] = ["leaf"]  # Default to leaf as per dataset

        # 8. Check if suitable for analysis
        confidence = result["classification"].get("confidence", 0)
        result["suitable_for_analysis"] = confidence >= INFERENCE_CONFIDENCE_THRESHOLD

        # 9. Generate recommendations
        result["recommendations"] = self.generate_recommendations(result)

        return result

    def estimate_severity(self, class_result):
        """Estimate severity from EfficientNet confidence and health status"""
        health = class_result.get("health", "healthy")
        confidence = class_result.get("confidence", 0.5)

        if health == "healthy":
            return {
                "severity": "mild",
                "confidence": 0.9,
                "all_probabilities": {
                    "mild": 0.9,
                    "moderate": 0.08,
                    "severe": 0.02,
                    "critical": 0.0
                }
            }
        else:
            # Diseased - severity based on confidence
            if confidence > 0.8:
                return {
                    "severity": "mild",
                    "confidence": confidence,
                    "all_probabilities": {
                        "mild": 0.6,
                        "moderate": 0.3,
                        "severe": 0.08,
                        "critical": 0.02
                    }
                }
            elif confidence > 0.5:
                return {
                    "severity": "moderate",
                    "confidence": confidence,
                    "all_probabilities": {
                        "mild": 0.2,
                        "moderate": 0.5,
                        "severe": 0.25,
                        "critical": 0.05
                    }
                }
            else:
                return {
                    "severity": "severe",
                    "confidence": confidence,
                    "all_probabilities": {
                        "mild": 0.1,
                        "moderate": 0.2,
                        "severe": 0.5,
                        "critical": 0.2
                    }
                }

    def estimate_risk(self, class_result):
        """Estimate risk from EfficientNet confidence and health status"""
        health = class_result.get("health", "healthy")
        species = class_result.get("species", "unknown")
        confidence = class_result.get("confidence", 0.5)

        if health == "healthy":
            return {
                "risk": "low",
                "confidence": 0.95,
                "all_probabilities": {
                    "low": 0.9,
                    "medium": 0.08,
                    "high": 0.02,
                    "very_high": 0.0
                }
            }
        else:
            # Diseased - risk based on species and confidence
            high_risk_species = ["mango", "guava", "lemon"]
            if species in high_risk_species:
                return {
                    "risk": "high",
                    "confidence": confidence,
                    "all_probabilities": {
                        "low": 0.1,
                        "medium": 0.2,
                        "high": 0.5,
                        "very_high": 0.2
                    }
                }
            else:
                return {
                    "risk": "medium",
                    "confidence": confidence,
                    "all_probabilities": {
                        "low": 0.3,
                        "medium": 0.4,
                        "high": 0.2,
                        "very_high": 0.1
                    }
                }

    def generate_recommendations(self, analysis_result: Dict) -> list:
        """Generate treatment recommendations based on analysis"""
        recommendations = []

        health_status = analysis_result.get("plant_info", {}).get("health_status", "unknown")
        severity = analysis_result.get("severity", {}).get("severity", "unknown")
        risk = analysis_result.get("risk", {}).get("risk", "unknown")

        if health_status == "healthy":
            recommendations.append({
                "priority": "low",
                "action": "Continue regular care routine",
                "description": "Plant appears healthy. Maintain current watering, fertilization, and pruning schedule."
            })
        else:
            # Disease-specific recommendations
            if severity in ["moderate", "severe", "critical"]:
                recommendations.append({
                    "priority": "high",
                    "action": "Isolate affected plant",
                    "description": "Separate from other plants to prevent disease spread."
                })

            if severity == "mild":
                recommendations.append({
                    "priority": "medium",
                    "action": "Apply organic fungicide",
                    "description": "Use neem oil or copper-based fungicide as a preventive measure."
                })
            elif severity == "moderate":
                recommendations.append({
                    "priority": "high",
                    "action": "Apply targeted fungicide treatment",
                    "description": "Use appropriate fungicide based on identified disease symptoms."
                })
            elif severity in ["severe", "critical"]:
                recommendations.append({
                    "priority": "critical",
                    "action": "Intensive treatment required",
                    "description": "Consider removing severely affected parts. Apply systemic fungicide and monitor closely."
                })

            if risk in ["high", "very_high"]:
                recommendations.append({
                    "priority": "high",
                    "action": "Monitor nearby plants",
                    "description": "Regularly inspect neighboring plants for early signs of infection."
                })

        return recommendations

    def analyze_batch(self, image_paths: list) -> list:
        """Analyze multiple images"""
        results = []
        for path in image_paths:
            result = self.analyze(path)
            results.append(result)
        return results


if __name__ == "__main__":
    # Test the analyzer
    analyzer = PlantAnalyzer()

    # Test with a sample image
    test_image = "A Database of Leaf Images/Mango (P0)/diseased"  # Update with actual path
    # result = analyzer.analyze(test_image)
    # print(json.dumps(result, indent=2))
