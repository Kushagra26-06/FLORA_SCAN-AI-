"""
Main Training Script - Runs the complete training pipeline
Usage: python backend/train.py
"""

import sys
from pathlib import Path

# Add backend to path
backend_dir = Path(__file__).parent
sys.path.insert(0, str(backend_dir))

from config import LOGS_DIR
from data_preprocessing import DataPreprocessor


def print_section(title):
    """Print a formatted section header"""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def run_preprocessing():
    """Step 1: Data Preprocessing"""
    print_section("STEP 1: DATA PREPROCESSING")
    preprocessor = DataPreprocessor()
    preprocessor.run_full_pipeline()


def train_efficientnet():
    """Step 2: Train EfficientNet Classifier"""
    print_section("STEP 2: TRAINING EFFICIENTNET CLASSIFIER")
    from models.efficientnet_classifier import EfficientNetTrainer
    import json

    # Load label mapping to get number of classes
    from config import PROCESSED_DIR
    base_dir = PROCESSED_DIR / "classification"
    with open(base_dir / "label_mapping.json", "r") as f:
        label_mapping = json.load(f)
    num_classes = len(label_mapping)

    print(f"Number of classes: {num_classes}")

    trainer = EfficientNetTrainer(num_classes=num_classes)
    trainer.train(epochs=50)  # Can be adjusted


def train_yolo():
    """Step 3: Train YOLO Detector"""
    print_section("STEP 3: TRAINING YOLO DETECTOR")
    from models.yolo_detector import YOLODetector

    detector = YOLODetector()
    detector.load_model()
    detector.train()


def train_unet():
    """Step 4: Train U-Net Segmentation"""
    print_section("STEP 4: TRAINING U-NET SEGMENTATION")
    from models.unet_segmentation import UNetTrainer
    from config import UNetConfig

    trainer = UNetTrainer(num_classes=UNetConfig.NUM_CLASSES)
    trainer.train(epochs=50)


def train_ml_models():
    """Step 5: Train ML Models (Random Forest, XGBoost)"""
    print_section("STEP 5: TRAINING ML MODELS")
    from models.ml_models import train_ml_models

    train_ml_models()


def main():
    """Run the complete training pipeline"""
    print_section("FLORASCAN AI - COMPLETE TRAINING PIPELINE")
    print("\nThis will train all 5 models in sequence:")
    print("  1. Data Preprocessing")
    print("  2. EfficientNet (Classification)")
    print("  3. YOLO (Detection)")
    print("  4. U-Net (Segmentation)")
    print("  5. Random Forest + XGBoost (Severity & Risk)")
    print("\nPress Ctrl+C to cancel at any time.\n")

    input("Press Enter to start training...")

    try:
        # Step 1: Preprocessing
        run_preprocessing()

        # Step 2: EfficientNet
        train_efficientnet()

        # Step 3: YOLO
        train_yolo()

        # Step 4: U-Net
        train_unet()

        # Step 5: ML Models
        train_ml_models()

        print_section("TRAINING COMPLETE!")
        print("\nAll models have been trained and saved to the checkpoints directory.")
        print("You can now start the API server with: python backend/api.py")

    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
    except Exception as e:
        print(f"\n\nError during training: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
