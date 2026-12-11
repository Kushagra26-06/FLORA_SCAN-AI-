"""
Configuration file for FloraScan AI - Hybrid Deep Learning Architecture
"""

import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "A Database of Leaf Images"
BACKEND_DIR = BASE_DIR / "backend"
PROCESSED_DIR = BACKEND_DIR / "processed"
CHECKPOINTS_DIR = BACKEND_DIR / "checkpoints"
LOGS_DIR = BACKEND_DIR / "logs"

# Create directories if they don't exist
for dir_path in [PROCESSED_DIR, CHECKPOINTS_DIR, LOGS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Plant species mapping
PLANT_SPECIES = {
    "Mango (P0)": "mango",
    "Arjun (P1)": "arjun",
    "Alstonia Scholaris (P2)": "alstonia_scholaris",
    "Gauva (P3)": "guava",
    "Jamun (P5)": "jamun",
    "Jatropha (P6)": "jatropha",
    "Pongamia Pinnata (P7)": "pongamia_pinnata",
    "Pomegranate (P9)": "pomegranate",
    "Lemon (P10)": "lemon",
    "Chinar (P11)": "chinar"
}

# Reverse mapping
SPECIES_TO_LABEL = {v: k for k, v in PLANT_SPECIES.items()}

# Plant categories
PLANT_CATEGORIES = {
    "mango": "fruit",
    "arjun": "medicinal",
    "alstonia_scholaris": "medicinal",
    "guava": "fruit",
    "jamun": "fruit",
    "jatropha": "medicinal",
    "pongamia_pinnata": "tree",
    "pomegranate": "fruit",
    "lemon": "fruit",
    "chinar": "ornamental"
}

# Disease/Health labels
HEALTH_LABELS = ["healthy", "diseased"]

# Model configurations
class EfficientNetConfig:
    MODEL_NAME = "efficientnet_b3"  # Match the checkpoint architecture
    NUM_CLASSES = len(PLANT_SPECIES) * 2  # species x health status
    IMAGE_SIZE = 300  # Match checkpoint image size
    BATCH_SIZE = 16  # Smaller batch for better fine-tuning
    LEARNING_RATE = 2e-4  # Slightly higher for fine-tuning
    EPOCHS = 5  # Start with 5 epochs for quick validation
    DROPOUT = 0.4  # Higher dropout for better generalization

class YOLOConfig:
    MODEL_NAME = "yolov8n.pt"  # Start with nano, can upgrade to m/l/x
    IMAGE_SIZE = 640
    BATCH_SIZE = 16
    EPOCHS = 20  # Reduced for faster testing
    LEARNING_RATE = 1e-3
    CONFIDENCE_THRESHOLD = 0.5

class UNetConfig:
    ENCODER = "resnet34"
    ENCODER_WEIGHTS = "imagenet"
    NUM_CLASSES = 2  # healthy tissue vs diseased tissue
    IMAGE_SIZE = 256
    BATCH_SIZE = 16
    LEARNING_RATE = 1e-4
    EPOCHS = 10  # Reduced for faster testing

class RandomForestConfig:
    N_ESTIMATORS = 100
    MAX_DEPTH = 10
    RANDOM_STATE = 42

class XGBoostConfig:
    N_ESTIMATORS = 100
    MAX_DEPTH = 6
    LEARNING_RATE = 0.1
    RANDOM_STATE = 42

# Data split ratios
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Fast training mode - use subset of data
FAST_TRAINING = True  # Use subset for faster training (change to False for full dataset)
MAX_IMAGES_PER_CLASS = 100  # Limit to 100 images per class if needed
ML_TRAINING_IMAGES = 500  # Total images for ML models (severity/risk)

# Data augmentation settings
AUGMENTATION_ENABLED = False  # Disabled for faster preprocessing
AUGMENTATION_FACTOR = 1  # Multiply dataset by this factor (reduced for faster testing)

# Inference settings
INFERENCE_CONFIDENCE_THRESHOLD = 0.05  # Temporarily very low until model is retrained
SEVERITY_LEVELS = ["mild", "moderate", "severe", "critical"]
RISK_LEVELS = ["low", "medium", "high", "very_high"]

# API settings
API_HOST = "127.0.0.1"
API_PORT = 8000
