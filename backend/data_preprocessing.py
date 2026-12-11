"""
Data Preprocessing Pipeline for FloraScan AI
Handles dataset splitting, augmentation, and preparation for all models
"""

import os
import shutil
import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import cv2
from PIL import Image
import albumentations as A
from config import (
    DATA_DIR, PROCESSED_DIR, PLANT_SPECIES, HEALTH_LABELS,
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO, AUGMENTATION_ENABLED, AUGMENTATION_FACTOR,
    FAST_TRAINING, MAX_IMAGES_PER_CLASS
)


class DataPreprocessor:
    """Main data preprocessing class"""

    def __init__(self):
        self.data_dir = DATA_DIR
        self.processed_dir = PROCESSED_DIR
        self.augmentation_factor = AUGMENTATION_FACTOR

        # Augmentation pipeline
        self.augmenter = A.Compose([
            A.RandomRotate90(p=0.5),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=30, p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            A.Blur(blur_limit=3, p=0.2),
            A.MotionBlur(blur_limit=3, p=0.2),
        ])

    def scan_dataset(self) -> Dict:
        """Scan the dataset and return statistics"""
        dataset_info = {
            "plant_species": {},
            "total_images": 0,
            "healthy_count": 0,
            "diseased_count": 0
        }

        for species_folder, species_key in PLANT_SPECIES.items():
            species_path = self.data_dir / species_folder
            if not species_path.exists():
                continue

            species_info = {"healthy": 0, "diseased": 0, "total": 0}

            for health_status in HEALTH_LABELS:
                health_path = species_path / health_status
                if health_path.exists():
                    count = len(list(health_path.glob("*.jpg")) + list(health_path.glob("*.png")) + list(health_path.glob("*.jpeg")))
                    species_info[health_status] = count
                    dataset_info[f"{health_status}_count"] += count

            species_info["total"] = species_info["healthy"] + species_info["diseased"]
            dataset_info["plant_species"][species_key] = species_info
            dataset_info["total_images"] += species_info["total"]

        return dataset_info

    def split_dataset(self, dataset_info: Dict) -> Tuple[List, List, List]:
        """Split dataset into train, validation, and test sets"""
        all_images = []

        for species_folder, species_key in PLANT_SPECIES.items():
            species_path = self.data_dir / species_folder
            if not species_path.exists():
                continue

            for health_status in HEALTH_LABELS:
                health_path = species_path / health_status
                if not health_path.exists():
                    continue

                # Collect all images first
                img_paths = []
                for img_path in health_path.glob("*"):
                    if img_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                        img_paths.append(img_path)

                # Limit images per class if fast training mode
                if FAST_TRAINING and len(img_paths) > MAX_IMAGES_PER_CLASS:
                    img_paths = img_paths[:MAX_IMAGES_PER_CLASS]

                for img_path in img_paths:
                    all_images.append({
                        "path": str(img_path),
                        "species": species_folder,  # Use original folder name
                        "species_key": species_key,   # Keep normalized name for reference
                        "health": health_status,
                        "label": f"{species_folder}_{health_status}"
                    })

        print(f"Total images after {'fast training limit' if FAST_TRAINING else 'full dataset'}: {len(all_images)}")

        # Split by species to ensure balanced distribution
        train_set, temp_set = train_test_split(
            all_images,
            test_size=(VAL_RATIO + TEST_RATIO),
            stratify=[img["label"] for img in all_images],
            random_state=42
        )

        val_set, test_set = train_test_split(
            temp_set,
            test_size=(TEST_RATIO / (VAL_RATIO + TEST_RATIO)),
            stratify=[img["label"] for img in temp_set],
            random_state=42
        )

        return train_set, val_set, test_set

    def augment_image(self, image_path: str, save_dir: Path, base_name: str, count: int) -> List[str]:
        """Apply augmentation to an image"""
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        augmented_paths = [image_path]  # Include original

        for i in range(count):
            augmented = self.augmenter(image=img)["image"]
            aug_name = f"{base_name}_aug_{i}.jpg"
            aug_path = save_dir / aug_name
            cv2.imwrite(str(aug_path), cv2.cvtColor(augmented, cv2.COLOR_RGB2BGR))
            augmented_paths.append(str(aug_path))

        return augmented_paths

    def prepare_classification_data(self, train_set: List, val_set: List, test_set: List):
        """Prepare data for EfficientNet classification"""
        class_dir = self.processed_dir / "classification"
        for split, data in [("train", train_set), ("val", val_set), ("test", test_set)]:
            split_dir = class_dir / split
            split_dir.mkdir(parents=True, exist_ok=True)

            # Create class directories - use normalized species names
            unique_labels = set()
            for img_info in data:
                # Use normalized species_key instead of original folder name
                label = f"{img_info['species_key']}_{img_info['health']}"
                unique_labels.add(label)
                (split_dir / label).mkdir(exist_ok=True)

            # Copy/augment images
            for img_info in tqdm(data, desc=f"Preparing {split} set"):
                src_path = Path(img_info["path"])
                label = f"{img_info['species_key']}_{img_info['health']}"
                dst_dir = split_dir / label
                dst_path = dst_dir / src_path.name

                if AUGMENTATION_ENABLED and split == "train":
                    self.augment_image(
                        str(src_path),
                        dst_dir,
                        src_path.stem,
                        self.augmentation_factor - 1
                    )
                else:
                    shutil.copy(src_path, dst_path)

        # Save label mapping
        label_mapping = {label: idx for idx, label in enumerate(sorted(unique_labels))}
        with open(class_dir / "label_mapping.json", "w") as f:
            json.dump(label_mapping, f, indent=2)

    def prepare_yolo_data(self, train_set: List, val_set: List, test_set: List):
        """Prepare data for YOLO detection"""
        yolo_dir = self.processed_dir / "yolo"
        images_dir = yolo_dir / "images"
        labels_dir = yolo_dir / "labels"

        for split in ["train", "val", "test"]:
            (images_dir / split).mkdir(parents=True, exist_ok=True)
            (labels_dir / split).mkdir(parents=True, exist_ok=True)

        # Since we don't have bounding box annotations, we'll create
        # whole-image labels for training YOLO as a classifier first
        # Later, segmentation can provide detection boxes
        for split, data in [("train", train_set), ("val", val_set), ("test", test_set)]:
            for img_info in tqdm(data, desc=f"Preparing YOLO {split}"):
                src_path = Path(img_info["path"])
                dst_path = images_dir / split / src_path.name
                label_path = labels_dir / split / f"{src_path.stem}.txt"

                # Copy image
                shutil.copy(src_path, dst_path)

                # Create label file (class_id for entire image)
                # For YOLO classification without bbox, we use cls number only
                # Use the species value directly from img_info (which is already the key)
                species_name = img_info["species"]
                class_id = list(PLANT_SPECIES.keys()).index(species_name)
                with open(label_path, "w") as f:
                    f.write(str(class_id))

        # Create data.yaml for YOLO
        class_names = list(PLANT_SPECIES.keys())
        yolo_yaml = f"""
path: {yolo_dir.absolute()}
train: images/train
val: images/val
test: images/test

nc: {len(class_names)}
names: {class_names}
"""
        with open(yolo_dir / "data.yaml", "w") as f:
            f.write(yolo_yaml)

    def prepare_segmentation_data(self, train_set: List, val_set: List, test_set: List):
        """Prepare data for U-Net segmentation"""
        seg_dir = self.processed_dir / "segmentation"
        images_dir = seg_dir / "images"
        masks_dir = seg_dir / "masks"

        for split in ["train", "val", "test"]:
            (images_dir / split).mkdir(parents=True, exist_ok=True)
            (masks_dir / split).mkdir(parents=True, exist_ok=True)

        # For segmentation, we'll create simple masks based on disease status
        # Healthy = all 0, Diseased = generate approximate masks using color-based segmentation
        for split, data in [("train", train_set), ("val", val_set), ("test", test_set)]:
            for img_info in tqdm(data, desc=f"Preparing segmentation {split}"):
                src_path = Path(img_info["path"])
                dst_img_path = images_dir / split / src_path.name
                dst_mask_path = masks_dir / split / f"{src_path.stem}_mask.png"

                # Copy image
                shutil.copy(src_path, dst_img_path)

                # Create mask
                img = cv2.imread(str(src_path))
                if img_info["health"] == "healthy":
                    # All zeros for healthy
                    mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
                else:
                    # Simple color-based segmentation for diseased areas
                    # This is a placeholder - real segmentation would need manual annotations
                    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
                    # Detect brown/yellow spots (common disease symptoms)
                    lower_brown = np.array([10, 50, 50])
                    upper_brown = np.array([30, 255, 255])
                    mask = cv2.inRange(hsv, lower_brown, upper_brown)

                cv2.imwrite(str(dst_mask_path), mask)

    def prepare_ml_features(self, train_set: List, val_set: List, test_set: List):
        """Extract features for Random Forest and XGBoost"""
        features_dir = self.processed_dir / "ml_features"
        features_dir.mkdir(parents=True, exist_ok=True)

        def extract_features(img_path: str, species: str, species_key: str, health: str) -> Dict:
            """Extract handcrafted features for traditional ML"""
            img = cv2.imread(img_path)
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
                "path": img_path,
                "species": species_key,  # Use normalized name for ML models
                "health": health,
                "mean_h": mean_hsv[0],
                "mean_s": mean_hsv[1],
                "mean_v": mean_hsv[2],
                "std_h": std_hsv[0],
                "std_s": std_hsv[1],
                "std_v": std_hsv[2],
                "gradient_mean": np.mean(gradient_mag),
                "gradient_std": np.std(gradient_mag),
            }

        for split, data in [("train", train_set), ("val", val_set), ("test", test_set)]:
            features = []
            for img_info in tqdm(data, desc=f"Extracting features for {split}"):
                feat = extract_features(img_info["path"], img_info["species"], img_info["species_key"], img_info["health"])
                if feat:
                    features.append(feat)

            # Save features as CSV
            import pandas as pd
            df = pd.DataFrame(features)
            df.to_csv(features_dir / f"{split}_features.csv", index=False)

    def run_full_pipeline(self):
        """Run the complete preprocessing pipeline"""
        print("=" * 60)
        print("FloraScan AI - Data Preprocessing Pipeline")
        print("=" * 60)

        # Scan dataset
        print("\n[1/5] Scanning dataset...")
        dataset_info = self.scan_dataset()
        print(f"Total images: {dataset_info['total_images']}")
        print(f"Healthy: {dataset_info['healthy_count']}")
        print(f"Diseased: {dataset_info['diseased_count']}")
        print("\nPer species:")
        for species, info in dataset_info["plant_species"].items():
            print(f"  {species}: {info['total']} (H: {info['healthy']}, D: {info['diseased']})")

        # Split dataset
        print("\n[2/5] Splitting dataset...")
        train_set, val_set, test_set = self.split_dataset(dataset_info)
        print(f"Train: {len(train_set)}, Val: {len(val_set)}, Test: {len(test_set)}")

        # Prepare classification data
        print("\n[3/5] Preparing classification data (EfficientNet)...")
        self.prepare_classification_data(train_set, val_set, test_set)

        # Prepare YOLO data
        print("\n[4/5] Preparing YOLO data...")
        self.prepare_yolo_data(train_set, val_set, test_set)

        # Skip segmentation for now (placeholder masks)
        print("\n[5/5] Skipping segmentation data (will be generated on-the-fly)...")
        # self.prepare_segmentation_data(train_set, val_set, test_set)

        # Prepare ML features
        print("\n[5/5] Extracting ML features (Random Forest, XGBoost)...")
        self.prepare_ml_features(train_set, val_set, test_set)

        print("\n" + "=" * 60)
        print("Preprocessing complete!")
        print("=" * 60)


if __name__ == "__main__":
    preprocessor = DataPreprocessor()
    preprocessor.run_full_pipeline()
