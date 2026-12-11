"""
Binary Classification Data Preprocessing
Creates a simple healthy vs diseased dataset regardless of species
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
from config import (
    DATA_DIR, PROCESSED_DIR, PLANT_SPECIES, HEALTH_LABELS,
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO
)


class BinaryDataPreprocessor:
    """Binary classification preprocessor (healthy vs diseased)"""

    def __init__(self):
        self.data_dir = DATA_DIR
        self.processed_dir = PROCESSED_DIR
        self.highly_diseased_dir = Path(__file__).parent.parent / "Highly diseased samples"

    def collect_images(self) -> Tuple[List[str], List[str]]:
        """Collect images - highly diseased samples + healthy samples from all species"""
        healthy_images = []
        diseased_images = []

        # Only use highly diseased samples from the specific folder
        if self.highly_diseased_dir.exists():
            for img_path in self.highly_diseased_dir.glob("*"):
                if img_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                    diseased_images.append(str(img_path))

        # Also collect diseased images from original dataset to help the model learn
        # Use a subset to avoid overwhelming the new samples
        original_diseased_collected = 0
        max_original_diseased = 100  # Add 100 original diseased samples for variety

        for species_folder, species_key in PLANT_SPECIES.items():
            if original_diseased_collected >= max_original_diseased:
                break

            species_path = self.data_dir / species_folder
            if not species_path.exists():
                continue

            diseased_path = species_path / "diseased"
            if not diseased_path.exists():
                continue

            for img_path in diseased_path.glob("*"):
                if original_diseased_collected >= max_original_diseased:
                    break
                if img_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                    diseased_images.append(str(img_path))
                    original_diseased_collected += 1

        # Collect healthy images from the main dataset
        # Use a balanced number of healthy images
        healthy_count_needed = len(diseased_images) * 2  # 2x healthy for better balance
        healthy_collected = 0

        for species_folder, species_key in PLANT_SPECIES.items():
            if healthy_collected >= healthy_count_needed:
                break

            species_path = self.data_dir / species_folder
            if not species_path.exists():
                continue

            health_path = species_path / "healthy"
            if not health_path.exists():
                continue

            for img_path in health_path.glob("*"):
                if healthy_collected >= healthy_count_needed:
                    break
                if img_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                    healthy_images.append(str(img_path))
                    healthy_collected += 1

        print(f"Highly diseased samples: {len([x for x in diseased_images if 'Highly diseased' in x])}")
        print(f"Original diseased samples: {len(diseased_images) - len([x for x in diseased_images if 'Highly diseased' in x])}")
        print(f"Total diseased samples: {len(diseased_images)}")
        print(f"Healthy samples: {len(healthy_images)}")

        return healthy_images, diseased_images

    def split_and_copy(self, healthy_images: List[str], diseased_images: List[str]):
        """Split dataset and copy to binary classification folders"""
        # Combine and label
        all_images = [(img, "healthy") for img in healthy_images] + [(img, "diseased") for img in diseased_images]

        # Split
        train_set, temp_set = train_test_split(
            all_images,
            test_size=(VAL_RATIO + TEST_RATIO),
            stratify=[label for _, label in all_images],
            random_state=42
        )

        val_set, test_set = train_test_split(
            temp_set,
            test_size=(TEST_RATIO / (VAL_RATIO + TEST_RATIO)),
            stratify=[label for _, label in temp_set],
            random_state=42
        )

        print(f"Train: {len(train_set)}, Val: {len(val_set)}, Test: {len(test_set)}")

        # Clean existing binary_classification directory to avoid stale data
        binary_dir = self.processed_dir / "binary_classification"
        if binary_dir.exists():
            shutil.rmtree(binary_dir)

        for split, data in [("train", train_set), ("val", val_set), ("test", test_set)]:
            split_dir = binary_dir / split
            split_dir.mkdir(parents=True, exist_ok=True)

            # Create class directories
            (split_dir / "healthy").mkdir(exist_ok=True)
            (split_dir / "diseased").mkdir(exist_ok=True)

            # Copy images (oversample 'Highly diseased samples' in train split so they aren't drowned out)
            for img_path, label in tqdm(data, desc=f"Copying {split} set"):
                src = Path(img_path)
                dst = split_dir / label / src.name
                shutil.copy(src, dst)
                if split == "train" and "Highly diseased samples" in str(src):
                    for copy_idx in range(1, 10):
                        aug_dst = split_dir / label / f"{src.stem}_oversample_{copy_idx}{src.suffix}"
                        shutil.copy(src, aug_dst)

        # Save label mapping
        label_mapping = {"healthy": 0, "diseased": 1}
        with open(binary_dir / "label_mapping.json", "w") as f:
            json.dump(label_mapping, f, indent=2)

        print(f"\nBinary classification data saved to: {binary_dir}")

    def run(self):
        """Run the binary preprocessing pipeline"""
        print("=" * 60)
        print("Binary Classification Data Preprocessing")
        print("=" * 60)

        healthy_images, diseased_images = self.collect_images()
        self.split_and_copy(healthy_images, diseased_images)

        print("\n" + "=" * 60)
        print("Binary preprocessing complete!")
        print("=" * 60)


if __name__ == "__main__":
    preprocessor = BinaryDataPreprocessor()
    preprocessor.run()
