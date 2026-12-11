"""
EfficientNet Classifier for Plant Species and Disease Detection
"""

import os
import sys
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import numpy as np

# Add parent directory to path for config import
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    CHECKPOINTS_DIR, LOGS_DIR, EfficientNetConfig, PROCESSED_DIR
)


class PlantDataset(Dataset):
    """Custom dataset for plant images"""

    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.images = []
        self.labels = []

        # Load label mapping
        with open(self.root_dir.parent / "label_mapping.json", "r") as f:
            self.label_mapping = json.load(f)
        self.idx_to_label = {v: k for k, v in self.label_mapping.items()}

        # Load images
        for label_dir in self.root_dir.iterdir():
            if label_dir.is_dir():
                label = label_dir.name
                for img_path in label_dir.glob("*"):
                    if img_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                        self.images.append(str(img_path))
                        self.labels.append(self.label_mapping[label])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]

        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


class EfficientNetClassifier(nn.Module):
    """EfficientNet-based classifier for plant species and disease using pre-trained weights"""

    def __init__(self, num_classes, model_name="tf_efficientnetv2_s.in21k", pretrained=True):
        super().__init__()
        import timm

        # Use EfficientNetV2-S with ImageNet-21k pre-trained weights for better accuracy
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0  # Remove classifier head
        )

        # Get feature dimension
        self.feature_dim = self.backbone.num_features

        # Improved classifier head with batch normalization
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        features = self.backbone(x)
        return self.classifier(features)


class EfficientNetTrainer:
    """Trainer for EfficientNet classifier"""

    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # Data transforms with stronger augmentation for better generalization
        self.train_transform = transforms.Compose([
            transforms.Resize((EfficientNetConfig.IMAGE_SIZE, EfficientNetConfig.IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(25),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        self.val_transform = transforms.Compose([
            transforms.Resize((EfficientNetConfig.IMAGE_SIZE, EfficientNetConfig.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # Initialize model
        self.model = EfficientNetClassifier(
            num_classes=num_classes,
            model_name=EfficientNetConfig.MODEL_NAME,
            pretrained=True
        ).to(self.device)

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=EfficientNetConfig.LEARNING_RATE,
            weight_decay=1e-4
        )

        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=EfficientNetConfig.EPOCHS
        )

        self.history = {"train_loss": [], "val_loss": [], "val_acc": []}

    def create_data_loaders(self):
        """Create train, validation, and test data loaders"""
        base_dir = PROCESSED_DIR / "classification"

        train_dataset = PlantDataset(base_dir / "train", transform=self.train_transform)
        val_dataset = PlantDataset(base_dir / "val", transform=self.val_transform)
        test_dataset = PlantDataset(base_dir / "test", transform=self.val_transform)

        self.label_mapping = train_dataset.label_mapping
        self.idx_to_label = train_dataset.idx_to_label

        train_loader = DataLoader(
            train_dataset,
            batch_size=EfficientNetConfig.BATCH_SIZE,
            shuffle=True,
            num_workers=0,  # Windows compatibility
            pin_memory=False
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=EfficientNetConfig.BATCH_SIZE,
            shuffle=False,
            num_workers=0
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=EfficientNetConfig.BATCH_SIZE,
            shuffle=False,
            num_workers=0
        )

        return train_loader, val_loader, test_loader

    def train_epoch(self, train_loader):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0

        pbar = tqdm(train_loader, desc="Training")
        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix({"loss": loss.item()})

        return total_loss / len(train_loader)

    def validate(self, val_loader):
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc="Validating"):
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                total_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        avg_loss = total_loss / len(val_loader)
        accuracy = 100 * correct / total

        return avg_loss, accuracy

    def train(self, epochs):
        """Full training loop"""
        train_loader, val_loader, test_loader = self.create_data_loaders()

        best_val_acc = 0

        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")

            train_loss = self.train_epoch(train_loader)
            val_loss, val_acc = self.validate(val_loader)

            self.scheduler.step()

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)

            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                self.save_checkpoint("best_model.pth")

            # Save periodic checkpoint
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(f"checkpoint_epoch_{epoch + 1}.pth")

        # Plot training history
        self.plot_history()

        # Final evaluation on test set
        print("\n" + "=" * 50)
        print("Final Test Evaluation")
        print("=" * 50)
        self.evaluate(test_loader)

    def evaluate(self, test_loader):
        """Evaluate on test set and print classification report"""
        self.model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in tqdm(test_loader, desc="Testing"):
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                _, predicted = torch.max(outputs, 1)

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        # Classification report
        target_names = [self.idx_to_label[i] for i in range(len(self.idx_to_label))]
        print("\nClassification Report:")
        print(classification_report(all_labels, all_preds, target_names=target_names))

        # Confusion matrix
        cm = confusion_matrix(all_labels, all_preds)
        self.plot_confusion_matrix(cm, target_names)

    def plot_history(self):
        """Plot training history"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        ax1.plot(self.history["train_loss"], label="Train Loss")
        ax1.plot(self.history["val_loss"], label="Val Loss")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.legend()
        ax1.set_title("Training and Validation Loss")

        ax2.plot(self.history["val_acc"], label="Val Accuracy")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy (%)")
        ax2.legend()
        ax2.set_title("Validation Accuracy")

        plt.tight_layout()
        plt.savefig(LOGS_DIR / "efficientnet_training_history.png")
        plt.close()

    def plot_confusion_matrix(self, cm, class_names):
        """Plot confusion matrix"""
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_names, yticklabels=class_names, cmap="Blues")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title("Confusion Matrix")
        plt.tight_layout()
        plt.savefig(LOGS_DIR / "efficientnet_confusion_matrix.png")
        plt.close()

    def save_checkpoint(self, filename):
        """Save model checkpoint"""
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "label_mapping": self.label_mapping,
            "idx_to_label": self.idx_to_label,
            "history": self.history
        }
        torch.save(checkpoint, CHECKPOINTS_DIR / filename)
        print(f"Checkpoint saved: {filename}")

    def load_checkpoint(self, filename):
        """Load model checkpoint"""
        checkpoint = torch.load(CHECKPOINTS_DIR / filename, map_location=self.device)
        state_dict = checkpoint["model_state_dict"]

        # Auto-match backbone architecture if checkpoint feature dim differs from config
        conv_head = state_dict.get("backbone.conv_head.weight")
        if conv_head is not None and conv_head.shape[0] != self.model.feature_dim:
            if conv_head.shape[0] == 1536:
                print("Detected efficientnet_b3 checkpoint (1536 features); adapting model...")
                self.model = EfficientNetClassifier(
                    num_classes=self.num_classes,
                    model_name="efficientnet_b3",
                    pretrained=False
                ).to(self.device)
                self.val_transform = transforms.Compose([
                    transforms.Resize((300, 300)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])

        if "classifier.4.weight" in state_dict and "classifier.5.weight" not in state_dict:
            self.model.classifier = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(self.model.feature_dim, 512),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(512, self.num_classes)
            ).to(self.device)

        self.model.load_state_dict(state_dict)
        self.label_mapping = checkpoint["label_mapping"]
        self.idx_to_label = checkpoint["idx_to_label"]
        self.history = checkpoint.get("history", self.history)
        print(f"Checkpoint loaded: {filename}")

    def predict(self, image_path):
        """Predict on a single image"""
        self.model.eval()

        image = Image.open(image_path).convert("RGB")
        image = self.val_transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(image)
            probabilities = torch.softmax(outputs, dim=1)[0]
            confidence, predicted = torch.max(probabilities, 0)

        label = self.idx_to_label[predicted.item()]
        species, health = label.rsplit("_", 1)

        return {
            "species": species,
            "health": health,
            "confidence": confidence.item(),
            "all_probabilities": {
                self.idx_to_label[i]: prob.item()
                for i, prob in enumerate(probabilities)
            }
        }


if __name__ == "__main__":
    # Load label mapping to get number of classes
    base_dir = PROCESSED_DIR / "classification"
    with open(base_dir / "label_mapping.json", "r") as f:
        label_mapping = json.load(f)
    num_classes = len(label_mapping)

    print(f"Number of classes: {num_classes}")

    trainer = EfficientNetTrainer(num_classes=num_classes)
    trainer.train(epochs=EfficientNetConfig.EPOCHS)
