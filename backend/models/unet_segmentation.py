"""
U-Net Segmentation Model for Disease Area Segmentation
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
import numpy as np
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import cv2

# Add parent directory to path for config import
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    CHECKPOINTS_DIR, LOGS_DIR, UNetConfig, PROCESSED_DIR
)


class SegmentationDataset(Dataset):
    """Dataset for segmentation with image and mask pairs"""

    def __init__(self, images_dir, masks_dir, transform=None):
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.transform = transform

        self.image_paths = sorted(list(self.images_dir.glob("*.jpg")) +
                                 list(self.images_dir.glob("*.png")) +
                                 list(self.images_dir.glob("*.jpeg")))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        mask_path = self.masks_dir / f"{img_path.stem}_mask.png"

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        if self.transform:
            # Apply same transform to both image and mask
            seed = np.random.randint(2147483647)
            torch.manual_seed(seed)

            image = self.transform(image)

            torch.manual_seed(seed)
            mask = self.transform(mask)

        # Convert mask to binary (0 or 1)
        mask = (mask > 0.5).float()

        return image, mask


class UNetSegmenter(nn.Module):
    """U-Net model for disease segmentation"""

    def __init__(self, num_classes=1):
        super().__init__()

        # Encoder
        self.enc1 = self.conv_block(3, 64)
        self.enc2 = self.conv_block(64, 128)
        self.enc3 = self.conv_block(128, 256)
        self.enc4 = self.conv_block(256, 512)

        # Bottleneck
        self.bottleneck = self.conv_block(512, 1024)

        # Decoder
        self.dec4 = self.up_block(1024, 512)
        self.dec3 = self.up_block(512, 256)
        self.dec2 = self.up_block(256, 128)
        self.dec1 = self.up_block(128, 64)

        # Final output
        self.final = nn.Conv2d(64, num_classes, kernel_size=1)

        self.pool = nn.MaxPool2d(2)

    def conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def up_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Bottleneck
        b = self.bottleneck(self.pool(e4))

        # Decoder with skip connections
        d4 = self.dec4(b)
        d4 = torch.cat([d4, e4], dim=1)

        d3 = self.dec3(d4[:, :512])  # Match dimensions
        d3 = torch.cat([d3, e3], dim=1)

        d2 = self.dec2(d3[:, :256])
        d2 = torch.cat([d2, e2], dim=1)

        d1 = self.dec1(d2[:, :128])
        d1 = torch.cat([d1, e1], dim=1)

        # Simplified forward pass for skip connections
        # Recompute with proper dimensions
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(b)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.conv_block(1024, 512)(d4)

        d3 = self.dec3(d4)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.conv_block(512, 256)(d3)

        d2 = self.dec2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.conv_block(256, 128)(d2)

        d1 = self.dec1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.conv_block(128, 64)(d1)

        return torch.sigmoid(self.final(d1))


class UNetTrainer:
    """Trainer for U-Net segmentation"""

    def __init__(self, num_classes=1):
        self.num_classes = num_classes
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # Data transforms
        self.transform = transforms.Compose([
            transforms.Resize((UNetConfig.IMAGE_SIZE, UNetConfig.IMAGE_SIZE)),
            transforms.ToTensor(),
        ])

        # Initialize model
        self.model = UNetSegmenter(num_classes=num_classes).to(self.device)

        self.criterion = nn.BCELoss()
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=UNetConfig.LEARNING_RATE
        )

        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            patience=5,
            factor=0.5
        )

        self.history = {"train_loss": [], "val_loss": [], "val_iou": []}

    def create_data_loaders(self):
        """Create train, validation, and test data loaders"""
        base_dir = PROCESSED_DIR / "segmentation"

        train_dataset = SegmentationDataset(
            base_dir / "images" / "train",
            base_dir / "masks" / "train",
            transform=self.transform
        )
        val_dataset = SegmentationDataset(
            base_dir / "images" / "val",
            base_dir / "masks" / "val",
            transform=self.transform
        )
        test_dataset = SegmentationDataset(
            base_dir / "images" / "test",
            base_dir / "masks" / "test",
            transform=self.transform
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=UNetConfig.BATCH_SIZE,
            shuffle=True,
            num_workers=0
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=UNetConfig.BATCH_SIZE,
            shuffle=False,
            num_workers=0
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=UNetConfig.BATCH_SIZE,
            shuffle=False,
            num_workers=0
        )

        return train_loader, val_loader, test_loader

    def calculate_iou(self, preds, targets):
        """Calculate Intersection over Union"""
        preds = (preds > 0.5).float()
        intersection = (preds * targets).sum()
        union = preds.sum() + targets.sum() - intersection
        iou = (intersection + 1e-7) / (union + 1e-7)
        return iou.item()

    def train_epoch(self, train_loader):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0

        pbar = tqdm(train_loader, desc="Training")
        for images, masks in pbar:
            images, masks = images.to(self.device), masks.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, masks)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix({"loss": loss.item()})

        return total_loss / len(train_loader)

    def validate(self, val_loader):
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        total_iou = 0

        with torch.no_grad():
            for images, masks in tqdm(val_loader, desc="Validating"):
                images, masks = images.to(self.device), masks.to(self.device)
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)

                total_loss += loss.item()
                total_iou += self.calculate_iou(outputs, masks)

        avg_loss = total_loss / len(val_loader)
        avg_iou = total_iou / len(val_loader)

        return avg_loss, avg_iou

    def train(self, epochs):
        """Full training loop"""
        train_loader, val_loader, test_loader = self.create_data_loaders()

        best_val_iou = 0

        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")

            train_loss = self.train_epoch(train_loader)
            val_loss, val_iou = self.validate(val_loader)

            self.scheduler.step(val_loss)

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_iou"].append(val_iou)

            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val IoU: {val_iou:.4f}")

            # Save best model
            if val_iou > best_val_iou:
                best_val_iou = val_iou
                self.save_checkpoint("unet_best.pth")

            # Save periodic checkpoint
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(f"unet_epoch_{epoch + 1}.pth")

        # Plot training history
        self.plot_history()

        # Final evaluation
        print("\n" + "=" * 50)
        print("Final Test Evaluation")
        print("=" * 50)
        self.evaluate(test_loader)

    def evaluate(self, test_loader):
        """Evaluate on test set"""
        self.model.eval()
        total_loss = 0
        total_iou = 0

        with torch.no_grad():
            for images, masks in tqdm(test_loader, desc="Testing"):
                images, masks = images.to(self.device), masks.to(self.device)
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)

                total_loss += loss.item()
                total_iou += self.calculate_iou(outputs, masks)

        avg_loss = total_loss / len(test_loader)
        avg_iou = total_iou / len(test_loader)

        print(f"Test Loss: {avg_loss:.4f}")
        print(f"Test IoU: {avg_iou:.4f}")

    def plot_history(self):
        """Plot training history"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        ax1.plot(self.history["train_loss"], label="Train Loss")
        ax1.plot(self.history["val_loss"], label="Val Loss")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.legend()
        ax1.set_title("Training and Validation Loss")

        ax2.plot(self.history["val_iou"], label="Val IoU")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("IoU")
        ax2.legend()
        ax2.set_title("Validation IoU")

        plt.tight_layout()
        plt.savefig(LOGS_DIR / "unet_training_history.png")
        plt.close()

    def save_checkpoint(self, filename):
        """Save model checkpoint"""
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "history": self.history
        }
        torch.save(checkpoint, CHECKPOINTS_DIR / filename)
        print(f"Checkpoint saved: {filename}")

    def load_checkpoint(self, filename):
        """Load model checkpoint"""
        checkpoint = torch.load(CHECKPOINTS_DIR / filename, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.history = checkpoint.get("history", self.history)
        print(f"Checkpoint loaded: {filename}")

    def predict(self, image_path):
        """Predict segmentation mask for a single image"""
        self.model.eval()

        image = Image.open(image_path).convert("RGB")
        original_size = image.size
        image = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(image)
            mask = (output.squeeze().cpu().numpy() > 0.5).astype(np.uint8)

        # Resize mask to original image size
        mask = cv2.resize(mask, original_size, interpolation=cv2.INTER_NEAREST)

        # Calculate affected area percentage
        affected_pixels = np.sum(mask)
        total_pixels = mask.size
        affected_percentage = (affected_pixels / total_pixels) * 100

        return {
            "mask": mask,
            "affected_percentage": affected_percentage,
            "affected_pixels": int(affected_pixels),
            "total_pixels": int(total_pixels)
        }


if __name__ == "__main__":
    trainer = UNetTrainer(num_classes=UNetConfig.NUM_CLASSES)
    trainer.train(epochs=UNetConfig.EPOCHS)
