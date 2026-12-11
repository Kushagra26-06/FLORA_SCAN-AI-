"""
Random Forest and XGBoost models for Severity Assessment and Risk Prediction
"""

import sys
import json
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns

# Add parent directory to path for config import
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    CHECKPOINTS_DIR, LOGS_DIR,
    RandomForestConfig, XGBoostConfig,
    PROCESSED_DIR, SEVERITY_LEVELS, RISK_LEVELS
)


class MLFeatureExtractor:
    """Extract and process features for ML models"""

    def __init__(self):
        self.scaler = StandardScaler()
        self.species_encoder = LabelEncoder()
        self.health_encoder = LabelEncoder()
        self.fitted = False

    def fit(self, df):
        """Fit encoders and scaler on training data"""
        self.species_encoder.fit(df["species"])
        self.health_encoder.fit(df["health"])

        # Prepare features
        feature_cols = ["mean_h", "mean_s", "mean_v", "std_h", "std_s", "std_v", "gradient_mean", "gradient_std"]
        X = df[feature_cols].values
        self.scaler.fit(X)
        self.fitted = True

    def transform(self, df):
        """Transform features"""
        if not self.fitted:
            raise ValueError("FeatureExtractor must be fitted before transform")

        # Encode categorical features
        df = df.copy()
        df["species_encoded"] = self.species_encoder.transform(df["species"])
        df["health_encoded"] = self.health_encoder.transform(df["health"])

        # Scale numerical features
        feature_cols = ["mean_h", "mean_s", "mean_v", "std_h", "std_s", "std_v", "gradient_mean", "gradient_std"]
        X = df[feature_cols].values
        X_scaled = self.scaler.transform(X)

        # Combine all features
        X_final = np.column_stack([X_scaled, df["species_encoded"].values, df["health_encoded"].values])

        return X_final

    def fit_transform(self, df):
        """Fit and transform in one step"""
        self.fit(df)
        return self.transform(df)

    def save(self, path):
        """Save the feature extractor"""
        joblib.dump({
            "scaler": self.scaler,
            "species_encoder": self.species_encoder,
            "health_encoder": self.health_encoder,
            "fitted": self.fitted
        }, path)

    def load(self, path):
        """Load the feature extractor"""
        data = joblib.load(path)
        self.scaler = data["scaler"]
        self.species_encoder = data["species_encoder"]
        self.health_encoder = data["health_encoder"]
        self.fitted = data["fitted"]


class SeverityClassifier:
    """Random Forest classifier for disease severity assessment"""

    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=RandomForestConfig.N_ESTIMATORS,
            max_depth=RandomForestConfig.MAX_DEPTH,
            random_state=RandomForestConfig.RANDOM_STATE
        )
        self.feature_extractor = MLFeatureExtractor()
        self.label_encoder = LabelEncoder()
        self.fitted = False

    def train(self, train_df, val_df):
        """Train the severity classifier"""
        print("Training Random Forest Severity Classifier...")

        # Fit feature extractor
        X_train = self.feature_extractor.fit_transform(train_df)
        X_val = self.feature_extractor.transform(val_df)

        # Create severity labels based on health status and gradient (as proxy for severity)
        # Healthy = mild (0), Diseased with low gradient = moderate (1), high gradient = severe (2)
        def create_severity_label(row):
            if row["health"] == "healthy":
                return "mild"
            else:
                # Use gradient as proxy for disease severity
                if row["gradient_mean"] < np.median(train_df[train_df["health"] == "diseased"]["gradient_mean"]):
                    return "moderate"
                else:
                    return "severe"

        y_train = train_df.apply(create_severity_label, axis=1)
        y_val = val_df.apply(create_severity_label, axis=1)

        # Encode labels
        self.label_encoder.fit(y_train)
        y_train_encoded = self.label_encoder.transform(y_train)
        y_val_encoded = self.label_encoder.transform(y_val)

        # Train model
        self.model.fit(X_train, y_train_encoded)
        self.fitted = True

        # Evaluate
        train_pred = self.model.predict(X_train)
        val_pred = self.model.predict(X_val)

        train_acc = (train_pred == y_train_encoded).mean() * 100
        val_acc = (val_pred == y_val_encoded).mean() * 100

        print(f"Train Accuracy: {train_acc:.2f}%")
        print(f"Val Accuracy: {val_acc:.2f}%")

        print("\nValidation Classification Report:")
        print(classification_report(
            y_val_encoded,
            val_pred,
            target_names=self.label_encoder.classes_
        ))

        return train_acc, val_acc

    def predict(self, features):
        """Predict severity level"""
        if not self.fitted:
            raise ValueError("Model must be trained before prediction")

        # features should be a dict with the same keys as in the dataset
        df = pd.DataFrame([features])
        X = self.feature_extractor.transform(df)
        pred_encoded = self.model.predict(X)[0]
        proba = self.model.predict_proba(X)[0]

        severity = self.label_encoder.inverse_transform([pred_encoded])[0]
        confidence = proba[pred_encoded]

        return {
            "severity": severity,
            "confidence": float(confidence),
            "all_probabilities": {
                label: float(prob)
                for label, prob in zip(self.label_encoder.classes_, proba)
            }
        }

    def save(self, path):
        """Save the model"""
        joblib.dump({
            "model": self.model,
            "feature_extractor": self.feature_extractor,
            "label_encoder": self.label_encoder,
            "fitted": self.fitted
        }, path)
        print(f"Severity model saved to: {path}")

    def load(self, path):
        """Load the model"""
        for mod_name in ("__main__", "__mp_main__"):
            mod = sys.modules.get(mod_name)
            if mod is not None and not hasattr(mod, "MLFeatureExtractor"):
                setattr(mod, "MLFeatureExtractor", MLFeatureExtractor)
        data = joblib.load(path)
        self.model = data["model"]
        self.feature_extractor = data["feature_extractor"]
        self.label_encoder = data["label_encoder"]
        self.fitted = data["fitted"]
        print(f"Severity model loaded from: {path}")


class RiskPredictor:
    """XGBoost model for risk prediction"""

    def __init__(self):
        self.model = xgb.XGBClassifier(
            n_estimators=XGBoostConfig.N_ESTIMATORS,
            max_depth=XGBoostConfig.MAX_DEPTH,
            learning_rate=XGBoostConfig.LEARNING_RATE,
            random_state=XGBoostConfig.RANDOM_STATE,
            use_label_encoder=False,
            eval_metric="logloss"
        )
        self.feature_extractor = MLFeatureExtractor()
        self.label_encoder = LabelEncoder()
        self.fitted = False

    def train(self, train_df, val_df):
        """Train the risk predictor"""
        print("Training XGBoost Risk Predictor...")

        # Fit feature extractor
        X_train = self.feature_extractor.fit_transform(train_df)
        X_val = self.feature_extractor.transform(val_df)

        # Create risk labels based on multiple factors
        def create_risk_label(row):
            if row["health"] == "healthy":
                return "low"
            else:
                # Higher risk for certain species + high gradient
                high_risk_species = ["mango", "guava", "lemon"]  # Common fruit trees
                if row["species"] in high_risk_species and row["gradient_mean"] > np.median(train_df["gradient_mean"]):
                    return "very_high"
                elif row["gradient_mean"] > np.percentile(train_df["gradient_mean"], 75):
                    return "high"
                else:
                    return "medium"

        y_train = train_df.apply(create_risk_label, axis=1)
        y_val = val_df.apply(create_risk_label, axis=1)

        # Encode labels
        self.label_encoder.fit(y_train)
        y_train_encoded = self.label_encoder.transform(y_train)
        y_val_encoded = self.label_encoder.transform(y_val)

        # Train model
        self.model.fit(X_train, y_train_encoded)
        self.fitted = True

        # Evaluate
        train_pred = self.model.predict(X_train)
        val_pred = self.model.predict(X_val)

        train_acc = (train_pred == y_train_encoded).mean() * 100
        val_acc = (val_pred == y_val_encoded).mean() * 100

        print(f"Train Accuracy: {train_acc:.2f}%")
        print(f"Val Accuracy: {val_acc:.2f}%")

        print("\nValidation Classification Report:")
        print(classification_report(
            y_val_encoded,
            val_pred,
            target_names=self.label_encoder.classes_
        ))

        # Plot feature importance
        self.plot_feature_importance()

        return train_acc, val_acc

    def predict(self, features):
        """Predict risk level"""
        if not self.fitted:
            raise ValueError("Model must be trained before prediction")

        df = pd.DataFrame([features])
        X = self.feature_extractor.transform(df)
        pred_encoded = self.model.predict(X)[0]
        proba = self.model.predict_proba(X)[0]

        risk = self.label_encoder.inverse_transform([pred_encoded])[0]
        confidence = proba[pred_encoded]

        return {
            "risk": risk,
            "confidence": float(confidence),
            "all_probabilities": {
                label: float(prob)
                for label, prob in zip(self.label_encoder.classes_, proba)
            }
        }

    def plot_feature_importance(self):
        """Plot feature importance"""
        feature_names = [
            "mean_h", "mean_s", "mean_v",
            "std_h", "std_s", "std_v",
            "gradient_mean", "gradient_std",
            "species", "health"
        ]

        importance = self.model.feature_importances_

        plt.figure(figsize=(10, 6))
        plt.barh(feature_names, importance)
        plt.xlabel("Importance")
        plt.ylabel("Feature")
        plt.title("XGBoost Feature Importance")
        plt.tight_layout()
        plt.savefig(LOGS_DIR / "xgboost_feature_importance.png")
        plt.close()

    def save(self, path):
        """Save the model"""
        joblib.dump({
            "model": self.model,
            "feature_extractor": self.feature_extractor,
            "label_encoder": self.label_encoder,
            "fitted": self.fitted
        }, path)
        print(f"Risk model saved to: {path}")

    def load(self, path):
        """Load the model"""
        for mod_name in ("__main__", "__mp_main__"):
            mod = sys.modules.get(mod_name)
            if mod is not None and not hasattr(mod, "MLFeatureExtractor"):
                setattr(mod, "MLFeatureExtractor", MLFeatureExtractor)
        data = joblib.load(path)
        self.model = data["model"]
        self.feature_extractor = data["feature_extractor"]
        self.label_encoder = data["label_encoder"]
        self.fitted = data["fitted"]
        print(f"Risk model loaded from: {path}")


def extract_features_from_dataset(train_set, val_set, test_set, max_images=250):
    """Extract features on-the-fly from dataset (limited to max_images)"""
    import cv2
    import numpy as np
    from config import ML_TRAINING_IMAGES

    max_images = ML_TRAINING_IMAGES

    def extract_features(img_path: str, species: str, health: str) -> Dict:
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
            "species": species,
            "health": health,
            "mean_h": float(mean_hsv[0]),
            "mean_s": float(mean_hsv[1]),
            "mean_v": float(mean_hsv[2]),
            "std_h": float(std_hsv[0]),
            "std_s": float(std_hsv[1]),
            "std_v": float(std_hsv[2]),
            "gradient_mean": float(np.mean(gradient_mag)),
            "gradient_std": float(np.std(gradient_mag)),
        }

    from tqdm import tqdm

    # Combine and limit to max_images
    all_data = train_set + val_set + test_set
    all_data = all_data[:max_images]

    print(f"Extracting features from {len(all_data)} images (limited sample)...")

    features = []
    for img_info in tqdm(all_data):
        feat = extract_features(img_info["path"], img_info["species_key"], img_info["health"])
        if feat:
            features.append(feat)

    df = pd.DataFrame(features)

    # Split back into train/val/test
    train_df = df.iloc[:int(len(df) * 0.7)]
    val_df = df.iloc[int(len(df) * 0.7):int(len(df) * 0.85)]
    test_df = df.iloc[int(len(df) * 0.85):]

    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    return train_df, val_df, test_df


def train_ml_models():
    """Train both ML models"""
    from data_preprocessing import DataPreprocessor

    # Load dataset
    preprocessor = DataPreprocessor()
    dataset_info = preprocessor.scan_dataset()
    train_set, val_set, test_set = preprocessor.split_dataset(dataset_info)

    # Extract features on-the-fly
    train_df, val_df, test_df = extract_features_from_dataset(train_set, val_set, test_set)

    print("=" * 60)
    print("Training ML Models")
    print("=" * 60)

    # Train Severity Classifier
    print("\n" + "=" * 50)
    print("Severity Classifier (Random Forest)")
    print("=" * 50)
    severity_model = SeverityClassifier()
    severity_model.train(train_df, val_df)
    severity_model.save(CHECKPOINTS_DIR / "severity_model.pkl")

    # Train Risk Predictor
    print("\n" + "=" * 50)
    print("Risk Predictor (XGBoost)")
    print("=" * 50)
    risk_model = RiskPredictor()
    risk_model.train(train_df, val_df)
    risk_model.save(CHECKPOINTS_DIR / "risk_model.pkl")

    print("\n" + "=" * 60)
    print("ML Models Training Complete!")
    print("=" * 60)


if __name__ == "__main__":
    train_ml_models()
