"""
Phase 3: Model Training & Evaluation Script.

Loads normalized hand landmark features from data_collection/gestures.csv,
splits train/test BY SESSION (so near-duplicate consecutive frames never leak
between train and test), compares Random Forest, SVM (RBF), and MLP, and saves
the best model + StandardScaler with joblib.

Usage:
    python training/train.py
"""

import argparse
import csv
import json
from pathlib import Path
import sys

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.landmarks import FEATURE_DIM

DEFAULT_CSV_PATH = PROJECT_ROOT / "data_collection" / "gestures.csv"
MODELS_DIR = PROJECT_ROOT / "models"


def load_dataset(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load X (N, 63), y (N,), and session_ids (N,) from the collected CSV."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Run data_collection/collect_data.py first."
        )

    features_list: list[list[float]] = []
    labels_list: list[str] = []
    sessions_list: list[str] = []

    feature_cols = [f"f{i}" for i in range(FEATURE_DIM)]
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            features_list.append([float(row[col]) for col in feature_cols])
            labels_list.append(row["label"])
            sessions_list.append(row["session_id"])

    X = np.asarray(features_list, dtype=np.float32)
    y = np.asarray(labels_list)
    sessions = np.asarray(sessions_list)
    return X, y, sessions


def split_by_session(
    X: np.ndarray, y: np.ndarray, sessions: np.ndarray, test_size: float = 0.25
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split data by session_id so all frames from a recording stay together."""
    unique_sessions = np.unique(sessions)
    if len(unique_sessions) < 2:
        print(
            "WARNING: Only 1 session_id found! Falling back to stratified random split. "
            "Collect at least 2 sessions for leak-free evaluation."
        )
        return train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=sessions))
    print(
        f"Session-based split: {len(np.unique(sessions[train_idx]))} train session(s), "
        f"{len(np.unique(sessions[test_idx]))} test session(s)."
    )
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate gesture classifiers.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args()

    X, y, sessions = load_dataset(args.csv)
    print(f"Loaded {len(X)} samples across {len(np.unique(y))} classes: {sorted(np.unique(y))}")

    X_train, X_test, y_train, y_test = split_by_session(X, y, sessions)
    print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}\n")

    # Fit scaler ONLY on training data to prevent test-set leakage.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
        "SVM_RBF": SVC(kernel="rbf", C=1.0, probability=True, random_state=42),
        "MLP": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, random_state=42),
    }

    labels_sorted = sorted(np.unique(y))
    best_name = ""
    best_model = None
    best_f1 = -1.0
    best_acc = -1.0

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)

        acc = float(accuracy_score(y_test, y_pred))
        f1 = float(f1_score(y_test, y_pred, average="macro"))
        cm = confusion_matrix(y_test, y_pred, labels=labels_sorted)

        print(f"=== {name} ===")
        print(f"Accuracy: {acc:.4f} | Macro F1: {f1:.4f}")
        print("Confusion Matrix (rows=true, cols=pred):", labels_sorted)
        print(cm)
        print(classification_report(y_test, y_pred, zero_division=0))

        if (f1, acc) > (best_f1, best_acc):
            best_f1 = f1
            best_acc = acc
            best_name = name
            best_model = model

    args.models_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.models_dir / "gesture_model.joblib"
    scaler_path = args.models_dir / "scaler.joblib"
    meta_path = args.models_dir / "model_metadata.json"

    joblib.dump(best_model, model_path)
    joblib.dump(scaler, scaler_path)
    meta_path.write_text(
        json.dumps(
            {
                "best_model": best_name,
                "accuracy": round(best_acc, 4),
                "macro_f1": round(best_f1, 4),
                "classes": labels_sorted,
                "feature_dim": FEATURE_DIM,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Best model: {best_name} (Macro F1={best_f1:.4f}, Acc={best_acc:.4f})")
    print(f"Saved model -> {model_path}")
    print(f"Saved scaler -> {scaler_path}")
    print(f"Saved metadata -> {meta_path}")


if __name__ == "__main__":
    main()
