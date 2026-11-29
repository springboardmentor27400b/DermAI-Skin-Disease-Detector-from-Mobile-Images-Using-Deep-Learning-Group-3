"""
backend/experiment_evaluator.py

DermAI Module 7 – Phase 7.2c: Experiment Evaluation Engine
==========================================================
Provides comprehensive, standardized evaluation metrics across dermatological
classification models (six-class PAD-UFES-20 dataset):

Metrics computed:
- Overall Accuracy
- Macro F1
- Weighted F1
- Per-class Precision, Recall, F1-Score, and Support for all 6 classes
- Specific focus metrics: MEL Recall, MEL F1, SCC Recall, SCC F1
- Confusion Matrix (6x6)

Supports test-set protection: evaluates only on requested split without leakage.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from augmentations import get_eval_transform
from model_factory import create_model
from train_model import SkinLesionDataset


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_DIR / "dataset"
PROCESSED_DIR = DATASET_DIR / "processed"

PAD_CLASSES: List[str] = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
CLASS_TO_IDX: Dict[str, int] = {cls_name: i for i, cls_name in enumerate(PAD_CLASSES)}


def evaluate_checkpoint(
    model_path: Union[str, Path],
    split: str = "val",
    arch: str = "resnet18",
    batch_size: int = 16,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Load a trained model checkpoint and perform detailed evaluation on the specified split.

    Args:
        model_path: Path to .pth state dict
        split: Split name ('val' or 'test')
        arch: Model architecture (default: resnet18)
        batch_size: Evaluation batch size
        device: Torch device (defaults to cpu)

    Returns:
        Structured evaluation dictionary containing overall and per-class metrics.
    """
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found at: {model_path}")

    if device is None:
        device = torch.device("cpu")

    split_csv = PROCESSED_DIR / f"{split}.csv"
    if not split_csv.is_file():
        raise FileNotFoundError(f"Split CSV not found at: {split_csv}")

    # Build model and load weights
    model = create_model(arch=arch, num_classes=len(PAD_CLASSES), pretrained=False)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    # Deterministic evaluation transform
    eval_transform = get_eval_transform(image_size=224)
    dataset = SkinLesionDataset(split_csv, split, CLASS_TO_IDX, eval_transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    all_preds: List[int] = []
    all_labels: List[int] = []
    all_probs: List[np.ndarray] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            probs = F.softmax(outputs, dim=1).cpu().numpy()
            preds = outputs.argmax(dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
            all_probs.extend(probs)

    all_preds_arr = np.array(all_preds)
    all_labels_arr = np.array(all_labels)

    # Compute overall metrics
    acc = float(accuracy_score(all_labels_arr, all_preds_arr))
    macro_f1 = float(f1_score(all_labels_arr, all_preds_arr, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(all_labels_arr, all_preds_arr, average="weighted", zero_division=0))

    # Compute per-class precision, recall, f1, support
    prec, rec, f1s, supp = precision_recall_fscore_support(
        all_labels_arr,
        all_preds_arr,
        labels=list(range(len(PAD_CLASSES))),
        zero_division=0,
    )

    per_class: Dict[str, Dict[str, float]] = {}
    for i, cls_name in enumerate(PAD_CLASSES):
        per_class[cls_name] = {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1s[i]), 4),
            "support": int(supp[i]),
        }

    # Confusion matrix
    cm = confusion_matrix(
        all_labels_arr,
        all_preds_arr,
        labels=list(range(len(PAD_CLASSES))),
    ).tolist()

    # Focus metrics for critical minority classes
    mel_metrics = per_class.get("MEL", {})
    scc_metrics = per_class.get("SCC", {})

    return {
        "split": split,
        "sample_count": len(all_labels),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "mel_recall": mel_metrics.get("recall", 0.0),
        "mel_f1": mel_metrics.get("f1", 0.0),
        "scc_recall": scc_metrics.get("recall", 0.0),
        "scc_f1": scc_metrics.get("f1", 0.0),
        "per_class": per_class,
        "confusion_matrix": cm,
        "classes": PAD_CLASSES,
    }

