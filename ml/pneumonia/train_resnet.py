"""
Module 2 – Pneumonia Detection (ResNet-18 Fine-tuning)
Owner  : Atharva Duse

Architecture (paper Section III-C):
  ResNet-18 pre-trained on ImageNet, final FC replaced with Linear(512, 2).
  Training: Adam + cosine annealing LR + early stopping (patience=5).
  Calibration: Temperature scaling (post-hoc) on the validation set.

Inputs  : data/raw/chest_xray/  (5,856 JPEG images)
Outputs : saved_models/pneumonia_resnet18.pth
            {state_dict, temperature, best_epoch, test_metrics, history}

Target metrics (paper Section IV-B):
  Accuracy    : 92.3%
  Sensitivity : 94.1%
  Specificity : 89.7%
  AUC-ROC     : 0.96
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score, classification_report, roc_auc_score,
)
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import models

from preprocessing.image_preprocessor import CLASS_NAMES, get_dataloaders

# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────
MODELS_DIR = ROOT / "saved_models"
MODELS_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 20
PATIENCE = 5
LR = 0.001
BATCH_SIZE = 32

# Class counts in training set: NORMAL=1341, PNEUMONIA=3875
# Inverse-frequency weights so each class contributes equally to the loss
_TRAIN_CLASS_COUNTS = torch.tensor([1341.0, 3875.0])
_CLASS_WEIGHTS = (_TRAIN_CLASS_COUNTS.sum() / (2.0 * _TRAIN_CLASS_COUNTS))  # [1.945, 0.756]


# ──────────────────────────────────────────────────────────────────────────────
# Model construction
# ──────────────────────────────────────────────────────────────────────────────
def build_model() -> nn.Module:
    """
    ResNet-18 with ImageNet pre-trained weights.
    Final fully connected layer replaced: Linear(512 → 2).
    """
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    in_features = model.fc.in_features          # 512 for ResNet-18
    model.fc = nn.Linear(in_features, 2)        # binary head
    return model.to(DEVICE)


# ──────────────────────────────────────────────────────────────────────────────
# Temperature scaling (post-hoc calibration – paper Section III-C)
# ──────────────────────────────────────────────────────────────────────────────
class TemperatureScaling(nn.Module):
    """
    Learns a single scalar T such that p = softmax(logits / T).
    Reduces calibration error without touching model weights.
    Paper reports: mean calibration error 0.082 → 0.031 after scaling.
    """

    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature.clamp(min=0.05)   # prevent division by ≈0


def calibrate_temperature(model: nn.Module, val_loader) -> TemperatureScaling:
    """Fit temperature on the validation set using L-BFGS."""
    temp_scale = TemperatureScaling().to(DEVICE)
    nll_criterion = nn.CrossEntropyLoss()
    optimizer = optim.LBFGS([temp_scale.temperature], lr=0.05, max_iter=100)

    # Collect all logits and labels (no gradients through the base model)
    logits_list, labels_list = [], []
    model.eval()
    with torch.no_grad():
        for imgs, labels in val_loader:
            logits_list.append(model(imgs.to(DEVICE)).cpu())
            labels_list.append(labels)
    logits_all = torch.cat(logits_list)
    labels_all = torch.cat(labels_list)

    def _eval():
        optimizer.zero_grad()
        loss = nll_criterion(temp_scale(logits_all.to(DEVICE)), labels_all.to(DEVICE))
        loss.backward()
        return loss

    optimizer.step(_eval)
    T = temp_scale.temperature.item()
    print(f"[calibrate] Temperature T = {T:.4f}  (T>1 softens, T<1 sharpens probabilities)")
    return temp_scale


# ──────────────────────────────────────────────────────────────────────────────
# Training loop helpers
# ──────────────────────────────────────────────────────────────────────────────
def _train_one_epoch(model, loader, criterion, optimizer) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        all_preds.extend(outputs.argmax(dim=1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return total_loss / len(loader), accuracy_score(all_labels, all_preds)


@torch.no_grad()
def _eval_one_epoch(model, loader, criterion) -> tuple:
    model.eval()
    total_loss = 0.0
    all_preds, all_labels, all_probs = [], [], []

    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        outputs = model(imgs)
        total_loss += criterion(outputs, labels).item()

        probs = torch.softmax(outputs, dim=1)[:, 1]
        all_preds.extend(outputs.argmax(dim=1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.0
    return (total_loss / len(loader), acc, auc,
            np.array(all_labels), np.array(all_preds), np.array(all_probs))


def _compute_sensitivity_specificity(y_true, y_pred) -> tuple[float, float]:
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return sensitivity, specificity


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────
def main() -> None:
    print("=" * 60)
    print("MediScan AI – Module 2: Pneumonia ResNet-18 Training")
    print(f"Device : {DEVICE}  ({'GPU' if DEVICE.type == 'cuda' else 'CPU – training will be slow'})")
    print("=" * 60)

    # ── Data ──────────────────────────────────────────────────────────────────
    print("\n[data] Loading DataLoaders ...")
    loaders = get_dataloaders(batch_size=BATCH_SIZE, num_workers=4)
    print(f"  train={len(loaders['train'].dataset)} images  "
          f"val={len(loaders['val'].dataset)}  "
          f"test={len(loaders['test'].dataset)}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[model] ResNet-18 (ImageNet pretrained) | trainable params: {n_params:,}")

    # ── Loss, optimiser, scheduler ────────────────────────────────────────────
    criterion = nn.CrossEntropyLoss(weight=_CLASS_WEIGHTS.to(DEVICE))
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    # ── Training loop ─────────────────────────────────────────────────────────
    print(f"\n[train] Up to {EPOCHS} epochs | early stopping patience={PATIENCE}\n")
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    best_state: dict | None = None
    history = []

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        tr_loss, tr_acc = _train_one_epoch(model, loaders["train"], criterion, optimizer)
        val_loss, val_acc, val_auc, *_ = _eval_one_epoch(model, loaders["val"], criterion)
        scheduler.step()

        history.append({
            "epoch": epoch,
            "train_loss": round(tr_loss, 5), "train_acc": round(tr_acc, 4),
            "val_loss": round(val_loss, 5), "val_acc": round(val_acc, 4),
            "val_auc": round(val_auc, 4),
        })
        elapsed = time.time() - t0
        marker = " ← best" if val_loss < best_val_loss else ""
        print(f"  Epoch {epoch:02d}/{EPOCHS} | "
              f"train loss={tr_loss:.4f} acc={tr_acc:.4f} | "
              f"val loss={val_loss:.4f} acc={val_acc:.4f} AUC={val_auc:.4f} | "
              f"{elapsed:.1f}s{marker}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"\n  Early stopping at epoch {epoch} | best was epoch {best_epoch}")
                break

    # ── Restore best weights ──────────────────────────────────────────────────
    model.load_state_dict(best_state)
    print(f"\n[restore] Best weights from epoch {best_epoch} (val_loss={best_val_loss:.4f})")

    # ── Calibration ───────────────────────────────────────────────────────────
    temp_scale = calibrate_temperature(model, loaders["val"])

    # ── Test set evaluation ───────────────────────────────────────────────────
    test_loss, test_acc, test_auc, y_true, y_pred, y_proba = \
        _eval_one_epoch(model, loaders["test"], criterion)
    sensitivity, specificity = _compute_sensitivity_specificity(y_true, y_pred)

    print("\n" + "=" * 60)
    print("  Pneumonia Detection – Test Set (624 images)")
    print("=" * 60)
    print(f"  Accuracy    : {test_acc:.4f}   (paper target: 0.923)")
    print(f"  Sensitivity : {sensitivity:.4f}   (paper target: 0.941)")
    print(f"  Specificity : {specificity:.4f}   (paper target: 0.897)")
    print(f"  AUC-ROC     : {test_auc:.4f}   (paper target: 0.96)")
    print("=" * 60)
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    # ── Save ──────────────────────────────────────────────────────────────────
    save_path = MODELS_DIR / "pneumonia_resnet18.pth"
    torch.save({
        "state_dict": model.state_dict(),
        "temperature": float(temp_scale.temperature.item()),
        "best_epoch": best_epoch,
        "test_metrics": {
            "accuracy": float(test_acc),
            "sensitivity": float(sensitivity),
            "specificity": float(specificity),
            "auc_roc": float(test_auc),
        },
        "history": history,
    }, save_path)
    print(f"\n[save] Model saved to: {save_path}")
    print("[done] Module 2 – Pneumonia training complete.\n")


# ──────────────────────────────────────────────────────────────────────────────
# Inference helpers (used by Flask backend and Grad-CAM module)
# ──────────────────────────────────────────────────────────────────────────────
def load_pneumonia_model() -> tuple[nn.Module, float]:
    """
    Load the trained ResNet-18 and its calibration temperature from disk.

    Returns
    -------
    model       : ResNet-18 in eval mode, on DEVICE
    temperature : scalar float for post-hoc calibration
    """
    checkpoint = torch.load(MODELS_DIR / "pneumonia_resnet18.pth", map_location=DEVICE)
    model = build_model()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint["temperature"]


@torch.no_grad()
def predict_single_image(tensor: torch.Tensor) -> dict:
    """
    Run inference on a pre-processed image tensor.

    Parameters
    ----------
    tensor : torch.Tensor of shape (1, 3, 224, 224)
             produced by preprocessing.image_preprocessor.preprocess_single_image()

    Returns
    -------
    dict with keys: predicted_class, confidence, probabilities
    """
    model, temperature = load_pneumonia_model()
    logits = model(tensor.to(DEVICE))
    calibrated_logits = logits / max(temperature, 0.05)
    probs = torch.softmax(calibrated_logits, dim=1).cpu().numpy()[0]
    pred_idx = int(probs.argmax())
    return {
        "predicted_class": CLASS_NAMES[pred_idx],
        "confidence": float(probs[pred_idx]),
        "probabilities": {cls: float(p) for cls, p in zip(CLASS_NAMES, probs)},
    }


if __name__ == "__main__":
    main()
