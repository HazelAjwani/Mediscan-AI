"""
Module 3 – Grad-CAM Visualization
Owner  : Hazel Ajwani

Generates Gradient-weighted Class Activation Maps (Grad-CAM) for the
ResNet-18 pneumonia detector, overlaid on the original chest X-ray.

Hooks into model.layer4[-1] — the last residual block — to capture:
  - Forward activations  (spatial feature maps from the final conv layer)
  - Backward gradients   (which spatial regions drive the predicted class)

The resulting heatmap highlights the lung regions the model focused on when
making the pneumonia/normal prediction, providing visual evidence for the
clinician.

Paper reference (Sections III-D, V):
  'Grad-CAM visualisations have been reported to increase clinician-perceived
   transparency' [ref 9].  MediScan AI renders the heatmap overlay directly
   in the results dashboard alongside the SHAP and LIME outputs.
"""

import base64
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from preprocessing.image_preprocessor import preprocess_single_image, CLASS_NAMES

MODELS_DIR = ROOT / "saved_models"


# ──────────────────────────────────────────────────────────────────────────────
# Lazy model loader (avoids circular import with train_resnet)
# ──────────────────────────────────────────────────────────────────────────────
def _load_pneumonia_model():
    """Load ResNet-18 and calibration temperature from saved_models/."""
    from torchvision import models
    import torch.nn as nn

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(MODELS_DIR / "pneumonia_resnet18.pth", map_location=device)

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(512, 2)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, checkpoint["temperature"], device


# ──────────────────────────────────────────────────────────────────────────────
# Grad-CAM engine
# ──────────────────────────────────────────────────────────────────────────────
class GradCAM:
    """
    Grad-CAM for ResNet-18.

    Algorithm:
      1. Forward pass → store activations from model.layer4[-1]
      2. Backward pass for target class → store gradients
      3. Compute α_k = global average pool of gradients per channel
      4. L_Grad-CAM = ReLU(Σ_k  α_k · A_k)
      5. Upsample to original image dimensions
    """

    def __init__(self, model: torch.nn.Module, device: torch.device):
        self.model = model
        self.device = device
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handles: list = []
        self._attach_hooks()

    def _attach_hooks(self) -> None:
        target_layer = self.model.layer4[-1]

        def _save_activations(module, inp, out):
            self._activations = out.detach()

        def _save_gradients(module, grad_in, grad_out):
            self._gradients = grad_out[0].detach()

        self._handles = [
            target_layer.register_forward_hook(_save_activations),
            target_layer.register_full_backward_hook(_save_gradients),
        ]

    def detach(self) -> None:
        for h in self._handles:
            h.remove()

    def compute(self, tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        """
        Parameters
        ----------
        tensor    : (1, 3, 224, 224) preprocessed image tensor
        class_idx : 0 = NORMAL, 1 = PNEUMONIA

        Returns
        -------
        heatmap : np.ndarray (H, W), values in [0, 1]
        """
        self.model.eval()
        tensor = tensor.to(self.device).requires_grad_(True)

        # Forward
        output = self.model(tensor)
        self.model.zero_grad()

        # Backward for the target class
        output[0, class_idx].backward()

        # α_k = global average pooling of gradients  (C,)
        weights = self._gradients[0].mean(dim=(1, 2))

        # Weighted sum of activation maps
        activations = self._activations[0]             # (C, H, W)
        cam = torch.zeros(activations.shape[1:], device=self.device)
        for k, w in enumerate(weights):
            cam += w * activations[k]

        cam = F.relu(cam)

        # Normalise to [0, 1]
        cam = cam.cpu().numpy()
        if cam.max() > 1e-8:
            cam = cam / cam.max()

        return cam


# ──────────────────────────────────────────────────────────────────────────────
# Utility
# ──────────────────────────────────────────────────────────────────────────────
def _encode_figure(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=130)
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("utf-8")
    buf.close()
    plt.close(fig)
    return b64


def _resize_cam(cam: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    """Bilinear upscale of cam (H, W) → target_size (W, H) using PIL."""
    cam_uint8 = (cam * 255).astype(np.uint8)
    cam_img = Image.fromarray(cam_uint8).resize(target_size, Image.BILINEAR)
    return np.array(cam_img) / 255.0


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────
def generate_gradcam_overlay(
    image_path: str | Path,
    overlay_alpha: float = 0.45,
) -> dict:
    """
    Generate Grad-CAM heatmap and overlay it on the original X-ray.

    Parameters
    ----------
    image_path    : path to a JPEG/PNG chest X-ray image
    overlay_alpha : transparency of the heatmap layer (0=invisible, 1=opaque)

    Returns
    -------
    dict
        overlay_b64      : base64 PNG — 3-panel figure (original | heatmap | overlay)
        heatmap_b64      : base64 PNG — raw heatmap only (jet colormap)
        predicted_class  : 'NORMAL' or 'PNEUMONIA'
        confidence       : float — calibrated probability of predicted class
        probabilities    : {'NORMAL': float, 'PNEUMONIA': float}
    """
    model, temperature, device = _load_pneumonia_model()

    # ── Inference ─────────────────────────────────────────────────────────────
    tensor = preprocess_single_image(image_path)
    with torch.no_grad():
        logits   = model(tensor.to(device))
        cal_logits = logits / max(float(temperature), 0.05)
        probs    = torch.softmax(cal_logits, dim=1).cpu().numpy()[0]
    pred_idx       = int(probs.argmax())
    predicted_class = CLASS_NAMES[pred_idx]
    confidence      = float(probs[pred_idx])

    # ── Grad-CAM ──────────────────────────────────────────────────────────────
    grad_cam = GradCAM(model, device)
    heatmap  = grad_cam.compute(tensor, class_idx=pred_idx)
    grad_cam.detach()

    # ── Overlay ───────────────────────────────────────────────────────────────
    original_img = Image.open(image_path).convert("RGB")
    orig_w, orig_h = original_img.size
    heatmap_resized = _resize_cam(heatmap, (orig_w, orig_h))

    # Risk colour — red for pneumonia, green for normal
    risk_color = "#D32F2F" if predicted_class == "PNEUMONIA" else "#2E7D32"

    # 3-panel figure: original | heatmap | overlay
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(original_img, cmap="gray")
    axes[0].set_title("Original X-Ray", fontweight="bold")
    axes[0].axis("off")

    im = axes[1].imshow(heatmap_resized, cmap="jet")
    axes[1].set_title("Grad-CAM Heatmap\n(layer4[-1] activations)", fontweight="bold")
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(original_img, cmap="gray")
    axes[2].imshow(heatmap_resized, cmap="jet", alpha=overlay_alpha)
    for spine in axes[2].spines.values():
        spine.set_visible(True)
        spine.set_edgecolor(risk_color)
        spine.set_linewidth(3.5)
    axes[2].set_title(
        f"Overlay  |  {predicted_class}  ({confidence:.1%})",
        fontweight="bold", color=risk_color,
    )
    axes[2].axis("off")

    plt.suptitle(
        "Grad-CAM Explanation — ResNet-18 Pneumonia Detector",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    overlay_b64 = _encode_figure(fig)

    # Standalone heatmap PNG (used in dashboard thumbnail)
    fig2, ax2 = plt.subplots(figsize=(5, 5))
    ax2.imshow(heatmap_resized, cmap="jet")
    ax2.axis("off")
    heatmap_b64 = _encode_figure(fig2)

    return {
        "overlay_b64":     overlay_b64,
        "heatmap_b64":     heatmap_b64,
        "predicted_class": predicted_class,
        "confidence":      confidence,
        "probabilities":   {cls: float(p) for cls, p in zip(CLASS_NAMES, probs)},
    }


# ──────────────────────────────────────────────────────────────────────────────
# Entry point — demo
# ──────────────────────────────────────────────────────────────────────────────
def run_demo() -> None:
    """Run Grad-CAM on one sample image from the test set."""
    print("=" * 60)
    print("MediScan AI – Module 3: Grad-CAM Demo")
    print("=" * 60)
    print("\nNote: requires saved_models/pneumonia_resnet18.pth")
    print("      Run ml/pneumonia/train_resnet.py first.")

    # Find a test image
    test_dir = ROOT / "data" / "raw" / "chest_xray" / "test"
    sample = next((test_dir / "PNEUMONIA").glob("*.jpeg"), None) or \
             next((test_dir / "PNEUMONIA").glob("*.jpg"), None)

    if sample is None:
        print("[skip] No test images found in data/raw/chest_xray/test/PNEUMONIA/")
        return

    print(f"\n[image] {sample.name}")
    result = generate_gradcam_overlay(sample)

    print(f"  Predicted : {result['predicted_class']}")
    print(f"  Confidence: {result['confidence']:.4f}")
    print(f"  Probs     : {result['probabilities']}")

    out_dir = ROOT / "data" / "processed" / "chest_xray"
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "gradcam_overlay.png").write_bytes(base64.b64decode(result["overlay_b64"]))
    (out_dir / "gradcam_heatmap.png").write_bytes(base64.b64decode(result["heatmap_b64"]))
    print(f"  Overlay saved → {out_dir}/gradcam_overlay.png")
    print(f"  Heatmap saved → {out_dir}/gradcam_heatmap.png")
    print("\n[done] Grad-CAM demo complete.\n")


if __name__ == "__main__":
    run_demo()
