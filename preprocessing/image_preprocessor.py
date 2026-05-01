"""
Module 1 – Medical Image Preprocessor
Dataset : Kaggle Chest X-Ray Images (Pneumonia)
Model   : ResNet-18 (fine-tuned) – expects 224×224 RGB input

Transforms (aligned with MediScan AI paper – Section III-B):
  Train : Resize → RandomHorizontalFlip (p=0.5) → RandomRotation(±10°)
          → ToTensor → Normalize (ImageNet stats)
  Val   : Resize → CenterCrop → ToTensor → Normalize
  Test  : Resize → CenterCrop → ToTensor → Normalize

This module provides:
  - get_transforms()        – returns train/val/test transform dicts
  - get_dataloaders()       – returns DataLoader objects for train/val/test
  - get_class_weights()     – tensor for weighted sampling (handles 74/26 imbalance)
  - describe_dataset()      – prints per-split image counts
"""

from pathlib import Path

# torch/torchvision are imported lazily inside functions that require them
# so this module can be safely imported even before torch is installed
# (e.g. to call describe_dataset() during EDA)

# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
XRAY_DIR = ROOT / "data" / "raw" / "chest_xray"

# ──────────────────────────────────────────────────────────────────────────────
# ImageNet normalisation statistics (standard for ResNet pre-trained weights)
# ──────────────────────────────────────────────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 4

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]   # label 0 = NORMAL, label 1 = PNEUMONIA


# ──────────────────────────────────────────────────────────────────────────────
# Transforms
# ──────────────────────────────────────────────────────────────────────────────
def get_transforms() -> dict:
    """
    Returns a dict with keys 'train', 'val', 'test'.
    Training includes online augmentation (flip + rotation).
    Val/test use deterministic resize only.
    """
    from torchvision import transforms as T

    normalise = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    train_transform = T.Compose([
        T.Resize((IMAGE_SIZE + 20, IMAGE_SIZE + 20)),
        T.RandomCrop(IMAGE_SIZE),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomRotation(degrees=10),
        T.ToTensor(),
        normalise,
    ])

    eval_transform = T.Compose([
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.ToTensor(),
        normalise,
    ])

    return {
        "train": train_transform,
        "val": eval_transform,
        "test": eval_transform,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Datasets and DataLoaders
# ──────────────────────────────────────────────────────────────────────────────
def get_datasets(xray_dir: Path = XRAY_DIR) -> dict:
    """Load ImageFolder datasets for train / val / test splits."""
    from torchvision import datasets as tvdatasets

    tfms = get_transforms()
    return {
        split: tvdatasets.ImageFolder(
            root=str(xray_dir / split),
            transform=tfms[split],
        )
        for split in ("train", "val", "test")
    }


def _make_weighted_sampler(dataset):
    """
    Build a WeightedRandomSampler to address class imbalance
    (74% PNEUMONIA / 26% NORMAL in the training set).
    """
    import torch
    from torch.utils.data import WeightedRandomSampler

    targets = torch.tensor(dataset.targets)
    class_counts = torch.bincount(targets)
    weights = 1.0 / class_counts.float()
    sample_weights = weights[targets]
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )


def get_dataloaders(
    xray_dir: Path = XRAY_DIR,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    use_weighted_sampler: bool = True,
) -> dict:
    """
    Returns DataLoader dict with keys 'train', 'val', 'test'.

    Parameters
    ----------
    use_weighted_sampler :
        If True, training DataLoader uses WeightedRandomSampler to
        counteract the 74/26 PNEUMONIA/NORMAL class imbalance.
    """
    import torch
    from torch.utils.data import DataLoader

    dsets = get_datasets(xray_dir)
    loaders: dict = {}

    for split, dataset in dsets.items():
        shuffle = False
        sampler = None

        if split == "train":
            if use_weighted_sampler:
                sampler = _make_weighted_sampler(dataset)
            else:
                shuffle = True

        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    return loaders


# ──────────────────────────────────────────────────────────────────────────────
# Inference-time preprocessing for a single uploaded image
# ──────────────────────────────────────────────────────────────────────────────
def preprocess_single_image(image_path):
    """
    Load a single X-ray image from disk and return the preprocessed tensor
    ready for model inference.

    Returns
    -------
    torch.Tensor of shape (1, 3, 224, 224)
    """
    import torch
    from PIL import Image

    tfm = get_transforms()["test"]
    img = Image.open(image_path).convert("RGB")
    tensor = tfm(img).unsqueeze(0)    # add batch dimension
    return tensor


# ──────────────────────────────────────────────────────────────────────────────
# Utility
# ──────────────────────────────────────────────────────────────────────────────
def describe_dataset(xray_dir: Path = XRAY_DIR) -> None:
    """Print per-split, per-class image counts."""
    print("=" * 50)
    print("Chest X-Ray Dataset Summary")
    print("=" * 50)
    total = 0
    for split in ("train", "val", "test"):
        split_dir = xray_dir / split
        if not split_dir.exists():
            print(f"  [{split}] directory not found: {split_dir}")
            continue
        normal = len(list((split_dir / "NORMAL").glob("*.jpeg")) +
                     list((split_dir / "NORMAL").glob("*.jpg")))
        pneumonia = len(list((split_dir / "PNEUMONIA").glob("*.jpeg")) +
                        list((split_dir / "PNEUMONIA").glob("*.jpg")))
        split_total = normal + pneumonia
        total += split_total
        pct_pneumonia = 100 * pneumonia / split_total if split_total else 0
        print(f"  {split:6s}: NORMAL={normal:4d}  PNEUMONIA={pneumonia:4d}  "
              f"total={split_total:5d}  ({pct_pneumonia:.1f}% pneumonia)")
    print(f"  {'TOTAL':6s}: {total} images")
    print("=" * 50)


if __name__ == "__main__":
    describe_dataset()
    print("\nLoading dataloaders (may take a moment)...")
    loaders = get_dataloaders(num_workers=0)
    for split, loader in loaders.items():
        imgs, labels = next(iter(loader))
        print(f"  [{split}] batch shape: {imgs.shape}  labels: {labels[:8].tolist()}")
