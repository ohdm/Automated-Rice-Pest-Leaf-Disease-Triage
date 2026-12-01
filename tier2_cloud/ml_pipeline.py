"""
Tier 2 PyTorch-to-ONNX Training & Active Learning Pipeline for AniScan PH.

Assembles:
  1. Base dataset images in `data/dataset/<ClassName>/`
  2. Officer-verified field scans from SQLite `scans` table (`verified_label` is set)

Trains per cycle:
  - Cloud Verification Model : torchvision ResNet18        -> `models/cloud_resnet18_<version>.pt`
  - Mobile On-Device Model   : torchvision MobileNetV3-Small -> `models/mobile_mobilenetv3_<version>.onnx`

Registers the version (`v1.0`, `v1.1`, ...) in SQLite `model_registry`.

Usage:
  python tier2_cloud/ml_pipeline.py --epochs 2
  python tier2_cloud/ml_pipeline.py --epochs 5 --data-dir data/dataset
"""

from __future__ import annotations

import argparse
import copy
import random
import sys
from pathlib import Path
from typing import Any

import onnx
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

import database  # noqa: E402
from database import CLASSES, DEFAULT_DB_PATH  # noqa: E402

DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class RiceLeafDataset(Dataset):
    """Lightweight PIL + torchvision Dataset supporting mixed folder + synced scan paths."""

    def __init__(self, samples: list[tuple[Path, int]], transform: transforms.Compose):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path, label_idx = self.samples[idx]
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
        return self.transform(rgb), label_idx


def get_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_tf, val_tf


def resolve_scan_image_path(raw_path: str) -> Path:
    candidate = Path(raw_path)
    if candidate.exists():
        return candidate
    rel_candidate = PROJECT_ROOT / raw_path
    return rel_candidate


def collect_dataset_samples(
    data_dir: Path = DEFAULT_DATA_DIR,
    db_path: Path = DEFAULT_DB_PATH,
    seed: int = 42,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]], dict[str, int]]:
    """
    Combine base dataset folders + officer-verified field scans and perform a stratified 80/20 split.
    """
    per_class: dict[int, list[Path]] = {i: [] for i in range(len(CLASSES))}
    base_count = 0
    verified_count = 0

    for cls_idx, cls_name in enumerate(CLASSES):
        cls_folder = data_dir / cls_name
        if cls_folder.exists():
            files = sorted(
                f for f in cls_folder.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS
            )
            per_class[cls_idx].extend(files)
            base_count += len(files)

    # Append officer-verified scans from SQLite (Active Learning loop)
    for scan in database.get_verified_scans(db_path=db_path):
        v_label = scan.get("verified_label")
        if v_label in CLASSES:
            img_path = resolve_scan_image_path(scan["image_path"])
            if img_path.exists():
                cls_idx = CLASSES.index(v_label)
                per_class[cls_idx].append(img_path)
                verified_count += 1

    total_samples = sum(len(v) for v in per_class.values())
    if total_samples == 0:
        raise RuntimeError(
            f"No training images found in {data_dir}. "
            f"Run `python scripts/create_sample_dataset.py` first or place real dataset images."
        )

    rng = random.Random(seed)
    train_samples: list[tuple[Path, int]] = []
    val_samples: list[tuple[Path, int]] = []

    for cls_idx, paths in per_class.items():
        if not paths:
            continue
        shuffled = list(paths)
        rng.shuffle(shuffled)
        if len(shuffled) == 1:
            train_samples.append((shuffled[0], cls_idx))
            val_samples.append((shuffled[0], cls_idx))
        else:
            val_n = max(1, int(round(len(shuffled) * 0.2)))
            val_slice = shuffled[:val_n]
            train_slice = shuffled[val_n:]
            train_samples.extend((p, cls_idx) for p in train_slice)
            val_samples.extend((p, cls_idx) for p in val_slice)

    rng.shuffle(train_samples)
    stats = {
        "base_samples": base_count,
        "verified_field_samples": verified_count,
        "total_samples": total_samples,
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
    }
    return train_samples, val_samples, stats


def build_cloud_resnet18(num_classes: int = 4, pretrained: bool = True) -> nn.Module:
    if pretrained:
        try:
            weights = models.ResNet18_Weights.DEFAULT
            model = models.resnet18(weights=weights)
        except Exception as exc:
            print(f"[WARN] Could not load pretrained ResNet18 weights ({exc}); falling back to random init.")
            model = models.resnet18(weights=None)
    else:
        model = models.resnet18(weights=None)

    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_mobile_mobilenetv3(num_classes: int = 4, pretrained: bool = True) -> nn.Module:
    if pretrained:
        try:
            weights = models.MobileNet_V3_Small_Weights.DEFAULT
            model = models.mobilenet_v3_small(weights=weights)
        except Exception as exc:
            print(f"[WARN] Could not load pretrained MobileNetV3-Small weights ({exc}); falling back to random init.")
            model = models.mobilenet_v3_small(weights=None)
    else:
        model = models.mobilenet_v3_small(weights=None)

    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def evaluate_accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits = model(inputs)
            preds = logits.argmax(dim=1)
            correct += int((preds == targets).sum().item())
            total += int(targets.size(0))
    return (100.0 * correct / total) if total > 0 else 0.0


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    epochs: int,
    lr: float,
    device: torch.device,
    label: str,
) -> tuple[nn.Module, float]:
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_acc = -1.0
    best_weights = copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * int(targets.size(0))
            seen += int(targets.size(0))

        avg_loss = running_loss / max(1, seen)
        val_acc = evaluate_accuracy(model, val_loader, device)
        print(f"  [{label}] Epoch {epoch}/{epochs} — loss: {avg_loss:.4f} — val_acc: {val_acc:.2f}%")

        if val_acc >= best_acc:
            best_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    return model, best_acc


def export_to_single_file_onnx(model: nn.Module, onnx_path: Path) -> float:
    """
    Export MobileNetV3-Small to ONNX (opset 14, input='input', output='logits') and guarantee
    all weights are embedded inside the single `.onnx` file for browser IndexedDB streaming.
    Returns exported file size in KB.
    """
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_model = copy.deepcopy(model).cpu().eval()
    dummy_input = torch.randn(1, 3, 224, 224, dtype=torch.float32)

    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": 14,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["logits"],
    }

    try:
        torch.onnx.export(cpu_model, dummy_input, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(cpu_model, dummy_input, str(onnx_path), **export_kwargs)

    # Consolidate external `.onnx.data` if the exporter split weights out
    ext_data = Path(str(onnx_path) + ".data")
    onnx_proto = onnx.load(str(onnx_path), load_external_data=True)
    if ext_data.exists():
        onnx.save_model(onnx_proto, str(onnx_path), save_as_external_data=False)
        ext_data.unlink(missing_ok=True)

    onnx.checker.check_model(onnx_proto)
    size_kb = onnx_path.stat().st_size / 1024.0
    return size_kb


def run_training_pipeline(
    data_dir: Path = DEFAULT_DATA_DIR,
    db_path: Path = DEFAULT_DB_PATH,
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 5e-4,
    pretrained: bool = True,
) -> dict[str, Any]:
    """
    Execute a full Tier 2 training cycle (Cloud ResNet18 + Mobile MobileNetV3-Small ONNX)
    and register the new version in SQLite `model_registry`.
    """
    torch.manual_seed(42)
    random.seed(42)

    database.init_db(db_path)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    version = database.get_next_model_version(db_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_samples, val_samples, stats = collect_dataset_samples(data_dir=data_dir, db_path=db_path)
    train_tf, val_tf = get_transforms()

    train_ds = RiceLeafDataset(train_samples, train_tf)
    val_ds = RiceLeafDataset(val_samples, val_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"\n=== AniScan PH Training Pipeline ({version}) on {device} ===")
    print(
        f"Dataset: {stats['total_samples']} total "
        f"({stats['base_samples']} base + {stats['verified_field_samples']} officer-verified) "
        f"| Train: {stats['train_samples']}, Val: {stats['val_samples']}"
    )

    # 1. Train Cloud Model (ResNet18)
    print("\n[1/2] Training Cloud Model (ResNet18)...")
    cloud_model = build_cloud_resnet18(num_classes=len(CLASSES), pretrained=pretrained)
    cloud_model, cloud_val_acc = train_model(
        cloud_model,
        train_loader,
        val_loader,
        epochs=epochs,
        lr=lr,
        device=device,
        label="Cloud ResNet18",
    )

    cloud_rel_path = f"models/cloud_resnet18_{version}.pt"
    cloud_abs_path = PROJECT_ROOT / cloud_rel_path
    torch.save(
        {
            "version": version,
            "arch": "ResNet18",
            "classes": CLASSES,
            "val_acc": cloud_val_acc,
            "state_dict": cloud_model.cpu().state_dict(),
        },
        cloud_abs_path,
    )

    # 2. Train Mobile Model (MobileNetV3-Small) & Export ONNX
    print("\n[2/2] Training Mobile Model (MobileNetV3-Small)...")
    mobile_model = build_mobile_mobilenetv3(num_classes=len(CLASSES), pretrained=pretrained)
    mobile_model, mobile_val_acc = train_model(
        mobile_model,
        train_loader,
        val_loader,
        epochs=epochs,
        lr=lr,
        device=device,
        label="Mobile MobileNetV3-Small",
    )

    mobile_rel_path = f"models/mobile_mobilenetv3_{version}.onnx"
    mobile_abs_path = PROJECT_ROOT / mobile_rel_path
    print(f"\nExporting Mobile ONNX artifact -> {mobile_rel_path} ...")
    mobile_size_kb = export_to_single_file_onnx(mobile_model, mobile_abs_path)

    # 3. Register in SQLite Model Registry
    record = database.register_model(
        version=version,
        cloud_val_acc=cloud_val_acc,
        mobile_val_acc=mobile_val_acc,
        mobile_size_kb=mobile_size_kb,
        num_train_samples=stats["train_samples"],
        cloud_path=cloud_rel_path,
        mobile_onnx_path=mobile_rel_path,
        db_path=db_path,
    )

    print(
        f"\n[OK] Registered {version}: "
        f"Cloud Acc={record['cloud_val_acc']}% | "
        f"Mobile Acc={record['mobile_val_acc']}% | "
        f"ONNX Size={record['mobile_size_kb']:.1f} KB"
    )
    return {
        "model": record,
        "dataset_stats": stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AniScan PH Tier 2 Cloud + Tier 1 ONNX models.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Path to 4-class dataset directory (default: data/dataset)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Training epochs per model (default: 3)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Mini-batch size (default: 16)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-4,
        help="Adam learning rate (default: 5e-4)",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Disable ImageNet transfer-learning weights and train from random initialization",
    )
    args = parser.parse_args()

    run_training_pipeline(
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        pretrained=not args.no_pretrained,
    )


if __name__ == "__main__":
    main()
