"""
Organize a downloaded Kaggle rice leaf dataset into AniScan PH's 4 fixed classes:
  - data/dataset/Bacterial_Leaf_Blight/
  - data/dataset/Brown_Spot/
  - data/dataset/Healthy/
  - data/dataset/Rice_Blast/

Supports common Kaggle datasets out-of-the-box:
  1. Paddy Doctor (train_images/ with bacterial_leaf_blight, brown_spot, normal, blast)
  2. Rice Leaf Diseases / Rice Leaf Disease Image Samples (Bacterialblight, Brownspot, Healthy, Blast / Leaf blast)

Usage:
  python scripts/prepare_kaggle_dataset.py --source "C:/Users/User/Downloads/paddy-disease-classification/train_images" --max-per-class 250
"""

import argparse
import random
import re
import shutil
from pathlib import Path
from PIL import Image

CLASS_ALIASES = {
    "Bacterial_Leaf_Blight": {
        "bacterialleafblight",
        "bacterialblight",
        "blight",
        "blb",
    },
    "Brown_Spot": {
        "brownspot",
        "brownspots",
    },
    "Healthy": {
        "healthy",
        "normal",
        "healthyriceleaf",
        "healthyleaf",
    },
    "Rice_Blast": {
        "riceblast",
        "leafblast",
        "blast",
    },
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def find_matching_dirs(source_root: Path) -> dict[str, Path]:
    """Recursively locate class folders matching the 4 fixed classes."""
    matches: dict[str, Path] = {}
    candidate_dirs = [d for d in [source_root, *source_root.rglob("*")] if d.is_dir()]

    for d in candidate_dirs:
        norm = normalize_name(d.name)
        for target_cls, aliases in CLASS_ALIASES.items():
            if target_cls not in matches and norm in aliases:
                has_imgs = any(f.suffix.lower() in IMAGE_EXTS for f in d.iterdir() if f.is_file())
                if has_imgs:
                    matches[target_cls] = d
    return matches


def prepare_dataset(source_root: Path, dest_root: Path, max_per_class: int = 250, seed: int = 42) -> None:
    if not source_root.exists():
        raise FileNotFoundError(f"Source folder does not exist: {source_root}")

    matches = find_matching_dirs(source_root)
    missing = [cls for cls in CLASS_ALIASES if cls not in matches]
    if missing:
        found_dirs = [d.name for d in source_root.rglob("*") if d.is_dir()][:25]
        raise RuntimeError(
            f"Could not find folders for classes: {missing}.\n"
            f"Subfolders seen under {source_root}: {found_dirs}\n"
            f"Tip: Point --source to the directory containing class subfolders "
            f"(e.g. Paddy Doctor's 'train_images' folder)."
        )

    print("Matched source folders:")
    for cls, folder in matches.items():
        print(f"  {cls:24s} <-- {folder}")

    # Clear previous dataset (including synthetic smoke-test images)
    if dest_root.exists():
        shutil.rmtree(dest_root)

    rng = random.Random(seed)
    total_copied = 0

    for cls, src_dir in matches.items():
        files = sorted(
            [f for f in src_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS]
        )
        rng.shuffle(files)
        selected = files[:max_per_class] if max_per_class > 0 else files

        out_dir = dest_root / cls
        out_dir.mkdir(parents=True, exist_ok=True)

        valid_count = 0
        for idx, img_path in enumerate(selected, start=1):
            try:
                with Image.open(img_path) as im:
                    rgb = im.convert("RGB")
                    out_file = out_dir / f"{cls.lower()}_{idx:04d}.jpg"
                    rgb.save(out_file, format="JPEG", quality=92)
                    valid_count += 1
            except Exception as exc:
                print(f"  [WARN] Skipping unreadable file {img_path.name}: {exc}")

        total_copied += valid_count
        print(f"  [OK] {cls}: {valid_count} verified RGB images saved to {out_dir}")

    print(f"\nDataset ready! Total images: {total_copied} in {dest_root.resolve()}")
    print("Next step: python tier2_cloud/ml_pipeline.py --epochs 5")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare real Kaggle rice dataset for AniScan PH.")
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path to unzipped Kaggle dataset directory (e.g. train_images/)",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("data/dataset"),
        help="Destination folder (default: data/dataset)",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=250,
        help="Max images to copy per class (default: 250; set 0 for all)",
    )
    args = parser.parse_args()
    prepare_dataset(args.source, args.dest, max_per_class=args.max_per_class)


if __name__ == "__main__":
    main()
