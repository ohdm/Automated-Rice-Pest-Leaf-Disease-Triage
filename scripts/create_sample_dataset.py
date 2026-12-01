"""
Generate 60 synthetic rice leaf images (15 per class) for quick end-to-end smoke testing.

Classes (alphabetical, fixed across Tier 1 and Tier 2):
  1. Bacterial_Leaf_Blight
  2. Brown_Spot
  3. Healthy
  4. Rice_Blast

Usage:
  python scripts/create_sample_dataset.py
  python scripts/create_sample_dataset.py --num-per-class 20 --clean
"""

import argparse
import math
import random
import shutil
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter

CLASSES = [
    "Bacterial_Leaf_Blight",
    "Brown_Spot",
    "Healthy",
    "Rice_Blast",
]


def draw_base_leaf(rng: random.Random, size: int = 256) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    """Draw a synthetic rice leaf blade on a natural earthy/field background."""
    bg_r = rng.randint(55, 95)
    bg_g = rng.randint(60, 100)
    bg_b = rng.randint(40, 70)
    img = Image.new("RGB", (size, size), (bg_r, bg_g, bg_b))
    draw = ImageDraw.Draw(img)

    # Subtle background texture
    for _ in range(40):
        x0 = rng.randint(0, size)
        y0 = rng.randint(0, size)
        r = rng.randint(4, 18)
        shade = rng.randint(-15, 15)
        draw.ellipse(
            (x0 - r, y0 - r, x0 + r, y0 + r),
            fill=(
                max(0, min(255, bg_r + shade)),
                max(0, min(255, bg_g + shade)),
                max(0, min(255, bg_b + shade)),
            ),
        )

    # Leaf blade polygon running diagonally across the frame
    offset_a = rng.randint(-20, 20)
    offset_b = rng.randint(-20, 20)
    half_w = rng.randint(36, 52)
    cx, cy = size // 2 + rng.randint(-10, 10), size // 2 + rng.randint(-10, 10)

    leaf_green = (
        rng.randint(50, 85),
        rng.randint(135, 180),
        rng.randint(40, 75),
    )

    points = [
        (12 + offset_a, size - 12),
        (cx - half_w, cy - half_w // 2),
        (size - 14, 14 + offset_b),
        (cx + half_w, cy + half_w // 2),
    ]
    draw.polygon(points, fill=leaf_green)

    # Central midrib vein
    midrib_color = (
        min(255, leaf_green[0] + 45),
        min(255, leaf_green[1] + 40),
        min(255, leaf_green[2] + 35),
    )
    draw.line(
        [(16 + offset_a, size - 16), (size - 18, 18 + offset_b)],
        fill=midrib_color,
        width=3,
    )
    return img, draw


def add_disease_features(img: Image.Image, draw: ImageDraw.ImageDraw, cls_name: str, rng: random.Random) -> Image.Image:
    """Overlay distinct visual symptom patterns per class so smoke-test models learn real splits."""
    size = img.width

    if cls_name == "Healthy":
        # Add crisp parallel green veins only
        for i in range(-2, 3):
            if i == 0:
                continue
            shift = i * 10
            draw.line(
                [(25 + shift, size - 25), (size - 25 + shift, 25)],
                fill=(75, 175, 65),
                width=1,
            )

    elif cls_name == "Bacterial_Leaf_Blight":
        # Pale yellow / straw-colored elongated marginal streaks along leaf edges and tip
        for _ in range(rng.randint(4, 7)):
            t = rng.uniform(0.25, 0.85)
            cx = int(t * size) + rng.randint(-22, 22)
            cy = int((1.0 - t) * size) + rng.randint(-22, 22)
            length = rng.randint(35, 70)
            width = rng.randint(8, 16)
            draw.line(
                [(cx - length // 2, cy + length // 2), (cx + length // 2, cy - length // 2)],
                fill=(rng.randint(215, 240), rng.randint(205, 228), rng.randint(110, 145)),
                width=width,
            )

    elif cls_name == "Brown_Spot":
        # Numerous small oval dark-brown spots with subtle yellow halos
        for _ in range(rng.randint(14, 26)):
            t = rng.uniform(0.18, 0.82)
            cx = int(t * size) + rng.randint(-26, 26)
            cy = int((1.0 - t) * size) + rng.randint(-26, 26)
            rx = rng.randint(4, 8)
            ry = rng.randint(3, 7)
            # Yellowish halo
            draw.ellipse(
                (cx - rx - 2, cy - ry - 2, cx + rx + 2, cy + ry + 2),
                fill=(195, 175, 65),
            )
            # Dark brown necrotic center
            draw.ellipse(
                (cx - rx, cy - ry, cx + rx, cy + ry),
                fill=(rng.randint(80, 115), rng.randint(42, 65), rng.randint(20, 38)),
            )

    elif cls_name == "Rice_Blast":
        # Characteristic diamond / spindle-shaped lesions with gray-white center & reddish-brown border
        for _ in range(rng.randint(5, 10)):
            t = rng.uniform(0.2, 0.8)
            cx = int(t * size) + rng.randint(-22, 22)
            cy = int((1.0 - t) * size) + rng.randint(-22, 22)
            major = rng.randint(14, 24)
            minor = rng.randint(6, 11)
            # Outer dark reddish-brown diamond
            outer = [
                (cx - major, cy + major),
                (cx - minor, cy - minor),
                (cx + major, cy - major),
                (cx + minor, cy + minor),
            ]
            draw.polygon(outer, fill=(125, 45, 30))
            # Inner ash-gray / whitish center
            inner = [
                (cx - major // 2, cy + major // 2),
                (cx - minor // 2, cy - minor // 2),
                (cx + major // 2, cy - major // 2),
                (cx + minor // 2, cy + minor // 2),
            ]
            draw.polygon(inner, fill=(205, 208, 198))

    # Slight blur so edges resemble camera photos rather than sharp vector art
    return img.filter(ImageFilter.GaussianBlur(radius=0.6))


def generate_dataset(output_dir: Path, num_per_class: int = 15, seed: int = 42, clean: bool = False) -> None:
    rng = random.Random(seed)
    if clean and output_dir.exists():
        shutil.rmtree(output_dir)

    total = 0
    for cls_idx, cls_name in enumerate(CLASSES):
        cls_dir = output_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(1, num_per_class + 1):
            img, draw = draw_base_leaf(rng, size=256)
            img = add_disease_features(img, draw, cls_name, rng)
            # Random slight rotation for realism
            angle = rng.uniform(-12.0, 12.0)
            img = img.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False)
            out_path = cls_dir / f"synthetic_{cls_idx}_{i:03d}.jpg"
            img.save(out_path, format="JPEG", quality=90)
            total += 1

    print(f"[OK] Generated {total} synthetic rice leaf images ({num_per_class}/class) in: {output_dir.resolve()}")
    for cls_name in CLASSES:
        count = len(list((output_dir / cls_name).glob("*.jpg"))) + len(list((output_dir / cls_name).glob("*.png")))
        print(f"  - {cls_name}: {count} images")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create synthetic 4-class rice leaf dataset for smoke testing.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/dataset"),
        help="Target dataset folder (default: data/dataset)",
    )
    parser.add_argument(
        "--num-per-class",
        type=int,
        default=15,
        help="Number of synthetic images per class (default: 15 -> 60 total)",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete existing output directory before generating",
    )
    args = parser.parse_args()
    generate_dataset(args.output_dir, num_per_class=args.num_per_class, clean=args.clean)


if __name__ == "__main__":
    main()
