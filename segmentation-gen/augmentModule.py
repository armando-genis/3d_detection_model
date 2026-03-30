"""
augmentModule.py
----------------
Provides:
  build_train_transform() -> A.Compose   (import this in train_segformer.py)

Standalone test on a single image:
    python augmentModule.py \
        --image data/images/racecar_camera_camera_0_image_raw_00004_13bf84ca.jpg \
        --out   augment_test_output

Produces:
    augment_test_output/
        01_original.jpg
        02_hflip.jpg
        03_vflip.jpg
        04_brightness_contrast.jpg
        05_gaussian_blur.jpg
        06_gaussian_noise.jpg
        07_rotate.jpg
        08_affine.jpg
        09_coarse_dropout.jpg
        10_clahe.jpg
        11_grid_distortion.jpg
        grid_all.jpg   <- mosaic of all transforms side-by-side

Usage from train_segformer.py:
    from augmentModule import build_train_transform
    transform = build_train_transform()
    out = transform(image=img_np, mask=mask_np)   # img_np: HWC uint8, mask_np: HW uint8
    img_aug  = out["image"]   # HWC uint8, same (H, W) as input
    mask_aug = out["mask"]    # HW  uint8, same (H, W) as input
"""

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ── try albumentations, fall back to basic PIL transforms ──────────────────
try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2  # noqa: F401 (optional)
    HAVE_ALBU = True
except ImportError:
    HAVE_ALBU = False
    print("[augmentModule] albumentations not found – using PIL/numpy fallbacks.")
    print("  Install with:  pip install albumentations")


# ──────────────────────────────────────────────────────────────────────────────
# Augmentation definitions (albumentations)
# ──────────────────────────────────────────────────────────────────────────────
TARGET_W, TARGET_H = 640, 352   # same resolution used in train_segformer.py


def build_augmentations_albu():
    """
    Returns a list of (name, A.Transform) tuples.
    Each transform is applied independently to the original image so that
    the visual grid shows exactly what each augmentation does.
    """
    return [
        ("hflip",
         A.HorizontalFlip(p=1.0)),

        ("vflip",
         A.VerticalFlip(p=1.0)),

        ("brightness_contrast",
         A.RandomBrightnessContrast(brightness_limit=0.4, contrast_limit=0.4, p=1.0)),

        ("gaussian_blur",
         A.GaussianBlur(blur_limit=(5, 9), p=1.0)),

        ("gaussian_noise",
         A.GaussNoise(std_range=(0.05, 0.15), p=1.0)),

        ("rotate",
         A.Rotate(limit=20, border_mode=0, p=1.0)),

        ("affine",
         A.Affine(scale=(0.85, 1.15), translate_percent=(-0.1, 0.1), rotate=(-10, 10), p=1.0)),

        ("coarse_dropout",
         A.CoarseDropout(num_holes_range=(4, 8), hole_height_range=(20, 60),
                         hole_width_range=(20, 60), fill=0, p=1.0)),

        ("clahe",
         A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=1.0)),

        ("grid_distortion",
         A.GridDistortion(num_steps=5, distort_limit=0.3, p=1.0)),
    ]


# ──────────────────────────────────────────────────────────────────────────────
# Training pipeline (importable by train_segformer.py)
# ──────────────────────────────────────────────────────────────────────────────
def build_train_transform():
    """
    Returns an albumentations Compose pipeline for training.

    Expects:
        image : np.ndarray  shape (H, W, 3)  dtype uint8   – RGB image
        mask  : np.ndarray  shape (H, W)     dtype uint8   – label map (0 / 1)

    Both arrays must share the same (H, W); the same random parameters are
    applied to image and mask together so spatial alignment is preserved.

    CoarseDropout fills the mask with 0 (background) so dropped regions are
    treated as background and never as ignored/undefined labels.
    """
    if not HAVE_ALBU:
        raise ImportError("albumentations is required for build_train_transform(). "
                          "Run:  pip install albumentations")
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
        A.GaussianBlur(blur_limit=(3, 7), p=0.3),
        A.GaussNoise(std_range=(0.02, 0.08), p=0.3),
        A.Rotate(limit=15, border_mode=0, p=0.4),
        A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05),
                 rotate=(-5, 5), p=0.3),
        A.CoarseDropout(num_holes_range=(2, 6),
                        hole_height_range=(15, 40),
                        hole_width_range=(15, 40),
                        fill=0, fill_mask=0, p=0.2),
        A.CLAHE(clip_limit=3.0, tile_grid_size=(8, 8), p=0.3),
        A.GridDistortion(num_steps=5, distort_limit=0.2, p=0.2),
    ])


# ──────────────────────────────────────────────────────────────────────────────
# PIL fallbacks (used only when albumentations is absent)
# ──────────────────────────────────────────────────────────────────────────────
def build_augmentations_pil(img: Image.Image):
    """Returns list of (name, PIL.Image) pairs when albumentations is missing."""
    import random
    from PIL import ImageEnhance, ImageFilter

    results = []

    # hflip
    results.append(("hflip", img.transpose(Image.FLIP_LEFT_RIGHT)))

    # vflip
    results.append(("vflip", img.transpose(Image.FLIP_TOP_BOTTOM)))

    # brightness
    enhancer = ImageEnhance.Brightness(img)
    results.append(("brightness", enhancer.enhance(1.6)))

    # contrast
    enhancer = ImageEnhance.Contrast(img)
    results.append(("contrast", enhancer.enhance(1.8)))

    # color / saturation
    enhancer = ImageEnhance.Color(img)
    results.append(("saturation", enhancer.enhance(2.0)))

    # gaussian blur
    results.append(("gaussian_blur", img.filter(ImageFilter.GaussianBlur(radius=3))))

    # rotate
    results.append(("rotate_15", img.rotate(15, expand=False, fillcolor=(0, 0, 0))))

    # sharpness
    enhancer = ImageEnhance.Sharpness(img)
    results.append(("sharpness", enhancer.enhance(3.0)))

    return results


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────
def add_label(img_np: np.ndarray, label: str) -> np.ndarray:
    """Burn a white label into the top-left corner of a numpy HWC image."""
    pil = Image.fromarray(img_np)
    draw = ImageDraw.Draw(pil)
    # Try to load a small font; fall back to default
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except Exception:
        font = ImageFont.load_default()
    draw.rectangle([0, 0, len(label) * 11 + 6, 26], fill=(0, 0, 0))
    draw.text((4, 4), label, fill=(255, 255, 255), font=font)
    return np.array(pil)


def make_grid(images: list[np.ndarray], cols: int = 4) -> np.ndarray:
    """Stack a list of HWC uint8 arrays into a mosaic grid."""
    rows = math.ceil(len(images) / cols)
    h, w = images[0].shape[:2]
    grid = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        # Ensure same size (safety resize)
        if img.shape[:2] != (h, w):
            img = np.array(Image.fromarray(img).resize((w, h), Image.BILINEAR))
        grid[r * h:(r + 1) * h, c * w:(c + 1) * w] = img
    return grid


def save(img_np: np.ndarray, path: Path):
    Image.fromarray(img_np).save(path, quality=92)
    print(f"  saved → {path}")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def run(image_path: str, out_dir: str, seed: int = 42):
    np.random.seed(seed)

    src = Path(image_path)
    assert src.exists(), f"Image not found: {src}"

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Load and resize to training resolution
    orig_pil = Image.open(src).convert("RGB").resize((TARGET_W, TARGET_H), Image.BILINEAR)
    orig_np  = np.array(orig_pil)

    print(f"\n[augmentModule] Source : {src}")
    print(f"[augmentModule] Size   : {orig_np.shape[1]}x{orig_np.shape[0]} (WxH)")
    print(f"[augmentModule] Output : {out}\n")

    # ── 01: original ──────────────────────────────────────────────────────────
    original_labeled = add_label(orig_np.copy(), "01_original")
    save(original_labeled, out / "01_original.jpg")
    all_frames = [original_labeled]

    # ── augmented variants ────────────────────────────────────────────────────
    if HAVE_ALBU:
        augmentations = build_augmentations_albu()
        for i, (name, transform) in enumerate(augmentations, start=2):
            aug_np = transform(image=orig_np.copy())["image"]
            labeled = add_label(aug_np, f"{i:02d}_{name}")
            save(labeled, out / f"{i:02d}_{name}.jpg")
            all_frames.append(labeled)
    else:
        pil_results = build_augmentations_pil(orig_pil)
        for i, (name, pil_img) in enumerate(pil_results, start=2):
            aug_np = np.array(pil_img.resize((TARGET_W, TARGET_H)))
            labeled = add_label(aug_np, f"{i:02d}_{name}")
            save(labeled, out / f"{i:02d}_{name}.jpg")
            all_frames.append(labeled)

    # ── mosaic grid ───────────────────────────────────────────────────────────
    grid = make_grid(all_frames, cols=4)
    save(grid, out / "grid_all.jpg")

    print(f"\n[augmentModule] Done. {len(all_frames)} frames saved to '{out}/'")
    print(f"[augmentModule] Open '{out}/grid_all.jpg' for a quick overview.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test augmentations on a single image")
    parser.add_argument(
        "--image", type=str,
        default="data/images/racecar_camera_camera_0_image_raw_00004_13bf84ca.jpg",
        help="Path to the test image",
    )
    parser.add_argument(
        "--out", type=str,
        default="augment_test_output",
        help="Directory where augmented images will be saved",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()
    run(args.image, args.out, args.seed)
