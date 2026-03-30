"""
SegFormer-b4 Binary Segmentation Training Script
-------------------------------------------------
Directory structure expected:
    dataset/
        images/   <- RGB images (.jpg or .png)
        masks/    <- Grayscale PNGs (0 = background, 1 = foreground)

Usage:
    python train_segformer.py --data_dir ./dataset --output_dir ./output --epochs 50
"""

import os
import argparse
import numpy as np
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import PolynomialLR

from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
import torch.nn.functional as F

from augmentModule import build_train_transform


# ──────────────────────────────────────────────
# 1. Dataset
# ──────────────────────────────────────────────
class BinarySegDataset(Dataset):
    def __init__(self, images_dir, masks_dir, processor, augment=False):
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.processor = processor
        self.augment = augment
        # Build the albumentations pipeline once; reused every __getitem__ call
        self._transform = build_train_transform() if augment else None

        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        all_images = sorted([
            f for f in self.images_dir.iterdir() if f.suffix.lower() in exts
        ])
        # Only keep images that have a corresponding _mask.png
        self.image_files = [
            f for f in all_images
            if (self.masks_dir / (f.stem + "_mask.png")).exists()
        ]
        skipped = len(all_images) - len(self.image_files)
        if skipped:
            print(f"  [Dataset] Skipped {skipped} images with no matching mask.")
        assert len(self.image_files) > 0, f"No image/mask pairs found in {images_dir}"
        print(f"  [Dataset] Found {len(self.image_files)} image/mask pairs.")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        mask_path = self.masks_dir / (img_path.stem + "_mask.png")
        assert mask_path.exists(), f"Mask not found: {mask_path}"

        # Both image and mask are brought to the same spatial resolution so that
        # albumentations can apply identical spatial transforms to both.
        # 640×352 is 16:9, fits comfortably in 11 GB GPU with SegFormer-b4.
        TARGET_W, TARGET_H = 640, 352

        image = Image.open(img_path).convert("RGB")
        mask  = Image.open(mask_path).convert("L")   # grayscale, values 0 or 1

        # Resize image with bilinear (smooth downscale)
        image = image.resize((TARGET_W, TARGET_H), Image.BILINEAR)
        # Resize mask with nearest-neighbour to keep label values exact (0 / 1)
        mask  = mask.resize((TARGET_W, TARGET_H), Image.NEAREST)

        # Convert to numpy for albumentations
        # image_np : (352, 640, 3)  uint8
        # mask_np  : (352, 640)     uint8  — values 0 or 1
        image_np = np.array(image, dtype=np.uint8)
        mask_np  = np.array(mask,  dtype=np.uint8)

        if self._transform is not None:
            out      = self._transform(image=image_np, mask=mask_np)
            image_np = out["image"]   # (352, 640, 3) uint8
            mask_np  = out["mask"]    # (352, 640)    uint8

        # Processor expects PIL Image or numpy HWC uint8 — pass numpy directly
        encoded = self.processor(images=image_np, return_tensors="pt")
        pixel_values = encoded["pixel_values"].squeeze(0)   # (3, 352, 640)

        # Remap: keep 1 as foreground, collapse everything else to 0 (background)
        mask_long = torch.from_numpy(mask_np.astype(np.int64))  # (352, 640)
        mask_long = torch.where(mask_long == 1,
                                torch.ones_like(mask_long),
                                torch.zeros_like(mask_long))

        return pixel_values, mask_long


# ──────────────────────────────────────────────
# 2. Loss: Dice + Cross-Entropy combo
# ──────────────────────────────────────────────
class DiceCELoss(nn.Module):
    def __init__(self, num_classes=2, smooth=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        self.ce = nn.CrossEntropyLoss(ignore_index=255)

    def dice_loss(self, logits, targets):
        probs = F.softmax(logits, dim=1)           # (B, C, H, W)
        targets_oh = F.one_hot(targets, self.num_classes)  # (B, H, W, C)
        targets_oh = targets_oh.permute(0, 3, 1, 2).float()

        intersection = (probs * targets_oh).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets_oh.sum(dim=(2, 3))
        dice = (2 * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()

    def forward(self, logits, targets):
        # logits: (B, C, H, W)  targets: (B, H, W)
        return 0.5 * self.ce(logits, targets) + 0.5 * self.dice_loss(logits, targets)


# ──────────────────────────────────────────────
# 3. Metrics
# ──────────────────────────────────────────────
def compute_iou(preds, targets, num_classes=2):
    ious = []
    preds   = preds.cpu().numpy().flatten()
    targets = targets.cpu().numpy().flatten()
    for cls in range(num_classes):
        intersection = ((preds == cls) & (targets == cls)).sum()
        union        = ((preds == cls) | (targets == cls)).sum()
        if union == 0:
            continue
        ious.append(intersection / union)
    return np.mean(ious) if ious else 0.0


# ──────────────────────────────────────────────
# 4. Training loop
# ──────────────────────────────────────────────
def train(args):
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        print(f"Available GPUs ({n}):")
        for i in range(n):
            print(f"  [{i}] {torch.cuda.get_device_name(i)}")
        if args.gpu is not None:
            if args.gpu >= n:
                raise ValueError(f"--gpu {args.gpu} is out of range; only {n} GPU(s) available (0–{n-1}).")
            device = torch.device(f"cuda:{args.gpu}")
        else:
            device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # ── Processor & Model ──
    # Images are pre-resized in the dataset to 1024x576;
    # processor only normalizes (no additional resize)
    processor = SegformerImageProcessor(
        do_resize=False,
        do_normalize=True,
    )

    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/mit-b4",
        num_labels=2,
        id2label={0: "background", 1: "foreground"},
        label2id={"background": 0, "foreground": 1},
        ignore_mismatched_sizes=True,
    )
    model.to(device)

    # ── Dataset & Split ──
    images_dir = Path(args.data_dir) / "images"
    masks_dir  = Path(args.data_dir) / "masks"

    full_dataset = BinarySegDataset(images_dir, masks_dir, processor, augment=True)
    val_size   = max(1, int(len(full_dataset) * args.val_split))
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

    # Turn off augmentation for val
    val_ds.dataset.augment = False
    val_ds.dataset._transform = None

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)

    print(f"Train samples: {train_size} | Val samples: {val_size}")

    # ── Optimizer & Scheduler ──
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = PolynomialLR(optimizer, total_iters=args.epochs * len(train_loader), power=1.0)
    scaler   = torch.cuda.amp.GradScaler()  # mixed precision
    criterion = DiceCELoss(num_classes=2)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_iou = 0.0

    for epoch in range(1, args.epochs + 1):
        # ── Train ──
        model.train()
        train_loss = 0.0

        for pixel_values, masks in train_loader:
            pixel_values = pixel_values.to(device)
            masks        = masks.to(device)

            with torch.cuda.amp.autocast():
                outputs = model(pixel_values=pixel_values)
                logits  = outputs.logits  # (B, num_classes, H/4, W/4)
                logits_up = F.interpolate(logits, size=masks.shape[-2:],
                                          mode="bilinear", align_corners=False)
                loss = criterion(logits_up, masks)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # ── Validate ──
        model.eval()
        val_loss = 0.0
        all_preds, all_targets = [], []

        with torch.no_grad():
            for pixel_values, masks in val_loader:
                pixel_values = pixel_values.to(device)
                masks        = masks.to(device)

                with torch.cuda.amp.autocast():
                    outputs   = model(pixel_values=pixel_values)
                    logits    = outputs.logits
                    logits_up = F.interpolate(logits, size=masks.shape[-2:],
                                              mode="bilinear", align_corners=False)
                    loss = criterion(logits_up, masks)
                val_loss += loss.item()

                preds = logits_up.argmax(dim=1)
                all_preds.append(preds)
                all_targets.append(masks)

        val_loss /= len(val_loader)
        mean_iou = compute_iou(
            torch.cat(all_preds), torch.cat(all_targets), num_classes=2
        )

        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"mIoU: {mean_iou:.4f}")

        # ── Save best checkpoint ──
        if mean_iou > best_iou:
            best_iou = mean_iou
            model.save_pretrained(output_dir / "best_model")
            processor.save_pretrained(output_dir / "best_model")
            print(f"  ✓ Saved best model (mIoU={best_iou:.4f})")

    # ── Save final checkpoint ──
    model.save_pretrained(output_dir / "final_model")
    processor.save_pretrained(output_dir / "final_model")
    print(f"\nTraining complete. Best mIoU: {best_iou:.4f}")
    print(f"Models saved to: {output_dir}")


# ──────────────────────────────────────────────
# 5. Inference helper
# ──────────────────────────────────────────────
def predict(image_path, model_dir, img_size=512):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    processor = SegformerImageProcessor.from_pretrained(model_dir)
    model = SegformerForSemanticSegmentation.from_pretrained(model_dir)
    model.to(device).eval()

    image = Image.open(image_path).convert("RGB")
    orig_size = image.size[::-1]  # (H, W)

    encoded = processor(images=image, return_tensors="pt")
    pixel_values = encoded["pixel_values"].to(device)

    with torch.no_grad():
        logits = model(pixel_values=pixel_values).logits
        logits_up = F.interpolate(logits, size=orig_size, mode="bilinear", align_corners=False)
        pred_mask = logits_up.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    return pred_mask  # numpy array, values 0 or 1


# ──────────────────────────────────────────────
# 6. Entry point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SegFormer-b4 for binary segmentation")
    parser.add_argument("--data_dir",    type=str, required=True,  help="Root folder with images/ and masks/")
    parser.add_argument("--output_dir",  type=str, default="./output", help="Where to save checkpoints")
    parser.add_argument("--epochs",      type=int, default=150)
    parser.add_argument("--batch_size",  type=int, default=4)
    parser.add_argument("--img_size",    type=str, default="1024x576", help="Not used; resolution is fixed at 1024x576 (mask resolution)")
    parser.add_argument("--lr",          type=float, default=6e-5)
    parser.add_argument("--val_split",   type=float, default=0.15, help="Fraction of data for validation")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--gpu",         type=int, default=None, help="GPU index to use (e.g. 0 for RTX 4000, 1 for RTX 3090). Defaults to cuda:0.")
    args = parser.parse_args()
    train(args)