"""
SegFormer Inference Script — Images & Video
--------------------------------------------
Usage:
    # Single image
    python inference_segformer.py --model_dir ./output/best_model --input image.jpg

    # Folder of images
    python inference_segformer.py --model_dir ./output/best_model --input ./images/

    # Video
    python inference_segformer.py --model_dir ./output/best_model --input video.mp4

Options:
    --output_dir    Where to save results (default: ./inference_out)
    --alpha         Overlay transparency 0.0-1.0 (default: 0.5)
    --color         Sidewalk overlay color in R,G,B (default: 255,0,0)
    --no_overlay    Save binary masks only (no colored overlay)
    --ext           Output image extension: jpg or png (default: jpg)
"""

import os
import sys
import argparse
import numpy as np
from pathlib import Path
from PIL import Image

import torch
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

TARGET_W, TARGET_H = 640, 352  # must match training resolution


# ──────────────────────────────────────────────
# Model loading
# ──────────────────────────────────────────────
def load_model(model_dir, device):
    print(f"Loading model from: {model_dir}")
    processor = SegformerImageProcessor.from_pretrained(model_dir)
    model = SegformerForSemanticSegmentation.from_pretrained(model_dir)
    model.to(device).eval()
    print("Model loaded.")
    return model, processor


# ──────────────────────────────────────────────
# Core inference on a single PIL image
# ──────────────────────────────────────────────
@torch.no_grad()
def predict(image: Image.Image, model, processor, device) -> np.ndarray:
    """
    Returns a binary mask (H, W) with values 0 or 1
    at the original image resolution.
    """
    orig_w, orig_h = image.size  # PIL: (W, H)

    # Resize to training resolution
    resized = image.resize((TARGET_W, TARGET_H), Image.BILINEAR)

    encoded = processor(images=resized, return_tensors="pt")
    pixel_values = encoded["pixel_values"].to(device)

    with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
        logits = model(pixel_values=pixel_values).logits  # (1, 2, H/4, W/4)

    # Upsample to original size
    logits_up = F.interpolate(
        logits,
        size=(orig_h, orig_w),
        mode="bilinear",
        align_corners=False,
    )
    mask = logits_up.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
    return mask  # 0=background, 1=sidewalk


# ──────────────────────────────────────────────
# Overlay mask on image
# ──────────────────────────────────────────────
def overlay_mask(image: Image.Image, mask: np.ndarray, color=(255, 0, 0), alpha=0.5) -> Image.Image:
    image_np = np.array(image.convert("RGB"), dtype=np.float32)
    overlay  = image_np.copy()

    # Paint sidewalk pixels with color
    overlay[mask == 1] = color

    # Blend
    blended = (image_np * (1 - alpha) + overlay * alpha).clip(0, 255).astype(np.uint8)
    return Image.fromarray(blended)


# ──────────────────────────────────────────────
# Process a folder of images
# ──────────────────────────────────────────────
def process_folder(folder, out_dir, model, processor, device, args):
    files = sorted([
        f for f in Path(folder).iterdir()
        if f.suffix.lower() in IMAGE_EXTS
    ])
    if not files:
        print(f"No images found in {folder}")
        return

    # Output structure:
    #   out_dir/images/  <- overlay with same filename as input
    #   out_dir/masks/   <- binary mask at 1024x576, named {stem}_mask.png
    images_dir = out_dir / "images"
    masks_dir  = out_dir / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    MASK_W, MASK_H = 1024, 576  # target mask resolution for re-training
    color = tuple(int(c) for c in args.color.split(","))

    print(f"Found {len(files)} images.")
    print(f"  Overlays -> {images_dir}")
    print(f"  Masks    -> {masks_dir}")

    for i, img_path in enumerate(files, 1):
        stem = img_path.stem
        print(f"  [{i}/{len(files)}] {img_path.name}", end="\r")

        image = Image.open(img_path).convert("RGB")
        mask  = predict(image, model, processor, device)  # at original resolution

        # ── Overlay: colored segmentation, same filename as input ──
        overlay = overlay_mask(image, mask, color=color, alpha=args.alpha)
        overlay.save(images_dir / img_path.name)  # keep original name + extension

        # ── Mask: resize to 1024x576, saved as {stem}_mask.png ──
        # Nearest-neighbor resize to preserve binary values (0/1)
        fg_val   = int(args.mask_values)  # 1 or 255
        mask_out = (mask * fg_val).astype(np.uint8)
        mask_img = Image.fromarray(mask_out)
        mask_img = mask_img.resize((MASK_W, MASK_H), Image.NEAREST)
        mask_img.save(masks_dir / f"{stem}_mask.png")

    print(f"\nDone! {len(files)} images processed.")
    print(f"  Overlays : {images_dir}")
    print(f"  Masks    : {masks_dir}")


# ──────────────────────────────────────────────
# Process a video
# ──────────────────────────────────────────────
def process_video(video_path, out_dir, model, processor, device, args):
    try:
        import cv2
    except ImportError:
        print("opencv-python is required for video inference.")
        print("Install with: pip install opencv-python")
        sys.exit(1)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Could not open video: {video_path}")
        sys.exit(1)

    fps    = cap.get(cv2.CAP_PROP_FPS) or 25
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_path = out_dir / (Path(video_path).stem + "_segmented.mp4")
    fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
    writer   = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    color = tuple(int(c) for c in args.color.split(","))
    # OpenCV uses BGR
    color_bgr = (color[2], color[1], color[0])

    print(f"Processing video: {video_path}")
    print(f"  Resolution: {width}x{height} | FPS: {fps:.1f} | Frames: {total}")

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        print(f"  Frame {frame_idx}/{total}", end="\r")

        # BGR -> RGB PIL
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        mask  = predict(image, model, processor, device)

        if args.no_overlay:
            # Grayscale mask as BGR
            mask_vis = (mask * 255).astype(np.uint8)
            out_frame = cv2.cvtColor(mask_vis, cv2.COLOR_GRAY2BGR)
        else:
            frame_f  = frame.astype(np.float32)
            overlay  = frame_f.copy()
            overlay[mask == 1] = color_bgr
            out_frame = (frame_f * (1 - args.alpha) + overlay * args.alpha).clip(0, 255).astype(np.uint8)

        writer.write(out_frame)

    cap.release()
    writer.release()
    print(f"\nDone. Video saved to: {out_path}")


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="SegFormer inference on images or video")
    parser.add_argument("--model_dir",  type=str, required=True,         help="Path to saved model (best_model/ or final_model/)")
    parser.add_argument("--input",      type=str, required=True,         help="Image file, folder of images, or video file")
    parser.add_argument("--output_dir", type=str, default="./inference_out", help="Where to save results")
    parser.add_argument("--alpha",      type=float, default=0.5,         help="Overlay transparency (0=invisible, 1=solid)")
    parser.add_argument("--color",      type=str,   default="255,0,0",   help="Sidewalk color R,G,B (default: red)")
    parser.add_argument("--no_overlay", action="store_true",             help="Save binary masks only")
    parser.add_argument("--ext",        type=str,   default="jpg",       help="Output image format: jpg or png")
    parser.add_argument("--mask_values", type=str,  default="255",       help="Pixel value for foreground in saved masks: 1 or 255 (default: 255)")
    args = parser.parse_args()

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, processor = load_model(args.model_dir, device)

    input_path = Path(args.input)

    if not input_path.exists():
        print(f"Input not found: {input_path}")
        sys.exit(1)

    if input_path.is_dir():
        process_folder(input_path, out_dir, model, processor, device, args)

    elif input_path.suffix.lower() in VIDEO_EXTS:
        process_video(input_path, out_dir, model, processor, device, args)

    elif input_path.suffix.lower() in IMAGE_EXTS:
        # Wrap single image in a temp folder-like call by reusing process_folder logic
        print(f"Processing single image: {input_path.name}")
        stem  = input_path.stem
        color = tuple(int(c) for c in args.color.split(","))
        image = Image.open(input_path).convert("RGB")
        mask  = predict(image, model, processor, device)
        # Overlay
        (out_dir / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / "masks").mkdir(parents=True, exist_ok=True)
        overlay_mask(image, mask, color=color, alpha=args.alpha).save(out_dir / "images" / input_path.name)
        # Mask at 1024x576
        fg_val   = int(args.mask_values)
        mask_img = Image.fromarray((mask * fg_val).astype(np.uint8)).resize((1024, 576), Image.NEAREST)
        mask_img.save(out_dir / "masks" / f"{stem}_mask.png")
        print(f"Done. Results saved to: {out_dir}")

    else:
        print(f"Unsupported file type: {input_path.suffix}")
        print(f"Supported images: {IMAGE_EXTS}")
        print(f"Supported videos: {VIDEO_EXTS}")
        sys.exit(1)


if __name__ == "__main__":
    main()