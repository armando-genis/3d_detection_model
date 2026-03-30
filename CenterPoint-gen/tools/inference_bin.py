"""
CenterPoint inference script for a single .bin LiDAR file.

Usage:
    python inference_bin.py \
        --config configs/waymo/voxelnet/waymo_centerpoint_voxelnet_3x.py \
        --checkpoint work_dirs/waymo_centerpoint_voxelnet_3x/latest.pth \
        --bin_path output/bins/seq_0000_frame_0000.bin \
        --threshold 0.3

The .bin file should contain float32 points: [N, 5] x, y, z, intensity, elongation
If your .bin is KITTI format (x, y, z, intensity only), use --kitti flag.
"""

import argparse
import numpy as np
import torch
import pickle
import os

from det3d.torchie import Config
from det3d.models import build_detector
from det3d.torchie.trainer import load_checkpoint
from spconv.pytorch.utils import PointToVoxel


CLASS_NAMES = {0: 'UNKNOWN', 1: 'VEHICLE', 2: 'PEDESTRIAN', 3: 'SIGN', 4: 'CYCLIST'}


def parse_args():
    parser = argparse.ArgumentParser(description="CenterPoint single .bin inference")
    parser.add_argument("--config",     required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--bin_path",   required=True)
    parser.add_argument("--threshold",  default=0.3, type=float)
    parser.add_argument("--kitti",      action="store_true")
    parser.add_argument("--output",     default=None)
    parser.add_argument("--fp16",       action="store_true")
    return parser.parse_args()


def load_model(config_path, checkpoint_path, fp16=False):
    cfg = Config.fromfile(config_path)
    model = build_detector(cfg.model, train_cfg=None, test_cfg=cfg.test_cfg)
    load_checkpoint(model, checkpoint_path, map_location="cpu")
    if fp16:
        model = model.half()
    model = model.cuda()
    model.eval()
    print(f"✅ Model loaded from {checkpoint_path}")
    return model, cfg


def build_voxel_generator(cfg):
    voxel_cfg  = cfg.voxel_generator
    voxel_size = voxel_cfg.voxel_size
    pc_range   = voxel_cfg.range
    max_points = voxel_cfg.max_points_in_voxel
    max_voxels = voxel_cfg.max_voxel_num[1]

    voxel_gen = PointToVoxel(
        vsize_xyz=voxel_size,
        coors_range_xyz=pc_range,
        num_point_features=5,
        max_num_voxels=max_voxels,
        max_num_points_per_voxel=max_points,
        device=torch.device("cuda"),
    )

    # PointToVoxel.grid_size returns [z, y, x]
    # backbone expects input_shape=[x, y, z] then does [::-1] internally
    # so we reverse: [z, y, x] → [x, y, z]
    grid_size_zyx = voxel_gen.grid_size          # [z, y, x]
    grid_size_xyz = list(reversed(grid_size_zyx)) # [x, y, z]

    print(f"✅ Voxel generator built")
    print(f"   voxel_size : {voxel_size}")
    print(f"   pc_range   : {pc_range}")
    print(f"   grid_size  : {grid_size_zyx} (z,y,x)  →  passed as {grid_size_xyz} (x,y,z)")

    return voxel_gen, grid_size_xyz


def load_bin(bin_path, kitti_format=False):
    points = np.fromfile(bin_path, dtype=np.float32)
    if kitti_format:
        points = points.reshape(-1, 4)
        elongation = np.zeros((points.shape[0], 1), dtype=np.float32)
        points = np.concatenate([points, elongation], axis=1)
    else:
        points = points.reshape(-1, 5)
    print(f"✅ Loaded {points.shape[0]} points from {bin_path}")
    return points


def voxelize_and_infer(model, voxel_gen, grid_size_xyz, points, fp16=False):
    device = torch.device("cuda")

    points_th = torch.tensor(points, dtype=torch.float32, device=device)

    # Voxelize — spconv 2.x returns (voxels, coords, num_pts)
    # coords are in [z, y, x] order — correct for spconv sparse tensors
    voxels, coords, num_pts = voxel_gen(points_th)

    # Add batch dim: [M, 3] → [M, 4]  (batch_idx, z, y, x)
    batch_col = torch.zeros((coords.shape[0], 1), dtype=torch.int32, device=device)
    coords_with_batch = torch.cat([batch_col, coords], dim=1)

    num_voxels = torch.tensor([voxels.shape[0]], dtype=torch.int32, device=device)

    if fp16:
        voxels = voxels.half()

    inputs = dict(
        voxels=voxels,                       # [M, max_pts, 5]
        num_points=num_pts,                  # [M]
        num_voxels=num_voxels,               # [1]
        coordinates=coords_with_batch,       # [M, 4]  (batch, z, y, x)
        shape=[grid_size_xyz],               # [[x, y, z]]  backbone reverses this
        points=[points_th],                  # list len=1 → batch_size=1
    )

    with torch.no_grad():
        outputs = model(inputs, return_loss=False)[0]

    boxes   = outputs['box3d_lidar'].cpu().numpy()
    scores  = outputs['scores'].cpu().numpy()
    classes = outputs['label_preds'].cpu().numpy()

    return boxes, scores, classes


def print_detections(boxes, scores, classes, threshold):
    mask    = scores >= threshold
    boxes   = boxes[mask]
    scores  = scores[mask]
    classes = classes[mask]

    print(f"\n{'='*70}")
    print(f"DETECTIONS  (threshold={threshold})")
    print(f"{'='*70}")
    print(f"Total above threshold: {mask.sum()}")
    print(f"{'─'*70}")
    print(f"{'#':<4} {'Class':<12} {'Score':<8} {'X':>7} {'Y':>7} {'Z':>7} {'W':>7} {'L':>7} {'H':>7} {'Yaw':>7}")
    print(f"{'─'*70}")

    order = np.argsort(-scores)
    for i, idx in enumerate(order):
        cls = CLASS_NAMES.get(int(classes[idx]) + 1, 'UNKNOWN')
        scr = scores[idx]
        cx, cy, cz, w, l, h, yaw = boxes[idx]
        print(f"{i:<4} {cls:<12} {scr:<8.3f} {cx:>7.2f} {cy:>7.2f} {cz:>7.2f} {w:>7.2f} {l:>7.2f} {h:>7.2f} {yaw:>7.3f}")

    print(f"{'='*70}\n")
    print("Summary by class:")
    for cls_id, cls_name in CLASS_NAMES.items():
        if cls_id == 0:
            continue
        count = int(np.sum(classes == (cls_id - 1)))
        if count > 0:
            print(f"  {cls_name}: {count}")

    return boxes, scores, classes


def main():
    args = parse_args()

    model, cfg        = load_model(args.config, args.checkpoint, args.fp16)
    voxel_gen, gs_xyz = build_voxel_generator(cfg)
    points            = load_bin(args.bin_path, kitti_format=args.kitti)

    import time
    t0 = time.time()
    boxes, scores, classes = voxelize_and_infer(model, voxel_gen, gs_xyz, points, args.fp16)
    t1 = time.time()
    print(f"✅ Inference done in {(t1 - t0) * 1000:.1f} ms")
    print(f"   Total raw detections: {len(boxes)}")

    boxes_f, scores_f, classes_f = print_detections(boxes, scores, classes, args.threshold)

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        result = {
            'boxes':       boxes_f,
            'scores':      scores_f,
            'classes':     classes_f,
            'class_names': [CLASS_NAMES.get(int(c) + 1, 'UNKNOWN') for c in classes_f],
        }
        with open(args.output, 'wb') as f:
            pickle.dump(result, f)
        print(f"✅ Saved detections to {args.output}")


if __name__ == '__main__':
    main()