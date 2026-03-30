"""
CenterPoint inference + Open3D visualization for a single .bin LiDAR file.

Usage:
    python visualize_detections.py \
        --config configs/waymo/voxelnet/waymo_centerpoint_voxelnet_3x.py \
        --checkpoint work_dirs/waymo_centerpoint_voxelnet_3x/latest.pth \
        --bin_path output/bins/seq_0000_frame_0000.bin \
        --threshold 0.3

Controls:
    Mouse left   : rotate
    Mouse right  : pan
    Scroll       : zoom
    Q / Escape   : quit
"""

import argparse
import numpy as np
import torch
import os
import open3d as o3d

from det3d.torchie import Config
from det3d.models import build_detector
from det3d.torchie.trainer import load_checkpoint
from det3d.core.bbox.box_np_ops import center_to_corner_box3d
from spconv.pytorch.utils import PointToVoxel


CLASS_NAMES  = {0: 'UNKNOWN', 1: 'VEHICLE', 2: 'PEDESTRIAN', 3: 'SIGN', 4: 'CYCLIST'}
CLASS_COLORS = {
    0: [204/255, 0,         0        ],  # red
    1: [115/255, 210/255,   22/255   ],  # green    — vehicle
    2: [245/255, 121/255,   0        ],  # orange   — pedestrian
    3: [255/255, 255/255,   0        ],  # yellow   — sign
    4: [52/255,  101/255,   164/255  ],  # blue     — cyclist
}


def parse_args():
    parser = argparse.ArgumentParser(description="CenterPoint inference + Open3D viz")
    parser.add_argument("--config",     required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--bin_path",   required=True)
    parser.add_argument("--threshold",  default=0.3, type=float)
    parser.add_argument("--kitti",      action="store_true")
    parser.add_argument("--fp16",       action="store_true")
    parser.add_argument("--point_size", default=2.0, type=float)
    parser.add_argument("--topdown",    action="store_true")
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
    vc = cfg.voxel_generator
    voxel_gen = PointToVoxel(
        vsize_xyz=vc.voxel_size,
        coors_range_xyz=vc.range,
        num_point_features=5,
        max_num_voxels=vc.max_voxel_num[1],
        max_num_points_per_voxel=vc.max_points_in_voxel,
        device=torch.device("cuda"),
    )
    grid_size_xyz = list(reversed(voxel_gen.grid_size))
    return voxel_gen, grid_size_xyz


def load_bin(bin_path, kitti_format=False):
    points = np.fromfile(bin_path, dtype=np.float32)
    if kitti_format:
        points = points.reshape(-1, 4)
        points = np.concatenate([points, np.zeros((len(points), 1), np.float32)], axis=1)
    else:
        points = points.reshape(-1, 5)
    print(f"✅ Loaded {points.shape[0]} points from {bin_path}")
    return points


def run_inference(model, voxel_gen, grid_size_xyz, points, fp16=False):
    device = torch.device("cuda")
    points_th = torch.tensor(points, dtype=torch.float32, device=device)
    voxels, coords, num_pts = voxel_gen(points_th)
    batch_col  = torch.zeros((coords.shape[0], 1), dtype=torch.int32, device=device)
    coords_b   = torch.cat([batch_col, coords], dim=1)
    num_voxels = torch.tensor([voxels.shape[0]], dtype=torch.int32, device=device)
    if fp16:
        voxels = voxels.half()
    inputs = dict(
        voxels=voxels, num_points=num_pts, num_voxels=num_voxels,
        coordinates=coords_b, shape=[grid_size_xyz], points=[points_th],
    )
    with torch.no_grad():
        outputs = model(inputs, return_loss=False)[0]
    boxes   = outputs['box3d_lidar'].cpu().numpy()
    scores  = outputs['scores'].cpu().numpy()
    classes = outputs['label_preds'].cpu().numpy()
    return boxes, scores, classes


def corners_to_lineset(corners, color):
    """corners: (8, 3) — from center_to_corner_box3d"""
    idx = [
        (1,0),(5,4),(2,3),(6,7),   # longitudinal
        (1,2),(5,6),(0,3),(4,7),   # lateral
        (1,5),(0,4),(2,6),(3,7),   # vertical
    ]
    line_set = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(corners),
        lines=o3d.utility.Vector2iVector(idx),
    )
    line_set.colors = o3d.utility.Vector3dVector([color] * len(idx))
    return line_set


def make_point_cloud(points):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points[:, :3])
    z = points[:, 2]
    z_norm = (z - z.min()) / (z.max() - z.min() + 1e-6)
    colors = np.stack([z_norm * 0.8, np.full_like(z_norm, 0.2), 1.0 - z_norm], axis=1)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd


def visualize(points, boxes, scores, classes, threshold, point_size, topdown):
    mask    = scores >= threshold
    boxes   = boxes[mask].copy()
    scores  = scores[mask]
    classes = classes[mask]

    print(f"\n📦 Visualizing {int(mask.sum())} detections (threshold={threshold})")

    geometries = [make_point_cloud(points)]
    geometries.append(
        o3d.geometry.TriangleMesh.create_coordinate_frame(size=3.0, origin=[0, 0, 0])
    )

    for i in range(len(boxes)):
        box    = boxes[i:i+1].copy()   # [1, 7+]
        label  = int(classes[i])
        score  = scores[i]
        color  = CLASS_COLORS.get(label + 1, [1, 1, 1])
        cls_name = CLASS_NAMES.get(label + 1, 'UNKNOWN')

        cx, cy, cz = box[0, :3]
        w, l, h    = box[0, 3], box[0, 4], box[0, 5]
        yaw        = box[0, 6]

        # ── Apply same transforms as waymo_tracking/test.py ──────────────────
        # 1. yaw conversion:  yaw_disp = -yaw - pi/2
        # 2. swap w and l:    box[:, [3,4]] = box[:, [4,3]]
        box_disp = box.copy()
        box_disp[:, -1] = -box_disp[:, -1] - np.pi / 2   # yaw conversion
        box_disp[:, [3, 4]] = box_disp[:, [4, 3]]        # swap w, l

        # center_to_corner_box3d: [N,3] centers, [N,3] dims (w,l,h), [N] yaw
        corners = center_to_corner_box3d(
            box_disp[:, :3],    # cx, cy, cz
            box_disp[:, 3:6],   # w, l, h  (after swap → l, w, h)
            box_disp[:, -1],    # corrected yaw
        )[0]                    # → (8, 3)

        geometries.append(corners_to_lineset(corners.tolist(), color))

        print(f"  [{i:2d}] {cls_name:<12} score={score:.3f}  "
              f"pos=({cx:.1f},{cy:.1f},{cz:.1f})  "
              f"size=(w={w:.2f} l={l:.2f} h={h:.2f})  yaw={yaw:.2f}")

    print("\nColor legend:")
    for cls_id, cls_name in CLASS_NAMES.items():
        if cls_id == 0:
            continue
        c = CLASS_COLORS.get(cls_id, [1,1,1])
        print(f"  {cls_name:<12}  RGB=({int(c[0]*255)},{int(c[1]*255)},{int(c[2]*255)})")

    print("\n🖥️  Opening Open3D viewer  (drag left mouse to rotate, scroll to zoom, Q=quit)")

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="CenterPoint Detections", width=1440, height=900)
    for geo in geometries:
        vis.add_geometry(geo)

    opt = vis.get_render_option()
    opt.point_size       = point_size
    opt.background_color = np.array([0.05, 0.05, 0.05])
    opt.line_width       = 5.0

    ctr = vis.get_view_control()
    if topdown:
        ctr.set_zoom(0.06)
        ctr.set_front([0.0, 0.0, 1.0])
        ctr.set_up([1.0, 0.0, 0.0])
        ctr.set_lookat([0.0, 0.0, 0.0])
    else:
        ctr.set_zoom(0.05)
        ctr.set_front([0.5, -0.8, 0.4])
        ctr.set_up([0.0, 0.0, 1.0])
        ctr.set_lookat([0.0, 0.0, 0.0])

    vis.run()
    vis.destroy_window()


def main():
    args = parse_args()

    model, cfg        = load_model(args.config, args.checkpoint, args.fp16)
    voxel_gen, gs_xyz = build_voxel_generator(cfg)
    points            = load_bin(args.bin_path, kitti_format=args.kitti)

    import time
    t0 = time.time()
    boxes, scores, classes = run_inference(model, voxel_gen, gs_xyz, points, args.fp16)
    t1 = time.time()
    print(f"✅ Inference done in {(t1-t0)*1000:.1f} ms  |  {len(boxes)} raw detections")

    visualize(points, boxes, scores, classes, args.threshold, args.point_size, args.topdown)


if __name__ == '__main__':
    main()