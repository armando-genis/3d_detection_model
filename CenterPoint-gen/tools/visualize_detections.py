"""
CenterPoint inference + Open3D visualization for a single .bin LiDAR file.

Works with both Waymo extracted bins and custom C++ LiDAR bins —
both use 5-float format [x, y, z, intensity, elongation].
Intensity tanh normalization is auto-detected.

Usage:
    python visualize_detections.py \
        --config configs/waymo/voxelnet/waymo_centerpoint_voxelnet_3x.py \
        --checkpoint work_dirs/waymo_centerpoint_voxelnet_3x/latest.pth \
        --bin_path output/bins/seq_0000_frame_0000.bin \
        --threshold 0.3

Controls: Left drag=rotate | Right drag=pan | Scroll=zoom | Q=quit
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
    0: [204/255, 0,         0        ],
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


def load_bin(bin_path):
    """
    Load a .bin point cloud — 5-float format [x, y, z, intensity, elongation].
    Auto-detects tanh normalization: if max|intensity| > 1.0 → applies tanh.
    Works for both Waymo bins and custom C++ LiDAR bins.
    """
    raw = np.fromfile(bin_path, dtype=np.float32)

    if raw.size % 5 == 0:
        points = raw.reshape(-1, 5).copy()
    elif raw.size % 4 == 0:
        points = raw.reshape(-1, 4).copy()
        points = np.concatenate(
            [points, np.zeros((len(points), 1), dtype=np.float32)], axis=1
        )
    else:
        raise ValueError(f"Cannot reshape {raw.size} floats into rows of 4 or 5.")

    # Remove NaN / Inf
    valid = np.isfinite(points).all(axis=1)
    if (~valid).sum() > 0:
        print(f"⚠️  Removed {(~valid).sum()} NaN/Inf points")
        points = points[valid]

    # Auto-detect tanh
    max_i = np.abs(points[:, 3]).max() if len(points) > 0 else 0.0
    if max_i > 1.0:
        points[:, 3] = np.tanh(points[:, 3])
        print(f"✅ Loaded {points.shape[0]} points  (tanh applied, raw max={max_i:.1f})")
    else:
        print(f"✅ Loaded {points.shape[0]} points  (already normalized, max={max_i:.3f})")

    print(f"   X:[{points[:,0].min():.1f},{points[:,0].max():.1f}]  "
          f"Y:[{points[:,1].min():.1f},{points[:,1].max():.1f}]  "
          f"Z:[{points[:,2].min():.1f},{points[:,2].max():.1f}]")
    return points


def run_inference(model, voxel_gen, grid_size_xyz, points, fp16=False):
    device    = torch.device("cuda")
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
    return (outputs['box3d_lidar'].cpu().numpy(),
            outputs['scores'].cpu().numpy(),
            outputs['label_preds'].cpu().numpy())


def corners_to_lineset(corners, color):
    idx = [(1,0),(5,4),(2,3),(6,7),(1,2),(5,6),(0,3),(4,7),(1,5),(0,4),(2,6),(3,7)]
    ls = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(corners),
        lines=o3d.utility.Vector2iVector(idx),
    )
    ls.colors = o3d.utility.Vector3dVector([color] * len(idx))
    return ls


def make_point_cloud(points):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points[:, :3])
    intensity = points[:, 3]
    i_min, i_max = intensity.min(), intensity.max()
    i_norm = ((intensity - i_min) / (i_max - i_min + 1e-6)
              if i_max - i_min > 1e-4
              else (points[:,2] - points[:,2].min()) / (points[:,2].max() - points[:,2].min() + 1e-6))
    colors = np.stack([i_norm*0.9+0.05, i_norm*0.6+0.1, i_norm*0.9+0.05], axis=1)
    pcd.colors = o3d.utility.Vector3dVector(np.clip(colors, 0, 1))
    return pcd


def visualize(points, boxes, scores, classes, threshold, point_size, topdown):
    mask    = scores >= threshold
    boxes   = boxes[mask].copy()
    scores  = scores[mask]
    classes = classes[mask]

    print(f"\n📦 Visualizing {int(mask.sum())} detections (threshold={threshold})")

    centroid  = points[:, :3].mean(axis=0)
    geometries = [make_point_cloud(points)]
    geometries.append(
        o3d.geometry.TriangleMesh.create_coordinate_frame(size=3.0, origin=[0,0,0])
    )

    for i in range(len(boxes)):
        box      = boxes[i:i+1].copy()
        label    = int(classes[i])
        color    = CLASS_COLORS.get(label + 1, [1, 1, 1])
        cls_name = CLASS_NAMES.get(label + 1, 'UNKNOWN')
        cx,cy,cz = box[0,:3]
        w,l,h    = box[0,3], box[0,4], box[0,5]
        yaw      = box[0,6]

        box_disp = box.copy()
        box_disp[:,-1]    = -box_disp[:,-1] - np.pi/2
        box_disp[:,[3,4]] = box_disp[:,[4,3]]
        corners = center_to_corner_box3d(
            box_disp[:,:3], box_disp[:,3:6], box_disp[:,-1]
        )[0]
        geometries.append(corners_to_lineset(corners.tolist(), color))
        print(f"  [{i:2d}] {cls_name:<12} score={scores[i]:.3f}  "
              f"pos=({cx:.1f},{cy:.1f},{cz:.1f})  "
              f"size=(w={w:.2f} l={l:.2f} h={h:.2f})  yaw={yaw:.2f}")

    print("\nColor legend:")
    for cid, cname in CLASS_NAMES.items():
        if cid == 0: continue
        c = CLASS_COLORS.get(cid,[1,1,1])
        print(f"  {cname:<12}  RGB=({int(c[0]*255)},{int(c[1]*255)},{int(c[2]*255)})")

    print("\n🖥️  Open3D viewer  (drag=rotate, scroll=zoom, Q=quit)")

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
        ctr.set_zoom(0.06); ctr.set_front([0,0,1]); ctr.set_up([1,0,0])
    else:
        ctr.set_zoom(0.05); ctr.set_front([0.5,-0.8,0.4]); ctr.set_up([0,0,1])
    ctr.set_lookat(centroid.tolist())

    vis.run()
    vis.destroy_window()


def main():
    args = parse_args()
    model, cfg        = load_model(args.config, args.checkpoint, args.fp16)
    voxel_gen, gs_xyz = build_voxel_generator(cfg)
    points            = load_bin(args.bin_path)

    import time
    t0 = time.time()
    boxes, scores, classes = run_inference(model, voxel_gen, gs_xyz, points, args.fp16)
    t1 = time.time()
    print(f"✅ Inference done in {(t1-t0)*1000:.1f} ms  |  {len(boxes)} raw detections")

    visualize(points, boxes, scores, classes,
              args.threshold, args.point_size, args.topdown)


if __name__ == '__main__':
    main()