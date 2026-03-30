"""
CenterPoint Waymo — Inference + Open3D Visualization (all-in-one)

Runs inference on every frame in --input_data_dir, then visualizes
each frame with point cloud + 3D detection boxes.

Usage:
    python tools/inference_and_visualize_waymo.py \
        configs/waymo/voxelnet/waymo_centerpoint_voxelnet_3x.py \
        --checkpoint work_dirs/waymo_centerpoint_voxelnet_3x/latest.pth \
        --input_data_dir data/Waymo/val_pkls \
        --threshold 0.3

Controls (Open3D window):
    Left drag   : rotate
    Right drag  : pan
    Scroll      : zoom
    S           : next frame
    Q / Escape  : quit
"""

import argparse
import os
import pickle

import numpy as np
import open3d as o3d
import torch
from tqdm import tqdm

from det3d.models import build_detector
from det3d.torchie import Config
from det3d.torchie.trainer import load_checkpoint
from spconv.pytorch.utils import PointToVoxel

# ── Class metadata ────────────────────────────────────────────────────────────
CLASS_NAMES = {0: 'Vehicle', 1: 'Pedestrian', 2: 'Cyclist'}
CLASS_COLORS = {
    0: [0.0,  0.5,  1.0],   # blue   — vehicle
    1: [1.0,  0.2,  0.2],   # red    — pedestrian
    2: [0.2,  1.0,  0.2],   # green  — cyclist
}


# ── Model + voxelizer ─────────────────────────────────────────────────────────

def initialize(args):
    cfg = Config.fromfile(args.config)
    model = build_detector(cfg.model, train_cfg=None, test_cfg=cfg.test_cfg)
    if args.checkpoint:
        load_checkpoint(model, args.checkpoint, map_location="cpu")
    if args.fp16:
        model = model.half()
    model = model.cuda().eval()
    print(f"✅ Model loaded from {args.checkpoint}")

    device = torch.device("cuda")
    vc = cfg.voxel_generator
    voxel_gen = PointToVoxel(
        vsize_xyz=vc.voxel_size,
        coors_range_xyz=vc.range,
        num_point_features=5,
        max_num_voxels=vc.max_voxel_num[1],
        max_num_points_per_voxel=vc.max_points_in_voxel,
        device=device,
    )
    grid_size = list(reversed(voxel_gen.grid_size))   # xyz → zyx for the model
    print(f"✅ Voxel generator ready  grid={grid_size}")
    return model, voxel_gen, grid_size, device


# ── Inference ─────────────────────────────────────────────────────────────────

def run_inference(model, voxel_gen, grid_size, device, points, fp16=False):
    points_th  = torch.tensor(points, dtype=torch.float32, device=device)
    voxels, coords, num_pts = voxel_gen(points_th)

    batch_col  = torch.zeros((coords.shape[0], 1), dtype=torch.int32, device=device)
    coords_b   = torch.cat([batch_col, coords], dim=1)
    num_voxels = torch.tensor([voxels.shape[0]], dtype=torch.int32, device=device)

    if fp16:
        voxels = voxels.half()

    inputs = dict(
        voxels=voxels,
        num_points=num_pts,
        num_voxels=num_voxels,
        coordinates=coords_b,
        shape=[grid_size],
        points=[points_th],
    )

    with torch.no_grad():
        outputs = model(inputs, return_loss=False)[0]

    return {
        'boxes':   outputs['box3d_lidar'].cpu().numpy(),
        'scores':  outputs['scores'].cpu().numpy(),
        'classes': outputs['label_preds'].cpu().numpy(),
    }


# ── Box geometry ──────────────────────────────────────────────────────────────

def rotz(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0],
                     [s,  c, 0],
                     [0,  0, 1]], dtype=np.float32)


def box_to_corners(box):
    """
    Raw CenterPoint output: [x, y, z, w, l, h, heading]
      x, y     — BEV center
      z        — bottom of box  (CenterPoint Waymo convention)
      w        — y-axis extent  (width)
      l        — x-axis extent  (length)
      h        — z-axis extent  (height)
      heading  — raw yaw; needs −yaw − π/2 to align with lidar frame

    Returns (8, 3) corners in lidar frame.
    """
    x, y, z, w, l, h, heading = box

    # z is already the box center (CenterPoint Waymo outputs center z)
    # yaw correction to match lidar frame (same as waymo_tracking/test.py)
    yaw = -heading - np.pi / 2.0

    # 3. corners in local frame  (l=x, w=y, h=z)
    corners = np.array([
        [ l/2,  w/2, -h/2],
        [ l/2, -w/2, -h/2],
        [-l/2, -w/2, -h/2],
        [-l/2,  w/2, -h/2],
        [ l/2,  w/2,  h/2],
        [ l/2, -w/2,  h/2],
        [-l/2, -w/2,  h/2],
        [-l/2,  w/2,  h/2],
    ], dtype=np.float32)

    R = rotz(yaw)
    corners = (R @ corners.T).T + np.array([x, y, z], dtype=np.float32)
    return corners


def make_box_lineset(corners, color):
    lines = [
        [0,1],[1,2],[2,3],[3,0],   # bottom
        [4,5],[5,6],[6,7],[7,4],   # top
        [0,4],[1,5],[2,6],[3,7],   # verticals
    ]
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(corners)
    ls.lines  = o3d.utility.Vector2iVector(lines)
    ls.colors = o3d.utility.Vector3dVector([color] * len(lines))
    return ls


# ── Point cloud coloring ──────────────────────────────────────────────────────

def colorize_points(points):
    z = points[:, 2]
    t = (z - z.min()) / (z.max() - z.min() + 1e-6)
    colors = np.stack([t * 0.8, np.full_like(t, 0.3), 1.0 - t], axis=1).astype(np.float32)
    return colors


# ── Visualization ─────────────────────────────────────────────────────────────

def visualize_frame(frame_name, points, detections, threshold, point_size, topdown):
    mask    = detections['scores'] >= threshold
    boxes   = detections['boxes'][mask]
    scores  = detections['scores'][mask]
    classes = detections['classes'][mask]

    # Count per class
    counts = {c: int((classes == c).sum()) for c in [0, 1, 2]}
    print(f"\n  Frame      : {frame_name}")
    print(f"  Points     : {len(points):,}")
    print(f"  Detections : {mask.sum()} (threshold={threshold})")
    for c, name in CLASS_NAMES.items():
        if counts[c]:
            col = ['blue','red','green'][c]
            print(f"    {name:<12}: {counts[c]}  ({col})")
    print("  S = next frame  |  Q = quit\n")

    geometries = []

    # Point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points[:, :3])
    pcd.colors = o3d.utility.Vector3dVector(colorize_points(points))
    geometries.append(pcd)

    # Boxes
    for i in range(len(boxes)):
        color   = CLASS_COLORS.get(int(classes[i]), [1.0, 1.0, 0.0])
        corners = box_to_corners(boxes[i])
        geometries.append(make_box_lineset(corners, color))

    # Coordinate frame
    geometries.append(
        o3d.geometry.TriangleMesh.create_coordinate_frame(size=3.0)
    )

    # State flag — S sets this to True to break the render loop
    state = {'next': False, 'quit': False}

    def on_next(vis):
        state['next'] = True
        vis.close()
        return False

    def on_quit(vis):
        state['quit'] = True
        vis.close()
        return False

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(
        window_name=f"CenterPoint  |  {frame_name}  |  {mask.sum()} dets  "
                    f"|  S=next  Q=quit",
        width=1600, height=900,
    )

    # register_key_callback(key_code, callback(vis)->bool)
    vis.register_key_callback(ord('S'), on_next)
    vis.register_key_callback(ord('s'), on_next)
    vis.register_key_callback(ord('Q'), on_quit)
    vis.register_key_callback(ord('q'), on_quit)

    for g in geometries:
        vis.add_geometry(g)

    opt = vis.get_render_option()
    opt.point_size       = point_size
    opt.background_color = np.array([0.05, 0.05, 0.05])
    opt.line_width       = 4.0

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

    return state['quit']   # True → caller should stop the loop


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="CenterPoint Waymo inference + visualization")
    parser.add_argument("config",           help="path to config file")
    parser.add_argument("--checkpoint",     required=True)
    parser.add_argument("--input_data_dir", required=True,
                        help="directory of per-frame lidar pkl files")
    parser.add_argument("--threshold",      default=0.3, type=float)
    parser.add_argument("--fp16",           action="store_true")
    parser.add_argument("--point_size",     default=2.0, type=float)
    parser.add_argument("--topdown",        action="store_true",
                        help="start in top-down (BEV) view")
    parser.add_argument("--frame",          default=None, type=str,
                        help="show only this frame, e.g. seq_0_frame_0")
    parser.add_argument("--start",          default=0, type=int,
                        help="start from this frame index")
    parser.add_argument("--save_dets",      default=None, type=str,
                        help="if set, save all detections to this pkl path")
    return parser.parse_args()


def main():
    args = parse_args()

    model, voxel_gen, grid_size, device = initialize(args)

    all_frames = sorted(os.listdir(args.input_data_dir))

    # Filter to single frame if requested
    if args.frame is not None:
        key = args.frame if args.frame.endswith('.pkl') else args.frame + '.pkl'
        all_frames = [key]
    else:
        all_frames = all_frames[args.start:]

    pred_dicts = {}

    print(f"\nRunning on {len(all_frames)} frames...\n")

    for frame_name in tqdm(all_frames, desc="Inference + Viz"):
        pc_path = os.path.join(args.input_data_dir, frame_name)
        if not os.path.exists(pc_path):
            print(f"  Missing: {pc_path}, skipping")
            continue

        points     = pickle.load(open(pc_path, 'rb'))['points']
        points[:, 3] = np.clip(points[:, 3], 0.0, 1.0)  # clip intensity to [0,1]
        detections = run_inference(model, voxel_gen, grid_size, device,
                                   points, fp16=args.fp16)
        pred_dicts[frame_name] = detections

        quit_requested = visualize_frame(
                        frame_name, points, detections,
                        threshold=args.threshold,
                        point_size=args.point_size,
                        topdown=args.topdown)
        if quit_requested:
            print("\nQuit requested — stopping.")
            break

    if args.save_dets:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_dets)), exist_ok=True)
        with open(args.save_dets, 'wb') as f:
            pickle.dump(pred_dicts, f)
        print(f"\n✅ Detections saved to {args.save_dets}")

    print("\nDone.")


if __name__ == '__main__':
    main()