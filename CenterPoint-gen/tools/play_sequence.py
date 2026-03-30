"""
CenterPoint sequence player — runs all .bin files in a folder as a live
video sequence in Open3D, with inference on each frame.

Works with both:
  - Waymo extracted bins  (from extract_bins_from_waymo.py)
  - Your custom LiDAR bins (from the C++ save_lidar_bin function)
Both are 5-float format [x, y, z, intensity, elongation] with tanh-normalized
intensity. The loader auto-detects whether tanh has been applied.

Usage:
    python play_sequence.py \
        --config configs/waymo/voxelnet/waymo_centerpoint_voxelnet_3x.py \
        --checkpoint work_dirs/waymo_centerpoint_voxelnet_3x/latest.pth \
        --bin_dir output/bins/

    python play_sequence.py \
        --config configs/waymo/voxelnet/waymo_centerpoint_voxelnet_3x.py \
        --checkpoint work_dirs/waymo_centerpoint_voxelnet_3x/latest.pth \
        --bin_dir output/tec_bins/

Controls:
    SPACE       : pause / resume
    N           : next frame (when paused)
    P           : previous frame (when paused)
    Q / Escape  : quit
    Mouse left  : rotate
    Mouse right : pan
    Scroll      : zoom
"""

import argparse
import os
import glob
import time
import numpy as np
import torch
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
    parser = argparse.ArgumentParser(description="CenterPoint sequence player")
    parser.add_argument("--config",     required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--bin_dir",    required=True, help="Folder with .bin files")
    parser.add_argument("--threshold",  default=0.3,   type=float)
    parser.add_argument("--fps",        default=5.0,   type=float,
                        help="Playback speed in frames per second (default 5)")
    parser.add_argument("--fp16",       action="store_true")
    parser.add_argument("--point_size", default=2.0,   type=float)
    parser.add_argument("--topdown",    action="store_true",
                        help="Start in top-down bird's eye view")
    parser.add_argument("--preload",    action="store_true",
                        help="Pre-run inference on all frames before playing "
                             "(slower start, smoother playback)")
    return parser.parse_args()


# ── Model ─────────────────────────────────────────────────────────────────────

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


# ── Point cloud I/O ───────────────────────────────────────────────────────────

def load_bin(bin_path):
    """
    Load a .bin point cloud file in 5-float format:
    [x, y, z, intensity, elongation]

    Auto-detects whether intensity has already been tanh-normalized:
    - If max(|intensity|) <= 1.0  → already normalized, skip tanh
    - If max(|intensity|)  > 1.0  → raw values, apply tanh

    This handles both:
      • Waymo extracted bins    (tanh applied by extract_bins_from_waymo.py)
      • Custom C++ LiDAR bins   (tanh applied by save_lidar_bin)
      • Raw bins with intensity > 1 (applies tanh automatically)
    """
    raw = np.fromfile(bin_path, dtype=np.float32)

    # Auto-detect columns: always 5 for our format, fallback to 4
    if raw.size % 5 == 0:
        points = raw.reshape(-1, 5).copy()
    elif raw.size % 4 == 0:
        points = raw.reshape(-1, 4).copy()
        # Pad elongation column
        elongation = np.zeros((points.shape[0], 1), dtype=np.float32)
        points = np.concatenate([points, elongation], axis=1)
    else:
        raise ValueError(
            f"Cannot reshape {raw.size} floats into rows of 4 or 5. "
            f"Check your .bin format."
        )

    # Remove NaN / Inf points
    valid = np.isfinite(points).all(axis=1)
    n_bad = (~valid).sum()
    if n_bad > 0:
        points = points[valid]

    # Auto-detect tanh: if any |intensity| > 1.0 → raw → apply tanh
    max_intensity = np.abs(points[:, 3]).max() if len(points) > 0 else 0.0
    if max_intensity > 1.0:
        points[:, 3] = np.tanh(points[:, 3])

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
    boxes   = outputs['box3d_lidar'].cpu().numpy()
    scores  = outputs['scores'].cpu().numpy()
    classes = outputs['label_preds'].cpu().numpy()
    return boxes, scores, classes


# ── Open3D geometry builders ──────────────────────────────────────────────────

def corners_to_lineset(corners, color):
    idx = [
        (1,0),(5,4),(2,3),(6,7),
        (1,2),(5,6),(0,3),(4,7),
        (1,5),(0,4),(2,6),(3,7),
    ]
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
    if i_max - i_min > 1e-4:
        i_norm = (intensity - i_min) / (i_max - i_min)
    else:
        z = points[:, 2]
        i_norm = (z - z.min()) / (z.max() - z.min() + 1e-6)
    colors = np.stack([
        i_norm * 0.9 + 0.05,
        i_norm * 0.6 + 0.1,
        i_norm * 0.9 + 0.05,
    ], axis=1)
    pcd.colors = o3d.utility.Vector3dVector(np.clip(colors, 0, 1))
    return pcd


def build_frame_geometries(points, boxes, scores, classes, threshold):
    mask    = scores >= threshold
    boxes   = boxes[mask].copy()
    scores  = scores[mask]
    classes = classes[mask]

    geos = [make_point_cloud(points)]

    for i in range(len(boxes)):
        box   = boxes[i:i+1].copy()
        color = CLASS_COLORS.get(int(classes[i]) + 1, [1, 1, 1])

        box_disp = box.copy()
        box_disp[:, -1]    = -box_disp[:, -1] - np.pi / 2
        box_disp[:, [3,4]] = box_disp[:, [4, 3]]

        corners = center_to_corner_box3d(
            box_disp[:, :3],
            box_disp[:, 3:6],
            box_disp[:, -1],
        )[0]
        geos.append(corners_to_lineset(corners.tolist(), color))

    return geos


# ── Sequence player ───────────────────────────────────────────────────────────

class SequencePlayer:
    def __init__(self, bin_files, model, voxel_gen, grid_size_xyz, args):
        self.bin_files     = bin_files
        self.model         = model
        self.voxel_gen     = voxel_gen
        self.grid_size_xyz = grid_size_xyz
        self.args          = args
        self.n_frames      = len(bin_files)
        self.frame_idx     = 0
        self.paused        = False
        self.should_quit   = False
        self.frame_dt      = 1.0 / max(args.fps, 0.1)
        self.cache         = {}
        self.current_geos  = []

        if args.preload:
            print(f"Pre-running inference on {self.n_frames} frames...")
            for i in range(self.n_frames):
                self._load_frame(i)
                print(f"  [{i+1}/{self.n_frames}] {os.path.basename(bin_files[i])}", end='\r')
            print(f"\n✅ All {self.n_frames} frames pre-loaded")

    def _load_frame(self, idx):
        if idx in self.cache:
            return self.cache[idx]
        pts = load_bin(self.bin_files[idx])
        boxes, scores, classes = run_inference(
            self.model, self.voxel_gen, self.grid_size_xyz, pts, self.args.fp16
        )
        self.cache[idx] = (pts, boxes, scores, classes)
        return self.cache[idx]

    def _update_vis(self, vis, first=False):
        pts, boxes, scores, classes = self._load_frame(self.frame_idx)
        n_det  = int((scores >= self.args.threshold).sum())
        fname  = os.path.basename(self.bin_files[self.frame_idx])
        status = "⏸" if self.paused else "▶"
        print(f"  {status} Frame {self.frame_idx+1:4d}/{self.n_frames}  "
              f"{fname}  {n_det} detections", end='\r')

        new_geos = build_frame_geometries(
            pts, boxes, scores, classes, self.args.threshold
        )

        if first:
            for g in new_geos:
                vis.add_geometry(g)
        else:
            for g in self.current_geos:
                vis.remove_geometry(g, reset_bounding_box=False)
            for g in new_geos:
                vis.add_geometry(g, reset_bounding_box=False)

        self.current_geos = new_geos
        vis.update_renderer()

    def run(self):
        vis = o3d.visualization.VisualizerWithKeyCallback()
        vis.create_window(
            window_name="CenterPoint Sequence Player",
            width=1440, height=900,
        )

        opt = vis.get_render_option()
        opt.point_size       = self.args.point_size
        opt.background_color = np.array([0.05, 0.05, 0.05])
        opt.line_width       = 4.0

        def on_space(vis):
            self.paused = not self.paused
            print(f"\n{'⏸  Paused' if self.paused else '▶  Playing'}  "
                  f"frame {self.frame_idx+1}/{self.n_frames}")
            return False

        def on_next(vis):
            if self.paused:
                self.frame_idx = min(self.frame_idx + 1, self.n_frames - 1)
                self._update_vis(vis)
            return False

        def on_prev(vis):
            if self.paused:
                self.frame_idx = max(self.frame_idx - 1, 0)
                self._update_vis(vis)
            return False

        def on_quit(vis):
            self.should_quit = True
            vis.close()
            return False

        vis.register_key_callback(ord(' '), on_space)
        vis.register_key_callback(ord('N'), on_next)
        vis.register_key_callback(ord('P'), on_prev)
        vis.register_key_callback(ord('Q'), on_quit)
        vis.register_key_callback(256,      on_quit)  # Escape

        # Load and show first frame
        self._update_vis(vis, first=True)

        # Set camera
        ctr = vis.get_view_control()
        if self.args.topdown:
            ctr.set_zoom(0.06)
            ctr.set_front([0.0, 0.0, 1.0])
            ctr.set_up([1.0, 0.0, 0.0])
            ctr.set_lookat([0.0, 0.0, 0.0])
        else:
            ctr.set_zoom(0.05)
            ctr.set_front([0.5, -0.8, 0.4])
            ctr.set_up([0.0, 0.0, 1.0])
            ctr.set_lookat([0.0, 0.0, 0.0])

        print(f"\n🎬 Playing {self.n_frames} frames at {self.args.fps} FPS")
        print(f"   SPACE=pause/resume  N=next  P=prev  Q=quit\n")

        last_time = time.time()

        while not self.should_quit:
            vis.poll_events()
            vis.update_renderer()

            if not self.paused:
                now = time.time()
                if now - last_time >= self.frame_dt:
                    last_time = now
                    self.frame_idx = (self.frame_idx + 1) % self.n_frames
                    self._update_vis(vis)

            time.sleep(0.005)

        vis.destroy_window()
        print("\n👋 Done.")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    bin_files = sorted(glob.glob(os.path.join(args.bin_dir, "*.bin")))
    if not bin_files:
        print(f"❌ No .bin files found in {args.bin_dir}")
        return
    print(f"✅ Found {len(bin_files)} .bin files in {args.bin_dir}")

    # Print format info from first file
    sample = load_bin(bin_files[0])
    max_i  = np.abs(np.fromfile(bin_files[0], dtype=np.float32).reshape(-1,5)[:,3]).max()
    print(f"   Format: 5-float  |  intensity auto-tanh: {max_i > 1.0}")
    print(f"   Points per frame (sample): {sample.shape[0]}")

    model, cfg        = load_model(args.config, args.checkpoint, args.fp16)
    voxel_gen, gs_xyz = build_voxel_generator(cfg)

    player = SequencePlayer(bin_files, model, voxel_gen, gs_xyz, args)
    player.run()


if __name__ == '__main__':
    main()