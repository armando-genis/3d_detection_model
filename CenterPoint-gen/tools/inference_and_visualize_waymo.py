"""
CenterPoint Waymo — Inference + Open3D Visualization (all-in-one)

Two modes:
  Default (step mode):  press S to advance frame by frame
  --video mode:         auto-plays all frames like a video

Usage:
    # List all available sequences
    python tools/inference_and_visualize_waymo.py \
        configs/waymo/voxelnet/waymo_centerpoint_voxelnet_3x.py \
        --checkpoint work_dirs/waymo_centerpoint_voxelnet_3x/latest.pth \
        --input_data_dir data/Waymo/val_pkls \
        --list_seqs

    # Play sequence 0 as video
    python tools/inference_and_visualize_waymo.py \
        configs/waymo/voxelnet/waymo_centerpoint_voxelnet_3x.py \
        --checkpoint work_dirs/waymo_centerpoint_voxelnet_3x/latest.pth \
        --input_data_dir data/Waymo/val_pkls \
        --threshold 0.3 --video --fps 5 --seq 0

    # Step through all frames of sequence 2
    python tools/inference_and_visualize_waymo.py \
        configs/waymo/voxelnet/waymo_centerpoint_voxelnet_3x.py \
        --checkpoint work_dirs/waymo_centerpoint_voxelnet_3x/latest.pth \
        --input_data_dir data/Waymo/val_pkls \
        --threshold 0.3 --seq 2

Step mode controls:   S=next frame  Q=quit
Video mode controls:  SPACE=pause/resume  N=next(paused)  P=prev(paused)  Q=quit
"""

import argparse
import os
import pickle
import re
import time

import numpy as np
import open3d as o3d
import torch
from tqdm import tqdm

from det3d.models import build_detector
from det3d.torchie import Config
from det3d.torchie.trainer import load_checkpoint
from spconv.pytorch.utils import PointToVoxel

# ── Class metadata ────────────────────────────────────────────────────────────
CLASS_NAMES  = {0: 'Vehicle', 1: 'Pedestrian', 2: 'Cyclist'}
CLASS_COLORS = {
    0: [0.0, 0.5, 1.0],   # blue   — vehicle
    1: [1.0, 0.2, 0.2],   # red    — pedestrian
    2: [0.2, 1.0, 0.2],   # green  — cyclist
}


# ── Natural sort ──────────────────────────────────────────────────────────────

def natural_key(filename):
    """Sort seq_X_frame_Y.pkl by (seq_id, frame_id) as integers."""
    m = re.match(r'seq_(\d+)_frame_(\d+)', filename)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def get_seq_id(filename):
    m = re.match(r'seq_(\d+)_frame_', filename)
    return int(m.group(1)) if m else -1


def get_all_frames(data_dir):
    """Return all .pkl frames sorted correctly by (seq, frame) numerically."""
    frames = [f for f in os.listdir(data_dir) if f.endswith('.pkl')]
    return sorted(frames, key=natural_key)


def get_sequences(data_dir):
    """Return dict: seq_id -> [frame names in order]."""
    seqs = {}
    for f in get_all_frames(data_dir):
        sid = get_seq_id(f)
        seqs.setdefault(sid, []).append(f)
    return seqs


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
    grid_size = list(reversed(voxel_gen.grid_size))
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
        voxels=voxels, num_points=num_pts, num_voxels=num_voxels,
        coordinates=coords_b, shape=[grid_size], points=[points_th],
    )
    with torch.no_grad():
        outputs = model(inputs, return_loss=False)[0]

    return {
        'boxes':   outputs['box3d_lidar'].cpu().numpy(),
        'scores':  outputs['scores'].cpu().numpy(),
        'classes': outputs['label_preds'].cpu().numpy(),
    }


def load_points(pc_path):
    points = pickle.load(open(pc_path, 'rb'))['points']
    points[:, 3] = np.clip(points[:, 3], 0.0, 1.0)
    return points


# ── Box geometry ──────────────────────────────────────────────────────────────

def rotz(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)


def box_to_corners(box):
    x, y, z, w, l, h, heading = box
    yaw = -heading - np.pi / 2.0
    corners = np.array([
        [ l/2,  w/2, -h/2], [ l/2, -w/2, -h/2],
        [-l/2, -w/2, -h/2], [-l/2,  w/2, -h/2],
        [ l/2,  w/2,  h/2], [ l/2, -w/2,  h/2],
        [-l/2, -w/2,  h/2], [-l/2,  w/2,  h/2],
    ], dtype=np.float32)
    return (rotz(yaw) @ corners.T).T + np.array([x, y, z], dtype=np.float32)


def make_box_lineset(corners, color):
    lines = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],
             [0,4],[1,5],[2,6],[3,7]]
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(corners)
    ls.lines  = o3d.utility.Vector2iVector(lines)
    ls.colors = o3d.utility.Vector3dVector([color] * len(lines))
    return ls


# ── Point cloud coloring ──────────────────────────────────────────────────────

def colorize_points(points):
    z = points[:, 2]
    t = (z - z.min()) / (z.max() - z.min() + 1e-6)
    return np.stack([t * 0.8, np.full_like(t, 0.3), 1.0 - t], axis=1).astype(np.float32)


# ── Build geometries ──────────────────────────────────────────────────────────

def build_geometries(points, detections, threshold):
    mask    = detections['scores'] >= threshold
    boxes   = detections['boxes'][mask]
    classes = detections['classes'][mask]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points[:, :3])
    pcd.colors = o3d.utility.Vector3dVector(colorize_points(points))

    geos = [pcd]
    for i in range(len(boxes)):
        color = CLASS_COLORS.get(int(classes[i]), [1.0, 1.0, 0.0])
        geos.append(make_box_lineset(box_to_corners(boxes[i]), color))

    geos.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=3.0))
    return geos, int(mask.sum())


def set_camera(ctr, topdown):
    if topdown:
        ctr.set_zoom(0.06); ctr.set_front([0,0,1]); ctr.set_up([1,0,0]); ctr.set_lookat([0,0,0])
    else:
        ctr.set_zoom(0.05); ctr.set_front([0.5,-0.8,0.4]); ctr.set_up([0,0,1]); ctr.set_lookat([0,0,0])


# ── Step mode ────────────────────────────────────────────────────────────────

def run_step_mode(all_frames, args, model, voxel_gen, grid_size, device):
    pred_dicts = {}
    print(f"\n▶  Step mode — {len(all_frames)} frames  (S=next  Q=quit)\n")

    for frame_name in tqdm(all_frames, desc="Inference + Viz"):
        pc_path = os.path.join(args.input_data_dir, frame_name)
        if not os.path.exists(pc_path):
            continue

        points     = load_points(pc_path)
        detections = run_inference(model, voxel_gen, grid_size, device, points, fp16=args.fp16)
        pred_dicts[frame_name] = detections

        mask    = detections['scores'] >= args.threshold
        classes = detections['classes'][mask]
        counts  = {c: int((classes == c).sum()) for c in [0, 1, 2]}
        print(f"\n  Frame: {frame_name}  |  Points: {len(points):,}  |  Dets: {mask.sum()}")
        for c, name in CLASS_NAMES.items():
            if counts[c]:
                print(f"    {name}: {counts[c]}")
        print("  S=next  Q=quit\n")

        geos, n_det = build_geometries(points, detections, args.threshold)
        state = {'quit': False}

        def on_next(vis):
            vis.close(); return False

        def on_quit(vis):
            state['quit'] = True; vis.close(); return False

        vis = o3d.visualization.VisualizerWithKeyCallback()
        vis.create_window(
            window_name=f"CenterPoint | {frame_name} | {n_det} dets | S=next Q=quit",
            width=1600, height=900)
        vis.register_key_callback(ord('S'), on_next)
        vis.register_key_callback(ord('s'), on_next)
        vis.register_key_callback(ord('Q'), on_quit)
        vis.register_key_callback(ord('q'), on_quit)

        for g in geos:
            vis.add_geometry(g)
        opt = vis.get_render_option()
        opt.point_size = args.point_size
        opt.background_color = np.array([0.05, 0.05, 0.05])
        opt.line_width = 4.0
        set_camera(vis.get_view_control(), args.topdown)
        vis.run()
        vis.destroy_window()

        if state['quit']:
            print("\nQuit."); break

    return pred_dicts


# ── Video mode ────────────────────────────────────────────────────────────────

class VideoPlayer:
    def __init__(self, all_frames, args, model, voxel_gen, grid_size, device):
        self.all_frames   = all_frames
        self.args         = args
        self.model        = model
        self.voxel_gen    = voxel_gen
        self.grid_size    = grid_size
        self.device       = device
        self.n_frames     = len(all_frames)
        self.frame_idx    = 0
        self.paused       = False
        self.should_quit  = False
        self.frame_dt     = 1.0 / max(args.fps, 0.1)
        self.cache        = {}
        self.current_geos = []
        self.pred_dicts   = {}

    def _get_frame(self, idx):
        if idx not in self.cache:
            fname  = self.all_frames[idx]
            pts    = load_points(os.path.join(self.args.input_data_dir, fname))
            dets   = run_inference(self.model, self.voxel_gen, self.grid_size,
                                   self.device, pts, fp16=self.args.fp16)
            self.cache[idx]           = (pts, dets)
            self.pred_dicts[fname]    = dets
        return self.cache[idx]

    def _update(self, vis, first=False):
        pts, dets  = self._get_frame(self.frame_idx)
        fname      = self.all_frames[self.frame_idx]
        geos, ndet = build_geometries(pts, dets, self.args.threshold)
        sym        = "⏸" if self.paused else "▶"
        print(f"  {sym} [{self.frame_idx+1:4d}/{self.n_frames}]  {fname}  {ndet} dets      ", end='\r')

        if first:
            for g in geos: vis.add_geometry(g)
            set_camera(vis.get_view_control(), self.args.topdown)
        else:
            for g in self.current_geos: vis.remove_geometry(g, reset_bounding_box=False)
            for g in geos:              vis.add_geometry(g,    reset_bounding_box=False)

        self.current_geos = geos
        vis.update_renderer()

    def run(self):
        vis = o3d.visualization.VisualizerWithKeyCallback()
        vis.create_window(window_name="CenterPoint | SPACE=pause N=next P=prev Q=quit",
                          width=1600, height=900)

        opt = vis.get_render_option()
        opt.point_size       = self.args.point_size
        opt.background_color = np.array([0.05, 0.05, 0.05])
        opt.line_width       = 4.0

        def on_space(vis):
            self.paused = not self.paused
            print(f"\n{'⏸ Paused' if self.paused else '▶ Playing'}  "
                  f"[{self.frame_idx+1}/{self.n_frames}]     ")
            return False

        def on_next(vis):
            if self.paused:
                self.frame_idx = min(self.frame_idx + 1, self.n_frames - 1)
                self._update(vis)
            return False

        def on_prev(vis):
            if self.paused:
                self.frame_idx = max(self.frame_idx - 1, 0)
                self._update(vis)
            return False

        def on_quit(vis):
            self.should_quit = True; vis.close(); return False

        vis.register_key_callback(ord(' '), on_space)
        vis.register_key_callback(ord('N'), on_next)
        vis.register_key_callback(ord('n'), on_next)
        vis.register_key_callback(ord('P'), on_prev)
        vis.register_key_callback(ord('p'), on_prev)
        vis.register_key_callback(ord('Q'), on_quit)
        vis.register_key_callback(ord('q'), on_quit)
        vis.register_key_callback(256,      on_quit)

        self._update(vis, first=True)
        print(f"\n▶  Video | seq={self.args.seq} | {self.n_frames} frames @ {self.args.fps} FPS")
        print(f"   SPACE=pause  N=next(paused)  P=prev(paused)  Q=quit\n")

        last_time = time.time()
        while not self.should_quit:
            vis.poll_events()
            vis.update_renderer()
            if not self.paused:
                now = time.time()
                if now - last_time >= self.frame_dt:
                    last_time = now
                    self.frame_idx = (self.frame_idx + 1) % self.n_frames
                    self._update(vis)
            time.sleep(0.005)

        vis.destroy_window()
        print("\nDone.")
        return self.pred_dicts


# ── Args + Main ───────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--checkpoint",     required=True)
    parser.add_argument("--input_data_dir", required=True)
    parser.add_argument("--threshold",      default=0.3,  type=float)
    parser.add_argument("--fp16",           action="store_true")
    parser.add_argument("--point_size",     default=2.0,  type=float)
    parser.add_argument("--topdown",        action="store_true")
    parser.add_argument("--frame",          default=None, type=str,
                        help="show only this frame, e.g. seq_0_frame_5")
    parser.add_argument("--seq",            default=None, type=int,
                        help="play only this sequence number, e.g. --seq 0")
    parser.add_argument("--start",          default=0,    type=int,
                        help="start from this frame index within the selected frames")
    parser.add_argument("--video",          action="store_true",
                        help="auto-play as video")
    parser.add_argument("--fps",            default=5.0,  type=float)
    parser.add_argument("--list_seqs",      action="store_true",
                        help="list all available sequences and exit")
    parser.add_argument("--save_dets",      default=None, type=str)
    return parser.parse_args()


def main():
    args = parse_args()

    # ── List sequences and exit ───────────────────────────────────────────────
    if args.list_seqs:
        seqs = get_sequences(args.input_data_dir)
        print(f"\nAvailable sequences in {args.input_data_dir}:")
        for sid, frames in seqs.items():
            m0 = re.match(r'seq_\d+_frame_(\d+)', frames[0])
            m1 = re.match(r'seq_\d+_frame_(\d+)', frames[-1])
            f0 = m0.group(1) if m0 else '?'
            f1 = m1.group(1) if m1 else '?'
            print(f"  seq {sid:3d} : {len(frames):4d} frames  "
                  f"[frame {f0} .. frame {f1}]")
        print(f"\nTotal: {sum(len(v) for v in seqs.values())} frames across {len(seqs)} sequences")
        return

    model, voxel_gen, grid_size, device = initialize(args)

    # ── Select frames ─────────────────────────────────────────────────────────
    if args.frame is not None:
        key = args.frame if args.frame.endswith('.pkl') else args.frame + '.pkl'
        all_frames = [key]
    elif args.seq is not None:
        seqs = get_sequences(args.input_data_dir)
        if args.seq not in seqs:
            print(f"❌ Sequence {args.seq} not found. Use --list_seqs to see available sequences.")
            return
        all_frames = seqs[args.seq]
        print(f"✅ Sequence {args.seq}: {len(all_frames)} frames")
    else:
        all_frames = get_all_frames(args.input_data_dir)

    all_frames = all_frames[args.start:]
    print(f"   Playing {len(all_frames)} frames\n")

    # ── Run ───────────────────────────────────────────────────────────────────
    if args.video:
        player     = VideoPlayer(all_frames, args, model, voxel_gen, grid_size, device)
        pred_dicts = player.run()
    else:
        pred_dicts = run_step_mode(all_frames, args, model, voxel_gen, grid_size, device)

    if args.save_dets and pred_dicts:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_dets)), exist_ok=True)
        with open(args.save_dets, 'wb') as f:
            pickle.dump(pred_dicts, f)
        print(f"\n✅ Detections saved to {args.save_dets}")


if __name__ == '__main__':
    main()