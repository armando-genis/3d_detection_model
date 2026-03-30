"""
CenterPoint Waymo Detection Visualizer
Box format: [x, y, z, dx, dy, dz, heading]
  x, y     = center in BEV
  z        = center height (CenterPoint predicts center, not bottom)
  dx, dy   = length, width  (x and y extents)
  dz       = height
  heading  = rotation around Z axis in radians
"""

import pickle
import numpy as np
import open3d as o3d
import os
import argparse

# Class colors: vehicle=blue, pedestrian=red, cyclist=green
CLASS_COLORS = {
    0: [0.0, 0.5, 1.0],   # vehicle    - blue
    1: [1.0, 0.2, 0.2],   # pedestrian - red
    2: [0.2, 1.0, 0.2],   # cyclist    - green
}
CLASS_NAMES = {0: 'Vehicle', 1: 'Pedestrian', 2: 'Cyclist'}


def rotz(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0],
                     [s,  c, 0],
                     [0,  0, 1]], dtype=np.float32)


def box_to_corners(box):
    """
    CenterPoint box: [x, y, z, dx, dy, dz, heading]
      x, y, z  = box center
      dx       = extent along local x (length)
      dy       = extent along local y (width)
      dz       = extent along z      (height)
      heading  = yaw angle in radians
    Returns (8, 3) corners.
    """
    x, y, z, dx, dy, dz, heading = box

    # 8 corners in local frame before rotation
    corners = np.array([
        [ dx/2,  dy/2, -dz/2],
        [ dx/2, -dy/2, -dz/2],
        [-dx/2, -dy/2, -dz/2],
        [-dx/2,  dy/2, -dz/2],
        [ dx/2,  dy/2,  dz/2],
        [ dx/2, -dy/2,  dz/2],
        [-dx/2, -dy/2,  dz/2],
        [-dx/2,  dy/2,  dz/2],
    ], dtype=np.float32)

    R = rotz(heading)
    corners = (R @ corners.T).T
    corners += np.array([x, y, z], dtype=np.float32)
    return corners


def create_box_lineset(corners, color):
    lines = [
        [0, 1], [1, 2], [2, 3], [3, 0],  # bottom face
        [4, 5], [5, 6], [6, 7], [7, 4],  # top face
        [0, 4], [1, 5], [2, 6], [3, 7],  # verticals
        # heading indicator: front face center line
        [0, 1],
    ]
    lineset = o3d.geometry.LineSet()
    lineset.points  = o3d.utility.Vector3dVector(corners)
    lineset.lines   = o3d.utility.Vector2iVector(lines)
    lineset.colors  = o3d.utility.Vector3dVector([color] * len(lines))
    return lineset


def colorize_pointcloud(points):
    """Color points by height (z value)."""
    z = points[:, 2]
    z_min, z_max = z.min(), z.max()
    z_norm = (z - z_min) / (z_max - z_min + 1e-6)

    colors = np.zeros((len(points), 3), dtype=np.float32)
    # low = purple-ish, high = yellow
    colors[:, 0] = z_norm
    colors[:, 1] = 1.0 - z_norm
    colors[:, 2] = 0.5
    return colors


def visualize_frame(points, detections, threshold=0.3, z_offset=0.0):
    geometries = []

    # ── Point cloud ──────────────────────────────────────────────
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points[:, :3])
    pcd.colors = o3d.utility.Vector3dVector(colorize_pointcloud(points))
    geometries.append(pcd)

    # ── Detections ───────────────────────────────────────────────
    boxes   = detections['boxes']
    scores  = detections['scores']
    classes = detections['classes']

    num_drawn = 0
    class_counts = {0: 0, 1: 0, 2: 0}

    for i in range(len(scores)):
        if scores[i] < threshold:
            continue

        box = boxes[i].copy()
        box[2] += z_offset          # apply z correction if needed

        cls   = int(classes[i])
        color = CLASS_COLORS.get(cls, [1.0, 1.0, 0.0])

        corners  = box_to_corners(box)
        lineset  = create_box_lineset(corners, color)
        geometries.append(lineset)
        num_drawn += 1
        class_counts[cls] = class_counts.get(cls, 0) + 1

    print(f"\n  Points       : {len(points):,}")
    print(f"  Threshold    : {threshold}")
    print(f"  Detections   : {num_drawn} total")
    for cls, count in class_counts.items():
        if count > 0:
            print(f"    {CLASS_NAMES[cls]:<12}: {count}  "
                  f"({'blue' if cls==0 else 'red' if cls==1 else 'green'})")
    print()
    print("  Controls: left-drag=rotate  scroll=zoom  shift+drag=pan  Q=close")

    # ── Coordinate frame ─────────────────────────────────────────
    geometries.append(
        o3d.geometry.TriangleMesh.create_coordinate_frame(size=3.0)
    )

    o3d.visualization.draw_geometries(
        geometries,
        window_name="CenterPoint — Waymo Detections",
        width=1600,
        height=900,
    )


def main():
    parser = argparse.ArgumentParser(description="Visualize CenterPoint detections on Waymo val set")
    parser.add_argument('--detections', default='results/val_detections/detections.pkl',
                        help='Path to detections.pkl')
    parser.add_argument('--lidar_dir',  default='data/Waymo/val_pkls',
                        help='Directory with per-frame lidar pkl files')
    parser.add_argument('--threshold',  default=0.3, type=float,
                        help='Score threshold for showing boxes')
    parser.add_argument('--frame',      default=None, type=str,
                        help='Specific frame to show, e.g. seq_0_frame_0 or seq_0_frame_0.pkl')
    parser.add_argument('--all',        action='store_true',
                        help='Loop through all frames interactively')
    parser.add_argument('--z_offset',   default=0.0, type=float,
                        help='Manual Z offset to apply to box centers (e.g. -1.0 to shift down)')
    parser.add_argument('--start',      default=0, type=int,
                        help='Start from this frame index when using --all')
    args = parser.parse_args()

    print("Loading detections...")
    with open(args.detections, 'rb') as f:
        pred_dicts = pickle.load(f)

    frame_names = sorted(pred_dicts.keys())
    print(f"Loaded {len(frame_names)} frames from {args.detections}")

    if args.frame is not None:
        key = args.frame if args.frame.endswith('.pkl') else args.frame + '.pkl'
        if key not in pred_dicts:
            print(f"Frame '{key}' not found. Available example: {frame_names[0]}")
            return
        frame_names = [key]
    elif not args.all:
        frame_names = [frame_names[args.start]]
    else:
        frame_names = frame_names[args.start:]

    for idx, frame_name in enumerate(frame_names):
        lidar_path = os.path.join(args.lidar_dir, frame_name)
        if not os.path.exists(lidar_path):
            print(f"Lidar file not found: {lidar_path}, skipping")
            continue

        points     = pickle.load(open(lidar_path, 'rb'))['points']
        detections = pred_dicts[frame_name]

        print(f"\n[{idx+1}/{len(frame_names)}] {frame_name}")
        visualize_frame(points, detections,
                        threshold=args.threshold,
                        z_offset=args.z_offset)

        if args.all:
            ans = input("  [Enter]=next  [q]=quit  [frame name]=jump: ").strip().lower()
            if ans == 'q':
                break
            elif ans != '':
                # jump to named frame
                jump = ans if ans.endswith('.pkl') else ans + '.pkl'
                if jump in pred_dicts:
                    frame_names = [jump] + list(frame_names[idx+1:])
                else:
                    print(f"  Frame '{jump}' not found, continuing normally")


if __name__ == '__main__':
    main()