"""
Extract .bin point cloud files from a Waymo .tfrecord sequence.

Each frame is saved as a float32 .bin file with shape [N, 5]:
    x, y, z, intensity (tanh-normalized), elongation

Usage:
    # Single tfrecord
    python extract_bins_from_waymo.py \
        --record path/to/segment.tfrecord \
        --output_dir output/bins/

    # All tfrecords in a folder
    python extract_bins_from_waymo.py \
        --record "data/Waymo/tfrecord_validation/*.tfrecord" \
        --output_dir output/bins/

Output structure:
    output/bins/
        seq_0_frame_0.bin
        seq_0_frame_1.bin
        seq_0_frame_2.bin
        ...
        seq_1_frame_0.bin
        ...
"""

import os
import sys
import glob
import argparse
import numpy as np

# ── Add CenterPoint to path so we can use waymo_decoder ───────────────────────
CENTERPOINT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
WAYMO_DATASET_PATH = os.path.join(CENTERPOINT_ROOT, 'det3d', 'datasets', 'waymo')
sys.path.insert(0, WAYMO_DATASET_PATH)
sys.path.insert(0, CENTERPOINT_ROOT)

import waymo_decoder
import tensorflow.compat.v2 as tf
from waymo_open_dataset import dataset_pb2
tf.enable_v2_behavior()

# Suppress TF warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'


def parse_args():
    parser = argparse.ArgumentParser(description="Extract .bin files from Waymo tfrecord")
    parser.add_argument(
        "--record", required=True,
        help="Path to .tfrecord file or glob pattern e.g. 'data/*.tfrecord'"
    )
    parser.add_argument(
        "--output_dir", required=True,
        help="Directory to save .bin files"
    )
    parser.add_argument(
        "--normalize_intensity", action="store_true", default=True,
        help="Apply tanh normalization to intensity (default: True, matches training)"
    )
    parser.add_argument(
        "--max_frames", type=int, default=-1,
        help="Max frames to extract per sequence (-1 = all)"
    )
    return parser.parse_args()


def read_single_waymo(obj, normalize_intensity=True):
    """
    Convert decoded waymo frame dict to [N, 5] float32 numpy array.
    Columns: x, y, z, intensity, elongation
    Matches exactly what CenterPoint uses during training.
    """
    points_xyz     = obj["lidars"]["points_xyz"]      # [N, 3]
    points_feature = obj["lidars"]["points_feature"]  # [N, 2] intensity, elongation

    if normalize_intensity:
        points_feature[:, 0] = np.tanh(points_feature[:, 0])

    points = np.concatenate([points_xyz, points_feature], axis=-1)  # [N, 5]
    return points.astype(np.float32)


def extract_sequence(tfrecord_path, output_dir, seq_idx,
                     normalize_intensity=True, max_frames=-1):
    """Extract all frames from one tfrecord into .bin files."""
    dataset = tf.data.TFRecordDataset(tfrecord_path, compression_type='')

    seq_name = os.path.splitext(os.path.basename(tfrecord_path))[0]
    print(f"\n[Seq {seq_idx}] {seq_name}")

    frame_count = 0
    saved_files = []

    for frame_id, data in enumerate(dataset):
        if max_frames > 0 and frame_id >= max_frames:
            break

        # Decode frame
        frame = dataset_pb2.Frame()
        frame.ParseFromString(bytearray(data.numpy()))
        decoded_frame = waymo_decoder.decode_frame(frame, frame_id)

        # Convert to [N, 5] float32
        points = read_single_waymo(decoded_frame, normalize_intensity)

        # Save as .bin
        bin_filename = f"seq_{seq_idx:04d}_frame_{frame_id:04d}.bin"
        bin_path = os.path.join(output_dir, bin_filename)
        points.tofile(bin_path)

        frame_count += 1
        saved_files.append(bin_path)

        if frame_id % 50 == 0:
            print(f"  Frame {frame_id:4d} → {bin_filename}  ({points.shape[0]} points)")

    print(f"  ✅ Saved {frame_count} frames")
    return saved_files


def main():
    args = parse_args()

    # ── Find all tfrecord files ────────────────────────────────────────────────
    record_paths = sorted(glob.glob(args.record))
    if len(record_paths) == 0:
        print(f"❌ No tfrecord files found matching: {args.record}")
        sys.exit(1)

    print(f"Found {len(record_paths)} tfrecord file(s)")

    # ── Create output directory ───────────────────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Output directory: {args.output_dir}")

    # ── Process each sequence ─────────────────────────────────────────────────
    all_files = []
    for seq_idx, record_path in enumerate(record_paths):
        files = extract_sequence(
            tfrecord_path=record_path,
            output_dir=args.output_dir,
            seq_idx=seq_idx,
            normalize_intensity=args.normalize_intensity,
            max_frames=args.max_frames,
        )
        all_files.extend(files)

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"DONE")
    print(f"{'='*60}")
    print(f"  Sequences processed : {len(record_paths)}")
    print(f"  Total .bin files    : {len(all_files)}")
    print(f"  Output directory    : {args.output_dir}")
    print(f"\nPoint cloud format: float32 [N, 5]")
    print(f"  Columns: x, y, z, intensity, elongation")
    print(f"\nTo run inference on extracted bins:")
    print(f"  python tools/inference_bin.py \\")
    print(f"      --config configs/waymo/voxelnet/waymo_centerpoint_voxelnet_3x.py \\")
    print(f"      --checkpoint work_dirs/waymo_centerpoint_voxelnet_3x/latest.pth \\")
    print(f"      --bin_path {all_files[0] if all_files else '<bin_file>'} \\")
    print(f"      --threshold 0.3")


if __name__ == '__main__':
    main()