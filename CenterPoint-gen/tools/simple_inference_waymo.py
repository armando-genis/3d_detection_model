from det3d.torchie.trainer import load_checkpoint
from det3d.models import build_detector
from det3d.torchie import Config
from spconv.pytorch.utils import PointToVoxel
from tqdm import tqdm
import numpy as np
import pickle
import torch
import os

voxel_generator = None
model = None
device = None
grid_size_xyz = None

def initialize_model(args):
    global model, voxel_generator, device, grid_size_xyz
    cfg = Config.fromfile(args.config)
    model = build_detector(cfg.model, train_cfg=None, test_cfg=cfg.test_cfg)
    if args.checkpoint is not None:
        load_checkpoint(model, args.checkpoint, map_location="cpu")
    if args.fp16:
        model = model.half()
    model = model.cuda()
    model.eval()

    device = torch.device("cuda")

    vc = cfg.voxel_generator
    voxel_generator = PointToVoxel(
        vsize_xyz=vc.voxel_size,
        coors_range_xyz=vc.range,
        num_point_features=5,
        max_num_voxels=vc.max_voxel_num[1],
        max_num_points_per_voxel=vc.max_points_in_voxel,
        device=device,
    )
    grid_size_xyz = list(reversed(voxel_generator.grid_size))
    return model

def run_model(points, fp16=False):
    points_th = torch.tensor(points, dtype=torch.float32, device=device)
    voxels, coords, num_pts = voxel_generator(points_th)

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
        shape=[grid_size_xyz],
        points=[points_th],
    )

    with torch.no_grad():
        outputs = model(inputs, return_loss=False)[0]

    return {
        'boxes':   outputs['box3d_lidar'].cpu().numpy(),
        'scores':  outputs['scores'].cpu().numpy(),
        'classes': outputs['label_preds'].cpu().numpy(),
    }

def process_example(points, fp16=False):
    output = run_model(points, fp16)
    assert set(output.keys()) == {'boxes', 'scores', 'classes'}
    return output

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="CenterPoint Waymo Inference")
    parser.add_argument("config")
    parser.add_argument("--checkpoint", default=None, type=str)
    parser.add_argument('--input_data_dir', type=str, required=True)
    parser.add_argument('--output_dir',     type=str, required=True)
    parser.add_argument('--fp16',           action='store_true')
    parser.add_argument('--threshold',      default=0.5)
    parser.add_argument('--num_frame',      default=-1, type=int)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    model = initialize_model(args)

    pred_dicts = {}
    counter = 0
    for frame_name in tqdm(sorted(os.listdir(args.input_data_dir))):
        if counter == args.num_frame:
            break
        counter += 1

        pc_path = os.path.join(args.input_data_dir, frame_name)
        points  = pickle.load(open(pc_path, 'rb'))['points']
        detections = process_example(points, args.fp16)
        pred_dicts[frame_name] = detections

    with open(os.path.join(args.output_dir, 'detections.pkl'), 'wb') as f:
        pickle.dump(pred_dicts, f)

    print(f"Done. Saved {len(pred_dicts)} frames to {args.output_dir}/detections.pkl")
