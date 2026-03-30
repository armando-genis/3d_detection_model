# multiview-lane-fusion
```bash
███╗ ███╗██╗ ██╗██╗ ████████╗██╗██╗ ██╗██╗███████╗██╗ ██╗
████╗ ████║██║ ██║██║ ╚══██╔══╝██║██║ ██║██║██╔════╝██║ ██║
██╔████╔██║██║ ██║██║ ██║ ██║██║ ██║██║█████╗ ██║ ██║
██║╚██╔╝██║██║ ██║██║ ██║ ██║╚██╗ ██╔╝██║██╔══╝ ██║ █ ██║
██║ ╚═╝ ██║╚██████╔╝███████╗██║ ██║ ╚████╔╝ ██║███████╗╚██╗ ██╔╝
╚═╝ ╚═╝ ╚═════╝ ╚══════╝╚═╝ ╚═╝ ╚═══╝ ╚═╝╚══════╝ ╚═╝ ╚═╝
```
```bash
██╗ █████╗ ███╗ ██╗███████╗
██║ ██╔══██╗████╗ ██║██╔════╝
██║ ███████║██╔██╗ ██║█████╗
██║ ██╔══██║██║╚██╗██║██╔══╝
███████╗██║ ██║██║ ╚████║███████╗
╚══════╝╚═╝ ╚═╝╚═╝ ╚═══╝╚══════╝
```


Multi-view Lane Fusion Library — lane detection and fusion across multiple camera views.

## Prerequisites

- **Python 3.10**
- **uv** (recommended) — [Astral’s uv](https://docs.astral.sh/uv/) for fast, reproducible installs
- **CUDA 12.1** (optional, for GPU) — install steps below use CUDA 12.1 builds

## Installation

### 1. Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Add uv to your PATH and reload your shell:

```bash
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc
uv --version
```

### 2. Create and activate a virtual environment

```bash
uv venv .venv-det --python 3.10
source .venv-det/bin/activate
```

On Windows (PowerShell): `.venv\Scripts\activate`

### 3. Install dependencies (CUDA 12.1 / GPU)

For GPU support with CUDA 12.1, install in this order:

```bash
uv pip uninstall numpy -y
uv pip install numpy==1.26.4

uv pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 \
  --index-url https://download.pytorch.org/whl/cu121

uv pip install mmcv==2.1.0 \
  -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html

uv pip install mmdet==3.2.0

uv pip install scikit-learn


```

**CPU-only or after syncing from lockfile:** from the project root run:

```bash
uv sync





python smoke_video.py cam0.mp4 \
  mmdetection3d/configs/smoke/smoke_dla34_dlaneck_gn-all_4xb8-6x_kitti-mono3d.py \
  mmdetection3d/configs/smoke/smoke_dla34_pytorch_dlaneck_gn-all_8x4_6x_kitti-mono3d_20210929_015553-d46d9bb0.pth \
  --out smoke_results/output.mp4 \
  --skip 2 \
  --score-thr 0.25

```

### 4. Verify the installation

Basic stack check:

```bash
python - << 'EOF'
import torch
print("Torch:", torch.__version__)
EOF
```

Full stack (including MMEngine and MMDet):

```bash
python - << 'EOF'
import torch, mmcv, mmengine, mmdet
print("Torch:", torch.__version__)
print("MMCV:", mmcv.__version__)
print("MMEngine:", mmengine.__version__)
print("MMDet:", mmdet.__version__)
EOF
```

## Clean up

To remove the environment and uv cache and start over:

```bash
deactivate
rm -rf .venv
uv cache clean
```


```bash

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python train_segformer.py --data_dir ./data --output_dir ./output --batch_size 2

python inference_segformer.py --model_dir ./output/best_model --input camera2.mp4

# Default is now 255, so just running normally gives you 0/255 masks:
python inference_segformer.py --model_dir ./output/best_model --input ./my_images/

# To get 0/1 instead (for direct retraining without any remapping):
python inference_segformer.py --model_dir ./output/best_model --input ./my_images/ --mask_values 1

```


center point 
```bash

sudo apt-get install libboost-all-dev
# If torch is missing in the venv:
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

uv pip install spconv-cu121

uv pip install waymo-open-dataset-tf-2-11-0

uv pip install "numpy>=1.22,<1.24" 

uv pip install "numba==0.56.4"

python -c "
import torch
import spconv
import numpy as np
import numba
from det3d.ops.iou3d_nms import iou3d_nms_utils

print('torch:', torch.__version__)
print('spconv:', spconv.__version__)
print('numpy:', np.__version__)
print('numba:', numba.__version__)
print('iou3d_nms: OK')
"

# torch: 2.5.1+cu121
# spconv: 2.3.8
# numpy: 1.23.5
# numba: 0.56.4
# iou3d_nms: OK

cd /home/genis/Desktop/3d_detection_model/CenterPoint/det3d/ops/iou3d_nms
python setup.py build_ext --inplace

# because waymo keep outside centerpoint folder the center make the link
cd /home/genis/Desktop/3d_detection_model/CenterPoint
mkdir -p data && cd data
ln -s /home/genis/Desktop/3d_detection_model/waymo Waymo
cd ..

mv /home/genis/Desktop/3d_detection_model/waymo/training \
   /home/genis/Desktop/3d_detection_model/waymo/tfrecord_training

mv /home/genis/Desktop/3d_detection_model/waymo/validation \
   /home/genis/Desktop/3d_detection_model/waymo/tfrecord_validation

mv /home/genis/Desktop/3d_detection_model/waymo/testing \
   /home/genis/Desktop/3d_detection_model/waymo/tfrecord_testing


CUDA_VISIBLE_DEVICES=-1 python det3d/datasets/waymo/waymo_converter.py \
    --record_path "/home/genis/Desktop/3d_detection_model/waymo/tfrecord_training/*.tfrecord" \
    --root_path "/home/genis/Desktop/3d_detection_model/waymo/train/"

CUDA_VISIBLE_DEVICES=-1 python det3d/datasets/waymo/waymo_converter.py \
    --record_path "/home/genis/Desktop/3d_detection_model/waymo/tfrecord_validation/*.tfrecord" \
    --root_path "/home/genis/Desktop/3d_detection_model/waymo/val/"

CUDA_VISIBLE_DEVICES=-1 python det3d/datasets/waymo/waymo_converter.py \
    --record_path "/home/genis/Desktop/3d_detection_model/waymo/tfrecord_testing/*.tfrecord" \
    --root_path "/home/genis/Desktop/3d_detection_model/waymo/test/"


cd /home/genis/Desktop/3d_detection_model/CenterPoint

# Train infos
python tools/create_data.py waymo_data_prep \
    --root_path=data/Waymo \
    --split train \
    --nsweeps=1

# Val infos
python tools/create_data.py waymo_data_prep \
    --root_path=data/Waymo \
    --split val \
    --nsweeps=1

# Test infos
python tools/create_data.py waymo_data_prep \
    --root_path=data/Waymo \
    --split test \
    --nsweeps=1

```

configs are actually available:
```bash
find /home/genis/Desktop/3d_detection_model/CenterPoint/configs/waymo -name "*.py" | sort
```

Found it — samples_per_gpu=4 and workers_per_gpu=8. Reduce both to save memory:
```bash
sed -i 's/samples_per_gpu=4/samples_per_gpu=2/' \
    /home/genis/Desktop/3d_detection_model/CenterPoint/configs/waymo/pp/waymo_centerpoint_pp_two_pfn_stride1_3x.py

sed -i 's/workers_per_gpu=8/workers_per_gpu=4/' \
    /home/genis/Desktop/3d_detection_model/CenterPoint/configs/waymo/pp/waymo_centerpoint_pp_two_pfn_stride1_3x.py
```

Also also reduce nms_pre_max_size to save more memory:
```bash
sed -i 's/nms_pre_max_size=4096/nms_pre_max_size=1024/' \
    /home/genis/Desktop/3d_detection_model/CenterPoint/configs/waymo/pp/waymo_centerpoint_pp_two_pfn_stride1_3x.py


# for 3x
# Reduce batch size and workers
sed -i 's/samples_per_gpu=4/samples_per_gpu=2/' \
    /home/genis/Desktop/3d_detection_model/CenterPoint/configs/waymo/voxelnet/waymo_centerpoint_voxelnet_3x.py

sed -i 's/workers_per_gpu=8/workers_per_gpu=4/' \
    /home/genis/Desktop/3d_detection_model/CenterPoint/configs/waymo/voxelnet/waymo_centerpoint_voxelnet_3x.py

# Reduce NMS size
sed -i 's/nms_pre_max_size=4096/nms_pre_max_size=1024/' \
    /home/genis/Desktop/3d_detection_model/CenterPoint/configs/waymo/voxelnet/waymo_centerpoint_voxelnet_3x.py
```



train:
```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python ./tools/train.py \
    configs/waymo/pp/waymo_centerpoint_pp_two_pfn_stride1_3x.py \
    --local_rank 0

# for 3x

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python ./tools/train.py \
    configs/waymo/voxelnet/waymo_centerpoint_voxelnet_3x.py \
    --local_rank 0
```



Evaluate the model:
```bash
cd /home/genis/Desktop/3d_detection_model/CenterPoint

python ./tools/dist_test.py \
    configs/waymo/pp/waymo_centerpoint_pp_two_pfn_stride1_3x.py \
    --work_dir work_dirs/waymo_centerpoint_pp_two_pfn_stride1_3x \
    --checkpoint work_dirs/waymo_centerpoint_pp_two_pfn_stride1_3x/latest.pth \
    --speed_test

# for 3x
python ./tools/dist_test.py \
    configs/waymo/voxelnet/waymo_centerpoint_voxelnet_3x.py \
    --work_dir work_dirs/waymo_centerpoint_voxelnet_3x \
    --checkpoint work_dirs/waymo_centerpoint_voxelnet_3x/latest.pth \
    --speed_test
```
This will generate a my_preds.bin file and show inference speed.

Generate ground truth bin
```bash
cd /home/genis/Desktop/3d_detection_model/CenterPoint

python det3d/datasets/waymo/waymo_common.py \
    --info_path data/Waymo/infos_val_01sweeps_filter_zero_gt.pkl \
    --result_path data/Waymo/ \
    --gt



python det3d/datasets/waymo/waymo_common.py \
    --info_path data/Waymo/infos_val_01sweeps_filter_zero_gt.pkl \
    --path work_dirs/waymo_centerpoint_pp_two_pfn_stride1_3x/prediction.pkl \
    --result_path work_dirs/waymo_centerpoint_pp_two_pfn_stride1_3x/


```

run eval:
```bash
python -c "
import tensorflow as tf
tf.compat.v1.disable_eager_execution()

from waymo_open_dataset import label_pb2
from waymo_open_dataset.metrics.python import detection_metrics
from waymo_open_dataset.protos import metrics_pb2, breakdown_pb2
from waymo_open_dataset.protos.metrics_pb2 import Objects, MatcherProto
import numpy as np

config = metrics_pb2.Config()
config.box_type = label_pb2.Label.Box.Type.Value('TYPE_3D')
config.matcher_type = MatcherProto.Type.Value('TYPE_HUNGARIAN')
config.difficulties.append(metrics_pb2.Difficulty(levels=[1]))
config.difficulties.append(metrics_pb2.Difficulty(levels=[2]))
config.num_desired_score_cutoffs = 11
config.breakdown_generator_ids.append(breakdown_pb2.Breakdown.GeneratorId.Value('OBJECT_TYPE'))
config.iou_thresholds.extend([0.0, 0.7, 0.5, 0.5, 0.5])

pd_objects = Objects()
with open('work_dirs/waymo_centerpoint_pp_two_pfn_stride1_3x/detection_pred.bin', 'rb') as f:
    pd_objects.ParseFromString(f.read())

gt_objects = Objects()
with open('data/Waymo/gt_preds.bin', 'rb') as f:
    gt_objects.ParseFromString(f.read())

pd_fid, pd_bbox, pd_type, pd_score, pd_nlz = [], [], [], [], []
for o in pd_objects.objects:
    pd_fid.append(o.frame_timestamp_micros)
    b = o.object.box
    pd_bbox.append([b.center_x, b.center_y, b.center_z, b.length, b.width, b.height, b.heading])
    pd_type.append(o.object.type)
    pd_score.append(o.score)
    pd_nlz.append(o.overlap_with_nlz)

gt_fid, gt_bbox, gt_type, gt_diff = [], [], [], []
for o in gt_objects.objects:
    gt_fid.append(o.frame_timestamp_micros)
    b = o.object.box
    gt_bbox.append([b.center_x, b.center_y, b.center_z, b.length, b.width, b.height, b.heading])
    gt_type.append(o.object.type)
    gt_diff.append(o.object.detection_difficulty_level if o.object.detection_difficulty_level else 1)

print('Running evaluation with', len(pd_fid), 'preds and', len(gt_fid), 'gts...')

ph_pd_fid = tf.compat.v1.placeholder(tf.int64, shape=[None])
ph_pd_bbox = tf.compat.v1.placeholder(tf.float32, shape=[None, 7])
ph_pd_type = tf.compat.v1.placeholder(tf.uint8, shape=[None])
ph_pd_score = tf.compat.v1.placeholder(tf.float32, shape=[None])
ph_pd_nlz = tf.compat.v1.placeholder(tf.bool, shape=[None])
ph_gt_fid = tf.compat.v1.placeholder(tf.int64, shape=[None])
ph_gt_bbox = tf.compat.v1.placeholder(tf.float32, shape=[None, 7])
ph_gt_type = tf.compat.v1.placeholder(tf.uint8, shape=[None])
ph_gt_diff = tf.compat.v1.placeholder(tf.uint8, shape=[None])

metrics = detection_metrics.get_detection_metric_ops(
    config=config,
    prediction_frame_id=ph_pd_fid,
    prediction_bbox=ph_pd_bbox,
    prediction_type=ph_pd_type,
    prediction_score=ph_pd_score,
    prediction_overlap_nlz=ph_pd_nlz,
    ground_truth_frame_id=ph_gt_fid,
    ground_truth_bbox=ph_gt_bbox,
    ground_truth_type=ph_gt_type,
    ground_truth_difficulty=ph_gt_diff,
)

feed_dict = {
    ph_pd_fid: np.array(pd_fid, dtype=np.int64),
    ph_pd_bbox: np.array(pd_bbox, dtype=np.float32),
    ph_pd_type: np.array(pd_type, dtype=np.uint8),
    ph_pd_score: np.array(pd_score, dtype=np.float32),
    ph_pd_nlz: np.array(pd_nlz, dtype=bool),
    ph_gt_fid: np.array(gt_fid, dtype=np.int64),
    ph_gt_bbox: np.array(gt_bbox, dtype=np.float32),
    ph_gt_type: np.array(gt_type, dtype=np.uint8),
    ph_gt_diff: np.array(gt_diff, dtype=np.uint8),
}

with tf.compat.v1.Session() as sess:
    sess.run(tf.compat.v1.local_variables_initializer())
    update_ops = [v[1] for v in metrics.values()]
    sess.run(update_ops, feed_dict=feed_dict)
    result_ops = {k: v[0] for k, v in metrics.items()}
    results = sess.run(result_ops)
    print()
    print('='*60)
    print('EVALUATION RESULTS')
    print('='*60)
    for k, v in sorted(results.items()):
        print(f'{k}: {v:.4f}')
"



# for 3x
python -c "
import tensorflow as tf
tf.compat.v1.disable_eager_execution()
from waymo_open_dataset import label_pb2
from waymo_open_dataset.metrics.python import detection_metrics
from waymo_open_dataset.protos import metrics_pb2, breakdown_pb2
from waymo_open_dataset.protos.metrics_pb2 import Objects, MatcherProto
import numpy as np

config = metrics_pb2.Config()
config.box_type = label_pb2.Label.Box.Type.Value('TYPE_3D')
config.matcher_type = MatcherProto.Type.Value('TYPE_HUNGARIAN')
config.difficulties.append(metrics_pb2.Difficulty(levels=[1]))
config.difficulties.append(metrics_pb2.Difficulty(levels=[2]))
config.num_desired_score_cutoffs = 11
config.breakdown_generator_ids.append(breakdown_pb2.Breakdown.GeneratorId.Value('OBJECT_TYPE'))
config.iou_thresholds.extend([0.0, 0.7, 0.5, 0.5, 0.5])

pd_objects = Objects()
with open('work_dirs/waymo_centerpoint_voxelnet_3x/detection_pred.bin', 'rb') as f:
    pd_objects.ParseFromString(f.read())

gt_objects = Objects()
with open('data/Waymo/gt_preds.bin', 'rb') as f:
    gt_objects.ParseFromString(f.read())

pd_fid, pd_bbox, pd_type, pd_score, pd_nlz = [], [], [], [], []
for o in pd_objects.objects:
    pd_fid.append(o.frame_timestamp_micros)
    b = o.object.box
    pd_bbox.append([b.center_x, b.center_y, b.center_z, b.length, b.width, b.height, b.heading])
    pd_type.append(o.object.type)
    pd_score.append(o.score)
    pd_nlz.append(o.overlap_with_nlz)

gt_fid, gt_bbox, gt_type, gt_diff = [], [], [], []
for o in gt_objects.objects:
    gt_fid.append(o.frame_timestamp_micros)
    b = o.object.box
    gt_bbox.append([b.center_x, b.center_y, b.center_z, b.length, b.width, b.height, b.heading])
    gt_type.append(o.object.type)
    gt_diff.append(o.object.detection_difficulty_level if o.object.detection_difficulty_level else 1)

print('Running evaluation with', len(pd_fid), 'preds and', len(gt_fid), 'gts...')

ph_pd_fid = tf.compat.v1.placeholder(tf.int64, shape=[None])
ph_pd_bbox = tf.compat.v1.placeholder(tf.float32, shape=[None, 7])
ph_pd_type = tf.compat.v1.placeholder(tf.uint8, shape=[None])
ph_pd_score = tf.compat.v1.placeholder(tf.float32, shape=[None])
ph_pd_nlz = tf.compat.v1.placeholder(tf.bool, shape=[None])
ph_gt_fid = tf.compat.v1.placeholder(tf.int64, shape=[None])
ph_gt_bbox = tf.compat.v1.placeholder(tf.float32, shape=[None, 7])
ph_gt_type = tf.compat.v1.placeholder(tf.uint8, shape=[None])
ph_gt_diff = tf.compat.v1.placeholder(tf.uint8, shape=[None])

metrics = detection_metrics.get_detection_metric_ops(
    config=config,
    prediction_frame_id=ph_pd_fid,
    prediction_bbox=ph_pd_bbox,
    prediction_type=ph_pd_type,
    prediction_score=ph_pd_score,
    prediction_overlap_nlz=ph_pd_nlz,
    ground_truth_frame_id=ph_gt_fid,
    ground_truth_bbox=ph_gt_bbox,
    ground_truth_type=ph_gt_type,
    ground_truth_difficulty=ph_gt_diff,
)

feed_dict = {
    ph_pd_fid: np.array(pd_fid, dtype=np.int64),
    ph_pd_bbox: np.array(pd_bbox, dtype=np.float32),
    ph_pd_type: np.array(pd_type, dtype=np.uint8),
    print(f'{k}: {v:.4f}').items()): 3x').items()}))
"       


```

Generate bins
```bash
CUDA_VISIBLE_DEVICES=-1 python tools/extract_bins_from_waymo.py \
    --record "data/Waymo/tfrecord_validation/segment-11387395026864348975_3820_000_3840_000_with_camera_labels.tfrecord" \
    --output_dir output/bins_2/

python tools/inference_bin.py \
    --config configs/waymo/voxelnet/waymo_centerpoint_voxelnet_3x.py \
    --checkpoint work_dirs/waymo_centerpoint_voxelnet_3x/latest.pth \
    --bin_path output/bins_2/seq_0000_frame_0000.bin \
    --threshold 0.3

python tools/inference_bin.py \
    --config configs/waymo/voxelnet/waymo_centerpoint_voxelnet_3x.py \
    --checkpoint work_dirs/waymo_centerpoint_voxelnet_3x/latest.pth \
    --bin_path output/bins/seq_0000_frame_0000.bin \
    --threshold 0.3


python tools/visualize_detections.py \
    --config configs/waymo/voxelnet/waymo_centerpoint_voxelnet_3x.py \
    --checkpoint work_dirs/waymo_centerpoint_voxelnet_3x/latest.pth \
    --bin_path output/bins_2/seq_0000_frame_0000.bin \
    --threshold 0.5

python tools/visualize_detections.py \
    --config configs/waymo/voxelnet/waymo_centerpoint_voxelnet_3x.py \
    --checkpoint work_dirs/waymo_centerpoint_voxelnet_3x/latest.pth \
    --bin_path output/tec_bins/00000.bin \
    --threshold 0.5


python tools/play_sequence.py \
    --config configs/waymo/voxelnet/waymo_centerpoint_voxelnet_3x.py \
    --checkpoint work_dirs/waymo_centerpoint_voxelnet_3x/latest.pth \
    --bin_dir output/bins/ \
    --threshold 0.7 \
    --fps 5


# create the waymo val pks
python -c "
import pickle, numpy as np, os
from tqdm import tqdm

infos_path = 'data/Waymo/infos_val_01sweeps_filter_zero_gt.pkl'
output_dir = 'data/Waymo/val_pkls'
os.makedirs(output_dir, exist_ok=True)

with open(infos_path, 'rb') as f:
    infos = pickle.load(f)

print(f'Total val frames: {len(infos)}')

for i, info in enumerate(tqdm(infos)):
    lidar_path = info.get('path', info.get('lidar_path', None))
    if lidar_path is None:
        raise KeyError(f'No path key found. Keys: {info.keys()}')

    # Use path as-is since it already contains data/Waymo/
    full_path = lidar_path if os.path.isabs(lidar_path) else lidar_path

    raw = pickle.load(open(full_path, 'rb'))
    xyz   = raw['lidars']['points_xyz']      # (N, 3)
    feats = raw['lidars']['points_feature']  # (N, 2)
    points = np.concatenate([xyz, feats], axis=1)  # (N, 5)

    frame_name = os.path.splitext(os.path.basename(full_path))[0]
    with open(os.path.join(output_dir, f'{frame_name}.pkl'), 'wb') as f:
        pickle.dump({'points': points}, f)

print('Done!')
"


# See all sequences and their frame counts
python tools/inference_and_visualize_waymo.py \
    configs/waymo/voxelnet/waymo_centerpoint_voxelnet_3x.py \
    --checkpoint work_dirs/waymo_centerpoint_voxelnet_3x/latest.pth \
    --input_data_dir data/Waymo/val_pkls \
    --list_seqs

# Play sequence 0 as video (all frames in correct order)
python tools/inference_and_visualize_waymo.py \
    configs/waymo/voxelnet/waymo_centerpoint_voxelnet_3x.py \
    --checkpoint work_dirs/waymo_centerpoint_voxelnet_3x/latest.pth \
    --input_data_dir data/Waymo/val_pkls \
    --threshold 0.3 --video --fps 5 --seq 0

# Step through sequence 3
python tools/inference_and_visualize_waymo.py \
    configs/waymo/voxelnet/waymo_centerpoint_voxelnet_3x.py \
    --checkpoint work_dirs/waymo_centerpoint_voxelnet_3x/latest.pth \
    --input_data_dir data/Waymo/val_pkls \
    --threshold 0.3 --seq 3

```