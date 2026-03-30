import cv2
import numpy as np
import argparse
import time
from pathlib import Path

import mmcv
from mmdet3d.visualization import Det3DLocalVisualizer
from mmdet3d.structures import CameraInstance3DBoxes
from mmengine.structures import InstanceData
from mmdet3d.structures import Det3DDataSample
import torch

from smoke_detector import SmokeDetector

# ── Calibration ──────────────────────────────────────────────────────────────

R = np.array([
    [-0.0120859456, -0.999645063,   0.0237423075],
    [-0.2245196337, -0.020424792,  -0.9742554684],
    [ 0.9743946725, -0.0171054085, -0.2241931211]
])
t = np.array([0.0031754098, -0.0430357056, -0.0705291538])

LIDAR2CAM = np.eye(4)
LIDAR2CAM[:3, :3] = R
LIDAR2CAM[:3,  3] = t

CAM2IMG = np.array([
    [1012.0130650250421,    0.0,             982.5106701441163,  0.0],
    [   0.0,            1012.7601360669327,  527.664866512805,   0.0],
    [   0.0,               0.0,               1.0,              0.0],
    [   0.0,               0.0,               0.0,              1.0]
])

CLASSES = ['Car', 'Pedestrian', 'Cyclist']

# ── Visualizer setup ──────────────────────────────────────────────────────────

def make_visualizer():
    visualizer = Det3DLocalVisualizer()
    visualizer.dataset_meta = {'classes': CLASSES, 'palette': None}
    return visualizer

VISUALIZER = make_visualizer()


def draw_detections(frame: np.ndarray, detections: list) -> np.ndarray:
    if not detections:
        return frame

    bboxes = np.array([d['bbox_3d'] for d in detections], dtype=np.float32)
    scores = np.array([d['score']   for d in detections], dtype=np.float32)
    labels = np.array([d['label']   for d in detections], dtype=np.int64)

    pred_instances = InstanceData()
    pred_instances.bboxes_3d = CameraInstance3DBoxes(
        torch.tensor(bboxes), box_dim=7, origin=(0.5, 1.0, 0.5)
    )
    pred_instances.scores_3d = torch.tensor(scores)
    pred_instances.labels_3d = torch.tensor(labels)

    data_sample = Det3DDataSample()
    data_sample.pred_instances_3d = pred_instances

    # Pass cam2img via metainfo so the visualizer can project boxes
    data_sample.set_metainfo({
        'cam2img': CAM2IMG[:3, :3].tolist(),
        'lidar2cam': LIDAR2CAM[:3, :].tolist(),
    })

    img_rgb = frame[:, :, ::-1].copy()

    VISUALIZER.set_image(img_rgb)
    VISUALIZER.add_datasample(
        name='frame',
        data_input={'img': img_rgb},
        data_sample=data_sample,
        draw_gt=False,
        draw_pred=True,
        show=False,
        pred_score_thr=0.0,
        vis_task='mono_det',
    )
    result = VISUALIZER.get_image()
    return result[:, :, ::-1].copy()


def draw_hud(frame: np.ndarray, fps: float, frame_idx: int,
             total: int, n_det: int) -> np.ndarray:
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 36), (20, 20, 20), -1)
    cv2.putText(frame, f'FPS: {fps:5.1f}',          ( 10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 230, 0),     1, cv2.LINE_AA)
    cv2.putText(frame, f'Frame: {frame_idx}/{total}',(150, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, f'Det: {n_det}',              (370, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255),   1, cv2.LINE_AA)
    return frame


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='SMOKE mono3D video inference')
    parser.add_argument('video')
    parser.add_argument('config')
    parser.add_argument('weights')
    parser.add_argument('--out',       default=None)
    parser.add_argument('--device',    default='cuda:0')
    parser.add_argument('--score-thr', type=float, default=0.3)
    parser.add_argument('--no-show',   action='store_true')
    parser.add_argument('--skip',      type=int, default=1)
    args = parser.parse_args()

    print('Loading SMOKE model...')
    detector = SmokeDetector(
        config_path  = args.config,
        weights_path = args.weights,
        cam2img      = CAM2IMG,
        lidar2cam    = LIDAR2CAM,
        device       = args.device,
        score_thr    = args.score_thr,
    )
    print('Model ready.\n')

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open video: {args.video}')

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_in       = cap.get(cv2.CAP_PROP_FPS)
    width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f'Video: {width}x{height} @ {fps_in:.1f} fps  |  {total_frames} frames')

    writer = None
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*'mp4v'),
                                 fps_in, (width, height))
        print(f'Saving to: {args.out}')

    frame_idx   = 0
    fps_display = 0.0
    last_dets   = []
    t_start     = time.perf_counter()
    print('\nRunning — press Q to quit.\n')

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        if frame_idx % args.skip == 0:
            t0 = time.perf_counter()
            last_dets   = detector.detect(frame)
            fps_display = 1.0 / (time.perf_counter() - t0 + 1e-9)

        vis = draw_detections(frame, last_dets)
        vis = draw_hud(vis, fps_display, frame_idx, total_frames, len(last_dets))

        if writer:
            writer.write(vis)

        if not args.no_show:
            cv2.imshow('SMOKE Mono3D', vis)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    elapsed = time.perf_counter() - t_start
    print(f'\nDone. {frame_idx} frames in {elapsed:.1f}s ({frame_idx/elapsed:.1f} fps avg)')

    cap.release()
    if writer:
        writer.release()
    if not args.no_show:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()