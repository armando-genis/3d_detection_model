import numpy as np
from mmdet3d.apis import MonoDet3DInferencer


class DirectMonoInferencer(MonoDet3DInferencer):
    """Bypasses the infos/pkl requirement by injecting matrices directly."""

    def set_calibration(self, cam2img, lidar2cam):
        self._cam2img   = cam2img
        self._lidar2cam = lidar2cam
        self._lidar2img = cam2img @ lidar2cam

    def _inputs_to_list(self, inputs, cam_type='CAM2', **kwargs):
        if not isinstance(inputs, (list, tuple)):
            inputs = [inputs]
        for inp in inputs:
            inp.pop('infos', None)  # remove if accidentally present
            inp['cam2img']   = self._cam2img
            inp['lidar2cam'] = self._lidar2cam
            inp['lidar2img'] = self._lidar2img
        return list(inputs)


class SmokeDetector:
    def __init__(self, config_path, weights_path, cam2img, lidar2cam,
                 device='cuda:0', score_thr=0.3):

        self.score_thr = score_thr
        self.cam2img   = np.array(cam2img,   dtype=np.float32)
        self.lidar2cam = np.array(lidar2cam, dtype=np.float32)
        self.lidar2img = self.cam2img @ self.lidar2cam

        self.inferencer = DirectMonoInferencer(
            model=config_path,
            weights=weights_path,
            device=device
        )
        self.inferencer.set_calibration(self.cam2img, self.lidar2cam)

    def detect(self, image: np.ndarray) -> list:
        inputs = [{'img': image}]

        results = self.inferencer(
            inputs,
            pred_score_thr=self.score_thr,
            return_datasamples=True,
            no_save_vis=True,
            no_save_pred=True,
        )

        detections = []
        for pred in results['predictions']:
            instances = pred.pred_instances_3d
            for i in range(len(instances.scores_3d)):
                score = float(instances.scores_3d[i].cpu())
                if score < self.score_thr:
                    continue
                bbox_tensor = instances.bboxes_3d[i].tensor.cpu().numpy().flatten()
                assert len(bbox_tensor) == 7, f"Unexpected bbox shape: {bbox_tensor.shape}"
                detections.append({
                    'bbox_3d':    bbox_tensor.tolist(),
                    'score':      score,
                    'label':      int(instances.labels_3d[i].cpu()),
                    'label_name': self.inferencer.model.dataset_meta['classes'][
                                      int(instances.labels_3d[i].cpu())],
                })
        return detections