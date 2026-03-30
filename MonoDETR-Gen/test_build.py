# test_build.py
import torch
import yaml
from lib.models.monodetr.monodetr import build_model
from utils.misc import NestedTensor

with open('configs/monodetr.yaml', 'r') as f:
    cfg = yaml.safe_load(f)

model = build_model(cfg['model'])
model.eval()

# Fake KITTI-sized input
tensors = torch.zeros(1, 3, 384, 1280)
mask    = torch.zeros(1, 384, 1280, dtype=torch.bool)
images  = NestedTensor(tensors, mask)

# Fake calibration matrix
calib = torch.eye(4).unsqueeze(0)

with torch.no_grad():
    out = model(images, calib)

print("Build OK!")
for k, v in out.items():
    if hasattr(v, 'shape'):
        print(f"  {k}: {v.shape}")