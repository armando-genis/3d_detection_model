# import torchvision
# from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
# import torch

# m = efficientnet_b0(weights=None)
# x = torch.zeros(1, 3, 384, 1280)  # typical KITTI input size
# for i, block in enumerate(m.features):
#     x = block(x)
#     print(f"block {i}: {x.shape}")

# from torchvision.models import efficientnet_b1
# import torch

# m = efficientnet_b1(weights=None)
# x = torch.zeros(1, 3, 384, 1280)
# for i, block in enumerate(m.features):
#     x = block(x)
#     print(f"block {i}: {x.shape}")

from torchvision.models import efficientnet_b2
import torch

m = efficientnet_b2(weights=None)
x = torch.zeros(1, 3, 384, 1280)
for i, block in enumerate(m.features):
    x = block(x)
    print(f"block {i}: {x.shape}")