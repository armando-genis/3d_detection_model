import torch
print(torch.cuda.device_count())   # should print 2
print(torch.cuda.get_device_name(0))  # RTX 4000 Ada
print(torch.cuda.get_device_name(1))  # RTX 3090

# Use the 3090 for training
device = torch.device("cuda:1")