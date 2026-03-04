"""
This is just to check whether the cuda and torch can work or not.
"""

import torch

print("torch:", torch.__version__)
print("cuda runtime (from wheel):", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
