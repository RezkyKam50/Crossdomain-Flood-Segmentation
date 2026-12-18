import sys
import torch

print("Python version:", sys.version)
print("Python version info:", sys.version_info)
print("CUDA available:", torch.cuda.is_available())
print("CUDA version:", torch.version.cuda)
print("PyTorch version:", torch.__version__)
 