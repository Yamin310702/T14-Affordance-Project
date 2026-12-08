"""Consistent float32 CUDA policy for subprocesses in the reproduction workspace only."""
# Python auto-loads this file only when this tools directory is explicitly on PYTHONPATH.
import torch
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
