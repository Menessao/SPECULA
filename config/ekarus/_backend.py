"""Compute backend: the ONLY place where the device is chosen.

PyTorch is required (autograd in the optimiser). It runs on the GPU when one is available and on
the CPU otherwise (this is the "numpy fallback": same code, torch CPU tensors).
  DEV    device for the bulk float32/complex64 work (line integrals, pyramid, optimiser grids)
  DEV64  device for the float64 linear algebra of the bounds (Wilson). Turing GPUs have slow fp64,
         so set AO_DEV64=cpu to use the (many-core) CPU instead.
Environment overrides: AO_DEVICE (e.g. 'cuda:1', 'cpu'), AO_DEV64.
"""
import os
import numpy as np
import torch

_gpu = torch.cuda.is_available()
DEV = torch.device(os.environ.get('AO_DEVICE', 'cuda:0' if _gpu else 'cpu'))
DEV64 = torch.device(os.environ.get('AO_DEV64', str(DEV)))
F32, C64, F64, C128 = torch.float32, torch.complex64, torch.float64, torch.complex128
if _gpu:   # MAGMA's batched complex128 LU fails (illegal memory access) at K ~ 375, N ~ 1000
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        torch.backends.cuda.preferred_linalg_library('cusolver')


def set_device(dev=None, dev64=None):
    global DEV, DEV64
    if dev is not None:
        DEV = torch.device(dev)
    if dev64 is not None:
        DEV64 = torch.device(dev64)


def t(x, dtype=None, dev=None):
    """numpy / scalar / tensor -> tensor on DEV (or dev)."""
    if isinstance(x, torch.Tensor):
        return x.to(device=dev or DEV, dtype=dtype or x.dtype)
    x = np.asarray(x)
    if dtype is None:
        dtype = {np.dtype('float32'): F32, np.dtype('complex64'): C64,
                 np.dtype('complex128'): C128, np.dtype('bool'): torch.bool}.get(x.dtype, F64)
        if np.issubdtype(x.dtype, np.integer):
            dtype = torch.int64
    return torch.as_tensor(x, dtype=dtype, device=dev or DEV)


def n(x):
    """tensor -> numpy."""
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def sync():
    if DEV.type == 'cuda':
        torch.cuda.synchronize(DEV)


def peak_mem_gb(reset=False):
    if DEV.type != 'cuda' or not torch.cuda.is_initialized():
        return 0.0
    v = torch.cuda.max_memory_allocated(DEV) / 2 ** 30
    if reset:
        torch.cuda.reset_peak_memory_stats(DEV)
    return v
