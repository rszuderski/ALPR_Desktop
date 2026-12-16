"""Array primitives for the existing light equations; no alternate effect model."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
import threading
import numpy as np
import cv2

_lock = threading.RLock()
_grids = OrderedDict()
_kernels = OrderedDict()
_clear_pending = False
_torch_used = None


class NumpyArrays:
    cuda = False
    clip = staticmethod(np.clip)
    maximum = staticmethod(np.maximum)
    sqrt = staticmethod(np.sqrt)
    exp = staticmethod(np.exp)
    asarray = staticmethod(np.asarray)
    array = staticmethod(np.array)
    zeros = staticmethod(np.zeros)
    zeros_like = staticmethod(np.zeros_like)
    ones_like = staticmethod(np.ones_like)
    where = staticmethod(np.where)
    max = staticmethod(np.max)

    def grid(self, height, width):
        return np.mgrid[:height, :width].astype('float32')

    def blur(self, value, sigma):
        return cv2.GaussianBlur(value, (0, 0), sigmaX=sigma, sigmaY=sigma)


class TorchArrays:
    cuda = True

    def __init__(self, torch):
        global _torch_used
        _torch_used = torch
        self.torch = torch
        from ..desktop_device import cuda_device
        self.device = torch.device(cuda_device())
        self.sqrt, self.exp, self.where, self.max = torch.sqrt, torch.exp, torch.where, torch.max

    def asarray(self, value, dtype='float32'):
        return self.torch.as_tensor(value, dtype=self.torch.float32, device=self.device)

    array = asarray

    def zeros(self, shape, dtype='float32'):
        return self.torch.zeros(shape, dtype=self.torch.float32, device=self.device)

    def zeros_like(self, value, dtype='float32'):
        return self.torch.zeros_like(value)

    def ones_like(self, value, dtype='float32'):
        return self.torch.ones_like(value)

    def clip(self, value, lower, upper):
        return self.torch.clamp(value, lower, upper)

    def maximum(self, value, other):
        if isinstance(other, (int, float)):
            return self.torch.clamp_min(value, other)
        return self.torch.maximum(value, other)

    def grid(self, height, width):
        key = (height, width, str(self.device))
        if key not in _grids:
            # Broadcast vectors, not persistent full-raster coordinate planes.
            _grids[key] = (self.torch.arange(height, device=self.device, dtype=self.torch.float32)[:, None],
                           self.torch.arange(width, device=self.device, dtype=self.torch.float32)[None, :])
            while len(_grids) > 2:
                _grids.popitem(last=False)
        return _grids[key]

    def blur(self, value, sigma):
        # OpenCV's CV_32F automatic kernel: round(8*sigma+1), made odd.
        size = int(round(8 * sigma + 1)) | 1
        radius = size // 2
        key = (size, float(sigma), str(self.device))
        if key not in _kernels:
            _kernels[key] = self.asarray(cv2.getGaussianKernel(size, sigma, cv2.CV_32F).reshape(-1))
            while len(_kernels) > 16:
                _kernels.popitem(last=False)
        kernel = _kernels[key]
        x = value[None, None] if value.ndim == 2 else value.permute(2, 0, 1)[None]
        channels = x.shape[1]
        # Reflect101 supports tiny rasters too (Torch's pad rejects pad >= size).
        def indices(n):
            ids = self.torch.arange(-radius, n+radius, device=x.device)
            if n == 1:
                return ids * 0
            ids = ids.remainder(2 * (n-1))
            return self.torch.minimum(ids, 2 * (n-1) - ids)
        x = x.index_select(3, indices(x.shape[3]))
        x = self.torch.nn.functional.conv2d(x, kernel.view(1,1,1,-1).expand(channels,1,1,-1), groups=channels)
        x = x.index_select(2, indices(x.shape[2]))
        x = self.torch.nn.functional.conv2d(x, kernel.view(1,1,-1,1).expand(channels,1,-1,1), groups=channels)
        return x[0,0] if value.ndim == 2 else x[0].permute(1,2,0)


@contextmanager
def light_arrays(height, width, *, backend='auto'):
    """One raster at a time; estimate memory before allocating, CPU on shortage."""
    global _clear_pending
    from ..config import get_torch_module, is_cuda_available
    with _lock:
        ops = NumpyArrays()
        from ..desktop_device import cuda_allowed, cuda_device
        if cuda_allowed() and backend != 'cpu' and (backend == 'cuda' or height*width >= 65_536) and is_cuda_available():
            torch = get_torch_module()
            free, _total = torch.cuda.mem_get_info(cuda_device())
            required = height * width * 360 + 64 * 1024**2
            if required < max(0, free - 256 * 1024**2) * .75:
                ops = TorchArrays(torch)
        try:
            yield ops
        finally:
            if _clear_pending:
                _grids.clear(); _kernels.clear(); _clear_pending = False
                if ops.cuda:
                    ops.torch.cuda.empty_cache()


def clear_light_cache():
    global _clear_pending
    _clear_pending = True
    if _lock.acquire(blocking=False):
        try:
            _grids.clear(); _kernels.clear(); _clear_pending = False
            torch = _torch_used
            if torch is not None and torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        finally:
            _lock.release()
