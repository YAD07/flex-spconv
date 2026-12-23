from itertools import product

import torch
from torch import nn
from torch.nn import functional as F


class SparseTensor:
    """Features [N,C] over unique nonnegative [batch,x,y,z] coordinates.

    Treat coordinates as immutable. replace() shares geometry, never features.
    """
    def __init__(self, feats, coords, *, batch_size=None, spatial_shape=None, validate=True):
        if coords.dtype not in (torch.int32, torch.int64) or coords.ndim != 2 or coords.size(1) != 4:
            raise ValueError("coords must be int32/int64 [N,4]")
        self.coords = coords.contiguous()
        self._check(feats)
        self.feats = feats
        if batch_size is None or spatial_shape is None or validate:
            bounds = (coords.long().amax(0) + 1).tolist() if len(coords) else [0, 1, 1, 1]
        self.batch_size = bounds[0] if batch_size is None else int(batch_size)
        self.spatial_shape = tuple(bounds[1:] if spatial_shape is None else spatial_shape)
        if len(self.spatial_shape) != 3 or min(self.spatial_shape) < 1 or self.batch_size < 0:
            raise ValueError("invalid batch_size or spatial_shape")
        if validate and len(coords):
            if (coords < 0).any() or any(a > b for a, b in zip(bounds, (self.batch_size, *self.spatial_shape))):
                raise ValueError("coordinates out of bounds")
            if len(torch.unique(coords, dim=0)) != len(coords):
                raise ValueError("duplicate coordinates")
        self._cache = {}

    def _check(self, feats):
        if feats.ndim != 2 or len(feats) != len(self.coords) or not feats.is_floating_point():
            raise ValueError("feats must be floating point [N,C]")
        if feats.device != self.coords.device:
            raise ValueError("feats and coords must be on the same device")

    def replace(self, feats):
        self._check(feats)
        other = object.__new__(SparseTensor)
        other.__dict__ = self.__dict__.copy()
        other.feats = feats
        return other

    def _geometry(self, k, s):
        if (k, s) not in self._cache:
            out = self.coords
            if s > 1 and len(out):
                # Encode parents in batch-major lexicographic order, as in the VAE.
                size = max(self.spatial_shape) // s + 1
                if self.batch_size * size ** 3 >= 2**63:
                    raise OverflowError("packed parent coordinates exceed int64")
                code = out[:, 0].long()
                for axis in range(1, 4):
                    code = code * size + out[:, axis] // s
                ids, inverse = torch.unique(code, sorted=True, return_inverse=True)
                out = torch.stack((ids // size**3, ids // size**2 % size,
                                   ids // size % size, ids % size), 1).to(out.dtype)
            self._cache[k, s] = dict(out_coords=out)
            if s == 2:
                self._cache[k, s]["inverse"] = inverse if len(out) else out.new_empty(0, dtype=torch.long)
        return self._cache[k, s]


def _pairs(x, out, k, s):
    # A halo prevents out-of-range neighbors from wrapping into another row/batch.
    pad = k // 2 if s == 1 else 0
    base = max(x.spatial_shape) + 2*k
    if base**3 * x.batch_size >= 2**63:
        raise OverflowError("packed neighbor coordinates exceed int64")

    def encode(c, stride):
        key = c[:, 0].long()
        for axis in range(1, 4):
            key = key * base + c[:, axis].long() * stride + k
        return key

    keys, order = encode(x.coords, 1).sort()
    origin = encode(out, s)
    for i, j, l in product(range(-pad, k-pad), repeat=3):
        query = origin + (i * base + j) * base + l
        pos = torch.searchsorted(keys, query).clamp_max(len(keys)-1)
        dst = torch.where(keys[pos] == query)[0]
        yield dst, order[pos[dst]]


def _flex(module, x, cache, space):
    import flex_gemm.ops.spconv as fg
    f = x.feats
    dtype = torch.get_autocast_dtype('cuda') if torch.is_autocast_enabled('cuda') else f.dtype
    if dtype == torch.float32:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if f.dtype not in (torch.float16, torch.bfloat16, torch.float32) or dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("FlexGEMM requires FP16/BF16 computation")
    w = module.weight.to(dtype).contiguous()
    # The pinned FlexGEMM backward examines bias.requires_grad even without a bias.
    b = module.bias.to(dtype) if module.bias is not None else w.new_zeros(w.size(0))
    grad = torch.is_grad_enabled() and any(v.requires_grad for v in (f, w, b))
    key = ('flex', fg.ALGORITHM, grad)
    shape = torch.Size([x.batch_size, f.size(1), *space])
    if x.batch_size * space[0] * space[1] * space[2] > 2**32:
        raise OverflowError('FlexGEMM coordinate key exceeds 32 bits')
    args = (f.to(dtype).contiguous(), x.coords.int().contiguous(), shape, w, b, cache.get(key))
    if module.stride == 1:
        y, nc = fg.sparse_submanifold_conv3d(*args, dilation=(1, 1, 1))
    else:
        y, _, nc = fg.sparse_conv3d(*args, out_coords=cache['out_coords'].int().contiguous(),
                                    stride=(2, 2, 2))
    cache[key] = nc
    return y.to(f.dtype)


def _native(module, x, space):
    import spconv.pytorch as sp
    if module._op is None:
        # Parameter-free descriptor, parameters remain owned by SparseConv3d.
        if module.stride == 1:
            op = sp.SubMConv3d(module.in_channels, module.out_channels, 3, padding=1,
                               algo=sp.ConvAlgo.MaskImplicitGemm)
        else:
            op = sp.SparseConv3d(module.in_channels, module.out_channels, 2, stride=2,
                                 algo=sp.ConvAlgo.Native)
        if op.weight.shape != module.weight.shape:
            raise RuntimeError('Install spconv with KRSC weight layout')
        op.weight = op.bias = None
        module._op = op
    dt = x.feats.dtype
    if dt == torch.bfloat16:
        dt = torch.float16
    with torch.autocast('cuda', enabled=False):
        data = sp.SparseConvTensor(x.feats.to(dt).contiguous(), x.coords.int().contiguous(),
                                   list(space), x.batch_size)
        out = module._op._conv_forward(torch.is_grad_enabled() or module.training,
                                       data, module.weight.to(dt),
                                       module.bias.to(dt) if module.bias is not None else None)
    y = out.features
    if module.stride == 2:
        code = out.indices[:, 0].long()
        for axis, length in enumerate(space, 1):
            code = code * (length // 2) + out.indices[:, axis]
        y = y[code.argsort()]
    return y.to(x.feats.dtype)


class SparseConv3d(nn.Module):
    """Standard shared-bias K3 submanifold or K2 stride-two convolution."""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 bias=True, *, backend='auto', flex_min_channels=64):
        super().__init__()
        if (kernel_size, stride) not in ((3, 1), (2, 2)):
            raise ValueError("supported (kernel_size, stride): (3,1) or (2,2)")
        if backend not in ('auto', 'torch', 'flex', 'spconv'):
            raise ValueError('unknown backend')
        if min(in_channels, out_channels) < 1:
            raise ValueError('channels must be positive')
        self.in_channels, self.out_channels = in_channels, out_channels
        self.kernel_size, self.stride = kernel_size, stride
        self.backend, self.flex_min_channels = backend, flex_min_channels
        self._op = None
        self.weight = nn.Parameter(torch.empty(out_channels, *([kernel_size]*3), in_channels))
        nn.init.xavier_uniform_(self.weight.flatten(1))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

    def resolve_backend(self, x):
        if self.backend != 'auto':
            return self.backend
        if not x.feats.is_cuda:
            return 'torch'
        from importlib.util import find_spec
        if (self.stride == 2 or self.in_channels >= self.flex_min_channels) and find_spec('flex_gemm'):
            return 'flex'
        return 'spconv' if find_spec('spconv') else 'torch'

    def _torch(self, x, out):
        y = x.feats.new_zeros(len(out), self.out_channels)
        if len(out):
            weights = self.weight.flatten(1, 3).unbind(1)
            for w, (dst, src) in zip(weights, _pairs(x, out, self.kernel_size, self.stride)):
                y.index_add_(0, dst, F.linear(x.feats[src], w).to(y.dtype))
        else:
            y = y + (x.feats.sum() + self.weight.sum()) * 0
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        return y

    def forward(self, x, coords=None):
        raw = coords is not None
        if raw:
            x = SparseTensor(x, coords)
        if not isinstance(x, SparseTensor) or x.feats.shape[1] != self.in_channels:
            raise ValueError('expected SparseTensor with matching input channels')
        if x.feats.device != self.weight.device:
            raise ValueError('move the layer and features to the same device')
        space = x.spatial_shape
        if self.stride == 2:
            space = tuple(n + n % 2 for n in space)
        cache = x._geometry(self.kernel_size, self.stride)
        out = cache['out_coords']
        backend = self.resolve_backend(x)
        if backend == 'torch' or not len(out):
            y = self._torch(x, out)
        else:
            if not x.feats.is_cuda:
                raise ValueError(f'{backend} requires CUDA')
            with torch.cuda.device(x.feats.device):
                y = _flex(self, x, cache, space) if backend == 'flex' else _native(self, x, space)
        if raw:
            return y, out
        if self.stride == 1:
            return x.replace(y)
        return SparseTensor(y, out, batch_size=x.batch_size,
                            spatial_shape=tuple(n//2 for n in space), validate=False)
