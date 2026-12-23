import torch
from torch import nn
from .conv import SparseConv3d


class ConvNeXtBlock(nn.Module):
    """K3 convolution, FP32 reduction LayerNorm, SiLU MLP and identity skip."""
    def __init__(self, channels, *, backend='auto', fused=True, chunk_threshold=1024**3):
        super().__init__()
        self.conv = SparseConv3d(channels, channels, backend=backend)
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(channels, 4*channels), nn.SiLU(),
                                 nn.Linear(4*channels, channels))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.fused, self.chunk_threshold = fused, chunk_threshold

    def forward(self, x):
        h = self.conv(x).feats
        if self.fused and h.is_cuda and len(h) and h.dtype != torch.float64:
            from ._triton import fast_layer_norm, chunked_ln_mlp_residual
            with torch.cuda.device(h.device):
                if h.numel()*4*h.element_size() >= self.chunk_threshold:
                    return x.replace(chunked_ln_mlp_residual(h, x.feats, self.norm,
                                                            self.mlp[0], self.mlp[2]))
                h = fast_layer_norm(h, self.norm.weight, self.norm.bias, self.norm.eps)
        else:
            h = self.norm(h.to(self.norm.weight.dtype)).to(h.dtype)
        return x.replace(x.feats + self.mlp(h))


class DownBlock(nn.Module):
    """K2 stride-two convolution plus the packed-mean skip from the encoder."""
    def __init__(self, channels, out_channels, *, backend='auto', fused=True):
        super().__init__()
        self.down = SparseConv3d(channels, out_channels, 2, 2, backend=backend)
        if (8*channels) % out_channels:
            raise ValueError('out_channels must divide 8 * channels')
        self.groups, self.fused = 8*channels//out_channels, fused

    def forward(self, x, *, return_mapping=False):
        y = self.down(x)
        inv = x._geometry(2, 2)['inverse']
        xyz = x.coords[:, 1:] % 2
        flat = inv*8 + xyz[:, 0] + 2*xyz[:, 1] + 4*xyz[:, 2]
        g = self.groups
        n, c = y.feats.shape
        if (self.fused and x.feats.is_cuda and n and x.feats.shape[1] % g == 0
                and g <= 16 and not (g & (g-1)) and x.feats.dtype != torch.float64):
            from ._triton import _PackMeanSkipFunc
            with torch.cuda.device(x.feats.device):
                skip = _PackMeanSkipFunc.apply(x.feats, flat.int(), n, c)
        else:
            packed = x.feats.new_zeros(8*n, x.feats.shape[1]).index_copy(0, flat, x.feats)
            skip = packed.reshape(n, c, g).mean(-1)
        out = y.replace(y.feats + skip)
        return (out, flat) if return_mapping else out
