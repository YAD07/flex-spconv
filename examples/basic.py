import torch
from flex_spconv import SparseTensor, SparseConv3d, ConvNeXtBlock, DownBlock

coords = torch.tensor([[0,0,0,0], [0,1,0,0], [0,4,2,1], [1,0,0,0]])
feats = torch.randn(4, 6, requires_grad=True)
x = SparseTensor(feats, coords)
h = ConvNeXtBlock(64)(SparseConv3d(6, 64)(x))
y, flat = DownBlock(64,128)(h, return_mapping=True)
print('parent coords', y.coords.tolist(), 'features', tuple(y.feats.shape))
print('parent * 8 + child', flat.tolist())
y.feats.square().mean().backward()
print('input gradient norm', feats.grad.norm().item())
