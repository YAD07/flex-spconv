"""Run explicitly on one assigned GPU with installed CUDA extensions."""
import sys
import unittest
import torch
from test_ops import check_conv
from flex_spconv import SparseTensor, ConvNeXtBlock, DownBlock


def blocks():
    c = torch.cartesian_prod(torch.arange(2),torch.arange(5),torch.arange(6),torch.arange(7))
    x = SparseTensor(torch.randn(len(c),64,device='cuda',requires_grad=True), c.cuda())
    for layer in [ConvNeXtBlock(64,backend='flex'),
                  ConvNeXtBlock(64,backend='flex',chunk_threshold=0),
                  DownBlock(64,128,backend='flex')]:
        layer.cuda()
        if hasattr(layer,'mlp'):
            torch.nn.init.normal_(layer.mlp[-1].weight, std=.02)
        def run(fused):
            layer.fused = fused
            z = layer(x).feats
            return (z, *torch.autograd.grad(z.square().mean(),(x.feats,*layer.parameters())))
        ref, got = run(False), run(True)
        for a,b in zip(ref,got):
            torch.testing.assert_close(a,b,atol=1e-5,rtol=.02)
        print(type(layer).__name__, 'fused forward and backward OK')


if __name__ == '__main__':
    if torch.cuda.device_count()!=1:
        raise RuntimeError('Expose exactly one assigned GPU')
    torch.cuda.set_per_process_memory_fraction(2**31/torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cudnn.allow_tf32 = False
    for backend in sys.argv[1:] or ['flex', 'spconv']:
        for k in (3,2):
            check_conv(unittest.TestCase(),backend,k,'cuda',64)
            print(backend,k,'dense parity OK')
        if backend == 'flex':
            blocks()
