import unittest
import torch
import torch.nn.functional as F
from flex_spconv import SparseConv3d, SparseTensor, ConvNeXtBlock, DownBlock


def dense(x, layer, coords):
    k = layer.kernel_size
    shape = x.spatial_shape
    if k == 2:
        shape = tuple(n + n%2 for n in shape)
    grid = x.feats.new_zeros(x.batch_size, *shape, layer.in_channels)
    grid[tuple(x.coords.long().T)] = x.feats
    y = F.conv3d(grid.movedim(-1, 1), layer.weight.permute(0,4,1,2,3),
                 layer.bias, stride=layer.stride, padding=int(k == 3))
    return y.movedim(1, -1)[tuple(coords.long().T)]


def check_conv(case, backend, k, device, channels, bias=True):
    torch.manual_seed(8)
    coords = torch.cartesian_prod(torch.arange(2), torch.arange(5), torch.arange(6), torch.arange(7))
    coords = coords[torch.randperm(len(coords))[:200]].to(device)
    dtype = torch.float32 if device == 'cuda' else torch.float64
    feats = torch.randn(len(coords), channels, device=device, dtype=dtype, requires_grad=True)
    x = SparseTensor(feats, coords)
    op = SparseConv3d(channels, channels*2 if k == 2 else channels, k, 2 if k == 2 else 1,
                      backend=backend, bias=bias).to(device=device, dtype=dtype)
    if bias:
        torch.nn.init.uniform_(op.bias, -.1, .1)
    with torch.no_grad():
        op(x)
    y = op(x)
    expected = coords if k == 3 else torch.unique(coords // coords.new_tensor([1,2,2,2]), dim=0)
    case.assertTrue(torch.equal(y.coords, expected))
    ref = dense(x, op, expected)
    params = (feats, *op.parameters())
    adj = torch.randn_like(ref)
    got = torch.autograd.grad(y.feats, params, adj)
    want = torch.autograd.grad(ref, params, adj)
    for a, b in zip((y.feats, *got), (ref, *want)):
        err = ((a-b).norm() / b.norm().clamp_min(1e-8)).item()
        case.assertLess(err, {'torch':1e-10, 'spconv':.005, 'flex':.02}[backend])
    case.assertTrue(torch.equal(op(x.replace(feats.detach())).coords, expected))


class TestOps(unittest.TestCase):
    def test_dense_and_gradients(self):
        for k in (2,3):
            for bias in (True,False):
                check_conv(self, 'torch', k, 'cpu', 3, bias)

    def test_cache_and_odd_border(self):
        coords = torch.tensor([[1,4,2,4],[0,0,1,0],[1,3,2,4]], dtype=torch.int32)
        x = SparseTensor(torch.randn(3,4), coords)
        sub = SparseConv3d(4,4)
        down = SparseConv3d(4,8,2,2)
        h = sub(x)
        self.assertIs(h._cache, x._cache)
        y = down(h)
        self.assertIsNot(y._cache, h._cache)
        self.assertEqual(y.spatial_shape,(3,2,3))
        self.assertEqual(y.coords.tolist(),[[0,0,0,0],[1,1,1,2],[1,2,1,2]])
        self.assertEqual(y.coords.dtype, coords.dtype)
        self.assertTrue(torch.equal(down(x.replace(h.feats)).feats, y.feats))

    def test_empty(self):
        for k,s in [(2,2),(3,1)]:
            layer = SparseConv3d(2,4,k,s)
            y,c = layer(torch.empty(0,2),torch.empty(0,4,dtype=torch.int))
            self.assertEqual(y.shape,(0,4))
            y.sum().backward()

    def test_shared_bias(self):
        layer = SparseConv3d(1,1)
        layer.weight.data.zero_()
        layer.bias.data.fill_(2)
        y,_ = layer(torch.ones(3,1), torch.tensor([[0,0,0,0],[0,1,0,0],[1,0,0,0]]))
        torch.testing.assert_close(y, torch.full_like(y,2))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            SparseTensor(torch.ones(2,3),torch.zeros(2,4,dtype=torch.long))
        with self.assertRaises(ValueError):
            SparseConv3d(2,4,3,2)

    def test_blocks(self):
        x = SparseTensor(torch.arange(8.).reshape(2,4).requires_grad_(),
                         torch.tensor([[0,1,0,0],[0,0,0,0]]))
        h = ConvNeXtBlock(4)(x)
        torch.testing.assert_close(h.feats, x.feats)
        layer = DownBlock(4,8)
        layer.down.weight.data.zero_()
        y, idx = layer(h,return_mapping=True)
        self.assertEqual(idx.tolist(),[1,0])
        torch.testing.assert_close(y.feats, torch.tensor([[5.5,1.5,0,0,0,0,0,0]]))
        y.feats.sum().backward()
        torch.testing.assert_close(x.feats.grad,torch.full_like(x.feats,.25))
