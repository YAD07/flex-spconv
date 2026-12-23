"""CUDA forward + backward, excluding setup and first-call compilation."""
import argparse
import torch
from flex_spconv import SparseConv3d, SparseTensor

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--backend', choices=('flex','spconv'), required=True)
parser.add_argument('--stride', type=int, choices=(1,2), default=1)
parser.add_argument('--channels', type=int, default=64)
parser.add_argument('--rows', type=int, default=32768)
parser.add_argument('--steps', type=int, default=30)
parser.add_argument('--cold-geometry', action='store_true')
a = parser.parse_args()
if torch.cuda.device_count() != 1 or not 0 < a.rows <= 128**3 or a.steps < 1:
    parser.error('require one visible GPU, 1..128^3 rows and positive steps')
torch.manual_seed(7)
i = torch.randperm(128**3,device='cuda',dtype=torch.int32)[:a.rows]
coords = torch.stack((i*0,i//16384,i//128%128,i%128),1)
f = torch.randn(a.rows,a.channels,device='cuda',requires_grad=True)

def wrap():
    return SparseTensor(f,coords,batch_size=1,spatial_shape=(128,)*3,validate=False)

x = wrap()
op = SparseConv3d(a.channels,a.channels*a.stride,4-a.stride,a.stride,backend=a.backend).cuda()

def run():
    f.grad = None
    op.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        y = op(wrap() if a.cold_geometry else x)
    y.feats.float().square().mean().backward()

for _ in range(5):
    run()
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
start.record()
for _ in range(a.steps):
    run()
end.record()
end.synchronize()
print(torch.cuda.get_device_name(), vars(a))
print(f'{start.elapsed_time(end)/a.steps:.3f} ms/step, peak PyTorch allocation {torch.cuda.max_memory_allocated()/2**20:.1f} MiB')
