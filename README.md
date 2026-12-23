# Flex-SpConv

独立的 PyTorch 稀疏三维卷积模块，从稀疏体素 VAE 的标准 SpConv 分支整理而来。提供 FlexGEMM、原生 spconv 和纯 PyTorch 三条计算路径。可以只用一层卷积，也可以直接使用编码器中的 ConvNeXt 块与下采样残差块。

这里的 **标准卷积** 在所有有效邻居贡献相加后，每个输出通道只加一次偏置。以偏移集合 K 和输出位置 p 表示，计算为

```text
y[p] = bias + sum(weight[offset] @ x[stride * p + offset] for valid offsets)
```

缺失的邻居贡献为零。本项目使用上游库执行稀疏卷积，仅包含算子、残差块、示例和测试。

## 安装与快速上手

Python 3.10+，先安装与你的机器匹配的 PyTorch。CPU 示例与参考测试只需 PyTorch。

```bash
git clone https://github.com/YAD07/flex-spconv.git
cd flex-spconv
python -m pip install .
python -m examples.basic
python -m unittest discover -s tests -v
```

### 只用一层

```python
import torch
from flex_spconv import SparseConv3d

coords = torch.tensor([[0, 1, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]])
features = torch.randn(3, 6, requires_grad=True)
conv = SparseConv3d(6, 64, kernel_size=3, stride=1)
y, output_coords = conv(features, coords)
y.square().mean().backward()
```

| 参数 | 约定 |
|---|---|
| features | [N, Cin] 浮点，和参数、坐标在同一设备 |
| coords | [N, 4] 的 int32 或 int64，顺序为 batch、x、y、z，非负且没有重复 |
| kernel_size=3, stride=1 | 子流形卷积，偏移 −1 到 1，保留输入坐标和行序 |
| kernel_size=2, stride=2 | 不重叠下采样，偏移 0 到 1，父坐标按 batch、x、y、z 排序去重。奇数边界会向上补齐 |
| weight / bias | KRSC 布局 [Cout, K, K, K, Cin] 和共享偏置 [Cout]，支持 bias=False |
| backend | auto、flex、spconv 或 torch |

只支持表中两种几何配置。相同布局的标准 spconv 卷积可以用 `layer.load_state_dict(old_conv.state_dict(), strict=True)` 迁移单层权重。先核对输入的空间轴顺序。PyTorch 稠密 Conv3d 权重转入本层需执行 `weight.permute(0, 2, 3, 4, 1).contiguous()`。

### CUDA 依赖

验证环境为 Linux、H200、Python 3.11、PyTorch 2.7.0、Triton 3.3.0、spconv-cu126 2.3.8、FlexGEMM 1.0.0。以下示例针对对应的 CUDA 环境。FlexGEMM 需要编译工具链、CUDA Toolkit 和与之兼容的 PyTorch。只使用一个后端时可省去另一个。

```bash
python -m pip install spconv-cu126==2.3.8
python -m pip install --no-build-isolation "git+https://github.com/JeffreyXiang/FlexGEMM.git@6dd94a859c26ee8246888502eada3dd8ad85532e"
```

**可选 H200 调优。** 如需复现实验机对 H200 增加的 13 组 Triton 候选，用下面的步骤替代上面的 FlexGEMM 安装命令。补丁只增加候选配置，不包含任何机器上的调优缓存。首次编译和搜索可能较慢。

```bash
git clone https://github.com/JeffreyXiang/FlexGEMM.git third_party/FlexGEMM
git -C third_party/FlexGEMM checkout 6dd94a859c26ee8246888502eada3dd8ad85532e
git -C third_party/FlexGEMM submodule update --init --recursive
git -C third_party/FlexGEMM apply "$PWD/patches/h200.patch"
python -m pip install --no-build-isolation ./third_party/FlexGEMM
```

### 在训练中复用几何信息

```python
import torch
from flex_spconv import SparseTensor, ConvNeXtBlock, DownBlock

# 由运行环境分配一个可见 CUDA 设备
coords = torch.cartesian_prod(torch.arange(2), torch.arange(8),
                              torch.arange(8), torch.arange(8)).int().cuda()[::2].contiguous()
features = torch.randn(len(coords), 64, device="cuda", requires_grad=True)
x = SparseTensor(features, coords, batch_size=2, spatial_shape=(8, 8, 8))
stage = torch.nn.Sequential(ConvNeXtBlock(64, backend="flex"),
                            ConvNeXtBlock(64, backend="flex")).cuda()
down = DownBlock(64, 128, backend="flex").cuda()
with torch.autocast("cuda", dtype=torch.bfloat16):
    h = stage(x)
    out, flat = down(h, return_mapping=True)
loss = out.feats.float().square().mean()
loss.backward()
print(out.coords.shape, out.feats.shape)
```

- 同一布局上用 `x.replace(new_features)` 共享几何索引。坐标、空间尺寸和批次必须保持不变。增删或重排坐标时重新构造 SparseTensor。直接传入两个张量会在每次调用时重新校验和建立缓存。
- 训练数据已在上游完成校验时，显式传入 `batch_size`、`spatial_shape` 和 `validate=False` 可避免重复查重与读取 GPU 上的边界值。使用者必须保证坐标唯一且在范围内。
- `flat[i] = 8 * parent_row + (x % 2) + 2 * (y % 2) + 4 * (z % 2)`。解码时可用 `expanded.reshape(-1, C)[flat]` 从形状为 [父节点数, 8, C] 的张量恢复原子节点顺序。
- ConvNeXtBlock 的最后一层线性映射零初始化，训练开始时残差块为恒等映射。DownBlock 的输出通道数必须整除 8 × Cin。

## 优化路径

| 组件 | 处理方式 |
|---|---|
| FlexGEMM | 默认使用上游 masked implicit GEMM split-K，KRSC 权重直接传入。前向与需要反向索引的邻居缓存分开保存。下采样直接指定父坐标，节省输出行重排 |
| spconv | K3 用 MaskImplicitGemm，K2 用 Native。K2 输出按父坐标重排。适配层使用 2.3.8 的内部调用接口，升级时请重新运行测试 |
| ConvNeXtBlock | Triton LayerNorm 使用 FP32 规约。当估算的 MLP 扩展激活达到 1 GiB，切换至分块计算和反向重算。可通过 chunk_threshold 调整字节阈值 |
| DownBlock | 将子节点打包与分组均值融合，在兼容的通道比例下直接写入输出，避免分配完整 [父节点数, 8, Cin] 中间特征 |

`auto` 在 CPU 上选 torch。在 CUDA 上，输入通道至少为 64 的 K3 和所有 K2 优先选择已安装的 FlexGEMM，其他情况优先使用已安装的 spconv，最后回到 torch。可用 `flex_min_channels` 调整卷积层门槛。显式选择后端时缺依赖会报错。使用 `layer.resolve_backend(x)` 可查看实际路由。块中的 Triton 与卷积后端独立，传 `fused=False` 可关闭块内融合。

FlexGEMM 遵循 CUDA autocast 精度，未启用 AMP 时浮点单精度输入默认用 BF16 计算，不支持 BF16 的设备使用 FP16。原生 spconv 对 BF16 特征临时转 FP16。两者均将卷积输出转回输入特征精度。需要严格 FP32 或 FP64 数值对照时用 torch 后端。FlexGEMM 的批次大小乘空间体积不能超过 2³²。

## 测试与计时

在仓库根目录运行。CUDA 验证和计时要求外部只暴露一张已授权 GPU。没有 CUDA 时使用开头的 CPU 测试。

```bash
PYTHONPATH=. python tests/check_cuda.py spconv flex
python -m examples.benchmark --backend flex --stride 1
python -m examples.benchmark --backend spconv --stride 1
python -m examples.benchmark --backend flex --stride 2 --cold-geometry
python -m examples.benchmark --backend spconv --stride 2 --cold-geometry
```

[测试](tests/test_ops.py) 从稀疏坐标构造小型稠密网格，对照 Conv3d 的输出、输入梯度、卷积权重与偏置梯度。[CUDA 检查](tests/check_cuda.py) 还对照融合与普通残差块。不同后端的计算精度有差异，测试按相对范数检查。

[计时示例](examples/benchmark.py) 预热后统计前向、损失和反向。默认重复使用几何信息，`--cold-geometry` 每次重建几何缓存。默认输入为随机分布的活跃点。模型吞吐还取决于占据分布、通道、精度与显存，建议用实际训练坐标另做对照。

### 首次运行与排查

- FlexGEMM 首次遇到新的形状和通道数时会为前向、输入梯度和权重梯度分别编译并调优内核。完整检查可能需要数分钟。如果只想确认基本环境，先运行 CPU 测试或 `PYTHONPATH=. python tests/check_cuda.py spconv`。
- 训练时建议固定计算精度，在同类 GPU 上复用调优记录。可在导入 FlexGEMM 之前设置 `FLEX_GEMM_AUTOTUNE_CACHE_PATH` 指向可写的 JSON 文件。不同设备或不同候选集应使用不同路径。
- 不要在前向和反向之间切换 FlexGEMM 全局算法。切换精度、升级后端或修改通道数后，请重新做数值对照。

## 依赖与来源

卷积后端来自 [FlexGEMM](https://github.com/JeffreyXiang/FlexGEMM) 和 [spconv](https://github.com/traveller59/spconv)，均独立安装。H200 补丁对应的上游许可在 [patches/FlexGEMM-LICENSE](patches/FlexGEMM-LICENSE)。仓库中的适配器、稀疏张量接口与融合残差算子可独立于原 VAE 工程运行。
