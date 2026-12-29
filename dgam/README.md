# DGAM final model — `legacy_full_mask`

本目录是**只包含模型**的最终上传版：仅保留 `legacy_full_mask` 压缩方式，
不包含训练/评估脚本、数据加载、测试或其它压缩模式（`compact`、`legacy_full`）。

## 文件

```text
DGAM-release/dgam/legacy_full_mask/
├── __init__.py     # 导出 AISC / Channel / SUPPORTED_CHANNELS
├── model.py        # AISC：Encoder / Decoder / CBAM / ViT / RefinementHead
├── channel.py      # 复数基带信道：AWGN、Fading
├── vit.py          # ViT 组件（DropPath / to_2tuple 已内联，无 timm 依赖）
├── gdn.py          # GDN 归一化层
├── requirements.txt
└── README.md
```

依赖：PyTorch、NumPy。GPU 可选。

## 模型默认架构（与训练默认配置一致）

```python
AISC(
    enc_shape=[48, 8, 8],   # 由 enc_channels=48 得到
    Kernel_sz=5,
    Nc=256,
    output_activation="linear",
    refine_hidden=16,
    cr_conditioning=True,
    snr_modulation=True,
    cbam_reduction=8,
    cbam_min_hidden=8,
    snr_bias=True,
)
```

- 输入：CIFAR-10 尺寸 **32×32 RGB**；
- 输出端为线性激活，推理/PSNR 前请 `clamp(0, 1)`；
- 若训练时覆盖了上述任一默认值，加载 checkpoint 时请显式传入相同的参数。

## 压缩方式：`legacy_full_mask`（本目录唯一保留的方式）

```text
编码器: features [B,3072]
  → 按 CBAM 权重（channel_weight * spatial_weight）选 top-k
  → 完整掩码向量 z = features * mask   （仍是 [B,3072]，未选位置为 0）
  → 返回 (z, mask, CR)

信道: y = Channel(z, snr_db, channel_type)   # 对全部 3072 维做 power norm 和加噪

解码器: y = y * mask     # 解码前用同一 mask 把丢弃位置的噪声重新置零
  → Decoder → RefinementHead → 重建图像
```

- `len_keep = int(3072 * cr)`；`cr=1/3` 时保留 1024 个位置；
- **mask 是编码器算出的，解码端必须知道它**；本实现将其作为 `forward` 的第 4 个返回值
  直接在模型内传给 decoder（oracle/side-information 假设，**未计入传输开销**）；
- 该方式仍发送完整的 3072 个实符号，power norm 按 3072 维做，因此保留位置的平均功率
  被推到约 `3P`、等效 SNR 约 `标称 +4.77 dB`。它**不是真实 1/3 带宽**的压缩方案，
  请勿当作 CR=1/3 的标准结果报告。

## 用法

```python
import torch
from dgam.legacy_full_mask import AISC, Channel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = AISC([48, 8, 8], 5, 256).to(device)   # 默认即最终架构
ckpt = torch.load("path/to/best.pth.tar", map_location=device)
model.load_state_dict(ckpt["state_dict"])
model.eval()

x = torch.rand(1, 3, 32, 32, device=device)
snr_db = torch.full((1, 1), 20.0, device=device)   # dB

with torch.no_grad():
    x_rec, z_tx, compression_ratio, mask = model(
        x, snr_db, channel_type="AWGN", cr=1/3)
    x_rec = x_rec.clamp(0, 1)
    # Fading: model(x, snr_db, channel_type="Fading", cr=1/3)

# 直接使用信道（独立使用）:
# y = Channel(z, snr_db, channel_type="AWGN")   # z: [B,L], L 为偶数
```

### 返回值

```python
x_rec, z_tx, compression_ratio, mask = model(x, snr_db, channel_type="AWGN", cr=1/3)
```

| 返回值 | 形状 | 说明 |
|---|---|---|
| `x_rec` | `[B,3,32,32]` | 重建图像（线性输出，推理时 clamp 到 `[0,1]`） |
| `z_tx` | `[B,3072]` | 送入信道前的完整掩码特征（未选位置 0） |
| `compression_ratio` | `[B,1]` | 实际保留比例 `k/3072` |
| `mask` | `[B,3072]` bool | top-k 选择 mask，decoder 用来重新置零 |

- `cr=None` 时从 `(1/3, 1/6, 1/12)` 随机选择；建议推理时显式传 `cr=1/3`；
- `AISC.decode(z, snr_db, cr=None, mask=None)` 可用于不经信道直接解码（clean-channel loss 等）。

### 信道

`SUPPORTED_CHANNELS = ("AWGN", "Fading")`；`snr_db` 为每个样本的信道 SNR（dB）。
Fading 为逐复符号 i.i.d. 瑞利平坦衰落 + 完美接收端 CSI 均衡（`h ~ CN(0,1)`，
`y = (h*s+n)/h`）。详见 [channel.py](channel.py)。
