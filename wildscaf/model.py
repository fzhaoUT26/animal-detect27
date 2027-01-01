# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""按 WildSCAF-Net 的唯一配置构建网络，保留原层编号和权重键名。"""

import math
from pathlib import Path

import yaml
from torch import nn

from .blocks import A2C2f, Concat, Conv, DownsampleConv, DSConv, FullPAD_Tunnel
from .C3SCS import C3SCS
from .head import Detect
from .LocalAttender import DCLA
from .SimHyperACE import SimHyperACE


def _build(spec, nc):
    depth, width, cap = spec["scales"]["n"]

    def scaled(channels):
        return math.ceil(min(channels, cap) * width / 8) * 8

    layers, channels, save = [], [], set()
    for source, repeats, name, args in spec["backbone"] + spec["head"]:
        indices = source if isinstance(source, list) else [source]
        save.update(i for i in indices if i != -1)
        inputs = [channels[i] for i in indices] if channels else [3]
        cin = inputs[0]
        n = max(round(repeats * depth), 1)
        if name in ("Conv", "DSConv"):
            cout = scaled(args[0])
            op = Conv if name == "Conv" else DSConv
            layer = op(cin, cout, *args[1:])
        elif name in ("A2C2f", "C3SCS"):
            cout = scaled(args[0])
            op = A2C2f if name == "A2C2f" else C3SCS
            layer = op(cin, cout, n, *args[1:])
        elif name == "SimHyperACE":
            cout = scaled(args[0])
            # n 尺度使用配置中一半的超边数，输入通道取 P4。
            layer = SimHyperACE(inputs[1], cout, n, args[1] // 2, *args[2:])
        elif name == "nn.Upsample":
            cout = cin
            layer = nn.Upsample(scale_factor=args[1], mode=args[2])
        elif name == "DownsampleConv":
            cout = 2 * cin
            layer = DownsampleConv(cin)
        elif name == "FullPAD_Tunnel":
            cout = cin
            layer = FullPAD_Tunnel()
        elif name == "Concat":
            cout = sum(inputs)
            layer = Concat(*args)
        elif name == "DCLA":
            cout = inputs[1]
            layer = DCLA(cout)
        elif name == "Detect":
            cout = nc + 4
            layer = Detect(nc, inputs)
        else:
            raise ValueError(f"未知层 {name}")
        layer.f = source
        layers.append(layer)
        channels.append(cout)
    return nn.ModuleList(layers), save


class WildSCAFNet(nn.Module):
    """输入为 BCHW 格式的 RGB 张量。eval 模式返回解码结果和原始检测头输出。"""

    def __init__(self, nc=None):
        super().__init__()
        path = Path(__file__).with_name("WildSCAF-Net.yaml")
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.nc = spec["nc"] if nc is None else nc
        if type(self.nc) is not int or self.nc < 1:
            raise ValueError("类别数必须为正整数")
        self.model, self.save = _build(spec, self.nc)
        self.stride = self.model[-1].stride
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eps = 1e-3
                m.momentum = 0.03
            elif isinstance(m, (nn.SiLU, nn.ReLU)):
                m.inplace = True

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError("输入形状应为 [B, 3, H, W]")
        if any(size < 224 or size % 32 for size in x.shape[-2:]):
            raise ValueError("输入的高和宽均须为 32 的整数倍，且至少为 224")
        cache = []
        for i, layer in enumerate(self.model):
            source = layer.f
            if isinstance(source, list):
                x = [x if j == -1 else cache[j] for j in source]
            elif source != -1:
                x = cache[source]
            x = layer(x)
            cache.append(x if i in self.save else None)
        return x
