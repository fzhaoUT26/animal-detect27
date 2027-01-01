"""WildSCAF-Net 的空间与通道协同注意力模块。"""

import torch
from torch import nn

from .blocks import C2f, DSConv

__all__ = ["C3SCS"]


class SCSA(nn.Module):
    """高度和宽度共享多尺度卷积，随后在各注意力头内进行通道交互。"""

    def __init__(self, dim, head_num=8, window_size=7):
        super().__init__()
        if dim % 4 or dim % head_num:
            raise ValueError("SCSA 通道数需能被 4 和注意力头数整除")
        self.head_num = head_num
        self.head_dim = dim // head_num
        self.scaler = self.head_dim ** -0.5
        self.group_chans = g = dim // 4

        self.local_dwc = nn.Conv1d(g, g, 3, padding=1, groups=g)
        self.global_dwc_s = nn.Conv1d(g, g, 5, padding=2, groups=g)
        self.global_dwc_m = nn.Conv1d(g, g, 7, padding=3, groups=g)
        self.global_dwc_l = nn.Conv1d(g, g, 9, padding=4, groups=g)
        self.sa_gate = nn.Sigmoid()
        self.norm_h = nn.GroupNorm(4, dim)
        self.norm_w = nn.GroupNorm(4, dim)

        self.down_func = nn.AvgPool2d(window_size, stride=window_size)
        self.norm = nn.GroupNorm(1, dim)
        self.q = nn.Conv2d(dim, dim, 1, bias=False, groups=dim)
        self.k = nn.Conv2d(dim, dim, 1, bias=False, groups=dim)
        self.v = nn.Conv2d(dim, dim, 1, bias=False, groups=dim)
        self.ca_gate = nn.Sigmoid()

    def _spatial(self, x):
        local, small, medium, large = x.split(self.group_chans, dim=1)
        return torch.cat(
            (self.local_dwc(local), self.global_dwc_s(small),
             self.global_dwc_m(medium), self.global_dwc_l(large)),
            dim=1,
        )

    def forward(self, x):
        h_gate = self.sa_gate(self.norm_h(self._spatial(x.mean(dim=3))))
        w_gate = self.sa_gate(self.norm_w(self._spatial(x.mean(dim=2))))
        x = x * h_gate.unsqueeze(3) * w_gate.unsqueeze(2)

        y = self.norm(self.down_func(x))
        shape = (x.shape[0], self.head_num, self.head_dim, -1)
        q = self.q(y).reshape(shape)
        k = self.k(y).reshape(shape)
        v = self.v(y).reshape(shape)
        scores = (q @ k.transpose(-2, -1)) * self.scaler
        attn = (scores.softmax(dim=-1) @ v).reshape_as(y)
        return self.ca_gate(attn.mean((2, 3), keepdim=True)) * x


class Bottleneck_SCSA_DS(nn.Module):
    def __init__(self, c1, c2, shortcut=True, e=1.0, k1=3, k2=7, d2=1):
        super().__init__()
        hidden = int(c2 * e)
        self.cv1 = DSConv(c1, hidden, k1, s=1, p=None, d=1)
        self.cv2 = DSConv(hidden, c2, k2, s=1, p=None, d=d2)
        self.add = shortcut and c1 == c2
        self.Attention = SCSA(c2)

    def forward(self, x):
        y = self.Attention(self.cv2(self.cv1(x)))
        return x + y if self.add else y


class C3SCS(C2f):
    """沿用最终模型配置的参数顺序。"""

    def __init__(self, c1, c2, n=1, dsc3k=True, e=0.5, g=1, shortcut=True, k1=3, k2=7, d2=1):
        if not dsc3k:
            raise ValueError("WildSCAF-Net 的 C3SCS 需要 dsc3k=True")
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            Bottleneck_SCSA_DS(self.c, self.c, shortcut=shortcut, e=1.0, k1=k1, k2=k2, d2=d2)
            for _ in range(n)
        )
