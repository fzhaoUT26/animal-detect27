"""WildSCAF-Net 的多尺度超图聚合与相似度卷积。"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .blocks import AdaHGComputation, Conv, DSC3k, FuseModule

__all__ = ["SimHyperACE"]


class SimConv_Light(nn.Module):
    """按局部相关性选择感受野，再以余弦相似度差融合特征。"""

    def __init__(
        self, in_channels, out_channels, k1=1, k2=3, k3=5,
        r_theta=0.15, m_theta=0.5, e_theta=0.2, reduction=0.5, groups=4,
    ):
        super().__init__()
        self.r_theta = r_theta
        self.m_theta = m_theta
        self.e_theta = e_theta
        self.window_size = min(math.lcm(k1, k2, k3), 7)

        mid = max(int(in_channels * reduction), 1)
        groups = min(groups, mid)
        self.input_proj = nn.Conv2d(in_channels, mid, 1, bias=False)
        self.conv1 = nn.Conv2d(mid, out_channels, k1, padding=k1 // 2, groups=groups, bias=False)
        self.conv2_small = nn.Conv2d(mid, out_channels, k2, padding=k2 // 2, groups=groups, bias=False)
        self.conv2_large = nn.Conv2d(mid, out_channels, k3, padding=k3 // 2, groups=groups, bias=False)
        self.weight_proj = nn.Sequential(
            nn.Conv2d(mid, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.out_bn = nn.BatchNorm2d(out_channels)
        self.out_act = nn.SiLU(inplace=True)

    @staticmethod
    def _cosine_similarity_map(a, b, eps=1e-6):
        a_norm = torch.sqrt(torch.sum(a * a, dim=1, keepdim=True) + eps)
        b_norm = torch.sqrt(torch.sum(b * b, dim=1, keepdim=True) + eps)
        return torch.sum(a * b, dim=1, keepdim=True) / (a_norm * b_norm + eps)

    def _compute_local_correlation_mask(self, x):
        y = x
        if x.shape[2] > 32:
            y = F.interpolate(x, scale_factor=0.5, mode="bilinear", align_corners=False)
        dx = (y[:, :, 1:, :] - y[:, :, :-1, :]).abs()
        dy = (y[:, :, :, 1:] - y[:, :, :, :-1]).abs()
        dx = F.pad(dx, (0, 0, 0, 1), mode="replicate")
        dy = F.pad(dy, (0, 1, 0, 0), mode="replicate")
        mask = ((dx < self.r_theta) | (dy < self.r_theta)).float()
        k = self.window_size
        ratio = F.avg_pool2d(mask.mean(dim=1, keepdim=True), k, stride=1, padding=k // 2)
        if ratio.shape[2] != x.shape[2]:
            ratio = F.interpolate(ratio, size=x.shape[2:], mode="bilinear", align_corners=False)
        return ratio

    def forward(self, x):
        projected = self.input_proj(x)
        weight = self.weight_proj(projected)
        feat1 = self.conv1(projected)
        use_large = (self._compute_local_correlation_mask(x) > self.m_theta).float()
        small = self.conv2_small(projected)
        large = self.conv2_large(projected)
        feat2 = use_large * large + (1.0 - use_large) * small

        e1 = self._cosine_similarity_map(feat1, weight)
        e2 = self._cosine_similarity_map(feat2, weight)
        delta = (e1 - e2).abs()
        # 保留原模型在阈值附近的掩码和平均规则。
        choose1 = (delta > self.e_theta).float()
        choose2 = (delta < self.e_theta).float()
        average = ((delta - self.e_theta).abs() <= 1e-6).float()
        mixed = choose1 * feat1 + choose2 * feat2 + average * 0.5 * (feat1 + feat2)
        unassigned = 1.0 - (choose1 + choose2 + average).clamp(0, 1)
        mixed = mixed + unassigned * 0.5 * (feat1 + feat2)
        return self.out_act(self.out_bn(weight + mixed))


class C3AH_SimConv_v2(nn.Module):
    """拼接超图分支与 1×1 卷积分支，再做相似度卷积。"""

    def __init__(self, c1, c2, e=1.0, num_hyperedges=8, context="both"):
        super().__init__()
        hidden = int(c2 * e)
        if hidden % 16:
            raise ValueError("超图分支的通道数需能被 16 整除")
        self.cv1 = Conv(c1, hidden, 1, 1)
        self.cv2 = Conv(c1, hidden, 1, 1)
        self.m = AdaHGComputation(
            embed_dim=hidden, num_hyperedges=num_hyperedges,
            num_heads=hidden // 16, dropout=0.1, context=context,
        )
        self.cv3 = SimConv_Light(2 * hidden, c2, reduction=0.5, groups=4)

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1))


class SimHyperACE(nn.Module):
    """融合主干的三个尺度，两个超图分支处理同一组输入通道。"""

    def __init__(
        self, c1, c2, n=1, num_hyperedges=8, dsc3k=True, shortcut=False,
        e1=0.5, e2=1, context="both",
    ):
        super().__init__()
        if not dsc3k:
            raise ValueError("WildSCAF-Net 的 SimHyperACE 需要 dsc3k=True")
        self.c = int(c2 * e1)
        self.cv1 = Conv(c1, 3 * self.c, 1, 1)
        self.cv2 = Conv((4 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            DSC3k(self.c, self.c, 2, shortcut, k1=3, k2=7) for _ in range(n)
        )
        self.fuse = FuseModule(c1)
        self.branch1 = C3AH_SimConv_v2(self.c, self.c, e2, num_hyperedges, context)
        self.branch2 = C3AH_SimConv_v2(self.c, self.c, e2, num_hyperedges, context)

    def forward(self, features):
        y = list(self.cv1(self.fuse(features)).chunk(3, dim=1))
        out1 = self.branch1(y[1])
        out2 = self.branch2(y[1])
        for block in self.m:
            y.append(block(y[-1]))
        y[1] = out1
        y.append(out2)
        return self.cv2(torch.cat(y, dim=1))
