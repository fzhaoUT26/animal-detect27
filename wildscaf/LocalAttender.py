"""WildSCAF-Net 在 P4 和 P5 预测前使用的五点局部融合。"""

import torch
from torch import nn

__all__ = ["DCLA"]


class DCLA(nn.Module):
    """利用同尺度引导特征为中心点和上下左右邻居分配权重。"""

    # 偏移的次序对应 conv1 和 res_proj 的输出通道，需与原权重一致。
    offsets = ((-1, 0), (0, -1), (0, 0), (0, 1), (1, 0))

    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels
        self.num_connected = len(self.offsets)
        self.theta_gen = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 4, 1, 1),
            nn.Sigmoid(),
        )
        self.gamma = nn.Parameter(torch.tensor(1.3))
        self.res_proj = nn.Conv2d(in_channels, self.num_connected, 1, bias=False)
        self.conv1 = nn.Conv2d(in_channels, self.num_connected, 1)
        self.pad = nn.ReplicationPad2d(1)

    def make_offsets(self, x):
        h, w = x.shape[-2:]
        padded = self.pad(x)
        return torch.stack(
            [padded[:, :, 1 + i : 1 + i + h, 1 + j : 1 + j + w] for i, j in self.offsets],
            dim=2,
        )

    def forward(self, features):
        value, guide = features
        logits = self.conv1(guide) + self.res_proj(guide)
        theta = (1 + 2 * self.theta_gen(guide)).clamp(1.0, 3.0)
        att = (theta * logits).softmax(dim=1)
        att = att.pow(self.gamma.clamp(1.0, 2.0))
        att = att / (att.sum(dim=1, keepdim=True) + 1e-6)
        return (self.make_offsets(value) * att.unsqueeze(1)).sum(dim=2)
