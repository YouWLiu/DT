# Copyright (c) DT contributors. All rights reserved.
"""注意力模块集合（论文消融实验用的 SE / simAM / CBAM / PSA）。

与原 YouWLiu/DT 仓库的两处差异（移植时按作者要求修正）：
1. 原实现把注意力实例写在 ``forward_single`` 里，每次前向都新建、参数不进
   模型、从不被训练；本实现全部改为注册进模型的正式子模块，可正常训练。
2. 原实现到处硬编码 ``.to("cuda:0")``，CPU / 多卡场景会出错；本实现统一
   随模型设备走。
"""

import torch
import torch.nn as nn


class SEAttention(nn.Module):
    """Squeeze-and-Excitation 注意力（论文教师头采用的最优变体）。"""

    def __init__(self, channel=512, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class SimAM(nn.Module):
    """SimAM 无参数注意力。"""

    def __init__(self, e_lambda=1e-4):
        super().__init__()
        self.activation = nn.Sigmoid()
        self.e_lambda = e_lambda

    def __repr__(self):
        return f'{self.__class__.__name__}(lambda={self.e_lambda})'

    def forward(self, x):
        b, c, h, w = x.size()
        n = w * h - 1
        x_minus_mu_square = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        y = x_minus_mu_square / (
            4 * (x_minus_mu_square.sum(dim=[2, 3], keepdim=True) / n +
                 self.e_lambda)) + 0.5
        return x * self.activation(y)


class ChannelAttention(nn.Module):
    """CBAM 通道注意力。"""

    def __init__(self, channel, reduction=16):
        super().__init__()
        self.maxpool = nn.AdaptiveMaxPool2d(1)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.se = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channel // reduction, channel, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out = self.se(self.maxpool(x))
        avg_out = self.se(self.avgpool(x))
        return self.sigmoid(max_out + avg_out)


class SpatialAttention(nn.Module):
    """CBAM 空间注意力。"""

    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(
            2, 1, kernel_size=kernel_size, padding=kernel_size // 2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_result, _ = torch.max(x, dim=1, keepdim=True)
        avg_result = torch.mean(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([max_result, avg_result], 1)))


class CBAMBlock(nn.Module):
    """CBAM（通道 + 空间）注意力。"""

    def __init__(self, channel=512, reduction=16, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(channel=channel, reduction=reduction)
        self.sa = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x):
        return x * self.ca(x) * self.sa(x)


class PSA(nn.Module):
    """Polarized Self-Attention（SPC + SE 加权 + Softmax）。

    相比原仓库实现修复了两点：convs/se_blocks 改为 ModuleList 正式注册；
    去掉对输入张量 view 的原地写入（会污染输入特征）。
    """

    def __init__(self, channel=512, reduction=4, S=4):
        super().__init__()
        assert channel % S == 0
        self.S = S
        self.convs = nn.ModuleList([
            nn.Conv2d(channel // S, channel // S, kernel_size=2 * (i + 1) + 1,
                      padding=i + 1) for i in range(S)
        ])
        self.se_blocks = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(
                    channel // S,
                    channel // (S * reduction),
                    kernel_size=1,
                    bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(
                    channel // (S * reduction),
                    channel // S,
                    kernel_size=1,
                    bias=False),
                nn.Sigmoid(),
            ) for i in range(S)
        ])
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        b, c, h, w = x.size()
        # Step1: SPC 模块，分组过不同感受野的卷积
        spc = x.view(b, self.S, c // self.S, h, w).clone()
        for idx, conv in enumerate(self.convs):
            spc[:, idx] = conv(spc[:, idx])

        # Step2: 每组 SE 权重
        se_out = [se(spc[:, idx]) for idx, se in enumerate(self.se_blocks)]
        se_weight = torch.stack(se_out, dim=1).expand_as(spc)

        # Step3: Softmax 归一化权重
        weight = self.softmax(se_weight)

        # Step4: 加权合并
        out = spc * weight
        return out.view(b, -1, h, w)
