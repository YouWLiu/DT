# Copyright (c) DT contributors. All rights reserved.
"""ResNet1：带输入噪声注入的 ResNet（学生网络鲁棒性训练，论文方法之一）。

原仓库把官方 ResNet 整体复制成 ResNet1 再在 forward 里加噪声；移植后改为
直接继承官方 ResNet，只重写 ``forward``。噪声实现与原仓库一致：
    x += randn(B, C, 1, 1) * mean_offset    # 逐通道均值偏移
    x += randn_like(x) * gaussian           # 逐元素高斯噪声
原仓库还有一个 salt_pepper 参数，但 add_noise 里从未真正使用（只算了没加），
移植时删除。原仓库训练和测试都会加噪声，按作者确认改为仅训练时加噪。
"""

import torch
from mmdet.models.backbones import ResNet
from mmdet.registry import MODELS


@MODELS.register_module()
class ResNet1(ResNet):
    """ResNet + 输入噪声注入（仅训练阶段生效）。

    Args:
        mean_offset (float): 逐通道均值偏移噪声的幅度。默认 0.005。
        gaussian (float): 逐元素高斯噪声的标准差。默认 0.005。
    """

    def __init__(self, mean_offset: float = 0.005, gaussian: float = 0.005,
                 **kwargs):
        super().__init__(**kwargs)
        self.mean_offset = mean_offset
        self.gaussian = gaussian

    def forward(self, x):
        if self.training and (self.mean_offset > 0 or self.gaussian > 0):
            noise = torch.randn(x.size(0), x.size(1), 1, 1,
                                device=x.device) * self.mean_offset
            noise = noise + torch.randn_like(x) * self.gaussian
            x = x + noise
        return super().forward(x)
