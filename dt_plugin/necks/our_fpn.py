# Copyright (c) DT contributors. All rights reserved.
"""OurFPN：普通 FPN 骨架 + top-down 路径的语义上采样（论文「特征差异增强」）。

与原仓库（FPN_CARAFE 整体复制版 OurFPN）的两点差异及依据：
1. top-down 上采样用 dt_plugin 的 OurCARAFEPack（注册名 'carafe'，CARAFE +
   论文 3.2 节的深度阶梯式编码器，delta 初始化）；extra levels 走普通 FPN 的
   add_extra_convs='on_output' 路径，不再像 FPN_CARAFE 那样把 P6/P7 原始
   lateral 反馈进 top-down 融合。复现实验证明后一种反馈会在本数据集（异物
   只有几个像素，P6/P7 上全是噪声）上彻底破坏 GFL 的分数自举：无论 uniform
   还是 delta 核初始化、甚至纯 nearest 上采样，教师从头训到尾 mAP50≈0；而
   普通 FPN 同数据 AP50 45.6（论文 43.3）。论文对特征差异增强的描述是「融合
   路径中的上采样替换为语义上采样」，本实现保留该语义、去掉噪声反馈。
2. 尺寸对齐沿用 FPN_CARAFE 的 slice_as 处理（CARAFE ×2 输出与 lateral 可能
   相差 1px）。
"""

import torch.nn.functional as F
from mmengine.model import ModuleList
from mmengine.registry import MODELS

from mmdet.models.necks.fpn import FPN


@MODELS.register_module()
class OurFPN(FPN):
    """普通 FPN + top-down 语义上采样（OurCARAFEPack）。

    Args:
        upsample_cfg (dict): 传给 OurCARAFEPack 的配置（type='carafe' 会解析
            到 dt_plugin 注册的 OurCARAFEPack）。
        其余参数与普通 FPN 一致；add_extra_convs 默认 'on_output'。
    """

    def __init__(self,
                 upsample_cfg=dict(
                     type='carafe',
                     up_kernel=5,
                     up_group=1,
                     encoder_kernel=3,
                     encoder_dilation=1),
                 **kwargs):
        kwargs.setdefault('add_extra_convs', 'on_output')
        self.our_upsample_cfg = upsample_cfg.copy()
        super().__init__(**kwargs)
        # top-down 步数 = 参与融合的 backbone 层数 - 1（P5→P4→P3）
        self.upsample_packs = ModuleList()
        for _ in range(len(self.lateral_convs) - 1):
            cfg_ = self.our_upsample_cfg.copy()
            cfg_.update(channels=self.out_channels, scale_factor=2)
            self.upsample_packs.append(MODELS.build(cfg_))

    def forward(self, inputs):
        """与普通 FPN 相同，仅把 F.interpolate 换成 OurCARAFEPack。"""
        assert len(inputs) == len(self.in_channels)

        # build laterals
        laterals = [
            lateral_conv(inputs[i + self.start_level])
            for i, lateral_conv in enumerate(self.lateral_convs)
        ]

        # build top-down path：F.interpolate 换成 OurCARAFEPack
        used_backbone_levels = len(laterals)
        for i in range(used_backbone_levels - 1, 0, -1):
            prev_shape = laterals[i - 1].shape[2:]
            up = self.upsample_packs[i - 1](laterals[i])
            if up.shape[-2:] != prev_shape:
                # 与 FPN_CARAFE 的 slice_as 一致：截到 lateral 尺寸
                up = up[:, :, :prev_shape[0], :prev_shape[1]]
            laterals[i - 1] = laterals[i - 1] + up

        # build outputs：与普通 FPN 完全一致
        outs = [
            self.fpn_convs[i](laterals[i]) for i in range(used_backbone_levels)
        ]
        if self.num_outs > len(outs):
            if not self.add_extra_convs:
                for i in range(self.num_outs - used_backbone_levels):
                    outs.append(F.max_pool2d(outs[-1], 1, stride=2))
            else:
                if self.add_extra_convs == 'on_input':
                    extra_source = inputs[self.backbone_end_level - 1]
                elif self.add_extra_convs == 'on_lateral':
                    extra_source = laterals[-1]
                elif self.add_extra_convs == 'on_output':
                    extra_source = outs[-1]
                else:
                    raise NotImplementedError
                outs.append(self.fpn_convs[used_backbone_levels](extra_source))
                for i in range(used_backbone_levels + 1, self.num_outs):
                    if self.relu_before_extra_convs:
                        outs.append(self.fpn_convs[i](F.relu(outs[-1])))
                    else:
                        outs.append(self.fpn_convs[i](outs[-1]))
        return tuple(outs)
