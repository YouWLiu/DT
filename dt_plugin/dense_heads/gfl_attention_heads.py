# Copyright (c) DT contributors. All rights reserved.
"""带注意力模块的 GFL 检测头（教师网络用，论文消融实验的四个变体）。

结构 = 官方 GFLHead + 在塔入口（即 FPN 特征融合输出之后，与论文描述一致）
接一个可训练的注意力模块。原仓库把注意力实例写在 forward_single 里、每次
前向新建且参数不参与训练（见 dt_plugin/attention.py 模块注释），移植时按
作者要求改为正式注册的可训练子模块。
"""

from typing import Sequence, Tuple

from torch import Tensor

from mmdet.models.dense_heads.gfl_head import GFLHead
from mmdet.registry import MODELS

from ..attention import CBAMBlock, PSA, SEAttention, SimAM


class _GFLAttentionHead(GFLHead):
    """公共基类：FPN 输出特征先过一个可训练注意力，再进 cls/reg 两座塔。"""

    attention_channels = 256
    attention_reduction = 8

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.attention = self._build_attention()

    def _build_attention(self):
        raise NotImplementedError

    def forward_single(self, x: Tensor, scale) -> Tuple[Tensor, Tensor]:
        x = self.attention(x)
        cls_feat = x
        reg_feat = x
        for cls_conv in self.cls_convs:
            cls_feat = cls_conv(cls_feat)
        for reg_conv in self.reg_convs:
            reg_feat = reg_conv(reg_feat)
        cls_score = self.gfl_cls(cls_feat)
        bbox_pred = scale(self.gfl_reg(reg_feat)).float()
        return cls_score, bbox_pred


@MODELS.register_module()
class GFLSEHead(_GFLAttentionHead):
    """GFL 头 + SE 注意力（论文最终方案）。"""

    def _build_attention(self):
        return SEAttention(
            channel=self.attention_channels,
            reduction=self.attention_reduction)


@MODELS.register_module()
class GFLsimAMHead(_GFLAttentionHead):
    """GFL 头 + simAM 注意力（消融对照）。"""

    def _build_attention(self):
        return SimAM()


@MODELS.register_module()
class GFLCBAMHead(_GFLAttentionHead):
    """GFL 头 + CBAM 注意力（消融对照）。"""

    def _build_attention(self):
        return CBAMBlock(
            channel=self.attention_channels,
            reduction=self.attention_reduction)


@MODELS.register_module()
class GFLPSAHead(_GFLAttentionHead):
    """GFL 头 + PSA 注意力（消融对照）。"""

    def _build_attention(self):
        return PSA(
            channel=self.attention_channels,
            reduction=self.attention_reduction)
