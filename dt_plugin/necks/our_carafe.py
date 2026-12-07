# Copyright (c) DT contributors. All rights reserved.
"""特征差异增强上采样：CARAFE + 深度阶梯式语义编码器（教师 FPN 用）。

论文对教师网络 FPN 上采样的描述（3.2 节）：以 CARAFE 为基础，把生成上采样
核的浅层编码器换成「深度阶梯式提取」：
    1. 先用 1x1 卷积把特征压到 compressed_channels（对应 CARAFE 压缩层）；
    2. 按通道均分 n 份，逐级 3x3 卷积：F'_1 = Conv_1(F_1)，
       F'_i = Conv_i(F_i + F'_{i-1})（串联 + 逐级残差）；
    3. F' = L(concat(F'_1..F'_n)) + F（1x1 融合 + 残差）；
    4. 1x1 卷积输出 up_kernel^2 * scale^2 通道，重排为逐像素上采样核，
       经 pixel_shuffle + softmax 归一化后按 CARAFE 方式重组特征。

原仓库 import 的 ``mmcv.ops.our.CARAFEPack``（当时在环境里改过的 CARAFE）
没有随仓库保存下来；本文件由作者确认按论文上述描述重新实现。核归一化与
特征重组步骤与 mmcv 官方 CARAFEPack 完全一致。

注册名沿用 ``carafe``（覆盖 mmcv 的 stock CARAFEPack），因此 config 里
FPN_CARAFE 的 ``upsample_cfg=dict(type='carafe', ...)`` 会构建本模块；
只要 import 了 dt_plugin 就生效。stock mmcv 的 ``carafe_pack`` 注册名不受
影响。
"""

from typing import List

import os

import torch
import torch.nn as nn
from mmcv.ops.carafe import CARAFEPack
from mmengine.model import normal_init, xavier_init
from mmengine.registry import MODELS


@MODELS.register_module(name='carafe', force=True)
class OurCARAFEPack(CARAFEPack):
    """CARAFE 变体：内容编码器替换为论文的深度阶梯式语义提取模块。

    Args:
        channels (int): 输入特征通道数。
        scale_factor (int): 上采样倍率。
        up_kernel (int): CARAFE 重组核大小。
        up_group (int): CARAFE 分组数。
        encoder_kernel (int): 阶梯卷积核大小（论文为 3）。
        encoder_dilation (int): 阶梯卷积膨胀率。
        compressed_channels (int): 1x1 压缩后的通道数。
        stair_num (int): 阶梯级数 n（论文未披露具体值，默认 4）。
    """

    def __init__(self,
                 channels: int,
                 scale_factor: int,
                 up_kernel: int = 5,
                 up_group: int = 1,
                 encoder_kernel: int = 3,
                 encoder_dilation: int = 1,
                 compressed_channels: int = 64,
                 stair_num: int = 4):
        # 不调用父类 __init__：content_encoder 被阶梯编码器替换，其余结构相同
        nn.Module.__init__(self)
        assert compressed_channels % stair_num == 0, (
            f'compressed_channels({compressed_channels}) 需能被 '
            f'stair_num({stair_num}) 整除')
        self.channels = channels
        self.scale_factor = scale_factor
        self.up_kernel = up_kernel
        self.up_group = up_group
        self.encoder_kernel = encoder_kernel
        self.encoder_dilation = encoder_dilation
        self.compressed_channels = compressed_channels
        self.stair_num = stair_num

        self.channel_compressor = nn.Conv2d(channels, compressed_channels, 1)

        # 深度阶梯式语义提取：分组串联卷积 + 逐级残差
        group_ch = compressed_channels // stair_num
        padding = int((encoder_kernel - 1) * encoder_dilation / 2)
        self.stair_convs = nn.ModuleList([
            nn.Conv2d(
                group_ch,
                group_ch,
                encoder_kernel,
                padding=padding,
                dilation=encoder_dilation) for _ in range(stair_num)
        ])
        self.stair_fuse = nn.Conv2d(compressed_channels, compressed_channels,
                                    1)

        # 上采样核输出头：压缩为 up_kernel^2 * up_group * scale^2 通道
        kernel_out_ch = (up_kernel * up_kernel * up_group * scale_factor *
                         scale_factor)
        self.content_encoder = nn.Conv2d(compressed_channels, kernel_out_ch,
                                         1)
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                xavier_init(m, distribution='uniform')
        normal_init(self.content_encoder, std=0.001)
        # 初始核偏向中心 bin（delta 初始化）：CARAFE 原版把 content_encoder
        # 初始化为近零输出，softmax 后得到 5x5 均值模糊核；在异物只有几个像素
        # 的本数据集上，这会抹掉上采样路径里的目标信号，GFL 的分数监督无法
        # 自举（复现实验：均匀核初始化时教师从头训到尾 mAP50≈0）。给中心
        # bin 一个正偏置，使初始核近似最近邻上采样，与普通 FPN 相同的自举
        # 条件起步，随训练再学出语义核。
        center_bin = (self.up_kernel // 2 * self.up_kernel +
                      self.up_kernel // 2)
        with torch.no_grad():
            # 通道布局：ch = g·k²·α² + bin·α² + 子像素，pixel_shuffle 后
            # bin = ch // α²；对中心 bin 的全部 α² 个子像素通道加正偏置
            ch_per_group = self.content_encoder.out_channels // max(
                self.up_group, 1)
            for g_idx in range(self.up_group):
                base = g_idx * ch_per_group
                for sp in range(self.scale_factor * self.scale_factor):
                    idx = (base + center_bin * self.scale_factor *
                           self.scale_factor + sp)
                    self.content_encoder.bias[idx] = float(
                        os.environ.get('DT_DELTA_BIAS', '4.0'))

    def stair_encode(self, x: torch.Tensor) -> torch.Tensor:
        """深度阶梯式语义提取：F'_1 = Conv_1(F_1)，F'_i = Conv_i(F_i + F'_{i-1})。"""
        groups: List[torch.Tensor] = x.chunk(self.stair_num, dim=1)
        outs: List[torch.Tensor] = []
        prev = None
        for group_feat, conv in zip(groups, self.stair_convs):
            feat = group_feat if prev is None else group_feat + prev
            prev = conv(feat)
            outs.append(prev)
        fused = self.stair_fuse(torch.cat(outs, dim=1)) + x
        return fused

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        compressed_x = self.channel_compressor(x)
        encoded_x = self.stair_encode(compressed_x)
        mask = self.content_encoder(encoded_x)
        mask = self.kernel_normalizer(mask)
        return self.feature_reassemble(x, mask)
