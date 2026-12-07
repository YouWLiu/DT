# Copyright (c) OpenMMLab. All rights reserved.
"""CrossKD 单阶段检测器基类（移植自 CrossKD 官方实现，仅调整 import 路径）。

教师模型以普通对象（非子模块）方式挂载，参数不进入 optimizer，推理时冻结。
"""

from pathlib import Path
from typing import Any, Optional, Union

import torch.nn as nn
from mmengine.config import Config
from mmengine.runner import load_checkpoint

from mmdet.models.detectors.single_stage import SingleStageDetector
from mmdet.registry import MODELS
from mmdet.utils import ConfigType, OptConfigType


@MODELS.register_module()
class CrossKDSingleStageDetector(SingleStageDetector):
    r"""CrossKD 蒸馏训练的单阶段检测器。

    Args:
        backbone (:obj:`ConfigDict` or dict): 学生 backbone 配置。
        neck (:obj:`ConfigDict` or dict): 学生 neck 配置。
        bbox_head (:obj:`ConfigDict` or dict): 学生检测头配置。
        teacher_config (:obj:`ConfigDict` | dict | str | Path): 教师模型
            config 路径或 config 对象。
        teacher_ckpt (str, optional): 教师模型权重路径。
        kd_cfg (dict): 蒸馏损失配置，含 ``loss_cls_kd``、``loss_reg_kd``、
            可选 ``loss_feat_kd`` 与 ``reused_teacher_head_idx``。
        train_cfg (:obj:`ConfigDict` or dict, optional): 训练配置。
        test_cfg (:obj:`ConfigDict` or dict, optional): 测试配置。
        data_preprocessor (:obj:`ConfigDict` or dict, optional): 输入预处理。
    """

    def __init__(
        self,
        backbone: ConfigType,
        neck: ConfigType,
        bbox_head: ConfigType,
        teacher_config: Union[ConfigType, str, Path],
        teacher_ckpt: Optional[str] = None,
        kd_cfg: OptConfigType = None,
        train_cfg: OptConfigType = None,
        test_cfg: OptConfigType = None,
        data_preprocessor: OptConfigType = None,
    ) -> None:
        super().__init__(
            backbone=backbone,
            neck=neck,
            bbox_head=bbox_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor)
        # 构建教师模型并加载权重
        if isinstance(teacher_config, (str, Path)):
            teacher_config = Config.fromfile(teacher_config)
        self.teacher = MODELS.build(teacher_config['model'])
        if teacher_ckpt is not None:
            load_checkpoint(self.teacher, teacher_ckpt, map_location='cpu')
        # 教师不参与训练
        self.freeze(self.teacher)
        self.loss_cls_kd = MODELS.build(kd_cfg['loss_cls_kd'])
        self.loss_reg_kd = MODELS.build(kd_cfg['loss_reg_kd'])
        self.with_feat_distill = False
        if kd_cfg.get('loss_feat_kd', None):
            self.loss_feat_kd = MODELS.build(kd_cfg['loss_feat_kd'])
            self.with_feat_distill = True
        self.reused_teacher_head_idx = kd_cfg['reused_teacher_head_idx']

    @staticmethod
    def freeze(model: nn.Module):
        """冻结教师模型。"""
        model.eval()
        for param in model.parameters():
            param.requires_grad = False

    def cuda(self, device=None):
        """teacher 是普通对象，cuda/to/train 时需要手动同步其设备。"""
        self.teacher.cuda(device=device)
        return super().cuda(device=device)

    def to(self, device=None):
        self.teacher.to(device=device)
        return super().to(device=device)

    def train(self, mode: bool = True) -> None:
        """教师永远保持 eval 模式。"""
        self.teacher.train(False)
        super().train(mode)

    def __setattr__(self, name: str, value: Any) -> None:
        """阻止 teacher 被注册为 nn.Module 子模块（参数不出现在
        parameters()/modules() 里）。"""
        if name == 'teacher':
            object.__setattr__(self, name, value)
        else:
            super().__setattr__(name, value)
