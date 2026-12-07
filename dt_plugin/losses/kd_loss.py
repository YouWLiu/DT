# Copyright (c) DT contributors. All rights reserved.
"""残差蒸馏（CrossKD）损失。

从原 YouWLiu/DT 仓库的 mmdet/models/losses/kd_loss.py 逐行移植，仅一处调整：
带 ``class_reduction`` 的 KL 散度损失注册名由 ``KnowledgeDistillationKLDivLoss``
改为 ``KDKLDivLoss``，避免与官方 mmdet 自带的无 class_reduction 版本同名冲突；
其余逻辑（@weighted_loss 装饰器、softmax 目标、KDQualityFocalLoss 签名）与
原仓库完全一致。

注：回归蒸馏损失传入的 weight 形状为 (4M,)（每个位置 4 个方向各一份），
与分布 logits reshape 后按方向拆行的 (4M, reg_max+1) 逐行对应，广播无冲突。
"""

import functools

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from mmdet.models.losses.utils import weight_reduce_loss
from mmdet.registry import MODELS


def weighted_loss(loss_func):
    """与 mmdet.models.losses.utils.weighted_loss 等价的装饰器。

    单独复制一份是为了让本插件不依赖官方 utils 的内部行为变化。
    """

    @functools.wraps(loss_func)
    def wrapper(pred, target, weight=None, reduction='mean',
                avg_factor=None, **kwargs):
        loss = loss_func(pred, target, **kwargs)
        loss = weight_reduce_loss(loss, weight, reduction, avg_factor)
        return loss

    return wrapper


@weighted_loss
def knowledge_distillation_kl_div_loss(pred,
                                       soft_label,
                                       T,
                                       class_reduction='mean',
                                       detach_target=True):
    r"""KL 散度蒸馏损失（带按通道归约）。

    Args:
        pred (Tensor): 学生预测 logits，shape (N, n + 1)。
        soft_label (Tensor): 教师软标签 logits，shape (N, n + 1)。
        T (int): 蒸馏温度。
        class_reduction (str): 通道维归约方式，'mean' 或 'sum'。
        detach_target (bool): 是否 detach 教师目标。

    Returns:
        torch.Tensor: shape (N,)。
    """
    assert pred.size() == soft_label.size()
    target = F.softmax(soft_label / T, dim=1)
    if detach_target:
        target = target.detach()

    kd_loss = F.kl_div(
        F.log_softmax(pred / T, dim=1), target, reduction='none')
    if class_reduction == 'mean':
        kd_loss = kd_loss.mean(1)
    elif class_reduction == 'sum':
        kd_loss = kd_loss.sum(1)
    else:
        raise NotImplementedError
    return kd_loss * (T * T)


def kd_quality_focal_loss(pred,
                          target,
                          weight=None,
                          beta=1,
                          reduction='mean',
                          avg_factor=None):
    """以教师 sigmoid 分数为目标的质量焦点蒸馏损失。"""
    num_classes = pred.size(1)
    if weight is not None:
        weight = weight[:, None].repeat(1, num_classes)

    target = target.detach().sigmoid()
    loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
    focal_weight = torch.abs(pred.sigmoid() - target).pow(beta)
    loss = loss * focal_weight
    return weight_reduce_loss(loss, weight, reduction, avg_factor)


@MODELS.register_module()
class KDKLDivLoss(nn.Module):
    """带 class_reduction 的 KL 散度蒸馏损失（原仓库同名损失的移植版）。

    Args:
        class_reduction (str): 通道维归约方式，'mean' 或 'sum'。
        reduction (str): 批维归约方式。
        loss_weight (float): 损失权重。
        T (int): 蒸馏温度。
    """

    def __init__(self,
                 class_reduction='mean',
                 reduction='mean',
                 loss_weight=1.0,
                 T=10):
        super().__init__()
        assert T >= 1
        self.class_reduction = class_reduction
        self.reduction = reduction
        self.loss_weight = loss_weight
        self.T = T

    def forward(self,
                pred,
                soft_label,
                weight=None,
                avg_factor=None,
                reduction_override=None):
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (
            reduction_override if reduction_override else self.reduction)
        loss_kd = self.loss_weight * knowledge_distillation_kl_div_loss(
            pred,
            soft_label,
            weight,
            class_reduction=self.class_reduction,
            reduction=reduction,
            avg_factor=avg_factor,
            T=self.T)
        return loss_kd


@MODELS.register_module()
class KDQualityFocalLoss(nn.Module):
    """质量焦点蒸馏损失（CrossKD 的分类蒸馏损失）。

    Args:
        use_sigmoid (bool): 仅支持 True（与原仓库一致）。
        beta (float): focal 权重的幂次。
        reduction (str): 批维归约方式。
        loss_weight (float): 损失权重。
    """

    def __init__(self,
                 use_sigmoid=True,
                 beta=1.0,
                 reduction='mean',
                 loss_weight=1.0):
        super().__init__()
        assert use_sigmoid is True, 'Only sigmoid in QFL supported now.'
        self.use_sigmoid = use_sigmoid
        self.beta = beta
        self.reduction = reduction
        self.loss_weight = loss_weight

    def forward(self,
                pred,
                target,
                weight=None,
                avg_factor=None,
                reduction_override=None):
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (
            reduction_override if reduction_override else self.reduction)
        if self.use_sigmoid:
            loss = self.loss_weight * kd_quality_focal_loss(
                pred,
                target,
                weight,
                beta=self.beta,
                reduction=reduction,
                avg_factor=avg_factor)
        else:
            raise NotImplementedError
        return loss
