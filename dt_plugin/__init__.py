# Copyright (c) DT contributors. All rights reserved.
"""dt_plugin：论文《特征差异增强与残差蒸馏网络结合的医药可见光图像异物检测》
在 mmdet 3.x 上的自定义模块包。

在 config 里加下面两行即可挂载全部自定义模块（不改 mmdet 源码）：

    custom_imports = dict(imports=['dt_plugin'], allow_failed_imports=False)

导入本包会把 ``OurCARAFEPack`` 注册到 mmengine MODELS 注册表的 'carafe'
名字下（覆盖 mmcv stock CARAFEPack），因此 ``FPN_CARAFE`` 的
``upsample_cfg=dict(type='carafe', ...)`` 构建的是本包的阶梯编码器版本。
"""

import torch

# torch 2.6 起 torch.load 默认 weights_only=True，而 mmengine 0.10.7（最新版）
# 的 load_checkpoint 未显式传 weights_only，加载含非白名单对象的 checkpoint 会
# 被 torch 拒绝。本仓库的 checkpoint 均为自产可信文件，这里对未显式指定的调用
# 恢复 weights_only=False 的旧行为。
if hasattr(torch, 'load') and int(torch.__version__.split('.')[0]) >= 2:
    _orig_torch_load = torch.load

    def _torch_load_compat(*args, **kwargs):
        kwargs.setdefault('weights_only', False)
        return _orig_torch_load(*args, **kwargs)

    torch.load = _torch_load_compat  # type: ignore[assignment]

from .backbones import ResNet1  # noqa: F401
from .dense_heads import (GFLCBAMHead, GFLPSAHead, GFLSEHead,  # noqa: F401
                          GFLsimAMHead)
from .detectors import CrossKDGFL  # noqa: F401
from .losses import (KDKLDivLoss, KDQualityFocalLoss,  # noqa: F401
                     PKDLoss)
from .necks import OurCARAFEPack, OurFPN  # noqa: F401

__all__ = [
    'ResNet1', 'GFLSEHead', 'GFLsimAMHead', 'GFLCBAMHead', 'GFLPSAHead',
    'CrossKDGFL', 'KDKLDivLoss', 'KDQualityFocalLoss', 'PKDLoss',
    'OurCARAFEPack', 'OurFPN'
]
