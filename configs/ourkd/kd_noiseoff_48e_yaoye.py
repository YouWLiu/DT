# 消融：去掉学生噪声注入（表4「随机噪声」行的对照），其余与完整方法一致
_base_ = "./our_crosskd_r18_gflv1_r50_fpn_48e_yaoye.py"
model = dict(
    backbone=dict(
        _delete_=True,
        type="ResNet",
        depth=18,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        frozen_stages=1,
        norm_cfg=dict(type="BN", requires_grad=True),
        norm_eval=True,
        style="pytorch",
        init_cfg=dict(type="Pretrained", checkpoint="torchvision://resnet18")))
