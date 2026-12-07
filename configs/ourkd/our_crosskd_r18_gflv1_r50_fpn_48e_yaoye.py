# 学生完整方法：ResNet1（R18+训练期噪声）+ FPN + GFL 头 + CrossKD 残差蒸馏
# 教师 = configs/our/our_r50_fpn_ms-2x_coco.py 的最优权重；save_best 文件名
# 带 epoch 后缀，以教师输出目录下的实际文件名为准
# 训练 48 epochs，里程碑 [32, 44]，batch 4
default_scope = 'mmdet'
custom_imports = dict(imports=['dt_plugin'], allow_failed_imports=False)

_base_ = [
    '../_base_/datasets/yaoye.py',
    '../_base_/schedules/schedule_1x.py',
    '../_base_/default_runtime.py',
]

teacher_ckpt = 'work_dirs/teacher/best_coco_bbox_mAP_50_epoch_58.pth'  # noqa

model = dict(
    type='CrossKDGFL',
    data_preprocessor=dict(
        type='DetDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_size_divisor=32),
    teacher_config='configs/our/our_r50_fpn_ms-2x_coco.py',
    teacher_ckpt=teacher_ckpt,
    backbone=dict(
        type='ResNet1',
        depth=18,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        frozen_stages=1,
        norm_cfg=dict(type='BN', requires_grad=True),
        norm_eval=True,
        style='pytorch',
        mean_offset=0.005,
        gaussian=0.005,
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet18')),
    neck=dict(
        type='FPN',
        in_channels=[64, 128, 256, 512],
        out_channels=256,
        start_level=1,
        add_extra_convs='on_output',
        num_outs=5),
    bbox_head=dict(
        type='GFLHead',
        num_classes=1,
        in_channels=256,
        stacked_convs=4,
        feat_channels=256,
        anchor_generator=dict(
            type='AnchorGenerator',
            ratios=[1.0],
            octave_base_scale=8,
            scales_per_octave=1,
            strides=[8, 16, 32, 64, 128]),
        loss_cls=dict(
            type='QualityFocalLoss',
            use_sigmoid=True,
            beta=2.0,
            loss_weight=1.0),
        loss_dfl=dict(type='DistributionFocalLoss', loss_weight=0.25),
        reg_max=16,
        loss_bbox=dict(type='GIoULoss', loss_weight=2.0)),
    kd_cfg=dict(
        loss_cls_kd=dict(type='KDQualityFocalLoss', beta=1, loss_weight=1.0),
        loss_reg_kd=dict(
            type='KDKLDivLoss',
            class_reduction='sum',
            T=1,
            loss_weight=4.0),
        reused_teacher_head_idx=3),
    train_cfg=dict(
        assigner=dict(type='ATSSAssigner', topk=9),
        allowed_border=-1,
        pos_weight=-1,
        debug=False),
    test_cfg=dict(
        nms_pre=1000,
        min_bbox_size=0,
        score_thr=0.05,
        nms=dict(type='nms', iou_threshold=0.6),
        max_per_img=100))

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='SGD', lr=0.001, momentum=0.9, weight_decay=0.0001))

max_epochs = 48
param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0,
         end=500),
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[32, 44],
        gamma=0.1)
]
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs,
                 val_interval=1)

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        save_best='coco/bbox_mAP_50',
        rule='greater'))

train_dataloader = dict(batch_size=4, num_workers=8)

# 固定随机种子（mmdet 3.x 通过 randomness 配置传递）
randomness = dict(seed=0, deterministic=False)
