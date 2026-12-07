#!/usr/bin/env python3
"""特征热力图可视化：把指定层的特征图按通道求和归一化，以 JET 伪彩色叠加原图。

用法:
    python tools/heatmap.py CONFIG CHECKPOINT --images a.bmp b.bmp \
        --out-dir heatmap_out [--level 0] [--target neck|backbone] [--device cuda:0]

--target neck 时 --level 选 FPN 输出层（0=P3 最高分辨率）。
"""

import argparse
import os
import os.path as osp
import sys

# 把仓库根目录加入 sys.path，保证 custom_imports 能导入 dt_plugin
sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

import cv2
import mmcv
import numpy as np
import torch
from mmengine.config import Config, DictAction
from mmengine.dataset import Compose
from mmengine.registry import init_default_scope

from mmdet.registry import MODELS
from mmdet.utils import register_all_modules


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('checkpoint')
    ap.add_argument('--images', nargs='+', required=True)
    ap.add_argument('--out-dir', default='heatmap_out')
    ap.add_argument('--level', type=int, default=0,
                    help='FPN 输出层序号，0 = P3（最高分辨率）')
    ap.add_argument('--target', default='neck', choices=['backbone', 'neck'])
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--cfg-options', nargs='+', action=DictAction,
                    help='覆盖 config 的键值对')
    return ap.parse_args()


def to_heatmap_overlay(feat: torch.Tensor, img: np.ndarray,
                       alpha: float = 0.5) -> np.ndarray:
    """特征图 (C,H,W) -> 通道求和 -> min-max 归一化 -> JET 伪彩色叠加。"""
    fmap = feat.sum(dim=0).cpu().numpy()
    fmap = (fmap - fmap.min()) / (fmap.max() - fmap.min() + 1e-8)
    heatmap = cv2.applyColorMap((fmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    overlay = (heatmap * alpha + img * (1 - alpha)).astype(np.uint8)
    return overlay


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    init_default_scope(cfg.get('default_scope', 'mmdet'))
    register_all_modules(init_default_scope=False)

    model = MODELS.build(cfg.model)
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    model.load_state_dict(
        checkpoint.get('state_dict', checkpoint), strict=False)
    model.to(args.device).eval()

    pipeline = Compose(cfg.test_dataloader.dataset.pipeline)

    captured = {}

    def make_hook(name):
        def hook(module, inputs, output):
            captured[name] = output
        return hook

    target_module = model.neck if args.target == 'neck' else model.backbone
    handle = target_module.register_forward_hook(make_hook(args.target))

    for img_path in args.images:
        data = pipeline(dict(img_path=img_path, img_id=0))
        data['inputs'] = data['inputs'].unsqueeze(0)
        data['data_samples'] = [data['data_samples']]
        with torch.no_grad():
            model.test_step(data)

        feat = captured[args.target]
        if args.target == 'neck':
            assert isinstance(feat, (tuple, list)), \
                'neck 输出应为多层特征 tuple'
            assert 0 <= args.level < len(feat), \
                f'level {args.level} 超出范围 (0-{len(feat) - 1})'
            feat = feat[args.level]
        img = mmcv.imread(img_path, channel_order='rgb')
        overlay = to_heatmap_overlay(feat[0], img)
        out_path = osp.join(
            args.out_dir,
            f'heatmap_{args.target}{args.level}_' + osp.basename(img_path))
        mmcv.imwrite(overlay, out_path)
        print('已保存:', out_path)

    handle.remove()


if __name__ == '__main__':
    main()
