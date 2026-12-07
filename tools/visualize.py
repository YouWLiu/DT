#!/usr/bin/env python3
"""检测结果可视化：对若干张图跑测试 pipeline 并保存画框结果。

用法:
    python tools/visualize.py CONFIG CHECKPOINT --images a.bmp b.bmp \
        --out-dir vis_out [--score-thr 0.3] [--device cuda:0]
"""

import argparse
import os
import os.path as osp
import sys

# 把仓库根目录加入 sys.path，保证 custom_imports 能导入 dt_plugin
sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

import mmcv
import torch
from mmengine.config import Config, DictAction
from mmengine.dataset import Compose
from mmengine.registry import init_default_scope

from mmdet.registry import MODELS
from mmdet.utils import register_all_modules
from mmdet.visualization import DetLocalVisualizer


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('checkpoint')
    ap.add_argument('--images', nargs='+', required=True)
    ap.add_argument('--out-dir', default='vis_out')
    ap.add_argument('--score-thr', type=float, default=0.3)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--cfg-options', nargs='+', action=DictAction,
                    help='覆盖 config 的键值对')
    return ap.parse_args()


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

    visualizer = DetLocalVisualizer(vis_backends=[], name='vis')
    for img_path in args.images:
        data = pipeline(dict(img_path=img_path, img_id=0))
        data['inputs'] = data['inputs'].unsqueeze(0)
        data['data_samples'] = [data['data_samples']]
        with torch.no_grad():
            result = model.test_step(data)[0]
        img = mmcv.imread(img_path, channel_order='rgb')
        visualizer.add_datasample(
            osp.basename(img_path),
            img,
            data_sample=result,
            draw_pred=True,
            show=False,
            out_file=osp.join(
                args.out_dir, 'det_' + osp.basename(img_path) + '.png'),
            pred_score_thr=args.score_thr)
        print('已保存:', osp.join(args.out_dir,
                                 'det_' + osp.basename(img_path) + '.png'))


if __name__ == '__main__':
    main()
