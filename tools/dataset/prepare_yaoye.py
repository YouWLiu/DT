#!/usr/bin/env python3
"""药液异物数据集：VOC XML -> COCO JSON，固定种子 8:2 划分。

用法（在仓库根目录）:
    python tools/dataset/prepare_yaoye.py \
        --data-root dataset/药液异物数据集 \
        --out-root data/yaoye \
        --seed 42

输出:
    data/yaoye/annotations/yaoye_train.json
    data/yaoye/annotations/yaoye_test.json
    data/yaoye/split/train.txt / test.txt   （不含扩展名的文件名列表）
    data/yaoye/images/                       （默认 --copy 从 JPEGImages 拷贝 bmp）

说明:
- Releases 附件 yaoye_dataset.zip 解压后得到 Annotations/ 与 JPEGImages/。
- 原始数据里 006510、006847 两个 xml 没有对应 bmp（且是仅有的两个空标注），
  自动跳过；其余每张图至少一个目标框。
- 坐标转换与 mmdet 官方 pascal_voc 转换一致：VOC 标注是 1-based，
  转 COCO 时 x = xmin-1, y = ymin-1, w = xmax-xmin, h = ymax-ymin。
- 划分方式：固定 seed 对全部图像文件名随机打乱，前 80% 训练、后 20% 测试。
  没有官方划分文件，此划分是复现脚本的一部分，指标相对论文可能有 ±1~2 AP50
  的正常漂移。
"""

import argparse
import json
import os
import os.path as osp
import random
import shutil
import sys
import xml.etree.ElementTree as ET


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root', required=True,
                    help='解压后的数据集目录（含 Annotations/ 与 JPEGImages/）')
    ap.add_argument('--out-root', required=True, help='输出目录')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--test-frac', type=float, default=0.2)
    ap.add_argument('--no-copy', action='store_true',
                    help='不拷贝图像，仅生成标注与划分列表（便于 rsync 场景）')
    return ap.parse_args()


def voc_xml_to_records(xml_path):
    """解析单个 VOC xml，返回 (width, height, objects)。"""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find('size')
    width = int(size.find('width').text)
    height = int(size.find('height').text)
    objects = []
    for obj in root.findall('object'):
        name = obj.find('name').text.strip()
        difficult = int(obj.find('difficult').text)
        bnd = obj.find('bndbox')
        xmin = int(bnd.find('xmin').text)
        ymin = int(bnd.find('ymin').text)
        xmax = int(bnd.find('xmax').text)
        ymax = int(bnd.find('ymax').text)
        objects.append((name, difficult, xmin, ymin, xmax, ymax))
    return width, height, objects


def build_split_record(name, difficult, xmin, ymin, xmax, ymax):
    """VOC 1-based 坐标 -> COCO xywh（与 mmdet pascal_voc 转换一致）。"""
    x = xmin - 1
    y = ymin - 1
    w = xmax - xmin
    h = ymax - ymin
    return x, y, w, h, difficult


def convert(file_names, data_root, description):
    """把一组图像转成 COCO dict。"""
    images, annotations = [], []
    ann_id = 1
    for name in file_names:  # name 不含扩展名
        xml_path = osp.join(data_root, 'Annotations', name + '.xml')
        width, height, objects = voc_xml_to_records(xml_path)
        img_id = int(name)
        images.append(dict(
            id=img_id,
            file_name=name + '.bmp',
            width=width,
            height=height,
        ))
        for (cls_name, difficult, xmin, ymin, xmax, ymax) in objects:
            x, y, w, h, difficult = build_split_record(
                cls_name, difficult, xmin, ymin, xmax, ymax)
            annotations.append(dict(
                id=ann_id,
                image_id=img_id,
                category_id=1,
                bbox=[x, y, w, h],
                area=w * h,
                iscrowd=0,
                segmentation=[[x, y, x, y + h, x + w, y + h, x + w, y]],
                ignore=difficult,
            ))
            ann_id += 1
    return dict(
        info=dict(description=description),
        licenses=[],
        images=images,
        annotations=annotations,
        categories=[dict(id=1, name='1', supercategory='foreign_object')],
    )


def main():
    args = parse_args()
    data_root = args.data_root
    out_root = args.out_root

    # 收集有效的 (xml, bmp) 对，跳过缺图的 xml
    names = []
    skipped = []
    for fn in sorted(os.listdir(osp.join(data_root, 'Annotations'))):
        if not fn.endswith('.xml'):
            continue
        name = fn[:-4]
        if osp.isfile(osp.join(data_root, 'JPEGImages', name + '.bmp')):
            names.append(name)
        else:
            skipped.append(name)
    names.sort()

    # 固定种子打乱，8:2 划分
    random.seed(args.seed)
    random.shuffle(names)
    n_test = int(round(len(names) * args.test_frac))
    test_names = sorted(names[:n_test])
    train_names = sorted(names[n_test:])

    print(f'有效图像 {len(names)} 张；跳过缺图 xml：{skipped}')
    print(f'seed={args.seed} 划分：train {len(train_names)} / test {len(test_names)}')

    ann_dir = osp.join(out_root, 'annotations')
    split_dir = osp.join(out_root, 'split')
    img_dir = osp.join(out_root, 'images')
    for d in (ann_dir, split_dir, img_dir):
        os.makedirs(d, exist_ok=True)

    for split, split_names in (('train', train_names), ('test', test_names)):
        coco = convert(
            split_names, data_root,
            f'药液异物数据集 seed={args.seed} split={split}')
        out_json = osp.join(ann_dir, f'yaoye_{split}.json')
        with open(out_json, 'w') as f:
            json.dump(coco, f)
        with open(osp.join(split_dir, f'{split}.txt'), 'w') as f:
            f.write('\n'.join(split_names) + '\n')
        n_box = len(coco['annotations'])
        print(f'  {split}: {len(coco["images"])} 图 / {n_box} 框 -> {out_json}')

    if not args.no_copy:
        for name in train_names + test_names:
            src = osp.join(data_root, 'JPEGImages', name + '.bmp')
            dst = osp.join(img_dir, name + '.bmp')
            if not osp.isfile(dst):
                shutil.copy2(src, dst)
        print(f'已拷贝图像到 {img_dir}')
    else:
        print('--no-copy：未拷贝图像（请自行把 JPEGImages 同步为 images/）')


if __name__ == '__main__':
    sys.exit(main())
