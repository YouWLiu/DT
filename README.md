# FDE-Net：特征差异增强与残差蒸馏网络结合的医药可见光图像异物检测

*Foreign object detection in pharmaceutical visible-light images using feature difference enhancement and residual distillation network*

[![DOI](https://img.shields.io/badge/DOI-10.11992%2Ftis.202311023-blue)](https://doi.org/10.11992/tis.202311023)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**刘优武**（[liuyouwu1999](https://github.com/liuyouwu1999)），张辉，孔森林（[ksl-ops](https://github.com/ksl-ops)），陶岩，李冲

《智能系统学报》（CAAI Transactions on Intelligent Systems），2025 年第 20 卷第 1 期，118–127 页 · [论文全文](https://doi.org/10.11992/tis.202311023)

基于 [MMDetection](https://github.com/open-mmlab/mmdetection) 3.x 的官方实现，含训练代码与完整数据集。

## 动态

- **2026.12**：开源训练代码与药液异物数据集，数据集附件见 [Releases](https://github.com/YouWLiu/FDE-Net/releases)。

## 简介

医药中的异物形态微弱，轻量化模型难以准确检出，高精度模型实时性又不足。本文提出教师—学生残差蒸馏框架：教师网络（ResNet-50）以基于语义的上采样替换 FPN 融合路径中的插值上采样（特征差异增强），并以 SE 注意力强化判别特征；学生网络（ResNet-18 + GFL）在训练时对输入施加随机噪声以提升高干扰场景下的鲁棒性，通过残差蒸馏从教师迁移知识。部署仅需学生网络，平均精度提升 4.1 百分点，FPS 达到 65。

<p align="center">
  <img src="resources/paper/network.jpg" width="90%" alt="网络结构"/>
</p>

特征差异增强模块：将 FPN 融合路径中的上采样替换为基于语义的上采样核预测。

<p align="center">
  <img src="resources/paper/fde.jpg" width="80%" alt="特征差异增强模块"/>
</p>

## 结果

药液异物数据集（单类异物，8:2 随机划分），训练 48 epochs、batch 4：

| 模型 | backbone | 输入尺寸 | AP50 | AP | APs | AR | ARs | params(M) | FLOPs(G) | FPS |
|---|---|---|---|---|---|---|---|---|---|---|
| 教师（R50 + 特征差异增强 + SE） | ResNet-50 | 1088×460 | **57.4** | **22.9** | **22.1** | **29.9** | **29.3** | 46.4 | 212.1 | 19 |
| 学生（本文方法，CrossKD） | ResNet-18 | 1088×460 | **53.6** | **20.2** | **19.6** | **27.8** | **27.2** | 19.1 | 154.9 | **65** |

[1] 多尺度训练（短边 480–800），测试输入 1088×460。
[2] APs、ARs 为小目标（COCO 面积 < 32² 像素）指标。

蒸馏方式消融（学生均为 R18 + GFL）：

| 蒸馏方式 | AP50 | AP | APs | AR | ARs |
|---|---|---|---|---|---|
| 不蒸馏 | 43.3 | 16.1 | 15.2 | 23.5 | 22.8 |
| PKD | 45.0 | 15.8 | 14.8 | 23.1 | 22.4 |
| LD | 42.4 | 15.5 | 14.4 | 23.8 | 23.1 |
| CKD | 52.2 | 19.2 | 18.2 | 26.7 | 26.1 |
| CKD + 注意力 + 噪声（本文） | **53.6** | **20.2** | **19.6** | **27.8** | **27.2** |

注意力消融（教师注意力类型，蒸馏框架为本文方法）：

| 教师注意力 | AP50 | AP | APs | AR | ARs |
|---|---|---|---|---|---|
| simAM | 50.9 | 18.3 | 17.2 | 25.9 | 25.2 |
| CBAM | 53.2 | 20.0 | 19.1 | 27.3 | 26.6 |
| SE（本文） | **53.6** | **20.2** | **19.6** | **27.8** | **27.2** |

模块消融（✓ 表示该模块生效）：

| 语义上采样 | 注意力 | 随机噪声 | AP50 | APs | AR | ARs |
|---|---|---|---|---|---|---|
| ✗ | ✗ | ✗ | 52.2 | 18.2 | 26.7 | 26.1 |
| ✓ | ✗ | ✗ | 52.9 | 19.0 | 27.4 | 27.1 |
| ✗ | ✓ | ✗ | 52.7 | 18.9 | 26.8 | 26.1 |
| ✗ | ✗ | ✓ | 52.3 | 18.4 | 27.5 | 26.8 |
| ✓ | ✓ | ✗ | 53.4 | 19.3 | 27.5 | 27.1 |
| ✗ | ✓ | ✓ | 52.9 | 18.9 | 27.2 | 26.7 |
| ✓ | ✗ | ✓ | 53.1 | 19.1 | 27.7 | 27.0 |
| ✓ | ✓ | ✓ | **53.6** | **19.6** | **27.8** | **27.2** |

## 数据集

药液异物数据集：灯检机采集的药液图像，单类异物标注。从
[Releases](https://github.com/YouWLiu/FDE-Net/releases) 下载 `yaoye_dataset.zip`
并解压到 `dataset/`。异物示例如下：

<p align="center">
  <img src="resources/paper/dataset.jpg" width="85%" alt="数据集示例"/>
</p>

```bash
# 1. 解压（得到 dataset/药液异物数据集/{Annotations,JPEGImages}）
unzip yaoye_dataset.zip -d dataset

# 2. VOC -> COCO 并按 8:2 划分
python tools/dataset/prepare_yaoye.py \
    --data-root dataset/药液异物数据集 \
    --out-root data/yaoye --seed 42
```

## 安装

```bash
conda create -n dt python=3.11 -y
conda activate dt

pip install numpy==1.26.4 "setuptools<81" wheel
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128  # 按本机 CUDA 选择
pip install mmengine==0.10.7
pip install opencv-python-headless pycocotools matplotlib six scipy pillow rich

# mmcv 需与 CUDA 版本匹配的源码编译（CUDA_HOME 指向本机 CUDA 工具链）
export CUDA_HOME=/path/to/cuda FORCE_CUDA=1 MMCV_WITH_OPS=1
export TORCH_CUDA_ARCH_LIST="12.0"  # 按本机 GPU 算力调整
pip install mmcv==2.1.0 --no-build-isolation

# mmdet 放在 mmcv 之后安装，避免 pip 再拉一个纯 Python 版 mmcv
pip install mmdet==3.3.0
```

## 训练与测试

```bash
# 教师网络（R50 + 特征差异增强 FPN + SE，58 epochs）
python tools/train.py configs/our/our_r50_fpn_ms-2x_coco.py --work-dir work_dirs/teacher

# 学生基线（R18，无蒸馏，48 epochs）
python tools/train.py configs/our/our_r18_fpn_ms-2x_coco.py --work-dir work_dirs/baseline

# 学生完整方法（CrossKD 残差蒸馏，48 epochs；teacher_ckpt 指向教师权重）
python tools/train.py configs/ourkd/our_crosskd_r18_gflv1_r50_fpn_48e_yaoye.py \
    --work-dir work_dirs/crosskd \
    --cfg-options model.teacher_ckpt=work_dirs/teacher/best_coco_bbox_mAP_50_epoch_58.pth

# 测试
python tools/test.py CONFIG CHECKPOINT
```

save_best 权重的文件名带 epoch 后缀（如 `best_coco_bbox_mAP_50_epoch_58.pth`），
以 `work_dirs/teacher/` 下的实际文件名为准。测试与可视化 KD 学生时需要能读到
教师权重（放到 config 默认路径，或用 `--cfg-options model.teacher_ckpt=...` 指定）。

注意力消融变体（simAM / CBAM / PSA 教师）见 `configs/our/`；
噪声消融、PKD 变体见 `configs/ourkd/`；蒸馏方式消融中的 LD 行与模块消融的
其余组合未提供独立 config。

## 可视化

```bash
# 检测框
python tools/visualize.py CONFIG CHECKPOINT --images data/yaoye/images/*.bmp --out-dir vis_out

# 特征热力图（默认 FPN P3 层）
python tools/heatmap.py CONFIG CHECKPOINT --images data/yaoye/images/*.bmp --out-dir heatmap_out
```

教师网络与本文学生在同一帧上的检测输出（`resources/vis/`，左教师、右学生）：

<p align="center">
  <img src="resources/vis/teacher/det_000529.bmp.png" width="49%" alt="教师检测示例"/>
  <img src="resources/vis/kd/det_000529.bmp.png" width="49%" alt="学生检测示例"/>
</p>

## 致谢

- [MMDetection](https://github.com/open-mmlab/mmdetection)
- [CrossKD](https://github.com/jshilong/CrossKD)，本仓库蒸馏实现的基础

## License

[MIT](LICENSE)

## 引用

如果您在工作中使用了本仓库或数据集，请引用：

```bibtex
@article{liu2025dt,
  title={特征差异增强与残差蒸馏网络结合的医药可见光图像异物检测},
  author={刘优武 and 张辉 and 孔森林 and 陶岩 and 李冲},
  journal={智能系统学报},
  volume={20},
  number={1},
  pages={118--127},
  year={2025},
  doi={10.11992/tis.202311023}
}
```
