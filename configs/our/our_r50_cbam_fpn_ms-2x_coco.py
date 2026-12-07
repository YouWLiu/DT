# 教师网络注意力消融变体：GFLCBAMHead（对应论文表2 ours+cbam 行）
_base_ = './our_r50_fpn_ms-2x_coco.py'
model = dict(bbox_head=dict(type='GFLCBAMHead'))
