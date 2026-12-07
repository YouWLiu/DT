# 消融：表2「PKD」行——CrossKD + PKD 特征蒸馏（PKDLoss, w=6.0，接线与旧仓库
# crosskd+pkd 样例一致），教师与本方法相同
_base_ = "./our_crosskd_r18_gflv1_r50_fpn_48e_yaoye.py"
model = dict(
    kd_cfg=dict(loss_feat_kd=dict(type="PKDLoss", loss_weight=6.0)))
