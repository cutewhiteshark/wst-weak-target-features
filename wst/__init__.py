"""wst —— 弱小目标多尺度局部特征提取与选择工具箱。

模块划分：
    config   多尺度描述子定义与实验参数
    features 多尺度特征形成与特征提取（9 种描述子 x 4 个尺度 = 36 维）
    measure  数据分析：熵/互信息/相关系数/类别可分性判据
    select   特征选择（ReliefF/mRMR/SFS/SBS）与特征提取（PCA）、K-Means++
    detect   LDA 判决、ROC/AUC/P_d 评估、定位误差统计

典型用法::

    from wst import features, measure, select, detect

    X = features.extract(patch)                 # 25x25 灰度窗口 -> 36 维特征
    chosen, curve = select.sfs_with_curve(X, y, 10)
    clf = detect.LDA().fit(X_train, y_train)
    pf, pd, auc = detect.roc(clf.score(X_test), y_test)
"""

from . import config, detect, features, measure, select   # noqa: F401

__all__ = ["config", "features", "measure", "select", "detect"]
__version__ = "1.0.0"
