"""全局配置：多尺度描述子定义与实验参数。

本文件只保留与算法本身相关的常量；数据路径由使用者的脚本自行指定。
"""

from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------- 尺度与窗口
PATCH = 25                            # 样本窗口边长 / px（奇数）
TARGET_SCALES = (0.6, 1.2, 2.4, 3.6)  # 高斯尺度 sigma / px

# ---------------------------------------------------------------- 特征选择 / 提取
N_FEAT_SEL = 10                       # 特征选择保留维数
PCA_DIM = 2                           # PCA 输出维数
SEED = 20261


@dataclass(frozen=True)
class Desc:
    """一种特征描述子。"""

    key: str
    cn: str
    cn_long: str


DESCRIPTORS: tuple[Desc, ...] = (
    Desc("peak", "峰值", "窗口内最高的 3 个像素灰度均值"),
    Desc("cnr", "对比度噪声比", "(峰值-中值)/稳健标准差"),
    Desc("dog", "中心环绕差", "内盘与外围环带均值之差（DoG 响应）"),
    Desc("log", "高斯拉普拉斯响应", "尺度归一化 LoG 峰值"),
    Desc("grad", "梯度能量", "Sobel 梯度幅值的均方根"),
    Desc("lvar", "局部方差", "5x5 邻域方差的均值"),
    Desc("lent", "局部熵", "窗口内 8 级灰度直方图的香农熵"),
    Desc("lcm", "局部对比度测度", "八邻域块差的最小值（LCM 峰值）"),
    Desc("anis", "各向异性", "结构张量特征值之比"),
)

# 36 维特征名：9 种描述子 x 4 个尺度，同名跨尺度连续排列
FEATURE_NAMES: list[str] = [
    f"{d.key}_s{k + 1}" for d in DESCRIPTORS for k in range(len(TARGET_SCALES))
]

DESC_BY_KEY = {d.key: d for d in DESCRIPTORS}


def feature_label(name: str) -> str:
    """特征名 -> 中文标签，例如 peak_s1 -> 峰值/sigma=0.6。"""
    key, _, s = name.partition("_s")
    k = int(s) - 1
    return f"{DESC_BY_KEY[key].cn}/sigma={TARGET_SCALES[k]}"
