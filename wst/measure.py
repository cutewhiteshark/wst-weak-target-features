"""数据分析与可分性度量（对应"数据分析"一环）。

包含课程中的三组工具：
    信息论   —— 香农熵、互信息（用于 mRMR 特征选择与冗余性分析）；
    散度分析 —— 协方差、相关系数（用于判断特征间的冗余度）；
    可分性判据 —— 类内类间距离、Bhattacharyya 距离、散度、Mahalanobis 距离。
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- 信息论
def entropy(discrete: np.ndarray) -> float:
    """香农熵 / bit。"""
    if discrete.size == 0:
        return 0.0
    p = np.bincount(discrete).astype(np.float64)
    p = p[p > 0] / discrete.size
    return float(-(p * np.log2(p)).sum())


def quantize(x: np.ndarray, k: int = 8) -> np.ndarray:
    """等频离散化到 k 级（互信息对分箱敏感，等频更稳）。"""
    x = np.asarray(x, dtype=np.float64)
    if np.unique(x).size <= k:
        return np.unique(x, return_inverse=True)[1]
    qs = np.quantile(x, np.linspace(0, 1, k + 1)[1:-1])
    codes = np.digitize(x, qs)
    return np.unique(codes, return_inverse=True)[1]


def mutual_info(x: np.ndarray, y: np.ndarray, k: int = 8) -> float:
    """互信息 I(X;Y) = H(X) + H(Y) − H(X,Y) / bit。"""
    xi = quantize(x, k)
    yi = quantize(y, k)
    joint = xi * (yi.max() + 1) + yi
    return max(entropy(xi) + entropy(yi) - entropy(joint), 0.0)


def correlation_matrix(feats: np.ndarray) -> np.ndarray:
    """特征间 Pearson 相关系数矩阵（散度分析）。"""
    f = feats - feats.mean(axis=0)
    s = f.std(axis=0) + 1e-12
    return (f / s).T @ (f / s) / max(len(feats) - 1, 1)


# ---------------------------------------------------------------- 可分性判据
def _class_stats(feats: np.ndarray, labels: np.ndarray) -> list[tuple[float, np.ndarray, np.ndarray]]:
    feats = np.atleast_2d(feats.T).T          # 保证 (n, d)，d=1 时也稳定
    out = []
    for c in (0, 1):
        x = feats[labels == c]
        out.append((len(x) / len(feats), x.mean(axis=0),
                    np.atleast_2d(np.cov(x, rowvar=False, bias=True))))
    return out


def class_distance(feats: np.ndarray, labels: np.ndarray) -> float:
    """类内类间距离判据 J = tr(Sb)/tr(Sw)，越大越可分。"""
    stats = _class_stats(feats, labels)
    m = sum(p * mu for p, mu, _ in stats)
    sb = sum(p * np.outer(mu - m, mu - m) for p, mu, _ in stats)
    sw = sum(p * s for p, _, s in stats)
    return float(np.trace(sb) / (np.trace(sw) + 1e-12))


def bhattacharyya(feats: np.ndarray, labels: np.ndarray) -> float:
    """正态假设下的 Bhattacharyya 距离 J_B。"""
    (p1, m1, s1), (p2, m2, s2) = _class_stats(feats, labels)
    s = 0.5 * (s1 + s2) + 1e-9 * np.eye(feats.shape[1])
    d = m1 - m2
    term1 = float(0.125 * (d @ np.linalg.pinv(s) @ d))
    det = np.linalg.det(s) / np.sqrt(max(np.linalg.det(s1 + 1e-9 * np.eye(2)), 1e-30) *
                         max(np.linalg.det(s2 + 1e-9 * np.eye(2)), 1e-30))
    return float(term1 + 0.5 * np.log(max(det, 1e-30)))


def divergence(feats: np.ndarray, labels: np.ndarray) -> float:
    """散度 J_D（两类平均可分信息之和）。"""
    _, m1, s1 = _class_stats(feats, labels)[0]
    _, m2, s2 = _class_stats(feats, labels)[1]
    d = (m1 - m2).reshape(-1, 1)
    a = np.linalg.pinv(s1 + 1e-9 * np.eye(len(m1)))
    b = np.linalg.pinv(s2 + 1e-9 * np.eye(len(m1)))
    t1 = 0.5 * float((d.T @ (a + b) @ d).ravel()[0])
    t2 = 0.5 * float(np.trace(a @ s2 + b @ s1 - 2 * np.eye(len(m1))))
    return float(t1 + t2)


def mahalanobis(feats: np.ndarray, labels: np.ndarray) -> float:
    """两类协方差相等时的 Mahalanobis 距离 J_M。"""
    _, m1, s1 = _class_stats(feats, labels)[0]
    _, m2, s2 = _class_stats(feats, labels)[1]
    s = 0.5 * (s1 + s2) + 1e-9 * np.eye(len(m1))
    d = m1 - m2
    return float((d @ np.linalg.pinv(s) @ d).ravel()[0])
