"""特征选择与特征提取（对应"特征选择"＋"特征提取"两环）。

    判据   : 类内类间距离 J（config 中的 measure.class_distance）、互信息；
    搜索   : ReliefF（随机类）、mRMR（互信息增量式）、
             顺序前进 SFS / 顺序后退 SBS（次优搜索）；
    提取   : PCA / K-L 变换把选中特征压到 2 维；
    聚类   : K-Means++（用于数据约减：以少数簇原型代表样本分布）。
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from . import measure


# ---------------------------------------------------------------- 归一化
def standardize(feats: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = feats.mean(axis=0)
    sd = feats.std(axis=0) + 1e-12
    return (feats - mu) / sd, mu, sd


# ---------------------------------------------------------------- ReliefF
def relieff(feats: np.ndarray, labels: np.ndarray, k: int = 8, seed: int = 0) -> np.ndarray:
    """ReliefF 权重：同类近邻特征差异越大权越低，异类近邻差异越大权越高。"""
    rng = np.random.default_rng(seed)
    n, d = feats.shape
    w = np.zeros(d)
    dist = cdist(feats, feats)
    np.fill_diagonal(dist, np.inf)
    prior = {c: (labels == c).mean() for c in (0, 1)}
    for i in range(n):
        order = np.argsort(dist[i])
        hits = [j for j in order if labels[j] == labels[i]][:k]
        misses = [j for j in order if labels[j] != labels[i]][:k]
        for j in hits:
            w -= np.abs(feats[i] - feats[j]) / (k * n)
        for c in (0, 1):
            if c == labels[i]:
                continue
            mc = [j for j in order if labels[j] == c][:k]
            for j in mc:
                w += prior[c] / (1 - prior[c]) * np.abs(feats[i] - feats[j]) / (k * n)
    del rng
    return w


# ---------------------------------------------------------------- mRMR
def mrmr(feats: np.ndarray, labels: np.ndarray, n_sel: int, k_bins: int = 8) -> list[int]:
    """最大相关最小冗余：贪心最大化 I(f;y) − (1/|S|)Σ I(f;fs)。"""
    d = feats.shape[1]
    rel = np.array([measure.mutual_info(feats[:, i], labels, k_bins) for i in range(d)])
    red = np.zeros((d, d))
    for i in range(d):
        for j in range(i + 1, d):
            v = measure.mutual_info(feats[:, i], feats[:, j], k_bins)
            red[i, j] = red[j, i] = v
    chosen: list[int] = [int(np.argmax(rel))]
    while len(chosen) < n_sel:
        best, best_score = -1, -np.inf
        for i in range(d):
            if i in chosen:
                continue
            score = rel[i] - red[i, chosen].mean()
            if score > best_score:
                best, best_score = i, score
        chosen.append(best)
    return chosen


# ---------------------------------------------------------------- 顺序搜索
def sfs(feats: np.ndarray, labels: np.ndarray, n_sel: int) -> list[int]:
    """顺序前进法：每次加入使类内类间距离判据增量最大的特征。"""
    return sfs_with_curve(feats, labels, n_sel)[0]


def sfs_with_curve(feats: np.ndarray, labels: np.ndarray, n_sel: int) -> tuple[list[int], list[float]]:
    """同 sfs，另外返回每一步的判据值（用于画"判据-维数"曲线）。"""
    chosen: list[int] = []
    curve: list[float] = []
    while len(chosen) < n_sel:
        best, best_j = -1, -np.inf
        for i in range(feats.shape[1]):
            if i in chosen:
                continue
            j = measure.class_distance(feats[:, chosen + [i]], labels)
            if j > best_j:
                best, best_j = i, j
        chosen.append(best)
        curve.append(best_j)
    return chosen, curve


def sbs(feats: np.ndarray, labels: np.ndarray, n_sel: int) -> list[int]:
    """顺序后退法：每次删去使判据损失最小的特征，直到剩 n_sel 维。"""
    keep = list(range(feats.shape[1]))
    while len(keep) > n_sel:
        best, best_j = None, -np.inf
        for i in keep:
            rest = [j for j in keep if j != i]
            j = measure.class_distance(feats[:, rest], labels)
            if j > best_j:
                best, best_j = i, j
        keep.remove(best)
    return keep


# ---------------------------------------------------------------- PCA / K-L
def pca(feats: np.ndarray, dim: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """K-L 变换：返回 (投影坐标, 主成分方向, 各主成分解释方差比)。"""
    x, mu, _ = standardize(feats)
    cov = np.cov(x, rowvar=False, bias=True)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    comp = vecs[:, :dim]
    return x @ comp, comp, vals / vals.sum()


# ---------------------------------------------------------------- K-Means++
def kmeans(feats: np.ndarray, k: int = 2, n_iter: int = 100, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """K-Means++（关键课堂内容）：返回 (簇标号, 簇中心)。"""
    rng = np.random.default_rng(seed)
    n = len(feats)
    centers = [feats[rng.integers(n)]]
    for _ in range(k - 1):
        d2 = np.min(cdist(feats, np.array(centers)) ** 2, axis=1)
        p = d2 / d2.sum() if d2.sum() > 0 else np.ones(n) / n
        centers.append(feats[rng.choice(n, p=p)])
    centers = np.array(centers)
    for _ in range(n_iter):
        lab = np.argmin(cdist(feats, centers), axis=1)
        new = np.array([feats[lab == c].mean(axis=0) if np.any(lab == c) else centers[c] for c in range(k)])
        if np.allclose(new, centers):
            break
        centers = new
    return lab, centers
