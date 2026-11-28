"""检测判据与性能评估。

判决器：线性判别（LDA，等价于两类协方差相等时的 Mahalanobis 距离），
以及用于对照的原始"单像素阈值"基线。

评估指标：ROC/AUC；给定虚警概率 P_f 下的检测概率 P_d；定位误差（px 与 m）。
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- 判决器
class LDA:
    """两类线性判别：score = w·x + b，w = Σ⁻¹(m₁−m₀)。"""

    def __init__(self, shrink: float = 0.1):
        self.shrink = shrink

    def fit(self, x: np.ndarray, y: np.ndarray) -> "LDA":
        x0, x1 = x[y == 0], x[y == 1]
        self.m0, self.m1 = x0.mean(axis=0), x1.mean(axis=0)
        s0 = np.atleast_2d(np.cov(x0, rowvar=False, bias=True))
        s1 = np.atleast_2d(np.cov(x1, rowvar=False, bias=True))
        s = 0.5 * (s0 + s1)
        s = (1 - self.shrink) * s + self.shrink * np.diag(np.diag(s) + 1e-9)
        self.w = np.linalg.pinv(s) @ (self.m1 - self.m0)
        self.b = -0.5 * self.w @ (self.m0 + self.m1)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        return x @ self.w + self.b


# ---------------------------------------------------------------- 指标
def roc(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """返回 (P_f, P_d, AUC)。"""
    order = np.argsort(scores)[::-1]
    s, y = scores[order], labels[order]
    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)
    n_pos = max((y == 1).sum(), 1)
    n_neg = max((y == 0).sum(), 1)
    pd = np.concatenate([[0.0], tp / n_pos])
    pf = np.concatenate([[0.0], fp / n_neg])
    auc = float(np.trapezoid(pd, pf))
    return pf, pd, auc


def pd_at_pf(pf: np.ndarray, pd: np.ndarray, target: float) -> float:
    """虚警概率不超过 target 时的最大检测概率。"""
    ok = pf <= target
    return float(pd[ok].max()) if np.any(ok) else 0.0


def threshold_at_pf(neg_scores: np.ndarray, target_pf: float) -> float:
    """由给定虚警概率反推判决阈值（用负样本分数的分位数）。"""
    if neg_scores.size == 0:
        return float("inf")
    return float(np.quantile(neg_scores, 1.0 - target_pf))


def locate_error(pred_uv: np.ndarray, true_uv: np.ndarray, gsd: float) -> dict[str, float]:
    """定位误差统计（像素与米）。"""
    d = np.hypot(pred_uv[:, 0] - true_uv[:, 0], pred_uv[:, 1] - true_uv[:, 1])
    return {
        "rmse_px": float(np.sqrt((d**2).mean())),
        "mean_px": float(d.mean()),
        "median_px": float(np.median(d)),
        "p95_px": float(np.percentile(d, 95)),
        "rmse_m": float(np.sqrt((d**2).mean()) * gsd),
        "n": float(len(d)),
    }
