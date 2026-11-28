"""多尺度特征形成与特征提取（对应"特征提取"一环）。

对每个样本窗口，先在 4 个高斯尺度 σ∈{0.6,1.2,2.4,3.6} 上做尺度归一化，
再在每个尺度上计算 9 种描述子，拼成 36 维原始特征向量：

    f = [峰值, 对比度噪声比, 中心环绕差, LoG, 梯度能量, 局部方差,
         局部熵, 局部对比度, 各向异性] × 4 个尺度

尺度归一化使同一物理目标在不同 GSD 下具有相近的"相对尺度"，
从而让后续特征选择可以跨 GSD 复用同一组权重。
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from . import config


def _robust_std(a: np.ndarray) -> float:
    med = np.median(a)
    return float(1.4826 * np.median(np.abs(a - med)) + 1e-6)


def _entropy(a: np.ndarray, bins: int = 8) -> float:
    lo, hi = float(a.min()), float(a.max())
    if hi - lo < 1e-9:
        return 0.0
    hist, _ = np.histogram(a, bins=bins, range=(lo, hi))
    p = hist.astype(np.float64) / max(hist.sum(), 1)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum() / np.log2(bins))


def _direction_means(s: np.ndarray, cy: int, cx: int, d: int, half: int = 1) -> list[float]:
    """沿 4 个轴向在 ±d 处取块均值，返回 8 个方向的均值。"""
    h, w = s.shape
    vals: list[float] = []
    for dy, dx in ((1, 0), (0, 1), (1, 1), (1, -1)):
        for sgn in (+1, -1):
            ys = [cy + sgn * dy * d + o for o in range(-half, half + 1)]
            xs = [cx + sgn * dx * d + o for o in range(-half, half + 1)]
            ys = [min(max(y, 0), h - 1) for y in ys]
            xs = [min(max(x, 0), w - 1) for x in xs]
            vals.append(float(s[np.ix_(ys, xs)].mean()))
    return vals


def descriptor_at_scale(patch: np.ndarray, sigma: float) -> dict[str, float]:
    """在单一尺度上计算 9 种描述子。"""
    s = ndi.gaussian_filter(patch, sigma, mode="reflect")
    h, w = s.shape
    cy, cx = h // 2, w // 2

    flat = np.sort(s.ravel())
    peak = float(flat[-3:].mean())
    cnr = (peak - float(np.median(s))) / _robust_std(s)

    # 中心环绕差：内盘 r<1 与环带 2..3 的均值差
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(yy - cy, xx - cx)
    inner = float(s[r <= 1.0].mean())
    ring = float(s[(r >= 2.0) & (r <= 3.0)].mean())
    dog = inner - ring

    # 尺度归一化 LoG
    log = float((-ndi.gaussian_laplace(patch, sigma) * sigma**2).max())

    gy = ndi.sobel(s, axis=0, mode="reflect")
    gx = ndi.sobel(s, axis=1, mode="reflect")
    grad = float(np.sqrt((gx**2 + gy**2).mean()) / 8.0)

    mu = ndi.uniform_filter(s, 5)
    mu2 = ndi.uniform_filter(s * s, 5)
    lvar = float(np.maximum(mu2 - mu * mu, 0.0).mean())

    lent = _entropy(s)

    d = max(2, int(round(2.0 * sigma)))
    dirs = _direction_means(s, cy, cx, d)
    center = float(s[cy, cx])
    if d >= 2:
        dissims = [center - max(dirs[2 * i], dirs[2 * i + 1]) for i in range(4)]
        lcm = float(min(dissims))
    else:
        lcm = center - float(np.max(dirs))

    jxx = float((gx * gx).sum())
    jyy = float((gy * gy).sum())
    jxy = float((gx * gy).sum())
    tr = jxx + jyy
    det_term = np.sqrt(max((jxx - jyy) ** 2 + 4 * jxy**2, 0.0))
    anis = float(det_term / (tr + 1e-9))

    return {
        "peak": peak,
        "cnr": cnr,
        "dog": dog,
        "log": log,
        "grad": grad,
        "lvar": lvar,
        "lent": lent,
        "lcm": lcm,
        "anis": anis,
    }


def extract(patch: np.ndarray) -> np.ndarray:
    """单样本 -> 36 维特征向量（顺序与 config.FEATURE_NAMES 一致）。"""
    rows = [descriptor_at_scale(patch, sg) for sg in config.TARGET_SCALES]
    vec = []
    for d in config.DESCRIPTORS:
        vec.extend(row[d.key] for row in rows)
    return np.asarray(vec, dtype=np.float64)


def peak_centroid(resp: np.ndarray) -> tuple[float, float]:
    """响应图峰值邻域 3×3 的加权质心，返回 (col,row)。"""
    h, w = resp.shape
    py, px = np.unravel_index(int(np.argmax(resp)), resp.shape)
    y0, y1 = max(py - 1, 0), min(py + 2, h)
    x0, x1 = max(px - 1, 0), min(px + 2, w)
    sub = np.clip(resp[y0:y1, x0:x1], 0.0, None)
    tot = sub.sum() + 1e-12
    yy, xx = np.mgrid[y0:y1, x0:x1]
    return float((sub * xx).sum() / tot), float((sub * yy).sum() / tot)


def locate(patch: np.ndarray, k: int = 5, bg_size: int = 15) -> tuple[float, float]:
    """背景抑制 + 局部峰值 + 3×3 加权质心的亚像素定位，返回窗口内 (col,row)。

    先做背景中值估计并相减（抑制建筑物/道路等大尺度杂波），
    再在残差图上取峰值，最后用峰值邻域 3×3 的残差加权质心获得亚像素坐标。
    """
    a = ndi.gaussian_filter(patch, 0.8, mode="reflect").astype(np.float64)
    bg = ndi.median_filter(a, size=bg_size, mode="reflect")
    r = np.clip(a - bg, 0.0, None)
    h, w = r.shape
    if r.max() <= 1e-9:  # 退化情形：回退为全窗口强度质心
        wgt = a - a.min()
        tot = wgt.sum() + 1e-12
        yy, xx = np.mgrid[0:h, 0:w]
        return float((wgt * xx).sum() / tot), float((wgt * yy).sum() / tot)
    return peak_centroid(r)
