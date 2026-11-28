# wst —— 弱小目标多尺度局部特征提取与选择工具箱

面向**星载视频中小尺寸、低信噪比运动目标**的特征工程工具箱，纯 `numpy` + `scipy` 实现，不依赖 `scikit-learn`。

本仓库仅包含特征库本体（特征形成 → 判据分析 → 特征选择 → 特征提取 → 判决与评估），
不含任何实验脚本、仿真数据与课程报告正文。

## 1. 方法概要

### 1.1 多尺度特征形成（`features.py`）

对 `25×25` 的灰度窗口先按 4 个高斯尺度 σ ∈ {0.6, 1.2, 2.4, 3.6} px 平滑，再在每个尺度上计算 9 种局部描述子，构成 **9 × 4 = 36 维**特征：

| key | 名称 | 含义 |
|---|---|---|
| `peak` | 峰值 | 窗口内最高 3 个像素的灰度均值 |
| `cnr` | 对比度噪声比 | (峰值 − 中值) / 稳健标准差（1.4826·MAD） |
| `dog` | 中心环绕差 | 内盘均值 − 环带均值（DoG 响应） |
| `log` | 高斯拉普拉斯 | 尺度归一化 LoG 响应的峰值 |
| `grad` | 梯度能量 | Sobel 梯度幅值的均方根 |
| `lvar` | 局部方差 | 5×5 邻域方差的均值 |
| `lent` | 局部熵 | 8 级灰度直方图的香农熵（自适应区间） |
| `lcm` | 局部对比度测度 | 4 组对向邻域块差的最小值（LCM） |
| `anis` | 各向异性 | 结构张量两特征值之比 |

工具函数：

- `features.extract(patch)` —— 单窗口 → 36 维向量
- `features.descriptor_at_scale(patch, sigma)` —— 单尺度 9 维
- `features.locate(patch, k=5, bg_size=15)` —— 中值背景抑制 + 峰值邻域加权质心定位
- `features.peak_centroid(resp)` —— 任意响应图的亚像素峰值质心

### 1.2 数据分析与可分性判据（`measure.py`）

- `entropy` / `quantize` / `mutual_info` —— 香农熵、等频量化、互信息 `I(X;Y)=H(X)+H(Y)−H(X,Y)`（bit）
- `correlation_matrix` —— 特征相关系数矩阵
- `class_distance` —— 类内类间距离判据 `J = tr(S_b)/tr(S_w)`
- `bhattacharyya` / `divergence` / `mahalanobis` —— Bhattacharyya 距离、散度、马氏距离

### 1.3 特征选择与特征提取（`select.py`）

- 过滤式：`relieff`（ReliefF 权重）、`mrmr`（max-relevance min-redundancy 贪心）
- 封装式搜索：`sfs` / `sfs_with_curve`（顺序前进）、`sbs`（顺序后退），判据用 `class_distance`
- 特征提取：`pca`（特征值分解，返回主成分与解释方差比）、`kmeans`（K-Means++ 初始化）

### 1.4 判决与评估（`detect.py`）

- `LDA` —— 收缩协方差的线性判别（`shrink=0.1`），输出连续判决分数
- `roc` / `pd_at_pf` / `threshold_at_pf` —— ROC 曲线、AUC、给定虚警率下的检测概率与门限
- `locate_error` —— 定位误差统计（RMSE/均值/中位数/p95，像素与米）

## 2. 快速开始

```bash
pip install -r requirements.txt
```

```python
import numpy as np
from wst import features, select, detect

# 1) 特征形成：25x25 灰度窗口 -> 36 维
patch = np.random.rand(25, 25)
f = features.extract(patch)            # shape (36,)

# 2) 一批样本 -> 特征矩阵
X = np.vstack([features.extract(p) for p in patches])   # (N, 36)
y = labels                                              # 0 背景 / 1 目标

# 3) 特征选择（顺序前进 + 类内类间距离判据）
chosen, curve = select.sfs_with_curve(X, y, n_sel=10)

# 4) 特征提取（PCA 降至 2 维，用于可视化与聚类）
xy, comp, ratio = select.pca(X[:, chosen], 2)

# 5) 判决与评估
clf = detect.LDA(shrink=0.1).fit(X_tr, y_tr)
scores = clf.score(X_te)
pf, pd, auc = detect.roc(scores, y_te)
```

命令行自检（不需要数据，用随机噪声跑通全链路）：

```python
python -c "import numpy as np, wst; from wst import features, select, detect; \
X=np.random.rand(200,36); y=(np.arange(200)%2); \
print(select.sfs_with_curve(X,y,5)[0]); print(detect.roc(X[:,0],y)[2])"
```

## 3. 环境

- Python ≥ 3.10
- `numpy` ≥ 1.24、`scipy` ≥ 1.10
- `pickle`/`matplotlib` 等仅在调用方需要绘图时使用，库本身无绘图依赖

## 4. 说明

- 本仓库为哈尔滨工业大学《数据分析与特征提取》课程大作业的**代码开源部分**，只公开与具体数据无关的通用特征工程模块。
- 全部代码为本人独立编写，未从任何第三方仓库复制；算法思路参考课程讲义的类别可分性判据、互信息、流形/主成分降维与聚类章节。
- 许可：MIT，见 `LICENSE`。
