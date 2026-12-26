# Panorama Semantic Segmentation & Distortion Correction | 全景影像语义分割与畸变修正

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-green.svg)](https://www.python.org/)

[English](#english) | [中文说明](#中文说明)

---

<a id="english"></a>

## English

### Overview

Street-view panoramic images are commonly stored in **Equirectangular Projection (ERP)** format, which introduces severe non-linear horizontal stretching toward the zenith (sky) and nadir (road) poles. Directly applying traditional 2D pixel counting to semantic segmentation masks of ERP panoramas causes substantial systematic bias in urban visual environment metrics (e.g., overestimating Sky View Factor while underestimating Green View Index and Enclosure Degree).

This repository provides a lightweight, self-contained Python toolkit for **panoramic imagery geometric distortion correction**, extracted from the undergraduate thesis *"Mapping Street Visual Environments via Panoramic Imagery Correction"* (*基于全景影像修正的街道视觉环境制图*):

1. **Solid-Angle Weighting Correction (`src/solid_angle_weighting.py`)**
   Uses spherical calculus to assign each ERP row $y$ (polar/zenith angle $\theta_y$) an exact differential solid-angle weight $w(\theta_y) = \sin(\theta_y)$, eliminating polar stretching distortion when computing:
   - **GVI** (Green View Index / 绿视率)
   - **SVF** (Sky View Factor / 天空开阔度)
   - **ED** (Enclosure Degree / 围合度)
2. **Cylindrical Equal-Area (CEA) Projection Cross-Validation (`src/cea_projection.py`)**
   Reprojects ERP panoramas/masks into equal-area CEA coordinates where every pixel represents an identical spherical solid angle, providing independent geometric cross-validation for solid-angle weighting.
3. **Bidirectional ERP ↔ Cubemap Projection & Mask Utilities (`src/erp_cubemap.py`, `src/mask_utils.py`)**
   Splits ERP panoramas into 6 distortion-free perspective faces for annotation/processing, heals cubemap boundary seams, stitches masks back to ERP with nearest-neighbor interpolation (preserving discrete class IDs), and renders Cityscapes-style RGB previews.

### Methodology & Key Results

#### 1. Solid-Angle Weighting Formula

For an ERP semantic mask of height $H$ and width $W$, row $y \in \{0, 1, \dots, H-1\}$ corresponds to polar angle:

$$\theta_y = \frac{y + 0.5}{H} \pi, \qquad w(y) = \sin(\theta_y)$$

The distortion-corrected spherical ratio for semantic class $c$ is:

$$R_c = \frac{\sum_{y=0}^{H-1} \sum_{x=0}^{W-1} \mathbb{I}(M(y, x) = c) \cdot \sin(\theta_y)}{W \sum_{y=0}^{H-1} \sin(\theta_y)}$$

<p align="center">
  <img src="assets/spherical_weight_heatmap.png" alt="Solid Angle Weight Matrix Heatmap" width="78%">
</p>

#### 2. Key Empirical Findings (377 Field-Collected Street-View Panoramas)

Comparing traditional unweighted 2D pixel counting against spherical solid-angle correction across 377 street-view panoramas:

| Visual Metric | Naive 2D Pixel Counting Bias | Primary Cause |
| :--- | :---: | :--- |
| **Sky View Factor (SVF)** | **Overestimated by ~28.7%** | Severe polar stretching near the zenith |
| **Green View Index (GVI)** | **Underestimated by ~30.7%** | Inflated total pixel count from polar redundancy |
| **Enclosure Degree (ED)** | **Underestimated by ~29.3%** | Building facades lie near the low-distortion equator |

<p align="center">
  <img src="assets/pipeline.png" alt="Overall Technical Pipeline" width="85%">
</p>

<p align="center">
  <img src="assets/cubemap_projection.png" alt="ERP to Cubemap Projection" width="78%">
</p>

### Dataset Note

- The full field-collected street-view panoramic dataset (377 panoramas) is **not publicly released** due to privacy and copyright considerations.
- Three lightweight semantic segmentation mask samples are included in `examples/` so you can run `python demo.py` directly, or replace them with your own ERP panoramic masks.

<p align="center">
  <img src="assets/dataset_construction.png" alt="Dataset Construction Overview" width="80%">
</p>

### Project Structure

```text
pano-distortion-correction/
├── README.md
├── LICENSE
├── requirements.txt
├── demo.py                          # One-click demo: Naive 2D vs. Solid Angle vs. CEA
├── src/
│   ├── solid_angle_weighting.py     # Spherical solid-angle weight matrix & GVI/SVF/ED
│   ├── cea_projection.py            # ERP -> Cylindrical Equal-Area (CEA) reprojection
│   ├── erp_cubemap.py               # Vectorized ERP <-> Cubemap converter
│   └── mask_utils.py                # Cubemap edge seam healing & RGB preview rendering
├── examples/                        # Lightweight sample ERP semantic masks
└── assets/                          # Figures and visualizations
```

### Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the end-to-end demo on included sample masks
python demo.py
```

#### CLI Usage Examples

```bash
# Batch-compute naive vs. solid-angle corrected metrics and export CSV
python -m src.solid_angle_weighting --input examples --output-csv results.csv

# Reproject an ERP mask to Cylindrical Equal-Area (CEA) and validate metrics
python -m src.cea_projection --input examples/255_sample_mask.png --output cea_255.png --mode nearest --compute-metrics

# Split an ERP panorama/mask into 6 cubemap faces
python -m src.erp_cubemap erp2cube --input examples/255_sample_mask.png --output-dir cubemap_out --mode nearest

# Stitch 6 cubemap faces back into an ERP mask
python -m src.erp_cubemap cube2erp --input-dir cubemap_out --prefix 255_sample_mask --output reconstructed.png --mode nearest
```

#### Semantic Class ID Convention

| Class ID | Label | RGB Preview Color | Corresponding Metric |
| :---: | :--- | :---: | :--- |
| `0` | Background | `(0, 0, 0)` | — |
| `1` | Vegetation | `(107, 142, 35)` | Green View Index (GVI) |
| `2` | Building | `(70, 70, 70)` | Enclosure Degree (ED) |
| `3` | Sky | `(70, 130, 180)` | Sky View Factor (SVF) |

---

<a id="中文说明"></a>

## 中文说明

### 项目简介

街景全景影像通常以 **等距圆柱投影（Equirectangular Projection, ERP）** 格式存储，在图像顶部（天顶/天空）和底部（天底/路面）存在严重的非线性横向拉伸畸变。若直接采用传统的二维像素统计法计算街道视觉环境指标，会导致天空开阔度被严重高估，而绿视率与建筑围合度被显著低估。

本仓库聚焦于本科毕业论文《**基于全景影像修正的街道视觉环境制图**》的核心几何修正方法，提供开箱即用的轻量级 Python 工具箱：

1. **基于球面微积分的立体角加权修正（`src/solid_angle_weighting.py`）**
   根据球面微分面积元 $d\Omega = \sin\theta\,d\theta\,d\phi$，为 ERP 全景图第 $y$ 行像素赋予精确的立体角权重 $w(\theta_y) = \sin(\theta_y)$，消除两极拉伸畸变，精准计算：
   - **绿视率（GVI, Green View Index）**
   - **天空开阔度（SVF, Sky View Factor）**
   - **建筑围合度（ED, Enclosure Degree）**
2. **等积圆柱投影（CEA）变换与交叉验证（`src/cea_projection.py`）**
   将 ERP 影像或语义掩码重投影至等积圆柱投影（Cylindrical Equal-Area Projection），使每个像素代表相等的真实球面面积，为立体角加权法提供独立的几何交叉验证。
3. **ERP ↔ Cubemap 双向投影转换与掩码处理（`src/erp_cubemap.py`、`src/mask_utils.py`）**
   支持将 ERP 全景图拆分为 6 个无畸变透视面（前、右、后、左、顶、底）用于标注与分析，并提供拼接前边缘黑缝愈合、最近邻插值回拼全景掩码以及彩色预览图生成功能。

### 核心实验结论

基于实地采集的 **377 处高分辨率街景全景影像** 进行对比验证：
- **天空开阔度（SVF）**：未修正的传统 2D 像素统计法平均**高估约 28.7%**；
- **绿视率（GVI）**：未修正方法平均**低估约 30.7%**；
- **建筑围合度（ED）**：未修正方法平均**低估约 29.3%**；
- **立体角加权法**与**等积圆柱投影（CEA）**交叉验证结果高度一致，有效消除了 ERP 投影带来的系统性量化失真。

### 数据集说明

- 完整实地采集的 377 处街景全景影像数据集因**隐私和版权原因暂不对外公开**。
- 仓库 `examples/` 目录中提供了 3 张轻量示例语义掩码，方便直接运行 `python demo.py` 验证畸变修正效果，也可替换为任意 ERP 全景语义分割掩码进行测试。

### 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 使用仓库自带的轻量示例掩码一键运行对比 Demo
python demo.py
```

更多命令行用法与类别编码规范请参见上方 [English CLI Usage](#quick-start) 部分。

### License

本项目采用 [MIT License](LICENSE) 开源。
