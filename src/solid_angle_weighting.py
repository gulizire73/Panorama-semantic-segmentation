"""
Solid Angle Weighting Correction for Equirectangular Projection (ERP) Panoramas.

Eliminates polar stretching distortion in ERP street-view semantic segmentation masks
using spherical calculus: each pixel at row y (polar/zenith angle theta) represents a
differential solid angle proportional to sin(theta).
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image

# Default semantic class IDs used in this project
DEFAULT_CLASS_IDS: Dict[str, int] = {
    "background": 0,
    "vegetation": 1,  # GVI (Green View Index / 绿视率)
    "building": 2,    # ED  (Enclosure Degree / 围合度)
    "sky": 3,         # SVF (Sky View Factor / 天空开阔度)
}

# Corresponding RGB palette (Cityscapes-style)
DEFAULT_COLOR_MAP: Dict[int, Tuple[int, int, int]] = {
    0: (0, 0, 0),
    1: (107, 142, 35),
    2: (70, 70, 70),
    3: (70, 130, 180),
}


def load_semantic_mask(
    mask_path: str,
    color_map: Dict[int, Tuple[int, int, int]] = DEFAULT_COLOR_MAP,
) -> np.ndarray:
    """Load an ERP semantic segmentation mask as a 2D integer class-ID array.

    Automatically handles both single-channel grayscale ID masks (H, W) and
    RGB color-coded masks (H, W, 3).
    """
    arr = np.array(Image.open(mask_path))
    if arr.ndim == 2:
        return arr.astype(np.uint8)
    if arr.ndim == 3:
        rgb = arr[:, :, :3]
        mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
        for class_id, color in color_map.items():
            if class_id == 0:
                continue
            matches = (
                (rgb[:, :, 0] == color[0])
                & (rgb[:, :, 1] == color[1])
                & (rgb[:, :, 2] == color[2])
            )
            mask[matches] = class_id
        return mask
    raise ValueError(f"Unsupported mask shape {arr.shape} for {mask_path}")


def compute_solid_angle_weights(
    height: int,
    width: int,
    normalize: bool = False,
) -> np.ndarray:
    """Build the 2D solid-angle weight matrix for an (H, W) ERP panorama.

    For row index y in [0, H-1], the polar (zenith) angle is:
        theta(y) = ((y + 0.5) / H) * pi
    The differential spherical area weight is proportional to sin(theta(y)),
    which equals 1 at the equator and decays to 0 at the poles.
    """
    y = np.arange(height, dtype=np.float64)
    theta = (y + 0.5) / height * np.pi
    row_weights = np.sin(theta)  # shape: (H,)
    weight_matrix = np.broadcast_to(row_weights[:, None], (height, width)).copy()
    if normalize:
        weight_matrix /= weight_matrix.sum()
    return weight_matrix


def compute_naive_metrics(
    mask: np.ndarray,
    class_ids: Dict[str, int] = DEFAULT_CLASS_IDS,
) -> Dict[str, float]:
    """Compute traditional unweighted 2D pixel-ratio street visual metrics."""
    total_pixels = float(mask.size)
    return {
        "GVI": float(np.count_nonzero(mask == class_ids["vegetation"])) / total_pixels,
        "SVF": float(np.count_nonzero(mask == class_ids["sky"])) / total_pixels,
        "ED": float(np.count_nonzero(mask == class_ids["building"])) / total_pixels,
    }


def compute_spherical_metrics(
    mask: np.ndarray,
    class_ids: Dict[str, int] = DEFAULT_CLASS_IDS,
) -> Dict[str, float]:
    """Compute solid-angle weighted (distortion-corrected) street visual metrics."""
    height, width = mask.shape
    theta = (np.arange(height, dtype=np.float64) + 0.5) / height * np.pi
    row_weights = np.sin(theta)  # (H,)
    total_weight = float(row_weights.sum() * width)

    def _weighted_ratio(class_id: int) -> float:
        row_counts = np.count_nonzero(mask == class_id, axis=1)
        return float(np.dot(row_counts, row_weights) / total_weight)

    return {
        "GVI": _weighted_ratio(class_ids["vegetation"]),
        "SVF": _weighted_ratio(class_ids["sky"]),
        "ED": _weighted_ratio(class_ids["building"]),
    }


def compare_metrics(
    mask: np.ndarray,
    class_ids: Dict[str, int] = DEFAULT_CLASS_IDS,
) -> Dict[str, Dict[str, float]]:
    """Compare unweighted 2D metrics against solid-angle corrected metrics.

    Relative error is defined as (naive - corrected) / corrected * 100%.
    Positive values indicate overestimation by naive 2D pixel counting;
    negative values indicate underestimation.
    """
    naive = compute_naive_metrics(mask, class_ids)
    corrected = compute_spherical_metrics(mask, class_ids)
    rel_error_pct: Dict[str, float] = {}
    for key in ("GVI", "SVF", "ED"):
        if corrected[key] > 1e-12:
            rel_error_pct[key] = (naive[key] - corrected[key]) / corrected[key] * 100.0
        else:
            rel_error_pct[key] = 0.0
    return {
        "naive_2d": naive,
        "solid_angle": corrected,
        "relative_error_pct": rel_error_pct,
    }


def save_weight_heatmap(height: int, width: int, output_path: str) -> None:
    """Save a visualization of the 2D spherical solid-angle weight matrix."""
    import matplotlib.pyplot as plt

    weights = compute_solid_angle_weights(height, width, normalize=False)
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    im = ax.imshow(weights, cmap="viridis", aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_title("ERP Solid Angle Weight Matrix  $w(\\theta) = \\sin(\\theta)$")
    ax.set_xlabel("Longitude (pixels)")
    ax.set_ylabel("Latitude / Polar Angle (pixels)")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Relative Solid Angle Weight")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def batch_compute_metrics(
    input_dir: str,
    output_csv: Optional[str] = None,
    pattern: str = "*.png",
) -> list[dict]:
    """Batch-compute naive vs. solid-angle corrected metrics for a directory of masks."""
    mask_paths = sorted(glob.glob(os.path.join(input_dir, pattern)))
    rows = []
    for path in mask_paths:
        mask = load_semantic_mask(path)
        res = compare_metrics(mask)
        rows.append(
            {
                "filename": os.path.basename(path),
                "GVI_naive": round(res["naive_2d"]["GVI"], 6),
                "GVI_corrected": round(res["solid_angle"]["GVI"], 6),
                "GVI_err_pct": round(res["relative_error_pct"]["GVI"], 2),
                "SVF_naive": round(res["naive_2d"]["SVF"], 6),
                "SVF_corrected": round(res["solid_angle"]["SVF"], 6),
                "SVF_err_pct": round(res["relative_error_pct"]["SVF"], 2),
                "ED_naive": round(res["naive_2d"]["ED"], 6),
                "ED_corrected": round(res["solid_angle"]["ED"], 6),
                "ED_err_pct": round(res["relative_error_pct"]["ED"], 2),
            }
        )

    if output_csv and rows:
        os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
        with open(output_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute solid-angle distortion-corrected street visual metrics from ERP masks."
    )
    parser.add_argument("--input", required=True, help="Path to a single mask image or a folder of masks.")
    parser.add_argument("--output-csv", default=None, help="Optional CSV path to save batch results.")
    parser.add_argument("--save-heatmap", default=None, help="Optional path to save weight heatmap PNG.")
    args = parser.parse_args()

    if args.save_heatmap:
        save_weight_heatmap(512, 1024, args.save_heatmap)
        print(f"Saved weight heatmap to {args.save_heatmap}")

    if os.path.isdir(args.input):
        rows = batch_compute_metrics(args.input, args.output_csv)
        print(f"Processed {len(rows)} masks.")
        for row in rows:
            print(
                f"{row['filename']:<24} | "
                f"GVI: {row['GVI_naive']:.4f} -> {row['GVI_corrected']:.4f} ({row['GVI_err_pct']:+.1f}%) | "
                f"SVF: {row['SVF_naive']:.4f} -> {row['SVF_corrected']:.4f} ({row['SVF_err_pct']:+.1f}%) | "
                f"ED: {row['ED_naive']:.4f} -> {row['ED_corrected']:.4f} ({row['ED_err_pct']:+.1f}%)"
            )
    else:
        mask = load_semantic_mask(args.input)
        res = compare_metrics(mask)
        for metric in ("GVI", "SVF", "ED"):
            print(
                f"{metric}: naive={res['naive_2d'][metric]:.4f}, "
                f"corrected={res['solid_angle'][metric]:.4f}, "
                f"distortion_error={res['relative_error_pct'][metric]:+.2f}%"
            )


if __name__ == "__main__":
    main()
