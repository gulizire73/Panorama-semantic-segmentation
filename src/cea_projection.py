"""
Cylindrical Equal-Area (CEA) Projection for ERP Panorama Cross-Validation.

Maps an Equirectangular Projection (ERP) panorama onto a Cylindrical Equal-Area
projection where every pixel corresponds to an equal spherical solid angle.
Unweighted pixel counting on a CEA-projected semantic mask directly yields
distortion-free visual metrics, providing an independent geometric cross-validation
of the solid-angle weighting method.
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, Optional

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from .solid_angle_weighting import (
    DEFAULT_CLASS_IDS,
    compute_naive_metrics,
    load_semantic_mask,
)


def erp_to_cea(
    image: np.ndarray,
    out_height: Optional[int] = None,
    out_width: Optional[int] = None,
    mode: str = "nearest",
) -> np.ndarray:
    """Reproject an ERP image or semantic mask into Cylindrical Equal-Area (CEA) projection.

    In CEA, vertical coordinates are uniformly distributed in sin(latitude) = cos(theta)
    in [-1, 1], compressing polar rows and preserving exact spherical area ratios.

    Args:
        image: Input ERP array of shape (H, W) or (H, W, C).
        out_height: Output height in pixels (defaults to input height).
        out_width: Output width in pixels (defaults to input width).
        mode: Interpolation mode: 'nearest' (required for semantic masks) or 'bilinear'.

    Returns:
        CEA-projected array with the same dtype as input.
    """
    if mode == "nearest":
        order = 0
    elif mode == "bilinear":
        order = 1
    else:
        raise ValueError(f"Unsupported interpolation mode: {mode}")

    in_h, in_w = image.shape[:2]
    h_out = out_height or in_h
    w_out = out_width or in_w

    # Uniform sampling in cos(theta) from +1 (north pole) to -1 (south pole)
    y_cea = np.arange(h_out, dtype=np.float64)
    cos_theta = 1.0 - 2.0 * (y_cea + 0.5) / h_out
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    theta = np.arccos(cos_theta)  # [0, pi]

    # Map polar angle theta back to source ERP row coordinate
    y_erp = (theta / np.pi) * in_h - 0.5
    x_erp = (np.arange(w_out, dtype=np.float64) + 0.5) * (in_w / w_out) - 0.5

    grid_y, grid_x = np.meshgrid(y_erp, x_erp, indexing="ij")

    if image.ndim == 2:
        out = map_coordinates(image, [grid_y, grid_x], order=order, mode="nearest")
        return out.astype(image.dtype)

    channels = [
        map_coordinates(image[:, :, c], [grid_y, grid_x], order=order, mode="nearest")
        for c in range(image.shape[2])
    ]
    return np.stack(channels, axis=-1).astype(image.dtype)


def compute_cea_metrics(
    mask: np.ndarray,
    class_ids: Dict[str, int] = DEFAULT_CLASS_IDS,
    out_height: Optional[int] = None,
    out_width: Optional[int] = None,
) -> Dict[str, float]:
    """Compute distortion-free visual metrics via CEA reprojection + unweighted counting."""
    cea_mask = erp_to_cea(mask, out_height=out_height, out_width=out_width, mode="nearest")
    return compute_naive_metrics(cea_mask, class_ids=class_ids)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert an ERP panorama or semantic mask to Cylindrical Equal-Area (CEA) projection."
    )
    parser.add_argument("--input", required=True, help="Input ERP image or mask path.")
    parser.add_argument("--output", required=True, help="Output CEA image path.")
    parser.add_argument(
        "--mode",
        choices=["nearest", "bilinear"],
        default="nearest",
        help="Use 'nearest' for semantic masks and 'bilinear' for RGB panoramas.",
    )
    parser.add_argument("--compute-metrics", action="store_true", help="Print CEA visual metrics.")
    args = parser.parse_args()

    img = np.array(Image.open(args.input))
    cea = erp_to_cea(img, mode=args.mode)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    Image.fromarray(cea).save(args.output)
    print(f"Saved CEA-projected image to {args.output}")

    if args.compute_metrics:
        mask = load_semantic_mask(args.input)
        metrics = compute_cea_metrics(mask)
        print(
            f"CEA Metrics -> GVI: {metrics['GVI']:.4f}, "
            f"SVF: {metrics['SVF']:.4f}, ED: {metrics['ED']:.4f}"
        )


if __name__ == "__main__":
    main()
