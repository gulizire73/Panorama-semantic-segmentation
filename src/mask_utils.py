"""
Utility functions for panoramic semantic segmentation masks:
- Edge seam healing for cubemap face masks before stitching back to ERP
- Color preview rendering for single-channel grayscale semantic masks
"""

from __future__ import annotations

import argparse
import glob
import os
from typing import Dict, Tuple

import numpy as np
from PIL import Image

from .solid_angle_weighting import DEFAULT_COLOR_MAP


def heal_mask_edges(mask: np.ndarray, margin: int = 3) -> np.ndarray:
    """Extend interior pixels outward across a narrow border margin to remove
    unlabeled seam artifacts along cubemap face boundaries before ERP stitching.
    """
    healed = mask.copy()
    if margin <= 0:
        return healed
    healed[0:margin, :] = healed[margin : margin + 1, :]
    healed[-margin:, :] = healed[-margin - 1 : -margin, :]
    healed[:, 0:margin] = healed[:, margin : margin + 1]
    healed[:, -margin:] = healed[:, -margin - 1 : -margin]
    return healed


def colorize_mask(
    mask: np.ndarray,
    color_map: Dict[int, Tuple[int, int, int]] = DEFAULT_COLOR_MAP,
) -> np.ndarray:
    """Convert a single-channel semantic class-ID mask (H, W) into an RGB preview."""
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for class_id, color in color_map.items():
        rgb[mask == class_id] = color
    return rgb


def main() -> None:
    parser = argparse.ArgumentParser(description="Utilities for panoramic semantic masks.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    heal_p = subparsers.add_parser("heal", help="Heal border seams on cubemap mask PNGs.")
    heal_p.add_argument("--input-dir", required=True)
    heal_p.add_argument("--output-dir", required=True)
    heal_p.add_argument("--margin", type=int, default=3)

    col_p = subparsers.add_parser("colorize", help="Render RGB previews for grayscale mask PNGs.")
    col_p.add_argument("--input-dir", required=True)
    col_p.add_argument("--output-dir", required=True)

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(args.input_dir, "*.png")))

    if args.command == "heal":
        for p in paths:
            arr = np.array(Image.open(p))
            out = heal_mask_edges(arr, margin=args.margin)
            Image.fromarray(out).save(os.path.join(args.output_dir, os.path.basename(p)))
        print(f"Healed {len(paths)} masks -> {args.output_dir}")
    else:
        for p in paths:
            arr = np.array(Image.open(p))
            rgb = colorize_mask(arr)
            name = os.path.basename(p).replace(".png", "_color.png")
            Image.fromarray(rgb, mode="RGB").save(os.path.join(args.output_dir, name))
        print(f"Colorized {len(paths)} masks -> {args.output_dir}")


if __name__ == "__main__":
    main()
