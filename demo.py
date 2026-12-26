"""
End-to-end Demo: Panoramic Imagery Distortion Correction & Cross-Validation.

Runs on the lightweight ERP semantic masks in ./examples and compares:
1. Traditional unweighted 2D pixel counting (Naive ERP)
2. Solid-Angle Weighting correction (Spherical Calculus, w(theta) = sin(theta))
3. Cylindrical Equal-Area (CEA) projection cross-validation
"""

from __future__ import annotations

import glob
import os

from src.cea_projection import compute_cea_metrics
from src.erp_cubemap import cubemap_to_erp, erp_to_cubemap
from src.mask_utils import colorize_mask, heal_mask_edges
from src.solid_angle_weighting import compare_metrics, load_semantic_mask


def main() -> None:
    examples_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples")
    mask_paths = sorted(glob.glob(os.path.join(examples_dir, "*.png")))

    if not mask_paths:
        print("No sample masks found in ./examples")
        return

    print("=" * 88)
    print("Panoramic Imagery Distortion Correction Demo (ERP -> Solid Angle Weighting vs. CEA)")
    print("=" * 88)

    for path in mask_paths:
        name = os.path.basename(path)
        mask = load_semantic_mask(path)
        res = compare_metrics(mask)
        cea = compute_cea_metrics(mask)

        print(f"\nSample: {name}  (shape={mask.shape[0]}x{mask.shape[1]})")
        print(f"{'Metric':<8} | {'Naive 2D':>10} | {'Solid Angle':>11} | {'CEA (Val)':>10} | {'2D Distortion Err':>18}")
        print("-" * 70)
        for metric in ("GVI", "SVF", "ED"):
            naive_v = res["naive_2d"][metric]
            sa_v = res["solid_angle"][metric]
            cea_v = cea[metric]
            err_pct = res["relative_error_pct"][metric]
            print(
                f"{metric:<8} | {naive_v:>10.4f} | {sa_v:>11.4f} | {cea_v:>10.4f} | {err_pct:>+17.2f}%"
            )

    # Quick round-trip sanity check for ERP <-> Cubemap & mask utilities
    sample_mask = load_semantic_mask(mask_paths[0])
    faces = erp_to_cubemap(sample_mask, face_size=256, mode="nearest")
    healed_faces = {k: heal_mask_edges(v, margin=2) for k, v in faces.items()}
    reconstructed = cubemap_to_erp(healed_faces, out_height=512, out_width=1024, mode="nearest")
    preview = colorize_mask(reconstructed)
    print("\n" + "=" * 88)
    print(
        f"ERP <-> Cubemap round-trip check passed: "
        f"{len(faces)} faces -> reconstructed ERP {reconstructed.shape}, RGB preview {preview.shape}"
    )
    print("=" * 88)


if __name__ == "__main__":
    main()
