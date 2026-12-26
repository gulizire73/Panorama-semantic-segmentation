"""
Bidirectional Equirectangular Projection (ERP) <-> Cubemap Projection Converter.

Splits distorted ERP panoramas into 6 distortion-free perspective faces
(front, right, back, left, top, bottom) for annotation or processing, and
stitches the 6 faces back into an ERP panorama or semantic mask.
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

FACE_ORDER: List[str] = ["front", "right", "back", "left", "top", "bottom"]


def erp_to_cubemap(
    erp_image: np.ndarray,
    face_size: int | None = None,
    mode: str = "bilinear",
) -> Dict[str, np.ndarray]:
    """Convert an ERP image or mask (H, W[, C]) into 6 Cubemap perspective faces.

    Args:
        erp_image: Input ERP array of shape (H, W) or (H, W, C).
        face_size: Edge length of each square cubemap face (defaults to W // 4).
        mode: 'bilinear' for RGB panoramas, 'nearest' for discrete label masks.

    Returns:
        Dictionary mapping face name ('front', 'right', 'back', 'left', 'top', 'bottom')
        to its (face_size, face_size[, C]) numpy array.
    """
    order = 1 if mode == "bilinear" else 0
    in_h, in_w = erp_image.shape[:2]
    edge = face_size or (in_w // 4)

    # Normalized coordinates in [-1, 1] for each pixel on a cube face
    u = np.linspace(-1.0, 1.0, edge, dtype=np.float64)
    v = np.linspace(-1.0, 1.0, edge, dtype=np.float64)
    uu, vv = np.meshgrid(u, v)  # uu: left->right, vv: top->bottom
    ones = np.ones_like(uu)

    # 3D direction vectors (x, y, z) for each face
    face_xyz = {
        "front": (ones, uu, -vv),
        "right": (-uu, ones, -vv),
        "back": (-ones, -uu, -vv),
        "left": (uu, -ones, -vv),
        "top": (vv, uu, ones),
        "bottom": (-vv, uu, -ones),
    }

    faces: Dict[str, np.ndarray] = {}
    for name in FACE_ORDER:
        x, y, z = face_xyz[name]
        theta = np.arctan2(y, x)                # [-pi, pi]
        phi = np.arctan2(z, np.hypot(x, y))     # [-pi/2, pi/2]

        src_x = ((theta + np.pi) / (2.0 * np.pi)) * in_w - 0.5
        src_y = ((np.pi / 2.0 - phi) / np.pi) * in_h - 0.5
        src_x = np.mod(src_x, in_w)
        src_y = np.clip(src_y, 0.0, in_h - 1.0)

        if erp_image.ndim == 2:
            out = map_coordinates(erp_image, [src_y, src_x], order=order, mode="nearest")
            faces[name] = out.astype(erp_image.dtype)
        else:
            channels = [
                map_coordinates(erp_image[:, :, c], [src_y, src_x], order=order, mode="nearest")
                for c in range(erp_image.shape[2])
            ]
            faces[name] = np.stack(channels, axis=-1).astype(erp_image.dtype)

    return faces


def _equirect_uvgrid(h: int, w: int) -> np.ndarray:
    u = np.linspace(-np.pi, np.pi, num=w, dtype=np.float32)
    v = np.linspace(np.pi, -np.pi, num=h, dtype=np.float32) / 2.0
    return np.stack(np.meshgrid(u, v), axis=-1)


def _equirect_facetype(h: int, w: int) -> np.ndarray:
    tp = np.roll(np.arange(4).repeat(w // 4)[None, :].repeat(h, 0), 3 * w // 8, 1)
    mask = np.zeros((h, w // 4), bool)
    idx = np.linspace(-np.pi, np.pi, w // 4) / 4.0
    idx = h // 2 - np.round(np.arctan(np.cos(idx)) * h / np.pi).astype(int)
    for i, j in enumerate(idx):
        mask[:j, i] = 1
    mask = np.roll(np.concatenate([mask] * 4, 1), 3 * w // 8, 1)
    tp[mask] = 4
    tp[np.flip(mask, 0)] = 5
    return tp.astype(np.int32)


def _sample_cubefaces(
    cube_faces: np.ndarray,
    tp: np.ndarray,
    coor_y: np.ndarray,
    coor_x: np.ndarray,
    order: int,
) -> np.ndarray:
    cube_faces = cube_faces.copy()
    cube_faces[1] = np.flip(cube_faces[1], 1)
    cube_faces[2] = np.flip(cube_faces[2], 1)
    cube_faces[4] = np.flip(cube_faces[4], 0)

    pad_ud = np.zeros((6, 2, cube_faces.shape[2]), dtype=cube_faces.dtype)
    pad_ud[0, 0] = cube_faces[5, 0, :]
    pad_ud[0, 1] = cube_faces[4, -1, :]
    pad_ud[1, 0] = cube_faces[5, :, -1]
    pad_ud[1, 1] = cube_faces[4, ::-1, -1]
    pad_ud[2, 0] = cube_faces[5, -1, ::-1]
    pad_ud[2, 1] = cube_faces[4, 0, ::-1]
    pad_ud[3, 0] = cube_faces[5, ::-1, 0]
    pad_ud[3, 1] = cube_faces[4, :, 0]
    pad_ud[4, 0] = cube_faces[0, 0, :]
    pad_ud[4, 1] = cube_faces[2, 0, ::-1]
    pad_ud[5, 0] = cube_faces[2, -1, ::-1]
    pad_ud[5, 1] = cube_faces[0, -1, :]
    cube_faces = np.concatenate([cube_faces, pad_ud], axis=1)

    pad_lr = np.zeros((6, cube_faces.shape[1], 2), dtype=cube_faces.dtype)
    pad_lr[0, :, 0] = cube_faces[1, :, 0]
    pad_lr[0, :, 1] = cube_faces[3, :, -1]
    pad_lr[1, :, 0] = cube_faces[2, :, 0]
    pad_lr[1, :, 1] = cube_faces[0, :, -1]
    pad_lr[2, :, 0] = cube_faces[3, :, 0]
    pad_lr[2, :, 1] = cube_faces[1, :, -1]
    pad_lr[3, :, 0] = cube_faces[0, :, 0]
    pad_lr[3, :, 1] = cube_faces[2, :, -1]
    pad_lr[4, 1:-1, 0] = cube_faces[1, 0, ::-1]
    pad_lr[4, 1:-1, 1] = cube_faces[3, 0, :]
    pad_lr[5, 1:-1, 0] = cube_faces[1, -2, :]
    pad_lr[5, 1:-1, 1] = cube_faces[3, -2, ::-1]
    cube_faces = np.concatenate([cube_faces, pad_lr], axis=2)

    return map_coordinates(cube_faces, [tp, coor_y, coor_x], order=order, mode="wrap")


def cubemap_to_erp(
    faces: Dict[str, np.ndarray],
    out_height: int | None = None,
    out_width: int | None = None,
    mode: str = "nearest",
) -> np.ndarray:
    """Stitch 6 Cubemap faces back into an ERP panorama or semantic mask.

    Args:
        faces: Dict with keys 'front', 'right', 'back', 'left', 'top', 'bottom'.
        out_height: Output ERP height (defaults to 2 * face_size).
        out_width: Output ERP width (defaults to 4 * face_size; must be divisible by 8).
        mode: 'nearest' (recommended for discrete semantic masks) or 'bilinear'.
    """
    order = 1 if mode == "bilinear" else 0
    ordered = []
    is_2d = faces[FACE_ORDER[0]].ndim == 2
    for name in FACE_ORDER:
        arr = faces[name]
        if arr.ndim == 2:
            arr = arr[:, :, None]
        ordered.append(arr)

    face_w = ordered[0].shape[0]
    h = out_height or (face_w * 2)
    w = out_width or (face_w * 4)
    if w % 8 != 0:
        raise ValueError(f"Output width must be divisible by 8, got {w}")

    # Apply face flips expected by the sampling convention
    cube_faces = np.stack(ordered, axis=0)
    cube_faces[1] = np.flip(cube_faces[1], axis=1)
    cube_faces[2] = np.flip(cube_faces[2], axis=1)
    cube_faces[4] = np.flip(cube_faces[4], axis=0)

    uv = _equirect_uvgrid(h, w)
    u, v = uv[..., 0], uv[..., 1]
    tp = _equirect_facetype(h, w)

    coor_x = np.zeros((h, w), dtype=np.float64)
    coor_y = np.zeros((h, w), dtype=np.float64)

    for i in range(4):
        m = tp == i
        coor_x[m] = 0.5 * np.tan(u[m] - np.pi * i / 2.0)
        coor_y[m] = -0.5 * np.tan(v[m]) / np.cos(u[m] - np.pi * i / 2.0)

    m = tp == 4
    c = 0.5 * np.tan(np.pi / 2.0 - v[m])
    coor_x[m] = c * np.sin(u[m])
    coor_y[m] = c * np.cos(u[m])

    m = tp == 5
    c = 0.5 * np.tan(np.pi / 2.0 - np.abs(v[m]))
    coor_x[m] = c * np.sin(u[m])
    coor_y[m] = -c * np.cos(u[m])

    coor_x = (np.clip(coor_x, -0.5, 0.5) + 0.5) * face_w
    coor_y = (np.clip(coor_y, -0.5, 0.5) + 0.5) * face_w

    equirec = np.stack(
        [
            _sample_cubefaces(cube_faces[..., ch], tp, coor_y, coor_x, order=order)
            for ch in range(cube_faces.shape[3])
        ],
        axis=-1,
    ).astype(ordered[0].dtype)

    return equirec[:, :, 0] if is_2d else equirec


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert between ERP panoramas and 6-face Cubemaps.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p2c = subparsers.add_parser("erp2cube", help="Split an ERP image into 6 cubemap faces.")
    p2c.add_argument("--input", required=True, help="Input ERP image/mask path.")
    p2c.add_argument("--output-dir", required=True, help="Directory to save the 6 faces.")
    p2c.add_argument("--face-size", type=int, default=None, help="Face edge length in pixels.")
    p2c.add_argument("--mode", choices=["bilinear", "nearest"], default="bilinear")

    c2p = subparsers.add_parser("cube2erp", help="Stitch 6 cubemap faces back into an ERP image.")
    c2p.add_argument("--input-dir", required=True, help="Directory containing <prefix>_cubemap_<face>.png.")
    c2p.add_argument("--prefix", required=True, help="Base filename prefix (e.g., '255').")
    c2p.add_argument("--output", required=True, help="Output ERP image/mask path.")
    c2p.add_argument("--mode", choices=["nearest", "bilinear"], default="nearest")

    args = parser.parse_args()

    if args.command == "erp2cube":
        img = np.array(Image.open(args.input))
        faces = erp_to_cubemap(img, face_size=args.face_size, mode=args.mode)
        os.makedirs(args.output_dir, exist_ok=True)
        prefix = os.path.splitext(os.path.basename(args.input))[0]
        for name, arr in faces.items():
            Image.fromarray(arr).save(os.path.join(args.output_dir, f"{prefix}_cubemap_{name}.png"))
        print(f"Saved 6 cubemap faces to {args.output_dir}")
    else:
        faces = {
            name: np.array(Image.open(os.path.join(args.input_dir, f"{args.prefix}_cubemap_{name}.png")))
            for name in FACE_ORDER
        }
        erp = cubemap_to_erp(faces, mode=args.mode)
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        Image.fromarray(erp).save(args.output)
        print(f"Stitched ERP image saved to {args.output}")


if __name__ == "__main__":
    main()
