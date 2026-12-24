"""
Compare PINN predictions against OpenFOAM ground truth (Re=100 cylinder).

Outputs:
1) baseline_grid.npz / .csv on a regular grid (same as PINN plotting grid)
2) optional metrics & comparison plot if a prediction file is provided

Usage examples:
  python code/compare_with_openfoam.py
  python code/compare_with_openfoam.py --pred my_pred.npy

Prediction file format (npz or csv):
  columns/arrays named: x, y, u, v, p (flat arrays of equal length)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Tuple

import pyvista as pv
import numpy as np
from matplotlib import pyplot as plt
from scipy.spatial import cKDTree


DOMAIN_X = (-1.0, 2.0)
DOMAIN_Y = (-1.0, 1.0)
GRID_NX = 120  # keep consistent with PINN plotting grid
GRID_NY = 80
R_CYL = 0.5

BASELINE_VTU = Path("results/openfoam_Re100/VTK/of_cylinder_Re100_2000/internal.vtu")


def load_openfoam_field(vtu_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mesh = pv.read(vtu_path)
    pts = mesh.points[:, :2]  # (N,2)
    U = np.asarray(mesh.point_data["U"])[:, :2]  # (N,2)
    p = np.asarray(mesh.point_data["p"]).reshape(-1, 1)  # (N,1)
    return pts, U, p


def make_grid() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = np.linspace(DOMAIN_X[0], DOMAIN_X[1], GRID_NX)
    y = np.linspace(DOMAIN_Y[0], DOMAIN_Y[1], GRID_NY)
    Xg, Yg = np.meshgrid(x, y)
    xy = np.stack([Xg.ravel(), Yg.ravel()], axis=1)
    mask = (Xg**2 + Yg**2) < R_CYL**2  # cylinder interior
    return Xg, Yg, xy, mask.ravel()


def interpolate_to_grid(xy_src: np.ndarray, vals_src: np.ndarray, xy_dst: np.ndarray) -> np.ndarray:
    tree = cKDTree(xy_src)
    dist, idx = tree.query(xy_dst, k=1)
    interp = vals_src[idx]
    return interp


def save_baseline(xy: np.ndarray, uvp: np.ndarray, mask: np.ndarray, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    arr = np.concatenate([xy, uvp], axis=1)  # x,y,u,v,p
    np.savez(out_dir / "baseline_grid.npz", data=arr, mask=mask)
    header = "x,y,u,v,p"
    np.savetxt(out_dir / "baseline_grid.csv", arr, delimiter=",", header=header, comments="")


def load_prediction(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npz":
        data = np.load(path)
        keys = ("x", "y", "u", "v", "p")
        arr = np.column_stack([data[k].ravel() for k in keys])
    else:
        arr = np.genfromtxt(path, delimiter=",", names=True)
        arr = np.column_stack([arr["x"], arr["y"], arr["u"], arr["v"], arr["p"]])
    return arr


def align_and_compare(
    baseline_xy: np.ndarray, baseline_uvp: np.ndarray, pred: np.ndarray, mask: np.ndarray
) -> Dict[str, float]:
    pred_xy = pred[:, :2]
    pred_uvp = pred[:, 2:]

    tree = cKDTree(baseline_xy)
    dist, idx = tree.query(pred_xy, k=1)
    tol = 0.02  # ~half grid spacing
    keep = dist < tol

    if not np.any(keep):
        raise ValueError("Prediction points do not overlap the baseline grid.")

    base_uvp = baseline_uvp[idx[keep]]
    pred_uvp = pred_uvp[keep]
    base_uvp_masked = base_uvp[~mask[idx[keep]]]
    pred_uvp_masked = pred_uvp[~mask[idx[keep]]]

    def rel_l2(a, b) -> float:
        return float(np.linalg.norm(a - b) / np.linalg.norm(a))

    metrics = {
        "n_points_used": int(base_uvp_masked.shape[0]),
        "mse_u": float(np.mean((pred_uvp_masked[:, 0] - base_uvp_masked[:, 0]) ** 2)),
        "mse_v": float(np.mean((pred_uvp_masked[:, 1] - base_uvp_masked[:, 1]) ** 2)),
        "mse_p": float(np.mean((pred_uvp_masked[:, 2] - base_uvp_masked[:, 2]) ** 2)),
        "rel_l2_u": rel_l2(base_uvp_masked[:, 0], pred_uvp_masked[:, 0]),
        "rel_l2_v": rel_l2(base_uvp_masked[:, 1], pred_uvp_masked[:, 1]),
        "rel_l2_p": rel_l2(base_uvp_masked[:, 2], pred_uvp_masked[:, 2]),
    }
    return metrics


def plot_fields(Xg, Yg, base_uvp, mask, pred_uvp=None, out_path: Path = None):
    u_base = base_uvp[:, 0].reshape(Xg.shape)
    u_base = np.where(mask.reshape(Xg.shape), np.nan, u_base)

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    cf = plt.contourf(Xg, Yg, u_base, 80, cmap="jet")
    plt.colorbar(cf)
    plt.title("OpenFOAM u")
    plt.axis("equal")

    if pred_uvp is not None:
        u_pred = pred_uvp[:, 0].reshape(Xg.shape)
        u_pred = np.where(mask.reshape(Xg.shape), np.nan, u_pred)
        plt.subplot(1, 3, 2)
        cf = plt.contourf(Xg, Yg, u_pred, 80, cmap="jet")
        plt.colorbar(cf)
        plt.title("Prediction u")
        plt.axis("equal")

        diff = u_pred - u_base
        plt.subplot(1, 3, 3)
        cf = plt.contourf(Xg, Yg, diff, 80, cmap="bwr", vmin=-np.nanmax(np.abs(diff)), vmax=np.nanmax(np.abs(diff)))
        plt.colorbar(cf)
        plt.title("u (pred - base)")
        plt.axis("equal")
    else:
        plt.subplot(1, 3, 2)
        plt.axis("off")
        plt.text(0.5, 0.5, "No prediction provided", ha="center", va="center")
        plt.subplot(1, 3, 3)
        plt.axis("off")

    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vtu", type=Path, default=BASELINE_VTU, help="OpenFOAM ground-truth VTU file.")
    parser.add_argument("--pred", type=Path, default=None, help="Prediction file (npz or csv with x,y,u,v,p).")
    parser.add_argument("--out", type=Path, default=Path("results/openfoam_Re100"), help="Output directory.")
    args = parser.parse_args()

    Xg, Yg, grid_xy, mask = make_grid()
    pts, U, p = load_openfoam_field(args.vtu)
    uvp_interp = np.hstack(
        [
            interpolate_to_grid(pts, U[:, 0:1], grid_xy),
            interpolate_to_grid(pts, U[:, 1:2], grid_xy),
            interpolate_to_grid(pts, p, grid_xy),
        ]
    )

    save_baseline(grid_xy, uvp_interp, mask, args.out)

    pred_arr = None
    metrics = None
    if args.pred:
        pred_arr = load_prediction(args.pred)
        metrics = align_and_compare(grid_xy, uvp_interp, pred_arr, mask)
        args.out.mkdir(parents=True, exist_ok=True)
        with open(args.out / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
        print("Metrics:", metrics)

    plot_fields(Xg, Yg, uvp_interp, mask, pred_arr[:, 2:] if pred_arr is not None else None, args.out / "comparison_u.png")
    print("Baseline grid saved to:", args.out / "baseline_grid.npz")
    if metrics:
        print("Metrics written to:", args.out / "metrics.json")
        print("Comparison plot:", args.out / "comparison_u.png")


if __name__ == "__main__":
    main()
