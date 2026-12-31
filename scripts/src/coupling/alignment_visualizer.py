#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 3 診斷與報告書用視覺化圖表產生器。

產出三張高品質圖片（供檢核對位與直接納入國科會期末報告書）：
  1. `alignment_3d_check.png`      : FDS 障礙物 / BlastFOAM 牆面 VTK / Abaqus 結構網格三維＋俯視／側視對位檢核圖
  2. `blast_probes_overpressure.png`: BlastFOAM 壓力探針超壓時程曲線（含正壓峰值與負壓吸力相）
  3. `mapped_temp_and_pressure.png` : Abaqus 結構構件映射結果對照（左：FDS 溫度場；右：BlastFOAM 峰值超壓）
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.coupling.blast_pressure_mapper import BlastMappingResult, load_wall_vtk_snapshots
from src.coupling.fds_temp_mapper import TemperatureMappingResult
from src.coupling.structural_mesh import StructuralMesh

# 跨平台繁體中文字型備援（Windows / macOS / Linux）
plt.rcParams["font.sans-serif"] = [
    "Microsoft JhengHei",
    "PingFang TC",
    "Noto Sans CJK TC",
    "Noto Sans TC",
    "WenQuanYi Micro Hei",
    "Heiti TC",
    "Taipei Sans TC Beta",
    "SimHei",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


def plot_alignment_check(
    mesh: StructuralMesh,
    blast_case_dir: Path | str,
    explosion_xyz: tuple[float, float, float],
    output_path: Path | str,
    *,
    fds_obst_xb: Optional[list[tuple[float, ...]]] = None,
) -> Path:
    """繪製三模式座標對位檢核圖（3D 透視 + XY 俯視 + XZ 側視）。"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    _, ov_snaps, _ = load_wall_vtk_snapshots(blast_case_dir)
    vtk_pts = ov_snaps[-1][0]

    # 抽樣 VTK 點位以維持繪圖速度與清晰度
    step = max(1, len(vtk_pts) // 4000)
    vtk_sub = vtk_pts[::step]

    # 篩選結構網格周邊的 FDS OBST 中心點
    mins = mesh.node_coords.min(axis=0) - 2.0
    maxs = mesh.node_coords.max(axis=0) + 2.0
    fds_centers = None
    if fds_obst_xb:
        pts = []
        for x1, x2, y1, y2, z1, z2 in fds_obst_xb:
            cx, cy, cz = 0.5 * (x1 + x2), 0.5 * (y1 + y2), 0.5 * (z1 + z2)
            if mins[0] <= cx <= maxs[0] and mins[1] <= cy <= maxs[1] and mins[2] <= cz <= maxs[2]:
                pts.append((cx, cy, cz))
        if pts:
            fds_centers = np.array(pts, dtype=np.float64)

    fig = plt.figure(figsize=(16, 5.2), dpi=160)

    # (1) 3D 座標重疊檢核
    ax1 = fig.add_subplot(131, projection="3d")
    ax1.scatter(vtk_sub[:, 0], vtk_sub[:, 1], vtk_sub[:, 2], s=1.5, c="#9ecae1", alpha=0.35, label="BlastFOAM Wall VTK")
    ax1.scatter(mesh.node_coords[:, 0], mesh.node_coords[:, 1], mesh.node_coords[:, 2], s=8, c="#d95f02", alpha=0.85, label="Abaqus Nodes")
    if fds_centers is not None:
        ax1.scatter(fds_centers[:, 0], fds_centers[:, 1], fds_centers[:, 2], s=14, c="#2ca25f", marker="^", alpha=0.8, label="FDS OBST Centers")
    ax1.scatter([explosion_xyz[0]], [explosion_xyz[1]], [explosion_xyz[2]], s=120, c="red", marker="*", label="Explosion Center")
    ax1.set_title("3D 三模式空間座標對位檢核")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    ax1.legend(loc="upper left", fontsize=7)

    # (2) XY 俯視圖
    ax2 = fig.add_subplot(132)
    ax2.scatter(vtk_sub[:, 0], vtk_sub[:, 1], s=2, c="#9ecae1", alpha=0.45, label="BlastFOAM VTK")
    ax2.scatter(mesh.node_coords[:, 0], mesh.node_coords[:, 1], s=10, c="#d95f02", alpha=0.85, label="Abaqus Nodes")
    if fds_centers is not None:
        ax2.scatter(fds_centers[:, 0], fds_centers[:, 1], s=18, c="#2ca25f", marker="^", alpha=0.75, label="FDS OBST")
    ax2.scatter([explosion_xyz[0]], [explosion_xyz[1]], s=140, c="red", marker="*", zorder=5, label="Explosion")
    ax2.set_title("XY 平面俯視對位（單位：m）")
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    ax2.set_aspect("equal", adjustable="box")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=7)

    # (3) XZ 側視圖
    ax3 = fig.add_subplot(133)
    ax3.scatter(vtk_sub[:, 0], vtk_sub[:, 2], s=2, c="#9ecae1", alpha=0.45, label="BlastFOAM VTK")
    ax3.scatter(mesh.node_coords[:, 0], mesh.node_coords[:, 2], s=10, c="#d95f02", alpha=0.85, label="Abaqus Nodes")
    ax3.scatter([explosion_xyz[0]], [explosion_xyz[2]], s=140, c="red", marker="*", zorder=5, label="Explosion")
    ax3.set_title("XZ 剖面側視對位（單位：m）")
    ax3.set_xlabel("X (m)")
    ax3.set_ylabel("Z (m)")
    ax3.grid(True, linestyle="--", alpha=0.35)
    ax3.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_probe_overpressure_curves(
    blast_res: BlastMappingResult,
    output_path: Path | str,
) -> Optional[Path]:
    """繪製 BlastFOAM 壓力探針超壓時程曲線（kPa vs ms）。"""
    if blast_res.probe_series is None:
        return None
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    ps = blast_res.probe_series
    t_ms = ps.times_s * 1000.0
    vals_kpa = ps.overpressure_pa / 1000.0

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=160)
    plotted = 0
    for j in range(vals_kpa.shape[1]):
        col = vals_kpa[:, j]
        if not np.any(np.isfinite(col)):
            continue
        peak_val = float(np.nanmax(col))
        if peak_val > 1.0:  # 僅繪製有效捕捉到衝擊波 (> 1 kPa) 的探針
            xyz_str = (
                f"({ps.probe_coords[j][0]:.1f}, {ps.probe_coords[j][1]:.1f}, {ps.probe_coords[j][2]:.1f})"
                if j < len(ps.probe_coords)
                else ""
            )
            ax.plot(
                t_ms,
                col,
                linewidth=1.8,
                label=f"Probe {j} {xyz_str} | Peak={peak_val:.1f} kPa",
            )
            plotted += 1

    if plotted == 0:
        plt.close(fig)
        return None

    ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--", alpha=0.6)
    ax.set_title("BlastFOAM 衝擊波超壓時程曲線（明揚 1F 東北爆炸區）")
    ax.set_xlabel("爆炸後時間 (ms)")
    ax.set_ylabel("超壓 Overpressure (kPa)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_mapped_temp_and_pressure(
    mesh: StructuralMesh,
    temp_res: TemperatureMappingResult,
    blast_res: BlastMappingResult,
    explosion_xyz: tuple[float, float, float],
    output_path: Path | str,
) -> Path:
    """繪製 Abaqus 結構構件映射結果雙子圖（左：FDS 溫度場；右：BlastFOAM 峰值超壓）。"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(14, 5.6), dpi=160)

    # 左圖：節點溫度場 (°C)
    ax1 = fig.add_subplot(121, projection="3d")
    sc1 = ax1.scatter(
        mesh.node_coords[:, 0],
        mesh.node_coords[:, 1],
        mesh.node_coords[:, 2],
        c=temp_res.dataframe["temp_C"].to_numpy(),
        cmap="inferno",
        s=18,
    )
    ax1.scatter([explosion_xyz[0]], [explosion_xyz[1]], [explosion_xyz[2]], c="cyan", s=120, marker="*", label="Explosion")
    cb1 = fig.colorbar(sc1, ax=ax1, shrink=0.68, pad=0.1)
    cb1.set_label("FDS 映射溫度 (°C)")
    ax1.set_title(f"FDS → Abaqus 節點溫度場 (t={temp_res.actual_fds_time_s:.1f} s)")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    ax1.legend(loc="upper left", fontsize=8)

    # 右圖：單元峰值超壓 (kPa)
    ax2 = fig.add_subplot(122, projection="3d")
    sc2 = ax2.scatter(
        mesh.elem_centroids[:, 0],
        mesh.elem_centroids[:, 1],
        mesh.elem_centroids[:, 2],
        c=blast_res.element_df["peak_overpressure_kPa"].to_numpy(),
        cmap="turbo",
        s=22,
    )
    ax2.scatter([explosion_xyz[0]], [explosion_xyz[1]], [explosion_xyz[2]], c="black", s=120, marker="*", label="Explosion")
    cb2 = fig.colorbar(sc2, ax=ax2, shrink=0.68, pad=0.1)
    cb2.set_label("BlastFOAM 峰值超壓 (kPa)")
    ax2.set_title("BlastFOAM → Abaqus 結構面峰值超壓分布")
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    ax2.set_zlabel("Z (m)")
    ax2.legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
