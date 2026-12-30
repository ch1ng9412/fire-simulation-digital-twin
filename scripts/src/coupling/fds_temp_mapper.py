#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FDS 三維溫度場 → Abaqus 結構節點空間映射模組。

功能：
  1. 讀取爆炸時刻 `t_explosion` 的 FDS 三維 `TEMPERATURE` PLOT3D 場（跨全部相關 Mesh）。
  2. 以 `scipy.spatial.cKDTree` 將 FDS 結構化網格溫度以反距離權重法 (IDW, k=8) 映射至
     Abaqus 結構節點座標。
  3. 同步依據 Eurocode 2 (EN 1992-1-2) 與 Eurocode 3 (EN 1993-1-2) 計算各節點之高溫
     混凝土抗壓強度折減係數 `k_c(T)` 與結構鋼降伏強度折減係數 `k_y(T)`。
  4. 匯出：
     - `abaqus_nodal_temperatures.csv`（供檢視、視覺化與報告書分析）
     - `abaqus_predefined_temp.inp`（標準 Abaqus `*INITIAL CONDITIONS, TYPE=TEMPERATURE`）
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.coupling.structural_mesh import StructuralMesh
from src.fds.fdsreader_compat import open_fdsreader_simulation


# Eurocode 3 (EN 1993-1-2) 結構鋼高溫降伏強度折減係數 k_y,theta
_EC3_STEEL_TEMP_C = np.array([20, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200], dtype=float)
_EC3_STEEL_KY = np.array([1.00, 1.00, 1.00, 1.00, 1.00, 0.78, 0.47, 0.23, 0.11, 0.06, 0.04, 0.02, 0.00], dtype=float)
_EC3_STEEL_KE = np.array([1.00, 1.00, 0.90, 0.80, 0.70, 0.60, 0.31, 0.13, 0.09, 0.0675, 0.045, 0.0225, 0.00], dtype=float)

# Eurocode 2 (EN 1992-1-2) 矽質骨材混凝土抗壓強度折減係數 k_c,theta
_EC2_CONC_TEMP_C = np.array([20, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200], dtype=float)
_EC2_CONC_KC = np.array([1.00, 1.00, 0.95, 0.85, 0.75, 0.60, 0.45, 0.30, 0.15, 0.08, 0.04, 0.01, 0.00], dtype=float)


@dataclass
class TemperatureMappingResult:
    target_time_s: float
    actual_fds_time_s: float
    n_nodes: int
    temp_min_c: float
    temp_max_c: float
    temp_mean_c: float
    max_nn_distance_m: float
    min_steel_ky: float
    min_concrete_kc: float
    dataframe: pd.DataFrame
    csv_path: Path
    inp_path: Path


def compute_eurocode_reduction_factors(
    temp_c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """依 Eurocode 2 / 3 內插計算高溫折減係數：(steel_ky, steel_kE, concrete_kc)。"""
    t_clip = np.clip(temp_c, 20.0, 1200.0)
    steel_ky = np.interp(t_clip, _EC3_STEEL_TEMP_C, _EC3_STEEL_KY)
    steel_ke = np.interp(t_clip, _EC3_STEEL_TEMP_C, _EC3_STEEL_KE)
    conc_kc = np.interp(t_clip, _EC2_CONC_TEMP_C, _EC2_CONC_KC)
    return steel_ky, steel_ke, conc_kc


def extract_fds_temperature_cloud(
    fds_case_dir: Path | str,
    target_time_s: float,
    *,
    bbox_filter: Optional[tuple[float, float, float, float, float, float]] = None,
    bbox_padding_m: float = 3.0,
) -> tuple[float, np.ndarray, np.ndarray]:
    """從 FDS PLOT3D 讀取最接近 `target_time_s` 的 3D 溫度點雲 `(actual_time, xyz, temp_c)`。"""
    sim = open_fdsreader_simulation(fds_case_dir)

    pl_temp = None
    for pl in sim.data_3d:
        if "TEMPERATURE" in str(pl.quantity.name).upper():
            pl_temp = pl
            break
    if pl_temp is None:
        raise RuntimeError(f"在 {fds_case_dir} 的 PLOT3D 中找不到 TEMPERATURE 物理量。")

    times = np.asarray(pl_temp.times, dtype=np.float64)
    t_idx = int(np.argmin(np.abs(times - float(target_time_s))))
    actual_time = float(times[t_idx])

    t_unit = str(getattr(pl_temp.quantity, "unit", "C")).strip().upper()
    is_kelvin = t_unit in ("K", "KELVIN")

    xyz_chunks: list[np.ndarray] = []
    temp_chunks: list[np.ndarray] = []

    if bbox_filter is not None:
        bx1, bx2, by1, by2, bz1, bz2 = bbox_filter
        bx1 -= bbox_padding_m
        bx2 += bbox_padding_m
        by1 -= bbox_padding_m
        by2 += bbox_padding_m
        bz1 -= bbox_padding_m
        bz2 += bbox_padding_m

    for mesh in sim.meshes:
        ext = mesh.extent
        if bbox_filter is not None:
            if (
                ext.x_end < bx1
                or ext.x_start > bx2
                or ext.y_end < by1
                or ext.y_start > by2
                or ext.z_end < bz1
                or ext.z_start > bz2
            ):
                continue

        xs = np.asarray(mesh.coordinates["x"], dtype=np.float64)
        ys = np.asarray(mesh.coordinates["y"], dtype=np.float64)
        zs = np.asarray(mesh.coordinates["z"], dtype=np.float64)
        temp_3d = np.asarray(pl_temp[mesh].data[t_idx], dtype=np.float64)
        if is_kelvin:
            temp_3d = temp_3d - 273.15

        if bbox_filter is not None:
            ix = np.where((xs >= bx1) & (xs <= bx2))[0]
            iy = np.where((ys >= by1) & (ys <= by2))[0]
            iz = np.where((zs >= bz1) & (zs <= bz2))[0]
            if ix.size == 0 or iy.size == 0 or iz.size == 0:
                continue
            xs_s, ys_s, zs_s = xs[ix], ys[iy], zs[iz]
            sub_t = temp_3d[np.ix_(ix, iy, iz)]
        else:
            xs_s, ys_s, zs_s = xs, ys, zs
            sub_t = temp_3d

        gx, gy, gz = np.meshgrid(xs_s, ys_s, zs_s, indexing="ij")
        pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
        vals = sub_t.ravel()
        valid = np.isfinite(vals)
        xyz_chunks.append(pts[valid])
        temp_chunks.append(vals[valid])

    if not xyz_chunks:
        raise RuntimeError(f"在指定空間範圍內提取不到任何 FDS 溫度點雲（t={actual_time:.2f} s）。")

    return actual_time, np.vstack(xyz_chunks), np.concatenate(temp_chunks)


def map_fds_temperature_to_abaqus(
    fds_case_dir: Path | str,
    mesh: StructuralMesh,
    target_time_s: float,
    output_dir: Path | str,
    *,
    k_neighbors: int = 8,
    idw_power: float = 2.0,
) -> TemperatureMappingResult:
    """將 FDS 3D 溫度場透過 cKDTree + IDW 映射至 Abaqus 節點，並寫出 CSV 與 `.inp`。"""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mins = mesh.node_coords.min(axis=0)
    maxs = mesh.node_coords.max(axis=0)
    bbox = (float(mins[0]), float(maxs[0]), float(mins[1]), float(maxs[1]), float(mins[2]), float(maxs[2]))

    actual_time, fds_xyz, fds_temp_c = extract_fds_temperature_cloud(
        fds_case_dir,
        target_time_s,
        bbox_filter=bbox,
        bbox_padding_m=3.0,
    )

    k = min(k_neighbors, len(fds_xyz))
    tree = cKDTree(fds_xyz)
    dists, idxs = tree.query(mesh.node_coords, k=k)
    if k == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    # 反距離加權內插（若距離極小則直接取該最近鄰溫度）
    near_exact = dists[:, 0] < 1e-6
    weights = 1.0 / np.maximum(dists, 1e-6) ** idw_power
    mapped_temp_c = np.sum(weights * fds_temp_c[idxs], axis=1) / np.sum(weights, axis=1)
    mapped_temp_c = np.where(near_exact, fds_temp_c[idxs[:, 0]], mapped_temp_c)
    # 夾限避免 FDS 邊界極端負值雜訊干擾材料本構模型
    mapped_temp_c = np.clip(mapped_temp_c, 20.0, 1500.0)

    steel_ky, steel_ke, conc_kc = compute_eurocode_reduction_factors(mapped_temp_c)
    min_dists = dists[:, 0]

    df = pd.DataFrame(
        {
            "node_id": mesh.node_ids,
            "x": np.round(mesh.node_coords[:, 0], 4),
            "y": np.round(mesh.node_coords[:, 1], 4),
            "z": np.round(mesh.node_coords[:, 2], 4),
            "temp_C": np.round(mapped_temp_c, 2),
            "temp_K": np.round(mapped_temp_c + 273.15, 2),
            "dist_to_fds_m": np.round(min_dists, 4),
            "steel_ky": np.round(steel_ky, 4),
            "steel_kE": np.round(steel_ke, 4),
            "concrete_kc": np.round(conc_kc, 4),
        }
    )

    csv_path = out_dir / "abaqus_nodal_temperatures.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # 輸出標準 Abaqus 預定義溫度場（單位：°C，與 Eurocode 表格一致）
    inp_lines = [
        "** ============================================================================",
        f"** FDS 3D Temperature Field Mapped to Abaqus Nodes (t_FDS = {actual_time:.2f} s)",
        f"** Nodes: {len(mesh.node_ids)} | Range: {mapped_temp_c.min():.2f} ~ {mapped_temp_c.max():.2f} C",
        "** ============================================================================",
        "*INITIAL CONDITIONS, TYPE=TEMPERATURE",
    ]
    for nid, tc in zip(mesh.node_ids, mapped_temp_c):
        inp_lines.append(f"{int(nid)}, {tc:.2f}")

    inp_path = out_dir / "abaqus_predefined_temp.inp"
    inp_path.write_text("\n".join(inp_lines) + "\n", encoding="utf-8")

    return TemperatureMappingResult(
        target_time_s=float(target_time_s),
        actual_fds_time_s=actual_time,
        n_nodes=len(mesh.node_ids),
        temp_min_c=float(mapped_temp_c.min()),
        temp_max_c=float(mapped_temp_c.max()),
        temp_mean_c=float(mapped_temp_c.mean()),
        max_nn_distance_m=float(min_dists.max()),
        min_steel_ky=float(steel_ky.min()),
        min_concrete_kc=float(conc_kc.min()),
        dataframe=df,
        csv_path=csv_path,
        inp_path=inp_path,
    )
