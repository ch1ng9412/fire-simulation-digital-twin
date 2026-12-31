#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BlastFOAM 建築牆面 VTK 超壓時程 → Abaqus 結構面載重 (*AMPLITUDE + *DSLOAD) 空間映射模組。

功能：
  1. 讀取 `postProcessing/wallOverpressure/<t>/overpressure_buildingWalls.vtk` 與
     `impulse_buildingWalls.vtk` 全部時間快照，計算各 VTK 牆面網格的中心座標。
  2. 以 `scipy.spatial.cKDTree` 將每一時間步的 BlastFOAM 牆面超壓映射到 Abaqus
     結構單元中心（依構件群組 + 空間子區域分區聚合，避免為上千單元建立過多重複曲線）。
  3. 同步解析高頻 `postProcessing/pressureProbes/0/overpressure`（260 步時序），
     記錄峰值超壓、波前到達時間與負壓相，供報告書檢核。
  4. 匯出：
     - `abaqus_surface_overpressure.csv`（每單元的峰值超壓、衝量與時程摘要）
     - `abaqus_blast_amplitudes.inp`（標準 Abaqus `*AMPLITUDE`、`*ELSET` 與 `*DSLOAD` 載重卡）
     - `blast_mapping_summary.json`（完整統計與探針峰值彙整）
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pyvista as pv
from scipy.spatial import cKDTree

from src.coupling.structural_mesh import StructuralMesh


@dataclass
class ProbeSeries:
    times_s: np.ndarray
    probe_coords: list[tuple[float, float, float]]
    overpressure_pa: np.ndarray  # shape (n_t, n_probes)


@dataclass
class BlastMappingResult:
    times_s: list[float]
    n_elements: int
    n_load_zones: int
    max_mapped_overpressure_pa: float
    min_mapped_overpressure_pa: float
    max_mapped_impulse_pa_s: float
    max_nn_distance_m: float
    element_df: pd.DataFrame
    zone_histories_pa: dict[str, list[tuple[float, float]]]
    probe_series: Optional[ProbeSeries]
    csv_path: Path
    inp_path: Path
    summary_json_path: Path


def read_blastfoam_probes(blast_case_dir: Path | str) -> Optional[ProbeSeries]:
    """讀取並合併 BlastFOAM `postProcessing/pressureProbes/<t>/overpressure` 全部續算段時程。"""
    probes_root = Path(blast_case_dir) / "postProcessing" / "pressureProbes"
    if not probes_root.exists():
        return None

    time_dirs: list[tuple[float, Path]] = []
    for d in probes_root.iterdir():
        if not d.is_dir():
            continue
        pf = d / "overpressure"
        if not pf.exists():
            continue
        try:
            time_dirs.append((float(d.name), pf))
        except ValueError:
            continue

    if not time_dirs:
        return None

    time_dirs.sort(key=lambda item: item[0])

    coords: list[tuple[float, float, float]] = []
    segments: list[np.ndarray] = []
    for _, probe_file in time_dirs:
        seg_coords: list[tuple[float, float, float]] = []
        data_lines: list[str] = []
        for raw in probe_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                # 格式: # Probe 0 (263.546 172.755 0.382)
                if "Probe" in line and "(" in line and ")" in line:
                    inner = line[line.index("(") + 1 : line.index(")")]
                    nums = [float(v) for v in inner.split()]
                    if len(nums) == 3:
                        seg_coords.append((nums[0], nums[1], nums[2]))
            else:
                data_lines.append(line)
        if not coords and seg_coords:
            coords = seg_coords
        if not data_lines:
            continue
        parsed_rows: list[list[float]] = []
        expected_cols: Optional[int] = None
        for dline in data_lines:
            parts = dline.split()
            try:
                vals = [float(tok) for tok in parts]
            except ValueError:
                continue
            if expected_cols is None:
                expected_cols = len(vals)
            if len(vals) == expected_cols:
                parsed_rows.append(vals)
        if not parsed_rows:
            continue
        arr = np.asarray(parsed_rows, dtype=np.float64)
        segments.append(arr)

    if not segments:
        return None

    # 依時間排序並去除續算接縫處重疊時間點（保留較後段續算資料）
    merged_rows: list[np.ndarray] = []
    for idx, seg in enumerate(segments):
        if idx + 1 < len(segments):
            next_t0 = float(segments[idx + 1][0, 0])
            seg = seg[seg[:, 0] < next_t0]
        if len(seg) > 0:
            merged_rows.append(seg)

    if not merged_rows:
        return None

    full = np.vstack(merged_rows)
    order = np.argsort(full[:, 0], kind="mergesort")
    full = full[order]

    ov = full[:, 1:].astype(np.float64)
    # 濾除 OpenFOAM 找不到網格時寫入之極端哨兵值 (如 -1.79769e+307)
    ov[np.abs(ov) > 1e12] = np.nan

    # 濾除斷點續算重啟瞬間（前後皆有非零超壓）寫入之全零偽影列
    keep_mask = np.ones(len(full), dtype=bool)
    row_max_abs = np.nanmax(np.abs(ov), axis=1)
    for i in range(1, len(full) - 1):
        if (
            np.isfinite(row_max_abs[i])
            and row_max_abs[i] < 1e-6
            and np.isfinite(row_max_abs[i - 1])
            and row_max_abs[i - 1] > 100.0
            and np.isfinite(row_max_abs[i + 1])
            and row_max_abs[i + 1] > 100.0
        ):
            keep_mask[i] = False
    full = full[keep_mask]
    ov = ov[keep_mask]

    return ProbeSeries(
        times_s=full[:, 0],
        probe_coords=coords,
        overpressure_pa=ov,
    )


def _extract_vtk_centers_and_values(vtk_path: Path) -> tuple[np.ndarray, np.ndarray]:
    mesh = pv.read(str(vtk_path))
    if mesh.cell_data:
        key = list(mesh.cell_data.keys())[0]
        vals = np.asarray(mesh.cell_data[key], dtype=np.float64)
        centers = np.asarray(mesh.cell_centers().points, dtype=np.float64)
    elif mesh.point_data:
        key = list(mesh.point_data.keys())[0]
        vals = np.asarray(mesh.point_data[key], dtype=np.float64)
        centers = np.asarray(mesh.points, dtype=np.float64)
    else:
        raise ValueError(f"VTK 檔案不含任何 cell_data 或 point_data：{vtk_path}")
    valid = np.isfinite(vals)
    return centers[valid], vals[valid]


def load_wall_vtk_snapshots(
    blast_case_dir: Path | str,
) -> tuple[list[float], list[tuple[np.ndarray, np.ndarray]], list[Optional[tuple[np.ndarray, np.ndarray]]]]:
    """載入 `postProcessing/wallOverpressure/` 下全部時間步的牆面超壓與衝量 VTK。"""
    wo_dir = Path(blast_case_dir) / "postProcessing" / "wallOverpressure"
    if not wo_dir.exists():
        raise FileNotFoundError(f"找不到 BlastFOAM 牆面超壓輸出目錄：{wo_dir}")

    numeric_dirs: list[tuple[float, Path]] = []
    for d in wo_dir.iterdir():
        if not d.is_dir():
            continue
        try:
            numeric_dirs.append((float(d.name), d))
        except ValueError:
            continue
    numeric_dirs.sort(key=lambda item: item[0])
    t_dirs = [d for _, d in numeric_dirs]
    if not t_dirs:
        raise RuntimeError(f"{wo_dir} 中沒有任何數值時間步子目錄。")

    times: list[float] = []
    ov_snaps: list[tuple[np.ndarray, np.ndarray]] = []
    imp_snaps: list[Optional[tuple[np.ndarray, np.ndarray]]] = []

    for d in t_dirs:
        ov_files = sorted(d.glob("overpressure_*.vtk"))
        if not ov_files:
            continue
        times.append(float(d.name))
        # 合併同一時間步內全部牆面 patch VTK，避免多 patch 時漏讀
        ov_parts = [_extract_vtk_centers_and_values(fp) for fp in ov_files]
        ov_pts = np.vstack([p[0] for p in ov_parts])
        ov_vals = np.concatenate([p[1] for p in ov_parts])
        ov_snaps.append((ov_pts, ov_vals))

        imp_files = sorted(d.glob("impulse_*.vtk"))
        if imp_files:
            imp_parts = [_extract_vtk_centers_and_values(fp) for fp in imp_files]
            imp_snaps.append(
                (
                    np.vstack([p[0] for p in imp_parts]),
                    np.concatenate([p[1] for p in imp_parts]),
                )
            )
        else:
            imp_snaps.append(None)

    if not times:
        raise RuntimeError(f"在 {wo_dir} 中找不到任何 overpressure_*.vtk 檔案。")

    # 濾除 BlastFOAM 斷點續算重啟瞬間（如 t=0.016 s）overpressure functionObject 尚未更新前寫入之全零偽影幀
    keep_indices: list[int] = []
    max_abs_list = [float(np.max(np.abs(vals))) if len(vals) > 0 else 0.0 for _, vals in ov_snaps]
    for i in range(len(times)):
        if (
            0 < i < len(times) - 1
            and max_abs_list[i] < 1e-6
            and max_abs_list[i - 1] > 100.0
            and max_abs_list[i + 1] > 100.0
        ):
            continue
        keep_indices.append(i)

    times = [times[i] for i in keep_indices]
    ov_snaps = [ov_snaps[i] for i in keep_indices]
    imp_snaps = [imp_snaps[i] for i in keep_indices]
    return times, ov_snaps, imp_snaps


def _assign_load_zones(
    mesh: StructuralMesh,
    peak_overpressure_pa: np.ndarray,
    *,
    zone_grid_m: float = 4.0,
) -> list[str]:
    """依結構構件類型 + 空間網格（預設每 4m 一區）劃分 Abaqus 載重分區。"""
    eid_to_component: dict[int, str] = {}
    for comp_name, eids in mesh.elsets.items():
        for eid in eids:
            eid_to_component[int(eid)] = comp_name

    zones: list[str] = []
    mins = mesh.elem_centroids.min(axis=0)
    for idx, eid in enumerate(mesh.elem_ids):
        comp = eid_to_component.get(int(eid), "STRUCT")
        c = mesh.elem_centroids[idx]
        ix = int(np.floor((c[0] - mins[0]) / zone_grid_m))
        iy = int(np.floor((c[1] - mins[1]) / zone_grid_m))
        zones.append(f"{comp}_X{ix}_Y{iy}")
    return zones


def map_blast_pressure_to_abaqus(
    blast_case_dir: Path | str,
    mesh: StructuralMesh,
    output_dir: Path | str,
    *,
    k_neighbors: int = 6,
    max_search_dist_m: float = 2.0,
    zone_grid_m: float = 4.0,
    min_zone_peak_pa: float = 500.0,
    step_duration_s: Optional[float] = None,
    tail_decay_s: float = 0.002,
) -> BlastMappingResult:
    """將 BlastFOAM 牆面超壓 VTK 時序映射至 Abaqus 結構單元並匯出 `*AMPLITUDE` / `*DSLOAD`。"""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    times, ov_snaps, imp_snaps = load_wall_vtk_snapshots(blast_case_dir)
    n_t = len(times)
    n_elem = len(mesh.elem_ids)

    elem_ov_history = np.zeros((n_t, n_elem), dtype=np.float64)
    elem_imp_history = np.zeros((n_t, n_elem), dtype=np.float64)
    nearest_dists = np.zeros(n_elem, dtype=np.float64)

    for ti in range(n_t):
        vtk_pts, vtk_ov = ov_snaps[ti]
        k = min(k_neighbors, len(vtk_pts))
        tree = cKDTree(vtk_pts)
        dists, idxs = tree.query(mesh.elem_centroids, k=k)
        if k == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]

        if ti == n_t - 1:
            nearest_dists = dists[:, 0]

        weights = 1.0 / np.maximum(dists, 1e-4) ** 2
        mapped = np.sum(weights * vtk_ov[idxs], axis=1) / np.sum(weights, axis=1)
        # 若結構單元遠離 BlastFOAM 牆面超過搜尋半徑，超壓設為 0 避免外插失真
        mapped = np.where(dists[:, 0] <= max_search_dist_m, mapped, 0.0)
        elem_ov_history[ti] = mapped

        if imp_snaps[ti] is not None:
            imp_pts, imp_vals = imp_snaps[ti]  # type: ignore[misc]
            if len(imp_pts) == len(vtk_pts) and np.allclose(imp_pts, vtk_pts, atol=1e-6):
                mapped_imp = np.sum(weights * imp_vals[idxs], axis=1) / np.sum(weights, axis=1)
                mapped_imp = np.where(dists[:, 0] <= max_search_dist_m, mapped_imp, 0.0)
            else:
                itree = cKDTree(imp_pts)
                idists, iidxs = itree.query(mesh.elem_centroids, k=min(k_neighbors, len(imp_pts)))
                if idists.ndim == 1:
                    idists, iidxs = idists[:, None], iidxs[:, None]
                iw = 1.0 / np.maximum(idists, 1e-4) ** 2
                mapped_imp = np.sum(iw * imp_vals[iidxs], axis=1) / np.sum(iw, axis=1)
                mapped_imp = np.where(idists[:, 0] <= max_search_dist_m, mapped_imp, 0.0)
            elem_imp_history[ti] = mapped_imp

    peak_ov_idx = np.argmax(elem_ov_history, axis=0)
    peak_ov_pa = elem_ov_history[peak_ov_idx, np.arange(n_elem)]
    min_ov_pa = elem_ov_history.min(axis=0)
    peak_t_s = np.array([times[int(i)] for i in peak_ov_idx], dtype=np.float64)
    final_imp = elem_imp_history.max(axis=0)

    zone_ids = _assign_load_zones(mesh, peak_ov_pa, zone_grid_m=zone_grid_m)

    elem_df = pd.DataFrame(
        {
            "elem_id": mesh.elem_ids,
            "zone_id": zone_ids,
            "cx": np.round(mesh.elem_centroids[:, 0], 4),
            "cy": np.round(mesh.elem_centroids[:, 1], 4),
            "cz": np.round(mesh.elem_centroids[:, 2], 4),
            "area_m2": np.round(mesh.elem_areas, 4),
            "peak_overpressure_Pa": np.round(peak_ov_pa, 2),
            "peak_overpressure_kPa": np.round(peak_ov_pa / 1000.0, 3),
            "min_overpressure_kPa": np.round(min_ov_pa / 1000.0, 3),
            "peak_time_s": peak_t_s,
            "max_impulse_Pa_s": np.round(final_imp, 2),
            "dist_to_vtk_m": np.round(nearest_dists, 4),
        }
    )
    csv_path = out_dir / "abaqus_surface_overpressure.csv"
    elem_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # 僅針對 2D 殼單元 (S4R/S3R) 建立 *SURFACE (SNEG) 與 *DSLOAD 面壓分區，跳過 1D 梁柱 (B31)
    zone_to_indices: dict[str, list[int]] = {}
    for idx, zid in enumerate(zone_ids):
        if not mesh.is_shell_element(idx):
            continue
        zone_to_indices.setdefault(zid, []).append(idx)

    zone_histories: dict[str, list[tuple[float, float]]] = {}
    active_zones: list[tuple[str, list[int], list[tuple[float, float]]]] = []

    for zid, idxs in sorted(zone_to_indices.items()):
        areas = np.maximum(mesh.elem_areas[idxs], 1e-6)
        hist: list[tuple[float, float]] = []
        max_abs = 0.0
        for ti, t_val in enumerate(times):
            p_zone = float(np.average(elem_ov_history[ti, idxs], weights=areas))
            hist.append((float(t_val), round(p_zone, 2)))
            max_abs = max(max_abs, abs(p_zone))
        # 當 Abaqus 分析步時長大於 BlastFOAM 最後快照時間時，補上平滑衰減歸零尾段，
        # 防止 Abaqus 預設將最後一筆非零超壓水平維持不變而注入虛假靜壓衝量 (C2 修正)。
        if step_duration_s is not None and hist:
            t_last, p_last = hist[-1]
            if step_duration_s > t_last + 1e-6 and abs(p_last) > 1.0:
                t_zero = min(t_last + max(tail_decay_s, 1e-4), float(step_duration_s))
                if t_zero > t_last + 1e-6:
                    hist.append((round(t_zero, 6), 0.0))
                if float(step_duration_s) > t_zero + 1e-6:
                    hist.append((round(float(step_duration_s), 6), 0.0))
        zone_histories[zid] = hist
        if max_abs >= min_zone_peak_pa:
            active_zones.append((zid, idxs, hist))

    inp_lines: list[str] = [
        "** ============================================================================",
        "** BlastFOAM Wall Overpressure Time-History Mapped to Abaqus (Unit: Pa, s)",
        f"** Snapshots: {times} s | Active Load Zones: {len(active_zones)}",
        "** ============================================================================",
    ]
    # 1. 分區 *ELSET 與對應的殼體受爆面 *SURFACE (SNEG = 面對 1F 室內之受壓面，正壓推向 +normal 室外/上方)
    for zid, idxs, _ in active_zones:
        eids = [int(mesh.elem_ids[i]) for i in idxs]
        inp_lines.append(f"*ELSET, ELSET=LOAD_{zid}")
        for i in range(0, len(eids), 10):
            inp_lines.append(", ".join(str(e) for e in eids[i : i + 10]))
        inp_lines.append(f"*SURFACE, TYPE=ELEMENT, NAME=SURF_{zid}")
        inp_lines.append(f"LOAD_{zid}, SNEG")

    # 2. 分區 *AMPLITUDE（Pa）
    for zid, _, hist in active_zones:
        inp_lines.append(f"*AMPLITUDE, NAME=AMP_{zid}, TIME=STEP TIME")
        pairs = [f"{t:.6f}, {p:.2f}" for t, p in hist]
        for i in range(0, len(pairs), 4):
            inp_lines.append(", ".join(pairs[i : i + 4]))

    # 3. 對應 *DSLOAD 卡片（放入 *STEP 內，指向合法之 *SURFACE 名稱 SURF_<zid>）
    inp_lines.extend(
        [
            "** ----------------------------------------------------------------------------",
            "** 以下 *DSLOAD 卡片可於 Abaqus/Explicit *STEP 內以 *INCLUDE 導入：",
            "** (使用 *SURFACE=SURF_<zid>，基準壓力值設為 1.0 Pa，實際時程由 *AMPLITUDE 驅動)",
            "** ----------------------------------------------------------------------------",
        ]
    )
    dsload_lines: list[str] = []
    for zid, _, _ in active_zones:
        dsload_lines.append(f"*DSLOAD, AMPLITUDE=AMP_{zid}")
        dsload_lines.append(f"SURF_{zid}, P, 1.0")

    inp_path = out_dir / "abaqus_blast_amplitudes.inp"
    inp_path.write_text("\n".join(inp_lines) + "\n", encoding="utf-8")

    dsload_path = out_dir / "abaqus_blast_dsloads.inp"
    dsload_path.write_text("\n".join(dsload_lines) + "\n", encoding="utf-8")

    probes = read_blastfoam_probes(blast_case_dir)
    probe_summary: list[dict[str, Any]] = []
    if probes is not None:
        for j in range(probes.overpressure_pa.shape[1]):
            col = probes.overpressure_pa[:, j]
            if not np.any(np.isfinite(col)):
                continue
            mx_i = int(np.nanargmax(col))
            if float(col[mx_i]) > 100.0:
                probe_summary.append(
                    {
                        "probe_id": j,
                        "xyz": list(probes.probe_coords[j]) if j < len(probes.probe_coords) else None,
                        "peak_overpressure_kPa": round(float(col[mx_i]) / 1000.0, 3),
                        "arrival_peak_ms": round(float(probes.times_s[mx_i]) * 1000.0, 3),
                        "min_overpressure_kPa": round(float(np.nanmin(col)) / 1000.0, 3),
                    }
                )

    shell_indices = [i for i in range(n_elem) if mesh.is_shell_element(i)]
    max_shell_ov_kpa = (
        round(float(peak_ov_pa[shell_indices].max()) / 1000.0, 3) if shell_indices else 0.0
    )
    max_shell_nn_m = (
        round(float(nearest_dists[shell_indices].max()), 4) if shell_indices else 0.0
    )

    summary = {
        "blast_case_dir": str(Path(blast_case_dir).resolve()),
        "vtk_times_s": times,
        "step_duration_s": float(step_duration_s) if step_duration_s is not None else float(times[-1]),
        "tail_decay_s": float(tail_decay_s),
        "n_elements": n_elem,
        "n_shell_elements": len(shell_indices),
        "n_active_load_zones": len(active_zones),
        "max_mapped_overpressure_kPa": round(float(peak_ov_pa.max()) / 1000.0, 3),
        "max_shell_overpressure_kPa": max_shell_ov_kpa,
        "min_mapped_overpressure_kPa": round(float(min_ov_pa.min()) / 1000.0, 3),
        "max_mapped_impulse_Pa_s": round(float(final_imp.max()), 2),
        "max_nn_distance_m": round(float(nearest_dists.max()), 4),
        "max_shell_nn_distance_m": max_shell_nn_m,
        "active_probes": probe_summary,
    }
    summary_json_path = out_dir / "blast_mapping_summary.json"
    summary_json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    return BlastMappingResult(
        times_s=times,
        n_elements=n_elem,
        n_load_zones=len(active_zones),
        max_mapped_overpressure_pa=float(peak_ov_pa.max()),
        min_mapped_overpressure_pa=float(min_ov_pa.min()),
        max_mapped_impulse_pa_s=float(final_imp.max()),
        max_nn_distance_m=float(nearest_dists.max()),
        element_df=elem_df,
        zone_histories_pa=zone_histories,
        probe_series=probes,
        csv_path=csv_path,
        inp_path=inp_path,
        summary_json_path=summary_json_path,
    )
