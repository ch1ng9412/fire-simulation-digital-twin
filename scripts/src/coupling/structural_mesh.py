#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Abaqus 結構網格資料結構、`.inp` 讀取器與明揚 1F 爆炸區子結構模型產生器。

設計目的：
  1. 若使用者已在 Abaqus/CAE 建立自訂結構模型（`.inp`），可直接透過
     `load_abaqus_inp_mesh()` 載入真實節點 (`*NODE`)、單元 (`*ELEMENT`) 與構件集合。
  2. 透過 `build_mingyang_representative_mesh()` 依據明揚 FDS 建築真實座標（單位：m）
     自動產出 1F 東北爆炸核心區之「框架＋RC 牆板＋真實開窗玻璃」多構件子結構模型：
       - `WALL_NORTH`    : 北側 RC 外牆（Y = 178.5 m，扣除真實窗洞）
       - `WALL_EAST`     : 東側 RC 外牆（X = 270.8 m，扣除真實窗洞）
       - `GLASS_WINDOWS` : 還原明揚 FDS 北牆與東牆 `Z = 1.0~2.8 m` 真實玻璃窗區域（S4R，脆性破壞）
       - `SLAB_2F`       : 1F 天花板 / 2F 樓板（Z = 2.8 m，S4R）
       - `STEEL_COLUMNS` : 1F 鋼構承重柱網（B31，Eurocode 3 高溫折減，柱腳固接）
       - `STEEL_BEAMS`   : 2F 樓板鋼構主梁網格（B31，Eurocode 3 高溫折減）
     總節點數於預設 `elem_size = 1.0 m` 僅約 387 個（於 `0.75 m` 約 640 個），
     完全符合 Abaqus Learning Edition 1,000 節點上限。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# 明揚原始 FDS 模型 (minyung_c40p_cloud.fds) 中 1F 東北區外牆真實玻璃窗開孔範圍 (Z = 1.0 ~ 2.8 m)
MINGYANG_NORTH_WINDOWS_X: Tuple[Tuple[float, float], ...] = (
    (252.8, 254.0),
    (255.8, 259.4),
    (261.2, 264.8),
    (266.6, 268.4),
)
MINGYANG_EAST_WINDOWS_Y: Tuple[Tuple[float, float], ...] = (
    (168.5, 171.0),
    (173.0, 176.5),
)
MINGYANG_WINDOW_Z_RANGE: Tuple[float, float] = (1.0, 2.8)


@dataclass
class StructuralMesh:
    """統一的結構有限元素網格表示（座標單位與 FDS / BlastFOAM 統一為公尺 m）。"""

    node_ids: np.ndarray            # shape (N,), int
    node_coords: np.ndarray         # shape (N, 3), float64 (x, y, z)
    elem_ids: np.ndarray            # shape (M,), int
    elem_connectivity: list[list[int]]  # 每個單元的節點 ID 清單
    elem_centroids: np.ndarray      # shape (M, 3), float64
    elem_normals: np.ndarray        # shape (M, 3), float64（供壓力載重方向參考）
    elem_areas: np.ndarray          # shape (M,), float64（1D 梁柱單元為長度）
    elsets: Dict[str, list[int]] = field(default_factory=dict)
    nsets: Dict[str, list[int]] = field(default_factory=dict)
    elem_types: Dict[int, str] = field(default_factory=dict)
    pin_mpcs: list[tuple[int, int]] = field(default_factory=list)  # (slave_node, master_node) *MPC PIN
    source: str = "representative"

    def is_shell_element(self, elem_idx: int) -> bool:
        """回傳第 elem_idx 個單元是否為可承受面壓 (*DSLOAD SNEG) 的 2D 殼單元。"""
        eid = int(self.elem_ids[elem_idx])
        etype = self.elem_types.get(eid, "").upper()
        if etype.startswith(("B", "T", "C3D", "DC3D")):  # 1D 梁柱/桁架 或 3D 實體單元
            return False
        n_nodes = len(self.elem_connectivity[elem_idx])
        return n_nodes in (3, 4)


def _compute_elem_geom(
    coords_map: dict[int, np.ndarray], conn: list[int]
) -> tuple[np.ndarray, np.ndarray, float]:
    pts = np.array([coords_map[nid] for nid in conn], dtype=np.float64)
    centroid = pts.mean(axis=0)
    if len(pts) >= 3:
        v1 = pts[1] - pts[0]
        v2 = pts[-1] - pts[0]
        cross = np.cross(v1, v2)
        norm_len = float(np.linalg.norm(cross))
        area = norm_len * 0.5 if len(pts) == 3 else norm_len
        normal = cross / norm_len if norm_len > 1e-12 else np.array([0.0, 0.0, 1.0])
    elif len(pts) == 2:
        seg = pts[1] - pts[0]
        area = float(np.linalg.norm(seg))  # 1D 梁柱記錄長度 (m)
        normal = np.array([0.0, 0.0, 1.0])
    else:
        normal = np.array([0.0, 0.0, 1.0])
        area = 0.0
    return centroid, normal, area


def load_abaqus_inp_mesh(inp_path: Path | str) -> StructuralMesh:
    """解析標準 Abaqus `.inp` 檔案中的 `*NODE`、`*ELEMENT`、`*ELSET`、`*NSET`。"""
    path = Path(inp_path)
    if not path.exists():
        raise FileNotFoundError(f"找不到 Abaqus 輸入檔：{path}")

    nodes: list[tuple[int, float, float, float]] = []
    elements: list[tuple[int, list[int], Optional[str], str]] = []
    elsets: Dict[str, list[int]] = {}
    nsets: Dict[str, list[int]] = {}
    pin_mpcs: list[tuple[int, int]] = []

    section: Optional[str] = None
    active_set_name: Optional[str] = None
    active_elem_elset: Optional[str] = None
    active_elem_type: str = "S4R"
    is_generate = False

    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("**"):
            continue

        if line.startswith("*"):
            parts = [p.strip() for p in line.split(",")]
            kw = parts[0].upper()
            params: dict[str, str] = {}
            for p in parts[1:]:
                if "=" in p:
                    k, v = p.split("=", 1)
                    params[k.strip().upper()] = v.strip()
                else:
                    params[p.upper()] = "TRUE"

            is_generate = "GENERATE" in params
            if kw == "*NODE":
                section = "NODE"
            elif kw == "*ELEMENT":
                section = "ELEMENT"
                active_elem_elset = params.get("ELSET")
                active_elem_type = params.get("TYPE", "S4R").upper()
                if active_elem_elset:
                    elsets.setdefault(active_elem_elset, [])
            elif kw == "*ELSET":
                section = "ELSET"
                active_set_name = params.get("ELSET", "DEFAULT_ELSET")
                elsets.setdefault(active_set_name, [])
            elif kw == "*NSET":
                section = "NSET"
                active_set_name = params.get("NSET", "DEFAULT_NSET")
                nsets.setdefault(active_set_name, [])
            elif kw == "*MPC":
                section = "MPC"
            else:
                section = None
            continue

        tokens = [t.strip() for t in line.split(",") if t.strip()]
        if section == "NODE" and len(tokens) >= 4:
            nid = int(tokens[0])
            nodes.append((nid, float(tokens[1]), float(tokens[2]), float(tokens[3])))
        elif section == "ELEMENT" and len(tokens) >= 3:
            eid = int(tokens[0])
            conn = [int(t) for t in tokens[1:]]
            elements.append((eid, conn, active_elem_elset, active_elem_type))
            if active_elem_elset:
                elsets[active_elem_elset].append(eid)
        elif section == "ELSET" and active_set_name:
            if is_generate:
                vals = [int(t) for t in tokens if t.lstrip("-").isdigit()]
                if len(vals) >= 2:
                    step = vals[2] if len(vals) >= 3 else 1
                    elsets[active_set_name].extend(range(vals[0], vals[1] + 1, step))
            else:
                for t in tokens:
                    if t.lstrip("-").isdigit():
                        elsets[active_set_name].append(int(t))
                    elif t in elsets:
                        elsets[active_set_name].extend(elsets[t])
        elif section == "NSET" and active_set_name:
            if is_generate:
                vals = [int(t) for t in tokens if t.lstrip("-").isdigit()]
                if len(vals) >= 2:
                    step = vals[2] if len(vals) >= 3 else 1
                    nsets[active_set_name].extend(range(vals[0], vals[1] + 1, step))
            else:
                for t in tokens:
                    if t.lstrip("-").isdigit():
                        nsets[active_set_name].append(int(t))
                    elif t in nsets:
                        nsets[active_set_name].extend(nsets[t])
        elif section == "MPC" and len(tokens) >= 3:
            if tokens[0].upper() == "PIN" and tokens[1].lstrip("-").isdigit() and tokens[2].lstrip("-").isdigit():
                pin_mpcs.append((int(tokens[1]), int(tokens[2])))

    if not nodes or not elements:
        raise ValueError(f"Abaqus .inp 缺少有效 *NODE ({len(nodes)}) 或 *ELEMENT ({len(elements)})：{path}")

    node_ids = np.array([n[0] for n in nodes], dtype=np.int64)
    node_coords = np.array([[n[1], n[2], n[3]] for n in nodes], dtype=np.float64)
    coords_map = {int(nid): coord for nid, coord in zip(node_ids, node_coords)}

    elem_ids = np.array([e[0] for e in elements], dtype=np.int64)
    elem_conn = [e[1] for e in elements]
    elem_types = {int(e[0]): e[3] for e in elements}

    centroids = np.zeros((len(elements), 3), dtype=np.float64)
    normals = np.zeros((len(elements), 3), dtype=np.float64)
    areas = np.zeros(len(elements), dtype=np.float64)
    for i, conn in enumerate(elem_conn):
        c, n, a = _compute_elem_geom(coords_map, conn)
        centroids[i] = c
        normals[i] = n
        areas[i] = a

    return StructuralMesh(
        node_ids=node_ids,
        node_coords=node_coords,
        elem_ids=elem_ids,
        elem_connectivity=elem_conn,
        elem_centroids=centroids,
        elem_normals=normals,
        elem_areas=areas,
        elsets=elsets,
        nsets=nsets,
        elem_types=elem_types,
        pin_mpcs=pin_mpcs,
        source=str(path),
    )


def _in_any_interval(val: float, intervals: Tuple[Tuple[float, float], ...]) -> bool:
    return any(lo <= val <= hi for lo, hi in intervals)


def build_mingyang_representative_mesh(
    *,
    x_range: Tuple[float, float] = (250.0, 270.8),
    y_range: Tuple[float, float] = (167.5, 178.5),
    z_floor: float = -0.2,
    z_ceiling: float = 2.8,
    elem_size: float = 1.0,
    include_windows: bool = True,
    include_steel_frame: bool = True,
) -> StructuralMesh:
    """建立明揚工廠 1F 東北爆炸區子結構模型（RC 外牆／樓板 ＋ 真實開窗玻璃 ＋ 鋼構梁柱框架）。

    結構構件（完全對齊明揚 FDS 座標系）：
      - `WALL_NORTH`    : 北側 RC 外牆 Y = 178.5 m，扣除真實窗洞
      - `WALL_EAST`     : 東側 RC 外牆 X = 270.8 m，扣除真實窗洞
      - `GLASS_WINDOWS` : 還原明揚 FDS 北牆與東牆 `Z = 1.0~2.8 m` 真實玻璃窗區域（S4R）
      - `SLAB_2F`       : 1F 天花板 / 2F 樓板 Z = 2.8 m（S4R）
      - `STEEL_COLUMNS` : 1F 承重鋼柱網（B31，柱腳併入 FIXED_BASE 固接）
      - `STEEL_BEAMS`   : 2F 樓板鋼構主梁（B31，與 SLAB_2F 共享節點）
    """
    node_map: dict[tuple[float, float, float], int] = {}
    node_coords_list: list[tuple[float, float, float]] = []

    def add_node(x: float, y: float, z: float) -> int:
        key = (round(float(x), 4), round(float(y), 4), round(float(z), 4))
        if key not in node_map:
            node_map[key] = len(node_coords_list) + 1  # Abaqus 節點編號從 1 起算
            node_coords_list.append(key)
        return node_map[key]

    elem_ids_list: list[int] = []
    elem_conn_list: list[list[int]] = []
    elem_types: Dict[int, str] = {}
    elsets: Dict[str, list[int]] = {"WALL_NORTH": [], "WALL_EAST": [], "SLAB_2F": []}
    if include_windows:
        elsets["GLASS_WINDOWS"] = []
    if include_steel_frame:
        elsets["STEEL_COLUMNS"] = []
        elsets["STEEL_BEAMS"] = []
    base_nodes: set[int] = set()

    nx = max(2, int(round((x_range[1] - x_range[0]) / elem_size)))
    ny = max(2, int(round((y_range[1] - y_range[0]) / elem_size)))
    xs = np.linspace(x_range[0], x_range[1], nx + 1)
    ys = np.linspace(y_range[0], y_range[1], ny + 1)

    # Z 軸格線精準對齊明揚 FDS 窗台高度 (Z = 1.0 m) 與 2F 樓板高度 (Z = 2.8 m)
    win_z_lo, win_z_hi = MINGYANG_WINDOW_Z_RANGE
    if include_windows and z_floor < win_z_lo < z_ceiling:
        nz_low = max(1, int(round((win_z_lo - z_floor) / elem_size)))
        nz_high = max(2, int(round((z_ceiling - win_z_lo) / elem_size)))
        z_low = np.linspace(z_floor, win_z_lo, nz_low + 1)
        z_high = np.linspace(win_z_lo, z_ceiling, nz_high + 1)[1:]
        zs = np.concatenate([z_low, z_high])
    else:
        nz = max(2, int(round((z_ceiling - z_floor) / elem_size)))
        zs = np.linspace(z_floor, z_ceiling, nz + 1)
    nz = len(zs) - 1

    next_eid = 1

    # 1. 北側外牆 (Y = y_range[1])，正法向量指向室外 (+Y)
    for ix in range(nx):
        xm = 0.5 * (xs[ix] + xs[ix + 1])
        for iz in range(nz):
            zm = 0.5 * (zs[iz] + zs[iz + 1])
            n1 = add_node(xs[ix], y_range[1], zs[iz])
            n2 = add_node(xs[ix + 1], y_range[1], zs[iz])
            n3 = add_node(xs[ix + 1], y_range[1], zs[iz + 1])
            n4 = add_node(xs[ix], y_range[1], zs[iz + 1])
            if iz == 0:
                base_nodes.update((n1, n2))
            is_win = (
                include_windows
                and (win_z_lo <= zm <= win_z_hi)
                and _in_any_interval(xm, MINGYANG_NORTH_WINDOWS_X)
            )
            target_set = "GLASS_WINDOWS" if is_win else "WALL_NORTH"
            elem_ids_list.append(next_eid)
            elem_conn_list.append([n1, n4, n3, n2])
            elem_types[next_eid] = "S4R"
            elsets[target_set].append(next_eid)
            next_eid += 1

    # 2. 東側外牆 (X = x_range[1])，正法向量指向室外 (+X)
    for iy in range(ny):
        ym = 0.5 * (ys[iy] + ys[iy + 1])
        for iz in range(nz):
            zm = 0.5 * (zs[iz] + zs[iz + 1])
            n1 = add_node(x_range[1], ys[iy], zs[iz])
            n2 = add_node(x_range[1], ys[iy + 1], zs[iz])
            n3 = add_node(x_range[1], ys[iy + 1], zs[iz + 1])
            n4 = add_node(x_range[1], ys[iy], zs[iz + 1])
            if iz == 0:
                base_nodes.update((n1, n2))
            is_win = (
                include_windows
                and (win_z_lo <= zm <= win_z_hi)
                and _in_any_interval(ym, MINGYANG_EAST_WINDOWS_Y)
            )
            target_set = "GLASS_WINDOWS" if is_win else "WALL_EAST"
            elem_ids_list.append(next_eid)
            elem_conn_list.append([n1, n2, n3, n4])
            elem_types[next_eid] = "S4R"
            elsets[target_set].append(next_eid)
            next_eid += 1

    # 3. 二樓樓板 / 一樓頂板 (Z = z_ceiling)，正法向量指向樓上 (+Z)
    for ix in range(nx):
        for iy in range(ny):
            n1 = add_node(xs[ix], ys[iy], z_ceiling)
            n2 = add_node(xs[ix + 1], ys[iy], z_ceiling)
            n3 = add_node(xs[ix + 1], ys[iy + 1], z_ceiling)
            n4 = add_node(xs[ix], ys[iy + 1], z_ceiling)
            elem_ids_list.append(next_eid)
            elem_conn_list.append([n1, n2, n3, n4])
            elem_types[next_eid] = "S4R"
            elsets["SLAB_2F"].append(next_eid)
            next_eid += 1

    # 4. 鋼構承重柱網 (STEEL_COLUMNS) 與 2F 主梁框架 (STEEL_BEAMS)（B31 梁單元，節點完全與樓板/牆對齊）
    if include_steel_frame:
        # 依廠房約 5.2 m 跨距選取 5 條 X 軸柱列與 3 條 Y 軸柱列（自動對齊既有網格索引）
        col_ixs = sorted({0, nx // 4, nx // 2, (3 * nx) // 4, nx})
        col_iys = sorted({0, ny // 2, ny})

        # 4a. 垂直鋼柱（避開正中央爆心儲區 (nx//2, ny//2)，維持真實內部作業淨空）
        for ix in col_ixs:
            for iy in col_iys:
                if ix == nx // 2 and iy == ny // 2:
                    continue
                cx, cy = xs[ix], ys[iy]
                for iz in range(nz):
                    n_bot = add_node(cx, cy, zs[iz])
                    n_top = add_node(cx, cy, zs[iz + 1])
                    if iz == 0:
                        base_nodes.add(n_bot)
                    elem_ids_list.append(next_eid)
                    elem_conn_list.append([n_bot, n_top])
                    elem_types[next_eid] = "B31"
                    elsets["STEEL_COLUMNS"].append(next_eid)
                    next_eid += 1

        # 4b. 2F 樓板水平主梁（沿 X 與 Y 柱列佈設，100% 共享 SLAB_2F 既有節點、不增加任何節點數）
        for iy in col_iys:
            cy = ys[iy]
            for ix in range(nx):
                n_a = add_node(xs[ix], cy, z_ceiling)
                n_b = add_node(xs[ix + 1], cy, z_ceiling)
                elem_ids_list.append(next_eid)
                elem_conn_list.append([n_a, n_b])
                elem_types[next_eid] = "B31"
                elsets["STEEL_BEAMS"].append(next_eid)
                next_eid += 1

        for ix in col_ixs:
            cx = xs[ix]
            for iy in range(ny):
                n_a = add_node(cx, ys[iy], z_ceiling)
                n_b = add_node(cx, ys[iy + 1], z_ceiling)
                elem_ids_list.append(next_eid)
                elem_conn_list.append([n_a, n_b])
                elem_types[next_eid] = "B31"
                elsets["STEEL_BEAMS"].append(next_eid)
                next_eid += 1

    # 移除空集合（例如關閉 windows 時）
    elsets = {k: v for k, v in elsets.items() if v}

    # 5. 玻璃窗框鉸接 (*MPC PIN)：分離玻璃窗與 200 mm RC 牆板/鋼構共用周界節點，
    #    僅耦合平動自由度 (U1, U2, U3)、釋放轉動約束 (UR1-UR3)，還原真實鋁窗橡膠墊片簡支邊界
    #    並徹底消除薄殼 (6 mm) 接剛性厚牆 (200 mm) 於 2 層網格下的剪力鎖死 (shear locking)
    pin_mpcs: list[tuple[int, int]] = []
    glass_eids_set = set(elsets.get("GLASS_WINDOWS", []))
    if glass_eids_set:
        struct_nodes: set[int] = set()
        for eid, conn in zip(elem_ids_list, elem_conn_list):
            if eid not in glass_eids_set:
                struct_nodes.update(conn)

        glass_perimeter_map: dict[int, int] = {}
        for idx, eid in enumerate(elem_ids_list):
            if eid not in glass_eids_set:
                continue
            new_conn: list[int] = []
            for nid in elem_conn_list[idx]:
                if nid in struct_nodes:
                    if nid not in glass_perimeter_map:
                        # 複製同座標之玻璃邊界節點並以 *MPC PIN 耦合至主結構窗框節點
                        new_nid = len(node_coords_list) + 1
                        node_coords_list.append(node_coords_list[nid - 1])
                        glass_perimeter_map[nid] = new_nid
                        pin_mpcs.append((new_nid, nid))
                    new_conn.append(glass_perimeter_map[nid])
                else:
                    new_conn.append(nid)
            elem_conn_list[idx] = new_conn

    node_ids = np.arange(1, len(node_coords_list) + 1, dtype=np.int64)
    node_coords = np.array(node_coords_list, dtype=np.float64)
    coords_map = {int(nid): coord for nid, coord in zip(node_ids, node_coords)}

    elem_ids = np.array(elem_ids_list, dtype=np.int64)
    centroids = np.zeros((len(elem_conn_list), 3), dtype=np.float64)
    normals = np.zeros((len(elem_conn_list), 3), dtype=np.float64)
    areas = np.zeros(len(elem_conn_list), dtype=np.float64)
    for i, conn in enumerate(elem_conn_list):
        c, n, a = _compute_elem_geom(coords_map, conn)
        centroids[i] = c
        normals[i] = n
        areas[i] = a

    nsets = {
        "ALL_NODES": node_ids.tolist(),
        "FIXED_BASE": sorted(base_nodes),
    }
    return StructuralMesh(
        node_ids=node_ids,
        node_coords=node_coords,
        elem_ids=elem_ids,
        elem_connectivity=elem_conn_list,
        elem_centroids=centroids,
        elem_normals=normals,
        elem_areas=areas,
        elsets=elsets,
        nsets=nsets,
        elem_types=elem_types,
        pin_mpcs=pin_mpcs,
        source="mingyang_1F_NE_substructure",
    )


def export_structural_mesh_inp(mesh: StructuralMesh, output_path: Path | str) -> Path:
    """將 StructuralMesh 匯出為標準 Abaqus `.inp` 網格定義檔（自動依單元類型寫出 S4R / B31）。"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        "** ============================================================================",
        "** Mingyang 1F NE Explosion Zone Substructure Mesh (Unit: meters)",
        f"** Source: {mesh.source} | Nodes: {len(mesh.node_ids)} | Elements: {len(mesh.elem_ids)}",
        "** ============================================================================",
        "*NODE, NSET=ALL_NODES",
    ]
    for nid, (x, y, z) in zip(mesh.node_ids, mesh.node_coords):
        lines.append(f"{int(nid)}, {x:.4f}, {y:.4f}, {z:.4f}")

    elem_conn_map = {int(eid): conn for eid, conn in zip(mesh.elem_ids, mesh.elem_connectivity)}
    written_eids: set[int] = set()
    for set_name, eids in mesh.elsets.items():
        if not eids:
            continue
        first_eid = int(eids[0])
        default_type = "B31" if len(elem_conn_map[first_eid]) == 2 else "S4R"
        etype = mesh.elem_types.get(first_eid, default_type)
        lines.append(f"*ELEMENT, TYPE={etype}, ELSET={set_name}")
        for eid in eids:
            conn_str = ", ".join(str(n) for n in elem_conn_map[int(eid)])
            lines.append(f"{int(eid)}, {conn_str}")
            written_eids.add(int(eid))

    remaining = [int(e) for e in mesh.elem_ids if int(e) not in written_eids]
    if remaining:
        lines.append("*ELEMENT, TYPE=S4R, ELSET=OTHER_ELEMS")
        for eid in remaining:
            conn_str = ", ".join(str(n) for n in elem_conn_map[eid])
            lines.append(f"{eid}, {conn_str}")

    for nset_name, nids in mesh.nsets.items():
        if nset_name == "ALL_NODES" or not nids:
            continue
        lines.append(f"*NSET, NSET={nset_name}")
        for i in range(0, len(nids), 10):
            lines.append(", ".join(str(n) for n in nids[i : i + 10]))

    if mesh.pin_mpcs:
        lines.append("** 玻璃窗框簡支鉸接耦合（僅傳遞平動 U1-U3，釋放鋁窗橡膠墊片轉動自由度 UR1-UR3）")
        lines.append("*MPC")
        for slave_nid, master_nid in mesh.pin_mpcs:
            lines.append(f"PIN, {int(slave_nid)}, {int(master_nid)}")

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
