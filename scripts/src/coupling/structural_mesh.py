#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Abaqus 結構網格資料結構、`.inp` 讀取器與明揚 1F 爆炸區代表性結構模型產生器。

設計目的：
  1. 若使用者已在 Abaqus/CAE 建立自訂結構模型（`.inp`），可直接透過
     `load_abaqus_inp_mesh()` 載入真實節點 (`*NODE`)、單元 (`*ELEMENT`) 與構件集合。
  2. 在尚未安裝 Abaqus 的開發階段，可透過 `build_mingyang_representative_mesh()`
     依據明揚 FDS 建築幾何座標系（單位：m）產生 1F 東北側爆炸核心區的代表性
     板殼結構模型（北側外牆 Y=178.5、東側外牆 X=270.8、1F 樓板/2F 底板 Z=2.8
     與周邊承重柱），並直接匯出合法的 Abaqus `.inp` 供 Stage 3 空間映射與 Stage 4 銜接。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class StructuralMesh:
    """統一的結構有限元素網格表示（座標單位與 FDS / BlastFOAM 統一為公尺 m）。"""

    node_ids: np.ndarray            # shape (N,), int
    node_coords: np.ndarray         # shape (N, 3), float64 (x, y, z)
    elem_ids: np.ndarray            # shape (M,), int
    elem_connectivity: list[list[int]]  # 每個單元的節點 ID 清單
    elem_centroids: np.ndarray      # shape (M, 3), float64
    elem_normals: np.ndarray        # shape (M, 3), float64（供壓力載重方向參考）
    elem_areas: np.ndarray          # shape (M,), float64
    elsets: Dict[str, list[int]] = field(default_factory=dict)
    nsets: Dict[str, list[int]] = field(default_factory=dict)
    source: str = "representative"


def _compute_quad_geom(
    coords_map: dict[int, np.ndarray], conn: list[int]
) -> tuple[np.ndarray, np.ndarray, float]:
    pts = np.array([coords_map[nid] for nid in conn], dtype=np.float64)
    centroid = pts.mean(axis=0)
    if len(pts) >= 3:
        v1 = pts[1] - pts[0]
        v2 = pts[-1] - pts[0]
        cross = np.cross(v1, v2)
        area = float(np.linalg.norm(cross))
        if len(pts) == 3:
            area *= 0.5
        norm_len = float(np.linalg.norm(cross))
        normal = cross / norm_len if norm_len > 1e-12 else np.array([0.0, 0.0, 1.0])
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
    elements: list[tuple[int, list[int], Optional[str]]] = []
    elsets: Dict[str, list[int]] = {}
    nsets: Dict[str, list[int]] = {}

    section: Optional[str] = None
    active_set_name: Optional[str] = None
    active_elem_elset: Optional[str] = None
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
            else:
                section = None
            continue

        tokens = [t.strip() for t in line.split(",") if t.strip()]
        if section == "NODE" and len(tokens) >= 4:
            nid = int(tokens[0])
            nodes.append((nid, float(tokens[1]), float(tokens[2]), float(tokens[3])))
        elif section == "ELEMENT" and len(tokens) >= 4:
            eid = int(tokens[0])
            conn = [int(t) for t in tokens[1:]]
            elements.append((eid, conn, active_elem_elset))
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
                        # 支援 Abaqus/CAE 在 *ELSET 內引用其他既有子集合名稱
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
                        # 支援 Abaqus/CAE 在 *NSET 內引用其他既有子集合名稱
                        nsets[active_set_name].extend(nsets[t])

    if not nodes or not elements:
        raise ValueError(f"Abaqus .inp 缺少有效 *NODE ({len(nodes)}) 或 *ELEMENT ({len(elements)})：{path}")

    node_ids = np.array([n[0] for n in nodes], dtype=np.int64)
    node_coords = np.array([[n[1], n[2], n[3]] for n in nodes], dtype=np.float64)
    coords_map = {int(nid): coord for nid, coord in zip(node_ids, node_coords)}

    elem_ids = np.array([e[0] for e in elements], dtype=np.int64)
    elem_conn = [e[1] for e in elements]

    centroids = np.zeros((len(elements), 3), dtype=np.float64)
    normals = np.zeros((len(elements), 3), dtype=np.float64)
    areas = np.zeros(len(elements), dtype=np.float64)
    for i, conn in enumerate(elem_conn):
        c, n, a = _compute_quad_geom(coords_map, conn)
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
        source=str(path),
    )


def build_mingyang_representative_mesh(
    *,
    x_range: Tuple[float, float] = (250.0, 270.8),
    y_range: Tuple[float, float] = (167.5, 178.5),
    z_floor: float = -0.2,
    z_ceiling: float = 2.8,
    elem_size: float = 1.0,
) -> StructuralMesh:
    """建立明揚工廠 1F 東北爆炸區代表性結構殼網格（北牆 + 東牆 + 二樓樓板），座標與 FDS 完全一致。

    結構構件（對齊明揚 FDS 幾何）：
      - `WALL_NORTH` : 北側外牆 Y = 178.5 m，X ∈ [250.0, 270.8]，Z ∈ [-0.2, 2.8]
      - `WALL_EAST`  : 東側外牆 X = 270.8 m，Y ∈ [167.5, 178.5]，Z ∈ [-0.2, 2.8]
      - `SLAB_2F`    : 1F 天花板 / 2F 樓板 Z = 2.8 m，X ∈ [250.0, 270.8]，Y ∈ [167.5, 178.5]
    """
    node_map: dict[tuple[float, float, float], int] = {}
    node_coords_list: list[tuple[float, float, float]] = []

    def add_node(x: float, y: float, z: float) -> int:
        key = (round(x, 4), round(y, 4), round(z, 4))
        if key not in node_map:
            node_map[key] = len(node_coords_list) + 1  # Abaqus 節點編號從 1 起算
            node_coords_list.append(key)
        return node_map[key]

    elem_ids_list: list[int] = []
    elem_conn_list: list[list[int]] = []
    elsets: Dict[str, list[int]] = {"WALL_NORTH": [], "WALL_EAST": [], "SLAB_2F": []}
    base_nodes: set[int] = set()

    nx = max(2, int(round((x_range[1] - x_range[0]) / elem_size)))
    ny = max(2, int(round((y_range[1] - y_range[0]) / elem_size)))
    nz = max(2, int(round((z_ceiling - z_floor) / elem_size)))

    xs = np.linspace(x_range[0], x_range[1], nx + 1)
    ys = np.linspace(y_range[0], y_range[1], ny + 1)
    zs = np.linspace(z_floor, z_ceiling, nz + 1)

    next_eid = 1

    # 1. 北側外牆 (Y = y_range[1])，反轉繞向使正法向量一致指向室外 (+Y)
    #    如此一來，室內爆炸正壓作用於殼體 SNEG（室內面）時會一致將外牆往室外 (+Y) 推開
    for ix in range(nx):
        for iz in range(nz):
            n1 = add_node(xs[ix], y_range[1], zs[iz])
            n2 = add_node(xs[ix + 1], y_range[1], zs[iz])
            n3 = add_node(xs[ix + 1], y_range[1], zs[iz + 1])
            n4 = add_node(xs[ix], y_range[1], zs[iz + 1])
            if iz == 0:
                base_nodes.update((n1, n2))
            elem_ids_list.append(next_eid)
            elem_conn_list.append([n1, n4, n3, n2])
            elsets["WALL_NORTH"].append(next_eid)
            next_eid += 1

    # 2. 東側外牆 (X = x_range[1])，正法向量指向室外 (+X)
    for iy in range(ny):
        for iz in range(nz):
            n1 = add_node(x_range[1], ys[iy], zs[iz])
            n2 = add_node(x_range[1], ys[iy + 1], zs[iz])
            n3 = add_node(x_range[1], ys[iy + 1], zs[iz + 1])
            n4 = add_node(x_range[1], ys[iy], zs[iz + 1])
            if iz == 0:
                base_nodes.update((n1, n2))
            elem_ids_list.append(next_eid)
            elem_conn_list.append([n1, n2, n3, n4])
            elsets["WALL_EAST"].append(next_eid)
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
            elsets["SLAB_2F"].append(next_eid)
            next_eid += 1

    node_ids = np.arange(1, len(node_coords_list) + 1, dtype=np.int64)
    node_coords = np.array(node_coords_list, dtype=np.float64)
    coords_map = {int(nid): coord for nid, coord in zip(node_ids, node_coords)}

    elem_ids = np.array(elem_ids_list, dtype=np.int64)
    centroids = np.zeros((len(elem_conn_list), 3), dtype=np.float64)
    normals = np.zeros((len(elem_conn_list), 3), dtype=np.float64)
    areas = np.zeros(len(elem_conn_list), dtype=np.float64)
    for i, conn in enumerate(elem_conn_list):
        c, n, a = _compute_quad_geom(coords_map, conn)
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
        source="mingyang_1F_NE_representative",
    )


def export_structural_mesh_inp(mesh: StructuralMesh, output_path: Path | str) -> Path:
    """將 StructuralMesh 匯出為標準 Abaqus `.inp` 網格定義檔（供 `*INCLUDE` 使用）。"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        "** ============================================================================",
        "** Mingyang 1F NE Explosion Zone Representative Structural Mesh (Unit: meters)",
        f"** Source: {mesh.source} | Nodes: {len(mesh.node_ids)} | Elements: {len(mesh.elem_ids)}",
        "** ============================================================================",
        "*NODE, NSET=ALL_NODES",
    ]
    for nid, (x, y, z) in zip(mesh.node_ids, mesh.node_coords):
        lines.append(f"{int(nid)}, {x:.4f}, {y:.4f}, {z:.4f}")

    # 依構件集合分組寫出 S4R 殼單元
    elem_conn_map = {int(eid): conn for eid, conn in zip(mesh.elem_ids, mesh.elem_connectivity)}
    written_eids: set[int] = set()
    for set_name, eids in mesh.elsets.items():
        if not eids:
            continue
        lines.append(f"*ELEMENT, TYPE=S4R, ELSET={set_name}")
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

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
