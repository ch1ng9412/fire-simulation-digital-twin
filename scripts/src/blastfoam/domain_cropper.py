#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BlastFOAM 計算域局部裁切、安全 locationInMesh 搜尋與壓力測點佈設。

為什麼需要局部子域裁切？
  明揚全廠 FDS 計算域達 180m × 100m × 30m；但 BlastFOAM 是微秒級顯式可壓縮求解器，
  若在全廠規模開啟 AMR 自適應網格細化，網格數會迅速膨脹至數千萬並耗盡單機記憶體。
  本模組以爆炸中心為核心裁切出合理的局部計算域（例如 40m × 40m × 16m），同時：
    1. 僅保留並裁切落在子域內的建築 &OBST 幾何，大幅降低 STL 複雜度。
    2. 搜尋保證位於流體空氣區域（不與任何 OBST 重疊）的 `locationInMesh` 座標，
       避免 `snappyHexMesh` 誤保留牆體內部或貼合失敗。
    3. 於爆炸周遭自動佈設壓力探針 (probes)，供 `controlDict` 記錄超壓時程。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

BBox = Tuple[float, float, float, float, float, float]


@dataclass
class CroppedDomain:
    mesh_xb: List[BBox]
    mesh_ijk: List[Tuple[int, int, int]]
    obst_xb: List[BBox]
    location_in_mesh: Tuple[float, float, float]
    probe_locations: List[Tuple[float, float, float]]


def _global_bounds(mesh_xb: Iterable[BBox]) -> BBox:
    boxes = list(mesh_xb)
    if not boxes:
        raise ValueError("mesh_xb 不可為空。")
    return (
        min(b[0] for b in boxes),
        max(b[1] for b in boxes),
        min(b[2] for b in boxes),
        max(b[3] for b in boxes),
        min(b[4] for b in boxes),
        max(b[5] for b in boxes),
    )


def _point_inside_any_box(
    pt: Tuple[float, float, float],
    boxes: List[BBox],
    margin: float = 0.05,
) -> bool:
    x, y, z = pt
    for x1, x2, y1, y2, z1, z2 in boxes:
        if (
            (x1 - margin) <= x <= (x2 + margin)
            and (y1 - margin) <= y <= (y2 + margin)
            and (z1 - margin) <= z <= (z2 + margin)
        ):
            return True
    return False


def find_safe_location_in_mesh(
    preferred_xyz: Tuple[float, float, float],
    domain_xb: BBox,
    obst_list: List[BBox],
    *,
    margin: float = 0.15,
) -> Tuple[float, float, float]:
    """在計算域內尋找一個保證位於流體空氣中（遠離障礙物）的 `locationInMesh` 點。"""
    dx1, dx2, dy1, dy2, dz1, dz2 = domain_xb
    px, py, pz = preferred_xyz

    def _in_domain(pt: Tuple[float, float, float]) -> bool:
        return (
            (dx1 + margin) < pt[0] < (dx2 - margin)
            and (dy1 + margin) < pt[1] < (dy2 - margin)
            and (dz1 + margin) < pt[2] < (dz2 - margin)
        )

    # 先檢查爆炸中心本身與其周圍偏移點
    offsets = [
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.0, 0.0, 2.0),
        (1.0, 0.0, 1.0),
        (-1.0, 0.0, 1.0),
        (0.0, 1.0, 1.0),
        (0.0, -1.0, 1.0),
        (2.0, 2.0, 2.0),
        (-2.0, -2.0, 2.0),
    ]
    for ox, oy, oz in offsets:
        cand = (round(px + ox, 4), round(py + oy, 4), round(pz + oz, 4))
        if _in_domain(cand) and not _point_inside_any_box(cand, obst_list, margin=margin):
            return cand

    # 規則格點掃描（偏向高處開放空間，較不易卡在建築內部）
    for z_frac in (0.75, 0.5, 0.85, 0.35):
        z = dz1 + (dz2 - dz1) * z_frac
        for ix in range(1, 10):
            x = dx1 + (dx2 - dx1) * (ix / 10.0)
            for iy in range(1, 10):
                y = dy1 + (dy2 - dy1) * (iy / 10.0)
                cand = (round(x, 4), round(y, 4), round(z, 4))
                if _in_domain(cand) and not _point_inside_any_box(cand, obst_list, margin=margin):
                    return cand

    raise RuntimeError("在計算域內找不到任何未與 OBST 重疊的流體點作為 locationInMesh。")


def generate_default_probes(
    center_xyz: Tuple[float, float, float],
    domain_xb: BBox,
    obst_list: List[BBox],
    radii: Tuple[float, ...] = (3.0, 6.0, 10.0, 15.0),
) -> List[Tuple[float, float, float]]:
    """以爆炸中心往東西南北與上方佈設壓力探針，避開障礙物與域外。"""
    cx, cy, cz = center_xyz
    dx1, dx2, dy1, dy2, dz1, dz2 = domain_xb
    directions = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1)]

    probes: List[Tuple[float, float, float]] = []
    for r in radii:
        for ux, uy, uz in directions:
            pt = (round(cx + ux * r, 3), round(cy + uy * r, 3), round(cz + uz * r, 3))
            if (
                (dx1 + 0.5) < pt[0] < (dx2 - 0.5)
                and (dy1 + 0.5) < pt[1] < (dy2 - 0.5)
                and (dz1 + 0.2) < pt[2] < (dz2 - 0.5)
                and not _point_inside_any_box(pt, obst_list, margin=0.05)
            ):
                probes.append(pt)
    return probes


def crop_domain_around_explosion(
    center_xyz: Tuple[float, float, float],
    global_mesh_xb: List[BBox],
    obst_list: List[BBox],
    *,
    half_extents: Tuple[float, float, float] = (20.0, 20.0, 10.0),
    z_floor: Optional[float] = -0.2,
    cell_size_m: float = 0.5,
) -> CroppedDomain:
    """以爆炸中心裁切局部計算域並過濾幾何，產生單一乾淨背景 blockMesh。"""
    gx1, gx2, gy1, gy2, gz1, gz2 = _global_bounds(global_mesh_xb)
    cx, cy, cz = center_xyz
    hx, hy, hz = half_extents

    x1 = max(gx1, math.floor(cx - hx))
    x2 = min(gx2, math.ceil(cx + hx))
    y1 = max(gy1, math.floor(cy - hy))
    y2 = min(gy2, math.ceil(cy + hy))
    z1 = max(gz1, z_floor if z_floor is not None else math.floor(cz - hz))
    z2 = min(gz2, math.ceil(cz + hz))

    if x2 <= x1 or y2 <= y1 or z2 <= z1:
        raise ValueError(f"無效的裁切計算域範圍：({x1}, {x2}, {y1}, {y2}, {z1}, {z2})")

    domain_xb: BBox = (float(x1), float(x2), float(y1), float(y2), float(z1), float(z2))

    ni = max(1, int(round((x2 - x1) / cell_size_m)))
    nj = max(1, int(round((y2 - y1) / cell_size_m)))
    nk = max(1, int(round((z2 - z1) / cell_size_m)))

    # 過濾並裁切落在子域內的 OBST
    cropped_obst: List[BBox] = []
    for ox1, ox2, oy1, oy2, oz1, oz2 in obst_list:
        if ox2 < x1 or ox1 > x2 or oy2 < y1 or oy1 > y2 or oz2 < z1 or oz1 > z2:
            continue
        cx1, cx2 = max(ox1, x1), min(ox2, x2)
        cy1, cy2 = max(oy1, y1), min(oy2, y2)
        cz1, cz2 = max(oz1, z1), min(oz2, z2)
        cropped_obst.append((cx1, cx2, cy1, cy2, cz1, cz2))

    loc_in_mesh = find_safe_location_in_mesh(center_xyz, domain_xb, cropped_obst)
    probes = generate_default_probes(center_xyz, domain_xb, cropped_obst)

    print(
        f"> 局部子域裁切完成：XB=({x1:.1f},{x2:.1f},{y1:.1f},{y2:.1f},{z1:.1f},{z2:.1f}) | "
        f"背景網格 IJK=({ni},{nj},{nk}) ({ni * nj * nk:,} cells) | "
        f"保留 {len(cropped_obst)}/{len(obst_list)} 個建築 OBST | "
        f"locationInMesh={loc_in_mesh}"
    )
    return CroppedDomain(
        mesh_xb=[domain_xb],
        mesh_ijk=[(ni, nj, nk)],
        obst_xb=cropped_obst,
        location_in_mesh=loc_in_mesh,
        probe_locations=probes,
    )
