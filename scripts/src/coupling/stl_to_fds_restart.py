#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 4 閉環回饋模組：Abaqus 破壞幾何（STL / 失效單元）→ FDS `&HOLE` / `&OBST` 更新與 `RESTART=.TRUE.` 重啟。

核心功能：
  1. **缺口回饋 (`deleted_element_bboxes` → FDS `&HOLE`)**：
     讀取 Abaqus `damage_summary.json` 中被刪除（破裂／坍塌）單元的包絡盒，依牆板法向自動加上
     適當厚度緩衝（預設 `±0.25 m`）並合併相鄰缺口，輸出乾淨的 FDS `&HOLE XB=... /` 指令，
     在原有明揚建築牆面／樓板 `&OBST` 上精準開出爆破破口，反映通風路徑劇變。
  2. **坍塌殘骸體素化 (`damaged_structure.stl` → `trimesh` 體素化 → FDS `&OBST`)**：
     支援讀取變形或掉落的結構 STL，透過 `trimesh` 依 FDS 網格間距（預設 `1.0 m`）體素化並進行
     3D 貪婪方塊合併，轉為精簡的 FDS `&OBST` 障礙物。
  3. **FDS 閉環重啟檔生成 (`RESTART=.TRUE.`)**：
     以原本的 `.fds` 檔為基底，注入 `&MISC RESTART=.TRUE., SUPPRESSION=.FALSE. /`、更新 `T_END`、
     插入爆破 `&HOLE` 破口與（選用）殘骸 `&OBST`，並自動檢查或複製既有 `.restart` 重啟檢查點。
  4. **尚未安裝 Abaqus 前之預演模式 (`simulate_damage_from_stage3`)**：
     依據 Stage 3 已產出的真實溫度折減 (`concrete_kc`) 與峰值超壓 (`peak_overpressure_kPa`)，
     以工程破壞準則模擬產出 `damaged_structure.stl` 與 `damage_summary.json`，便於在取得 Abaqus
     授權前先完整驗證整條閉環流程！
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import trimesh

from src.config.setting import PROJECT_ROOT
from src.coupling.structural_mesh import StructuralMesh, load_abaqus_inp_mesh

BBox = tuple[float, float, float, float, float, float]


@dataclass
class ClosedLoopRestartResult:
    restart_fds_path: Path
    restart_dir: Path
    chid: str
    mode: str
    t_explosion_s: float
    n_holes_added: int
    n_debris_obst_added: int
    n_restart_checkpoints_found: int
    t_end_s: float
    damage_ratio_pct: float


def simulate_damage_from_stage3(
    coupling_dir: Path | str,
    *,
    overpressure_threshold_kpa: float = 40.0,
    max_concrete_kc: float = 0.70,
    debris_drop_z_m: float = 0.5,
) -> tuple[Path, Path]:
    """在尚未安裝 Abaqus 時，依 Stage 3 真實溫壓映射結果模擬產出破壞後 STL 與 `damage_summary.json`。

    工程判據（預演驗證用）：
      當結構單元承受高於 `overpressure_threshold_kpa` 之爆炸超壓，且所屬節點平均高溫混凝土
      強度折減係數 `concrete_kc <= max_concrete_kc` 時，判定該單元發生熱-力複合破壞刪除。
    """
    cdir = Path(coupling_dir).resolve()
    mesh_inp = cdir / "abaqus_structural_mesh.inp"
    temp_csv = cdir / "abaqus_nodal_temperatures.csv"
    pres_csv = cdir / "abaqus_surface_overpressure.csv"

    for p in (mesh_inp, temp_csv, pres_csv):
        if not p.exists():
            raise FileNotFoundError(f"預演模式缺少 Stage 3 輸出檔：{p}")

    mesh: StructuralMesh = load_abaqus_inp_mesh(mesh_inp)
    temp_df = pd.read_csv(temp_csv)
    pres_df = pd.read_csv(pres_csv)

    nid_to_kc = dict(zip(temp_df["node_id"].astype(int), temp_df["concrete_kc"].astype(float)))
    nid_to_coord = {
        int(nid): coord for nid, coord in zip(mesh.node_ids, mesh.node_coords)
    }
    eid_to_pk = dict(
        zip(pres_df["elem_id"].astype(int), pres_df["peak_overpressure_kPa"].astype(float))
    )

    deleted_ids: list[int] = []
    deleted_bboxes: list[list[float]] = []
    surviving_tris: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    debris_tris: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    for eid, conn in zip(mesh.elem_ids, mesh.elem_connectivity):
        eid_int = int(eid)
        pk_kpa = eid_to_pk.get(eid_int, 0.0)
        mean_kc = float(np.mean([nid_to_kc.get(int(n), 1.0) for n in conn]))
        pts = [nid_to_coord[int(n)] for n in conn]

        if pk_kpa >= overpressure_threshold_kpa and mean_kc <= max_concrete_kc:
            deleted_ids.append(eid_int)
            arr = np.array(pts, dtype=np.float64)
            deleted_bboxes.append(
                [
                    float(arr[:, 0].min()),
                    float(arr[:, 0].max()),
                    float(arr[:, 1].min()),
                    float(arr[:, 1].max()),
                    float(arr[:, 2].min()),
                    float(arr[:, 2].max()),
                ]
            )
            # 模擬掉落至地面的坍塌碎塊殘骸（對垂直牆單元展開合理水平投影面積，避免零面積退化三角形）
            if len(pts) >= 3:
                cx = float(arr[:, 0].mean())
                cy = float(arr[:, 1].mean())
                dx = max(float(arr[:, 0].max() - arr[:, 0].min()), 0.5)
                dy = max(float(arr[:, 1].max() - arr[:, 1].min()), 0.5)
                p0 = np.array([cx - dx / 2.0, cy - dy / 2.0, debris_drop_z_m])
                p1 = np.array([cx + dx / 2.0, cy - dy / 2.0, debris_drop_z_m])
                p2 = np.array([cx + dx / 2.0, cy + dy / 2.0, debris_drop_z_m])
                p3 = np.array([cx - dx / 2.0, cy + dy / 2.0, debris_drop_z_m])
                debris_tris.append((p0, p1, p2))
                debris_tris.append((p0, p2, p3))
        else:
            if len(pts) == 3:
                surviving_tris.append((pts[0], pts[1], pts[2]))
            elif len(pts) >= 4:
                surviving_tris.append((pts[0], pts[1], pts[2]))
                surviving_tris.append((pts[0], pts[2], pts[3]))

    def _save_tris_stl(path: Path, tris: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
        if not tris:
            path.write_text("solid empty\nendsolid empty\n", encoding="utf-8")
            return
        verts = np.array(tris, dtype=np.float64).reshape(-1, 3)
        faces = np.arange(len(verts), dtype=np.int64).reshape(-1, 3)
        tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        tm.export(str(path), file_type="stl_ascii")

    out_stl = cdir / "damaged_structure.stl"
    debris_stl = cdir / "collapsed_debris.stl"
    _save_tris_stl(out_stl, surviving_tris)
    _save_tris_stl(debris_stl, debris_tris)

    total = len(mesh.elem_ids)
    summary = {
        "source": "synthetic_stage3_damage_preview",
        "criteria": {
            "overpressure_threshold_kpa": overpressure_threshold_kpa,
            "max_concrete_kc": max_concrete_kc,
        },
        "total_elements": total,
        "surviving_elements": total - len(deleted_ids),
        "deleted_elements": len(deleted_ids),
        "damage_ratio_pct": round(100.0 * len(deleted_ids) / max(total, 1), 2),
        "surviving_stl_path": str(out_stl),
        "debris_stl_path": str(debris_stl) if debris_tris else None,
        "deleted_element_ids": deleted_ids,
        "deleted_element_bboxes": deleted_bboxes,
    }
    out_json = cdir / "damage_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"> [預演模式] 依 Stage 3 真實溫壓場判定破壞：{len(deleted_ids)}/{total} 單元 "
        f"({summary['damage_ratio_pct']:.1f}%) → {out_json}"
    )
    return out_stl, out_json


def _merge_boxes_greedy(boxes: Sequence[BBox], tol: float = 1e-3) -> list[BBox]:
    """將相鄰且邊界完全對齊的 3D 方塊沿 X → Y → Z 軸做貪婪合併，減少 FDS 指令數量。"""
    current = [tuple(round(v, 4) for v in b) for b in boxes]
    for axis in (0, 1, 2):
        other_axes = [a for a in (0, 1, 2) if a != axis]
        changed = True
        while changed:
            changed = False
            groups: dict[tuple[float, float, float, float], list[BBox]] = {}
            for b in current:
                key = (
                    b[other_axes[0] * 2],
                    b[other_axes[0] * 2 + 1],
                    b[other_axes[1] * 2],
                    b[other_axes[1] * 2 + 1],
                )
                groups.setdefault(key, []).append(b)

            merged_all: list[BBox] = []
            for grp in groups.values():
                grp.sort(key=lambda x: x[axis * 2])
                acc = list(grp[0])
                for nxt in grp[1:]:
                    if nxt[axis * 2] <= acc[axis * 2 + 1] + tol:
                        acc[axis * 2 + 1] = max(acc[axis * 2 + 1], nxt[axis * 2 + 1])
                        changed = True
                    else:
                        merged_all.append(tuple(acc))  # type: ignore[arg-type]
                        acc = list(nxt)
                merged_all.append(tuple(acc))  # type: ignore[arg-type]
            current = merged_all
    return current


def bboxes_to_fds_holes(
    deleted_bboxes: Sequence[Sequence[float]],
    *,
    wall_pad_m: float = 0.25,
) -> list[BBox]:
    """將 Abaqus 刪除單元之包絡盒轉為可穿透既有建築牆／板的 FDS `&HOLE` 清單。"""
    if not deleted_bboxes:
        return []

    padded: list[BBox] = []
    for raw in deleted_bboxes:
        x1, x2, y1, y2, z1, z2 = [float(v) for v in raw]
        # 殼單元在法向厚度接近 0，沿薄方向雙側增厚 wall_pad_m 確保完全貫穿 FDS &OBST
        if abs(x2 - x1) < 0.05:
            x1 -= wall_pad_m
            x2 += wall_pad_m
        if abs(y2 - y1) < 0.05:
            y1 -= wall_pad_m
            y2 += wall_pad_m
        if abs(z2 - z1) < 0.05:
            z1 -= wall_pad_m
            z2 += wall_pad_m
        padded.append((round(x1, 3), round(x2, 3), round(y1, 3), round(y2, 3), round(z1, 3), round(z2, 3)))

    return _merge_boxes_greedy(padded, tol=0.05)


def _parse_existing_obsts(fds_content: str) -> list[tuple[BBox, str]]:
    """從原始 FDS 檔中解析既有 `&OBST` 的包絡盒與 SURF 資訊，避免動態殘骸重疊觸發 FDS ERROR(615)。"""
    cleaned = "\n".join(
        line.split("!", 1)[0] for line in fds_content.splitlines()
    )
    results: list[tuple[BBox, str]] = []
    for m in re.finditer(r"&OBST\b([^/]*)/", cleaned, flags=re.IGNORECASE | re.DOTALL):
        body = m.group(1)
        xb_m = re.search(r"\bXB\s*=\s*([-+0-9.eE,\s]+)", body, flags=re.IGNORECASE)
        if not xb_m:
            continue
        vals = [v.strip() for v in xb_m.group(1).split(",") if v.strip()]
        if len(vals) < 6:
            continue
        try:
            coords = tuple(float(v) for v in vals[:6])
        except ValueError:
            continue
        x1, x2 = sorted((coords[0], coords[1]))
        y1, y2 = sorted((coords[2], coords[3]))
        z1, z2 = sorted((coords[4], coords[5]))
        surf_m = re.search(r"\bSURF_IDS?\s*=\s*['\"]([^'\"]+)['\"]", body, flags=re.IGNORECASE)
        surf_name = surf_m.group(1) if surf_m else ""
        results.append(((x1, x2, y1, y2, z1, z2), surf_name))
    return results


def _box_conflicts_with_existing(
    box: BBox,
    existing_obsts: Sequence[tuple[BBox, str]],
    *,
    grid_step_m: float = 1.0,
) -> bool:
    """檢查候選動態 `&OBST` 在 FDS 網格吸附後是否與既有 `&OBST` 重疊（防止 FDS ERROR(615)）。"""
    bx1, bx2, by1, by2, bz1, bz2 = box
    eps = 1e-4

    def _snap_range(a: float, b: float) -> tuple[float, float]:
        sa = round(a / grid_step_m) * grid_step_m
        sb = round(b / grid_step_m) * grid_step_m
        return (min(sa, sb), max(sa, sb))

    for (ox1, ox2, oy1, oy2, oz1, oz2), _surf in existing_obsts:
        # 1. 原始幾何嚴格重疊檢查（若既有 OBST 為薄板，只有被貫穿才算重疊，貼合不衝突）
        def _axis_overlap(a1: float, a2: float, b1: float, b2: float) -> bool:
            if abs(b2 - b1) < eps:
                return (a1 + eps) < b1 < (a2 - eps)
            return (a1 < b2 - eps) and (b1 < a2 - eps)

        if (
            _axis_overlap(bx1, bx2, ox1, ox2)
            and _axis_overlap(by1, by2, oy1, oy2)
            and _axis_overlap(bz1, bz2, oz1, oz2)
        ):
            return True

        # 2. FDS 網格吸附後之 cell 重疊檢查
        sox1, sox2 = _snap_range(ox1, ox2)
        soy1, soy2 = _snap_range(oy1, oy2)
        soz1, soz2 = _snap_range(oz1, oz2)
        if (
            _axis_overlap(bx1, bx2, sox1, sox2)
            and _axis_overlap(by1, by2, soy1, soy2)
            and _axis_overlap(bz1, bz2, soz1, soz2)
        ):
            return True

    return False


def voxelize_stl_to_fds_obst(
    stl_path: Path | str,
    *,
    voxel_size_m: float = 1.0,
    existing_obsts: Optional[Sequence[tuple[BBox, str]]] = None,
) -> list[BBox]:
    """透過 `trimesh` 將坍塌殘骸／變形結構 STL 體素化、對齊 FDS 網格並過濾重疊後合併為精簡 `&OBST`。"""
    path = Path(stl_path)
    if not path.exists() or path.stat().st_size == 0:
        return []

    mesh = trimesh.load(str(path), force="mesh")
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        return []

    vox = mesh.voxelized(pitch=voxel_size_m)
    pts = vox.points
    if len(pts) == 0:
        return []

    # 將體素對齊至 voxel_size_m 的整數網格單元 [k*h, (k+1)*h]，確保與 FDS MESH 格線一致
    unique_cells: set[BBox] = set()
    for p in pts:
        ix = int(np.floor(float(p[0]) / voxel_size_m))
        iy = int(np.floor(float(p[1]) / voxel_size_m))
        iz = int(np.floor(float(p[2]) / voxel_size_m))
        cell: BBox = (
            round(ix * voxel_size_m, 3),
            round((ix + 1) * voxel_size_m, 3),
            round(iy * voxel_size_m, 3),
            round((iy + 1) * voxel_size_m, 3),
            round(iz * voxel_size_m, 3),
            round((iz + 1) * voxel_size_m, 3),
        )
        unique_cells.add(cell)

    raw_boxes = sorted(unique_cells)
    if existing_obsts:
        raw_boxes = [
            b
            for b in raw_boxes
            if not _box_conflicts_with_existing(b, existing_obsts, grid_step_m=voxel_size_m)
        ]

    if not raw_boxes:
        return []

    return _merge_boxes_greedy(raw_boxes, tol=0.05)


def _format_fds_feedback_block(
    holes: Sequence[BBox],
    debris_obsts: Sequence[BBox],
    damage_summary: dict[str, Any],
    *,
    mode: str = "timed_breach",
    t_explosion_s: float = 70.03,
    trigger_xyz: tuple[float, float, float] = (260.55, 172.76, 0.38),
) -> str:
    lines = [
        "",
        "! =============================================================================",
        f"! Stage 4 動態閉環回饋（模式：{mode} | 爆炸時刻 t={t_explosion_s:.2f} s）",
        "! 由 Abaqus 結構破壞分析匯回之破口 (&HOLE) 與坍塌殘骸 (&OBST)",
        f"! 破壞比例：{damage_summary.get('damage_ratio_pct', 0.0)}% "
        f"({damage_summary.get('deleted_elements', 0)}/{damage_summary.get('total_elements', 0)} 單元)",
        "! =============================================================================",
    ]
    devc_suffix = ""
    if mode == "timed_breach":
        # FDS 6 官方動態幾何機制：於爆炸時刻 t_explosion 瞬間開啟所有破口並生成殘骸，
        # 完整保留爆炸前後連續的火場溫度／煙霧流場，且無二進位 .restart 陣列長度衝突！
        tx, ty, tz = trigger_xyz
        lines.append(
            f"&DEVC ID='Blast_Time_Trigger', QUANTITY='TIME', "
            f"XYZ={tx:.3f},{ty:.3f},{tz:.3f}, SETPOINT={t_explosion_s:.2f}, INITIAL_STATE=.FALSE. /"
        )
        devc_suffix = ", DEVC_ID='Blast_Time_Trigger'"

    for idx, (x1, x2, y1, y2, z1, z2) in enumerate(holes, start=1):
        lines.append(
            f"&HOLE ID='Blast_Breach_{idx:03d}', XB={x1:.3f},{x2:.3f},{y1:.3f},{y2:.3f},{z1:.3f},{z2:.3f}{devc_suffix} /"
        )
    for idx, (x1, x2, y1, y2, z1, z2) in enumerate(debris_obsts, start=1):
        lines.append(
            f"&OBST ID='Blast_Debris_{idx:03d}', XB={x1:.3f},{x2:.3f},{y1:.3f},{y2:.3f},{z1:.3f},{z2:.3f}, "
            f"COLOR='DARK GRAY', SURF_ID='INERT'{devc_suffix} /"
        )
    lines.append("")
    return "\n".join(lines)


def generate_fds_restart_case(
    *,
    base_fds_path: Path | str,
    damage_summary_json: Path | str,
    output_dir: Optional[Path | str] = None,
    debris_stl_path: Optional[Path | str] = None,
    trigger_json_path: Optional[Path | str] = None,
    mode: str = "timed_breach",
    t_explosion_s: Optional[float] = None,
    restart_t_end_s: float = 180.0,
    voxel_size_m: float = 1.0,
    wall_pad_m: float = 0.25,
    copy_restart_checkpoints: bool = False,
) -> ClosedLoopRestartResult:
    """產出已套用結構破口與坍塌殘骸的 FDS 閉環回饋案例。

    支援三種模式 (`mode`)：
      - `timed_breach`（預設推薦）：透過 FDS `&DEVC QUANTITY='TIME', SETPOINT=t_explosion`
        於爆炸瞬間動態開啟所有 `&HOLE` 破口並生成殘骸 `&OBST`，在單一連續流場中無縫模擬
        「爆炸前完整建築 → 爆炸瞬間破壞 → 爆炸後通風劇變」，完全相容 FDS 6.11.1。
      - `post_blast_only`：從 t=0 即套用破壞後幾何（適合純通風對照基準）。
      - `binary_restart`：啟用 `RESTART=.TRUE.` 並複製既有 `.restart`（僅適用於未改變
        OBST/HOLE 數量的純時間延長重啟）。
    """
    if mode not in ("timed_breach", "post_blast_only", "binary_restart"):
        raise ValueError(f"不支援的 mode='{mode}'，可用值：timed_breach / post_blast_only / binary_restart")

    base_fds = Path(base_fds_path).resolve()
    if not base_fds.exists():
        raise FileNotFoundError(f"找不到原始 FDS 檔：{base_fds}")

    summary_path = Path(damage_summary_json).resolve()
    if not summary_path.exists():
        raise FileNotFoundError(f"找不到 Abaqus 破壞摘要檔：{summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    # 讀取爆炸時間與座標（優先使用 t_explosion_s，其次讀取 trigger.json）
    trig_xyz = (260.55, 172.76, 0.38)
    if trigger_json_path and Path(trigger_json_path).exists():
        tdata = json.loads(Path(trigger_json_path).read_text(encoding="utf-8"))
        if t_explosion_s is None and "t_explosion" in tdata:
            t_explosion_s = float(tdata["t_explosion"])
        if "xyz_explosion" in tdata and len(tdata["xyz_explosion"]) == 3:
            trig_xyz = tuple(float(v) for v in tdata["xyz_explosion"])  # type: ignore[assignment]
    if t_explosion_s is None:
        t_explosion_s = 70.03

    content = base_fds.read_text(encoding="utf-8")

    chid_match = re.search(r"\bCHID\s*=\s*['\"]([^'\"]+)['\"]", content, re.IGNORECASE)
    orig_chid = chid_match.group(1) if chid_match else base_fds.stem
    new_chid = orig_chid if mode == "binary_restart" else f"{orig_chid}_post_blast"

    if mode != "binary_restart":
        content = re.sub(
            r"(&HEAD\b[^/]*?\bCHID\s*=\s*['\"])([^'\"]+)(['\"])",
            rf"\g<1>{new_chid}\g<3>",
            content,
            count=1,
            flags=re.IGNORECASE,
        )

    target_dir = Path(output_dir).resolve() if output_dir else (base_fds.parent.parent / f"{orig_chid}_post_blast")
    target_dir.mkdir(parents=True, exist_ok=True)

    # 1. 產生爆破破口 &HOLE 與（選用）不與既有建築/火源重疊的坍塌殘骸 &OBST
    holes = bboxes_to_fds_holes(summary.get("deleted_element_bboxes", []), wall_pad_m=wall_pad_m)
    existing_obsts = _parse_existing_obsts(content)
    debris_file = debris_stl_path or summary.get("debris_stl_path")
    debris_obsts = (
        voxelize_stl_to_fds_obst(
            debris_file,
            voxel_size_m=voxel_size_m,
            existing_obsts=existing_obsts,
        )
        if debris_file and Path(debris_file).exists()
        else []
    )

    # 2. 更新 &TIME T_END
    content = re.sub(
        r"(&TIME\b[^/]*?\bT_END\s*=\s*)([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
        rf"\g<1>{restart_t_end_s:.1f}",
        content,
        count=1,
        flags=re.IGNORECASE,
    )

    # 3. 僅在 binary_restart 模式注入或覆寫 RESTART=.TRUE.
    if mode == "binary_restart":
        if re.search(r"^\s*&MISC\b", content, re.IGNORECASE | re.MULTILINE):
            if re.search(r"\bRESTART\s*=\s*\.(?:TRUE|FALSE)\.", content, re.IGNORECASE):
                content = re.sub(
                    r"\bRESTART\s*=\s*\.(?:TRUE|FALSE)\.",
                    "RESTART=.TRUE.",
                    content,
                    count=1,
                    flags=re.IGNORECASE,
                )
            else:
                content = re.sub(
                    r"(^\s*&MISC\b)",
                    r"\1 RESTART=.TRUE.,",
                    content,
                    count=1,
                    flags=re.IGNORECASE | re.MULTILINE,
                )
        else:
            content = re.sub(
                r"(^\s*&TAIL\b)",
                "&MISC RESTART=.TRUE. /\n\n\\1",
                content,
                count=1,
                flags=re.IGNORECASE | re.MULTILINE,
            )

    # 4. 在 &TAIL / 前插入爆破破口 (&HOLE) 與坍塌殘骸 (&OBST)
    feedback_block = _format_fds_feedback_block(
        holes,
        debris_obsts,
        summary,
        mode=mode,
        t_explosion_s=t_explosion_s,
        trigger_xyz=trig_xyz,
    )
    if re.search(r"&TAIL\b", content, re.IGNORECASE):
        content = re.sub(
            r"(&TAIL\b)",
            feedback_block + "\n\\1",
            content,
            count=1,
            flags=re.IGNORECASE,
        )
    else:
        content += feedback_block + "\n&TAIL /\n"

    out_fds_path = target_dir / f"{new_chid}.fds"
    out_fds_path.write_text(content, encoding="utf-8")

    # 5. binary_restart 模式下複製既有 .restart 檢查點
    restart_files = sorted(base_fds.parent.glob(f"{orig_chid}*.restart"))
    copied_count = 0
    if (copy_restart_checkpoints or mode == "binary_restart") and target_dir != base_fds.parent:
        for rf in restart_files:
            shutil.copy2(rf, target_dir / rf.name)
            copied_count += 1
        for pattern in (f"{orig_chid}.smv", f"{orig_chid}_devc.csv", f"{orig_chid}_hrr.csv", f"{orig_chid}_steps.csv", f"{orig_chid}*.xyz"):
            for aux in base_fds.parent.glob(pattern):
                shutil.copy2(aux, target_dir / aux.name)
    else:
        copied_count = len(restart_files)

    print(
        f"> Stage 4 FDS 閉環回饋案例已建立 ({mode})：{out_fds_path}\n"
        f"  - 爆炸破口觸發時刻    : t = {t_explosion_s:.2f} s\n"
        f"  - 新增爆破破口 (&HOLE): {len(holes)} 處（由 {summary.get('deleted_elements', 0)} 個失效單元合併）\n"
        f"  - 新增坍塌殘骸 (&OBST): {len(debris_obsts)} 個\n"
        f"  - 結束時間 T_END      : {restart_t_end_s:.1f} s"
    )
    return ClosedLoopRestartResult(
        restart_fds_path=out_fds_path,
        restart_dir=target_dir,
        chid=new_chid,
        mode=mode,
        t_explosion_s=t_explosion_s,
        n_holes_added=len(holes),
        n_debris_obst_added=len(debris_obsts),
        n_restart_checkpoints_found=copied_count,
        t_end_s=restart_t_end_s,
        damage_ratio_pct=float(summary.get("damage_ratio_pct", 0.0)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4：Abaqus 破壞幾何 → FDS 閉環回饋案例產生器")
    parser.add_argument("--base-fds", type=str, default=str(PROJECT_ROOT / "fds" / "minyung_c40p_cloud" / "minyung_c40p_cloud.fds"), help="原始 FDS 檔")
    parser.add_argument("--coupling-dir", type=str, default=str(PROJECT_ROOT / "data" / "abaqus_coupling"), help="Stage 3/4 耦合資料夾")
    parser.add_argument("--trigger-json", type=str, default=str(PROJECT_ROOT / "data" / "trigger.json"), help="trigger.json 路徑（讀取 t_explosion）")
    parser.add_argument("--damage-json", type=str, default=None, help="Abaqus 匯出的 damage_summary.json（省略時可開 --simulate-damage）")
    parser.add_argument("--debris-stl", type=str, default=None, help="選用：坍塌殘骸 STL 路徑")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "fds" / "minyung_post_blast"), help="閉環案例輸出目錄")
    parser.add_argument("--mode", choices=("timed_breach", "post_blast_only", "binary_restart"), default="timed_breach", help="回饋重啟模式")
    parser.add_argument("--t-end", type=float, default=180.0, help="模擬結束時間 (s)")
    parser.add_argument("--voxel-size", type=float, default=1.0, help="殘骸體素化尺寸 (m)")
    parser.add_argument("--simulate-damage", action="store_true", help="尚未安裝 Abaqus 時，依 Stage 3 真實溫壓場模擬破壞摘要")
    args = parser.parse_args()

    damage_json = args.damage_json
    if args.simulate_damage or (damage_json is None and not (Path(args.coupling_dir) / "damage_summary.json").exists()):
        _, generated_json = simulate_damage_from_stage3(args.coupling_dir)
        damage_json = str(generated_json)
    elif damage_json is None:
        damage_json = str(Path(args.coupling_dir) / "damage_summary.json")

    generate_fds_restart_case(
        base_fds_path=args.base_fds,
        damage_summary_json=damage_json,
        output_dir=args.output_dir,
        debris_stl_path=args.debris_stl,
        trigger_json_path=args.trigger_json,
        mode=args.mode,
        restart_t_end_s=args.t_end,
        voxel_size_m=args.voxel_size,
    )


if __name__ == "__main__":
    main()
