#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 3 總控入口：FDS 3D 溫度場 ＋ BlastFOAM 牆面超壓 → Abaqus 空間映射與主控檔生成。

使用方式：
    uv run python -m src.coupling.map_loads_to_abaqus \
        --fds-case ..\fds\minyung_c40p_cloud \
        --blast-case ..\blastfoam\minyung_blast \
        --trigger-json ..\data\trigger.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.coupling.alignment_visualizer import (
    plot_alignment_check,
    plot_mapped_temp_and_pressure,
    plot_probe_overpressure_curves,
)
from src.coupling.blast_pressure_mapper import BlastMappingResult, map_blast_pressure_to_abaqus
from src.coupling.fds_temp_mapper import TemperatureMappingResult, map_fds_temperature_to_abaqus
from src.coupling.structural_mesh import (
    StructuralMesh,
    build_mingyang_representative_mesh,
    export_structural_mesh_inp,
    load_abaqus_inp_mesh,
)
from src.fds.parseFDS import parseFDS


@dataclass
class Stage3MappingBundle:
    output_dir: Path
    mesh_inp_path: Path
    master_job_inp_path: Path
    temp_result: TemperatureMappingResult
    blast_result: BlastMappingResult
    alignment_fig_path: Path
    probes_fig_path: Optional[Path]
    mapped_fields_fig_path: Path


# Eurocode 2 高溫混凝土損傷塑性 (CDP) 參數表 — 5 個溫度節點完全對齊，確保全溫域塑性應變 >= 0
_EC2_CDP_TEMPS_C: tuple[float, ...] = (20.0, 300.0, 500.0, 700.0, 900.0)
_EC2_CDP_ELASTIC_E_PA: tuple[float, ...] = (3.0e10, 2.0e10, 1.2e10, 6.0e9, 2.0e9)
_EC2_CDP_FC_PA: tuple[float, ...] = (2.80e7, 2.38e7, 1.68e7, 8.40e6, 2.24e6)
_EC2_CDP_EPS_C_IN: tuple[float, ...] = (0.0035, 0.0040, 0.0050, 0.0060, 0.0080)
_EC2_CDP_DC_MAX: float = 0.85
_EC2_CDP_EPS_T_CK: tuple[float, ...] = (0.0010, 0.0012, 0.0015, 0.0020, 0.0025)
_EC2_CDP_DT_MAX: float = 0.95


def _build_cdp_material_block() -> str:
    """產出溫度節點嚴格對齊、全溫域保證無負塑性應變 (eps_pl >= 0) 之 Abaqus CDP 材料卡片。"""
    elastic_lines = [
        f"{e_pa:.2e}, 0.20, {t_c:.1f}"
        for e_pa, t_c in zip(_EC2_CDP_ELASTIC_E_PA, _EC2_CDP_TEMPS_C)
    ]
    comp_hard_lines: list[str] = []
    comp_dmg_lines: list[str] = []
    tens_stiff_lines: list[str] = []
    tens_dmg_lines: list[str] = []

    for t_c, fc, eps_c, eps_t in zip(
        _EC2_CDP_TEMPS_C, _EC2_CDP_FC_PA, _EC2_CDP_EPS_C_IN, _EC2_CDP_EPS_T_CK
    ):
        ft = 0.10 * fc
        comp_hard_lines.append(f"{fc:.2e}, 0.0000, {t_c:.1f}")
        comp_hard_lines.append(f"{0.50 * fc:.2e}, {eps_c:.4f}, {t_c:.1f}")
        comp_dmg_lines.append(f"0.00, 0.0000, {t_c:.1f}")
        comp_dmg_lines.append(f"{_EC2_CDP_DC_MAX:.2f}, {eps_c:.4f}, {t_c:.1f}")

        tens_stiff_lines.append(f"{ft:.2e}, 0.0000, {t_c:.1f}")
        tens_stiff_lines.append(f"{0.10 * ft:.2e}, {eps_t:.4f}, {t_c:.1f}")
        tens_dmg_lines.append(f"0.00, 0.0000, {t_c:.1f}")
        tens_dmg_lines.append(f"{_EC2_CDP_DT_MAX:.2f}, {eps_t:.4f}, {t_c:.1f}")

    return "\n".join(
        [
            "*MATERIAL, NAME=RC_CONCRETE_THERMAL",
            "*DENSITY",
            "2400.0,",
            "*ELASTIC",
            "** E(Pa), nu, Temp(C) — 依 Eurocode 2 高溫勁度折減",
            *elastic_lines,
            "*CONCRETE DAMAGED PLASTICITY",
            "** dilation_angle, eccentricity, fb0/fc0, K, viscosity",
            "30.0, 0.1, 1.16, 0.6667, 0.0",
            "*CONCRETE COMPRESSION HARDENING",
            "** yield_stress(Pa), inelastic_strain, Temp(C) — 28 MPa 混凝土依 Eurocode 2 高溫折減",
            *comp_hard_lines,
            "*CONCRETE TENSION STIFFENING",
            "** yield_stress(Pa), cracking_strain, Temp(C)",
            *tens_stiff_lines,
            "*CONCRETE COMPRESSION DAMAGE",
            "** d_c, inelastic_strain, Temp(C) — 與受壓硬化溫度節點對齊，保證 eps_pl >= 0",
            *comp_dmg_lines,
            "*CONCRETE TENSION DAMAGE",
            "** d_t, cracking_strain, Temp(C) — 與受拉軟化溫度節點對齊，保證 eps_pl >= 0",
            *tens_dmg_lines,
        ]
    )


def _write_abaqus_master_job_inp(
    output_dir: Path,
    mesh: StructuralMesh,
    mesh_inp_name: str,
    temp_inp_name: str,
    amp_inp_name: str,
    dsload_inp_name: str,
    *,
    step_duration_s: float,
    t_explosion_s: float,
) -> Path:
    """產出可供 Abaqus/Explicit 直接銜接的主控輸入檔（含 Eurocode 高溫材料折減與合法刪除控制）。"""
    cdp_block = _build_cdp_material_block()

    # 依實際載入的結構網格 elsets 動態產生 *SHELL SECTION，同時相容代表性模型與外部 --abaqus-inp
    shell_section_lines: list[str] = []
    if mesh.elsets:
        for elset_name, eids in mesh.elsets.items():
            if not eids:
                continue
            thickness = 0.25 if "WALL" in elset_name.upper() else 0.20
            shell_section_lines.append(
                f"*SHELL SECTION, ELSET={elset_name}, MATERIAL=RC_CONCRETE_THERMAL, CONTROLS=EC_DEL"
            )
            shell_section_lines.append(f"{thickness:.2f}, 5")
    else:
        shell_section_lines.append(
            "** (外部網格未偵測到具名 ELSET，請依實際模型補充 *SHELL SECTION 或 *SOLID SECTION)"
        )
    shell_sections_block = "\n".join(shell_section_lines)

    # 僅當網格含 FIXED_BASE 節點集合時自動寫入固接邊界條件，避免外部 .inp 報錯
    if "FIXED_BASE" in mesh.nsets and mesh.nsets["FIXED_BASE"]:
        boundary_block = "*BOUNDARY\nFIXED_BASE, ENCASTRE"
    else:
        boundary_block = "** (外部網格未含 FIXED_BASE 節點集合，請依原模型邊界條件補充 *BOUNDARY)"

    content = f"""*HEADING
Mingyang Factory Coupled Fire-Blast Structural Analysis (FDS t={t_explosion_s:.2f}s + BlastFOAM)
** Units: SI (m, kg, s, N, Pa, C)
** Generated automatically by Stage 3 Spatial Mapping Layer (map_loads_to_abaqus.py)
**
** 1. 結構幾何網格（節點、單元與構件集合）
*INCLUDE, INPUT={mesh_inp_name}
**
** 2. 高溫劣化非線性混凝土損傷塑性本構 (CDP + Eurocode 2 溫度折減 + 單元破壞刪除)
**    註：爆炸高應變率動態放大係數 (Malvar & Crawford, 1998 DIF) 可依實驗標定再調高強度表
{cdp_block}
**
** 單元破壞刪除控制（*SECTION CONTROLS 僅含關鍵字參數列、無資料行；SDEG >= 0.95 自動刪除失效單元）
*SECTION CONTROLS, NAME=EC_DEL, ELEMENT DELETION=YES, MAX DEGRADATION=0.95
**
{shell_sections_block}
**
** 3. 來自 FDS 爆炸時刻的預定義結構節點溫度場（爆炸 10~40 ms 期間維持定溫場）
*INCLUDE, INPUT={temp_inp_name}
**
** 4. 來自 BlastFOAM 牆面 VTK 的超壓時程曲線 (*ELSET + *SURFACE + *AMPLITUDE)
*INCLUDE, INPUT={amp_inp_name}
**
** 5. 基礎固接邊界條件
{boundary_block}
**
** 6. Abaqus/Explicit 爆炸動力衝擊分析步
*STEP, NAME=BLAST_IMPACT
*DYNAMIC, EXPLICIT
, {step_duration_s:.6f}
*INCLUDE, INPUT={dsload_inp_name}
*OUTPUT, FIELD, NUMBER INTERVAL=20
*NODE OUTPUT
U, V, A
*ELEMENT OUTPUT
S, LE, PEEQ, DAMAGET, DAMAGEC, SDEG, STATUS, TEMP
*END STEP
"""
    master_path = output_dir / "abaqus_coupled_job.inp"
    master_path.write_text(content, encoding="utf-8")
    return master_path


def run_stage3_mapping(
    *,
    fds_case_dir: Path | str,
    blast_case_dir: Path | str,
    trigger_json_path: Path | str,
    output_dir: Path | str,
    abaqus_inp_path: Optional[Path | str] = None,
    elem_size_m: float = 1.0,
    zone_grid_m: float = 4.0,
) -> Stage3MappingBundle:
    """執行完整 Stage 3 多物理場空間映射並產製 Abaqus 輸入檔與檢核圖表。"""
    fds_dir = Path(fds_case_dir).resolve()
    blast_dir = Path(blast_case_dir).resolve()
    trig_path = Path(trigger_json_path).resolve()
    out_dir = Path(output_dir).resolve()
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    if not trig_path.exists():
        raise FileNotFoundError(f"找不到 trigger.json：{trig_path}")
    trigger_data = json.loads(trig_path.read_text(encoding="utf-8"))
    t_exp = float(trigger_data["t_explosion"])
    exp_xyz = tuple(float(v) for v in trigger_data["xyz_explosion"])

    # 1. 載入既有 Abaqus .inp 或建立明揚 1F 東北爆炸區代表性結構網格
    if abaqus_inp_path:
        mesh: StructuralMesh = load_abaqus_inp_mesh(abaqus_inp_path)
        mesh_inp_path = Path(abaqus_inp_path).resolve()
        print(f"[1/4] 已載入外部 Abaqus 結構網格：{mesh_inp_path} ({len(mesh.node_ids)} 節點, {len(mesh.elem_ids)} 單元)")
    else:
        mesh = build_mingyang_representative_mesh(elem_size=elem_size_m)
        mesh_inp_path = export_structural_mesh_inp(mesh, out_dir / "abaqus_structural_mesh.inp")
        print(f"[1/4] 已建立明揚 1F 東北區代表性結構網格：{mesh_inp_path} ({len(mesh.node_ids)} 節點, {len(mesh.elem_ids)} 單元)")

    # 2. FDS 3D 溫度場 → Abaqus 節點映射
    temp_res = map_fds_temperature_to_abaqus(fds_dir, mesh, t_exp, out_dir)
    print(
        f"[2/4] FDS 溫度場映射完成 (t={temp_res.actual_fds_time_s:.2f} s)："
        f"{temp_res.temp_min_c:.1f} ~ {temp_res.temp_max_c:.1f} °C "
        f"(平均 {temp_res.temp_mean_c:.1f} °C，最弱鋼材折減 k_y={temp_res.min_steel_ky:.2f}、混凝土 k_c={temp_res.min_concrete_kc:.2f})"
    )

    # 3. BlastFOAM 牆面超壓 VTK → Abaqus 結構面載重映射
    blast_res = map_blast_pressure_to_abaqus(
        blast_dir, mesh, out_dir, zone_grid_m=zone_grid_m
    )
    print(
        f"[3/4] BlastFOAM 超壓映射完成 ({len(blast_res.times_s)} 個 VTK 快照, {blast_res.n_load_zones} 個載重分區)："
        f"峰值超壓 {blast_res.max_mapped_overpressure_pa / 1000:.2f} kPa，"
        f"最大衝量 {blast_res.max_mapped_impulse_pa_s:.1f} Pa·s"
    )

    # 4. 寫出 Abaqus/Explicit 主控輸入檔與三張對位／診斷視覺化圖表
    master_job_path = _write_abaqus_master_job_inp(
        out_dir,
        mesh,
        mesh_inp_path.name,
        temp_res.inp_path.name,
        blast_res.inp_path.name,
        "abaqus_blast_dsloads.inp",
        step_duration_s=max(blast_res.times_s),
        t_explosion_s=temp_res.actual_fds_time_s,
    )

    fds_files = sorted(fds_dir.glob("*.fds"))
    fds_obst = parseFDS(fds_files[0]).OBST_XB if fds_files else None

    align_fig = plot_alignment_check(
        mesh, blast_dir, exp_xyz, fig_dir / "alignment_3d_check.png", fds_obst_xb=fds_obst
    )
    probes_fig = plot_probe_overpressure_curves(
        blast_res, fig_dir / "blast_probes_overpressure.png"
    )
    mapped_fig = plot_mapped_temp_and_pressure(
        mesh, temp_res, blast_res, exp_xyz, fig_dir / "mapped_temp_and_pressure.png"
    )
    print(f"[4/4] 已產出 Abaqus 主控檔 ({master_job_path.name}) 與 3 張檢核視覺圖表 → {fig_dir}")

    return Stage3MappingBundle(
        output_dir=out_dir,
        mesh_inp_path=mesh_inp_path,
        master_job_inp_path=master_job_path,
        temp_result=temp_res,
        blast_result=blast_res,
        alignment_fig_path=align_fig,
        probes_fig_path=probes_fig,
        mapped_fields_fig_path=mapped_fig,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3：FDS 溫度 ＋ BlastFOAM 牆面超壓 → Abaqus 空間映射")
    parser.add_argument("--fds-case", type=str, default=r"..\fds\minyung_c40p_cloud", help="FDS 案例輸出目錄")
    parser.add_argument("--blast-case", type=str, default=r"..\blastfoam\minyung_blast", help="BlastFOAM 案例目錄")
    parser.add_argument("--trigger-json", type=str, default=r"..\data\trigger.json", help="trigger.json 路徑")
    parser.add_argument("--output-dir", type=str, default=r"..\data\abaqus_coupling", help="Stage 3 輸出目錄")
    parser.add_argument("--abaqus-inp", type=str, default=None, help="選用：匯入外部既有 Abaqus .inp 結構網格")
    parser.add_argument("--elem-size", type=float, default=1.0, help="代表性結構網格單元尺寸 (m)")
    parser.add_argument("--zone-grid", type=float, default=4.0, help="載重分區聚合網格尺寸 (m)")
    args = parser.parse_args()

    run_stage3_mapping(
        fds_case_dir=args.fds_case,
        blast_case_dir=args.blast_case,
        trigger_json_path=args.trigger_json,
        output_dir=args.output_dir,
        abaqus_inp_path=args.abaqus_inp,
        elem_size_m=args.elem_size,
        zone_grid_m=args.zone_grid,
    )


if __name__ == "__main__":
    main()
