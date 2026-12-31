#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FDS → 爆炸偵測 → TNT 等價換算 → 局部子域裁切 → BlastFOAM 案例生成與執行總管線。"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Union

import src.blastfoam as blastfoam
import src.fds as fds
from src.config.setting import (
    CORE_NUM,
    MIN_THICKNESS,
    PROJECT_ROOT,
    blastPath,
    fdsPath,
    initDirPath,
)

PROJECT_NAME = "minyung_blast"
CASE_NAME = "minyung_c40p_cloud"


@dataclass
class Step:
    key: str
    label: str
    action: Union[Callable[[dict], Any], list[Callable[[dict], Any]]]
    critical: bool = False


class Pipeline:
    def __init__(self, steps: list[Step]):
        self._steps = steps
        self.context: dict[str, Any] = {}

    def run(self) -> dict[str, Any]:
        total = len(self._steps)
        for i, step in enumerate(self._steps, start=1):
            print(f"[{i}/{total}] {step.label}")
            try:
                actions = step.action if isinstance(step.action, list) else [step.action]
                results = []
                for act_func in actions:
                    res = act_func(self.context)
                    results.append(res)
                self.context[step.key] = results[0] if len(results) == 1 else results

            except Exception as e:
                print(f"[ERROR] {step.label} 失敗：{e}")
                if step.critical:
                    sys.exit(1)
                print(f"--> {step.label} 失敗（非關鍵步驟，繼續執行下一步）")
                continue

            print(f"--> {step.label} 成功")

        return self.context


def _resolve_trigger_and_tnt(
    ctx: dict[str, Any],
    *,
    trigger_json: Optional[str],
    yield_factor: float,
    fallback_fuel_kg: float,
    allow_fallback_trigger: bool,
    screen_with_devc: bool = True,
) -> blastfoam.TNTBlastParams:
    """取得 trigger.json（既有檔 / 由 FDS 輸出自動偵測 / 測試用預設起火點）並轉為 TNT 參數。"""
    fds_data: fds.FDSParseData = ctx["parse_fds"]
    data_dir = PROJECT_ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    tnt_out_path = data_dir / "tnt_params.json"

    # 1. 若使用者已指定 trigger.json，直接使用
    if trigger_json:
        return blastfoam.convert_trigger_file(
            trigger_json,
            tnt_out_path,
            yield_factor=yield_factor,
            heat_of_combustion_kJ_per_kg=fds_data.HEAT_OF_COMBUSTION,
        )

    # 2. 若 FDS 目錄已有真實輸出，自動驗證並執行 trigger.py 掃描
    chid = fds_data.CHID or CASE_NAME
    fds_dir = fdsPath["fds_dir"]
    has_fds_output = (fds_dir / f"{chid}_devc.csv").exists() or (
        fds_dir / "output" / f"{chid}_devc.csv"
    ).exists()

    if has_fds_output:
        report = fds.validate_fds_output(fds_dir, chid, deep_check_plot3d=True)
        fds.print_validation_report(report)
        if report.is_valid:
            cfg = fds.load_config(
                overrides={
                    "fds_case_dir": str(fds_dir),
                    "fds_chid": chid,
                    "blastfoam_data_dir": str(data_dir),
                    "fuel_species": fds_data.SPEC_ID[0] if fds_data.SPEC_ID else "C16H32O4",
                }
            )
            generated_trigger = fds.main_controller(
                cfg, live=False, screen_with_devc=screen_with_devc
            )
            if generated_trigger is not None:
                return blastfoam.convert_trigger_file(
                    generated_trigger,
                    tnt_out_path,
                    yield_factor=yield_factor,
                    heat_of_combustion_kJ_per_kg=fds_data.HEAT_OF_COMBUSTION,
                )
            print("[WARN] FDS 輸出掃描完畢，但未觸發爆炸門檻。")

    if not allow_fallback_trigger:
        raise RuntimeError(
            "找不到可用的 trigger.json，且 FDS 輸出不存在或尚未觸發爆炸。"
            "若欲以起火點建立測試用 BlastFOAM 案例，請移除 --strict-trigger 參數。"
        )

    # 3. 備援／測試模式：以 FDS 火源中心座標作為假設爆炸點，方便先行驗證 BlastFOAM 管線
    if fds_data.FIRE_OBST_XB:
        fx1, fx2, fy1, fy2, fz1, fz2 = fds_data.FIRE_OBST_XB[0]
        fire_center = [(fx1 + fx2) / 2.0, (fy1 + fy2) / 2.0, max((fz1 + fz2) / 2.0, 1.5)]
    else:
        fire_center = [260.0, 175.3, 1.5]

    fallback_payload = {
        "t_explosion": 0.0,
        "xyz_explosion": fire_center,
        "T_ambient": 300.0,
        "p_ambient": 101325.0,
        "fuel_mass_kg": fallback_fuel_kg,
        "fuel_species": fds_data.SPEC_ID[0] if fds_data.SPEC_ID else "C16H32O4",
        "source": "fallback_fire_center",
    }
    fallback_trigger_path = data_dir / "trigger.json"
    fallback_trigger_path.write_text(
        json.dumps(fallback_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[INFO] 尚無 FDS 爆炸觸發結果，改採火源中心 {fire_center}（m_fuel={fallback_fuel_kg} kg）"
        f"作為測試用初始條件並寫入：{fallback_trigger_path}"
    )
    return blastfoam.convert_trigger_file(
        fallback_trigger_path,
        tnt_out_path,
        yield_factor=yield_factor,
        heat_of_combustion_kJ_per_kg=fds_data.HEAT_OF_COMBUSTION,
    )


def _prepare_domain(
    ctx: dict[str, Any],
    *,
    crop_domain: bool,
    crop_half_xy: float,
    crop_half_z: float,
    cell_size_m: float,
) -> blastfoam.CroppedDomain:
    fds_data: fds.FDSParseData = ctx["parse_fds"]
    tnt: blastfoam.TNTBlastParams = ctx["tnt_params"]
    center = (tnt.trig_x, tnt.trig_y, tnt.trig_z)

    if crop_domain:
        return blastfoam.crop_domain_around_explosion(
            center_xyz=center,
            global_mesh_xb=fds_data.MESH_XB,
            obst_list=fds_data.OBST_XB,
            half_extents=(crop_half_xy, crop_half_xy, crop_half_z),
            cell_size_m=cell_size_m,
        )

    global_xb = (
        min(b[0] for b in fds_data.MESH_XB),
        max(b[1] for b in fds_data.MESH_XB),
        min(b[2] for b in fds_data.MESH_XB),
        max(b[3] for b in fds_data.MESH_XB),
        min(b[4] for b in fds_data.MESH_XB),
        max(b[5] for b in fds_data.MESH_XB),
    )
    loc = blastfoam.find_safe_location_in_mesh(center, global_xb, fds_data.OBST_XB)
    probes = blastfoam.generate_default_probes(center, global_xb, fds_data.OBST_XB)
    return blastfoam.CroppedDomain(
        mesh_xb=fds_data.MESH_XB,
        mesh_ijk=[(int(i), int(j), int(k)) for i, j, k in fds_data.MESH_IJK],
        obst_xb=fds_data.OBST_XB,
        location_in_mesh=loc,
        probe_locations=probes,
    )


def build_steps(
    *,
    project_name: str = PROJECT_NAME,
    case_name: str = CASE_NAME,
    core_num: int = CORE_NUM,
    trigger_json: Optional[str] = None,
    yield_factor: float = blastfoam.DEFAULT_YIELD_FACTOR,
    fallback_fuel_kg: float = 50.0,
    allow_fallback_trigger: bool = True,
    screen_with_devc: bool = True,
    crop_domain: bool = True,
    crop_half_xy: float = 20.0,
    crop_half_z: float = 10.0,
    cell_size_m: float = 0.5,
    blast_end_time: float = 0.05,
    wall_write_interval: float = 0.0005,
    max_cells: int = 1500000,
    max_co: float = 0.3,
    freeze_amr: bool = False,
    clean_first: bool = True,
    run_docker: bool = False,
    dry_run_docker: bool = False,
    docker_image: str = blastfoam.DEFAULT_IMAGE,
) -> list[Step]:
    steps = [
        Step(
            key="init_dir",
            label="BlastFOAM 初始化目錄路徑",
            action=lambda ctx: initDirPath(project_name, case_name),
            critical=True,
        ),
        Step(
            key="init_blastfoam",
            label="建立 BlastFOAM 目錄結構",
            action=lambda ctx: blastfoam.initBlastFileCreate(),
            critical=True,
        ),
        Step(
            key="parse_fds",
            label="讀取與解析 FDS 模型",
            action=lambda ctx: fds.parseFDS(),
            critical=True,
        ),
        Step(
            key="tnt_params",
            label="爆炸觸發判定與 TNT 當量參數換算",
            action=lambda ctx: _resolve_trigger_and_tnt(
                ctx,
                trigger_json=trigger_json,
                yield_factor=yield_factor,
                fallback_fuel_kg=fallback_fuel_kg,
                allow_fallback_trigger=allow_fallback_trigger,
                screen_with_devc=screen_with_devc,
            ),
            critical=True,
        ),
        Step(
            key="domain",
            label="計算域裁切、安全 locationInMesh 與壓力測點佈設",
            action=lambda ctx: _prepare_domain(
                ctx,
                crop_domain=crop_domain,
                crop_half_xy=crop_half_xy,
                crop_half_z=crop_half_z,
                cell_size_m=cell_size_m,
            ),
            critical=True,
        ),
        Step(
            key="generate_blastfoam_0",
            label="寫入 blastfoam/0 初始場 (U, p, T, alpha, rho)",
            action=[
                lambda ctx: blastfoam.gen_U(
                    surf_id=ctx["parse_fds"].VENT_SURF_ID,
                    case_name=project_name,
                ),
                lambda ctx: blastfoam.gen_p(
                    case_name=project_name,
                    p_ambient=ctx["tnt_params"].p_ambient,
                ),
                lambda ctx: blastfoam.gen_T(
                    case_name=project_name,
                    T_ambient=ctx["tnt_params"].T_ambient,
                ),
                lambda ctx: blastfoam.gen_alpha(
                    spec_name_list=ctx["parse_fds"].SPEC_ID,
                    case_name=project_name,
                ),
                lambda ctx: blastfoam.gen_rho(
                    spec_name_list=ctx["parse_fds"].SPEC_ID,
                    case_name=project_name,
                    reactants_rho0=ctx["tnt_params"].reactants_rho0,
                    p_ambient=ctx["tnt_params"].p_ambient,
                    T_ambient=ctx["tnt_params"].T_ambient,
                ),
            ],
            critical=True,
        ),
        Step(
            key="generate_blastfoam_constant",
            label="寫入 blastfoam/constant (STL, dynamicMeshDict, phaseProperties)",
            action=[
                lambda ctx: blastfoam.gen_stl(
                    obst_list=ctx["domain"].obst_xb,
                    min_thickness=MIN_THICKNESS,
                ),
                lambda ctx: blastfoam.gen_dynamicMeshDict(
                    spec_name_list=ctx["parse_fds"].SPEC_ID,
                    max_cells=max_cells,
                    **(
                        {"refine_interval": 1000000, "unrefine_interval": 1000000}
                        if freeze_amr
                        else {}
                    ),
                ),
                lambda ctx: blastfoam.gen_phaseProperties(
                    spec_name_list=ctx["parse_fds"].SPEC_ID,
                    is_explosive=True,
                    reactants_rho0=ctx["tnt_params"].reactants_rho0,
                    trigger_params=ctx["tnt_params"].to_phase_properties_trigger_dict(),
                ),
            ],
            critical=True,
        ),
        Step(
            key="generate_blastfoam_system",
            label="寫入 blastfoam/system 與執行腳本 (blockMesh, snappy, setFields, controlDict, Allrun)",
            action=[
                lambda ctx: blastfoam.gen_blockMeshDict(
                    mesh_xb=ctx["domain"].mesh_xb,
                    mesh_ijk=ctx["domain"].mesh_ijk,
                ),
                lambda ctx: blastfoam.gen_surfaceFeaturesDict(
                    case_name=project_name,
                ),
                lambda ctx: blastfoam.gen_snappyHexMeshDict(
                    case_name=project_name,
                    location_in_mesh=ctx["domain"].location_in_mesh,
                ),
                lambda ctx: blastfoam.gen_setFieldsDict(
                    spec_name=ctx["tnt_params"].fuel_species,
                    trig_xyz=(
                        ctx["tnt_params"].trig_x,
                        ctx["tnt_params"].trig_y,
                        ctx["tnt_params"].trig_z,
                    ),
                    charge_radius_m=ctx["tnt_params"].charge_radius_m,
                    cell_size_m=cell_size_m,
                ),
                lambda ctx: blastfoam.gen_controlDict(
                    case_name=project_name,
                    end_time=blast_end_time,
                    wall_write_interval=wall_write_interval,
                    p_ref=ctx["tnt_params"].p_ambient,
                    probe_locations=ctx["domain"].probe_locations,
                    max_co=max_co,
                ),
                lambda ctx: blastfoam.gen_decomposeParDict(
                    core_num=core_num,
                ),
                lambda ctx: blastfoam.gen_fvSchemes(
                    spec_name_list=ctx["parse_fds"].SPEC_ID,
                ),
                lambda ctx: blastfoam.gen_fvSolution(),
                lambda ctx: blastfoam.gen_run_scripts(
                    case_name=project_name,
                ),
            ],
            critical=True,
        ),
    ]

    if run_docker or dry_run_docker:
        steps.append(
            Step(
                key="run_blastfoam",
                label="於 Docker 容器執行 BlastFOAM 模擬",
                action=lambda ctx: blastfoam.run_blastfoam_case(
                    blastPath["case_root_dir"],
                    image=docker_image,
                    clean_first=clean_first,
                    dry_run=dry_run_docker and not run_docker,
                ),
                critical=True,
            )
        )

    return steps


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FDS → BlastFOAM 多物理耦合建案與執行管線")
    parser.add_argument("--project-name", default=PROJECT_NAME, help="BlastFOAM 案例名稱")
    parser.add_argument("--fds-case", "--case-name", dest="fds_case", default=CASE_NAME, help="FDS 案例資料夾名稱（位於 fds/ 下）")
    parser.add_argument("--trigger-json", default=None, help="指定既有的 trigger.json（省略時自動偵測）")
    parser.add_argument("--yield-factor", type=float, default=blastfoam.DEFAULT_YIELD_FACTOR, help="TNT 轉換效率因子 alpha_e")
    parser.add_argument("--fallback-fuel-kg", type=float, default=50.0, help="無 FDS 觸發輸出時的測試燃料質量 (kg)")
    parser.add_argument("--strict-trigger", action="store_true", help="嚴格要求必須來自真實 FDS trigger，不允許備援火源")
    parser.add_argument("--no-devc-screen", action="store_true", help="略過 DEVC 快篩，直接全量掃描 PLOT3D 時間步")
    parser.add_argument("--crop-domain", action="store_true", help="啟用局部子域裁切（預設即為啟用）")
    parser.add_argument("--no-crop", action="store_true", help="關閉局部子域裁切（使用全廠 12 Mesh）")
    parser.add_argument("--crop-half-xy", type=float, default=20.0, help="裁切子域水平半徑 (m)")
    parser.add_argument("--crop-half-z", type=float, default=10.0, help="裁切子域垂直向上高度 (m)")
    parser.add_argument("--cell-size", type=float, default=0.5, help="裁切後背景網格尺寸 (m)")
    parser.add_argument("--end-time", type=float, default=0.05, help="BlastFOAM 模擬結束時間 (s)")
    parser.add_argument("--wall-write-interval", type=float, default=0.0005, help="牆面超壓 VTK 取樣間隔 (s)")
    parser.add_argument("--max-cells", type=int, default=1500000, help="AMR 動態網格總數上限（避免記憶體 OOM）")
    parser.add_argument("--max-co", type=float, default=0.3, help="BlastFOAM Courant 數上限（預設 0.3 以維持牆角反射穩定）")
    parser.add_argument("--freeze-amr", action="store_true", help="凍結動態 AMR（設 refineInterval=1000000），供穩定化續算使用")
    parser.add_argument("--no-clean", action="store_true", help="執行 Docker 時不先執行 Allclean（保留既有斷點）")
    parser.add_argument("--cores", type=int, default=CORE_NUM, help="平行運算核心數 (decomposeParDict)")
    parser.add_argument("--run-docker", action="store_true", help="建案後直接啟動 Docker 執行 BlastFOAM")
    parser.add_argument("--dry-run-docker", action="store_true", help="建案後僅印出 Docker 執行指令")
    parser.add_argument("--docker-image", default=blastfoam.DEFAULT_IMAGE, help="BlastFOAM Docker 映像檔名稱")
    return parser


def main(argv: Optional[list[str]] = None) -> dict[str, Any]:
    args = _build_arg_parser().parse_args(argv)
    steps = build_steps(
        project_name=args.project_name,
        case_name=args.fds_case,
        core_num=args.cores,
        trigger_json=args.trigger_json,
        yield_factor=args.yield_factor,
        fallback_fuel_kg=args.fallback_fuel_kg,
        allow_fallback_trigger=not args.strict_trigger,
        screen_with_devc=not args.no_devc_screen,
        crop_domain=not args.no_crop,
        crop_half_xy=args.crop_half_xy,
        crop_half_z=args.crop_half_z,
        cell_size_m=args.cell_size,
        blast_end_time=args.end_time,
        wall_write_interval=args.wall_write_interval,
        max_cells=args.max_cells,
        max_co=args.max_co,
        freeze_amr=args.freeze_amr,
        clean_first=not args.no_clean,
        run_docker=args.run_docker,
        dry_run_docker=args.dry_run_docker,
        docker_image=args.docker_image,
    )
    return Pipeline(steps).run()


if __name__ == "__main__":
    main()
