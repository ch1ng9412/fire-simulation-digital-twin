#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""針對最終稽核發現 (C1–C5, H3–H7, M1–M5) 所建置之回歸單元測試套件。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyvista as pv

import main as pipeline_main
from src.abaqus.run_abaqus import _is_ascii_path
from src.blastfoam.generate_blastfoam_case import (
    compute_ideal_gas_air_density,
    gen_U,
    gen_controlDict,
    gen_rho,
)
from src.config import setting as cfg_setting
from src.config.setting import blastPath, initDirPath
from src.coupling.blast_pressure_mapper import map_blast_pressure_to_abaqus, read_blastfoam_probes
from src.coupling.map_loads_to_abaqus import _build_steel_material_block, _write_abaqus_master_job_inp
from src.coupling.stl_to_fds_restart import _parse_existing_obsts, generate_fds_restart_case
from src.coupling.structural_mesh import (
    StructuralMesh,
    build_mingyang_representative_mesh,
    export_structural_mesh_inp,
    load_abaqus_inp_mesh,
)
from src.fds.trigger import _burgess_wheeler_correction


def test_c1_ideal_gas_air_density_and_rho_template(tmp_path: Path):
    """C1：高溫火場環境（612.15 K, 101330.66 Pa）應計算出 rho_air ≈ 0.5767 kg/m³，而非硬寫 1.225。"""
    rho_hot = compute_ideal_gas_air_density(p_ambient=101330.66, T_ambient=612.15)
    assert abs(rho_hot - 0.5766) < 0.002

    rho_cold = compute_ideal_gas_air_density(p_ambient=101325.0, T_ambient=288.15)
    assert abs(rho_cold - 1.225) < 0.002

    # 測試模板渲染寫出正確的 hot-air 密度（完全隔離於 tmp_path）
    orig = dict(blastPath)
    orig_bf_root = cfg_setting.BLASTFOAM_PATH
    try:
        cfg_setting.BLASTFOAM_PATH = tmp_path / "blastfoam"
        initDirPath("pytest_c1_case", "minyung_c40p_cloud")
        gen_rho(["C16H32O4"], "pytest_c1_case", p_ambient=101330.66, T_ambient=612.15)
        txt = Path(blastPath["rho_air"]).read_text(encoding="utf-8")
        assert f"uniform {rho_hot};" in txt
        assert "uniform 1.225;" not in txt
    finally:
        cfg_setting.BLASTFOAM_PATH = orig_bf_root
        blastPath.clear()
        blastPath.update(orig)


def test_c2_amplitude_tail_decays_to_zero(tmp_path: Path):
    """C2：當 Abaqus step_duration > BlastFOAM 最後 VTK 時間時，*AMPLITUDE 尾段必須衰減歸零。"""
    case_dir = tmp_path / "blast_case"
    wo = case_dir / "postProcessing" / "wallOverpressure"

    for t_val, p_val in [(0.0, 0.0), (0.010, 5000.0), (0.025, 17500.0)]:
        d = wo / f"{t_val:.3f}"
        d.mkdir(parents=True, exist_ok=True)
        plane = pv.Plane(center=(270.8, 173.0, 1.9), direction=(1, 0, 0), i_size=4.0, j_size=2.0)
        plane.clear_data()
        arr = np.full(plane.n_cells, p_val, dtype=np.float64)
        plane.cell_data["overpressure"] = arr.copy()
        plane.save(str(d / "overpressure_buildingWalls.vtk"), binary=False)

    # 建立一塊位於東牆 (x=270.8) 的單一玻璃殼單元
    nodes = np.array(
        [[270.8, 172.5, 1.0], [270.8, 173.5, 1.0], [270.8, 173.5, 2.0], [270.8, 172.5, 2.0]],
        dtype=np.float64,
    )
    mesh = StructuralMesh(
        node_ids=np.array([1, 2, 3, 4]),
        node_coords=nodes,
        elem_ids=np.array([1]),
        elem_connectivity=[[1, 2, 3, 4]],
        elem_centroids=np.array([[270.8, 173.0, 1.5]]),
        elem_normals=np.array([[1.0, 0.0, 0.0]]),
        elem_areas=np.array([1.0]),
        elsets={"GLASS_WINDOWS": [1]},
        elem_types={1: "S4R"},
    )

    out_dir = tmp_path / "out"
    res = map_blast_pressure_to_abaqus(
        case_dir,
        mesh,
        out_dir,
        step_duration_s=0.040,
        tail_decay_s=0.002,
    )
    hist = next(iter(res.zone_histories_pa.values()))
    assert hist[-1] == (0.04, 0.0)
    assert any(abs(t - 0.027) < 1e-6 and p == 0.0 for t, p in hist)
    amp_text = res.inp_path.read_text(encoding="utf-8")
    assert "0.027000, 0.00" in amp_text
    assert "0.040000, 0.00" in amp_text


def test_c3_burgess_wheeler_temperature_correction():
    """C3：驗證 Zabetakis (1965) / Burgess-Wheeler 高溫 LEL 修正幅度正確（不再縮小 24–52 倍）。"""
    # C16H32O4: LEL_298 = 0.60 vol%, T = 612.15 K (dT = 314 K) -> ~0.464 vol%
    lel_c40, uel_c40 = _burgess_wheeler_correction(0.60, 6.0, 25000.0, np.array([612.15]))
    assert 0.45 < float(lel_c40[0]) < 0.48
    assert float(uel_c40[0]) > 7.0

    # CH4: LEL_298 = 5.0 vol%, T = 798.15 K (dT = 500 K) -> ~3.20 vol%
    lel_ch4, _ = _burgess_wheeler_correction(5.0, 15.0, 50000.0, np.array([798.15]))
    assert 3.0 < float(lel_ch4[0]) < 3.4


def test_c4_c5_main_cli_flags_and_control_dict_default_maxco(tmp_path: Path):
    """C4 & C5：驗證 main.py CLI 相容 --fds-case / --case-name / --crop-domain / --max-co / --freeze-amr，且預設 maxCo=0.3。"""
    parser = pipeline_main._build_arg_parser()
    args = parser.parse_args(
        [
            "--project-name", "minyung_blast",
            "--case-name", "minyung_c40p_cloud",
            "--crop-domain",
            "--max-co", "0.3",
            "--freeze-amr",
            "--no-clean",
        ]
    )
    assert args.fds_case == "minyung_c40p_cloud"
    assert args.max_co == 0.3
    assert args.freeze_amr is True
    assert args.no_clean is True

    orig = dict(blastPath)
    try:
        blastPath["controlDict"] = tmp_path / "controlDict"
        gen_controlDict("minyung_blast")
        cd_text = (tmp_path / "controlDict").read_text(encoding="utf-8")
        assert "maxCo           0.3;" in cd_text
    finally:
        blastPath.clear()
        blastPath.update(orig)


def test_h3_u_template_unconditional_ground_atmosphere(tmp_path: Path):
    """H3：即使 FDS 無 INERT/OPEN VENT，0/U.orig 仍必須包含 ground 與 atmosphere patch。"""
    orig = dict(blastPath)
    try:
        blastPath["U"] = tmp_path / "U.orig"
        gen_U(surf_id=[], case_name="custom_case")
        u_text = (tmp_path / "U.orig").read_text(encoding="utf-8")
        assert "ground" in u_text and "atmosphere" in u_text
    finally:
        blastPath.clear()
        blastPath.update(orig)


def test_h4_solid_element_and_mpc_pin_roundtrip(tmp_path: Path):
    """H4：C3D8R 實體單元不可誤判為殼單元，且 load_abaqus_inp_mesh 必須保留 *MPC PIN。"""
    mesh = build_mingyang_representative_mesh(elem_size=1.0)
    assert len(mesh.pin_mpcs) > 0
    inp_path = export_structural_mesh_inp(mesh, tmp_path / "sub.inp")
    reloaded = load_abaqus_inp_mesh(inp_path)
    assert len(reloaded.pin_mpcs) == len(mesh.pin_mpcs)

    solid_mesh = StructuralMesh(
        node_ids=np.arange(1, 9),
        node_coords=np.zeros((8, 3)),
        elem_ids=np.array([1]),
        elem_connectivity=[[1, 2, 3, 4, 5, 6, 7, 8]],
        elem_centroids=np.zeros((1, 3)),
        elem_normals=np.array([[0.0, 0.0, 1.0]]),
        elem_areas=np.array([1.0]),
        elem_types={1: "C3D8R"},
    )
    assert solid_mesh.is_shell_element(0) is False


def test_h6_probe_restart_zero_artifact_filtered(tmp_path: Path):
    """H6：read_blastfoam_probes 必須濾除續算邊界全零偽影列與不完整末行。"""
    pdir0 = tmp_path / "postProcessing" / "pressureProbes" / "0"
    pdir1 = tmp_path / "postProcessing" / "pressureProbes" / "0.016"
    pdir0.mkdir(parents=True)
    pdir1.mkdir(parents=True)

    (pdir0 / "overpressure").write_text(
        "# Probe 0 (263.5 172.7 0.4)\n"
        "0.004 60000.0\n"
        "0.015 5000.0\n",
        encoding="utf-8",
    )
    (pdir1 / "overpressure").write_text(
        "# Probe 0 (263.5 172.7 0.4)\n"
        "0.016 0.0\n"
        "0.017 4500.0\n"
        "0.018 truncated_corrupt_token\n",
        encoding="utf-8",
    )
    probes = read_blastfoam_probes(tmp_path)
    assert probes is not None
    assert len(probes.times_s) == 3  # 0.004, 0.015, 0.017 (0.016 zero spike & corrupt line removed)
    assert abs(float(np.nanmax(probes.overpressure_pa)) - 60000.0) < 1e-3


def test_h7_m1_m2_m3_fixes(tmp_path: Path):
    """H7 (空白路徑), M1 (鋼梁強軸立放), M2 (完整 EC3 400°C 表), M3 (FDS 註解與 RESTART=.FALSE. 覆寫)。"""
    assert _is_ascii_path(Path("C:/Temp/abq")) is True
    assert _is_ascii_path(Path("C:/Users/First Last/abq")) is False

    steel_block = _build_steel_material_block()
    assert "400.0" in steel_block
    assert "600.0" in steel_block

    mesh = build_mingyang_representative_mesh(elem_size=1.0)
    master = _write_abaqus_master_job_inp(
        tmp_path, mesh, "m.inp", "t.inp", "a.inp", "d.inp", step_duration_s=0.04, t_explosion_s=70.03
    )
    master_txt = master.read_text(encoding="utf-8")
    assert "0.40, 0.25, 0.015, 0.015, 0.015, 0.015" in master_txt

    fds_src = (
        "&HEAD CHID='demo' /\n"
        "&TIME T_END=100.0 /\n"
        "! &OBST XB=0,1,0,1,0,1, SURF_ID='INERT' /\n"
        "&OBST XB=2,3,2,3,0,1, SURF_ID='INERT' /\n"
        "&MISC RESTART=.FALSE. /\n"
        "&TAIL /\n"
    )
    assert len(_parse_existing_obsts(fds_src)) == 1
    fds_file = tmp_path / "demo.fds"
    fds_file.write_text(fds_src, encoding="utf-8")
    dmg = tmp_path / "dmg.json"
    dmg.write_text('{"total_elements":1,"deleted_elements":0,"damage_ratio_pct":0.0,"deleted_element_bboxes":[]}', encoding="utf-8")
    res = generate_fds_restart_case(
        base_fds_path=fds_file,
        damage_summary_json=dmg,
        output_dir=tmp_path / "out_fds",
        mode="binary_restart",
        restart_t_end_s=180.0,
    )
    out_txt = res.restart_fds_path.read_text(encoding="utf-8")
    assert "RESTART=.TRUE." in out_txt
    assert "RESTART=.FALSE." not in out_txt
