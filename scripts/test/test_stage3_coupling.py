"""Stage 3（FDS 溫度 ＋ BlastFOAM 牆面超壓 → Abaqus 空間映射）單元與整合測試。"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.config.setting import PROJECT_ROOT
from src.coupling import (
    build_mingyang_representative_mesh,
    compute_eurocode_reduction_factors,
    export_structural_mesh_inp,
    load_abaqus_inp_mesh,
    run_stage3_mapping,
)


def test_structural_mesh_roundtrip_and_normals() -> None:
    mesh = build_mingyang_representative_mesh(elem_size=1.0)
    # 確認符合 Abaqus Learning Edition 1,000 節點上限，且同時具備 RC 牆板、真實開窗玻璃與鋼構框架
    assert 350 < len(mesh.node_ids) < 1000
    expected_sets = {"WALL_NORTH", "WALL_EAST", "SLAB_2F", "GLASS_WINDOWS", "STEEL_COLUMNS", "STEEL_BEAMS"}
    assert set(mesh.elsets.keys()) == expected_sets

    # 驗證所有 2D 殼構件正法向量一致指向 1F 爆炸室之外（WALL_NORTH: +Y, WALL_EAST: +X, SLAB_2F: +Z）
    eid_to_idx = {int(eid): i for i, eid in enumerate(mesh.elem_ids)}
    for eid in mesh.elsets["WALL_NORTH"]:
        assert np.allclose(mesh.elem_normals[eid_to_idx[eid]], [0.0, 1.0, 0.0], atol=1e-6)
    for eid in mesh.elsets["WALL_EAST"]:
        assert np.allclose(mesh.elem_normals[eid_to_idx[eid]], [1.0, 0.0, 0.0], atol=1e-6)
    for eid in mesh.elsets["SLAB_2F"]:
        assert np.allclose(mesh.elem_normals[eid_to_idx[eid]], [0.0, 0.0, 1.0], atol=1e-6)
    for eid in mesh.elsets["STEEL_COLUMNS"]:
        assert mesh.elem_types[eid] == "B31"
        assert not mesh.is_shell_element(eid_to_idx[eid])
    for eid in mesh.elsets["STEEL_BEAMS"]:
        assert mesh.elem_types[eid] == "B31"
        assert not mesh.is_shell_element(eid_to_idx[eid])

    with tempfile.TemporaryDirectory() as tmp:
        inp_path = export_structural_mesh_inp(mesh, Path(tmp) / "mesh.inp")
        reloaded = load_abaqus_inp_mesh(inp_path)
        assert len(reloaded.node_ids) == len(mesh.node_ids)
        assert len(reloaded.elem_ids) == len(mesh.elem_ids)
        assert np.allclose(reloaded.node_coords, mesh.node_coords, atol=1e-4)
        assert set(reloaded.elsets.keys()) == expected_sets
        assert "FIXED_BASE" in reloaded.nsets
    print("[PASS] test_structural_mesh_roundtrip_and_normals")


def test_eurocode_reduction_factors() -> None:
    temps = np.array([20.0, 400.0, 600.0, 800.0])
    ky, ke, kc = compute_eurocode_reduction_factors(temps)
    assert math.isclose(ky[0], 1.0) and math.isclose(ky[2], 0.47)
    assert math.isclose(ke[0], 1.0) and math.isclose(ke[2], 0.31)
    assert math.isclose(kc[0], 1.0) and math.isclose(kc[2], 0.45)
    assert np.all(np.diff(kc) <= 0.0)
    print("[PASS] test_eurocode_reduction_factors")


def test_stage3_real_mingyang_outputs() -> None:
    out_dir = PROJECT_ROOT / "data" / "abaqus_coupling"
    fds_dir = PROJECT_ROOT / "fds" / "minyung_c40p_cloud"
    blast_dir = PROJECT_ROOT / "blastfoam" / "minyung_blast"
    trigger_path = PROJECT_ROOT / "data" / "trigger.json"

    if not (out_dir / "abaqus_coupled_job.inp").exists():
        if not trigger_path.exists() or not (blast_dir / "postProcessing" / "wallOverpressure").exists():
            pytest.skip("尚未執行 Stage 1/2 實算案例（fresh clone 環境），略過明揚實算輸出檢核")
        run_stage3_mapping(
            fds_case_dir=fds_dir,
            blast_case_dir=blast_dir,
            trigger_json_path=trigger_path,
            output_dir=out_dir,
        )

    required_files = (
        "abaqus_structural_mesh.inp",
        "abaqus_predefined_temp.inp",
        "abaqus_nodal_temperatures.csv",
        "abaqus_blast_amplitudes.inp",
        "abaqus_blast_dsloads.inp",
        "abaqus_surface_overpressure.csv",
        "blast_mapping_summary.json",
        "abaqus_coupled_job.inp",
        "figures/alignment_3d_check.png",
        "figures/blast_probes_overpressure.png",
        "figures/mapped_temp_and_pressure.png",
    )
    for rel in required_files:
        p = out_dir / rel
        assert p.exists() and p.stat().st_size > 0, f"缺少 Stage 3 輸出檔：{rel}"

    # 驗證 *SURFACE 與 *DSLOAD 一致性（DSLOAD 必須指向 SURF_*，不可指向 ELSET）
    amp_txt = (out_dir / "abaqus_blast_amplitudes.inp").read_text(encoding="utf-8")
    ds_txt = (out_dir / "abaqus_blast_dsloads.inp").read_text(encoding="utf-8")
    assert "*SURFACE, TYPE=ELEMENT, NAME=SURF_" in amp_txt
    assert "SURF_" in ds_txt and "LOAD_" not in ds_txt

    # 驗證主控檔包含非線性 CDP 損傷與單元刪除，且無無效 NT / E 輸出或非法 SECTION CONTROLS 資料行
    master_txt = (out_dir / "abaqus_coupled_job.inp").read_text(encoding="utf-8")
    for kw in (
        "*CONCRETE DAMAGED PLASTICITY",
        "*CONCRETE COMPRESSION DAMAGE",
        "*CONCRETE TENSION DAMAGE",
        "ELEMENT DELETION=YES",
        "S, LE, PEEQ, DAMAGET, DAMAGEC, SDEG, STATUS, TEMP",
        "*DYNAMIC, EXPLICIT",
    ):
        assert kw in master_txt, f"主控檔缺少必要關鍵字：{kw}"
    assert "U, V, A, NT" not in master_txt
    assert "S, E, PEEQ" not in master_txt

    # 驗證 *SECTION CONTROLS 之後緊鄰的非註解列必為下一個 *KEYWORD（不可有多餘資料列）
    non_comment = [ln.strip() for ln in master_txt.splitlines() if ln.strip() and not ln.strip().startswith("**")]
    sc_idx = next(i for i, ln in enumerate(non_comment) if ln.upper().startswith("*SECTION CONTROLS"))
    assert non_comment[sc_idx + 1].startswith("*"), "*SECTION CONTROLS 不可包含資料行"

    summary = json.loads((out_dir / "blast_mapping_summary.json").read_text(encoding="utf-8"))
    assert summary["max_mapped_overpressure_kPa"] > 20.0
    assert summary["n_active_load_zones"] > 0
    assert summary["max_nn_distance_m"] < 2.0
    print("[PASS] test_stage3_real_mingyang_outputs")


def test_cdp_positive_plastic_strain_all_temperatures() -> None:
    """驗證主控檔全溫域 (20~1000°C) 下受壓與受拉 CDP 塑性應變嚴格為正，避免 Abaqus 前處理報錯。"""
    from src.coupling.map_loads_to_abaqus import (
        _EC2_CDP_DC_MAX,
        _EC2_CDP_DT_MAX,
        _EC2_CDP_ELASTIC_E_PA,
        _EC2_CDP_EPS_C_IN,
        _EC2_CDP_EPS_T_CK,
        _EC2_CDP_FC_PA,
        _EC2_CDP_TEMPS_C,
    )

    temps_arr = np.array(_EC2_CDP_TEMPS_C, dtype=float)
    e_arr = np.array(_EC2_CDP_ELASTIC_E_PA, dtype=float)
    fc_arr = np.array(_EC2_CDP_FC_PA, dtype=float)
    eps_c_arr = np.array(_EC2_CDP_EPS_C_IN, dtype=float)
    eps_t_arr = np.array(_EC2_CDP_EPS_T_CK, dtype=float)

    for t_c in np.arange(20.0, 1001.0, 10.0):
        e0 = float(np.interp(t_c, temps_arr, e_arr))
        fc = float(np.interp(t_c, temps_arr, fc_arr))
        eps_c = float(np.interp(t_c, temps_arr, eps_c_arr))
        eps_t = float(np.interp(t_c, temps_arr, eps_t_arr))

        sigma_c_ult = 0.50 * fc
        eps_c_pl = eps_c - (_EC2_CDP_DC_MAX / (1.0 - _EC2_CDP_DC_MAX)) * (sigma_c_ult / e0)
        assert eps_c_pl > 0.0, f"受壓塑性應變在 {t_c}°C 為負值：{eps_c_pl}"

        sigma_t_ult = 0.01 * fc
        eps_t_pl = eps_t - (_EC2_CDP_DT_MAX / (1.0 - _EC2_CDP_DT_MAX)) * (sigma_t_ult / e0)
        assert eps_t_pl > 0.0, f"受拉塑性應變在 {t_c}°C 為負值：{eps_t_pl}"
    print("[PASS] test_cdp_positive_plastic_strain_all_temperatures")


def test_load_abaqus_inp_with_nested_elsets() -> None:
    """驗證 load_abaqus_inp_mesh 可正確解析 Abaqus/CAE 常見的字串型子集合引用。"""
    sample_inp = """*NODE
1, 0.0, 0.0, 0.0
2, 1.0, 0.0, 0.0
3, 1.0, 1.0, 0.0
4, 0.0, 1.0, 0.0
*ELEMENT, TYPE=S4R, ELSET=PART_A
1, 1, 2, 3, 4
*ELSET, ELSET=ALL_PARTS
PART_A
"""
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "nested.inp"
        p.write_text(sample_inp, encoding="utf-8")
        mesh = load_abaqus_inp_mesh(p)
        assert mesh.elsets["ALL_PARTS"] == [1]
    print("[PASS] test_load_abaqus_inp_with_nested_elsets")


if __name__ == "__main__":
    test_structural_mesh_roundtrip_and_normals()
    test_eurocode_reduction_factors()
    test_stage3_real_mingyang_outputs()
    print("=== ALL STAGE 3 COUPLING TESTS PASSED ===")
