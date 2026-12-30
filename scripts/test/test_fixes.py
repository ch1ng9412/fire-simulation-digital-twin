"""FDS → 驗證 → 爆炸偵測 → TNT 換算 → 局部裁切 → BlastFOAM 全管線自動化測試。"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np

import main as pipeline_main
import src.blastfoam as blastfoam
from src.config import setting
from src.fds import (
    PLOT3DFrame,
    ReaderHooks,
    evaluate_multi_mesh_explosion,
    integrate_combustible_mass,
    load_config,
    main_controller,
    parseFDS,
    read_devc_screening,
    validate_fds_output,
)


def _check_balanced_braces(text: str, label: str) -> None:
    depth = 0
    for ch in text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            assert depth >= 0, f"{label}: 出現多餘的右大括號 '}}'"
    assert depth == 0, f"{label}: 左右大括號不平衡 (depth={depth})"


def test_parse_fds_minyung() -> None:
    setting.initDirPath("minyung_blast", "minyung_360s")
    data = parseFDS()
    assert data.CHID == "minyung_360s"
    assert data.T_END == 360.0
    assert data.SPEC_ID == ["C16H32O4"]
    assert set(data.VENT_SURF_ID) == {"OPEN", "INERT"}
    assert len(data.MESH_XB) == 12
    assert len(data.MESH_IJK) == 12
    assert len(data.FIRE_OBST_XB) == 1
    assert len(data.OBST_XB) > 900
    print("[PASS] test_parse_fds_minyung")


def test_validate_fds_output() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cdir = Path(tmp) / "minyung_360s"
        cdir.mkdir()
        (cdir / "minyung_360s.smv").write_text(
            "GRID\n1 1 1\nGRID\n1 1 1\n"
            "PL3D 10.0 1\n"
            "minyung_360s_1_01.q\n"
            "TEMPERATURE\nTEMP\nC\n"
            "VOLUME FRACTION C16H32O4\nX_C16\nmol/mol\n"
            "VOLUME FRACTION OXYGEN\nX_O2\nmol/mol\n"
            "PRESSURE\nP\nPa\n"
            "HRRPUV\nHRR\nkW/m3\n",
            encoding="utf-8",
        )
        (cdir / "minyung_360s_devc.csv").write_text(
            "s,mol/mol,mol/mol,C,Pa\n"
            "Time,fuel_1F_A1,o2_1F_A1,temp_1F_A1,pres_fire\n"
            "0.0,0.000,0.209,20.0,0.0\n"
            "10.0,0.012,0.185,420.0,15.0\n",
            encoding="utf-8",
        )
        (cdir / "minyung_360s_1_01.q").write_bytes(b"\x00" * 128)
        (cdir / "minyung_360s_0001.restart").write_bytes(b"\x00" * 64)

        report = validate_fds_output(cdir, "minyung_360s")
        assert report.is_valid, f"驗證失敗：{report.errors}"
        assert report.mesh_count_in_smv == 2
        assert report.plot3d_file_count == 1
        assert report.restart_file_count == 1
        assert math.isclose(report.max_fuel_vol_pct or 0.0, 1.2, rel_tol=1e-5)
        assert math.isclose(report.max_temp_c or 0.0, 420.0, rel_tol=1e-5)
    print("[PASS] test_validate_fds_output")


def test_tnt_converter() -> None:
    payload = {
        "t_explosion": 120.0,
        "xyz_explosion": [260.0, 175.3, 1.5],
        "T_ambient": 650.0,
        "p_ambient": 101340.0,
        "fuel_mass_kg": 100.0,
        "fuel_species": "C16H32O4",
    }
    params = blastfoam.convert_trigger_to_tnt_params(payload, yield_factor=0.10)
    expected_w = 0.10 * (100.0 * 25000.0) / 4680.0
    assert math.isclose(params.W_tnt_kg, expected_w, rel_tol=1e-3)
    assert params.reactants_rho0 == 1630.0
    assert params.charge_radius_m > 0.1
    print("[PASS] test_tnt_converter")


def test_full_pipeline_and_all_blastfoam_files() -> None:
    """在獨立暫存目錄測試完整管線，絕不覆寫正式 data/ 或 blastfoam/minyung_blast/ 資料。"""
    orig_blast_path = setting.BLASTFOAM_PATH
    orig_main_root = pipeline_main.PROJECT_ROOT

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        tmp_blast_root = tmp_root / "blastfoam"
        tmp_proj = "test_tmp_blast"
        try:
            setting.BLASTFOAM_PATH = tmp_blast_root
            pipeline_main.PROJECT_ROOT = tmp_root

            pipeline_main.main(["--project-name", tmp_proj, "--dry-run-docker"])

            case_root = tmp_blast_root / tmp_proj
            expected_files = (
                "0/U.orig",
                "0/p.orig",
                "0/T.orig",
                "0/alpha.air.orig",
                "0/alpha.C16H32O4.orig",
                "0/rho.air.orig",
                "0/rho.C16H32O4.orig",
                f"constant/triSurface/{tmp_proj}.stl",
                "constant/dynamicMeshDict",
                "constant/phaseProperties",
                "system/blockMeshDict",
                "system/surfaceFeaturesDict",
                "system/snappyHexMeshDict",
                "system/setFieldsDict",
                "system/controlDict",
                "system/decomposeParDict",
                "system/fvSchemes",
                "system/fvSolution",
                "Allrun",
                "Allclean",
            )
            for rel in expected_files:
                p = case_root / rel
                assert p.exists() and p.stat().st_size > 0, f"缺少或空檔：{rel}"

            # 檢查 Allrun / Allclean 必須為純 LF 換行（不可含 Windows CRLF \r\n）
            for sh_file in ("Allrun", "Allclean"):
                raw = (case_root / sh_file).read_bytes()
                assert b"\r" not in raw, f"{sh_file} 包含 CRLF，會導致 Linux Docker 執行報錯"

            # 檢查所有 OpenFOAM 字典大括號配對與關鍵欄位
            dict_files = [
                f for f in expected_files
                if not f.endswith(".stl") and f not in ("Allrun", "Allclean")
            ]
            for rel in dict_files:
                txt = (case_root / rel).read_text(encoding="utf-8")
                _check_balanced_braces(txt, rel)

            # 確認 0/* 邊界全部一致
            for rel in ("0/U.orig", "0/p.orig", "0/T.orig", "0/alpha.air.orig", "0/alpha.C16H32O4.orig", "0/rho.air.orig", "0/rho.C16H32O4.orig"):
                txt = (case_root / rel).read_text(encoding="utf-8")
                for patch in ("ground", "atmosphere", tmp_proj):
                    assert patch in txt, f"{rel} 缺少邊界 {patch}"

            pp_txt = (case_root / "constant/phaseProperties").read_text(encoding="utf-8")
            assert "phases (C16H32O4 air);" in pp_txt and "initiation" in pp_txt and "points" in pp_txt

            sf_txt = (case_root / "system/setFieldsDict").read_text(encoding="utf-8")
            assert "alpha.C16H32O4" in sf_txt and "sphereToCell" in sf_txt and "backup" in sf_txt

            snappy_txt = (case_root / "system/snappyHexMeshDict").read_text(encoding="utf-8")
            assert f'"{tmp_proj}.stl"' in snappy_txt and "locationInMesh" in snappy_txt

            ctrl_txt = (case_root / "system/controlDict").read_text(encoding="utf-8")
            assert "wallOverpressure" in ctrl_txt and "writeInterval   0.0005;" in ctrl_txt
            assert f"patches     ({tmp_proj});" in ctrl_txt
        finally:
            setting.BLASTFOAM_PATH = orig_blast_path
            pipeline_main.PROJECT_ROOT = orig_main_root
            setting.initDirPath("minyung_blast", "minyung_360s")

    print("[PASS] test_full_pipeline_and_all_blastfoam_files")


def test_trigger_physics_and_multimesh() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        case_dir = tmp_path / "minyung_360s"
        case_dir.mkdir()
        csv_path = case_dir / "minyung_360s_devc.csv"
        csv_path.write_text(
            "s,mol/mol\n"
            "Time,fuel_1F_A1\n"
            "0.0,0.0010\n"
            "10.0,0.0040\n"
            "20.0,0.0050\n"
            "30.0,0.0100\n"
            "40.0,0.0100\n",
            encoding="utf-8",
        )

        def make_pair(t: float) -> list[PLOT3DFrame]:
            shape = (4, 4, 4)
            f1 = PLOT3DFrame(
                time=t,
                mesh_id="M1",
                temperature=np.full(shape, 700.0),
                fuel_volume_fraction=np.zeros(shape),
                o2_volume_fraction=np.full(shape, 0.20),
                pressure=np.full(shape, -5.0),
                hrrpuv=np.zeros(shape),
                cell_volume_m3=0.125,
                origin_xyz=(0.0, 0.0, 0.0),
                spacing_xyz=(0.5, 0.5, 0.5),
            )
            f2 = PLOT3DFrame(
                time=t,
                mesh_id="M2",
                temperature=np.full(shape, 700.0),
                fuel_volume_fraction=np.zeros(shape),
                o2_volume_fraction=np.full(shape, 0.20),
                pressure=np.full(shape, 5.0),
                hrrpuv=np.zeros(shape),
                cell_volume_m3=0.125,
                origin_xyz=(2.0, 0.0, 0.0),
                spacing_xyz=(0.5, 0.5, 0.5),
            )
            f1.fuel_volume_fraction[3, 1:4, 1] = 0.01
            f2.fuel_volume_fraction[0, 1:4, 1] = 0.01
            return [f1, f2]

        hooks = ReaderHooks(read_plot3d=lambda smv, d, meta: make_pair(meta["target_time"]))
        cfg = load_config(
            overrides={
                "fds_case_dir": str(case_dir),
                "fds_chid": "minyung_360s",
                "blastfoam_data_dir": str(tmp_path / "data"),
                "min_consecutive_steps": 3,
                "min_trigger_volume_m3": 0.5,
            },
            reader_hooks=hooks,
        )

        haz_low, _ = read_devc_screening(csv_path, cfg, time_window=(10.0, 10.0))
        haz_high, _ = read_devc_screening(csv_path, cfg, time_window=(20.0, 20.0))
        assert haz_low is False and haz_high is True

        frames = make_pair(20.0)
        triggered, pairs = evaluate_multi_mesh_explosion(frames, cfg)
        assert triggered is True and len(pairs) == 2

        single_mask = frames[0].fuel_volume_fraction > 0
        res_single = integrate_combustible_mass(single_mask, frames[0], cfg)
        expected_p = 101325.0 - 5.0
        expected_mass = (0.01 * expected_p * cfg.fuel_molar_mass_kg_per_mol) / (8.314462618 * 700.0) * (3 * 0.125)
        assert math.isclose(res_single["fuel_mass_kg"], expected_mass, rel_tol=1e-4)

        out_json = main_controller(cfg, live=False)
        assert out_json is not None and out_json.exists()
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        assert payload["t_explosion"] == 40.0
        assert payload["n_cells_triggered"] == 6
        assert payload["triggered_meshes"] == ["M1", "M2"]
        assert 101000.0 < payload["p_ambient"] < 102000.0

    print("[PASS] test_trigger_physics_and_multimesh")


if __name__ == "__main__":
    test_parse_fds_minyung()
    test_validate_fds_output()
    test_tnt_converter()
    test_full_pipeline_and_all_blastfoam_files()
    test_trigger_physics_and_multimesh()
    print("=== ALL END-TO-END VERIFICATION TESTS PASSED ===")
