"""Stage 4（Abaqus CLI 執行器、ODB 腳本語法、破壞 STL 體素化與 FDS 閉環回饋）測試。"""

from __future__ import annotations

import ast
import json
import tempfile
from pathlib import Path

import trimesh

from src.abaqus import build_abaqus_job_command, build_odb_export_command, run_abaqus_job
from src.config.setting import PROJECT_ROOT
from src.coupling import (
    bboxes_to_fds_holes,
    generate_fds_restart_case,
    voxelize_stl_to_fds_obst,
)


def test_abaqus_cli_builders_and_odb_script_syntax() -> None:
    export_script = PROJECT_ROOT / "scripts" / "src" / "abaqus" / "export_odb_damaged_stl.py"
    src = export_script.read_text(encoding="utf-8")
    # 確認語法合法且不含 f-string，以同時兼容 Abaqus 2020-2023 (Py2.7) 與 2024+ (Py3)
    tree = ast.parse(src)
    for node in ast.walk(tree):
        assert not isinstance(node, ast.JoinedStr), "export_odb_damaged_stl.py 不應使用 f-string 以相容 Abaqus Py2.7"

    with tempfile.TemporaryDirectory() as tmp:
        inp = Path(tmp) / "job.inp"
        inp.write_text("*HEADING\n", encoding="utf-8")
        cmd = build_abaqus_job_command(inp, cpus=4, double_precision=True)
        assert "cpus=4" in cmd and "double=both" in cmd and "interactive" in cmd
        res = run_abaqus_job(inp, cpus=4, dry_run=True)
        assert res.job_name == "job"

        odb_cmd = build_odb_export_command(Path(tmp) / "job.odb", Path(tmp) / "d.stl", Path(tmp) / "d.json")
        assert "python" in odb_cmd and "--odb" in odb_cmd
    print("[PASS] test_abaqus_cli_builders_and_odb_script_syntax")


def test_hole_merging_and_stl_voxelization() -> None:
    # 兩塊相鄰 1m x 1m 樓板殼單元應自動合併成單一 2m x 1m &HOLE（並於 Z 軸雙側增厚 ±0.25m）
    holes = bboxes_to_fds_holes(
        [
            [260.0, 261.0, 172.0, 173.0, 2.8, 2.8],
            [261.0, 262.0, 172.0, 173.0, 2.8, 2.8],
        ],
        wall_pad_m=0.25,
    )
    assert len(holes) == 1
    assert holes[0] == (260.0, 262.0, 172.0, 173.0, 2.55, 3.05)

    with tempfile.TemporaryDirectory() as tmp:
        stl_path = Path(tmp) / "debris.stl"
        box = trimesh.creation.box(extents=[2.0, 1.0, 1.0])
        box.apply_translation([260.0, 172.0, 0.5])
        box.export(str(stl_path))

        obsts = voxelize_stl_to_fds_obst(stl_path, voxel_size_m=1.0)
        assert len(obsts) >= 1

        # 驗證與既有 &OBST (如 C40P_Storage_Zone, Z=0~0.8→吸附 0~1) 重疊的體素會被自動排除，避免 FDS ERROR(615)
        existing_low = [((256.0, 264.0, 170.0, 174.0, 0.0, 0.8), "C40P_Decomposition")]
        filtered_low = voxelize_stl_to_fds_obst(stl_path, voxel_size_m=1.0, existing_obsts=existing_low)
        assert all(b[4] >= 1.0 for b in filtered_low)

        existing_full = [((256.0, 264.0, 170.0, 174.0, 0.0, 2.0), "FullBlock")]
        filtered_full = voxelize_stl_to_fds_obst(stl_path, voxel_size_m=1.0, existing_obsts=existing_full)
        assert len(filtered_full) == 0
    print("[PASS] test_hole_merging_and_stl_voxelization")


def test_generate_fds_timed_breach_case() -> None:
    base_fds = PROJECT_ROOT / "fds" / "minyung_c40p_cloud" / "minyung_c40p_cloud.fds"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        dmg_json = tmp_path / "damage_summary.json"
        dmg_json.write_text(
            json.dumps(
                {
                    "total_elements": 100,
                    "deleted_elements": 2,
                    "damage_ratio_pct": 2.0,
                    "deleted_element_bboxes": [
                        [260.0, 261.0, 172.0, 173.0, 2.8, 2.8],
                        [261.0, 262.0, 172.0, 173.0, 2.8, 2.8],
                    ],
                }
            ),
            encoding="utf-8",
        )
        res = generate_fds_restart_case(
            base_fds_path=base_fds,
            damage_summary_json=dmg_json,
            output_dir=tmp_path / "post_blast",
            mode="timed_breach",
            t_explosion_s=70.03,
            restart_t_end_s=180.0,
        )
        assert res.restart_fds_path.exists()
        assert res.n_holes_added == 1
        txt = res.restart_fds_path.read_text(encoding="utf-8")
        assert "Blast_Time_Trigger" in txt and "SETPOINT=70.03" in txt
        assert "DEVC_ID='Blast_Time_Trigger'" in txt
        assert "CHID='minyung_c40p_cloud_post_blast'" in txt
    print("[PASS] test_generate_fds_timed_breach_case")
