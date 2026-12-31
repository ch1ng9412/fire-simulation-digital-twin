#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Abaqus/Explicit CLI 執行與 `.odb` 後處理自動呼叫封裝模組。

功能：
  1. 自動偵測本機 Abaqus 指令（支援 PATH 與常見 Windows `C:\\SIMULIA\\Commands` 路徑）。
  2. 封裝 `abaqus job=... input=... cpus=... double=both interactive` 送交求解並檢查 `.sta` 完成狀態。
  3. 封裝 `abaqus python export_odb_damaged_stl.py ...` 無頭模式擷取破壞單元與匯出變形 STL。
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

COMMON_ABAQUS_PATHS = (
    # Windows (Program Files & C:\SIMULIA)
    Path(r"C:\Program Files\SIMULIA\Commands\abaqus.bat"),
    Path(r"C:\Program Files\SIMULIA\Commands\abq2026le.bat"),
    Path(r"C:\Program Files\SIMULIA\Commands\abq2026.bat"),
    Path(r"C:\Program Files\SIMULIA\Commands\abq2025le.bat"),
    Path(r"C:\Program Files\SIMULIA\Commands\abq2025.bat"),
    Path(r"C:\SIMULIA\Commands\abaqus.bat"),
    Path(r"C:\SIMULIA\Commands\abq2026le.bat"),
    Path(r"C:\SIMULIA\Commands\abq2024.bat"),
    Path(r"C:\SIMULIA\Commands\abq2023.bat"),
    Path(r"C:\SIMULIA\Commands\abq2022.bat"),
    # Linux / HPC common locations
    Path("/usr/local/bin/abaqus"),
    Path("/opt/SIMULIA/Commands/abaqus"),
    Path("/var/DassaultSystemes/SIMULIA/Commands/abaqus"),
)

EXPORT_SCRIPT_PATH = Path(__file__).parent / "export_odb_damaged_stl.py"
METRICS_SCRIPT_PATH = Path(__file__).parent / "extract_odb_metrics.py"


@dataclass
class AbaqusRunResult:
    job_name: str
    work_dir: Path
    odb_path: Path
    sta_path: Path
    completed: bool
    command: list[str]


def find_abaqus_executable(preferred: str = "abaqus") -> Optional[str]:
    """尋找可用的 Abaqus 執行檔路徑（優先檢查 ABAQUS_CMD 環境變數、系統 PATH，再掃描常見安裝目錄）。"""
    env_cmd = os.environ.get("ABAQUS_CMD")
    if env_cmd:
        p = Path(env_cmd)
        if p.exists():
            return str(p)
        found_env = shutil.which(env_cmd)
        if found_env:
            return found_env
    found = shutil.which(preferred)
    if found:
        return found
    for candidate in COMMON_ABAQUS_PATHS:
        if candidate.exists():
            return str(candidate)
    return None


def check_abaqus_ready(preferred: str = "abaqus") -> tuple[bool, str]:
    exe = find_abaqus_executable(preferred)
    if exe is None:
        return (
            False,
            f"系統中找不到 '{preferred}' 指令（已搜尋 ABAQUS_CMD、PATH 與常見 SIMULIA 安裝目錄）。"
            "請先安裝 Abaqus（或設定 ABAQUS_CMD 環境變數），或於 Stage 4 使用 --simulate-damage 降級模式。",
        )
    return True, exe


def _is_ascii_path(path: Path) -> bool:
    s = str(path)
    if " " in s:
        return False
    try:
        s.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def _build_ascii_safe_env(work_dir: Path) -> tuple[dict[str, str], Path]:
    """為 Abaqus 建立純 ASCII 暫存目錄並覆寫 TEMP/TMP，避免非 ASCII 使用者路徑導致 Abaqus 報錯。"""
    custom_scratch = os.environ.get("ABAQUS_SCRATCH_DIR")
    if custom_scratch:
        scratch_dir = Path(custom_scratch)
    elif _is_ascii_path(work_dir):
        scratch_dir = work_dir / "_abaqus_scratch"
    elif platform.system() == "Windows":
        scratch_dir = Path("C:/Temp/abaqus_scratch")
    else:
        scratch_dir = Path("/tmp/abaqus_scratch")
    scratch_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["TEMP"] = str(scratch_dir)
    env["TMP"] = str(scratch_dir)
    env["TMPDIR"] = str(scratch_dir)
    return env, scratch_dir


def build_abaqus_job_command(
    job_inp_path: Path | str,
    *,
    job_name: Optional[str] = None,
    cpus: int = 4,
    double_precision: bool = True,
    abaqus_cmd: str = "abaqus",
    scratch_dir: Optional[Path | str] = None,
) -> list[str]:
    inp = Path(job_inp_path).resolve()
    jname = job_name or inp.stem
    cmd = [
        abaqus_cmd,
        f"job={jname}",
        f"input={inp.name}",
        f"cpus={int(cpus)}",
        "ask_delete=OFF",
        "interactive",
    ]
    if scratch_dir is not None:
        cmd.append(f"scratch={Path(scratch_dir).resolve()}")
    if double_precision:
        cmd.append("double=both")
    return cmd


def build_odb_export_command(
    odb_path: Path | str,
    output_stl_path: Path | str,
    output_summary_json: Path | str,
    *,
    step_name: str = "BLAST_IMPACT",
    status_threshold: float = 0.5,
    deformation_scale: float = 1.0,
    abaqus_cmd: str = "abaqus",
) -> list[str]:
    return [
        abaqus_cmd,
        "python",
        str(EXPORT_SCRIPT_PATH.resolve()),
        "--odb",
        str(Path(odb_path).resolve()),
        "--out-stl",
        str(Path(output_stl_path).resolve()),
        "--out-json",
        str(Path(output_summary_json).resolve()),
        "--step",
        step_name,
        "--status-threshold",
        str(status_threshold),
        "--scale",
        str(deformation_scale),
    ]


def _check_sta_completed(sta_path: Path) -> bool:
    if not sta_path.exists():
        return False
    text = sta_path.read_text(encoding="utf-8", errors="ignore").upper()
    return "THE ANALYSIS HAS COMPLETED SUCCESSFULLY" in text


def run_abaqus_job(
    job_inp_path: Path | str,
    *,
    job_name: Optional[str] = None,
    cpus: int = 4,
    double_precision: bool = True,
    abaqus_cmd: str = "abaqus",
    dry_run: bool = False,
) -> AbaqusRunResult:
    """透過 CLI 送交 Abaqus/Explicit 求解並驗證 `.sta` 收斂紀錄。"""
    inp = Path(job_inp_path).resolve()
    if not inp.exists():
        raise FileNotFoundError(f"找不到 Abaqus 主控檔：{inp}")

    work_dir = inp.parent
    jname = job_name or inp.stem
    odb_path = work_dir / f"{jname}.odb"
    sta_path = work_dir / f"{jname}.sta"

    exe = find_abaqus_executable(abaqus_cmd) or abaqus_cmd
    env, scratch_dir = _build_ascii_safe_env(work_dir)
    cmd = build_abaqus_job_command(
        inp,
        job_name=jname,
        cpus=cpus,
        double_precision=double_precision,
        abaqus_cmd=exe,
        scratch_dir=scratch_dir,
    )

    if dry_run:
        print("[DRY-RUN] Abaqus 求解指令：")
        print(f"  cd {work_dir}")
        print("  " + " ".join(cmd))
        return AbaqusRunResult(
            job_name=jname,
            work_dir=work_dir,
            odb_path=odb_path,
            sta_path=sta_path,
            completed=False,
            command=cmd,
        )

    ok, msg = check_abaqus_ready(abaqus_cmd)
    if not ok:
        raise RuntimeError(msg)

    print(f"> 啟動 Abaqus/Explicit 求解 ({jname}, cpus={cpus})...")
    proc = subprocess.run(cmd, cwd=str(work_dir), env=env)
    completed = proc.returncode == 0 and _check_sta_completed(sta_path)
    if not completed:
        raise RuntimeError(
            f"Abaqus 求解未正常完成 (returncode={proc.returncode})，請檢查 {sta_path} 與 {work_dir / (jname + '.msg')}"
        )

    print(f"> Abaqus 求解完成！輸出資料庫：{odb_path}")
    return AbaqusRunResult(
        job_name=jname,
        work_dir=work_dir,
        odb_path=odb_path,
        sta_path=sta_path,
        completed=True,
        command=cmd,
    )


def run_abaqus_odb_export(
    odb_path: Path | str,
    output_stl_path: Path | str,
    output_summary_json: Path | str,
    *,
    step_name: str = "BLAST_IMPACT",
    status_threshold: float = 0.5,
    deformation_scale: float = 1.0,
    abaqus_cmd: str = "abaqus",
    dry_run: bool = False,
) -> list[str]:
    """透過 `abaqus python` 無頭模式執行 ODB 後處理，輸出破壞後 STL 與失效單元摘要。"""
    exe = find_abaqus_executable(abaqus_cmd) or abaqus_cmd
    cmd = build_odb_export_command(
        odb_path,
        output_stl_path,
        output_summary_json,
        step_name=step_name,
        status_threshold=status_threshold,
        deformation_scale=deformation_scale,
        abaqus_cmd=exe,
    )
    if dry_run:
        print("[DRY-RUN] Abaqus ODB 匯出 STL 指令：")
        print("  " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
        return cmd

    ok, msg = check_abaqus_ready(abaqus_cmd)
    if not ok:
        raise RuntimeError(msg)

    odb = Path(odb_path).resolve()
    if not odb.exists():
        raise FileNotFoundError(f"找不到 Abaqus .odb 檔案：{odb}")

    env, _ = _build_ascii_safe_env(odb.parent)
    proc = subprocess.run(cmd, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"Abaqus ODB 後處理匯出失敗，結束碼：{proc.returncode}")
    print(f"> 已完成 Abaqus ODB 匯出：{output_stl_path} & {output_summary_json}")
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description="Abaqus/Explicit CLI 求解與 ODB 破壞 STL 匯出工具")
    parser.add_argument("--job-inp", type=str, required=True, help="Abaqus 主控 .inp 路徑")
    parser.add_argument("--cpus", type=int, default=4, help="平行核心數")
    parser.add_argument("--step", type=str, default="BLAST_IMPACT", help="Abaqus 分析步名稱")
    parser.add_argument("--status-threshold", type=float, default=0.5, help="STATUS <= 門檻視為破壞刪除")
    parser.add_argument("--abaqus-cmd", type=str, default="abaqus", help="Abaqus 指令名稱")
    parser.add_argument("--dry-run", action="store_true", help="僅印出指令，不實際執行 Abaqus")
    args = parser.parse_args()

    res = run_abaqus_job(
        args.job_inp,
        cpus=args.cpus,
        abaqus_cmd=args.abaqus_cmd,
        dry_run=args.dry_run,
    )
    out_stl = res.work_dir / "damaged_structure.stl"
    out_json = res.work_dir / "damage_summary.json"
    run_abaqus_odb_export(
        res.odb_path,
        out_stl,
        out_json,
        step_name=args.step,
        status_threshold=args.status_threshold,
        abaqus_cmd=args.abaqus_cmd,
        dry_run=args.dry_run,
    )
    if not args.dry_run and METRICS_SCRIPT_PATH.exists() and res.odb_path.exists():
        exe = find_abaqus_executable(args.abaqus_cmd) or args.abaqus_cmd
        env, _ = _build_ascii_safe_env(res.work_dir)
        metrics_json = res.work_dir / "odb_component_metrics.json"
        m_proc = subprocess.run(
            [
                exe,
                "python",
                str(METRICS_SCRIPT_PATH.resolve()),
                str(res.odb_path.resolve()),
                str(metrics_json.resolve()),
                args.step,
            ],
            env=env,
            check=False,
        )
        if m_proc.returncode != 0:
            print(f"[WARN] ODB 構件指標萃取失敗 (returncode={m_proc.returncode})：{metrics_json}")


if __name__ == "__main__":
    main()
