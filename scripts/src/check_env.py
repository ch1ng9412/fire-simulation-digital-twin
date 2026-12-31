#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""跨平台環境相依性一鍵檢查工具 (`python -m src.check_env`)。

檢查項目：
  1. Python >= 3.11 與全部必要科學運算套件（numpy / scipy / pandas / pyvista / fdsreader / ...）
  2. Docker Desktop / Engine 與 BlastFOAM 映像檔 (`blastfoam:v6.2.0`)
  3. NIST FDS 6.x (`fds_local` / `fds`) 與 Smokeview (`smokeview`)
  4. Abaqus/Explicit (`abaqus` / `ABAQUS_CMD`)（選配；若無授權可於 Stage 4 啟用 `--simulate-damage`）
"""

from __future__ import annotations

import importlib
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

from src.abaqus.run_abaqus import find_abaqus_executable
from src.blastfoam.run_docker import DEFAULT_IMAGE, check_docker_ready

REQUIRED_PYTHON_PACKAGES: tuple[tuple[str, str], ...] = (
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("pyvista", "pyvista"),
    ("trimesh", "trimesh"),
    ("meshio", "meshio"),
    ("fdsreader", "fdsreader"),
    ("jinja2", "jinja2"),
    ("yaml", "pyyaml"),
    ("molmass", "molmass"),
    ("stl", "numpy-stl"),
    ("pytest", "pytest"),
)

COMMON_FDS_PATHS = (
    # Windows NIST FDS 6 default install
    Path(r"C:\Program Files\firemodels\FDS6\bin\fds_local.bat"),
    Path(r"C:\Program Files\firemodels\FDS6\bin\fds.exe"),
    # Linux / macOS common installs
    Path("/usr/local/bin/fds"),
    Path("/opt/fds/FDS6/bin/fds"),
    Path("/Applications/FDS/FDS6/bin/fds"),
)

COMMON_SMV_PATHS = (
    Path(r"C:\Program Files\firemodels\SMV6\smokeview.exe"),
    Path("/usr/local/bin/smokeview"),
    Path("/Applications/FDS/SMV6/bin/smokeview"),
)


def find_fds_executable() -> Optional[str]:
    env_cmd = os.environ.get("FDS_CMD")
    if env_cmd:
        if Path(env_cmd).exists():
            return env_cmd
        found = shutil.which(env_cmd)
        if found:
            return found
    for name in ("fds_local.bat", "fds_local", "fds"):
        found = shutil.which(name)
        if found:
            return found
    for p in COMMON_FDS_PATHS:
        if p.exists():
            return str(p)
    return None


def find_smokeview_executable() -> Optional[str]:
    found = shutil.which("smokeview")
    if found:
        return found
    for p in COMMON_SMV_PATHS:
        if p.exists():
            return str(p)
    return None


def main() -> int:
    print("=" * 72)
    print(f"Fire Simulation Digital Twin — 環境就緒檢核 ({platform.system()} {platform.release()})")
    print("=" * 72)

    all_required_ok = True

    # 1. Python version
    py_ok = sys.version_info >= (3, 11)
    status = "OK" if py_ok else "FAIL"
    print(f"[{status:4s}] Python 版本       : {sys.version.split()[0]} (需求 >= 3.11)")
    if not py_ok:
        all_required_ok = False

    # 2. Python dependencies
    missing_pkgs: list[str] = []
    for mod_name, pip_name in REQUIRED_PYTHON_PACKAGES:
        try:
            importlib.import_module(mod_name)
        except Exception:
            missing_pkgs.append(pip_name)
    if not missing_pkgs:
        print(f"[OK  ] Python 套件       : 全部 {len(REQUIRED_PYTHON_PACKAGES)} 項套件已就緒")
    else:
        all_required_ok = False
        print(f"[FAIL] Python 套件       : 缺少 {', '.join(missing_pkgs)}")
        print("       -> 請執行: uv sync  或  pip install -r requirements.txt")

    # 3. Docker & BlastFOAM image
    image = os.environ.get("BLASTFOAM_IMAGE", DEFAULT_IMAGE)
    docker_ok, docker_msg = check_docker_ready(image)
    if docker_ok:
        print(f"[OK  ] BlastFOAM Docker  : 映像檔 '{image}' 已就緒")
    else:
        all_required_ok = False
        print(f"[WARN] BlastFOAM Docker  : {docker_msg}")
        print(f"       -> 請於專案根目錄執行: docker build --target blastfoam -t {image} .")

    # 4. NIST FDS & Smokeview
    fds_exe = find_fds_executable()
    if fds_exe:
        print(f"[OK  ] NIST FDS 6.x      : {fds_exe}")
    else:
        all_required_ok = False
        print("[WARN] NIST FDS 6.x      : 系統找不到 fds / fds_local（可設 FDS_CMD 環境變數）")
        print("       -> 下載安裝: https://pages.nist.gov/fds-smv/downloads.html")

    smv_exe = find_smokeview_executable()
    if smv_exe:
        print(f"[OK  ] Smokeview 6       : {smv_exe}")
    else:
        print("[OPT ] Smokeview 6       : 未偵測到（僅 3D 火煙視覺化擷圖需要）")

    # 5. Abaqus/Explicit (optional due to proprietary license)
    abq_exe = find_abaqus_executable()
    if abq_exe:
        print(f"[OK  ] Abaqus/Explicit   : {abq_exe}")
    else:
        print("[OPT ] Abaqus/Explicit   : 未偵測到（可下載免費 Learning Edition 2026，或於 Stage 4 加 --simulate-damage）")

    print("=" * 72)
    if all_required_ok:
        print("結論：核心環境皆已就緒，可直接依 README.md 重現完整多物理耦合流程！")
        return 0
    print("結論：尚有部分核心元件未就緒，請依上方提示完成安裝後再執行。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
