#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Docker 容器執行封裝：在 Windows / Linux 上透過 `blastfoam` 映像檔自動執行 BlastFOAM 案例。"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path
from typing import Optional

DEFAULT_IMAGE = "blastfoam:v6.2.0"


def check_docker_ready(image: str = DEFAULT_IMAGE) -> tuple[bool, str]:
    """檢查本機是否已安裝 Docker、Daemon 是否運作以及目標映像檔是否已建置。"""
    if shutil.which("docker") is None:
        return False, "系統 PATH 中找不到 docker 指令，請先安裝 Docker Desktop。"

    info = subprocess.run(["docker", "info"], capture_output=True, text=True)
    if info.returncode != 0:
        return False, f"Docker Daemon 尚未啟動或無法連線：{info.stderr.strip()}"

    inspect = subprocess.run(["docker", "image", "inspect", image], capture_output=True, text=True)
    if inspect.returncode != 0:
        return (
            False,
            f"找不到 Docker 映像檔 '{image}'，請先於專案根目錄執行："
            f" docker build --target blastfoam -t {image} .",
        )
    return True, "OK"


def build_docker_run_command(
    case_dir: Path | str,
    *,
    image: str = DEFAULT_IMAGE,
    script_cmd: str = "chmod +x Allrun Allclean && ./Allrun",
) -> list[str]:
    resolved = Path(case_dir).resolve()
    mount_spec = f"{resolved}:/case"
    return [
        "docker",
        "run",
        "--rm",
        "-v",
        mount_spec,
        "-w",
        "/case",
        image,
        "/openfoam/bash",
        "-lc",
        script_cmd,
    ]


def run_blastfoam_case(
    case_dir: Path | str,
    *,
    image: str = DEFAULT_IMAGE,
    clean_first: bool = False,
    dry_run: bool = False,
) -> int:
    """在 Docker 容器內掛載案例目錄並執行 `./Allrun`。"""
    case_path = Path(case_dir).resolve()
    if not (case_path / "Allrun").exists():
        raise FileNotFoundError(f"案例目錄缺少 Allrun 腳本：{case_path / 'Allrun'}")

    script_cmd = (
        "chmod +x Allrun Allclean && ./Allclean && ./Allrun"
        if clean_first
        else "chmod +x Allrun Allclean && ./Allrun"
    )
    cmd = build_docker_run_command(case_path, image=image, script_cmd=script_cmd)

    if dry_run:
        print("[DRY-RUN] 預計執行指令：")
        print("  " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
        return 0

    ok, msg = check_docker_ready(image)
    if not ok:
        raise RuntimeError(msg)

    print(f"> 啟動 BlastFOAM 容器 ({image}) 執行案例：{case_path}")
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"BlastFOAM 容器執行失敗，結束碼：{proc.returncode}")
    print("> BlastFOAM 模擬完成！")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="透過 Docker 執行 BlastFOAM 案例")
    parser.add_argument("--case-dir", type=str, required=True, help="BlastFOAM 案例目錄路徑")
    parser.add_argument("--image", type=str, default=DEFAULT_IMAGE, help="Docker 映像檔名稱")
    parser.add_argument("--clean", action="store_true", help="執行前先執行 ./Allclean")
    parser.add_argument("--dry-run", action="store_true", help="僅顯示指令，不實際執行")
    args = parser.parse_args()

    run_blastfoam_case(args.case_dir, image=args.image, clean_first=args.clean, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
