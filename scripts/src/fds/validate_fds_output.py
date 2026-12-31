#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FDS 輸出完整性與物理合理性驗證工具。

檢查項目：
  1. `.smv` 檔存在，並確認 GRID 數量與 PLOT3D 5 大物理量宣告完整。
  2. `_devc.csv` 檔存在，確認時間軸、可燃氣體 (fuel_*)、氧氣 (o2_*)、
     溫度 (temp_*)、壓力 (pres_*) 欄位與數值極值，並評估是否接近 LEL。
  3. PLOT3D 二進位輸出檔 (`*.q`) 與重啟檔 (`*.restart`) 存在與非空。
  4. 若已安裝 `fdsreader`，可額外抽檢實際 PLOT3D 數值形狀與 NaN 檢查。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd


REQUIRED_PLOT3D_KEYWORDS = (
    "TEMPERATURE",
    "OXYGEN",
    "VOLUME FRACTION",
    "PRESSURE",
    "HRRPUV",
)


@dataclass
class FDSValidationReport:
    case_dir: str
    chid: str
    is_valid: bool
    smv_exists: bool
    devc_exists: bool
    mesh_count_in_smv: int
    plot3d_quantities: list[str] = field(default_factory=list)
    plot3d_file_count: int = 0
    restart_file_count: int = 0
    sim_time_range_s: tuple[float, float] = (0.0, 0.0)
    devc_row_count: int = 0
    max_fuel_vol_pct: Optional[float] = None
    min_o2_vol_pct: Optional[float] = None
    max_temp_c: Optional[float] = None
    pressure_range_pa: Optional[tuple[float, float]] = None
    pl3d_time_steps: Optional[int] = None
    pl3d_max_fuel_vol_pct: Optional[float] = None
    pl3d_min_o2_vol_pct: Optional[float] = None
    pl3d_max_temp_c: Optional[float] = None
    pl3d_pressure_range_pa: Optional[tuple[float, float]] = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _locate_output_dir(case_dir: Path, chid: str) -> Path:
    for candidate in (case_dir, case_dir / "output"):
        if (candidate / f"{chid}.smv").exists() or (candidate / f"{chid}_devc.csv").exists():
            return candidate
    return case_dir


def _parse_smv_summary(smv_path: Path) -> tuple[int, list[str]]:
    """從 `.smv` 文字檔解析 mesh (NMESHES / GRID) 數與 PLOT3D 宣告的物理量名稱。"""
    text = smv_path.read_text(encoding="utf-8", errors="ignore")
    lines = [line.strip() for line in text.splitlines()]

    nmeshes_declared = 0
    grid_count = 0
    pl3d_quantities: list[str] = []

    i = 0
    while i < len(lines):
        line = lines[i]
        if line == "NMESHES" and i + 1 < len(lines):
            try:
                nmeshes_declared = int(lines[i + 1])
            except ValueError:
                pass
        elif line == "GRID" or line.startswith("GRID "):
            grid_count += 1
        elif line.startswith("PL3D"):
            # FDS .smv 中 PL3D 區塊格式：PL3D <time> <mesh> 下一行為檔名，接著 5 組「量測名 / 縮寫 / 單位」
            if not pl3d_quantities and i + 16 < len(lines):
                for k in range(5):
                    q_line = lines[i + 2 + k * 3]
                    if q_line:
                        pl3d_quantities.append(q_line)
        i += 1

    mesh_count = nmeshes_declared if nmeshes_declared > 0 else grid_count
    return mesh_count, pl3d_quantities


def validate_fds_output(
    case_dir: Path | str,
    chid: str = "minyung_360s",
    *,
    lel_vol_pct: float = 0.6,
    deep_check_plot3d: bool = False,
) -> FDSValidationReport:
    """驗證 FDS 模擬輸出是否完備，可供 `trigger.py` 與後續耦合流程使用。"""
    case_path = Path(case_dir).resolve()
    out_dir = _locate_output_dir(case_path, chid)

    smv_path = out_dir / f"{chid}.smv"
    devc_path = out_dir / f"{chid}_devc.csv"

    errors: list[str] = []
    warnings: list[str] = []

    smv_exists = smv_path.exists()
    devc_exists = devc_path.exists()

    mesh_count = 0
    pl3d_quantities: list[str] = []
    if not smv_exists:
        errors.append(f"缺少 .smv 檔：{smv_path}")
    else:
        mesh_count, pl3d_quantities = _parse_smv_summary(smv_path)
        if mesh_count == 0:
            errors.append(f".smv 中未偵測到任何 GRID 定義：{smv_path}")
        if not pl3d_quantities:
            warnings.append("在 .smv 中尚未偵測到任何 PL3D 輸出紀錄（可能尚未到達第一個 DT_PL3D 時間步）。")
        else:
            joined_q = " | ".join(pl3d_quantities).upper()
            for kw in REQUIRED_PLOT3D_KEYWORDS:
                if kw not in joined_q:
                    errors.append(f"PLOT3D 缺少必要物理量 '{kw}'，目前僅包含：{pl3d_quantities}")

    q_files = [p for p in out_dir.glob(f"{chid}*.q") if p.stat().st_size > 0]
    restart_files = [p for p in out_dir.glob(f"{chid}*.restart") if p.stat().st_size > 0]
    if not q_files:
        errors.append(f"在 {out_dir} 找不到任何非空的 PLOT3D (*.q) 輸出檔。")
    if not restart_files:
        warnings.append(f"在 {out_dir} 尚無 .restart 檔（後續結構破壞回饋重啟 FDS 時將需要）。")

    sim_time_range = (0.0, 0.0)
    devc_rows = 0
    max_fuel_vol_pct: Optional[float] = None
    min_o2_vol_pct: Optional[float] = None
    max_temp_c: Optional[float] = None
    pressure_range_pa: Optional[tuple[float, float]] = None

    if not devc_exists:
        errors.append(f"缺少監測輸出檔：{devc_path}")
    else:
        try:
            df = pd.read_csv(devc_path, header=1)
            time_col = df.columns[0]
            df = df.rename(columns={time_col: "Time"})
            devc_rows = len(df)
            if devc_rows == 0:
                errors.append("_devc.csv 沒有任何資料列。")
            else:
                sim_time_range = (float(df["Time"].min()), float(df["Time"].max()))
                fuel_cols = [c for c in df.columns if c.lower().startswith("fuel_")]
                o2_cols = [c for c in df.columns if c.lower().startswith("o2_")]
                temp_cols = [c for c in df.columns if c.lower().startswith("temp_")]
                pres_cols = [c for c in df.columns if c.lower().startswith("pres_")]

                if not fuel_cols:
                    errors.append("_devc.csv 缺少 fuel_* 可燃氣體監測欄位。")
                else:
                    # FDS VOLUME FRACTION 輸出為無因次 (0~1)，乘 100 換算為 vol%
                    max_fuel_vol_pct = float(df[fuel_cols].max().max() * 100.0)
                    if max_fuel_vol_pct < lel_vol_pct * 0.8:
                        warnings.append(
                            f"最高可燃氣體濃度僅 {max_fuel_vol_pct:.4f} vol%，尚未達快篩門檻 "
                            f"{lel_vol_pct * 0.8:.3f} vol%（LEL={lel_vol_pct}%）；"
                            "若為正式模擬，需檢視燃燒設定 (IDEAL/通風/燃料釋放率) 是否導致氣體未累積。"
                        )

                if o2_cols:
                    min_o2_vol_pct = float(df[o2_cols].min().min() * 100.0)
                else:
                    warnings.append("_devc.csv 未包含 o2_* 監測點（仍會由 PLOT3D 3D 場判定氧氣濃度）。")

                if temp_cols:
                    max_temp_c = float(df[temp_cols].max().max())

                if pres_cols:
                    p_min = float(df[pres_cols].min().min())
                    p_max = float(df[pres_cols].max().max())
                    pressure_range_pa = (p_min, p_max)
        except Exception as exc:
            errors.append(f"讀取 _devc.csv 失敗：{exc}")

    pl3d_time_steps: Optional[int] = None
    pl3d_max_fuel_vol_pct: Optional[float] = None
    pl3d_min_o2_vol_pct: Optional[float] = None
    pl3d_max_temp_c: Optional[float] = None
    pl3d_pressure_range_pa: Optional[tuple[float, float]] = None

    if deep_check_plot3d and smv_exists and q_files:
        try:
            from .fdsreader_compat import open_fdsreader_simulation

            sim = open_fdsreader_simulation(out_dir)
            if len(sim.meshes) == 0:
                errors.append("fdsreader 讀取到的 mesh 數為 0。")
            elif len(sim.data_3d) < 5:
                errors.append(
                    f"fdsreader 僅讀取到 {len(sim.data_3d)} 個 PLOT3D 物理量（預期至少 5 個）。"
                )
            else:
                pl3d_time_steps = int(sim.data_3d[0].n_t)
                for pl3d in sim.data_3d:
                    q_name = str(pl3d.quantity.name).upper()
                    g_min = float("inf")
                    g_max = float("-inf")
                    for mesh in sim.meshes:
                        arr = np.asarray(pl3d[mesh].data, dtype=np.float64)
                        if np.isnan(arr).any():
                            errors.append(f"PLOT3D ({q_name}, mesh={mesh.id}) 偵測到 NaN 數值。")
                        g_min = min(g_min, float(np.nanmin(arr)))
                        g_max = max(g_max, float(np.nanmax(arr)))

                    if "TEMPERATURE" in q_name:
                        pl3d_max_temp_c = g_max
                    elif "OXYGEN" in q_name:
                        pl3d_min_o2_vol_pct = g_min * 100.0
                    elif "VOLUME FRACTION" in q_name:
                        pl3d_max_fuel_vol_pct = g_max * 100.0
                    elif "PRESSURE" in q_name:
                        pl3d_pressure_range_pa = (g_min, g_max)

                if pl3d_max_fuel_vol_pct is not None and pl3d_max_fuel_vol_pct < lel_vol_pct:
                    warnings.append(
                        f"3D PLOT3D 全場最高可燃氣體濃度僅 {pl3d_max_fuel_vol_pct:.4f} vol%，"
                        f"低於 LEL ({lel_vol_pct} vol%)，無法自然觸發爆炸門檻。"
                    )
        except ImportError:
            warnings.append("未安裝 fdsreader，略過 PLOT3D 二進位深度數值檢查。")
        except Exception as exc:
            errors.append(f"fdsreader 深度檢查失敗：{exc}")

    report = FDSValidationReport(
        case_dir=str(out_dir),
        chid=chid,
        is_valid=len(errors) == 0,
        smv_exists=smv_exists,
        devc_exists=devc_exists,
        mesh_count_in_smv=mesh_count,
        plot3d_quantities=pl3d_quantities,
        plot3d_file_count=len(q_files),
        restart_file_count=len(restart_files),
        sim_time_range_s=sim_time_range,
        devc_row_count=devc_rows,
        max_fuel_vol_pct=max_fuel_vol_pct,
        min_o2_vol_pct=min_o2_vol_pct,
        max_temp_c=max_temp_c,
        pressure_range_pa=pressure_range_pa,
        pl3d_time_steps=pl3d_time_steps,
        pl3d_max_fuel_vol_pct=pl3d_max_fuel_vol_pct,
        pl3d_min_o2_vol_pct=pl3d_min_o2_vol_pct,
        pl3d_max_temp_c=pl3d_max_temp_c,
        pl3d_pressure_range_pa=pl3d_pressure_range_pa,
        errors=errors,
        warnings=warnings,
    )
    return report


def print_validation_report(report: FDSValidationReport) -> None:
    status = "PASS" if report.is_valid else "FAIL"
    print(f"=== FDS 輸出驗證結果 [{status}] ===")
    print(f"  目錄       : {report.case_dir}")
    print(f"  CHID       : {report.chid}")
    print(f"  Mesh 數    : {report.mesh_count_in_smv}")
    print(f"  時間區間   : {report.sim_time_range_s[0]:.1f} s ~ {report.sim_time_range_s[1]:.1f} s ({report.devc_row_count} 筆)")
    print(f"  PLOT3D 檔  : {report.plot3d_file_count} 個 | 變數: {report.plot3d_quantities}")
    print(f"  Restart 檔 : {report.restart_file_count} 個")
    if report.max_fuel_vol_pct is not None:
        print(f"  最高燃料濃度: {report.max_fuel_vol_pct:.4f} vol%")
    if report.min_o2_vol_pct is not None:
        print(f"  最低氧氣濃度: {report.min_o2_vol_pct:.2f} vol%")
    if report.max_temp_c is not None:
        print(f"  最高測點溫度: {report.max_temp_c:.1f} °C")
    if report.pressure_range_pa is not None:
        print(f"  壓力擾動範圍: {report.pressure_range_pa[0]:.1f} ~ {report.pressure_range_pa[1]:.1f} Pa")
    if report.pl3d_time_steps is not None:
        print(f"  --- 3D PLOT3D 全場深度檢查 ({report.pl3d_time_steps} 個時間步) ---")
        if report.pl3d_max_fuel_vol_pct is not None:
            print(f"  3D 最高燃料濃度: {report.pl3d_max_fuel_vol_pct:.4f} vol%")
        if report.pl3d_min_o2_vol_pct is not None:
            print(f"  3D 最低氧氣濃度: {report.pl3d_min_o2_vol_pct:.2f} vol%")
        if report.pl3d_max_temp_c is not None:
            print(f"  3D 最高空間溫度: {report.pl3d_max_temp_c:.1f} °C")
        if report.pl3d_pressure_range_pa is not None:
            print(f"  3D 壓力擾動範圍: {report.pl3d_pressure_range_pa[0]:.1f} ~ {report.pl3d_pressure_range_pa[1]:.1f} Pa")
    for w in report.warnings:
        print(f"  [WARN]  {w}")
    for e in report.errors:
        print(f"  [ERROR] {e}")


def main() -> None:
    parser = argparse.ArgumentParser(description="驗證 FDS 模擬輸出檔案完整性")
    parser.add_argument("--case-dir", type=str, required=True, help="FDS 案例目錄")
    parser.add_argument("--chid", type=str, default="minyung_360s", help="FDS CHID")
    parser.add_argument("--lel", type=float, default=0.6, help="燃料爆炸下限 LEL (vol%)")
    parser.add_argument("--deep", action="store_true", help="以 fdsreader 抽檢 PLOT3D 二進位內容")
    parser.add_argument("--json-out", type=str, default=None, help="選擇性輸出 JSON 報告路徑")
    args = parser.parse_args()

    report = validate_fds_output(
        args.case_dir,
        args.chid,
        lel_vol_pct=args.lel,
        deep_check_plot3d=args.deep,
    )
    print_validation_report(report)
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    if not report.is_valid:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
