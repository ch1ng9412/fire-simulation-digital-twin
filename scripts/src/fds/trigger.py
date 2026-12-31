#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger("trigger")


DEFAULT_FUEL_LIBRARY: dict[str, dict[str, float]] = {
    # C40-P 有機過氧化物之簡化化學式；此處數值為近似估計，非官方量測值
    "C16H32O4": {
        "LEL": 0.6,
        "UEL": 6.0,
        "heat_of_combustion_kJ_per_kg": 25000.0,
        "autoignition_K": 615.0,
        "molar_mass_g_per_mol": 288.423,
    },
    "CH4": {
        "LEL": 5.0,
        "UEL": 15.0,
        "heat_of_combustion_kJ_per_kg": 50000.0,
        "autoignition_K": 810.0,
        "molar_mass_g_per_mol": 16.043,
    },
    "CO": {
        "LEL": 12.5,
        "UEL": 74.0,
        "heat_of_combustion_kJ_per_kg": 10100.0,
        "autoignition_K": 882.0,
        "molar_mass_g_per_mol": 28.010,
    },
}

DEFAULT_O2_THRESHOLD_PCT = 12.0
DEFAULT_MIN_TRIGGER_VOLUME_M3 = 0.5
DEFAULT_MIN_CONSECUTIVE_STEPS = 3
DEFAULT_SCREENING_INTERVAL_S = 1.0
DEFAULT_P_REF_PA = 101325.0
UNIVERSAL_GAS_CONSTANT = 8.314462618  # J/(mol·K)

def _find_project_root(
    start: Optional[Path] = None,
    markers: Sequence[str] = (".git", "Dockerfile", "mingyang_project.yaml"),
) -> Path:
    """從 `start`（預設為本檔案所在目錄）向上尋找標記檔案/目錄，找到就回傳該層。
    優先尋找專案根目錄（`.git` / `Dockerfile`），避免停在 `scripts/pyproject.toml`。
    """
    here = (start or Path(__file__).resolve()).parent
    for candidate in [here, *here.parents]:
        if any((candidate / m).exists() for m in markers):
            return candidate
    for candidate in [here, *here.parents]:
        if any((candidate / m).exists() for m in ("pyproject.toml", "requirements.txt")):
            return candidate
    return here


def _resolve_path(value: "str | Path", base: Path) -> Path:
    """把 `value` 解析為絕對路徑；相對路徑優先相對於 `base`，若不存在且相對於目前工作目錄存在則採後者。"""
    p = Path(value)
    if p.is_absolute():
        return p
    from_base = (base / p).resolve()
    if from_base.exists():
        return from_base
    from_cwd = p.resolve()
    if from_cwd.exists():
        return from_cwd
    return from_base


def _latest_matching_dir(pattern_root: Path, glob: str = "*") -> Optional[Path]:
    """回傳 `pattern_root` 底下最近修改時間的子目錄，用來自動銜接上游 Step
    （例如「跑 FDS」的 Step）最新產生的案例目錄，不需要寫死案例名稱。
    """
    if not pattern_root.exists():
        return None
    candidates = sorted(
        (p for p in pattern_root.glob(glob) if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


@dataclass
class ReaderHooks:
    """可注入的 I/O 後端。刻意留成 callable 而非直接 import，理由：
        1. scripts/read_smv.py、scripts/read_plot3d.py 尚未寫好前，trigger.py
           仍要能被 import 與單元測試，不能因為缺檔案而整支腳本壞掉。
        2. 測試時可以塞入 mock 版本，不必真的跑 FDS 也能測 Stage 4/5/6 的邏輯。
    """
    read_smv: Optional[Callable[[Path], dict]] = None
    read_plot3d: Optional[Callable[[Path, Path, dict], "list[PLOT3DFrame]"]] = None
    read_devc_csv: Optional[Callable[[Path], "pd.DataFrame"]] = None


@dataclass
class TriggerConfig:
    """trigger.py 的中央設定物件，由 load_config() 產生。"""

    project_root: Path
    fds_cases_root: Path
    fds_case_dir: Optional[Path]
    fds_chid: str
    blastfoam_data_dir: Path
    trigger_json_path: Path
    tnt_params_json_path: Path

    fuel_species: str
    fuel_library: dict = field(default_factory=lambda: dict(DEFAULT_FUEL_LIBRARY))
    o2_threshold_pct: float = DEFAULT_O2_THRESHOLD_PCT
    min_trigger_volume_m3: float = DEFAULT_MIN_TRIGGER_VOLUME_M3
    min_consecutive_steps: int = DEFAULT_MIN_CONSECUTIVE_STEPS
    screening_interval_s: float = DEFAULT_SCREENING_INTERVAL_S
    # 參考背景大氣壓力（Pa），用於將 FDS 輸出之擾動壓力（表壓）換算為絕對壓力
    p_ref_pa: float = DEFAULT_P_REF_PA
    # 若為 None，執行時由 PLOT3D frame 的 mesh 間距自動推算，不需事先知道網格解析度
    grid_cell_volume_m3: Optional[float] = None

    reader_hooks: ReaderHooks = field(default_factory=ReaderHooks)

    @property
    def fuel_params(self) -> dict:
        try:
            return self.fuel_library[self.fuel_species]
        except KeyError as exc:
            raise KeyError(
                f"燃料 '{self.fuel_species}' 不在 fuel_library 中，"
                f"可用項目：{list(self.fuel_library)}。"
                " 請在 config.yaml 的 fuel_library 區塊補上該物質的 LEL/UEL/自燃溫度，"
                " 建議來源：NFPA 86 或該化學品之 SDS。"
            ) from exc

    @property
    def fuel_molar_mass_kg_per_mol(self) -> float:
        """取得燃料物種之莫耳質量 (kg/mol)，優先以 molmass 依化學式計算。"""
        try:
            from molmass import Formula

            return float(Formula(self.fuel_species).mass) / 1000.0
        except Exception:
            if "molar_mass_g_per_mol" in self.fuel_params:
                return float(self.fuel_params["molar_mass_g_per_mol"]) / 1000.0
            raise ValueError(
                f"無法取得燃料 '{self.fuel_species}' 的分子量，"
                "請確認化學式正確或於 fuel_library 補上 molar_mass_g_per_mol。"
            )


def load_config(
    config_path: Optional["str | Path"] = None,
    *,
    project_root: Optional["str | Path"] = None,
    overrides: Optional[dict[str, Any]] = None,
    reader_hooks: Optional[ReaderHooks] = None,
) -> TriggerConfig:
    
    env_root = os.environ.get("MINGYANG_PROJECT_ROOT")
    root = Path(project_root) if project_root else (Path(env_root) if env_root else _find_project_root())
    root = root.resolve()

    merged: dict[str, Any] = {
        "fds_cases_root": "fds",
        "fds_case_dir": None,  # 若仍為 None，稍後自動偵測最新案例目錄
        "fds_chid": "minyung_c40p_cloud",
        "blastfoam_data_dir": "data",
        "fuel_species": "C16H32O4",
        "fuel_library": dict(DEFAULT_FUEL_LIBRARY),
        "o2_threshold_pct": DEFAULT_O2_THRESHOLD_PCT,
        "min_trigger_volume_m3": DEFAULT_MIN_TRIGGER_VOLUME_M3,
        "min_consecutive_steps": DEFAULT_MIN_CONSECUTIVE_STEPS,
        "screening_interval_s": DEFAULT_SCREENING_INTERVAL_S,
        "p_ref_pa": DEFAULT_P_REF_PA,
        "grid_cell_volume_m3": None,
    }

    # --- layer 2: YAML 檔（選用）---------------------------------------------------
    if config_path is not None:
        resolved_config_path = _resolve_path(config_path, root)
        if not resolved_config_path.exists():
            raise FileNotFoundError(f"找不到設定檔：{resolved_config_path}")
        import yaml  # 延後 import，沒用到 YAML 時不強制要求安裝 PyYAML

        with open(resolved_config_path, "r", encoding="utf-8") as fh:
            yaml_data = yaml.safe_load(fh) or {}
        merged.update({k: v for k, v in yaml_data.items() if v is not None})

    # --- layer 3: 環境變數 TRIGGER_* -----------------------------------------------
    env_map = {
        "TRIGGER_FDS_CASE_DIR": "fds_case_dir",
        "TRIGGER_FDS_CHID": "fds_chid",
        "TRIGGER_BLASTFOAM_DATA_DIR": "blastfoam_data_dir",
        "TRIGGER_FUEL_SPECIES": "fuel_species",
        "TRIGGER_O2_THRESHOLD_PCT": "o2_threshold_pct",
        "TRIGGER_MIN_TRIGGER_VOLUME_M3": "min_trigger_volume_m3",
        "TRIGGER_MIN_CONSECUTIVE_STEPS": "min_consecutive_steps",
        "TRIGGER_SCREENING_INTERVAL_S": "screening_interval_s",
    }
    for env_key, field_name in env_map.items():
        if env_key in os.environ:
            merged[field_name] = os.environ[env_key]

    # --- layer 4: 執行期覆寫（Pipeline 串接的關鍵入口）------------------------------
    if overrides:
        merged.update(overrides)

    # --- 數值欄位型別校正（YAML/環境變數帶進來的可能是字串）--------------------------
    for numeric_field in (
        "o2_threshold_pct",
        "min_trigger_volume_m3",
        "min_consecutive_steps",
        "screening_interval_s",
        "p_ref_pa",
        "grid_cell_volume_m3",
    ):
        v = merged.get(numeric_field)
        if isinstance(v, str):
            merged[numeric_field] = float(v)
    if merged.get("min_consecutive_steps") is not None:
        merged["min_consecutive_steps"] = int(merged["min_consecutive_steps"])

    # --- 路徑解析 --------------------------------------------------------------
    fds_cases_root = _resolve_path(merged["fds_cases_root"], root)
    blastfoam_data_dir = _resolve_path(merged["blastfoam_data_dir"], root)

    fds_case_dir_raw = merged.get("fds_case_dir")
    if fds_case_dir_raw:
        fds_case_dir = _resolve_path(fds_case_dir_raw, root)
    else:
        # 路徑銜接重點：沒有明確指定時，自動抓 fds/cases/ 底下最新的案例目錄，
        # 讓上游「跑 FDS」的 Step 不需要知道 trigger.py 的設定細節。
        fds_case_dir = _latest_matching_dir(fds_cases_root)
        if fds_case_dir is None:
            logger.warning(
                "在 %s 底下找不到任何案例目錄；fds_case_dir 暫時留空，"
                "main_controller() 執行時若仍找不到會直接報錯。",
                fds_cases_root,
            )

    blastfoam_data_dir.mkdir(parents=True, exist_ok=True)
    trigger_json_path = blastfoam_data_dir / "trigger.json"
    tnt_params_json_path = blastfoam_data_dir / "tnt_params.json"

    cfg = TriggerConfig(
        project_root=root,
        fds_cases_root=fds_cases_root,
        fds_case_dir=fds_case_dir,
        fds_chid=str(merged["fds_chid"]),
        blastfoam_data_dir=blastfoam_data_dir,
        trigger_json_path=trigger_json_path,
        tnt_params_json_path=tnt_params_json_path,
        fuel_species=str(merged["fuel_species"]),
        fuel_library=merged["fuel_library"],
        o2_threshold_pct=float(merged["o2_threshold_pct"]),
        min_trigger_volume_m3=float(merged["min_trigger_volume_m3"]),
        min_consecutive_steps=int(merged["min_consecutive_steps"]),
        screening_interval_s=float(merged["screening_interval_s"]),
        p_ref_pa=float(merged["p_ref_pa"]),
        grid_cell_volume_m3=merged.get("grid_cell_volume_m3"),
        reader_hooks=reader_hooks or ReaderHooks(),
    )
    logger.info(
        "設定載入完成：project_root=%s, fds_case_dir=%s, fuel=%s",
        cfg.project_root, cfg.fds_case_dir, cfg.fuel_species,
    )
    return cfg


def read_devc_screening(
    csv_path: Path,
    config: TriggerConfig,
    time_window: Optional[tuple[float, float]] = None,
) -> tuple[bool, "pd.DataFrame"]:
    """讀取 FDS `_devc.csv`，做第一層輕量化過濾。

    Returns
    -------
    (is_potential_hazard, devc_df)
        is_potential_hazard: 任一可燃氣體監測點濃度達 LEL 安全裕度（80%）以上時為 True，
            代表值得進一步花成本做 3D 場解析；否則 False，讓 FDS 直接跑下一個時間步。
        devc_df: 完整監測時序 DataFrame（索引為時間），供除錯或繪圖使用。
    """
    hook = config.reader_hooks.read_devc_csv
    if hook is not None:
        df = hook(csv_path)
    else:
        # FDS 的 _devc.csv 第一列是 quantity 名稱、第二列才是欄位名稱
        df = pd.read_csv(csv_path, header=1)
        df = df.rename(columns={df.columns[0]: "Time"}).set_index("Time")

    if time_window is not None:
        lo, hi = time_window
        df = df.loc[(df.index >= lo) & (df.index <= hi)]

    fuel_cols = [c for c in df.columns if c.lower().startswith("fuel_")]
    if not fuel_cols:
        logger.warning("devc.csv 中找不到任何 fuel_* 欄位，快篩略過，強制進入深度解析以策安全。")
        return True, df
    if df.empty:
        return False, df

    lel_vol_pct = config.fuel_params["LEL"]
    safety_margin = 0.8  # 在到達 LEL 之前提早觸發深度檢查，避免取樣頻率錯過瞬間峰值
    threshold_vol_pct = lel_vol_pct * safety_margin

    # FDS _devc.csv 的 VOLUME FRACTION 為無因次分率 (0~1)，必須乘以 100 轉為 vol% 後再與 LEL 比較
    latest_vol_pct = df[fuel_cols].iloc[-1] * 100.0
    is_potential_hazard = bool((latest_vol_pct >= threshold_vol_pct).any())
    return is_potential_hazard, df


@dataclass
class PLOT3DFrame:
    """單一 mesh、單一時間點的 5 大 PLOT3D 場資料。"""
    time: float
    mesh_id: str
    temperature: np.ndarray          # K
    fuel_volume_fraction: np.ndarray  # 體積分率 (0–1)
    o2_volume_fraction: np.ndarray    # 體積分率 (0–1)
    pressure: np.ndarray              # Pa
    hrrpuv: np.ndarray                # kW/m^3
    cell_volume_m3: float
    origin_xyz: tuple[float, float, float]
    spacing_xyz: tuple[float, float, float]


_FDSREADER_SIM_CACHE: dict[str, Any] = {}


def _get_fdsreader_sim(data_dir: Path, *, force_reload: bool = False) -> Any:
    try:
        from .fdsreader_compat import open_fdsreader_simulation
    except ImportError as exc:
        raise ImportError(
            "read_plot3d_fields 需要注入自訂 reader_hooks.read_plot3d，"
            "或安裝 fdsreader（uv add fdsreader）。目前兩者皆不可用。"
        ) from exc

    key = str(data_dir.resolve())
    if force_reload or key not in _FDSREADER_SIM_CACHE:
        try:
            _FDSREADER_SIM_CACHE[key] = open_fdsreader_simulation(key)
        except ImportError as exc:
            raise ImportError(
                "read_plot3d_fields 需要注入自訂 reader_hooks.read_plot3d，"
                "或安裝 fdsreader（uv add fdsreader）。目前兩者皆不可用。"
            ) from exc
    return _FDSREADER_SIM_CACHE[key]


def _resolve_plot3d_channels(sim: Any, fuel_species: str) -> dict[str, Any]:
    """依物理量名稱自動對應 fdsreader 1.14+ 的 5 個 Plot3D 通道。"""
    channels: dict[str, Any] = {}
    fuel_upper = fuel_species.upper()

    for pl3d in sim.data_3d:
        q_name = str(pl3d.quantity.name).upper()
        if "TEMPERATURE" in q_name and "temperature" not in channels:
            channels["temperature"] = pl3d
        elif "OXYGEN" in q_name and "o2" not in channels:
            channels["o2"] = pl3d
        elif "VOLUME FRACTION" in q_name and (fuel_upper in q_name or "fuel" not in channels):
            channels["fuel"] = pl3d
        elif "PRESSURE" in q_name and "pressure" not in channels:
            channels["pressure"] = pl3d
        elif "HRRPUV" in q_name and "hrrpuv" not in channels:
            channels["hrrpuv"] = pl3d

    # 若名稱不標準但剛好有 5 個通道，退回固定順序 [T, Fuel, O2, P, HRRPUV]
    required = ("temperature", "fuel", "o2", "pressure", "hrrpuv")
    if len(channels) < 5 and len(sim.data_3d) >= 5:
        for idx, name in enumerate(required):
            channels.setdefault(name, sim.data_3d[idx])

    missing = [k for k in required if k not in channels]
    if missing:
        found = [str(p.quantity.name) for p in sim.data_3d]
        raise RuntimeError(f"PLOT3D 缺少必要物理量 {missing}，實際讀到：{found}")
    return channels


def get_available_plot3d_times(
    data_dir: Path, config: TriggerConfig, *, force_reload: bool = False
) -> list[float]:
    """回傳指定 FDS 輸出目錄中所有可用的 PLOT3D 時間步（秒）。"""
    sim = _get_fdsreader_sim(data_dir, force_reload=force_reload)
    if len(sim.data_3d) == 0:
        return []
    return [float(t) for t in sim.data_3d[0].times]


def read_plot3d_fields(
    smv_path: Path,
    data_dir: Path,
    target_time: float,
    config: TriggerConfig,
    *,
    force_reload: bool = False,
) -> "list[PLOT3DFrame]":
    """深度三維場解析（Stage 3）。

    優先順序：
        1. config.reader_hooks.read_plot3d（測試或客製化 reader 注入）
        2. fdsreader 1.14+ (`sim.data_3d` Plot3DCollection)
    """
    hook = config.reader_hooks.read_plot3d
    if hook is not None:
        smv_meta = config.reader_hooks.read_smv(smv_path) if config.reader_hooks.read_smv else {}
        return hook(smv_path, data_dir, {"target_time": target_time, "smv_meta": smv_meta})

    sim = _get_fdsreader_sim(data_dir, force_reload=force_reload)
    channels = _resolve_plot3d_channels(sim, config.fuel_species)

    pl_t = channels["temperature"]
    pl_f = channels["fuel"]
    pl_o2 = channels["o2"]
    pl_p = channels["pressure"]
    pl_h = channels["hrrpuv"]

    times = np.asarray(pl_t.times, dtype=np.float64)
    if times.size == 0:
        raise RuntimeError(f"在 {data_dir} 中找不到任何 PLOT3D 時間步。")
    t_idx = int(np.argmin(np.abs(times - float(target_time))))
    actual_time = float(times[t_idx])

    t_unit = str(getattr(pl_t.quantity, "unit", "C")).strip().upper()
    is_celsius = t_unit in ("C", "°C", "DEG C", "CELSIUS")

    frames: "list[PLOT3DFrame]" = []
    for mesh in sim.meshes:
        temp_raw = np.asarray(pl_t[mesh].data[t_idx], dtype=np.float64)
        temperature_k = (temp_raw + 273.15) if is_celsius else temp_raw
        fuel_vf = np.asarray(pl_f[mesh].data[t_idx], dtype=np.float64)
        o2_vf = np.asarray(pl_o2[mesh].data[t_idx], dtype=np.float64)
        pressure = np.asarray(pl_p[mesh].data[t_idx], dtype=np.float64)
        hrrpuv = np.asarray(pl_h[mesh].data[t_idx], dtype=np.float64)

        coords = mesh.coordinates
        xs = np.asarray(coords["x"], dtype=np.float64)
        ys = np.asarray(coords["y"], dtype=np.float64)
        zs = np.asarray(coords["z"], dtype=np.float64)
        sx = float(xs[1] - xs[0]) if xs.size > 1 else 1.0
        sy = float(ys[1] - ys[0]) if ys.size > 1 else 1.0
        sz = float(zs[1] - zs[0]) if zs.size > 1 else 1.0
        cell_vol = float(abs(sx * sy * sz))

        frames.append(
            PLOT3DFrame(
                time=actual_time,
                mesh_id=str(mesh.id),
                temperature=temperature_k,
                fuel_volume_fraction=fuel_vf,
                o2_volume_fraction=o2_vf,
                pressure=pressure,
                hrrpuv=hrrpuv,
                cell_volume_m3=cell_vol,
                origin_xyz=(float(xs[0]), float(ys[0]), float(zs[0])),
                spacing_xyz=(sx, sy, sz),
            )
        )
    if not frames:
        raise RuntimeError(f"在 target_time={target_time}s 附近找不到任何 PLOT3D frame（data_dir={data_dir}）")
    return frames


def _burgess_wheeler_correction(
    lel_298: float,
    uel_298: float,
    heat_of_combustion_kJ_per_kg: float,
    temperature_field_K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Zabetakis (1965) / Burgess-Wheeler 溫度修正：動態計算高溫下之 LEL/UEL（單位 vol%）。

    採用 SFPE Handbook / U.S. Bureau of Mines Bulletin 627 無因次修正係數：
        LEL(T) = LEL(298.15 K) * [1 - 0.000721 * (T - 298.15)]
    （保留 heat_of_combustion_kJ_per_kg 參數以維持 API 相容；UEL 採對稱放寬作為工程近似。）
    """
    _ = heat_of_combustion_kJ_per_kg
    delta_t = temperature_field_K - 298.15
    coeff = 0.000721
    lel_t = lel_298 * (1.0 - coeff * delta_t)
    uel_t = uel_298 * (1.0 + coeff * delta_t)
    return np.clip(lel_t, a_min=0.05 * lel_298, a_max=None), np.clip(uel_t, a_min=lel_298, a_max=100.0)


def _label_3d_connected(raw_mask: np.ndarray) -> tuple[np.ndarray, int]:
    """對 3D 布林遮罩做 6-連通區域標記；優先使用 scipy.ndimage，未安裝時改用純 NumPy BFS。"""
    try:
        from scipy import ndimage  # type: ignore

        labeled, n_labels = ndimage.label(raw_mask)
        return labeled, int(n_labels)
    except ImportError:
        logger.warning("未安裝 scipy，改用純 NumPy 3D 連通標記（建議執行 uv add scipy 以提升效能）。")
        labeled = np.zeros(raw_mask.shape, dtype=np.int32)
        ni, nj, nk = raw_mask.shape
        label_id = 0
        for start in np.argwhere(raw_mask):
            si, sj, sk = int(start[0]), int(start[1]), int(start[2])
            if labeled[si, sj, sk] != 0:
                continue
            label_id += 1
            stack = [(si, sj, sk)]
            labeled[si, sj, sk] = label_id
            while stack:
                ci, cj, ck = stack.pop()
                for di, dj, dk in (
                    (1, 0, 0), (-1, 0, 0),
                    (0, 1, 0), (0, -1, 0),
                    (0, 0, 1), (0, 0, -1),
                ):
                    ni_, nj_, nk_ = ci + di, cj + dj, ck + dk
                    if (
                        0 <= ni_ < ni
                        and 0 <= nj_ < nj
                        and 0 <= nk_ < nk
                        and raw_mask[ni_, nj_, nk_]
                        and labeled[ni_, nj_, nk_] == 0
                    ):
                        labeled[ni_, nj_, nk_] = label_id
                        stack.append((ni_, nj_, nk_))
        return labeled, label_id


def _compute_raw_explosion_mask(frame: PLOT3DFrame, config: TriggerConfig) -> np.ndarray:
    """計算單一 mesh 滿足濃度、氧氣與引燃門檻（尚未做最小體積濾波）的布林遮罩。"""
    fuel = config.fuel_params
    lel_t, uel_t = _burgess_wheeler_correction(
        lel_298=fuel["LEL"],
        uel_298=fuel["UEL"],
        heat_of_combustion_kJ_per_kg=fuel["heat_of_combustion_kJ_per_kg"],
        temperature_field_K=frame.temperature,
    )
    fuel_pct = frame.fuel_volume_fraction * 100.0
    o2_pct = frame.o2_volume_fraction * 100.0

    concentration_ok = (fuel_pct >= lel_t) & (fuel_pct <= uel_t)
    oxygen_ok = o2_pct >= config.o2_threshold_pct
    ignition_ok = (frame.temperature >= fuel["autoignition_K"]) | (frame.hrrpuv > 0.0)
    return concentration_ok & oxygen_ok & ignition_ok


def evaluate_explosion_criteria(
    frame: PLOT3DFrame,
    config: TriggerConfig,
) -> tuple[bool, np.ndarray]:
    """Stage 4 — 單一 mesh 爆炸臨界條件判定。

    三要件：可燃氣體濃度（溫度修正後）落在 [LEL_T, UEL_T]、O2 ≥ 門檻、
    溫度達自燃門檻或鄰近網格有明火（HRRPUV > 0）。再以連通體積 ≥
    min_trigger_volume_m3 做空間濾波，剔除單點數值雜訊造成的偽觸發。
    """
    raw_mask = _compute_raw_explosion_mask(frame, config)
    if not raw_mask.any():
        return False, raw_mask

    labeled, n_labels = _label_3d_connected(raw_mask)
    cell_vol = config.grid_cell_volume_m3 or frame.cell_volume_m3
    keep_mask = np.zeros_like(raw_mask)
    for label_id in range(1, n_labels + 1):
        region = labeled == label_id
        region_volume = float(region.sum()) * cell_vol
        if region_volume >= config.min_trigger_volume_m3:
            keep_mask |= region

    return bool(keep_mask.any()), keep_mask


def evaluate_multi_mesh_explosion(
    frames: Sequence[PLOT3DFrame],
    config: TriggerConfig,
) -> tuple[bool, list[tuple[PLOT3DFrame, np.ndarray]]]:
    """跨多個 FDS Mesh 聯合評估爆炸條件，避免氣雲跨越 Mesh 邊界時被切斷低估。

    流程：
      1. 對所有 mesh 計算原始合格遮罩與 3D 連通區域。
      2. 若跨 mesh 存在邊界相鄰區域或個別區域合格，將所有屬於有效氣雲的
         `(frame, mask)` 一併回傳供總質量與質心積分。
    """
    per_mesh_components: list[dict[str, Any]] = []
    for f_idx, frame in enumerate(frames):
        raw_mask = _compute_raw_explosion_mask(frame, config)
        if not raw_mask.any():
            continue
        labeled, n_labels = _label_3d_connected(raw_mask)
        cell_vol = config.grid_cell_volume_m3 or frame.cell_volume_m3
        ox, oy, oz = frame.origin_xyz
        sx, sy, sz = frame.spacing_xyz
        for label_id in range(1, n_labels + 1):
            region = labeled == label_id
            idx = np.argwhere(region)
            coords = np.stack(
                [ox + idx[:, 0] * sx, oy + idx[:, 1] * sy, oz + idx[:, 2] * sz],
                axis=1,
            )
            per_mesh_components.append(
                {
                    "frame_idx": f_idx,
                    "frame": frame,
                    "mask": region,
                    "volume": float(region.sum()) * cell_vol,
                    "bbox_min": coords.min(axis=0),
                    "bbox_max": coords.max(axis=0),
                    "tol": max(sx, sy, sz) * 1.5,
                }
            )

    if not per_mesh_components:
        return False, []

    # 以並查集 (Union-Find) 合併跨 mesh 相鄰之氣雲連通分量
    n_comp = len(per_mesh_components)
    parent = list(range(n_comp))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i in range(n_comp):
        for j in range(i + 1, n_comp):
            ci, cj = per_mesh_components[i], per_mesh_components[j]
            if ci["frame_idx"] == cj["frame_idx"]:
                continue
            tol = max(ci["tol"], cj["tol"])
            if np.all(ci["bbox_min"] <= cj["bbox_max"] + tol) and np.all(
                cj["bbox_min"] <= ci["bbox_max"] + tol
            ):
                union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n_comp):
        groups.setdefault(find(i), []).append(i)

    # 彙整所有總體積 >= min_trigger_volume_m3 的氣雲群組
    merged_masks: dict[int, np.ndarray] = {}
    for comp_indices in groups.values():
        group_vol = sum(per_mesh_components[i]["volume"] for i in comp_indices)
        if group_vol >= config.min_trigger_volume_m3:
            for i in comp_indices:
                f_idx = per_mesh_components[i]["frame_idx"]
                comp_mask = per_mesh_components[i]["mask"]
                if f_idx not in merged_masks:
                    merged_masks[f_idx] = comp_mask.copy()
                else:
                    merged_masks[f_idx] |= comp_mask

    if not merged_masks:
        return False, []

    triggered_pairs = [(frames[f_idx], merged_masks[f_idx]) for f_idx in sorted(merged_masks)]
    return True, triggered_pairs


def _to_absolute_pressure_pa(pressure: np.ndarray, p_ref_pa: float) -> np.ndarray:
    """將 FDS 擾動壓力（表壓，數值接近 0 Pa）轉換為絕對壓力（Pa）。"""
    median_p = float(np.nanmedian(pressure))
    p_abs = (p_ref_pa + pressure) if median_p < 50000.0 else pressure
    return np.clip(p_abs, a_min=1000.0, a_max=None)


def integrate_combustible_mass(
    mask: np.ndarray,
    frame: PLOT3DFrame,
    config: TriggerConfig,
) -> dict[str, Any]:
    """Stage 5 — 單一 mesh 之燃料質量積分、質心座標與背景熱力狀態。

    依據理想氣體分壓定律：
        ρ_fuel = (X_fuel * P_abs * M_fuel) / (R_u * T)
    其中 P_abs 自動將 FDS 擾動壓力（表壓）加上參考大氣壓 `config.p_ref_pa`，
    並使用燃料真實莫耳質量 `M_fuel`，避免以空氣氣體常數造成近十倍低估。
    """
    return integrate_multi_mesh_mass([(frame, mask)], config)


def integrate_multi_mesh_mass(
    frame_mask_pairs: Sequence[tuple[PLOT3DFrame, np.ndarray]],
    config: TriggerConfig,
) -> dict[str, Any]:
    """Stage 5 — 跨多 mesh 對所有合格氣雲網格做總燃料質量積分與全域質心計算。"""
    molar_mass = config.fuel_molar_mass_kg_per_mol  # kg/mol

    total_mass = 0.0
    total_cells = 0
    total_volume = 0.0
    weighted_xyz_sum = np.zeros(3, dtype=np.float64)
    geom_xyz_sum = np.zeros(3, dtype=np.float64)
    temp_sum = 0.0
    pres_sum = 0.0
    mesh_ids: list[str] = []

    for frame, mask in frame_mask_pairs:
        if not mask.any():
            continue
        mesh_ids.append(frame.mesh_id)
        cell_vol = config.grid_cell_volume_m3 or frame.cell_volume_m3

        p_abs = _to_absolute_pressure_pa(frame.pressure, config.p_ref_pa)
        temp_k = np.clip(frame.temperature, a_min=50.0, a_max=None)

        # 理想氣體分壓密度：ρ_fuel = (X_fuel * P_abs * M_fuel) / (R_u * T)
        rho_fuel = (frame.fuel_volume_fraction * p_abs * molar_mass) / (
            UNIVERSAL_GAS_CONSTANT * temp_k
        )
        fuel_mass_cells = rho_fuel[mask] * cell_vol
        mesh_mass = float(fuel_mass_cells.sum())

        idx = np.argwhere(mask)
        ox, oy, oz = frame.origin_xyz
        sx, sy, sz = frame.spacing_xyz
        coords_xyz = np.stack(
            [ox + idx[:, 0] * sx, oy + idx[:, 1] * sy, oz + idx[:, 2] * sz],
            axis=1,
        )

        total_mass += mesh_mass
        n_cells = int(mask.sum())
        total_cells += n_cells
        total_volume += n_cells * cell_vol
        weighted_xyz_sum += (coords_xyz * fuel_mass_cells[:, None]).sum(axis=0)
        geom_xyz_sum += coords_xyz.sum(axis=0)
        temp_sum += float(temp_k[mask].sum())
        pres_sum += float(p_abs[mask].sum())

    if total_cells == 0:
        raise ValueError(
            "integrate_multi_mesh_mass 收到空的 mask，請先確認爆炸判定結果。"
        )

    centroid = (
        weighted_xyz_sum / total_mass
        if total_mass > 0.0
        else geom_xyz_sum / float(total_cells)
    )

    return {
        "fuel_mass_kg": total_mass,
        "xyz_explosion": [float(c) for c in centroid],
        "T_ambient": temp_sum / float(total_cells),
        "p_ambient": pres_sum / float(total_cells),
        "n_cells_triggered": total_cells,
        "cloud_volume_m3": total_volume,
        "triggered_meshes": mesh_ids,
    }


def export_trigger_payload(
    t_explosion: float,
    integration_result: dict[str, Any],
    config: TriggerConfig,
) -> Path:
    """Stage 6 — 打包並寫出 trigger.json，作為與 BlastFOAM/Abaqus 交接的唯一憑證。"""
    payload = {
        "t_explosion": t_explosion,
        "xyz_explosion": integration_result["xyz_explosion"],
        "T_ambient": integration_result["T_ambient"],
        "p_ambient": integration_result["p_ambient"],
        "fuel_mass_kg": integration_result["fuel_mass_kg"],
        "fuel_species": config.fuel_species,
        "n_cells_triggered": integration_result["n_cells_triggered"],
        "cloud_volume_m3": integration_result.get("cloud_volume_m3"),
        "triggered_meshes": integration_result.get("triggered_meshes", []),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config_snapshot": {
            "o2_threshold_pct": config.o2_threshold_pct,
            "min_trigger_volume_m3": config.min_trigger_volume_m3,
            "min_consecutive_steps": config.min_consecutive_steps,
        },
    }
    config.trigger_json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("已寫出 trigger.json → %s", config.trigger_json_path)
    return config.trigger_json_path


@dataclass
class ConsecutiveTracker:
    """追蹤「連續達到條件」的時間步數，避免單一時間點的雜訊被誤判為引爆。"""
    required_steps: int
    _count: int = field(default=0, init=False, repr=False)
    _last_triggered: list[tuple[PLOT3DFrame, np.ndarray]] = field(
        default_factory=list, init=False, repr=False
    )

    def update(
        self,
        triggered: bool,
        triggered_pairs: Optional[list[tuple[PLOT3DFrame, np.ndarray]]] = None,
    ) -> bool:
        if triggered and triggered_pairs:
            self._count += 1
            self._last_triggered = triggered_pairs
        else:
            self._count = 0
            self._last_triggered = []
        return self._count >= self.required_steps

    @property
    def last_triggered(self) -> list[tuple[PLOT3DFrame, np.ndarray]]:
        return self._last_triggered


def _locate_fds_output_dir(fds_case_dir: Path, fds_chid: str) -> Path:
    """同時支援 FDS 直接輸出於案例根目錄（Windows 預設）或 `output/` 子目錄。"""
    for candidate in (fds_case_dir, fds_case_dir / "output"):
        if (candidate / f"{fds_chid}_devc.csv").exists():
            return candidate
    return fds_case_dir


def main_controller(
    config: TriggerConfig,
    *,
    live: bool = False,
    poll_interval_s: Optional[float] = None,
    screen_with_devc: bool = True,
) -> Optional[Path]:
    """Stage 2–6 的總協調者。

    Parameters
    ----------
    live:
        True  — 假設 FDS 正在背景運算，持續輪詢 devc.csv 的新資料（適合正式
                3600s 模擬，搭配排程或背景腳本常駐執行）。
        False — 對一份已跑完的輸出做批次回放（適合驗證 360s 測試或單元測試）。
    poll_interval_s:
        live 模式下的輪詢間隔；預設沿用 config.screening_interval_s。
    screen_with_devc:
        True  — 先用 `_devc.csv` 快篩，超過 80% LEL 才讀 3D PLOT3D（效能較高）。
        False — 直接掃描所有 PLOT3D 時間步，避免局部氣雲落在 DEVC 測點間而被漏判。

    Returns
    -------
    寫出的 trigger.json 路徑；若整段資料都未觸發爆炸條件則回傳 None。
    """
    if config.fds_case_dir is None:
        raise FileNotFoundError(
            "fds_case_dir 未設定且自動偵測失敗，請確認 fds/ 底下是否已有 FDS 輸出，"
            "或呼叫 load_config(overrides={'fds_case_dir': ...}) 手動指定。"
        )

    output_dir = _locate_fds_output_dir(config.fds_case_dir, config.fds_chid)
    csv_path = output_dir / f"{config.fds_chid}_devc.csv"
    smv_path = output_dir / f"{config.fds_chid}.smv"
    if screen_with_devc and not csv_path.exists():
        raise FileNotFoundError(f"找不到 devc.csv：{csv_path}")

    tracker = ConsecutiveTracker(required_steps=config.min_consecutive_steps)
    poll_interval_s = poll_interval_s if poll_interval_s is not None else config.screening_interval_s
    seen_times: set[float] = set()
    seen_plot3d_times: set[float] = set()

    while True:
        devc_df: Optional[pd.DataFrame] = None
        if screen_with_devc:
            _, devc_df = read_devc_screening(csv_path, config)
            candidate_times = sorted(float(t) for t in devc_df.index if float(t) not in seen_times)
            fuel_prop = config.fuel_params
            fuel_cols = [
                c for c in devc_df.columns
                if any(tok in str(c).lower() for tok in ("fuel", "vapor", "ch4", "co", config.fuel_species.lower()))
            ]
            screen_threshold = 0.8 * float(fuel_prop["LEL"]) / 100.0
        else:
            candidate_times = sorted(
                t for t in get_available_plot3d_times(output_dir, config, force_reload=live) if t not in seen_times
            )
            fuel_cols = []
            screen_threshold = 0.0

        for t in candidate_times:
            seen_times.add(t)
            if screen_with_devc and devc_df is not None:
                # 直接查表已載入之 devc_df（避免 O(N^2) 重讀磁碟 CSV），且僅在未達門檻時跳過
                if fuel_cols:
                    row_vals = devc_df.loc[t, fuel_cols]
                    max_val = float(np.nanmax(np.asarray(row_vals, dtype=np.float64)))
                    step_hazard = bool(np.isfinite(max_val) and max_val >= screen_threshold)
                else:
                    step_hazard, _ = read_devc_screening(csv_path, config, time_window=(t, t))
                if not step_hazard:
                    continue

            frames = read_plot3d_fields(smv_path, output_dir, t, config, force_reload=live)
            frame_time = round(float(frames[0].time), 4)
            # 避免多個 1s DEVC 時間點對應到同一張 10s PLOT3D 快照而重複累算連續步數
            if frame_time in seen_plot3d_times:
                continue
            seen_plot3d_times.add(frame_time)

            is_triggered, triggered_pairs = evaluate_multi_mesh_explosion(frames, config)
            if not is_triggered:
                tracker.update(False, None)
                continue

            if tracker.update(True, triggered_pairs):
                logger.info(
                    "爆炸條件於 t=%.2fs 確認成立（已連續 %d 個 PLOT3D 時間步，涵蓋 %d 個 mesh）",
                    frame_time,
                    config.min_consecutive_steps,
                    len(tracker.last_triggered),
                )
                integration_result = integrate_multi_mesh_mass(tracker.last_triggered, config)
                return export_trigger_payload(frame_time, integration_result, config)

        if not live:
            break
        time.sleep(poll_interval_s)

    logger.info("整段資料掃描完畢，未達到爆炸觸發條件。")
    return None

# CLI 入口
def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FDS → BlastFOAM 爆炸觸發偵測 (trigger.py)")
    parser.add_argument("--config", type=str, default=None, help="config.yaml 路徑（可省略）")
    parser.add_argument("--project-root", type=str, default=None, help="專案根目錄（可省略，自動偵測）")
    parser.add_argument("--fds-case-dir", type=str, default=None, help="覆寫 FDS 案例目錄")
    parser.add_argument("--fds-chid", type=str, default=None, help="覆寫 FDS CHID")
    parser.add_argument("--fuel-species", type=str, default=None, help="覆寫燃料物種代號")
    parser.add_argument("--live", action="store_true", help="持續輪詢模式（正式 3600s 模擬時使用）")
    parser.add_argument("--no-devc-screen", action="store_true", help="略過 DEVC 快篩，直接全量掃描 PLOT3D 時間步")
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
    args = _build_arg_parser().parse_args()

    overrides = {
        k: v
        for k, v in {
            "fds_case_dir": args.fds_case_dir,
            "fds_chid": args.fds_chid,
            "fuel_species": args.fuel_species,
        }.items()
        if v is not None
    }

    config = load_config(args.config, project_root=args.project_root, overrides=overrides)
    result = main_controller(config, live=args.live, screen_with_devc=not args.no_devc_screen)
    if result is None:
        raise SystemExit(1)  # 非零結束碼，方便 run_pipeline.sh 判斷「本次未觸發爆炸」


if __name__ == "__main__":
    main()
