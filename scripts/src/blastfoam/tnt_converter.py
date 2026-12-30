#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TNT 當量轉換模組：將 `trigger.json` 的可燃氣體質量換算為 BlastFOAM 爆炸參數。

理論依據（CCPS / Baker 等之 TNT Equivalence Method）：
    W_TNT = alpha_e * (m_fuel * H_c) / H_TNT
其中：
  - m_fuel  : FDS 氣雲可燃物總質量 (kg)
  - H_c     : 燃料燃燒熱 (kJ/kg)，C16H32O4 約 25,000 kJ/kg
  - H_TNT   : TNT 標準爆轟熱 = 4,680 kJ/kg
  - alpha_e : 爆炸能量轉換效率因子（蒸氣雲爆炸工程常用 0.03 ~ 0.10，預設 0.10）

產出的 `tnt_params.json` 可直接驅動：
  - `constant/phaseProperties`（JWL 狀態方程與 `initiation` 起爆點、E0、vDet）
  - `system/setFieldsDict`（球形等效裝藥中心、半徑與密度）
  - `0/p.orig`、`0/T.orig`（環境背景壓力與溫度）
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

# 常見燃料燃燒熱 (kJ/kg)
FUEL_HEAT_OF_COMBUSTION_KJ_KG: dict[str, float] = {
    "C16H32O4": 25000.0,
    "CH4": 50000.0,
    "CO": 10100.0,
    "C3H8": 46350.0,
}

# 標準 TNT JWL 物性參數（Dobratz / LLNL，與 phaseProperties.j2 的 A/B/R1/R2/omega 一致）
TNT_HEAT_OF_DETONATION_KJ_KG: float = 4680.0
TNT_DENSITY_KG_M3: float = 1630.0
TNT_E0_J_M3: float = 7.0e9
TNT_VDET_M_S: float = 6930.0
DEFAULT_YIELD_FACTOR: float = 0.10
MIN_EQUIV_TNT_MASS_KG: float = 0.1


@dataclass
class TNTBlastParams:
    t_explosion: float
    fuel_species: str
    fuel_mass_kg: float
    heat_of_combustion_kJ_per_kg: float
    yield_factor: float
    W_tnt_kg: float
    charge_radius_m: float
    reactants_rho0: float
    E0_value: float
    vDet_value: float
    trig_x: float
    trig_y: float
    trig_z: float
    T_ambient: float
    p_ambient: float
    cloud_volume_m3: Optional[float] = None

    def to_phase_properties_trigger_dict(self) -> dict[str, Any]:
        return {
            "reactants_rho0": self.reactants_rho0,
            "E0_value": self.E0_value,
            "vDet_value": self.vDet_value,
            "trig_x": self.trig_x,
            "trig_y": self.trig_y,
            "trig_z": self.trig_z,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def convert_trigger_to_tnt_params(
    trigger_payload: dict[str, Any],
    *,
    yield_factor: float = DEFAULT_YIELD_FACTOR,
    heat_of_combustion_kJ_per_kg: Optional[float] = None,
    min_tnt_mass_kg: float = MIN_EQUIV_TNT_MASS_KG,
) -> TNTBlastParams:
    """依據 trigger.json 內容計算等效 TNT 爆炸參數與球形裝藥半徑。"""
    if yield_factor <= 0.0 or yield_factor > 1.0:
        raise ValueError(f"yield_factor 必須介於 (0, 1]，目前為 {yield_factor}")

    species = str(trigger_payload.get("fuel_species", "C16H32O4"))
    fuel_mass = float(trigger_payload["fuel_mass_kg"])
    if fuel_mass <= 0.0:
        raise ValueError(f"fuel_mass_kg 必須大於 0，目前為 {fuel_mass}")

    hoc = (
        float(heat_of_combustion_kJ_per_kg)
        if heat_of_combustion_kJ_per_kg is not None
        else FUEL_HEAT_OF_COMBUSTION_KJ_KG.get(species, 25000.0)
    )

    w_tnt = yield_factor * (fuel_mass * hoc) / TNT_HEAT_OF_DETONATION_KJ_KG
    w_tnt = max(w_tnt, min_tnt_mass_kg)

    # 等效球體體積 V = W_tnt / rho_TNT = (4/3) * pi * r^3
    volume_m3 = w_tnt / TNT_DENSITY_KG_M3
    radius_m = (3.0 * volume_m3 / (4.0 * math.pi)) ** (1.0 / 3.0)

    xyz = trigger_payload["xyz_explosion"]
    if len(xyz) != 3:
        raise ValueError(f"xyz_explosion 必須為長度 3 的座標，目前為 {xyz}")

    p_amb = float(trigger_payload.get("p_ambient", 101325.0))
    if p_amb < 50000.0:
        p_amb = 101325.0 + p_amb

    return TNTBlastParams(
        t_explosion=float(trigger_payload.get("t_explosion", 0.0)),
        fuel_species=species,
        fuel_mass_kg=fuel_mass,
        heat_of_combustion_kJ_per_kg=hoc,
        yield_factor=yield_factor,
        W_tnt_kg=round(w_tnt, 4),
        charge_radius_m=round(radius_m, 4),
        reactants_rho0=TNT_DENSITY_KG_M3,
        E0_value=TNT_E0_J_M3,
        vDet_value=TNT_VDET_M_S,
        trig_x=round(float(xyz[0]), 4),
        trig_y=round(float(xyz[1]), 4),
        trig_z=round(float(xyz[2]), 4),
        T_ambient=round(float(trigger_payload.get("T_ambient", 300.0)), 2),
        p_ambient=round(p_amb, 2),
        cloud_volume_m3=trigger_payload.get("cloud_volume_m3"),
    )


def convert_trigger_file(
    trigger_json_path: Path | str,
    output_json_path: Optional[Path | str] = None,
    *,
    yield_factor: float = DEFAULT_YIELD_FACTOR,
    heat_of_combustion_kJ_per_kg: Optional[float] = None,
) -> TNTBlastParams:
    src_path = Path(trigger_json_path)
    if not src_path.exists():
        raise FileNotFoundError(f"找不到 trigger.json：{src_path}")

    payload = json.loads(src_path.read_text(encoding="utf-8"))
    params = convert_trigger_to_tnt_params(
        payload,
        yield_factor=yield_factor,
        heat_of_combustion_kJ_per_kg=heat_of_combustion_kJ_per_kg,
    )

    out_path = Path(output_json_path) if output_json_path else src_path.with_name("tnt_params.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(params.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"> TNT 當量轉換完成：m_fuel={params.fuel_mass_kg:.2f} kg → "
        f"W_TNT={params.W_tnt_kg:.2f} kg (r={params.charge_radius_m:.3f} m)，已儲存至：{out_path}"
    )
    return params


def main() -> None:
    parser = argparse.ArgumentParser(description="將 trigger.json 轉換為 BlastFOAM TNT 等效爆炸參數")
    parser.add_argument("--trigger", type=str, required=True, help="trigger.json 路徑")
    parser.add_argument("--out", type=str, default=None, help="輸出 tnt_params.json 路徑")
    parser.add_argument("--yield-factor", type=float, default=DEFAULT_YIELD_FACTOR, help="爆炸效率因子 alpha_e")
    args = parser.parse_args()

    convert_trigger_file(args.trigger, args.out, yield_factor=args.yield_factor)


if __name__ == "__main__":
    main()
