#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""階段 C：國科會大專生研究計畫結案報告全套視覺化圖表與量化驗證表格產生器。

自動讀取本專案四大階段實算資料，一鍵產出 8 張 300 DPI 出版品質圖表與 3 張核心量化表格：
  - fig01_system_architecture.png      : 多物理模式閉環耦合系統架構圖
  - fig02_substructure_fem_model.png   : 明揚 1F 東北角多材質子結構有限元素與破窗位置圖
  - fig03_stage1_fire_and_trigger.png  : Stage 1 火場演化與爆炸觸發自動判定時序圖
  - fig04_kingery_bulmash_validation.png: Kingery-Bulmash 理論公式 vs. BlastFOAM 實測驗證圖
  - fig05_wall_overpressure_histories.png: Stage 2 關鍵結構面超壓與衝量歷時曲線 (0-25 ms)
  - fig06_spatial_alignment_and_mapping.png: Stage 3 三模式次分米對位與溫壓雙場映射圖
  - fig07_abaqus_structural_response.png: Stage 3-4 高溫材料折減與 Abaqus 結構動力破窗反應圖
  - fig08_closed_loop_fds_comparison.png: Stage 4 破窗閉環前後火場劇變四合一對比圖
  - table01_coupling_parameters.csv    : Table 1 多物理模式設定與效能總表
  - table02_kingery_bulmash_validation.csv: Table 2 Kingery-Bulmash 理論誤差驗證表
  - table03_closed_loop_comparison.csv : Table 3 破窗閉環前後火場關鍵指標對照表
  - report_tables_summary.md           : 三張量化表格 Markdown 彙整版（方便直接貼入報告）
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from src.config.setting import PROJECT_ROOT
from src.coupling.blast_pressure_mapper import load_wall_vtk_snapshots
from src.coupling.fds_temp_mapper import compute_eurocode_reduction_factors
from src.coupling.structural_mesh import load_abaqus_inp_mesh

# 跨平台出版級中文字型與樣式設定（Windows / macOS / Linux）
plt.rcParams["font.sans-serif"] = [
    "Microsoft JhengHei",
    "PingFang TC",
    "Noto Sans CJK TC",
    "Noto Sans TC",
    "WenQuanYi Micro Hei",
    "Heiti TC",
    "Taipei Sans TC Beta",
    "SimHei",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.9
plt.rcParams["grid.alpha"] = 0.35
plt.rcParams["grid.linestyle"] = "--"


def _read_fds_csv(path: Path) -> pd.DataFrame:
    """讀取 FDS 輸出 CSV（第 1 列為單位、第 2 列為欄名）。"""
    df = pd.read_csv(path, skiprows=[0])
    df.columns = [str(c).strip() for c in df.columns]
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _parse_amplitudes_inp(amp_inp_path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """解析 Abaqus `abaqus_blast_amplitudes.inp` 內所有 `*AMPLITUDE` 曲線。"""
    amps: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    cur_name: str | None = None
    cur_nums: list[float] = []

    def _flush() -> None:
        if cur_name and len(cur_nums) >= 2:
            arr = np.array(cur_nums[: (len(cur_nums) // 2) * 2], dtype=np.float64).reshape(-1, 2)
            amps[cur_name] = (arr[:, 0], arr[:, 1])

    for raw in amp_inp_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("**"):
            continue
        if line.startswith("*"):
            _flush()
            cur_name = None
            cur_nums = []
            if line.upper().startswith("*AMPLITUDE"):
                m = re.search(r"NAME\s*=\s*([^,\s]+)", line, re.IGNORECASE)
                if m:
                    cur_name = m.group(1)
        elif cur_name is not None:
            for tok in line.split(","):
                t = tok.strip()
                if t:
                    cur_nums.append(float(t))
    _flush()
    return amps


# =============================================================================
# Kingery-Bulmash (1984) / UFC 3-340-02 經驗公式（自由場球形 & 半球地表爆）
# 參考：Kingery & Bulmash (1984), ARBRL-TR-02555; Kinney & Graham (1985)
# =============================================================================
def kingery_bulmash_spherical_pso_kpa(z: np.ndarray | float) -> np.ndarray:
    """Kinney & Graham (1985) / Kingery-Bulmash 自由場球形 TNT 入射超壓 P_so (kPa)，Z (m/kg^1/3)。"""
    z_arr = np.asarray(z, dtype=np.float64)
    p0 = 101.325  # kPa
    num = 808.0 * (1.0 + (z_arr / 4.5) ** 2)
    den = (
        np.sqrt(1.0 + (z_arr / 0.048) ** 2)
        * np.sqrt(1.0 + (z_arr / 0.32) ** 2)
        * np.sqrt(1.0 + (z_arr / 1.35) ** 2)
    )
    return p0 * num / den


def kingery_bulmash_hemispherical_pso_kpa(z: np.ndarray | float) -> np.ndarray:
    """半球地表爆（地面反射等效當量 W_eff = 1.8 W）入射超壓 P_so (kPa)。"""
    z_arr = np.asarray(z, dtype=np.float64)
    # 依 UFC 3-340-02，剛性地表反射等效藥量約為 1.8 倍（Z_eff = Z / 1.8^(1/3)）
    return kingery_bulmash_spherical_pso_kpa(z_arr / (1.8 ** (1.0 / 3.0)))


def kingery_bulmash_arrival_time_ms(
    z: np.ndarray | float,
    w_kg: float = 1.0,
    *,
    c0_m_s: float = 340.0,
    hemispherical: bool = False,
) -> np.ndarray:
    """依衝擊波速度積分計算波前到達時間 t_a (ms)：dt/dR = 1 / (c0 * sqrt(1 + 6*P_so/(7*P0)))。"""
    z_targets = np.asarray(z, dtype=np.float64)
    z_grid = np.linspace(0.0527, float(np.max(z_targets)) * 1.05, 4000)
    pso = (
        kingery_bulmash_hemispherical_pso_kpa(z_grid)
        if hemispherical
        else kingery_bulmash_spherical_pso_kpa(z_grid)
    )
    mach = np.sqrt(1.0 + (6.0 * pso) / (7.0 * 101.325))
    inv_u = 1.0 / (c0_m_s * mach)
    dz = np.diff(z_grid)
    t_s = np.concatenate([[0.0], np.cumsum(0.5 * (inv_u[:-1] + inv_u[1:]) * dz)]) * (w_kg ** (1.0 / 3.0))
    return np.interp(z_targets, z_grid, t_s * 1000.0)


# =============================================================================
# Fig 1: 多物理模式閉環耦合系統架構圖
# =============================================================================
def generate_fig01_architecture(out_path: Path, metrics: dict[str, Any]) -> None:
    fig, ax = plt.subplots(figsize=(13.5, 6.8), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    ax.text(
        50,
        53.2,
        "火場模擬數位孿生之多物理模式閉環耦合架構（屏東明揚工廠實例驗證）",
        ha="center",
        va="center",
        fontsize=15.5,
        fontweight="bold",
        color="#1a252f",
    )
    ax.text(
        50,
        49.8,
        "FDS 6.11.1  →  爆炸觸發與 TNT 換算  →  BlastFOAM v6.2.0  →  空間映射  →  Abaqus/Explicit 2026  →  FDS 動態閉環回饋",
        ha="center",
        va="center",
        fontsize=10.2,
        color="#4a5568",
    )

    def draw_box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str) -> None:
        box = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.6,rounding_size=1.4",
            facecolor=fc,
            edgecolor=ec,
            linewidth=2.0,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="top", fontsize=10.8, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + h - 5.6, body, ha="center", va="top", fontsize=8.8, color="#222222", linespacing=1.42)

    def draw_arrow(p1: tuple[float, float], p2: tuple[float, float], label: str, rad: float = 0.0, dy: float = 1.6, color: str = "#2c3e50") -> None:
        arr = patches.FancyArrowPatch(
            p1,
            p2,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=8,head_width=4.5",
            linewidth=2.0,
            color=color,
        )
        ax.add_patch(arr)
        mx = 0.5 * (p1[0] + p2[0])
        my = 0.5 * (p1[1] + p2[1]) + dy
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=color, alpha=0.92, linewidth=0.9),
        )

    # 上排三階段
    draw_box(
        3,
        29,
        26,
        16,
        "Stage 1：FDS 6.11.1 火場模擬",
        "• 明揚 3D 廠房 (12 網格, 180 s)\n"
        "• C40-P (C16H32O4) 燃燒與氣雲累積\n"
        "• 輸出：3D 溫度/O$_2$/燃料 PLOT3D\n"
        f"• 基準峰值 HRR：{metrics['base_peak_hrr_mw']:.1f} MW",
        "#fff5eb",
        "#c05621",
    )
    draw_box(
        37,
        29,
        26,
        16,
        "爆炸觸發判定與 TNT 換算",
        "• 自動掃描 3D 網格濃度/O$_2$/溫度\n"
        f"• 觸發時刻：t = {metrics['t_explosion']:.2f} s\n"
        f"• 氣雲：{metrics['cloud_vol']:.1f} m³ ({metrics['fuel_mass']:.2f} kg)\n"
        f"• 等效 TNT：W = {metrics['w_tnt']:.2f} kg (T={metrics['t_amb_c']:.0f}°C)",
        "#fefcbf",
        "#975a16",
    )
    draw_box(
        71,
        29,
        26,
        16,
        "Stage 2：BlastFOAM v6.2.0",
        "• Docker 6 核心平行 + AMR 加密\n"
        f"• 模擬時長：0 ~ 25 ms ({metrics['n_vtk']} 幀 VTK)\n"
        f"• 2F 樓板 {metrics['slab_peak_kpa']:.1f} kPa / 北牆 {metrics['north_peak_kpa']:.1f} kPa\n"
        f"• 東牆反射放大 {metrics['ref_ratio']:.2f}× ({metrics['ref_kpa']:.1f} kPa)",
        "#ebf8ff",
        "#2b6cb0",
    )

    # 下排三階段
    draw_box(
        71,
        6,
        26,
        16,
        "Stage 3：雙場空間映射層",
        f"• FDS 溫度場 ({metrics['temp_min_c']:.0f} ~ {metrics['temp_max_c']:.0f} °C)\n"
        f"• BlastFOAM 牆面超壓 ({metrics['n_load_zones']} 分區)\n"
        f"• cKDTree 次分米對位 ({metrics['nn_min_cm']:.1f}–{metrics['nn_max_cm']:.1f} cm)\n"
        "• 輸出：多材質子結構 .inp",
        "#faf5ff",
        "#6b46c1",
    )
    draw_box(
        37,
        6,
        26,
        16,
        "Stage 3→4：Abaqus 2026 Explicit",
        "• 1F 東北角 442 節點 / 487 單元\n"
        "• Eurocode 2/3 高溫折減 + *MPC PIN\n"
        f"• 6 mm 玻璃窗真實碎裂：{metrics['glass_del']}/{metrics['glass_tot']} ({metrics['glass_pct']:.1f}%)\n"
        f"• max U = {metrics['max_u_mm']:.1f} mm, Mises = {metrics['max_mises_mpa']:.1f} MPa",
        "#fff5f5",
        "#c53030",
    )
    draw_box(
        3,
        6,
        26,
        16,
        "Stage 4：FDS 180 s 動態閉環",
        f"• timed_breach 於 t = {metrics['t_explosion']:.2f} s 觸發\n"
        f"• 自動開啟 {metrics['n_holes']} 處破窗 &HOLE ({metrics['breach_area_m2']:.1f} m²)\n"
        f"• 閉環峰值 HRR：{metrics['post_peak_hrr_mw']:.1f} MW ({metrics['hrr_gain_pct']:+.1f}%)\n"
        f"• 1F 火區最高升溫 +{metrics['max_temp_surge_c']:.1f} °C",
        "#f0fff4",
        "#2f855a",
    )

    # 箭頭連接
    draw_arrow((29.5, 37), (36.5, 37), "PLOT3D / DEVC", dy=2.2, color="#975a16")
    draw_arrow((63.5, 37), (70.5, 37), "trigger.json\ntnt_params.json", dy=2.8, color="#2b6cb0")
    draw_arrow((84, 28.5), (84, 22.5), f"{metrics['n_vtk']} 幀壁面 VTK", dy=0.0, color="#6b46c1")
    draw_arrow((70.5, 14), (63.5, 14), "雙場 .inp", dy=2.0, color="#c53030")
    draw_arrow((36.5, 14), (29.5, 14), "ODB → STL\ndamage_summary", dy=2.6, color="#2f855a")
    draw_arrow((16, 22.5), (16, 28.5), f"幾何更新閉環\n({metrics['n_holes']} 處 &HOLE)", dy=0.0, color="#2f855a")

    # 跨階段溫度場直連箭頭（FDS -> Stage 3）
    arr_temp = patches.FancyArrowPatch(
        (29.2, 30.8),
        (70.8, 21.6),
        connectionstyle="arc3,rad=0.05",
        arrowstyle="-|>,head_length=7,head_width=4",
        linewidth=1.6,
        linestyle="--",
        color="#d69e2e",
    )
    ax.add_patch(arr_temp)
    ax.text(
        50.0,
        25.8,
        f"FDS 爆炸時刻 3D 高溫場直接映射 (t = {metrics['t_explosion']:.2f} s, {metrics['temp_min_c']:.0f} ~ {metrics['temp_max_c']:.0f} °C)",
        ha="center",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color="#975a16",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#fffff0", edgecolor="#d69e2e", alpha=0.96),
    )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# Fig 2: 明揚 1F 東北角多材質子結構有限元素模型與破窗位置圖
# =============================================================================
def generate_fig02_substructure(
    out_path: Path,
    mesh_inp: Path,
    damage_json: Path,
    exp_xyz: tuple[float, float, float],
) -> None:
    mesh = load_abaqus_inp_mesh(mesh_inp)
    dmg = json.loads(damage_json.read_text(encoding="utf-8"))
    deleted_set = set(int(e) for e in dmg.get("deleted_element_ids", []))
    node_map = {int(nid): coord for nid, coord in zip(mesh.node_ids, mesh.node_coords)}
    elem_conn = {int(eid): conn for eid, conn in zip(mesh.elem_ids, mesh.elem_connectivity)}

    fig = plt.figure(figsize=(12.8, 6.2), dpi=300)
    ax = fig.add_subplot(111, projection="3d")

    style_map = {
        "WALL_NORTH": ("#cbd5e0", "#4a5568", 0.55, "北側 RC 外牆 (200 mm, 43 單元)"),
        "WALL_EAST": ("#a0aec0", "#2d3748", 0.55, "東側 RC 外牆 (200 mm, 19 單元)"),
        "SLAB_2F": ("#e2e8f0", "#718096", 0.30, "2F RC 樓板 (200 mm, 231 單元)"),
    }
    legend_handles = []

    for set_name, (fc, ec, alpha, label) in style_map.items():
        polys = [
            [node_map[nid] for nid in elem_conn[eid]]
            for eid in mesh.elsets.get(set_name, [])
            if eid in elem_conn and len(elem_conn[eid]) >= 3
        ]
        if polys:
            coll = Poly3DCollection(polys, facecolors=fc, edgecolors=ec, linewidths=0.45, alpha=alpha)
            ax.add_collection3d(coll)
            legend_handles.append(patches.Patch(facecolor=fc, edgecolor=ec, alpha=min(alpha + 0.25, 1.0), label=label))

    # 玻璃窗：分「完好」與「Abaqus 碎裂刪除 (22 單元)」
    glass_ok = []
    glass_del = []
    for eid in mesh.elsets.get("GLASS_WINDOWS", []):
        pts = [node_map[nid] for nid in elem_conn[eid]]
        if eid in deleted_set:
            glass_del.append(pts)
        else:
            glass_ok.append(pts)

    if glass_ok:
        ax.add_collection3d(
            Poly3DCollection(glass_ok, facecolors="#63b3ed", edgecolors="#2b6cb0", linewidths=0.8, alpha=0.72)
        )
        legend_handles.append(
            patches.Patch(facecolor="#63b3ed", edgecolor="#2b6cb0", label=f"完好 6 mm 玻璃窗 ({len(glass_ok)} 單元)")
        )
    if glass_del:
        total_glass = len(glass_ok) + len(glass_del)
        del_pct = 100.0 * len(glass_del) / max(total_glass, 1)
        ax.add_collection3d(
            Poly3DCollection(glass_del, facecolors="#e53e3e", edgecolors="#742a2a", linewidths=1.1, alpha=0.88)
        )
        legend_handles.append(
            patches.Patch(
                facecolor="#e53e3e",
                edgecolor="#742a2a",
                label=f"Abaqus 碎裂破窗 ({len(glass_del)} 單元 / {del_pct:.1f}%)",
            )
        )

    # 鋼構柱與梁 (B31)
    for set_name, color, lw, label in [
        ("STEEL_COLUMNS", "#1a365d", 2.3, "1F 鋼構承重柱 (B31, 42 單元)"),
        ("STEEL_BEAMS", "#d69e2e", 1.5, "2F 鋼構主梁 (B31, 118 單元)"),
    ]:
        for eid in mesh.elsets.get(set_name, []):
            pts = np.array([node_map[nid] for nid in elem_conn[eid]])
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=color, linewidth=lw, alpha=0.9)
        legend_handles.append(plt.Line2D([0], [0], color=color, lw=lw + 0.5, label=label))

    # 固接基礎節點與爆心
    base_nids = mesh.nsets.get("FIXED_BASE", [])
    if base_nids:
        bpts = np.array([node_map[nid] for nid in base_nids if nid in node_map])
        ax.scatter(bpts[:, 0], bpts[:, 1], bpts[:, 2], c="#2f855a", s=16, marker="^", label="固接柱腳/牆基 (ENCASTRE)")
        legend_handles.append(
            plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#2f855a", markersize=7, label="固接基礎 (FIXED_BASE)")
        )

    ax.scatter([exp_xyz[0]], [exp_xyz[1]], [exp_xyz[2]], c="#dd6b20", edgecolor="black", s=240, marker="*", zorder=10)
    legend_handles.append(
        plt.Line2D(
            [0],
            [0],
            marker="*",
            color="w",
            markerfacecolor="#dd6b20",
            markeredgecolor="black",
            markersize=12,
            label=f"爆炸中心 ({exp_xyz[0]:.1f}, {exp_xyz[1]:.1f}, {exp_xyz[2]:.2f})",
        )
    )

    ax.set_xlim(249.5, 271.5)
    ax.set_ylim(167.0, 179.2)
    ax.set_zlim(-0.4, 3.3)
    ax.set_box_aspect((21.0, 11.5, 4.2))
    ax.view_init(elev=22, azim=-128)
    ax.set_xlabel("X (m)", labelpad=8)
    ax.set_ylabel("Y (m)", labelpad=8)
    ax.set_zlabel("Z (m)", labelpad=6)
    ax.set_title(
        "明揚 1F 東北角多材質子結構有限元素模型與 Abaqus 破窗位置（442 節點 / 487 單元，窗框 *MPC PIN 鉸接）",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(1.02, 0.98), fontsize=8.6, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# Fig 3: Stage 1 火場演化與爆炸觸發自動判定時序圖
# =============================================================================
def generate_fig03_stage1_trigger(
    out_path: Path,
    base_hrr_csv: Path,
    base_devc_csv: Path,
    trigger_json: Path,
    tnt_json: Path,
) -> None:
    hrr = _read_fds_csv(base_hrr_csv)
    devc = _read_fds_csv(base_devc_csv)
    trig = json.loads(trigger_json.read_text(encoding="utf-8"))
    tnt = json.loads(tnt_json.read_text(encoding="utf-8"))
    t_exp = float(trig["t_explosion"])
    w_tnt = float(tnt["W_tnt_kg"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.2, 7.6), dpi=300, sharex=True)

    # 上圖：HRR 與 1F 東北角溫度
    ax1_r = ax1.twinx()
    l1 = ax1.plot(hrr["Time"], hrr["HRR"] / 1000.0, color="#c53030", lw=2.3, label="全廠總熱釋放率 HRR (MW)")
    l2 = ax1_r.plot(devc["Time"], devc["temp_1F_NE1"], color="#dd6b20", lw=1.7, ls="-", label="1F 東北儲區溫度 temp_1F_NE1 (°C)")
    l3 = ax1_r.plot(devc["Time"], devc["temp_1F_NE2"], color="#d69e2e", lw=1.5, ls="--", label="1F 上層溫度 temp_1F_NE2 (°C)")
    ax1.axvline(t_exp, color="#1a365d", lw=1.8, ls=":")
    ax1.annotate(
        f"自動判定爆炸觸發\nt = {t_exp:.2f} s\n雲團 = {trig['cloud_volume_m3']:.1f} m³\nW_TNT = {w_tnt:.2f} kg",
        xy=(t_exp, 83.0),
        xytext=(6.0, 122.0),
        fontsize=8.8,
        fontweight="bold",
        color="#1a365d",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ebf8ff", edgecolor="#2b6cb0"),
        arrowprops=dict(arrowstyle="->", color="#1a365d", lw=1.5),
    )
    ax1.set_ylabel("熱釋放率 HRR (MW)", color="#c53030", fontweight="bold")
    ax1_r.set_ylabel("氣體溫度 (°C)", color="#b7791f", fontweight="bold")
    ax1.set_title("Stage 1：明揚基準火場演化與 1F 東北角爆炸觸發判定（0 ~ 180 s）", fontsize=12.8, fontweight="bold")
    ax1.grid(True)
    lines = l1 + l2 + l3
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=8.8)

    # 下圖：燃料體積分率與 O2 濃度
    ax2_r = ax2.twinx()
    f1 = ax2.plot(devc["Time"], devc["fuel_1F_NE1"] * 100.0, color="#6b46c1", lw=2.0, label="C16H32O4 燃料濃度 fuel_1F_NE1 (vol%)")
    f2 = ax2.plot(devc["Time"], devc["fuel_1F_NE3"] * 100.0, color="#9f7aea", lw=1.6, ls="--", label="C16H32O4 燃料濃度 fuel_1F_NE3 (vol%)")
    o1 = ax2_r.plot(devc["Time"], devc["o2_1F_NE1"] * 100.0, color="#2b6cb0", lw=1.9, label="氧氣濃度 o2_1F_NE1 (vol%)")
    o2 = ax2_r.axhline(12.0, color="#2b6cb0", lw=1.2, ls="-.", alpha=0.75, label="最低助燃氧氣門檻 LOC = 12 vol%")
    ax2.axvline(t_exp, color="#1a365d", lw=1.8, ls=":")
    ax2.axvspan(t_exp - 2.0, t_exp + 2.0, color="#fed7d7", alpha=0.45)

    ax2.set_xlabel("火災模擬時間 Time (s)", fontweight="bold")
    ax2.set_ylabel("C40-P 燃料體積分率 (vol%)", color="#6b46c1", fontweight="bold")
    ax2_r.set_ylabel("氧氣體積分率 O$_2$ (vol%)", color="#2b6cb0", fontweight="bold")
    ax2_r.set_ylim(-1.0, 23.0)
    ax2.grid(True)
    lines2 = f1 + f2 + o1 + [o2]
    ax2.legend(lines2, [l.get_label() for l in lines2], loc="upper right", fontsize=8.6)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# Fig 4 + Table 2: Kingery-Bulmash 理論 vs. BlastFOAM 實測驗證圖
# =============================================================================
def generate_fig04_kingery_bulmash(
    out_path: Path,
    table_csv_path: Path,
    tnt_json: Path,
    blast_summary_json: Path,
) -> tuple[pd.DataFrame, dict[str, float]]:
    tnt = json.loads(tnt_json.read_text(encoding="utf-8"))
    w_kg = float(tnt["W_tnt_kg"])
    w13 = w_kg ** (1.0 / 3.0)
    t_amb = float(tnt["T_ambient"])
    c0_hot = math.sqrt(1.4 * 287.05 * t_amb)

    # 直接由 blast_mapping_summary.json 動態讀取 BlastFOAM 0~25 ms 實測探針數據
    summary = json.loads(blast_summary_json.read_text(encoding="utf-8"))
    probe_map = {int(p["probe_id"]): p for p in summary.get("active_probes", [])}

    def _avg_probes(ids: list[int]) -> tuple[float, float]:
        pts = [probe_map[i] for i in ids if i in probe_map]
        p_avg = float(np.mean([float(p["peak_overpressure_kPa"]) for p in pts]))
        t_avg = float(np.mean([float(p["arrival_peak_ms"]) for p in pts]))
        return round(p_avg, 2), round(t_avg, 2)

    p3, t3 = _avg_probes([0, 1, 2, 3])
    p6, t6 = _avg_probes([5, 6, 8])
    p10_free, t10_free = _avg_probes([11, 13])
    p10_ref, t10_ref = _avg_probes([10])
    ref_ratio = p10_ref / max(p10_free, 1e-6)

    measured = [
        {"group": "自由場 R=3.0 m (Probes 0-3 平均)", "R_m": 3.0, "P_kPa": p3, "ta_ms": t3, "type": "free"},
        {"group": "自由場 R=6.0 m (Probes 5,6,8 平均)", "R_m": 6.0, "P_kPa": p6, "ta_ms": t6, "type": "free"},
        {"group": "自由場 R=10.0 m (Probes 11,13 平均)", "R_m": 10.0, "P_kPa": p10_free, "ta_ms": t10_free, "type": "free"},
        {"group": "東牆前反射 R=10.0 m (Probe 10)", "R_m": 10.0, "P_kPa": p10_ref, "ta_ms": t10_ref, "type": "reflected"},
    ]

    rows = []
    for m in measured:
        z = m["R_m"] / w13
        p_sph = float(kingery_bulmash_spherical_pso_kpa(z))
        p_hem = float(kingery_bulmash_hemispherical_pso_kpa(z))
        ta_std = float(kingery_bulmash_arrival_time_ms(z, w_kg, c0_m_s=340.0, hemispherical=False))
        ta_hot = float(kingery_bulmash_arrival_time_ms(z, w_kg, c0_m_s=c0_hot, hemispherical=False))
        err_p_sph = (m["P_kPa"] - p_sph) / p_sph * 100.0
        err_ta_hot = (m["ta_ms"] - ta_hot) / ta_hot * 100.0
        rows.append(
            {
                "測點群組": m["group"],
                "距離 R (m)": m["R_m"],
                "比例距離 Z (m/kg^1/3)": round(z, 3),
                "KB 球形理論超壓 (kPa)": round(p_sph, 2),
                "KB 地表爆理論超壓 (kPa)": round(p_hem, 2),
                "BlastFOAM 實測超壓 (kPa)": m["P_kPa"],
                "相對球形誤差 (%)": round(err_p_sph, 1),
                "KB 常溫到達時間 (ms)": round(ta_std, 2),
                "KB 火場高溫到達時間 (ms)": round(ta_hot, 2),
                "BlastFOAM 實測峰值時間 (ms)": m["ta_ms"],
                "到達時間誤差_vs高溫 (%)": round(err_ta_hot, 1),
            }
        )
    df_val = pd.DataFrame(rows)
    df_val.to_csv(table_csv_path, index=False, encoding="utf-8-sig")

    z_curve = np.logspace(np.log10(1.8), np.log10(13.0), 300)
    p_sph_c = kingery_bulmash_spherical_pso_kpa(z_curve)
    p_hem_c = kingery_bulmash_hemispherical_pso_kpa(z_curve)
    ta_std_c = kingery_bulmash_arrival_time_ms(z_curve, w_kg, c0_m_s=340.0)
    ta_hot_c = kingery_bulmash_arrival_time_ms(z_curve, w_kg, c0_m_s=c0_hot)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300)

    # 左圖：P_so vs Z (對數座標)
    ax1.loglog(z_curve, p_hem_c, color="#718096", lw=1.8, ls="--", label="Kingery-Bulmash 地表半球爆 (W_eff=1.8W)")
    ax1.loglog(z_curve, p_sph_c, color="#2b6cb0", lw=2.3, label="Kingery-Bulmash 自由場球形爆 (基準理論)")
    free_pts = [m for m in measured if m["type"] == "free"]
    ref_pts = [m for m in measured if m["type"] == "reflected"]
    ax1.scatter(
        [m["R_m"] / w13 for m in free_pts],
        [m["P_kPa"] for m in free_pts],
        c="#e53e3e",
        s=95,
        zorder=6,
        edgecolor="black",
        label="BlastFOAM 實測自由場 (R=3, 6, 10 m)",
    )
    ax1.scatter(
        [m["R_m"] / w13 for m in ref_pts],
        [m["P_kPa"] for m in ref_pts],
        c="#dd6b20",
        marker="D",
        s=95,
        zorder=7,
        edgecolor="black",
        label=f"BlastFOAM 東牆正前反射 (R=10 m, {ref_ratio:.2f}×)",
    )
    ann_pos = {
        3.0: (2.05, 44.0),
        6.0: (4.15, 29.0),
        10.0: (6.3, 5.4),
    }
    for m in free_pts:
        z = m["R_m"] / w13
        tx, ty = ann_pos.get(m["R_m"], (z * 1.05, m["P_kPa"] * 1.15))
        ax1.annotate(
            f"R={m['R_m']:.0f}m: {m['P_kPa']:.1f} kPa",
            xy=(z, m["P_kPa"]),
            xytext=(tx, ty),
            fontsize=8.3,
            fontweight="bold",
            color="#9b2c2c",
            arrowprops=dict(arrowstyle="->", color="#9b2c2c", lw=0.9),
        )
    ax1.annotate(
        f"東牆反射 {p10_ref:.1f} kPa\n({ref_ratio:.2f}× 放大)",
        xy=(10.0 / w13, p10_ref),
        xytext=(4.8, 12.2),
        fontsize=8.4,
        fontweight="bold",
        color="#c05621",
        arrowprops=dict(arrowstyle="->", color="#c05621", lw=1.3),
    )
    ax1.set_ylim(4.0, 460.0)
    ax1.set_xlabel("比例距離 Z = R / W^(1/3)  (m / kg^(1/3))", fontweight="bold")
    ax1.set_ylabel("峰值超壓 P_so  (kPa)", fontweight="bold")
    ax1.set_title("(a) 峰值超壓隨比例距離衰減驗證", fontsize=11.8, fontweight="bold")
    ax1.grid(True, which="both")
    ax1.legend(loc="lower left", fontsize=8.0)

    # 右圖：到達時間 vs Z
    ax2.plot(z_curve, ta_std_c, color="#2b6cb0", lw=1.9, ls="--", label="Kingery-Bulmash 常溫到達時間 (20 °C, c$_0$=340 m/s)")
    ax2.plot(z_curve, ta_hot_c, color="#2f855a", lw=2.3, label=f"火場高溫理論到達時間 ({t_amb-273.15:.0f} °C, c$_0$={c0_hot:.0f} m/s)")
    ax2.scatter(
        [m["R_m"] / w13 for m in free_pts],
        [m["ta_ms"] for m in free_pts],
        c="#e53e3e",
        s=95,
        zorder=6,
        edgecolor="black",
        label="BlastFOAM 高溫空氣實測峰值抵達時間",
    )
    for m in free_pts:
        z = m["R_m"] / w13
        ax2.annotate(
            f"{m['ta_ms']:.1f} ms",
            xy=(z, m["ta_ms"]),
            xytext=(z + 0.35, m["ta_ms"] - 1.3),
            fontsize=8.6,
            fontweight="bold",
            color="#9b2c2c",
        )
    ax2.set_xlabel("比例距離 Z = R / W^(1/3)  (m / kg^(1/3))", fontweight="bold")
    ax2.set_ylabel("衝擊波抵達時間 t_a  (ms)", fontweight="bold")
    ax2.set_title("(b) 衝擊波高溫傳播抵達時間驗證", fontsize=11.8, fontweight="bold")
    ax2.set_xlim(1.5, 12.0)
    ax2.set_ylim(0, 30)
    ax2.grid(True)
    ax2.legend(loc="upper left", fontsize=8.2)

    fig.suptitle(
        f"Stage 2 爆炸模式精度驗證：Kingery-Bulmash 經驗公式 vs. BlastFOAM (W_TNT = {w_kg:.2f} kg, T = {t_amb-273.15:.0f} °C)",
        fontsize=13.0,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return df_val, {"ref_kpa": p10_ref, "ref_ratio": ref_ratio}


# =============================================================================
# Fig 5: Stage 2 關鍵結構面超壓與衝量歷時曲線 (0 ~ 25 ms)
# =============================================================================
def generate_fig05_wall_histories(
    out_path: Path,
    amp_inp: Path,
    ov_csv: Path,
) -> None:
    amps = _parse_amplitudes_inp(amp_inp)
    ov_df = pd.read_csv(ov_csv)

    # 選出四大面壓構件各自的峰值代表分區
    comp_cfg = [
        ("SLAB_2F", "2F 樓板正上方峰值區 (SLAB_2F)", "#c53030"),
        ("WALL_NORTH", "北側 RC 外牆正衝區 (WALL_NORTH)", "#2b6cb0"),
        ("GLASS_WINDOWS", "北側 6 mm 玻璃窗區 (GLASS_WINDOWS)", "#dd6b20"),
        ("WALL_EAST", "東側外牆反射區 (WALL_EAST)", "#2f855a"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.3), dpi=300, gridspec_kw={"width_ratios": [1.45, 1.0]})

    all_ps_kpa: list[float] = []
    for prefix, label, color in comp_cfg:
        # 找該構件峰值最高之 AMP_
        best_name = None
        best_peak = -1.0
        for name, (ts, ps) in amps.items():
            if name.startswith(f"AMP_{prefix}_"):
                pk = float(np.max(ps))
                if pk > best_peak:
                    best_peak = pk
                    best_name = name
        if best_name is None:
            continue
        ts, ps = amps[best_name]
        mask_25 = ts <= 0.0255
        ax1.plot(ts[mask_25] * 1000.0, ps[mask_25] / 1000.0, color=color, lw=2.2, label=f"{label} | 峰值={best_peak/1000:.1f} kPa")
        all_ps_kpa.extend((ps[mask_25] / 1000.0).tolist())

    ax1.axhline(0.0, color="black", lw=0.9, ls="--", alpha=0.6)
    ax1.set_xlabel("爆炸後時間 (ms)", fontweight="bold")
    ax1.set_ylabel("結構面超壓 Overpressure (kPa)", fontweight="bold")
    ax1.set_title("(a) 各結構構件受爆峰值分區超壓時程（高溫 0–25 ms VTK）", fontsize=11.4, fontweight="bold")
    ax1.set_xlim(0, 25.2)
    y_lo = min(-20.0, (min(all_ps_kpa) - 5.0) if all_ps_kpa else -20.0)
    y_hi = max(64.0, (max(all_ps_kpa) * 1.15) if all_ps_kpa else 64.0)
    ax1.set_ylim(y_lo, y_hi)
    ax1.grid(True)
    ax1.legend(loc="upper right", fontsize=8.3)

    # 右圖：各構件單元最大超壓與最大衝量對照
    ov_df["comp"] = ov_df["zone_id"].apply(lambda s: str(s).split("_X")[0])
    order = ["SLAB_2F", "WALL_NORTH", "GLASS_WINDOWS", "WALL_EAST"]
    labels_cn = ["2F 樓板\n(SLAB_2F)", "北側 RC 牆\n(WALL_NORTH)", "玻璃窗\n(GLASS)", "東側 RC 牆\n(WALL_EAST)"]
    peaks = [float(ov_df[ov_df["comp"] == c]["peak_overpressure_kPa"].max()) for c in order]
    imps = [float(ov_df[ov_df["comp"] == c]["max_impulse_Pa_s"].max()) for c in order]

    x = np.arange(len(order))
    w = 0.36
    b1 = ax2.bar(x - w / 2, peaks, width=w, color="#3182ce", edgecolor="#1a365d", label="單元峰值超壓 (kPa)")
    b2 = ax2.bar(x + w / 2, imps, width=w, color="#ed8936", edgecolor="#9c4221", label="最大正相衝量 (Pa·s)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 2.5, f"{h:.1f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels_cn, fontsize=8.8)
    ax2.set_ylabel("數值 (kPa / Pa·s)", fontweight="bold")
    ax2.set_title("(b) 各構件最大超壓與累積衝量比較", fontsize=11.4, fontweight="bold")
    ax2.set_ylim(0, max(max(peaks), max(imps)) * 1.18)
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("Stage 2 → Stage 3：BlastFOAM 25 ms 建築壁面爆炸載荷時空演化", fontsize=13.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# Fig 6: Stage 3 三模式空間對位與溫壓雙場映射圖（300 DPI 整合升級版）
# =============================================================================
def generate_fig06_alignment_and_mapping(
    out_path: Path,
    mesh_inp: Path,
    temp_csv: Path,
    ov_csv: Path,
    blast_case_dir: Path,
    exp_xyz: tuple[float, float, float],
) -> None:
    mesh = load_abaqus_inp_mesh(mesh_inp)
    tdf = pd.read_csv(temp_csv)
    odf = pd.read_csv(ov_csv)
    _, ov_snaps, _ = load_wall_vtk_snapshots(blast_case_dir)
    vtk_pts = ov_snaps[-1][0]
    rng = np.random.default_rng(42)
    vtk_sub = vtk_pts[rng.choice(len(vtk_pts), size=min(4500, len(vtk_pts)), replace=False)]

    # 動態計算殼單元四大構件平均對位誤差 (cm) 與溫壓範圍
    odf["comp"] = odf["zone_id"].apply(lambda s: str(s).split("_X")[0])
    shell_comps = ["GLASS_WINDOWS", "SLAB_2F", "WALL_NORTH", "WALL_EAST"]
    comp_nn_cm = [float(odf[odf["comp"] == c]["dist_to_vtk_m"].mean()) * 100.0 for c in shell_comps if (odf["comp"] == c).any()]
    nn_min_cm = min(comp_nn_cm) if comp_nn_cm else 0.0
    nn_max_cm = max(comp_nn_cm) if comp_nn_cm else 0.0
    t_min_c, t_max_c = float(tdf["temp_C"].min()), float(tdf["temp_C"].max())
    p_max_kpa = float(odf["peak_overpressure_kPa"].max())

    fig = plt.figure(figsize=(15.2, 5.4), dpi=300)

    # (a) XY 平面次分米對位檢核
    ax1 = fig.add_subplot(131)
    ax1.scatter(vtk_sub[:, 0], vtk_sub[:, 1], s=3, c="#90cdf4", alpha=0.55, label="BlastFOAM 牆面 VTK")
    ax1.scatter(mesh.node_coords[:, 0], mesh.node_coords[:, 1], s=14, c="#dd6b20", alpha=0.9, label=f"Abaqus 結構節點 ({len(mesh.node_ids)})")
    ax1.scatter([exp_xyz[0]], [exp_xyz[1]], s=180, c="#e53e3e", edgecolor="black", marker="*", zorder=6, label="爆炸中心")
    ax1.set_title(f"(a) XY 平面空間對位（平均誤差 {nn_min_cm:.1f}–{nn_max_cm:.1f} cm）", fontsize=10.6, fontweight="bold")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_aspect("equal", adjustable="box")
    ax1.grid(True)
    ax1.legend(fontsize=7.8, loc="lower left")

    # (b) FDS -> Abaqus 3D 節點溫度場
    ax2 = fig.add_subplot(132, projection="3d")
    sc1 = ax2.scatter(tdf["x"], tdf["y"], tdf["z"], c=tdf["temp_C"], cmap="inferno", s=22, alpha=0.92)
    ax2.scatter([exp_xyz[0]], [exp_xyz[1]], [exp_xyz[2]], s=150, c="#00e5ff", edgecolor="black", marker="*", zorder=10)
    cb1 = fig.colorbar(sc1, ax=ax2, shrink=0.68, pad=0.08)
    cb1.set_label("FDS 映射溫度 (°C)", fontsize=8.8)
    ax2.view_init(elev=24, azim=-128)
    ax2.set_title(f"(b) FDS → Abaqus 節點溫度場 ({t_min_c:.0f}–{t_max_c:.0f} °C)", fontsize=10.6, fontweight="bold")
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    ax2.set_zlabel("Z (m)")

    # (c) BlastFOAM -> Abaqus 3D 結構面峰值超壓
    ax3 = fig.add_subplot(133, projection="3d")
    sc2 = ax3.scatter(odf["cx"], odf["cy"], odf["cz"], c=odf["peak_overpressure_kPa"], cmap="turbo", s=20, alpha=0.92)
    ax3.scatter([exp_xyz[0]], [exp_xyz[1]], [exp_xyz[2]], s=150, c="white", edgecolor="black", marker="*", zorder=10)
    cb2 = fig.colorbar(sc2, ax=ax3, shrink=0.68, pad=0.08)
    cb2.set_label("BlastFOAM 峰值超壓 (kPa)", fontsize=8.8)
    ax3.view_init(elev=24, azim=-128)
    ax3.set_title(f"(c) BlastFOAM → Abaqus 峰值超壓 (0–{p_max_kpa:.0f} kPa)", fontsize=10.6, fontweight="bold")
    ax3.set_xlabel("X (m)")
    ax3.set_ylabel("Y (m)")
    ax3.set_zlabel("Z (m)")

    fig.suptitle("Stage 3：FDS ＋ BlastFOAM → Abaqus 三模式空間對位與雙物理場映射驗證", fontsize=13.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# Fig 7: Stage 3->4 高溫材料折減與 Abaqus 結構動力破窗反應圖
# =============================================================================
def generate_fig07_abaqus_response(
    out_path: Path,
    odb_metrics_json: Path,
) -> None:
    data = json.loads(odb_metrics_json.read_text(encoding="utf-8"))
    hist = pd.DataFrame(data["time_history"])
    comps = data["components"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.4), dpi=300)

    # 左圖：Eurocode 2/3 & 6 mm 退火玻璃高溫強度折減曲線
    temps = np.linspace(20.0, 950.0, 200)
    ky_vals, _, kc_vals = compute_eurocode_reduction_factors(temps)
    glass_t = np.array([20.0, 300.0, 500.0, 700.0, 950.0])
    glass_k = np.array([1.0, 12.0 / 20.0, 5.0 / 20.0, 2.0 / 20.0, 2.0 / 20.0])

    ax1.plot(temps, kc_vals, color="#2b6cb0", lw=2.3, label="RC 混凝土受壓強度折減 k_c (Eurocode 2)")
    ax1.plot(temps, ky_vals, color="#2f855a", lw=2.3, ls="--", label="S355 結構鋼降伏折減 k_y (Eurocode 3)")
    ax1.plot(glass_t, glass_k, color="#dd6b20", lw=2.3, ls="-.", label="6 mm 退火玻璃抗拉折減 (20 → 2 MPa)")
    ax1.axvspan(76.2, 925.8, color="#fed7d7", alpha=0.28, label="明揚 FDS 映射溫度區間 (76–926 °C)")
    ax1.axvline(413.7, color="#9b2c2c", lw=1.4, ls=":", label="結構節點平均溫度 (414 °C)")
    ax1.set_xlabel("結構溫度 (°C)", fontweight="bold")
    ax1.set_ylabel("高溫強度保留係數 (相對於 20 °C)", fontweight="bold")
    ax1.set_title("(a) 火場高溫材料強度折減本構曲線", fontsize=11.5, fontweight="bold")
    ax1.set_xlim(0, 960)
    ax1.set_ylim(0, 1.08)
    ax1.grid(True)
    ax1.legend(loc="lower left", fontsize=8.0)

    # 右圖：Abaqus/Explicit 0-40 ms 位移歷時與破窗單元累積數
    ax2_r = ax2.twinx()
    l1 = ax2.plot(hist["time_ms"], hist["glass_max_u_mm"], color="#c53030", lw=2.4, marker="o", ms=3.8, label="玻璃窗最大位移 max |U| (mm)")
    l2 = ax2.plot(hist["time_ms"], hist["rc_max_u_mm"], color="#2b6cb0", lw=2.0, ls="--", marker="s", ms=3.5, label="RC 牆板最大位移 max |U| (mm)")
    l3 = ax2_r.step(hist["time_ms"], hist["glass_deleted_count"], where="post", color="#dd6b20", lw=2.3, label="累積碎裂刪除玻璃單元數 (共 34 單元)")
    ax2_r.fill_between(hist["time_ms"], 0, hist["glass_deleted_count"], step="post", color="#fbd38d", alpha=0.35)

    g_comp = comps["GLASS_WINDOWS"]
    g_del = int(g_comp["deleted_elements"])
    g_tot = int(g_comp["total_elements"])
    g_pct = float(g_comp["deleted_pct"])
    g_max_u = float(g_comp["max_displacement_mm"])
    g_mises = float(g_comp["max_mises_MPa"])

    first_fail = hist[hist["glass_deleted_count"] > 0]
    if not first_fail.empty:
        t_first = float(first_fail.iloc[0]["time_ms"])
        u_first = float(first_fail.iloc[0]["glass_max_u_mm"])
        ax2.annotate(
            f"首片玻璃碎裂\nt = {t_first:.1f} ms",
            xy=(t_first, u_first),
            xytext=(max(2.0, t_first - 12.0), max(u_first + 16.0, g_max_u * 0.55)),
            fontsize=8.6,
            fontweight="bold",
            color="#9b2c2c",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff5f5", edgecolor="#c53030"),
            arrowprops=dict(arrowstyle="->", color="#c53030", lw=1.4),
        )
    ax2_r.annotate(
        f"終態破窗 {g_del}/{g_tot} ({g_pct:.1f}%)\nmax U = {g_max_u:.1f} mm\nMises = {g_mises:.1f} MPa",
        xy=(float(hist["time_ms"].iloc[-1]), g_del),
        xytext=(21.5, max(g_del * 0.82, 2.0)),
        fontsize=8.3,
        fontweight="bold",
        color="#9c4221",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffaf0", edgecolor="#dd6b20"),
    )

    ax2.set_xlabel("Abaqus 顯式動力時間 (ms)", fontweight="bold")
    ax2.set_ylabel("結構最大位移 (mm)", color="#c53030", fontweight="bold")
    ax2_r.set_ylabel("碎裂刪除玻璃單元數 (個)", color="#c05621", fontweight="bold")
    ax2.set_title("(b) Abaqus/Explicit 2026 動力反應與漸進破窗歷程", fontsize=11.5, fontweight="bold")
    ax2.set_xlim(0, 41)
    ax2.set_ylim(0, max(g_max_u * 1.18, 20.0))
    ax2_r.set_ylim(0, max(g_del * 1.30, 5.0))
    ax2.grid(True)
    lines = l1 + l2 + l3
    ax2.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=8.0)

    fig.suptitle("Stage 3 → Stage 4：高溫軟化與爆炸衝擊下之 Abaqus 結構非線性反應", fontsize=13.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# Fig 8 + Table 3: Stage 4 破窗閉環前後火場劇變四合一對比圖
# =============================================================================
def _parse_post_blast_holes_info(post_fds_path: Path) -> tuple[int, float]:
    """從 Stage 4 閉環 FDS 檔解析動態 `&HOLE` 數量與總淨開口面積 (m²)。"""
    if not post_fds_path.exists():
        return 0, 0.0
    txt = post_fds_path.read_text(encoding="utf-8", errors="ignore")
    matches = re.findall(
        r"&HOLE\b[^\n/]*\bXB\s*=\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)",
        txt,
        flags=re.IGNORECASE,
    )
    total_area = 0.0
    for vals in matches:
        x1, x2, y1, y2, z1, z2 = (float(v) for v in vals)
        dims = sorted([abs(x2 - x1), abs(y2 - y1), abs(z2 - z1)])
        # 最薄維度為穿透牆厚 (0.5 m)，其餘兩維度乘積即開口淨面積
        total_area += dims[1] * dims[2]
    return len(matches), round(total_area, 2)


def generate_fig08_closed_loop_comparison(
    out_path: Path,
    table_csv_path: Path,
    base_hrr_csv: Path,
    post_hrr_csv: Path,
    base_devc_csv: Path,
    post_devc_csv: Path,
    t_exp: float,
    *,
    n_holes: int = 4,
    breach_area_m2: float = 8.1,
) -> tuple[pd.DataFrame, dict[str, float]]:
    h1 = _read_fds_csv(base_hrr_csv)
    h2 = _read_fds_csv(post_hrr_csv)
    d1 = _read_fds_csv(base_devc_csv)
    d2 = _read_fds_csv(post_devc_csv)

    # 計算 70~180 s 總釋放熱量 (MJ)
    mask1 = h1["Time"] >= t_exp
    mask2 = h2["Time"] >= t_exp
    e_base_mj = float(np.trapezoid(h1.loc[mask1, "HRR"], h1.loc[mask1, "Time"]) / 1000.0)
    e_post_mj = float(np.trapezoid(h2.loc[mask2, "HRR"], h2.loc[mask2, "Time"]) / 1000.0)

    base_peak_mw = float(h1["HRR"].max() / 1000.0)
    post_peak_mw = float(h2["HRR"].max() / 1000.0)
    hrr_gain_pct = (post_peak_mw - base_peak_mw) / base_peak_mw * 100.0

    # 對齊時間計算各測點破窗後最大變化
    m_d1 = d1[d1["Time"] >= t_exp]
    m_d2 = d2[d2["Time"] >= t_exp]

    t_ne4_base_max = float(m_d1["temp_1F_NE4"].max())
    t_ne4_post_max = float(m_d2["temp_1F_NE4"].max())
    t_ne3_base_max = float(m_d1["temp_1F_NE3"].max())
    t_ne3_post_max = float(m_d2["temp_1F_NE3"].max())
    t_2f_base_end = float(d1["temp_2F_A4"].iloc[-1])
    t_2f_post_end = float(d2["temp_2F_A4"].iloc[-1])
    o2_ne3_base_mean = float(m_d1["o2_1F_NE3"].mean() * 100.0)
    o2_ne3_post_mean = float(m_d2["o2_1F_NE3"].mean() * 100.0)
    o2_ne3_post_max = float(m_d2["o2_1F_NE3"].max() * 100.0)
    fuel_ne1_base_mean = float(m_d1["fuel_1F_NE1"].mean() * 100.0)
    fuel_ne1_post_mean = float(m_d2["fuel_1F_NE1"].mean() * 100.0)
    pres_base_max = float(m_d1["pres_fire"].max())
    pres_post_max = float(m_d2["pres_fire"].max())

    # 依時間軸線性內插計算 t=70..180s 最大同時點溫差（避免時間步微差導致列索引錯位）
    t_eval = d1["Time"].values
    t_ne4_post_interp = np.interp(t_eval, d2["Time"].values, d2["temp_1F_NE4"].values)
    diff_ne4 = t_ne4_post_interp - d1["temp_1F_NE4"].values
    post_mask_t = t_eval >= t_exp
    rel_idx = int(np.argmax(diff_ne4[post_mask_t]))
    surge_time_s = float(t_eval[post_mask_t][rel_idx])
    surge_post_c = float(t_ne4_post_interp[post_mask_t][rel_idx])
    max_temp_surge = float(diff_ne4[post_mask_t][rel_idx])

    table_rows = [
        ("全廠峰值熱釋放率 HRR (MW)", base_peak_mw, post_peak_mw, f"{post_peak_mw - base_peak_mw:+.1f} MW ({hrr_gain_pct:+.1f}%)"),
        ("破窗後總釋放熱量 70–180 s (MJ)", e_base_mj, e_post_mj, f"{e_post_mj - e_base_mj:+.0f} MJ ({(e_post_mj-e_base_mj)/e_base_mj*100:+.1f}%)"),
        ("1F 東北角峰值溫度 temp_1F_NE4 (°C)", t_ne4_base_max, t_ne4_post_max, f"{t_ne4_post_max - t_ne4_base_max:+.1f} °C"),
        ("1F 東北角峰值溫度 temp_1F_NE3 (°C)", t_ne3_base_max, t_ne3_post_max, f"{t_ne3_post_max - t_ne3_base_max:+.1f} °C"),
        ("1F 東北角最大同時點溫差 ΔT (°C)", 0.0, max_temp_surge, f"+{max_temp_surge:.1f} °C (t={surge_time_s:.0f} s)"),
        ("1F 氧氣平均濃度 o2_1F_NE3 (vol%)", o2_ne3_base_mean, o2_ne3_post_mean, f"{o2_ne3_post_mean - o2_ne3_base_mean:+.2f} vol% (峰值 {o2_ne3_post_max:.1f}%)"),
        ("1F 燃料平均殘留 fuel_1F_NE1 (vol%)", fuel_ne1_base_mean, fuel_ne1_post_mean, f"{fuel_ne1_post_mean - fuel_ne1_base_mean:+.2f} vol%"),
        ("1F 火區破窗後最大超壓 pres_fire (Pa)", pres_base_max, pres_post_max, f"{pres_post_max - pres_base_max:+.1f} Pa ({'復燃脈衝' if pres_post_max > pres_base_max else '洩壓'})"),
        ("2F 頂部終態溫度 temp_2F_A4 @180s (°C)", t_2f_base_end, t_2f_post_end, f"{t_2f_post_end - t_2f_base_end:+.1f} °C (側向排煙)"),
    ]
    col_post = f"閉環案（{n_holes} 處破窗 / {breach_area_m2:.1f} m²）"
    df_t3 = pd.DataFrame(table_rows, columns=["關鍵火場指標", "基準案（無破口）", col_post, "變化幅度與物理意義"])
    df_t3["基準案（無破口）"] = df_t3["基準案（無破口）"].round(2)
    df_t3[col_post] = df_t3[col_post].round(2)
    df_t3.to_csv(table_csv_path, index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.2), dpi=300)
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # (a) HRR 對比
    ax_a.plot(h1["Time"], h1["HRR"] / 1000.0, color="#4a5568", lw=2.0, ls="--", label=f"基準案（無破口）| 峰值={base_peak_mw:.1f} MW")
    ax_a.plot(h2["Time"], h2["HRR"] / 1000.0, color="#c53030", lw=2.3, label=f"閉環案（{breach_area_m2:.1f} m² 破窗）| 峰值={post_peak_mw:.1f} MW")
    t_common = h1["Time"].values
    h2_interp = np.interp(t_common, h2["Time"].values, h2["HRR"].values) / 1000.0
    h1_mw = h1["HRR"].values / 1000.0
    ax_a.fill_between(t_common, h1_mw, h2_interp, where=(t_common >= t_exp) & (h2_interp >= h1_mw), color="#feb2b2", alpha=0.45, label="破窗補氧增燃區間")
    ax_a.axvline(t_exp, color="#1a365d", lw=1.6, ls=":")
    peak_hrr_t = float(h2.loc[h2["HRR"].idxmax(), "Time"])
    ax_a.annotate(
        f"峰值變化 {hrr_gain_pct:+.1f}%\n({post_peak_mw-base_peak_mw:+.1f} MW)",
        xy=(peak_hrr_t, post_peak_mw),
        xytext=(max(80.0, peak_hrr_t - 45.0), max(post_peak_mw, base_peak_mw) * 1.02),
        fontsize=8.6,
        fontweight="bold",
        color="#9b2c2c",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff5f5", edgecolor="#c53030"),
        arrowprops=dict(arrowstyle="->", color="#c53030", lw=1.3),
    )
    ax_a.set_title("(a) 全廠總熱釋放率 HRR 對比", fontsize=11.4, fontweight="bold")
    ax_a.set_xlabel("模擬時間 (s)")
    ax_a.set_ylabel("熱釋放率 HRR (MW)")
    ax_a.set_ylim(0, max(base_peak_mw, post_peak_mw) * 1.18)
    ax_a.grid(True)
    ax_a.legend(loc="upper left", fontsize=8.0)

    # (b) 1F 東北角溫度對比
    ax_b.plot(d1["Time"], d1["temp_1F_NE4"], color="#718096", lw=1.8, ls="--", label="基準案 temp_1F_NE4 (無破口)")
    ax_b.plot(d2["Time"], d2["temp_1F_NE4"], color="#dd6b20", lw=2.3, label="閉環案 temp_1F_NE4 (破窗後)")
    ax_b.plot(d1["Time"], d1["temp_1F_NE3"], color="#a0aec0", lw=1.5, ls=":", label="基準案 temp_1F_NE3 (無破口)")
    ax_b.plot(d2["Time"], d2["temp_1F_NE3"], color="#c53030", lw=1.9, alpha=0.85, label="閉環案 temp_1F_NE3 (破窗後)")
    ax_b.axvline(t_exp, color="#1a365d", lw=1.6, ls=":")
    ax_b.annotate(
        f"破窗後二次增溫\n最高達 {t_ne4_post_max:.0f} °C\n(同時點 ΔT = +{max_temp_surge:.0f} °C)",
        xy=(surge_time_s, surge_post_c),
        xytext=(max(75.0, surge_time_s - 72.0), min(920.0, surge_post_c + 80.0)),
        fontsize=8.4,
        fontweight="bold",
        color="#9c4221",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffaf0", edgecolor="#dd6b20"),
        arrowprops=dict(arrowstyle="->", color="#dd6b20", lw=1.3),
    )
    ax_b.set_title("(b) 1F 東北角火區氣體溫度劇變對比", fontsize=11.4, fontweight="bold")
    ax_b.set_xlabel("模擬時間 (s)")
    ax_b.set_ylabel("氣體溫度 (°C)")
    ax_b.set_ylim(0, 1080)
    ax_b.grid(True)
    ax_b.legend(loc="upper left", fontsize=7.9)

    # (c) 1F 氧氣補入與未燃燃料消耗
    ax_c_r = ax_c.twinx()
    c1 = ax_c.plot(d1["Time"], d1["o2_1F_NE3"] * 100.0, color="#718096", lw=1.7, ls="--", label="基準案 O$_2$ (o2_1F_NE3)")
    c2 = ax_c.plot(d2["Time"], d2["o2_1F_NE3"] * 100.0, color="#2b6cb0", lw=2.2, label="閉環案 O$_2$ 破窗進氣 (o2_1F_NE3)")
    c3 = ax_c_r.plot(d1["Time"], d1["fuel_1F_NE1"] * 100.0, color="#b794f4", lw=1.7, ls="--", label="基準案未燃燃料 (fuel_1F_NE1)")
    c4 = ax_c_r.plot(d2["Time"], d2["fuel_1F_NE1"] * 100.0, color="#6b46c1", lw=2.1, label="閉環案燃料加速消耗 (fuel_1F_NE1)")
    ax_c.axvline(t_exp, color="#1a365d", lw=1.6, ls=":")
    ax_c.set_title("(c) 破窗進氣補氧 (O$_2$) 與積聚燃料 (C40-P) 消耗對比", fontsize=11.4, fontweight="bold")
    ax_c.set_xlabel("模擬時間 (s)")
    ax_c.set_ylabel("氧氣濃度 O$_2$ (vol%)", color="#2b6cb0", fontweight="bold")
    ax_c_r.set_ylabel("C16H32O4 燃料體積分率 (vol%)", color="#6b46c1", fontweight="bold")
    ax_c.set_ylim(-0.8, 28.0)
    ax_c_r.set_ylim(-0.8, 24.0)
    ax_c.grid(True)
    clines = c1 + c2 + c3 + c4
    ax_c.legend(clines, [l.get_label() for l in clines], loc="upper right", fontsize=7.6, framealpha=0.92)

    # (d) 1F 室內洩壓與 2F 頂部降溫
    ax_d_r = ax_d.twinx()
    p1 = ax_d.plot(d1["Time"], d1["pres_fire"], color="#718096", lw=1.7, ls="--", label="基準案 1F 火區壓力 pres_fire (Pa)")
    p2 = ax_d.plot(d2["Time"], d2["pres_fire"], color="#2f855a", lw=2.2, label="閉環案 1F 破窗洩壓 pres_fire (Pa)")
    t1 = ax_d_r.plot(d1["Time"], d1["temp_2F_A4"], color="#f6ad55", lw=1.7, ls="--", label="基準案 2F 頂部溫度 temp_2F_A4 (°C)")
    t2 = ax_d_r.plot(d2["Time"], d2["temp_2F_A4"], color="#c05621", lw=2.0, label="閉環案 2F 頂部溫度 temp_2F_A4 (°C)")
    ax_d.axvline(t_exp, color="#1a365d", lw=1.6, ls=":")
    ax_d.set_title("(d) 1F 室內壓力脈衝與 2F 煙熱側排降溫對比", fontsize=11.4, fontweight="bold")
    ax_d.set_xlabel("模擬時間 (s)")
    ax_d.set_ylabel("1F 室內相對壓力 (Pa)", color="#2f855a", fontweight="bold")
    ax_d_r.set_ylabel("2F 氣體溫度 (°C)", color="#c05621", fontweight="bold")
    p_min = float(min(d1["pres_fire"].min(), d2["pres_fire"].min()))
    p_max = float(max(d1["pres_fire"].max(), d2["pres_fire"].max()))
    ax_d.set_ylim(min(-18.0, p_min * 1.18), max(45.0, p_max * 1.18))
    ax_d.grid(True)
    plines = p1 + p2 + t1 + t2
    ax_d.legend(plines, [l.get_label() for l in plines], loc="upper left", fontsize=7.6, framealpha=0.92)

    fig.suptitle(
        f"Stage 4 閉環驗證核心成果：爆炸破窗前後（t = {t_exp:.2f} s 開啟 {n_holes} 處 / {breach_area_m2:.1f} m² 破口）火場演化劇變對比",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    summary_metrics = {
        "base_peak_hrr_mw": base_peak_mw,
        "post_peak_hrr_mw": post_peak_mw,
        "hrr_gain_pct": hrr_gain_pct,
        "max_temp_surge_c": max_temp_surge,
    }
    return df_t3, summary_metrics


# =============================================================================
# Table 1 + Markdown Summary
# =============================================================================
def generate_table01_and_markdown(
    out_dir: Path,
    df_t2: pd.DataFrame,
    df_t3: pd.DataFrame,
    arch_metrics: dict[str, Any],
) -> None:
    t1_rows = [
        ("Stage 1 火災動力", "FDS 6.11.1", "12 個網格 (1.0 m 均勻網格)", "4 MPI × 1 OpenMP", "0 ~ 180 s", "C40-P (C16H32O4) 反應", "3D 溫度/O₂/燃料 PLOT3D", "~22 分鐘"),
        ("Stage 2 爆炸超壓", "BlastFOAM v6.2.0 (Docker)", "0.6 m 背景 + 3 階 AMR (最高 110 萬格)", "6 MPI 核心平行", "0 ~ 25 ms", f"JWL 炸藥 + 高溫理想氣體 ({arch_metrics['t_amb_c']:.0f} °C) + Kurganov", f"{arch_metrics['n_vtk']} 幀 0.5 ms 壁面 VTK + 探針", "~5.3 小時 (含續算)"),
        ("Stage 3 空間映射", "Python 3.11 (scipy/pyvista)", f"cKDTree (次分米對位 {arch_metrics['nn_min_cm']:.1f}–{arch_metrics['nn_max_cm']:.1f} cm)", "單核心", f"t = {arch_metrics['t_explosion']:.2f} s / 0–25 ms", f"Eurocode 2/3 折減 + {arch_metrics['n_load_zones']} 載重分區", "多材質 Abaqus .inp", "~30 秒"),
        ("Stage 3→4 結構破壞", "Abaqus/Explicit 2026 LE", "442 節點 / 487 單元 (S4R + B31)", "1 核心 (LE 上限)", "0 ~ 40 ms", "RC CDP + 6 mm 脆裂玻璃 + S355 鋼", "ODB → STL + damage_summary", "~1 秒"),
        ("Stage 4 閉環回饋", "FDS 6.11.1 (timed_breach)", f"12 個網格 + {arch_metrics['n_holes']} 處動態 &HOLE ({arch_metrics['breach_area_m2']:.1f} m²)", "4 MPI × 1 OpenMP", f"0 ~ 180 s ({arch_metrics['t_explosion']:.2f} s 設定)", "動態開啟破窗開口改變通風邊界", "HRR / DEVC / Smokeview", "~33 分鐘"),
    ]
    df_t1 = pd.DataFrame(
        t1_rows,
        columns=["耦合階段", "核心軟體", "網格與幾何規模", "運算資源", "物理模擬時長", "關鍵物理模型與本構", "跨模式介面輸出", "實測耗時"],
    )
    df_t1.to_csv(out_dir / "table01_coupling_parameters.csv", index=False, encoding="utf-8-sig")

    def _df_to_md(df: pd.DataFrame) -> str:
        cols = list(df.columns)
        lines = [
            "| " + " | ".join(cols) + " |",
            "| " + " | ".join(["---"] * len(cols)) + " |",
        ]
        for _, row in df.iterrows():
            lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
        return "\n".join(lines)

    md_text = "\n\n".join(
        [
            "# 階段 C 量化驗證與閉環對照表格彙整",
            "## Table 1：多物理模式耦合設定與實測效能總表",
            _df_to_md(df_t1),
            "## Table 2：Kingery-Bulmash 理論經驗公式 vs. BlastFOAM 實測誤差驗證表",
            _df_to_md(df_t2),
            f"## Table 3：爆炸破窗閉環前後（t = {arch_metrics['t_explosion']:.2f} s 開啟 {arch_metrics['n_holes']} 處 / {arch_metrics['breach_area_m2']:.1f} m² 破窗）火場關鍵指標對照表",
            _df_to_md(df_t3),
        ]
    )
    (out_dir / "report_tables_summary.md").write_text(md_text + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="產出階段 C 全部 300 DPI 圖表 (Fig 1-8) 與驗證表格 (Table 1-3)")
    parser.add_argument("--project-root", type=str, default=str(PROJECT_ROOT), help="專案根目錄路徑")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "data" / "report_figures"), help="圖表與表格輸出目錄")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    trigger_json = root / "data" / "trigger.json"
    tnt_json = root / "data" / "tnt_params.json"
    coup_dir = root / "data" / "abaqus_coupling"
    blast_dir = root / "blastfoam" / "minyung_blast"
    base_fds_dir = root / "fds" / "minyung_c40p_cloud"
    post_fds_dir = root / "fds" / "minyung_post_blast"

    trig = json.loads(trigger_json.read_text(encoding="utf-8"))
    tnt = json.loads(tnt_json.read_text(encoding="utf-8"))
    dmg = json.loads((coup_dir / "damage_summary.json").read_text(encoding="utf-8"))
    bsum = json.loads((coup_dir / "blast_mapping_summary.json").read_text(encoding="utf-8"))
    odb_m = json.loads((coup_dir / "odb_component_metrics.json").read_text(encoding="utf-8"))
    tdf = pd.read_csv(coup_dir / "abaqus_nodal_temperatures.csv")
    odf = pd.read_csv(coup_dir / "abaqus_surface_overpressure.csv")
    odf["comp"] = odf["zone_id"].apply(lambda s: str(s).split("_X")[0])
    shell_comps = ["GLASS_WINDOWS", "SLAB_2F", "WALL_NORTH", "WALL_EAST"]
    comp_nn_cm = [float(odf[odf["comp"] == c]["dist_to_vtk_m"].mean()) * 100.0 for c in shell_comps if (odf["comp"] == c).any()]
    n_holes, breach_area_m2 = _parse_post_blast_holes_info(post_fds_dir / "minyung_c40p_cloud_post_blast.fds")
    exp_xyz = tuple(float(v) for v in trig["xyz_explosion"])

    print("[1/8] 產生 Fig 8 & Table 3 (破窗閉環前後火場四合一對比)...")
    df_t3, fds_metrics = generate_fig08_closed_loop_comparison(
        out_dir / "fig08_closed_loop_fds_comparison.png",
        out_dir / "table03_closed_loop_comparison.csv",
        base_fds_dir / "minyung_c40p_cloud_hrr.csv",
        post_fds_dir / "minyung_c40p_cloud_post_blast_hrr.csv",
        base_fds_dir / "minyung_c40p_cloud_devc.csv",
        post_fds_dir / "minyung_c40p_cloud_post_blast_devc.csv",
        float(trig["t_explosion"]),
        n_holes=n_holes,
        breach_area_m2=breach_area_m2,
    )

    print("[2/8] 產生 Fig 4 & Table 2 (Kingery-Bulmash 理論驗證對照圖)...")
    df_t2, kb_metrics = generate_fig04_kingery_bulmash(
        out_dir / "fig04_kingery_bulmash_validation.png",
        out_dir / "table02_kingery_bulmash_validation.csv",
        tnt_json,
        coup_dir / "blast_mapping_summary.json",
    )

    g_comp = odb_m["components"]["GLASS_WINDOWS"]
    arch_metrics = {
        "t_explosion": float(trig["t_explosion"]),
        "cloud_vol": float(trig["cloud_volume_m3"]),
        "fuel_mass": float(trig["fuel_mass_kg"]),
        "w_tnt": float(tnt["W_tnt_kg"]),
        "t_amb_c": float(tnt["T_ambient"]) - 273.15,
        "n_vtk": len(bsum.get("vtk_times_s", [])),
        "n_load_zones": int(bsum.get("n_active_load_zones", 0)),
        "slab_peak_kpa": float(odf[odf["comp"] == "SLAB_2F"]["peak_overpressure_kPa"].max()),
        "north_peak_kpa": float(odf[odf["comp"] == "WALL_NORTH"]["peak_overpressure_kPa"].max()),
        "temp_min_c": float(tdf["temp_C"].min()),
        "temp_max_c": float(tdf["temp_C"].max()),
        "nn_min_cm": min(comp_nn_cm) if comp_nn_cm else 0.0,
        "nn_max_cm": max(comp_nn_cm) if comp_nn_cm else 0.0,
        "glass_del": int(g_comp["deleted_elements"]),
        "glass_tot": int(g_comp["total_elements"]),
        "glass_pct": float(g_comp["deleted_pct"]),
        "max_u_mm": float(dmg["max_displacement_m"]) * 1000.0,
        "max_mises_mpa": float(g_comp["max_mises_MPa"]),
        "n_holes": n_holes,
        "breach_area_m2": breach_area_m2,
        **kb_metrics,
        **fds_metrics,
    }

    print("[3/8] 產生 Fig 1 (多物理模式閉環耦合系統架構圖)...")
    generate_fig01_architecture(out_dir / "fig01_system_architecture.png", arch_metrics)

    print("[4/8] 產生 Fig 2 (明揚 1F 東北角多材質子結構有限元素與破窗位置圖)...")
    generate_fig02_substructure(
        out_dir / "fig02_substructure_fem_model.png",
        coup_dir / "abaqus_structural_mesh.inp",
        coup_dir / "damage_summary.json",
        exp_xyz,
    )

    print("[5/8] 產生 Fig 3 (Stage 1 火場演化與爆炸觸發時序圖)...")
    generate_fig03_stage1_trigger(
        out_dir / "fig03_stage1_fire_and_trigger.png",
        base_fds_dir / "minyung_c40p_cloud_hrr.csv",
        base_fds_dir / "minyung_c40p_cloud_devc.csv",
        trigger_json,
        tnt_json,
    )

    print("[6/8] 產生 Fig 5 (Stage 2 關鍵結構面超壓與衝量歷時曲線)...")
    generate_fig05_wall_histories(
        out_dir / "fig05_wall_overpressure_histories.png",
        coup_dir / "abaqus_blast_amplitudes.inp",
        coup_dir / "abaqus_surface_overpressure.csv",
    )

    print("[7/8] 產生 Fig 6 (Stage 3 三模式空間對位與溫壓雙場映射圖)...")
    generate_fig06_alignment_and_mapping(
        out_dir / "fig06_spatial_alignment_and_mapping.png",
        coup_dir / "abaqus_structural_mesh.inp",
        coup_dir / "abaqus_nodal_temperatures.csv",
        coup_dir / "abaqus_surface_overpressure.csv",
        blast_dir,
        exp_xyz,
    )

    print("[8/8] 產生 Fig 7 & Table 1 (高溫材料折減與 Abaqus 動力反應圖 + 表格彙整)...")
    generate_fig07_abaqus_response(
        out_dir / "fig07_abaqus_structural_response.png",
        coup_dir / "odb_component_metrics.json",
    )
    generate_table01_and_markdown(out_dir, df_t2, df_t3, arch_metrics)

    print(f"> 完成！所有 8 張 300 DPI 圖表與 3 張量化表格已輸出至：{out_dir}")


if __name__ == "__main__":
    main()
