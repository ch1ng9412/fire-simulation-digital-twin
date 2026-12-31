import numpy as np
from pathlib import Path
from typing import Any, List, Optional, Tuple
import jinja2
from molmass import Formula

from src.config.setting import (
    BLAST_DIR_KEYS,
    blastPath,
    blastPathDict,
    get_species_field_path,
)

current_dir: Path = Path(__file__).parent
template_path: Path = current_dir / "templates"

env = jinja2.Environment(loader=jinja2.FileSystemLoader(template_path))


# 生成初始目錄結構（僅建立資料夾，不再寫入無效的純註解空殼檔）
def initBlastFileCreate():
    for dir_key in BLAST_DIR_KEYS:
        Path(blastPath[dir_key]).mkdir(parents=True, exist_ok=True)


def write_template(
    j2_file_name: str,
    parameter: Optional[dict[str, Any]] = None,
    output_path: Optional[Path] = None,
) -> Path:
    try:
        template = env.get_template(f"{j2_file_name}.j2")
    except jinja2.exceptions.TemplateNotFound as e:
        raise FileNotFoundError(f"找不到模板檔案：{e}") from e

    content = template.render() if parameter is None else template.render(parameter)

    target_path = Path(output_path) if output_path is not None else Path(blastPath[j2_file_name])
    target_path.parent.mkdir(parents=True, exist_ok=True)
    # 強制使用 Unix LF (\n) 換行符，避免 Windows CRLF 導致 Docker 內 OpenFOAM / /bin/sh 報錯
    with open(target_path, mode="w", encoding="utf-8", newline="\n") as f:
        f.write(content)

    label = blastPathDict.get(j2_file_name, target_path.name)
    print(f"> 成功寫入 {label} 檔案並儲存至：{target_path}")
    return target_path


## ------------------------------------------------------------------------ ##
# 0/ 目錄
# 0/U.orig
def gen_U(surf_id: List[str], case_name: str):
    normalized = {s.upper() for s in surf_id}
    parameter = {
        "has_open": "OPEN" in normalized,
        "has_inert": "INERT" in normalized,
        "case_name": case_name,
    }
    write_template("U", parameter)


# 0/alpha
def gen_alpha(spec_name_list: List[str], case_name: str):
    write_template("alpha_air", {"case_name": case_name})
    for spec_name in spec_name_list:
        parameter = {
            "spec_name": spec_name,
            "case_name": case_name,
        }
        write_template(
            "alpha_explosive",
            parameter,
            output_path=get_species_field_path("alpha", spec_name),
        )


# 0/p.orig
def gen_p(case_name: str, p_ambient: float = 101325.0):
    parameter = {
        "case_name": case_name,
        "p_ambient": p_ambient,
    }
    write_template("p", parameter)


# 0/T.orig
def gen_T(case_name: str, T_ambient: float = 300.0):
    parameter = {
        "case_name": case_name,
        "T_ambient": T_ambient,
    }
    write_template("T", parameter)


# 0/rho
def compute_ideal_gas_air_density(
    p_ambient: float = 101325.0,
    T_ambient: float = 300.0,
    r_specific_air: float = 287.058,
) -> float:
    """依理想氣體狀態方程式計算空氣密度 rho = p / (R * T)，避免 BlastFOAM 反算時覆寫火場溫度。"""
    if p_ambient <= 0 or T_ambient <= 0:
        raise ValueError(f"無效的環境溫壓：p_ambient={p_ambient}, T_ambient={T_ambient}")
    return round(float(p_ambient) / (r_specific_air * float(T_ambient)), 6)


def gen_rho(
    spec_name_list: List[str],
    case_name: str,
    reactants_rho0: float = 1630.0,
    *,
    p_ambient: float = 101325.0,
    T_ambient: float = 300.0,
):
    rho_air = compute_ideal_gas_air_density(p_ambient=p_ambient, T_ambient=T_ambient)
    write_template("rho_air", {"case_name": case_name, "rho_air": rho_air})
    for spec_name in spec_name_list:
        parameter = {
            "spec_name": spec_name,
            "case_name": case_name,
            "reactants_rho0": reactants_rho0,
        }
        write_template(
            "rho_explosive",
            parameter,
            output_path=get_species_field_path("rho", spec_name),
        )


## ------------------------------------------------------------------------ ##

# constant/ 目錄
# constant/triSurface/case.stl: 根據 &OBST 生成
def gen_stl(obst_list: List[Tuple[float, ...]], min_thickness: float = 0.01):
    if not obst_list:
        raise ValueError("STL 轉換錯誤: OBST_list 為空，無法產生模型")

    faces = [
        [0, 3, 1], [1, 3, 2],  # 底面 Z1 (法向量 -Z)
        [4, 5, 7], [5, 6, 7],  # 頂面 Z2 (法向量 +Z)
        [0, 1, 5], [0, 5, 4],  # 前面 Y1 (法向量 -Y)
        [2, 3, 7], [2, 7, 6],  # 後面 Y2 (法向量 +Y)
        [1, 2, 6], [1, 6, 5],  # 右面 X2 (法向量 +X)
        [3, 0, 4], [3, 4, 7],  # 左面 X1 (法向量 -X)
    ]

    try:
        Path(blastPath["case.stl"]).parent.mkdir(parents=True, exist_ok=True)
        with open(blastPath["case.stl"], "w", encoding="utf-8", newline="\n") as f_out:
            f_out.write("solid FDS_Model\n")

            for b in obst_list:
                x1, x2, y1, y2, z1, z2 = b
                x1, x2 = (x1, x2) if x1 <= x2 else (x2, x1)
                y1, y2 = (y1, y2) if y1 <= y2 else (y2, y1)
                z1, z2 = (z1, z2) if z1 <= z2 else (z2, z1)

                # 校正厚度：確保 STL 可以合法產生 3D 模型
                if abs(x2 - x1) < min_thickness:
                    x1 -= min_thickness / 2.0
                    x2 += min_thickness / 2.0
                if abs(y2 - y1) < min_thickness:
                    y1 -= min_thickness / 2.0
                    y2 += min_thickness / 2.0
                if abs(z2 - z1) < min_thickness:
                    z1 -= min_thickness / 2.0
                    z2 += min_thickness / 2.0

                vertices = np.array(
                    [
                        [x1, y1, z1], [x2, y1, z1], [x2, y2, z1], [x1, y2, z1],
                        [x1, y1, z2], [x2, y1, z2], [x2, y2, z2], [x1, y2, z2],
                    ],
                    dtype=np.float64,
                )

                for face in faces:
                    v0, v1, v2 = vertices[face[0]], vertices[face[1]], vertices[face[2]]

                    normal = np.cross(v1 - v0, v2 - v0)
                    norm_length = np.linalg.norm(normal)
                    if norm_length > 0:
                        normal = normal / norm_length
                    else:
                        normal = np.array([0.0, 0.0, 0.0])

                    f_out.write(f"    facet normal {normal[0]:.6f} {normal[1]:.6f} {normal[2]:.6f}\n")
                    f_out.write("      outer loop\n")
                    f_out.write(f"        vertex {v0[0]:.6f} {v0[1]:.6f} {v0[2]:.6f}\n")
                    f_out.write(f"        vertex {v1[0]:.6f} {v1[1]:.6f} {v1[2]:.6f}\n")
                    f_out.write(f"        vertex {v2[0]:.6f} {v2[1]:.6f} {v2[2]:.6f}\n")
                    f_out.write("      endloop\n")
                    f_out.write("    endfacet\n")

            f_out.write("endsolid FDS_Model\n")
    except (FileNotFoundError, PermissionError) as e:
        raise OSError(f"STL 寫入錯誤：無法在路徑 '{blastPath['case.stl']}' 建立檔案") from e
    except Exception as e:
        raise RuntimeError(f"STL 寫入錯誤，發生未知錯誤：{e}") from e

    print(f"> 成功寫入 constant/triSurface/case.stl 檔案並儲存至：{blastPath['case.stl']}")


# constant/dynamicMeshDict
def gen_dynamicMeshDict(
    spec_name_list: Optional[List[str]] = None,
    amr_mesh_class: str = "adaptiveFvMesh",
    **kwargs: Any,
):
    phases = list(spec_name_list) if spec_name_list else ["c4"]
    parameter: dict[str, Any] = {
        "amr_mesh_class": amr_mesh_class,
        "air_phase_name": "air",
        "exp_phase_name": phases[0],
        "extra_phases": phases[1:],
    }
    parameter.update(kwargs)
    write_template("dynamicMeshDict", parameter)


# constant/phaseProperties
def gen_phaseProperties(
    spec_name_list: List[str],
    is_explosive: bool = False,
    reactants_rho0: float = 1630.0,
    trigger_params: Optional[dict[str, Any]] = None,
):
    if not spec_name_list:
        raise ValueError("gen_phaseProperties 錯誤：spec_name_list 不可為空。")

    spec_list: list[tuple[str, float]] = []
    for spec in spec_name_list:
        try:
            mass = round(Formula(spec).mass, 3)
        except Exception as e:
            raise ValueError(f"無法由化學式 '{spec}' 計算分子量：{e}") from e
        spec_list.append((spec, mass))

    parameter: dict[str, Any] = {
        "spec_list": spec_list,
        "is_explosive": bool(is_explosive),
        "reactants_rho0": reactants_rho0,
    }
    if is_explosive:
        if not trigger_params:
            raise ValueError("is_explosive=True 時必須提供 trigger_params（包含 E0_value, trig_x/y/z, vDet_value）。")
        parameter.update(trigger_params)

    write_template("phaseProperties", parameter)


## ------------------------------------------------------------------------ ##

# system/ 目錄
# system/blockMeshDict: 根據 &MESH 生成
def gen_blockMeshDict(
    mesh_xb: List[Tuple[float, float, float, float, float, float]],
    mesh_ijk: List[Tuple[float, float, float]],
):
    if isinstance(mesh_ijk, tuple) and len(mesh_ijk) >= 3 and isinstance(mesh_ijk[0], (int, float)):
        mesh_ijk = [mesh_ijk]
    elif isinstance(mesh_ijk, list) and len(mesh_ijk) >= 3 and isinstance(mesh_ijk[0], (int, float)):
        mesh_ijk = [tuple(mesh_ijk)]
    if not mesh_ijk:
        mesh_ijk = [(1, 1, 1)]

    vertices: list[tuple[float, float, float]] = []
    vertex_map: dict[tuple[float, float, float], int] = {}

    def get_vid(x: float, y: float, z: float) -> int:
        key = (round(x, 4), round(y, 4), round(z, 4))
        if key not in vertex_map:
            vertex_map[key] = len(vertices)
            vertices.append(key)
        return vertex_map[key]

    blocks = []
    face_registry: dict[tuple[int, ...], dict[str, Any]] = {}

    global_z_min = float("inf")

    for idx, xb in enumerate(mesh_xb):
        x1, x2, y1, y2, z1, z2 = xb
        global_z_min = min(global_z_min, round(z1, 4))

        current_ijk = mesh_ijk[idx] if idx < len(mesh_ijk) else mesh_ijk[-1]
        ni, nj, nk = int(current_ijk[0]), int(current_ijk[1]), int(current_ijk[2])

        v0 = get_vid(x1, y1, z1)
        v1 = get_vid(x2, y1, z1)
        v2 = get_vid(x2, y2, z1)
        v3 = get_vid(x1, y2, z1)
        v4 = get_vid(x1, y1, z2)
        v5 = get_vid(x2, y1, z2)
        v6 = get_vid(x2, y2, z2)
        v7 = get_vid(x1, y2, z2)

        v_list = [v0, v1, v2, v3, v4, v5, v6, v7]
        blocks.append(
            {
                "vertices": v_list,
                "ijk": [ni, nj, nk],
            }
        )

        faces = [
            (v0, v4, v7, v3),  # x-min (左面)
            (v1, v2, v6, v5),  # x-max (右面)
            (v0, v1, v5, v4),  # y-min (前面)
            (v3, v7, v6, v2),  # y-max (後面)
            (v0, v3, v2, v1),  # z-min (底面)
            (v4, v5, v6, v7),  # z-max (頂面)
        ]

        for face in faces:
            sorted_key = tuple(sorted(face))
            if sorted_key in face_registry:
                face_registry[sorted_key]["count"] += 1
            else:
                face_registry[sorted_key] = {
                    "count": 1,
                    "face": face,
                }

    boundaries = {
        "ground": {"type": "wall", "faces": []},
        "atmosphere": {"type": "patch", "faces": []},
    }

    for data in face_registry.values():
        if data["count"] == 1:
            face_vids = data["face"]
            is_ground = all(vertices[vid][2] == global_z_min for vid in face_vids)

            if is_ground:
                boundaries["ground"]["faces"].append(face_vids)
            else:
                boundaries["atmosphere"]["faces"].append(face_vids)

    boundaries = {k: v for k, v in boundaries.items() if len(v["faces"]) > 0}

    content = {
        "vertices": vertices,
        "blocks": blocks,
        "boundaries": boundaries,
    }
    write_template("blockMeshDict", content)


# system/surfaceFeaturesDict
def gen_surfaceFeaturesDict(case_name: str):
    content = {
        "case_name": case_name,
    }
    write_template("surfaceFeaturesDict", content)


# system/decomposeParDict
def gen_decomposeParDict(core_num: int):
    content = {
        "core_num": core_num,
    }
    write_template("decomposeParDict", content)


# system/fvSchemes
def gen_fvSchemes(
    spec_name_list: Optional[List[str]] = None,
    **kwargs: Any,
):
    parameter: dict[str, Any] = {
        "explosive": list(spec_name_list) if spec_name_list else ["c4"],
    }
    parameter.update(kwargs)
    write_template("fvSchemes", parameter)


# system/fvSolution
def gen_fvSolution():
    write_template("fvSolution")


# system/controlDict
def gen_controlDict(
    case_name: str,
    *,
    end_time: float = 0.05,
    delta_t: float = 1e-7,
    write_interval: float = 0.002,
    wall_write_interval: float = 0.0005,
    p_ref: float = 101325.0,
    probe_locations: Optional[List[Tuple[float, float, float]]] = None,
    max_co: float = 0.3,
):
    parameter: dict[str, Any] = {
        "case_name": case_name,
        "end_time": end_time,
        "delta_t": f"{delta_t:g}",
        "write_interval": write_interval,
        "wall_write_interval": wall_write_interval,
        "p_ref": p_ref,
        "probe_locations": probe_locations or [],
        "max_co": max_co,
    }
    write_template("controlDict", parameter)


# system/setFieldsDict
def gen_setFieldsDict(
    spec_name: str,
    trig_xyz: Tuple[float, float, float],
    charge_radius_m: float,
    *,
    cell_size_m: float = 0.5,
    refine_level: Optional[int] = None,
    n_buffer_layers: int = 3,
):
    import math

    if refine_level is None:
        # 確保加密後的網格尺寸 <= 裝藥半徑 / 2，避免球形裝藥因小於單一網格而漏抓
        target_dx = max(charge_radius_m / 2.5, 1e-3)
        needed = math.ceil(math.log2(max(cell_size_m / target_dx, 1.0)))
        refine_level = max(3, min(needed, 6))

    backup_radius_m = round(max(cell_size_m * 1.6, charge_radius_m * 2.5), 4)

    parameter = {
        "spec_name": spec_name,
        "trig_x": trig_xyz[0],
        "trig_y": trig_xyz[1],
        "trig_z": trig_xyz[2],
        "charge_radius_m": charge_radius_m,
        "backup_radius_m": backup_radius_m,
        "refine_level": refine_level,
        "n_buffer_layers": n_buffer_layers,
    }
    write_template("setFieldsDict", parameter)


# system/snappyHexMeshDict
def gen_snappyHexMeshDict(
    case_name: str,
    location_in_mesh: Tuple[float, float, float],
    *,
    surface_level: Tuple[int, int] = (1, 1),
):
    parameter = {
        "case_name": case_name,
        "loc_x": location_in_mesh[0],
        "loc_y": location_in_mesh[1],
        "loc_z": location_in_mesh[2],
        "surface_level_min": surface_level[0],
        "surface_level_max": surface_level[1],
    }
    write_template("snappyHexMeshDict", parameter)


# 根目錄執行腳本 Allrun / Allclean
def gen_run_scripts(case_name: str):
    write_template("Allrun", {"case_name": case_name})
    write_template("Allclean", {"case_name": case_name})

