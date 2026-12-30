import os
from pathlib import Path
from typing import Final, Optional

# 定義路徑
PROJECT_ROOT: Final[Path] = Path(__file__).parents[3]
BLASTFOAM_PATH: Final[Path] = PROJECT_ROOT / "blastfoam"
FDS_PATH: Final[Path] = PROJECT_ROOT / "fds"

# case.stl: 預設把零厚度的物件增厚 0.01 公尺，可自行根據網格解析度調整
MIN_THICKNESS: float = 0.01

# decomposeParDict: 平行運算的核心數，預設為 4
CORE_NUM: int = 4

# 僅包含固定路徑的 BlastFOAM 檔案（多物種 0/alpha.<spec>.orig 與 0/rho.<spec>.orig 改由函式動態產生）
blastPathDict = {
    "case_root_dir": "",
    "Allrun": "Allrun",
    "Allclean": "Allclean",
    "zero_dir": "0",
    "constant_dir": "constant",
    "system_dir": "system",
    "T": "0/T.orig",
    "U": "0/U.orig",
    "p": "0/p.orig",
    "alpha_air": "0/alpha.air.orig",
    "rho_air": "0/rho.air.orig",
    "dynamicMeshDict": "constant/dynamicMeshDict",
    "phaseProperties": "constant/phaseProperties",
    "triSurface_dir": "constant/triSurface",
    "case.stl": "constant/triSurface",
    "blockMeshDict": "system/blockMeshDict",
    "controlDict": "system/controlDict",
    "decomposeParDict": "system/decomposeParDict",
    "fvSchemes": "system/fvSchemes",
    "fvSolution": "system/fvSolution",
    "setFieldsDict": "system/setFieldsDict",
    "snappyHexMeshDict": "system/snappyHexMeshDict",
    "surfaceFeaturesDict": "system/surfaceFeaturesDict",
}

BLAST_DIR_KEYS: Final[tuple[str, ...]] = (
    "case_root_dir",
    "zero_dir",
    "constant_dir",
    "system_dir",
    "triSurface_dir",
)

blastPath: dict[str, Path] = {}
fdsPath: dict[str, Path] = {}


def get_species_field_path(field_prefix: str, spec_name: str) -> Path:
    """動態回傳特定物種於 0/ 目錄下的初始場路徑，避免多物種時互相覆寫。"""
    if "zero_dir" not in blastPath:
        raise RuntimeError("尚未初始化目錄路徑，請先呼叫 initDirPath()。")
    return blastPath["zero_dir"] / f"{field_prefix}.{spec_name}.orig"


def initDirPath(blastfoam_dir_path: Path | str, fds_dir_path: Optional[Path | str] = None):
    blastfoam_dir_name = str(blastfoam_dir_path)
    for key, rel_path in blastPathDict.items():
        if key == "case.stl":
            stl_name = f"{blastfoam_dir_name}.stl"
            blastPath[key] = BLASTFOAM_PATH / blastfoam_dir_name / rel_path / stl_name
        else:
            blastPath[key] = BLASTFOAM_PATH / blastfoam_dir_name / rel_path

    if fds_dir_path:
        fds_dir_path_str = str(fds_dir_path)
        fdsPath["fds_dir"] = FDS_PATH / fds_dir_path_str
        fdsPath["fds"] = FDS_PATH / fds_dir_path_str / f"{fds_dir_path_str}.fds"
