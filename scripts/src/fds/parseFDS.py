import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple
from src.config.setting import fdsPath, initDirPath


@dataclass
class FDSParseData:
    OBST_XB: List[Tuple[float, ...]]
    MESH_XB: List[Tuple[float, ...]]
    MESH_IJK: List[Tuple[float, ...]]
    VENT_SURF_ID: List[str]
    SPEC_ID: List[str]
    CHID: Optional[str] = None
    T_END: Optional[float] = None
    HOLE_XB: List[Tuple[float, ...]] = field(default_factory=list)
    FIRE_OBST_XB: List[Tuple[float, ...]] = field(default_factory=list)
    REAC_FUEL: Optional[str] = None
    HEAT_OF_COMBUSTION: Optional[float] = None


# 讀取 FDS 提取關鍵字
def parseFDS(
    fds_path: Optional[str | Path] = None,
    *,
    exclude_fire_obst: bool = True,
) -> FDSParseData:
    if fds_path is None:
        fds_path = fdsPath["fds"]

    _NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
    # 允許單/雙引號字串內含斜線 '/'，避免提早截斷 namelist 紀錄
    _RECORD_PATTERN = re.compile(
        r"&(HEAD|TIME|REAC|OBST|HOLE|MESH|VENT|SPEC)\b((?:'[^']*'|\"[^\"]*\"|[^/])*)/",
        re.IGNORECASE | re.DOTALL,
    )
    _COMMENT_PATTERN = re.compile(r"!.*")

    # 通用參數正則
    _XB_PATTERN = re.compile(
        r"\bXB\s*=\s*" + r"\s*,\s*".join([f"({_NUM})"] * 6), re.IGNORECASE
    )
    _IJK_PATTERN = re.compile(
        r"\bIJK\s*=\s*" + r"\s*,\s*".join([f"({_NUM})"] * 3), re.IGNORECASE
    )
    _SURF_ID_PATTERN = re.compile(
        r"\bSURF_ID(?:S)?\s*=\s*['\"]([^'\"]+)['\"]", re.IGNORECASE
    )
    _ID_PATTERN = re.compile(r"\bID\s*=\s*['\"]([^'\"]+)['\"]", re.IGNORECASE)
    _CHID_PATTERN = re.compile(r"\bCHID\s*=\s*['\"]([^'\"]+)['\"]", re.IGNORECASE)
    _T_END_PATTERN = re.compile(rf"\bT_END\s*=\s*({_NUM})", re.IGNORECASE)
    _FUEL_PATTERN = re.compile(r"\bFUEL\s*=\s*['\"]([^'\"]+)['\"]", re.IGNORECASE)
    _HOC_PATTERN = re.compile(rf"\bHEAT_OF_COMBUSTION\s*=\s*({_NUM})", re.IGNORECASE)

    try:
        with open(fds_path, "r", encoding="utf-8") as f:
            content = f.read()
    except (FileNotFoundError, IsADirectoryError) as e:
        raise FileNotFoundError(f"FDS 讀取錯誤：找不到檔案 '{fds_path}'") from e
    except OSError as e:
        raise RuntimeError(f"FDS 讀取錯誤，發生未知錯誤：{e}") from e

    content = _COMMENT_PATTERN.sub("", content)

    obst_xb: List[Tuple[float, ...]] = []
    fire_obst_xb: List[Tuple[float, ...]] = []
    hole_xb: List[Tuple[float, ...]] = []
    mesh_xb: List[Tuple[float, ...]] = []
    mesh_ijk: List[Tuple[float, ...]] = []
    surf_id: List[str] = []
    spec_id: List[str] = []
    chid: Optional[str] = None
    t_end: Optional[float] = None
    reac_fuel: Optional[str] = None
    heat_of_combustion: Optional[float] = None

    for group_name, body in _RECORD_PATTERN.findall(content):
        tag = group_name.upper()
        match tag:
            case "HEAD":
                m = _CHID_PATTERN.search(body)
                if m:
                    chid = m.group(1)
            case "TIME":
                m = _T_END_PATTERN.search(body)
                if m:
                    t_end = float(m.group(1))
            case "REAC":
                m_fuel = _FUEL_PATTERN.search(body)
                if m_fuel:
                    reac_fuel = m_fuel.group(1)
                m_hoc = _HOC_PATTERN.search(body)
                if m_hoc:
                    heat_of_combustion = float(m_hoc.group(1))
            case "OBST":
                xb_match = _XB_PATTERN.search(body)
                if not xb_match:
                    continue
                x1, x2, y1, y2, z1, z2 = (float(v) for v in xb_match.groups())
                xb_box = (min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2), min(z1, z2), max(z1, z2))
                surf_match = _SURF_ID_PATTERN.search(body)
                is_fire_source = (
                    surf_match is not None
                    and surf_match.group(1).strip().upper() in {"FIRE", "C40P_DECOMPOSITION"}
                )
                if is_fire_source and exclude_fire_obst:
                    fire_obst_xb.append(xb_box)
                else:
                    obst_xb.append(xb_box)
            case "HOLE":
                xb_match = _XB_PATTERN.search(body)
                if xb_match:
                    hole_xb.append(tuple(float(v) for v in xb_match.groups()))
            case "MESH":
                xb_match = _XB_PATTERN.search(body)
                ijk_match = _IJK_PATTERN.search(body)
                if xb_match and ijk_match:
                    mesh_xb.append(tuple(float(v) for v in xb_match.groups()))
                    mesh_ijk.append(tuple(float(v) for v in ijk_match.groups()))
            case "VENT":
                surf_match = _SURF_ID_PATTERN.search(body)
                if surf_match:
                    surf_val = surf_match.group(1)
                    if surf_val not in surf_id:
                        surf_id.append(surf_val)
            case "SPEC":
                spec_match = _ID_PATTERN.search(body)
                if spec_match:
                    spec_val = spec_match.group(1)
                    if spec_val not in spec_id:
                        spec_id.append(spec_val)

    print(
        f"> 成功讀取 FDS (CHID={chid}, T_END={t_end}): "
        f"{len(obst_xb)} 個建築 &OBST（另排除 {len(fire_obst_xb)} 個火源）、"
        f"{len(hole_xb)} 個 &HOLE、{len(mesh_xb)} 個 &MESH、"
        f"{len(surf_id)} 種 &VENT、{len(spec_id)} 種 &SPEC"
    )
    return FDSParseData(
        OBST_XB=obst_xb,
        MESH_XB=mesh_xb,
        MESH_IJK=mesh_ijk,
        VENT_SURF_ID=surf_id,
        SPEC_ID=spec_id,
        CHID=chid,
        T_END=t_end,
        HOLE_XB=hole_xb,
        FIRE_OBST_XB=fire_obst_xb,
        REAC_FUEL=reac_fuel,
        HEAT_OF_COMBUSTION=heat_of_combustion,
    )


def main():
    fdsParse = parseFDS()
    print("CHID:", fdsParse.CHID, "T_END:", fdsParse.T_END)
    print("SPEC_ID:", fdsParse.SPEC_ID)
    print("VENT_SURF_ID:", fdsParse.VENT_SURF_ID)


if __name__ == "__main__":
    initDirPath("minyung_blast", "minyung_360s")
    main()
