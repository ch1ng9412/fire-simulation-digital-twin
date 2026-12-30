# -*- coding: utf-8 -*-
"""Abaqus 內建 Python (.odb) 無頭後處理腳本：匯出變形／破壞後 STL 與失效單元摘要。

執行方式（必須透過 Abaqus 內建的 Python 執行環境）：
    abaqus python export_odb_damaged_stl.py \
        --odb abaqus_coupled_job.odb \
        --out-stl damaged_structure.stl \
        --out-json damage_summary.json

相容性說明：
    刻意採用同時相容 Python 2.7（Abaqus 2020–2023）與 Python 3.x（Abaqus 2024+）
    的純標準庫語法，不依賴第三方套件。
"""

from __future__ import division, print_function

import json
import math
import os
import sys


def _parse_cli_args(argv):
    opts = {
        "odb": None,
        "out_stl": "damaged_structure.stl",
        "out_json": "damage_summary.json",
        "step": "BLAST_IMPACT",
        "status_threshold": 0.5,
        "scale": 1.0,
    }
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--odb" and i + 1 < len(argv):
            opts["odb"] = argv[i + 1]
            i += 2
        elif arg == "--out-stl" and i + 1 < len(argv):
            opts["out_stl"] = argv[i + 1]
            i += 2
        elif arg == "--out-json" and i + 1 < len(argv):
            opts["out_json"] = argv[i + 1]
            i += 2
        elif arg == "--step" and i + 1 < len(argv):
            opts["step"] = argv[i + 1]
            i += 2
        elif arg == "--status-threshold" and i + 1 < len(argv):
            opts["status_threshold"] = float(argv[i + 1])
            i += 2
        elif arg == "--scale" and i + 1 < len(argv):
            opts["scale"] = float(argv[i + 1])
            i += 2
        else:
            i += 1
    if not opts["odb"]:
        raise ValueError("Missing required argument: --odb <path_to_odb>")
    return opts


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _normalize(v):
    length = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if length > 1e-12:
        return (v[0] / length, v[1] / length, v[2] / length)
    return (0.0, 0.0, 0.0)


def _write_ascii_stl(stl_path, triangles):
    parent = os.path.dirname(os.path.abspath(stl_path))
    if parent and not os.path.exists(parent):
        os.makedirs(parent)

    with open(stl_path, "w") as fh:
        fh.write("solid Abaqus_Damaged_Structure\n")
        for v0, v1, v2 in triangles:
            n = _normalize(_cross(_sub(v1, v0), _sub(v2, v0)))
            fh.write("  facet normal %.6f %.6f %.6f\n" % (n[0], n[1], n[2]))
            fh.write("    outer loop\n")
            fh.write("      vertex %.6f %.6f %.6f\n" % (v0[0], v0[1], v0[2]))
            fh.write("      vertex %.6f %.6f %.6f\n" % (v1[0], v1[1], v1[2]))
            fh.write("      vertex %.6f %.6f %.6f\n" % (v2[0], v2[1], v2[2]))
            fh.write("    endloop\n")
            fh.write("  endfacet\n")
        fh.write("endsolid Abaqus_Damaged_Structure\n")


def export_odb_to_damaged_stl(
    odb_path,
    out_stl_path,
    out_json_path,
    step_name="BLAST_IMPACT",
    status_threshold=0.5,
    scale=1.0,
):
    from odbAccess import openOdb  # type: ignore

    odb = openOdb(path=odb_path, readOnly=True)
    try:
        if step_name in odb.steps:
            step = odb.steps[step_name]
        else:
            step_keys = list(odb.steps.keys())
            step = odb.steps[step_keys[-1]]

        frame = step.frames[-1]

        # 讀取節點位移 U
        disp_map = {}
        max_disp = 0.0
        if "U" in frame.fieldOutputs:
            u_field = frame.fieldOutputs["U"]
            for val in u_field.values:
                inst_name = val.instance.name if val.instance else "ASSEMBLY"
                d = val.data
                dx, dy = float(d[0]), float(d[1])
                dz = float(d[2]) if len(d) > 2 else 0.0
                mag = math.sqrt(dx * dx + dy * dy + dz * dz)
                if mag > max_disp:
                    max_disp = mag
                disp_map[(inst_name, int(val.nodeLabel))] = (dx, dy, dz)

        # 讀取單元存活狀態 STATUS（0 = 已破壞刪除，1 = 存活）
        status_map = {}
        if "STATUS" in frame.fieldOutputs:
            st_field = frame.fieldOutputs["STATUS"]
            for val in st_field.values:
                inst_name = val.instance.name if val.instance else "ASSEMBLY"
                key = (inst_name, int(val.elementLabel))
                s_val = float(val.data)
                if key not in status_map or s_val < status_map[key]:
                    status_map[key] = s_val

        # 若無 STATUS 欄位但有 SDEG，以 SDEG >= 0.95 判定破壞
        sdeg_map = {}
        if "SDEG" in frame.fieldOutputs:
            sd_field = frame.fieldOutputs["SDEG"]
            for val in sd_field.values:
                inst_name = val.instance.name if val.instance else "ASSEMBLY"
                key = (inst_name, int(val.elementLabel))
                sd_val = float(val.data)
                if key not in sdeg_map or sd_val > sdeg_map[key]:
                    sdeg_map[key] = sd_val

        max_mises = 0.0
        if "S" in frame.fieldOutputs:
            for val in frame.fieldOutputs["S"].values:
                m = getattr(val, "mises", None)
                if m is not None and float(m) > max_mises:
                    max_mises = float(m)

        triangles = []
        total_elems = 0
        surviving_elems = 0
        deleted_ids = []
        deleted_bboxes = []

        for inst_name, instance in odb.rootAssembly.instances.items():
            # 建立該 instance 的原始與變形後節點座標表
            orig_coords = {}
            def_coords = {}
            for node in instance.nodes:
                nid = int(node.label)
                c = node.coordinates
                ox, oy, oz = float(c[0]), float(c[1]), float(c[2])
                orig_coords[nid] = (ox, oy, oz)
                dx, dy, dz = disp_map.get((inst_name, nid), (0.0, 0.0, 0.0))
                def_coords[nid] = (ox + scale * dx, oy + scale * dy, oz + scale * dz)

            for elem in instance.elements:
                total_elems += 1
                eid = int(elem.label)
                key = (inst_name, eid)

                is_deleted = False
                if key in status_map and status_map[key] <= status_threshold:
                    is_deleted = True
                elif key not in status_map and key in sdeg_map and sdeg_map[key] >= 0.95:
                    is_deleted = True

                conn = [int(n) for n in elem.connectivity]
                if is_deleted:
                    deleted_ids.append(eid)
                    pts = [orig_coords[n] for n in conn if n in orig_coords]
                    if pts:
                        xs = [p[0] for p in pts]
                        ys = [p[1] for p in pts]
                        zs = [p[2] for p in pts]
                        deleted_bboxes.append(
                            [min(xs), max(xs), min(ys), max(ys), min(zs), max(zs)]
                        )
                    continue

                surviving_elems += 1
                pts_def = [def_coords[n] for n in conn if n in def_coords]
                if len(pts_def) == 3:
                    triangles.append((pts_def[0], pts_def[1], pts_def[2]))
                elif len(pts_def) >= 4:
                    # 將四邊形殼單元切為 2 個三角形（支援 S4R / S4）
                    triangles.append((pts_def[0], pts_def[1], pts_def[2]))
                    triangles.append((pts_def[0], pts_def[2], pts_def[3]))

        _write_ascii_stl(out_stl_path, triangles)

        damage_ratio = (
            100.0 * float(len(deleted_ids)) / float(total_elems)
            if total_elems > 0
            else 0.0
        )
        summary = {
            "odb_path": os.path.abspath(odb_path),
            "step_name": step.name,
            "frame_time_s": float(frame.frameValue),
            "total_elements": total_elems,
            "surviving_elements": surviving_elems,
            "deleted_elements": len(deleted_ids),
            "damage_ratio_pct": round(damage_ratio, 2),
            "max_displacement_m": round(max_disp, 6),
            "max_mises_Pa": round(max_mises, 2),
            "surviving_stl_path": os.path.abspath(out_stl_path),
            "deleted_element_ids": deleted_ids,
            "deleted_element_bboxes": deleted_bboxes,
        }

        out_dir = os.path.dirname(os.path.abspath(out_json_path))
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir)
        with open(out_json_path, "w") as jf:
            json.dump(summary, jf, indent=2)

        print(
            "[ODB EXPORT] total=%d, surviving=%d, deleted=%d (%.2f%%), max_U=%.4f m -> %s"
            % (
                total_elems,
                surviving_elems,
                len(deleted_ids),
                damage_ratio,
                max_disp,
                out_stl_path,
            )
        )
        return summary
    finally:
        odb.close()


if __name__ == "__main__":
    opts = _parse_cli_args(sys.argv[1:])
    export_odb_to_damaged_stl(
        odb_path=opts["odb"],
        out_stl_path=opts["out_stl"],
        out_json_path=opts["out_json"],
        step_name=opts["step"],
        status_threshold=opts["status_threshold"],
        scale=opts["scale"],
    )
