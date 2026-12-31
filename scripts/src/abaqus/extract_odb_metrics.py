# -*- coding: utf-8 -*-
"""Extract per-component Abaqus ODB metrics and 0-40 ms time-history to JSON (Py2.7/Py3 compatible)."""

import json
import sys
from odbAccess import openOdb


def main():
    odb_path = sys.argv[1]
    out_json = sys.argv[2]
    step_name = sys.argv[3] if len(sys.argv) >= 4 else "BLAST_IMPACT"
    odb = openOdb(odb_path, readOnly=True)
    inst = list(odb.rootAssembly.instances.values())[0]
    step = odb.steps[step_name] if step_name in odb.steps else list(odb.steps.values())[-1]

    comp_names = [
        "WALL_NORTH",
        "WALL_EAST",
        "GLASS_WINDOWS",
        "SLAB_2F",
        "STEEL_COLUMNS",
        "STEEL_BEAMS",
    ]
    comp_stats = {}
    for cname in comp_names:
        if cname not in inst.elementSets:
            continue
        es = inst.elementSets[cname]
        n_elem = len(es.elements)
        e_nids = set()
        for e in es.elements:
            for nid in e.connectivity:
                e_nids.add(nid)
        mx_mises = 0.0
        mx_prin = 0.0
        mx_dmgt = 0.0
        mx_sdeg = 0.0
        mx_temp = 0.0
        mn_temp = 1e9
        mx_u = 0.0
        deleted_last = 0

        for fi, fr in enumerate(step.frames):
            if "S" in fr.fieldOutputs:
                for v in fr.fieldOutputs["S"].getSubset(region=es).values:
                    if v.mises > mx_mises:
                        mx_mises = float(v.mises)
                    if hasattr(v, "maxPrincipal") and v.maxPrincipal > mx_prin:
                        mx_prin = float(v.maxPrincipal)
            if "DAMAGET" in fr.fieldOutputs:
                for v in fr.fieldOutputs["DAMAGET"].getSubset(region=es).values:
                    if v.data > mx_dmgt:
                        mx_dmgt = float(v.data)
            if "SDEG" in fr.fieldOutputs:
                for v in fr.fieldOutputs["SDEG"].getSubset(region=es).values:
                    if v.data > mx_sdeg:
                        mx_sdeg = float(v.data)
            if fi == 0 and "TEMP" in fr.fieldOutputs:
                for v in fr.fieldOutputs["TEMP"].getSubset(region=es).values:
                    tval = float(v.data)
                    if tval > mx_temp:
                        mx_temp = tval
                    if tval < mn_temp:
                        mn_temp = tval
            if "U" in fr.fieldOutputs:
                for v in fr.fieldOutputs["U"].values:
                    if v.nodeLabel in e_nids and float(v.magnitude) > mx_u:
                        mx_u = float(v.magnitude)

        # Count deleted elements in final frame
        last_fr = step.frames[-1]
        if "STATUS" in last_fr.fieldOutputs:
            el_st = {}
            for v in last_fr.fieldOutputs["STATUS"].getSubset(region=es).values:
                cur = el_st.get(v.elementLabel, 1.0)
                if float(v.data) < cur:
                    el_st[v.elementLabel] = float(v.data)
            deleted_last = sum(1 for st in el_st.values() if st <= 0.5)

        comp_stats[cname] = {
            "total_elements": n_elem,
            "deleted_elements": deleted_last,
            "deleted_pct": round(100.0 * deleted_last / max(n_elem, 1), 2),
            "max_mises_MPa": round(mx_mises / 1e6, 3),
            "max_principal_MPa": round(mx_prin / 1e6, 3),
            "max_damage_t": round(mx_dmgt, 4),
            "max_sdeg": round(mx_sdeg, 4),
            "max_displacement_mm": round(mx_u * 1000.0, 3),
            "temp_min_C": round(mn_temp if mn_temp < 1e8 else 0.0, 1),
            "temp_max_C": round(mx_temp, 1),
        }

    # Build 0..40 ms frame-by-frame time history
    glass_es = inst.elementSets["GLASS_WINDOWS"] if "GLASS_WINDOWS" in inst.elementSets else None
    glass_nids = set()
    if glass_es is not None:
        for e in glass_es.elements:
            for nid in e.connectivity:
                glass_nids.add(nid)
    rc_nids = set()
    for rc_name in ("WALL_NORTH", "WALL_EAST", "SLAB_2F"):
        if rc_name in inst.elementSets:
            for e in inst.elementSets[rc_name].elements:
                for nid in e.connectivity:
                    rc_nids.add(nid)

    time_history = []
    for fr in step.frames:
        t_ms = round(float(fr.frameValue) * 1000.0, 3)
        mx_u_glass = 0.0
        mx_u_rc = 0.0
        if "U" in fr.fieldOutputs:
            for v in fr.fieldOutputs["U"].values:
                mag = float(v.magnitude) * 1000.0
                if v.nodeLabel in glass_nids and mag > mx_u_glass:
                    mx_u_glass = mag
                if v.nodeLabel in rc_nids and mag > mx_u_rc:
                    mx_u_rc = mag
        n_del_glass = 0
        if glass_es is not None and "STATUS" in fr.fieldOutputs:
            el_st = {}
            for v in fr.fieldOutputs["STATUS"].getSubset(region=glass_es).values:
                cur = el_st.get(v.elementLabel, 1.0)
                if float(v.data) < cur:
                    el_st[v.elementLabel] = float(v.data)
            n_del_glass = sum(1 for st in el_st.values() if st <= 0.5)
        time_history.append({
            "time_ms": t_ms,
            "glass_max_u_mm": round(mx_u_glass, 3),
            "rc_max_u_mm": round(mx_u_rc, 3),
            "glass_deleted_count": n_del_glass,
        })

    # Extract Explicit energy balance quality metrics (ALLAE/ALLIE hourglass check, ETOTAL)
    energy_balance = {}
    for hr_name, hr in step.historyRegions.items():
        if "ALLIE" in hr.historyOutputs or "ALLAE" in hr.historyOutputs:
            for key in ("ALLIE", "ALLKE", "ALLAE", "ALLSE", "ALLPD", "ALLWK", "ETOTAL"):
                if key in hr.historyOutputs:
                    data = hr.historyOutputs[key].data
                    if data:
                        vals = [float(pair[1]) for pair in data]
                        energy_balance[key + "_final_J"] = round(vals[-1], 4)
                        energy_balance[key + "_max_J"] = round(max(vals), 4)
            allie_max = energy_balance.get("ALLIE_max_J", 0.0)
            allae_max = energy_balance.get("ALLAE_max_J", 0.0)
            if allie_max > 1e-6:
                energy_balance["hourglass_ratio_pct"] = round(100.0 * allae_max / allie_max, 2)
            break

    payload = {
        "odb_path": odb_path,
        "step_name": step.name,
        "components": comp_stats,
        "energy_balance": energy_balance,
        "time_history": time_history,
    }
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    print("Saved ODB metrics to", out_json)
    odb.close()


if __name__ == "__main__":
    main()
