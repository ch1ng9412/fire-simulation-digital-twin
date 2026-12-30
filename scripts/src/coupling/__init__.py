"""Stage 3 / 4 多物理場空間映射與閉環回饋套件（採 PEP 562 延遲匯入，避免 python -m 觸發 RuntimeWarning）。"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORT_MAP: dict[str, tuple[str, str]] = {
    "plot_alignment_check": (".alignment_visualizer", "plot_alignment_check"),
    "plot_mapped_temp_and_pressure": (".alignment_visualizer", "plot_mapped_temp_and_pressure"),
    "plot_probe_overpressure_curves": (".alignment_visualizer", "plot_probe_overpressure_curves"),
    "BlastMappingResult": (".blast_pressure_mapper", "BlastMappingResult"),
    "ProbeSeries": (".blast_pressure_mapper", "ProbeSeries"),
    "load_wall_vtk_snapshots": (".blast_pressure_mapper", "load_wall_vtk_snapshots"),
    "map_blast_pressure_to_abaqus": (".blast_pressure_mapper", "map_blast_pressure_to_abaqus"),
    "read_blastfoam_probes": (".blast_pressure_mapper", "read_blastfoam_probes"),
    "TemperatureMappingResult": (".fds_temp_mapper", "TemperatureMappingResult"),
    "compute_eurocode_reduction_factors": (".fds_temp_mapper", "compute_eurocode_reduction_factors"),
    "extract_fds_temperature_cloud": (".fds_temp_mapper", "extract_fds_temperature_cloud"),
    "map_fds_temperature_to_abaqus": (".fds_temp_mapper", "map_fds_temperature_to_abaqus"),
    "Stage3MappingBundle": (".map_loads_to_abaqus", "Stage3MappingBundle"),
    "run_stage3_mapping": (".map_loads_to_abaqus", "run_stage3_mapping"),
    "ClosedLoopRestartResult": (".stl_to_fds_restart", "ClosedLoopRestartResult"),
    "bboxes_to_fds_holes": (".stl_to_fds_restart", "bboxes_to_fds_holes"),
    "generate_fds_restart_case": (".stl_to_fds_restart", "generate_fds_restart_case"),
    "simulate_damage_from_stage3": (".stl_to_fds_restart", "simulate_damage_from_stage3"),
    "voxelize_stl_to_fds_obst": (".stl_to_fds_restart", "voxelize_stl_to_fds_obst"),
    "StructuralMesh": (".structural_mesh", "StructuralMesh"),
    "build_mingyang_representative_mesh": (".structural_mesh", "build_mingyang_representative_mesh"),
    "export_structural_mesh_inp": (".structural_mesh", "export_structural_mesh_inp"),
    "load_abaqus_inp_mesh": (".structural_mesh", "load_abaqus_inp_mesh"),
}

__all__ = list(_EXPORT_MAP.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORT_MAP:
        mod_rel, attr = _EXPORT_MAP[name]
        mod = importlib.import_module(mod_rel, __name__)
        val = getattr(mod, attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
