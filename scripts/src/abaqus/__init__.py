"""Stage 4 Abaqus CLI 封裝套件（採 PEP 562 延遲匯入，避免 python -m 觸發 RuntimeWarning）。"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORT_MAP: dict[str, tuple[str, str]] = {
    "AbaqusRunResult": (".run_abaqus", "AbaqusRunResult"),
    "check_abaqus_ready": (".run_abaqus", "check_abaqus_ready"),
    "build_abaqus_job_command": (".run_abaqus", "build_abaqus_job_command"),
    "build_odb_export_command": (".run_abaqus", "build_odb_export_command"),
    "run_abaqus_job": (".run_abaqus", "run_abaqus_job"),
    "run_abaqus_odb_export": (".run_abaqus", "run_abaqus_odb_export"),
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
