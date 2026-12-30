#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Windows cp950 語系下呼叫 fdsreader 的 UTF-8 相容封裝層。

fdsreader 內部開啟 .smv / .fds 等文字檔時未顯式指定 encoding="utf-8"，
在 Windows 繁體中文預設語系 (cp950) 下遇到含中文字元的 FDS 檔會拋出
UnicodeDecodeError。本模組於建立 Simulation 期間暫時將文字模式預設編碼
導向 UTF-8，避免依賴使用者手動設定 PYTHONUTF8=1。
"""

from __future__ import annotations

import builtins
import io
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


@contextmanager
def utf8_default_open() -> Iterator[None]:
    """暫時將未指定編碼的文字模式 open()/io.open() 預設改為 UTF-8。"""
    orig_open = builtins.open
    orig_io_open = io.open

    def _patched_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if "b" not in mode and "encoding" not in kwargs:
            kwargs["encoding"] = "utf-8"
            kwargs.setdefault("errors", "replace")
        return orig_open(file, mode, *args, **kwargs)

    builtins.open = _patched_open  # type: ignore[assignment]
    io.open = _patched_open  # type: ignore[assignment]
    try:
        yield
    finally:
        builtins.open = orig_open
        io.open = orig_io_open


def open_fdsreader_simulation(sim_dir: Path | str) -> Any:
    """以 UTF-8 安全開啟 fdsreader.Simulation。"""
    import fdsreader  # type: ignore

    with utf8_default_open():
        return fdsreader.Simulation(str(Path(sim_dir).resolve()))
