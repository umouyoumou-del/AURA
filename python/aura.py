"""Zero-dependency Python ctypes binding for AURA (Aether Unified Runtime Architecture)."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any


class AuraInfo(ctypes.Structure):
    _fields_ = [
        ("isa", ctypes.c_int),
        ("isa_name", ctypes.c_char_p),
        ("logical_cores", ctypes.c_int),
        ("active_threads", ctypes.c_int),
    ]


class Aura:
    def __init__(self, lib_path: str | Path | None = None) -> None:
        if lib_path is None:
            root = Path(__file__).resolve().parents[1]
            for name in ("libaura.so", "libaura.dylib", "aura.dll"):
                cand = root / name
                if cand.exists():
                    lib_path = cand
                    break
        if lib_path is None:
            raise FileNotFoundError("libaura shared library not found; run `make` first")
        self._lib = ctypes.CDLL(str(lib_path))
        self._lib.aura_info.argtypes = [ctypes.POINTER(AuraInfo)]
        self._lib.aura_info.restype = None
        self._lib.aura_set_threads.argtypes = [ctypes.c_int]
        self._lib.aura_set_threads.restype = ctypes.c_int
        self._lib.aura_gemm_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self._lib.aura_gemv_q8_0.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self._lib.aura_quantize_q8_0.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ]
        self._lib.aura_rmsnorm_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ]
        self._lib.aura_softmax_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ]

    def info(self) -> dict[str, Any]:
        st = AuraInfo()
        self._lib.aura_info(ctypes.byref(st))
        return {
            "isa": st.isa,
            "isa_name": st.isa_name.decode("utf-8") if st.isa_name else "unknown",
            "logical_cores": st.logical_cores,
            "active_threads": st.active_threads,
        }

    def set_threads(self, n: int) -> int:
        return int(self._lib.aura_set_threads(int(n)))
