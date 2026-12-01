"""Zero-dependency Python ctypes binding for AURA (Aether Unified Runtime Architecture)."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any


class AuraInfo(ctypes.Structure):
    _fields_ = [
        ("isa", ctypes.c_int),
        ("isa_name", ctypes.c_char_p),
        ("arch", ctypes.c_char_p),
        ("isa_mask", ctypes.c_uint32),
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
        self._lib.aura_isa_name.argtypes = [ctypes.c_int]
        self._lib.aura_isa_name.restype = ctypes.c_char_p
        self._lib.aura_select_isa.argtypes = [ctypes.c_int]
        self._lib.aura_select_isa.restype = ctypes.c_int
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
        self._lib.aura_gemv_q4_k.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self._lib.aura_moe_swiglu_q4_k.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self._lib.aura_quantize_q8_0.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ]
        self._lib.aura_dequant_q8_0.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ]
        self._lib.aura_dequant_q4_k.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ]
        self._lib.aura_rmsnorm_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ]
        self._lib.aura_silu_mul_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ]
        self._lib.aura_softmax_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ]
        self._lib.aura_sdpa_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_int,
        ]

    def info(self) -> dict[str, Any]:
        st = AuraInfo()
        self._lib.aura_info(ctypes.byref(st))
        supported = [
            self._lib.aura_isa_name(i).decode("utf-8")
            for i in range(16)
            if (st.isa_mask & (1 << i))
        ]
        return {
            "arch": st.arch.decode("utf-8") if st.arch else "unknown",
            "isa": st.isa,
            "isa_name": st.isa_name.decode("utf-8") if st.isa_name else "unknown",
            "supported_isas": supported,
            "logical_cores": st.logical_cores,
            "active_threads": st.active_threads,
        }

    def select_isa(self, isa_id: int) -> bool:
        return int(self._lib.aura_select_isa(int(isa_id))) == 0

    def set_threads(self, n: int) -> int:
        return int(self._lib.aura_set_threads(int(n)))
