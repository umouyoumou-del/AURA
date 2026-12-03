"""Zero-dependency Python ctypes binding for AURA v0.4 (LLM + Scientific Computing)."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any, Callable


class AuraInfo(ctypes.Structure):
    _fields_ = [
        ("isa", ctypes.c_int),
        ("isa_name", ctypes.c_char_p),
        ("arch", ctypes.c_char_p),
        ("isa_mask", ctypes.c_uint32),
        ("logical_cores", ctypes.c_int),
        ("active_threads", ctypes.c_int),
    ]


class AuraStats(ctypes.Structure):
    _fields_ = [
        ("sum", ctypes.c_double),
        ("mean", ctypes.c_double),
        ("variance", ctypes.c_double),
        ("std_dev", ctypes.c_double),
        ("min_val", ctypes.c_double),
        ("max_val", ctypes.c_double),
        ("l2_norm", ctypes.c_double),
    ]



class AuraMDState(ctypes.Structure):
    _fields_ = [
        ("kinetic_energy", ctypes.c_double),
        ("potential_energy", ctypes.c_double),
        ("total_energy", ctypes.c_double),
        ("temperature", ctypes.c_double),
        ("pressure", ctypes.c_double),
    ]

ODE_RHS_CALLBACK = ctypes.CFUNCTYPE(
    None,
    ctypes.c_double,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_void_p,
)

INTEGRAND_CALLBACK = ctypes.CFUNCTYPE(
    ctypes.c_double,
    ctypes.c_double,
    ctypes.c_void_p,
)



class AuraRTMaterial(ctypes.Structure):
    _fields_ = [
        ("albedo", ctypes.c_float * 3),
        ("emission", ctypes.c_float * 3),
        ("roughness", ctypes.c_float),
        ("metallic", ctypes.c_float),
        ("ior", ctypes.c_float),
        ("mat_type", ctypes.c_int32),
    ]


class AuraFinGreeks(ctypes.Structure):
    _fields_ = [
        ("price", ctypes.c_double),
        ("std_error", ctypes.c_double),
        ("delta", ctypes.c_double),
        ("gamma", ctypes.c_double),
        ("vega", ctypes.c_double),
        ("theta", ctypes.c_double),
        ("rho", ctypes.c_double),
    ]

class AuraFinVarResult(ctypes.Structure):
    _fields_ = [
        ("mc_var", ctypes.c_double),
        ("mc_cvar", ctypes.c_double),
        ("parametric_var", ctypes.c_double),
        ("parametric_cvar", ctypes.c_double),
        ("portfolio_mean", ctypes.c_double),
        ("portfolio_vol", ctypes.c_double),
    ]

class AuraFinBtStats(ctypes.Structure):
    _fields_ = [
        ("final_equity", ctypes.c_double),
        ("total_return", ctypes.c_double),
        ("cagr", ctypes.c_double),
        ("annual_vol", ctypes.c_double),
        ("sharpe_ratio", ctypes.c_double),
        ("sortino_ratio", ctypes.c_double),
        ("calmar_ratio", ctypes.c_double),
        ("max_drawdown", ctypes.c_double),
        ("win_rate", ctypes.c_double),
        ("profit_factor", ctypes.c_double),
        ("total_fees", ctypes.c_double),
        ("total_trades", ctypes.c_int32),
    ]


class AuraNetPktMeta(ctypes.Structure):
    _fields_ = [
        ("src_ip", ctypes.c_uint32),
        ("dst_ip", ctypes.c_uint32),
        ("src_port", ctypes.c_uint16),
        ("dst_port", ctypes.c_uint16),
        ("l4_offset", ctypes.c_uint16),
        ("proto", ctypes.c_uint8),
        ("valid", ctypes.c_uint8),
        ("checksum_ok", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
        ("rss_hash", ctypes.c_uint32),
        ("crc32c", ctypes.c_uint32),
    ]


class AuraRobEdge2D(ctypes.Structure):
    _fields_ = [
        ("i", ctypes.c_int32),
        ("j", ctypes.c_int32),
        ("dx", ctypes.c_double),
        ("dy", ctypes.c_double),
        ("dtheta", ctypes.c_double),
        ("info_xy", ctypes.c_double),
        ("info_theta", ctypes.c_double),
    ]


AURA_OPT_FG_CB = ctypes.CFUNCTYPE(
    ctypes.c_double,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_void_p,
)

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

        # Hardware & thread control
        self._lib.aura_info.argtypes = [ctypes.POINTER(AuraInfo)]
        self._lib.aura_info.restype = None
        self._lib.aura_isa_name.argtypes = [ctypes.c_int]
        self._lib.aura_isa_name.restype = ctypes.c_char_p
        self._lib.aura_select_isa.argtypes = [ctypes.c_int]
        self._lib.aura_select_isa.restype = ctypes.c_int
        self._lib.aura_set_threads.argtypes = [ctypes.c_int]
        self._lib.aura_set_threads.restype = ctypes.c_int

        # LLM FP32 & quantized operators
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

        # Scientific Computing FP64 operators (v0.4)
        self._lib.aura_dgemm.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double,
        ]
        self._lib.aura_dlu_solve.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int,
        ]
        self._lib.aura_dlu_solve.restype = ctypes.c_int
        self._lib.aura_dcholesky.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        self._lib.aura_dcholesky.restype = ctypes.c_int
        self._lib.aura_dcholesky_solve.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int,
        ]
        self._lib.aura_dcholesky_solve.restype = ctypes.c_int
        self._lib.aura_dqr.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int,
        ]
        self._lib.aura_dqr.restype = ctypes.c_int
        self._lib.aura_dlstsq.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self._lib.aura_dlstsq.restype = ctypes.c_int
        self._lib.aura_deigh_sym.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ]
        self._lib.aura_deigh_sym.restype = ctypes.c_int
        self._lib.aura_dsvd.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int,
        ]
        self._lib.aura_dsvd.restype = ctypes.c_int
        self._lib.aura_fft_1d_f64.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int,
        ]
        self._lib.aura_fft_1d_f64.restype = ctypes.c_int
        self._lib.aura_rfft_1d_f64.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ]
        self._lib.aura_rfft_1d_f64.restype = ctypes.c_int
        self._lib.aura_fft_2d_f64.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self._lib.aura_fft_2d_f64.restype = ctypes.c_int
        self._lib.aura_spmv_csr_f64.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_cg_csr_f64.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.aura_cg_csr_f64.restype = ctypes.c_int
        self._lib.aura_gmres_csr_f64.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_double, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.aura_gmres_csr_f64.restype = ctypes.c_int
        self._lib.aura_rk45_solve.argtypes = [
            ODE_RHS_CALLBACK, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        self._lib.aura_rk45_solve.restype = ctypes.c_int
        self._lib.aura_quad_gl.argtypes = [
            INTEGRAND_CALLBACK, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.aura_quad_gl.restype = ctypes.c_int
        self._lib.aura_stats_f64.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(AuraStats),
        ]

        # Physics & HPC Simulation Kernels (v0.5: MD, CFD, FEA, Seismic)
        self._lib.aura_md_lj_coulomb_forces.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.aura_md_lj_coulomb_forces.restype = ctypes.c_int
        self._lib.aura_md_verlet_step.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.POINTER(AuraMDState),
        ]
        self._lib.aura_md_verlet_step.restype = ctypes.c_int
        self._lib.aura_cfd_ns2d_step.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.aura_cfd_ns2d_step.restype = ctypes.c_int
        self._lib.aura_cfd_euler1d_hllc_step.argtypes = [
            ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_cfd_euler1d_hllc_step.restype = ctypes.c_int
        self._lib.aura_fea_solve_2d_tri.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
        ]
        self._lib.aura_fea_solve_2d_tri.restype = ctypes.c_int
        self._lib.aura_fea_solve_3d_tet4.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
        ]
        self._lib.aura_fea_solve_3d_tet4.restype = ctypes.c_int
        self._lib.aura_seismic_acoustic2d_step.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_seismic_acoustic2d_step.restype = ctypes.c_int
        self._lib.aura_seismic_acoustic3d_step.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_seismic_acoustic3d_step.restype = ctypes.c_int
        self._lib.aura_seismic_rtm_correlate.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]

        self._lib.aura_seismic_rtm_correlate.restype = None

        # ---- v0.6 Industrial Physics Kernels ----
        self._lib.aura_fft_3d_f64.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self._lib.aura_fft_3d_f64.restype = ctypes.c_int

        self._lib.aura_md_pme_forces.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_md_pme_forces.restype = ctypes.c_int

        self._lib.aura_md_bonded_forces.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_md_bonded_forces.restype = ctypes.c_int

        self._lib.aura_md_shake.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_md_shake.restype = ctypes.c_int

        self._lib.aura_md_npt_step.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_void_p,
        ]
        self._lib.aura_md_npt_step.restype = ctypes.c_int

        self._lib.aura_cfd_euler2d_weno5_step.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_cfd_euler2d_weno5_step.restype = ctypes.c_int

        self._lib.aura_cfd_ns3d_ibm_step.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ]
        self._lib.aura_cfd_ns3d_ibm_step.restype = ctypes.c_int

        self._lib.aura_fea_solve_3d_hex8.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_fea_solve_3d_hex8.restype = ctypes.c_int

        self._lib.aura_fea_modal_3d_hex8.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_fea_modal_3d_hex8.restype = ctypes.c_int

        self._lib.aura_fea_j2_plastic_2d_tri.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_double, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_fea_j2_plastic_2d_tri.restype = ctypes.c_int

        self._lib.aura_seismic_cpml_init.argtypes = [
            ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_seismic_cpml_init.restype = None

        self._lib.aura_seismic_elastic2d_cpml_step.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_seismic_elastic2d_cpml_step.restype = ctypes.c_int

        self._lib.aura_seismic_fwi2d_grad.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_seismic_fwi2d_grad.restype = ctypes.c_int


        # ---- v0.7 Bioinformatics (Parabricks-style) & CT/MRI Reconstruction ----
        self._lib.aura_bio_sw_affine_batch.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ]
        self._lib.aura_bio_sw_affine_batch.restype = ctypes.c_int

        self._lib.aura_bio_fm_align_batch.argtypes = [
            ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ]
        self._lib.aura_bio_fm_align_batch.restype = ctypes.c_int

        self._lib.aura_bio_pairhmm_batch.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_bio_pairhmm_batch.restype = ctypes.c_int

        self._lib.aura_ct_radon_2d.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ]
        self._lib.aura_ct_radon_2d.restype = ctypes.c_int

        self._lib.aura_ct_fbp_2d.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        self._lib.aura_ct_fbp_2d.restype = ctypes.c_int

        self._lib.aura_ct_sart_2d.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_void_p,
        ]
        self._lib.aura_ct_sart_2d.restype = ctypes.c_int

        self._lib.aura_mri_cs_fista_2d.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_mri_cs_fista_2d.restype = ctypes.c_int

        self._lib.aura_mri_sense_cg_2d.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_double, ctypes.c_int, ctypes.c_double,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_mri_sense_cg_2d.restype = ctypes.c_int



        # ---- v0.8 Rendering Kernels (Path Tracing, Denoising, Volume) ----
        self._lib.aura_rt_pathtrace_bvh.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_rt_pathtrace_bvh.restype = ctypes.c_int

        self._lib.aura_rt_denoise_atrous.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_void_p,
        ]
        self._lib.aura_rt_denoise_atrous.restype = ctypes.c_int

        self._lib.aura_rt_volume_render.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
        ]
        self._lib.aura_rt_volume_render.restype = ctypes.c_int


        # ---- v0.9 Quantitative Finance & Risk Kernels ----
        self._lib.aura_fin_bs_exact.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_void_p,
        ]
        self._lib.aura_fin_bs_exact.restype = ctypes.c_int

        self._lib.aura_fin_mc_price.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_double,
            ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_void_p,
        ]
        self._lib.aura_fin_mc_price.restype = ctypes.c_int

        self._lib.aura_fin_portfolio_var.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_fin_portfolio_var.restype = ctypes.c_int

        self._lib.aura_fin_backtest.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_fin_backtest.restype = ctypes.c_int


        # ---- v1.0 RAPIDS Scan/GroupBy, FAISS/CAGRA & cuGraph Kernels ----
        self._lib.aura_df_prefix_sum_f64.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        self._lib.aura_df_prefix_sum_f64.restype = ctypes.c_int

        self._lib.aura_df_radix_sort_i64.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        self._lib.aura_df_radix_sort_i64.restype = ctypes.c_int

        self._lib.aura_df_hash_groupby_agg.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_df_hash_groupby_agg.restype = ctypes.c_int

        self._lib.aura_vec_flat_topk_f32.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_vec_flat_topk_f32.restype = ctypes.c_int

        self._lib.aura_vec_ivf_flat_search_f32.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_vec_ivf_flat_search_f32.restype = ctypes.c_int

        self._lib.aura_vec_cagra_search_f32.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_vec_cagra_search_f32.restype = ctypes.c_int

        self._lib.aura_graph_pagerank.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_graph_pagerank.restype = ctypes.c_int

        self._lib.aura_graph_bfs.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_graph_bfs.restype = ctypes.c_int

        self._lib.aura_graph_sssp_dijkstra.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_graph_sssp_dijkstra.restype = ctypes.c_int

        self._lib.aura_graph_community_lpa.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_graph_community_lpa.restype = ctypes.c_int


        # ---- v1.1 zkSNARK Kernels (Goldilocks NTT & BN254 Pippenger MSM) ----
        self._lib.aura_zk_ntt_u64.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self._lib.aura_zk_ntt_u64.restype = ctypes.c_int

        self._lib.aura_zk_poly_mul_ntt_u64.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ]
        self._lib.aura_zk_poly_mul_ntt_u64.restype = ctypes.c_int

        self._lib.aura_zk_msm_bn254.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_zk_msm_bn254.restype = ctypes.c_int


        # ---- v1.2 Image & Video Processing Kernels ----
        self._lib.aura_vid_superres_2d.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
        ]
        self._lib.aura_vid_superres_2d.restype = ctypes.c_int

        self._lib.aura_vid_denoise_bilateral.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_void_p,
        ]
        self._lib.aura_vid_denoise_bilateral.restype = ctypes.c_int

        self._lib.aura_vid_denoise_nlm.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
        ]
        self._lib.aura_vid_denoise_nlm.restype = ctypes.c_int

        self._lib.aura_vid_stabilize_seq.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_vid_stabilize_seq.restype = ctypes.c_int

        self._lib.aura_vid_filter_2d.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_void_p,
        ]
        self._lib.aura_vid_filter_2d.restype = ctypes.c_int


        # ---- v1.3 DOCA Packet Processing, 5G NR PHY & Software Routing ----
        self._lib.aura_net_parse_ipv4_batch.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        self._lib.aura_net_parse_ipv4_batch.restype = ctypes.c_int

        self._lib.aura_net_dpi_ac_batch.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_net_dpi_ac_batch.restype = ctypes.c_int

        self._lib.aura_phy5g_ofdm_mod.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_phy5g_ofdm_mod.restype = ctypes.c_int

        self._lib.aura_phy5g_ofdm_demod.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_phy5g_ofdm_demod.restype = ctypes.c_int

        self._lib.aura_phy5g_mimo_mmse_eq.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_phy5g_mimo_mmse_eq.restype = ctypes.c_int

        self._lib.aura_phy5g_ldpc_minsum.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_double, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_phy5g_ldpc_minsum.restype = ctypes.c_int

        self._lib.aura_route_lpm_ipv4_batch.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_route_lpm_ipv4_batch.restype = ctypes.c_int


        # ---- v1.4 Robotics Kernels (SLAM, 3D ICP, EKF Fusion, A* Plan) ----
        self._lib.aura_rob_slam_posegraph_2d.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_rob_slam_posegraph_2d.restype = ctypes.c_int

        self._lib.aura_rob_icp_3d.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_double, ctypes.c_double,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_rob_icp_3d.restype = ctypes.c_int

        self._lib.aura_rob_ekf_fuse_2d.argtypes = [
            ctypes.c_int, ctypes.c_double, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_void_p,
        ]
        self._lib.aura_rob_ekf_fuse_2d.restype = ctypes.c_int

        self._lib.aura_rob_astar_2d.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_rob_astar_2d.restype = ctypes.c_int


        # ---- v1.5 Pro Cross-Cutting Kernels ----
        self._lib.aura_opt_lbfgs.argtypes = [
            ctypes.c_int, ctypes.c_void_p, AURA_OPT_FG_CB, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_opt_lbfgs.restype = ctypes.c_int

        self._lib.aura_sig_stft_f64.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_sig_stft_f64.restype = ctypes.c_int

        self._lib.aura_sig_fir_filter_f64.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ]
        self._lib.aura_sig_fir_filter_f64.restype = ctypes.c_int

        self._lib.aura_rob_voxel_downsample_3d.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_double, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_rob_voxel_downsample_3d.restype = ctypes.c_int

        self._lib.aura_rob_rrt_star_2d.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_uint64,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_rob_rrt_star_2d.restype = ctypes.c_int

        self._lib.aura_crypto_sha256_batch.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_crypto_sha256_batch.restype = ctypes.c_int

        self._lib.aura_crypto_merkle_root_sha256.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_crypto_merkle_root_sha256.restype = ctypes.c_int

        # ---- Optional init.ae Compiled Control Plane (libaura_ctrl.so) ----
        self._ctrl = None
        ctrl_path = str(Path(self._lib._name).resolve().parent / "libaura_ctrl.so")
        if Path(ctrl_path).exists():
            try:
                self._ctrl = ctypes.CDLL(ctrl_path)
                self._ctrl.aura_ctrl_version.argtypes = []
                self._ctrl.aura_ctrl_version.restype = ctypes.c_char_p
                self._ctrl.aura_ctrl_krylov_should_stop.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int]
                self._ctrl.aura_ctrl_krylov_should_stop.restype = ctypes.c_int
                self._ctrl.aura_ctrl_md_pme_grid.argtypes = [ctypes.c_double, ctypes.c_double]
                self._ctrl.aura_ctrl_md_pme_grid.restype = ctypes.c_int
                self._ctrl.aura_ctrl_cfd_cfl_dt.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double]
                self._ctrl.aura_ctrl_cfd_cfl_dt.restype = ctypes.c_double
                self._ctrl.aura_ctrl_fea_nr_converged.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int]
                self._ctrl.aura_ctrl_fea_nr_converged.restype = ctypes.c_int
                self._ctrl.aura_ctrl_fwi_step_size.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_int]
                self._ctrl.aura_ctrl_fwi_step_size.restype = ctypes.c_double
                self._ctrl.aura_ctrl_bio_mapq.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
                self._ctrl.aura_ctrl_bio_mapq.restype = ctypes.c_int
                self._ctrl.aura_ctrl_bio_pass_qc.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
                self._ctrl.aura_ctrl_bio_pass_qc.restype = ctypes.c_int
                self._ctrl.aura_ctrl_ct_plan_mode.argtypes = [ctypes.c_int, ctypes.c_int]
                self._ctrl.aura_ctrl_ct_plan_mode.restype = ctypes.c_int
                self._ctrl.aura_ctrl_mri_fista_next_t.argtypes = [ctypes.c_double]
                self._ctrl.aura_ctrl_mri_fista_next_t.restype = ctypes.c_double
                self._ctrl.aura_ctrl_rt_rr_prob.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int]
                self._ctrl.aura_ctrl_rt_rr_prob.restype = ctypes.c_double
                self._ctrl.aura_ctrl_rt_denoise_passes.argtypes = [ctypes.c_int]
                self._ctrl.aura_ctrl_rt_denoise_passes.restype = ctypes.c_int
                self._ctrl.aura_ctrl_rt_vol_step.argtypes = [ctypes.c_double, ctypes.c_double]
                self._ctrl.aura_ctrl_rt_vol_step.restype = ctypes.c_double
                self._ctrl.aura_ctrl_fin_kelly_fraction.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
                self._ctrl.aura_ctrl_fin_kelly_fraction.restype = ctypes.c_double
                self._ctrl.aura_ctrl_fin_var_breach.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double]
                self._ctrl.aura_ctrl_fin_var_breach.restype = ctypes.c_int
                self._ctrl.aura_ctrl_fin_mc_paths_needed.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int]
                self._ctrl.aura_ctrl_fin_mc_paths_needed.restype = ctypes.c_int
                self._ctrl.aura_ctrl_vec_route_index.argtypes = [ctypes.c_int, ctypes.c_int]
                self._ctrl.aura_ctrl_vec_route_index.restype = ctypes.c_int
                self._ctrl.aura_ctrl_vec_plan_nprobe.argtypes = [ctypes.c_int, ctypes.c_double]
                self._ctrl.aura_ctrl_vec_plan_nprobe.restype = ctypes.c_int
                self._ctrl.aura_ctrl_graph_pr_converged.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int]
                self._ctrl.aura_ctrl_graph_pr_converged.restype = ctypes.c_int
                self._ctrl.aura_ctrl_zk_msm_window_bits.argtypes = [ctypes.c_int]
                self._ctrl.aura_ctrl_zk_msm_window_bits.restype = ctypes.c_int
                self._ctrl.aura_ctrl_zk_ntt_pad_size.argtypes = [ctypes.c_int, ctypes.c_int]
                self._ctrl.aura_ctrl_zk_ntt_pad_size.restype = ctypes.c_int
                self._ctrl.aura_ctrl_vid_denoise_strength.argtypes = [ctypes.c_double]
                self._ctrl.aura_ctrl_vid_denoise_strength.restype = ctypes.c_double
                self._ctrl.aura_ctrl_vid_stab_radius.argtypes = [ctypes.c_double, ctypes.c_double]
                self._ctrl.aura_ctrl_vid_stab_radius.restype = ctypes.c_int
                self._ctrl.aura_ctrl_vid_sr_sharpness.argtypes = [ctypes.c_double]
                self._ctrl.aura_ctrl_vid_sr_sharpness.restype = ctypes.c_double
                self._ctrl.aura_ctrl_phy5g_mcs_select.argtypes = [ctypes.c_double]
                self._ctrl.aura_ctrl_phy5g_mcs_select.restype = ctypes.c_int
                self._ctrl.aura_ctrl_net_rss_queue.argtypes = [ctypes.c_int, ctypes.c_int]
                self._ctrl.aura_ctrl_net_rss_queue.restype = ctypes.c_int
                self._ctrl.aura_ctrl_route_ecmp_select.argtypes = [ctypes.c_int, ctypes.c_int]
                self._ctrl.aura_ctrl_route_ecmp_select.restype = ctypes.c_int
                self._ctrl.aura_ctrl_rob_icp_converged.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int]
                self._ctrl.aura_ctrl_rob_icp_converged.restype = ctypes.c_int
                self._ctrl.aura_ctrl_rob_ekf_mahalanobis_gate.argtypes = [ctypes.c_double, ctypes.c_double]
                self._ctrl.aura_ctrl_rob_ekf_mahalanobis_gate.restype = ctypes.c_int
                self._ctrl.aura_ctrl_rob_plan_safety_speed.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
                self._ctrl.aura_ctrl_rob_plan_safety_speed.restype = ctypes.c_double
                self._ctrl.aura_ctrl_opt_lbfgs_converged.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int]
                self._ctrl.aura_ctrl_opt_lbfgs_converged.restype = ctypes.c_int
                self._ctrl.aura_ctrl_rob_rrt_step.argtypes = [ctypes.c_double]
                self._ctrl.aura_ctrl_rob_rrt_step.restype = ctypes.c_double
            except OSError:
                self._ctrl = None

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

    # -------- High-level NumPy-friendly Scientific Computing Wrappers --------

    def dgemm(self, A, B, alpha: float = 1.0, beta: float = 0.0, out=None):
        import numpy as np
        A = np.ascontiguousarray(A, dtype=np.float64)
        B = np.ascontiguousarray(B, dtype=np.float64)
        M, K = A.shape
        K2, N = B.shape
        if K != K2:
            raise ValueError(f"Shape mismatch: {A.shape} vs {B.shape}")
        C = np.zeros((M, N), dtype=np.float64) if out is None else np.ascontiguousarray(out, dtype=np.float64)
        self._lib.aura_dgemm(A.ctypes.data, B.ctypes.data, C.ctypes.data, M, N, K, float(alpha), float(beta))
        return C

    def solve(self, A, B):
        import numpy as np
        A = np.ascontiguousarray(A, dtype=np.float64)
        B_arr = np.ascontiguousarray(B, dtype=np.float64)
        is_1d = B_arr.ndim == 1
        if is_1d:
            B_arr = B_arr[:, None]
        n = A.shape[0]
        nrhs = B_arr.shape[1]
        X = np.empty((n, nrhs), dtype=np.float64)
        rc = self._lib.aura_dlu_solve(A.ctypes.data, B_arr.ctypes.data, X.ctypes.data, n, nrhs)
        if rc != 0:
            raise np.linalg.LinAlgError("Singular matrix in aura_dlu_solve")
        return X[:, 0] if is_1d else X

    def cholesky(self, A):
        import numpy as np
        A = np.ascontiguousarray(A, dtype=np.float64)
        n = A.shape[0]
        L = np.zeros((n, n), dtype=np.float64)
        rc = self._lib.aura_dcholesky(A.ctypes.data, L.ctypes.data, n)
        if rc != 0:
            raise np.linalg.LinAlgError("Matrix is not positive definite")
        return L

    def qr(self, A):
        import numpy as np
        A = np.ascontiguousarray(A, dtype=np.float64)
        m, n = A.shape
        Q = np.empty((m, n), dtype=np.float64)
        R = np.empty((n, n), dtype=np.float64)
        rc = self._lib.aura_dqr(A.ctypes.data, Q.ctypes.data, R.ctypes.data, m, n)
        if rc != 0:
            raise RuntimeError("aura_dqr failed")
        return Q, R

    def lstsq(self, A, B):
        import numpy as np
        A = np.ascontiguousarray(A, dtype=np.float64)
        B_arr = np.ascontiguousarray(B, dtype=np.float64)
        is_1d = B_arr.ndim == 1
        if is_1d:
            B_arr = B_arr[:, None]
        m, n = A.shape
        nrhs = B_arr.shape[1]
        X = np.empty((n, nrhs), dtype=np.float64)
        rc = self._lib.aura_dlstsq(A.ctypes.data, B_arr.ctypes.data, X.ctypes.data, m, n, nrhs)
        if rc != 0:
            raise np.linalg.LinAlgError("Rank-deficient matrix in aura_dlstsq")
        return X[:, 0] if is_1d else X

    def eigh(self, A):
        import numpy as np
        A = np.ascontiguousarray(A, dtype=np.float64)
        n = A.shape[0]
        evals = np.empty(n, dtype=np.float64)
        evecs = np.empty((n, n), dtype=np.float64)
        rc = self._lib.aura_deigh_sym(A.ctypes.data, evals.ctypes.data, evecs.ctypes.data, n)
        if rc != 0:
            raise RuntimeError("aura_deigh_sym failed to converge")
        return evals, evecs

    def svd(self, A):
        import numpy as np
        A = np.ascontiguousarray(A, dtype=np.float64)
        m, n = A.shape
        k = min(m, n)
        U = np.empty((m, k), dtype=np.float64)
        S = np.empty(k, dtype=np.float64)
        Vt = np.empty((k, n), dtype=np.float64)
        rc = self._lib.aura_dsvd(A.ctypes.data, U.ctypes.data, S.ctypes.data, Vt.ctypes.data, m, n)
        if rc != 0:
            raise RuntimeError("aura_dsvd failed")
        return U, S, Vt

    def fft(self, x, inverse: bool = False):
        import numpy as np
        arr = np.asarray(x, dtype=np.complex128)
        re = np.ascontiguousarray(arr.real, dtype=np.float64)
        im = np.ascontiguousarray(arr.imag, dtype=np.float64)
        ore = np.empty_like(re)
        oim = np.empty_like(im)
        self._lib.aura_fft_1d_f64(re.ctypes.data, im.ctypes.data, ore.ctypes.data, oim.ctypes.data, len(re), int(inverse))
        return ore + 1j * oim

    def fft2(self, x, inverse: bool = False):
        import numpy as np
        arr = np.asarray(x, dtype=np.complex128)
        re = np.ascontiguousarray(arr.real, dtype=np.float64)
        im = np.ascontiguousarray(arr.imag, dtype=np.float64)
        ore = np.empty_like(re)
        oim = np.empty_like(im)
        rows, cols = re.shape
        self._lib.aura_fft_2d_f64(re.ctypes.data, im.ctypes.data, ore.ctypes.data, oim.ctypes.data, rows, cols, int(inverse))
        return ore + 1j * oim

    def spmv_csr(self, indptr, indices, data, x):
        import numpy as np
        indptr = np.ascontiguousarray(indptr, dtype=np.int32)
        indices = np.ascontiguousarray(indices, dtype=np.int32)
        data = np.ascontiguousarray(data, dtype=np.float64)
        x = np.ascontiguousarray(x, dtype=np.float64)
        n = len(indptr) - 1
        y = np.empty(n, dtype=np.float64)
        self._lib.aura_spmv_csr_f64(n, indptr.ctypes.data, indices.ctypes.data, data.ctypes.data, x.ctypes.data, y.ctypes.data)
        return y

    def cg_csr(self, indptr, indices, data, b, x0=None, tol: float = 1e-12, max_iter: int = 2000):
        import numpy as np
        indptr = np.ascontiguousarray(indptr, dtype=np.int32)
        indices = np.ascontiguousarray(indices, dtype=np.int32)
        data = np.ascontiguousarray(data, dtype=np.float64)
        b = np.ascontiguousarray(b, dtype=np.float64)
        n = len(b)
        x = np.zeros(n, dtype=np.float64) if x0 is None else np.array(x0, dtype=np.float64, copy=True)
        iters = ctypes.c_int(0)
        res = ctypes.c_double(0.0)
        rc = self._lib.aura_cg_csr_f64(
            n, indptr.ctypes.data, indices.ctypes.data, data.ctypes.data,
            b.ctypes.data, x.ctypes.data, float(tol), int(max_iter),
            ctypes.byref(iters), ctypes.byref(res),
        )
        return x, {"converged": rc == 0, "iters": iters.value, "rel_res": res.value}

    def gmres_csr(self, indptr, indices, data, b, x0=None, restart: int = 30, tol: float = 1e-12, max_iter: int = 2000):
        import numpy as np
        indptr = np.ascontiguousarray(indptr, dtype=np.int32)
        indices = np.ascontiguousarray(indices, dtype=np.int32)
        data = np.ascontiguousarray(data, dtype=np.float64)
        b = np.ascontiguousarray(b, dtype=np.float64)
        n = len(b)
        x = np.zeros(n, dtype=np.float64) if x0 is None else np.array(x0, dtype=np.float64, copy=True)
        iters = ctypes.c_int(0)
        res = ctypes.c_double(0.0)
        rc = self._lib.aura_gmres_csr_f64(
            n, indptr.ctypes.data, indices.ctypes.data, data.ctypes.data,
            b.ctypes.data, x.ctypes.data, int(restart), float(tol), int(max_iter),
            ctypes.byref(iters), ctypes.byref(res),
        )
        return x, {"converged": rc == 0, "iters": iters.value, "rel_res": res.value}

    def rk45(self, rhs: Callable[[float, Any], Any], t_span: tuple[float, float], y0, rtol: float = 1e-10, atol: float = 1e-12, max_steps: int = 100000):
        import numpy as np
        y0_arr = np.ascontiguousarray(y0, dtype=np.float64)
        dim = len(y0_arr)
        y_out = np.empty(dim, dtype=np.float64)
        steps = ctypes.c_int(0)

        @ODE_RHS_CALLBACK
        def _cb(t, y_ptr, dydt_ptr, _ud):
            yv = np.ctypeslib.as_array(y_ptr, shape=(dim,))
            res = rhs(float(t), yv)
            for i in range(dim):
                dydt_ptr[i] = float(res[i])

        rc = self._lib.aura_rk45_solve(
            _cb, None, dim, float(t_span[0]), float(t_span[1]),
            y0_arr.ctypes.data, y_out.ctypes.data,
            float(rtol), float(atol), int(max_steps), ctypes.byref(steps),
        )
        return y_out, {"converged": rc == 0, "steps": steps.value}

    def quad(self, func: Callable[[float], float], a: float, b: float, tol: float = 1e-12, max_depth: int = 20):
        val = ctypes.c_double(0.0)
        err = ctypes.c_double(0.0)

        @INTEGRAND_CALLBACK
        def _cb(x, _ud):
            return float(func(float(x)))

        self._lib.aura_quad_gl(_cb, None, float(a), float(b), float(tol), int(max_depth), ctypes.byref(val), ctypes.byref(err))
        return val.value, err.value

    def stats(self, x) -> dict[str, float]:
        import numpy as np
        arr = np.ascontiguousarray(x, dtype=np.float64)
        st = AuraStats()
        self._lib.aura_stats_f64(arr.ctypes.data, len(arr), ctypes.byref(st))
        return {
            "sum": st.sum,
            "mean": st.mean,
            "variance": st.variance,
            "std_dev": st.std_dev,
            "min": st.min_val,
            "max": st.max_val,
            "l2_norm": st.l2_norm,
        }

    # -------- v0.5 Physics & HPC Wrappers (MD, CFD, FEA, Seismic) --------

    def md_lj_forces(self, pos, box, sigma=1.0, eps=1.0, rcut=2.5, charges=None, coulomb_k=0.0):
        import numpy as np
        pos = np.ascontiguousarray(pos, dtype=np.float64)
        box_arr = np.ascontiguousarray(box, dtype=np.float64)
        q_ptr = None
        if charges is not None:
            charges = np.ascontiguousarray(charges, dtype=np.float64)
            q_ptr = charges.ctypes.data
        forces = np.zeros_like(pos)
        pe = ctypes.c_double(0.0)
        vir = ctypes.c_double(0.0)
        self._lib.aura_md_lj_coulomb_forces(
            len(pos), pos.ctypes.data, q_ptr, box_arr.ctypes.data,
            float(sigma), float(eps), float(rcut), float(coulomb_k),
            forces.ctypes.data, ctypes.byref(pe), ctypes.byref(vir),
        )
        return forces, pe.value, vir.value

    def md_verlet_step(self, pos, vel, forces, box, dt, sigma=1.0, eps=1.0, rcut=2.5,
                       masses=None, charges=None, coulomb_k=0.0, target_temp=0.0, tau_t=0.0):
        import numpy as np
        box_arr = np.ascontiguousarray(box, dtype=np.float64)
        m_ptr = None
        if masses is not None:
            masses = np.ascontiguousarray(masses, dtype=np.float64)
            m_ptr = masses.ctypes.data
        q_ptr = None
        if charges is not None:
            charges = np.ascontiguousarray(charges, dtype=np.float64)
            q_ptr = charges.ctypes.data
        st = AuraMDState()
        self._lib.aura_md_verlet_step(
            len(pos), pos.ctypes.data, vel.ctypes.data, forces.ctypes.data,
            m_ptr, q_ptr, box_arr.ctypes.data,
            float(sigma), float(eps), float(rcut), float(coulomb_k),
            float(dt), float(target_temp), float(tau_t), ctypes.byref(st),
        )
        return {
            "ke": st.kinetic_energy, "pe": st.potential_energy,
            "total_e": st.total_energy, "temp": st.temperature, "pressure": st.pressure,
        }

    def cfd_ns2d_step(self, u, v, p, dx, dy, dt, nu, rho=1.0, lid_u=1.0, poisson_iters=80):
        ny, nx = u.shape
        max_div = ctypes.c_double(0.0)
        self._lib.aura_cfd_ns2d_step(
            nx, ny, float(dx), float(dy), float(dt), float(nu), float(rho), float(lid_u),
            u.ctypes.data, v.ctypes.data, p.ctypes.data, int(poisson_iters), ctypes.byref(max_div),
        )
        return max_div.value

    def cfd_euler1d_hllc_step(self, rho, mom, ener, dx, dt, gamma=1.4):
        self._lib.aura_cfd_euler1d_hllc_step(
            len(rho), float(dx), float(dt), float(gamma),
            rho.ctypes.data, mom.ctypes.data, ener.ctypes.data,
        )

    def fea_solve_2d_tri(self, coords, elems, E, nu, forces, bc_dofs, bc_vals=None,
                         thickness=1.0, plane_strain=False, tol=1e-12, max_iter=10000):
        import numpy as np
        coords = np.ascontiguousarray(coords, dtype=np.float64)
        elems = np.ascontiguousarray(elems, dtype=np.int32)
        forces = np.ascontiguousarray(forces, dtype=np.float64)
        bc_dofs = np.ascontiguousarray(bc_dofs, dtype=np.int32)
        bc_ptr = None
        if bc_vals is not None:
            bc_vals = np.ascontiguousarray(bc_vals, dtype=np.float64)
            bc_ptr = bc_vals.ctypes.data
        disp = np.zeros(2 * len(coords), dtype=np.float64)
        vm = np.zeros(len(elems), dtype=np.float64)
        iters = ctypes.c_int(0)
        rc = self._lib.aura_fea_solve_2d_tri(
            len(coords), coords.ctypes.data, len(elems), elems.ctypes.data,
            float(E), float(nu), float(thickness), int(plane_strain),
            forces.ctypes.data, len(bc_dofs), bc_dofs.ctypes.data, bc_ptr,
            float(tol), int(max_iter), disp.ctypes.data, vm.ctypes.data, ctypes.byref(iters),
        )
        return disp, vm, {"converged": rc == 0, "iters": iters.value}

    def fea_solve_3d_tet4(self, coords, elems, E, nu, forces, bc_dofs, bc_vals=None,
                          tol=1e-12, max_iter=20000):
        import numpy as np
        coords = np.ascontiguousarray(coords, dtype=np.float64)
        elems = np.ascontiguousarray(elems, dtype=np.int32)
        forces = np.ascontiguousarray(forces, dtype=np.float64)
        bc_dofs = np.ascontiguousarray(bc_dofs, dtype=np.int32)
        bc_ptr = None
        if bc_vals is not None:
            bc_vals = np.ascontiguousarray(bc_vals, dtype=np.float64)
            bc_ptr = bc_vals.ctypes.data
        disp = np.zeros(3 * len(coords), dtype=np.float64)
        vm = np.zeros(len(elems), dtype=np.float64)
        iters = ctypes.c_int(0)
        rc = self._lib.aura_fea_solve_3d_tet4(
            len(coords), coords.ctypes.data, len(elems), elems.ctypes.data,
            float(E), float(nu),
            forces.ctypes.data, len(bc_dofs), bc_dofs.ctypes.data, bc_ptr,
            float(tol), int(max_iter), disp.ctypes.data, vm.ctypes.data, ctypes.byref(iters),
        )
        return disp, vm, {"converged": rc == 0, "iters": iters.value}

    def seismic_acoustic2d_step(self, vel, u_prev, u_curr, u_next, dx, dz, dt, damp=None):
        nz, nx = vel.shape
        d_ptr = damp.ctypes.data if damp is not None else None
        self._lib.aura_seismic_acoustic2d_step(
            nx, nz, float(dx), float(dz), float(dt),
            vel.ctypes.data, d_ptr, u_prev.ctypes.data, u_curr.ctypes.data, u_next.ctypes.data,
        )

    def seismic_acoustic3d_step(self, vel, u_prev, u_curr, u_next, dx, dy, dz, dt, damp=None):
        nz, ny, nx = vel.shape
        d_ptr = damp.ctypes.data if damp is not None else None
        self._lib.aura_seismic_acoustic3d_step(
            nx, ny, nz, float(dx), float(dy), float(dz), float(dt),
            vel.ctypes.data, d_ptr, u_prev.ctypes.data, u_curr.ctypes.data, u_next.ctypes.data,
        )

    def seismic_rtm_correlate(self, src_wave, rec_wave, image, illum=None):
        i_ptr = illum.ctypes.data if illum is not None else None
        self._lib.aura_seismic_rtm_correlate(
            src_wave.size, src_wave.ctypes.data, rec_wave.ctypes.data, image.ctypes.data, i_ptr,
        )


    # -------- v0.6 Industrial Physics Wrappers --------

    def fft3d(self, x, inverse: bool = False):
        import numpy as np
        arr = np.ascontiguousarray(x, dtype=np.complex128)
        nx, ny, nz = arr.shape
        in_re = np.ascontiguousarray(arr.real, dtype=np.float64)
        in_im = np.ascontiguousarray(arr.imag, dtype=np.float64)
        out_re = np.empty_like(in_re)
        out_im = np.empty_like(in_im)
        self._lib.aura_fft_3d_f64(
            in_re.ctypes.data, in_im.ctypes.data, out_re.ctypes.data, out_im.ctypes.data,
            nx, ny, nz, 1 if inverse else 0,
        )
        return out_re + 1j * out_im

    def md_pme_forces(self, pos, charges, box, rcut, alpha, grid=(32, 32, 32), coulomb_k=1.0):
        import numpy as np
        pos = np.ascontiguousarray(pos, dtype=np.float64)
        charges = np.ascontiguousarray(charges, dtype=np.float64)
        box = np.ascontiguousarray(box, dtype=np.float64)
        forces = np.zeros_like(pos)
        pe_r, pe_k, pe_s = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_double(0.0)
        self._lib.aura_md_pme_forces(
            len(pos), pos.ctypes.data, charges.ctypes.data, box.ctypes.data,
            float(rcut), float(alpha), int(grid[0]), int(grid[1]), int(grid[2]),
            float(coulomb_k), forces.ctypes.data,
            ctypes.byref(pe_r), ctypes.byref(pe_k), ctypes.byref(pe_s),
        )
        return forces, pe_r.value, pe_k.value, pe_s.value

    def md_bonded_forces(self, pos, box, bonds=None, angles=None, dihedrals=None):
        import numpy as np
        pos = np.ascontiguousarray(pos, dtype=np.float64)
        box = np.ascontiguousarray(box, dtype=np.float64)
        forces = np.zeros_like(pos)
        nb = len(bonds[0]) if bonds else 0
        b_idx = np.ascontiguousarray(bonds[0], dtype=np.int32) if nb else None
        b_k = np.ascontiguousarray(bonds[1], dtype=np.float64) if nb else None
        b_r0 = np.ascontiguousarray(bonds[2], dtype=np.float64) if nb else None
        na = len(angles[0]) if angles else 0
        a_idx = np.ascontiguousarray(angles[0], dtype=np.int32) if na else None
        a_k = np.ascontiguousarray(angles[1], dtype=np.float64) if na else None
        a_t0 = np.ascontiguousarray(angles[2], dtype=np.float64) if na else None
        nd = len(dihedrals[0]) if dihedrals else 0
        d_idx = np.ascontiguousarray(dihedrals[0], dtype=np.int32) if nd else None
        d_k = np.ascontiguousarray(dihedrals[1], dtype=np.float64) if nd else None
        d_n = np.ascontiguousarray(dihedrals[2], dtype=np.int32) if nd else None
        d_del = np.ascontiguousarray(dihedrals[3], dtype=np.float64) if nd else None
        eb, ea, ed = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_double(0.0)
        self._lib.aura_md_bonded_forces(
            len(pos), pos.ctypes.data, box.ctypes.data,
            nb, b_idx.ctypes.data if nb else None, b_k.ctypes.data if nb else None, b_r0.ctypes.data if nb else None,
            na, a_idx.ctypes.data if na else None, a_k.ctypes.data if na else None, a_t0.ctypes.data if na else None,
            nd, d_idx.ctypes.data if nd else None, d_k.ctypes.data if nd else None,
            d_n.ctypes.data if nd else None, d_del.ctypes.data if nd else None,
            forces.ctypes.data, ctypes.byref(eb), ctypes.byref(ea), ctypes.byref(ed),
        )
        return forces, eb.value, ea.value, ed.value

    def md_shake(self, pos_old, pos_new, vel, masses, box, pairs, dists,
                 dt=0.002, tol=1e-10, max_iter=100):
        import numpy as np
        pos_old = np.ascontiguousarray(pos_old, dtype=np.float64)
        masses = np.ascontiguousarray(masses, dtype=np.float64)
        box = np.ascontiguousarray(box, dtype=np.float64)
        pairs = np.ascontiguousarray(pairs, dtype=np.int32)
        dists = np.ascontiguousarray(dists, dtype=np.float64)
        iters = ctypes.c_int(0)
        max_err = ctypes.c_double(0.0)
        rc = self._lib.aura_md_shake(
            len(pos_old), pos_old.ctypes.data, pos_new.ctypes.data,
            vel.ctypes.data if vel is not None else None,
            masses.ctypes.data, box.ctypes.data, len(pairs), pairs.ctypes.data, dists.ctypes.data,
            float(dt), float(tol), int(max_iter), ctypes.byref(iters), ctypes.byref(max_err),
        )
        return {"converged": rc == 0, "iters": iters.value, "max_err": max_err.value}

    def md_npt_step(self, pos, vel, forces, masses, charges, box,
                    sigma, eps, rcut, coulomb_k, dt,
                    target_temp, nh_q, nh_xi, target_press=0.0, tau_p=0.0, compressibility=0.0):
        xi = ctypes.c_double(float(nh_xi))
        st = AuraMDState()
        c_ptr = charges.ctypes.data if charges is not None else None
        self._lib.aura_md_npt_step(
            len(pos), pos.ctypes.data, vel.ctypes.data, forces.ctypes.data,
            masses.ctypes.data, c_ptr, box.ctypes.data,
            float(sigma), float(eps), float(rcut), float(coulomb_k), float(dt),
            float(target_temp), float(nh_q), ctypes.byref(xi),
            float(target_press), float(tau_p), float(compressibility), ctypes.byref(st),
        )
        return {
            "potential_energy": st.potential_energy,
            "kinetic_energy": st.kinetic_energy,
            "total_energy": st.total_energy,
            "temperature": st.temperature,
            "pressure": st.pressure,
        }, xi.value

    def cfd_euler2d_weno5_step(self, rho, mom_x, mom_y, ener, dx, dy, dt,
                               gamma=1.4, periodic=False):
        ny, nx = rho.shape
        self._lib.aura_cfd_euler2d_weno5_step(
            nx, ny, float(dx), float(dy), float(dt), float(gamma), 1 if periodic else 0,
            rho.ctypes.data, mom_x.ctypes.data, mom_y.ctypes.data, ener.ctypes.data,
        )

    def cfd_ns3d_ibm_step(self, u, v, w, p, dx, dy, dz, dt, nu, rho=1.0,
                          inflow_u=1.0, solid_mask=None, poisson_iters=40):
        nx, ny, nz = u.shape
        s_ptr = solid_mask.ctypes.data if solid_mask is not None else None
        rms = ctypes.c_double(0.0)
        self._lib.aura_cfd_ns3d_ibm_step(
            nx, ny, nz, float(dx), float(dy), float(dz),
            float(dt), float(nu), float(rho), float(inflow_u),
            s_ptr, u.ctypes.data, v.ctypes.data, w.ctypes.data, p.ctypes.data,
            int(poisson_iters), ctypes.byref(rms),
        )
        return rms.value

    def fea_solve_3d_hex8(self, coords, elems, E, nu, forces, bc_dofs, bc_vals=None,
                          tol=1e-12, max_iter=20000):
        import numpy as np
        coords = np.ascontiguousarray(coords, dtype=np.float64)
        elems = np.ascontiguousarray(elems, dtype=np.int32)
        forces = np.ascontiguousarray(forces, dtype=np.float64)
        bc_dofs = np.ascontiguousarray(bc_dofs, dtype=np.int32)
        bc_ptr = None
        if bc_vals is not None:
            bc_vals = np.ascontiguousarray(bc_vals, dtype=np.float64)
            bc_ptr = bc_vals.ctypes.data
        disp = np.zeros(3 * len(coords), dtype=np.float64)
        vm = np.zeros(len(elems), dtype=np.float64)
        iters = ctypes.c_int(0)
        rc = self._lib.aura_fea_solve_3d_hex8(
            len(coords), coords.ctypes.data, len(elems), elems.ctypes.data,
            float(E), float(nu), forces.ctypes.data, len(bc_dofs), bc_dofs.ctypes.data, bc_ptr,
            float(tol), int(max_iter), disp.ctypes.data, vm.ctypes.data, ctypes.byref(iters),
        )
        return disp, vm, {"converged": rc == 0, "iters": iters.value}

    def fea_modal_3d_hex8(self, coords, elems, E, nu, density, bc_dofs, n_modes=6):
        import numpy as np
        coords = np.ascontiguousarray(coords, dtype=np.float64)
        elems = np.ascontiguousarray(elems, dtype=np.int32)
        bc_dofs = np.ascontiguousarray(bc_dofs, dtype=np.int32)
        freqs = np.zeros(n_modes, dtype=np.float64)
        modes = np.zeros((n_modes, 3 * len(coords)), dtype=np.float64)
        rc = self._lib.aura_fea_modal_3d_hex8(
            len(coords), coords.ctypes.data, len(elems), elems.ctypes.data,
            float(E), float(nu), float(density), len(bc_dofs), bc_dofs.ctypes.data,
            int(n_modes), freqs.ctypes.data, modes.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"aura_fea_modal_3d_hex8 failed with code {rc}")
        return freqs, modes

    def fea_j2_plastic_2d_tri(self, coords, elems, E, nu, thickness, yield_stress, hardening_H,
                              forces, bc_dofs, bc_vals=None, n_steps=10, nr_tol=1e-9, max_nr_iter=30):
        import numpy as np
        coords = np.ascontiguousarray(coords, dtype=np.float64)
        elems = np.ascontiguousarray(elems, dtype=np.int32)
        forces = np.ascontiguousarray(forces, dtype=np.float64)
        bc_dofs = np.ascontiguousarray(bc_dofs, dtype=np.int32)
        bc_ptr = None
        if bc_vals is not None:
            bc_vals = np.ascontiguousarray(bc_vals, dtype=np.float64)
            bc_ptr = bc_vals.ctypes.data
        disp = np.zeros(2 * len(coords), dtype=np.float64)
        stress = np.zeros((len(elems), 4), dtype=np.float64)
        eqp = np.zeros(len(elems), dtype=np.float64)
        nr_iters = ctypes.c_int(0)
        rc = self._lib.aura_fea_j2_plastic_2d_tri(
            len(coords), coords.ctypes.data, len(elems), elems.ctypes.data,
            float(E), float(nu), float(thickness), float(yield_stress), float(hardening_H),
            forces.ctypes.data, len(bc_dofs), bc_dofs.ctypes.data, bc_ptr,
            int(n_steps), float(nr_tol), int(max_nr_iter),
            disp.ctypes.data, stress.ctypes.data, eqp.ctypes.data, ctypes.byref(nr_iters),
        )
        return disp, stress, eqp, {"ok": rc == 0, "nr_iters": nr_iters.value}

    def seismic_cpml_init_2d(self, nx, nz, dx, dz, dt, n_pml, v_max, f0, R_coef=1e-6):
        import numpy as np
        bx_f, ax_f = np.zeros(nx), np.zeros(nx)
        bx_h, ax_h = np.zeros(nx), np.zeros(nx)
        bz_f, az_f = np.zeros(nz), np.zeros(nz)
        bz_h, az_h = np.zeros(nz), np.zeros(nz)
        self._lib.aura_seismic_cpml_init(
            nx, float(dx), float(dt), int(n_pml), float(v_max), float(f0), float(R_coef),
            bx_f.ctypes.data, ax_f.ctypes.data, bx_h.ctypes.data, ax_h.ctypes.data,
        )
        self._lib.aura_seismic_cpml_init(
            nz, float(dz), float(dt), int(n_pml), float(v_max), float(f0), float(R_coef),
            bz_f.ctypes.data, az_f.ctypes.data, bz_h.ctypes.data, az_h.ctypes.data,
        )
        return {
            "bx_f": bx_f, "ax_f": ax_f, "bx_h": bx_h, "ax_h": ax_h,
            "bz_f": bz_f, "az_f": az_f, "bz_h": bz_h, "az_h": az_h,
        }

    def seismic_elastic2d_cpml_step(self, rho, lam, mu, cpml, vx, vz, txx, tzz, txz, psi, dx, dz, dt):
        nz, nx = rho.shape
        self._lib.aura_seismic_elastic2d_cpml_step(
            nx, nz, float(dx), float(dz), float(dt),
            rho.ctypes.data, lam.ctypes.data, mu.ctypes.data,
            cpml["bx_f"].ctypes.data, cpml["ax_f"].ctypes.data,
            cpml["bx_h"].ctypes.data, cpml["ax_h"].ctypes.data,
            cpml["bz_f"].ctypes.data, cpml["az_f"].ctypes.data,
            cpml["bz_h"].ctypes.data, cpml["az_h"].ctypes.data,
            vx.ctypes.data, vz.ctypes.data, txx.ctypes.data, tzz.ctypes.data, txz.ctypes.data,
            psi.ctypes.data,
        )

    def seismic_fwi2d_grad(self, vel, src_wavelet, sx, sz, rx, rz, dx, dz, dt,
                           damp=None, obs_data=None):
        import numpy as np
        vel = np.ascontiguousarray(vel, dtype=np.float64)
        src_wavelet = np.ascontiguousarray(src_wavelet, dtype=np.float64)
        rx = np.ascontiguousarray(rx, dtype=np.int32)
        rz = np.ascontiguousarray(rz, dtype=np.int32)
        nz, nx = vel.shape
        nt = len(src_wavelet)
        n_rec = len(rx)
        d_ptr = None
        if damp is not None:
            damp = np.ascontiguousarray(damp, dtype=np.float64)
            d_ptr = damp.ctypes.data
        syn = np.zeros((n_rec, nt), dtype=np.float64)
        grad = np.zeros((nz, nx), dtype=np.float64) if obs_data is not None else None
        obs_ptr = None
        if obs_data is not None:
            obs_data = np.ascontiguousarray(obs_data, dtype=np.float64)
            obs_ptr = obs_data.ctypes.data
        misfit = ctypes.c_double(0.0)
        self._lib.aura_seismic_fwi2d_grad(
            nx, nz, float(dx), float(dz), float(dt), nt,
            vel.ctypes.data, d_ptr, int(sx), int(sz), src_wavelet.ctypes.data,
            n_rec, rx.ctypes.data, rz.ctypes.data, obs_ptr,
            syn.ctypes.data, grad.ctypes.data if grad is not None else None,
            ctypes.byref(misfit),
        )
        return syn, grad, misfit.value


    # -------- v0.7 Bioinformatics (Parabricks-style) & CT/MRI Wrappers --------

    def bio_sw_affine_batch(self, queries, refs, match=2, mismatch=4, gap_open=6, gap_extend=1, cigar_stride=128):
        import numpy as np
        n = len(queries)
        q_bytes = [q.encode("ascii") if isinstance(q, str) else q for q in queries]
        r_bytes = [r.encode("ascii") if isinstance(r, str) else r for r in refs]
        q_ptrs = (ctypes.c_char_p * n)(*q_bytes)
        r_ptrs = (ctypes.c_char_p * n)(*r_bytes)
        q_lens = np.array([len(b) for b in q_bytes], dtype=np.int32)
        r_lens = np.array([len(b) for b in r_bytes], dtype=np.int32)
        scores = np.zeros(n, dtype=np.int32)
        rbeg = np.zeros(n, dtype=np.int32)
        rend = np.zeros(n, dtype=np.int32)
        cig_buf = ctypes.create_string_buffer(n * cigar_stride)
        self._lib.aura_bio_sw_affine_batch(
            n, q_ptrs, q_lens.ctypes.data, r_ptrs, r_lens.ctypes.data,
            int(match), int(mismatch), int(gap_open), int(gap_extend),
            scores.ctypes.data, rbeg.ctypes.data, rend.ctypes.data,
            ctypes.addressof(cig_buf), int(cigar_stride),
        )
        raw = cig_buf.raw
        cigars = [raw[i * cigar_stride:(i + 1) * cigar_stride].split(b"\x00", 1)[0].decode("ascii") for i in range(n)]
        return {"scores": scores, "ref_begins": rbeg, "ref_ends": rend, "cigars": cigars}

    def bio_fm_align_batch(self, reference, reads, seed_len=15, seed_step=5,
                           match=2, mismatch=4, gap_open=6, gap_extend=1, cigar_stride=128):
        import numpy as np
        ref_b = reference.encode("ascii") if isinstance(reference, str) else reference
        n = len(reads)
        r_bytes = [r.encode("ascii") if isinstance(r, str) else r for r in reads]
        r_ptrs = (ctypes.c_char_p * n)(*r_bytes)
        r_lens = np.array([len(b) for b in r_bytes], dtype=np.int32)
        pos = np.zeros(n, dtype=np.int32)
        scores = np.zeros(n, dtype=np.int32)
        mapq = np.zeros(n, dtype=np.int32)
        cig_buf = ctypes.create_string_buffer(n * cigar_stride)
        self._lib.aura_bio_fm_align_batch(
            ref_b, len(ref_b), n, r_ptrs, r_lens.ctypes.data,
            int(seed_len), int(seed_step), int(match), int(mismatch), int(gap_open), int(gap_extend),
            pos.ctypes.data, scores.ctypes.data, mapq.ctypes.data,
            ctypes.addressof(cig_buf), int(cigar_stride),
        )
        raw = cig_buf.raw
        cigars = [raw[i * cigar_stride:(i + 1) * cigar_stride].split(b"\x00", 1)[0].decode("ascii") for i in range(n)]
        return {"pos": pos, "scores": scores, "mapq": mapq, "cigars": cigars}

    def bio_pairhmm_batch(self, reads, base_quals, haps, ins_quals=None, del_quals=None, gcp_quals=None):
        import numpy as np
        nr, nh = len(reads), len(haps)
        r_bytes = [r.encode("ascii") if isinstance(r, str) else r for r in reads]
        h_bytes = [h.encode("ascii") if isinstance(h, str) else h for h in haps]
        r_ptrs = (ctypes.c_char_p * nr)(*r_bytes)
        h_ptrs = (ctypes.c_char_p * nh)(*h_bytes)
        r_lens = np.array([len(b) for b in r_bytes], dtype=np.int32)
        h_lens = np.array([len(b) for b in h_bytes], dtype=np.int32)
        bq_arrs = [np.ascontiguousarray(q, dtype=np.uint8) for q in base_quals]
        bq_ptrs = (ctypes.c_void_p * nr)(*[a.ctypes.data for a in bq_arrs])

        def _opt_q(qs):
            if qs is None:
                return None, None
            arrs = [np.ascontiguousarray(q, dtype=np.uint8) for q in qs]
            return arrs, (ctypes.c_void_p * nr)(*[a.ctypes.data for a in arrs])

        _ia, iq_ptrs = _opt_q(ins_quals)
        _da, dq_ptrs = _opt_q(del_quals)
        _ga, gq_ptrs = _opt_q(gcp_quals)
        out = np.zeros((nr, nh), dtype=np.float64)
        self._lib.aura_bio_pairhmm_batch(
            nr, r_ptrs, r_lens.ctypes.data, bq_ptrs, iq_ptrs, dq_ptrs, gq_ptrs,
            nh, h_ptrs, h_lens.ctypes.data, out.ctypes.data,
        )
        return out

    def ct_radon_2d(self, img, angles_rad, n_det=None):
        import numpy as np
        img = np.ascontiguousarray(img, dtype=np.float64)
        n = img.shape[0]
        angles_rad = np.ascontiguousarray(angles_rad, dtype=np.float64)
        if n_det is None:
            n_det = int(np.ceil(np.sqrt(2.0) * n)) | 1
        sino = np.zeros((len(angles_rad), n_det), dtype=np.float64)
        self._lib.aura_ct_radon_2d(
            img.ctypes.data, n, len(angles_rad), angles_rad.ctypes.data, n_det, sino.ctypes.data,
        )
        return sino

    def ct_fbp_2d(self, sino, angles_rad, n, filter_type=1):
        import numpy as np
        sino = np.ascontiguousarray(sino, dtype=np.float64)
        angles_rad = np.ascontiguousarray(angles_rad, dtype=np.float64)
        n_angles, n_det = sino.shape
        out = np.zeros((n, n), dtype=np.float64)
        self._lib.aura_ct_fbp_2d(
            sino.ctypes.data, n_angles, angles_rad.ctypes.data, n_det, int(n), int(filter_type), out.ctypes.data,
        )
        return out

    def ct_sart_2d(self, sino, angles_rad, n, n_iters=10, relax=0.35, tv_lambda=0.008, non_negative=True, init=None):
        import numpy as np
        sino = np.ascontiguousarray(sino, dtype=np.float64)
        angles_rad = np.ascontiguousarray(angles_rad, dtype=np.float64)
        n_angles, n_det = sino.shape
        out = np.zeros((n, n), dtype=np.float64) if init is None else np.ascontiguousarray(init.copy(), dtype=np.float64)
        self._lib.aura_ct_sart_2d(
            sino.ctypes.data, n_angles, angles_rad.ctypes.data, n_det, int(n),
            int(n_iters), float(relax), float(tv_lambda), 1 if non_negative else 0, out.ctypes.data,
        )
        return out

    def mri_cs_fista_2d(self, kspace, mask, tv_lambda=0.008, n_iters=60, tv_iters=15):
        import numpy as np
        ks = np.ascontiguousarray(kspace, dtype=np.complex128)
        mask = np.ascontiguousarray(mask, dtype=np.uint8)
        ny, nx = ks.shape
        kr = np.ascontiguousarray(ks.real, dtype=np.float64)
        ki = np.ascontiguousarray(ks.imag, dtype=np.float64)
        ore = np.zeros((ny, nx), dtype=np.float64)
        oim = np.zeros((ny, nx), dtype=np.float64)
        self._lib.aura_mri_cs_fista_2d(
            ny, nx, kr.ctypes.data, ki.ctypes.data, mask.ctypes.data,
            float(tv_lambda), int(n_iters), int(tv_iters), ore.ctypes.data, oim.ctypes.data,
        )
        return ore + 1j * oim

    def mri_sense_cg_2d(self, kspace_coils, sens_maps, mask, reg_lambda=1e-4, max_iter=50, tol=1e-6):
        import numpy as np
        ks = np.ascontiguousarray(kspace_coils, dtype=np.complex128)
        sm = np.ascontiguousarray(sens_maps, dtype=np.complex128)
        mask = np.ascontiguousarray(mask, dtype=np.uint8)
        nc, ny, nx = ks.shape
        kr = np.ascontiguousarray(ks.real, dtype=np.float64)
        ki = np.ascontiguousarray(ks.imag, dtype=np.float64)
        sr = np.ascontiguousarray(sm.real, dtype=np.float64)
        si = np.ascontiguousarray(sm.imag, dtype=np.float64)
        ore = np.zeros((ny, nx), dtype=np.float64)
        oim = np.zeros((ny, nx), dtype=np.float64)
        iters = ctypes.c_int(0)
        self._lib.aura_mri_sense_cg_2d(
            nc, ny, nx, kr.ctypes.data, ki.ctypes.data, sr.ctypes.data, si.ctypes.data,
            mask.ctypes.data, float(reg_lambda), int(max_iter), float(tol),
            ore.ctypes.data, oim.ctypes.data, ctypes.byref(iters),
        )
        return ore + 1j * oim, iters.value


    # -------- init.ae Compiled Control Plane (libaura_ctrl.so) Wrappers --------

    def ctrl_available(self) -> bool:
        return self._ctrl is not None

    def ctrl_version(self) -> str:
        if self._ctrl is None:
            return "unavailable"
        return self._ctrl.aura_ctrl_version().decode("utf-8")

    def ctrl_krylov_should_stop(self, rel_res: float, tol: float, it: int, max_iter: int) -> bool:
        return bool(self._ctrl.aura_ctrl_krylov_should_stop(float(rel_res), float(tol), int(it), int(max_iter)))

    def ctrl_md_pme_grid(self, box_len: float, target_spacing: float = 0.125) -> int:
        return int(self._ctrl.aura_ctrl_md_pme_grid(float(box_len), float(target_spacing)))

    def ctrl_cfd_cfl_dt(self, dx: float, dy: float, max_u: float, max_v: float, max_c: float, cfl: float = 0.45) -> float:
        return float(self._ctrl.aura_ctrl_cfd_cfl_dt(float(dx), float(dy), float(max_u), float(max_v), float(max_c), float(cfl)))

    def ctrl_fea_nr_converged(self, res_norm: float, force_norm: float, tol: float, it: int, max_iter: int) -> bool:
        return bool(self._ctrl.aura_ctrl_fea_nr_converged(float(res_norm), float(force_norm), float(tol), int(it), int(max_iter)))

    def ctrl_fwi_step_size(self, grad_inf: float, max_dv: float, backtrack_level: int = 0) -> float:
        return float(self._ctrl.aura_ctrl_fwi_step_size(float(grad_inf), float(max_dv), int(backtrack_level)))

    def ctrl_bio_mapq(self, best_score: int, second_score: int, match_score: int = 2) -> int:
        return int(self._ctrl.aura_ctrl_bio_mapq(int(best_score), int(second_score), int(match_score)))

    def ctrl_bio_pass_qc(self, score: int, mapq: int, min_score: int = 30, min_mapq: int = 20) -> bool:
        return bool(self._ctrl.aura_ctrl_bio_pass_qc(int(score), int(mapq), int(min_score), int(min_mapq)))

    def ctrl_ct_plan_mode(self, n_angles: int, img_size: int) -> int:
        return int(self._ctrl.aura_ctrl_ct_plan_mode(int(n_angles), int(img_size)))

    def ctrl_mri_fista_next_t(self, t_curr: float) -> float:
        return float(self._ctrl.aura_ctrl_mri_fista_next_t(float(t_curr)))

    def ct_reconstruct_auto(self, sino, angles_rad, n: int):
        """Uses init.ae control plane to select FBP (full-view) or SART+TV (sparse-view)."""
        mode = self.ctrl_ct_plan_mode(len(angles_rad), n) if self._ctrl is not None else (1 if len(angles_rad) * 4 < n * 3 else 0)
        if mode == 0:
            return self.ct_fbp_2d(sino, angles_rad, n=n, filter_type=0), "fbp"
        return self.ct_sart_2d(sino, angles_rad, n=n, n_iters=15, relax=0.5, tv_lambda=0.005, non_negative=True), "sart_tv"


    # -------- v0.8 Rendering Wrappers (OptiX-style Path Tracing, Denoising, Volume) --------

    def rt_pathtrace_bvh(self, width, height, spp, max_bounces,
                         cam_pos, cam_lookat, cam_up, fov_y_deg, sky_rgb,
                         verts, tris, mat_ids, materials):
        import numpy as np
        cp = (ctypes.c_float * 3)(*cam_pos)
        cl = (ctypes.c_float * 3)(*cam_lookat)
        cu = (ctypes.c_float * 3)(*cam_up)
        sk = (ctypes.c_float * 3)(*sky_rgb)
        verts = np.ascontiguousarray(verts, dtype=np.float32)
        tris = np.ascontiguousarray(tris, dtype=np.int32)
        mat_ids = np.ascontiguousarray(mat_ids, dtype=np.int32)
        mats_arr = (AuraRTMaterial * len(materials))()
        for i, m in enumerate(materials):
            mats_arr[i].albedo = (ctypes.c_float * 3)(*m.get("albedo", (0.8, 0.8, 0.8)))
            mats_arr[i].emission = (ctypes.c_float * 3)(*m.get("emission", (0.0, 0.0, 0.0)))
            mats_arr[i].roughness = float(m.get("roughness", 1.0))
            mats_arr[i].metallic = float(m.get("metallic", 0.0))
            mats_arr[i].ior = float(m.get("ior", 1.5))
            mats_arr[i].mat_type = int(m.get("mat_type", 0))
        rgb = np.zeros((height, width, 3), dtype=np.float32)
        alb = np.zeros((height, width, 3), dtype=np.float32)
        nrm = np.zeros((height, width, 3), dtype=np.float32)
        dep = np.zeros((height, width), dtype=np.float32)
        self._lib.aura_rt_pathtrace_bvh(
            int(width), int(height), int(spp), int(max_bounces),
            ctypes.byref(cp), ctypes.byref(cl), ctypes.byref(cu), float(fov_y_deg), ctypes.byref(sk),
            len(verts), verts.ctypes.data, len(tris), tris.ctypes.data, mat_ids.ctypes.data,
            len(materials), ctypes.byref(mats_arr),
            rgb.ctypes.data, alb.ctypes.data, nrm.ctypes.data, dep.ctypes.data,
        )
        return rgb, alb, nrm, dep

    def rt_denoise_atrous(self, noisy_rgb, albedo=None, normal=None, depth=None,
                          n_passes=4, sigma_c=0.45, sigma_n=64.0, sigma_z=0.5):
        import numpy as np
        noisy = np.ascontiguousarray(noisy_rgb, dtype=np.float32)
        h, w, _ = noisy.shape
        alb_p = np.ascontiguousarray(albedo, dtype=np.float32) if albedo is not None else None
        nrm_p = np.ascontiguousarray(normal, dtype=np.float32) if normal is not None else None
        dep_p = np.ascontiguousarray(depth, dtype=np.float32) if depth is not None else None
        out = np.zeros_like(noisy)
        self._lib.aura_rt_denoise_atrous(
            w, h, noisy.ctypes.data,
            alb_p.ctypes.data if alb_p is not None else None,
            nrm_p.ctypes.data if nrm_p is not None else None,
            dep_p.ctypes.data if dep_p is not None else None,
            int(n_passes), float(sigma_c), float(sigma_n), float(sigma_z), out.ctypes.data,
        )
        return out

    def rt_volume_render(self, width, height, density, bmin, bmax,
                         cam_pos, cam_lookat, cam_up, fov_y_deg,
                         sigma_s, sigma_a, hg_g, light_dir, light_rgb, bg_rgb,
                         mode=0, spp=16, step_size=0.02, emission=None):
        import numpy as np
        dens = np.ascontiguousarray(density, dtype=np.float32)
        nz, ny, nx = dens.shape
        em = np.ascontiguousarray(emission, dtype=np.float32) if emission is not None else None
        bm0 = (ctypes.c_float * 3)(*bmin)
        bm1 = (ctypes.c_float * 3)(*bmax)
        cp = (ctypes.c_float * 3)(*cam_pos)
        cl = (ctypes.c_float * 3)(*cam_lookat)
        cu = (ctypes.c_float * 3)(*cam_up)
        ld = (ctypes.c_float * 3)(*light_dir)
        lr = (ctypes.c_float * 3)(*light_rgb)
        bg = (ctypes.c_float * 3)(*bg_rgb)
        out = np.zeros((height, width, 3), dtype=np.float32)
        self._lib.aura_rt_volume_render(
            int(width), int(height), nx, ny, nz,
            dens.ctypes.data, em.ctypes.data if em is not None else None,
            ctypes.byref(bm0), ctypes.byref(bm1),
            ctypes.byref(cp), ctypes.byref(cl), ctypes.byref(cu), float(fov_y_deg),
            float(sigma_s), float(sigma_a), float(hg_g),
            ctypes.byref(ld), ctypes.byref(lr), ctypes.byref(bg),
            int(mode), int(spp), float(step_size), out.ctypes.data,
        )
        return out

    def ctrl_rt_rr_prob(self, max_throughput: float, bounce: int, min_bounces: int = 2) -> float:
        return float(self._ctrl.aura_ctrl_rt_rr_prob(float(max_throughput), int(bounce), int(min_bounces)))

    def ctrl_rt_denoise_passes(self, spp: int) -> int:
        return int(self._ctrl.aura_ctrl_rt_denoise_passes(int(spp)))

    def ctrl_rt_vol_step(self, voxel_size: float, max_sigma_t: float) -> float:
        return float(self._ctrl.aura_ctrl_rt_vol_step(float(voxel_size), float(max_sigma_t)))


    # -------- v0.9 Quantitative Finance, Risk VaR & Backtest Wrappers --------

    def fin_bs_exact(self, S0, K, r, q, sigma, T, is_call=True):
        out = AuraFinGreeks()
        self._lib.aura_fin_bs_exact(
            float(S0), float(K), float(r), float(q), float(sigma), float(T),
            1 if is_call else 0, ctypes.byref(out),
        )
        return {k: getattr(out, k) for k, _ in AuraFinGreeks._fields_}

    def fin_mc_price(self, S0, K, r, q, sigma, T, is_call=True, payoff_type=0, barrier=0.0,
                     use_heston=False, kappa=2.0, theta_v=0.04, xi=0.3, rho_h=-0.7,
                     n_paths=100000, n_steps=64, seed=42, compute_greeks=True):
        out = AuraFinGreeks()
        self._lib.aura_fin_mc_price(
            float(S0), float(K), float(r), float(q), float(sigma), float(T),
            1 if is_call else 0, int(payoff_type), float(barrier),
            1 if use_heston else 0, float(kappa), float(theta_v), float(xi), float(rho_h),
            int(n_paths), int(n_steps), int(seed), 1 if compute_greeks else 0, ctypes.byref(out),
        )
        return {k: getattr(out, k) for k, _ in AuraFinGreeks._fields_}

    def fin_portfolio_var(self, weights, mu_daily, cov_daily, portfolio_value=1_000_000.0,
                          horizon_days=1.0, confidence=0.99, n_sims=200000, seed=42):
        import numpy as np
        w = np.ascontiguousarray(weights, dtype=np.float64)
        mu = np.ascontiguousarray(mu_daily, dtype=np.float64)
        cov = np.ascontiguousarray(cov_daily, dtype=np.float64)
        out = AuraFinVarResult()
        comp = np.zeros(len(w), dtype=np.float64)
        rc = self._lib.aura_fin_portfolio_var(
            len(w), w.ctypes.data, mu.ctypes.data, cov.ctypes.data,
            float(portfolio_value), float(horizon_days), float(confidence),
            int(n_sims), int(seed), ctypes.byref(out), comp.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"aura_fin_portfolio_var failed with code {rc}")
        return {k: getattr(out, k) for k, _ in AuraFinVarResult._fields_}, comp

    def fin_backtest(self, close, target_pos, init_cash=1_000_000.0, fee_bps=5.0,
                     slippage_bps=2.0, rf_annual=0.03, bars_per_year=252.0):
        import numpy as np
        c = np.ascontiguousarray(close, dtype=np.float64)
        p = np.ascontiguousarray(target_pos, dtype=np.float64)
        eq = np.zeros(len(c), dtype=np.float64)
        dd = np.zeros(len(c), dtype=np.float64)
        st = AuraFinBtStats()
        self._lib.aura_fin_backtest(
            len(c), c.ctypes.data, p.ctypes.data,
            float(init_cash), float(fee_bps), float(slippage_bps),
            float(rf_annual), float(bars_per_year),
            eq.ctypes.data, dd.ctypes.data, ctypes.byref(st),
        )
        return eq, dd, {k: getattr(st, k) for k, _ in AuraFinBtStats._fields_}

    def ctrl_fin_kelly_fraction(self, win_prob: float, win_loss_ratio: float, max_leverage: float = 1.0) -> float:
        return float(self._ctrl.aura_ctrl_fin_kelly_fraction(float(win_prob), float(win_loss_ratio), float(max_leverage)))

    def ctrl_fin_var_breach(self, cur_var: float, var_limit: float, cur_dd: float, max_dd_limit: float) -> int:
        return int(self._ctrl.aura_ctrl_fin_var_breach(float(cur_var), float(var_limit), float(cur_dd), float(max_dd_limit)))

    def ctrl_fin_mc_paths_needed(self, target_se: float, pilot_std: float, min_paths: int = 10000, max_paths: int = 2000000) -> int:
        return int(self._ctrl.aura_ctrl_fin_mc_paths_needed(float(target_se), float(pilot_std), int(min_paths), int(max_paths)))


    # -------- v1.0 RAPIDS Scan/GroupBy, FAISS/CAGRA & cuGraph Wrappers --------

    def df_prefix_sum(self, x, inclusive: bool = True):
        import numpy as np
        arr = np.ascontiguousarray(x, dtype=np.float64)
        out = np.empty_like(arr)
        self._lib.aura_df_prefix_sum_f64(len(arr), arr.ctypes.data, out.ctypes.data, 1 if inclusive else 0)
        return out

    def df_radix_sort(self, keys, payload=None):
        p_ptr = payload.ctypes.data if payload is not None else None
        self._lib.aura_df_radix_sort_i64(len(keys), keys.ctypes.data, p_ptr)

    def df_hash_groupby(self, keys, vals, max_groups: int = 65536):
        import numpy as np
        ks = np.ascontiguousarray(keys, dtype=np.int64)
        vs = np.ascontiguousarray(vals, dtype=np.float64)
        ng = ctypes.c_int(0)
        ok = np.zeros(max_groups, dtype=np.int64)
        oc = np.zeros(max_groups, dtype=np.int64)
        os_ = np.zeros(max_groups, dtype=np.float64)
        omn = np.zeros(max_groups, dtype=np.float64)
        omx = np.zeros(max_groups, dtype=np.float64)
        self._lib.aura_df_hash_groupby_agg(
            len(ks), ks.ctypes.data, vs.ctypes.data, int(max_groups), ctypes.byref(ng),
            ok.ctypes.data, oc.ctypes.data, os_.ctypes.data, omn.ctypes.data, omx.ctypes.data,
        )
        m = min(ng.value, max_groups)
        return {
            "n_groups": ng.value, "keys": ok[:m], "counts": oc[:m],
            "sums": os_[:m], "mins": omn[:m], "maxs": omx[:m],
        }

    def vec_flat_topk(self, db, queries, k: int = 10, metric: int = 0):
        import numpy as np
        db = np.ascontiguousarray(db, dtype=np.float32)
        q = np.ascontiguousarray(queries, dtype=np.float32)
        ids = np.zeros((len(q), k), dtype=np.int32)
        dists = np.zeros((len(q), k), dtype=np.float32)
        self._lib.aura_vec_flat_topk_f32(
            len(db), len(q), db.shape[1], int(k), int(metric),
            db.ctypes.data, q.ctypes.data, ids.ctypes.data, dists.ctypes.data,
        )
        return ids, dists

    def vec_ivf_flat_search(self, db, queries, k: int = 10, metric: int = 0,
                            n_list: int = 64, n_probe: int = 8, kmeans_iters: int = 10):
        import numpy as np
        db = np.ascontiguousarray(db, dtype=np.float32)
        q = np.ascontiguousarray(queries, dtype=np.float32)
        ids = np.zeros((len(q), k), dtype=np.int32)
        dists = np.zeros((len(q), k), dtype=np.float32)
        self._lib.aura_vec_ivf_flat_search_f32(
            len(db), len(q), db.shape[1], int(k), int(metric),
            int(n_list), int(n_probe), int(kmeans_iters),
            db.ctypes.data, q.ctypes.data, ids.ctypes.data, dists.ctypes.data,
        )
        return ids, dists

    def vec_cagra_search(self, db, queries, k: int = 10, metric: int = 0,
                         graph_degree: int = 24, itopk_size: int = 64, max_iters: int = 64):
        import numpy as np
        db = np.ascontiguousarray(db, dtype=np.float32)
        q = np.ascontiguousarray(queries, dtype=np.float32)
        ids = np.zeros((len(q), k), dtype=np.int32)
        dists = np.zeros((len(q), k), dtype=np.float32)
        self._lib.aura_vec_cagra_search_f32(
            len(db), len(q), db.shape[1], int(k), int(metric),
            int(graph_degree), int(itopk_size), int(max_iters),
            db.ctypes.data, q.ctypes.data, ids.ctypes.data, dists.ctypes.data,
        )
        return ids, dists

    def graph_pagerank(self, n_nodes, indptr, indices, damping=0.85, tol=1e-8, max_iter=100):
        import numpy as np
        ip = np.ascontiguousarray(indptr, dtype=np.int32)
        ix = np.ascontiguousarray(indices, dtype=np.int32)
        rank = np.zeros(n_nodes, dtype=np.float64)
        it = ctypes.c_int(0)
        self._lib.aura_graph_pagerank(
            int(n_nodes), ip.ctypes.data, ix.ctypes.data,
            float(damping), float(tol), int(max_iter), rank.ctypes.data, ctypes.byref(it),
        )
        return rank, it.value

    def graph_bfs(self, n_nodes, indptr, indices, src: int = 0):
        import numpy as np
        ip = np.ascontiguousarray(indptr, dtype=np.int32)
        ix = np.ascontiguousarray(indices, dtype=np.int32)
        dist = np.zeros(n_nodes, dtype=np.int32)
        parent = np.zeros(n_nodes, dtype=np.int32)
        self._lib.aura_graph_bfs(int(n_nodes), ip.ctypes.data, ix.ctypes.data, int(src), dist.ctypes.data, parent.ctypes.data)
        return dist, parent

    def graph_sssp(self, n_nodes, indptr, indices, weights, src: int = 0):
        import numpy as np
        ip = np.ascontiguousarray(indptr, dtype=np.int32)
        ix = np.ascontiguousarray(indices, dtype=np.int32)
        ws = np.ascontiguousarray(weights, dtype=np.float64)
        dist = np.zeros(n_nodes, dtype=np.float64)
        parent = np.zeros(n_nodes, dtype=np.int32)
        self._lib.aura_graph_sssp_dijkstra(
            int(n_nodes), ip.ctypes.data, ix.ctypes.data, ws.ctypes.data, int(src), dist.ctypes.data, parent.ctypes.data,
        )
        return dist, parent

    def graph_community(self, n_nodes, indptr, indices, weights=None, max_iter: int = 30):
        import numpy as np
        ip = np.ascontiguousarray(indptr, dtype=np.int32)
        ix = np.ascontiguousarray(indices, dtype=np.int32)
        ws = np.ascontiguousarray(weights, dtype=np.float64) if weights is not None else None
        labels = np.zeros(n_nodes, dtype=np.int32)
        mod = ctypes.c_double(0.0)
        self._lib.aura_graph_community_lpa(
            int(n_nodes), ip.ctypes.data, ix.ctypes.data, ws.ctypes.data if ws is not None else None,
            int(max_iter), labels.ctypes.data, ctypes.byref(mod),
        )
        return labels, mod.value

    def ctrl_vec_route_index(self, n_db: int, dim: int) -> int:
        return int(self._ctrl.aura_ctrl_vec_route_index(int(n_db), int(dim)))

    def ctrl_vec_plan_nprobe(self, n_list: int, target_recall: float = 0.95) -> int:
        return int(self._ctrl.aura_ctrl_vec_plan_nprobe(int(n_list), float(target_recall)))

    def ctrl_graph_pr_converged(self, l1_diff: float, tol: float, it: int, max_iter: int) -> bool:
        return bool(self._ctrl.aura_ctrl_graph_pr_converged(float(l1_diff), float(tol), int(it), int(max_iter)))


    # -------- v1.1 zkSNARK Wrappers (Goldilocks NTT & BN254 Pippenger MSM) --------

    def zk_ntt(self, a, inverse: bool = False):
        self._lib.aura_zk_ntt_u64(a.ctypes.data, len(a), 1 if inverse else 0)

    def zk_poly_mul(self, a, b):
        import numpy as np
        a = np.ascontiguousarray(a, dtype=np.uint64)
        b = np.ascontiguousarray(b, dtype=np.uint64)
        out = np.zeros(len(a) + len(b) - 1, dtype=np.uint64)
        self._lib.aura_zk_poly_mul_ntt_u64(a.ctypes.data, len(a), b.ctypes.data, len(b), out.ctypes.data)
        return out

    def zk_msm_bn254(self, pts_x, pts_y, scalars, window_bits: int = 0):
        import numpy as np
        px = np.ascontiguousarray(pts_x, dtype=np.uint64)
        py = np.ascontiguousarray(pts_y, dtype=np.uint64)
        sc = np.ascontiguousarray(scalars, dtype=np.uint64)
        ox = np.zeros(4, dtype=np.uint64)
        oy = np.zeros(4, dtype=np.uint64)
        is_inf = ctypes.c_int(0)
        self._lib.aura_zk_msm_bn254(
            len(px), px.ctypes.data, py.ctypes.data, sc.ctypes.data,
            int(window_bits), ox.ctypes.data, oy.ctypes.data, ctypes.byref(is_inf),
        )
        return ox, oy, bool(is_inf.value)

    def ctrl_zk_msm_window_bits(self, n_points: int) -> int:
        return int(self._ctrl.aura_ctrl_zk_msm_window_bits(int(n_points)))

    def ctrl_zk_ntt_pad_size(self, len_a: int, len_b: int) -> int:
        return int(self._ctrl.aura_ctrl_zk_ntt_pad_size(int(len_a), int(len_b)))


    # -------- v1.2 Image & Video Processing Wrappers --------

    def vid_superres(self, img_rgb, out_w: int, out_h: int, sharpness: float = 0.55):
        import numpy as np
        arr = np.ascontiguousarray(img_rgb, dtype=np.float32)
        h, w, _ = arr.shape
        out = np.zeros((out_h, out_w, 3), dtype=np.float32)
        self._lib.aura_vid_superres_2d(arr.ctypes.data, w, h, int(out_w), int(out_h), float(sharpness), out.ctypes.data)
        return out

    def vid_denoise_bilateral(self, img_rgb, radius: int = 3, sigma_space: float = 2.5, sigma_color: float = 0.15):
        import numpy as np
        arr = np.ascontiguousarray(img_rgb, dtype=np.float32)
        h, w, _ = arr.shape
        out = np.zeros_like(arr)
        self._lib.aura_vid_denoise_bilateral(arr.ctypes.data, w, h, int(radius), float(sigma_space), float(sigma_color), out.ctypes.data)
        return out

    def vid_denoise_nlm(self, img_rgb, patch_r: int = 2, search_r: int = 5, h_strength: float = 0.10):
        import numpy as np
        arr = np.ascontiguousarray(img_rgb, dtype=np.float32)
        h, w, _ = arr.shape
        out = np.zeros_like(arr)
        self._lib.aura_vid_denoise_nlm(arr.ctypes.data, w, h, int(patch_r), int(search_r), float(h_strength), out.ctypes.data)
        return out

    def vid_stabilize_seq(self, frames_rgb, smooth_radius: int = 5):
        import numpy as np
        arr = np.ascontiguousarray(frames_rgb, dtype=np.float32)
        nf, h, w, _ = arr.shape
        out = np.zeros_like(arr)
        raw_s = np.zeros((nf, 2), dtype=np.float64)
        corr_s = np.zeros((nf, 2), dtype=np.float64)
        self._lib.aura_vid_stabilize_seq(nf, w, h, arr.ctypes.data, int(smooth_radius), out.ctypes.data, raw_s.ctypes.data, corr_s.ctypes.data)
        return out, raw_s, corr_s

    def vid_filter(self, img_rgb, filter_type: int = 0, p0: float = 0.0, p1: float = 1.0, p2: float = 1.0, p3: float = 0.0):
        import numpy as np
        arr = np.ascontiguousarray(img_rgb, dtype=np.float32)
        h, w, _ = arr.shape
        out = np.zeros_like(arr)
        self._lib.aura_vid_filter_2d(arr.ctypes.data, w, h, int(filter_type), float(p0), float(p1), float(p2), float(p3), out.ctypes.data)
        return out

    def ctrl_vid_denoise_strength(self, noise_sigma: float) -> float:
        return float(self._ctrl.aura_ctrl_vid_denoise_strength(float(noise_sigma)))

    def ctrl_vid_stab_radius(self, fps: float, jitter_px: float) -> int:
        return int(self._ctrl.aura_ctrl_vid_stab_radius(float(fps), float(jitter_px)))

    def ctrl_vid_sr_sharpness(self, scale: float) -> float:
        return float(self._ctrl.aura_ctrl_vid_sr_sharpness(float(scale)))


    # -------- v1.3 DOCA Packet Processing, 5G NR PHY & Software Routing Wrappers --------

    def net_parse_ipv4_batch(self, pkts):
        import numpy as np
        n = len(pkts)
        ptrs = (ctypes.c_char_p * n)(*pkts)
        lens = np.array([len(p) for p in pkts], dtype=np.int32)
        out = (AuraNetPktMeta * n)()
        self._lib.aura_net_parse_ipv4_batch(n, ptrs, lens.ctypes.data, ctypes.byref(out))
        return out

    def net_dpi_ac_batch(self, patterns, payloads):
        import numpy as np
        np_ = len(patterns)
        nk = len(payloads)
        p_ptrs = (ctypes.c_char_p * np_)(*patterns)
        p_lens = np.array([len(p) for p in patterns], dtype=np.int32)
        d_ptrs = (ctypes.c_char_p * nk)(*payloads)
        d_lens = np.array([len(d) for d in payloads], dtype=np.int32)
        first_r = np.full(nk, -1, dtype=np.int32)
        cnts = np.zeros(nk, dtype=np.int32)
        self._lib.aura_net_dpi_ac_batch(
            np_, p_ptrs, p_lens.ctypes.data, nk, d_ptrs, d_lens.ctypes.data,
            first_r.ctypes.data, cnts.ctypes.data,
        )
        return first_r, cnts

    def phy5g_ofdm_mod(self, bits, n_sym: int, n_fft: int, cp_len: int, mod_order: int = 4):
        import numpy as np
        b = np.ascontiguousarray(bits, dtype=np.uint8)
        out_re = np.zeros((n_sym, n_fft + cp_len), dtype=np.float64)
        out_im = np.zeros((n_sym, n_fft + cp_len), dtype=np.float64)
        self._lib.aura_phy5g_ofdm_mod(n_sym, n_fft, cp_len, mod_order, b.ctypes.data, out_re.ctypes.data, out_im.ctypes.data)
        return out_re + 1j * out_im

    def phy5g_ofdm_demod(self, rx_sig, n_sym: int, n_fft: int, cp_len: int, mod_order: int = 4):
        import numpy as np
        arr = np.ascontiguousarray(rx_sig, dtype=np.complex128)
        re = np.ascontiguousarray(arr.real, dtype=np.float64)
        im = np.ascontiguousarray(arr.imag, dtype=np.float64)
        eq_re = np.zeros((n_sym, n_fft), dtype=np.float64)
        eq_im = np.zeros((n_sym, n_fft), dtype=np.float64)
        bits = np.zeros(n_sym * n_fft * mod_order, dtype=np.uint8)
        self._lib.aura_phy5g_ofdm_demod(
            n_sym, n_fft, cp_len, mod_order, re.ctypes.data, im.ctypes.data,
            eq_re.ctypes.data, eq_im.ctypes.data, bits.ctypes.data,
        )
        return eq_re + 1j * eq_im, bits

    def phy5g_mimo_mmse_eq(self, H, y, noise_var: float):
        import numpy as np
        H = np.ascontiguousarray(H, dtype=np.complex128)
        y = np.ascontiguousarray(y, dtype=np.complex128)
        n_sc, n_rx, n_tx = H.shape
        hr = np.ascontiguousarray(H.real, dtype=np.float64)
        hi = np.ascontiguousarray(H.imag, dtype=np.float64)
        yr = np.ascontiguousarray(y.real, dtype=np.float64)
        yi = np.ascontiguousarray(y.imag, dtype=np.float64)
        xr = np.zeros((n_sc, n_tx), dtype=np.float64)
        xi = np.zeros((n_sc, n_tx), dtype=np.float64)
        self._lib.aura_phy5g_mimo_mmse_eq(
            n_sc, n_rx, n_tx, hr.ctypes.data, hi.ctypes.data, yr.ctypes.data, yi.ctypes.data,
            float(noise_var), xr.ctypes.data, xi.ctypes.data,
        )
        return xr + 1j * xi

    def phy5g_ldpc_minsum(self, n_checks: int, n_vars: int, indptr, indices, llr_in,
                          alpha: float = 0.75, max_iter: int = 30):
        import numpy as np
        ip = np.ascontiguousarray(indptr, dtype=np.int32)
        ix = np.ascontiguousarray(indices, dtype=np.int32)
        llr = np.ascontiguousarray(llr_in, dtype=np.float64)
        bits = np.zeros(n_vars, dtype=np.uint8)
        it = ctypes.c_int(0)
        ok = ctypes.c_int(0)
        self._lib.aura_phy5g_ldpc_minsum(
            n_checks, n_vars, ip.ctypes.data, ix.ctypes.data, llr.ctypes.data,
            float(alpha), int(max_iter), bits.ctypes.data, ctypes.byref(it), ctypes.byref(ok),
        )
        return bits, it.value, bool(ok.value)

    def route_lpm_ipv4_batch(self, route_prefixes, route_lens, route_nexthops, lookup_ips):
        import numpy as np
        rp = np.ascontiguousarray(route_prefixes, dtype=np.uint32)
        rl = np.ascontiguousarray(route_lens, dtype=np.uint8)
        rn = np.ascontiguousarray(route_nexthops, dtype=np.int32)
        lk = np.ascontiguousarray(lookup_ips, dtype=np.uint32)
        out = np.full(len(lk), -1, dtype=np.int32)
        self._lib.aura_route_lpm_ipv4_batch(
            len(rp), rp.ctypes.data, rl.ctypes.data, rn.ctypes.data,
            len(lk), lk.ctypes.data, out.ctypes.data,
        )
        return out

    def ctrl_phy5g_mcs_select(self, snr_db: float) -> int:
        return int(self._ctrl.aura_ctrl_phy5g_mcs_select(float(snr_db)))

    def ctrl_net_rss_queue(self, rss_hash: int, n_queues: int) -> int:
        return int(self._ctrl.aura_ctrl_net_rss_queue(int(rss_hash & 0x7FFFFFFF), int(n_queues)))

    def ctrl_route_ecmp_select(self, flow_hash: int, n_paths: int) -> int:
        return int(self._ctrl.aura_ctrl_route_ecmp_select(int(flow_hash & 0x7FFFFFFF), int(n_paths)))


    # -------- v1.4 Robotics Wrappers (SLAM, 3D ICP, EKF Fusion, A* Plan) --------

    def rob_slam_posegraph_2d(self, init_poses, edges, max_iter: int = 30, tol: float = 1e-9):
        import numpy as np
        poses = np.ascontiguousarray(init_poses.copy(), dtype=np.float64)
        e_arr = (AuraRobEdge2D * len(edges))()
        for idx, (i, j, dx, dy, dt, wxy, wt) in enumerate(edges):
            e_arr[idx].i = int(i); e_arr[idx].j = int(j)
            e_arr[idx].dx = float(dx); e_arr[idx].dy = float(dy); e_arr[idx].dtheta = float(dt)
            e_arr[idx].info_xy = float(wxy); e_arr[idx].info_theta = float(wt)
        c0, c1 = ctypes.c_double(0.0), ctypes.c_double(0.0)
        it = ctypes.c_int(0)
        self._lib.aura_rob_slam_posegraph_2d(
            len(poses), poses.ctypes.data, len(edges), ctypes.byref(e_arr),
            int(max_iter), float(tol), ctypes.byref(c0), ctypes.byref(c1), ctypes.byref(it),
        )
        return poses, {"init_chi2": c0.value, "final_chi2": c1.value, "iters": it.value}

    def rob_icp_3d(self, src_pts, dst_pts, max_iter: int = 50, tol: float = 1e-8, max_corr_dist: float = 0.0):
        import numpy as np
        s = np.ascontiguousarray(src_pts, dtype=np.float64)
        d = np.ascontiguousarray(dst_pts, dtype=np.float64)
        R = np.zeros((3, 3), dtype=np.float64)
        t = np.zeros(3, dtype=np.float64)
        rmse = ctypes.c_double(0.0)
        it = ctypes.c_int(0)
        self._lib.aura_rob_icp_3d(
            len(s), s.ctypes.data, len(d), d.ctypes.data,
            int(max_iter), float(tol), float(max_corr_dist),
            R.ctypes.data, t.ctypes.data, ctypes.byref(rmse), ctypes.byref(it),
        )
        return R, t, rmse.value, it.value

    def rob_ekf_fuse_2d(self, dt, init_state, imu_accel, imu_yawrate,
                        gps_xy=None, gps_valid=None, q_accel=0.2, q_yawrate=0.01, r_gps=2.0):
        import numpy as np
        s0 = np.ascontiguousarray(init_state, dtype=np.float64)
        ia = np.ascontiguousarray(imu_accel, dtype=np.float64)
        iw = np.ascontiguousarray(imu_yawrate, dtype=np.float64)
        gxy = np.ascontiguousarray(gps_xy, dtype=np.float64) if gps_xy is not None else None
        gv = np.ascontiguousarray(gps_valid, dtype=np.uint8) if gps_valid is not None else None
        out = np.zeros((len(ia), 4), dtype=np.float64)
        self._lib.aura_rob_ekf_fuse_2d(
            len(ia), float(dt), s0.ctypes.data, ia.ctypes.data, iw.ctypes.data,
            gxy.ctypes.data if gxy is not None else None,
            gv.ctypes.data if gv is not None else None,
            float(q_accel), float(q_yawrate), float(r_gps), out.ctypes.data,
        )
        return out

    def rob_astar_2d(self, occ_grid, sx: int, sy: int, gx: int, gy: int):
        import numpy as np
        occ = np.ascontiguousarray(occ_grid, dtype=np.uint8)
        h, w = occ.shape
        max_len = w * h
        buf = np.zeros((max_len, 2), dtype=np.int32)
        plen = ctypes.c_int(0)
        cost = ctypes.c_double(0.0)
        self._lib.aura_rob_astar_2d(
            w, h, occ.ctypes.data, int(sx), int(sy), int(gx), int(gy),
            max_len, buf.ctypes.data, ctypes.byref(plen), ctypes.byref(cost),
        )
        return buf[:plen.value].copy(), cost.value

    def ctrl_rob_icp_converged(self, prev_rmse: float, cur_rmse: float, tol: float, it: int, max_iter: int) -> bool:
        return bool(self._ctrl.aura_ctrl_rob_icp_converged(float(prev_rmse), float(cur_rmse), float(tol), int(it), int(max_iter)))

    def ctrl_rob_ekf_mahalanobis_gate(self, innov_sq: float, chi2_thresh: float = 9.21) -> bool:
        return bool(self._ctrl.aura_ctrl_rob_ekf_mahalanobis_gate(float(innov_sq), float(chi2_thresh)))

    def ctrl_rob_plan_safety_speed(self, min_obs_dist: float, max_speed: float, stop_dist: float = 0.5) -> float:
        return float(self._ctrl.aura_ctrl_rob_plan_safety_speed(float(min_obs_dist), float(max_speed), float(stop_dist)))


    # -------- v1.5 Pro Cross-Cutting Wrappers --------

    def opt_lbfgs(self, x0, fg_fn, m_history: int = 10, max_iter: int = 200, grad_tol: float = 1e-8):
        import numpy as np
        x = np.ascontiguousarray(x0, dtype=np.float64).copy()
        n = len(x)

        @AURA_OPT_FG_CB
        def _cb(dim, x_ptr, g_ptr, _ud):
            x_np = np.ctypeslib.as_array(x_ptr, shape=(dim,))
            fval, g_np = fg_fn(x_np)
            g_arr = np.ctypeslib.as_array(g_ptr, shape=(dim,))
            g_arr[:] = g_np
            return float(fval)

        fv = ctypes.c_double(0.0)
        it = ctypes.c_int(0)
        self._lib.aura_opt_lbfgs(n, x.ctypes.data, _cb, None, int(m_history), int(max_iter), float(grad_tol), ctypes.byref(fv), ctypes.byref(it))
        return x, fv.value, it.value

    def sig_stft(self, signal, n_fft: int = 256, hop_len: int = 128):
        import numpy as np
        s = np.ascontiguousarray(signal, dtype=np.float64)
        nf = (1 + (len(s) - n_fft) // hop_len) if len(s) >= n_fft else 0
        nb = n_fft // 2 + 1
        re = np.zeros((nf, nb), dtype=np.float64)
        im = np.zeros((nf, nb), dtype=np.float64)
        out_nf = ctypes.c_int(0)
        self._lib.aura_sig_stft_f64(s.ctypes.data, len(s), int(n_fft), int(hop_len), re.ctypes.data, im.ctypes.data, ctypes.byref(out_nf))
        return re + 1j * im

    def sig_fir_filter(self, signal, taps):
        import numpy as np
        s = np.ascontiguousarray(signal, dtype=np.float64)
        t = np.ascontiguousarray(taps, dtype=np.float64)
        out = np.zeros_like(s)
        self._lib.aura_sig_fir_filter_f64(s.ctypes.data, len(s), t.ctypes.data, len(t), out.ctypes.data)
        return out

    def rob_voxel_downsample_3d(self, pts, voxel_size: float, max_out: int = 0):
        import numpy as np
        p = np.ascontiguousarray(pts, dtype=np.float64)
        cap = max_out if max_out > 0 else len(p)
        out = np.zeros((cap, 3), dtype=np.float64)
        on = ctypes.c_int(0)
        self._lib.aura_rob_voxel_downsample_3d(len(p), p.ctypes.data, float(voxel_size), cap, out.ctypes.data, ctypes.byref(on))
        return out[:on.value].copy()

    def rob_rrt_star_2d(self, occ_grid, sx, sy, gx, gy, step_size=4.0, rewire_radius=10.0, max_iters=1500, seed=42):
        import numpy as np
        occ = np.ascontiguousarray(occ_grid, dtype=np.uint8)
        h, w = occ.shape
        buf = np.zeros((max_iters + 2, 2), dtype=np.float64)
        plen = ctypes.c_int(0)
        cost = ctypes.c_double(0.0)
        self._lib.aura_rob_rrt_star_2d(
            w, h, occ.ctypes.data, float(sx), float(sy), float(gx), float(gy),
            float(step_size), float(rewire_radius), int(max_iters), int(seed),
            max_iters + 2, buf.ctypes.data, ctypes.byref(plen), ctypes.byref(cost),
        )
        return buf[:plen.value].copy(), cost.value

    def crypto_sha256_batch(self, msgs):
        import numpy as np
        n = len(msgs)
        b_list = [m.encode("utf-8") if isinstance(m, str) else m for m in msgs]
        ptrs = (ctypes.c_char_p * n)(*b_list)
        lens = np.array([len(b) for b in b_list], dtype=np.int32)
        out = np.zeros((n, 32), dtype=np.uint8)
        self._lib.aura_crypto_sha256_batch(n, ptrs, lens.ctypes.data, out.ctypes.data)
        return out

    def crypto_merkle_root_sha256(self, leaf_hashes):
        import numpy as np
        lh = np.ascontiguousarray(leaf_hashes, dtype=np.uint8)
        root = np.zeros(32, dtype=np.uint8)
        self._lib.aura_crypto_merkle_root_sha256(len(lh), lh.ctypes.data, root.ctypes.data)
        return root

    def ctrl_opt_lbfgs_converged(self, grad_norm: float, tol: float, it: int, max_iter: int) -> bool:
        return bool(self._ctrl.aura_ctrl_opt_lbfgs_converged(float(grad_norm), float(tol), int(it), int(max_iter)))

    def ctrl_rob_rrt_step(self, map_diag: float) -> float:
        return float(self._ctrl.aura_ctrl_rob_rrt_step(float(map_diag)))
