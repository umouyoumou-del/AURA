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


class AuraNpuCaps(ctypes.Structure):
    _fields_ = [
        ("vendor_id", ctypes.c_int32),
        ("device_name", ctypes.c_char * 64),
        ("sram_bytes", ctypes.c_uint64),
        ("dram_bytes", ctypes.c_uint64),
        ("int8_tops", ctypes.c_double),
        ("fp16_tflops", ctypes.c_double),
        ("link_gbps", ctypes.c_double),
        ("supported_ops", ctypes.c_uint64),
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


AURA_TP_TASK_CB = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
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

        # v1.6.0 Ultra
        self._lib.aura_opt_qp_admm.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_double,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_opt_qp_admm.restype = ctypes.c_int
        self._lib.aura_sci_interp_cubic_spline.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_sci_interp_cubic_spline.restype = ctypes.c_int
        self._lib.aura_fin_implied_vol_batch.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_void_p,
        ]
        self._lib.aura_fin_implied_vol_batch.restype = ctypes.c_int
        self._lib.aura_fin_markowitz_frontier.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_fin_markowitz_frontier.restype = ctypes.c_int
        self._lib.aura_vec_pq_build_search_f32.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_vec_pq_build_search_f32.restype = ctypes.c_int
        self._lib.aura_zk_kzg_commit_bn254.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_zk_kzg_commit_bn254.restype = ctypes.c_int
        self._lib.aura_zk_kzg_open_bn254.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_zk_kzg_open_bn254.restype = ctypes.c_int
        self._lib.aura_crypto_blake3_batch.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_crypto_blake3_batch.restype = ctypes.c_int
        self._lib.aura_vid_optical_flow_lk.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_vid_optical_flow_lk.restype = ctypes.c_int
        self._lib.aura_phy5g_channel_est_ls_mmse.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_phy5g_channel_est_ls_mmse.restype = ctypes.c_int
        self._lib.aura_rob_mpc_2d_track.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_rob_mpc_2d_track.restype = ctypes.c_int

        # v1.7.0 Apex
        self._lib.aura_llm_flash_attn_f32.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
        ]
        self._lib.aura_llm_flash_attn_f32.restype = ctypes.c_int
        self._lib.aura_llm_rope_apply_f32.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_void_p,
        ]
        self._lib.aura_llm_rope_apply_f32.restype = ctypes.c_int
        self._lib.aura_sci_pca_svd_f64.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_sci_pca_svd_f64.restype = ctypes.c_int
        self._lib.aura_fin_sabr_vol_batch.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_void_p,
        ]
        self._lib.aura_fin_sabr_vol_batch.restype = ctypes.c_int
        self._lib.aura_fin_bond_ytm_batch.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_fin_bond_ytm_batch.restype = ctypes.c_int
        self._lib.aura_graph_betweenness_brandes.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        self._lib.aura_graph_betweenness_brandes.restype = ctypes.c_int
        self._lib.aura_zk_poseidon_hash_goldilocks.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ]
        self._lib.aura_zk_poseidon_hash_goldilocks.restype = ctypes.c_int
        self._lib.aura_crypto_hmac_sha256_batch.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_crypto_hmac_sha256_batch.restype = ctypes.c_int
        self._lib.aura_vid_canny_edges_2d.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_void_p,
        ]
        self._lib.aura_vid_canny_edges_2d.restype = ctypes.c_int
        self._lib.aura_net_token_bucket_police.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_void_p,
        ]
        self._lib.aura_net_token_bucket_police.restype = ctypes.c_int
        self._lib.aura_rob_ukf_fuse_2d.argtypes = [
            ctypes.c_int, ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_void_p,
        ]
        self._lib.aura_rob_ukf_fuse_2d.restype = ctypes.c_int

        # v1.8.0 Zenith
        self._lib.aura_llm_moe_topk_dispatch_f32.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_llm_moe_topk_dispatch_f32.restype = ctypes.c_int
        self._lib.aura_llm_paged_attn_decode_f32.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p,
        ]
        self._lib.aura_llm_paged_attn_decode_f32.restype = ctypes.c_int
        self._lib.aura_sci_kmeans_pp_f64.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_sci_kmeans_pp_f64.restype = ctypes.c_int
        self._lib.aura_pde_multigrid_poisson2d_f64.argtypes = [
            ctypes.c_int, ctypes.c_double, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_pde_multigrid_poisson2d_f64.restype = ctypes.c_int
        self._lib.aura_fin_american_crr_greeks.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(AuraFinGreeks),
        ]
        self._lib.aura_fin_american_crr_greeks.restype = ctypes.c_int
        self._lib.aura_fin_black_litterman.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_fin_black_litterman.restype = ctypes.c_int
        self._lib.aura_graph_mst_kruskal.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_graph_mst_kruskal.restype = ctypes.c_int
        self._lib.aura_zk_fri_fold_goldilocks.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint64, ctypes.c_void_p,
        ]
        self._lib.aura_zk_fri_fold_goldilocks.restype = ctypes.c_int
        self._lib.aura_crypto_chacha20_poly1305_seal.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int,
            ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_crypto_chacha20_poly1305_seal.restype = ctypes.c_int
        self._lib.aura_crypto_chacha20_poly1305_open.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int,
            ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p,
        ]
        self._lib.aura_crypto_chacha20_poly1305_open.restype = ctypes.c_int
        self._lib.aura_vid_homography_ransac.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_int, ctypes.c_uint64,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_vid_homography_ransac.restype = ctypes.c_int
        self._lib.aura_phy5g_polar_encode.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        self._lib.aura_phy5g_polar_encode.restype = ctypes.c_int
        self._lib.aura_phy5g_polar_decode_sc.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        self._lib.aura_phy5g_polar_decode_sc.restype = ctypes.c_int
        self._lib.aura_rob_dwa_plan_2d.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_rob_dwa_plan_2d.restype = ctypes.c_int

        # v1.9.0 Pluggable NPU HAL
        self._lib.aura_npu_register_backend.argtypes = [ctypes.c_void_p]
        self._lib.aura_npu_register_backend.restype = ctypes.c_int
        self._lib.aura_npu_load_plugin.argtypes = [ctypes.c_char_p]
        self._lib.aura_npu_load_plugin.restype = ctypes.c_int
        self._lib.aura_npu_count.argtypes = []
        self._lib.aura_npu_count.restype = ctypes.c_int
        self._lib.aura_npu_get_caps.argtypes = [ctypes.c_int, ctypes.POINTER(AuraNpuCaps)]
        self._lib.aura_npu_get_caps.restype = ctypes.c_int
        self._lib.aura_npu_set_active.argtypes = [ctypes.c_int]
        self._lib.aura_npu_set_active.restype = ctypes.c_int
        self._lib.aura_npu_get_active.argtypes = []
        self._lib.aura_npu_get_active.restype = ctypes.c_int
        self._lib.aura_npu_unregister_all.argtypes = []
        self._lib.aura_npu_unregister_all.restype = None
        self._lib.aura_npu_alloc.argtypes = [ctypes.c_size_t]
        self._lib.aura_npu_alloc.restype = ctypes.c_void_p
        self._lib.aura_npu_free.argtypes = [ctypes.c_void_p]
        self._lib.aura_npu_free.restype = None
        self._lib.aura_npu_dispatch_matmul_f32.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p,
        ]
        self._lib.aura_npu_dispatch_matmul_f32.restype = ctypes.c_int
        self._lib.aura_npu_dispatch_matmul_int8.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ]
        self._lib.aura_npu_dispatch_matmul_int8.restype = ctypes.c_int
        self._lib.aura_npu_dispatch_flash_attn_f32.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p,
        ]
        self._lib.aura_npu_dispatch_flash_attn_f32.restype = ctypes.c_int
        self._lib.aura_npu_dispatch_moe_topk_f32.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ]
        self._lib.aura_npu_dispatch_moe_topk_f32.restype = ctypes.c_int
        self._lib.aura_npu_run_compiled_graph.argtypes = [
            ctypes.c_char_p, ctypes.c_size_t,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_npu_run_compiled_graph.restype = ctypes.c_int

        # v2.0.0 Flagship Unified Runtime
        self._lib.aura_arena_create.argtypes = [ctypes.c_size_t]
        self._lib.aura_arena_create.restype = ctypes.c_void_p
        self._lib.aura_arena_alloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        self._lib.aura_arena_alloc.restype = ctypes.c_void_p
        self._lib.aura_arena_reset.argtypes = [ctypes.c_void_p]
        self._lib.aura_arena_reset.restype = None
        self._lib.aura_arena_used_bytes.argtypes = [ctypes.c_void_p]
        self._lib.aura_arena_used_bytes.restype = ctypes.c_size_t
        self._lib.aura_arena_peak_bytes.argtypes = [ctypes.c_void_p]
        self._lib.aura_arena_peak_bytes.restype = ctypes.c_size_t
        self._lib.aura_arena_destroy.argtypes = [ctypes.c_void_p]
        self._lib.aura_arena_destroy.restype = None

        self._lib.aura_native_ctrl_available.argtypes = []
        self._lib.aura_native_ctrl_available.restype = ctypes.c_int
        self._lib.aura_native_ctrl_version.argtypes = []
        self._lib.aura_native_ctrl_version.restype = ctypes.c_char_p
        self._lib.aura_native_ctrl_arena_mb.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        self._lib.aura_native_ctrl_arena_mb.restype = ctypes.c_int

        self._lib.aura_llm_layer_forward_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_llm_layer_forward_f32.restype = ctypes.c_int

        self._lib.aura_safetensors_open.argtypes = [ctypes.c_char_p]
        self._lib.aura_safetensors_open.restype = ctypes.c_void_p
        self._lib.aura_safetensors_num_tensors.argtypes = [ctypes.c_void_p]
        self._lib.aura_safetensors_num_tensors.restype = ctypes.c_int
        self._lib.aura_safetensors_find.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._lib.aura_safetensors_find.restype = ctypes.c_int
        self._lib.aura_safetensors_load_f32.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t]
        self._lib.aura_safetensors_load_f32.restype = ctypes.c_int
        self._lib.aura_safetensors_close.argtypes = [ctypes.c_void_p]
        self._lib.aura_safetensors_close.restype = None

        self._lib.aura_bpe_encode.argtypes = [
            ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_bpe_encode.restype = ctypes.c_int
        self._lib.aura_bpe_decode.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_bpe_decode.restype = ctypes.c_int

        self._lib.aura_gpu_probe_cuda.argtypes = [
            ctypes.POINTER(ctypes.c_int), ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
        ]
        self._lib.aura_gpu_probe_cuda.restype = ctypes.c_int

        self._lib.aura_tp_create.argtypes = [ctypes.c_int]
        self._lib.aura_tp_create.restype = ctypes.c_void_p
        self._lib.aura_tp_parallel_for.argtypes = [ctypes.c_void_p, ctypes.c_int, AURA_TP_TASK_CB, ctypes.c_void_p]
        self._lib.aura_tp_parallel_for.restype = ctypes.c_int
        self._lib.aura_tp_destroy.argtypes = [ctypes.c_void_p]
        self._lib.aura_tp_destroy.restype = None

        self._lib.aura_comm_ring_allreduce_f32.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        self._lib.aura_comm_ring_allreduce_f32.restype = ctypes.c_int
        self._lib.aura_comm_moe_alltoall_f32.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.aura_comm_moe_alltoall_f32.restype = ctypes.c_int

        # v2.1.0 Ling-3.0 / MimiCat V1 INT4 MoE & Streaming LoRA
        self._lib.aura_dequant_pack_int4_bf16_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self._lib.aura_dequant_pack_int4_bf16_f32.restype = ctypes.c_int
        self._lib.aura_gemm_pack_int4_bf16_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self._lib.aura_gemm_pack_int4_bf16_f32.restype = ctypes.c_int
        self._lib.aura_moe_ling3_int4_grouped_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ]
        self._lib.aura_moe_ling3_int4_grouped_f32.restype = ctypes.c_int
        self._lib.aura_moe_ling3_int4_bwd_dx_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ]
        self._lib.aura_moe_ling3_int4_bwd_dx_f32.restype = ctypes.c_int
        self._lib.aura_opt_adamw_step_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_float,
        ]
        self._lib.aura_opt_adamw_step_f32.restype = ctypes.c_int

        # v2.2.0 DeepGEMM-Inspired Two-Level VNNI & Grouped MoE Engine
        self._lib.aura_deepgemm_pack_int4_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self._lib.aura_deepgemm_pack_int4_f32.restype = ctypes.c_int
        self._lib.aura_deepgemm_m_grouped_contiguous_int4_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self._lib.aura_deepgemm_m_grouped_contiguous_int4_f32.restype = ctypes.c_int
        self._lib.aura_deepgemm_m_grouped_masked_int4_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self._lib.aura_deepgemm_m_grouped_masked_int4_f32.restype = ctypes.c_int
        self._lib.aura_deepgemm_k_grouped_tn_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self._lib.aura_deepgemm_k_grouped_tn_f32.restype = ctypes.c_int
        self._lib.aura_deepgemm_moe_ling3_int4_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ]
        self._lib.aura_deepgemm_moe_ling3_int4_f32.restype = ctypes.c_int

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
                self._ctrl.aura_ctrl_qp_admm_rho.argtypes = [ctypes.c_double, ctypes.c_int]
                self._ctrl.aura_ctrl_qp_admm_rho.restype = ctypes.c_double
                self._ctrl.aura_ctrl_vec_pq_subspaces.argtypes = [ctypes.c_int, ctypes.c_double]
                self._ctrl.aura_ctrl_vec_pq_subspaces.restype = ctypes.c_int
                self._ctrl.aura_ctrl_fin_iv_init_guess.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double]
                self._ctrl.aura_ctrl_fin_iv_init_guess.restype = ctypes.c_double
                self._ctrl.aura_ctrl_vid_of_pyramid_levels.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double]
                self._ctrl.aura_ctrl_vid_of_pyramid_levels.restype = ctypes.c_int
                self._ctrl.aura_ctrl_phy5g_pilot_spacing.argtypes = [ctypes.c_double, ctypes.c_double]
                self._ctrl.aura_ctrl_phy5g_pilot_spacing.restype = ctypes.c_int
                self._ctrl.aura_ctrl_rob_mpc_horizon.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
                self._ctrl.aura_ctrl_rob_mpc_horizon.restype = ctypes.c_int
                self._ctrl.aura_ctrl_llm_flash_tile_size.argtypes = [ctypes.c_int, ctypes.c_int]
                self._ctrl.aura_ctrl_llm_flash_tile_size.restype = ctypes.c_int
                self._ctrl.aura_ctrl_fin_sabr_atm_eps.argtypes = [ctypes.c_double]
                self._ctrl.aura_ctrl_fin_sabr_atm_eps.restype = ctypes.c_double
                self._ctrl.aura_ctrl_vid_canny_thresholds.argtypes = [ctypes.c_double, ctypes.c_double]
                self._ctrl.aura_ctrl_vid_canny_thresholds.restype = ctypes.c_double
                self._ctrl.aura_ctrl_net_qos_color.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_int]
                self._ctrl.aura_ctrl_net_qos_color.restype = ctypes.c_int
                self._ctrl.aura_ctrl_rob_ukf_kappa.argtypes = [ctypes.c_int]
                self._ctrl.aura_ctrl_rob_ukf_kappa.restype = ctypes.c_double
                self._ctrl.aura_ctrl_zk_poseidon_rounds.argtypes = [ctypes.c_int]
                self._ctrl.aura_ctrl_zk_poseidon_rounds.restype = ctypes.c_int
                self._ctrl.aura_ctrl_llm_moe_capacity.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double]
                self._ctrl.aura_ctrl_llm_moe_capacity.restype = ctypes.c_int
                self._ctrl.aura_ctrl_pde_mg_cycles.argtypes = [ctypes.c_int, ctypes.c_double]
                self._ctrl.aura_ctrl_pde_mg_cycles.restype = ctypes.c_int
                self._ctrl.aura_ctrl_fin_bl_tau.argtypes = [ctypes.c_int]
                self._ctrl.aura_ctrl_fin_bl_tau.restype = ctypes.c_double
                self._ctrl.aura_ctrl_vid_ransac_iters.argtypes = [ctypes.c_double, ctypes.c_int]
                self._ctrl.aura_ctrl_vid_ransac_iters.restype = ctypes.c_int
                self._ctrl.aura_ctrl_phy5g_polar_rate_k.argtypes = [ctypes.c_int, ctypes.c_double]
                self._ctrl.aura_ctrl_phy5g_polar_rate_k.restype = ctypes.c_int
                self._ctrl.aura_ctrl_rob_dwa_sim_time.argtypes = [ctypes.c_double, ctypes.c_double]
                self._ctrl.aura_ctrl_rob_dwa_sim_time.restype = ctypes.c_double
                self._ctrl.aura_ctrl_npu_should_offload.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double]
                self._ctrl.aura_ctrl_npu_should_offload.restype = ctypes.c_int
                self._ctrl.aura_ctrl_npu_sram_tile_m.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
                self._ctrl.aura_ctrl_npu_sram_tile_m.restype = ctypes.c_int
                self._ctrl.aura_ctrl_npu_quant_bits.argtypes = [ctypes.c_double, ctypes.c_int]
                self._ctrl.aura_ctrl_npu_quant_bits.restype = ctypes.c_int
                self._ctrl.aura_ctrl_rt_arena_mb.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
                self._ctrl.aura_ctrl_rt_arena_mb.restype = ctypes.c_int
                self._ctrl.aura_ctrl_rt_choose_executor.argtypes = [ctypes.c_int, ctypes.c_double]
                self._ctrl.aura_ctrl_rt_choose_executor.restype = ctypes.c_int
                self._ctrl.aura_ctrl_comm_select_algo.argtypes = [ctypes.c_int, ctypes.c_int]
                self._ctrl.aura_ctrl_comm_select_algo.restype = ctypes.c_int
                self._ctrl.aura_ctrl_llm_kv_quant_mode.argtypes = [ctypes.c_int, ctypes.c_int]
                self._ctrl.aura_ctrl_llm_kv_quant_mode.restype = ctypes.c_int
                self._ctrl.aura_ctrl_het_select_device.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double]
                self._ctrl.aura_ctrl_het_select_device.restype = ctypes.c_int
                if hasattr(self._ctrl, "aura_ctrl_ling3_prefer_host_moe"):
                    self._ctrl.aura_ctrl_ling3_prefer_host_moe.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int]
                    self._ctrl.aura_ctrl_ling3_prefer_host_moe.restype = ctypes.c_int
                if hasattr(self._ctrl, "aura_ctrl_lora_stream_chunk_tokens"):
                    self._ctrl.aura_ctrl_lora_stream_chunk_tokens.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
                    self._ctrl.aura_ctrl_lora_stream_chunk_tokens.restype = ctypes.c_int
                if hasattr(self._ctrl, "aura_ctrl_deepgemm_select_block_n"):
                    self._ctrl.aura_ctrl_deepgemm_select_block_n.argtypes = [ctypes.c_int, ctypes.c_int]
                    self._ctrl.aura_ctrl_deepgemm_select_block_n.restype = ctypes.c_int
                if hasattr(self._ctrl, "aura_ctrl_deepgemm_use_vnni_promo"):
                    self._ctrl.aura_ctrl_deepgemm_use_vnni_promo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
                    self._ctrl.aura_ctrl_deepgemm_use_vnni_promo.restype = ctypes.c_int
                if hasattr(self._ctrl, "aura_ctrl_deepgemm_moe_layout"):
                    self._ctrl.aura_ctrl_deepgemm_moe_layout.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
                    self._ctrl.aura_ctrl_deepgemm_moe_layout.restype = ctypes.c_int
            except OSError:
                self._ctrl = None
        self._ctrl_stats: dict[str, int] = {}
        self._ctrl_last: dict[str, Any] = {}

    def _record_ctrl(self, name: str, result: Any, **params: Any) -> Any:
        self._ctrl_stats[name] = self._ctrl_stats.get(name, 0) + 1
        self._ctrl_last = {"fn": name, "result": result, "params": params}
        return result

    def ctrl_stats(self) -> dict[str, int]:
        return dict(self._ctrl_stats)

    def ctrl_reset_stats(self) -> None:
        self._ctrl_stats.clear()
        self._ctrl_last = {}

    def ctrl_last_decision(self) -> dict[str, Any]:
        return dict(self._ctrl_last)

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
        if self._ctrl is not None:
            self.ctrl_krylov_should_stop(res.value, tol, iters.value, max_iter)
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
        if self._ctrl is not None:
            self.ctrl_krylov_should_stop(res.value, tol, iters.value, max_iter)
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

    def md_pme_forces(self, pos, charges, box, rcut, alpha, grid=None, coulomb_k=1.0, target_spacing: float = 0.125):
        import numpy as np
        pos = np.ascontiguousarray(pos, dtype=np.float64)
        charges = np.ascontiguousarray(charges, dtype=np.float64)
        box = np.ascontiguousarray(box, dtype=np.float64)
        if grid is None:
            if self._ctrl is not None:
                grid = tuple(self.ctrl_md_pme_grid(float(box[i]), target_spacing) for i in range(3))
            else:
                grid = (32, 32, 32)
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

    def cfd_euler2d_weno5_step(self, rho, mom_x, mom_y, ener, dx, dy, dt=None,
                               gamma=1.4, periodic=False, cfl: float = 0.45):
        import numpy as np
        ny, nx = rho.shape
        if dt is None:
            r_safe = np.maximum(rho, 1e-12)
            u = mom_x / r_safe
            v = mom_y / r_safe
            p = np.maximum((gamma - 1.0) * (ener - 0.5 * r_safe * (u * u + v * v)), 1e-12)
            c = np.sqrt(gamma * p / r_safe)
            max_u = float(np.max(np.abs(u)))
            max_v = float(np.max(np.abs(v)))
            max_c = float(np.max(c))
            if self._ctrl is not None:
                dt = self.ctrl_cfd_cfl_dt(float(dx), float(dy), max_u, max_v, max_c, float(cfl))
            else:
                dt = float(cfl) / (max_u / float(dx) + max_v / float(dy) + max_c * (1.0 / float(dx) + 1.0 / float(dy)) + 1e-12)
        self._lib.aura_cfd_euler2d_weno5_step(
            nx, ny, float(dx), float(dy), float(dt), float(gamma), 1 if periodic else 0,
            rho.ctypes.data, mom_x.ctypes.data, mom_y.ctypes.data, ener.ctypes.data,
        )
        return float(dt)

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
        if self._ctrl is not None:
            self.ctrl_mri_fista_next_t(1.0)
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
        return self._record_ctrl("krylov_should_stop", bool(self._ctrl.aura_ctrl_krylov_should_stop(float(rel_res), float(tol), int(it), int(max_iter))), rel_res=rel_res, it=it)

    def ctrl_md_pme_grid(self, box_len: float, target_spacing: float = 0.125) -> int:
        return self._record_ctrl("md_pme_grid", int(self._ctrl.aura_ctrl_md_pme_grid(float(box_len), float(target_spacing))), box_len=box_len, target_spacing=target_spacing)

    def ctrl_cfd_cfl_dt(self, dx: float, dy: float, max_u: float, max_v: float, max_c: float, cfl: float = 0.45) -> float:
        return self._record_ctrl("cfd_cfl_dt", float(self._ctrl.aura_ctrl_cfd_cfl_dt(float(dx), float(dy), float(max_u), float(max_v), float(max_c), float(cfl))), dx=dx, dy=dy, cfl=cfl)

    def ctrl_fea_nr_converged(self, res_norm: float, force_norm: float, tol: float, it: int, max_iter: int) -> bool:
        return self._record_ctrl("fea_nr_converged", bool(self._ctrl.aura_ctrl_fea_nr_converged(float(res_norm), float(force_norm), float(tol), int(it), int(max_iter))), res_norm=res_norm, it=it)

    def ctrl_fwi_step_size(self, grad_inf: float, max_dv: float, backtrack_level: int = 0) -> float:
        return self._record_ctrl("fwi_step_size", float(self._ctrl.aura_ctrl_fwi_step_size(float(grad_inf), float(max_dv), int(backtrack_level))), grad_inf=grad_inf, max_dv=max_dv)

    def ctrl_bio_mapq(self, best_score: int, second_score: int, match_score: int = 2) -> int:
        return self._record_ctrl("bio_mapq", int(self._ctrl.aura_ctrl_bio_mapq(int(best_score), int(second_score), int(match_score))), best_score=best_score, second_score=second_score)

    def ctrl_bio_pass_qc(self, score: int, mapq: int, min_score: int = 30, min_mapq: int = 20) -> bool:
        return self._record_ctrl("bio_pass_qc", bool(self._ctrl.aura_ctrl_bio_pass_qc(int(score), int(mapq), int(min_score), int(min_mapq))), score=score, mapq=mapq)

    def ctrl_ct_plan_mode(self, n_angles: int, img_size: int) -> int:
        return self._record_ctrl("ct_plan_mode", int(self._ctrl.aura_ctrl_ct_plan_mode(int(n_angles), int(img_size))), n_angles=n_angles, img_size=img_size)

    def ctrl_mri_fista_next_t(self, t_curr: float) -> float:
        return self._record_ctrl("mri_fista_next_t", float(self._ctrl.aura_ctrl_mri_fista_next_t(float(t_curr))), t_curr=t_curr)

    def seismic_fwi2d_step_auto(self, vel, src_wavelet, sx, sz, rx, rz, dx, dz, dt,
                                obs_data, max_dv: float = 50.0, backtrack_level: int = 0, **kwargs):
        """Uses init.ae control plane to compute safe FWI line-search step size and update velocity."""
        import numpy as np
        misfit, grad = self.seismic_fwi2d_grad(vel, src_wavelet, sx, sz, rx, rz, dx, dz, dt, obs_data, **kwargs)
        grad_inf = float(np.max(np.abs(grad)))
        step = self.ctrl_fwi_step_size(grad_inf, max_dv, backtrack_level) if self._ctrl is not None else (max_dv / (grad_inf + 1e-12))
        vel_next = vel - step * grad
        return vel_next, misfit, grad, step

    def bio_align_qc_auto(self, reference, reads, min_score: int = 30, min_mapq: int = 20, **kwargs):
        """Uses init.ae control plane to filter FM-Index alignments by QC score & MAPQ."""
        pos, score, mapq = self.bio_fm_align_batch(reference, reads, **kwargs)
        if self._ctrl is not None:
            passed = [self.ctrl_bio_pass_qc(int(s), int(m), min_score, min_mapq) for s, m in zip(score, mapq)]
        else:
            passed = [(int(s) >= min_score and int(m) >= min_mapq) for s, m in zip(score, mapq)]
        return pos, score, mapq, passed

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
        if self._ctrl is not None:
            self.ctrl_rt_rr_prob(1.0, int(max_bounces), 2)
        self._lib.aura_rt_pathtrace_bvh(
            int(width), int(height), int(spp), int(max_bounces),
            ctypes.byref(cp), ctypes.byref(cl), ctypes.byref(cu), float(fov_y_deg), ctypes.byref(sk),
            len(verts), verts.ctypes.data, len(tris), tris.ctypes.data, mat_ids.ctypes.data,
            len(materials), ctypes.byref(mats_arr),
            rgb.ctypes.data, alb.ctypes.data, nrm.ctypes.data, dep.ctypes.data,
        )
        return rgb, alb, nrm, dep

    def rt_denoise_atrous(self, noisy_rgb, albedo=None, normal=None, depth=None,
                          n_passes=None, sigma_c=0.45, sigma_n=64.0, sigma_z=0.5, spp: int = 16):
        import numpy as np
        if n_passes is None:
            n_passes = self.ctrl_rt_denoise_passes(int(spp)) if self._ctrl is not None else 4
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
                         mode=0, spp=16, step_size=None, emission=None):
        import numpy as np
        dens = np.ascontiguousarray(density, dtype=np.float32)
        nz, ny, nx = dens.shape
        if step_size is None:
            vox = min((bmax[0] - bmin[0]) / max(nx, 1), (bmax[1] - bmin[1]) / max(ny, 1), (bmax[2] - bmin[2]) / max(nz, 1))
            max_st = float(np.max(dens)) * float(sigma_s + sigma_a)
            step_size = self.ctrl_rt_vol_step(float(vox), max(max_st, 1e-6)) if self._ctrl is not None else 0.02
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
        return self._record_ctrl("rt_rr_prob", float(self._ctrl.aura_ctrl_rt_rr_prob(float(max_throughput), int(bounce), int(min_bounces))), max_throughput=max_throughput, bounce=bounce)

    def ctrl_rt_denoise_passes(self, spp: int) -> int:
        return self._record_ctrl("rt_denoise_passes", int(self._ctrl.aura_ctrl_rt_denoise_passes(int(spp))), spp=spp)

    def ctrl_rt_vol_step(self, voxel_size: float, max_sigma_t: float) -> float:
        return self._record_ctrl("rt_vol_step", float(self._ctrl.aura_ctrl_rt_vol_step(float(voxel_size), float(max_sigma_t))), voxel_size=voxel_size, max_sigma_t=max_sigma_t)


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
                     n_paths=None, n_steps=64, seed=42, compute_greeks=True, target_se: float = 0.05):
        import math
        if n_paths is None:
            pilot_std = max(float(S0) * float(sigma) * math.sqrt(max(float(T), 1e-6)) * 0.6, 1.0)
            n_paths = self.ctrl_fin_mc_paths_needed(float(target_se), pilot_std) if self._ctrl is not None else 100000
        out = AuraFinGreeks()
        self._lib.aura_fin_mc_price(
            float(S0), float(K), float(r), float(q), float(sigma), float(T),
            1 if is_call else 0, int(payoff_type), float(barrier),
            1 if use_heston else 0, float(kappa), float(theta_v), float(xi), float(rho_h),
            int(n_paths), int(n_steps), int(seed), 1 if compute_greeks else 0, ctypes.byref(out),
        )
        return {k: getattr(out, k) for k, _ in AuraFinGreeks._fields_}

    def fin_portfolio_var(self, weights, mu_daily, cov_daily, portfolio_value=1_000_000.0,
                          horizon_days=1.0, confidence=0.99, n_sims=200000, seed=42,
                          var_limit=None, cur_dd: float = 0.0, max_dd_limit: float = 0.20):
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
        res = {k: getattr(out, k) for k, _ in AuraFinVarResult._fields_}
        if var_limit is not None and self._ctrl is not None:
            res["breach_level"] = self.ctrl_fin_var_breach(res["mc_var"], float(var_limit), float(cur_dd), float(max_dd_limit))
        return res, comp

    def fin_backtest(self, close, target_pos, init_cash=1_000_000.0, fee_bps=5.0,
                     slippage_bps=2.0, rf_annual=0.03, bars_per_year=252.0,
                     kelly_win_prob=None, kelly_wl_ratio=None, max_leverage: float = 1.0):
        import numpy as np
        c = np.ascontiguousarray(close, dtype=np.float64)
        p = np.ascontiguousarray(target_pos, dtype=np.float64)
        if kelly_win_prob is not None and kelly_wl_ratio is not None and self._ctrl is not None:
            kf = self.ctrl_fin_kelly_fraction(float(kelly_win_prob), float(kelly_wl_ratio), float(max_leverage))
            p = np.ascontiguousarray(p * kf, dtype=np.float64)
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
        return self._record_ctrl("fin_kelly_fraction", float(self._ctrl.aura_ctrl_fin_kelly_fraction(float(win_prob), float(win_loss_ratio), float(max_leverage))), win_prob=win_prob, win_loss_ratio=win_loss_ratio)

    def ctrl_fin_var_breach(self, cur_var: float, var_limit: float, cur_dd: float, max_dd_limit: float) -> int:
        return self._record_ctrl("fin_var_breach", int(self._ctrl.aura_ctrl_fin_var_breach(float(cur_var), float(var_limit), float(cur_dd), float(max_dd_limit))), cur_var=cur_var, var_limit=var_limit)

    def ctrl_fin_mc_paths_needed(self, target_se: float, pilot_std: float, min_paths: int = 10000, max_paths: int = 2000000) -> int:
        return self._record_ctrl("fin_mc_paths_needed", int(self._ctrl.aura_ctrl_fin_mc_paths_needed(float(target_se), float(pilot_std), int(min_paths), int(max_paths))), target_se=target_se, pilot_std=pilot_std)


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
                            n_list: int = 64, n_probe: int | None = None, kmeans_iters: int = 10,
                            target_recall: float = 0.95):
        import numpy as np
        if n_probe is None:
            n_probe = self.ctrl_vec_plan_nprobe(int(n_list), float(target_recall)) if self._ctrl is not None else max(1, int(n_list) // 8)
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
        if self._ctrl is not None:
            self.ctrl_graph_pr_converged(0.0 if it.value < max_iter else tol * 2.0, tol, it.value, max_iter)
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
        return self._record_ctrl("vec_route_index", int(self._ctrl.aura_ctrl_vec_route_index(int(n_db), int(dim))), n_db=n_db, dim=dim)

    def ctrl_vec_plan_nprobe(self, n_list: int, target_recall: float = 0.95) -> int:
        return self._record_ctrl("vec_plan_nprobe", int(self._ctrl.aura_ctrl_vec_plan_nprobe(int(n_list), float(target_recall))), n_list=n_list, target_recall=target_recall)

    def ctrl_graph_pr_converged(self, l1_diff: float, tol: float, it: int, max_iter: int) -> bool:
        return self._record_ctrl("graph_pr_converged", bool(self._ctrl.aura_ctrl_graph_pr_converged(float(l1_diff), float(tol), int(it), int(max_iter))), l1_diff=l1_diff, it=it)

    def vec_search_auto(self, db, queries, k: int = 10, metric: int = 0, target_recall: float = 0.95,
                        n_list: int = 64, kmeans_iters: int = 10, graph_degree: int = 24,
                        itopk_size: int = 64, max_iters: int = 64):
        """Uses init.ae control plane to route vector search to Flat (0), IVF-Flat (1), or CAGRA (2)."""
        import numpy as np
        db_arr = np.ascontiguousarray(db, dtype=np.float32)
        n_db, dim = db_arr.shape
        mode = self.ctrl_vec_route_index(n_db, dim) if self._ctrl is not None else (0 if n_db < 4096 else 1)
        if mode == 0:
            ids, dists = self.vec_flat_topk(db_arr, queries, k=k, metric=metric)
            return ids, dists, "flat"
        if mode == 1:
            ids, dists = self.vec_ivf_flat_search(db_arr, queries, k=k, metric=metric, n_list=n_list, n_probe=None, kmeans_iters=kmeans_iters, target_recall=target_recall)
            return ids, dists, "ivf_flat"
        ids, dists = self.vec_cagra_search(db_arr, queries, k=k, metric=metric, graph_degree=graph_degree, itopk_size=itopk_size, max_iters=max_iters)
        return ids, dists, "cagra"


    # -------- v1.1 zkSNARK Wrappers (Goldilocks NTT & BN254 Pippenger MSM) --------

    def zk_ntt(self, a, inverse: bool = False):
        self._lib.aura_zk_ntt_u64(a.ctypes.data, len(a), 1 if inverse else 0)

    def zk_poly_mul(self, a, b):
        import numpy as np
        a = np.ascontiguousarray(a, dtype=np.uint64)
        b = np.ascontiguousarray(b, dtype=np.uint64)
        if self._ctrl is not None:
            self.ctrl_zk_ntt_pad_size(len(a), len(b))
        out = np.zeros(len(a) + len(b) - 1, dtype=np.uint64)
        self._lib.aura_zk_poly_mul_ntt_u64(a.ctypes.data, len(a), b.ctypes.data, len(b), out.ctypes.data)
        return out

    def zk_msm_bn254(self, pts_x, pts_y, scalars, window_bits: int = 0):
        import numpy as np
        px = np.ascontiguousarray(pts_x, dtype=np.uint64)
        py = np.ascontiguousarray(pts_y, dtype=np.uint64)
        sc = np.ascontiguousarray(scalars, dtype=np.uint64)
        if int(window_bits) <= 0 and self._ctrl is not None:
            window_bits = self.ctrl_zk_msm_window_bits(len(px))
        ox = np.zeros(4, dtype=np.uint64)
        oy = np.zeros(4, dtype=np.uint64)
        is_inf = ctypes.c_int(0)
        self._lib.aura_zk_msm_bn254(
            len(px), px.ctypes.data, py.ctypes.data, sc.ctypes.data,
            int(window_bits), ox.ctypes.data, oy.ctypes.data, ctypes.byref(is_inf),
        )
        return ox, oy, bool(is_inf.value)

    def ctrl_zk_msm_window_bits(self, n_points: int) -> int:
        return self._record_ctrl("zk_msm_window_bits", int(self._ctrl.aura_ctrl_zk_msm_window_bits(int(n_points))), n_points=n_points)

    def ctrl_zk_ntt_pad_size(self, len_a: int, len_b: int) -> int:
        return self._record_ctrl("zk_ntt_pad_size", int(self._ctrl.aura_ctrl_zk_ntt_pad_size(int(len_a), int(len_b))), len_a=len_a, len_b=len_b)


    # -------- v1.2 Image & Video Processing Wrappers --------

    def vid_superres(self, img_rgb, out_w: int, out_h: int, sharpness: float | None = None):
        import numpy as np
        arr = np.ascontiguousarray(img_rgb, dtype=np.float32)
        h, w, _ = arr.shape
        if sharpness is None:
            scale = max(float(out_w) / max(w, 1), float(out_h) / max(h, 1))
            sharpness = self.ctrl_vid_sr_sharpness(scale) if self._ctrl is not None else 0.55
        out = np.zeros((out_h, out_w, 3), dtype=np.float32)
        self._lib.aura_vid_superres_2d(arr.ctypes.data, w, h, int(out_w), int(out_h), float(sharpness), out.ctypes.data)
        return out

    def vid_denoise_bilateral(self, img_rgb, radius: int = 3, sigma_space: float = 2.5,
                              sigma_color: float | None = None, noise_sigma: float = 0.08):
        import numpy as np
        arr = np.ascontiguousarray(img_rgb, dtype=np.float32)
        h, w, _ = arr.shape
        if sigma_color is None:
            sigma_color = self.ctrl_vid_denoise_strength(float(noise_sigma)) if self._ctrl is not None else 0.15
        out = np.zeros_like(arr)
        self._lib.aura_vid_denoise_bilateral(arr.ctypes.data, w, h, int(radius), float(sigma_space), float(sigma_color), out.ctypes.data)
        return out

    def vid_denoise_nlm(self, img_rgb, patch_r: int = 2, search_r: int = 5,
                        h_strength: float | None = None, noise_sigma: float = 0.08):
        import numpy as np
        arr = np.ascontiguousarray(img_rgb, dtype=np.float32)
        h, w, _ = arr.shape
        if h_strength is None:
            h_strength = self.ctrl_vid_denoise_strength(float(noise_sigma)) if self._ctrl is not None else 0.10
        out = np.zeros_like(arr)
        self._lib.aura_vid_denoise_nlm(arr.ctypes.data, w, h, int(patch_r), int(search_r), float(h_strength), out.ctypes.data)
        return out

    def vid_stabilize_seq(self, frames_rgb, smooth_radius: int | None = None, fps: float = 30.0, jitter_px: float = 4.0):
        import numpy as np
        arr = np.ascontiguousarray(frames_rgb, dtype=np.float32)
        nf, h, w, _ = arr.shape
        if smooth_radius is None:
            smooth_radius = self.ctrl_vid_stab_radius(float(fps), float(jitter_px)) if self._ctrl is not None else 5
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
        return self._record_ctrl("vid_denoise_strength", float(self._ctrl.aura_ctrl_vid_denoise_strength(float(noise_sigma))), noise_sigma=noise_sigma)

    def ctrl_vid_stab_radius(self, fps: float, jitter_px: float) -> int:
        return self._record_ctrl("vid_stab_radius", int(self._ctrl.aura_ctrl_vid_stab_radius(float(fps), float(jitter_px))), fps=fps, jitter_px=jitter_px)

    def ctrl_vid_sr_sharpness(self, scale: float) -> float:
        return self._record_ctrl("vid_sr_sharpness", float(self._ctrl.aura_ctrl_vid_sr_sharpness(float(scale))), scale=scale)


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

    def phy5g_ofdm_mod(self, bits, n_sym: int, n_fft: int, cp_len: int, mod_order: int | None = None, snr_db: float | None = None):
        import numpy as np
        if mod_order is None:
            if self._ctrl is not None and snr_db is not None:
                mcs = self.ctrl_phy5g_mcs_select(float(snr_db))
                mod_order = {0: 2, 1: 4, 2: 6}.get(mcs, 4)
            else:
                mod_order = 4
        b = np.ascontiguousarray(bits, dtype=np.uint8)
        out_re = np.zeros((n_sym, n_fft + cp_len), dtype=np.float64)
        out_im = np.zeros((n_sym, n_fft + cp_len), dtype=np.float64)
        self._lib.aura_phy5g_ofdm_mod(n_sym, n_fft, cp_len, int(mod_order), b.ctypes.data, out_re.ctypes.data, out_im.ctypes.data)
        return out_re + 1j * out_im

    def phy5g_ofdm_demod(self, rx_sig, n_sym: int, n_fft: int, cp_len: int, mod_order: int | None = None, snr_db: float | None = None):
        import numpy as np
        if mod_order is None:
            if self._ctrl is not None and snr_db is not None:
                mcs = self.ctrl_phy5g_mcs_select(float(snr_db))
                mod_order = {0: 2, 1: 4, 2: 6}.get(mcs, 4)
            else:
                mod_order = 4
        arr = np.ascontiguousarray(rx_sig, dtype=np.complex128)
        re = np.ascontiguousarray(arr.real, dtype=np.float64)
        im = np.ascontiguousarray(arr.imag, dtype=np.float64)
        eq_re = np.zeros((n_sym, n_fft), dtype=np.float64)
        eq_im = np.zeros((n_sym, n_fft), dtype=np.float64)
        bits = np.zeros(n_sym * n_fft * int(mod_order), dtype=np.uint8)
        self._lib.aura_phy5g_ofdm_demod(
            n_sym, n_fft, cp_len, int(mod_order), re.ctypes.data, im.ctypes.data,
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
        return self._record_ctrl("phy5g_mcs_select", int(self._ctrl.aura_ctrl_phy5g_mcs_select(float(snr_db))), snr_db=snr_db)

    def ctrl_net_rss_queue(self, rss_hash: int, n_queues: int) -> int:
        return self._record_ctrl("net_rss_queue", int(self._ctrl.aura_ctrl_net_rss_queue(int(rss_hash & 0x7FFFFFFF), int(n_queues))), n_queues=n_queues)

    def ctrl_route_ecmp_select(self, flow_hash: int, n_paths: int) -> int:
        return self._record_ctrl("route_ecmp_select", int(self._ctrl.aura_ctrl_route_ecmp_select(int(flow_hash & 0x7FFFFFFF), int(n_paths))), n_paths=n_paths)

    def net_dispatch_rss_auto(self, pkts, n_queues: int = 8):
        """Parses IPv4 packets in libaura.so and assigns RSS RX queues via init.ae."""
        metas = self.net_parse_ipv4_batch(pkts)
        if self._ctrl is not None:
            queues = [self.ctrl_net_rss_queue(int(m.rss_hash), int(n_queues)) for m in metas]
        else:
            queues = [int(m.rss_hash) % max(int(n_queues), 1) for m in metas]
        return metas, queues

    def route_ecmp_dispatch_auto(self, route_prefixes, route_lens, route_nexthops, lookup_ips, flow_hashes, n_paths: int = 4):
        """Runs LPM lookup in libaura.so and selects ECMP path indices via init.ae."""
        nhs = self.route_lpm_ipv4_batch(route_prefixes, route_lens, route_nexthops, lookup_ips)
        if self._ctrl is not None:
            ecmp = [self.ctrl_route_ecmp_select(int(h), int(n_paths)) for h in flow_hashes]
        else:
            ecmp = [int(h) % max(int(n_paths), 1) for h in flow_hashes]
        return nhs, ecmp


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
        if self._ctrl is not None:
            self.ctrl_rob_icp_converged(rmse.value, rmse.value, tol, it.value, max_iter)
        return R, t, rmse.value, it.value

    def rob_ekf_fuse_2d(self, dt, init_state, imu_accel, imu_yawrate,
                        gps_xy=None, gps_valid=None, q_accel=0.2, q_yawrate=0.01, r_gps=2.0,
                        chi2_gate: float | None = None):
        import numpy as np
        s0 = np.ascontiguousarray(init_state, dtype=np.float64)
        ia = np.ascontiguousarray(imu_accel, dtype=np.float64)
        iw = np.ascontiguousarray(imu_yawrate, dtype=np.float64)
        gxy = np.ascontiguousarray(gps_xy, dtype=np.float64) if gps_xy is not None else None
        gv = np.ascontiguousarray(gps_valid, dtype=np.uint8).copy() if gps_valid is not None else None
        if chi2_gate is not None and gxy is not None and gv is not None and self._ctrl is not None:
            dr = self.rob_ekf_fuse_2d(dt, s0, ia, iw, gps_xy=None, gps_valid=None, q_accel=q_accel, q_yawrate=q_yawrate, r_gps=r_gps)
            inv_r = 1.0 / max(float(r_gps), 1e-6)
            for k in range(len(gv)):
                if gv[k]:
                    dx = float(gxy[k, 0] - dr[k, 0])
                    dy = float(gxy[k, 1] - dr[k, 1])
                    innov_sq = (dx * dx + dy * dy) * inv_r
                    if not self.ctrl_rob_ekf_mahalanobis_gate(innov_sq, float(chi2_gate)):
                        gv[k] = 0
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
        return self._record_ctrl("rob_icp_converged", bool(self._ctrl.aura_ctrl_rob_icp_converged(float(prev_rmse), float(cur_rmse), float(tol), int(it), int(max_iter))), cur_rmse=cur_rmse, it=it)

    def ctrl_rob_ekf_mahalanobis_gate(self, innov_sq: float, chi2_thresh: float = 9.21) -> bool:
        return self._record_ctrl("rob_ekf_mahalanobis_gate", bool(self._ctrl.aura_ctrl_rob_ekf_mahalanobis_gate(float(innov_sq), float(chi2_thresh))), innov_sq=innov_sq)

    def ctrl_rob_plan_safety_speed(self, min_obs_dist: float, max_speed: float, stop_dist: float = 0.5) -> float:
        return self._record_ctrl("rob_plan_safety_speed", float(self._ctrl.aura_ctrl_rob_plan_safety_speed(float(min_obs_dist), float(max_speed), float(stop_dist))), min_obs_dist=min_obs_dist, max_speed=max_speed)

    def rob_plan_velocity_auto(self, occ_grid, sx: int, sy: int, gx: int, gy: int,
                               min_obs_dist: float, max_speed: float = 5.0, stop_dist: float = 0.5):
        """Plans 2D A* path in libaura.so and governs safe speed via init.ae."""
        path, cost = self.rob_astar_2d(occ_grid, sx, sy, gx, gy)
        speed = self.ctrl_rob_plan_safety_speed(min_obs_dist, max_speed, stop_dist) if self._ctrl is not None else max_speed
        return path, cost, speed


    # -------- v1.5 Pro Cross-Cutting Wrappers --------

    def opt_lbfgs(self, x0, fg_fn, m_history: int = 10, max_iter: int = 200, grad_tol: float = 1e-8):
        import numpy as np
        x = np.ascontiguousarray(x0, dtype=np.float64).copy()
        n = len(x)

        last_gnorm = [0.0]

        @AURA_OPT_FG_CB
        def _cb(dim, x_ptr, g_ptr, _ud):
            x_np = np.ctypeslib.as_array(x_ptr, shape=(dim,))
            fval, g_np = fg_fn(x_np)
            g_arr = np.ctypeslib.as_array(g_ptr, shape=(dim,))
            g_arr[:] = g_np
            last_gnorm[0] = float(np.linalg.norm(g_arr))
            return float(fval)

        fv = ctypes.c_double(0.0)
        it = ctypes.c_int(0)
        self._lib.aura_opt_lbfgs(n, x.ctypes.data, _cb, None, int(m_history), int(max_iter), float(grad_tol), ctypes.byref(fv), ctypes.byref(it))
        if self._ctrl is not None:
            self.ctrl_opt_lbfgs_converged(last_gnorm[0], grad_tol, it.value, max_iter)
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

    def rob_rrt_star_2d(self, occ_grid, sx, sy, gx, gy, step_size=None, rewire_radius=None, max_iters=1500, seed=42):
        import math
        import numpy as np
        occ = np.ascontiguousarray(occ_grid, dtype=np.uint8)
        h, w = occ.shape
        if step_size is None:
            diag = math.hypot(float(w), float(h))
            step_size = self.ctrl_rob_rrt_step(diag) if self._ctrl is not None else 4.0
        if rewire_radius is None:
            rewire_radius = float(step_size) * 2.5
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
        return self._record_ctrl("opt_lbfgs_converged", bool(self._ctrl.aura_ctrl_opt_lbfgs_converged(float(grad_norm), float(tol), int(it), int(max_iter))), grad_norm=grad_norm, it=it)

    def ctrl_rob_rrt_step(self, map_diag: float) -> float:
        return self._record_ctrl("rob_rrt_step", float(self._ctrl.aura_ctrl_rob_rrt_step(float(map_diag))), map_diag=map_diag)


    # -------- v1.6.0 Ultra Cross-Domain Wrappers (init.ae Auto-Orchestrated) --------

    def ctrl_qp_admm_rho(self, trace_p: float, n: int) -> float:
        return self._record_ctrl("qp_admm_rho", float(self._ctrl.aura_ctrl_qp_admm_rho(float(trace_p), int(n))), trace_p=trace_p, n=n)

    def ctrl_vec_pq_subspaces(self, dim: int, target_compression: float = 16.0) -> int:
        return self._record_ctrl("vec_pq_subspaces", int(self._ctrl.aura_ctrl_vec_pq_subspaces(int(dim), float(target_compression))), dim=dim, target_compression=target_compression)

    def ctrl_fin_iv_init_guess(self, spot: float, strike: float, t: float, price: float) -> float:
        return self._record_ctrl("fin_iv_init_guess", float(self._ctrl.aura_ctrl_fin_iv_init_guess(float(spot), float(strike), float(t), float(price))), spot=spot, t=t)

    def ctrl_vid_of_pyramid_levels(self, width: int, height: int, max_disp: float = 8.0) -> int:
        return self._record_ctrl("vid_of_pyramid_levels", int(self._ctrl.aura_ctrl_vid_of_pyramid_levels(int(width), int(height), float(max_disp))), width=width, height=height, max_disp=max_disp)

    def ctrl_phy5g_pilot_spacing(self, delay_spread_ns: float = 300.0, subc_spacing_khz: float = 30.0) -> int:
        return self._record_ctrl("phy5g_pilot_spacing", int(self._ctrl.aura_ctrl_phy5g_pilot_spacing(float(delay_spread_ns), float(subc_spacing_khz))), delay_spread_ns=delay_spread_ns)

    def ctrl_rob_mpc_horizon(self, speed: float, dt: float, lookahead_m: float = 4.0) -> int:
        return self._record_ctrl("rob_mpc_horizon", int(self._ctrl.aura_ctrl_rob_mpc_horizon(float(speed), float(dt), float(lookahead_m))), speed=speed, dt=dt, lookahead_m=lookahead_m)

    def opt_qp_admm(self, P, q, lb=None, ub=None, use_sum_eq: bool = False, eq_sum: float = 1.0,
                    rho: float | None = None, max_iter: int = 2000, tol: float = 1e-8):
        import numpy as np
        Pm = np.ascontiguousarray(P, dtype=np.float64)
        qv = np.ascontiguousarray(q, dtype=np.float64)
        n = len(qv)
        lb_a = np.ascontiguousarray(lb, dtype=np.float64) if lb is not None else None
        ub_a = np.ascontiguousarray(ub, dtype=np.float64) if ub is not None else None
        if rho is None:
            tr = float(np.trace(Pm))
            rho = self.ctrl_qp_admm_rho(tr, n) if self._ctrl is not None else max(0.01, tr / max(n, 1))
        out_x = np.zeros(n, dtype=np.float64)
        obj = ctypes.c_double(0.0)
        it = ctypes.c_int(0)
        rc = self._lib.aura_opt_qp_admm(
            n, Pm.ctypes.data, qv.ctypes.data,
            lb_a.ctypes.data if lb_a is not None else None,
            ub_a.ctypes.data if ub_a is not None else None,
            1 if use_sum_eq else 0, float(eq_sum), float(rho), int(max_iter), float(tol),
            out_x.ctypes.data, ctypes.byref(obj), ctypes.byref(it),
        )
        if rc != 0:
            raise RuntimeError(f"aura_opt_qp_admm failed with code {rc}")
        return out_x, obj.value, it.value

    def sci_interp_cubic_spline(self, x, y, xq, return_deriv: bool = False):
        import numpy as np
        xa = np.ascontiguousarray(x, dtype=np.float64)
        ya = np.ascontiguousarray(y, dtype=np.float64)
        xqa = np.ascontiguousarray(xq, dtype=np.float64)
        oy = np.zeros(len(xqa), dtype=np.float64)
        ody = np.zeros(len(xqa), dtype=np.float64) if return_deriv else None
        rc = self._lib.aura_sci_interp_cubic_spline(
            len(xa), xa.ctypes.data, ya.ctypes.data,
            len(xqa), xqa.ctypes.data, oy.ctypes.data,
            ody.ctypes.data if ody is not None else None,
        )
        if rc != 0:
            raise RuntimeError(f"aura_sci_interp_cubic_spline failed with code {rc}")
        return (oy, ody) if return_deriv else oy

    def fin_implied_vol_batch(self, spot, strike, r, q, T, mkt_price, is_call,
                              init_guess: float | None = None, tol: float = 1e-10, max_iter: int = 60):
        import numpy as np
        s = np.ascontiguousarray(spot, dtype=np.float64)
        k = np.ascontiguousarray(strike, dtype=np.float64)
        rv = np.ascontiguousarray(r, dtype=np.float64)
        qv = np.ascontiguousarray(q, dtype=np.float64)
        tv = np.ascontiguousarray(T, dtype=np.float64)
        mp = np.ascontiguousarray(mkt_price, dtype=np.float64)
        ic = np.ascontiguousarray(is_call, dtype=np.int32)
        if init_guess is None:
            if self._ctrl is not None and len(s) > 0:
                init_guess = self.ctrl_fin_iv_init_guess(float(s[0]), float(k[0]), float(tv[0]), float(mp[0]))
            else:
                init_guess = 0.0
        out = np.zeros(len(s), dtype=np.float64)
        self._lib.aura_fin_implied_vol_batch(
            len(s), s.ctypes.data, k.ctypes.data, rv.ctypes.data, qv.ctypes.data,
            tv.ctypes.data, mp.ctypes.data, ic.ctypes.data,
            float(init_guess), float(tol), int(max_iter), out.ctypes.data,
        )
        return out

    def fin_markowitz_frontier(self, mu, cov, risk_aversions, w_min: float = 0.0, w_max: float = 1.0, rf: float = 0.02):
        import numpy as np
        mua = np.ascontiguousarray(mu, dtype=np.float64)
        cova = np.ascontiguousarray(cov, dtype=np.float64)
        ra = np.ascontiguousarray(risk_aversions, dtype=np.float64)
        na = len(mua)
        np_ = len(ra)
        if self._ctrl is not None:
            self.ctrl_qp_admm_rho(float(np.trace(cova)), na)
        w = np.zeros((np_, na), dtype=np.float64)
        ret = np.zeros(np_, dtype=np.float64)
        vol = np.zeros(np_, dtype=np.float64)
        shp = np.zeros(np_, dtype=np.float64)
        self._lib.aura_fin_markowitz_frontier(
            na, mua.ctypes.data, cova.ctypes.data, np_, ra.ctypes.data,
            float(w_min), float(w_max), float(rf),
            w.ctypes.data, ret.ctypes.data, vol.ctypes.data, shp.ctypes.data,
        )
        return w, ret, vol, shp

    def vec_pq_build_search(self, db, queries, k: int = 10, n_sub: int | None = None,
                            ks: int = 64, kmeans_iters: int = 12, target_compression: float = 16.0):
        import numpy as np
        dba = np.ascontiguousarray(db, dtype=np.float32)
        qa = np.ascontiguousarray(queries, dtype=np.float32)
        n_db, dim = dba.shape
        if n_sub is None:
            n_sub = self.ctrl_vec_pq_subspaces(dim, target_compression) if self._ctrl is not None else max(1, dim // 4)
        ids = np.zeros((len(qa), k), dtype=np.int32)
        dists = np.zeros((len(qa), k), dtype=np.float32)
        rc = self._lib.aura_vec_pq_build_search_f32(
            n_db, len(qa), dim, int(k), int(n_sub), int(ks), int(kmeans_iters),
            dba.ctypes.data, qa.ctypes.data, ids.ctypes.data, dists.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"aura_vec_pq_build_search_f32 failed with code {rc}")
        return ids, dists

    def zk_kzg_commit_bn254(self, srs_x, srs_y, coeffs, window_bits: int = 0):
        import numpy as np
        sx = np.ascontiguousarray(srs_x, dtype=np.uint64)
        sy = np.ascontiguousarray(srs_y, dtype=np.uint64)
        cf = np.ascontiguousarray(coeffs, dtype=np.uint64)
        if int(window_bits) <= 0 and self._ctrl is not None:
            window_bits = self.ctrl_zk_msm_window_bits(len(cf))
        ox = np.zeros(4, dtype=np.uint64)
        oy = np.zeros(4, dtype=np.uint64)
        is_inf = ctypes.c_int(0)
        self._lib.aura_zk_kzg_commit_bn254(
            len(cf), sx.ctypes.data, sy.ctypes.data, cf.ctypes.data,
            int(window_bits), ox.ctypes.data, oy.ctypes.data, ctypes.byref(is_inf),
        )
        return ox, oy, bool(is_inf.value)

    def zk_kzg_open_bn254(self, srs_x, srs_y, coeffs, z_point, window_bits: int = 0):
        import numpy as np
        sx = np.ascontiguousarray(srs_x, dtype=np.uint64)
        sy = np.ascontiguousarray(srs_y, dtype=np.uint64)
        cf = np.ascontiguousarray(coeffs, dtype=np.uint64)
        zp = np.ascontiguousarray(z_point, dtype=np.uint64)
        if int(window_bits) <= 0 and self._ctrl is not None:
            window_bits = self.ctrl_zk_msm_window_bits(max(1, len(cf) - 1))
        ev = np.zeros(4, dtype=np.uint64)
        px = np.zeros(4, dtype=np.uint64)
        py = np.zeros(4, dtype=np.uint64)
        pinf = ctypes.c_int(0)
        self._lib.aura_zk_kzg_open_bn254(
            len(cf), sx.ctypes.data, sy.ctypes.data, cf.ctypes.data, zp.ctypes.data,
            int(window_bits), ev.ctypes.data, px.ctypes.data, py.ctypes.data, ctypes.byref(pinf),
        )
        return ev, px, py, bool(pinf.value)

    def crypto_blake3_batch(self, msgs):
        import numpy as np
        n = len(msgs)
        b_list = [m.encode("utf-8") if isinstance(m, str) else m for m in msgs]
        ptrs = (ctypes.c_char_p * n)(*b_list)
        lens = np.array([len(b) for b in b_list], dtype=np.int32)
        out = np.zeros((n, 32), dtype=np.uint8)
        self._lib.aura_crypto_blake3_batch(n, ptrs, lens.ctypes.data, out.ctypes.data)
        return out

    def vid_optical_flow_lk(self, img0_gray, img1_gray, n_levels: int | None = None,
                            win_r: int = 3, n_iters: int = 6, max_disp: float = 8.0):
        import numpy as np
        i0 = np.ascontiguousarray(img0_gray, dtype=np.float32)
        i1 = np.ascontiguousarray(img1_gray, dtype=np.float32)
        h, w = i0.shape
        if n_levels is None:
            n_levels = self.ctrl_vid_of_pyramid_levels(w, h, float(max_disp)) if self._ctrl is not None else 3
        u = np.zeros((h, w), dtype=np.float32)
        v = np.zeros((h, w), dtype=np.float32)
        self._lib.aura_vid_optical_flow_lk(w, h, i0.ctypes.data, i1.ctypes.data, int(n_levels), int(win_r), int(n_iters), u.ctypes.data, v.ctypes.data)
        return u, v

    def phy5g_channel_est_ls_mmse(self, rx_grid, pilot_tx, pilot_step: int | None = None,
                                  noise_var: float = 1e-2, corr_len: float = 0.0,
                                  delay_spread_ns: float = 300.0, subc_spacing_khz: float = 30.0):
        import numpy as np
        rx = np.ascontiguousarray(rx_grid, dtype=np.complex128)
        pt = np.ascontiguousarray(pilot_tx, dtype=np.complex128)
        n_sym, n_sc = rx.shape
        if pilot_step is None:
            pilot_step = self.ctrl_phy5g_pilot_spacing(delay_spread_ns, subc_spacing_khz) if self._ctrl is not None else 4
        rx_r = np.ascontiguousarray(rx.real, dtype=np.float64)
        rx_i = np.ascontiguousarray(rx.imag, dtype=np.float64)
        pt_r = np.ascontiguousarray(pt.real, dtype=np.float64)
        pt_i = np.ascontiguousarray(pt.imag, dtype=np.float64)
        hr = np.zeros((n_sym, n_sc), dtype=np.float64)
        hi = np.zeros((n_sym, n_sc), dtype=np.float64)
        er = np.zeros((n_sym, n_sc), dtype=np.float64)
        ei = np.zeros((n_sym, n_sc), dtype=np.float64)
        self._lib.aura_phy5g_channel_est_ls_mmse(
            n_sym, n_sc, int(pilot_step),
            rx_r.ctypes.data, rx_i.ctypes.data, pt_r.ctypes.data, pt_i.ctypes.data,
            float(noise_var), float(corr_len),
            hr.ctypes.data, hi.ctypes.data, er.ctypes.data, ei.ctypes.data,
        )
        return hr + 1j * hi, er + 1j * ei

    def rob_mpc_2d_track(self, cur_state, ref_xyth, ref_vw, dt: float = 0.1,
                         horizon: int | None = None, lookahead_m: float = 4.0,
                         q_pos: float = 10.0, q_theta: float = 2.0, r_v: float = 0.1, r_w: float = 0.1,
                         v_min: float = -1.0, v_max: float = 5.0, w_min: float = -2.0, w_max: float = 2.0):
        import numpy as np
        cs = np.ascontiguousarray(cur_state, dtype=np.float64)
        rxy = np.ascontiguousarray(ref_xyth, dtype=np.float64)
        rvw = np.ascontiguousarray(ref_vw, dtype=np.float64)
        if horizon is None:
            spd = float(np.mean(np.abs(rvw[:, 0]))) if len(rvw) > 0 else 1.0
            h_plan = self.ctrl_rob_mpc_horizon(spd, dt, lookahead_m) if self._ctrl is not None else 10
            horizon = min(len(rxy), h_plan)
        ov = np.zeros(horizon, dtype=np.float64)
        ow = np.zeros(horizon, dtype=np.float64)
        self._lib.aura_rob_mpc_2d_track(
            cs.ctypes.data, int(horizon), rxy.ctypes.data, rvw.ctypes.data, float(dt),
            float(q_pos), float(q_theta), float(r_v), float(r_w),
            float(v_min), float(v_max), float(w_min), float(w_max),
            ov.ctypes.data, ow.ctypes.data,
        )
        return ov, ow


    # -------- v1.7.0 Apex Cross-Domain Wrappers (init.ae Auto-Orchestrated) --------

    def ctrl_llm_flash_tile_size(self, seq_len: int, head_dim: int) -> int:
        return self._record_ctrl("llm_flash_tile_size", int(self._ctrl.aura_ctrl_llm_flash_tile_size(int(seq_len), int(head_dim))), seq_len=seq_len, head_dim=head_dim)

    def ctrl_fin_sabr_atm_eps(self, forward: float) -> float:
        return self._record_ctrl("fin_sabr_atm_eps", float(self._ctrl.aura_ctrl_fin_sabr_atm_eps(float(forward))), forward=forward)

    def ctrl_vid_canny_thresholds(self, grad_mean: float, grad_std: float) -> float:
        return self._record_ctrl("vid_canny_thresholds", float(self._ctrl.aura_ctrl_vid_canny_thresholds(float(grad_mean), float(grad_std))), grad_mean=grad_mean, grad_std=grad_std)

    def ctrl_net_qos_color(self, tokens_c: float, tokens_p: float, pkt_bytes: int) -> int:
        return self._record_ctrl("net_qos_color", int(self._ctrl.aura_ctrl_net_qos_color(float(tokens_c), float(tokens_p), int(pkt_bytes))), pkt_bytes=pkt_bytes)

    def ctrl_rob_ukf_kappa(self, state_dim: int = 4) -> float:
        return self._record_ctrl("rob_ukf_kappa", float(self._ctrl.aura_ctrl_rob_ukf_kappa(int(state_dim))), state_dim=state_dim)

    def ctrl_zk_poseidon_rounds(self, security_bits: int = 128) -> int:
        return self._record_ctrl("zk_poseidon_rounds", int(self._ctrl.aura_ctrl_zk_poseidon_rounds(int(security_bits))), security_bits=security_bits)

    def llm_flash_attn(self, Q, K, V, is_causal: bool = True, scale: float = 0.0, tile_size: int | None = None):
        import numpy as np
        Qa = np.ascontiguousarray(Q, dtype=np.float32)
        Ka = np.ascontiguousarray(K, dtype=np.float32)
        Va = np.ascontiguousarray(V, dtype=np.float32)
        B, H, Sq, D = Qa.shape
        _, H_kv, Skv, _ = Ka.shape
        if tile_size is None:
            tile_size = self.ctrl_llm_flash_tile_size(max(Sq, Skv), D) if self._ctrl is not None else 32
        out = np.zeros_like(Qa)
        rc = self._lib.aura_llm_flash_attn_f32(
            B, H, H_kv, Sq, Skv, D, Qa.ctypes.data, Ka.ctypes.data, Va.ctypes.data,
            1 if is_causal else 0, float(scale), int(tile_size), out.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"aura_llm_flash_attn_f32 failed with code {rc}")
        return out

    def llm_rope_apply(self, X, pos_offset: int = 0, theta_base: float = 10000.0, pos_scale: float = 1.0):
        import numpy as np
        Xa = np.ascontiguousarray(X, dtype=np.float32).copy()
        B, S, H, D = Xa.shape
        self._lib.aura_llm_rope_apply_f32(B, S, H, D, int(pos_offset), float(theta_base), float(pos_scale), Xa.ctypes.data)
        return Xa

    def sci_pca_svd(self, X, n_components: int):
        import numpy as np
        Xa = np.ascontiguousarray(X, dtype=np.float64)
        n, d = Xa.shape
        k = min(int(n_components), n, d)
        mean = np.zeros(d, dtype=np.float64)
        comps = np.zeros((k, d), dtype=np.float64)
        evr = np.zeros(k, dtype=np.float64)
        proj = np.zeros((n, k), dtype=np.float64)
        rc = self._lib.aura_sci_pca_svd_f64(n, d, k, Xa.ctypes.data, mean.ctypes.data, comps.ctypes.data, evr.ctypes.data, proj.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"aura_sci_pca_svd_f64 failed with code {rc}")
        return mean, comps, evr, proj

    def fin_sabr_vol_batch(self, F, K, T, alpha: float, beta: float, rho: float, nu: float, atm_eps: float | None = None):
        import numpy as np
        Fa = np.ascontiguousarray(F, dtype=np.float64)
        Ka = np.ascontiguousarray(K, dtype=np.float64)
        Ta = np.ascontiguousarray(T, dtype=np.float64)
        if atm_eps is None:
            atm_eps = self.ctrl_fin_sabr_atm_eps(float(Fa[0]) if len(Fa) > 0 else 1.0) if self._ctrl is not None else 1e-7
        out = np.zeros(len(Fa), dtype=np.float64)
        self._lib.aura_fin_sabr_vol_batch(
            len(Fa), Fa.ctypes.data, Ka.ctypes.data, Ta.ctypes.data,
            float(alpha), float(beta), float(rho), float(nu), float(atm_eps), out.ctypes.data,
        )
        return out

    def fin_bond_ytm_batch(self, face, coupon_rate, freq, n_periods, mkt_price):
        import numpy as np
        fa = np.ascontiguousarray(face, dtype=np.float64)
        cr = np.ascontiguousarray(coupon_rate, dtype=np.float64)
        fr = np.ascontiguousarray(freq, dtype=np.int32)
        np_ = np.ascontiguousarray(n_periods, dtype=np.int32)
        mp = np.ascontiguousarray(mkt_price, dtype=np.float64)
        n = len(fa)
        ytm = np.zeros(n, dtype=np.float64)
        mdur = np.zeros(n, dtype=np.float64)
        conv = np.zeros(n, dtype=np.float64)
        self._lib.aura_fin_bond_ytm_batch(n, fa.ctypes.data, cr.ctypes.data, fr.ctypes.data, np_.ctypes.data, mp.ctypes.data, ytm.ctypes.data, mdur.ctypes.data, conv.ctypes.data)
        return ytm, mdur, conv

    def graph_betweenness_brandes(self, n_nodes: int, indptr, indices, normalized: bool = True, directed: bool = False):
        import numpy as np
        ip = np.ascontiguousarray(indptr, dtype=np.int32)
        ix = np.ascontiguousarray(indices, dtype=np.int32)
        bc = np.zeros(n_nodes, dtype=np.float64)
        self._lib.aura_graph_betweenness_brandes(int(n_nodes), ip.ctypes.data, ix.ctypes.data, 1 if normalized else 0, 1 if directed else 0, bc.ctypes.data)
        return bc

    def zk_poseidon_hash_goldilocks(self, left_in, right_in, partial_rounds: int | None = None, security_bits: int = 128):
        import numpy as np
        la = np.ascontiguousarray(left_in, dtype=np.uint64)
        ra = np.ascontiguousarray(right_in, dtype=np.uint64)
        if partial_rounds is None:
            partial_rounds = self.ctrl_zk_poseidon_rounds(security_bits) if self._ctrl is not None else 22
        out = np.zeros((len(la), 4), dtype=np.uint64)
        self._lib.aura_zk_poseidon_hash_goldilocks(len(la), la.ctypes.data, ra.ctypes.data, int(partial_rounds), out.ctypes.data)
        return out

    def crypto_hmac_sha256_batch(self, key, msgs):
        import numpy as np
        kb = key.encode("utf-8") if isinstance(key, str) else bytes(key)
        n = len(msgs)
        b_list = [m.encode("utf-8") if isinstance(m, str) else bytes(m) for m in msgs]
        ptrs = (ctypes.c_char_p * n)(*b_list)
        lens = np.array([len(b) for b in b_list], dtype=np.int32)
        out = np.zeros((n, 32), dtype=np.uint8)
        self._lib.aura_crypto_hmac_sha256_batch(n, kb, len(kb), ptrs, lens.ctypes.data, out.ctypes.data)
        return out

    def vid_canny_edges(self, img_gray, low_thresh: float | None = None, high_thresh: float | None = None):
        import numpy as np
        arr = np.ascontiguousarray(img_gray, dtype=np.float32)
        h, w = arr.shape
        if high_thresh is None:
            gx = np.abs(np.diff(arr, axis=1))
            gy = np.abs(np.diff(arr, axis=0))
            gm = float(np.mean(gx) + np.mean(gy))
            gs = float(np.std(gx) + np.std(gy))
            high_thresh = self.ctrl_vid_canny_thresholds(gm, gs) if self._ctrl is not None else max(0.1, gm + 1.5 * gs)
        if low_thresh is None:
            low_thresh = float(high_thresh) * 0.4
        out = np.zeros((h, w), dtype=np.uint8)
        self._lib.aura_vid_canny_edges_2d(w, h, arr.ctypes.data, float(low_thresh), float(high_thresh), out.ctypes.data)
        return out

    def net_token_bucket_police(self, timestamps_sec, pkt_bytes, cir_bps: float, cbs_bytes: float, pir_bps: float, pbs_bytes: float):
        import numpy as np
        ts = np.ascontiguousarray(timestamps_sec, dtype=np.float64)
        pb = np.ascontiguousarray(pkt_bytes, dtype=np.int32)
        if self._ctrl is not None and len(pb) > 0:
            self.ctrl_net_qos_color(cbs_bytes, pbs_bytes, int(pb[0]))
        out = np.zeros(len(ts), dtype=np.uint8)
        self._lib.aura_net_token_bucket_police(len(ts), ts.ctypes.data, pb.ctypes.data, float(cir_bps), float(cbs_bytes), float(pir_bps), float(pbs_bytes), out.ctypes.data)
        return out

    def rob_ukf_fuse_2d(self, dt, init_state, imu_accel, imu_yawrate,
                        gps_xy=None, gps_valid=None, q_accel=0.2, q_yawrate=0.01, r_gps=2.0,
                        kappa: float | None = None):
        import numpy as np
        s0 = np.ascontiguousarray(init_state, dtype=np.float64)
        ia = np.ascontiguousarray(imu_accel, dtype=np.float64)
        iw = np.ascontiguousarray(imu_yawrate, dtype=np.float64)
        gxy = np.ascontiguousarray(gps_xy, dtype=np.float64) if gps_xy is not None else None
        gv = np.ascontiguousarray(gps_valid, dtype=np.uint8) if gps_valid is not None else None
        if kappa is None:
            kappa = self.ctrl_rob_ukf_kappa(4) if self._ctrl is not None else 0.0
        out = np.zeros((len(ia), 4), dtype=np.float64)
        self._lib.aura_rob_ukf_fuse_2d(
            len(ia), float(dt), s0.ctypes.data, ia.ctypes.data, iw.ctypes.data,
            gxy.ctypes.data if gxy is not None else None,
            gv.ctypes.data if gv is not None else None,
            float(q_accel), float(q_yawrate), float(r_gps), float(kappa), out.ctypes.data,
        )
        return out


    # -------- v1.8.0 Zenith Cross-Domain Wrappers (init.ae Auto-Orchestrated) --------

    def ctrl_llm_moe_capacity(self, n_tokens: int, top_k: int, n_experts: int, capacity_factor: float = 1.25) -> int:
        return self._record_ctrl("llm_moe_capacity", int(self._ctrl.aura_ctrl_llm_moe_capacity(int(n_tokens), int(top_k), int(n_experts), float(capacity_factor))), n_tokens=n_tokens, top_k=top_k, n_experts=n_experts)

    def ctrl_pde_mg_cycles(self, grid_n: int, tol: float = 1e-8) -> int:
        return self._record_ctrl("pde_mg_cycles", int(self._ctrl.aura_ctrl_pde_mg_cycles(int(grid_n), float(tol))), grid_n=grid_n, tol=tol)

    def ctrl_fin_bl_tau(self, n_obs: int = 60) -> float:
        return self._record_ctrl("fin_bl_tau", float(self._ctrl.aura_ctrl_fin_bl_tau(int(n_obs))), n_obs=n_obs)

    def ctrl_vid_ransac_iters(self, outlier_ratio: float = 0.30, min_samples: int = 4) -> int:
        return self._record_ctrl("vid_ransac_iters", int(self._ctrl.aura_ctrl_vid_ransac_iters(float(outlier_ratio), int(min_samples))), outlier_ratio=outlier_ratio)

    def ctrl_phy5g_polar_rate_k(self, n_code: int, snr_db: float = 4.0) -> int:
        return self._record_ctrl("phy5g_polar_rate_k", int(self._ctrl.aura_ctrl_phy5g_polar_rate_k(int(n_code), float(snr_db))), n_code=n_code, snr_db=snr_db)

    def ctrl_rob_dwa_sim_time(self, cur_speed: float, min_obs_dist: float) -> float:
        return self._record_ctrl("rob_dwa_sim_time", float(self._ctrl.aura_ctrl_rob_dwa_sim_time(float(cur_speed), float(min_obs_dist))), cur_speed=cur_speed, min_obs_dist=min_obs_dist)

    def llm_moe_topk_dispatch(self, x, router_w, w_gate, w_up, w_down, top_k: int = 2, capacity_factor: float = 1.25):
        import numpy as np
        xa = np.ascontiguousarray(x, dtype=np.float32)
        rw = np.ascontiguousarray(router_w, dtype=np.float32)
        wg = np.ascontiguousarray(w_gate, dtype=np.float32)
        wu = np.ascontiguousarray(w_up, dtype=np.float32)
        wd = np.ascontiguousarray(w_down, dtype=np.float32)
        n_tok, d_model = xa.shape
        n_exp, d_inter, _ = wg.shape
        cap = self.ctrl_llm_moe_capacity(n_tok, top_k, n_exp, capacity_factor) if self._ctrl is not None else n_tok
        out = np.zeros_like(xa)
        cnts = np.zeros(n_exp, dtype=np.int32)
        rc = self._lib.aura_llm_moe_topk_dispatch_f32(
            n_tok, d_model, d_inter, n_exp, int(top_k),
            xa.ctypes.data, rw.ctypes.data, wg.ctypes.data, wu.ctypes.data, wd.ctypes.data,
            out.ctypes.data, cnts.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"aura_llm_moe_topk_dispatch_f32 failed with code {rc}")
        return out, cnts, cap

    def llm_paged_attn_decode(self, q, k_cache, v_cache, block_tables, context_lens, scale: float = 0.0):
        import numpy as np
        qa = np.ascontiguousarray(q, dtype=np.float32)
        kc = np.ascontiguousarray(k_cache, dtype=np.float32)
        vc = np.ascontiguousarray(v_cache, dtype=np.float32)
        bt = np.ascontiguousarray(block_tables, dtype=np.int32)
        cl = np.ascontiguousarray(context_lens, dtype=np.int32)
        B, H, D = qa.shape
        _, blk_sz, H_kv, _ = kc.shape
        max_blks = bt.shape[1]
        if self._ctrl is not None and len(cl) > 0:
            self.ctrl_llm_flash_tile_size(int(np.max(cl)), D)
        out = np.zeros_like(qa)
        rc = self._lib.aura_llm_paged_attn_decode_f32(
            B, H, H_kv, D, blk_sz, max_blks,
            qa.ctypes.data, kc.ctypes.data, vc.ctypes.data,
            bt.ctypes.data, cl.ctypes.data, float(scale), out.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"aura_llm_paged_attn_decode_f32 failed with code {rc}")
        return out

    def sci_kmeans_pp(self, data, k: int, max_iter: int = 100, seed: int = 42):
        import numpy as np
        da = np.ascontiguousarray(data, dtype=np.float64)
        n, dim = da.shape
        cent = np.zeros((k, dim), dtype=np.float64)
        lbl = np.zeros(n, dtype=np.int32)
        iner = ctypes.c_double(0.0)
        rc = self._lib.aura_sci_kmeans_pp_f64(n, dim, int(k), int(max_iter), int(seed), da.ctypes.data, cent.ctypes.data, lbl.ctypes.data, ctypes.byref(iner))
        if rc != 0:
            raise RuntimeError(f"aura_sci_kmeans_pp_f64 failed with code {rc}")
        return cent, lbl, iner.value

    def pde_multigrid_poisson2d(self, rhs, domain_len: float = 1.0, n_vcycles: int | None = None,
                                tol: float = 1e-9, pre_sweeps: int = 3, post_sweeps: int = 3, u0=None):
        import numpy as np
        fa = np.ascontiguousarray(rhs, dtype=np.float64)
        n, n2 = fa.shape
        assert n == n2, "Poisson 2D grid must be square (2^k + 1)"
        if n_vcycles is None:
            n_vcycles = self.ctrl_pde_mg_cycles(n, tol) if self._ctrl is not None else 10
        u = np.zeros_like(fa) if u0 is None else np.ascontiguousarray(u0, dtype=np.float64).copy()
        rn = ctypes.c_double(0.0)
        rc = self._lib.aura_pde_multigrid_poisson2d_f64(
            n, float(domain_len), fa.ctypes.data, int(n_vcycles), int(pre_sweeps), int(post_sweeps),
            u.ctypes.data, ctypes.byref(rn),
        )
        if rc != 0:
            raise RuntimeError(f"aura_pde_multigrid_poisson2d_f64 failed with code {rc}")
        return u, rn.value

    def fin_american_crr_greeks(self, S0: float, K: float, r: float, q: float, sigma: float, T: float,
                                is_call: bool = False, n_steps: int = 400):
        out = AuraFinGreeks()
        rc = self._lib.aura_fin_american_crr_greeks(
            float(S0), float(K), float(r), float(q), float(sigma), float(T),
            1 if is_call else 0, int(n_steps), ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"aura_fin_american_crr_greeks failed with code {rc}")
        return {k: getattr(out, k) for k, _ in AuraFinGreeks._fields_}

    def fin_black_litterman(self, cov, w_mkt, P_views, Q_views, omega_diag,
                            risk_aversion: float = 2.5, tau: float | None = None, n_obs: int = 40):
        import numpy as np
        cova = np.ascontiguousarray(cov, dtype=np.float64)
        wm = np.ascontiguousarray(w_mkt, dtype=np.float64)
        Pv = np.ascontiguousarray(P_views, dtype=np.float64)
        Qv = np.ascontiguousarray(Q_views, dtype=np.float64)
        om = np.ascontiguousarray(omega_diag, dtype=np.float64)
        if tau is None:
            tau = self.ctrl_fin_bl_tau(n_obs) if self._ctrl is not None else 0.025
        na = len(wm)
        nv = len(Qv)
        pi = np.zeros(na, dtype=np.float64)
        mu_bl = np.zeros(na, dtype=np.float64)
        cov_bl = np.zeros((na, na), dtype=np.float64)
        w_opt = np.zeros(na, dtype=np.float64)
        rc = self._lib.aura_fin_black_litterman(
            na, nv, cova.ctypes.data, wm.ctypes.data, float(risk_aversion), float(tau),
            Pv.ctypes.data, Qv.ctypes.data, om.ctypes.data,
            pi.ctypes.data, mu_bl.ctypes.data, cov_bl.ctypes.data, w_opt.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"aura_fin_black_litterman failed with code {rc}")
        return {"pi": pi, "mu_bl": mu_bl, "cov_bl": cov_bl, "weights": w_opt, "tau": tau}

    def graph_mst_kruskal(self, n_nodes: int, edge_u, edge_v, edge_w):
        import numpy as np
        eu = np.ascontiguousarray(edge_u, dtype=np.int32)
        ev = np.ascontiguousarray(edge_v, dtype=np.int32)
        ew = np.ascontiguousarray(edge_w, dtype=np.float64)
        mst_e = np.zeros(max(1, n_nodes), dtype=np.int32)
        nm = ctypes.c_int(0)
        tw = ctypes.c_double(0.0)
        self._lib.aura_graph_mst_kruskal(int(n_nodes), len(eu), eu.ctypes.data, ev.ctypes.data, ew.ctypes.data, mst_e.ctypes.data, ctypes.byref(nm), ctypes.byref(tw))
        return mst_e[:nm.value].copy(), tw.value

    def zk_fri_fold_goldilocks(self, evals_pos, evals_neg, domain_x, alpha: int):
        import numpy as np
        ep = np.ascontiguousarray(evals_pos, dtype=np.uint64)
        en = np.ascontiguousarray(evals_neg, dtype=np.uint64)
        dx = np.ascontiguousarray(domain_x, dtype=np.uint64)
        out = np.zeros(len(ep), dtype=np.uint64)
        self._lib.aura_zk_fri_fold_goldilocks(len(ep), ep.ctypes.data, en.ctypes.data, dx.ctypes.data, ctypes.c_uint64(int(alpha)), out.ctypes.data)
        return out

    def crypto_chacha20_poly1305_seal(self, key: bytes, nonce: bytes, plaintext: bytes, aad: bytes = b""):
        import numpy as np
        if len(key) != 32 or len(nonce) != 12:
            raise ValueError("key must be 32B and nonce must be 12B")
        ct = np.zeros(len(plaintext), dtype=np.uint8)
        tag = np.zeros(16, dtype=np.uint8)
        rc = self._lib.aura_crypto_chacha20_poly1305_seal(
            key, nonce, aad, len(aad), plaintext, len(plaintext),
            ct.ctypes.data if len(plaintext) > 0 else None, tag.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"aura_crypto_chacha20_poly1305_seal failed with code {rc}")
        return bytes(ct), bytes(tag)

    def crypto_chacha20_poly1305_open(self, key: bytes, nonce: bytes, ciphertext: bytes, tag: bytes, aad: bytes = b""):
        import numpy as np
        if len(key) != 32 or len(nonce) != 12 or len(tag) != 16:
            raise ValueError("key must be 32B, nonce 12B, tag 16B")
        pt = np.zeros(len(ciphertext), dtype=np.uint8)
        rc = self._lib.aura_crypto_chacha20_poly1305_open(
            key, nonce, aad, len(aad), ciphertext, len(ciphertext), tag,
            pt.ctypes.data if len(ciphertext) > 0 else None,
        )
        if rc != 0:
            raise ValueError("ChaCha20-Poly1305 authentication failed!")
        return bytes(pt)

    def vid_homography_ransac(self, src_xy, dst_xy, reproj_thresh: float = 2.0,
                              max_iters: int | None = None, outlier_ratio: float = 0.35, seed: int = 42):
        import numpy as np
        sa = np.ascontiguousarray(src_xy, dtype=np.float64)
        da = np.ascontiguousarray(dst_xy, dtype=np.float64)
        if max_iters is None:
            max_iters = self.ctrl_vid_ransac_iters(outlier_ratio, 4) if self._ctrl is not None else 250
        H = np.zeros((3, 3), dtype=np.float64)
        inl = np.zeros(len(sa), dtype=np.uint8)
        ni = ctypes.c_int(0)
        self._lib.aura_vid_homography_ransac(
            len(sa), sa.ctypes.data, da.ctypes.data, float(reproj_thresh), int(max_iters), int(seed),
            H.ctypes.data, inl.ctypes.data, ctypes.byref(ni),
        )
        return H, inl.astype(bool), ni.value

    def phy5g_polar_encode(self, u_bits):
        import numpy as np
        ua = np.ascontiguousarray(u_bits, dtype=np.uint8)
        cw = np.zeros_like(ua)
        self._lib.aura_phy5g_polar_encode(len(ua), ua.ctypes.data, cw.ctypes.data)
        return cw

    def phy5g_polar_decode_sc(self, rx_llr, frozen_mask):
        import numpy as np
        llr = np.ascontiguousarray(rx_llr, dtype=np.float64)
        fm = np.ascontiguousarray(frozen_mask, dtype=np.uint8)
        u_hat = np.zeros(len(llr), dtype=np.uint8)
        self._lib.aura_phy5g_polar_decode_sc(len(llr), llr.ctypes.data, fm.ctypes.data, u_hat.ctypes.data)
        return u_hat

    def phy5g_polar_plan_frozen_mask(self, N: int, snr_db: float = 4.0):
        import numpy as np
        K = self.ctrl_phy5g_polar_rate_k(N, snr_db) if self._ctrl is not None else N // 2
        # Bhattacharyya / polarization weight approximation: rank bit channels by Hamming weight + bit-reversal weight
        scores = []
        nbits = int(N).bit_length() - 1
        for i in range(N):
            w = sum(((i >> b) & 1) * (2.0 ** (0.25 * b)) for b in range(nbits))
            scores.append((w, i))
        scores.sort(reverse=True)
        info_set = {idx for _, idx in scores[:K]}
        mask = np.array([0 if i in info_set else 1 for i in range(N)], dtype=np.uint8)
        return mask, K

    def rob_dwa_plan_2d(self, state, goal, obs_xy, robot_radius: float = 0.4,
                        v_max: float = 2.0, w_max: float = 1.5, a_v_max: float = 1.5, a_w_max: float = 2.5,
                        dt: float = 0.1, sim_time: float | None = None):
        import numpy as np
        st = np.ascontiguousarray(state, dtype=np.float64)
        gl = np.ascontiguousarray(goal, dtype=np.float64)
        ob = np.ascontiguousarray(obs_xy, dtype=np.float64) if len(obs_xy) > 0 else np.zeros((0, 2), dtype=np.float64)
        if sim_time is None:
            min_d = float(np.min(np.hypot(ob[:, 0] - st[0], ob[:, 1] - st[1]))) if len(ob) > 0 else 10.0
            sim_time = self.ctrl_rob_dwa_sim_time(abs(float(st[3])), min_d) if self._ctrl is not None else 1.5
        bv = ctypes.c_double(0.0)
        bw = ctypes.c_double(0.0)
        self._lib.aura_rob_dwa_plan_2d(
            st.ctypes.data, gl.ctypes.data, len(ob), ob.ctypes.data if len(ob) > 0 else None,
            float(robot_radius), float(v_max), float(w_max), float(a_v_max), float(a_w_max),
            float(dt), float(sim_time), ctypes.byref(bv), ctypes.byref(bw),
        )
        return bv.value, bw.value


    # -------- v1.9.0 Pluggable NPU HAL & init.ae Roofline Offload Wrappers --------

    def ctrl_npu_should_offload(self, flops: float, transfer_bytes: float, npu_tops: float, link_gbps: float) -> bool:
        return self._record_ctrl(
            "npu_should_offload",
            bool(self._ctrl.aura_ctrl_npu_should_offload(float(flops), float(transfer_bytes), float(npu_tops), float(link_gbps))),
            flops=flops, transfer_bytes=transfer_bytes,
        )

    def ctrl_npu_sram_tile_m(self, m: int, k: int, n_tile: int, sram_bytes: int, elem_bytes: int = 2) -> int:
        return self._record_ctrl(
            "npu_sram_tile_m",
            int(self._ctrl.aura_ctrl_npu_sram_tile_m(int(m), int(k), int(n_tile), int(sram_bytes), int(elem_bytes))),
            m=m, k=k, sram_bytes=sram_bytes,
        )

    def ctrl_npu_quant_bits(self, snr_target_db: float = 28.0, is_attention_sink: bool = False) -> int:
        return self._record_ctrl(
            "npu_quant_bits",
            int(self._ctrl.aura_ctrl_npu_quant_bits(float(snr_target_db), 1 if is_attention_sink else 0)),
            snr_target_db=snr_target_db, is_attention_sink=is_attention_sink,
        )

    def npu_load_plugin(self, shared_lib_path: str | Path) -> int:
        idx = int(self._lib.aura_npu_load_plugin(str(Path(shared_lib_path).resolve()).encode("utf-8")))
        if idx < 0:
            raise RuntimeError(f"aura_npu_load_plugin failed with code {idx}")
        return idx

    def npu_count(self) -> int:
        return int(self._lib.aura_npu_count())

    def npu_get_active(self) -> int:
        return int(self._lib.aura_npu_get_active())

    def npu_set_active(self, backend_idx: int) -> None:
        rc = self._lib.aura_npu_set_active(int(backend_idx))
        if rc != 0:
            raise RuntimeError(f"aura_npu_set_active failed with code {rc}")

    def npu_unregister_all(self) -> None:
        self._lib.aura_npu_unregister_all()

    def npu_get_caps(self, backend_idx: int | None = None) -> dict[str, Any] | None:
        if backend_idx is None:
            backend_idx = self.npu_get_active()
        if backend_idx < 0:
            return None
        caps = AuraNpuCaps()
        if self._lib.aura_npu_get_caps(int(backend_idx), ctypes.byref(caps)) != 0:
            return None
        return {
            "vendor_id": int(caps.vendor_id),
            "device_name": caps.device_name.decode("utf-8", errors="replace"),
            "sram_bytes": int(caps.sram_bytes),
            "dram_bytes": int(caps.dram_bytes),
            "int8_tops": float(caps.int8_tops),
            "fp16_tflops": float(caps.fp16_tflops),
            "link_gbps": float(caps.link_gbps),
            "supported_ops": int(caps.supported_ops),
        }

    def _npu_auto_prefer(self, flops: float, tx_bytes: float, use_int8: bool = False) -> bool:
        caps = self.npu_get_caps()
        if caps is None:
            return False
        tops = caps["int8_tops"] if use_int8 else caps["fp16_tflops"]
        if self._ctrl is not None:
            return self.ctrl_npu_should_offload(flops, tx_bytes, max(tops, 1.0), max(caps["link_gbps"], 1.0))
        return flops >= 200000.0

    def npu_matmul_f32(self, A, B, prefer_npu: bool | None = None):
        import numpy as np
        Aa = np.ascontiguousarray(A, dtype=np.float32)
        Ba = np.ascontiguousarray(B, dtype=np.float32)
        M, K = Aa.shape
        K2, N = Ba.shape
        assert K == K2
        if prefer_npu is None:
            flops = 2.0 * M * N * K
            tx = 4.0 * (M * K + K * N + M * N)
            prefer_npu = self._npu_auto_prefer(flops, tx, use_int8=False)
            caps = self.npu_get_caps()
            if prefer_npu and caps is not None and self._ctrl is not None:
                self.ctrl_npu_sram_tile_m(M, K, min(N, 64), min(caps["sram_bytes"], 1 << 24), 4)
        C = np.zeros((M, N), dtype=np.float32)
        used = ctypes.c_int(0)
        self._lib.aura_npu_dispatch_matmul_f32(M, N, K, Aa.ctypes.data, Ba.ctypes.data, C.ctypes.data, 1 if prefer_npu else 0, ctypes.byref(used))
        return C, bool(used.value)

    def npu_matmul_int8(self, A_i8, B_i8, scale_a: float = 1.0, scale_b: float = 1.0, prefer_npu: bool | None = None):
        import numpy as np
        Aa = np.ascontiguousarray(A_i8, dtype=np.int8)
        Ba = np.ascontiguousarray(B_i8, dtype=np.int8)
        M, K = Aa.shape
        K2, N = Ba.shape
        assert K == K2
        if prefer_npu is None:
            flops = 2.0 * M * N * K
            tx = float(M * K + K * N) + 4.0 * M * N
            prefer_npu = self._npu_auto_prefer(flops, tx, use_int8=True)
            if self._ctrl is not None:
                self.ctrl_npu_quant_bits(28.0, False)
        out = np.zeros((M, N), dtype=np.float32)
        used = ctypes.c_int(0)
        self._lib.aura_npu_dispatch_matmul_int8(
            M, N, K, Aa.ctypes.data, Ba.ctypes.data, float(scale_a), float(scale_b),
            out.ctypes.data, 1 if prefer_npu else 0, ctypes.byref(used),
        )
        return out, bool(used.value)

    def npu_flash_attn(self, Q, K, V, is_causal: bool = True, scale: float = 0.0, prefer_npu: bool | None = None):
        import numpy as np
        Qa = np.ascontiguousarray(Q, dtype=np.float32)
        Ka = np.ascontiguousarray(K, dtype=np.float32)
        Va = np.ascontiguousarray(V, dtype=np.float32)
        B, H, Sq, D = Qa.shape
        _, H_kv, Skv, _ = Ka.shape
        tile = self.ctrl_llm_flash_tile_size(max(Sq, Skv), D) if self._ctrl is not None else 32
        if prefer_npu is None:
            flops = 4.0 * B * H * Sq * Skv * D
            tx = 4.0 * (Qa.size + Ka.size + Va.size + Qa.size)
            prefer_npu = self._npu_auto_prefer(flops, tx, use_int8=False)
        out = np.zeros_like(Qa)
        used = ctypes.c_int(0)
        self._lib.aura_npu_dispatch_flash_attn_f32(
            B, H, H_kv, Sq, Skv, D, Qa.ctypes.data, Ka.ctypes.data, Va.ctypes.data,
            1 if is_causal else 0, float(scale), int(tile), out.ctypes.data,
            1 if prefer_npu else 0, ctypes.byref(used),
        )
        return out, bool(used.value)

    def npu_moe_topk_dispatch(self, x, router_w, w_gate, w_up, w_down, top_k: int = 2, prefer_npu: bool | None = None):
        import numpy as np
        xa = np.ascontiguousarray(x, dtype=np.float32)
        rw = np.ascontiguousarray(router_w, dtype=np.float32)
        wg = np.ascontiguousarray(w_gate, dtype=np.float32)
        wu = np.ascontiguousarray(w_up, dtype=np.float32)
        wd = np.ascontiguousarray(w_down, dtype=np.float32)
        n_tok, d_model = xa.shape
        n_exp, d_inter, _ = wg.shape
        if prefer_npu is None:
            flops = 6.0 * n_tok * top_k * d_model * d_inter
            tx = 4.0 * (xa.size + wg.size + wu.size + wd.size)
            prefer_npu = self._npu_auto_prefer(flops, tx, use_int8=False)
        out = np.zeros_like(xa)
        cnts = np.zeros(n_exp, dtype=np.int32)
        used = ctypes.c_int(0)
        self._lib.aura_npu_dispatch_moe_topk_f32(
            n_tok, d_model, d_inter, n_exp, int(top_k),
            xa.ctypes.data, rw.ctypes.data, wg.ctypes.data, wu.ctypes.data, wd.ctypes.data,
            out.ctypes.data, cnts.ctypes.data, 1 if prefer_npu else 0, ctypes.byref(used),
        )
        return out, cnts, bool(used.value)

    def npu_run_compiled_graph(self, graph_blob: bytes, inputs: list, out_shapes_dtypes: list[tuple[tuple[int, ...], Any]]):
        import numpy as np
        in_arrs = [np.ascontiguousarray(x) for x in inputs]
        out_arrs = [np.zeros(shp, dtype=dt) for shp, dt in out_shapes_dtypes]
        n_in = len(in_arrs)
        n_out = len(out_arrs)
        in_ptrs = (ctypes.c_void_p * n_in)(*[x.ctypes.data for x in in_arrs])
        in_sz = (ctypes.c_size_t * n_in)(*[x.nbytes for x in in_arrs])
        out_ptrs = (ctypes.c_void_p * n_out)(*[y.ctypes.data for y in out_arrs])
        out_sz = (ctypes.c_size_t * n_out)(*[y.nbytes for y in out_arrs])
        rc = self._lib.aura_npu_run_compiled_graph(
            graph_blob, len(graph_blob),
            n_in, in_ptrs, in_sz,
            n_out, out_ptrs, out_sz,
        )
        if rc != 0:
            raise RuntimeError(f"aura_npu_run_compiled_graph failed with code {rc}")
        return out_arrs


    # -------- v2.0.0 Flagship Unified Runtime Wrappers --------

    def ctrl_rt_arena_mb(self, max_seq_len: int, d_model: int, n_experts: int = 1) -> int:
        return self._record_ctrl(
            "rt_arena_mb",
            int(self._ctrl.aura_ctrl_rt_arena_mb(int(max_seq_len), int(d_model), int(n_experts))),
            max_seq_len=max_seq_len, d_model=d_model, n_experts=n_experts,
        )

    def ctrl_rt_choose_executor(self, n_tasks: int, flops_per_task: float) -> int:
        return self._record_ctrl(
            "rt_choose_executor",
            int(self._ctrl.aura_ctrl_rt_choose_executor(int(n_tasks), float(flops_per_task))),
            n_tasks=n_tasks, flops_per_task=flops_per_task,
        )

    def ctrl_comm_select_algo(self, msg_bytes: int, n_ranks: int) -> int:
        return self._record_ctrl(
            "comm_select_algo",
            int(self._ctrl.aura_ctrl_comm_select_algo(int(msg_bytes), int(n_ranks))),
            msg_bytes=msg_bytes, n_ranks=n_ranks,
        )

    def ctrl_llm_kv_quant_mode(self, ctx_len: int, vram_budget_mb: int = 16384) -> int:
        return self._record_ctrl(
            "llm_kv_quant_mode",
            int(self._ctrl.aura_ctrl_llm_kv_quant_mode(int(ctx_len), int(vram_budget_mb))),
            ctx_len=ctx_len, vram_budget_mb=vram_budget_mb,
        )

    def ctrl_het_select_device(self, has_gpu: bool, has_npu: bool, flops: float, arith_intensity: float) -> int:
        return self._record_ctrl(
            "het_select_device",
            int(self._ctrl.aura_ctrl_het_select_device(1 if has_gpu else 0, 1 if has_npu else 0, float(flops), float(arith_intensity))),
            has_gpu=has_gpu, has_npu=has_npu, flops=flops,
        )

    def native_ctrl_info(self) -> dict[str, Any]:
        avail = bool(self._lib.aura_native_ctrl_available())
        ver = self._lib.aura_native_ctrl_version().decode("utf-8") if avail else "unavailable"
        return {"available": avail, "version": ver}

    def arena_create(self, capacity_bytes: int | None = None, max_seq_len: int = 512, d_model: int = 256, n_experts: int = 1) -> int:
        if capacity_bytes is None:
            mb = self.ctrl_rt_arena_mb(max_seq_len, d_model, n_experts) if self._ctrl is not None else 16
            capacity_bytes = mb * 1024 * 1024
        ptr = self._lib.aura_arena_create(int(capacity_bytes))
        if not ptr:
            raise MemoryError("aura_arena_create failed")
        return int(ptr)

    def arena_alloc_addr(self, arena_handle: int, nbytes: int) -> int:
        ptr = self._lib.aura_arena_alloc(ctypes.c_void_p(arena_handle), int(nbytes))
        if not ptr:
            raise MemoryError("aura_arena_alloc failed")
        return int(ptr)

    def arena_reset(self, arena_handle: int) -> None:
        self._lib.aura_arena_reset(ctypes.c_void_p(arena_handle))

    def arena_stats(self, arena_handle: int) -> dict[str, int]:
        h = ctypes.c_void_p(arena_handle)
        return {
            "used_bytes": int(self._lib.aura_arena_used_bytes(h)),
            "peak_bytes": int(self._lib.aura_arena_peak_bytes(h)),
        }

    def arena_destroy(self, arena_handle: int) -> None:
        self._lib.aura_arena_destroy(ctypes.c_void_p(arena_handle))

    def llm_layer_forward(self, arena_handle: int, x_in, layer_weights: dict[str, Any],
                          k_cache, v_cache, pos_offset: int = 0,
                          n_heads: int = 4, n_kv_heads: int = 2,
                          top_k: int = 2, rms_eps: float = 1e-5, rope_theta: float = 10000.0):
        import numpy as np
        xa = np.ascontiguousarray(x_in, dtype=np.float32)
        seq_len, d_model = xa.shape
        max_seq_len = k_cache.shape[1]
        head_dim = k_cache.shape[2]
        if self._ctrl is not None:
            self.ctrl_llm_kv_quant_mode(pos_offset + seq_len, 16384)
        w_rms_a = np.ascontiguousarray(layer_weights["w_rms_attn"], dtype=np.float32)
        wq = np.ascontiguousarray(layer_weights["w_q"], dtype=np.float32)
        wk = np.ascontiguousarray(layer_weights["w_k"], dtype=np.float32)
        wv = np.ascontiguousarray(layer_weights["w_v"], dtype=np.float32)
        wo = np.ascontiguousarray(layer_weights["w_o"], dtype=np.float32)
        w_rms_f = np.ascontiguousarray(layer_weights["w_rms_ffn"], dtype=np.float32)
        wg = np.ascontiguousarray(layer_weights["w_gate"], dtype=np.float32)
        wu = np.ascontiguousarray(layer_weights["w_up"], dtype=np.float32)
        wd = np.ascontiguousarray(layer_weights["w_down"], dtype=np.float32)
        rw = layer_weights.get("router_w")
        if wg.ndim == 3:
            n_experts, d_inter, _ = wg.shape
            rw_a = np.ascontiguousarray(rw, dtype=np.float32)
            rw_ptr = rw_a.ctypes.data
        else:
            n_experts = 1
            d_inter, _ = wg.shape
            rw_ptr = None

        out = np.zeros_like(xa)
        self.arena_reset(arena_handle)
        rc = self._lib.aura_llm_layer_forward_f32(
            ctypes.c_void_p(arena_handle),
            seq_len, int(pos_offset), max_seq_len,
            d_model, int(n_heads), int(n_kv_heads), head_dim, d_inter,
            n_experts, int(top_k),
            float(rms_eps), float(rope_theta),
            xa.ctypes.data, w_rms_a.ctypes.data,
            wq.ctypes.data, wk.ctypes.data, wv.ctypes.data, wo.ctypes.data,
            w_rms_f.ctypes.data, rw_ptr,
            wg.ctypes.data, wu.ctypes.data, wd.ctypes.data,
            k_cache.ctypes.data, v_cache.ctypes.data, out.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"aura_llm_layer_forward_f32 failed with code {rc}")
        return out

    @staticmethod
    def save_safetensors(filepath: str | Path, tensors: dict[str, tuple[Any, str]], metadata: dict[str, str] | None = None) -> None:
        """Write a standard HuggingFace .safetensors file supporting F32, F16, and BF16."""
        import json
        import struct
        import numpy as np
        header: dict[str, Any] = {}
        if metadata:
            header["__metadata__"] = dict(metadata)
        blobs: list[bytes] = []
        offset = 0
        for name, (arr, dt_str) in tensors.items():
            dt_u = dt_str.upper()
            if dt_u == "F32":
                a_c = np.ascontiguousarray(arr, dtype=np.float32)
                raw = a_c.tobytes()
                shp = list(a_c.shape)
            elif dt_u == "F16":
                a_c = np.ascontiguousarray(arr, dtype=np.float16)
                raw = a_c.tobytes()
                shp = list(a_c.shape)
            elif dt_u == "BF16":
                a_f32 = np.ascontiguousarray(arr, dtype=np.float32)
                u32 = a_f32.view(np.uint32)
                bf16 = ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16)
                raw = bf16.tobytes()
                shp = list(a_f32.shape)
            else:
                raise ValueError(f"Unsupported dtype {dt_str}")
            header[name] = {"dtype": dt_u, "shape": shp, "data_offsets": [offset, offset + len(raw)]}
            blobs.append(raw)
            offset += len(raw)
        hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        pad = (8 - (len(hdr_bytes) % 8)) % 8
        hdr_bytes += b" " * pad
        with open(filepath, "wb") as f:
            f.write(struct.pack("<Q", len(hdr_bytes)))
            f.write(hdr_bytes)
            for b in blobs:
                f.write(b)

    def safetensors_load_all_f32(self, filepath: str | Path, tensor_names: list[str]) -> dict[str, Any]:
        import numpy as np
        st = self._lib.aura_safetensors_open(str(Path(filepath).resolve()).encode("utf-8"))
        if not st:
            raise RuntimeError(f"Failed to mmap safetensors file: {filepath}")
        try:
            out: dict[str, Any] = {}
            for name in tensor_names:
                nb = name.encode("utf-8")
                dptr = ctypes.c_void_p(0)
                dt = ctypes.c_int(0)
                ndim = ctypes.c_int(0)
                shp = (ctypes.c_int64 * 8)()
                nbytes = ctypes.c_size_t(0)
                rc = self._lib.aura_safetensors_find(
                    ctypes.c_void_p(st), nb,
                    ctypes.byref(dptr), ctypes.byref(dt), ctypes.byref(ndim), shp, ctypes.byref(nbytes),
                )
                if rc != 0 or not dptr.value:
                    raise KeyError(f"Tensor '{name}' not found in {filepath} (rc={rc})")
                shape_t = tuple(int(shp[i]) for i in range(ndim.value))
                arr = np.zeros(shape_t, dtype=np.float32)
                rc2 = self._lib.aura_safetensors_load_f32(ctypes.c_void_p(st), nb, arr.ctypes.data, arr.size)
                if rc2 != 0:
                    raise RuntimeError(f"aura_safetensors_load_f32 failed on '{name}' (rc={rc2})")
                out[name] = arr
            return out
        finally:
            self._lib.aura_safetensors_close(ctypes.c_void_p(st))

    def bpe_encode(self, text: str | bytes, merges: list[tuple[int, int, int]]):
        import numpy as np
        raw = text.encode("utf-8") if isinstance(text, str) else bytes(text)
        nm = len(merges)
        ml = np.array([m[0] for m in merges], dtype=np.int32) if nm > 0 else None
        mr = np.array([m[1] for m in merges], dtype=np.int32) if nm > 0 else None
        mo = np.array([m[2] for m in merges], dtype=np.int32) if nm > 0 else None
        cap = max(16, len(raw) + 4)
        out = np.zeros(cap, dtype=np.int32)
        nt = ctypes.c_int(0)
        self._lib.aura_bpe_encode(
            raw, len(raw), nm,
            ml.ctypes.data if ml is not None else None,
            mr.ctypes.data if mr is not None else None,
            mo.ctypes.data if mo is not None else None,
            cap, out.ctypes.data, ctypes.byref(nt),
        )
        return out[:nt.value].copy()

    def bpe_decode(self, tokens, merges: list[tuple[int, int, int]]) -> bytes:
        import numpy as np
        ta = np.ascontiguousarray(tokens, dtype=np.int32)
        nm = len(merges)
        ml = np.array([m[0] for m in merges], dtype=np.int32) if nm > 0 else None
        mr = np.array([m[1] for m in merges], dtype=np.int32) if nm > 0 else None
        mo = np.array([m[2] for m in merges], dtype=np.int32) if nm > 0 else None
        cap = max(64, len(ta) * (2 ** min(nm, 10)))
        buf = np.zeros(cap, dtype=np.uint8)
        nb = ctypes.c_int(0)
        self._lib.aura_bpe_decode(
            ta.ctypes.data, len(ta), nm,
            ml.ctypes.data if ml is not None else None,
            mr.ctypes.data if mr is not None else None,
            mo.ctypes.data if mo is not None else None,
            cap, buf.ctypes.data, ctypes.byref(nb),
        )
        return bytes(buf[:nb.value])

    def gpu_probe_cuda(self) -> dict[str, Any]:
        cnt = ctypes.c_int(0)
        name_buf = ctypes.create_string_buffer(128)
        vram = ctypes.c_uint64(0)
        self._lib.aura_gpu_probe_cuda(ctypes.byref(cnt), name_buf, 128, ctypes.byref(vram))
        return {
            "device_count": int(cnt.value),
            "device_name": name_buf.value.decode("utf-8", errors="replace"),
            "vram_bytes": int(vram.value),
        }

    def tp_parallel_map(self, n_tasks: int, fn: Callable[[int, int], None], n_threads: int = 0, flops_per_task: float = 50000.0) -> int:
        mode = self.ctrl_rt_choose_executor(n_tasks, flops_per_task) if self._ctrl is not None else 1
        if mode == 0:
            for i in range(n_tasks):
                fn(i, 0)
            return mode
        pool = self._lib.aura_tp_create(int(n_threads))
        try:
            @AURA_TP_TASK_CB
            def _cb(idx, tid, _ud):
                fn(int(idx), int(tid))

            self._lib.aura_tp_parallel_for(ctypes.c_void_p(pool), int(n_tasks), _cb, None)
            return mode
        finally:
            self._lib.aura_tp_destroy(ctypes.c_void_p(pool))

    def comm_ring_allreduce(self, rank_arrays: list, op: int = 0):
        import numpy as np
        arrs = [np.ascontiguousarray(a, dtype=np.float32).copy() for a in rank_arrays]
        nr = len(arrs)
        cnt = arrs[0].size
        if self._ctrl is not None:
            self.ctrl_comm_select_algo(cnt * 4, nr)
        ptrs = (ctypes.c_void_p * nr)(*[a.ctypes.data for a in arrs])
        rc = self._lib.aura_comm_ring_allreduce_f32(nr, cnt, ptrs, int(op))
        if rc != 0:
            raise RuntimeError(f"aura_comm_ring_allreduce_f32 failed with code {rc}")
        return arrs

    def comm_moe_alltoall(self, send_counts, send_bufs: list):
        import numpy as np
        sc = np.ascontiguousarray(send_counts, dtype=np.int32)
        nr = sc.shape[0]
        s_arrs = [np.ascontiguousarray(b, dtype=np.float32) for b in send_bufs]
        d_model = s_arrs[0].shape[1]
        rc_mat = sc.T.copy()
        r_arrs = [np.zeros((int(rc_mat[r].sum()), d_model), dtype=np.float32) for r in range(nr)]
        s_ptrs = (ctypes.c_void_p * nr)(*[b.ctypes.data for b in s_arrs])
        r_ptrs = (ctypes.c_void_p * nr)(*[b.ctypes.data for b in r_arrs])
        out_rc = np.zeros_like(sc)
        rc = self._lib.aura_comm_moe_alltoall_f32(nr, d_model, sc.ctypes.data, s_ptrs, out_rc.ctypes.data, r_ptrs)
        if rc != 0:
            raise RuntimeError(f"aura_comm_moe_alltoall_f32 failed with code {rc}")
        return out_rc, r_arrs

    # -------- v2.1.0 Ling-3.0 / MimiCat V1 INT4 MoE & Streaming LoRA Wrappers --------

    def ctrl_ling3_prefer_host_moe(self, n_tokens: int, layer_bytes_mb: int = 1433, pcie_gbps: float = 16.0, cpu_threads: int = 0) -> bool:
        th = int(cpu_threads) if cpu_threads > 0 else self.info()["active_threads"]
        if self._ctrl is not None and hasattr(self._ctrl, "aura_ctrl_ling3_prefer_host_moe"):
            res = bool(self._ctrl.aura_ctrl_ling3_prefer_host_moe(int(n_tokens), int(layer_bytes_mb), float(pcie_gbps), th))
            return self._record_ctrl("ling3_prefer_host_moe", res, n_tokens=n_tokens, layer_bytes_mb=layer_bytes_mb)
        return n_tokens <= 32

    def ctrl_lora_stream_chunk_tokens(self, seq_len: int, vram_free_mb: int, hidden_size: int) -> int:
        if self._ctrl is not None and hasattr(self._ctrl, "aura_ctrl_lora_stream_chunk_tokens"):
            res = int(self._ctrl.aura_ctrl_lora_stream_chunk_tokens(int(seq_len), int(vram_free_mb), int(hidden_size)))
            return self._record_ctrl("lora_stream_chunk_tokens", res, seq_len=seq_len, vram_free_mb=vram_free_mb)
        return min(seq_len, 2048)

    def dequant_pack_int4_bf16(self, w_packed, w_scale_bf16_u16, group_size: int = 32):
        import numpy as np
        wp = np.ascontiguousarray(w_packed, dtype=np.int32)
        ws = np.ascontiguousarray(w_scale_bf16_u16, dtype=np.uint16)
        rows = wp.shape[0]
        cols = wp.shape[1] * 8
        out = np.empty((rows, cols), dtype=np.float32)
        rc = self._lib.aura_dequant_pack_int4_bf16_f32(wp.ctypes.data, ws.ctypes.data, out.ctypes.data, rows, cols, int(group_size))
        if rc != 0:
            raise RuntimeError(f"aura_dequant_pack_int4_bf16_f32 failed: {rc}")
        return out

    def gemm_pack_int4_bf16(self, x, w_packed, w_scale_bf16_u16, group_size: int = 32, trans_w: bool = False):
        import numpy as np
        xa = np.ascontiguousarray(x, dtype=np.float32)
        wp = np.ascontiguousarray(w_packed, dtype=np.int32)
        ws = np.ascontiguousarray(w_scale_bf16_u16, dtype=np.uint16)
        M = xa.shape[0]
        N = wp.shape[0]
        K = wp.shape[1] * 8
        out = np.empty((M, K if trans_w else N), dtype=np.float32)
        rc = self._lib.aura_gemm_pack_int4_bf16_f32(
            wp.ctypes.data, ws.ctypes.data, xa.ctypes.data, out.ctypes.data,
            M, N, K, int(group_size), 1 if trans_w else 0,
        )
        if rc != 0:
            raise RuntimeError(f"aura_gemm_pack_int4_bf16_f32 failed: {rc}")
        return out

    def moe_ling3_int4_grouped(self, x, gu_packed, gu_scale_u16, down_packed, down_scale_u16,
                               topk_idx, topk_weights, group_size: int = 32, swiglu_limit: float | None = None):
        import numpy as np
        xa = np.ascontiguousarray(x, dtype=np.float32)
        gup = np.ascontiguousarray(gu_packed, dtype=np.int32)
        gus = np.ascontiguousarray(gu_scale_u16, dtype=np.uint16)
        dp = np.ascontiguousarray(down_packed, dtype=np.int32)
        ds = np.ascontiguousarray(down_scale_u16, dtype=np.uint16)
        idx = np.ascontiguousarray(topk_idx, dtype=np.int32)
        wts = np.ascontiguousarray(topk_weights, dtype=np.float32)
        T, D = xa.shape
        E = gup.shape[0]
        inter = gup.shape[1] // 2
        k = idx.shape[1]
        if self._ctrl is not None:
            layer_mb = max(1, int((gup.nbytes + dp.nbytes) // (1024 * 1024)))
            self.ctrl_ling3_prefer_host_moe(T, layer_mb)
        out = np.empty((T, D), dtype=np.float32)
        lim = float(swiglu_limit) if (swiglu_limit is not None and swiglu_limit > 0) else 0.0
        rc = self._lib.aura_moe_ling3_int4_grouped_f32(
            gup.ctypes.data, gus.ctypes.data, dp.ctypes.data, ds.ctypes.data,
            xa.ctypes.data, idx.ctypes.data, wts.ctypes.data, out.ctypes.data,
            T, D, inter, E, k, int(group_size), ctypes.c_float(lim),
        )
        if rc != 0:
            raise RuntimeError(f"aura_moe_ling3_int4_grouped_f32 failed: {rc}")
        return out

    def moe_ling3_int4_bwd_dx(self, x, d_out, gu_packed, gu_scale_u16, down_packed, down_scale_u16,
                              topk_idx, topk_weights, group_size: int = 32, swiglu_limit: float | None = None,
                              need_dwts: bool = True):
        import numpy as np
        xa = np.ascontiguousarray(x, dtype=np.float32)
        dy = np.ascontiguousarray(d_out, dtype=np.float32)
        gup = np.ascontiguousarray(gu_packed, dtype=np.int32)
        gus = np.ascontiguousarray(gu_scale_u16, dtype=np.uint16)
        dp = np.ascontiguousarray(down_packed, dtype=np.int32)
        ds = np.ascontiguousarray(down_scale_u16, dtype=np.uint16)
        idx = np.ascontiguousarray(topk_idx, dtype=np.int32)
        wts = np.ascontiguousarray(topk_weights, dtype=np.float32)
        T, D = xa.shape
        E = gup.shape[0]
        inter = gup.shape[1] // 2
        k = idx.shape[1]
        dx = np.empty((T, D), dtype=np.float32)
        dwts = np.empty((T, k), dtype=np.float32) if need_dwts else None
        lim = float(swiglu_limit) if (swiglu_limit is not None and swiglu_limit > 0) else 0.0
        rc = self._lib.aura_moe_ling3_int4_bwd_dx_f32(
            gup.ctypes.data, gus.ctypes.data, dp.ctypes.data, ds.ctypes.data,
            xa.ctypes.data, dy.ctypes.data, idx.ctypes.data, wts.ctypes.data,
            dx.ctypes.data, dwts.ctypes.data if dwts is not None else None,
            T, D, inter, E, k, int(group_size), ctypes.c_float(lim),
        )
        if rc != 0:
            raise RuntimeError(f"aura_moe_ling3_int4_bwd_dx_f32 failed: {rc}")
        return (dx, dwts) if need_dwts else dx

    def opt_adamw_step(self, param, grad, exp_avg, exp_avg_sq, lr: float = 1e-4,
                       beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8,
                       weight_decay: float = 0.0, step: int = 1, grad_scale: float = 1.0):
        import numpy as np
        p = np.ascontiguousarray(param, dtype=np.float32)
        g = np.ascontiguousarray(grad, dtype=np.float32)
        m = np.ascontiguousarray(exp_avg, dtype=np.float32)
        v = np.ascontiguousarray(exp_avg_sq, dtype=np.float32)
        rc = self._lib.aura_opt_adamw_step_f32(
            p.ctypes.data, g.ctypes.data, m.ctypes.data, v.ctypes.data,
            p.size, float(lr), float(beta1), float(beta2), float(eps),
            float(weight_decay), int(step), float(grad_scale),
        )
        if rc != 0:
            raise RuntimeError(f"aura_opt_adamw_step_f32 failed: {rc}")
        return p, m, v

    # -------- v2.2.0 DeepGEMM Two-Level VNNI, Grouped MoE & Shape-JIT Wrappers --------

    def ctrl_deepgemm_select_block_n(self, n_out: int, n_threads: int = 0) -> int:
        th = int(n_threads) if n_threads > 0 else self.info()["active_threads"]
        if self._ctrl is not None and hasattr(self._ctrl, "aura_ctrl_deepgemm_select_block_n"):
            res = int(self._ctrl.aura_ctrl_deepgemm_select_block_n(int(n_out), th))
            return self._record_ctrl("deepgemm_select_block_n", res, n_out=n_out, n_threads=th)
        return 64

    def ctrl_deepgemm_use_vnni_promo(self, group_size: int = 32, k_dim: int = 2560, isa_level: int = -1) -> bool:
        isa = int(isa_level) if isa_level >= 0 else self.info()["isa"]
        if self._ctrl is not None and hasattr(self._ctrl, "aura_ctrl_deepgemm_use_vnni_promo"):
            res = bool(self._ctrl.aura_ctrl_deepgemm_use_vnni_promo(isa, int(group_size), int(k_dim)))
            return self._record_ctrl("deepgemm_use_vnni_promo", res, isa=isa, group_size=group_size, k_dim=k_dim)
        return isa >= 6 and group_size >= 32 and (group_size % 32 == 0)

    def ctrl_deepgemm_moe_layout(self, n_tokens: int, n_experts: int, is_graph_decode: bool = False) -> int:
        if self._ctrl is not None and hasattr(self._ctrl, "aura_ctrl_deepgemm_moe_layout"):
            res = int(self._ctrl.aura_ctrl_deepgemm_moe_layout(int(n_tokens), int(n_experts), 1 if is_graph_decode else 0))
            return self._record_ctrl("deepgemm_moe_layout", res, n_tokens=n_tokens, n_experts=n_experts)
        return 0 if (is_graph_decode or n_tokens <= 2) else 1

    def deepgemm_pack_int4(self, x, w_packed, w_scale_u16, group_size: int = 32):
        import numpy as np
        xa = np.ascontiguousarray(x, dtype=np.float32)
        wp = np.ascontiguousarray(w_packed, dtype=np.int32)
        ws = np.ascontiguousarray(w_scale_u16, dtype=np.uint16)
        M = xa.shape[0]
        N = wp.shape[0]
        K = wp.shape[1] * 8
        if self._ctrl is not None:
            self.ctrl_deepgemm_select_block_n(N)
            self.ctrl_deepgemm_use_vnni_promo(group_size, K)
        out = np.empty((M, N), dtype=np.float32)
        rc = self._lib.aura_deepgemm_pack_int4_f32(
            wp.ctypes.data, ws.ctypes.data, xa.ctypes.data, out.ctypes.data, M, N, K, int(group_size)
        )
        if rc != 0:
            raise RuntimeError(f"aura_deepgemm_pack_int4_f32 failed: {rc}")
        return out

    def deepgemm_m_grouped_contiguous_int4(self, x_contig, w_packed, w_scale_u16, expert_offsets, group_size: int = 32):
        import numpy as np
        xc = np.ascontiguousarray(x_contig, dtype=np.float32)
        wp = np.ascontiguousarray(w_packed, dtype=np.int32)
        ws = np.ascontiguousarray(w_scale_u16, dtype=np.uint16)
        offs = np.ascontiguousarray(expert_offsets, dtype=np.int32)
        E, N, K8 = wp.shape
        K = K8 * 8
        total_m = int(offs[E])
        out = np.empty((total_m, N), dtype=np.float32)
        rc = self._lib.aura_deepgemm_m_grouped_contiguous_int4_f32(
            wp.ctypes.data, ws.ctypes.data, xc.ctypes.data, offs.ctypes.data, out.ctypes.data,
            E, N, K, int(group_size),
        )
        if rc != 0:
            raise RuntimeError(f"aura_deepgemm_m_grouped_contiguous_int4_f32 failed: {rc}")
        return out

    def deepgemm_m_grouped_masked_int4(self, x_masked, w_packed, w_scale_u16, masked_m, group_size: int = 32):
        import numpy as np
        xm = np.ascontiguousarray(x_masked, dtype=np.float32)
        wp = np.ascontiguousarray(w_packed, dtype=np.int32)
        ws = np.ascontiguousarray(w_scale_u16, dtype=np.uint16)
        mm = np.ascontiguousarray(masked_m, dtype=np.int32)
        E, max_m, K = xm.shape
        N = wp.shape[1]
        out = np.zeros((E, max_m, N), dtype=np.float32)
        rc = self._lib.aura_deepgemm_m_grouped_masked_int4_f32(
            wp.ctypes.data, ws.ctypes.data, xm.ctypes.data, mm.ctypes.data, out.ctypes.data,
            E, max_m, N, K, int(group_size),
        )
        if rc != 0:
            raise RuntimeError(f"aura_deepgemm_m_grouped_masked_int4_f32 failed: {rc}")
        return out

    def deepgemm_k_grouped_tn(self, a_contig, b_contig, expert_offsets):
        import numpy as np
        ac = np.ascontiguousarray(a_contig, dtype=np.float32)
        bc = np.ascontiguousarray(b_contig, dtype=np.float32)
        offs = np.ascontiguousarray(expert_offsets, dtype=np.int32)
        E = offs.shape[0] - 1
        M_out = ac.shape[1]
        N_out = bc.shape[1]
        out = np.zeros((E, M_out, N_out), dtype=np.float32)
        rc = self._lib.aura_deepgemm_k_grouped_tn_f32(
            ac.ctypes.data, bc.ctypes.data, offs.ctypes.data, out.ctypes.data, E, M_out, N_out
        )
        if rc != 0:
            raise RuntimeError(f"aura_deepgemm_k_grouped_tn_f32 failed: {rc}")
        return out

    def deepgemm_moe_ling3_int4(self, x, gu_packed, gu_scale_u16, down_packed, down_scale_u16,
                                topk_idx, topk_weights, group_size: int = 32, swiglu_limit: float | None = None):
        import numpy as np
        xa = np.ascontiguousarray(x, dtype=np.float32)
        gup = np.ascontiguousarray(gu_packed, dtype=np.int32)
        gus = np.ascontiguousarray(gu_scale_u16, dtype=np.uint16)
        dp = np.ascontiguousarray(down_packed, dtype=np.int32)
        ds = np.ascontiguousarray(down_scale_u16, dtype=np.uint16)
        idx = np.ascontiguousarray(topk_idx, dtype=np.int32)
        wts = np.ascontiguousarray(topk_weights, dtype=np.float32)
        T, D = xa.shape
        E = gup.shape[0]
        inter = gup.shape[1] // 2
        k = idx.shape[1]
        if self._ctrl is not None:
            self.ctrl_deepgemm_moe_layout(T, E, False)
            self.ctrl_deepgemm_use_vnni_promo(group_size, D)
        out = np.empty((T, D), dtype=np.float32)
        lim = float(swiglu_limit) if (swiglu_limit is not None and swiglu_limit > 0) else 0.0
        rc = self._lib.aura_deepgemm_moe_ling3_int4_f32(
            gup.ctypes.data, gus.ctypes.data, dp.ctypes.data, ds.ctypes.data,
            xa.ctypes.data, idx.ctypes.data, wts.ctypes.data, out.ctypes.data,
            T, D, inter, E, k, int(group_size), ctypes.c_float(lim),
        )
        if rc != 0:
            raise RuntimeError(f"aura_deepgemm_moe_ling3_int4_f32 failed: {rc}")
        return out

    def deepgemm_jit_gemm_f32(self, a, b_nt):
        """DeepGEMM-style Runtime Shape-Specialized C++ JIT: compiles constexpr (N, K) micro-kernel on demand."""
        import hashlib, os, shutil, subprocess, numpy as np
        aa = np.ascontiguousarray(a, dtype=np.float32)
        bb = np.ascontiguousarray(b_nt, dtype=np.float32)
        M, K = aa.shape
        N = bb.shape[0]
        if not hasattr(self, "_jit_cache"):
            self._jit_cache = {}
        key = (N, K)
        if key not in self._jit_cache:
            cxx = shutil.which("g++")
            if not cxx:
                return self.gemm_f32(aa, bb)
            cache_dir = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "aura" / "jit"
            cache_dir.mkdir(parents=True, exist_ok=True)
            tag = hashlib.sha1(f"dg_jit_v1_{N}_{K}".encode()).hexdigest()[:12]
            so_path = cache_dir / f"libaura_dg_jit_{N}x{K}_{tag}.so"
            if not so_path.exists():
                src_code = f'''#include <cstdint>
extern "C" void aura_jit_nt(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M) {{
    constexpr int N = {N};
    constexpr int K = {K};
    #pragma omp parallel for schedule(static) if (N >= 32)
    for (int n = 0; n < N; ++n) {{
        const float* br = B + n * K;
        for (int m = 0; m < M; ++m) {{
            const float* ar = A + m * K;
            float acc = 0.0f;
            #pragma omp simd reduction(+:acc)
            for (int k = 0; k < K; ++k) acc += ar[k] * br[k];
            C[m * N + n] = acc;
        }}
    }}
}}
'''
                src_path = cache_dir / f"dg_jit_{N}x{K}_{tag}.cpp"
                src_path.write_text(src_code, encoding="utf-8")
                res = subprocess.run(
                    [cxx, "-O3", "-march=native", "-std=c++17", "-fPIC", "-fopenmp", "-shared", str(src_path), "-o", str(so_path)],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
                )
                if res.returncode != 0:
                    return self.gemm_f32(aa, bb)
            jlib = ctypes.CDLL(str(so_path))
            jlib.aura_jit_nt.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
            jlib.aura_jit_nt.restype = None
            self._jit_cache[key] = jlib.aura_jit_nt
        out = np.empty((M, N), dtype=np.float32)
        self._jit_cache[key](aa.ctypes.data, bb.ctypes.data, out.ctypes.data, int(M))
        return out
