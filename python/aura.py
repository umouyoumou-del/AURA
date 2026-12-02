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
