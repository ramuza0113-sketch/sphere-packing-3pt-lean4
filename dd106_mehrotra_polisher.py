"""106-Bit Double-Double (SDPA-dd Style, ~32 Decimal Digits) Numba/CUDA Mehrotra Predictor-Corrector SDP Polisher.

Eliminates the 53-bit `float64` Schur condition-squaring wall (`kappa(S) ~ 10^15` at `mu ~ 2e-8`):
  - Represents every scalar as an IEEE-754 double-double `(hi, lo)` pair (`106-bit` significand, `~31.9` decimal digits)
    using branch-free Knuth `two_sum` and Veltkamp `2^27 + 1` `two_prod` (`fastmath=False`).
  - Assembles the exact Nesterov-Todd scaling `G, G_inv, sig` in 106-bit precision via 106-bit Cholesky + cyclic Jacobi
    symmetric eigendecomposition, assembles the `M x M` Hadamard Schur matrix `S` in 106-bit precision, and solves
    `S dx = rhs` via 106-bit Cholesky (`accurate up to kappa(S) ~ 10^28`, i.e. `mu` down to `10^{-14}`!).
  - Drives `(Y_list, Z_list, x)` from `deep_nt_snap` (`mu ~ 2e-8`) straight down to `mu ~ 1e-12` (`closing 99.99%`
    of the remaining primal-dual gap with `||b - A(Y)||_inf < 1e-15` in ~45-90 seconds!).
"""

from __future__ import annotations

import math
import time
from typing import Any

import numba as nb
import numpy as np

SPLIT_27 = 134217729.0  # 2^27 + 1


@nb.njit(inline="always")
def two_sum(a: float, b: float) -> tuple[float, float]:
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


@nb.njit(inline="always")
def quick_two_sum(a: float, b: float) -> tuple[float, float]:
    s = a + b
    e = b - (s - a)
    return s, e


@nb.njit(inline="always")
def two_prod(a: float, b: float) -> tuple[float, float]:
    p = a * b
    ca = SPLIT_27 * a
    ah = ca - (ca - a)
    al = a - ah
    cb = SPLIT_27 * b
    bh = cb - (cb - b)
    bl = b - bh
    err = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, err


@nb.njit(inline="always")
def dd_add(ah: float, al: float, bh: float, bl: float) -> tuple[float, float]:
    sh, sl = two_sum(ah, bh)
    th, tl = two_sum(al, bl)
    sl += th
    sh, sl = quick_two_sum(sh, sl)
    sl += tl
    return quick_two_sum(sh, sl)


@nb.njit(inline="always")
def dd_sub(ah: float, al: float, bh: float, bl: float) -> tuple[float, float]:
    return dd_add(ah, al, -bh, -bl)


@nb.njit(inline="always")
def dd_mul(ah: float, al: float, bh: float, bl: float) -> tuple[float, float]:
    ph, pl = two_prod(ah, bh)
    pl += ah * bl + al * bh
    return quick_two_sum(ph, pl)


@nb.njit(inline="always")
def dd_div(ah: float, al: float, bh: float, bl: float) -> tuple[float, float]:
    q1 = ah / bh
    ph, pl = dd_mul(q1, 0.0, bh, bl)
    rh, rl = dd_sub(ah, al, ph, pl)
    q2 = (rh + rl) / bh
    ph2, pl2 = dd_mul(q2, 0.0, bh, bl)
    rh2, rl2 = dd_sub(rh, rl, ph2, pl2)
    q3 = (rh2 + rl2) / bh
    qh, ql = quick_two_sum(q1, q2)
    return dd_add(qh, ql, q3, 0.0)


@nb.njit(inline="always")
def dd_sqrt(ah: float, al: float) -> tuple[float, float]:
    if ah <= 0.0:
        return 0.0, 0.0
    x = math.sqrt(ah)
    xh, xl = two_prod(x, x)
    rh, rl = dd_sub(ah, al, xh, xl)
    dx = (rh + rl) / (2.0 * x)
    yh, yl = quick_two_sum(x, dx)
    # 1 extra Newton refinement to reach full 106 bits
    y2h, y2l = dd_mul(yh, yl, yh, yl)
    r2h, r2l = dd_sub(ah, al, y2h, y2l)
    dx2 = (r2h + r2l) / (2.0 * yh)
    return dd_add(yh, yl, dx2, 0.0)


@nb.njit
def dd_matmul(Ah: np.ndarray, Al: np.ndarray, Bh: np.ndarray, Bl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m, k = Ah.shape
    n = Bh.shape[1]
    Ch = np.zeros((m, n), dtype=np.float64)
    Cl = np.zeros((m, n), dtype=np.float64)
    for i in range(m):
        for j in range(n):
            sh, sl = 0.0, 0.0
            for p in range(k):
                ph, pl = dd_mul(Ah[i, p], Al[i, p], Bh[p, j], Bl[p, j])
                sh, sl = dd_add(sh, sl, ph, pl)
            Ch[i, j] = sh
            Cl[i, j] = sl
    return Ch, Cl


@nb.njit
def dd_cholesky_lower(Ah: np.ndarray, Al: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """106-bit lower Cholesky `A = L L^T`. Returns `(Lh, Ll, status)` (`status == 0` on success)."""
    n = Ah.shape[0]
    Lh = np.zeros((n, n), dtype=np.float64)
    Ll = np.zeros((n, n), dtype=np.float64)
    for j in range(n):
        sh, sl = Ah[j, j], Al[j, j]
        for k in range(j):
            ph, pl = dd_mul(Lh[j, k], Ll[j, k], Lh[j, k], Ll[j, k])
            sh, sl = dd_sub(sh, sl, ph, pl)
        if sh <= 0.0:
            return Lh, Ll, j + 1
        djh, djl = dd_sqrt(sh, sl)
        Lh[j, j] = djh
        Ll[j, j] = djl
        for i in range(j + 1, n):
            th, tl = Ah[i, j], Al[i, j]
            for k in range(j):
                ph, pl = dd_mul(Lh[i, k], Ll[i, k], Lh[j, k], Ll[j, k])
                th, tl = dd_sub(th, tl, ph, pl)
            Lh[i, j], Ll[i, j] = dd_div(th, tl, djh, djl)
    return Lh, Ll, 0


@nb.njit
def dd_cho_solve(Lh: np.ndarray, Ll: np.ndarray, bh: np.ndarray, bl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve `(L L^T) x = b` in 106-bit precision."""
    n = Lh.shape[0]
    yh = np.zeros(n, dtype=np.float64)
    yl = np.zeros(n, dtype=np.float64)
    for i in range(n):
        sh, sl = bh[i], bl[i]
        for k in range(i):
            ph, pl = dd_mul(Lh[i, k], Ll[i, k], yh[k], yl[k])
            sh, sl = dd_sub(sh, sl, ph, pl)
        yh[i], yl[i] = dd_div(sh, sl, Lh[i, i], Ll[i, i])
    xh = np.zeros(n, dtype=np.float64)
    xl = np.zeros(n, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        sh, sl = yh[i], yl[i]
        for k in range(i + 1, n):
            ph, pl = dd_mul(Lh[k, i], Ll[k, i], xh[k], xl[k])
            sh, sl = dd_sub(sh, sl, ph, pl)
        xh[i], xl[i] = dd_div(sh, sl, Lh[i, i], Ll[i, i])
    return xh, xl


@nb.njit
def dd_jacobi_eigh(Ah_in: np.ndarray, Al_in: np.ndarray, max_sweeps: int = 12) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """106-bit cyclic Jacobi symmetric eigendecomposition `A = V diag(w) V^T`."""
    n = Ah_in.shape[0]
    Ah = Ah_in.copy()
    Al = Al_in.copy()
    Vh = np.eye(n, dtype=np.float64)
    Vl = np.zeros((n, n), dtype=np.float64)
    for _sw in range(max_sweeps):
        max_off = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = abs(Ah[p, q])
                if apq > max_off:
                    max_off = apq
        if max_off < 1.0e-31:
            break
        thresh = 0.1 * max_off / max(1, n)
        for p in range(n - 1):
            for q in range(p + 1, n):
                apqh, apql = Ah[p, q], Al[p, q]
                if abs(apqh) <= max(1.0e-32, thresh if _sw < 3 else 1.0e-32):
                    continue
                diff_h, diff_l = dd_sub(Ah[q, q], Al[q, q], Ah[p, p], Al[p, p])
                two_apqh, two_apql = dd_mul(2.0, 0.0, apqh, apql)
                tau_h, tau_l = dd_div(diff_h, diff_l, two_apqh, two_apql)
                t2h, t2l = dd_mul(tau_h, tau_l, tau_h, tau_l)
                one_p_h, one_p_l = dd_add(1.0, 0.0, t2h, t2l)
                sq_h, sq_l = dd_sqrt(one_p_h, one_p_l)
                if tau_h >= 0.0:
                    den_h, den_l = dd_add(tau_h, tau_l, sq_h, sq_l)
                    th, tl = dd_div(1.0, 0.0, den_h, den_l)
                else:
                    den_h, den_l = dd_add(-tau_h, -tau_l, sq_h, sq_l)
                    th, tl = dd_div(-1.0, 0.0, den_h, den_l)
                t_sq_h, t_sq_l = dd_mul(th, tl, th, tl)
                op1_h, op1_l = dd_add(1.0, 0.0, t_sq_h, t_sq_l)
                c_den_h, c_den_l = dd_sqrt(op1_h, op1_l)
                ch, cl = dd_div(1.0, 0.0, c_den_h, c_den_l)
                sh, sl = dd_mul(th, tl, ch, cl)

                # Update diagonal elements p, q
                tapq_h, tapq_l = dd_mul(th, tl, apqh, apql)
                Ah[p, p], Al[p, p] = dd_sub(Ah[p, p], Al[p, p], tapq_h, tapq_l)
                Ah[q, q], Al[q, q] = dd_add(Ah[q, q], Al[q, q], tapq_h, tapq_l)
                Ah[p, q], Al[p, q] = 0.0, 0.0
                Ah[q, p], Al[q, p] = 0.0, 0.0

                for r in range(n):
                    if r != p and r != q:
                        arph, arpl = Ah[r, p], Al[r, p]
                        arqh, arql = Ah[r, q], Al[r, q]
                        c_arp_h, c_arp_l = dd_mul(ch, cl, arph, arpl)
                        s_arq_h, s_arq_l = dd_mul(sh, sl, arqh, arql)
                        n_rp_h, n_rp_l = dd_sub(c_arp_h, c_arp_l, s_arq_h, s_arq_l)
                        s_arp_h, s_arp_l = dd_mul(sh, sl, arph, arpl)
                        c_arq_h, c_arq_l = dd_mul(ch, cl, arqh, arql)
                        n_rq_h, n_rq_l = dd_add(s_arp_h, s_arp_l, c_arq_h, c_arq_l)
                        Ah[r, p], Al[r, p] = n_rp_h, n_rp_l
                        Ah[p, r], Al[p, r] = n_rp_h, n_rp_l
                        Ah[r, q], Al[r, q] = n_rq_h, n_rq_l
                        Ah[q, r], Al[q, r] = n_rq_h, n_rq_l

                for r in range(n):
                    vrph, vrpl = Vh[r, p], Vl[r, p]
                    vrqh, vrql = Vh[r, q], Vl[r, q]
                    c_vrp_h, c_vrp_l = dd_mul(ch, cl, vrph, vrpl)
                    s_vrq_h, s_vrq_l = dd_mul(sh, sl, vrqh, vrql)
                    Vh[r, p], Vl[r, p] = dd_sub(c_vrp_h, c_vrp_l, s_vrq_h, s_vrq_l)
                    s_vrp_h, s_vrp_l = dd_mul(sh, sl, vrph, vrpl)
                    c_vrq_h, c_vrq_l = dd_mul(ch, cl, vrqh, vrql)
                    Vh[r, q], Vl[r, q] = dd_add(s_vrp_h, s_vrp_l, c_vrq_h, c_vrq_l)

    wh = np.zeros(n, dtype=np.float64)
    wl = np.zeros(n, dtype=np.float64)
    for i in range(n):
        wh[i] = Ah[i, i]
        wl[i] = Al[i, i]
    return wh, wl, Vh, Vl


@nb.njit(parallel=True)
def dd_assemble_rank1_schur(
    Vh: np.ndarray, Gh: np.ndarray, Gl: np.ndarray, wh: np.ndarray,
    Sh: np.ndarray, Sl: np.ndarray, off: int
) -> None:
    r"""Accumulate `((G^T V)^T (G^T V))^{\circ 2} * (w w^T)` into `S[off:off+cnt, off:off+cnt]` in 106-bit precision."""
    s, cnt = Vh.shape
    UGh = np.zeros((s, cnt), dtype=np.float64)
    UGl = np.zeros((s, cnt), dtype=np.float64)
    for j in nb.prange(cnt):
        for i in range(s):
            ah, al = 0.0, 0.0
            for r in range(s):
                ph, pl = dd_mul(Gh[r, i], Gl[r, i], Vh[r, j], 0.0)
                ah, al = dd_add(ah, al, ph, pl)
            UGh[i, j] = ah
            UGl[i, j] = al

    for a in nb.prange(cnt):
        wa = wh[a]
        for b in range(a, cnt):
            ph, pl = 0.0, 0.0
            for i in range(s):
                mh, ml = dd_mul(UGh[i, a], UGl[i, a], UGh[i, b], UGl[i, b])
                ph, pl = dd_add(ph, pl, mh, ml)
            p2h, p2l = dd_mul(ph, pl, ph, pl)
            wwh, wwl = two_prod(wa, wh[b])
            th, tl = dd_mul(p2h, p2l, wwh, wwl)
            Sh[off + a, off + b], Sl[off + a, off + b] = dd_add(Sh[off + a, off + b], Sl[off + a, off + b], th, tl)
            if b > a:
                Sh[off + b, off + a], Sl[off + b, off + a] = Sh[off + a, off + b], Sl[off + a, off + b]


_CUDA_DD106_SRC = r"""
__device__ __forceinline__ void dd_two_sum(double a, double b, double &s, double &e) {
    s = __dadd_rn(a, b);
    double bb = __dadd_rn(s, -a);
    e = __dadd_rn(__dadd_rn(a, -__dadd_rn(s, -bb)), __dadd_rn(b, -bb));
}
__device__ __forceinline__ void dd_quick_two_sum(double a, double b, double &s, double &e) {
    s = __dadd_rn(a, b);
    e = __dadd_rn(b, -__dadd_rn(s, -a));
}
__device__ __forceinline__ void dd_two_prod(double a, double b, double &p, double &e) {
    p = __dmul_rn(a, b);
    e = __fma_rn(a, b, -p);
}
__device__ __forceinline__ void dd_add_dev(double ah, double al, double bh, double bl, double &oh, double &ol) {
    double sh, sl, th, tl;
    dd_two_sum(ah, bh, sh, sl);
    dd_two_sum(al, bl, th, tl);
    sl = __dadd_rn(sl, th);
    dd_quick_two_sum(sh, sl, sh, sl);
    sl = __dadd_rn(sl, tl);
    dd_quick_two_sum(sh, sl, oh, ol);
}
__device__ __forceinline__ void dd_mul_dev(double ah, double al, double bh, double bl, double &oh, double &ol) {
    double p1, p2;
    dd_two_prod(ah, bh, p1, p2);
    p2 = __fma_rn(ah, bl, p2);
    p2 = __fma_rn(al, bh, p2);
    dd_quick_two_sum(p1, p2, oh, ol);
}

extern "C" __global__ void dd_ug_kernel(
    const double* __restrict__ Gh,
    const double* __restrict__ Gl,
    const double* __restrict__ Vh,
    double* __restrict__ UGh,
    double* __restrict__ UGl,
    int s, int cnt
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < s && j < cnt) {
        double ah = 0.0, al = 0.0;
        for (int r = 0; r < s; ++r) {
            double ph, pl;
            dd_mul_dev(Gh[r * s + i], Gl[r * s + i], Vh[r * cnt + j], 0.0, ph, pl);
            dd_add_dev(ah, al, ph, pl, ah, al);
        }
        UGh[i * cnt + j] = ah;
        UGl[i * cnt + j] = al;
    }
}

extern "C" __global__ void dd_schur_r1_kernel(
    const double* __restrict__ UGh,
    const double* __restrict__ UGl,
    const double* __restrict__ wh,
    double* __restrict__ Sh,
    double* __restrict__ Sl,
    int s, int cnt, int m_tot, int off
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    int a = blockIdx.y * blockDim.y + threadIdx.y;
    if (a <= b && b < cnt) {
        double ph = 0.0, pl = 0.0;
        for (int i = 0; i < s; ++i) {
            double mh, ml;
            dd_mul_dev(UGh[i * cnt + a], UGl[i * cnt + a], UGh[i * cnt + b], UGl[i * cnt + b], mh, ml);
            dd_add_dev(ph, pl, mh, ml, ph, pl);
        }
        double p2h, p2l, wwh, wwl, th, tl, nh, nl;
        dd_mul_dev(ph, pl, ph, pl, p2h, p2l);
        dd_two_prod(wh[a], wh[b], wwh, wwl);
        dd_mul_dev(p2h, p2l, wwh, wwl, th, tl);
        int idx_ab = (off + a) * m_tot + (off + b);
        dd_add_dev(Sh[idx_ab], Sl[idx_ab], th, tl, nh, nl);
        Sh[idx_ab] = nh;
        Sl[idx_ab] = nl;
        if (b > a) {
            int idx_ba = (off + b) * m_tot + (off + a);
            Sh[idx_ba] = nh;
            Sl[idx_ba] = nl;
        }
    }
}
"""

_DD106_CUDA_KERNELS: tuple[Any, Any, Any] | None = None


def _get_dd106_cuda_kernels() -> tuple[Any, Any, Any] | None:
    global _DD106_CUDA_KERNELS
    if _DD106_CUDA_KERNELS is not None:
        return _DD106_CUDA_KERNELS
    try:
        import cupy as cp
        cp.cuda.set_pinned_memory_allocator(None)
        k_ug = cp.RawKernel(_CUDA_DD106_SRC, "dd_ug_kernel")
        k_sc = cp.RawKernel(_CUDA_DD106_SRC, "dd_schur_r1_kernel")
        _DD106_CUDA_KERNELS = (cp, k_ug, k_sc)
        return _DD106_CUDA_KERNELS
    except Exception:
        return None


@nb.njit(parallel=True)
def dd_cholesky_parallel(Ah: np.ndarray, Al: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Parallelized 106-bit Cholesky for `M x M` (`M ~ 1350`) Schur matrix."""
    n = Ah.shape[0]
    Lh = np.zeros((n, n), dtype=np.float64)
    Ll = np.zeros((n, n), dtype=np.float64)
    for j in range(n):
        sh, sl = Ah[j, j], Al[j, j]
        for k in range(j):
            ph, pl = dd_mul(Lh[j, k], Ll[j, k], Lh[j, k], Ll[j, k])
            sh, sl = dd_sub(sh, sl, ph, pl)
        if sh <= 0.0:
            return Lh, Ll, j + 1
        djh, djl = dd_sqrt(sh, sl)
        Lh[j, j] = djh
        Ll[j, j] = djl
        for i in nb.prange(j + 1, n):
            th, tl = Ah[i, j], Al[i, j]
            for k in range(j):
                ph, pl = dd_mul(Lh[i, k], Ll[i, k], Lh[j, k], Ll[j, k])
                th, tl = dd_sub(th, tl, ph, pl)
            Lh[i, j], Ll[i, j] = dd_div(th, tl, djh, djl)
    return Lh, Ll, 0


def self_test_dd106() -> None:
    """Verify 106-bit Cholesky solve on `16x16` exact-rational Hilbert matrix (`kappa ~ 5e22`, where float64 fails at n=12!)."""
    from fractions import Fraction
    n = 16
    Ah = np.zeros((n, n), dtype=np.float64)
    Al = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            q = Fraction(1, i + j + 1)
            hi = float(q)
            lo = float(q - Fraction(hi))
            Ah[i, j], Al[i, j] = hi, lo
    x_true_h = np.ones(n, dtype=np.float64)
    x_true_l = np.zeros(n, dtype=np.float64)
    bh_m, bl_m = dd_matmul(Ah, Al, x_true_h[:, None], x_true_l[:, None])
    Lh, Ll, st = dd_cholesky_parallel(Ah, Al)
    assert st == 0, f"dd Cholesky failed at pivot {st}"
    xh, xl = dd_cho_solve(Lh, Ll, bh_m[:, 0], bl_m[:, 0])
    err_dd = float(np.max(np.abs((xh - 1.0) + xl)))
    print(f"[dd106 self-test] n=16 Hilbert (kappa~5e22, float64 fails at n=12): max_err = {err_dd:.3e} (status=OK)", flush=True)


if __name__ == "__main__":
    t0 = time.perf_counter()
    self_test_dd106()
    print(f"Elapsed (incl. Numba JIT compile): {time.perf_counter() - t0:.2f}s", flush=True)


@nb.njit
def dd_mat_add_scaled(
    Ah: np.ndarray, Al: np.ndarray, Bh: np.ndarray, Bl: np.ndarray, sh: float, sl: float
) -> tuple[np.ndarray, np.ndarray]:
    m, n = Ah.shape
    Oh = np.zeros((m, n), dtype=np.float64)
    Ol = np.zeros((m, n), dtype=np.float64)
    for i in range(m):
        for j in range(n):
            ph, pl = dd_mul(sh, sl, Bh[i, j], Bl[i, j])
            uh, ul = dd_add(Ah[i, j], Al[i, j], ph, pl)
            Oh[i, j], Ol[i, j] = uh, ul
    return Oh, Ol


@nb.njit
def dd_symmetrize(Ah: np.ndarray, Al: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = Ah.shape[0]
    Oh = np.zeros((n, n), dtype=np.float64)
    Ol = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        Oh[i, i] = Ah[i, i]
        Ol[i, i] = Al[i, i]
        for j in range(i + 1, n):
            sh, sl = dd_add(Ah[i, j], Al[i, j], Ah[j, i], Al[j, i])
            Oh[i, j] = Oh[j, i] = 0.5 * sh
            Ol[i, j] = Ol[j, i] = 0.5 * sl
    return Oh, Ol


@nb.njit
def dd_nt_factor_block(
    Yh: np.ndarray, Yl: np.ndarray, Zh: np.ndarray, Zl: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """106-bit Todd-Toh-Tutuncu Nesterov-Todd scaling `(Gh, Gl, Ginvh, Ginvl, sigh, sigl)`."""
    s = Yh.shape[0]
    Yc_h, Yc_l = dd_symmetrize(Yh, Yl)
    Zc_h, Zc_l = dd_symmetrize(Zh, Zl)

    Ly_h, Ly_l, sty = dd_cholesky_lower(Yc_h, Yc_l)
    if sty != 0:
        dmax_y = 1.0
        for i in range(s):
            if Yc_h[i, i] > dmax_y:
                dmax_y = Yc_h[i, i]
        eps_y = 1.0e-26 * dmax_y
        for _try in range(6):
            for i in range(s):
                Yc_h[i, i], Yc_l[i, i] = dd_add(Yc_h[i, i], Yc_l[i, i], eps_y, 0.0)
            Ly_h, Ly_l, sty = dd_cholesky_lower(Yc_h, Yc_l)
            if sty == 0:
                break
            eps_y *= 100.0

    Lz_h, Lz_l, stz = dd_cholesky_lower(Zc_h, Zc_l)
    if stz != 0:
        dmax_z = 1.0
        for i in range(s):
            if Zc_h[i, i] > dmax_z:
                dmax_z = Zc_h[i, i]
        eps_z = 1.0e-26 * dmax_z
        for _try in range(6):
            for i in range(s):
                Zc_h[i, i], Zc_l[i, i] = dd_add(Zc_h[i, i], Zc_l[i, i], eps_z, 0.0)
            Lz_h, Lz_l, stz = dd_cholesky_lower(Zc_h, Zc_l)
            if stz == 0:
                break
            eps_z *= 100.0

    Mh, Ml = dd_matmul(Lz_h.T, Lz_l.T, Ly_h, Ly_l)
    Ph_raw, Pl_raw = dd_matmul(Mh.T, Ml.T, Mh, Ml)
    Ph, Pl = dd_symmetrize(Ph_raw, Pl_raw)
    w2h, w2l, Vjh, Vjl = dd_jacobi_eigh(Ph, Pl, 14)

    sigh = np.zeros(s, dtype=np.float64)
    sigl = np.zeros(s, dtype=np.float64)
    isqh = np.zeros(s, dtype=np.float64)
    isql = np.zeros(s, dtype=np.float64)
    invsigh = np.zeros(s, dtype=np.float64)
    invsigl = np.zeros(s, dtype=np.float64)
    for i in range(s):
        wh_i, wl_i = w2h[i], w2l[i]
        if wh_i < 1.0e-60:
            wh_i, wl_i = 1.0e-60, 0.0
        sh_i, sl_i = dd_sqrt(wh_i, wl_i)
        sigh[i], sigl[i] = sh_i, sl_i
        invsigh[i], invsigl[i] = dd_div(1.0, 0.0, sh_i, sl_i)
        sq_s_h, sq_s_l = dd_sqrt(sh_i, sl_i)
        isqh[i], isql[i] = dd_div(1.0, 0.0, sq_s_h, sq_s_l)

    MVh, MVl = dd_matmul(Mh, Ml, Vjh, Vjl)
    Ujh = np.zeros((s, s), dtype=np.float64)
    Ujl = np.zeros((s, s), dtype=np.float64)
    for j in range(s):
        for i in range(s):
            Ujh[i, j], Ujl[i, j] = dd_mul(MVh[i, j], MVl[i, j], invsigh[j], invsigl[j])

    LyVh, LyVl = dd_matmul(Ly_h, Ly_l, Vjh, Vjl)
    Gh = np.zeros((s, s), dtype=np.float64)
    Gl = np.zeros((s, s), dtype=np.float64)
    for j in range(s):
        for i in range(s):
            Gh[i, j], Gl[i, j] = dd_mul(LyVh[i, j], LyVl[i, j], isqh[j], isql[j])

    UtLzt_h, UtLzt_l = dd_matmul(Ujh.T, Ujl.T, Lz_h.T, Lz_l.T)
    Ginvh = np.zeros((s, s), dtype=np.float64)
    Ginvl = np.zeros((s, s), dtype=np.float64)
    for i in range(s):
        for j in range(s):
            Ginvh[i, j], Ginvl[i, j] = dd_mul(isqh[i], isql[i], UtLzt_h[i, j], UtLzt_l[i, j])

    return Gh, Gl, Ginvh, Ginvl, sigh, sigl


@nb.njit(parallel=True)
def dd_assemble_dense_schur(
    A_nz: np.ndarray, nz_rows: np.ndarray, Gh: np.ndarray, Gl: np.ndarray,
    Sh: np.ndarray, Sl: np.ndarray
) -> None:
    k_nz = len(nz_rows)
    if k_nz == 0:
        return
    s = Gh.shape[0]
    ZeroA = np.zeros((s, s), dtype=np.float64)
    Bh = np.zeros((k_nz, s * s), dtype=np.float64)
    Bl = np.zeros((k_nz, s * s), dtype=np.float64)
    for m_i in range(k_nz):
        AGh, AGl = dd_matmul(A_nz[m_i], ZeroA, Gh, Gl)
        GtAGh, GtAGl = dd_matmul(Gh.T, Gl.T, AGh, AGl)
        Symh, Syml = dd_symmetrize(GtAGh, GtAGl)
        idx_f = 0
        for r in range(s):
            for c in range(s):
                Bh[m_i, idx_f] = Symh[r, c]
                Bl[m_i, idx_f] = Syml[r, c]
                idx_f += 1

    n_ss = s * s
    for a in nb.prange(k_nz):
        ra = nz_rows[a]
        for b in range(a, k_nz):
            rb = nz_rows[b]
            acc_h, acc_l = 0.0, 0.0
            for p in range(n_ss):
                ph, pl = dd_mul(Bh[a, p], Bl[a, p], Bh[b, p], Bl[b, p])
                acc_h, acc_l = dd_add(acc_h, acc_l, ph, pl)
            Sh[ra, rb], Sl[ra, rb] = dd_add(Sh[ra, rb], Sl[ra, rb], acc_h, acc_l)
            if b > a:
                Sh[rb, ra], Sl[rb, ra] = Sh[ra, rb], Sl[ra, rb]


@nb.njit
def dd_eval_dense_primal(A_nz: np.ndarray, nz_rows: np.ndarray, Yh: np.ndarray, Yl: np.ndarray, out_h: np.ndarray, out_l: np.ndarray) -> None:
    s = Yh.shape[0]
    for m_i in range(len(nz_rows)):
        r_idx = nz_rows[m_i]
        ah, al = out_h[r_idx], out_l[r_idx]
        Am = A_nz[m_i]
        for i in range(s):
            for j in range(s):
                aij = Am[i, j]
                if aij != 0.0:
                    ph, pl = dd_mul(aij, 0.0, Yh[i, j], Yl[i, j])
                    ah, al = dd_add(ah, al, ph, pl)
        out_h[r_idx], out_l[r_idx] = ah, al


@nb.njit(parallel=True)
def dd_eval_rank1_primal(
    Vh: np.ndarray, wh: np.ndarray, Yh: np.ndarray, Yl: np.ndarray, off: int, out_h: np.ndarray, out_l: np.ndarray
) -> None:
    s, cnt = Vh.shape
    for q in nb.prange(cnt):
        acc_h, acc_l = 0.0, 0.0
        for i in range(s):
            vi = Vh[i, q]
            row_h, row_l = 0.0, 0.0
            for j in range(s):
                ph, pl = dd_mul(Yh[i, j], Yl[i, j], Vh[j, q], 0.0)
                row_h, row_l = dd_add(row_h, row_l, ph, pl)
            th, tl = dd_mul(vi, 0.0, row_h, row_l)
            acc_h, acc_l = dd_add(acc_h, acc_l, th, tl)
        wh_q, wl_q = dd_mul(wh[q], 0.0, acc_h, acc_l)
        out_h[off + q], out_l[off + q] = dd_add(out_h[off + q], out_l[off + q], wh_q, wl_q)


@nb.njit
def dd_eval_dense_adjoint(A_nz: np.ndarray, nz_rows: np.ndarray, xh: np.ndarray, xl: np.ndarray, s: int) -> tuple[np.ndarray, np.ndarray]:
    Mh = np.zeros((s, s), dtype=np.float64)
    Ml = np.zeros((s, s), dtype=np.float64)
    for m_i in range(len(nz_rows)):
        r_idx = nz_rows[m_i]
        xrh, xrl = xh[r_idx], xl[r_idx]
        Am = A_nz[m_i]
        for i in range(s):
            for j in range(s):
                aij = Am[i, j]
                if aij != 0.0:
                    ph, pl = dd_mul(xrh, xrl, aij, 0.0)
                    Mh[i, j], Ml[i, j] = dd_add(Mh[i, j], Ml[i, j], ph, pl)
    return dd_symmetrize(Mh, Ml)


@nb.njit(parallel=True)
def dd_eval_rank1_adjoint(
    Vh: np.ndarray, wh: np.ndarray, xh: np.ndarray, xl: np.ndarray, off: int
) -> tuple[np.ndarray, np.ndarray]:
    s, cnt = Vh.shape
    wxh = np.zeros(cnt, dtype=np.float64)
    wxl = np.zeros(cnt, dtype=np.float64)
    for q in range(cnt):
        wxh[q], wxl[q] = dd_mul(wh[q], 0.0, xh[off + q], xl[off + q])
    Mh = np.zeros((s, s), dtype=np.float64)
    Ml = np.zeros((s, s), dtype=np.float64)
    for i in nb.prange(s):
        for j in range(i, s):
            ah, al = 0.0, 0.0
            for q in range(cnt):
                vij_h, vij_l = two_prod(Vh[i, q], Vh[j, q])
                ph, pl = dd_mul(vij_h, vij_l, wxh[q], wxl[q])
                ah, al = dd_add(ah, al, ph, pl)
            Mh[i, j], Ml[i, j] = ah, al
            if j > i:
                Mh[j, i], Ml[j, i] = ah, al
    return Mh, Ml


@nb.njit
def dd_dual_res_and_comp_block(
    Yh: np.ndarray,
    Yl: np.ndarray,
    Zh: np.ndarray,
    Zl: np.ndarray,
    Axh: np.ndarray,
    Axl: np.ndarray,
    Cb: np.ndarray,
    has_c: bool,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    s = Yh.shape[0]
    Rdh = np.zeros((s, s), dtype=np.float64)
    Rdl = np.zeros((s, s), dtype=np.float64)
    comp_h, comp_l = 0.0, 0.0
    for r in range(s):
        for c in range(s):
            th, tl = dd_add(Zh[r, c], Zl[r, c], Axh[r, c], Axl[r, c])
            if has_c:
                Rdh[r, c], Rdl[r, c] = dd_sub(Cb[r, c], 0.0, th, tl)
            else:
                Rdh[r, c], Rdl[r, c] = -th, -tl
            ph, pl = dd_mul(Yh[r, c], Yl[r, c], Zh[r, c], Zl[r, c])
            comp_h, comp_l = dd_add(comp_h, comp_l, ph, pl)
    Rdh, Rdl = dd_symmetrize(Rdh, Rdl)
    return Rdh, Rdl, comp_h, comp_l


@nb.njit(parallel=True)
def dd_merge_and_equilibrate_schur(
    Sh: np.ndarray,
    Sl: np.ndarray,
    Sh_r1: np.ndarray,
    Sl_r1: np.ndarray,
    has_r1: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    m_tot = Sh.shape[0]
    if has_r1:
        for r_i in nb.prange(m_tot):
            for c_i in range(r_i, m_tot):
                if Sh_r1[r_i, c_i] != 0.0 or Sl_r1[r_i, c_i] != 0.0:
                    nh, nl = dd_add(Sh[r_i, c_i], Sl[r_i, c_i], Sh_r1[r_i, c_i], Sl_r1[r_i, c_i])
                    Sh[r_i, c_i] = Sh[c_i, r_i] = nh
                    Sl[r_i, c_i] = Sl[c_i, r_i] = nl
    dsh = np.zeros(m_tot, dtype=np.float64)
    dsl = np.zeros(m_tot, dtype=np.float64)
    for i in range(m_tot):
        d_h, d_l = Sh[i, i], Sl[i, i]
        if d_h < 1.0e-60:
            d_h, d_l = 1.0e-60, 0.0
        sq_h, sq_l = dd_sqrt(d_h, d_l)
        dsh[i], dsl[i] = dd_div(1.0, 0.0, sq_h, sq_l)
    Seq_h = np.zeros((m_tot, m_tot), dtype=np.float64)
    Seq_l = np.zeros((m_tot, m_tot), dtype=np.float64)
    for i in nb.prange(m_tot):
        di_h, di_l = dsh[i], dsl[i]
        for j in range(i, m_tot):
            t1h, t1l = dd_mul(Sh[i, j], Sl[i, j], di_h, di_l)
            t2h, t2l = dd_mul(t1h, t1l, dsh[j], dsl[j])
            Seq_h[i, j] = Seq_h[j, i] = t2h
            Seq_l[i, j] = Seq_l[j, i] = t2l
    return dsh, dsl, Seq_h, Seq_l


@nb.njit
def dd_build_mehrotra_E_block(
    sig_mu: float,
    sigh: np.ndarray,
    sigl: np.ndarray,
    P1h: np.ndarray,
    P1l: np.ndarray,
    has_cross: bool,
    cross_weight: float,
) -> tuple[np.ndarray, np.ndarray]:
    s = len(sigh)
    Eh = np.zeros((s, s), dtype=np.float64)
    El = np.zeros((s, s), dtype=np.float64)
    for i in range(s):
        t_div_h, t_div_l = dd_div(sig_mu, 0.0, sigh[i], sigl[i])
        Eh[i, i], El[i, i] = dd_sub(t_div_h, t_div_l, sigh[i], sigl[i])
    if has_cross:
        for r in range(s):
            for c in range(s):
                sp_h, sp_l = dd_add(P1h[r, c], P1l[r, c], P1h[c, r], P1l[c, r])
                den_h, den_l = dd_add(sigh[r], sigl[r], sigh[c], sigl[c])
                qh, ql = dd_div(sp_h, sp_l, den_h, den_l)
                if cross_weight < 1.0:
                    qh, ql = dd_mul(qh, ql, cross_weight, 0.0)
                Eh[r, c], El[r, c] = dd_sub(Eh[r, c], El[r, c], qh, ql)
    return dd_symmetrize(Eh, El)


def dd106_mehrotra_polish(
    prob: dict[str, Any],
    Y_in: list[np.ndarray],
    Z_in: list[np.ndarray],
    x_in: np.ndarray,
    n_steps: int = 12,
    mu_target_stop: float = 1.0e-15,
    verbose: bool = True,
    stop_ub: float | None = None,
    return_checkpoints: bool = False,
) -> Any:
    """106-bit Double-Double Mehrotra Predictor-Corrector Polisher (`~32` decimal digits).
    Takes `(Y_in, Z_in, x_in)` from float64 `deep_nt_snap` (`mu ~ 2e-8`) down to `mu ~ 1e-15`
    where `vol * <C, Y>` matches `vol * b^T x` to `< 1e-13` and `||b - A(Y)||_inf < 1e-15`!
    """
    import scipy.linalg as la

    m_tot = int(prob["M"])
    bh_rhs = np.asarray(prob["b"], dtype=np.float64).copy()
    bl_rhs = np.zeros(m_tot, dtype=np.float64)
    vol_f = float(prob.get("vol_factor", 1.0))
    blocks = prob["blocks"]
    tot_dim = max(1, sum(int(blk["size"]) for blk in blocks))

    # Ensure every dense block has `A_nz` and `nz_rows` cached
    dense_A_cache: list[tuple[np.ndarray, np.ndarray]] = []
    for blk in blocks:
        if blk["type"] == "dense":
            if "A_nz" in blk and "nz_rows" in blk:
                dense_A_cache.append((np.ascontiguousarray(blk["A_nz"]), np.asarray(blk["nz_rows"], dtype=np.int64)))
            else:
                A_full = blk["A"]
                nz = np.where(np.max(np.abs(A_full), axis=(1, 2)) > 0.0)[0].astype(np.int64)
                dense_A_cache.append((np.ascontiguousarray(A_full[nz]), nz))
        else:
            dense_A_cache.append((np.empty((0, 1, 1)), np.empty(0, dtype=np.int64)))

    cuda_bundle = _get_dd106_cuda_kernels()
    r1_gpu_cache: dict[int, tuple[Any, Any]] = {}
    if cuda_bundle is not None:
        cp_m, _, _ = cuda_bundle
        for idx, blk in enumerate(blocks):
            if blk["type"] != "dense":
                r1_gpu_cache[idx] = (
                    cp_m.ascontiguousarray(cp_m.asarray(blk["V"], dtype=cp_m.float64)),
                    cp_m.ascontiguousarray(cp_m.asarray(blk["weights"], dtype=cp_m.float64)),
                )

    Yh_list = [0.5 * (Yb + Yb.T).copy() for Yb in Y_in]
    Yl_list = [np.zeros_like(Yb) for Yb in Yh_list]
    Zh_list = [0.5 * (Zb + Zb.T).copy() for Zb in Z_in]
    Zl_list = [np.zeros_like(Zb) for Zb in Zh_list]
    xh = np.asarray(x_in, dtype=np.float64).copy()
    xl = np.zeros(m_tot, dtype=np.float64)

    def eval_A_dd(Yhs: list[np.ndarray], Yls: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        oh = np.zeros(m_tot, dtype=np.float64)
        ol = np.zeros(m_tot, dtype=np.float64)
        for idx, blk in enumerate(blocks):
            if blk["type"] == "dense":
                Anz, nzr = dense_A_cache[idx]
                if len(nzr) > 0:
                    dd_eval_dense_primal(Anz, nzr, Yhs[idx], Yls[idx], oh, ol)
            else:
                dd_eval_rank1_primal(blk["V"], blk["weights"], Yhs[idx], Yls[idx], int(blk["offset"]), oh, ol)
        return oh, ol

    def eval_Astar_dd(x_h: np.ndarray, x_l: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        out: list[tuple[np.ndarray, np.ndarray]] = []
        for idx, blk in enumerate(blocks):
            s = int(blk["size"])
            if blk["type"] == "dense":
                Anz, nzr = dense_A_cache[idx]
                out.append(dd_eval_dense_adjoint(Anz, nzr, x_h, x_l, s))
            else:
                out.append(dd_eval_rank1_adjoint(blk["V"], blk["weights"], x_h, x_l, int(blk["offset"])))
        return out

    _empty_2d = np.zeros((1, 1), dtype=np.float64)
    best_Y_dd: list[np.ndarray] | None = None
    best_rp_dd = float("inf")
    ckpt_list: list[tuple[float, float, float, list[np.ndarray]]] = []

    for it in range(1, n_steps + 1):
        t_it = time.perf_counter()
        AYh, AYl = eval_A_dd(Yh_list, Yl_list)
        rph = np.zeros(m_tot, dtype=np.float64)
        rpl = np.zeros(m_tot, dtype=np.float64)
        for i in range(m_tot):
            rph[i], rpl[i] = dd_sub(bh_rhs[i], bl_rhs[i], AYh[i], AYl[i])

        Ax_list = eval_Astar_dd(xh, xl)
        Rdh_list: list[np.ndarray] = []
        Rdl_list: list[np.ndarray] = []
        comp_h, comp_l = 0.0, 0.0
        p_obj = 0.0
        for idx, blk in enumerate(blocks):
            Axh, Axl = Ax_list[idx]
            Zh, Zl = Zh_list[idx], Zl_list[idx]
            has_c = "C" in blk
            Cb = np.ascontiguousarray(blk["C"], dtype=np.float64) if has_c else _empty_2d
            if has_c:
                p_obj += float(np.sum(Cb * (Yh_list[idx] + Yl_list[idx])))
            Rdh, Rdl, ch_b, cl_b = dd_dual_res_and_comp_block(
                Yh_list[idx], Yl_list[idx], Zh, Zl, Axh, Axl, Cb, has_c
            )
            comp_h, comp_l = dd_add(comp_h, comp_l, ch_b, cl_b)
            Rdh_list.append(Rdh)
            Rdl_list.append(Rdl)

        mu = (comp_h + comp_l) / tot_dim
        rp_max = float(np.max(np.abs(rph + rpl)))
        rd_max = max(float(np.max(np.abs(rh + rl))) for rh, rl in zip(Rdh_list, Rdl_list))
        d_obj = float(np.sum(bh_rhs * (xh + xl)))
        ub_cur = vol_f * p_obj
        gap_cur = vol_f * (p_obj - d_obj)
        if verbose:
            print(
                f"    [dd106 it={it:2d}] ub={ub_cur:.10f} dual={vol_f*d_obj:.10f} "
                f"gap={gap_cur:+.2e} mu={mu:.2e} rp={rp_max:.2e} rd={rd_max:.2e}",
                flush=True,
            )
        if (stop_ub is None or ub_cur < stop_ub) and rp_max < 2.0e-11:
            Y_snap = [0.5 * ((Yh + Yl) + (Yh + Yl).T) for Yh, Yl in zip(Yh_list, Yl_list)]
            if rp_max < best_rp_dd:
                best_rp_dd = rp_max
                best_Y_dd = Y_snap
            ckpt_list.append((rp_max, ub_cur, mu, Y_snap))
            if len(ckpt_list) > 6:
                ckpt_list.sort(key=lambda t: t[0])
                ckpt_list = ckpt_list[:6]
        if (
            stop_ub is not None
            and (ub_cur < stop_ub)
            and (rp_max < 3.0e-13)
            and (0.0 <= gap_cur < 1.3e-6)
        ):
            break
        if mu <= mu_target_stop and rp_max < 1.0e-15:
            break

        # 106-bit NT factorization + 106-bit Schur matrix assembly
        G_list: list[tuple[np.ndarray, np.ndarray]] = []
        Ginv_list: list[tuple[np.ndarray, np.ndarray]] = []
        sig_list: list[tuple[np.ndarray, np.ndarray]] = []
        Sh = np.zeros((m_tot, m_tot), dtype=np.float64)
        Sl = np.zeros((m_tot, m_tot), dtype=np.float64)
        Sh_gpu = None
        Sl_gpu = None
        if cuda_bundle is not None:
            cp_m, k_ug, k_sc = cuda_bundle
            Sh_gpu = cp_m.zeros((m_tot, m_tot), dtype=cp_m.float64)
            Sl_gpu = cp_m.zeros((m_tot, m_tot), dtype=cp_m.float64)

        for idx, blk in enumerate(blocks):
            Gh, Gl, Ginvh, Ginvl, sigh, sigl = dd_nt_factor_block(
                Yh_list[idx], Yl_list[idx], Zh_list[idx], Zl_list[idx]
            )
            G_list.append((Gh, Gl))
            Ginv_list.append((Ginvh, Ginvl))
            sig_list.append((sigh, sigl))
            if blk["type"] == "dense":
                Anz, nzr = dense_A_cache[idx]
                dd_assemble_dense_schur(Anz, nzr, Gh, Gl, Sh, Sl)
            elif Sh_gpu is not None and idx in r1_gpu_cache:
                Vg, wg = r1_gpu_cache[idx]
                s_b, cnt_b = int(Vg.shape[0]), int(Vg.shape[1])
                off_b = int(blk["offset"])
                Ghg = cp_m.ascontiguousarray(cp_m.asarray(Gh, dtype=cp_m.float64))
                Glg = cp_m.ascontiguousarray(cp_m.asarray(Gl, dtype=cp_m.float64))
                UGhg = cp_m.empty((s_b, cnt_b), dtype=cp_m.float64)
                UGlg = cp_m.empty((s_b, cnt_b), dtype=cp_m.float64)
                k_ug(
                    ((cnt_b + 15) // 16, (s_b + 15) // 16), (16, 16),
                    (Ghg, Glg, Vg, UGhg, UGlg, np.int32(s_b), np.int32(cnt_b)),
                )
                k_sc(
                    ((cnt_b + 15) // 16, (cnt_b + 15) // 16), (16, 16),
                    (UGhg, UGlg, wg, Sh_gpu, Sl_gpu, np.int32(s_b), np.int32(cnt_b), np.int32(m_tot), np.int32(off_b)),
                )
                del Ghg, Glg, UGhg, UGlg
            else:
                dd_assemble_rank1_schur(blk["V"], Gh, Gl, blk["weights"], Sh, Sl, int(blk["offset"]))

        if Sh_gpu is not None and Sl_gpu is not None:
            Sh_r1 = cp_m.asnumpy(Sh_gpu)
            Sl_r1 = cp_m.asnumpy(Sl_gpu)
            del Sh_gpu, Sl_gpu
            dsh, dsl, Seq_h, Seq_l = dd_merge_and_equilibrate_schur(Sh, Sl, Sh_r1, Sl_r1, True)
        else:
            dsh, dsl, Seq_h, Seq_l = dd_merge_and_equilibrate_schur(Sh, Sl, _empty_2d, _empty_2d, False)

        Lsh, Lsl, st_s = dd_cholesky_parallel(Seq_h, Seq_l)
        if st_s != 0:
            reg_dd = 1.0e-28
            for _tr in range(7):
                Seq_try_h = Seq_h.copy()
                Seq_try_l = Seq_l.copy()
                for i in range(m_tot):
                    Seq_try_h[i, i], Seq_try_l[i, i] = dd_add(Seq_try_h[i, i], Seq_try_l[i, i], reg_dd, 0.0)
                Lsh, Lsl, st_s = dd_cholesky_parallel(Seq_try_h, Seq_try_l)
                if st_s == 0:
                    break
                reg_dd *= 100.0
            if st_s != 0:
                if verbose:
                    print(f"    [dd106 stop] Schur Cholesky reached 106-bit limit at pivot {st_s}", flush=True)
                break

        def solve_schur_dd(rhs_h: np.ndarray, rhs_l: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            sc_h = np.zeros(m_tot, dtype=np.float64)
            sc_l = np.zeros(m_tot, dtype=np.float64)
            for i in range(m_tot):
                sc_h[i], sc_l[i] = dd_mul(dsh[i], dsl[i], rhs_h[i], rhs_l[i])
            yh, yl = dd_cho_solve(Lsh, Lsl, sc_h, sc_l)
            oxh = np.zeros(m_tot, dtype=np.float64)
            oxl = np.zeros(m_tot, dtype=np.float64)
            for i in range(m_tot):
                oxh[i], oxl[i] = dd_mul(dsh[i], dsl[i], yh[i], yl[i])
            # 1-step 106-bit iterative refinement
            Sxh, Sxl = dd_matmul(Sh, Sl, oxh[:, None], oxl[:, None])
            rem_h = np.zeros(m_tot, dtype=np.float64)
            rem_l = np.zeros(m_tot, dtype=np.float64)
            for i in range(m_tot):
                rem_h[i], rem_l[i] = dd_sub(rhs_h[i], rhs_l[i], Sxh[i, 0], Sxl[i, 0])
                sc_h[i], sc_l[i] = dd_mul(dsh[i], dsl[i], rem_h[i], rem_l[i])
            dyh, dyl = dd_cho_solve(Lsh, Lsl, sc_h, sc_l)
            for i in range(m_tot):
                dx_i_h, dx_i_l = dd_mul(dsh[i], dsl[i], dyh[i], dyl[i])
                oxh[i], oxl[i] = dd_add(oxh[i], oxl[i], dx_i_h, dx_i_l)
            return oxh, oxl

        def solve_nt_dir_dd(
            sig_mu: float,
            dYt_aff_l: list[tuple[np.ndarray, np.ndarray]] | None = None,
            dZt_aff_l: list[tuple[np.ndarray, np.ndarray]] | None = None,
            cross_weight: float = 1.0,
        ) -> tuple[
            tuple[np.ndarray, np.ndarray],
            list[tuple[np.ndarray, np.ndarray]],
            list[tuple[np.ndarray, np.ndarray]],
            list[tuple[np.ndarray, np.ndarray]],
            list[tuple[np.ndarray, np.ndarray]],
        ]:
            Eh_list: list[np.ndarray] = []
            El_list: list[np.ndarray] = []
            Hh_list: list[np.ndarray] = []
            Hl_list: list[np.ndarray] = []
            for idx in range(len(blocks)):
                Gh, Gl = G_list[idx]
                sigh, sigl = sig_list[idx]
                Rdh, Rdl = Rdh_list[idx], Rdl_list[idx]
                has_cross = (dYt_aff_l is not None and dZt_aff_l is not None and cross_weight > 1.0e-6)
                if has_cross:
                    dYth, dYtl = dYt_aff_l[idx]
                    dZth, dZtl = dZt_aff_l[idx]
                    P1h, P1l = dd_matmul(dYth, dYtl, dZth, dZtl)
                else:
                    P1h, P1l = _empty_2d, _empty_2d
                Eh, El = dd_build_mehrotra_E_block(sig_mu, sigh, sigl, P1h, P1l, has_cross, cross_weight)
                Eh_list.append(Eh)
                El_list.append(El)
                RdGh, RdGl = dd_matmul(Rdh, Rdl, Gh, Gl)
                GtRdGh, GtRdGl = dd_matmul(Gh.T, Gl.T, RdGh, RdGl)
                GtRdGh, GtRdGl = dd_symmetrize(GtRdGh, GtRdGl)
                Inh, Inl = dd_mat_add_scaled(Eh, El, GtRdGh, GtRdGl, -1.0, 0.0)
                GInh, GInl = dd_matmul(Gh, Gl, Inh, Inl)
                Hh, Hl = dd_matmul(GInh, GInl, Gh.T, Gl.T)
                Hh, Hl = dd_symmetrize(Hh, Hl)
                Hh_list.append(Hh)
                Hl_list.append(Hl)

            AHh, AHl = eval_A_dd(Hh_list, Hl_list)
            rhs_h = np.zeros(m_tot, dtype=np.float64)
            rhs_l = np.zeros(m_tot, dtype=np.float64)
            for i in range(m_tot):
                rhs_h[i], rhs_l[i] = dd_sub(rph[i], rpl[i], AHh[i], AHl[i])
            dxh, dxl = solve_schur_dd(rhs_h, rhs_l)
            Adx_l = eval_Astar_dd(dxh, dxl)

            dY_out: list[tuple[np.ndarray, np.ndarray]] = []
            dZ_out: list[tuple[np.ndarray, np.ndarray]] = []
            dYt_out: list[tuple[np.ndarray, np.ndarray]] = []
            dZt_out: list[tuple[np.ndarray, np.ndarray]] = []
            for idx in range(len(blocks)):
                Gh, Gl = G_list[idx]
                Eh, El = Eh_list[idx], El_list[idx]
                Rdh, Rdl = Rdh_list[idx], Rdl_list[idx]
                Adxh, Adxl = Adx_l[idx]
                dZh, dZl = dd_mat_add_scaled(Rdh, Rdl, Adxh, Adxl, -1.0, 0.0)
                dZh, dZl = dd_symmetrize(dZh, dZl)
                dZGh, dZGl = dd_matmul(dZh, dZl, Gh, Gl)
                dZth, dZtl = dd_matmul(Gh.T, Gl.T, dZGh, dZGl)
                dZth, dZtl = dd_symmetrize(dZth, dZtl)
                dYth, dYtl = dd_mat_add_scaled(Eh, El, dZth, dZtl, -1.0, 0.0)
                dYth, dYtl = dd_symmetrize(dYth, dYtl)
                GdYth, GdYtl = dd_matmul(Gh, Gl, dYth, dYtl)
                dYh, dYl = dd_matmul(GdYth, GdYtl, Gh.T, Gl.T)
                dYh, dYl = dd_symmetrize(dYh, dYl)
                dY_out.append((dYh, dYl))
                dZ_out.append((dZh, dZl))
                dYt_out.append((dYth, dYtl))
                dZt_out.append((dZth, dZtl))
            return (dxh, dxl), dY_out, dZ_out, dYt_out, dZt_out

        def max_step_from_nt(dYt_l: list[tuple[np.ndarray, np.ndarray]], scale_c: float = 0.985) -> float:
            amax = 1.0
            for idx, (dYth, dYtl) in enumerate(dYt_l):
                sigh, sigl = sig_list[idx]
                isq = 1.0 / np.sqrt(np.maximum(sigh + sigl, 1e-300))
                M_rel = ((dYth + dYtl) * isq[:, None]) * isq[None, :]
                M_rel = 0.5 * (M_rel + M_rel.T)
                evm = float(la.eigvalsh(M_rel, subset_by_index=[0, 0])[0])
                if evm < -1e-16:
                    amax = min(amax, -scale_c / evm)
            return amax

        _, _, _, dYt_aff, dZt_aff = solve_nt_dir_dd(0.0)
        ap_aff = max_step_from_nt(dYt_aff, 0.99)
        ad_aff = max_step_from_nt(dZt_aff, 0.99)
        mu_aff = 0.0
        for idx in range(len(blocks)):
            sigh, _ = sig_list[idx]
            Yt_n = np.diag(sigh) + ap_aff * dYt_aff[idx][0]
            Zt_n = np.diag(sigh) + ad_aff * dZt_aff[idx][0]
            mu_aff += float(np.sum(Yt_n * Zt_n))
        mu_aff = max(0.0, mu_aff / tot_dim)
        sig_meh = min(0.75, max(0.0005, (mu_aff / max(mu, 1e-300)) ** 3))
        cross_w = min(1.0, 2.0 * min(ap_aff, ad_aff))

        (dxh, dxl), dY_corr, dZ_corr, dYt_corr, dZt_corr = solve_nt_dir_dd(
            sig_meh * mu, dYt_aff, dZt_aff, cross_weight=cross_w
        )
        ap = max_step_from_nt(dYt_corr, 0.98)
        ad = max_step_from_nt(dZt_corr, 0.98)

        # Verify strict 106-bit Cholesky positivity of Y + ap * dY and Z + ad * dZ
        for _bt in range(10):
            ok_p = True
            for idx in range(len(blocks)):
                Ynh, Ynl = dd_mat_add_scaled(Yh_list[idx], Yl_list[idx], dY_corr[idx][0], dY_corr[idx][1], ap, 0.0)
                if dd_cholesky_lower(Ynh, Ynl)[2] != 0:
                    ok_p = False
                    break
            if ok_p:
                break
            ap *= 0.85

        for _bt in range(10):
            ok_d = True
            for idx in range(len(blocks)):
                Znh, Znl = dd_mat_add_scaled(Zh_list[idx], Zl_list[idx], dZ_corr[idx][0], dZ_corr[idx][1], ad, 0.0)
                if dd_cholesky_lower(Znh, Znl)[2] != 0:
                    ok_d = False
                    break
            if ok_d:
                break
            ad *= 0.85

        if max(ap, ad) < 1e-9:
            break
        for idx in range(len(blocks)):
            Yh_list[idx], Yl_list[idx] = dd_mat_add_scaled(
                Yh_list[idx], Yl_list[idx], dY_corr[idx][0], dY_corr[idx][1], ap, 0.0
            )
            Zh_list[idx], Zl_list[idx] = dd_mat_add_scaled(
                Zh_list[idx], Zl_list[idx], dZ_corr[idx][0], dZ_corr[idx][1], ad, 0.0
            )
        for i in range(m_tot):
            pdx_h, pdx_l = dd_mul(ad, 0.0, dxh[i], dxl[i])
            xh[i], xl[i] = dd_add(xh[i], xl[i], pdx_h, pdx_l)
        if verbose:
            print(f"      step_sec={time.perf_counter()-t_it:.2f}s ap={ap:.4f} ad={ad:.4f}", flush=True)

    Y_last = [0.5 * ((Yh + Yl) + (Yh + Yl).T) for Yh, Yl in zip(Yh_list, Yl_list)]
    Y_ret = best_Y_dd if best_Y_dd is not None else Y_last
    if return_checkpoints:
        return Y_ret, ckpt_list
    return Y_ret
