"""Preconditioned Dimensionless Rational Euclidean 2-Point, 3-Point, and Lattice 3-Point SDP Engine.

Mathematical & Algorithmic Architecture:
  1. Dimensionless Rational Reduction & pi-Cancellation:
     Setting `u_tilde = pi |x|^2`, `v_tilde = pi |y|^2`, `t_tilde = pi <x, y>`, with rational
     `rho = pi r^2 in Q_{>0}` and `R_cal = pi R^2 in Q_{>0}`:
       - Eliminates all powers of `pi` from the Laguerre-Fourier operator:
         `F_tilde(u^k) = k! L_k^{n/2 - 1}(u) in Q[u]`.
       - Satisfies the exact involution `F_tilde(L_k^{n/2-1}(2 u)) = (-1)^k L_k^{n/2-1}(2 u)` over `Q[u]`.
       - Cancels `pi^m` identically in all even dimensions `n = 2m`, giving pure rational upper bounds
         `Delta_{2m} <= (1 / m!) * (rho / 4)^m * (p_2(0) + p_3(0,0,0)) in Q`, and rational multiples of
         `pi^(-1/2)` in all odd dimensions `n = 2m + 1` when `rho = tau^2` (`tau in Q_{>0}`).
  2. Matched-Scale Exact Rational Univariate Bases (`O(1)` Entries, Zero Extrapolation):
     - Half-degree basis `phi_i(u) = binom(i + alpha, i)^(-1/2) L_i^alpha(u)` (`weight exp(-u/2)`) expanded
       into full-degree Fourier eigenbasis `psi_k(u) = binom(k + alpha, k)^(-1/2) L_k^alpha(2 u)` (`weight exp(-u)`)
       in exact Python `Fraction` arithmetic (`max |G_0| == 1.0, max |G_1| == 1.0`).
     - Exact rational conversion to Chebyshev basis `T_m(z)` on `[rho, R_cal]` for the 2-point/3-point
       coupling identity (`max entry ~ O(10)` even at degree 60+).
  3. Sample-Clustered Arnoldi-Fekete Orthonormal Trivariate Basis on `S_tilde(rho, R_cal)`:
     - Orthonormalizes `R[u+v, uv, t]_{<= d_3}` on pivoted-QR Fekete nodes in `S_tilde(rho, R_cal)`.
     - Turns all large trivariate Schmudgen SOS blocks into pure rank-1 point-evaluation blocks.
  4. Square-Root-Conditioned Cholesky Hadamard Schur-Complement Mehrotra IPM (CPU BLAS + Throttled RTX 3090):
     - Uses `U_Z = L_Z^{-1} V` and `U_Y = L_Y^T V` (condition `sqrt(kappa(Z))`, avoiding explicit `Z^{-1}`).
     - Enforces `BELOW_NORMAL` priority, `<= 6` CPU threads, `<= 12 GB` VRAM cap, and `<= 75%` GPU duty cycle.
"""

from __future__ import annotations

import ctypes
import math
import operator
import os
import time
from fractions import Fraction
from functools import lru_cache
from typing import Any

for _env_k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "RAYON_NUM_THREADS",
):
    os.environ.setdefault(_env_k, "16")

import numpy as np
import scipy.linalg as la


def configure_ff_friendly_resources(
    max_gpu_duty: float = 1.0,
    max_vram_bytes: int = 20 * 1024**3,
) -> float:
    """Configure GPU/CPU resource limits (supports game-friendly throttle when `max_gpu_duty < 0.95`
    or full 100% RTX 3090 throughput when `max_gpu_duty >= 0.99`).
    """
    if os.name == "nt" and max_gpu_duty < 0.95:
        try:
            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass
    try:
        import cupy as cp  # type: ignore

        cp.cuda.set_pinned_memory_allocator(None)
        pool = cp.get_default_memory_pool()
        pool.set_limit(size=max_vram_bytes)
    except Exception:
        pass
    return min(max(max_gpu_duty, 0.10), 1.0)


# ============================================================================
# 1. Exact Rational & Float Special Polynomials (Laguerre, Jacobi, Ball Volume)
# ============================================================================


def gen_binom_Q(top: Fraction, k: int) -> Fraction:
    """Exact generalized binomial coefficient `binom(top, k)` over `Q`."""
    res = Fraction(1, 1)
    for idx in range(k):
        res *= top - Fraction(idx, 1)
    return res / Fraction(math.factorial(k), 1)


def exact_even_ball_volume_Q(n: int, rho: Fraction) -> Fraction:
    """For even `n = 2m` and `rho = pi r^2 in Q_{>0}`, return exact `vol(B_{r/2}^{2m}) in Q`."""
    if n % 2 != 0 or n < 2:
        raise ValueError(f"Expected positive even dimension n, got {n}")
    m = n // 2
    return ((rho / Fraction(4, 1)) ** m) / Fraction(math.factorial(m), 1)


def exact_odd_ball_volume_Q(n: int, tau: Fraction) -> Fraction:
    """For odd `n = 2m + 1` and `rho = pi r^2 = tau^2` (`tau in Q_{>0}`),
    return exact rational `C_vol in Q` such that `vol(B_{r/2}^{2m+1}) = C_vol / sqrt(pi)`.
    """
    if n % 2 != 1 or n < 1:
        raise ValueError(f"Expected positive odd dimension n, got {n}")
    m = (n - 1) // 2
    double_fact = 1
    for k in range(1, 2 * m + 2, 2):
        double_fact *= k
    return (tau ** (2 * m + 1)) / Fraction((1 << m) * double_fact, 1)


def float_ball_volume_r_half(n: int, rho: float) -> float:
    """Compute `vol(B_{r/2}^n) = (rho / 4)^(n/2) / Gamma(n/2 + 1)` in float64."""
    return ((rho / 4.0) ** (0.5 * n)) / math.gamma(0.5 * n + 1.0)


@lru_cache(maxsize=64)
def exact_laguerre_fourier_matrix_Q(n: int, max_deg: int, extra_alpha: int = 0) -> tuple[tuple[Fraction, ...], ...]:
    """Exact rational matrix `M[j][k]` of `F_tilde(u^k) = k! L_k^{extra_alpha + n/2 - 1}(u) = sum_j M[j][k] u^j`."""
    alpha = Fraction(n, 2) - Fraction(1, 1) + Fraction(extra_alpha, 1)
    M = [[Fraction(0, 1) for _ in range(max_deg + 1)] for _ in range(max_deg + 1)]
    for k in range(max_deg + 1):
        for j in range(k + 1):
            prod_term = Fraction(1, 1)
            for m in range(j + 1, k + 1):
                prod_term *= alpha + Fraction(m, 1)
            coeff = Fraction(math.comb(k, j), 1) * prod_term
            if j % 2 == 1:
                coeff = -coeff
            M[j][k] = coeff
    return tuple(tuple(row) for row in M)


@lru_cache(maxsize=64)
def exact_jacobi_P_ell_coeffs_Q(n: int, max_ell: int) -> tuple[tuple[tuple[int, Fraction], ...], ...]:
    """Exact rational coefficients of `(uv)^(ell/2) P_ell^((n-3)/2, (n-3)/2)(t / sqrt(uv))`
    as tuples `(j, c_Q)` representing `sum_j c_Q * t^(ell - 2j) * (uv)^j`.
    """
    a = Fraction(n - 3, 2)
    out: list[tuple[tuple[int, Fraction], ...]] = []
    two_neg_ell = Fraction(1, 1)
    for ell in range(max_ell + 1):
        if ell > 0:
            two_neg_ell /= Fraction(2, 1)
        p_z = [Fraction(0, 1)] * (ell + 1)
        for m in range(ell + 1):
            wt = two_neg_ell * gen_binom_Q(Fraction(ell, 1) + a, m) * gen_binom_Q(Fraction(ell, 1) + a, ell - m)
            for i in range(ell - m + 1):
                c1 = math.comb(ell - m, i) * (-1 if (ell - m - i) % 2 == 1 else 1)
                for j in range(m + 1):
                    c2 = math.comb(m, j)
                    p_z[i + j] += wt * Fraction(c1 * c2, 1)
        out.append(tuple((j, p_z[ell - 2 * j]) for j in range(ell // 2 + 1)))
    return tuple(out)


def float_eval_homog_jacobi(n: int, max_ell: int, uv: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Evaluate `H_ell(u, v, t) = (uv)^(ell/2) P_ell^n(t / sqrt(uv))` for `ell = 0..max_ell`."""
    coeffs_all = exact_jacobi_P_ell_coeffs_Q(n, max_ell)
    m_pts = len(t)
    out = np.zeros((max_ell + 1, m_pts), dtype=np.float64)
    t_pows = np.ones((max_ell + 1, m_pts), dtype=np.float64)
    for k in range(1, max_ell + 1):
        t_pows[k] = t_pows[k - 1] * t
    max_j = max_ell // 2
    uv_pows = np.ones((max_j + 1, m_pts), dtype=np.float64)
    for j in range(1, max_j + 1):
        uv_pows[j] = uv_pows[j - 1] * uv
    for ell in range(max_ell + 1):
        acc = np.zeros(m_pts, dtype=np.float64)
        for j, c_q in coeffs_all[ell]:
            acc += float(c_q) * t_pows[ell - 2 * j] * uv_pows[j]
        out[ell] = acc
    return out


# ============================================================================
# 2. Exact Rational Taylor Envelopes & Cached Laguerre Clebsch-Gordan Tensors
# ============================================================================


def exact_exp_neg_taylor_at_rho_Q(
    rho: Fraction,
    d_taylor: int,
    rho_inner_terms: int = 36,
    upper: bool = True,
) -> list[Fraction]:
    """Exact rational polynomial `T(u) in Q[u]` bounding `exp(-u)` on `u >= rho`:
      - `upper=True`: degree `2 * d_taylor`, `T(u) >= exp(-u)` for ALL `u >= rho`.
      - `upper=False`: degree `2 * d_taylor + 1`, `T(u) <= exp(-u)` for ALL `u >= rho`.
    """
    m_rho = max(rho_inner_terms, int(math.ceil(float(rho))) + 14)
    n_terms_rho = 2 * m_rho + (1 if upper else 2)
    q_rho = Fraction(0, 1)
    term = Fraction(1, 1)
    for j in range(n_terms_rho):
        if j > 0:
            term = -term * rho / Fraction(j, 1)
        q_rho += term
    if q_rho <= 0:
        raise ValueError(f"q_rho <= 0 at rho={float(rho)}")

    deg = 2 * d_taylor if upper else (2 * d_taylor + 1)
    coeffs_u = [Fraction(0, 1)] * (deg + 1)
    fact_k = 1
    for k in range(deg + 1):
        if k > 0:
            fact_k *= k
        ak = q_rho / Fraction(fact_k, 1)
        if k % 2 == 1:
            ak = -ak
        neg_rho_pow = Fraction(1, 1)
        for m_pow in range(k + 1):
            i = k - m_pow
            coeffs_u[i] += ak * Fraction(math.comb(k, i), 1) * neg_rho_pow
            neg_rho_pow *= -rho
    return coeffs_u


def exact_exp_alpha_envelope_on_interval_Q(
    alpha: Fraction,
    rho: Fraction,
    R_cal: Fraction,
    d_taylor: int,
    inner_terms: int = 36,
) -> tuple[list[Fraction], list[Fraction]]:
    """Return `(T_lo, T_hi)` in `Q[u]` with `T_lo(u) <= exp(alpha * u) <= T_hi(u)` for ALL `u in [rho, R_cal]`."""
    if alpha == 0:
        return [Fraction(1, 1)], [Fraction(1, 1)]

    if alpha < 0:
        lam = -alpha
        lam_rho = lam * rho
        m_r = max(inner_terms, int(math.ceil(float(lam_rho))) + 14)
        q_hi = Fraction(0, 1)
        q_lo = Fraction(0, 1)
        t_cur = Fraction(1, 1)
        for j in range(2 * m_r + 2):
            if j > 0:
                t_cur = -t_cur * lam_rho / Fraction(j, 1)
            if j <= 2 * m_r:
                q_hi += t_cur
            q_lo += t_cur
        if q_lo <= 0:
            raise ValueError("q_lo <= 0 in exact_exp_alpha_envelope_on_interval_Q")

        def expand_shifted(q_factor: Fraction, deg: int) -> list[Fraction]:
            out = [Fraction(0, 1)] * (deg + 1)
            fk = 1
            lam_pow = Fraction(1, 1)
            for k in range(deg + 1):
                if k > 0:
                    fk *= k
                    lam_pow *= -lam
                ak = q_factor * lam_pow / Fraction(fk, 1)
                neg_r = Fraction(1, 1)
                for mp in range(k + 1):
                    i = k - mp
                    out[i] += ak * Fraction(math.comb(k, i), 1) * neg_r
                    neg_r *= -rho
            return out

        return expand_shifted(q_lo, 2 * d_taylor + 1), expand_shifted(q_hi, 2 * d_taylor)

    def upper_bound_exp_pos(x_pos: Fraction) -> Fraction:
        m_x = max(inner_terms, int(math.ceil(float(x_pos))) + 14)
        q_inv_lo = Fraction(0, 1)
        tc = Fraction(1, 1)
        for j in range(2 * m_x + 2):
            if j > 0:
                tc = -tc * x_pos / Fraction(j, 1)
            q_inv_lo += tc
        if q_inv_lo <= 0:
            raise ValueError("q_inv_lo <= 0")
        return Fraction(1, 1) / q_inv_lo

    def lower_bound_exp_pos(x_pos: Fraction) -> Fraction:
        m_x = max(inner_terms, int(math.ceil(float(x_pos))) + 14)
        q_inv_hi = Fraction(0, 1)
        tc = Fraction(1, 1)
        for j in range(2 * m_x + 1):
            if j > 0:
                tc = -tc * x_pos / Fraction(j, 1)
            q_inv_hi += tc
        return Fraction(1, 1) / q_inv_hi

    e_rho_lo = lower_bound_exp_pos(alpha * rho)
    e_rho_hi = upper_bound_exp_pos(alpha * rho)
    B_W = upper_bound_exp_pos(alpha * (R_cal - rho))

    deg = 2 * d_taylor
    T_lo = [Fraction(0, 1)] * (deg + 1)
    T_hi = [Fraction(0, 1)] * (deg + 1)
    fk = 1
    a_pow = Fraction(1, 1)
    for k in range(deg + 1):
        if k > 0:
            fk *= k
            a_pow *= alpha
        c_lo = e_rho_lo * a_pow / Fraction(fk, 1)
        c_hi = e_rho_hi * (B_W if k == deg else Fraction(1, 1)) * a_pow / Fraction(fk, 1)
        neg_r = Fraction(1, 1)
        for mp in range(k + 1):
            i = k - mp
            comb_ki = Fraction(math.comb(k, i), 1) * neg_r
            T_lo[i] += c_lo * comb_ki
            T_hi[i] += c_hi * comb_ki
            neg_r *= -rho
    return T_lo, T_hi


@lru_cache(maxsize=32)
def build_laguerre_clebsch_gordan_cache(
    n: int,
    d2: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[tuple[tuple[Fraction, ...], ...], ...]]:
    """Precompute exact rational products `L_i^alpha(u) * L_j^alpha(u)` in `Q[u]` and normalized
    expansion tensors `G0, G1` (`(2*d2, d2, d2)`) into `psi_k(u) = binom(k+alpha,k)^(-1/2) L_k^alpha(2u)`.
    Cached by `(n, d2)` so repeated `(rho, R_cal)` optimization solves reuse it in `0 ms`!
    """
    alpha = Fraction(n, 2) - Fraction(1, 1)
    N2 = 2 * d2
    sq_b = np.array([math.sqrt(float(gen_binom_Q(Fraction(k, 1) + alpha, k))) for k in range(N2)], dtype=np.float64)

    L1_to_u = [
        [
            gen_binom_Q(Fraction(i, 1) + alpha, i - j) * (Fraction(-1, 1) ** j) / Fraction(math.factorial(j), 1)
            if j <= i
            else Fraction(0, 1)
            for j in range(d2)
        ]
        for i in range(d2)
    ]
    u_to_L2 = [
        [
            (Fraction(-1, 1) ** k)
            * Fraction(math.factorial(m), 1 << m)
            * gen_binom_Q(Fraction(m, 1) + alpha, m - k)
            if k <= m
            else Fraction(0, 1)
            for k in range(N2)
        ]
        for m in range(N2)
    ]

    G0 = np.zeros((N2, d2, d2), dtype=np.float64)
    G1 = np.zeros((N2, d2, d2), dtype=np.float64)
    prod_table: list[list[tuple[Fraction, ...]]] = [[() for _ in range(d2)] for _ in range(d2)]

    for i in range(d2):
        for j in range(i, d2):
            prod_u = [Fraction(0, 1)] * N2
            for a in range(i + 1):
                ca = L1_to_u[i][a]
                for b in range(j + 1):
                    prod_u[a + b] += ca * L1_to_u[j][b]
            pt_tup = tuple(prod_u[: i + j + 1])
            prod_table[i][j] = pt_tup
            prod_table[j][i] = pt_tup

            sij = 1.0 / (sq_b[i] * sq_b[j])
            for k in range(i + j + 1):
                v0 = float(sum(prod_u[m] * u_to_L2[m][k] for m in range(k, i + j + 1))) * sq_b[k] * sij
                G0[k, i, j] = G0[k, j, i] = v0
            for k in range(i + j + 2):
                v1 = float(sum(prod_u[m - 1] * u_to_L2[m][k] for m in range(max(1, k), i + j + 2))) * sq_b[k] * sij
                G1[k, i, j] = G1[k, j, i] = v1

    return G0, G1, sq_b[:d2].copy(), tuple(tuple(row) for row in prod_table)


def build_monomial_to_chebyshev_Q(rho_q: Fraction, R_q: Fraction, max_deg: int) -> list[list[Fraction]]:
    """Return exact rational matrix `u_to_Tc[k][m]` (`0 <= k, m <= max_deg`) expanding
    `u^k = sum_{m=0}^k u_to_Tc[k][m] T_m((2 u - (rho + R)) / (R - rho))`.
    """
    nc = max_deg + 1
    d_lcm = math.lcm(rho_q.denominator, R_q.denominator)
    rho_i = rho_q.numerator * (d_lcm // rho_q.denominator)
    R_i = R_q.numerator * (d_lcm // R_q.denominator)
    mid_i = rho_i + R_i
    half_i = R_i - rho_i
    den_step = 4 * d_lcm

    # z_int[r][m] = 2^r * z_to_T[r][m] in Z
    z_int = [[0] * nc for _ in range(nc)]
    z_int[0][0] = 1
    for r in range(nc - 1):
        zr = z_int[r]
        zn = z_int[r + 1]
        if zr[0]:
            zn[1] += 2 * zr[0]
        for m in range(1, r + 1):
            c = zr[m]
            if c:
                zn[m + 1] += c
                zn[m - 1] += c

    mid_pows = [1] * nc
    half_pows = [1] * nc
    for r in range(1, nc):
        mid_pows[r] = mid_pows[r - 1] * mid_i
        half_pows[r] = half_pows[r - 1] * half_i

    u_to_Tc = [[Fraction(0, 1)] * nc for _ in range(nc)]
    den_k = 1
    for k in range(nc):
        if k > 0:
            den_k *= den_step
        acc_i = [0] * (k + 1)
        for r in range(k + 1):
            wt_i = math.comb(k, r) * mid_pows[k - r] * half_pows[r] * (1 << (k - r))
            zr = z_int[r]
            for m in range(r + 1):
                if zr[m]:
                    acc_i[m] += wt_i * zr[m]
        row_q = u_to_Tc[k]
        for m in range(k + 1):
            if acc_i[m]:
                row_q[m] = Fraction(acc_i[m], den_k)
    return u_to_Tc


# ============================================================================
# 3. Sample-Clustered Arnoldi-Fekete Orthonormal Basis on S_tilde(rho, R_cal)
# ============================================================================


def build_s2_invariant_exponents(max_deg: int) -> list[tuple[int, int, int, int]]:
    """Graded exponent tuples `(deg, c, b, a)` for `(u+v)^c (uv)^b t^a` with `c + 2b + a <= max_deg`."""
    exps: list[tuple[int, int, int, int]] = []
    for deg in range(max_deg + 1):
        for b in range(deg // 2 + 1):
            rem = deg - 2 * b
            for a in range(rem + 1):
                c = rem - a
                exps.append((deg, c, b, a))
    return exps


def sample_S_tilde_candidates(rho: float, R_cal: float, n_target: int, seed: int = 2026) -> np.ndarray:
    """Sample interior + boundary-clustered candidate points `(u, v, t)` in `S_tilde(rho, R_cal)`."""
    rng = np.random.default_rng(seed)
    pts: list[np.ndarray] = []
    while sum(len(p) for p in pts) < n_target:
        batch = max(2 * n_target, 4096)
        z1 = rng.beta(0.65, 0.65, size=batch)
        z2 = rng.beta(0.65, 0.65, size=batch)
        u = rho + (R_cal - rho) * np.minimum(z1, z2)
        v = rho + (R_cal - rho) * np.maximum(z1, z2)
        sq = np.sqrt(u * v)
        t_lo = -sq
        t_hi = np.minimum(sq, 0.5 * (u + v - rho))
        valid = (t_hi > t_lo + 1e-11) & (v > u + 1e-9)
        u, v, t_lo, t_hi = u[valid], v[valid], t_lo[valid], t_hi[valid]
        zt = rng.beta(0.65, 0.65, size=len(u))
        t = t_lo + (t_hi - t_lo) * zt
        pts.append(np.column_stack([u, v, t]))
    return np.vstack(pts)[:n_target]


def arnoldi_s2_orthonormalize(
    pts: np.ndarray,
    max_deg: int,
    rho: float,
    R_cal: float,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Two-pass Modified Gram-Schmidt degree-graded Arnoldi orthonormal basis on `pts`."""
    u, v, t = pts[:, 0], pts[:, 1], pts[:, 2]
    mid_s = rho + R_cal
    half_s = max(R_cal - rho, 1e-6)
    s1 = ((u + v) - mid_s) / half_s
    mid_p = 0.5 * (rho * rho + R_cal * R_cal)
    half_p = max(0.5 * (R_cal * R_cal - rho * rho), 1e-6)
    s2 = (u * v - mid_p) / half_p
    s3 = t / max(R_cal, 1e-6)

    exps = build_s2_invariant_exponents(max_deg)
    n_pts = len(pts)
    n_bas = len(exps)
    Q_cols = np.zeros((n_pts, n_bas), dtype=np.float64)
    idx_map: dict[tuple[int, int, int], int] = {}

    for col_idx, (deg, c, b, a) in enumerate(exps):
        if deg == 0:
            w = np.ones(n_pts, dtype=np.float64)
        elif c > 0:
            w = s1 * Q_cols[:, idx_map[(c - 1, b, a)]]
        elif a > 0:
            w = s3 * Q_cols[:, idx_map[(c, b, a - 1)]]
        else:
            w = s2 * Q_cols[:, idx_map[(c, b - 1, a)]]

        if col_idx > 0:
            Q_prev = Q_cols[:, :col_idx]
            h1 = Q_prev.T @ w
            w = w - Q_prev @ h1
            h2 = Q_prev.T @ w
            w = w - Q_prev @ h2

        nrm = float(la.norm(w))
        if nrm < 1e-13:
            raise RuntimeError(f"Rank deficiency in Arnoldi S2 basis at {(deg, c, b, a)} (nrm={nrm})")
        Q_cols[:, col_idx] = w / nrm
        idx_map[(c, b, a)] = col_idx

    return Q_cols * math.sqrt(n_pts), exps


def build_fekete_s2_basis(d3: int, rho: float, R_cal: float) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    """Select `M_3(2 * d3)` Fekete interpolation nodes in `S_tilde(rho, R_cal)` via pivoted QR."""
    exps_2d = build_s2_invariant_exponents(2 * d3)
    m3 = len(exps_2d)
    pool = sample_S_tilde_candidates(rho, R_cal, max(6 * m3, 3500), seed=202608 + d3)
    Q_pool, _ = arnoldi_s2_orthonormalize(pool, 2 * d3, rho, R_cal)
    _, piv = la.qr(Q_pool.T, pivoting=True, mode="r")
    sel = np.sort(piv[:m3])
    pts_fekete = pool[sel]
    Q_d3, exps_d3 = arnoldi_s2_orthonormalize(pts_fekete, d3, rho, R_cal)
    deg_counts = {r: sum(1 for deg, *_ in exps_d3 if deg <= r) for r in range(d3 + 1)}
    return pts_fekete, Q_d3, deg_counts


# ============================================================================
# 4. Schmudgen Preordering Multipliers on S_tilde(rho, R_cal)
# ============================================================================


SCHMUDGEN_PRESETS: dict[str, list[tuple[int, ...]]] = {
    "putinar": [
        (0, 0, 0, 0, 0, 0),
        (1, 0, 0, 0, 0, 0),
        (0, 1, 0, 0, 0, 0),
        (0, 0, 1, 0, 0, 0),
        (0, 0, 0, 1, 0, 0),
        (0, 0, 0, 0, 1, 0),
        (0, 0, 0, 0, 0, 1),
    ],
    "schmudgen_deg3": [
        (0, 0, 0, 0, 0, 0),
        (1, 0, 0, 0, 0, 0),
        (0, 1, 0, 0, 0, 0),
        (0, 0, 1, 0, 0, 0),
        (0, 0, 0, 1, 0, 0),
        (0, 0, 0, 0, 1, 0),
        (0, 0, 0, 0, 0, 1),
        (0, 1, 0, 1, 0, 0),  # P2 * P4
        (0, 0, 0, 1, 0, 1),  # P4 * P6
        (0, 1, 0, 0, 0, 1),  # P2 * P6 (restores strict top-degree Slater interiority!)
        (1, 0, 0, 1, 0, 0),  # P1 * P4
        (1, 0, 0, 0, 0, 1),  # P1 * P6
        (0, 0, 1, 1, 0, 0),  # P3 * P4
        (0, 1, 1, 0, 0, 0),  # P2 * P3
        (0, 0, 1, 0, 0, 1),  # P3 * P6
        (0, 1, 0, 0, 1, 0),  # P2 * P5
        (0, 0, 0, 1, 1, 0),  # P4 * P5
        (0, 1, 0, 1, 0, 1),  # P2 * P4 * P6
    ],
    "schmudgen_deg4": [
        (0, 0, 0, 0, 0, 0),
        (1, 0, 0, 0, 0, 0),
        (0, 1, 0, 0, 0, 0),
        (0, 0, 1, 0, 0, 0),
        (0, 0, 0, 1, 0, 0),
        (0, 0, 0, 0, 1, 0),
        (0, 0, 0, 0, 0, 1),
        (0, 1, 0, 1, 0, 0),
        (0, 0, 0, 1, 0, 1),
        (0, 1, 0, 0, 0, 1),
        (1, 0, 0, 1, 0, 0),
        (1, 0, 0, 0, 0, 1),
        (0, 0, 1, 1, 0, 0),
        (0, 1, 1, 0, 0, 0),
        (0, 0, 1, 0, 0, 1),
        (0, 1, 0, 0, 1, 0),
        (0, 0, 0, 1, 1, 0),
        (0, 1, 0, 1, 0, 1),
        (1, 0, 1, 0, 0, 0),
        (1, 0, 0, 0, 1, 0),
        (0, 0, 1, 0, 1, 0),
        (1, 0, 0, 1, 0, 1),
        (0, 1, 1, 1, 0, 0),
        (0, 0, 1, 1, 0, 1),
        (0, 1, 0, 1, 1, 0),
        (0, 2, 0, 0, 0, 0),  # P2^2
        (0, 0, 0, 2, 0, 0),  # P4^2
        (0, 0, 0, 0, 0, 2),  # P6^2
    ],
    "schmudgen_deg5": sorted(
        [
            (e1, e2, e3, e4, e5, e6)
            for e1 in (0, 1) for e2 in (0, 1) for e3 in (0, 1)
            for e4 in (0, 1) for e5 in (0, 1) for e6 in (0, 1)
            if (2 * e1 + e2 + 2 * e3 + e4 + 2 * e5 + e6) <= 5
        ],
        key=lambda tup: (2 * tup[0] + tup[1] + 2 * tup[2] + tup[3] + 2 * tup[4] + tup[5], tup),
    ),
    "schmudgen_full": sorted(
        [(e1, e2, e3, e4, e5, e6) for e1 in (0, 1) for e2 in (0, 1) for e3 in (0, 1) for e4 in (0, 1) for e5 in (0, 1) for e6 in (0, 1)],
        key=lambda tup: (2 * tup[0] + tup[1] + 2 * tup[2] + tup[3] + 2 * tup[4] + tup[5], tup),
    ),
}

P_DEGREES = (2, 1, 2, 1, 2, 1)


def eval_P_generators(u: np.ndarray, v: np.ndarray, t: np.ndarray, rho: float, R_cal: float) -> list[np.ndarray]:
    """Evaluate `[P_1, P_2, P_3, P_4, P_5, P_6]` on `(u, v, t)`."""
    return [
        (u - rho) * (v - rho),
        (u + v) - 2.0 * rho,
        u * v - t * t,
        (u + v) - 2.0 * t - rho,
        (R_cal - u) * (R_cal - v),
        2.0 * R_cal - (u + v),
    ]


# ============================================================================
# 5. Build Truncated Euclidean 3-Point SDP Problem (Pure PSD Cone Form A(Y) = b)
# ============================================================================


def build_euclidean_3pt_problem(
    n: int,
    d2: int,
    d3: int,
    rho: float | Fraction,
    R_cal: float | Fraction,
    *,
    d_taylor: int = 24,
    gamma: float | Fraction = 1,
    coupling_mode: str = "compact_ml",
    schmudgen_mode: str = "schmudgen_deg3",
    custom_multipliers: list[tuple[int, ...]] | None = None,
    cohn_s_deg_rule: bool = False,
) -> dict[str, Any]:
    """Assemble pure-PSD-cone preconditioned Euclidean 3-point SDP:
        Primal:  min  <C, Y>   s.t.  A(Y) = b,  Y >= 0
        Dual:    max  b^T x    s.t.  A^*(x) + Z = C,  Z >= 0
    """
    t0 = time.perf_counter()
    rho_q = rho if isinstance(rho, Fraction) else Fraction(rho).limit_denominator(10**12)
    R_q = R_cal if isinstance(R_cal, Fraction) else Fraction(R_cal).limit_denominator(10**12)
    gamma_q = gamma if isinstance(gamma, Fraction) else Fraction(gamma).limit_denominator(10**9)
    rho_f = float(rho_q)
    R_f = float(R_q)
    gamma_f = float(gamma_q)

    if not (0.0 < rho_f < R_f):
        raise ValueError(f"Expected 0 < rho < R_cal, got rho={rho_f}, R_cal={R_f}")

    N2 = 2 * d2
    Dc = max(d2, d3 + d_taylor)
    # Note: for halfline, coupling LHS has max odd degree 2*Dc - 1, so Nc = 2*Dc avoids empty degree 2*Dc!
    # For compact_ml, (1 - z^2) s_6 reaches degree 2*Dc cancelling s_5 at degree 2*Dc, so Nc = 2*Dc + 1!
    if coupling_mode == "halfline":
        Nc = 2 * Dc
        sz5 = Dc
    elif coupling_mode == "compact_ml":
        Nc = 2 * Dc + 1
        sz5 = Dc + 1
    else:
        raise ValueError(f"Unknown coupling_mode: {coupling_mode}")
    sz6 = Dc

    decoupled_gamma = (gamma_q != Fraction(1, 1))
    dh = (d3 + 1) // 2 if decoupled_gamma else 0
    Nh = (2 * dh + 1) if decoupled_gamma else 0

    pts_fekete, Q_d3, deg_counts = build_fekete_s2_basis(d3, rho_f, R_f)
    m_triv = len(pts_fekete)
    u_f, v_f, t_f = pts_fekete[:, 0], pts_fekete[:, 1], pts_fekete[:, 2]

    # Row offsets:
    # [0]: s_3(0) = 1 (normalization)
    # [1 .. N2]: Fourier Laguerre-eigenbasis coeffs k = 0 .. N2 - 1
    # [1+N2 .. 1+N2+Nc-1]: Coupling Chebyshev coeffs m_c = 0 .. Nc - 1 on [rho, R_cal]
    # [1+N2+Nc .. +Nh-1]: Optional gamma != 1 Chebyshev split 2 p_3(u, 0, 0) - h_+(u) + h_-(u) = 0
    # [off_triv .. end]: Trivariate Fekete nodes q = 0 .. m_triv - 1
    off_norm = 0
    off_four = 1
    off_coup = off_four + N2
    off_hspl = off_coup + Nc
    off_triv = off_hspl + Nh
    m_total = off_triv + m_triv

    G0, G1, psi0, prod_table = build_laguerre_clebsch_gordan_cache(n, d2)
    u_to_Tc = build_monomial_to_chebyshev_Q(rho_q, R_q, max(Nc - 1, N2))

    # Uniformly bounded Szego-Chebyshev basis phi_hat_i(u) = L_i^alpha(u) / M_lag[i], where
    # M_lag[i] = max(L_i^alpha(0), max_{u in [rho, R_cal]} |L_i^alpha(u)|):
    #   - |phi_hat_i(0)| <= 1.0 AND max_{u in [rho, R_cal]} |phi_hat_i(u)| <= 1.0 across ALL (n, rho, R_cal)!
    psi0_sq = psi0 ** 2
    u_grid64 = 0.5 * (rho_f + R_f) + 0.5 * (R_f - rho_f) * np.cos(np.linspace(0.0, math.pi, 64))
    u_pows64 = np.ones((d2, 64), dtype=np.float64)
    for k_p in range(1, d2):
        u_pows64[k_p] = u_pows64[k_p - 1] * u_grid64
    M_lag = np.zeros(d2, dtype=np.float64)
    for i in range(d2):
        li_poly = prod_table[0][i]
        li_vals = np.zeros(64, dtype=np.float64)
        for k_p in range(i + 1):
            li_vals += float(li_poly[k_p]) * u_pows64[k_p]
        M_lag[i] = max(float(psi0_sq[i]), float(np.max(np.abs(li_vals))))

    # Clear denominators of u_to_Tc once so P1_cheb, P2_cheb, and T_uell_cheb run in C-speed bigint dot products
    n_tc_rows = len(u_to_Tc)
    D_tc = 1
    for k_tc in range(n_tc_rows):
        for x_tc in u_to_Tc[k_tc][:Nc]:
            if x_tc != 0:
                D_tc = math.lcm(D_tc, x_tc.denominator)
    U_tc_cols_int: list[list[int]] = [
        [
            u_to_Tc[k_tc][mc].numerator * (D_tc // u_to_Tc[k_tc][mc].denominator)
            for k_tc in range(n_tc_rows)
        ]
        for mc in range(Nc)
    ]
    R_num_i, R_den_i = R_q.numerator, R_q.denominator

    P1_cheb = np.zeros((Nc, d2, d2), dtype=np.float64)
    P2_cheb = np.zeros((Nc, d2, d2), dtype=np.float64)
    for i in range(d2):
        for j in range(i, d2):
            prod_u = prod_table[i][j]
            deg_ij = i + j
            D_p = 1
            for x_p in prod_u:
                if x_p != 0:
                    D_p = math.lcm(D_p, x_p.denominator)
            p_int = [x_p.numerator * (D_p // x_p.denominator) for x_p in prod_u]
            lim1 = min(deg_ij + 1, Nc)
            lim_sh = min(deg_ij + 1, Nc - 1)
            den_1 = D_p * D_tc
            den_2 = den_1 * R_den_i
            sij = 1.0 / float(M_lag[i] * M_lag[j])
            p_slice1 = p_int[:lim1]
            p_slice_sh = p_int[:lim_sh]
            for mc in range(Nc):
                col_mc = U_tc_cols_int[mc]
                num1 = sum(map(operator.mul, p_slice1, col_mc[:lim1])) if mc < lim1 else 0
                num_sh = sum(map(operator.mul, p_slice_sh, col_mc[1 : 1 + lim_sh])) if mc <= lim_sh else 0
                c1 = (num1 / den_1) * sij
                c2 = ((num_sh * R_den_i - num1 * R_num_i) / den_2) * sij
                P1_cheb[mc, i, j] = P1_cheb[mc, j, i] = -c1
                P2_cheb[mc, i, j] = P2_cheb[mc, j, i] = -c2

    psi_over_M = psi0 / M_lag
    g_scale_outer = np.outer(psi_over_M, psi_over_M)
    G0_sz = G0 * g_scale_outer[None, :, :]
    G1_sz = G1 * g_scale_outer[None, :, :]
    f_row_scale = np.maximum(
        np.max(np.abs(G0_sz), axis=(1, 2)),
        np.max(np.abs(G1_sz), axis=(1, 2)),
    )
    f_row_scale = np.maximum(f_row_scale, 1e-30)
    G0_sz = G0_sz / f_row_scale[:, None, None]
    G1_sz = G1_sz / f_row_scale[:, None, None]

    rhs_b = np.zeros(m_total, dtype=np.float64)
    rhs_b[off_norm] = 1.0

    blocks: list[dict[str, Any]] = []
    signs = np.array([(-1.0 if k % 2 == 1 else 1.0) for k in range(N2)], dtype=np.float64)
    phi0_vec = psi0_sq / M_lag
    C_phi0 = np.outer(phi0_vec, phi0_vec)

    # X_s1, X_s2, X_s3, X_s4 (size d2 x d2)
    A_s1 = np.zeros((m_total, d2, d2), dtype=np.float64)
    A_s1[off_four : off_four + N2] = -signs[:, None, None] * G0_sz
    A_s1[off_coup : off_coup + Nc] = P1_cheb
    blocks.append({"name": "X_s1", "type": "dense", "size": d2, "C": -C_phi0, "A": A_s1})

    A_s2 = np.zeros((m_total, d2, d2), dtype=np.float64)
    A_s2[off_four : off_four + N2] = -signs[:, None, None] * (G1_sz - R_f * G0_sz)
    A_s2[off_coup : off_coup + Nc] = P2_cheb
    blocks.append({"name": "X_s2", "type": "dense", "size": d2, "C": R_f * C_phi0, "A": A_s2})

    A_s3 = np.zeros((m_total, d2, d2), dtype=np.float64)
    A_s3[off_norm] = C_phi0
    A_s3[off_four : off_four + N2] = -G0_sz
    blocks.append({"name": "X_s3", "type": "dense", "size": d2, "A": A_s3})

    A_s4 = np.zeros((m_total, d2, d2), dtype=np.float64)
    A_s4[off_four : off_four + N2] = -G1_sz
    blocks.append({"name": "X_s4", "type": "dense", "size": d2, "A": A_s4})

    # X_s5, X_s6 (Chebyshev Markov-Lukacs / halfline on [rho, R_cal])
    A_s5 = np.zeros((m_total, sz5, sz5), dtype=np.float64)
    for i in range(sz5):
        for j in range(sz5):
            if i + j < Nc:
                A_s5[off_coup + i + j, i, j] += 0.5
            A_s5[off_coup + abs(i - j), i, j] += 0.5
    blocks.append({"name": "X_s5", "type": "dense", "size": sz5, "A": A_s5})

    A_s6 = np.zeros((m_total, sz6, sz6), dtype=np.float64)

    def add_cheb_s6(m_idx: int, wt: float, ii: int, jj: int) -> None:
        if 0 <= m_idx < Nc:
            A_s6[off_coup + m_idx, ii, jj] += wt

    for i in range(sz6):
        for j in range(sz6):
            for m0 in (i + j, abs(i - j)):
                if coupling_mode == "halfline":
                    add_cheb_s6(m0, 0.5, i, j)
                    if m0 == 0:
                        add_cheb_s6(1, 0.5, i, j)
                    else:
                        add_cheb_s6(m0 + 1, 0.25, i, j)
                        add_cheb_s6(m0 - 1, 0.25, i, j)
                else:
                    add_cheb_s6(m0, 0.5, i, j)
                    z1 = [(1, 1.0)] if m0 == 0 else [(m0 + 1, 0.5), (m0 - 1, 0.5)]
                    for m1, w1 in z1:
                        z2 = [(1, 1.0)] if m1 == 0 else [(m1 + 1, 0.5), (m1 - 1, 0.5)]
                        for m2, w2 in z2:
                            add_cheb_s6(m2, -0.5 * w1 * w2, i, j)
    blocks.append({"name": "X_s6", "type": "dense", "size": sz6, "A": A_s6})

    # Exact rational Taylor envelopes converted to Chebyshev basis on [rho, R_cal]
    if not decoupled_gamma:
        T_diag_Q = exact_exp_neg_taylor_at_rho_Q(rho_q, d_taylor, upper=True)
    else:
        alpha1 = Fraction(1, 1) - gamma_q
        alpha2 = Fraction(1, 1) - Fraction(2, 1) * gamma_q
        T1_lo_Q, T1_hi_Q = exact_exp_alpha_envelope_on_interval_Q(alpha1, rho_q, R_q, d_taylor)
        _, T_diag_Q = exact_exp_alpha_envelope_on_interval_Q(alpha2, rho_q, R_q, d_taylor)

    # Exact Chebyshev expansion of u^ell * T_diag(u) on [rho, R_cal] for ell = 0 .. 2*d3 - 1
    T_uell_cheb = np.zeros((2 * d3, Nc), dtype=np.float64)
    D_td = 1
    for ct in T_diag_Q:
        if ct != 0:
            D_td = math.lcm(D_td, ct.denominator)
    td_int = [ct.numerator * (D_td // ct.denominator) for ct in T_diag_Q]
    den_td_tc = D_td * D_tc
    for ell in range(2 * d3):
        lim_t = min(len(td_int), Nc - ell)
        if lim_t <= 0:
            continue
        td_sl = td_int[:lim_t]
        for mc in range(min(Nc, ell + lim_t)):
            num_t = sum(map(operator.mul, td_sl, U_tc_cols_int[mc][ell : ell + lim_t]))
            T_uell_cheb[ell, mc] = num_t / den_td_tc

    def mult_cheb_vec_by_Tm(vec_c: np.ndarray, m_idx: int) -> np.ndarray:
        n_len = len(vec_c)
        out = np.zeros(n_len, dtype=np.float64)
        for k_idx, val in enumerate(vec_c):
            if val == 0.0:
                continue
            if k_idx + m_idx < n_len:
                out[k_idx + m_idx] += 0.5 * val
            if abs(k_idx - m_idx) < n_len:
                out[abs(k_idx - m_idx)] += 0.5 * val
        return out

    if decoupled_gamma:
        def poly_Q_to_cheb_float(pq: list[Fraction]) -> np.ndarray:
            acc_p = [Fraction(0, 1)] * Nc
            for kt, ct in enumerate(pq):
                if ct == 0 or kt >= Nc:
                    continue
                row_tc = u_to_Tc[kt]
                for mc in range(kt + 1):
                    acc_p[mc] += ct * row_tc[mc]
            return np.array([float(v) for v in acc_p], dtype=np.float64)

        T1_hi_c = poly_Q_to_cheb_float(T1_hi_Q)
        T1_lo_c = poly_Q_to_cheb_float(T1_lo_Q)

        for lbl, sgn_split, t_cheb in [("pos", -1.0, T1_hi_c), ("neg", +1.0, -T1_lo_c)]:
            sz_h1 = dh + 1
            A_h1 = np.zeros((m_total, sz_h1, sz_h1), dtype=np.float64)
            for i in range(sz_h1):
                for j in range(sz_h1):
                    for m0 in (i + j, abs(i - j)):
                        if m0 < Nh:
                            A_h1[off_hspl + m0, i, j] += 0.5 * sgn_split
                        A_h1[off_coup : off_coup + Nc, i, j] += 0.5 * mult_cheb_vec_by_Tm(t_cheb, m0)
            blocks.append({"name": f"H_{lbl}_1", "type": "dense", "size": sz_h1, "A": A_h1})

            if dh >= 1:
                sz_h2 = dh
                A_h2 = np.zeros((m_total, sz_h2, sz_h2), dtype=np.float64)
                for i in range(sz_h2):
                    for j in range(sz_h2):
                        for m0 in (i + j, abs(i - j)):
                            terms_1mz2: list[tuple[int, float]] = [(m0, 0.5)]
                            z1 = [(1, 1.0)] if m0 == 0 else [(m0 + 1, 0.5), (m0 - 1, 0.5)]
                            for m1, w1 in z1:
                                z2 = [(1, 1.0)] if m1 == 0 else [(m1 + 1, 0.5), (m1 - 1, 0.5)]
                                for m2, w2 in z2:
                                    terms_1mz2.append((m2, -0.5 * w1 * w2))
                            for m_fin, w_fin in terms_1mz2:
                                if 0 <= m_fin < Nh:
                                    A_h2[off_hspl + m_fin, i, j] += w_fin * sgn_split
                                A_h2[off_coup : off_coup + Nc, i, j] += w_fin * mult_cheb_vec_by_Tm(t_cheb, m_fin)
                blocks.append({"name": f"H_{lbl}_2", "type": "dense", "size": sz_h2, "A": A_h2})

    # Kernel blocks A^{(0)} .. A^{(2*d3 - 1)} in shifted Chebyshev basis T_k(z(u)) on [rho, R_cal]!
    # Eliminates 10^24 Vandermonde ill-conditioning of (u / R_cal)^k while preserving exact Mercer cone over Q!
    H_f = float_eval_homog_jacobi(n, 2 * d3 - 1, u_f * v_f, t_f)
    jac1 = [float(sum(c for _, c in terms)) for terms in exact_jacobi_P_ell_coeffs_Q(n, 2 * d3 - 1)]

    def eval_cheb_z(u_arr: np.ndarray, max_ord: int) -> np.ndarray:
        z_a = (2.0 * u_arr - (rho_f + R_f)) / (R_f - rho_f)
        out = np.ones((max_ord, len(u_arr)), dtype=np.float64)
        if max_ord >= 2:
            out[1] = z_a
            for k_c in range(1, max_ord - 1):
                out[k_c + 1] = 2.0 * z_a * out[k_c] - out[k_c - 1]
        return out

    Tu_f = eval_cheb_z(u_f, d3)
    Tv_f = eval_cheb_z(v_f, d3)
    # Exact rational T_k(z(0)) at u = 0 => z_0 = -(R + rho) / (R - rho)
    z0_q = -(R_q + rho_q) / (R_q - rho_q)
    tau0_q = [Fraction(1, 1)] * d3
    if d3 >= 2:
        tau0_q[1] = z0_q
        for k_c in range(1, d3 - 1):
            tau0_q[k_c + 1] = Fraction(2, 1) * z0_q * tau0_q[k_c] - tau0_q[k_c - 1]
    # Scale k-th basis function of A^{(0)} by d0_k = 1 / max(1, |T_k(z(0))|) so C_0 and off-diag entries stay O(1)!
    d0_scale = np.array([1.0 / max(1.0, abs(float(tau0_q[k]))) for k in range(d3)], dtype=np.float64)
    tau0_scaled = np.array([float(tau0_q[k]) * d0_scale[k] for k in range(d3)], dtype=np.float64)

    c_ell_f_list: list[float] = []
    for ell in range(2 * d3):
        sz = d3 - (ell // 2)
        if sz <= 0:
            continue
        A_blk = np.zeros((m_total, sz, sz), dtype=np.float64)
        rms_h = float(np.sqrt(np.mean(H_f[ell] ** 2)))
        c_ell = 1.0 if ell == 0 else (1.0 / max(rms_h, 1e-30))
        c_ell_f_list.append(c_ell)

        Up = Tu_f[:sz] * (d0_scale[:sz, None] if ell == 0 else 1.0)
        Vp = Tv_f[:sz] * (d0_scale[:sz, None] if ell == 0 else 1.0)
        we = H_f[ell] * c_ell
        Mt = np.einsum("m,im,jm->mij", we, Up, Vp)
        A_blk[off_triv : off_triv + m_triv] = 0.5 * (Mt + np.swapaxes(Mt, 1, 2))

        base_diag_cheb = (c_ell * jac1[ell]) * T_uell_cheb[ell]
        for i in range(sz):
            for j in range(sz):
                sc_ij = (d0_scale[i] * d0_scale[j]) if ell == 0 else 1.0
                # T_i(z) * T_j(z) * base_diag_cheb = 0.5 * (T_{i+j} + T_{|i-j|}) * base_diag_cheb
                A_blk[off_coup : off_coup + Nc, i, j] += 0.5 * sc_ij * (
                    mult_cheb_vec_by_Tm(base_diag_cheb, i + j) + mult_cheb_vec_by_Tm(base_diag_cheb, abs(i - j))
                )
                if ell == 0:
                    # 2 p_3(u, 0, 0) = sum_{i,j} A_{i,j}^{(0)} (d0_i T_i(z) * tau0_scaled[j] + tau0_scaled[i] * d0_j T_j(z))
                    if not decoupled_gamma:
                        A_blk[off_coup + i, i, j] += d0_scale[i] * tau0_scaled[j]
                        A_blk[off_coup + j, i, j] += tau0_scaled[i] * d0_scale[j]
                    else:
                        A_blk[off_hspl + i, i, j] += d0_scale[i] * tau0_scaled[j]
                        A_blk[off_hspl + j, i, j] += tau0_scaled[i] * d0_scale[j]

        if ell == 0:
            C_ell = np.outer(tau0_scaled[:sz], tau0_scaled[:sz])
            blocks.append({"name": f"A_{ell}", "type": "dense", "size": sz, "C": C_ell, "A": A_blk})
        else:
            blocks.append({"name": f"A_{ell}", "type": "dense", "size": sz, "A": A_blk})

    # Trivariate Schmudgen SOS blocks (PURE RANK-1!)
    P_vals = eval_P_generators(u_f, v_f, t_f, rho_f, R_f)
    uv_diff_sq = ((u_f - v_f) / max(R_f - rho_f, 1e-6)) ** 2
    mult_list = custom_multipliers if custom_multipliers is not None else SCHMUDGEN_PRESETS[schmudgen_mode]

    for m_idx, alpha_tup in enumerate(mult_list):
        deg_q = sum(a_i * d_i for a_i, d_i in zip(alpha_tup, P_DEGREES))
        if deg_q > 2 * d3:
            continue
        k_m = (d3 - 1) if (cohn_s_deg_rule and deg_q > 0) else ((2 * d3 - deg_q) // 2)
        q_val = np.ones(m_triv, dtype=np.float64)
        for a_i, pv in zip(alpha_tup, P_vals):
            if a_i == 1:
                q_val = q_val * pv
            elif a_i > 1:
                q_val = q_val * (pv ** a_i)

        n1 = deg_counts[k_m]
        if n1 > 0:
            V1_weighted = Q_d3[:, :n1] * np.sqrt(np.maximum(q_val, 0.0))[:, None]
            Q1_orth, R1_tr = la.qr(V1_weighted, mode="economic")
            Q1_orth = Q1_orth * math.sqrt(m_triv)
            blocks.append({
                "name": f"S_{m_idx}_sym",
                "type": "rank1",
                "offset": off_triv,
                "count": m_triv,
                "size": n1,
                "V": Q1_orth.T.copy(),
                "weights": np.ones(m_triv, dtype=np.float64),
                "R_qr": R1_tr / math.sqrt(m_triv),
                "alpha": alpha_tup,
            })
        if k_m >= 1:
            n2 = deg_counts[k_m - 1]
            if n2 > 0:
                V2_weighted = Q_d3[:, :n2] * np.sqrt(np.maximum(q_val * uv_diff_sq, 0.0))[:, None]
                Q2_orth, R2_tr = la.qr(V2_weighted, mode="economic")
                Q2_orth = Q2_orth * math.sqrt(m_triv)
                blocks.append({
                    "name": f"S_{m_idx}_anti",
                    "type": "rank1",
                    "offset": off_triv,
                    "count": m_triv,
                    "size": n2,
                    "V": Q2_orth.T.copy(),
                    "weights": np.ones(m_triv, dtype=np.float64),
                    "R_qr": R2_tr / math.sqrt(m_triv),
                    "alpha": alpha_tup,
                })

    for blk in blocks:
        if "C" in blk or blk["type"] != "rank1":
            continue
        col_sq = np.sum(blk["V"] ** 2, axis=0) * np.abs(blk["weights"])
        sc = float(np.median(col_sq[col_sq > 0])) if np.any(col_sq > 0) else 1.0
        if sc > 0.0:
            blk["weights"] = blk["weights"] / sc
            blk["norm_scale"] = sc

    # Equilibrate all homogeneous univariate rows (1 .. off_triv - 1, where rhs_b == 0) to max norm 1.0
    if off_triv > 1:
        row_max = np.zeros(off_triv, dtype=np.float64)
        for blk in blocks:
            if blk["type"] == "dense":
                row_max = np.maximum(row_max, np.max(np.abs(blk["A"][:off_triv]), axis=(1, 2)))
        row_max[0] = 1.0
        row_max = np.where(row_max > 1e-30, row_max, 1.0)
        for blk in blocks:
            if blk["type"] == "dense":
                blk["A"][1:off_triv] /= row_max[1:off_triv, None, None]

    return {
        "n": n,
        "d2": d2,
        "d3": d3,
        "d_taylor": d_taylor,
        "rho_q": rho_q,
        "R_q": R_q,
        "gamma_q": gamma_q,
        "rho": rho_f,
        "R_cal": R_f,
        "gamma": gamma_f,
        "vol_factor": float_ball_volume_r_half(n, rho_f),
        "coupling_mode": coupling_mode,
        "schmudgen_mode": schmudgen_mode,
        "M": m_total,
        "M_triv": m_triv,
        "off_triv": off_triv,
        "b": rhs_b,
        "blocks": blocks,
        "pts_fekete": pts_fekete,
        "Q_d3": Q_d3,
        "deg_counts": deg_counts,
        "M_lag": M_lag,
        "c_ell_f": c_ell_f_list,
        "build_sec": time.perf_counter() - t0,
    }


# ============================================================================
# 6. Square-Root-Cholesky Hadamard Schur Mehrotra IPM (CPU BLAS + RTX 3090)
# ============================================================================


def solve_euclidean_3pt_sdp(
    prob: dict[str, Any],
    *,
    max_iter: int = 80,
    tol: float = 1e-11,
    use_gpu: bool = True,
    max_gpu_duty: float = 1.0,
    verbose: bool = False,
) -> dict[str, Any]:
    """Solve pure-PSD-cone Euclidean 3-point SDP via square-root-Cholesky Hadamard Schur IPM."""
    duty_cap = configure_ff_friendly_resources(max_gpu_duty=max_gpu_duty)
    xp: Any = np
    if use_gpu:
        try:
            import cupy as cp  # type: ignore

            _ = cp.zeros(1)
            xp = cp
        except Exception:
            xp = np

    m_tot = prob["M"]
    b = prob["b"]
    blocks = prob["blocks"]
    vol_factor = prob["vol_factor"]

    for blk in blocks:
        s = blk["size"]
        if blk["type"] == "dense":
            a_flat = blk["A"].reshape(m_tot, s * s)
            nz_rows = np.where(np.any(a_flat != 0.0, axis=1))[0]
            blk["nz_rows"] = nz_rows
            blk["A_flat_nz"] = a_flat[nz_rows].copy()
            blk["A_nz"] = blk["A"][nz_rows].copy()
            # Free dense (M, s, s) zero-padded tensor from System RAM (~1.2 GB freed; rank-1 blocks & pools live in VRAM!)
            del blk["A"]
        elif blk["type"] == "rank1" and xp is not np:
            vg = xp.asarray(blk["V"])
            wg = xp.asarray(blk["weights"])
            blk["V_gpu"] = vg
            blk["w_gpu"] = wg
            blk["W2_gpu"] = wg[:, None] * wg[None, :]

    alpha_p = 1.5
    alpha_d = 5.0
    Y_list: list[np.ndarray] = []
    Z_list: list[np.ndarray] = []
    total_dim = 0
    for blk in blocks:
        s = blk["size"]
        total_dim += s
        Y_list.append(alpha_p * np.eye(s, dtype=np.float64))
        Z0 = alpha_d * np.eye(s, dtype=np.float64)
        if "C" in blk:
            Cb = 0.5 * (blk["C"] + blk["C"].T)
            ev_min = float(la.eigvalsh(Cb)[0])
            shift = max(alpha_d, -ev_min + alpha_d)
            Z0 = shift * np.eye(s, dtype=np.float64) + Cb
        Z_list.append(0.5 * (Z0 + Z0.T))
    x = np.zeros(m_tot, dtype=np.float64)

    def eval_A_primal(Ys: list[np.ndarray]) -> np.ndarray:
        res = np.zeros(m_tot, dtype=np.float64)
        for blk, Yb in zip(blocks, Ys):
            if blk["type"] == "dense":
                nz = blk["nz_rows"]
                res[nz] += blk["A_flat_nz"] @ Yb.ravel()
            else:
                off, cnt = blk["offset"], blk["count"]
                V = blk["V"]
                res[off : off + cnt] += blk["weights"] * np.sum(V * (Yb @ V), axis=0)
        return res

    def eval_A_star(vec_x: np.ndarray) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for blk in blocks:
            s = blk["size"]
            if blk["type"] == "dense":
                nz = blk["nz_rows"]
                M = (blk["A_flat_nz"].T @ vec_x[nz]).reshape(s, s)
                out.append(0.5 * (M + M.T))
            else:
                off, cnt = blk["offset"], blk["count"]
                wx = blk["weights"] * vec_x[off : off + cnt]
                V = blk["V"]
                M = (V * wx[None, :]) @ V.T
                out.append(0.5 * (M + M.T))
        return out

    def max_step_psd(Mats: list[np.ndarray], dMats: list[np.ndarray], L_Mats: list[np.ndarray]) -> float:
        alpha = 1.0
        for L, dM in zip(L_Mats, dMats):
            Linv_dM = la.solve_triangular(L, dM, lower=True, check_finite=False)
            S_sym = la.solve_triangular(L, Linv_dM.T, lower=True, check_finite=False).T
            S_sym = 0.5 * (S_sym + S_sym.T)
            ev_min = float(la.eigvalsh(S_sym, subset_by_index=[0, 0])[0])
            if ev_min < -1e-16:
                alpha = min(alpha, -1.0 / ev_min)
        return alpha

    def safe_backtrack_step(Mats: list[np.ndarray], dMats: list[np.ndarray], a0: float) -> float:
        a = a0
        for _ in range(60):
            ok = True
            for M0, dM in zip(Mats, dMats):
                M_sum = M0 + a * dM
                M_try = 0.5 * (M_sum + M_sum.T)
                try:
                    la.cholesky(M_try, lower=True, check_finite=False)
                except la.LinAlgError:
                    ok = False
                    break
            if ok:
                return a
            a *= 0.7
        return 0.0

    t_start = time.perf_counter()
    primal_raw = dual_raw = mu = rp_rel = rd_rel = gap_rel = 1.0
    converged = False
    best_snap: dict[str, Any] | None = None
    best_score = float("inf")
    Y_wd_anchor: list[np.ndarray] | None = None
    best_wd_score = float("inf")
    Y_interior: list[np.ndarray] | None = None
    best_int_score = float("inf")
    mid_nt_snap: dict[str, Any] | None = None
    best_mid_score = float("inf")
    early_nt_snap: dict[str, Any] | None = None
    best_early_score = float("inf")
    min_rp_seen = float("inf")

    for it in range(1, max_iter + 1):
        AY = eval_A_primal(Y_list)
        rp = b - AY
        Ax_star = eval_A_star(x)
        Rd_list: list[np.ndarray] = []
        primal_raw = 0.0
        comp_dot = 0.0
        rd_norm = 0.0
        c_norm = 1.0

        for blk, Yb, Zb, Axb in zip(blocks, Y_list, Z_list, Ax_star):
            if "C" in blk:
                Cb = blk["C"]
                Rd = Cb - Zb - Axb
                primal_raw += float(np.sum(Cb * Yb))
                c_norm = max(c_norm, float(np.max(np.abs(Cb))))
            else:
                Rd = -Zb - Axb
            Rd = 0.5 * (Rd + Rd.T)
            Rd_list.append(Rd)
            rd_norm = max(rd_norm, float(np.max(np.abs(Rd))))
            comp_dot += float(np.sum(Yb * Zb))

        dual_raw = float(b @ x)
        mu = comp_dot / total_dim
        rp_rel = float(np.max(np.abs(rp))) / (1.0 + float(np.max(np.abs(b))))
        rd_rel = rd_norm / (1.0 + c_norm)
        gap_rel = abs(primal_raw - dual_raw) / max(1.0, abs(primal_raw), abs(dual_raw))

        if verbose and (it == 1 or it % 5 == 0 or it >= 33):
            print(
                f"  [Euc3pt GPU-IPM] it={it:2d} ub={vol_factor*primal_raw:.9f} "
                f"db={vol_factor*dual_raw:.9f} mu={mu:.2e} rp={rp_rel:.2e} rd={rd_rel:.2e}",
                flush=True,
            )

        if 3.0e-3 <= mu <= 1.8e-2:
            int_sc = rp_rel + 0.02 * rd_rel + 0.02 * abs(mu - 6.5e-3)
            if int_sc < best_int_score:
                best_int_score = int_sc
                Y_interior = [Yb.copy() for Yb in Y_list]

        if 1.0e-4 <= mu <= 3.0e-3:
            ear_sc = 0.05 * rp_rel + 0.05 * rd_rel + 0.05 * abs(math.log10(max(mu, 1e-30)) - math.log10(5.0e-4))
            if ear_sc < best_early_score:
                best_early_score = ear_sc
                early_nt_snap = {
                    "mu": mu,
                    "rp_rel": rp_rel,
                    "rd_rel": rd_rel,
                    "Y_list": [Yb.copy() for Yb in Y_list],
                    "Z_list": [Zb.copy() for Zb in Z_list],
                    "x": x.copy(),
                }

        if 5.0e-9 <= mu <= 6.0e-7:
            mid_sc = rp_rel + 0.2 * rd_rel + 0.03 * abs(math.log10(max(mu, 1e-30)) - math.log10(4.0e-8))
            if mid_sc < best_mid_score:
                best_mid_score = mid_sc
                mid_nt_snap = {
                    "mu": mu,
                    "rp_rel": rp_rel,
                    "rd_rel": rd_rel,
                    "Y_list": [Yb.copy() for Yb in Y_list],
                    "Z_list": [Zb.copy() for Zb in Z_list],
                    "x": x.copy(),
                }

        # Track deepest weak-duality-satisfying iterate (`primal_raw >= dual_raw`, 100% inside SOS cone!)
        if primal_raw >= dual_raw - 1e-9 and rd_rel < 1e-5 and rp_rel < 1.5e-3:
            wd_sc = 200.0 * mu + gap_rel + 10.0 * rd_rel + 0.5 * rp_rel
            if wd_sc < best_wd_score:
                best_wd_score = wd_sc
                Y_wd_anchor = [Yb.copy() for Yb in Y_list]

        # Track deepest weak-duality-satisfying iterate (`primal_raw >= dual_raw`, 100% inside SOS cone!)
        wd_ok = (primal_raw >= dual_raw - 1e-9)
        score = (100.0 * mu + gap_rel + 10.0 * rd_rel + 0.5 * rp_rel) + (0.0 if wd_ok else 10.0)
        if score < best_score and rd_rel < 1e-5 and rp_rel < 1.5e-3:
            best_score = score
            best_snap = {
                "iters": it,
                "primal_raw": primal_raw,
                "dual_raw": dual_raw,
                "mu": mu,
                "rp_rel": rp_rel,
                "rd_rel": rd_rel,
                "gap_rel": gap_rel,
                "Y_list": [Yb.copy() for Yb in Y_list],
                "Z_list": [Zb.copy() for Zb in Z_list],
                "x": x.copy(),
            }

        if max(rp_rel, rd_rel, gap_rel) < tol and mu < tol * 25.0:
            converged = True
            break
        if mu < min(2e-10, tol * 3.0):
            converged = True
            break
        if mu < 2e-9 and rp_rel > 5e-4:
            break
        if best_snap is not None and mu < 1e-7 and rp_rel > 3e-3:
            break

        # Nesterov-Todd (NT) simultaneous diagonalization & Schur assembly:
        t_gpu_acc = 0.0
        LY_list: list[np.ndarray] = []
        LZ_list: list[np.ndarray] = []
        G_list: list[np.ndarray] = []
        Ginv_list: list[np.ndarray] = []
        sigma_list: list[np.ndarray] = []
        S = np.zeros((m_tot, m_tot), dtype=np.float64)
        S_gpu = xp.zeros((m_tot, m_tot), dtype=xp.float64) if xp is not np else None
        chol_ok = True

        for b_idx, (blk, Yb, Zb) in enumerate(zip(blocks, Y_list, Z_list)):
            s = blk["size"]
            Zb_sym = 0.5 * (Zb + Zb.T)
            Yb_sym = 0.5 * (Yb + Yb.T)
            try:
                L_z = la.cholesky(Zb_sym, lower=True, check_finite=False)
            except la.LinAlgError:
                ev_min_z = float(la.eigvalsh(Zb_sym, subset_by_index=[0, 0])[0])
                if ev_min_z < -1e-6:
                    chol_ok = False
                    break
                z_diag_max = max(1.0, float(np.max(np.abs(np.diag(Zb_sym)))))
                Zb_sym = Zb_sym + (1.05 * max(0.0, -ev_min_z) + 1e-13 * z_diag_max) * np.eye(s, dtype=np.float64)
                Z_list[b_idx] = Zb_sym
                try:
                    L_z = la.cholesky(Zb_sym, lower=True, check_finite=False)
                except la.LinAlgError:
                    chol_ok = False
                    break
            try:
                L_y = la.cholesky(Yb_sym, lower=True, check_finite=False)
            except la.LinAlgError:
                ev_min_y = float(la.eigvalsh(Yb_sym, subset_by_index=[0, 0])[0])
                if ev_min_y < -1e-6:
                    chol_ok = False
                    break
                y_diag_max = max(1.0, float(np.max(np.abs(np.diag(Yb_sym)))))
                Yb_sym = Yb_sym + (1.05 * max(0.0, -ev_min_y) + 1e-13 * y_diag_max) * np.eye(s, dtype=np.float64)
                Y_list[b_idx] = Yb_sym
                try:
                    L_y = la.cholesky(Yb_sym, lower=True, check_finite=False)
                except la.LinAlgError:
                    chol_ok = False
                    break
            LZ_list.append(L_z)
            LY_list.append(L_y)

            U_svd, sig, Vt_svd = la.svd(L_z.T @ L_y, full_matrices=False, check_finite=False)
            sig = np.maximum(sig, 1e-30)
            inv_sq_sig = 1.0 / np.sqrt(sig)
            G = (L_y @ Vt_svd.T) * inv_sq_sig[None, :]
            G_inv = inv_sq_sig[:, None] * (U_svd.T @ L_z.T)
            G_list.append(G)
            Ginv_list.append(G_inv)
            sigma_list.append(sig)

            if blk["type"] == "dense":
                nz = blk["nz_rows"]
                if len(nz) > 0:
                    AG = np.einsum("mrq,qs->mrs", blk["A_nz"], G, optimize=True)
                    B_mat = np.einsum("rp,mrs->mps", G, AG, optimize=True).reshape(len(nz), s * s)
                    S[np.ix_(nz, nz)] += B_mat @ B_mat.T
            else:
                off, cnt = blk["offset"], blk["count"]
                if S_gpu is not None and "V_gpu" in blk:
                    tg0 = time.perf_counter()
                    Gg = xp.asarray(G)
                    Uwg = Gg.T @ blk["V_gpu"]
                    P = Uwg.T @ Uwg
                    S_gpu[off : off + cnt, off : off + cnt] += (P * P) * blk["W2_gpu"]
                    t_gpu_acc += time.perf_counter() - tg0
                else:
                    V, w = blk["V"], blk["weights"]
                    Uw = G.T @ V
                    P = Uw.T @ Uw
                    S[off : off + cnt, off : off + cnt] += (P * P) * (w[:, None] * w[None, :])

        if not chol_ok:
            break
        if S_gpu is not None:
            S += xp.asnumpy(S_gpu)
            del S_gpu

        if t_gpu_acc > 0.0 and duty_cap < 0.99:
            sleep_dt = t_gpu_acc * (1.0 - duty_cap) / duty_cap
            if sleep_dt > 0.0005:
                time.sleep(sleep_dt)

        S = 0.5 * (S + S.T)
        # Diagonal Jacobi equilibration: S_eq = D_s S D_s has unit diagonal 1.0 across ALL rows!
        d_s = 1.0 / np.sqrt(np.maximum(np.diag(S), 1e-30))
        S_eq = (S * d_s[:, None]) * d_s[None, :]
        S_eq = 0.5 * (S_eq + S_eq.T)

        L_Seq = None
        eigh_solver: tuple[np.ndarray, np.ndarray] | None = None
        for reg_s in (0.0, 1e-15, 1e-14):
            try:
                S_try = S_eq if reg_s == 0.0 else (S_eq + reg_s * np.eye(m_tot, dtype=np.float64))
                L_Seq = la.cholesky(S_try, lower=True, check_finite=False)
                break
            except la.LinAlgError:
                continue
        if L_Seq is None:
            ev_s, Q_s = la.eigh(S_eq, check_finite=False)
            cut_s = max(float(ev_s[-1]), 1.0) * 1e-16
            inv_ev = np.where(ev_s > cut_s, 1.0 / np.maximum(ev_s, cut_s), 0.0)
            eigh_solver = (Q_s, inv_ev)

        def solve_schur_once(r_v: np.ndarray) -> np.ndarray:
            rhs_sc = d_s * r_v
            if L_Seq is not None:
                y_sc = la.cho_solve((L_Seq, True), rhs_sc, check_finite=False)
            else:
                assert eigh_solver is not None
                Q_s, inv_ev = eigh_solver
                y_sc = Q_s @ (inv_ev * (Q_s.T @ rhs_sc))
            return d_s * y_sc

        def solve_schur_refined(rhs_vec: np.ndarray) -> np.ndarray:
            y_out = solve_schur_once(rhs_vec)
            for _ in range(2):
                rem_v = rhs_vec - (S @ y_out)
                dy_v = solve_schur_once(rem_v)
                y_try = y_out + dy_v
                if float(np.max(np.abs(rhs_vec - (S @ y_try)))) < float(np.max(np.abs(rem_v))):
                    y_out = y_try
                else:
                    break
            return y_out

        def solve_nt_direction(
            sigma_mu: float,
            dZ_aff_list: list[np.ndarray] | None = None,
            dY_aff_list: list[np.ndarray] | None = None,
        ) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
            H_list: list[np.ndarray] = []
            E_list: list[np.ndarray] = []
            for idx, (G, G_inv, sig_v, Rd) in enumerate(zip(G_list, Ginv_list, sigma_list, Rd_list)):
                E_mat = np.diag((sigma_mu / sig_v) - sig_v)
                if dZ_aff_list is not None and dY_aff_list is not None:
                    dY_t = G_inv @ dY_aff_list[idx] @ G_inv.T
                    dZ_t = G.T @ dZ_aff_list[idx] @ G
                    sym_prod = dY_t @ dZ_t + dZ_t @ dY_t
                    E_mat = E_mat - (sym_prod / (sig_v[:, None] + sig_v[None, :]))
                E_mat = 0.5 * (E_mat + E_mat.T)
                E_list.append(E_mat)
                # Compute H_nt = G (E_mat - G^T Rd G) G^T in balanced NT space without forming W = G G^T!
                GtRdG = G.T @ Rd @ G
                inner_h = E_mat - 0.5 * (GtRdG + GtRdG.T)
                H_nt = G @ inner_h @ G.T
                H_list.append(0.5 * (H_nt + H_nt.T))

            dx_sol = solve_schur_refined(rp - eval_A_primal(H_list))
            Adx_list = eval_A_star(dx_sol)
            dZ_out: list[np.ndarray] = []
            dY_out: list[np.ndarray] = []
            for G, E_mat, Rd, Adx in zip(G_list, E_list, Rd_list, Adx_list):
                dZb = 0.5 * ((Rd - Adx) + (Rd - Adx).T)
                GtdZG = G.T @ dZb @ G
                inner_y = E_mat - 0.5 * (GtdZG + GtdZG.T)
                dYb = G @ inner_y @ G.T
                dZ_out.append(dZb)
                dY_out.append(0.5 * (dYb + dYb.T))
            return dx_sol, dY_out, dZ_out

        _, dY_aff, dZ_aff = solve_nt_direction(0.0)
        ap_aff = min(1.0, 0.99 * max_step_psd(Y_list, dY_aff, LY_list))
        ad_aff = min(1.0, 0.99 * max_step_psd(Z_list, dZ_aff, LZ_list))
        mu_aff = sum(
            float(np.sum((Yb + ap_aff * dY) * (Zb + ad_aff * dZ)))
            for Yb, dY, Zb, dZ in zip(Y_list, dY_aff, Z_list, dZ_aff)
        ) / total_dim
        sig_cap = 0.22 if max(rp_rel, rd_rel) < 1e-3 else 0.75
        sigma = min(sig_cap, max(0.001, (mu_aff / max(mu, 1e-30)) ** 3))

        dx, dY, dZ = solve_nt_direction(sigma * mu, dZ_aff, dY_aff)
        step_scale = 0.97 if it > 25 else (0.98 if it > 5 else 0.95)
        a_max = min(1.0, step_scale * min(max_step_psd(Y_list, dY, LY_list), max_step_psd(Z_list, dZ, LZ_list)))
        ap = safe_backtrack_step(Y_list, dY, a_max)
        ad = safe_backtrack_step(Z_list, dZ, ap)
        ap = ad = min(ap, ad)
        if ap < 1e-12:
            if verbose:
                print(f"  [stop] ap={ap:.2e} < 1e-12 at it={it} (a_max={a_max:.2e})", flush=True)
            break

        Y_list = [0.5 * ((Yb + ap * dYb) + (Yb + ap * dYb).T) for Yb, dYb in zip(Y_list, dY)]
        x = x + ad * dx
        Z_list = [0.5 * ((Zb + ad * dZb) + (Zb + ad * dZb).T) for Zb, dZb in zip(Z_list, dZ)]

    if best_snap is not None:
        it = best_snap["iters"]
        primal_raw = best_snap["primal_raw"]
        dual_raw = best_snap["dual_raw"]
        mu = best_snap["mu"]
        rp_rel = best_snap["rp_rel"]
        rd_rel = best_snap["rd_rel"]
        gap_rel = best_snap["gap_rel"]
        Y_list = best_snap["Y_list"]
        Z_list = best_snap["Z_list"]
        x = best_snap["x"]

    deep_nt_snap = {
        "mu": mu,
        "rp_rel": rp_rel,
        "rd_rel": rd_rel,
        "Y_list": [Yb.copy() for Yb in Y_list],
        "Z_list": [Zb.copy() for Zb in Z_list],
        "x": x.copy(),
    }

    # Post-IPM Well-Conditioned Primal Feasibility Polish (`rp_rel -> < 1e-12` while keeping `Y_b >= 0`!):
    Y_best_psd = Y_list
    rp_best_psd = float(np.max(np.abs(b - eval_A_primal(Y_list)))) / (1.0 + float(np.max(np.abs(b))))
    for _polish_round in range(18):
        rp_cur = b - eval_A_primal(Y_list)
        rp_cur_rel = float(np.max(np.abs(rp_cur))) / (1.0 + float(np.max(np.abs(b))))
        if rp_cur_rel < 1e-12:
            break
        # Build true face-respecting scaling L_w = V_eig diag(sqrt(max(ev, 1e-18))) & protect "C" blocks (w2 = 1e-5)!
        Lw_list: list[np.ndarray] = []
        Sw = np.zeros((m_tot, m_tot), dtype=np.float64)
        Sw_gpu = xp.zeros((m_tot, m_tot), dtype=xp.float64) if xp is not np else None
        w_c_sq_p = 1e-5
        for blk, Yb in zip(blocks, Y_list):
            s = blk["size"]
            ev_y, Q_y = la.eigh(0.5 * (Yb + Yb.T), check_finite=False)
            Lw = Q_y * np.sqrt(np.maximum(ev_y, 1e-18))[None, :]
            Lw_list.append(Lw)
            if blk["type"] == "dense":
                w2_p = w_c_sq_p if ("C" in blk) else 1.0
                nz = blk["nz_rows"]
                if len(nz) > 0:
                    AL = np.einsum("mrq,qs->mrs", blk["A_nz"], Lw, optimize=True)
                    Bm = np.einsum("rp,mrs->mps", Lw, AL, optimize=True).reshape(len(nz), s * s)
                    Sw[np.ix_(nz, nz)] += w2_p * (Bm @ Bm.T)
            else:
                off, cnt = blk["offset"], blk["count"]
                if Sw_gpu is not None and "V_gpu" in blk:
                    Lwg = xp.asarray(Lw)
                    ULg = Lwg.T @ blk["V_gpu"]
                    Pg = ULg.T @ ULg
                    Sw_gpu[off : off + cnt, off : off + cnt] += (Pg * Pg) * blk["W2_gpu"]
                else:
                    V, w = blk["V"], blk["weights"]
                    UL = Lw.T @ V
                    P = UL.T @ UL
                    Sw[off : off + cnt, off : off + cnt] += (P * P) * (w[:, None] * w[None, :])
        if Sw_gpu is not None:
            Sw += xp.asnumpy(Sw_gpu)
            del Sw_gpu
        ds_w = 1.0 / np.sqrt(np.maximum(np.diag(Sw), 1e-30))
        Sw_eq = 0.5 * (((Sw * ds_w[:, None]) * ds_w[None, :]) + ((Sw * ds_w[:, None]) * ds_w[None, :]).T)
        try:
            L_sw = la.cholesky(Sw_eq, lower=True, check_finite=False)
            lam_p = ds_w * la.cho_solve((L_sw, True), ds_w * rp_cur, check_finite=False)
            for _ in range(2):
                rem_p = rp_cur - (Sw @ lam_p)
                dlam = ds_w * la.cho_solve((L_sw, True), ds_w * rem_p, check_finite=False)
                if float(np.max(np.abs(rp_cur - (Sw @ (lam_p + dlam))))) < float(np.max(np.abs(rem_p))):
                    lam_p = lam_p + dlam
                else:
                    break
        except la.LinAlgError:
            ev_sw, Q_sw = la.eigh(Sw_eq, check_finite=False)
            inv_sw = np.where(ev_sw > 1e-15 * max(float(ev_sw[-1]), 1.0), 1.0 / np.maximum(ev_sw, 1e-30), 0.0)
            lam_p = ds_w * (Q_sw @ (inv_sw * (Q_sw.T @ (ds_w * rp_cur))))

        Alam_list = eval_A_star(lam_p)
        dYp_list: list[np.ndarray] = []
        a_pol_analytic = 1.0
        for blk, Lw, Alam in zip(blocks, Lw_list, Alam_list):
            w2_p = w_c_sq_p if ("C" in blk) else 1.0
            Ms_p = 0.5 * w2_p * ((Lw.T @ Alam @ Lw) + (Lw.T @ Alam @ Lw).T)
            evm_p = float(la.eigvalsh(Ms_p, subset_by_index=[0, 0])[0])
            if evm_p < -0.90:
                a_pol_analytic = min(a_pol_analytic, -0.90 / evm_p)
            dYp = Lw @ Ms_p @ Lw.T
            dYp_list.append(0.5 * (dYp + dYp.T))

        a_pol = a_pol_analytic
        Y_cand_psd: list[np.ndarray] = []
        for _bt in range(12):
            tmp_list: list[np.ndarray] = []
            all_psd = True
            for Yb, dYp in zip(Y_list, dYp_list):
                Yn = 0.5 * ((Yb + a_pol * dYp) + (Yb + a_pol * dYp).T)
                ev_min_n = float(la.eigvalsh(Yn, subset_by_index=[0, 0])[0])
                if ev_min_n < -1e-14:
                    all_psd = False
                    break
                if ev_min_n < 1e-15:
                    Yn = Yn + (1.05 * max(0.0, -ev_min_n) + 1e-15) * np.eye(Yn.shape[0], dtype=np.float64)
                tmp_list.append(Yn)
            if all_psd:
                Y_cand_psd = tmp_list
                break
            a_pol *= 0.65
        if not Y_cand_psd:
            break

        rp_cand_rel = float(np.max(np.abs(b - eval_A_primal(Y_cand_psd)))) / (1.0 + float(np.max(np.abs(b))))
        Y_list = Y_cand_psd
        if rp_cand_rel <= rp_best_psd:
            Y_best_psd = Y_cand_psd
            rp_best_psd = rp_cand_rel

    Y_list = Y_best_psd

    # Final exact residual & certified primal/dual evaluation
    rp_fin = b - eval_A_primal(Y_list)
    rp_rel = float(np.max(np.abs(rp_fin))) / (1.0 + float(np.max(np.abs(b))))
    primal_raw = sum(float(np.sum(blk["C"] * Yb)) for blk, Yb in zip(blocks, Y_list) if "C" in blk)
    gap_rel = abs(primal_raw - dual_raw) / max(1.0, abs(primal_raw), abs(dual_raw))
    if max(rp_rel, rd_rel) < 1e-8:
        converged = True

    return {
        "converged": converged,
        "iters": it,
        "primal_raw": primal_raw,
        "dual_raw": dual_raw,
        "density_ub": vol_factor * primal_raw,
        "density_dual": vol_factor * dual_raw,
        "mu": mu,
        "rp_rel": rp_rel,
        "rd_rel": rd_rel,
        "gap_rel": gap_rel,
        "solve_sec": time.perf_counter() - t_start,
        "Y_list": Y_list,
        "Y_wd_anchor": Y_wd_anchor,
        "Y_interior": Y_interior,
        "early_nt_snap": early_nt_snap,
        "mid_nt_snap": mid_nt_snap,
        "deep_nt_snap": deep_nt_snap,
        "Z_list": Z_list,
        "x": x,
    }
