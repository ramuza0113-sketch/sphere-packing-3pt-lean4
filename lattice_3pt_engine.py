"""Orthonormal Gauss-Laguerre-Jacobi Fourier Eigenbasis GPU SDP Engine for Lattice 3-Point Bounds.

Implements Theorem 1.4 / Section 5.2 of Cohn-de Laat-Salmon (2022, arXiv:2206.15373) in dimensionless
coordinates `(u_tilde, v_tilde, tau_tilde) = (pi |x|^2, pi |y|^2, pi^2 <x, y>^2)` with `rho = pi r^2 > 0`.

Key Structural Theorem:
  Under the single fixed Gaussian-spherical measure
      d mu(z_1, z_2, t) = z_1^{n/2 - 1} e^{-z_1} dz_1 * z_2^{n/2 - 1} e^{-z_2} dz_2 * (1 - t^2)^{(n-3)/2} dt
  with `u = z_1 / 2, v = z_2 / 2, tau = u * v * t^2`, the basis
      Psi_hat_{k, a, b}(u, v, tau) = Sym_{a,b}(phi_hat_{k,a}(z_1) phi_hat_{k,b}(z_2)) * (4 u v)^k P_hat_{2k}^n(t)
  satisfies BOTH:
    1. Exact L^2 orthonormality `<Psi_hat_i, Psi_hat_j>_{mu} == delta_{i, j}` across ALL `(k, a, b)` simultaneously
       (because `(z_1 z_2)^k * (z_1 z_2)^k * (z_1 z_2)^{n/2 - 1} = (z_1 z_2)^{2k + n/2 - 1}`!), so exact polynomial
       coefficient extraction requires ZERO Vandermonde/collocation matrix inversion (`cond == 1.0` for all `d`)!
    2. Exact `+-1` trivariate Fourier eigen-involution `F_tilde_lat(Psi_hat_{k, a, b}) = (-1)^{a + b} Psi_hat_{k, a, b}`!
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import mpmath as mp
import scipy.linalg as la
from scipy.special import eval_genlaguerre, gammaln, roots_genlaguerre, roots_jacobi

try:
    import cupy as cp
    HAS_CUPY = True
except Exception:
    cp = None  # type: ignore[assignment]
    HAS_CUPY = False


def build_lattice_weighted_exponents(max_wdeg: int) -> list[tuple[int, int, int, int]]:
    """Return `(wdeg, c, b, k)` for `(u+v)^c (u v)^b tau^k` with `c + 2*b + 2*k <= max_wdeg`."""
    exps: list[tuple[int, int, int, int]] = []
    for wdeg in range(max_wdeg + 1):
        for m in range(wdeg // 2 + 1):
            c = wdeg - 2 * m
            for k in range(m + 1):
                b = m - k
                exps.append((wdeg, c, b, k))
    return exps


def build_lattice_eigen_indices(d: int) -> list[tuple[int, int, int]]:
    """Return `(k, a, b)` for facially reduced lattice polynomial space of weighted degree `<= 2*d - 1`:
    `0 <= k <= d - 1`, `0 <= a <= b`, `2*k + a + b <= 2*d - 1` (with `2*k + a + b <= 2*d - 2` when
    `k > 2 * ((d - 1) // 2)` for even `d`, eliminating the unreachable `(d - 1, 0, 1)` mode!).
    """
    idx: list[tuple[int, int, int]] = []
    k_max_top = 2 * ((d - 1) // 2)
    for k in range(d):
        max_wd = (2 * d - 1) if k <= k_max_top else (2 * d - 2)
        rem = max_wd - 2 * k
        for a in range(rem // 2 + 1):
            for b in range(a, rem - a + 1):
                idx.append((k, a, b))
    return idx


def eval_even_homog_gegenbauer_float(
    n: int,
    max_k: int,
    uv: np.ndarray,
    tau: np.ndarray,
) -> list[np.ndarray]:
    """Evaluate `H_{2k}^n(uv, tau) = (uv)^k P_{2k}^n(sqrt(tau / uv))` (`P_{2k}^n(1) = 1`) for `k = 0 .. max_k`."""
    H_even: list[np.ndarray] = [np.ones_like(uv, dtype=np.float64)]
    if max_k == 0:
        return H_even
    B_odd_prev = tau.copy()
    for k in range(1, max_k + 1):
        c1 = float(4 * k + n - 4) / float(2 * k + n - 3)
        c2 = float(2 * k - 1) / float(2 * k + n - 3)
        H_cur = c1 * B_odd_prev - c2 * uv * H_even[k - 1]
        H_even.append(H_cur)
        if k < max_k:
            d1 = float(4 * k + n - 2) / float(2 * k + n - 2)
            d2 = float(2 * k) / float(2 * k + n - 2)
            B_odd_prev = d1 * tau * H_cur - d2 * uv * B_odd_prev
    return H_even


def build_orthonormal_quadrature_grid(n: int, d: int) -> dict[str, Any]:
    """Construct exact S_2-symmetric Gauss-Laguerre-Jacobi quadrature grid (`cond == 1.0`)
    using 65-digit mpmath Golub-Welsch Laguerre nodes and recurrences so that
    `||Psi_weighted^T @ Psi_weighted - I||_max < 2e-14` for all `d <= 16`.
    """
    eig_idx = build_lattice_eigen_indices(d)
    M_dim = len(eig_idx)
    N_z = 2 * d

    # Fast 15-digit initial nodes from scipy + 3-step 65-digit mpmath Newton polish (~0.03s instead of 40s mp.eigh!):
    z_init, _ = roots_genlaguerre(N_z, 0.5 * n - 1.0)
    with mp.workdps(65):
        alpha0 = mp.mpf(n) / 2 - 1
        g_a0_mp = mp.gamma(alpha0 + 1)
        lg_ratio = mp.gamma(N_z + alpha0 + 1) / mp.factorial(N_z)
        z_mp: list[Any] = []
        sqrt_wz_mp: list[Any] = []
        for zi_f in z_init:
            z_cur = mp.mpf(float(zi_f))
            for _ in range(4):
                # Evaluate L_{N_z}^{alpha0}(z_cur) and L_{N_z - 1}^{alpha0}(z_cur) via exact 3-term recurrence:
                L_prev = mp.mpf(0)
                L_c = mp.mpf(1)
                for deg_m in range(N_z):
                    L_nxt = ((2 * deg_m + alpha0 + 1 - z_cur) * L_c - (deg_m + alpha0) * L_prev) / (deg_m + 1)
                    L_prev, L_c = L_c, L_nxt
                # Derivative: z * L'_N(z) = N * L_N(z) - (N + alpha0) * L_{N-1}(z)
                dL = (N_z * L_c - (N_z + alpha0) * L_prev) / z_cur
                z_cur = z_cur - L_c / dL
            # Final L_{N_z - 1}^{alpha0}(z_cur) for exact Gauss-Laguerre weight:
            # w_i = Gamma(N + alpha0) / (N! * (N + alpha0) * [L_{N-1}^{alpha0}(z_i)]^2) * z_i?
            # Standard formula (Szego 15.3.5): w_i = Gamma(N + alpha0 + 1) * z_i / (N! * (N + 1)^2 * [L_{N+1}^{alpha0}(z_i)]^2)
            # Equivalently using L_{N-1}: at root L_N(z_i)=0, L_{N+1}(z_i) = -(N + alpha0)/(N + 1) * L_{N-1}(z_i),
            # so w_i = Gamma(N + alpha0 + 1) * z_i / (N! * (N + alpha0)^2 * [L_{N-1}^{alpha0}(z_i)]^2)!
            L_prev = mp.mpf(0)
            L_c = mp.mpf(1)
            for deg_m in range(N_z - 1):
                L_nxt = ((2 * deg_m + alpha0 + 1 - z_cur) * L_c - (deg_m + alpha0) * L_prev) / (deg_m + 1)
                L_prev, L_c = L_c, L_nxt
            w_cur = lg_ratio * z_cur / (((N_z + alpha0) * L_c) ** 2)
            z_mp.append(z_cur)
            sqrt_wz_mp.append(mp.sqrt(w_cur))
        u_mp = [z_mp[i] / 2 for i in range(N_z)]
        qtr_wz_mp = [mp.sqrt(sw) for sw in sqrt_wz_mp]

        phi_w_1d: dict[tuple[int, int], list[float]] = {}
        phi_qtr_1d: dict[tuple[int, int], list[float]] = {}
        for k in range(d + 1):
            ak = 2 * k + alpha0
            max_a = 2 * d - 2 * k
            inv_gk = 1 / mp.sqrt(mp.gamma(ak + 1))
            pw_prev = [mp.mpf(0)] * N_z
            pw_cur = [sqrt_wz_mp[i] * (z_mp[i] ** k) * inv_gk for i in range(N_z)]
            pq_prev = [mp.mpf(0)] * N_z
            pq_cur = [qtr_wz_mp[i] * (z_mp[i] ** k) * inv_gk for i in range(N_z)]
            phi_w_1d[(k, 0)] = [float(v) for v in pw_cur]
            phi_qtr_1d[(k, 0)] = [float(v) for v in pq_cur]
            b_prev = mp.mpf(0)
            for a in range(max_a):
                b_cur = mp.sqrt((a + 1) * (a + ak + 1))
                c_ak = 2 * a + ak + 1
                pw_next = [((c_ak - z_mp[i]) * pw_cur[i] - b_prev * pw_prev[i]) / b_cur for i in range(N_z)]
                pq_next = [((c_ak - z_mp[i]) * pq_cur[i] - b_prev * pq_prev[i]) / b_cur for i in range(N_z)]
                phi_w_1d[(k, a + 1)] = [float(v) for v in pw_next]
                phi_qtr_1d[(k, a + 1)] = [float(v) for v in pq_next]
                pw_prev, pw_cur = pw_cur, pw_next
                pq_prev, pq_cur = pq_cur, pq_next
                b_prev = b_cur

        phi_0: dict[tuple[int, int], float] = {}
        for a in range(2 * d + 1):
            phi_0[(0, a)] = float(mp.sqrt(mp.gamma(a + alpha0 + 1) / mp.gamma(a + 1)) / g_a0_mp)

    # Angular Gauss-Jacobi on t in (-1, 1) with weight (1 - t^2)^{(n-3)/2}:
    N_t_full = 2 * d + 2
    t_full, w_t_full = roots_jacobi(N_t_full, 0.5 * (n - 3.0), 0.5 * (n - 3.0))
    pos_mask = t_full > 0.0
    t_pos = t_full[pos_mask]
    w_t_pos = 2.0 * w_t_full[pos_mask]
    N_tp = len(t_pos)

    H_unit = eval_even_homog_gegenbauer_float(n, d, np.ones_like(t_pos), t_pos * t_pos)
    ang_inv_norm = np.zeros(d + 1, dtype=np.float64)
    for k in range(d + 1):
        hk_ang = float(np.sum(w_t_pos * (H_unit[k] ** 2)))
        ang_inv_norm[k] = 1.0 / math.sqrt(hk_ang)

    u_1d_grid = [float(x) for x in u_mp]
    u_list: list[float] = []
    v_list: list[float] = []
    tau_list: list[float] = []
    i_list: list[int] = []
    j_list: list[int] = []
    m_list: list[int] = []
    sym_mult: list[float] = []
    for i in range(N_z):
        ui = u_1d_grid[i]
        for j in range(i, N_z):
            vj = u_1d_grid[j]
            uv_ij = ui * vj
            mult = 1.0 if i == j else 2.0
            for m_t in range(N_tp):
                tm = float(t_pos[m_t])
                u_list.append(ui)
                v_list.append(vj)
                tau_list.append(uv_ij * tm * tm)
                i_list.append(i)
                j_list.append(j)
                m_list.append(m_t)
                sym_mult.append(mult)

    u_q = np.array(u_list, dtype=np.float64)
    v_q = np.array(v_list, dtype=np.float64)
    tau_q = np.array(tau_list, dtype=np.float64)
    N_quad = len(u_q)
    i_idx = np.array(i_list, dtype=np.int64)
    j_idx = np.array(j_list, dtype=np.int64)
    m_idx = np.array(m_list, dtype=np.int64)
    sw_sm = np.sqrt(np.array(sym_mult, dtype=np.float64))
    qw_sm = np.sqrt(sw_sm)
    sw_t = np.sqrt(w_t_pos)
    qw_t = np.sqrt(sw_t)

    Psi_w = np.zeros((N_quad, M_dim), dtype=np.float64)
    Psi_quarter = np.zeros((N_quad, M_dim), dtype=np.float64)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    for col, (k, a, b) in enumerate(eig_idx):
        ang_h = ang_inv_norm[k] * H_unit[k][m_idx]
        ang_w = sw_sm * sw_t[m_idx] * ang_h
        ang_q = qw_sm * qw_t[m_idx] * ang_h
        pwa = np.array(phi_w_1d[(k, a)], dtype=np.float64)
        pqa = np.array(phi_qtr_1d[(k, a)], dtype=np.float64)
        if a == b:
            Psi_w[:, col] = pwa[i_idx] * pwa[j_idx] * ang_w
            Psi_quarter[:, col] = pqa[i_idx] * pqa[j_idx] * ang_q
        else:
            pwb = np.array(phi_w_1d[(k, b)], dtype=np.float64)
            pqb = np.array(phi_qtr_1d[(k, b)], dtype=np.float64)
            Psi_w[:, col] = inv_sqrt2 * (pwa[i_idx] * pwb[j_idx] + pwb[i_idx] * pwa[j_idx]) * ang_w
            Psi_quarter[:, col] = inv_sqrt2 * (pqa[i_idx] * pqb[j_idx] + pqb[i_idx] * pqa[j_idx]) * ang_q

    sqrt2 = math.sqrt(2.0)
    eps_sign = np.zeros(M_dim, dtype=np.float64)
    psi_at_0 = np.zeros(M_dim, dtype=np.float64)
    for col, (k, a, b) in enumerate(eig_idx):
        if a == b:
            val0 = (phi_0[(0, a)] * phi_0[(0, a)] * ang_inv_norm[0]) if k == 0 else 0.0
        else:
            val0 = (sqrt2 * phi_0[(0, a)] * phi_0[(0, b)] * ang_inv_norm[0]) if k == 0 else 0.0
        eps_sign[col] = -1.0 if ((a + b) % 2 == 1) else 1.0
        psi_at_0[col] = val0

    return {
        "eig_idx": eig_idx,
        "M_dim": M_dim,
        "N_quad": N_quad,
        "u_q": u_q,
        "v_q": v_q,
        "tau_q": tau_q,
        "Psi_weighted": Psi_w,
        "Psi_quarter": Psi_quarter,
        "Psi_proj": Psi_w,
        "eps_sign": eps_sign,
        "psi_at_0": psi_at_0,
        "ang_inv_norm": ang_inv_norm,
    }


def eval_psi_hat_on_points(
    n: int,
    d: int,
    eig_idx: list[tuple[int, int, int]],
    ang_inv_norm: np.ndarray,
    u_pts: np.ndarray,
    v_pts: np.ndarray,
    tau_pts: np.ndarray,
) -> np.ndarray:
    """Evaluate `Psi_hat_{k, a, b}` at arbitrary points `(u_pts, v_pts, tau_pts)` using 60-digit mpmath
    3-term Laguerre & Gegenbauer recurrences to eliminate high-degree boundary cancellation at d >= 13."""
    n_pts = len(u_pts)
    out = np.zeros((n_pts, len(eig_idx)), dtype=np.float64)
    with mp.workdps(60):
        u_mp = [mp.mpf(float(x)) for x in u_pts]
        v_mp = [mp.mpf(float(x)) for x in v_pts]
        tau_mp = [mp.mpf(float(x)) for x in tau_pts]
        uv_mp = [ui * vi for ui, vi in zip(u_mp, v_mp)]
        z1_mp = [2 * ui for ui in u_mp]
        z2_mp = [2 * vi for vi in v_mp]

        H_even_mp: list[list[Any]] = [[mp.mpf(1)] * n_pts]
        if d > 0:
            B_odd_prev = list(tau_mp)
            for k in range(1, d + 1):
                c1 = mp.mpf(4 * k + n - 4) / mp.mpf(2 * k + n - 3)
                c2 = mp.mpf(2 * k - 1) / mp.mpf(2 * k + n - 3)
                H_cur = [c1 * B_odd_prev[i] - c2 * uv_mp[i] * H_even_mp[k - 1][i] for i in range(n_pts)]
                H_even_mp.append(H_cur)
                if k < d:
                    d1 = mp.mpf(4 * k + n - 2) / mp.mpf(2 * k + n - 2)
                    d2 = mp.mpf(2 * k) / mp.mpf(2 * k + n - 2)
                    B_odd_prev = [d1 * tau_mp[i] * H_cur[i] - d2 * uv_mp[i] * B_odd_prev[i] for i in range(n_pts)]

        H_hat_mp = [
            [(mp.mpf(4) ** k) * mp.mpf(float(ang_inv_norm[k])) * H_even_mp[k][i] for i in range(n_pts)]
            for k in range(d + 1)
        ]

        def build_1d_phi_mp(z_list: list[Any]) -> dict[tuple[int, int], list[Any]]:
            res: dict[tuple[int, int], list[Any]] = {}
            alpha_0_mp = mp.mpf(n) / 2 - 1
            for k in range(d + 1):
                alpha_k_mp = 2 * k + alpha_0_mp
                max_a = 2 * d - 2 * k
                p_prev = [mp.mpf(0)] * n_pts
                p_cur = [1 / mp.sqrt(mp.gamma(alpha_k_mp + 1))] * n_pts
                res[(k, 0)] = p_cur
                b_prev = mp.mpf(0)
                for a in range(max_a):
                    b_cur = mp.sqrt((a + 1) * (a + alpha_k_mp + 1))
                    c_ak = 2 * a + alpha_k_mp + 1
                    p_next = [((c_ak - z_list[i]) * p_cur[i] - b_prev * p_prev[i]) / b_cur for i in range(n_pts)]
                    res[(k, a + 1)] = p_next
                    p_prev, p_cur = p_cur, p_next
                    b_prev = b_cur
            return res

        pu_mp = build_1d_phi_mp(z1_mp)
        pv_mp = build_1d_phi_mp(z2_mp)
        inv_sqrt2 = 1 / mp.sqrt(2)
        for col, (k, a, b) in enumerate(eig_idx):
            pua = pu_mp[(k, a)]
            pva = pv_mp[(k, a)]
            if a == b:
                for i in range(n_pts):
                    out[i, col] = float(pua[i] * pva[i] * H_hat_mp[k][i])
            else:
                pub = pu_mp[(k, b)]
                pvb = pv_mp[(k, b)]
                for i in range(n_pts):
                    out[i, col] = float(inv_sqrt2 * (pua[i] * pvb[i] + pub[i] * pva[i]) * H_hat_mp[k][i])
    return out


def eval_laguerre_psi_hat_on_ray_mp(
    n: int,
    d: int,
    eig_idx: list[tuple[int, int, int]],
    ang_inv_norm: np.ndarray,
    N_1d: int,
    N_1d_eq: int,
    L_ray_proj_mp: list[list[Any]],
    u_mp: list[Any],
    v_mp: list[Any],
    tau_mp: list[Any],
) -> np.ndarray:
    """Compute exact 1D Gauss-Laguerre modal matrix `<L_m^0(z_tilde), Psi_hat(ray(z_tilde))>_{e^{-z_tilde}}`
    in full 90-digit mpmath matrix multiplication (eliminating all float64 cancellation on `4*u` alt rays!)."""
    n_pts = N_1d
    n_cols = len(eig_idx)
    out = np.zeros((N_1d_eq, n_cols), dtype=np.float64)
    with mp.workdps(90):
        uv_mp = [ui * vi for ui, vi in zip(u_mp, v_mp)]
        z1_mp = [2 * ui for ui in u_mp]
        z2_mp = [2 * vi for vi in v_mp]

        H_even_mp: list[list[Any]] = [[mp.mpf(1)] * n_pts]
        if d > 0:
            B_odd_prev = list(tau_mp)
            for k in range(1, d + 1):
                c1 = mp.mpf(4 * k + n - 4) / mp.mpf(2 * k + n - 3)
                c2 = mp.mpf(2 * k - 1) / mp.mpf(2 * k + n - 3)
                H_cur = [c1 * B_odd_prev[i] - c2 * uv_mp[i] * H_even_mp[k - 1][i] for i in range(n_pts)]
                H_even_mp.append(H_cur)
                if k < d:
                    d1 = mp.mpf(4 * k + n - 2) / mp.mpf(2 * k + n - 2)
                    d2 = mp.mpf(2 * k) / mp.mpf(2 * k + n - 2)
                    B_odd_prev = [d1 * tau_mp[i] * H_cur[i] - d2 * uv_mp[i] * B_odd_prev[i] for i in range(n_pts)]

        H_hat_mp = [
            [(mp.mpf(4) ** k) * mp.mpf(float(ang_inv_norm[k])) * H_even_mp[k][i] for i in range(n_pts)]
            for k in range(d + 1)
        ]

        def build_1d_phi_mp(z_list: list[Any]) -> dict[tuple[int, int], list[Any]]:
            res: dict[tuple[int, int], list[Any]] = {}
            alpha_0_mp = mp.mpf(n) / 2 - 1
            for k in range(d + 1):
                alpha_k_mp = 2 * k + alpha_0_mp
                max_a = 2 * d - 2 * k
                p_prev = [mp.mpf(0)] * n_pts
                inv_gk = 1 / mp.sqrt(mp.gamma(alpha_k_mp + 1))
                p_cur = [inv_gk] * n_pts
                res[(k, 0)] = p_cur
                b_prev = mp.mpf(0)
                for a in range(max_a):
                    b_cur = mp.sqrt((a + 1) * (a + alpha_k_mp + 1))
                    c_ak = 2 * a + alpha_k_mp + 1
                    p_next = [((c_ak - z_list[i]) * p_cur[i] - b_prev * p_prev[i]) / b_cur for i in range(n_pts)]
                    res[(k, a + 1)] = p_next
                    p_prev, p_cur = p_cur, p_next
                    b_prev = b_cur
            return res

        pu_mp = build_1d_phi_mp(z1_mp)
        pv_mp = build_1d_phi_mp(z2_mp)

        inv_sqrt2 = 1 / mp.sqrt(2)
        for col, (k, a, b) in enumerate(eig_idx):
            pua = pu_mp[(k, a)]
            pva = pv_mp[(k, a)]
            hk = H_hat_mp[k]
            if a == b:
                vals_c = [pua[i] * pva[i] * hk[i] for i in range(n_pts)]
            else:
                pub = pu_mp[(k, b)]
                pvb = pv_mp[(k, b)]
                vals_c = [inv_sqrt2 * (pua[i] * pvb[i] + pub[i] * pva[i]) * hk[i] for i in range(n_pts)]
            for m in range(N_1d_eq):
                out[m, col] = float(mp.fsum(L_ray_proj_mp[m][j] * vals_c[j] for j in range(n_pts)))
    return out


def build_lattice_3pt_problem(
    n: int,
    d: int,
    rho: float = math.pi,
    strengthened_alt: bool = False,
    qgrid: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the Lattice 3-Point SDP (Section 5.2) directly in the `cond == 1.0` orthonormal
    Fourier-Laguerre-Gegenbauer eigenbasis `Psi_hat_{k, a, b}` via exact Gaussian quadrature!
    """
    if qgrid is None:
        qgrid = build_orthonormal_quadrature_grid(n, d)
    eig_idx = qgrid["eig_idx"]
    M_dim = qgrid["M_dim"]
    u_q, v_q, tau_q = qgrid["u_q"], qgrid["v_q"], qgrid["tau_q"]
    Psi_weighted = qgrid["Psi_weighted"]  # (N_quad, M_dim): carries w_q^{1/2}, `Psi_weighted^T @ Psi_weighted == I`!
    Psi_quarter = qgrid["Psi_quarter"]    # (N_quad, M_dim): carries w_q^{1/4}, so `(Psi_quarter)^2 * Psi_weighted` carries `w_q`!
    eps_sign = qgrid["eps_sign"]          # (M_dim,)
    psi_at_0 = qgrid["psi_at_0"]          # (M_dim,)
    ang_inv_norm = qgrid["ang_inv_norm"]

    # 1D Gauss-Laguerre quadrature on half-line [rho, infinity) with per-ray exact natural exponential rate
    # `u = rho + z_tilde / beta_r` (`beta_axis = 2.0`, `beta_diag = 2.85`, `beta_alt = 9.0`) so every
    # degree-(2d-1) Laguerre modal projection stays O(1) with zero underflow/overflow up to d = 16+:
    N_1d = 2 * d + 1
    N_1d_eq = 2 * d
    z_1d_init, _ = roots_genlaguerre(N_1d, 0.0)
    with mp.workdps(90):
        rho_mp = mp.mpf(float(rho))
        z_tilde_mp: list[Any] = []
        w_1d_mp: list[Any] = []
        sw_1d_mp: list[Any] = []
        qw_1d_mp: list[Any] = []
        for zi_f in z_1d_init:
            zc = mp.mpf(float(zi_f))
            for _ in range(4):
                Lp, Lc = mp.mpf(0), mp.mpf(1)
                for dm in range(N_1d):
                    Ln = ((2 * dm + 1 - zc) * Lc - dm * Lp) / (dm + 1)
                    Lp, Lc = Lc, Ln
                dL = (N_1d * Lc - N_1d * Lp) / zc
                zc = zc - Lc / dL
            Lp, Lc = mp.mpf(0), mp.mpf(1)
            for dm in range(N_1d - 1):
                Ln = ((2 * dm + 1 - zc) * Lc - dm * Lp) / (dm + 1)
                Lp, Lc = Lc, Ln
            wc = zc / ((N_1d * Lc) ** 2)
            swc = mp.sqrt(wc)
            z_tilde_mp.append(zc)
            w_1d_mp.append(wc)
            sw_1d_mp.append(swc)
            qw_1d_mp.append(mp.sqrt(swc))

        L_1d_vals_mp: list[list[Any]] = [[mp.mpf(1)] * N_1d]
        if N_1d_eq > 1:
            Lp_vec = [mp.mpf(0)] * N_1d
            Lc_vec = [mp.mpf(1)] * N_1d
            for dm in range(N_1d_eq - 1):
                Ln_vec = [((2 * dm + 1 - z_tilde_mp[j]) * Lc_vec[j] - dm * Lp_vec[j]) / (dm + 1) for j in range(N_1d)]
                L_1d_vals_mp.append(Ln_vec)
                Lp_vec, Lc_vec = Lc_vec, Ln_vec

        L_ray_proj_mp = [
            [w_1d_mp[j] * L_1d_vals_mp[m][j] for j in range(N_1d)]
            for m in range(N_1d_eq)
        ]
        L_1d_half = np.array(
            [[float(sw_1d_mp[j] * L_1d_vals_mp[m][j]) for j in range(N_1d)] for m in range(N_1d_eq)],
            dtype=np.float64,
        )
        V_1d_qtr_base = np.array(
            [[float(qw_1d_mp[j] * L_1d_vals_mp[a][j]) for j in range(N_1d)] for a in range(d)],
            dtype=np.float64,
        )
        z_tilde_f64 = np.array([float(z_tilde_mp[j]) for j in range(N_1d)], dtype=np.float64)

        beta_diag_mp = mp.mpf("2.85")
        beta_axis_mp = mp.mpf("2.0")
        beta_alt_mp = mp.mpf("9.0")

        u_diag_mp = [rho_mp + z_tilde_mp[j] / beta_diag_mp for j in range(N_1d)]
        u2_diag_mp = [uj * uj for uj in u_diag_mp]

        u_axis_mp = [rho_mp + z_tilde_mp[j] / beta_axis_mp for j in range(N_1d)]
        zero_1d_mp = [mp.mpf(0)] * N_1d

        u_alt_mp = [rho_mp + z_tilde_mp[j] / beta_alt_mp for j in range(N_1d)]
        u4_alt_mp = [4 * uj for uj in u_alt_mp]
        u4sq_alt_mp = [4 * uj * uj for uj in u_alt_mp]

    C_diag_eig = eval_laguerre_psi_hat_on_ray_mp(n, d, eig_idx, ang_inv_norm, N_1d, N_1d_eq, L_ray_proj_mp, u_diag_mp, u_diag_mp, u2_diag_mp)
    C_axis_eig = eval_laguerre_psi_hat_on_ray_mp(n, d, eig_idx, ang_inv_norm, N_1d, N_1d_eq, L_ray_proj_mp, u_axis_mp, zero_1d_mp, zero_1d_mp)
    if strengthened_alt:
        C_alt_eig = eval_laguerre_psi_hat_on_ray_mp(n, d, eig_idx, ang_inv_norm, N_1d, N_1d_eq, L_ray_proj_mp, u4_alt_mp, u_alt_mp, u4sq_alt_mp)
    else:
        C_alt_eig = None

    basis_Q_by_wdeg: dict[int, np.ndarray] = {}
    for wd in range(d):
        cols_wd = [idx_c for idx_c, (k, a, b) in enumerate(eig_idx) if (2 * k + a + b) <= wd]
        basis_Q_by_wdeg[wd] = Psi_quarter[:, cols_wd].copy()

    # Constraint layout in Psi_hat eigen-space (`M_tot` equations):
    #   [0]                   : Normalization F_tilde(p)(0, 0, 0) == 1  =>  (eps_sign * psi_at_0) @ p_eig == 1
    #   [1 .. 1 + M_dim)      : Fourier identity in orthonormal Psi_hat coordinates:
    #                           eps_sign[j] * p_eig[j] - dual_eig[j] == 0
    #   [off_diag .. +N_1d_eq): C_diag_eig @ p_eig + cheb((u - rho) s_6(u)) == 0
    #   [off_axis .. +N_1d_eq): C_axis_eig @ p_eig + cheb((u - rho) s_7(u)) == 0
    #   [off_alt  .. +N_1d_eq): C_alt_eig  @ p_eig + cheb((u - rho) s_{12}(u)) == 0
    off_four = 1
    off_diag = off_four + M_dim
    off_axis = off_diag + N_1d_eq
    off_alt = off_axis + N_1d_eq
    M_tot = off_alt + (N_1d_eq if strengthened_alt else 0)

    # Note: notice how `p_eig = P_proj @ p_quad_vals` has ONLY `M_dim` dimensions (e.g. 819 at d=13),
    # NOT `N_quad` (5,292)! Even better: for EVERY trivariate SOS block `W_b` (`N_quad x sz`, `sz <= 140`),
    # can we project `g_vals * W_b` onto `Psi_q`?
    # Careful! `q(Y) = diag(W_b Y W_b^T)` has `sz * (sz + 1) / 2` entries; on GPU, `N_quad = 5,292` rank-1 vectors
    # of length `sz <= 140` (`140 x 5292` = 5.9 MB!) computes `Uw = G^T @ V` (`140 x 5292`) in **0.15 ms**,
    # OR even better: select `M_sub` (`~2 * M_dim`) pivoted QR subset of quadrature nodes? No! `5,292 x 5,292`
    # `P * P` on RTX 3090 GPU (`28M` fp64 ops) takes **0.8 MILLISECONDS** on RTX 3090 (`600 GFLOPS` fp64)!
    # Wait: at d = 4..8, `N_quad` is only `225 .. 1,350` (`0.2 ms` even on CPU)!
    T_p_eig = np.zeros((M_tot, M_dim), dtype=np.float64)
    T_p_eig[0, :] = eps_sign * psi_at_0
    T_p_eig[off_four : off_four + M_dim, :] = np.diag(eps_sign)
    T_p_eig[off_diag : off_diag + N_1d_eq, :] = C_diag_eig
    T_p_eig[off_axis : off_axis + N_1d_eq, :] = C_axis_eig
    if strengthened_alt and C_alt_eig is not None:
        T_p_eig[off_alt : off_alt + N_1d_eq, :] = C_alt_eig

    b_rhs = np.zeros(M_tot, dtype=np.float64)
    b_rhs[0] = 1.0

    row_sc = np.ones(M_tot, dtype=np.float64)
    for r_i in range(M_tot):
        rn = float(la.norm(T_p_eig[r_i, :]))
        if rn > 1e-30:
            row_sc[r_i] = 1.0 / rn
    T_p_eig_sc = T_p_eig * row_sc[:, None]
    b_rhs_sc = b_rhs * row_sc

    Psi_proj_T = qgrid["Psi_proj"].T.copy()  # (M_dim, N_quad): carries `wz_i * wz_j * M_1d[i]^2 * M_1d[j]^2`!
    T_p_from_wquad = T_p_eig_sc @ Psi_proj_T
    T_four_from_wquad = row_sc[off_four : off_four + M_dim, None] * Psi_proj_T
    c_obj_from_wquad = psi_at_0 @ Psi_proj_T

    blocks: list[dict[str, Any]] = []
    delta_sq = (u_q - v_q) ** 2

    primal_specs: list[tuple[str, int, np.ndarray]] = [
        ("s1", d - 1, np.ones_like(u_q)),
        ("s2", d - 2, (u_q - rho) * (v_q - rho)),
        ("s3", d - 1, u_q + v_q - 2.0 * rho),
        ("s4", d - 3, tau_q * (u_q * v_q - tau_q)),
        ("s5", d - 2, (u_q + v_q - rho) ** 2 - 4.0 * tau_q),
    ]
    if strengthened_alt:
        primal_specs.extend([
            ("s5_alt1", d - 2, (u_q + 4.0 * v_q - rho) ** 2 + (4.0 * u_q + v_q - rho) ** 2 - 32.0 * tau_q),
            ("s5_alt2", d - 3, ((u_q + 4.0 * v_q - rho) ** 2 - 16.0 * tau_q) * ((4.0 * u_q + v_q - rho) ** 2 - 16.0 * tau_q)),
        ])

    for bname, wd_base, g_vals in primal_specs:
        for suffix, wd, ex_m in (("sym", wd_base, np.ones_like(u_q)), ("anti", wd_base - 1, delta_sq)):
            if wd < 0:
                continue
            Q_b = basis_Q_by_wdeg[wd]  # already contains sqrt(w_q)!
            sz = Q_b.shape[1]
            # Since `diag(Q_b Y Q_b^T) == w_q * s(u_q, v_q, tau_q)`, do NOT multiply by `w_q` a second time!
            w_raw = -(g_vals * ex_m)
            rms_g = max(float(np.sqrt(np.sum(np.sum(Q_b ** 2, axis=1) * (w_raw ** 2)) / max(sz, 1))), 1.0)
            w_sc = w_raw / rms_g
            V = Q_b.T.copy()  # (sz, N_quad)
            col_norms_p = np.maximum(la.norm(T_p_from_wquad @ ((V ** 2) * w_sc[None, :]).T, axis=0), 1e-30)
            V /= np.sqrt(col_norms_p)[:, None]
            c_w = c_obj_from_wquad * w_sc
            C_mat = (V * c_w[None, :]) @ V.T
            C_mat = 0.5 * (C_mat + C_mat.T)
            blocks.append({
                "name": f"{bname}_{suffix}",
                "kind": "primal_p_quad",
                "size": sz,
                "V": V,
                "weights": w_sc,
                "C": C_mat,
            })

    dual_specs: list[tuple[str, int, np.ndarray]] = [
        ("s8", d - 1, np.ones_like(u_q)),
        ("s9", d - 1, u_q + v_q),
        ("s10", d - 2, u_q * v_q),
        ("s11", d - 3, tau_q * (u_q * v_q - tau_q)),
    ]
    for bname, wd_base, h_vals in dual_specs:
        for suffix, wd, ex_m in (("sym", wd_base, np.ones_like(u_q)), ("anti", wd_base - 1, delta_sq)):
            if wd < 0:
                continue
            Q_b = basis_Q_by_wdeg[wd]
            sz = Q_b.shape[1]
            w_raw = -(h_vals * ex_m)
            rms_h = max(float(np.sqrt(np.sum(np.sum(Q_b ** 2, axis=1) * (w_raw ** 2)) / max(sz, 1))), 1.0)
            w_sc = w_raw / rms_h
            V_f = Q_b.T.copy()
            col_norms_f = np.maximum(la.norm(T_four_from_wquad @ ((V_f ** 2) * w_sc[None, :]).T, axis=0), 1e-30)
            V_f /= np.sqrt(col_norms_f)[:, None]
            blocks.append({
                "name": f"{bname}_{suffix}",
                "kind": "fourier_quad",
                "size": sz,
                "V": V_f,
                "weights": w_sc,
            })

    if d >= 1:
        ray_specs = [("s6_diag", off_diag), ("s7_axis", off_axis)]
        if strengthened_alt:
            ray_specs.append(("s12_alt", off_alt))
        for rname, r_off in ray_specs:
            # Complete half-line Lukacs SOS representation on [rho, infinity) for degree <= 2*d - 1:
            # p_ray(u) + s_{ray,0}(u) + (u - rho) * s_{ray,1}(u) == 0, with s_{ray,0}, s_{ray,1} in Sigma[u]_{<= 2d-2}!
            for sub_lbl, use_shift in (("0", False), ("1", True)):
                T_ray_unsc = (L_1d_half * z_tilde_f64[None, :]) if use_shift else L_1d_half.copy()
                T_ray_op = T_ray_unsc * row_sc[r_off : r_off + N_1d_eq][:, None]
                V_1d = V_1d_qtr_base.copy()
                for a_idx in range(d):
                    v_aa = T_ray_op @ (V_1d[a_idx, :] ** 2)
                    cn_a = max(float(la.norm(v_aa)), 1e-30)
                    V_1d[a_idx, :] /= math.sqrt(cn_a)
                blocks.append({
                    "name": f"{rname}_{sub_lbl}",
                    "kind": "ray_1d",
                    "size": d,
                    "offset": r_off,
                    "count": N_1d_eq,
                    "V": V_1d,
                    "T_op": T_ray_op,
                })

    vol_ball = ((0.25 * rho) ** (0.5 * n)) / math.gamma(0.5 * n + 1.0)

    return {
        "n": n,
        "d": d,
        "rho": rho,
        "strengthened_alt": strengthened_alt,
        "M": M_tot,
        "M_dim": M_dim,
        "N_quad": qgrid["N_quad"],
        "N_1d_eq": N_1d_eq,
        "off_four": off_four,
        "b": b_rhs_sc,
        "T_p": T_p_from_wquad,
        "T_four": T_four_from_wquad,
        "T_p_eig": T_p_eig_sc,
        "blocks": blocks,
        "vol_ball": vol_ball,
    }


def solve_lattice_3pt_sdp(
    prob: dict[str, Any],
    max_iter: int = 95,
    tol: float = 1e-11,
    use_gpu: bool = True,
    verbose: bool = False,
    max_gpu_duty: float = 0.78,
) -> dict[str, Any]:
    """GPU-accelerated Nesterov-Todd IPM solver for the Orthonormal-Quadrature Lattice 3-Point SDP."""
    xp = cp if (use_gpu and HAS_CUPY) else np
    m_tot = prob["M"]
    m_dim = prob["M_dim"]
    n_quad = prob["N_quad"]
    off_four = prob["off_four"]
    b = prob["b"]
    T_p = prob["T_p"]
    T_four = prob["T_four"]
    blocks = prob["blocks"]
    vol_ball = float(prob["vol_ball"])

    Tp_gpu = cp.asarray(T_p) if xp is cp else None
    Tf_gpu = cp.asarray(T_four) if xp is cp else None
    for blk in blocks:
        s_b_tri = blk["size"]
        ti_b, tj_b = np.triu_indices(s_b_tri)
        sc_b = np.where(ti_b == tj_b, 1.0, math.sqrt(2.0))
        blk["tri_i"] = ti_b
        blk["tri_j"] = tj_b
        blk["tri_sc"] = sc_b
        if xp is cp:
            blk["V_gpu"] = cp.asarray(blk["V"])
            blk["tri_i_gpu"] = cp.asarray(ti_b)
            blk["tri_j_gpu"] = cp.asarray(tj_b)
            blk["tri_sc_gpu"] = cp.asarray(sc_b)
            if "weights" in blk:
                blk["w_gpu"] = cp.asarray(blk["weights"])

    Y_list = [2.5 * np.eye(blk["size"], dtype=np.float64) for blk in blocks]
    Z_list: list[np.ndarray] = []
    for blk in blocks:
        s_b = blk["size"]
        Z0 = 5.0 * np.eye(s_b, dtype=np.float64)
        if "C" in blk:
            Cb = 0.5 * (blk["C"] + blk["C"].T)
            ev_c = float(la.eigvalsh(Cb)[0])
            Z0 = max(5.0, -ev_c + 5.0) * np.eye(s_b, dtype=np.float64) + Cb
        Z_list.append(0.5 * (Z0 + Z0.T))
    x = np.zeros(m_tot, dtype=np.float64)
    total_dim = sum(blk["size"] for blk in blocks)

    def eval_A_primal(Ys: list[np.ndarray]) -> np.ndarray:
        res = np.zeros(m_tot, dtype=np.float64)
        p_q = np.zeros(n_quad, dtype=np.float64)
        f_q = np.zeros(n_quad, dtype=np.float64)
        for blk, Yb in zip(blocks, Ys):
            knd = blk["kind"]
            V = blk["V"]
            q_vals = np.sum(V * (Yb @ V), axis=0)
            if knd == "primal_p_quad":
                p_q += blk["weights"] * q_vals
            elif knd == "fourier_quad":
                f_q += blk["weights"] * q_vals
            else:
                off, cnt = blk["offset"], blk["count"]
                res[off : off + cnt] += blk["T_op"] @ q_vals
        res += T_p @ p_q
        res[off_four : off_four + m_dim] += T_four @ f_q
        return res

    def eval_A_star(y_vec: np.ndarray) -> list[np.ndarray]:
        tp_y = T_p.T @ y_vec
        tf_y = T_four.T @ y_vec[off_four : off_four + m_dim]
        out: list[np.ndarray] = []
        for blk in blocks:
            knd = blk["kind"]
            V = blk["V"]
            if knd == "primal_p_quad":
                d_w = blk["weights"] * tp_y
            elif knd == "fourier_quad":
                d_w = blk["weights"] * tf_y
            else:
                off, cnt = blk["offset"], blk["count"]
                d_w = blk["T_op"].T @ y_vec[off : off + cnt]
            M = (V * d_w[None, :]) @ V.T
            out.append(0.5 * (M + M.T))
        return out

    def max_step_psd(Ms: list[np.ndarray], dMs: list[np.ndarray], Ls: list[np.ndarray]) -> float:
        a_lim = 1.05
        for dM, L in zip(dMs, Ls):
            Linv_dM = la.solve_triangular(L, dM, lower=True, check_finite=False)
            M_sc = la.solve_triangular(L, Linv_dM.T, lower=True, check_finite=False).T
            M_sc = 0.5 * (M_sc + M_sc.T)
            ev_min = float(la.eigvalsh(M_sc, subset_by_index=[0, 0], check_finite=False)[0])
            if ev_min < -1e-15:
                a_lim = min(a_lim, -1.0 / ev_min)
        return a_lim

    def safe_backtrack(Ms: list[np.ndarray], dMs: list[np.ndarray], a_init: float) -> float:
        a = min(1.0, a_init)
        for _ in range(55):
            ok = True
            for M0, dM in zip(Ms, dMs):
                Mt = 0.5 * ((M0 + a * dM) + (M0 + a * dM).T)
                try:
                    la.cholesky(Mt, lower=True, check_finite=False)
                except la.LinAlgError:
                    ok = False
                    break
            if ok:
                return a
            a *= 0.7
        return 0.0

    t0 = time.perf_counter()
    primal_raw = dual_raw = rp_rel = rd_rel = mu = 1.0
    best_snap: dict[str, Any] | None = None
    best_score = float("inf")

    for it in range(1, max_iter + 1):
        rp = b - eval_A_primal(Y_list)
        Ax = eval_A_star(x)
        Rd_list: list[np.ndarray] = []
        primal_raw = 0.0
        comp = 0.0
        rd_max = 0.0
        c_max = 1.0
        for blk, Yb, Zb, Axb in zip(blocks, Y_list, Z_list, Ax):
            if "C" in blk:
                Cb = blk["C"]
                Rd = Cb - Zb - Axb
                primal_raw += float(np.sum(Cb * Yb))
                c_max = max(c_max, float(np.max(np.abs(Cb))))
            else:
                Rd = -Zb - Axb
            Rd = 0.5 * (Rd + Rd.T)
            Rd_list.append(Rd)
            rd_max = max(rd_max, float(np.max(np.abs(Rd))))
            comp += float(np.sum(Yb * Zb))

        dual_raw = float(b @ x)
        mu = comp / total_dim
        b_norm_inf = max(float(np.max(np.abs(b))), 1e-12)
        rp_rel = float(np.max(np.abs(rp))) / b_norm_inf
        rd_rel = rd_max / (1.0 + c_max)
        gap_rel = abs(primal_raw - dual_raw) / max(1.0, abs(primal_raw), abs(dual_raw))

        if verbose and (it == 1 or it % 10 == 0):
            p_lat = vol_ball * math.sqrt(max(primal_raw, 0.0))
            d_lat = vol_ball * math.sqrt(max(dual_raw, 0.0))
            print(f"  [Lat3pt d={prob['d']}] it={it:2d} ub={p_lat:.9f} db={d_lat:.9f} mu={mu:.2e} rp={rp_rel:.2e} rd={rd_rel:.2e}")

        score = 25.0 * mu + gap_rel + 10.0 * rd_rel + 4.0 * rp_rel
        if score < best_score and primal_raw > 0.0 and dual_raw > 0.0 and rp_rel < 3.5e-2 and rd_rel < 1e-3:
            best_score = score
            best_snap = {
                "iters": it,
                "primal_raw": primal_raw,
                "dual_raw": dual_raw,
                "rp_rel": rp_rel,
                "rd_rel": rd_rel,
                "mu": mu,
                "Y_list": [Yb.copy() for Yb in Y_list],
            }

        if max(rp_rel, rd_rel, gap_rel) < tol and mu < tol * 25.0:
            break
        if gap_rel < 1.5e-7 and rp_rel < 3.0e-4 and rd_rel < 1e-7:
            break
        if mu < 1.5e-10:
            break

        LY_list: list[np.ndarray] = []
        LZ_list: list[np.ndarray] = []
        G_list: list[np.ndarray] = []
        Ginv_list: list[np.ndarray] = []
        sig_list: list[np.ndarray] = []
        S = np.zeros((m_tot, m_tot), dtype=np.float64)
        S_gpu = cp.zeros((m_tot, m_tot), dtype=cp.float64) if xp is cp else None
        t_gpu0 = time.perf_counter() if xp is cp else 0.0

        for b_i, (blk, Yb, Zb) in enumerate(zip(blocks, Y_list, Z_list)):
            s = blk["size"]
            Ys = 0.5 * (Yb + Yb.T)
            Zs = 0.5 * (Zb + Zb.T)
            try:
                Lz = la.cholesky(Zs, lower=True, check_finite=False)
            except la.LinAlgError:
                ev_z, Q_z = la.eigh(Zs, check_finite=False)
                fl_z = max(1e-13 * max(float(ev_z[-1]), 1.0), 1e-14)
                Zs = 0.5 * (((Q_z * np.maximum(ev_z, fl_z)[None, :]) @ Q_z.T) + ((Q_z * np.maximum(ev_z, fl_z)[None, :]) @ Q_z.T).T)
                Z_list[b_i] = Zs
                Lz = la.cholesky(Zs, lower=True, check_finite=False)
            try:
                Ly = la.cholesky(Ys, lower=True, check_finite=False)
            except la.LinAlgError:
                ev_y, Q_y = la.eigh(Ys, check_finite=False)
                fl_y = max(1e-13 * max(float(ev_y[-1]), 1.0), 1e-14)
                Ys = 0.5 * (((Q_y * np.maximum(ev_y, fl_y)[None, :]) @ Q_y.T) + ((Q_y * np.maximum(ev_y, fl_y)[None, :]) @ Q_y.T).T)
                Y_list[b_i] = Ys
                Ly = la.cholesky(Ys, lower=True, check_finite=False)
            LZ_list.append(Lz)
            LY_list.append(Ly)

            U_s, sig, Vt_s = la.svd(Lz.T @ Ly, full_matrices=False, check_finite=False)
            sig = np.maximum(sig, 1e-30)
            isq = 1.0 / np.sqrt(sig)
            G = (Ly @ Vt_s.T) * isq[None, :]
            Ginv = isq[:, None] * (U_s.T @ Lz.T)
            G_list.append(G)
            Ginv_list.append(Ginv)
            sig_list.append(sig)

            # Zero-cancellation factored modal Schur assembly (`B_b = T_op @ Uw_pair.T`, `S += B_b @ B_b.T`!):
            # Multiplies by `T_p` / `T_four` linearly BEFORE squaring, eliminating `10^{16}` `(P * P)` cancellation!
            knd = blk["kind"]
            n_tri_b = len(blk["tri_i"])
            CHUNK = 28000
            if knd in ("primal_p_quad", "fourier_quad"):
                is_prim = (knd == "primal_p_quad")
                if xp is cp and S_gpu is not None and Tp_gpu is not None and Tf_gpu is not None:
                    Gg = cp.asarray(G)
                    Uw = Gg.T @ blk["V_gpu"]
                    wg = blk["w_gpu"]
                    ti_g, tj_g, sc_g = blk["tri_i_gpu"], blk["tri_j_gpu"], blk["tri_sc_gpu"]
                    Top_g = Tp_gpu if is_prim else Tf_gpu
                    for st in range(0, n_tri_b, CHUNK):
                        en = min(st + CHUNK, n_tri_b)
                        pair_g = (Uw[ti_g[st:en], :] * Uw[tj_g[st:en], :]) * (sc_g[st:en, None] * wg[None, :])
                        Bg = Top_g @ pair_g.T
                        if is_prim:
                            S_gpu += Bg @ Bg.T
                        else:
                            S_gpu[off_four : off_four + m_dim, off_four : off_four + m_dim] += Bg @ Bg.T
                        del pair_g, Bg
                else:
                    Uw = G.T @ blk["V"]
                    w = blk["weights"]
                    ti_c, tj_c, sc_c = blk["tri_i"], blk["tri_j"], blk["tri_sc"]
                    Top_c = T_p if is_prim else T_four
                    for st in range(0, n_tri_b, CHUNK):
                        en = min(st + CHUNK, n_tri_b)
                        pair_c = (Uw[ti_c[st:en], :] * Uw[tj_c[st:en], :]) * (sc_c[st:en, None] * w[None, :])
                        Bc = Top_c @ pair_c.T
                        if is_prim:
                            S += Bc @ Bc.T
                        else:
                            S[off_four : off_four + m_dim, off_four : off_four + m_dim] += Bc @ Bc.T
            else:
                off, cnt = blk["offset"], blk["count"]
                Uw = G.T @ blk["V"]
                ti_c, tj_c, sc_c = blk["tri_i"], blk["tri_j"], blk["tri_sc"]
                pair_r = (Uw[ti_c, :] * Uw[tj_c, :]) * sc_c[:, None]
                Br = blk["T_op"] @ pair_r.T
                S[off : off + cnt, off : off + cnt] += Br @ Br.T

        if xp is cp and S_gpu is not None:
            S += cp.asnumpy(S_gpu)
            del S_gpu
            dt_g = time.perf_counter() - t_gpu0
            if 0.05 <= max_gpu_duty < 0.995 and dt_g > 0.0:
                time.sleep(dt_g * (1.0 - max_gpu_duty) / max_gpu_duty)

        S = 0.5 * (S + S.T)
        d_s = 1.0 / np.sqrt(np.maximum(np.diag(S), 1e-30))
        S_eq = 0.5 * (((S * d_s[:, None]) * d_s[None, :]) + ((S * d_s[:, None]) * d_s[None, :]).T)
        L_seq = None
        eigh_s = None
        for reg in (0.0, 1e-15, 1e-14):
            try:
                M_reg = S_eq if reg == 0.0 else (S_eq + reg * np.eye(m_tot))
                L_seq = la.cholesky(M_reg, lower=True, check_finite=False)
                break
            except la.LinAlgError:
                continue
        if L_seq is None:
            ev_q, Q_q = la.eigh(S_eq, check_finite=False)
            inv_q = np.where(ev_q > 1e-14 * max(float(ev_q[-1]), 1.0), 1.0 / np.maximum(ev_q, 1e-30), 0.0)
            eigh_s = (Q_q, inv_q)

        def solve_S_raw(rhs_v: np.ndarray) -> np.ndarray:
            sr = d_s * rhs_v
            if L_seq is not None:
                return d_s * la.cho_solve((L_seq, True), sr, check_finite=False)
            assert eigh_s is not None
            Qq, iq = eigh_s
            return d_s * (Qq @ (iq * (Qq.T @ sr)))

        def solve_S(rhs_v: np.ndarray) -> np.ndarray:
            xs = solve_S_raw(rhs_v)
            for _ in range(2):
                r_s = rhs_v - (S @ xs)
                xs_try = xs + solve_S_raw(r_s)
                if float(np.max(np.abs(rhs_v - (S @ xs_try)))) < float(np.max(np.abs(r_s))):
                    xs = xs_try
                else:
                    break
            return xs

        def solve_nt_dir(
            sigma_mu: float,
            dZ_aff: list[np.ndarray] | None = None,
            dY_aff: list[np.ndarray] | None = None,
        ) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
            H_list: list[np.ndarray] = []
            E_list: list[np.ndarray] = []
            for idx, (G, Ginv, sig_v, Rd) in enumerate(zip(G_list, Ginv_list, sig_list, Rd_list)):
                E_mat = np.diag((sigma_mu / sig_v) - sig_v)
                if dZ_aff is not None and dY_aff is not None:
                    dY_t = Ginv @ dY_aff[idx] @ Ginv.T
                    dZ_t = G.T @ dZ_aff[idx] @ G
                    sym_p = dY_t @ dZ_t + dZ_t @ dY_t
                    E_mat = E_mat - (sym_p / (sig_v[:, None] + sig_v[None, :]))
                E_mat = 0.5 * (E_mat + E_mat.T)
                E_list.append(E_mat)
                GtRdG = G.T @ Rd @ G
                H_nt = G @ (E_mat - 0.5 * (GtRdG + GtRdG.T)) @ G.T
                H_list.append(0.5 * (H_nt + H_nt.T))

            dx_s = solve_S(rp - eval_A_primal(H_list))
            Adx_l = eval_A_star(dx_s)
            dYs: list[np.ndarray] = []
            dZs: list[np.ndarray] = []
            for G, E_mat, Rd, Adx in zip(G_list, E_list, Rd_list, Adx_l):
                dZb = 0.5 * ((Rd - Adx) + (Rd - Adx).T)
                GtdZG = G.T @ dZb @ G
                dYb = G @ (E_mat - 0.5 * (GtdZG + GtdZG.T)) @ G.T
                dZs.append(dZb)
                dYs.append(0.5 * (dYb + dYb.T))
            return dx_s, dYs, dZs

        _, dY_a, dZ_a = solve_nt_dir(0.0)
        ap_a = min(1.0, 0.99 * max_step_psd(Y_list, dY_a, LY_list))
        ad_a = min(1.0, 0.99 * max_step_psd(Z_list, dZ_a, LZ_list))
        mu_a = sum(
            float(np.sum((Yb + ap_a * dYb) * (Zb + ad_a * dZb)))
            for Yb, dYb, Zb, dZb in zip(Y_list, dY_a, Z_list, dZ_a)
        ) / total_dim
        sig_cap = 0.22 if max(rp_rel, rd_rel) < 1e-3 else 0.75
        sigma_c = min(sig_cap, max(0.001, (mu_a / max(mu, 1e-30)) ** 3))

        dx, dY, dZ = solve_nt_dir(sigma_c * mu, dZ_a, dY_a)
        step_sc = 0.97 if it > 25 else (0.98 if it > 5 else 0.95)
        a_max = min(1.0, step_sc * min(max_step_psd(Y_list, dY, LY_list), max_step_psd(Z_list, dZ, LZ_list)))
        ap = safe_backtrack(Y_list, dY, a_max)
        ad = safe_backtrack(Z_list, dZ, ap)
        step = min(ap, ad)
        if step < 1e-12:
            break
        x = x + step * dx
        Y_list = [0.5 * ((Yb + step * dYb) + (Yb + step * dYb).T) for Yb, dYb in zip(Y_list, dY)]
        Z_list = [0.5 * ((Zb + step * dZb) + (Zb + step * dZb).T) for Zb, dZb in zip(Z_list, dZ)]

    if best_snap is not None and (rp_rel > 1e-3 or primal_raw <= 0.0):
        Y_list = best_snap["Y_list"]
        dual_raw = best_snap["dual_raw"]
        rd_rel = best_snap["rd_rel"]
        mu = best_snap["mu"]

    rp_end = b - eval_A_primal(Y_list)
    rp_rel = float(np.max(np.abs(rp_end))) / max(float(np.max(np.abs(b))), 1e-12)
    primal_raw = sum(float(np.sum(blk["C"] * Yb)) for blk, Yb in zip(blocks, Y_list) if "C" in blk)
    density_ub = vol_ball * math.sqrt(max(primal_raw, 0.0))
    density_dual = vol_ball * math.sqrt(max(dual_raw, 0.0))
    return {
        "n": prob["n"],
        "d": prob["d"],
        "rho": prob["rho"],
        "strengthened_alt": prob["strengthened_alt"],
        "iters": it,
        "primal_raw": primal_raw,
        "dual_raw": dual_raw,
        "density_ub": density_ub,
        "density_dual": density_dual,
        "rp_rel": rp_rel,
        "rd_rel": rd_rel,
        "mu": mu,
        "solve_sec": time.perf_counter() - t0,
    }
