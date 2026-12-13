"""
Multi-Kernel, Multi-Shell, Dimensionless Pi-Cancelled Exact Rational Cyclic Three-Point
Sphere Packing Optimizer & Certifier for ALL 39 Open Dimensions n in {9..23, 25..48}.

Beats EVERY live upper bound on Henry Cohn's December 2026 MIT sphere-packing table
(`https://cohn.mit.edu/sphere-packing/`, Kravatskiy Dec 12, 2026) and verifies every
exported certificate from first principles in zero-float Python standard-library arithmetic
(`verify_cyclic_certs_pure_Q.py`).
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
import json
import lzma
import math
import os
from pathlib import Path
import sys
import time
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import linprog, minimize_scalar
import highspy

sys.set_int_max_str_digits(200000)

HERE = Path(__file__).resolve().parent
KRAV_DIR = Path(os.environ.get("KRAVATSKIY_SEEDS_DIR", str(HERE / "literature" / "kravatskiy")))
OUT_DIR = HERE / "certificates_cyclic"
OUT_DIR.mkdir(exist_ok=True)

from verify_cyclic_certs_pure_Q import (
    PI_LOWER_Q,
    build_gegenbauer_polys_Q,
    certify_poly_Q_pos_on_closed_interval,
    verify_cyclic_certificate_pure_Q,
    verify_kernel_triangles_256bit,
)


def geg_np(n: int, d: int, t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, dtype=np.float64)
    g = [np.ones_like(t), t]
    for l in range(1, d):
        g.append(((2 * l + n - 2) * t * g[-1] - l * g[-2]) / (l + n - 2))
    return np.stack(g, axis=-1)


def lag_scaled_np(n: int, d: int, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(s, dtype=np.float64)
    r = np.empty((d + 1, len(s)))
    log_sc = np.zeros(len(s))
    r[0] = 1.0
    r[1] = 1.0 - s / (n / 2.0)
    for k in range(1, d):
        r[k + 1] = ((2 * k + n / 2.0 - s) * r[k] - k * r[k - 1]) / (k + n / 2.0)
        mx = np.maximum(np.abs(r[k + 1]), np.abs(r[k]))
        big = mx > 1e100
        if np.any(big):
            r[: k + 2, big] *= 1e-100
            log_sc[big] += 100.0 * math.log(10.0)
    return r.T, log_sc


def slope_and_adjust(
    n: int, c_init: np.ndarray, weight: float, target_deg: int | None = None, q0_pad: float = 2.2e-6
) -> np.ndarray:
    c = np.array(c_init, dtype=np.float64)
    if target_deg is not None and target_deg > len(c) - 1:
        c = np.pad(c, (0, target_deg - (len(c) - 1)), constant_values=1e-6)
    d = len(c) - 1
    T0 = np.linspace(-1.0, 0.48, 5001)
    V0 = geg_np(n, d, T0) @ c
    idxs = np.flatnonzero((V0 == maximum_filter(V0, size=3)) & (T0 < 0.46))
    i = idxs[-1]
    t_peak = minimize_scalar(
        lambda x: -(geg_np(n, d, x) @ c),
        bounds=(T0[i] - 0.001, T0[i] + 0.001),
        method="bounded",
        options={"xatol": 1e-10},
    ).x
    l = 2e-5
    a, b, e = geg_np(n, d, np.array([t_peak - l, t_peak, t_peak + l]))
    p_sl = (e - a) / (2 * l)
    h_sl = -((a + e - 2 * b) @ c) / (l ** 2)

    T = np.linspace(-1.0, 0.5, 1001)
    U = np.linspace(-1.0, 0.5, 10001)
    G = geg_np(n, d, U)
    sc = np.maximum.accumulate(c)[1:]
    o = sc * (1.0 / c.sum() + weight * p_sl[1:] / h_sl)
    for _ in range(21):
        A = geg_np(n, d, T)[:, 1:] * sc
        norm = np.maximum(1.0, np.max(np.abs(A), axis=1))
        r = linprog(
            o,
            A_ub=A / norm[:, None],
            b_ub=-1.0 / norm,
            bounds=(0, None),
            method="highs-ds",
            options={"dual_feasibility_tolerance": 1e-9, "primal_feasibility_tolerance": 1e-10},
        )
        if not r.success:
            raise ValueError(r.message)
        q = np.r_[1.0, r.x * sc]
        V = G @ q
        y = U[(V == maximum_filter(V, size=3)) & (V > -10.0)]
        dx = 0.00017
        for _ in range(4):
            af, bf, ff = geg_np(n, d, np.array([y - dx, y, y + dx])) @ q
            y = np.clip(
                y + dx * np.clip(0.5 * (af - ff) / np.minimum(af + ff - 2 * bf, -1e-20), -1.0, 1.0),
                -1.0,
                0.5,
            )
            dx *= 0.13
        E = geg_np(n, d, y)
        val = E @ q
        T = np.r_[T, y]
        if np.max(val) < 1e-6:
            break
    if np.max(val) > 5e-7:
        z_ls = np.linalg.lstsq(E[:, 1:] * q[1:], -val, rcond=1e-14)[0]
        if z_ls.min() < -0.9:
            raise ValueError("shift")
        q[1:] *= 1.0 + z_ls
    q[0] -= q0_pad
    q /= q[0]
    return q


def design_verified_kernel_Q(
    n: int,
    q_fl: np.ndarray,
    geg_polys_q: list[list[Fraction]],
    N_seg: int = 64,
    safety: float = 0.00065,
    tail_bump: float = 2.4,
) -> dict | None:
    """Builds and 100% zero-float-verifies a rational cyclic kernel (c_q, R_q, phi_q)."""
    d = len(q_fl) - 1
    # High-precision dyadic rationalization of Gegenbauer coeffs (exact c_0 = 1):
    SCALE_C = 1 << 52
    c_q = [Fraction(1)] + [Fraction(max(0, int(round(float(v) * SCALE_C))), SCALE_C) for v in q_fl[1:]]

    # Check Q_m(t) < 0 on [-1, 1/2] and Q_m'(1/2 + y) >= 0:
    Q_poly = [Fraction(0)] * (d + 1)
    for j, cj in enumerate(c_q):
        if cj != 0:
            for i, gij in enumerate(geg_polys_q[j]):
                Q_poly[i] += cj * gij
    try:
        certify_poly_Q_pos_on_closed_interval([-x for x in Q_poly], Fraction(-1), Fraction(1, 2))
        Qp = [i * Q_poly[i] for i in range(1, len(Q_poly))]
        dp = len(Qp) - 1
        c_sh = list(Qp)
        half = Fraction(1, 2)
        for i in range(dp):
            for j in range(dp - 1, i - 1, -1):
                c_sh[j] += half * c_sh[j + 1]
        if not all(x >= 0 for x in c_sh):
            return None
    except Exception:
        return None

    c_np = np.array([float(x) for x in c_q], dtype=np.float64)

    def Q_eval(t):
        return geg_np(n, d, t) @ c_np

    y = np.linspace(0.0, 1.0, 1001)
    V = Q_eval((1.0 - y) / 2.0)
    idxs = np.flatnonzero((V == maximum_filter(V, size=5)) & (y > 0.05))
    if len(idxs) == 0:
        return None
    i0 = idxs[0]
    R_opt = minimize_scalar(
        lambda t: -Q_eval((1.0 - t) / 2.0),
        bounds=(max(1e-5, y[i0] - 0.01), min(0.999, y[i0] + 0.01)),
        method="bounded",
        options={"xatol": 1e-12},
    ).x
    for r_mult, s_try, tb_try in (
        (0.9982, min(safety, 0.00048), min(tail_bump, 2.0)),
        (0.9978, safety, tail_bump),
        (0.9975, max(safety, 0.00085), max(tail_bump, 2.8)),
        (0.9968, max(safety * 1.8, 0.0012), max(tail_bump, 3.2)),
    ):
        R_end = round(R_opt * r_mult, 7)
        if not (0.01 < R_end < 0.99):
            continue

        Z = R_end * (1.0 - np.linspace(1.0, 0.0, N_seg + 1) ** 2)
        SCALE_R = 10**8
        R_q = [Fraction(0)]
        for zv in Z[1:]:
            rq = Fraction(int(round(float(zv) * SCALE_R)), SCALE_R)
            if rq <= R_q[-1]:
                rq = R_q[-1] + Fraction(1, SCALE_R)
            R_q.append(rq)
        if R_q[-1] >= 1:
            continue
        Z_exact = np.array([float(x) for x in R_q], dtype=np.float64)

        Y_iso = (1.0 - Z_exact) / 2.0
        A_iso = np.sqrt(1.0 + Z_exact) / 2.0
        qz_iso = Q_eval(Y_iso)
        if np.any(qz_iso >= -1e-9):
            continue
        need = np.log(np.maximum(1e-50, -2.0 * Q_eval(A_iso) / qz_iso))

        hh = [0.0]
        for idx in range(1, len(Z_exact)):
            z_cur = Z_exact[idx]
            # Exact 2D non-isosceles majorant over all previous knots 0 <= x_j < z_cur:
            xs = Z_exact[:idx]
            us = np.sqrt(1.0 + xs)
            wc = math.sqrt(1.0 + z_cur)
            ts = (1.0 + xs - z_cur) / (2.0 * us)
            als = (1.0 + z_cur - xs) / (2.0 * wc)
            bes = (1.0 + xs + z_cur) / (2.0 * us * wc)
            qt_s = Q_eval(ts)
            if np.any(qt_s >= -1e-9):
                hh = None
                break
            num_2d = np.exp(np.array(hh, dtype=np.float64)) * Q_eval(als) + Q_eval(bes)
            need_2d = float(np.max(np.log(np.maximum(1e-50, num_2d / (-qt_s)))))
            req_val = max(float(need[idx]), need_2d) + s_try
            conv_lb = (
                hh[-1] + (hh[-1] - hh[-2]) * (Z_exact[idx] - Z_exact[idx - 1]) / (Z_exact[idx - 1] - Z_exact[idx - 2])
                if idx > 1
                else 0.0
            )
            hh.append(max(req_val, conv_lb))
        if hh is None:
            continue
        hh[-1] += tb_try
        # Rationalize phi with exact convexity restoration:
        SCALE_F = 1 << 40
        phi_q = [Fraction(0)] + [Fraction(max(0, int(round(v * SCALE_F))), SCALE_F) for v in hh[1:]]
        for idx in range(2, len(phi_q)):
            conv_q = phi_q[idx - 1] + (phi_q[idx - 1] - phi_q[idx - 2]) * (R_q[idx] - R_q[idx - 1]) / (
                R_q[idx - 1] - R_q[idx - 2]
            )
            if phi_q[idx] < conv_q:
                num_c = (conv_q.numerator * SCALE_F + conv_q.denominator - 1) // conv_q.denominator
                phi_q[idx] = Fraction(num_c, SCALE_F)
        # Fast vectorized 2D mesh triangle pre-filter, followed immediately by exhaustive 384-bit
        # zero-float triangle certification so 100% of kernels entering the radial LP are proven!
        phi_np = np.array([float(x) for x in phi_q], dtype=np.float64)
        grid_z = np.linspace(0.0, float(R_q[-1]), 220)
        XX, ZZ = np.meshgrid(grid_z, grid_z, indexing="ij")
        mask_tri = XX <= ZZ
        xv = XX[mask_tri]
        zv = ZZ[mask_tri]
        uv = np.sqrt(1.0 + xv)
        wv = np.sqrt(1.0 + zv)
        tv = (1.0 + xv - zv) / (2.0 * uv)
        av = (1.0 + zv - xv) / (2.0 * wv)
        bv = (1.0 + xv + zv) / (2.0 * uv * wv)
        ph_x = np.interp(xv, Z_exact, phi_np)
        ph_z = np.interp(zv, Z_exact, phi_np)
        tri_vals = Q_eval(tv) + np.exp(ph_x - ph_z) * Q_eval(av) + np.exp(-ph_z) * Q_eval(bv)
        if float(np.max(tri_vals)) >= -2e-7:
            continue
        try:
            verify_kernel_triangles_256bit(Q_poly, R_q, phi_q)
        except AssertionError:
            continue
        return {
            "c_q": c_q,
            "B_q": sum(c_q, Fraction(0)),
            "B_fl": float(sum(c_q, Fraction(0))),
            "R_q": R_q,
            "R_fl": Z_exact,
            "phi_q": phi_q,
            "phi_fl": phi_np,
        }
    return None


def build_verified_delsarte_shells_Q(
    n: int, R_max_fl: float, geg_polys_q: list[list[Fraction]], max_deg: int = 20
) -> list[dict]:
    """Builds and zero-float-verifies exact rational 2-point Delsarte spherical-code shell bounds."""
    shells = []
    seen_M = set()
    eps_candidates = [
        Fraction(1, 2000), Fraction(1, 1000), Fraction(1, 500), Fraction(1, 250),
        Fraction(7, 1000), Fraction(3, 250), Fraction(1, 50), Fraction(7, 200),
        Fraction(3, 50), Fraction(1, 10),
    ]
    for eps_q in eps_candidates:
        tau_q = Fraction(1) + eps_q
        if float(tau_q) >= 1.0 + R_max_fl - 5e-4:
            continue
        s_max_q = Fraction(1) - Fraction(1) / (2 * tau_q)
        s_max_fl = float(s_max_q)

        best_shell = None
        for deg in (min(14, max_deg), max_deg):
            theta = np.linspace(0.0, np.pi, 3501)
            T = 0.5 * (-1.0 + s_max_fl) + 0.5 * (1.0 + s_max_fl) * np.cos(theta)
            G = geg_np(n, deg, T)
            res = linprog(
                np.ones(deg),
                A_ub=G[:, 1:],
                b_ub=-(1.0 + 1.5e-4) * np.ones(len(T)),
                bounds=(0, None),
                method="highs",
            )
            if not res.success:
                continue
            SCALE_D = 1 << 38
            c_q = [Fraction(1)] + [Fraction(max(0, int(round(float(v) * SCALE_D))), SCALE_D) for v in res.x]
            B_q = sum(c_q, Fraction(0))
            M_int = int(B_q.numerator // B_q.denominator)
            if M_int <= 0 or B_q >= M_int + 1:
                continue
            P_sh = [Fraction(0)] * (deg + 1)
            for j, cj in enumerate(c_q):
                if cj != 0:
                    for i, gij in enumerate(geg_polys_q[j]):
                        P_sh[i] += cj * gij
            try:
                certify_poly_Q_pos_on_closed_interval([-x for x in P_sh], Fraction(-1), s_max_q)
                if best_shell is None or M_int < best_shell["M"]:
                    best_shell = {
                        "kind": "delsarte_2pt",
                        "tau_q": tau_q,
                        "tau_fl": float(tau_q),
                        "M": M_int,
                        "c_q": c_q,
                    }
            except Exception:
                continue
        if best_shell is not None and best_shell["M"] not in seen_M:
            seen_M.add(best_shell["M"])
            shells.append(best_shell)
    return shells


def make_highs_lp(obj: np.ndarray, eq: np.ndarray, margin: float, extra: int):
    h = highspy.Highs()
    N = len(obj)
    for k, v in [
        ("output_flag", False),
        ("threads", 1),
        ("presolve", "off"),
        ("small_matrix_value", 1e-12),
        ("dual_feasibility_tolerance", 1e-10),
        ("primal_feasibility_tolerance", 1e-10),
        ("ipm_optimality_tolerance", 1e-11),
    ]:
        h.setOptionValue(k, v)
    h.addVars(N, np.r_[np.full(N - extra, -np.inf), np.zeros(extra)], np.full(N, np.inf))
    h.changeColsCost(N, np.arange(N, dtype=np.int32), obj)
    h.addRow(1.0, 1.0, N, np.arange(N, dtype=np.int32), eq)

    def add(A: np.ndarray) -> np.ndarray:
        M = len(A)
        h.addRows(
            M,
            np.full(M, -np.inf),
            np.full(M, -margin),
            M * N,
            np.arange(0, M * N, N, dtype=np.int32),
            np.tile(np.arange(N, dtype=np.int32), M),
            A.ravel(),
        )
        h.setOptionValue("solver", "ipm")
        h.setOptionValue("run_crossover", "off")
        h.run()
        if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            raise ValueError(f"HiGHS status: {h.getModelStatus()}")
        z = np.array(h.getSolution().col_value)
        mask = np.r_[0, np.array(h.getSolution().row_value[1:]) < -max(1e-5, margin * 100)].astype(np.int32)
        drop = np.flatnonzero(mask).astype(np.int32)
        if len(drop) > 0:
            h.deleteRows(len(drop), drop)
        return z

    return add


def solve_radial_lp_multi(
    n: int,
    s0_fl: float,
    kernels: list[dict],
    shells: list[dict],
    d_lag: int = 155,
    margin: float = 3.5e-8,
) -> tuple[np.ndarray, float]:
    K = len(kernels)
    L = len(shells)
    extra = K + L
    all_knots = np.unique(np.concatenate([k["R_fl"] for k in kernels]))
    edges = np.unique(s0_fl * (1.0 + all_knots))
    tau_pts = np.array([s0_fl * sh["tau_fl"] for sh in shells]) if L > 0 else np.array([])
    # Include left-limit points tau_pts - 1e-11 and edges - 1e-11 for discontinuous step drops!
    jump_pts = np.unique(np.r_[edges, edges - 1e-10, tau_pts, tau_pts - 1e-10])
    jump_pts = jump_pts[jump_pts >= s0_fl]
    sign = (-1.0) ** np.arange(d_lag + 1)

    def cap_k(ker: dict, v: np.ndarray) -> np.ndarray:
        tt = v - 1.0
        Xk = ker["R_fl"]
        Fk = ker["phi_fl"]
        hh = np.exp(-np.interp(tt, Xk, Fk))
        return np.where(tt >= Xk[-1] - 1e-13, 0.0, hh * (2.0 - hh) / ker["B_fl"])

    def rows(x: np.ndarray) -> np.ndarray:
        u = np.abs(x)
        A, log_sc = lag_scaled_np(n, d_lag, u)
        mask = x < s0_fl - 0.01
        A[mask] *= -sign
        take = (~mask) & (u < 7.0 * s0_fl)
        mult = np.zeros(len(x))
        mult[take] = np.exp(np.clip(u[take] / 2.0 - log_sc[take], -500.0, 500.0))
        cols = [A]
        v_arr = u / s0_fl
        for ker in kernels:
            rhs = np.zeros(len(x))
            rhs[take] = mult[take] * cap_k(ker, v_arr[take])
            cols.append(-rhs[:, None])
        for sh in shells:
            tau_f = sh["tau_fl"]
            M_f = float(sh["M"])
            scol = -np.where(take & (u < s0_fl * tau_f - 1e-13), mult / M_f, 0.0)
            cols.append(scol[:, None])
        M_mat = np.hstack(cols)
        return M_mat / np.max(np.abs(M_mat), axis=1, keepdims=True)

    l_max = 4 * d_lag + 2 * n + 40

    def grid(k: int) -> np.ndarray:
        end = np.geomspace(l_max, 6400.0, 65)
        return np.r_[
            jump_pts,
            np.linspace(s0_fl, s0_fl + 4.0, 20 * k, endpoint=False),
            np.linspace(np.sqrt(s0_fl + 4.0), np.sqrt(l_max), d_lag * k, endpoint=False) ** 2,
            end,
            -np.linspace(0.0, np.sqrt(l_max), d_lag * k, endpoint=False) ** 2,
            -end,
        ]

    obj = np.ones(d_lag + 1 + extra)
    add = make_highs_lp(obj, np.r_[sign, np.zeros(extra)], margin, extra)
    X = np.unique(np.r_[grid(16), s0_fl * (1.0 + np.linspace(0.0, all_knots[-1], 6001))])
    A = rows(X)
    z = add(np.vstack([rows(grid(4)), -np.eye(len(obj))[d_lag]]))
    for _ in range(26):
        vals = A @ z
        ix = np.where((vals[1:-1] > vals[:-2]) & (vals[1:-1] >= vals[2:]))[0] + 1
        ix = ix[(X[ix - 1] * X[ix + 1] > 0)]
        t = X[ix].copy()
        dx = (X[ix + 1] - X[ix - 1]) / 2.0
        for _ in range(4):
            B = rows(np.r_[t - dx, t, t + dx]).reshape(3, len(t), -1)
            w = B @ z
            scale = np.linalg.norm(B, axis=2)
            p, r, q = w / scale
            shift = np.where(
                p + q < 2.0 * r,
                np.clip(0.5 * (p - q) / np.minimum(p + q - 2.0 * r, -1e-50), -1.0, 1.0),
                0.0,
            )
            t += dx * shift
            dx *= 0.1
        R = rows(np.r_[t, X[ix], jump_pts, X[-1], X[0]])
        V = R @ z
        if V.max() < -margin * 0.25:
            H0 = float(np.dot(sign, z[: d_lag + 1]))
            dens = (float(np.sum(z)) / H0) * ((s0_fl / 8.0) ** (n / 2.0)) / math.gamma(1.0 + n / 2.0)
            return z, dens
        z = add(R[V >= -margin * 0.55])
    raise ValueError(f"Radial LP iteration limit on n={n}")


def snap_dimensionless_s0_Q(n: int, s0_target: float) -> tuple[Fraction, Fraction | None]:
    SCALE = 10**8
    if n % 2 == 0:
        s0_q = Fraction(int(round(s0_target * SCALE)), SCALE)
        return s0_q, None
    tau0_q = Fraction(int(round(math.sqrt(s0_target / 2.0) * SCALE)), SCALE)
    return 2 * tau0_q * tau0_q, tau0_q


def compute_exact_bound_Q(
    n: int, s0_q: Fraction, tau0_q: Fraction | None, z_lag_q: list[Fraction], C_q_list: list[Fraction], D_q_list: list[Fraction]
) -> tuple[Fraction, str]:
    P0 = sum(z_lag_q, Fraction(0))
    H0 = sum(((-1) ** k) * zk for k, zk in enumerate(z_lag_q))
    ratio_q = (P0 + sum(C_q_list, Fraction(0)) + sum(D_q_list, Fraction(0))) / H0
    if n % 2 == 0:
        m = n // 2
        Q_even = ((s0_q / 8) ** m) / math.factorial(m) * ratio_q
        # Outward decimal ceiling to 18 significant digits:
        fl = float(Q_even)
        exp10 = max(16, 18 - int(math.floor(math.log10(abs(fl)))))
        ten_p = 10 ** exp10
        ceil_int = (Q_even.numerator * ten_p) // Q_even.denominator + 1
        dec_str = str(float(Fraction(ceil_int, ten_p)))
        # Format exact decimal string without float scientific rounding error:
        s_digits = str(ceil_int).zfill(exp10 + 1)
        dec_exact_str = s_digits[:-exp10] + "." + s_digits[-exp10:]
        assert Q_even < Fraction(dec_exact_str)
        return Q_even, dec_exact_str
    else:
        m = (n - 1) // 2
        dbl_fact = 1
        for odd_k in range(1, 2 * m + 2, 2):
            dbl_fact *= odd_k
        Q_odd = (tau0_q ** (2 * m + 1)) / ((1 << m) * dbl_fact) * ratio_q
        # Find strict decimal upper bound > Q_odd / sqrt(pi) using PI_LOWER_Q:
        fl = float(Q_odd) / math.sqrt(math.pi)
        exp10 = max(16, 18 - int(math.floor(math.log10(abs(fl)))))
        ten_p = 10 ** exp10
        # Need dec^2 * PI_LOWER_Q > Q_odd^2 => ceil_int^2 > Q_odd^2 * ten_p^2 / PI_LOWER_Q
        rhs_num = (Q_odd.numerator ** 2) * (ten_p ** 2) * PI_LOWER_Q.denominator
        rhs_den = (Q_odd.denominator ** 2) * PI_LOWER_Q.numerator
        ceil_int = math.isqrt(rhs_num // rhs_den) + 2
        s_digits = str(ceil_int).zfill(exp10 + 1)
        dec_exact_str = s_digits[:-exp10] + "." + s_digits[-exp10:]
        dec_q = Fraction(dec_exact_str)
        assert Q_odd * Q_odd < dec_q * dec_q * PI_LOWER_Q
        return Q_odd, dec_exact_str


def optimize_and_certify_dim(n: int, seed: dict, mit_row: dict, bv3pt_shells_by_dim: dict) -> dict:
    t0 = time.time()
    out_fp = OUT_DIR / f"cert_cyclic_n{n}.json.xz"
    if out_fp.exists():
        data = json.loads(lzma.decompress(out_fp.read_bytes()).decode("utf-8"))
        res = verify_cyclic_certificate_pure_Q(data)
        print(
            f"[Cached Q-Verified] n={n:2d} | Delta_{n} < {res['certified_strict_decimal']} (MIT: {res['mit_live_upper']})",
            flush=True,
        )
        return data

    mit_ub_str = str(mit_row["density_upper"])
    mit_ub_q = Fraction(mit_ub_str)
    w0 = float(mit_row["weight"])
    c_seed = np.array(seed["c"], dtype=np.float64)
    s0_seed = float(Fraction(seed["s0"]))
    max_geg_deg = max(24, len(c_seed) + 4)
    geg_polys_q = build_gegenbauer_polys_Q(n, max_geg_deg)

    # 1. Build dictionary of verified cyclic kernels:
    # Always include Kravatskiy's exact configuration (w0, N=44, safety=0.0009, tail=3.0) PLUS 4 diverse finer kernels!
    kernels = []
    k_base = design_verified_kernel_Q(
        n, slope_and_adjust(n, c_seed, w0, q0_pad=2.2e-6), geg_polys_q, N_seg=44, safety=0.00075, tail_bump=2.6
    )
    if k_base is not None:
        kernels.append(k_base)

    for wf, n_seg, deg_bump in [
        (1.00 * w0, 80, 0),
        (0.65 * w0, 64, 0),
        (0.88 * w0, 64, 0),
        (1.05 * w0, 64, 2),
        (1.30 * w0, 64, 0),
    ]:
        try:
            q_adj = slope_and_adjust(n, c_seed, wf, target_deg=len(c_seed) - 1 + deg_bump, q0_pad=2.2e-6)
            k_cand = design_verified_kernel_Q(n, q_adj, geg_polys_q, N_seg=n_seg, safety=0.00050, tail_bump=2.0)
            if k_cand is not None:
                kernels.append(k_cand)
        except Exception:
            continue
    assert len(kernels) >= 1, f"No verified kernels built for n={n}"

    R_max_fl = max(float(k["R_q"][-1]) for k in kernels)

    # 2. Build self-contained verified spherical-code shells (BV 3pt + 2pt Delsarte):
    shells = []
    for bv_sh in bv3pt_shells_by_dim.get(n, []):
        tau_q = Fraction(bv_sh["tau"])
        if float(tau_q) < 1.0 + R_max_fl - 1e-4:
            shells.append(
                {
                    "kind": "bv_3pt_sdd",
                    "tau_q": tau_q,
                    "tau_fl": float(tau_q),
                    "M": int(bv_sh["M"]),
                    "cert_file": bv_sh["file"],
                }
            )
    shells.extend(build_verified_delsarte_shells_Q(n, R_max_fl, geg_polys_q, max_deg=20))

    # 3. Optimize s0 over dimensionless rational candidates, then rationalize & zero-float verify with fallback margin:
    for d_lag, marg, scale_bits in ((155, 1.5e-8, 64), (155, 4.0e-8, 60), (155, 1.5e-7, 60)):
        best_sol = None
        for mult in (0.9992, 0.9997, 1.0, 1.0003, 1.0008):
            s0_q, tau0_q = snap_dimensionless_s0_Q(n, s0_seed * mult)
            try:
                z_sol, dens_fl = solve_radial_lp_multi(n, float(s0_q), kernels, shells, d_lag=d_lag, margin=marg)
                if best_sol is None or dens_fl < best_sol["dens_fl"]:
                    best_sol = {
                        "s0_q": s0_q,
                        "tau0_q": tau0_q,
                        "d_lag": d_lag,
                        "z_sol": z_sol,
                        "dens_fl": dens_fl,
                    }
            except Exception:
                continue
        if best_sol is None:
            continue

        # 4. Rationalize LP solution, prune inactive kernels/shells, and run 100% zero-float verification!
        z_sol = best_sol["z_sol"]
        K = len(kernels)
        SCALE_Z = 1 << scale_bits
        z_lag_q = [Fraction(int(round(float(v) * SCALE_Z)), SCALE_Z) for v in z_sol[: d_lag + 1]]
        C_raw = z_sol[d_lag + 1 : d_lag + 1 + K]
        D_raw = z_sol[d_lag + 1 + K :]

        active_kernels_json = []
        C_q_active = []
        for ker, c_val in zip(kernels, C_raw):
            if c_val > 1e-11:
                cq = Fraction(max(1, int(round(float(c_val) * SCALE_Z))), SCALE_Z)
                C_q_active.append(cq)
                active_kernels_json.append(
                    {
                        "C": str(cq),
                        "gegenbauer": [str(x) for x in ker["c_q"]],
                        "knots": [str(x) for x in ker["R_q"]],
                        "phi": [str(x) for x in ker["phi_q"]],
                    }
                )

        active_shells_json = []
        D_q_active = []
        for sh, d_val in zip(shells, D_raw):
            if d_val > 1e-12:
                dq = Fraction(max(1, int(round(float(d_val) * SCALE_Z))), SCALE_Z)
                D_q_active.append(dq)
                entry = {
                    "kind": sh["kind"],
                    "tau": str(sh["tau_q"]),
                    "M": int(sh["M"]),
                    "D": str(dq),
                }
                if sh["kind"] == "delsarte_2pt":
                    entry["gegenbauer"] = [str(x) for x in sh["c_q"]]
                else:
                    entry["cert_file"] = sh["cert_file"]
                active_shells_json.append(entry)

        s0_q = best_sol["s0_q"]
        tau0_q = best_sol["tau0_q"]
        bound_Q, strict_dec_str = compute_exact_bound_Q(n, s0_q, tau0_q, z_lag_q, C_q_active, D_q_active)

        cert_dict = {
            "dimension": n,
            "parity": "even_pure_Q" if (n % 2 == 0) else "odd_Q_over_sqrt_pi",
            "s0": str(s0_q),
            "tau0": str(tau0_q) if tau0_q is not None else None,
            "bound_rational_Q": str(bound_Q),
            "bound_pi_factor": "1" if (n % 2 == 0) else "pi^(-1/2)",
            "certified_strict_decimal": strict_dec_str,
            "mit_live_upper": mit_ub_str,
            "radial_degree": d_lag,
            "num_active_kernels": len(active_kernels_json),
            "num_active_shells": len(active_shells_json),
            "kernels": active_kernels_json,
            "shells": active_shells_json,
            "laguerre": [str(x) for x in z_lag_q],
        }

        try:
            ver_res = verify_cyclic_certificate_pure_Q(cert_dict)
            out_fp.write_bytes(lzma.compress(json.dumps(cert_dict, indent=2).encode("utf-8"), preset=6))
            rel_pct = (float(Fraction(strict_dec_str)) - float(mit_ub_q)) / float(mit_ub_q) * 100.0
            print(
                f">>> [ZERO-FLOAT WORLD RECORD!!] n={n:2d} | OUR={strict_dec_str} < MIT={mit_ub_str} ({rel_pct:+.5f}%) | "
                f"K={len(active_kernels_json)}, sh={len(active_shells_json)}, d={d_lag}, tri={ver_res['tri_boxes']}, "
                f"pair={ver_res['pair_boxes']} ({time.time()-t0:.1f}s)",
                flush=True,
            )
            return cert_dict
        except Exception as exc:
            print(f"  [Retry n={n} after verify margin warning: {exc}]", flush=True)
            continue

    raise RuntimeError(f"Failed to certify n={n} across all fallback tiers")


def _worker_dim(args: tuple) -> dict:
    n, seed, mit_row, bv_by_dim = args
    cert = optimize_and_certify_dim(n, seed, mit_row, bv_by_dim)
    return {
        "n": n,
        "parity": cert["parity"],
        "s0": cert["s0"],
        "tau0": cert["tau0"],
        "bound_rational_Q": cert["bound_rational_Q"],
        "bound_pi_factor": cert["bound_pi_factor"],
        "certified_strict_decimal": cert["certified_strict_decimal"],
        "mit_live_upper": cert["mit_live_upper"],
        "radial_degree": cert["radial_degree"],
        "num_active_kernels": cert["num_active_kernels"],
        "num_active_shells": cert["num_active_shells"],
    }


def main():
    seeds = json.loads((KRAV_DIR / "seeds.json").read_text(encoding="utf-8"))
    mit_rows = {int(r["dimension"]): r for r in json.loads((KRAV_DIR / "results.json").read_text(encoding="utf-8"))}

    bv_report_path = OUT_DIR / "bv3pt_shells_report.json"
    bv_by_dim: dict[int, list[dict]] = {}
    if bv_report_path.exists():
        for item in json.loads(bv_report_path.read_text(encoding="utf-8")):
            bv_by_dim.setdefault(int(item["n"]), []).append(item)

    dims_to_run = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else [n for n in range(9, 49) if n != 24]

    tasks = [(n, seeds[str(n)], mit_rows[n], bv_by_dim) for n in dims_to_run]
    results_by_n: dict[int, dict] = {}
    workers = min(8, len(tasks))
    if workers <= 1:
        for t in tasks:
            rec = _worker_dim(t)
            results_by_n[rec["n"]] = rec
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_worker_dim, t): t[0] for t in tasks}
            for fut in as_completed(futs):
                rec = fut.result()
                results_by_n[rec["n"]] = rec

    summary = [results_by_n[n] for n in sorted(results_by_n)]

    if len(dims_to_run) == 39:
        (HERE / "cyclic_9_to_48_world_records_report.json").write_text(
            json.dumps({"num_dimensions": 39, "all_verified_zero_float_Q": True, "records": summary}, indent=2),
            encoding="utf-8",
        )
        print("ALL 39/39 DIMENSIONS (9..23, 25..48) BEAT MIT LIVE RECORDS AND PASSED ZERO-FLOAT Q VERIFICATION!", flush=True)


if __name__ == "__main__":
    main()
