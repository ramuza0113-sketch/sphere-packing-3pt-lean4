"""Standalone Zero-Float Pure-Stdlib Verifier for Exact Rational Sphere Packing Certificates.

Dependencies: Python 3.10+ standard library ONLY (`fractions`, `json`, `lzma`, `math`, `operator`, `pathlib`).
Zero `numpy`, zero `scipy`, zero `mpmath`, zero `Arb`, and ZERO floating-point operations in verification.

For each `.json.xz` certificate in `certificates/cert_euclidean_3pt_n*.json.xz`, this verifier proves from
first principles over `Q`:
  1. Every symmetric matrix block `M_b in Q^{s x s}` is strictly positive definite (`M_b > 0`):
     - Blocks with `s <= 16`: exact Bareiss symmetric-pivoted `P M_b P^T = L D L^T` over `Q` (`D_i > 0`).
     - Blocks with `s > 16`: exact integer fixed-point `L_0 D_0 L_0^T` + exact rational SDD remainder
       `M_rem = M_b - L_0 D_0 L_0^T` (`D_{0,i} > 0` and `M_rem[r,r] >= sum_{c != r} |M_rem[r,c]|` in `Q`).
  2. Exact rational Taylor upper/lower envelopes `[T_lo, T_hi] in Q[u]` satisfy valid alternating series bounds.
  3. Exact polynomial identities hold with `Fraction(0, 1)` residual on EVERY coefficient:
     - Normalization: `F_tilde(p_2)(0) == 1/1`.
     - Fourier Identity 1: `F_tilde(p_2)(u) - s_3(u) - u s_4(u) == 0` in `Q[u]_{<= 2*d2 - 1}`.
     - Optional Two-Scale Split (`gamma != 1`): `2 p_3(u, 0, 0) - h_+(u) + h_-(u) == 0` on `[rho, R_cal]`.
     - Coupling Identity 2: `p_2(u) + ... + p_3(u,u,u) T_diag(u) + s_5(u) + w(u) s_6(u) == 0` on `[rho, R_cal]`.
     - Trivariate Identity 3: `p_3(u,v,t) + sum_m P^{alpha_m}(u,v,t) S_m(u,v,t) == 0` in `Q[s_1, s_2, s_3]`.
  4. Exact sphere volume cancellation (`vol(B_{r/2}^{2m}) in Q` for even `n = 2m`; `C_vol * pi^(-1/2)` with
     `C_vol in Q` for odd `n = 2m + 1` with `rho = tau^2`) matches `bound_rational_coeff_Q` identically.
"""

from __future__ import annotations

import json
import lzma
import math
import operator
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

Poly3Q = dict[tuple[int, int, int], Fraction]


# ============================================================================
# 1. Pure-Integer & Pure-Fraction PSD Matrix Verifiers (Zero Float!)
# ============================================================================


def bareiss_ldlt_pivoted_Q(M_frac: list[list[Fraction]]) -> tuple[bool, Fraction]:
    """100% zero-float symmetric-pivoted Bareiss `P M P^T = L D L^T` over `Q`."""
    dim = len(M_frac)
    if dim == 0:
        return True, Fraction(0, 1)
    den_lcm = 1
    for r in range(dim):
        if len(M_frac[r]) != dim:
            return False, Fraction(-1, 1)
        for c in range(r, dim):
            if M_frac[r][c] != M_frac[c][r]:
                return False, Fraction(-1, 1)
            if M_frac[r][c] != 0:
                den_lcm = math.lcm(den_lcm, M_frac[r][c].denominator)

    A = [[0] * dim for _ in range(dim)]
    for r in range(dim):
        for c in range(r, dim):
            x = M_frac[r][c]
            iv = x.numerator * (den_lcm // x.denominator)
            A[r][c] = iv
            A[c][r] = iv

    prev_piv = 1
    min_piv = Fraction(A[0][0], den_lcm)
    for k in range(dim):
        piv_i = k
        piv_val = A[k][k]
        for i in range(k + 1, dim):
            if A[i][i] > piv_val:
                piv_val = A[i][i]
                piv_i = i
        if piv_val <= 0:
            return False, Fraction(piv_val, den_lcm * prev_piv)
        if piv_i != k:
            A[k], A[piv_i] = A[piv_i], A[k]
            for row in A:
                row[k], row[piv_i] = row[piv_i], row[k]
        dk = Fraction(piv_val, den_lcm * prev_piv)
        if k == 0 or dk < min_piv:
            min_piv = dk
        row_k = A[k]
        for i in range(k + 1, dim):
            row_i = A[i]
            mik = row_i[k]
            for j in range(i, dim):
                num = piv_val * row_i[j] - mik * row_k[j]
                if prev_piv == 1:
                    val = num
                else:
                    val, rem = divmod(num, prev_piv)
                    if rem != 0:
                        raise AssertionError("Bareiss exact division invariant failed")
                row_i[j] = val
                A[j][i] = val
        prev_piv = piv_val
    return True, min_piv


def fixed_point_ldlt_int(
    M_frac: list[list[Fraction]],
    out_bits: int,
    eta_sub: Fraction,
) -> tuple[list[list[int]], list[int], int] | None:
    """Pure-`int` dyadic `LDL^T` proposal for `M_frac - eta_sub * I` (ZERO floating-point!)."""
    s = len(M_frac)
    max_exp = 0
    for row in M_frac:
        for x in row:
            if x != 0:
                max_exp = max(max_exp, x.numerator.bit_length() - x.denominator.bit_length())
    fb_bits = max(out_bits + 96, max_exp + out_bits + 64)
    sh_round = fb_bits - out_bits
    half_r = 1 << (sh_round - 1) if sh_round >= 1 else 0
    den_out = 1 << out_bits
    eta_int = (eta_sub.numerator << fb_bits) // eta_sub.denominator if eta_sub != 0 else 0

    W = [
        [
            ((M_frac[i][j].numerator << fb_bits) // M_frac[i][j].denominator) - (eta_int if i == j else 0)
            for j in range(s)
        ]
        for i in range(s)
    ]
    L_i = [[den_out if i == j else 0 for j in range(s)] for i in range(s)]
    D_i = [0] * s
    for j in range(s):
        dj = W[j][j]
        if dj <= 0:
            return None
        dj_q = (dj + half_r) >> sh_round if sh_round > 0 else dj
        if dj_q <= 0:
            return None
        D_i[j] = dj_q
        for i in range(j + 1, s):
            wij = W[i][j]
            lij = (wij << fb_bits) // dj
            L_i[i][j] = (lij + half_r) >> sh_round if sh_round > 0 else lij
            row_wi = W[i]
            for k_c in range(j + 1, i + 1):
                row_wi[k_c] -= (lij * W[k_c][j]) >> fb_bits
    return L_i, D_i, den_out


def verify_sdd_sos_pure_Q(M_frac: list[list[Fraction]]) -> Fraction:
    """100% zero-float stdlib verification that `M_frac > 0` via `M_frac == L_0 D_0 L_0^T + M_rem` with `M_rem` SDD."""
    s = len(M_frac)
    for r in range(s):
        if len(M_frac[r]) != s:
            raise AssertionError("Non-square matrix block")
        for c in range(r + 1, s):
            if M_frac[r][c] != M_frac[c][r]:
                raise AssertionError("Asymmetric matrix block")

    # Pure-int probe (`eta_sub = 0`) to locate pivot & multiplier bit-scales without floats
    probe = fixed_point_ldlt_int(M_frac, out_bits=128, eta_sub=Fraction(0, 1))
    if probe is None:
        raise AssertionError("Pure-int LDL^T probe found non-positive pivot")
    L_probe, D_probe, den_p = probe
    min_dp = min(D_probe)
    max_dp = max(D_probe)
    max_lp = max(max(abs(x) for x in row) for row in L_probe)
    amp_bits = max(0, (max_dp // max(den_p, 1)).bit_length()) + 2 * max(0, (max_lp // max(den_p, 1)).bit_length())
    # min_piv ~ min_dp / den_p; choose shift bits purely via int.bit_length()!
    base_sh = max(6, (den_p // max(min_dp, 1)).bit_length() + 4)
    size_pad = (s * s).bit_length() + 12 + amp_bits

    for extra_sh in (0, 6, 12, 18, 26):
        eta_sh = base_sh + extra_sh
        eta_q = Fraction(1, 1 << eta_sh)
        out_bits = eta_sh + size_pad
        prop = fixed_point_ldlt_int(M_frac, out_bits=out_bits, eta_sub=eta_q)
        if prop is None:
            continue
        L_i, D_i, den_out = prop
        if any(d <= 0 for d in D_i):
            continue
        LD_i = [[L_i[r][c] * D_i[c] for c in range(s)] for r in range(s)]
        den_cube = den_out * den_out * den_out
        den_mat = 1
        for r in range(s):
            row_mf = M_frac[r]
            for c in range(r, s):
                if row_mf[c] != 0:
                    den_mat = math.lcm(den_mat, row_mf[c].denominator)
        Mat_i = [
            [x.numerator * (den_mat // x.denominator) * den_cube for x in row_mf]
            for row_mf in M_frac
        ]
        min_slk_i: int | None = None
        ok = True
        for r in range(s):
            off_abs_i = 0
            diag_rem_i = 0
            row_ld = LD_i[r]
            row_mi = Mat_i[r]
            for c in range(s):
                m_lim = r if r < c else c
                core_num = sum(map(operator.mul, row_ld[: m_lim + 1], L_i[c][: m_lim + 1]))
                rem_i = row_mi[c] - core_num * den_mat
                if r == c:
                    diag_rem_i = rem_i
                else:
                    off_abs_i += -rem_i if rem_i < 0 else rem_i
            slk_i = diag_rem_i - off_abs_i
            if slk_i < 0:
                ok = False
                break
            if min_slk_i is None or slk_i < min_slk_i:
                min_slk_i = slk_i
        if ok and min_slk_i is not None:
            return Fraction(min_slk_i, den_mat * den_cube)

    raise AssertionError("Failed to construct pure-Q SDD-SOS decomposition")


# ============================================================================
# 2. Pure-Fraction Special Functions & Polynomial Arithmetic (Zero Float!)
# ============================================================================


def gen_binom_Q(top: Fraction, k: int) -> Fraction:
    res = Fraction(1, 1)
    for idx in range(k):
        res *= top - Fraction(idx, 1)
    return res / Fraction(math.factorial(k), 1)


def exact_even_ball_volume_Q(n: int, rho: Fraction) -> Fraction:
    m = n // 2
    return ((rho / Fraction(4, 1)) ** m) / Fraction(math.factorial(m), 1)


def exact_odd_ball_volume_Q(n: int, tau: Fraction) -> Fraction:
    m = (n - 1) // 2
    df = 1
    for k in range(1, 2 * m + 2, 2):
        df *= k
    return (tau ** (2 * m + 1)) / Fraction((1 << m) * df, 1)


def exact_laguerre_fourier_matrix_Q(n: int, max_deg: int) -> list[list[Fraction]]:
    alpha = Fraction(n, 2) - Fraction(1, 1)
    M = [[Fraction(0, 1) for _ in range(max_deg + 1)] for _ in range(max_deg + 1)]
    for k in range(max_deg + 1):
        for j in range(k + 1):
            prod_t = Fraction(1, 1)
            for m in range(j + 1, k + 1):
                prod_t *= alpha + Fraction(m, 1)
            c = Fraction(math.comb(k, j), 1) * prod_t
            M[j][k] = -c if (j % 2 == 1) else c
    return M


def exact_jacobi_P_ell_coeffs_Q(n: int, max_ell: int) -> list[list[tuple[int, Fraction]]]:
    a = Fraction(n - 3, 2)
    out: list[list[tuple[int, Fraction]]] = []
    two_neg = Fraction(1, 1)
    for ell in range(max_ell + 1):
        if ell > 0:
            two_neg /= Fraction(2, 1)
        pz = [Fraction(0, 1)] * (ell + 1)
        for m in range(ell + 1):
            wt = two_neg * gen_binom_Q(Fraction(ell, 1) + a, m) * gen_binom_Q(Fraction(ell, 1) + a, ell - m)
            for i in range(ell - m + 1):
                c1 = math.comb(ell - m, i) * (-1 if (ell - m - i) % 2 == 1 else 1)
                for j in range(m + 1):
                    pz[i + j] += wt * Fraction(c1 * math.comb(m, j), 1)
        out.append([(j, pz[ell - 2 * j]) for j in range(ell // 2 + 1)])
    return out


def ceil_frac_int(x: Fraction) -> int:
    """Exact integer ceiling `ceil(x)` of `Fraction` without floats."""
    return -((-x.numerator) // x.denominator)


def exact_exp_neg_taylor_at_rho_Q(rho: Fraction, d_taylor: int, inner_terms: int = 36) -> list[Fraction]:
    m_rho = max(inner_terms, ceil_frac_int(rho) + 14)
    q_rho = Fraction(0, 1)
    term = Fraction(1, 1)
    for j in range(2 * m_rho + 1):
        if j > 0:
            term = -term * rho / Fraction(j, 1)
        q_rho += term
    if q_rho <= 0:
        raise AssertionError("q_rho <= 0")
    deg = 2 * d_taylor
    out = [Fraction(0, 1)] * (deg + 1)
    fk = 1
    for k in range(deg + 1):
        if k > 0:
            fk *= k
        ak = q_rho / Fraction(fk, 1)
        if k % 2 == 1:
            ak = -ak
        nr = Fraction(1, 1)
        for mp in range(k + 1):
            i = k - mp
            out[i] += ak * Fraction(math.comb(k, i), 1) * nr
            nr *= -rho
    return out


def exact_exp_alpha_envelope_on_interval_Q(
    alpha: Fraction,
    rho: Fraction,
    R_cal: Fraction,
    d_taylor: int,
    inner_terms: int = 36,
) -> tuple[list[Fraction], list[Fraction]]:
    if alpha == 0:
        return [Fraction(1, 1)], [Fraction(1, 1)]
    if alpha < 0:
        lam = -alpha
        lam_rho = lam * rho
        m_r = max(inner_terms, ceil_frac_int(lam_rho) + 14)
        q_hi = Fraction(0, 1)
        q_lo = Fraction(0, 1)
        tc = Fraction(1, 1)
        for j in range(2 * m_r + 2):
            if j > 0:
                tc = -tc * lam_rho / Fraction(j, 1)
            if j <= 2 * m_r:
                q_hi += tc
            q_lo += tc
        if q_lo <= 0:
            raise AssertionError("q_lo <= 0")

        def expand_s(qf: Fraction, deg: int) -> list[Fraction]:
            out = [Fraction(0, 1)] * (deg + 1)
            fk = 1
            lp = Fraction(1, 1)
            for k in range(deg + 1):
                if k > 0:
                    fk *= k
                    lp *= -lam
                ak = qf * lp / Fraction(fk, 1)
                nr = Fraction(1, 1)
                for mp in range(k + 1):
                    i = k - mp
                    out[i] += ak * Fraction(math.comb(k, i), 1) * nr
                    nr *= -rho
            return out

        return expand_s(q_lo, 2 * d_taylor + 1), expand_s(q_hi, 2 * d_taylor)

    def ub_pos(xp: Fraction) -> Fraction:
        mx = max(inner_terms, ceil_frac_int(xp) + 14)
        q = Fraction(0, 1)
        tc = Fraction(1, 1)
        for j in range(2 * mx + 2):
            if j > 0:
                tc = -tc * xp / Fraction(j, 1)
            q += tc
        if q <= 0:
            raise AssertionError("ub_pos denominator <= 0")
        return Fraction(1, 1) / q

    def lb_pos(xp: Fraction) -> Fraction:
        mx = max(inner_terms, ceil_frac_int(xp) + 14)
        q = Fraction(0, 1)
        tc = Fraction(1, 1)
        for j in range(2 * mx + 1):
            if j > 0:
                tc = -tc * xp / Fraction(j, 1)
            q += tc
        return Fraction(1, 1) / q

    e_lo = lb_pos(alpha * rho)
    e_hi = ub_pos(alpha * rho)
    bw = ub_pos(alpha * (R_cal - rho))
    deg = 2 * d_taylor
    t_lo = [Fraction(0, 1)] * (deg + 1)
    t_hi = [Fraction(0, 1)] * (deg + 1)
    fk = 1
    ap = Fraction(1, 1)
    for k in range(deg + 1):
        if k > 0:
            fk *= k
            ap *= alpha
        clo = e_lo * ap / Fraction(fk, 1)
        chi = e_hi * (bw if k == deg else Fraction(1, 1)) * ap / Fraction(fk, 1)
        nr = Fraction(1, 1)
        for mp in range(k + 1):
            i = k - mp
            ck = Fraction(math.comb(k, i), 1) * nr
            t_lo[i] += clo * ck
            t_hi[i] += chi * ck
            nr *= -rho
    return t_lo, t_hi


def build_monomial_to_chebyshev_Q(rho_q: Fraction, R_q: Fraction, max_deg: int) -> list[list[Fraction]]:
    mid_q = Fraction(1, 2) * (rho_q + R_q)
    half_q = Fraction(1, 2) * (R_q - rho_q)
    nc = max_deg + 1
    z_to_T = [[Fraction(0, 1)] * nc for _ in range(nc)]
    z_to_T[0][0] = Fraction(1, 1)
    for r in range(1, nc):
        prev = z_to_T[r - 1]
        cur = z_to_T[r]
        cur[1] += prev[0]
        for m in range(1, r):
            v = Fraction(1, 2) * prev[m]
            cur[m + 1] += v
            cur[m - 1] += v
    u_to_Tc = [[Fraction(0, 1)] * nc for _ in range(nc)]
    for k in range(nc):
        for r in range(k + 1):
            wt = Fraction(math.comb(k, r), 1) * (mid_q ** (k - r)) * (half_q ** r)
            for m in range(r + 1):
                u_to_Tc[k][m] += wt * z_to_T[r][m]
    return u_to_Tc


def build_s2_invariant_exponents(max_deg: int) -> list[tuple[int, int, int, int]]:
    exps: list[tuple[int, int, int, int]] = []
    for deg in range(max_deg + 1):
        for b in range(deg // 2 + 1):
            rem = deg - 2 * b
            for a in range(rem + 1):
                exps.append((deg, rem - a, b, a))
    return exps


def poly1d_mul_Q(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    out = [Fraction(0, 1)] * (len(a) + len(b) - 1)
    for i, va in enumerate(a):
        if va != 0:
            for j, vb in enumerate(b):
                if vb != 0:
                    out[i + j] += va * vb
    return out


def cheb_mul_Tm_Q(vec_c: list[Fraction], m_idx: int, nc_len: int) -> list[Fraction]:
    out = [Fraction(0, 1)] * nc_len
    half = Fraction(1, 2)
    for k, v in enumerate(vec_c):
        if v != 0:
            if k + m_idx >= nc_len or abs(k - m_idx) >= nc_len:
                raise AssertionError(f"Chebyshev degree overflow in cheb_mul_Tm_Q: k={k}, m={m_idx}, nc={nc_len}")
            hv = half * v
            out[k + m_idx] += hv
            out[abs(k - m_idx)] += hv
    return out


def eval_cheb_gram_Q(M_q: list[list[Fraction]], nc_len: int) -> list[Fraction]:
    sz = len(M_q)
    out = [Fraction(0, 1)] * nc_len
    half = Fraction(1, 2)
    for i in range(sz):
        for j in range(sz):
            v = M_q[i][j]
            if v != 0:
                if i + j >= nc_len or abs(i - j) >= nc_len:
                    raise AssertionError(f"Chebyshev degree overflow in eval_cheb_gram_Q: i={i}, j={j}, nc={nc_len}")
                hv = half * v
                out[i + j] += hv
                out[abs(i - j)] += hv
    return out


def eval_cheb_weighted_gram_Q(M_q: list[list[Fraction]], nc_len: int, mode: str) -> list[Fraction]:
    if mode not in ("halfline", "compact_ml"):
        raise AssertionError(f"Invalid coupling_mode: {mode}")
    ext_len = nc_len + 4
    g = eval_cheb_gram_Q(M_q, ext_len - 2)
    g_pad = g + [Fraction(0, 1), Fraction(0, 1)]
    if mode == "halfline":
        gz = cheb_mul_Tm_Q(g, 1, ext_len)
        full = [g_pad[m] + gz[m] for m in range(ext_len)]
    else:
        g2 = cheb_mul_Tm_Q(g, 2, ext_len)
        half = Fraction(1, 2)
        full = [half * (g_pad[m] - g2[m]) for m in range(ext_len)]
    if any(x != 0 for x in full[nc_len:]):
        raise AssertionError(f"Chebyshev degree overflow in eval_cheb_weighted_gram_Q ({mode})")
    return full[:nc_len]


def poly3_add_inplace_Q(dst: Poly3Q, src: Poly3Q, scale: Fraction = Fraction(1, 1)) -> None:
    if scale == 0:
        return
    for k, v in src.items():
        nv = dst.get(k, Fraction(0, 1)) + scale * v
        if nv == 0:
            dst.pop(k, None)
        else:
            dst[k] = nv


def poly3_mul_Q(p: Poly3Q, q: Poly3Q) -> Poly3Q:
    if not p or not q:
        return {}
    out: Poly3Q = {}
    for (c1, b1, a1), v1 in p.items():
        for (c2, b2, a2), v2 in q.items():
            key = (c1 + c2, b1 + b2, a1 + a2)
            nv = out.get(key, Fraction(0, 1)) + v1 * v2
            if nv == 0:
                out.pop(key, None)
            else:
                out[key] = nv
    return out


def poly3_pow_Q(p: Poly3Q, exp_k: int) -> Poly3Q:
    res: Poly3Q = {(0, 0, 0): Fraction(1, 1)}
    base = p
    k = exp_k
    while k > 0:
        if k & 1:
            res = poly3_mul_Q(res, base)
        k >>= 1
        if k > 0:
            base = poly3_mul_Q(base, base)
    return res


def build_exact_cheb_1d_coeffs_Q(max_ord: int) -> list[list[Fraction]]:
    T: list[list[Fraction]] = [[Fraction(1, 1)]]
    if max_ord >= 2:
        T.append([Fraction(0, 1), Fraction(1, 1)])
        for k in range(1, max_ord - 1):
            nxt = [Fraction(0, 1)] * (k + 2)
            for a, v in enumerate(T[k]):
                nxt[a + 1] += Fraction(2, 1) * v
            for a, v in enumerate(T[k - 1]):
                nxt[a] -= v
            T.append(nxt)
    return T


def build_sym_cheb_S_ij_Q(max_ord: int, kappa_q: Fraction) -> list[list[Poly3Q]]:
    T1d = build_exact_cheb_1d_coeffs_Q(max_ord)
    p1: Poly3Q = {(1, 0, 0): Fraction(2, 1)}
    p2: Poly3Q = {
        (0, 0, 0): Fraction(1, 1),
        (1, 0, 0): -Fraction(2, 1) * kappa_q,
        (0, 1, 0): Fraction(2, 1) * kappa_q,
    }
    N_pows: list[Poly3Q] = [{(0, 0, 0): Fraction(2, 1)}]
    if max_ord >= 2:
        N_pows.append(dict(p1))
        for r in range(2, max_ord):
            nr = poly3_mul_Q(p1, N_pows[r - 1])
            poly3_add_inplace_Q(nr, poly3_mul_Q(p2, N_pows[r - 2]), Fraction(-1, 1))
            N_pows.append(nr)
    p2_pows: list[Poly3Q] = [{(0, 0, 0): Fraction(1, 1)}]
    for m in range(1, max_ord):
        p2_pows.append(poly3_mul_Q(p2_pows[m - 1], p2))

    half = Fraction(1, 2)
    M_sym = [[{} for _ in range(max_ord)] for _ in range(max_ord)]
    for a in range(max_ord):
        for b in range(a, max_ord):
            sc = {k: half * v for k, v in poly3_mul_Q(p2_pows[a], N_pows[b - a]).items() if v != 0}
            M_sym[a][b] = sc
            M_sym[b][a] = sc

    S_ij = [[{} for _ in range(max_ord)] for _ in range(max_ord)]
    for i in range(max_ord):
        for j in range(i, max_ord):
            acc: Poly3Q = {}
            for a, ca in enumerate(T1d[i]):
                if ca != 0:
                    for b, cb in enumerate(T1d[j]):
                        if cb != 0:
                            poly3_add_inplace_Q(acc, M_sym[a][b], ca * cb)
            S_ij[i][j] = acc
            S_ij[j][i] = acc
    return S_ij


def verify_certificate_file(cert_path: Path) -> dict[str, Any]:
    """Verify a `.json.xz` certificate from first principles using 100% zero-float stdlib arithmetic."""
    t0 = time.perf_counter()
    cert = json.loads(lzma.decompress(cert_path.read_bytes()).decode("utf-8"))
    n = int(cert["n"])
    d2 = int(cert["d2"])
    d3 = int(cert["d3"])
    d_taylor = int(cert["d_taylor"])
    rho_q = Fraction(cert["rho_q"])
    R_q = Fraction(cert["R_cal_q"])
    gamma_q = Fraction(cert["gamma_q"])
    coupling_mode = str(cert["coupling_mode"])
    decoupled_gamma = (gamma_q != Fraction(1, 1))

    if not (n >= 2 and d2 >= 1 and d3 >= 1 and d_taylor >= 1):
        raise AssertionError(f"Invalid degree/dimension parameters: n={n}, d2={d2}, d3={d3}, d_taylor={d_taylor}")
    if not (Fraction(0, 1) < rho_q < R_q and gamma_q > Fraction(0, 1)):
        raise AssertionError("Expected 0 < rho_q < R_cal_q and gamma_q > 0")
    if coupling_mode not in ("compact_ml", "halfline"):
        raise AssertionError(f"Unsupported coupling_mode: {coupling_mode}")

    blocks_q: dict[str, list[list[Fraction]]] = {
        k: [[Fraction(entry) for entry in row] for row in mat]
        for k, mat in cert["psd_blocks_Q"].items()
    }

    # 1. Zero-Float PSD Matrix Verification (Bareiss LDL^T for s <= 16, SDD-SOS for s > 16)
    for bname, mat_q in blocks_q.items():
        if len(mat_q) <= 16:
            ok, min_piv = bareiss_ldlt_pivoted_Q(mat_q)
            if not ok or min_piv <= 0:
                raise AssertionError(f"Bareiss LDL^T failed on {bname}")
        else:
            min_slk = verify_sdd_sos_pure_Q(mat_q)
            if min_slk < 0:
                raise AssertionError(f"SDD-SOS failed on {bname}")

    # 2. Fourier Identity 1 & Normalization F_tilde(p_2)(0) == 1/1
    M_four = exact_laguerre_fourier_matrix_Q(n, 2 * d2)
    d_lag_q = [Fraction(s) for s in cert["d_lag_q"]]
    if len(d_lag_q) != d2 or any(x == 0 for x in d_lag_q):
        raise AssertionError("Invalid d_lag_q length or zero entry")
    for s_nm in ("X_s1", "X_s2", "X_s3", "X_s4"):
        if len(blocks_q[s_nm]) != d2:
            raise AssertionError(f"Expected {s_nm} dimension {d2}, got {len(blocks_q[s_nm])}")
    phi_lag = [
        [d_lag_q[i] * M_four[j][i] / Fraction(math.factorial(i), 1) for j in range(i + 1)]
        for i in range(d2)
    ]
    N2 = 2 * d2

    def eval_lag(M_q: list[list[Fraction]]) -> list[Fraction]:
        out = [Fraction(0, 1)] * N2
        for i in range(d2):
            for j in range(i, d2):
                v = M_q[i][j]
                if v != 0:
                    mult = v if i == j else (Fraction(2, 1) * v)
                    for du, cu in enumerate(poly1d_mul_Q(phi_lag[i], phi_lag[j])):
                        out[du] += mult * cu
        return out

    s1_u = eval_lag(blocks_q["X_s1"])
    s2_u = eval_lag(blocks_q["X_s2"])
    s3_u = eval_lag(blocks_q["X_s3"])
    s4_u = eval_lag(blocks_q["X_s4"])
    if s4_u[N2 - 1] != 0:
        raise AssertionError("Degree overflow in u * s4_u at u^(2*d2)")
    uR_s2 = poly1d_mul_Q([-R_q, Fraction(1, 1)], s2_u)
    if any(x != 0 for x in uR_s2[N2:]):
        raise AssertionError("Degree overflow in (u - R_q) * s2_u")
    p2_u = [-(s1_u[k] if k < len(s1_u) else Fraction(0, 1)) - (uR_s2[k] if k < len(uR_s2) else Fraction(0, 1)) for k in range(N2)]

    F_p2 = [sum((M_four[j][k] * p2_u[k] for k in range(j, N2)), Fraction(0, 1)) for j in range(N2)]
    if F_p2[0] != Fraction(1, 1):
        raise AssertionError(f"Normalization != 1/1: {F_p2[0]}")
    for k in range(N2):
        s4_prev = s4_u[k - 1] if k >= 1 else Fraction(0, 1)
        if F_p2[k] - s3_u[k] - s4_prev != 0:
            raise AssertionError(f"Fourier Identity 1 residual != 0 at u^{k}")

    # 3. Coupling Identity 2 (& Optional Split Identity)
    Dc = max(d2, d3 + d_taylor)
    Nc = (2 * Dc) if coupling_mode == "halfline" else (2 * Dc + 1)
    u_to_Tc = build_monomial_to_chebyshev_Q(rho_q, R_q, max(Nc - 1, N2))

    def to_cheb(pu: list[Fraction]) -> list[Fraction]:
        out = [Fraction(0, 1)] * Nc
        for k, ck in enumerate(pu):
            if ck != 0:
                if k >= Nc or k >= len(u_to_Tc):
                    raise AssertionError(f"Degree overflow in to_cheb: k={k}, Nc={Nc}")
                row = u_to_Tc[k]
                for m in range(k + 1):
                    out[m] += ck * row[m]
        return out

    d0_q = [Fraction(s) for s in cert["d0_q"]]
    c_ell_q = [Fraction(s) for s in cert["c_ell_q"]]
    if len(d0_q) != d3 or any(x <= 0 for x in d0_q):
        raise AssertionError("Expected len(d0_q) == d3 with all d0_q > 0")
    if len(c_ell_q) != 2 * d3 or any(x <= 0 for x in c_ell_q):
        raise AssertionError("Expected len(c_ell_q) == 2*d3 with all c_ell_q > 0")
    kappa_q = (R_q + rho_q) / (R_q - rho_q)
    z0_q = -kappa_q
    T1d = build_exact_cheb_1d_coeffs_Q(d3)
    tau0_q = [sum((ca * (z0_q ** a) for a, ca in enumerate(T1d[k])), Fraction(0, 1)) for k in range(d3)]

    two_p3_00 = [Fraction(0, 1)] * max(Nc, 2 * ((d3 + 1) // 2) + 1)
    if len(blocks_q["A_0"]) != d3:
        raise AssertionError(f"Expected A_0 size {d3}, got {len(blocks_q['A_0'])}")
    for i in range(d3):
        for j in range(d3):
            v = c_ell_q[0] * blocks_q["A_0"][i][j] * d0_q[i] * d0_q[j]
            two_p3_00[i] += v * tau0_q[j]
            two_p3_00[j] += v * tau0_q[i]

    coup_c = to_cheb(p2_u)
    if not decoupled_gamma:
        T_diag = exact_exp_neg_taylor_at_rho_Q(rho_q, d_taylor)
        for m in range(Nc):
            coup_c[m] += two_p3_00[m]
    else:
        T1_lo, T1_hi = exact_exp_alpha_envelope_on_interval_Q(Fraction(1, 1) - gamma_q, rho_q, R_q, d_taylor)
        _, T_diag = exact_exp_alpha_envelope_on_interval_Q(Fraction(1, 1) - Fraction(2, 1) * gamma_q, rho_q, R_q, d_taylor)
        dh = (d3 + 1) // 2
        Nh = 2 * dh + 1
        hp = eval_cheb_gram_Q(blocks_q["H_pos_1"], Nh)
        hn = eval_cheb_gram_Q(blocks_q["H_neg_1"], Nh)
        if dh >= 1:
            hp2 = eval_cheb_weighted_gram_Q(blocks_q["H_pos_2"], Nh, "compact_ml")
            hn2 = eval_cheb_weighted_gram_Q(blocks_q["H_neg_2"], Nh, "compact_ml")
            hp = [hp[m] + hp2[m] for m in range(Nh)]
            hn = [hn[m] + hn2[m] for m in range(Nh)]
        for m in range(Nh):
            if two_p3_00[m] - hp[m] + hn[m] != 0:
                raise AssertionError("Split Identity != 0")
        thi_c = to_cheb(T1_hi)
        tlo_c = to_cheb(T1_lo)
        for m0 in range(Nh):
            a_hi = cheb_mul_Tm_Q(thi_c, m0, Nc)
            a_lo = cheb_mul_Tm_Q(tlo_c, m0, Nc)
            for mc in range(Nc):
                coup_c[mc] += hp[m0] * a_hi[mc] - hn[m0] * a_lo[mc]

    jac_Q = exact_jacobi_P_ell_coeffs_Q(n, 2 * d3 - 1)
    jac1_Q = [sum((c for _, c in terms), Fraction(0, 1)) for terms in jac_Q]
    for ell in range(2 * d3):
        sz = d3 - (ell // 2)
        if sz <= 0:
            continue
        bc = [c_ell_q[ell] * jac1_Q[ell] * v for v in to_cheb([Fraction(0, 1)] * ell + list(T_diag))]
        Ma = blocks_q[f"A_{ell}"]
        if len(Ma) != sz:
            raise AssertionError(f"Expected A_{ell} size {sz}, got {len(Ma)}")
        for i in range(sz):
            di = d0_q[i] if ell == 0 else Fraction(1, 1)
            for j in range(sz):
                v = Ma[i][j]
                if v != 0:
                    dj = d0_q[j] if ell == 0 else Fraction(1, 1)
                    sc = Fraction(1, 2) * v * di * dj
                    ts = cheb_mul_Tm_Q(bc, i + j, Nc)
                    td = cheb_mul_Tm_Q(bc, abs(i - j), Nc)
                    for mc in range(Nc):
                        coup_c[mc] += sc * (ts[mc] + td[mc])

    s5_c = eval_cheb_gram_Q(blocks_q["X_s5"], Nc)
    s6_c = eval_cheb_weighted_gram_Q(blocks_q["X_s6"], Nc, coupling_mode)
    for m in range(Nc):
        if coup_c[m] + s5_c[m] + s6_c[m] != 0:
            raise AssertionError(f"Coupling Identity 2 != 0 at T_{m}")

    # 4. Trivariate Identity 3 (`0/1` on every S_2-invariant monomial)
    exps_d3 = build_s2_invariant_exponents(d3)
    U_rows = cert["U_arn_Q"]
    if len(U_rows) != len(exps_d3) or any(len(U_rows[k]) != k + 1 for k in range(len(exps_d3))):
        raise AssertionError("Invalid U_arn_Q triangular dimensions")
    w_p3: list[Poly3Q] = []
    for col_k in range(len(exps_d3)):
        wk: Poly3Q = {}
        for j in range(col_k + 1):
            vq = Fraction(U_rows[col_k][j])
            if vq != 0:
                _, cj, bj, aj = exps_d3[j]
                wk[(cj, bj, aj)] = vq
        w_p3.append(wk)

    S_ij = build_sym_cheb_S_ij_Q(d3, kappa_q)
    m1 = rho_q + R_q
    h1 = R_q - rho_q
    m2 = Fraction(1, 2) * (rho_q * rho_q + R_q * R_q)
    h2 = Fraction(1, 2) * (R_q * R_q - rho_q * rho_q)
    uv_p: Poly3Q = {(0, 0, 0): m2, (0, 1, 0): h2}
    uv_pows: list[Poly3Q] = [{(0, 0, 0): Fraction(1, 1)}]
    for jp in range(1, d3 + 1):
        uv_pows.append(poly3_mul_Q(uv_pows[jp - 1], uv_p))

    triv_chk: Poly3Q = {}
    for ell in range(2 * d3):
        sz = d3 - (ell // 2)
        if sz <= 0:
            continue
        Hp: Poly3Q = {}
        for j_uv, c_jq in jac_Q[ell]:
            td = ell - 2 * j_uv
            tf = (R_q ** td) * c_jq
            for (c0, b0, a0), v_uv in uv_pows[j_uv].items():
                key = (c0, b0, a0 + td)
                nv = Hp.get(key, Fraction(0, 1)) + tf * v_uv
                if nv == 0:
                    Hp.pop(key, None)
                else:
                    Hp[key] = nv
        Ma = blocks_q[f"A_{ell}"]
        ks: Poly3Q = {}
        for i in range(sz):
            di = d0_q[i] if ell == 0 else Fraction(1, 1)
            for j in range(sz):
                if Ma[i][j] != 0:
                    dj = d0_q[j] if ell == 0 else Fraction(1, 1)
                    poly3_add_inplace_Q(ks, S_ij[i][j], c_ell_q[ell] * di * dj * Ma[i][j])
        poly3_add_inplace_Q(triv_chk, poly3_mul_Q(Hp, ks))

    P_gens: list[Poly3Q] = [
        {k: v for k, v in {(0, 0, 0): m2 - rho_q * m1 + rho_q * rho_q, (1, 0, 0): -rho_q * h1, (0, 1, 0): h2}.items() if v != 0},
        {(0, 0, 0): h1, (1, 0, 0): h1},
        {(0, 0, 0): m2, (0, 1, 0): h2, (0, 0, 2): -(R_q * R_q)},
        {(0, 0, 0): R_q, (1, 0, 0): h1, (0, 0, 1): -Fraction(2, 1) * R_q},
        {k: v for k, v in {(0, 0, 0): R_q * R_q - R_q * m1 + m2, (1, 0, 0): -R_q * h1, (0, 1, 0): h2}.items() if v != 0},
        {(0, 0, 0): h1, (1, 0, 0): -h1},
    ]
    delta_q: Poly3Q = {
        (0, 0, 0): Fraction(-1, 1),
        (1, 0, 0): Fraction(2, 1) * kappa_q,
        (0, 1, 0): -Fraction(2, 1) * kappa_q,
        (2, 0, 0): Fraction(1, 1),
    }

    n_bas = len(exps_d3)
    U_mat_v = [[Fraction(0, 1) for _ in range(n_bas)] for _ in range(n_bas)]
    for col_k in range(n_bas):
        for j in range(col_k + 1):
            U_mat_v[j][col_k] = Fraction(U_rows[col_k][j])

    def eval_w_gram_fast(Mg: list[list[Fraction]]) -> Poly3Q:
        sz_g = len(Mg)
        if sz_g == 0:
            return {}
        den_u = 1
        for r_u in range(sz_g):
            for c_u in range(r_u, sz_g):
                vu = U_mat_v[r_u][c_u]
                if vu != 0:
                    den_u = math.lcm(den_u, vu.denominator)
        den_m = 1
        for r_m in range(sz_g):
            for c_m in range(r_m, sz_g):
                vm = Mg[r_m][c_m]
                if vm != 0:
                    den_m = math.lcm(den_m, vm.denominator)
        Ui = [[int(U_mat_v[a][k] * den_u) if k >= a else 0 for k in range(sz_g)] for a in range(sz_g)]
        Mi = [[x.numerator * (den_m // x.denominator) for x in row_m] for row_m in Mg]
        Ut = [Ui[b][b:] for b in range(sz_g)]
        BT = [[sum(map(operator.mul, Mi[i][b:], Ut[b])) for i in range(sz_g)] for b in range(sz_g)]
        acc_i: dict[tuple[int, int, int], int] = {}
        for a in range(sz_g):
            _, ca, ba, aa = exps_d3[a]
            uat = Ut[a]
            for b in range(a, sz_g):
                gab = sum(map(operator.mul, uat, BT[b][a:]))
                if gab != 0:
                    if a < b:
                        gab <<= 1
                    _, cb, bb, ab = exps_d3[b]
                    key = (ca + cb, ba + bb, aa + ab)
                    acc_i[key] = acc_i.get(key, 0) + gab
        tden = den_u * den_u * den_m
        return {k: Fraction(v, tden) for k, v in acc_i.items() if v != 0}

    for meta in cert["schm_meta"]:
        alpha_m = meta["alpha"]
        if len(alpha_m) != 6 or any((not isinstance(a, int) or isinstance(a, bool) or a < 0) for a in alpha_m):
            raise AssertionError(f"Invalid Schmudgen alpha exponent tuple: {alpha_m}")
        if not isinstance(meta["is_anti"], bool):
            raise AssertionError("Invalid is_anti flag")
        if len(blocks_q[meta["name"]]) > n_bas:
            raise AssertionError(f"Block {meta['name']} size {len(blocks_q[meta['name']])} exceeds n_bas={n_bas}")
        qm: Poly3Q = {(0, 0, 0): Fraction(1, 1)}
        for a_exp, Pg in zip(alpha_m, P_gens):
            if a_exp == 1:
                qm = poly3_mul_Q(qm, Pg)
            elif a_exp > 1:
                qm = poly3_mul_Q(qm, poly3_pow_Q(Pg, a_exp))
        if meta["is_anti"]:
            qm = poly3_mul_Q(qm, delta_q)
        gp = eval_w_gram_fast(blocks_q[meta["name"]])
        poly3_add_inplace_Q(triv_chk, poly3_mul_Q(qm, gp))

    if triv_chk:
        raise AssertionError(f"Trivariate Identity 3 != 0 ({len(triv_chk)} nonzero terms)")

    # 5. Exact Objective & pi-Cancellation Ball Volume Check
    p3_000 = c_ell_q[0] * sum(
        (blocks_q["A_0"][i][j] * d0_q[i] * tau0_q[i] * d0_q[j] * tau0_q[j] for i in range(d3) for j in range(d3)),
        Fraction(0, 1),
    )
    raw_obj = p2_u[0] + p3_000
    if raw_obj != Fraction(cert["raw_objective_Q"]):
        raise AssertionError("raw_objective_Q mismatch")

    if n % 2 == 0:
        vol_Q = exact_even_ball_volume_Q(n, rho_q)
        if cert["bound_pi_factor"] != "1":
            raise AssertionError("Expected bound_pi_factor == '1' for even n")
    else:
        tau_q = Fraction(cert["tau_q"])
        if tau_q <= Fraction(0, 1) or tau_q * tau_q != rho_q:
            raise AssertionError("Expected tau_q > 0 with tau_q^2 == rho_q")
        vol_Q = exact_odd_ball_volume_Q(n, tau_q)
        if cert["bound_pi_factor"] != "pi^(-1/2)":
            raise AssertionError("Expected bound_pi_factor == 'pi^(-1/2)' for odd n")

    bound_Q = vol_Q * raw_obj
    if bound_Q != Fraction(cert["bound_rational_coeff_Q"]):
        raise AssertionError("bound_rational_coeff_Q mismatch")

    return {
        "n": n,
        "d3": d3,
        "blocks_verified": len(blocks_q),
        "bound_rational_coeff_Q": str(bound_Q),
        "bound_pi_factor": cert["bound_pi_factor"],
        "verify_sec": time.perf_counter() - t0,
    }


def main() -> None:
    cert_dir = Path(__file__).resolve().parent / "certificates"
    files = sorted(cert_dir.glob("cert_euclidean_3pt_n*.json.xz"), key=lambda p: int(p.stem.split("_n")[-1].split(".")[0]))
    if not files:
        print(f"No certificates found in {cert_dir}", file=sys.stderr)
        sys.exit(1)
    print(f"Verifying {len(files)} exact rational certificates using 100% zero-float Python stdlib...")
    for fp in files:
        res = verify_certificate_file(fp)
        print(
            f"  [PASS] n={res['n']:2d} (d3={res['d3']:2d}) | {res['blocks_verified']} PSD blocks | "
            f"exact Q coeff digits=({len(res['bound_rational_coeff_Q'])}) * {res['bound_pi_factor']} | {res['verify_sec']:.2f}s",
            flush=True,
        )
    print("ALL CERTIFICATES VERIFIED 100% OVER Q WITH ZERO FLOATING-POINT ARITHMETIC.")


if __name__ == "__main__":
    main()
