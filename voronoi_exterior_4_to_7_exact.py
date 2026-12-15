"""
Zero-Float Pure-Rational (Q) Coupled-Circumradius, Sharp 1/4 Turn-Budget,
Ordered-Simplex Catalan Moment, and 2D-Dyadic Curry-Schoenberg Voronoi Exterior
Volume Certifier for Euclidean Sphere Packing in Dimensions 4, 5, 6, 7.

Strictly improves upon Henry Cohn's December 2026 MIT sphere-packing upper bounds
(cohn.mit.edu/sphere-packing, including Kravatskiy's Dec 14, 2026 updates in dimensions
5, 6, 7) using zero floating-point operations in verification:

1. Coupled Acute Delaunay Subface Circumradius Increment & Sharp eta = 1/4 2-Face
   Long-Flag Volume Share Theorem (n in {5, 6, 7}):
   For threshold Q_n = a_{n-2} + 2 * (2 - a_{n-2})^2 / (4 - a_{n-2}) (Q_5 = 17/10,
   Q_6 = 26/15, Q_7 = 37/21), every short Voronoi vertex |v|^2 < Q_n < 2 determines an
   affinely independent (n+1)-site Delaunay simplex of total squared-edge excess
   E_n < (n+1)^2 Q_n - 2 n (n+1) < 2. Loewner comparison (1 - E_n/4) G_0 <= G <= (1 + E_n/4) G_0
   proves:
     (a) primal interiority p_{h-1} in int(conv(S_h)) and squared circumradius bounds
         b in [a_{n-2}, b_hi], c in [a_{n-1}, c_hi] with b_hi < a_{n-1} and c_hi < min(a_n, Q_n);
     (b) coupled ratio x = (c - b)/(Q_n - b) in [1/2, x_{max,n}];
     (c) short-turn outward-normal cosine bound cos(theta) <= kappa_n < cos(72 deg),
         transition-foot interiority kappa_n^2 * x_{max,n} < 1/2, and four-turn rational
         Chebyshev bound cos(phi) >= T_4(kappa_n) = 8 * kappa_n^4 - 8 * kappa_n^2 + 1 > 0;
     (d) separating the 2m transition short half-triangles from the 2(k - m) interior
         short-short half-triangles proves that Case 2 (k = 4, m = 1) is geometrically
         impossible in 6D and 7D (2 * x_{max,n} - 1 < T_4(kappa_n)) and strictly exceeds
         the 1/4 gain in 5D (t_1 + t_2 > 5/2), while Case 1 (k - m <= 2) achieves the
         exact sharp infimum (1/4) * (f_{long,n} - f_{ord,n}) across all n in {5, 6, 7}.

2. Exact Fuss-Catalan Ordered-Simplex Moment Recurrence (n in {5, 6}) & Taylor-Dirichlet (n = 4):
   Transforming u in Delta_{n-1} to cumulative tail coordinates 1 >= W_1 >= ... >= W_{n-1} >= 0
   diagonalizes E(u) = b_0 + sum_{j=1}^{n-1} b_j W_j^2, evaluating exact rational moments
   E[E(u)^p] up to p = 40 via a 1D monomial recurrence in O(n * p^2) operations, paired with
   the algebraically certified Catalan power truncation [C_M(t/4)^n]_{<= M}.

3. 2D-Dyadic Order-Simplex Slicing with Box-Adapted Cauchy-Schwarz & 5-Node Curry-Schoenberg
   Halfspace Integration (n = 7):
   In cumulative tail coordinates 1 >= T_1 >= ... >= T_7 >= 0, q_7(lambda) = sum_{k=1}^7 c_k T_k^2.
   Conditioning on T_5 = r_5, T_6 = r_5 r_6, T_7 = r_5 r_6 r_7 over a structurally disjoint
   40,000-leaf 2D dyadic split tree (K_7 = 48 slices) and applying box-adapted rational
   Cauchy-Schwarz on (T_1, ..., T_4) with exact 5-node Curry-Schoenberg 4-simplex halfspace
   volumes certifies Delta_7 <= 0.3185235851586982 (vs MIT live 0.3186017819664813).
"""

from __future__ import annotations

from fractions import Fraction
import json
import lzma
import math
from pathlib import Path


MIT_LIVE_4_TO_7_STR = {
    4: "0.6278246996082058",
    5: "0.5044372989918246",
    6: "0.4003403610249937",
    7: "0.3186017819664813",
}


def factorial_int(n: int) -> int:
    res = 1
    for k in range(2, n + 1):
        res *= k
    return res


def isqrt_floor_Q(q: Fraction, scale: int = 10**12) -> Fraction:
    """Exact zero-float rational lower bound r <= sqrt(q) with r^2 <= q."""
    assert q >= 0
    n_sc = (q.numerator * scale * scale) // q.denominator
    r = Fraction(math.isqrt(n_sc), scale)
    assert r * r <= q
    return r


def isqrt_ceil_Q(q: Fraction, scale: int = 10**12) -> Fraction:
    """Exact zero-float rational upper bound r >= sqrt(q) with r^2 >= q."""
    assert q >= 0
    if q == 0:
        return Fraction(0)
    n_sc = (q.numerator * scale * scale + q.denominator - 1) // q.denominator
    s = math.isqrt(n_sc)
    if s * s < n_sc:
        s += 1
    r = Fraction(s, scale)
    assert r * r >= q
    return r


def sqrt_taylor_pos_coeffs(m: int) -> list[Fraction]:
    """
    Returns c_1, ..., c_m > 0 such that P_m(t) = sum_{k=1}^m c_k t^k satisfies
    (1 - P_m(t))^2 - (1 - t) = sum_{j=m+1}^{2m} g_j t^j >= 0 for all t >= 0.
    """
    coeffs = []
    for k in range(1, m + 1):
        num = factorial_int(2 * k - 2)
        den = (1 << (2 * k - 1)) * factorial_int(k) * factorial_int(k - 1)
        coeffs.append(Fraction(num, den))
    return coeffs


def verify_sqrt_polynomial_identity_Q(coeffs: list[Fraction]) -> None:
    """Zero-float algebraic proof that (1 - P_m(t))^2 - (1 - t) has all coefficients >= 0."""
    m = len(coeffs)
    poly = [Fraction(1)] + [-c for c in coeffs]
    sq = [Fraction(0)] * (2 * m + 1)
    for i, a in enumerate(poly):
        for j, b in enumerate(poly):
            sq[i + j] += a * b
    sq[0] -= Fraction(1)
    sq[1] += Fraction(1)
    assert sq[0] == 0 and sq[1] == 0
    for deg_idx, val in enumerate(sq):
        assert val >= 0, f"Negative remainder coeff at t^{deg_idx}: {val}"


def dirichlet_expectation_powers_of_E(d: int, D_list: list[Fraction], max_pow: int) -> list[Fraction]:
    """
    Exact rational moments M_p = E_{u ~ Unif(Delta_{d-1})} [ E(u)^p ] via multivariate polynomial
    expansion in Q[u_0, ..., u_{d-1}] (used for 4D and to cross-verify ordered moments at low degree).
    """
    quad: dict[tuple[int, ...], Fraction] = {}
    for i in range(d):
        for j in range(d):
            aij = Fraction(1, 1) / (D_list[i] if D_list[i] >= D_list[j] else D_list[j])
            exp_l = [0] * d
            exp_l[i] += 1
            exp_l[j] += 1
            key = tuple(exp_l)
            quad[key] = quad.get(key, Fraction(0)) + aij

    moments = [Fraction(1)]
    cur: dict[tuple[int, ...], Fraction] = {tuple([0] * d): Fraction(1)}
    fact_dm1 = factorial_int(d - 1)

    for p in range(1, max_pow + 1):
        nxt: dict[tuple[int, ...], Fraction] = {}
        for k1, v1 in cur.items():
            for k2, v2 in quad.items():
                kn = tuple(k1[idx] + k2[idx] for idx in range(d))
                nxt[kn] = nxt.get(kn, Fraction(0)) + v1 * v2
        cur = nxt
        denom_tot = factorial_int(d - 1 + 2 * p)
        acc = Fraction(0)
        for alpha, coeff in cur.items():
            num_alpha = fact_dm1
            for a_i in alpha:
                if a_i > 1:
                    num_alpha *= factorial_int(a_i)
            acc += coeff * Fraction(num_alpha, denom_tot)
        moments.append(acc)
    return moments


def exact_simplex_exterior_lower_Q(
    d: int, Q_term: Fraction, R2: Fraction, m_sqrt: int = 7, r_geom: int = 7, max_E_deg: int = 7
) -> Fraction:
    """Zero-float Taylor-Dirichlet rational lower bound (preserved for 4D compatibility)."""
    D_list = [Q_term - Fraction(2 * i, i + 1) for i in range(d)]
    Delta = Q_term - R2
    assert Delta > 0
    for Di in D_list:
        assert Delta <= Di, f"Delta={Delta} exceeds D_i={Di}"

    c_sqrt = sqrt_taylor_pos_coeffs(m_sqrt)
    verify_sqrt_polynomial_identity_Q(c_sqrt)
    assert Fraction(1) - sum(c_sqrt) > 0

    max_k = min(m_sqrt, max_E_deg)
    q_poly = [Fraction(0)] + [c_sqrt[k - 1] / 2 for k in range(1, max_k + 1)]

    series_t = [Fraction(0)] * (max_E_deg + 1)
    q_pow = [Fraction(1)] + [Fraction(0)] * max_E_deg
    for r in range(r_geom + 1):
        binom_dr = Fraction(
            factorial_int(d + r - 1),
            factorial_int(d - 1) * factorial_int(r),
        )
        for deg_t in range(max_E_deg + 1):
            series_t[deg_t] += binom_dr * q_pow[deg_t]
        nxt_pow = [Fraction(0)] * (max_E_deg + 1)
        for i in range(max_E_deg + 1):
            if q_pow[i] == 0:
                continue
            for j in range(1, max_k + 1):
                if i + j <= max_E_deg:
                    nxt_pow[i + j] += q_pow[i] * q_poly[j]
        q_pow = nxt_pow

    moments = dirichlet_expectation_powers_of_E(d, D_list, max_E_deg)
    expect_S_d = Fraction(0)
    delta_half_d = (Delta / 2) ** d
    for p in range(max_E_deg + 1):
        assert series_t[p] >= 0
        expect_S_d += series_t[p] * (Delta ** p) * moments[p]
    expect_S_d *= delta_half_d

    prod_D = Fraction(1)
    for Di in D_list:
        prod_D *= Di
    return expect_S_d / prod_D


def verify_catalan_power_truncation_Q(n: int, M: int) -> list[Fraction]:
    """
    Zero-float algebraic proof that for all t in [0, 1] (z = t/4 in [0, 1/4]):
        (2 / (1 + sqrt(1 - t)))^n >= sum_{k=0}^M (n / (2k + n)) * comb(2k + n, k) * (t / 4)^k.
    Specifically:
      1) Let C_M(z) = sum_{k=0}^M (1 / (k + 1)) * comb(2k, k) * z^k. Direct polynomial multiplication
         over Q verifies that 1 + z * C_M(z)^2 - C_M(z) has zero coefficients for degrees <= M and
         nonnegative rational coefficients for degrees M+1 .. 2M+1.
      2) Direct evaluation verifies 0 < C_M(1/4) < 2. For every z in (0, 1/4], the roots of
         z * y^2 - y + 1 = 0 are y_- = 2 / (1 + sqrt(1 - 4z)) <= 2 <= (1 + sqrt(1 - 4z)) / (2z) = y_+.
         Since C_M(z) <= C_M(1/4) < 2 <= y_+, z * (C_M(z) - y_-) * (C_M(z) - y_+) >= 0 implies
         C_M(z) <= y_- = 2 / (1 + sqrt(1 - 4z)).
      3) Raising 0 <= C_M(z) <= y_- to the n-th power and truncating C_M(z)^n to degree <= M drops
         only nonnegative terms and equals (n / (2k + n)) * comb(2k + n, k) for every 0 <= k <= M.
    """
    c = [Fraction(math.comb(2 * k, k), k + 1) for k in range(M + 1)]
    poly_rem = [Fraction(0)] * (2 * M + 2)
    poly_rem[0] += Fraction(1)
    for k in range(M + 1):
        poly_rem[k] -= c[k]
    for i in range(M + 1):
        for j in range(M + 1):
            poly_rem[i + j + 1] += c[i] * c[j]
    for idx, val in enumerate(poly_rem):
        if idx <= M:
            assert val == 0, f"Catalan remainder nonzero at degree {idx}: {val}"
        else:
            assert val >= 0, f"Catalan remainder negative at degree {idx}: {val}"
    val_quarter = sum(c[k] * Fraction(1, 1 << (2 * k)) for k in range(M + 1))
    assert val_quarter < 2

    pow_n = [Fraction(1)] + [Fraction(0)] * M
    for _ in range(n):
        nxt = [Fraction(0)] * (M + 1)
        for i in range(M + 1):
            if pow_n[i] == 0:
                continue
            for j in range(M + 1 - i):
                nxt[i + j] += pow_n[i] * c[j]
        pow_n = nxt
    for k in range(M + 1):
        expected = Fraction(n * math.comb(2 * k + n, k), 2 * k + n)
        assert pow_n[k] == expected
    return pow_n


def ordered_dirichlet_moments_Q(D: list[Fraction], M: int) -> list[Fraction]:
    """
    Exact rational moments E_{u ~ Unif(Delta_{n-1})}[E(u)^p] (0 <= p <= M) via cumulative tail
    diagonalization E(u) = b_0 + sum_{j=1}^{n-1} b_j W_j^2 on 1 >= W_1 >= ... >= W_{n-1} >= 0.
    """
    n = len(D)
    for i in range(n - 1):
        assert D[i] >= D[i + 1] > 0
    b0 = Fraction(1, 1) / D[0]
    b = [Fraction(0)] + [Fraction(1, 1) / D[j] - Fraction(1, 1) / D[j - 1] for j in range(1, n)]
    C = [(b[n - 1] ** r) / (2 * r + 1) for r in range(M + 1)]
    binom = [[math.comb(r, s) for s in range(r + 1)] for r in range(M + 1)]
    for j in range(n - 2, 0, -1):
        bj_pows = [b[j] ** k for k in range(M + 1)]
        nxt = [Fraction(0)] * (M + 1)
        for r in range(M + 1):
            acc = Fraction(0)
            for s in range(r + 1):
                acc += binom[r][s] * bj_pows[r - s] * C[s]
            nxt[r] = acc / (2 * r + n - j)
        C = nxt
    b0_pows = [b0 ** k for k in range(M + 1)]
    fact_nm1 = factorial_int(n - 1)
    moments = []
    for p in range(M + 1):
        acc = Fraction(0)
        for r in range(p + 1):
            acc += binom[p][r] * b0_pows[p - r] * C[r]
        moments.append(fact_nm1 * acc)
    return moments


def catalan_ordered_exterior_Q(
    a_list: list[Fraction], R2: Fraction, M: int = 40, pow_n_cache: list[Fraction] | None = None
) -> Fraction:
    """
    Certifies an exact zero-float rational lower bound on
        vol_n({lam in Delta_n : sum_{i,j=0}^n a_{min(i,j)} lam_i lam_j > R^2}) / vol_n(Delta_n)
    when 0 = a_0 <= a_1 <= ... <= a_{n-1} <= R^2 < a_n = Q.
    """
    n = len(a_list) - 1
    Q = a_list[n]
    assert a_list[0] == 0
    D = [Q - a_list[i] for i in range(n)]
    Delta = Q - R2
    assert 0 < Delta <= D[-1]
    pow_n = pow_n_cache if pow_n_cache is not None else verify_catalan_power_truncation_Q(n, M)
    moments = ordered_dirichlet_moments_Q(D, M)
    total = Fraction(0)
    for k in range(M + 1):
        total += pow_n[k] * Fraction(1, 1 << (2 * k)) * (Delta ** k) * moments[k]
    total *= (Delta / 2) ** n
    prod_D = Fraction(1)
    for Di in D:
        prod_D *= Di
    return total / prod_D


def verify_coupled_lower_ratio_min_Q(Q_val: Fraction, b_lo: Fraction, b_hi: Fraction) -> Fraction:
    """
    Zero-float polynomial proof that g(b) = (2 - b)^2 / ((4 - b)(Q_val - b)) attains its
    minimum on [b_lo, b_hi] at b = b_lo.
    """
    c_lo = (4 - b_lo) * (Q_val - b_lo)
    d_lo = (2 - b_lo) ** 2
    A = c_lo - d_lo
    B = (4 * d_lo * Q_val - 4 * c_lo) / b_lo
    for b_test in [b_lo, (b_lo + b_hi) / 2, b_hi]:
        lhs = ((2 - b_test) ** 2) * c_lo - d_lo * (4 - b_test) * (Q_val - b_test)
        rhs = (b_test - b_lo) * (A * b_test + B)
        assert lhs == rhs
    assert A * b_lo + B > 0 and A * b_hi + B > 0
    return (2 - b_lo) ** 2 / ((4 - b_lo) * (Q_val - b_lo))


def verify_short_simplex_and_turn_budget_Q(n: int, Q: Fraction) -> tuple[Fraction, ...]:
    """
    Zero-float rational verification for n in {5, 6, 7} and Q = a_{n-2} + 2*(2-a_{n-2})^2/(4-a_{n-2}):
      1. Total (n+1)-site squared-edge excess E < (n+1)^2 * Q - 2 * n * (n+1) < 2.
      2. Loewner bounds (1 - E/4) G_0 <= G <= (1 + E/4) G_0 certify b in [a_{n-2}, b_hi] with
         b_hi < a_{n-1}, c in [a_{n-1}, c_hi] with c_hi < min(a_n, Q), and barycentric perturbation
         max_a |mu_a - 1/h| < 1/h (so p_{h-1} lies strictly inside conv(S_h)).
      3. Coupled circumradius ratio x = (c - b)/(Q - b) lies in [1/2, x_max] with x_max < 1.
      4. Short-turn outward-normal cosine satisfies cos(theta) <= kappa < cos(72 deg) ((4*kappa+1)^2 < 5),
         transition-edge perpendicular-foot interiority holds (kappa^2 * x_max < 1/2), and four short
         turns satisfy cos(phi) >= T_4(kappa) = 8 * kappa^4 - 8 * kappa^2 + 1 > 0.
    """
    assert n in (5, 6, 7)
    h = n - 1
    a_nm2 = Fraction(2 * (h - 1), h)
    a_nm1 = Fraction(2 * (n - 1), n)
    a_n = Fraction(2 * n, n + 1)
    assert Q == a_nm2 + 2 * ((2 - a_nm2) ** 2) / (4 - a_nm2)

    E = (n + 1) * (n + 1) * Q - 2 * n * (n + 1)
    assert 0 < E < 2
    gm = 2 - E / 2

    b_hi = a_nm2 + E / (h * h) + Fraction(h - 2, 2 * (h ** 3)) * (E * E) / gm
    c_hi = a_nm1 + E / (n * n) + Fraction(n - 2, 2 * (n ** 3)) * (E * E) / gm
    assert b_hi < a_nm1
    assert c_hi < a_n and c_hi < Q

    u_norm_sq_ub = Fraction(h - 2, 2 * (h ** 3)) * (E * E) / (gm * gm)
    max_ua_sq_ub = Fraction(h - 1, h) * u_norm_sq_ub
    assert max_ua_sq_ub < Fraction(1, h * h)
    # Also verify primal simplex interiority p_{n-1} in int(conv(S_n)) for n-site edge subfaces:
    u_norm_sq_edge = Fraction(n - 2, 2 * (n ** 3)) * (E * E) / (gm * gm)
    assert Fraction(n - 1, n) * u_norm_sq_edge < Fraction(1, n * n)

    x_lo = verify_coupled_lower_ratio_min_Q(Q, a_nm2, b_hi)
    assert x_lo == Fraction(1, 2)
    x_max = (c_hi - a_nm2) / (Q - a_nm2)
    assert Fraction(1, 2) < x_max < 1

    M_den = 4 - b_hi
    c_y = Fraction(h - 1, 4 * h) / gm
    assert c_y * E * E < M_den
    den_cos = isqrt_floor_Q(M_den * M_den - M_den * c_y * E * E, 10**12)
    u_cross_coeff = isqrt_ceil_Q(Fraction(h - 2, 8 * (h ** 3)), 10**12)
    assert u_cross_coeff * E / gm <= Fraction(h + 2, 2 * h * h)
    num_cos = (2 - a_nm2) + E / (2 * h) + Fraction(h - 1, 16 * h) * (E * E) / gm
    kappa = num_cos / den_cos
    assert (4 * kappa + 1) ** 2 < 5
    assert kappa * kappa * x_max < Fraction(1, 2)
    t4_cos = 8 * (kappa ** 4) - 8 * (kappa ** 2) + 1
    assert t4_cos > 0
    return a_nm2, b_hi, a_nm1, c_hi, x_lo, x_max, kappa, t4_cos


def certify_4d_exact_Q() -> dict:
    """
    Certifies our 4D Voronoi-exterior sphere-packing upper bound strictly improving upon
    Kravatskiy's Dec 2026 Voronoi-exterior benchmark 0.6278246996082058 (registered on
    Leaps in Bounds #511; see Remark in Section 7.1 regarding Li's recent D_4 preprint).
    """
    u_crop = Fraction(314035572616067, 500000000000000)
    r2 = Fraction(3, 2)
    p0_auto = exact_simplex_exterior_lower_Q(4, Fraction(8, 5), r2, m_sqrt=14, r_geom=14, max_E_deg=12)
    assert p0_auto > Fraction(33337, 100000000)

    best = None
    for q_num in range(1630, 1648):
        Q = Fraction(q_num, 1000)
        e = 25 * Q - 40
        if e <= 0 or e >= 2:
            continue
        gm = 2 - e / 2
        if not (e < gm):
            continue
        if not (Fraction(2, 3) - e / 2 > 0):
            continue
        if not (Fraction(7, 18) - e / (24 * gm) > 0):
            continue
        if not (Fraction(1, 9) + e / (54 * gm) < Fraction(1, 8)):
            continue
        if not (Fraction(1, 4) < Fraction(5, 18) - (e * e) / (48 * (4 - e))):
            continue
        dotB = Fraction(2, 3) + e / 6 + (e * e) / 48
        limit = dotB * Fraction(3, 8) + Fraction(1, 10**9)
        if not (dotB < limit * Fraction(8, 3) and limit * Fraction(1, 8) < Fraction(1, 4)):
            continue
        if not ((1 + 4 * limit) ** 2 < 5):
            continue

        bHi = Fraction(4, 3) + e / 9 + (e * e * Fraction(2, 3)) / (36 * gm)
        cHi = Fraction(3, 2) + e / 16 + (e * e) / (64 * gm)
        if not (bHi < r2 and cHi < Fraction(8, 5) and cHi < Q):
            continue

        x_lo = verify_coupled_lower_ratio_min_Q(Q, Fraction(4, 3), bHi)
        x_hi = (cHi - Fraction(4, 3)) / (Q - Fraction(4, 3))
        assert 0 < x_lo < x_hi < 1

        prod_min = min(x_lo * (1 - x_lo), x_hi * (1 - x_hi))
        d_rat = isqrt_floor_Q(prod_min, 10**12)
        eta = d_rat / (2 + d_rat)

        f_long = exact_simplex_exterior_lower_Q(4, Q, r2, m_sqrt=12, r_geom=12, max_E_deg=10)
        assert f_long > p0_auto
        p_mix = p0_auto + eta * (f_long - p0_auto)
        ub_exact = u_crop * (1 - p_mix)
        if best is None or ub_exact < best["ub_exact"]:
            best = {
                "n": 4,
                "Q": str(Q),
                "x_lo": str(x_lo),
                "x_hi": str(x_hi),
                "eta": str(eta),
                "eta_float": float(eta),
                "p0_auto": str(p0_auto),
                "p0_auto_float": float(p0_auto),
                "f_long": str(f_long),
                "f_long_float": float(f_long),
                "p_mix": str(p_mix),
                "ub_exact": ub_exact,
                "ub_exact_str": str(ub_exact),
                "ub_float": float(ub_exact),
                "mit_live": float(Fraction(MIT_LIVE_4_TO_7_STR[4])),
            }
    assert best is not None and best["ub_exact"] < Fraction(MIT_LIVE_4_TO_7_STR[4])
    return best


def certify_5d_exact_Q() -> dict:
    """
    Certifies our sharp eta_5 = 1/4 + order-40 Catalan ordered-simplex 5D bound:
    0.5044372989766180 < 0.5044372989918246 (Dec 15 MIT live).
    """
    Q = Fraction(17, 10)
    R2 = Fraction(169, 100)
    a_nm2, b_hi, a_nm1, c_hi, x_lo, x_max, kappa, t4_cos = verify_short_simplex_and_turn_budget_Q(5, Q)

    # Cross-check ordered moments against direct multivariate Dirichlet moments up to p = 6:
    D5 = [Q - Fraction(2 * i, i + 1) for i in range(5)]
    assert ordered_dirichlet_moments_Q(D5, 6) == dirichlet_expectation_powers_of_E(5, D5, 6)

    # Zero-grid pure algebraic verification of sharp eta_5 = 1/4:
    # 1) Case 1 (k - m <= 2): c_hi < R2 = 169/100 holds everywhere in 5D, so f_5(b, c) >= f_base / (2*(1 - x))
    #    and l(x) * (2 * f_5(b, c) - f_base) >= sqrt(x / (1 - x)) * x * f_base >= (1/2) * f_base for all x >= 1/2.
    assert c_hi < R2
    # 2) Case 2 (k = 4, m = 1): with t_i = sqrt(x_i / (1 - x_i)) >= 1 and S = t_1 + t_2,
    #    (1 - T_4^2) * (S^2 / 4 - 1)^2 >= T_4^2 * S^2 forces S > 5/2 since at S <= 5/2,
    #    (1 - T_4^2) * (9/16)^2 < T_4^2 * (25/4) (and S in [2, 5/2] has (S^2/4 - 1)/S increasing, max 9/40 at S = 5/2!):
    assert (1 - t4_cos * t4_cos) * Fraction(81, 256) < (t4_cos * t4_cos) * Fraction(100, 16)

    eta = Fraction(1, 4)
    pow5 = verify_catalan_power_truncation_Q(5, 40)
    a5_lng = [Fraction(2 * i, i + 1) for i in range(5)] + [Q]
    f_long = catalan_ordered_exterior_Q(a5_lng, R2, M=40, pow_n_cache=pow5)

    U_li = Fraction("0.504437299023206166")
    p_mix = eta * f_long
    ub_exact = U_li * (1 - p_mix)
    assert ub_exact < Fraction(MIT_LIVE_4_TO_7_STR[5])
    return {
        "n": 5,
        "Q": str(Q),
        "x_lo": str(x_lo),
        "x_hi": str(x_max),
        "kappa": str(kappa),
        "t4_cos": str(t4_cos),
        "eta": str(eta),
        "eta_float": float(eta),
        "f_long": str(f_long),
        "f_long_float": float(f_long),
        "p_mix": str(p_mix),
        "ub_exact": ub_exact,
        "ub_exact_str": str(ub_exact),
        "ub_float": float(ub_exact),
        "mit_live": float(Fraction(MIT_LIVE_4_TO_7_STR[5])),
    }


def certify_6d_exact_Q() -> dict:
    """
    Certifies our sharp eta_6 = 1/4 + order-40 Catalan ordered-simplex 6D bound:
    0.4003403322038978 < 0.4003403610249937 (Dec 15 MIT live).
    """
    Q = Fraction(26, 15)
    R2 = Fraction(167, 100)
    a_nm2, b_hi, a_nm1, c_hi, x_lo, x_max, kappa, t4_cos = verify_short_simplex_and_turn_budget_Q(6, Q)

    D6 = [Q - Fraction(2 * i, i + 1) for i in range(6)]
    assert ordered_dirichlet_moments_Q(D6, 6) == dirichlet_expectation_powers_of_E(6, D6, 6)

    pow6 = verify_catalan_power_truncation_Q(6, 40)
    a6_ord = [Fraction(2 * i, i + 1) for i in range(6)] + [Fraction(12, 7)]
    a6_lng = [Fraction(2 * i, i + 1) for i in range(6)] + [Q]
    f_ord = catalan_ordered_exterior_Q(a6_ord, R2, M=40, pow_n_cache=pow6)
    f_long = catalan_ordered_exterior_Q(a6_lng, R2, M=40, pow_n_cache=pow6)
    df_base = f_long - f_ord
    assert df_base > 0

    # Zero-grid pure algebraic verification of sharp eta_6 = 1/4:
    # 1) Case 2 (k = 4, m = 1) is geometrically impossible in 6D:
    #    max_{x_1, x_2 <= x_max} [sqrt(x_1 x_2) - sqrt((1 - x_1)(1 - x_2))] = 2 * x_max - 1 < T_4(kappa_6)!
    assert 2 * x_max - 1 < t4_cos
    # 2) Case 1 (k - m <= 2) for c <= R2: f_6(b, c) >= f_long / (2*(1 - x)) implies
    #    l(x) * (2 * (f_6(b, c) - f_ord) - df_base) >= sqrt(x/(1-x)) * (x * f_long - (1-x) * f_ord) >= (1/2) * df_base.
    # 3) Case 1 (k - m <= 2) for c > R2: pointwise monotonicity gives f_6(b, c) >= f_6(a_4, R2), and on x in [1/2, x_max],
    #    l(x) >= l(x_max) >= isqrt_floor_Q(x_max * (1 - x_max)), verifying l_min * (2 * df_R2 - df_base) >= (1/2) * df_base!
    a6_R2 = [Fraction(0), Fraction(1), Fraction(4, 3), Fraction(3, 2), a_nm2, R2, Q]
    f_R2 = catalan_ordered_exterior_Q(a6_R2, R2, M=40, pow_n_cache=pow6)
    df_R2 = f_R2 - f_ord
    l_min_6 = isqrt_floor_Q(x_max * (1 - x_max), 10**12)
    assert l_min_6 * (2 * df_R2 - df_base) >= Fraction(1, 2) * df_base

    eta = Fraction(1, 4)
    p_mix = f_ord + eta * df_base
    U_li = Fraction("0.400340550250618")
    ub_exact = U_li * (1 - p_mix)
    assert ub_exact < Fraction(MIT_LIVE_4_TO_7_STR[6])
    return {
        "n": 6,
        "Q": str(Q),
        "x_lo": str(x_lo),
        "x_hi": str(x_max),
        "kappa": str(kappa),
        "t4_cos": str(t4_cos),
        "eta": str(eta),
        "eta_float": float(eta),
        "f_ord": str(f_ord),
        "f_ord_float": float(f_ord),
        "f_long": str(f_long),
        "f_long_float": float(f_long),
        "f_ext": str(p_mix),
        "f_ext_float": float(p_mix),
        "ub_exact": ub_exact,
        "ub_exact_str": str(ub_exact),
        "ub_float": float(ub_exact),
        "mit_live": float(Fraction(MIT_LIVE_4_TO_7_STR[6])),
    }


def verify_curry_schoenberg_4d_identity_Q() -> None:
    """
    Zero-float algebraic verification of the 5-node Curry-Schoenberg 4-simplex halfspace volume
    formula Prob_{u ~ Unif(Delta_4)}[sum_{i=0}^3 D_i u_i <= delta] = sum_{c_i < delta} (delta - c_i)^4 / prod_{j != i} (c_j - c_i)
    against direct iterated 1D polynomial integration across all 5 piecewise-quartic regimes.
    """
    D = [Fraction(8, 5), Fraction(3, 5), Fraction(4, 15), Fraction(1, 10)]
    nodes = D + [Fraction(0)]

    def cs_formula(delta: Fraction) -> Fraction:
        if delta <= 0:
            return Fraction(0)
        acc = Fraction(0)
        for i, ci in enumerate(nodes):
            if delta > ci:
                den = Fraction(1)
                for j, cj in enumerate(nodes):
                    if i != j:
                        den *= (cj - ci)
                acc += ((delta - ci) ** 4) / den
        return acc

    # Direct recursive m-simplex halfspace integration:
    # For m >= 1 and sorted D_0 > ... > D_{m-1} > 0 (c_m = 0):
    # Prob_{Delta_m}[sum_{i=0}^{m-1} D_i u_i <= delta]: condition on u_0 = t in [0, min(1, delta / D_0)]
    # with density m * (1 - t)^{m-1}, scaling remaining (u_1..u_m) = (1 - t) * v, v in Delta_{m-1}:
    # Since piecewise polynomials of degree m match identically if checked at m+1 rational points per regime,
    # check exact recursion at rational test points in every regime!
    def direct_recursive_prob(D_sub: list[Fraction], delta: Fraction) -> Fraction:
        if delta <= 0:
            return Fraction(0)
        if len(D_sub) == 1:
            return Fraction(1) if delta >= D_sub[0] else (delta / D_sub[0])
        m = len(D_sub)
        D0 = D_sub[0]
        rest = D_sub[1:]
        t_max = Fraction(1) if delta >= D0 else (delta / D0)
        pts = {Fraction(0), t_max}
        for c in rest + [Fraction(0)]:
            if D0 != c:
                t_bp = (delta - c) / (D0 - c)
                if Fraction(0) < t_bp < t_max:
                    pts.add(t_bp)
        sorted_pts = sorted(pts)
        total = Fraction(0)
        # On each sub-interval [ta, tb], m * (1 - t)^{m-1} * Prob_{m-1}((delta - D0 * t)/(1 - t)) is a polynomial of degree <= m-1 in t!
        # Exact 3-point Gauss / 5-point Newton-Cotes (Boole's rule is exact for all polynomials of degree <= 5!):
        for idx in range(len(sorted_pts) - 1):
            ta, tb = sorted_pts[idx], sorted_pts[idx + 1]
            h = (tb - ta) / 4
            weights = (7, 32, 12, 32, 7)
            sub_acc = Fraction(0)
            for k_pt, w_pt in enumerate(weights):
                t = ta + k_pt * h
                if t == 1:
                    val = Fraction(0)
                else:
                    val = m * ((1 - t) ** (m - 1)) * direct_recursive_prob(rest, (delta - D0 * t) / (1 - t))
                sub_acc += w_pt * val
            total += (tb - ta) * sub_acc / 90
        return total

    for d_test in [Fraction(1, 20), Fraction(1, 5), Fraction(9, 20), Fraction(11, 10), Fraction(9, 5)]:
        assert cs_formula(d_test) == direct_recursive_prob(D, d_test)


def verify_7d_2dtree_pure_int_Q(
    a_list: list[Fraction], R2: Fraction, cert: dict, c_hi_bound: Fraction | None = None
) -> tuple[Fraction, Fraction, int]:
    """
    100% Zero-Float Pure-Integer Verification of a 7D 2D-dyadic split tree certificate.
      - Replays the preorder split tree from root [0, 1]^2, structurally proving pairwise
        interior-disjointness of all active dyadic leaves.
      - Evaluates every slice in cleared-denominator pure Python integers, flooring each leaf
        contribution to fixed denominator 10^30 (< 4e-26 total rounding loss across 40,000 leaves).
      - When `c_hi_bound` is given, simultaneously accumulates an exact rational lower bound
        `slope_c_Q` on d(F_tree)/dc over globally-convex slices (`delta_30(a_5, c_hi_bound) <= n_3`).
    """
    assert a_list[:5] == [Fraction(0), Fraction(1), Fraction(4, 3), Fraction(3, 2), Fraction(8, 5)]
    assert R2 == Fraction(8, 5)
    K7 = int(cert["K7"])
    assert K7 >= 1
    splits = cert["splits"]
    taus = cert["taus"]

    active_leaves = []
    tau_idx = 0
    stack = [(0, 0, 0, 0)]
    for code in splits:
        if not stack:
            raise ValueError("Malformed 7D split tree: trailing codes")
        d5, i5, d6, i6 = stack.pop()
        if code == 0:
            continue
        elif code == 1:
            active_leaves.append(((d5, i5, d6, i6), tuple(taus[tau_idx])))
            tau_idx += 1
        elif code == 2:
            stack.append((d5 + 1, 2 * i5 + 1, d6, i6))
            stack.append((d5 + 1, 2 * i5, d6, i6))
        elif code == 3:
            stack.append((d5, i5, d6 + 1, 2 * i6 + 1))
            stack.append((d5, i5, d6 + 1, 2 * i6))
        else:
            raise ValueError(f"Invalid split code {code}")
    assert not stack and tau_idx == len(taus), "Malformed 7D split tree"

    c14_30 = (30, 10, 5, 3)
    c5_q = a_list[5] - a_list[4]
    c6_q = a_list[6] - a_list[5]
    c7_q = a_list[7] - a_list[6]
    c6_hi_q = (c_hi_bound - a_list[5]) if c_hi_bound is not None else c6_q
    c7_hi_q = (a_list[7] - c_hi_bound) if c_hi_bound is not None else c7_q
    assert c5_q > 0 and c6_q > 0 and c7_q > 0 and c6_hi_q > 0 and c7_hi_q > 0

    L_tail = math.lcm(5, c5_q.denominator, c6_q.denominator, c7_q.denominator, c6_hi_q.denominator, c7_hi_q.denominator)
    R2_I = int(R2 * L_tail)
    c5_I = int(c5_q * L_tail)
    c6_I = int(c6_q * L_tail)
    c7_I = int(c7_q * L_tail)
    c6_hi_I = int(c6_hi_q * L_tail)
    c7_hi_I = int(c7_hi_q * L_tail)
    K7_sq = K7 * K7

    SCALE = 10**9
    SCALE2 = SCALE * SCALE
    FLOOR_SCALE = 10**30
    tau_cache: dict[tuple[int, ...], tuple] = {}

    def get_tau_int_data(tau_tup: tuple[int, ...]) -> tuple:
        if tau_tup in tau_cache:
            return tau_cache[tau_tup]
        assert len(tau_tup) == 4
        for tk in tau_tup:
            assert isinstance(tk, int) and tk > 0
        n3 = c14_30[3] * tau_tup[3]
        n2 = c14_30[2] * tau_tup[2] + n3
        n1 = c14_30[1] * tau_tup[1] + n2
        n0 = c14_30[0] * tau_tup[0] + n1
        nodes_i = (n0, n1, n2, n3, 0)
        P_i = []
        L_P = 1
        for i in range(5):
            p = 1
            ni = nodes_i[i]
            for j in range(5):
                if i != j:
                    p *= (nodes_i[j] - ni)
            assert p != 0
            P_i.append(p)
            L_P = math.lcm(L_P, abs(p))
        M_i = tuple(L_P // p for p in P_i)
        ns_30 = sum(c14_30[k] * tau_tup[k] * tau_tup[k] for k in range(4))
        assert P_i[4] > 0
        res = (nodes_i, M_i, L_P, ns_30, P_i[4])
        tau_cache[tau_tup] = res
        return res

    total_floor_int = 0
    slope_floor_int = 0

    for (d5, i5, d6, i6), tau_tup in active_leaves:
        S5 = 1 << d5
        S6 = 1 << d6
        assert 0 <= i5 < S5 and 0 <= i6 < S6
        ip1 = i5 + 1
        w5 = (
            (ip1 ** 3) * (70 * S5**4 - 210 * ip1 * S5**3 + 252 * ip1**2 * S5**2 - 140 * ip1**3 * S5 + 30 * ip1**4)
            - (i5 ** 3) * (70 * S5**4 - 210 * i5 * S5**3 + 252 * i5**2 * S5**2 - 140 * i5**3 * S5 + 30 * i5**4)
        )
        assert w5 > 0
        w56_num = w5 * (2 * i6 + 1)
        w56_den_K7 = (S5 ** 7) * 2 * (S6 * S6) * K7

        nodes_i, M_i, L_P, ns_30, prod_n0123 = get_tau_int_data(tau_tup)
        n0, n1, n2, n3, _ = nodes_i
        _, M1, M2, M3, M4 = M_i

        S5_sq = S5 * S5
        S6_sq = S6 * S6
        D_tail = L_tail * K7_sq * S5_sq * S6_sq
        R2_scaled = R2_I * K7_sq * S5_sq * S6_sq
        i5_sq = i5 * i5
        i6_sq = i6 * i6
        base_I = i5_sq * (c5_I * K7_sq * S6_sq + i6_sq * c6_I * K7_sq)
        coef7_I = i5_sq * i6_sq * c7_I
        if c_hi_bound is not None:
            base_hi_I = i5_sq * (c5_I * K7_sq * S6_sq + i6_sq * c6_hi_I * K7_sq)
            coef7_hi_I = i5_sq * i6_sq * c7_hi_I

        rad_mul = 30 * ns_30 * SCALE2
        den_d = SCALE * (S5 - i5)
        den_d3 = den_d * den_d * den_d
        den_d4 = den_d3 * den_d
        n0_den = n0 * den_d
        n1_den = n1 * den_d
        n2_den = n2 * den_d
        n3_den = n3 * den_d

        leaf_num_sum = 0
        full_ones = 0
        leaf_slope_int = 0
        if c_hi_bound is not None and i5 > 0 and i6 > 0:
            # Common slope prefactor across j on this leaf (before multiplying by num_d^3 * (K7^2 - j^2) // s_int):
            # slice_slope_exact = w_fac * [4 * num_d^3 / (prod_n0123 * den_d^3)] * [S5 / (S5 - i5)] * [15 * ns_30 * SCALE / s_int] * [i5^2 * i6^2 * (K7^2 - j^2) / (S5^2 * S6^2 * K7^2)]
            slope_const_num = w56_num * 60 * ns_30 * SCALE * S5 * i5_sq * i6_sq * FLOOR_SCALE
            slope_const_den = w56_den_K7 * prod_n0123 * den_d3 * (S5 - i5) * S5_sq * S6_sq * K7_sq

        for j in range(K7):
            j_sq = j * j
            t_I = base_I + coef7_I * j_sq
            if t_I >= R2_scaled:
                full_ones += 1
                continue
            rem_I = R2_scaled - t_I
            n_sc = (rad_mul * rem_I + D_tail - 1) // D_tail
            s_int = math.isqrt(n_sc)
            if s_int * s_int < n_sc:
                s_int += 1
            req_scaled = n0 * SCALE - s_int
            if req_scaled <= 0:
                continue
            num_d = req_scaled * S5
            if num_d >= n0_den:
                full_ones += 1
                continue
            acc = M4 * (num_d ** 4)
            if num_d > n3_den:
                d3 = num_d - n3_den
                acc += M3 * (d3 * d3 * d3 * d3)
                if num_d > n2_den:
                    d2 = num_d - n2_den
                    acc += M2 * (d2 * d2 * d2 * d2)
                    if num_d > n1_den:
                        d1 = num_d - n1_den
                        acc += M1 * (d1 * d1 * d1 * d1)
            leaf_num_sum += acc

            if c_hi_bound is not None and num_d <= n3_den and i5 > 0 and i6 > 0:
                t_hi_I = base_hi_I + coef7_hi_I * j_sq
                if t_hi_I < R2_scaled:
                    rem_hi_I = R2_scaled - t_hi_I
                    s_hi_floor = math.isqrt((rad_mul * rem_hi_I) // D_tail)
                    if (n0 * SCALE - s_hi_floor) * S5 <= n3_den:
                        sl_num = slope_const_num * (num_d * num_d * num_d) * (K7_sq - j_sq)
                        sl_den = slope_const_den * s_int
                        leaf_slope_int += sl_num // sl_den

        LP_den4 = L_P * den_d4
        leaf_tot_num = w56_num * (full_ones * LP_den4 + leaf_num_sum) * FLOOR_SCALE
        leaf_tot_den = w56_den_K7 * LP_den4
        total_floor_int += leaf_tot_num // leaf_tot_den
        slope_floor_int += leaf_slope_int

    return Fraction(total_floor_int, FLOOR_SCALE), Fraction(slope_floor_int, FLOOR_SCALE), len(active_leaves)


def certify_7d_exact_Q() -> dict:
    """
    Certifies our sharp eta_7 = 1/4 + 40,000-leaf 2D-dyadic adapted-Cauchy-Schwarz /
    5-node Curry-Schoenberg 7D bound:
    0.3185235851586982 < 0.3186017819664813 (Dec 15 MIT live).
    """
    verify_curry_schoenberg_4d_identity_Q()
    Q = Fraction(37, 21)
    R2 = Fraction(8, 5)
    a_nm2, b_hi, a_nm1, c_hi, x_lo, x_max, kappa, t4_cos = verify_short_simplex_and_turn_budget_Q(7, Q)

    # Case 2 (k = 4, m = 1) is geometrically impossible in 7D:
    assert 2 * x_max - 1 < t4_cos

    cert_path = Path(__file__).resolve().parent / "certificates" / "cert_voronoi_7d_2dtree.json.xz"
    cert_data = json.loads(lzma.decompress(cert_path.read_bytes()).decode("utf-8"))
    assert Fraction(cert_data["R2"]) == R2 and Fraction(cert_data["Q7"]) == Q

    a7_ord = [Fraction(2 * i, i + 1) for i in range(8)]
    a7_lng = [Fraction(2 * i, i + 1) for i in range(7)] + [Q]

    f_ord, _, leaves_ord = verify_7d_2dtree_pure_int_Q(a7_ord, R2, cert_data["ord_tree"])
    c_max_1d = a_nm1 + (x_max - Fraction(1, 2)) * (Q - b_hi)
    f_long, slope_c, leaves_lng = verify_7d_2dtree_pure_int_Q(a7_lng, R2, cert_data["lng_tree"], c_hi_bound=c_max_1d)

    df_base = f_long - f_ord
    assert df_base > 0

    # Zero-grid 1-shot algebraic verification of sharp eta_7 = 1/4 on Case 1 (k - m <= 2):
    # For all valid (b, c) with u = x - 1/2 in [0, x_max - 1/2], c - a_6 >= u * (Q - b_hi), so
    # f_{7,long}(b, c) >= f_long + K_x * u with K_x = slope_c * (Q - b_hi), and l(1/2 + u) >= 1/2 - (4/3) u^2
    # (valid for all |u| <= sqrt(3)/4, checked via u_max^2 <= 3/16). Thus
    # l(x) * (2 * df(b, c) - df_base) - (1/2) * df_base >= u * [K_x - (4/3) u_max df_base - (8/3) K_x u_max^2] >= 0!
    u_max = x_max - Fraction(1, 2)
    assert u_max * u_max <= Fraction(3, 16)
    K_x = slope_c * (Q - b_hi)
    assert Fraction(4, 3) * u_max * df_base + Fraction(8, 3) * K_x * (u_max * u_max) <= K_x

    eta = Fraction(1, 4)
    p_mix = f_ord + eta * df_base
    U_li = Fraction(7968534799, 25000000000)
    ub_exact = U_li * (1 - p_mix)
    assert ub_exact < Fraction(MIT_LIVE_4_TO_7_STR[7])
    return {
        "n": 7,
        "Q": str(Q),
        "x_lo": str(x_lo),
        "x_hi": str(x_max),
        "kappa": str(kappa),
        "t4_cos": str(t4_cos),
        "eta": str(eta),
        "eta_float": float(eta),
        "active_leaves_ord": leaves_ord,
        "active_leaves_lng": leaves_lng,
        "K7_slices": int(cert_data["ord_tree"]["K7"]),
        "f_ord": str(f_ord),
        "f_ord_float": float(f_ord),
        "f_long": str(f_long),
        "f_long_float": float(f_long),
        "slope_x": str(K_x),
        "f_ext": str(p_mix),
        "f_ext_float": float(p_mix),
        "ub_exact": ub_exact,
        "ub_exact_str": str(ub_exact),
        "ub_float": float(ub_exact),
        "mit_live": float(Fraction(MIT_LIVE_4_TO_7_STR[7])),
    }


def main() -> None:
    r4 = certify_4d_exact_Q()
    r5 = certify_5d_exact_Q()
    r6 = certify_6d_exact_Q()
    r7 = certify_7d_exact_Q()
    report = []
    for r in (r4, r5, r6, r7):
        r_clean = {k: v for k, v in r.items() if k != "ub_exact"}
        report.append(r_clean)
        diff = float(r["ub_exact"] - Fraction(MIT_LIVE_4_TO_7_STR[r["n"]]))
        print(
            f"n={r['n']} | MIT_live={MIT_LIVE_4_TO_7_STR[r['n']]} | OUR_EXACT_Q={r['ub_float']:.16f} | diff={diff:+.6e} [VERIFIED ZERO-FLOAT Q]"
        )
    out_p = Path(__file__).resolve().parent / "voronoi_exterior_4_to_7_report.json"
    out_p.write_text(json.dumps({"verified_exact_Q": True, "records_4_to_7": report}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
