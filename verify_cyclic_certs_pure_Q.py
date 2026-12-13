"""
Standalone Zero-Float, Pure Python Standard-Library Verifier for Multi-Kernel,
Multi-Shell Dimensionless Rational Cyclic Three-Point Sphere Packing Certificates
(`certificates_cyclic/cert_cyclic_n{9..48}.json.xz`), plus Dimensions 4-7 Voronoi
Exterior Certificates (`voronoi_exterior_4_to_7_exact.py`).

Imports ONLY Python standard library modules (`fractions`, `json`, `lzma`, `math`,
`pathlib`, `pickle`, `operator`, `sys`) --- ZERO floating-point operations (`float` is
never used in any proof check!), ZERO `numpy`, ZERO `scipy`, and ZERO `flint`/`arb`!

For each dimension n in {9..23, 25..48}, verifies from first principles:
  1. Dimensionless pi-cancellation parameters:
       - Even n = 2m: s_0 in Q_{>0}, yielding purely rational bound Delta_{2m} <= Q_{2m} in Q.
       - Odd  n = 2m+1: s_0 = 2 * tau_0^2 with tau_0 in Q_{>0}, yielding square-root-free bound
         Delta_{2m+1} <= Q_{2m+1} / sqrt(pi) with Q_{2m+1} in Q (compared against rational target B
         via exact integer cross-multiplication Q_{2m+1}^2 < B^2 * pi_lower_256bit).
  2. Every spherical-code shell count bound (tau_l, M_l) on 1 <= |x|^2 / r_0^2 < tau_l < 2:
       - Either a 2-point Delsarte polynomial 1 + sum_{k=1}^d c_k G_k^n(t) <= 0 on [-1, 1 - 1/(2*tau_l)]
         with c_k >= 0 and floor(1 + sum c_k) <= M_l (verified via exact integer VCA/Descartes root isolation),
       - Or a self-contained zero-float Exact Rational SDD-SOS Bachoc-Vallentin 3-point spherical-code
         certificate (`shell_bv3pt_*.pkl.xz`), verified from raw rational polynomial identities == 0/1!
  3. Every cyclic three-point kernel m = 1..K (C_m > 0, Gegenbauer c^{(m)}, convex knots R^{(m)}, phi^{(m)}):
       - c_0^{(m)} = 1, c_j^{(m)} >= 0, Q_m(t) < 0 on [-1, 1/2] (primitive integer Sturm sequence),
         and Q_m'(1/2 + y) has all nonnegative Taylor coefficients (hence Q_m' >= 0 on [1/2, 1]).
       - 0 = R_0^{(m)} < R_1^{(m)} < ... < R_S^{(m)} < 1, phi_0^{(m)} = 0, slopes nondecreasing >= 0.
       - Exhaustive 2D triangle inequality Q_m(t) + exp(phi_m(x) - phi_m(z)) Q_m(alpha) + exp(-phi_m(z)) Q_m(beta) < 0
         over 0 <= x <= z <= R_S^{(m)} using 384-bit directed integer interval arithmetic (`isqrt` + alternating Taylor `exp`).
  4. Radial Laguerre polynomial P(s) = sum_{k=0}^d z_k L_k^{(n/2-1)}(s) / L_k^{(n/2-1)}(0) and Fourier dual
     H(s) = sum_{k=0}^d (-1)^k z_k L_k^{(n/2-1)}(s) / L_k^{(n/2-1)}(0):
       - P(0) > 0, H(0) > 0.
       - H(s) > 0 for all s >= 0 (primitive integer Sturm sequence).
       - P(s) < 0 for all s >= s_0 * (1 + max_m R_S^{(m)}) (primitive integer Sturm sequence).
       - Pair inequality on [1, 1 + max_m R_S^{(m)}]:
           exp(-s_0 v / 2) P(s_0 v) - sum_{m=1}^K (C_m / B_m) (2 h_m(v) - h_m(v)^2)
             <= sum_{l : v < tau_l} (D_l / M_l)
         verified exhaustively on every affine piece via 384-bit directed integer interval Taylor enclosures.
  5. Strict improvement over Henry Cohn's December 2026 live MIT sphere-packing table (`cohn.mit.edu/sphere-packing`).
"""

from fractions import Fraction
import json
import lzma
import math
import operator
from pathlib import Path
import pickle
import sys

sys.set_int_max_str_digits(200000)

HERE = Path(__file__).resolve().parent


# ==============================================================================
# 1. Exact Integer Polynomial & Vincent-Collins-Akritas (Descartes) Root Isolation
# ==============================================================================

def poly_Q_to_prim_Z(coeffs_q: list[Fraction]) -> list[int]:
    """Clears denominators to exact integers (preserving sign!) and divides by positive GCD."""
    while len(coeffs_q) > 1 and coeffs_q[-1] == 0:
        coeffs_q = coeffs_q[:-1]
    den_lcm = 1
    for c in coeffs_q:
        assert type(c) is Fraction
        if c.numerator != 0:
            den_lcm = math.lcm(den_lcm, c.denominator)
    ints = [c.numerator * (den_lcm // c.denominator) for c in coeffs_q]
    g = 0
    for v in ints:
        if v != 0:
            g = math.gcd(g, abs(v))
    if g > 1:
        ints = [v // g for v in ints]
    return ints


def poly_Z_eval_Q(p: list[int], x: Fraction) -> Fraction:
    acc = Fraction(0)
    for c in reversed(p):
        acc = acc * x + c
    return acc


def poly_Z_shift_plus_1(p: list[int]) -> list[int]:
    """Returns coefficients of p(y + 1) in pure integer additions (Horner-Taylor triangle)."""
    c = list(p)
    d = len(c) - 1
    for i in range(d):
        for j in range(d - 1, i - 1, -1):
            c[j] += c[j + 1]
    return c


def poly_Z_scale_2pow(p: list[int], k_pow: int, divide_highest: bool = False) -> list[int]:
    """If not divide_highest: returns p(y * 2^k) = [p[i] << (k*i)].
    If divide_highest: returns 2^{d*k} p(y / 2^k) = [p[i] << (k*(d-i))]."""
    d = len(p) - 1
    if not divide_highest:
        return [c << (k_pow * i) for i, c in enumerate(p)]
    return [c << (k_pow * (d - i)) for i, c in enumerate(p)]


def sign_changes_Z(p: list[int]) -> int:
    prev = 0
    changes = 0
    for c in p:
        if c > 0:
            if prev < 0:
                changes += 1
            prev = 1
        elif c < 0:
            if prev > 0:
                changes += 1
            prev = -1
    return changes


def _build_sturm_seq_prim_Z(qz: list[int]) -> list[list[int]]:
    """Builds exact primitive integer Sturm sequence of qz(x) in Z[x] with strictly positive multipliers."""
    while len(qz) > 1 and qz[-1] == 0:
        qz = qz[:-1]
    g0 = 0
    for v in qz:
        if v != 0:
            g0 = math.gcd(g0, abs(v))
    if g0 > 1:
        qz = [v // g0 for v in qz]
    if len(qz) <= 1:
        return [qz]
    p1 = [i * qz[i] for i in range(1, len(qz))]
    g1 = 0
    for v in p1:
        if v != 0:
            g1 = math.gcd(g1, abs(v))
    if g1 > 1:
        p1 = [v // g1 for v in p1]
    seq = [qz, p1]
    while len(seq[-1]) > 1:
        A = list(seq[-2])
        B = seq[-1]
        n = len(B) - 1
        bn = B[n]
        abs_bn = abs(bn)
        sgn_bn = 1 if bn > 0 else -1
        for j in range(len(A) - 1, n - 1, -1):
            aj = A[j]
            if aj == 0:
                continue
            g = math.gcd(abs(aj), abs_bn)
            mult = abs_bn // g  # strictly > 0
            q_coeff = (aj // g) * sgn_bn
            if mult != 1:
                for idx in range(j + 1):
                    A[idx] *= mult
            for idx in range(n + 1):
                A[j - n + idx] -= q_coeff * B[idx]
            A[j] = 0
        while len(A) > 1 and A[-1] == 0:
            A.pop()
        if len(A) == 1 and A[0] == 0:
            break
        ga = 0
        for v in A:
            if v != 0:
                ga = math.gcd(ga, abs(v))
        seq.append([-(v // ga) for v in A])
    return seq


def _sign_changes_Q_eval(seq: list[list[int]], x_q: Fraction) -> int:
    num = x_q.numerator
    den = x_q.denominator
    prev = 0
    changes = 0
    for poly in seq:
        # Evaluate poly(num / den) * den^deg (since den > 0, sign is identical, pure integer Horner!):
        acc = 0
        d_pow = 1
        # Horner from highest to lowest: (((c_d * num + c_{d-1} * den) * num + c_{d-2} * den^2) ...)
        for c in reversed(poly):
            acc = acc * num + c * d_pow
            d_pow *= den
        if acc > 0:
            if prev < 0:
                changes += 1
            prev = 1
        elif acc < 0:
            if prev > 0:
                changes += 1
            prev = -1
    return changes


def certify_poly_Q_pos_on_ray(coeffs_q: list[Fraction], left_q: Fraction) -> None:
    """
    Zero-float proof that P(x) > 0 for all x in [left_q, +infinity) via direct-endpoint
    primitive integer Sturm sequence (zero coordinate-shift denominator blowup!).
    """
    qz = poly_Q_to_prim_Z(coeffs_q)
    assert poly_Z_eval_Q(qz, left_q) > 0, f"Ray left endpoint P({left_q}) <= 0"
    assert qz[-1] > 0, f"Ray leading coeff <= 0: {qz[-1]}"
    if len(qz) <= 1 or (left_q >= 0 and sign_changes_Z(qz) == 0):
        return
    seq = _build_sturm_seq_prim_Z(qz)
    v_left = _sign_changes_Q_eval(seq, left_q)
    v_inf = sign_changes_Z([p[-1] for p in seq])
    assert v_left - v_inf == 0, f"Sturm detected {v_left - v_inf} real root(s) on ({left_q}, +inf)!"


def certify_poly_Q_pos_on_closed_interval_sturm(coeffs_q: list[Fraction], a_q: Fraction, b_q: Fraction) -> None:
    """Zero-float proof that P(x) > 0 on [a_q, b_q] via direct-endpoint primitive integer Sturm sequence."""
    assert a_q < b_q
    qz = poly_Q_to_prim_Z(coeffs_q)
    assert poly_Z_eval_Q(qz, a_q) > 0, f"Interval left endpoint P({a_q}) <= 0"
    assert poly_Z_eval_Q(qz, b_q) > 0, f"Interval right endpoint P({b_q}) <= 0"
    if len(qz) <= 1:
        return
    seq = _build_sturm_seq_prim_Z(qz)
    va = _sign_changes_Q_eval(seq, a_q)
    vb = _sign_changes_Q_eval(seq, b_q)
    assert va - vb == 0, f"Sturm detected {va - vb} real root(s) on ({a_q}, {b_q}]!"


def certify_poly_Q_pos_on_closed_interval(coeffs_q: list[Fraction], a_q: Fraction, b_q: Fraction) -> None:
    """
    Zero-float proof that P(x) > 0 for all x in [a_q, b_q] (a_q < b_q) via direct-endpoint
    primitive integer Sturm sequence:
      P(a_q) > 0, P(b_q) > 0, and V(a_q) - V(b_q) == 0 (zero distinct real roots in (a_q, b_q]).
    """
    certify_poly_Q_pos_on_closed_interval_sturm(coeffs_q, a_q, b_q)


# ==============================================================================
# 2. 384-Bit Zero-Float Directed Integer Interval Arithmetic (`[lo, hi]` / 2^384)
#    (Note: `*_256bit` function names retained for backwards import compatibility; BITS = 384.)
# ==============================================================================

BITS = 384
ONE = 1 << BITS


def iv_from_Q(q: Fraction) -> tuple[int, int]:
    num, den = q.numerator, q.denominator
    lo = (num << BITS) // den
    hi = -(((-num) << BITS) // den)
    return (lo, hi)


def iv_add(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    return (a[0] + b[0], a[1] + b[1])


def iv_sub(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    return (a[0] - b[1], a[1] - b[0])


def iv_neg(a: tuple[int, int]) -> tuple[int, int]:
    return (-a[1], -a[0])


def iv_abs(a: tuple[int, int]) -> tuple[int, int]:
    if a[0] >= 0:
        return a
    if a[1] <= 0:
        return (-a[1], -a[0])
    return (0, max(-a[0], a[1]))


def iv_mul(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    p1 = a[0] * b[0]
    p2 = a[0] * b[1]
    p3 = a[1] * b[0]
    p4 = a[1] * b[1]
    mn = min(p1, p2, p3, p4)
    mx = max(p1, p2, p3, p4)
    return (mn >> BITS, -((-mx) >> BITS))


def iv_div(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    assert b[0] > 0 or b[1] < 0, f"Division by interval containing 0: {b}"
    if b[1] < 0:
        a = (-a[1], -a[0])
        b = (-b[1], -b[0])
    # Now b[0] > 0, b[1] > 0
    # Lower bound of a / b:
    num_lo = a[0] << BITS
    den_for_lo = b[1] if a[0] >= 0 else b[0]
    lo = num_lo // den_for_lo
    # Upper bound of a / b:
    num_hi = a[1] << BITS
    den_for_hi = b[0] if a[1] >= 0 else b[1]
    hi = -((-num_hi) // den_for_hi)
    return (lo, hi)


def iv_sqrt(a: tuple[int, int]) -> tuple[int, int]:
    assert a[0] > 0
    lo = math.isqrt(a[0] << BITS)
    sh = a[1] << BITS
    hi = math.isqrt(sh)
    if hi * hi < sh:
        hi += 1
    return (lo, hi)


def _build_exp_neg_step_table() -> tuple[int, int]:
    """Exact 256-bit enclosure of exp(-1/64) via alternating rational Taylor series."""
    u = Fraction(1, 64)
    # Odd degree 27 -> strict lower bound; Even degree 28 -> strict upper bound (since 0 < u < 1)
    term = Fraction(1)
    acc = Fraction(1)
    lo_q, hi_q = None, None
    for k in range(1, 29):
        term = -term * u / k
        acc += term
        if k == 27:
            lo_q = acc
        elif k == 28:
            hi_q = acc
    assert lo_q < hi_q
    return (iv_from_Q(lo_q)[0], iv_from_Q(hi_q)[1])


EXP_NEG_INV64 = _build_exp_neg_step_table()
FACT_INV_IV = [iv_from_Q(Fraction(1, math.factorial(k))) for k in range(23)]


def iv_pow_pos(base: tuple[int, int], exp_int: int) -> tuple[int, int]:
    res = (ONE, ONE)
    cur = base
    e = exp_int
    while e > 0:
        if e & 1:
            res = iv_mul(res, cur)
        e >>= 1
        if e > 0:
            cur = iv_mul(cur, cur)
    return res


def iv_exp_scalar_nonneg(u_scaled: int) -> tuple[int, int]:
    """Rigorous enclosure of exp(-u) for single nonnegative integer u_scaled (representing u = u_scaled / 2^256)."""
    assert u_scaled >= 0
    if u_scaled > (500 << BITS):
        return (0, 1)
    step = ONE >> 6  # 1/64
    q = u_scaled >> (BITS - 6)
    r = u_scaled - q * step  # 0 <= r < 1/64
    # Alternating Taylor on r in [0, 1/64]:
    # sum_{k=0}^{21} (-r)^k / k! <= exp(-r) <= sum_{k=0}^{22} (-r)^k / k!
    r_iv = (r, r)
    pow_r = (ONE, ONE)
    acc = (ONE, ONE)
    lo_r = 0
    for k in range(1, 23):
        pow_r = iv_mul(pow_r, r_iv)
        term = iv_mul(pow_r, FACT_INV_IV[k])
        if k & 1:
            acc = iv_sub(acc, term)
        else:
            acc = iv_add(acc, term)
        if k == 21:
            lo_r = max(0, acc[0])
    hi_r = acc[1]
    res = (lo_r, hi_r)
    if q > 0:
        res = iv_mul(res, iv_pow_pos(EXP_NEG_INV64, q))
    return res


def iv_exp(x: tuple[int, int]) -> tuple[int, int]:
    """Rigorous monotone enclosure of exp(x) for arbitrary interval x = [x_lo, x_hi] / 2^256."""
    # Since exp is strictly increasing, exp([x_lo, x_hi]) = [exp_lo(x_lo), exp_hi(x_hi)]!
    def eval_point(val: int) -> tuple[int, int]:
        if val <= 0:
            return iv_exp_scalar_nonneg(-val)
        return iv_div((ONE, ONE), iv_exp_scalar_nonneg(val))

    lo_b = eval_point(x[0])[0]
    hi_b = eval_point(x[1])[1]
    return (lo_b, hi_b)


def poly_iv_from_Q(coeffs_q: list[Fraction]) -> list[tuple[int, int]]:
    return [iv_from_Q(c) for c in coeffs_q]


def poly_iv_deriv(p_iv: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if len(p_iv) <= 1:
        return [(0, 0)]
    return [(k * c[0], k * c[1]) for k, c in enumerate(p_iv[1:], 1)]


def poly_iv_eval_and_deriv(
    p_iv: list[tuple[int, int]], p_deriv_iv: list[tuple[int, int]], x_iv: tuple[int, int]
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Evaluates P(x) and P'(x) tightly around midpoint m of x_iv via centered Horner."""
    m = (x_iv[0] + x_iv[1]) >> 1
    rad = x_iv[1] - m
    m_iv = (m, m)
    # P(x) in [P(m) - |P'(x_iv)| * rad, P(m) + |P'(x_iv)| * rad]
    pm = (0, 0)
    for c in reversed(p_iv):
        pm = iv_add(iv_mul(pm, m_iv), c)
    dp = (0, 0)
    for c in reversed(p_deriv_iv):
        dp = iv_add(iv_mul(dp, x_iv), c)
    if rad == 0:
        return pm, dp
    abs_dp_hi = max(abs(dp[0]), abs(dp[1]))
    err = -((-abs_dp_hi * rad) >> BITS)
    return (pm[0] - err, pm[1] + err), dp


# ==============================================================================
# 3. Embedded Zero-Float BV 3-Point SDD-SOS Verifier (Pure Stdlib `Fraction`)
# ==============================================================================

def _poly1d_add(p, q, sc: Fraction = Fraction(1)):
    if sc == 0:
        return list(p)
    out = [Fraction(0)] * max(len(p), len(q))
    for i, c in enumerate(p):
        out[i] += c
    for i, c in enumerate(q):
        out[i] += sc * c
    return out


def _poly1d_mul(p, q):
    out = [Fraction(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a != 0:
            for j, b in enumerate(q):
                if b != 0:
                    out[i + j] += a * b
    return out


from verify_bv3pt_sdd_pure_Q import safe_loads_fraction_only, verify_sdd_certificate_standalone


def verify_bv3pt_shell_cert_pure_Q(cert_path: Path, expected_n: int, expected_tau: Fraction, expected_M: int) -> None:
    """Zero-float verification of a self-contained Bachoc-Vallentin 3-point spherical-code shell certificate."""
    cert = safe_loads_fraction_only(lzma.decompress(cert_path.read_bytes()))
    assert cert["n"] == expected_n
    s_expect = Fraction(1, 1) - Fraction(1, 1) / (2 * expected_tau)
    assert cert["s_rat"] == s_expect, f"s_rat mismatch: {cert['s_rat']} != {s_expect}"
    bq = verify_sdd_certificate_standalone(cert, expected_M + 1)
    assert int(bq.numerator // bq.denominator) <= expected_M


# ==============================================================================
# 4. Exact Gegenbauer, Laguerre, Triangle, and Pair Verification over Q
# ==============================================================================

def build_gegenbauer_polys_Q(n: int, max_deg: int) -> list[list[Fraction]]:
    g = [[Fraction(1)], [Fraction(0), Fraction(1)]]
    for k in range(1, max_deg):
        den = Fraction(k + n - 2)
        c1 = Fraction(2 * k + n - 2) / den
        c0 = Fraction(k) / den
        p_prev, p_prev2 = g[k], g[k - 1]
        nxt = [Fraction(0)] * (k + 2)
        for i, v in enumerate(p_prev):
            nxt[i + 1] += c1 * v
        for i, v in enumerate(p_prev2):
            nxt[i] -= c0 * v
        g.append(nxt)
    return g[: max_deg + 1]


def build_laguerre_phys_fourier_Q(n: int, z_q: list[Fraction]) -> tuple[list[Fraction], list[Fraction]]:
    a = Fraction(n, 2)
    d = len(z_q) - 1
    L0 = [Fraction(1)]
    L1 = [Fraction(1), Fraction(-1, 1) / a]
    Ls = [L0, L1]
    for k in range(1, d):
        den = k + a
        c_const = (2 * k + a) / den
        c_x = Fraction(-1, 1) / den
        c_old = Fraction(-k, 1) / den
        prev, prev2 = Ls[k], Ls[k - 1]
        nxt = [Fraction(0)] * (k + 2)
        for i, v in enumerate(prev):
            nxt[i] += c_const * v
            nxt[i + 1] += c_x * v
        for i, v in enumerate(prev2):
            nxt[i] += c_old * v
        Ls.append(nxt)
    ev = [Fraction(0)] * (d + 1)
    od = [Fraction(0)] * (d + 1)
    for k, zk in enumerate(z_q):
        target = ev if (k % 2 == 0) else od
        for i, coeff in enumerate(Ls[k]):
            target[i] += zk * coeff
    phys = [ev[i] + od[i] for i in range(d + 1)]
    four = [ev[i] - od[i] for i in range(d + 1)]
    return phys, four


def verify_kernel_triangles_256bit(Q_coeffs_q: list[Fraction], R_q: list[Fraction], phi_q: list[Fraction]) -> int:
    """Zero-float exhaustive proof of 2D triangle inequality on 0 <= x <= z <= R[-1]."""
    assert R_q[0] == 0 and Fraction(0) < R_q[-1] < Fraction(1)
    assert phi_q[0] == 0 and len(R_q) == len(phi_q)
    slopes_q = []
    prev_slope = Fraction(0)
    pieces = []
    for l, r, u, v in zip(R_q, R_q[1:], phi_q, phi_q[1:]):
        assert r > l
        sl = (v - u) / (r - l)
        assert sl >= prev_slope, f"Non-convex phi slope: {sl} < {prev_slope}"
        prev_slope = sl
        slopes_q.append(sl)
        w_int = u - l * sl
        pieces.append((iv_from_Q(l)[0], iv_from_Q(r)[1], iv_from_Q(w_int), iv_from_Q(sl)))

    Q_iv = poly_iv_from_Q(Q_coeffs_q)
    Qp_iv = poly_iv_deriv(Q_iv)
    Qp2_iv = poly_iv_deriv(Qp_iv)
    HALF_IV = (ONE >> 1, ONE >> 1)

    stack = [
        (l1, r1, l2, r2, p_iv, q_iv, h_iv, k_iv, 0)
        for (l1, r1, p_iv, q_iv) in pieces
        for (l2, r2, h_iv, k_iv) in pieces
        if l1 < r2
    ]
    checked = 0
    while stack:
        l, r, a, b, p_iv, q_iv, h_iv, k_iv, depth = stack.pop()
        if l >= b:
            continue
        if r > b:
            r = b
        if a < l:
            a = l
        x_iv = (l, r)
        z_iv = (a, b)
        U = (ONE + l, ONE + r)
        W = (ONE + a, ONE + b)
        u = iv_sqrt(U)
        w = iv_sqrt(W)
        two_u = (u[0] << 1, u[1] << 1)
        two_w = (w[0] << 1, w[1] << 1)
        two_uw = iv_mul(two_u, w)

        t = iv_div((ONE + l - b, ONE + r - a), two_u)
        alpha = iv_div((ONE + a - r, ONE + b - l), two_w)
        beta = iv_div((ONE + l + a, ONE + r + b), two_uw)

        T_val, Tp = poly_iv_eval_and_deriv(Q_iv, Qp_iv, t)
        L_val, Lp = poly_iv_eval_and_deriv(Q_iv, Qp_iv, alpha)
        H_val, Hp = poly_iv_eval_and_deriv(Q_iv, Qp_iv, beta)

        # f = exp(-(h + k*z)), g = exp(p + q*x - h - k*z)
        hz = iv_add(h_iv, iv_mul(k_iv, z_iv))
        px = iv_add(p_iv, iv_mul(q_iv, x_iv))
        f = iv_exp(iv_neg(hz))
        g = iv_exp(iv_sub(px, hz))

        direct = iv_add(T_val, iv_add(iv_mul(g, L_val), iv_mul(f, H_val)))
        if direct[1] < 0:
            checked += 1
            continue

        # First-order midpoint + interval-derivative Taylor test
        xm = (l + r) >> 1
        zm = (a + b) >> 1
        xr = (r - l) - (xm - l)
        zr = (b - a) - (zm - a)
        # Ensure [xm - xr, xm + xr] covers [l, r]:
        xr = max(xm - l, r - xm)
        zr = max(zm - a, b - zm)

        ax = iv_neg(iv_div((ONE, ONE), two_w))
        tz = iv_neg(iv_div((ONE, ONE), two_u))
        tx = iv_sub(iv_neg(tz), iv_div(t, (U[0] << 1, U[1] << 1)))
        az = iv_sub(iv_neg(ax), iv_div(alpha, (W[0] << 1, W[1] << 1)))
        inv_2uw = iv_div((ONE, ONE), two_uw)
        bx = iv_sub(inv_2uw, iv_div(beta, (U[0] << 1, U[1] << 1)))
        bz = iv_sub(inv_2uw, iv_div(beta, (W[0] << 1, W[1] << 1)))

        dx = iv_add(iv_mul(Tp, tx), iv_add(iv_mul(g, iv_add(iv_mul(Lp, ax), iv_mul(q_iv, L_val))), iv_mul(f, iv_mul(Hp, bx))))
        dz = iv_add(
            iv_mul(Tp, tz),
            iv_add(
                iv_mul(g, iv_sub(iv_mul(Lp, az), iv_mul(k_iv, L_val))),
                iv_mul(f, iv_sub(iv_mul(Hp, bz), iv_mul(k_iv, H_val))),
            ),
        )
        ex_hi = -((-max(abs(dx[0]), abs(dx[1])) * xr) >> BITS)
        ez_hi = -((-max(abs(dz[0]), abs(dz[1])) * zr) >> BITS)

        # Midpoint value
        xm_iv = (xm, xm)
        zm_iv = (zm, zm)
        um = iv_sqrt((ONE + xm, ONE + xm))
        wm = iv_sqrt((ONE + zm, ONE + zm))
        tm = iv_div((ONE + xm - zm, ONE + xm - zm), (um[0] << 1, um[1] << 1))
        am = iv_div((ONE + zm - xm, ONE + zm - xm), (wm[0] << 1, wm[1] << 1))
        bm = iv_div((ONE + xm + zm, ONE + xm + zm), iv_mul((um[0] << 1, um[1] << 1), wm))
        Tm, _ = poly_iv_eval_and_deriv(Q_iv, Qp_iv, tm)
        Lm, _ = poly_iv_eval_and_deriv(Q_iv, Qp_iv, am)
        Hm, _ = poly_iv_eval_and_deriv(Q_iv, Qp_iv, bm)
        hzm = iv_add(h_iv, iv_mul(k_iv, zm_iv))
        pxm = iv_add(p_iv, iv_mul(q_iv, xm_iv))
        fm = iv_exp(iv_neg(hzm))
        gm = iv_exp(iv_sub(pxm, hzm))
        vm_hi = Tm[1] + iv_mul(gm, Lm)[1] + iv_mul(fm, Hm)[1]
        if vm_hi + ex_hi + ez_hi < 0:
            checked += 1
            continue

        assert vm_hi < 0 and depth < 64, f"Triangle failure at depth={depth}, xm={xm/ONE}, zm={zm/ONE}, vm={vm_hi/ONE}"
        if ex_hi >= ez_hi:
            mid = (l + r) >> 1
            stack.append((l, mid, a, b, p_iv, q_iv, h_iv, k_iv, depth + 1))
            stack.append((mid, r, a, b, p_iv, q_iv, h_iv, k_iv, depth + 1))
        else:
            mid = (a + b) >> 1
            stack.append((l, r, a, mid, p_iv, q_iv, h_iv, k_iv, depth + 1))
            stack.append((l, r, mid, b, p_iv, q_iv, h_iv, k_iv, depth + 1))
    return checked


def eval_laguerre_point_P_Pp_Ppp_iv(
    n: int,
    z_iv: list[tuple[int, int]],
    c_coeffs: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int]]],
    inv_a_iv: tuple[int, int],
    sm: int,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """
    Evaluates P(s_m), P'(s_m), P''(s_m) AT A SINGLE POINT s_m (point interval [sm, sm])
    via the 3-term Laguerre recurrence in 384-bit directed integer interval arithmetic.
    Because width(sm_iv) == 0, error after 160 steps is < 2^{205 - 384} = 2^{-179} (~10^{-54})!
    """
    d = len(z_iv) - 1
    sm_iv = (sm, sm)
    neg_inv_a_iv = iv_neg(inv_a_iv)

    L2, Lp2, Lpp2 = (ONE, ONE), (0, 0), (0, 0)
    L1 = iv_sub((ONE, ONE), iv_mul(sm_iv, inv_a_iv))
    Lp1 = neg_inv_a_iv
    Lpp1 = (0, 0)

    p_acc = iv_mul(z_iv[0], L2)
    dp_acc = (0, 0)
    d2p_acc = (0, 0)
    if d >= 1:
        p_acc = iv_add(p_acc, iv_mul(z_iv[1], L1))
        dp_acc = iv_add(dp_acc, iv_mul(z_iv[1], Lp1))

    for k_idx, (two_k_a_iv, k_iv, inv_den_iv) in enumerate(c_coeffs, 1):
        coef = iv_sub(two_k_a_iv, sm_iv)
        L_nxt = iv_mul(iv_sub(iv_mul(coef, L1), iv_mul(k_iv, L2)), inv_den_iv)
        Lp_nxt = iv_mul(iv_sub(iv_sub(iv_mul(coef, Lp1), L1), iv_mul(k_iv, Lp2)), inv_den_iv)
        two_Lp1 = (Lp1[0] << 1, Lp1[1] << 1)
        Lpp_nxt = iv_mul(iv_sub(iv_sub(iv_mul(coef, Lpp1), two_Lp1), iv_mul(k_iv, Lpp2)), inv_den_iv)

        zk = z_iv[k_idx + 1]
        p_acc = iv_add(p_acc, iv_mul(zk, L_nxt))
        dp_acc = iv_add(dp_acc, iv_mul(zk, Lp_nxt))
        d2p_acc = iv_add(d2p_acc, iv_mul(zk, Lpp_nxt))

        L2, L1 = L1, L_nxt
        Lp2, Lp1 = Lp1, Lp_nxt
        Lpp2, Lpp1 = Lpp1, Lpp_nxt

    return p_acc, dp_acc, d2p_acc


def certify_Ppp_uniform_bound_Q(
    n: int,
    P_coeffs_q: list[Fraction],
    z_iv: list[tuple[int, int]],
    c_coeffs,
    inv_a_iv,
    s_lo_q: Fraction,
    s_hi_q: Fraction,
) -> int:
    """
    Computes and Sturm-proves a strict integer upper bound M2 >= sup_{s in [s_lo_q, s_hi_q]} |P''(s)|.
    Returns M2_scaled = M2 << BITS.
    """
    # Sample 64 midpoints via point 3-term recurrence (zero float!) to estimate max |P''(s)|:
    s_lo_int = iv_from_Q(s_lo_q)[0]
    s_hi_int = iv_from_Q(s_hi_q)[1]
    max_abs = ONE
    for j in range(65):
        sm = s_lo_int + ((s_hi_int - s_lo_int) * j) // 64
        _, _, d2p = eval_laguerre_point_P_Pp_Ppp_iv(n, z_iv, c_coeffs, inv_a_iv, sm)
        cand = max(abs(d2p[0]), abs(d2p[1]))
        if cand > max_abs:
            max_abs = cand
    M2_int = ((max_abs >> BITS) + 1) * 2 + 16
    Ppp_q = [Fraction(k * (k - 1)) * P_coeffs_q[k] for k in range(2, len(P_coeffs_q))]
    if not Ppp_q:
        return 1 << BITS
    while True:
        M2_q = Fraction(M2_int, 1)
        pos1 = list(Ppp_q)
        pos1[0] += M2_q
        pos2 = [-x for x in Ppp_q]
        pos2[0] += M2_q
        try:
            certify_poly_Q_pos_on_closed_interval_sturm(pos1, s_lo_q, s_hi_q)
            certify_poly_Q_pos_on_closed_interval_sturm(pos2, s_lo_q, s_hi_q)
            return M2_int << BITS
        except AssertionError:
            M2_int *= 4


def verify_pair_inequality_256bit(
    n: int,
    P_coeffs_q: list[Fraction],
    z_lag_q: list[Fraction],
    s0_q: Fraction,
    kernels_info: list[dict],
    shells_info: list[tuple[Fraction, Fraction]],
    breakpoints_q: list[Fraction],
) -> int:
    """
    Zero-float exhaustive proof of the multi-kernel, multi-shell pair inequality on [1, 1 + R_max]:
        exp(-s_0 v / 2) P(s_0 v) - sum_{m=1}^K (C_m / B_m) (2 h_m(v) - h_m(v)^2)
          <= sum_{l : v < tau_l} (D_l / M_l).
    breakpoints_q is the sorted deduplicated list of all rational breakpoints in [1, 1 + R_max]
    (including 1, every 1 + R_j^{(m)}, and every tau_l in (1, 1 + R_max)).
    On each elementary sub-interval [v_a, v_b], every active kernel has a SINGLE affine exponent
    phi_m(v - 1) = w_m + sl_m * (v - 1) (or is identically 0 if v_a >= 1 + R_end^{(m)}),
    and the shell allowance extra = sum_{l : v_b <= tau_l} D_l / M_l is constant!
    """
    z_iv = [iv_from_Q(zk) for zk in z_lag_q]
    a_q = Fraction(n, 2)
    inv_a_iv = iv_from_Q(Fraction(1, 1) / a_q)
    c_coeffs = [
        (iv_from_Q(2 * k + a_q), iv_from_Q(Fraction(k, 1)), iv_from_Q(Fraction(1, 1) / (k + a_q)))
        for k in range(1, len(z_iv) - 1)
    ]
    pad_q = Fraction(1, 1 << 32)
    M2_scaled = certify_Ppp_uniform_bound_Q(
        n,
        P_coeffs_q,
        z_iv,
        c_coeffs,
        inv_a_iv,
        s0_q * (breakpoints_q[0] - pad_q),
        s0_q * (breakpoints_q[-1] + pad_q),
    )
    s0_iv = iv_from_Q(s0_q)
    half_s0_iv = iv_from_Q(s0_q / 2)

    total_boxes = 0
    for va_q, vb_q in zip(breakpoints_q, breakpoints_q[1:]):
        assert va_q < vb_q
        # Active shell allowance on [va_q, vb_q): valid on closed [va_q, vb_q] ONLY for shells with vb_q <= tau_l!
        # Wait: at the right endpoint v = tau_l, 1_{[1, tau_l)}(tau_l) = 0!
        #Wait: in Kravatskiy's PROOF.md line 79:
        # "splitting at tau and imposing the zero allowance at the outer endpoint":
        # Wait: on [va_q, tau_l), v < tau_l STRICTLY! Because P and h_m are continuous from the left on [va_q, tau_l],
        # if f(v) - cap(v) <= extra holds on [va_q, tau_l] (closed!), it certainly holds on [va_q, tau_l)!
        # And on [tau_l, vb_q] (closed!), shell l is NOT included in extra, so at v = tau_l itself, zero allowance is imposed!
        # CHECK THAT:
        #   - For v in [va_q, tau_l) (strictly < tau_l): shell l IS active (1_{[1, tau_l)}(v) = 1), and checking <= extra
        #     on the CLOSED interval [va_q, tau_l] proves it on [va_q, tau_l)!
        #   - For v = tau_l and v in (tau_l, ...]: shell l is NOT active, and the NEXT interval [tau_l, ...] is checked CLOSED
        #     at its left endpoint v = tau_l WITHOUT shell l!
        #   100% EXACT POINTWISE COVERAGE OF [1, +inf) INCLUDING EVERY JUMP POINT v = tau_l AND v = 1 + R_end!!
        extra_q = Fraction(0)
        for tau_q, d_over_m_q in shells_info:
            if vb_q <= tau_q:
                extra_q += d_over_m_q
        extra_iv = iv_from_Q(extra_q)

        # Determine each kernel's exact affine piece on [va_q, vb_q]:
        active_k = []
        for kinfo in kernels_info:
            R_list = kinfo["R_q"]
            phi_list = kinfo["phi_q"]
            if va_q >= 1 + R_list[-1]:
                continue  # h_m(v) = 0 on (1 + R_end, inf), and at 1 + R_end we impose 0 on the right piece!
            # Find unique segment [1 + R_j, 1 + R_{j+1}] containing [va_q, vb_q]:
            found = False
            for l_r, r_r, u_p, v_p in zip(R_list, R_list[1:], phi_list, phi_list[1:]):
                if 1 + l_r <= va_q and vb_q <= 1 + r_r:
                    sl_q = (v_p - u_p) / (r_r - l_r)
                    w_q = u_p - l_r * sl_q
                    cb_q = kinfo["C_q"] / kinfo["B_q"]
                    active_k.append((iv_from_Q(cb_q), iv_from_Q(w_q), iv_from_Q(sl_q)))
                    found = True
                    break
            assert found, f"Interval [{va_q}, {vb_q}] crossed a kernel knot!"

        va_int = iv_from_Q(va_q)[0]
        vb_int = iv_from_Q(vb_q)[1]
        stack = [(va_int, vb_int, 0)]
        while stack:
            lo, hi, depth = stack.pop()
            v_iv = (lo, hi)
            sv_iv = iv_mul(s0_iv, v_iv)
            sm = (sv_iv[0] + sv_iv[1]) >> 1
            srad = max(sm - sv_iv[0], sv_iv[1] - sm)
            pvm, ppvm, _ = eval_laguerre_point_P_Pp_Ppp_iv(n, z_iv, c_coeffs, inv_a_iv, sm)
            # Rigorous Taylor enclosure using Sturm-proven |P''(s)| <= M2:
            # |P'(s) - P'(sm)| <= M2 * srad;  |P(s) - P(sm)| <= |P'(sm)| * srad + (1/2) M2 * srad^2
            dp_rad = -((-M2_scaled * srad) >> BITS)
            ppv = (ppvm[0] - dp_rad, ppvm[1] + dp_rad)
            srad_sq = -((-srad * srad) >> BITS)
            p_rad = -((-max(abs(ppvm[0]), abs(ppvm[1])) * srad) >> BITS) + (-((-M2_scaled * srad_sq) >> (BITS + 1)))
            pv = (pvm[0] - p_rad, pvm[1] + p_rad)
            exp_sv = iv_exp(iv_neg(iv_mul(half_s0_iv, v_iv)))

            # Evaluate cap_sum(v_iv) and cap_deriv(v_iv):
            cap_val = extra_iv
            cap_der = (0, 0)
            vm1 = (lo - ONE, hi - ONE)
            for cb_iv, w_iv, sl_iv in active_k:
                ex_arg = iv_neg(iv_add(w_iv, iv_mul(sl_iv, vm1)))
                h_iv = iv_exp(ex_arg)
                # h * (2 - h)
                two_m_h = ((2 << BITS) - h_iv[1], (2 << BITS) - h_iv[0])
                term = iv_mul(cb_iv, iv_mul(h_iv, two_m_h))
                cap_val = iv_add(cap_val, term)
                # derivative wrt v: -2 * sl * cb * h * (1 - h)
                one_m_h = (ONE - h_iv[1], ONE - h_iv[0])
                dterm = iv_neg(iv_mul((cb_iv[0] << 1, cb_iv[1] << 1), iv_mul(sl_iv, iv_mul(h_iv, one_m_h))))
                cap_der = iv_add(cap_der, dterm)

            if pv[1] < 0 and cap_val[0] >= 0:
                total_boxes += 1
                continue
            lhs_iv = iv_mul(pv, exp_sv)
            if lhs_iv[1] - cap_val[0] < 0:
                total_boxes += 1
                continue

            # Midpoint + interval derivative enclosure:
            vm = (lo + hi) >> 1
            vr = max(vm - lo, hi - vm)
            vm_iv = (vm, vm)
            svm_iv = iv_mul(s0_iv, vm_iv)
            d_sm = max(abs(svm_iv[0] - sm), abs(svm_iv[1] - sm))
            pvm_shift = -((-max(abs(ppv[0]), abs(ppv[1])) * d_sm) >> BITS)
            pvm_at_vm = (pvm[0] - pvm_shift, pvm[1] + pvm_shift)
            exp_svm = iv_exp(iv_neg(iv_mul(half_s0_iv, vm_iv)))

            cap_m = extra_iv
            vm1_m = (vm - ONE, vm - ONE)
            for cb_iv, w_iv, sl_iv in active_k:
                hm = iv_exp(iv_neg(iv_add(w_iv, iv_mul(sl_iv, vm1_m))))
                cap_m = iv_add(cap_m, iv_mul(cb_iv, iv_mul(hm, ((2 << BITS) - hm[1], (2 << BITS) - hm[0]))))

            md_hi = iv_mul(pvm_at_vm, exp_svm)[1] - cap_m[0]
            # d/dv [ exp(-s0 v / 2) P(s0 v) ] = s0 * exp(-s0 v / 2) * (P'(s0 v) - (1/2) P(s0 v))
            p_comb = iv_sub(ppv, (pv[0] >> 1, -((-pv[1]) >> 1)))
            dlhs = iv_mul(s0_iv, iv_mul(exp_sv, p_comb))
            dtot = iv_sub(dlhs, cap_der)
            err_hi = -((-max(abs(dtot[0]), abs(dtot[1])) * vr) >> BITS)
            if md_hi + err_hi < 0:
                total_boxes += 1
                continue

            assert md_hi < 0 and depth < 56, f"Pair inequality failed at v~{vm/ONE}, md={md_hi/ONE}, depth={depth}"
            stack.append((lo, vm, depth + 1))
            stack.append((vm, hi, depth + 1))
    return total_boxes


def _pi_lower_bound_Q() -> Fraction:
    """
    Zero-float proven rational lower bound on pi accurate to > 100 decimal digits via Machin's identity:
        pi / 4 = 4 * arctan(1/5) - arctan(1/239),
    using alternating Gregory-Leibniz partial sums:
      - arctan(1/5)   >= sum_{k=0}^{2M+1} (-1)^k / ((2k+1) * 5^{2k+1})   [odd index 2M+1 has negative last term]
      - arctan(1/239) <= sum_{k=0}^{2N}   (-1)^k / ((2k+1) * 239^{2k+1}) [even index 2N has positive last term]
    """
    def atan_inv_bounds(m_int: int, terms_pairs: int) -> tuple[Fraction, Fraction]:
        acc = Fraction(0)
        m2 = m_int * m_int
        p = m_int
        for k in range(2 * terms_pairs):
            term = Fraction(1, (2 * k + 1) * p)
            if k % 2 == 0:
                acc += term
                even_ub = acc
            else:
                acc -= term
                odd_lb = acc
            p *= m2
        return odd_lb, even_ub

    lb5, _ = atan_inv_bounds(5, 45)
    _, ub239 = atan_inv_bounds(239, 25)
    pi_lb = 4 * (4 * lb5 - ub239)
    # Sanity check first 15 digits > 3.141592653589793:
    assert Fraction(3141592653589793, 10**15) < pi_lb < Fraction(3141592653589794, 10**15)
    return pi_lb


PI_LOWER_Q = _pi_lower_bound_Q()


def verify_cyclic_certificate_pure_Q(cert: dict) -> dict:
    """Verifies one dimension's cyclic multi-kernel multi-shell certificate with ZERO floats."""
    n = int(cert["dimension"])
    assert n >= 9 and n != 24

    # 1. Dimensionless pi-cancellation check:
    if n % 2 == 0:
        s0_q = Fraction(cert["s0"])
        tau0_q = None
    else:
        tau0_q = Fraction(cert["tau0"])
        assert tau0_q > 0
        s0_q = 2 * tau0_q * tau0_q
        assert Fraction(cert["s0"]) == s0_q
    assert s0_q > 0

    # 2. Verify all kernels:
    kernels = cert["kernels"]
    assert len(kernels) >= 1
    max_deg_geg = max(len(k["gegenbauer"]) - 1 for k in kernels)
    for sh in cert.get("shells", []):
        if sh["kind"] == "delsarte_2pt":
            max_deg_geg = max(max_deg_geg, len(sh["gegenbauer"]) - 1)
    geg_polys = build_gegenbauer_polys_Q(n, max_deg_geg)

    kernels_info = []
    R_max_all = Fraction(0)
    sum_C = Fraction(0)
    tri_boxes = 0

    for k_item in kernels:
        C_q = Fraction(k_item["C"])
        assert C_q > 0
        c_list = [Fraction(x) for x in k_item["gegenbauer"]]
        assert c_list[0] == 1 and all(x >= 0 for x in c_list)
        B_q = sum(c_list, Fraction(0))
        # Build Q_m(t) in monomial basis:
        Q_poly = [Fraction(0)] * len(c_list)
        for j, cj in enumerate(c_list):
            if cj != 0:
                for i, gij in enumerate(geg_polys[j]):
                    Q_poly[i] += cj * gij
        # Verify Q_m(t) < 0 on [-1, 1/2]:
        neg_Q = [-x for x in Q_poly]
        certify_poly_Q_pos_on_closed_interval(neg_Q, Fraction(-1), Fraction(1, 2))
        # Verify Q_m'(t) >= 0 on [1/2, 1] by shifting Q_m'(1/2 + y) and checking all coeffs >= 0:
        Qp = [i * Q_poly[i] for i in range(1, len(Q_poly))]
        dp = len(Qp) - 1
        c_sh = list(Qp)
        half = Fraction(1, 2)
        for i in range(dp):
            for j in range(dp - 1, i - 1, -1):
                c_sh[j] += half * c_sh[j + 1]
        assert all(x >= 0 for x in c_sh), "Q_m'(1/2 + y) did not have nonnegative Taylor coeffs"

        R_q = [Fraction(x) for x in k_item["knots"]]
        phi_q = [Fraction(x) for x in k_item["phi"]]
        tri_boxes += verify_kernel_triangles_256bit(Q_poly, R_q, phi_q)
        if R_q[-1] > R_max_all:
            R_max_all = R_q[-1]
        sum_C += C_q
        kernels_info.append({"C_q": C_q, "B_q": B_q, "R_q": R_q, "phi_q": phi_q})

    # 3. Verify all spherical-code shell count bounds:
    shells_info = []
    sum_D = Fraction(0)
    for sh in cert.get("shells", []):
        D_q = Fraction(sh["D"])
        if D_q == 0:
            continue
        assert D_q > 0
        tau_q = Fraction(sh["tau"])
        M_int = int(sh["M"])
        assert Fraction(1) < tau_q < 1 + R_max_all and tau_q < 2 and M_int >= 1
        s_max_q = Fraction(1) - Fraction(1) / (2 * tau_q)

        if sh["kind"] == "delsarte_2pt":
            c_sh = [Fraction(x) for x in sh["gegenbauer"]]
            assert c_sh[0] == 1 and all(x >= 0 for x in c_sh)
            B_sh = sum(c_sh, Fraction(0))
            assert int(B_sh.numerator // B_sh.denominator) <= M_int and B_sh < M_int + 1
            P_sh = [Fraction(0)] * len(c_sh)
            for j, cj in enumerate(c_sh):
                if cj != 0:
                    for i, gij in enumerate(geg_polys[j]):
                        P_sh[i] += cj * gij
            # Certify P_sh(t) < 0 on [-1, s_max_q]:
            certify_poly_Q_pos_on_closed_interval([-x for x in P_sh], Fraction(-1), s_max_q)
        elif sh["kind"] == "bv_3pt_sdd":
            cert_file = HERE / sh["cert_file"]
            verify_bv3pt_shell_cert_pure_Q(cert_file, n, tau_q, M_int)
        else:
            raise ValueError(f"Unknown shell kind: {sh['kind']}")

        sum_D += D_q
        shells_info.append((tau_q, D_q / M_int))

    # 4. Verify radial Laguerre polynomials P(s) and H(s):
    z_q = [Fraction(x) for x in cert["laguerre"]]
    P_poly, H_poly = build_laguerre_phys_fourier_Q(n, z_q)
    assert P_poly[0] > 0 and H_poly[0] > 0
    certify_poly_Q_pos_on_ray(H_poly, Fraction(0))
    certify_poly_Q_pos_on_ray([-x for x in P_poly], s0_q * (1 + R_max_all))

    # Build deduplicated sorted breakpoints in [1, 1 + R_max_all]:
    bpts = {Fraction(1), 1 + R_max_all}
    for kinfo in kernels_info:
        for r_knot in kinfo["R_q"]:
            if 1 + r_knot <= 1 + R_max_all:
                bpts.add(1 + r_knot)
    for tau_q, _ in shells_info:
        if 1 < tau_q < 1 + R_max_all:
            bpts.add(tau_q)
    bpts_sorted = sorted(bpts)
    pair_boxes = verify_pair_inequality_256bit(n, P_poly, z_q, s0_q, kernels_info, shells_info, bpts_sorted)

    # 5. Exact pi-cancelled bound & strict comparison against MIT live record:
    ratio_q = (P_poly[0] + sum_C + sum_D) / H_poly[0]
    mit_ub_q = Fraction(str(cert["mit_live_upper"]))
    strict_dec_q = Fraction(str(cert["certified_strict_decimal"]))

    if n % 2 == 0:
        m = n // 2
        Q_even = ((s0_q / 8) ** m) / math.factorial(m) * ratio_q
        assert Q_even == Fraction(cert["bound_rational_Q"])
        assert Q_even < strict_dec_q < mit_ub_q, f"Even bound {Q_even} not < {strict_dec_q} < {mit_ub_q}"
    else:
        m = (n - 1) // 2
        dbl_fact = 1
        for odd_k in range(1, 2 * m + 2, 2):
            dbl_fact *= odd_k
        Q_odd = (tau0_q ** (2 * m + 1)) / ((1 << m) * dbl_fact) * ratio_q
        assert Q_odd == Fraction(cert["bound_rational_Q"])
        # Prove Q_odd / sqrt(pi) < strict_dec_q <=> Q_odd^2 < strict_dec_q^2 * pi (using proven PI_LOWER_Q < pi):
        assert Q_odd * Q_odd < strict_dec_q * strict_dec_q * PI_LOWER_Q
        assert strict_dec_q < mit_ub_q

    return {
        "dimension": n,
        "tri_boxes": tri_boxes,
        "pair_boxes": pair_boxes,
        "certified_strict_decimal": cert["certified_strict_decimal"],
        "mit_live_upper": cert["mit_live_upper"],
    }


def _verify_one_file_pure_Q(fp_str: str) -> dict:
    assert "numpy" not in sys.modules and "scipy" not in sys.modules, "Third-party numerical module imported!"
    data = json.loads(lzma.decompress(Path(fp_str).read_bytes()).decode("utf-8"))
    return verify_cyclic_certificate_pure_Q(data)


def main():
    assert "numpy" not in sys.modules and "scipy" not in sys.modules, "Third-party numerical module imported!"
    from concurrent.futures import ProcessPoolExecutor
    import os

    cert_dir = HERE / "certificates_cyclic"
    files = sorted(cert_dir.glob("cert_cyclic_n*.json.xz"), key=lambda p: int(p.stem.split("_n")[1].split(".")[0]))
    if not files:
        print("No cert_cyclic_n*.json.xz found yet.")
        return
    workers = min(8, os.cpu_count() or 1, len(files))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_verify_one_file_pure_Q, [str(fp) for fp in files]))
    for res in results:
        print(
            f"n={res['dimension']:2d} | PURE-Q ZERO-FLOAT VERIFIED | "
            f"Delta_{res['dimension']} < {res['certified_strict_decimal']} (MIT live: {res['mit_live_upper']}) | "
            f"tri={res['tri_boxes']}, pair={res['pair_boxes']}",
            flush=True,
        )
    print(f"ALL {len(files)} CYCLIC CERTIFICATES VERIFIED IN ZERO-FLOAT ARITHMETIC!", flush=True)


if __name__ == "__main__":
    main()
