"""
Standalone Zero-Dependency, Zero-Floating-Point Exact Rational SDD-SOS Verifier
for Self-Contained Bachoc-Vallentin 3-Point Spherical-Code Shell Certificates
(`certificates_cyclic/shell_bv3pt_*.pkl.xz`).

Imports ONLY Python standard library modules (`fractions.Fraction`, `int`, `math.lcm`,
`lzma`, `operator.mul`, `pathlib`, `pickle`, `sys`) --- ZERO `float`, ZERO `numpy`,
ZERO `scipy`, and ZERO external directory dependencies.
"""

from __future__ import annotations

from fractions import Fraction
import io
import lzma
import math
import operator
from pathlib import Path
import pickle
import sys

sys.set_int_max_str_digits(200000)


class _FractionOnlyUnpickler(pickle.Unpickler):
    """Restricted unpickler permitting ONLY `fractions.Fraction` alongside built-in primitives."""

    def find_class(self, module: str, name: str):
        if module == "fractions" and name == "Fraction":
            return Fraction
        raise pickle.UnpicklingError(f"Disallowed global in rational certificate: {module}.{name}")


def safe_loads_fraction_only(raw_bytes: bytes):
    return _FractionOnlyUnpickler(io.BytesIO(raw_bytes)).load()


def _assert_rat(x) -> None:
    assert type(x) is Fraction, f"Expected exact fractions.Fraction, got {type(x)}"


def _assert_int(x) -> None:
    assert type(x) is int, f"Expected exact int, got {type(x)}"


def poly1d_add(p, q, scale: Fraction = Fraction(1)):
    _assert_rat(scale)
    if scale == 0:
        return list(p)
    n_len = max(len(p), len(q))
    out = [Fraction(0)] * n_len
    for i, c in enumerate(p):
        _assert_rat(c)
        out[i] += c
    for i, c in enumerate(q):
        _assert_rat(c)
        out[i] += scale * c
    return out


def poly1d_mul(p, q):
    if not p or not q:
        return [Fraction(0)]
    out = [Fraction(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        _assert_rat(a)
        if a != 0:
            for j, b in enumerate(q):
                _assert_rat(b)
                if b != 0:
                    out[i + j] += a * b
    return out


def poly3_add_inplace(acc: dict, p: dict, scale: Fraction = Fraction(1)) -> None:
    _assert_rat(scale)
    if scale == 0:
        return
    for k, v in p.items():
        _assert_rat(v)
        nv = acc.get(k, Fraction(0)) + scale * v
        if nv == 0:
            acc.pop(k, None)
        else:
            acc[k] = nv


def poly3_mul(p: dict, q: dict) -> dict:
    out = {}
    if not p or not q:
        return out
    for (a1, b1, c1), v1 in p.items():
        _assert_rat(v1)
        for (a2, b2, c2), v2 in q.items():
            _assert_rat(v2)
            key = (a1 + a2, b1 + b2, c1 + c2)
            nv = out.get(key, Fraction(0)) + v1 * v2
            if nv == 0:
                out.pop(key, None)
            else:
                out[key] = nv
    return out


def poly3_sq(p: dict) -> dict:
    items = list(p.items())
    out = {}
    n_it = len(items)
    for i in range(n_it):
        (a1, b1, c1), v1 = items[i]
        _assert_rat(v1)
        k_diag = (2 * a1, 2 * b1, 2 * c1)
        out[k_diag] = out.get(k_diag, Fraction(0)) + v1 * v1
        two_v1 = 2 * v1
        for j in range(i + 1, n_it):
            (a2, b2, c2), v2 = items[j]
            _assert_rat(v2)
            key = (a1 + a2, b1 + b2, c1 + c2)
            out[key] = out.get(key, Fraction(0)) + two_v1 * v2
    return {k: v for k, v in out.items() if v != 0}


def gegenbauer_exact(n: int, max_k: int):
    """Exact rational coefficients of normalized Gegenbauer P_k^n(t) (P_k^n(1) = 1) for n >= 2."""
    _assert_int(n)
    _assert_int(max_k)
    assert n >= 2 and max_k >= 0
    polys = [[Fraction(1)]]
    if max_k >= 1:
        polys.append([Fraction(0), Fraction(1)])
    for k in range(1, max_k):
        denom = Fraction(k + n - 2)
        c1 = Fraction(2 * k + n - 2) / denom
        c0 = Fraction(k) / denom
        pk, pkm1 = polys[k], polys[k - 1]
        nxt = [Fraction(0)] * (k + 2)
        for j, val in enumerate(pk):
            nxt[j + 1] += c1 * val
        for j, val in enumerate(pkm1):
            nxt[j] -= c0 * val
        polys.append(nxt)
    return polys


def symmetric_uvt_to_elementary(sym_uvt: dict) -> dict:
    """Exact Gauss lexicographic reduction from Q[u, v, t]^{S_3} to Q[e_1, e_2, e_3]."""
    rem = {k: v for k, v in sym_uvt.items() if k[0] >= k[1] >= k[2] and v != 0}
    out_e = {}
    if not rem:
        return out_e
    e1_uvt = {(1, 0, 0): Fraction(1), (0, 1, 0): Fraction(1), (0, 0, 1): Fraction(1)}
    e2_uvt = {(1, 1, 0): Fraction(1), (1, 0, 1): Fraction(1), (0, 1, 1): Fraction(1)}
    p1_cache = {0: {(0, 0, 0): Fraction(1)}}
    p2_cache = {0: {(0, 0, 0): Fraction(1)}}

    def get_p1(p):
        while len(p1_cache) <= p:
            k_c = len(p1_cache)
            p1_cache[k_c] = poly3_mul(p1_cache[k_c - 1], e1_uvt)
        return p1_cache[p]

    def get_p2(q):
        while len(p2_cache) <= q:
            k_c = len(p2_cache)
            p2_cache[k_c] = poly3_mul(p2_cache[k_c - 1], e2_uvt)
        return p2_cache[q]

    while rem:
        lead = max(rem.keys())
        c_lead = rem[lead]
        _assert_rat(c_lead)
        a, b, c = lead
        p, q, r = a - b, b - c, c
        out_e[(p, q, r)] = c_lead
        prod12 = poly3_mul(get_p1(p), get_p2(q))
        for (i, j, k), v in prod12.items():
            ii, jj, kk = i + r, j + r, k + r
            if ii >= jj >= kk:
                key = (ii, jj, kk)
                nv = rem.get(key, Fraction(0)) - c_lead * v
                if nv == 0:
                    rem.pop(key, None)
                else:
                    rem[key] = nv
    return out_e


def build_s_multipliers_exact(s_rat: Fraction):
    """Exact domain multipliers s_0..s_4 and S_3 projectors Pi_alt, Pi_std in Q[e_1, e_2, e_3]."""
    _assert_rat(s_rat)
    g_1d = [s_rat, s_rat - 1, Fraction(-1)]
    gu = {(i, 0, 0): c for i, c in enumerate(g_1d) if c != 0}
    gv = {(0, i, 0): c for i, c in enumerate(g_1d) if c != 0}
    gt = {(0, 0, i): c for i, c in enumerate(g_1d) if c != 0}

    s1_uvt = {}
    for p in (gu, gv, gt):
        poly3_add_inplace(s1_uvt, p)
    s2_uvt = {}
    for p in (poly3_mul(gu, gv), poly3_mul(gu, gt), poly3_mul(gv, gt)):
        poly3_add_inplace(s2_uvt, p)
    s3_uvt = poly3_mul(poly3_mul(gu, gv), gt)

    s0 = {(0, 0, 0): Fraction(1)}
    s1 = symmetric_uvt_to_elementary(s1_uvt)
    s2 = symmetric_uvt_to_elementary(s2_uvt)
    s3 = symmetric_uvt_to_elementary(s3_uvt)
    s4 = {(0, 0, 0): Fraction(1), (2, 0, 0): Fraction(-1), (0, 1, 0): Fraction(2), (0, 0, 1): Fraction(2)}

    pi_alt = {
        (2, 2, 0): Fraction(1),
        (0, 3, 0): Fraction(-4),
        (3, 0, 1): Fraction(-4),
        (0, 0, 2): Fraction(-27),
        (1, 1, 1): Fraction(18),
    }
    pi_std_00 = {(2, 0, 0): Fraction(4), (0, 1, 0): Fraction(-12)}
    pi_std_01 = {(3, 0, 0): Fraction(8), (1, 1, 0): Fraction(-36), (0, 0, 1): Fraction(108)}
    pi_std_11 = poly3_sq(pi_std_00)
    return [s0, s1, s2, s3, s4], pi_alt, (pi_std_00, pi_std_01, pi_std_11)


def verify_sdd_certificate_standalone(cert: dict, target_upper: int) -> Fraction:
    """
    100% Standalone Zero-Floating-Point Exact Rational Verifier for BV 3-Point SDD-SOS Certificates.
    Uses exclusively Python `int` and `fractions.Fraction`.
    """
    _assert_int(target_upper)
    assert target_upper >= 1

    n = cert["n"]
    d = cert["d"]
    s_rat = cert["s_rat"]
    _assert_int(n)
    _assert_int(d)
    _assert_rat(s_rat)
    assert n >= 3, f"Three-point bound requires n >= 3, got n={n}"
    assert d >= 1, f"Degree d must satisfy d >= 1, got d={d}"
    assert Fraction(-1) <= s_rat < Fraction(1), f"s_rat={s_rat} must lie in [-1, 1)"

    a_rats = cert["a_rats"]
    F_g_polys = cert["F_g_polys"]
    p_polys = cert["p_polys"]
    q_polys = cert["q_polys"]
    deg_counts = cert["deg_counts"]
    Q0_L0, Q0_D0, Q0_slacks, Q0_pairs = cert["Q0_sdd"]
    Q1_L, Q1_D = cert["Q1_ldlt"]
    R_pure = cert["R_pure_ldlts"]
    R0_trv_L0, R0_trv_D0, R0_trv_slacks, R0_trv_pairs = cert["R0_trv_sdd"]
    R0_mon_sdd = cert.get("R0_mon_sdd")
    R0_std_sdd = cert["R0_std_sdd"]

    assert isinstance(p_polys, (list, tuple)) and len(p_polys) == d + 1
    for pj in p_polys:
        assert isinstance(pj, (list, tuple)) and len(pj) == d + 1
        for c_p in pj:
            _assert_rat(c_p)

    ord_tr_all = cert.get("ordered_triples")
    if ord_tr_all is None:
        assert R0_mon_sdd is not None, "Certificate must supply ordered_triples or R0_mon_sdd"
        ord_tr_all = R0_mon_sdd[0]
    elif R0_mon_sdd is not None:
        assert list(ord_tr_all) == list(R0_mon_sdd[0]), "Mismatch between ordered_triples and R0_mon_sdd[0]"

    assert isinstance(ord_tr_all, (list, tuple)) and len(ord_tr_all) >= 1
    prev_wdeg = 0
    for tr in ord_tr_all:
        assert isinstance(tr, tuple) and len(tr) == 3, f"Invalid exponent triple: {tr}"
        ai, bi, ci = tr
        _assert_int(ai)
        _assert_int(bi)
        _assert_int(ci)
        assert ai >= 0 and bi >= 0 and ci >= 0, f"Negative exponent in triple: {tr}"
        wdeg = ai + 2 * bi + 3 * ci
        assert wdeg <= d, f"Exponent triple exceeds weighted degree d={d}: {tr}"
        assert wdeg >= prev_wdeg, "ordered_triples must be ordered by nondecreasing weighted degree"
        prev_wdeg = wdeg
    assert len(set(ord_tr_all)) == len(ord_tr_all), "Duplicate exponent triples in ordered_triples"

    n_d_tot = len(ord_tr_all)
    assert isinstance(deg_counts, dict)
    for r_deg in range(d + 1):
        assert r_deg in deg_counts
        cnt_r = deg_counts[r_deg]
        _assert_int(cnt_r)
        expected_cnt = sum(1 for (ai, bi, ci) in ord_tr_all if ai + 2 * bi + 3 * ci <= r_deg)
        assert cnt_r == expected_cnt, f"deg_counts[{r_deg}]={cnt_r} != {expected_cnt}"
        assert all(ai + 2 * bi + 3 * ci <= r_deg for (ai, bi, ci) in ord_tr_all[:cnt_r])
    assert deg_counts[d] == n_d_tot

    assert isinstance(q_polys, (list, tuple)) and len(q_polys) == n_d_tot
    trip_to_idx = {tr: idx for idx, tr in enumerate(ord_tr_all)}
    C_q_frac = [[Fraction(0)] * n_d_tot for _ in range(n_d_tot)]
    for r_idx in range(n_d_tot):
        qp = q_polys[r_idx]
        assert isinstance(qp, dict)
        for tr_k, cf in qp.items():
            _assert_rat(cf)
            assert tr_k in trip_to_idx, f"Unknown exponent triple in q_polys[{r_idx}]: {tr_k}"
            c_idx = trip_to_idx[tr_k]
            assert c_idx <= r_idx, "q_polys must be lower-triangular in ordered_triples"
            C_q_frac[r_idx][c_idx] = cf

    assert isinstance(a_rats, (list, tuple)) and len(a_rats) == 2 * d + 1
    for av in a_rats:
        _assert_rat(av)
        assert av >= 0

    assert isinstance(F_g_polys, (list, tuple)) and len(F_g_polys) == d + 1
    P_n = gegenbauer_exact(n, 2 * d)
    P_nm1 = gegenbauer_exact(n - 1, d)
    fk_uni = [Fraction(0)] * (2 * d + 1)
    sym_uvt = {}
    pow_1mu2 = [[Fraction(1)]]
    for _ in range(1, d + 1):
        pow_1mu2.append(poly1d_mul(pow_1mu2[-1], [Fraction(1), Fraction(0), Fraction(-1)]))
    B_pows = [{(0, 0, 0): Fraction(1)}]
    for _ in range(1, d + 1):
        B_pows.append(poly3_mul(B_pows[-1], {(0, 0, 1): Fraction(1), (1, 1, 0): Fraction(-1)}))
    S_pows = [{(0, 0, 0): Fraction(1)}]
    for _ in range(1, d // 2 + 1):
        S_pows.append(
            poly3_mul(
                S_pows[-1],
                {(0, 0, 0): Fraction(1), (2, 0, 0): Fraction(-1), (0, 2, 0): Fraction(-1), (2, 2, 0): Fraction(1)},
            )
        )

    f0_diag_sum = Fraction(0)
    for k in range(d + 1):
        Dk, g_list = F_g_polys[k]
        assert isinstance(Dk, (list, tuple)) and isinstance(g_list, (list, tuple))
        mk = len(Dk)
        assert len(g_list) == mk
        for col in range(mk):
            dc = Dk[col]
            gc = g_list[col]
            _assert_rat(dc)
            assert dc > 0
            assert isinstance(gc, (list, tuple)) and 1 <= len(gc) <= d - k + 1
            for c_g in gc:
                _assert_rat(c_g)
            if k == 0:
                g1 = sum(gc, Fraction(0))
                f0_diag_sum += dc * g1 * g1
                fk_uni = poly1d_add(fk_uni, poly1d_add(poly1d_mul(gc, gc), gc, 2 * g1), dc)
        if k >= 1:
            ss = [Fraction(0)]
            for col in range(mk):
                ss = poly1d_add(ss, poly1d_mul(g_list[col], g_list[col]), Dk[col])
            fk_uni = poly1d_add(fk_uni, poly1d_mul(pow_1mu2[k], ss))

        Hk_uv = {}
        for col in range(mk):
            dc, gc = Dk[col], g_list[col]
            for i, ci in enumerate(gc):
                if ci != 0:
                    for j, cj in enumerate(gc):
                        if cj != 0:
                            Hk_uv[(i, j, 0)] = Hk_uv.get((i, j, 0), Fraction(0)) + dc * ci * cj
        qk_uvt = {}
        for rr in range(k // 2 + 1):
            deg_B = k - 2 * rr
            cc = P_nm1[k][deg_B]
            if cc != 0:
                poly3_add_inplace(qk_uvt, poly3_mul(B_pows[deg_B], S_pows[rr]), cc)
        prod_k = poly3_mul(Hk_uv, qk_uvt)
        inv6 = Fraction(1, 6)
        for (ia, ib, ic), val in prod_k.items():
            v6 = val * inv6
            for pk in ((ia, ib, ic), (ib, ia, ic), (ia, ic, ib), (ic, ia, ib), (ib, ic, ia), (ic, ib, ia)):
                if pk[0] >= pk[1] >= pk[2]:
                    nv = sym_uvt.get(pk, Fraction(0)) + v6
                    if nv == 0:
                        sym_uvt.pop(pk, None)
                    else:
                        sym_uvt[pk] = nv
    fk_e = symmetric_uvt_to_elementary(sym_uvt)

    # Verify Univariate Identity 1 in Q[u]_{<= 2d} == 0/1!
    check1 = [Fraction(1)] + [Fraction(0)] * (2 * d)
    for l_idx in range(2 * d + 1):
        check1 = poly1d_add(check1, P_n[l_idx], a_rats[l_idx])
    check1 = poly1d_add(check1, fk_uni)

    assert len(Q0_D0) == d + 1 and len(Q0_L0) == d + 1 and len(Q0_slacks) == d + 1
    for r_row in range(d + 1):
        assert len(Q0_L0[r_row]) == d + 1
        for c_col in range(d + 1):
            _assert_rat(Q0_L0[r_row][c_col])
            if r_row < c_col:
                assert Q0_L0[r_row][c_col] == 0
    for col in range(d + 1):
        _assert_rat(Q0_D0[col])
        assert Q0_D0[col] > 0
        gc = [Fraction(0)] * (d + 1)
        for row in range(col, d + 1):
            if Q0_L0[row][col] != 0:
                gc = poly1d_add(gc, p_polys[row], Q0_L0[row][col])
        check1 = poly1d_add(check1, poly1d_mul(gc, gc), Q0_D0[col])
    for i in range(d + 1):
        _assert_rat(Q0_slacks[i])
        assert Q0_slacks[i] >= 0
        if Q0_slacks[i] != 0:
            check1 = poly1d_add(check1, poly1d_mul(p_polys[i], p_polys[i]), Q0_slacks[i])
    for i, j, w_abs, sgn in Q0_pairs:
        _assert_int(i)
        _assert_int(j)
        _assert_rat(w_abs)
        _assert_int(sgn)
        assert 0 <= i < j < d + 1
        assert w_abs >= 0 and sgn in (1, -1)
        pij = poly1d_add(p_polys[i], p_polys[j], Fraction(sgn))
        check1 = poly1d_add(check1, poly1d_mul(pij, pij), w_abs)

    assert len(Q1_D) == d and len(Q1_L) == d
    for r_row in range(d):
        assert len(Q1_L[r_row]) == d
        for c_col in range(d):
            _assert_rat(Q1_L[r_row][c_col])
            if r_row < c_col:
                assert Q1_L[r_row][c_col] == 0
    iq1 = [Fraction(0)]
    for col in range(d):
        _assert_rat(Q1_D[col])
        assert Q1_D[col] > 0
        gc = [Fraction(0)] * (d + 1)
        for row in range(col, d):
            if Q1_L[row][col] != 0:
                gc = poly1d_add(gc, p_polys[row], Q1_L[row][col])
        iq1 = poly1d_add(iq1, poly1d_mul(gc, gc), Q1_D[col])
    check1 = poly1d_add(check1, poly1d_mul([s_rat, s_rat - 1, Fraction(-1)], iq1))

    assert len(check1) >= 2 * d + 1
    for c_res in check1:
        _assert_rat(c_res)
        assert c_res == Fraction(0), f"Univariate residual non-zero: {check1}"

    # Verify Trivariate Identity 2 in Q[e_1, e_2, e_3]_{<= 2d} == 0/1!
    s_mults_poly, pi_alt, pi_std_tuple = build_s_multipliers_exact(s_rat)
    p00, p01, p11 = pi_std_tuple
    check2 = dict(fk_e)
    dm_list = [d, d - 1, d - 2, d - 3, d - 2]

    def _frac_mat_to_int(M_f):
        den = 1
        for row in M_f:
            for x in row:
                _assert_rat(x)
                if x != 0:
                    den = math.lcm(den, x.denominator)
        M_i = [[(x.numerator * (den // x.denominator)) if x != 0 else 0 for x in row] for row in M_f]
        return M_i, den

    def _int_mat_mul(A_i, B_i):
        if not A_i or not B_i or not B_i[0]:
            return []
        B_T = list(zip(*B_i))
        return [[sum(map(operator.mul, row_a, col_b)) for col_b in B_T] for row_a in A_i]

    C_int_full, den_C_full = _frac_mat_to_int(C_q_frac)

    def _reconstruct_sdd_int_mat(L0, D0, expected_sz: int, slacks=(), pairs=()):
        sz = len(D0)
        assert sz == expected_sz, f"Matrix dimension {sz} != expected {expected_sz}"
        assert len(L0) == sz
        for r_row in range(sz):
            assert len(L0[r_row]) == sz
            for c_col in range(sz):
                _assert_rat(L0[r_row][c_col])
                if r_row < c_col:
                    assert L0[r_row][c_col] == 0
        for col in range(sz):
            _assert_rat(D0[col])
            assert D0[col] > 0
        L_i, den_L = _frac_mat_to_int(L0)
        D_v_i, den_D = _frac_mat_to_int([D0])
        D_i = D_v_i[0]
        LD_i = [[L_i[r0][c0] * D_i[c0] for c0 in range(sz)] for r0 in range(sz)]
        Core_i = _int_mat_mul(LD_i, list(zip(*L_i)))
        den_core = den_L * den_L * den_D

        assert len(slacks) in (0, sz)
        den_sp = 1
        for sl_v in slacks:
            _assert_rat(sl_v)
            assert sl_v >= 0
            if sl_v != 0:
                den_sp = math.lcm(den_sp, sl_v.denominator)
        for i, j, w_abs, sgn in pairs:
            _assert_int(i)
            _assert_int(j)
            _assert_rat(w_abs)
            _assert_int(sgn)
            assert 0 <= i < j < sz
            assert w_abs >= 0 and sgn in (1, -1)
            if w_abs != 0:
                den_sp = math.lcm(den_sp, w_abs.denominator)

        den_tot = math.lcm(den_core, den_sp)
        mc = den_tot // den_core
        M_i = [[Core_i[r0][c0] * mc for c0 in range(sz)] for r0 in range(sz)]

        for i, sl_v in enumerate(slacks):
            if sl_v != 0:
                M_i[i][i] += sl_v.numerator * (den_tot // sl_v.denominator)
        for i, j, w_abs, sgn in pairs:
            if w_abs != 0:
                wi = w_abs.numerator * (den_tot // w_abs.denominator)
                M_i[i][i] += wi
                M_i[j][j] += wi
                sw = wi if sgn == 1 else -wi
                M_i[i][j] += sw
                M_i[j][i] += sw
        return M_i, den_tot

    def _sym_int_gram_to_poly(G_i, k_sz, den_tot):
        acc_i = {}
        for i in range(k_sz):
            ai, bi, ci = ord_tr_all[i]
            g_ii = G_i[i][i]
            if g_ii:
                k2 = (2 * ai, 2 * bi, 2 * ci)
                acc_i[k2] = acc_i.get(k2, 0) + g_ii
            row_g = G_i[i]
            for j in range(i + 1, k_sz):
                g_ij = row_g[j] + G_i[j][i]
                if g_ij:
                    aj, bj, cj = ord_tr_all[j]
                    kij = (ai + aj, bi + bj, ci + cj)
                    acc_i[kij] = acc_i.get(kij, 0) + g_ij
        return {k: Fraction(v, den_tot) for k, v in acc_i.items() if v != 0}

    def _expand_int_mat_exact(M_i, den_M, mode, n1_s=0):
        sz = len(M_i)
        if sz == 0:
            return {}
        den_tot = den_M * den_C_full * den_C_full
        if mode in ("trv", "alt"):
            C_sub = [row[:sz] for row in C_int_full[:sz]]
            G_i = _int_mat_mul(list(zip(*C_sub)), _int_mat_mul(M_i, C_sub))
            ip0 = _sym_int_gram_to_poly(G_i, sz, den_tot)
            return poly3_mul(ip0, pi_alt) if mode == "alt" else ip0
        else:
            n2_s = sz - n1_s
            C1 = [row[:n1_s] for row in C_int_full[:n1_s]]
            M00 = [row[:n1_s] for row in M_i[:n1_s]]
            G00 = _int_mat_mul(list(zip(*C1)), _int_mat_mul(M00, C1))
            ip0 = poly3_mul(p00, _sym_int_gram_to_poly(G00, n1_s, den_tot))
            if n2_s > 0:
                C2 = [row[:n2_s] for row in C_int_full[:n2_s]]
                M11 = [row[n1_s:] for row in M_i[n1_s:]]
                G11 = _int_mat_mul(list(zip(*C2)), _int_mat_mul(M11, C2))
                poly3_add_inplace(ip0, poly3_mul(p11, _sym_int_gram_to_poly(G11, n2_s, den_tot)))
                M01 = [row[n1_s:] for row in M_i[:n1_s]]
                G01 = _int_mat_mul(list(zip(*C1)), _int_mat_mul(M01, C2))
                acc01 = {}
                for i in range(n1_s):
                    ai, bi, ci = ord_tr_all[i]
                    row01 = G01[i]
                    for k_c in range(n2_s):
                        v01 = row01[k_c]
                        if v01:
                            ak, bk, ck = ord_tr_all[k_c]
                            kij = (ai + ak, bi + bk, ci + ck)
                            acc01[kij] = acc01.get(kij, 0) + 2 * v01
                poly01 = {k: Fraction(v, den_tot) for k, v in acc01.items() if v != 0}
                poly3_add_inplace(ip0, poly3_mul(p01, poly01))
            return ip0

    valid_pure_keys = set()
    for m_idx in range(5):
        dm = dm_list[m_idx]
        if dm < 0:
            continue
        ms_poly = s_mults_poly[m_idx]
        for mode in ("trv", "alt", "std"):
            if mode == "trv":
                exp_sz = deg_counts[dm]
            elif mode == "alt":
                exp_sz = deg_counts[dm - 3] if dm >= 3 else 0
            else:
                exp_sz = (deg_counts[dm - 1] if dm >= 1 else 0) + (deg_counts[dm - 2] if dm >= 2 else 0)
            if exp_sz == 0:
                continue
            bname = f"R_{m_idx}_{mode}"
            valid_pure_keys.add(bname)
            if bname == "R_0_trv":
                M_trv0_i, den_trv0 = _reconstruct_sdd_int_mat(
                    R0_trv_L0, R0_trv_D0, exp_sz, R0_trv_slacks, R0_trv_pairs
                )
                ip = _expand_int_mat_exact(M_trv0_i, den_trv0, "trv")
                if R0_mon_sdd is not None:
                    ord_tr, m_slacks, m_pairs = R0_mon_sdd
                    assert len(m_slacks) == exp_sz
                    for i, sl in enumerate(m_slacks):
                        _assert_rat(sl)
                        assert sl >= 0
                        if sl != 0:
                            a_i, b_i, c_i = ord_tr[i]
                            poly3_add_inplace(ip, {(2 * a_i, 2 * b_i, 2 * c_i): Fraction(1)}, sl)
                    for i, j, w_abs, sgn in m_pairs:
                        _assert_int(i)
                        _assert_int(j)
                        _assert_rat(w_abs)
                        _assert_int(sgn)
                        assert 0 <= i < j < exp_sz
                        assert w_abs >= 0 and sgn in (1, -1)
                        qij = {ord_tr[i]: Fraction(1), ord_tr[j]: Fraction(sgn)}
                        poly3_add_inplace(ip, poly3_sq(qij), w_abs)
                poly3_add_inplace(check2, poly3_mul(ms_poly, ip))
            elif bname == "R_0_std" and R0_std_sdd is not None:
                S_L0, S_D0, S_sl, S_prs = R0_std_sdd
                M_std0_i, den_std0 = _reconstruct_sdd_int_mat(S_L0, S_D0, exp_sz, S_sl, S_prs)
                ip = _expand_int_mat_exact(M_std0_i, den_std0, "std", deg_counts[dm - 1])
                poly3_add_inplace(check2, poly3_mul(ms_poly, ip))
            elif bname in R_pure:
                Lr, Dr = R_pure[bname]
                M_p_i, den_p = _reconstruct_sdd_int_mat(Lr, Dr, exp_sz)
                n1_s = deg_counts[dm - 1] if mode == "std" else 0
                ip = _expand_int_mat_exact(M_p_i, den_p, mode, n1_s)
                if bname == "R_0_std" and cert.get("R0_std_mon_terms") is not None:
                    n1_m, sm_slacks, sm_pairs = cert["R0_std_mon_terms"]
                    _assert_int(n1_m)
                    assert n1_m == deg_counts[dm - 1] and len(sm_slacks) == exp_sz
                    for i, sl_s in enumerate(sm_slacks):
                        _assert_rat(sl_s)
                        assert sl_s >= 0
                        if sl_s != 0:
                            if i < n1_m:
                                a_i, b_i, c_i = ord_tr_all[i]
                                poly3_add_inplace(ip, poly3_mul(p00, {(2 * a_i, 2 * b_i, 2 * c_i): Fraction(1)}), sl_s)
                            else:
                                a_k, b_k, c_k = ord_tr_all[i - n1_m]
                                poly3_add_inplace(ip, poly3_mul(p11, {(2 * a_k, 2 * b_k, 2 * c_k): Fraction(1)}), sl_s)
                    for i, j, w_abs, sgn in sm_pairs:
                        _assert_int(i)
                        _assert_int(j)
                        _assert_rat(w_abs)
                        _assert_int(sgn)
                        assert 0 <= i < j < exp_sz
                        assert w_abs >= 0 and sgn in (1, -1)
                        if j < n1_m:
                            qij = {ord_tr_all[i]: Fraction(1), ord_tr_all[j]: Fraction(sgn)}
                            poly3_add_inplace(ip, poly3_mul(p00, poly3_sq(qij)), w_abs)
                        elif i >= n1_m:
                            qij = {ord_tr_all[i - n1_m]: Fraction(1), ord_tr_all[j - n1_m]: Fraction(sgn)}
                            poly3_add_inplace(ip, poly3_mul(p11, poly3_sq(qij)), w_abs)
                        else:
                            gc = {ord_tr_all[i]: Fraction(1)}
                            hc = {ord_tr_all[j - n1_m]: Fraction(sgn)}
                            term = poly3_mul(p00, poly3_sq(gc))
                            poly3_add_inplace(term, poly3_mul(p01, poly3_mul(gc, hc)), Fraction(2))
                            poly3_add_inplace(term, poly3_mul(p11, poly3_sq(hc)), Fraction(1))
                            poly3_add_inplace(ip, term, w_abs)
                poly3_add_inplace(check2, poly3_mul(ms_poly, ip))

    for rk in R_pure:
        assert rk in valid_pure_keys, f"Unexpected key in R_pure_ldlts: {rk}"

    assert len(check2) == 0, f"Trivariate residual non-zero ({len(check2)} keys)!"

    exact_bound = Fraction(1) + sum(a_rats, Fraction(0)) + f0_diag_sum
    _assert_rat(cert["exact_bound"])
    assert exact_bound == cert["exact_bound"]
    assert exact_bound < Fraction(target_upper), f"Bound {exact_bound} >= {target_upper}"
    return exact_bound


def verify_all_bv3pt_shells_in_dir(cert_dir: Path | None = None) -> None:
    assert "numpy" not in sys.modules and "scipy" not in sys.modules, "Third-party numerical module imported!"
    here = Path(__file__).resolve().parent
    cdir = cert_dir or (here / "certificates_cyclic")
    rep_fp = cdir / "bv3pt_shells_report.json"
    import json
    items = json.loads(rep_fp.read_text(encoding="utf-8"))
    for it in items:
        fp = here / it["file"]
        cert = safe_loads_fraction_only(lzma.decompress(fp.read_bytes()))
        bq = verify_sdd_certificate_standalone(cert, int(it["M"]) + 1)
        assert bq == Fraction(it["B_Q"])
        print(f"[PURE-Q SDD-SOS VERIFIED] n={it['n']:2d}, tau={it['tau']}, d={it['d']} -> M <= {it['M']} (B_Q < {int(it['M']) + 1})", flush=True)


if __name__ == "__main__":
    verify_all_bv3pt_shells_in_dir()
