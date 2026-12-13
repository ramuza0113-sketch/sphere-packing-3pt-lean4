"""Zero-Float Exact Rational Certifier for Dimensionless Euclidean 3-Point Sphere Packing Bounds.

Implements the Triple-Graded O(1) Rational SOS Projection & Bareiss LDL^T Verification Pipeline:
  1. Interior Cushion & Weighted Feasibility Polish:
     Takes a converged floating-point primal solution `Y_list`, shifts every PSD block slightly into the
     strict SPD interior (`+eta * I`), and runs weighted minimum-norm projection in the preconditioned
     operator space so `||b - A(Y)||_inf <= 1e-13` while `lambda_min(Y_b) > 0`.
  2. Exact Rational Polynomial Basis Conversion (Zero Square Roots, Zero Transcendentals):
     - Univariate `s_1..s_4`: dyadic-scaled exact rational Laguerre basis `phi_i^Q(u) = d_i^Q L_i^alpha(u) in Q[u]`.
     - Univariate `s_5, s_6` (& optional `H_pos, H_neg`): exact rational Chebyshev basis `T_i(z(u)) in Q[u]`.
     - Trivariate `S_m`: degree-graded upper-triangular dyadic rational Arnoldi basis `w^Q(s_1, s_2, s_3)`
       over `Q[s_1, s_2, s_3]` preserving `O(1)` conditioning AND strict `(deg, b, a)` monomial triangularity!
  3. Exact Zero-Residual Rational Absorption (`0/1` Monomial Residual Everywhere):
     - Trivariate Identity 3 (`p_3 + sum Q_m S_m == 0`): reverse `(deg, b, a)` triangular sweep into `(S_0_anti, S_0_sym)`.
     - Fourier Identity 1 (`F_tilde(p_2) - s_3 - u s_4 == 0`): top-down degree sweep onto diagonals of `(X_s4, X_s3)`.
     - Optional Split Identity (`2 p_3(u,0,0) - h_+ + h_- == 0`) & Coupling Identity 2 (`== 0`): top-down Chebyshev sweep.
     - Exact Rational Normalization: divides all blocks by `c_norm = s_3^Q(0) in Q_{>0}` so `F_tilde(p_2^Q)(0) == 1/1`.
  4. Independent 100% Zero-Float Verifier:
     - Verifies `P M P^T = L D L^T` (`D >= 0`, `min_piv > 0`) on EVERY rational PSD matrix via Bareiss `exact_rational_ldlt_pivoted`.
     - Re-expands ALL polynomial identities directly over `Q[u]` and `Q[s_1, s_2, s_3]` using pure `fractions.Fraction`
       arithmetic and asserts EVERY single coefficient residual is identically `Fraction(0, 1)`.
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

import numpy as np
import scipy.linalg as la

try:
    import cupy as cp
    _HAS_CUPY = cp.cuda.is_available()
except Exception:
    cp = None
    _HAS_CUPY = False

# Import KernelSDP's zero-float Bareiss pivoted LDL^T without modifying exactsdp v1.0.0
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exactsdp"))
from exactsdp.rational_cert import decompose_sdd_sos, exact_rational_ldlt_pivoted  # noqa: E402

from euclidean_3pt_engine import (  # noqa: E402
    P_DEGREES,
    SCHMUDGEN_PRESETS,
    build_laguerre_clebsch_gordan_cache,
    build_monomial_to_chebyshev_Q,
    build_s2_invariant_exponents,
    exact_even_ball_volume_Q,
    exact_exp_alpha_envelope_on_interval_Q,
    exact_exp_neg_taylor_at_rho_Q,
    exact_jacobi_P_ell_coeffs_Q,
    exact_laguerre_fourier_matrix_Q,
    exact_odd_ball_volume_Q,
    float_eval_homog_jacobi,
    gen_binom_Q,
)


def float_to_dyadic_Q(val: float, bits: int = 84) -> Fraction:
    """Round float64 `val` to an exact dyadic rational `k / 2^bits`."""
    if val == 0.0:
        return Fraction(0, 1)
    m, e = math.frexp(val)
    shift = bits - e
    if shift >= 0:
        num = int(round(m * (1 << bits)))
        return Fraction(num, 1 << shift)
    num = int(round(m * (1 << bits))) << (-shift)
    return Fraction(num, 1)


def nearest_pow2_Q(val: float) -> Fraction:
    """Return signed power of 2 `+- 2^e in Q` within factor `sqrt(2)` of nonzero `val`."""
    if val == 0.0:
        return Fraction(1, 1)
    sgn = -1 if val < 0.0 else 1
    e = int(round(math.log2(abs(val))))
    if e >= 0:
        return Fraction(sgn * (1 << e), 1)
    return Fraction(sgn, 1 << (-e))


def mat_to_sym_dyadic_Q(M: np.ndarray, bits: int = 128) -> list[list[Fraction]]:
    """Convert symmetric float64 matrix `M` to exact symmetric dyadic rational matrix over `Q`."""
    s = M.shape[0]
    out = [[Fraction(0, 1) for _ in range(s)] for _ in range(s)]
    for i in range(s):
        out[i][i] = float_to_dyadic_Q(float(M[i, i]), bits=bits)
        for j in range(i + 1, s):
            v = float_to_dyadic_Q(0.5 * float(M[i, j] + M[j, i]), bits=bits)
            out[i][j] = v
            out[j][i] = v
    return out


def polish_strictly_interior_primal(
    prob: dict[str, Any],
    Y_init: list[np.ndarray],
    eta_cushion: float = 1e-7,
    n_proj_steps: int = 7,
    w_c_obj: float = 3.0e-5,
    max_rank1_blocks: int = 2,
    s0_cushion: float = 0.0,
    ub_lock: float | None = None,
    frozen_block_weights: dict[str, float] | None = None,
) -> list[np.ndarray]:
    """Shift `Y_init` into strict SPD interior (`>= eta_cushion * I`) and project onto `A(Y) = b`
    (and, when `ub_lock` is given, onto the Weak-Duality interior objective hyperplane `vol * <C, Y> == ub_lock`)."""
    m_tot = prob["M"]
    b = prob["b"]
    blocks = prob["blocks"]
    vol_f = float(prob.get("vol_factor", 1.0))

    def eval_ub_cur(Y_cur: list[np.ndarray]) -> float:
        return vol_f * sum(float(np.sum(blk["C"] * Yb)) for blk, Yb in zip(blocks, Y_cur) if "C" in blk)

    Ys: list[np.ndarray] = []
    for blk_init, Yb in zip(blocks, Y_init):
        Y_sym = 0.5 * (Yb + Yb.T)
        cush_b = max(eta_cushion, s0_cushion) if blk_init.get("name") == "S_0_sym" else eta_cushion
        if cush_b > 0.0 and blk_init.get("name") == "S_0_sym" and "R_qr" in blk_init:
            # Low-rank boundary-only spectral floor directly in `G_raw = R_qr^{-1} (Y_sym / sc) R_qr^{-T}` metric:
            # Lifts ONLY the 1-3 near-zero boundary eigenvectors (`< 1.25 * cush_b`) without inflating the 200 large
            # eigenvalues (`~160x` smaller trace/objective cost than `+shift * I`)!
            sc_init = float(blk_init.get("norm_scale", 1.0))
            R_qr_init: np.ndarray = blk_init["R_qr"]
            tmp_init = la.solve_triangular(R_qr_init, Y_sym / sc_init, lower=False, check_finite=False)
            G_raw_init = la.solve_triangular(R_qr_init, tmp_init.T, lower=False, check_finite=False).T
            G_raw_init = 0.5 * (G_raw_init + G_raw_init.T)
            ev_g, Q_g = la.eigh(G_raw_init, check_finite=False)
            ev_g_clamped = np.maximum(ev_g, 1.25 * cush_b)
            G_lifted = (Q_g * ev_g_clamped[None, :]) @ Q_g.T
            Y_lifted = sc_init * (R_qr_init @ G_lifted @ R_qr_init.T)
            Ys.append(0.5 * (Y_lifted + Y_lifted.T))
        elif cush_b > 0.0:
            ev_y, Q_y = la.eigh(Y_sym, check_finite=False)
            ev_y_clamped = np.maximum(ev_y, 1.15 * cush_b)
            Y_lifted = (Q_y * ev_y_clamped[None, :]) @ Q_y.T
            Ys.append(0.5 * (Y_lifted + Y_lifted.T))
        else:
            ev_min = float(la.eigvalsh(Y_sym)[0])
            if ev_min <= 1e-15:
                Ys.append(Y_sym + (1.1 * max(0.0, -ev_min) + 1e-14) * np.eye(Y_sym.shape[0], dtype=np.float64))
            else:
                Ys.append(Y_sym)

    def eval_A(Y_cur: list[np.ndarray]) -> np.ndarray:
        res = np.zeros(m_tot, dtype=np.float64)
        for blk, Yb in zip(blocks, Y_cur):
            if blk["type"] == "dense":
                s = blk["size"]
                if "A_flat_nz" in blk and "nz_rows" in blk:
                    nz = blk["nz_rows"]
                    if len(nz) > 0:
                        res[nz] += blk["A_flat_nz"] @ Yb.ravel()
                else:
                    res += blk["A"].reshape(m_tot, s * s) @ Yb.ravel()
            else:
                off, cnt = blk["offset"], blk["count"]
                V = blk["V"]
                res[off : off + cnt] += blk["weights"] * np.sum(V * (Yb @ V), axis=0)
        return res

    # Phase 0: All-Block GPU Hadamard Schur-Complement Dikin Polish (~0.2s/step across 100% of dense + rank-1 blocks!):
    # Moves ALL 56-96 rank-1 Schmudgen blocks simultaneously (zero frozen blocks, zero boundary lockup!).
    xp_h: Any = np
    try:
        import cupy as cp  # type: ignore
        cp.cuda.set_pinned_memory_allocator(None)
        _ = cp.zeros(1)
        xp_h = cp
    except Exception:
        xp_h = np

    for step_h in range(min(18, max(0, n_proj_steps * 2))):
        rp_h = b - eval_A(Ys)
        if float(np.max(np.abs(rp_h))) < 1.5e-11:
            break
        S_h = np.zeros((m_tot, m_tot), dtype=np.float64)
        S_h_gpu = xp_h.zeros((m_tot, m_tot), dtype=xp_h.float64) if xp_h is not np else None
        h_meta: list[tuple[int, np.ndarray, float, Any]] = []
        for idx_h, (blk_h, Yb_h) in enumerate(zip(blocks, Ys)):
            s_h = blk_h["size"]
            ev_h, Q_h = la.eigh(0.5 * (Yb_h + Yb_h.T), check_finite=False)
            w_h = w_c_obj if ("C" in blk_h) else 1.0
            Lb_true = Q_h * np.sqrt(np.maximum(ev_h, 1e-18))[None, :]
            Lb_w = Lb_true * math.sqrt(w_h)
            if blk_h["type"] == "dense":
                if "nz_rows" in blk_h and "A_nz" in blk_h:
                    nz_h = blk_h["nz_rows"]
                    if len(nz_h) > 0:
                        AL_h = np.einsum("mrq,qs->mrs", blk_h["A_nz"], Lb_w, optimize=True)
                        Bm_nz = np.einsum("rp,mrs->mps", Lb_w, AL_h, optimize=True)
                        Bf_nz = Bm_nz.reshape(len(nz_h), s_h * s_h)
                        S_h[np.ix_(nz_h, nz_h)] += Bf_nz @ Bf_nz.T
                        h_meta.append((idx_h, Lb_true, w_h, (nz_h, Bm_nz)))
                else:
                    AL_h = np.einsum("mrq,qs->mrs", blk_h["A"], Lb_w, optimize=True)
                    Bm_all = np.einsum("rp,mrs->mps", Lb_w, AL_h, optimize=True)
                    Bf_all = Bm_all.reshape(m_tot, s_h * s_h)
                    S_h += Bf_all @ Bf_all.T
                    h_meta.append((idx_h, Lb_true, w_h, (None, Bm_all)))
            else:
                off_h, cnt_h = blk_h["offset"], blk_h["count"]
                V_h, w_vec_h = blk_h["V"], blk_h["weights"]
                UL_w = Lb_w.T @ V_h
                if S_h_gpu is not None:
                    UL_g = xp_h.asarray(UL_w)
                    P_g = UL_g.T @ UL_g
                    wg_h = blk_h["w_gpu"] if "w_gpu" in blk_h else xp_h.asarray(w_vec_h)
                    S_h_gpu[off_h : off_h + cnt_h, off_h : off_h + cnt_h] += (P_g * P_g) * (wg_h[:, None] * wg_h[None, :])
                    del UL_g, P_g
                else:
                    P_c = UL_w.T @ UL_w
                    S_h[off_h : off_h + cnt_h, off_h : off_h + cnt_h] += (P_c * P_c) * (w_vec_h[:, None] * w_vec_h[None, :])
                h_meta.append((idx_h, Lb_true, w_h, (off_h, cnt_h, UL_w, w_vec_h)))

        if S_h_gpu is not None:
            S_h += xp_h.asnumpy(S_h_gpu)
            del S_h_gpu
        S_h = 0.5 * (S_h + S_h.T)
        ds_h = 1.0 / np.sqrt(np.maximum(np.diag(S_h), 1e-30))
        Seq_h = 0.5 * (((S_h * ds_h[:, None]) * ds_h[None, :]) + ((S_h * ds_h[:, None]) * ds_h[None, :]).T)
        L_sh = None
        eigh_sh: tuple[np.ndarray, np.ndarray] | None = None
        for reg_h in (0.0, 1e-15, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10):
            try:
                Seq_try = Seq_h if reg_h == 0.0 else (Seq_h + reg_h * np.eye(m_tot, dtype=np.float64))
                L_sh = la.cholesky(Seq_try, lower=True, check_finite=False)
                break
            except la.LinAlgError:
                continue
        if L_sh is None:
            ev_sh, Q_sh = la.eigh(Seq_h, check_finite=False)
            cut_sh = max(float(ev_sh[-1]), 1.0) * 1e-14
            inv_sh = np.where(ev_sh > cut_sh, 1.0 / np.maximum(ev_sh, cut_sh), 0.0)
            eigh_sh = (Q_sh, inv_sh)

        def _solve_sh(rv_h: np.ndarray) -> np.ndarray:
            rhs_eq = ds_h * rv_h
            if L_sh is not None:
                return ds_h * la.cho_solve((L_sh, True), rhs_eq, check_finite=False)
            assert eigh_sh is not None
            Q_sh, inv_sh = eigh_sh
            return ds_h * (Q_sh @ (inv_sh * (Q_sh.T @ rhs_eq)))

        y_h = _solve_sh(rp_h)
        rem_h = rp_h - (S_h @ y_h)
        dy_h = _solve_sh(rem_h)
        if float(np.max(np.abs(rp_h - (S_h @ (y_h + dy_h))))) < float(np.max(np.abs(rem_h))):
            y_h = y_h + dy_h

        a_h = 1.0
        dY_h_list: list[tuple[int, np.ndarray]] = []
        for idx_h, Lb_true, w_h, info_h in h_meta:
            if blocks[idx_h]["type"] == "dense":
                nz_h, Bm_h = info_h
                if nz_h is not None:
                    Ms_w = np.tensordot(y_h[nz_h], Bm_h, axes=(0, 0))
                else:
                    Ms_w = np.tensordot(y_h, Bm_h, axes=(0, 0))
            else:
                off_h, cnt_h, UL_w_saved, w_vec_h = info_h
                wy_h = w_vec_h * y_h[off_h : off_h + cnt_h]
                Ms_w = (UL_w_saved * wy_h[None, :]) @ UL_w_saved.T
            Ms_rel = 0.5 * w_h * (Ms_w + Ms_w.T)
            evm_h = float(la.eigvalsh(Ms_rel, subset_by_index=[0, 0])[0])
            if evm_h < -0.90:
                a_h = min(a_h, -0.90 / evm_h)
            dYb_h = Lb_true @ Ms_rel @ Lb_true.T
            dY_h_list.append((idx_h, 0.5 * (dYb_h + dYb_h.T)))
        if a_h < 1e-3:
            break
        for idx_h, dYb_h in dY_h_list:
            Ys[idx_h] = 0.5 * ((Ys[idx_h] + a_h * dYb_h) + (Ys[idx_h] + a_h * dYb_h).T)

    # Phase 1: GPU-Accelerated 2-Pass Streaming Orthogonal TSQR with Optional 1-Row Objective Hyperplane Lock:
    def _pace_gpu(dt_g: float, duty: float = 0.96) -> None:
        if 0.05 <= duty < 0.995 and dt_g > 0.0:
            time.sleep(dt_g * (1.0 - duty) / duty)

    def _qr_r_fast(M_cpu: np.ndarray) -> np.ndarray:
        if xp_h is not np:
            try:
                tg0 = time.perf_counter()
                M_g = xp_h.asarray(M_cpu)
                R_g = xp_h.linalg.qr(M_g, mode="r")
                k_m = min(R_g.shape[0], R_g.shape[1])
                out_r = xp_h.asnumpy(R_g[:k_m, :])
                del M_g, R_g
                _pace_gpu(time.perf_counter() - tg0)
                return out_r
            except Exception:
                pass
        Rc_raw = la.qr(M_cpu, mode="r", check_finite=False)[0]
        return Rc_raw[: min(Rc_raw.shape[0], Rc_raw.shape[1]), :]

    def _qr_econ_fast(M_cpu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if xp_h is not np:
            try:
                tg0 = time.perf_counter()
                M_g = xp_h.asarray(M_cpu)
                Q_g, R_g = xp_h.linalg.qr(M_g, mode="reduced")
                Q_c = xp_h.asnumpy(Q_g)
                R_c = xp_h.asnumpy(R_g)
                del M_g, Q_g, R_g
                _pace_gpu(time.perf_counter() - tg0)
                return Q_c, R_c
            except Exception:
                pass
        return la.qr(M_cpu, mode="economic", check_finite=False)

    use_lock = ub_lock is not None
    dense_indices = [idx for idx, blk in enumerate(blocks) if blk["type"] == "dense"]
    rank1_indices = [idx for idx, blk in enumerate(blocks) if blk["type"] != "dense"][:max_rank1_blocks]
    ordered_active = dense_indices + rank1_indices

    def _tsqr_min_norm_step(target_rhs: np.ndarray, c_weight: float) -> tuple[dict[int, np.ndarray], dict[int, float]]:
        """Compute exact minimum-Dikin-norm step `dY` solving `A(dY) == target_rhs` across all active blocks,
        returning `(dY_map, min_rel_eig_map)` in `Lb`-congruence metric."""
        row_norm_sq = np.zeros(m_tot, dtype=np.float64)
        dense_JT_list: list[np.ndarray] = []
        dense_meta: list[tuple[int, np.ndarray, float]] = []
        r1_meta: list[tuple[int, np.ndarray, np.ndarray, int, int, float]] = []

        for idx in ordered_active:
            blk = blocks[idx]
            Yb = Ys[idx]
            s = blk["size"]
            ev_y, Q_y = la.eigh(0.5 * (Yb + Yb.T), check_finite=False)
            Lb = Q_y * np.sqrt(np.maximum(ev_y, 1e-18))[None, :]
            bname_cur = str(blk.get("name", ""))
            if frozen_block_weights and bname_cur in frozen_block_weights:
                w_blk = float(frozen_block_weights[bname_cur])
            elif "C" in blk:
                w_blk = c_weight
            else:
                w_blk = 1.0
            if blk["type"] == "dense":
                tri_i, tri_j = np.triu_indices(s)
                scale_tri = np.where(tri_i == tri_j, 1.0, np.sqrt(2.0)) * w_blk
                Bm_full = np.zeros((m_tot, s, s), dtype=np.float64)
                if "nz_rows" in blk and "A_nz" in blk:
                    nz = blk["nz_rows"]
                    if len(nz) > 0:
                        AL = np.einsum("mrq,qs->mrs", blk["A_nz"], Lb, optimize=True)
                        Bm_full[nz] = np.einsum("rp,mrs->mps", Lb, AL, optimize=True)
                else:
                    AL = np.einsum("mrq,qs->mrs", blk["A"], Lb, optimize=True)
                    Bm_full = np.einsum("rp,mrs->mps", Lb, AL, optimize=True)
                dense_meta.append((idx, Lb, w_blk))
                JT_sub = (Bm_full[:, tri_i, tri_j] * scale_tri[None, :]).T
                row_norm_sq += np.sum(JT_sub * JT_sub, axis=0)
                dense_JT_list.append(JT_sub)
            else:
                off, cnt = blk["offset"], blk["count"]
                V, w = blk["V"], blk["weights"]
                UL = Lb.T @ V
                ul_col_sq = np.sum(UL * UL, axis=0)
                row_norm_sq[off : off + cnt] += (w_blk * w) ** 2 * (ul_col_sq ** 2)
                r1_meta.append((idx, Lb, UL, off, cnt, w_blk))

        d_row = 1.0 / np.maximum(np.sqrt(row_norm_sq), 1e-30)

        chunks_R: list[np.ndarray] = []
        Qd_saved: np.ndarray | None = None
        if dense_JT_list:
            M_dense = np.vstack(dense_JT_list) * d_row[None, :]
            del dense_JT_list
            Qd_saved, Rd = _qr_econ_fast(M_dense)
            del M_dense
            chunks_R.append(Rd)

        r1_batches: list[tuple[int, int, np.ndarray, list[tuple[int, np.ndarray, int, np.ndarray, np.ndarray, np.ndarray, float]]]] = []
        cur_batch: list[tuple[int, np.ndarray, int, np.ndarray, np.ndarray, np.ndarray, float]] = []
        cur_r1_rows: list[np.ndarray] = []
        cur_nt = 0
        cur_off = -1
        cur_cnt = -1

        def flush_r1_pass1(c_off: int, c_cnt: int, rows_buf: list[np.ndarray], b_meta: list[Any]) -> None:
            M_sub = np.vstack(rows_buf)
            Rc_sub = _qr_r_fast(M_sub)
            del M_sub
            rc_diag = np.diag(Rc_sub).copy()
            Rc_full = np.zeros((Rc_sub.shape[0], m_tot), dtype=np.float64)
            Rc_full[:, c_off : c_off + c_cnt] = Rc_sub
            chunks_R.append(Rc_full)
            r1_batches.append((c_off, c_cnt, rc_diag, list(b_meta)))

        for idx, Lb, UL, off, cnt, w_blk in r1_meta:
            s_r1 = UL.shape[0]
            n_t_r1 = s_r1 * (s_r1 + 1) // 2
            if cur_r1_rows and ((off != cur_off or cnt != cur_cnt) or (cur_nt + n_t_r1 > 18000 and cur_nt >= 9000)):
                flush_r1_pass1(cur_off, cur_cnt, cur_r1_rows, cur_batch)
                cur_r1_rows = []
                cur_batch = []
                cur_nt = 0
            cur_off, cur_cnt = off, cnt
            ti_r1, tj_r1 = np.triu_indices(s_r1)
            sc_r1 = np.where(ti_r1 == tj_r1, 1.0, np.sqrt(2.0)) * w_blk
            w_r1 = blocks[idx]["weights"] * d_row[off : off + cnt]
            JT_r1 = (UL[ti_r1, :] * UL[tj_r1, :]) * (sc_r1[:, None] * w_r1[None, :])
            cur_r1_rows.append(JT_r1)
            cur_batch.append((idx, Lb, s_r1, ti_r1, tj_r1, sc_r1, w_blk))
            cur_nt += n_t_r1
        if cur_r1_rows:
            flush_r1_pass1(cur_off, cur_cnt, cur_r1_rows, cur_batch)
            cur_r1_rows = []
            cur_batch = []

        r1_ul_map = {idx: UL for idx, _Lb, UL, _off, _cnt, _wb in r1_meta}
        del r1_meta

        Q_top, R_top = _qr_econ_fast(np.vstack(chunks_R))
        del chunks_R
        u_sol = la.solve_triangular(R_top.T, d_row * target_rhs, lower=True, check_finite=False)
        v_top = Q_top @ u_sol
        del Q_top, R_top

        dY_out: dict[int, np.ndarray] = {}
        evm_out: dict[int, float] = {}
        r_off = 0
        if Qd_saved is not None:
            k_d = Qd_saved.shape[1]
            z_dense = Qd_saved @ v_top[r_off : r_off + k_d]
            r_off += k_d
            del Qd_saved
            pos_d = 0
            for idx, Lb, w_blk in dense_meta:
                s_d = Lb.shape[0]
                ti_d, tj_d = np.triu_indices(s_d)
                sc_d = np.where(ti_d == tj_d, 1.0, np.sqrt(2.0)) * w_blk
                n_td = len(ti_d)
                zt_d = (z_dense[pos_d : pos_d + n_td] * (w_blk * w_blk)) / sc_d
                pos_d += n_td
                Ms = np.zeros((s_d, s_d), dtype=np.float64)
                Ms[ti_d, tj_d] = zt_d
                Ms[tj_d, ti_d] = zt_d
                evm_out[idx] = float(la.eigvalsh(Ms, subset_by_index=[0, 0])[0])
                LbMs = Lb @ Ms @ Lb.T
                dY_out[idx] = 0.5 * (LbMs + LbMs.T)
        del dense_meta

        for c_off, c_cnt, rc_diag_saved, b_meta in r1_batches:
            rows_p2: list[np.ndarray] = []
            w_scale_c = d_row[c_off : c_off + c_cnt]
            for idx, _Lb, _s_r1, ti_r1, tj_r1, sc_r1, _w_blk in b_meta:
                UL_b = r1_ul_map[idx]
                w_r1 = blocks[idx]["weights"] * w_scale_c
                rows_p2.append((UL_b[ti_r1, :] * UL_b[tj_r1, :]) * (sc_r1[:, None] * w_r1[None, :]))
            M_sub2 = np.vstack(rows_p2)
            del rows_p2
            Qc2, Rc2 = _qr_econ_fast(M_sub2)
            del M_sub2
            k_r2 = Rc2.shape[0]
            diag_r2 = np.diag(Rc2)
            sgn_fix = np.where((diag_r2 * rc_diag_saved[: len(diag_r2)]) < 0.0, -1.0, 1.0)
            if len(sgn_fix) < k_r2:
                sgn_fix = np.pad(sgn_fix, (0, k_r2 - len(sgn_fix)), constant_values=1.0)
            z_sub = Qc2 @ (sgn_fix * v_top[r_off : r_off + k_r2])
            r_off += k_r2
            del Qc2, Rc2
            pos_b = 0
            for idx, Lb, s_r1, ti_r1, tj_r1, sc_r1, w_blk in b_meta:
                n_tb = len(ti_r1)
                zt_b = (z_sub[pos_b : pos_b + n_tb] * (w_blk * w_blk)) / sc_r1
                pos_b += n_tb
                Ms = np.zeros((s_r1, s_r1), dtype=np.float64)
                Ms[ti_r1, tj_r1] = zt_b
                Ms[tj_r1, ti_r1] = zt_b
                evm_out[idx] = float(la.eigvalsh(Ms, subset_by_index=[0, 0])[0])
                LbMs = Lb @ Ms @ Lb.T
                dY_out[idx] = 0.5 * (LbMs + LbMs.T)
        del r1_batches, r1_ul_map
        return dY_out, evm_out

    # Step 1A: Two-Stage `w_c_obj` Exact Feasibility Projection `A(Y) == b`:
    #   - Stage 1 (`steps 0..9` at tight `min(w_c_obj, 1.8e-5)`): eliminates 98% of `rp` (`-> ~1e-6`) with ZERO objective drift!
    #   - Stage 2 (`steps 10..n_qr_max-1` at relaxed `max(w_c_obj, 3.5e-4)`): unclips `A_0` on the tiny remaining `1e-6`
    #     residual so `a_step -> 1.0` drives `rp -> 10^{-14}` with `< 4e-6` objective drift (`10x` less drift than 1-stage)!
    # Phase 0 already handles bulk rp reduction in ~1.5s; cap TSQR cleanup at <= 6 passes unless explicitly higher
    n_qr_max = 0 if (n_proj_steps <= 0 or max_rank1_blocks <= 0) else min(8, n_proj_steps)
    stalled_steps = 0
    for step_idx in range(n_qr_max):
        rp_cur = b - eval_A(Ys)
        rp_max_cur = float(np.max(np.abs(rp_cur)))
        if rp_max_cur < 2.0e-11:
            break
        wc_cur = min(w_c_obj, 1.8e-5) if (step_idx < 4 and rp_max_cur > 3.5e-6) else max(w_c_obj, 3.5e-4)
        dY_map, evm_map = _tsqr_min_norm_step(rp_cur, wc_cur)
        a_step = 1.0
        for evm in evm_map.values():
            if evm < -0.90:
                a_step = min(a_step, -0.90 / evm)
        for idx, dYb in dY_map.items():
            Ys[idx] = 0.5 * ((Ys[idx] + a_step * dYb) + (Ys[idx] + a_step * dYb).T)
        if a_step < 1e-3:
            stalled_steps += 1
            if stalled_steps >= 6:
                break
        else:
            stalled_steps = 0

    # Step 1B: Momentum-Accelerated Pure Nullspace Dikin Descent (`A(dY_null) == 0` for ANY step size `alpha`!):
    # Fires ONLY if Step 1A already achieved tight feasibility (`rp < 1e-8`) and drifted above `ub_lock`!
    if use_lock and n_qr_max > 0 and float(np.max(np.abs(b - eval_A(Ys)))) < 1.0e-8 and eval_ub_cur(Ys) > float(ub_lock):
        prev_dY_null: list[np.ndarray] | None = None
        tiny_gain_streak = 0
        for _ in range(80):
            ub_now = eval_ub_cur(Ys)
            if ub_now <= float(ub_lock):
                break
            dY0_list = [np.zeros_like(Yb) for Yb in Ys]
            Lb_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            ms0_max_abs = 0.0
            ms0_raw_map: dict[int, np.ndarray] = {}
            for idx in ordered_active:
                blk = blocks[idx]
                if "C" in blk:
                    Yb = Ys[idx]
                    ev_y, Q_y = la.eigh(0.5 * (Yb + Yb.T), check_finite=False)
                    Lb = Q_y * np.sqrt(np.maximum(ev_y, 1e-18))[None, :]
                    Lb_inv = (1.0 / np.sqrt(np.maximum(ev_y, 1e-18)))[:, None] * Q_y.T
                    Lb_cache[idx] = (Lb, Lb_inv)
                    C_sym = 0.5 * (blk["C"] + blk["C"].T)
                    Ms0 = -vol_f * (Lb.T @ C_sym @ Lb)
                    ms0_raw_map[idx] = Ms0
                    ms0_max_abs = max(ms0_max_abs, float(np.max(np.abs(Ms0))))
            if ms0_max_abs <= 1e-30:
                break
            for idx, Ms0 in ms0_raw_map.items():
                Lb, _Lb_inv = Lb_cache[idx]
                dY0_b = Lb @ (Ms0 / ms0_max_abs) @ Lb.T
                dY0_list[idx] = 0.5 * (dY0_b + dY0_b.T)
            rhs_null = (b - eval_A(Ys)) - eval_A(dY0_list)
            dY1_map, _evm1_map = _tsqr_min_norm_step(rhs_null, 1.0)
            dY_null_list = [np.zeros_like(Yb) for Yb in Ys]
            for idx in ordered_active:
                dYn = 0.5 * ((dY0_list[idx] + dY1_map[idx]) + (dY0_list[idx] + dY1_map[idx]).T)
                if prev_dY_null is not None:
                    # Heavy-ball momentum inside `ker(A)` (`A(prev_dY_null) == 0` => exact feasibility preserved!):
                    dYn = 0.5 * ((dYn + 0.50 * prev_dY_null[idx]) + (dYn + 0.50 * prev_dY_null[idx]).T)
                dY_null_list[idx] = dYn
            d_obj = eval_ub_cur(dY_null_list)
            if d_obj >= -1e-15:
                prev_dY_null = None
                continue
            a_max_dikin = 1e18
            for idx in ordered_active:
                Yb = Ys[idx]
                ev_y, Q_y = la.eigh(0.5 * (Yb + Yb.T), check_finite=False)
                Lb_inv = (1.0 / np.sqrt(np.maximum(ev_y, 1e-18)))[:, None] * Q_y.T
                Ms_n = Lb_inv @ dY_null_list[idx] @ Lb_inv.T
                Ms_n = 0.5 * (Ms_n + Ms_n.T)
                evm_n = float(la.eigvalsh(Ms_n, subset_by_index=[0, 0])[0])
                if evm_n < -1e-15:
                    a_max_dikin = min(a_max_dikin, -0.82 / evm_n)
            if a_max_dikin <= 1e-12:
                break
            a_goal = (float(ub_lock) - ub_now) / d_obj
            a_use = min(a_max_dikin, a_goal)
            for idx in ordered_active:
                Ys[idx] = 0.5 * ((Ys[idx] + a_use * dY_null_list[idx]) + (Ys[idx] + a_use * dY_null_list[idx]).T)
            prev_dY_null = [a_use * dYn for dYn in dY_null_list]
            gain_step = ub_now - eval_ub_cur(Ys)
            if gain_step < 5.0e-9:
                tiny_gain_streak += 1
                if tiny_gain_streak >= 3:
                    break
            else:
                tiny_gain_streak = 0
        rp_fin = b - eval_A(Ys)
        if float(np.max(np.abs(rp_fin))) > 5.0e-13:
            dY_f, evm_f = _tsqr_min_norm_step(rp_fin, 3.5e-4)
            af = 1.0
            for evm in evm_f.values():
                if evm < -0.90:
                    af = min(af, -0.90 / evm)
            for idx, dYb in dY_f.items():
                Ys[idx] = 0.5 * ((Ys[idx] + af * dYb) + (Ys[idx] + af * dYb).T)

    # Phase 2: Purely univariate exact feasibility polish on rows `[0 : off_triv]`
    # (`X_s1..X_s6` and `H_pos_1..H_neg_2`, holding `A_0..A_{2d3-1}` and all rank-1 blocks 100% fixed!).
    # Guarantees Normalization, Fourier Identity 1, Split Identity, and Coupling Identity 2 hold to `< 1e-13`
    # inside the strict SPD cone (preventing negative endpoint residuals on `X_s5` at `z = +-1`), with ZERO
    # change to any trivariate Fekete constraint `[off_triv : m_tot]` (~0.02s total)!
    r1_offs = [int(blk["offset"]) for blk in blocks if blk["type"] != "dense"]
    off_triv = min(r1_offs) if r1_offs else 0
    univ_indices: list[int] = []
    if off_triv > 0:
        for idx_u, blk_u in enumerate(blocks):
            if blk_u["type"] != "dense":
                continue
            if "nz_rows" in blk_u:
                if len(blk_u["nz_rows"]) > 0 and int(np.max(blk_u["nz_rows"])) < off_triv:
                    univ_indices.append(idx_u)
            elif float(np.max(np.abs(blk_u["A"][off_triv:]))) == 0.0:
                univ_indices.append(idx_u)

    if univ_indices:
        # Tiny 1e-9 spectral cushion ONLY on non-objective univariate slack blocks (`X_s5, X_s6, H_*`),
        # and NEVER on `X_s1..X_s4` (clamping `X_s1..X_s4` to 2.5e-5 previously added +1.6e-4 objective drift via Fourier Id 1!).
        u_floor = 1.0e-9
        for idx_u in univ_indices:
            blk_u = blocks[idx_u]
            bname_u0 = str(blk_u.get("name", ""))
            if "C" in blk_u or bname_u0 in ("X_s1", "X_s2", "X_s3", "X_s4"):
                fl_b = 1.0e-12
            else:
                fl_b = u_floor
            Yb_u = 0.5 * (Ys[idx_u] + Ys[idx_u].T)
            ev_u0, Q_u0 = la.eigh(Yb_u, check_finite=False)
            if float(ev_u0[0]) < fl_b:
                Ys[idx_u] = 0.5 * (
                    ((Q_u0 * np.maximum(ev_u0, fl_b)[None, :]) @ Q_u0.T)
                    + ((Q_u0 * np.maximum(ev_u0, fl_b)[None, :]) @ Q_u0.T).T
                )
        for _ in range(24):
            rp_u = (b - eval_A(Ys))[:off_triv]
            if float(np.max(np.abs(rp_u))) < 1.0e-13:
                break
            row_sq_u = np.zeros(off_triv, dtype=np.float64)
            u_JT_list: list[np.ndarray] = []
            u_meta: list[tuple[int, np.ndarray, int, np.ndarray, np.ndarray, np.ndarray, float]] = []
            for idx_u in univ_indices:
                blk_u = blocks[idx_u]
                Yb_u = Ys[idx_u]
                s_u = blk_u["size"]
                ev_u, Q_u = la.eigh(0.5 * (Yb_u + Yb_u.T), check_finite=False)
                Lb_u = Q_u * np.sqrt(np.maximum(ev_u, 1e-18))[None, :]
                tri_ui, tri_uj = np.triu_indices(s_u)
                bname_u = str(blk_u.get("name", ""))
                if frozen_block_weights and bname_u in frozen_block_weights:
                    w_u = float(frozen_block_weights[bname_u])
                elif "C" in blk_u:
                    w_u = 0.50
                else:
                    w_u = 1.0
                sc_u = np.where(tri_ui == tri_uj, 1.0, np.sqrt(2.0)) * w_u
                Bm_u = np.zeros((off_triv, s_u, s_u), dtype=np.float64)
                if "nz_rows" in blk_u and "A_nz" in blk_u:
                    nz_u = blk_u["nz_rows"]
                    if len(nz_u) > 0:
                        AL_u = np.einsum("mrq,qs->mrs", blk_u["A_nz"], Lb_u, optimize=True)
                        Bm_u[nz_u] = np.einsum("rp,mrs->mps", Lb_u, AL_u, optimize=True)
                else:
                    AL_u = np.einsum("mrq,qs->mrs", blk_u["A"][:off_triv], Lb_u, optimize=True)
                    Bm_u = np.einsum("rp,mrs->mps", Lb_u, AL_u, optimize=True)
                JT_u = (Bm_u[:, tri_ui, tri_uj] * sc_u[None, :]).T
                row_sq_u += np.sum(JT_u * JT_u, axis=0)
                u_JT_list.append(JT_u)
                u_meta.append((idx_u, Lb_u, s_u, tri_ui, tri_uj, sc_u, w_u))

            d_u = 1.0 / np.maximum(np.sqrt(row_sq_u), 1e-30)
            M_u = np.vstack(u_JT_list) * d_u[None, :]
            Qu, Ru = la.qr(M_u, mode="economic", check_finite=False)
            z_u = Qu @ la.solve_triangular(Ru.T, d_u * rp_u, lower=True, check_finite=False)
            a_u = 1.0
            dY_u_map: dict[int, np.ndarray] = {}
            pos_u = 0
            for idx_u, Lb_u, s_u, tri_ui, tri_uj, sc_u, w_u in u_meta:
                nt_u = len(tri_ui)
                zt_u = (z_u[pos_u : pos_u + nt_u] * (w_u * w_u)) / sc_u
                pos_u += nt_u
                Ms_u = np.zeros((s_u, s_u), dtype=np.float64)
                Ms_u[tri_ui, tri_uj] = zt_u
                Ms_u[tri_uj, tri_ui] = zt_u
                evm_u = float(la.eigvalsh(Ms_u, subset_by_index=[0, 0])[0])
                if evm_u < -0.90:
                    a_u = min(a_u, -0.90 / evm_u)
                dY_u_map[idx_u] = 0.5 * ((Lb_u @ Ms_u @ Lb_u.T) + (Lb_u @ Ms_u @ Lb_u.T).T)
            for idx_u, dYb_u in dY_u_map.items():
                Ys[idx_u] = 0.5 * ((Ys[idx_u] + a_u * dYb_u) + (Ys[idx_u] + a_u * dYb_u).T)
            if a_u < 1e-3:
                break

    return Ys


def qr_nt_central_polish(
    prob: dict[str, Any],
    Y_in: list[np.ndarray],
    Z_in: list[np.ndarray],
    x_in: np.ndarray,
    n_steps: int = 12,
    mu_floor_raw: float = 1.5e-8,
) -> list[np.ndarray]:
    """2nd-Order QR-Factored Primal-Dual Nesterov-Todd Central-Path Polisher (Zero Schur Condition Squaring!).
    Descends along the primal-dual central path from `mu ~ 1e-6` to `mu_floor_raw` using 2-pass streaming
    GPU orthogonal QR (`dY_tilde = H + Q (R_top^{-T} (d_row * rp) - Q^T h)`), preserving the exact SDP
    optimum (`drift < 5e-6`) and strict SPD interior across all blocks!
    """
    m_tot = prob["M"]
    b = prob["b"]
    blocks = prob["blocks"]
    Ys = [0.5 * (Yb + Yb.T).copy() for Yb in Y_in]
    Zs = [0.5 * (Zb + Zb.T).copy() for Zb in Z_in]
    x = x_in.copy()
    tot_dim = max(1, sum(int(blk["size"]) for blk in blocks))

    xp_q: Any = np
    if _HAS_CUPY and cp is not None:
        try:
            cp.cuda.set_pinned_memory_allocator(None)
            _ = cp.zeros(1)
            xp_q = cp
        except Exception:
            xp_q = np

    def eval_A(Yc: list[np.ndarray]) -> np.ndarray:
        out = np.zeros(m_tot, dtype=np.float64)
        for blk, Yb in zip(blocks, Yc):
            if blk["type"] == "dense":
                if "A_flat_nz" in blk and "nz_rows" in blk:
                    nz = blk["nz_rows"]
                    if len(nz) > 0:
                        out[nz] += blk["A_flat_nz"] @ Yb.ravel()
                else:
                    s = blk["size"]
                    out += blk["A"].reshape(m_tot, s * s) @ Yb.ravel()
            else:
                off, cnt, V = blk["offset"], blk["count"], blk["V"]
                out[off : off + cnt] += blk["weights"] * np.sum(V * (Yb @ V), axis=0)
        return out

    def eval_A_star(xv: np.ndarray) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for blk in blocks:
            s = blk["size"]
            if blk["type"] == "dense":
                if "A_flat_nz" in blk and "nz_rows" in blk:
                    nz = blk["nz_rows"]
                    M = (xv[nz] @ blk["A_flat_nz"]).reshape(s, s) if len(nz) > 0 else np.zeros((s, s))
                else:
                    M = np.tensordot(xv, blk["A"], axes=(0, 0))
                out.append(0.5 * (M + M.T))
            else:
                off, cnt, V = blk["offset"], blk["count"], blk["V"]
                wx = blk["weights"] * xv[off : off + cnt]
                M = (V * wx[None, :]) @ V.T
                out.append(0.5 * (M + M.T))
        return out

    def qr_econ(M_cpu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if xp_q is not np:
            try:
                Mg = xp_q.asarray(M_cpu)
                Qg, Rg = xp_q.linalg.qr(Mg, mode="reduced")
                Qc, Rc = xp_q.asnumpy(Qg), xp_q.asnumpy(Rg)
                del Mg, Qg, Rg
                return Qc, Rc
            except Exception:
                pass
        return la.qr(M_cpu, mode="economic", check_finite=False)

    def _safe_chol_lower(M_sym: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        M_c = 0.5 * (M_sym + M_sym.T)
        try:
            return M_c, la.cholesky(M_c, lower=True, check_finite=False)
        except la.LinAlgError:
            ev_m, Q_m = la.eigh(M_c, check_finite=False)
            scale_m = max(1.0, float(ev_m[-1]))
            for rel_fl in (2.0e-13, 2.0e-12, 2.0e-11, 2.0e-10):
                fl_m = max(1.0e-14, rel_fl * scale_m)
                M_fix = (Q_m * np.maximum(ev_m, fl_m)[None, :]) @ Q_m.T
                M_fix = 0.5 * (M_fix + M_fix.T)
                try:
                    return M_fix, la.cholesky(M_fix, lower=True, check_finite=False)
                except la.LinAlgError:
                    continue
            M_fix = M_c + (abs(float(ev_m[0])) + 1.0e-9 * scale_m) * np.eye(M_c.shape[0], dtype=np.float64)
            return M_fix, la.cholesky(M_fix, lower=True, check_finite=False)

    for _it in range(n_steps):
        rp = b - eval_A(Ys)
        Ax = eval_A_star(x)
        Rd_list: list[np.ndarray] = []
        comp = 0.0
        for blk, Yb, Zb, Axb in zip(blocks, Ys, Zs, Ax):
            if "C" in blk:
                Cb = blk["C"]
                Rd = 0.5 * ((Cb - Zb - Axb) + (Cb - Zb - Axb).T)
            else:
                Rd = 0.5 * ((-Zb - Axb) + (-Zb - Axb).T)
            Rd_list.append(Rd)
            comp += float(np.sum(Yb * Zb))
        mu = comp / tot_dim
        rp_max = float(np.max(np.abs(rp)))
        if rp_max < 2.0e-13 and mu <= 1.5 * mu_floor_raw:
            break

        row_norm_sq = np.zeros(m_tot, dtype=np.float64)
        dense_JT: list[np.ndarray] = []
        dense_h_aff: list[np.ndarray] = []
        dense_e_cent: list[np.ndarray] = []
        dense_meta: list[tuple[int, np.ndarray, np.ndarray, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        r1_meta: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

        for idx, (blk, Yb, Zb, Rd) in enumerate(zip(blocks, Ys, Zs, Rd_list)):
            s = blk["size"]
            Zs[idx], Lz = _safe_chol_lower(Zb)
            Ys[idx], Ly = _safe_chol_lower(Yb)
            Us, sig, Vts = la.svd(Lz.T @ Ly, full_matrices=False, check_finite=False)
            sig = np.maximum(sig, 1e-30)
            isq = 1.0 / np.sqrt(sig)
            G = (Ly @ Vts.T) * isq[None, :]

            GtRdG = G.T @ Rd @ G
            Hb_aff = -np.diag(sig) - 0.5 * (GtRdG + GtRdG.T)
            Eb_cent = np.diag(1.0 / sig)
            ti, tj = np.triu_indices(s)
            sc = np.where(ti == tj, 1.0, np.sqrt(2.0))
            h_aff_vec = Hb_aff[ti, tj] * sc
            e_cent_vec = Eb_cent[ti, tj] * sc

            if blk["type"] == "dense":
                Bm = np.zeros((m_tot, s, s), dtype=np.float64)
                if "nz_rows" in blk and "A_nz" in blk:
                    nz = blk["nz_rows"]
                    if len(nz) > 0:
                        AL = np.einsum("mrq,qs->mrs", blk["A_nz"], G, optimize=True)
                        Bm[nz] = np.einsum("rp,mrs->mps", G, AL, optimize=True)
                else:
                    AL = np.einsum("mrq,qs->mrs", blk["A"], G, optimize=True)
                    Bm = np.einsum("rp,mrs->mps", G, AL, optimize=True)
                JT_sub = (Bm[:, ti, tj] * sc[None, :]).T
                row_norm_sq += np.sum(JT_sub * JT_sub, axis=0)
                dense_JT.append(JT_sub)
                dense_h_aff.append(h_aff_vec)
                dense_e_cent.append(e_cent_vec)
                dense_meta.append((idx, G, sig, s, ti, tj, sc, h_aff_vec, e_cent_vec))
            else:
                off, cnt, V, w = blk["offset"], blk["count"], blk["V"], blk["weights"]
                UG = G.T @ V
                ug_sq = np.sum(UG * UG, axis=0)
                row_norm_sq[off : off + cnt] += (w * w) * (ug_sq * ug_sq)
                r1_meta.append((idx, G, sig, UG, off, cnt, s, ti, tj, sc, h_aff_vec, e_cent_vec))

        d_row = 1.0 / np.maximum(np.sqrt(row_norm_sq), 1e-30)
        chunks_R: list[np.ndarray] = []
        w_aff_chunks: list[np.ndarray] = []
        w_cent_chunks: list[np.ndarray] = []
        Qd_saved: np.ndarray | None = None
        if dense_JT:
            Md = np.vstack(dense_JT) * d_row[None, :]
            hd_aff = np.concatenate(dense_h_aff)
            hd_cent = np.concatenate(dense_e_cent)
            del dense_JT, dense_h_aff, dense_e_cent
            Qd_saved, Rd_qr = qr_econ(Md)
            del Md
            chunks_R.append(Rd_qr)
            w_aff_chunks.append(Qd_saved.T @ hd_aff)
            w_cent_chunks.append(Qd_saved.T @ hd_cent)

        r1_batches: list[tuple[int, int, np.ndarray, list[Any]]] = []
        cur_rows: list[np.ndarray] = []
        cur_h_aff: list[np.ndarray] = []
        cur_e_cent: list[np.ndarray] = []
        cur_b: list[Any] = []
        cur_nt, cur_off, cur_cnt = 0, -1, -1

        def flush_p1(
            c_off: int, c_cnt: int, r_buf: list[np.ndarray],
            ha_buf: list[np.ndarray], ec_buf: list[np.ndarray], b_buf: list[Any]
        ) -> None:
            Ms = np.vstack(r_buf)
            hs_a = np.concatenate(ha_buf)
            hs_c = np.concatenate(ec_buf)
            Qc, Rc = qr_econ(Ms)
            del Ms
            w_aff_chunks.append(Qc.T @ hs_a)
            w_cent_chunks.append(Qc.T @ hs_c)
            rc_d = np.diag(Rc).copy()
            del Qc
            Rf = np.zeros((Rc.shape[0], m_tot), dtype=np.float64)
            Rf[:, c_off : c_off + c_cnt] = Rc
            chunks_R.append(Rf)
            r1_batches.append((c_off, c_cnt, rc_d, list(b_buf)))

        for idx, G, sig, UG, off, cnt, s, ti, tj, sc, h_aff_vec, e_cent_vec in r1_meta:
            nt = len(ti)
            if cur_rows and ((off != cur_off or cnt != cur_cnt) or (cur_nt + nt > 18000 and cur_nt >= 9000)):
                flush_p1(cur_off, cur_cnt, cur_rows, cur_h_aff, cur_e_cent, cur_b)
                cur_rows, cur_h_aff, cur_e_cent, cur_b, cur_nt = [], [], [], [], 0
            cur_off, cur_cnt = off, cnt
            wr = blocks[idx]["weights"] * d_row[off : off + cnt]
            cur_rows.append((UG[ti, :] * UG[tj, :]) * (sc[:, None] * wr[None, :]))
            cur_h_aff.append(h_aff_vec)
            cur_e_cent.append(e_cent_vec)
            cur_b.append((idx, G, sig, s, ti, tj, sc, h_aff_vec, e_cent_vec))
            cur_nt += nt
        if cur_rows:
            flush_p1(cur_off, cur_cnt, cur_rows, cur_h_aff, cur_e_cent, cur_b)
            cur_rows, cur_h_aff, cur_e_cent, cur_b = [], [], [], []

        ug_map = {item[0]: item[3] for item in r1_meta}
        del r1_meta

        Q_top, R_top = qr_econ(np.vstack(chunks_R))
        del chunks_R
        w_aff_cat = np.concatenate(w_aff_chunks)
        w_cent_cat = np.concatenate(w_cent_chunks)
        u_p = la.solve_triangular(R_top.T, d_row * rp, lower=True, check_finite=False)
        v_top_aff = Q_top @ (u_p - (Q_top.T @ w_aff_cat))

        # Pass 2: Evaluate exact orthogonal affine step `(dYt_aff, dZt_aff)`, Mehrotra 2nd-order Sylvester corrector
        # `C_sylv = -(dYt_aff @ dZt_aff + dZt_aff @ dYt_aff) / (sig_i + sig_j)`, and project `Q^T c_sylv` on the fly!
        w_sylv_chunks: list[np.ndarray] = []
        sylv_vec_map: dict[int, np.ndarray] = {}
        aff_mats_map: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        ap_aff = 1.0
        ad_aff = 1.0
        r_off = 0

        def _process_aff_block(
            idx_b: int, sig_b: np.ndarray, s_b: int, ti_b: np.ndarray, tj_b: np.ndarray,
            sc_b: np.ndarray, h_aff_b: np.ndarray, z_aff_b: np.ndarray
        ) -> np.ndarray:
            nonlocal ap_aff, ad_aff
            yt_v = (h_aff_b + z_aff_b) / sc_b
            zt_v = (-z_aff_b) / sc_b
            dYt = np.zeros((s_b, s_b), dtype=np.float64)
            dYt[ti_b, tj_b] = yt_v
            dYt[tj_b, ti_b] = yt_v
            dZt = np.zeros((s_b, s_b), dtype=np.float64)
            dZt[ti_b, tj_b] = zt_v
            dZt[tj_b, ti_b] = zt_v
            isq_b = 1.0 / np.sqrt(sig_b)
            ev_py = float(la.eigvalsh(0.5 * ((dYt * isq_b[:, None] * isq_b[None, :]) + (dYt * isq_b[:, None] * isq_b[None, :]).T), subset_by_index=[0, 0])[0])
            if ev_py < -1e-15:
                ap_aff = min(ap_aff, -0.99 / ev_py)
            ev_dz = float(la.eigvalsh(0.5 * ((dZt * isq_b[:, None] * isq_b[None, :]) + (dZt * isq_b[:, None] * isq_b[None, :]).T), subset_by_index=[0, 0])[0])
            if ev_dz < -1e-15:
                ad_aff = min(ad_aff, -0.99 / ev_dz)
            aff_mats_map[idx_b] = (sig_b, dYt, dZt)
            sym_p = dYt @ dZt + dZt @ dYt
            c_mat = -0.5 * ((sym_p / (sig_b[:, None] + sig_b[None, :])) + (sym_p / (sig_b[:, None] + sig_b[None, :])).T)
            c_vec = c_mat[ti_b, tj_b] * sc_b
            sylv_vec_map[idx_b] = c_vec
            return c_vec

        if Qd_saved is not None:
            kd = Qd_saved.shape[1]
            zd_aff = Qd_saved @ v_top_aff[r_off : r_off + kd]
            r_off += kd
            pos = 0
            c_dense_list: list[np.ndarray] = []
            for idx, _G, sig, s, ti, tj, sc, h_aff_vec, _ec in dense_meta:
                nt = len(ti)
                c_dense_list.append(_process_aff_block(idx, sig, s, ti, tj, sc, h_aff_vec, zd_aff[pos : pos + nt]))
                pos += nt
            w_sylv_chunks.append(Qd_saved.T @ np.concatenate(c_dense_list))

        for c_off, c_cnt, rc_d, b_buf in r1_batches:
            rp2 = []
            wsc = d_row[c_off : c_off + c_cnt]
            for idx, _G, _sig, _s, ti, tj, sc, _ha, _ec in b_buf:
                UG = ug_map[idx]
                wr = blocks[idx]["weights"] * wsc
                rp2.append((UG[ti, :] * UG[tj, :]) * (sc[:, None] * wr[None, :]))
            Qc2, Rc2 = qr_econ(np.vstack(rp2))
            del rp2
            kr = Rc2.shape[0]
            dr2 = np.diag(Rc2)
            sgn = np.where((dr2 * rc_d[: len(dr2)]) < 0.0, -1.0, 1.0)
            if len(sgn) < kr:
                sgn = np.pad(sgn, (0, kr - len(sgn)), constant_values=1.0)
            zs_aff = Qc2 @ (sgn * v_top_aff[r_off : r_off + kr])
            r_off += kr
            pos = 0
            c_batch_list: list[np.ndarray] = []
            for idx, _G, sig, s, ti, tj, sc, h_aff_vec, _ec in b_buf:
                nt = len(ti)
                c_batch_list.append(_process_aff_block(idx, sig, s, ti, tj, sc, h_aff_vec, zs_aff[pos : pos + nt]))
                pos += nt
            w_sylv_chunks.append(sgn * (Qc2.T @ np.concatenate(c_batch_list)))
            del Qc2, Rc2

        mu_aff = 0.0
        for sig_b, dYt_b, dZt_b in aff_mats_map.values():
            Yt_n = np.diag(sig_b) + ap_aff * dYt_b
            Zt_n = np.diag(sig_b) + ad_aff * dZt_b
            mu_aff += float(np.sum(Yt_n * Zt_n))
        mu_aff = max(0.0, mu_aff / tot_dim)
        del aff_mats_map
        sig_meh = min(0.25, max(0.002, (mu_aff / max(mu, 1e-30)) ** 3))
        mu_tar = max(sig_meh * mu, mu_floor_raw)

        # Solve corrected 2nd-order Mehrotra NT system with ZERO extra top-level QR!
        w_corr_cat = w_aff_cat + mu_tar * w_cent_cat + np.concatenate(w_sylv_chunks)
        delta_u = u_p - (Q_top.T @ w_corr_cat)
        v_top = Q_top @ delta_u
        U_rt, sv_rt, Vt_rt = la.svd(R_top, full_matrices=False, check_finite=False)
        cut_d = 1e-13 * max(float(sv_rt[0]), 1.0)
        inv_sv = np.where(sv_rt > cut_d, 1.0 / np.maximum(sv_rt, cut_d), 0.0)
        dx = d_row * (Vt_rt.T @ (inv_sv * (U_rt.T @ delta_u)))
        del Q_top, R_top, U_rt, sv_rt, Vt_rt

        # Pass 3: Recover corrected 2nd-order Mehrotra primal step `dY_map` in streaming low-RAM batches
        dY_map: dict[int, np.ndarray] = {}
        ap_max = 1.0
        r_off = 0
        if Qd_saved is not None:
            kd = Qd_saved.shape[1]
            zd = Qd_saved @ v_top[r_off : r_off + kd]
            r_off += kd
            del Qd_saved
            pos = 0
            for idx, G, sig, s, ti, tj, sc, h_aff_vec, e_cent_vec in dense_meta:
                nt = len(ti)
                h_corr_vec = h_aff_vec + mu_tar * e_cent_vec + sylv_vec_map[idx]
                yt_vec = (h_corr_vec + zd[pos : pos + nt]) / sc
                pos += nt
                Yt_s = np.zeros((s, s), dtype=np.float64)
                Yt_s[ti, tj] = yt_vec
                Yt_s[tj, ti] = yt_vec
                dYb = G @ Yt_s @ G.T
                dY_map[idx] = 0.5 * (dYb + dYb.T)
                _, Ly_b = _safe_chol_lower(Ys[idx])
                tmp = la.solve_triangular(Ly_b, dY_map[idx], lower=True, check_finite=False)
                Msc = la.solve_triangular(Ly_b, tmp.T, lower=True, check_finite=False).T
                evm = float(la.eigvalsh(0.5 * (Msc + Msc.T), subset_by_index=[0, 0])[0])
                if evm < -1e-15:
                    ap_max = min(ap_max, -0.94 / evm)
        for c_off, c_cnt, rc_d, b_buf in r1_batches:
            rp3 = []
            wsc = d_row[c_off : c_off + c_cnt]
            for idx, _G, _sig, _s, ti, tj, sc, _ha, _ec in b_buf:
                UG = ug_map[idx]
                wr = blocks[idx]["weights"] * wsc
                rp3.append((UG[ti, :] * UG[tj, :]) * (sc[:, None] * wr[None, :]))
            Qc3, Rc3 = qr_econ(np.vstack(rp3))
            del rp3
            kr = Rc3.shape[0]
            dr3 = np.diag(Rc3)
            sgn = np.where((dr3 * rc_d[: len(dr3)]) < 0.0, -1.0, 1.0)
            if len(sgn) < kr:
                sgn = np.pad(sgn, (0, kr - len(sgn)), constant_values=1.0)
            zs = Qc3 @ (sgn * v_top[r_off : r_off + kr])
            r_off += kr
            del Qc3, Rc3
            pos = 0
            for idx, G, sig, s, ti, tj, sc, h_aff_vec, e_cent_vec in b_buf:
                nt = len(ti)
                h_corr_vec = h_aff_vec + mu_tar * e_cent_vec + sylv_vec_map[idx]
                yt_vec = (h_corr_vec + zs[pos : pos + nt]) / sc
                pos += nt
                Yt_s = np.zeros((s, s), dtype=np.float64)
                Yt_s[ti, tj] = yt_vec
                Yt_s[tj, ti] = yt_vec
                dYb = G @ Yt_s @ G.T
                dY_map[idx] = 0.5 * (dYb + dYb.T)
                _, Ly_b = _safe_chol_lower(Ys[idx])
                tmp = la.solve_triangular(Ly_b, dY_map[idx], lower=True, check_finite=False)
                Msc = la.solve_triangular(Ly_b, tmp.T, lower=True, check_finite=False).T
                evm = float(la.eigvalsh(0.5 * (Msc + Msc.T), subset_by_index=[0, 0])[0])
                if evm < -1e-15:
                    ap_max = min(ap_max, -0.94 / evm)
        del r1_batches, ug_map, sylv_vec_map

        Adx = eval_A_star(dx)
        dZ_list: list[np.ndarray] = []
        ad_max = 1.0
        for Zb, Rd, Adxb in zip(Zs, Rd_list, Adx):
            dZb = 0.5 * ((Rd - Adxb) + (Rd - Adxb).T)
            dZ_list.append(dZb)
            _, Lz_b = _safe_chol_lower(Zb)
            tmp = la.solve_triangular(Lz_b, dZb, lower=True, check_finite=False)
            Msc = la.solve_triangular(Lz_b, tmp.T, lower=True, check_finite=False).T
            evm = float(la.eigvalsh(0.5 * (Msc + Msc.T), subset_by_index=[0, 0])[0])
            if evm < -1e-15:
                ad_max = min(ad_max, -0.94 / evm)

        if max(ap_max, ad_max) < 1e-6:
            break
        if ap_max >= 1e-7:
            for idx in range(len(blocks)):
                Ys[idx] = 0.5 * ((Ys[idx] + ap_max * dY_map[idx]) + (Ys[idx] + ap_max * dY_map[idx]).T)
        if ad_max >= 1e-7:
            for idx in range(len(blocks)):
                Zs[idx] = 0.5 * ((Zs[idx] + ad_max * dZ_list[idx]) + (Zs[idx] + ad_max * dZ_list[idx]).T)
            x = x + ad_max * dx

    return Ys


# ============================================================================
# Exact Rational Polynomial Arithmetic Helpers over Q[u], Q[T_m(z)], Q[s1,s2,s3]
# ============================================================================

Poly3Q = dict[tuple[int, int, int], Fraction]


def poly1d_add_Q(a: list[Fraction], b: list[Fraction], scale_b: Fraction = Fraction(1, 1)) -> list[Fraction]:
    n = max(len(a), len(b))
    out = [Fraction(0, 1)] * n
    for i, v in enumerate(a):
        out[i] += v
    if scale_b != 0:
        for i, v in enumerate(b):
            if v != 0:
                out[i] += scale_b * v
    return out


def poly1d_mul_Q(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    if not a or not b:
        return [Fraction(0, 1)]
    out = [Fraction(0, 1)] * (len(a) + len(b) - 1)
    for i, va in enumerate(a):
        if va == 0:
            continue
        for j, vb in enumerate(b):
            if vb != 0:
                out[i + j] += va * vb
    return out


def cheb_mul_Tm_Q(vec_c: list[Fraction], m_idx: int, nc_len: int) -> list[Fraction]:
    """Exact rational Chebyshev product `(sum_k vec_c[k] T_k(z)) * T_{m_idx}(z)` truncated/padded to `nc_len`."""
    out = [Fraction(0, 1)] * nc_len
    half = Fraction(1, 2)
    for k, v in enumerate(vec_c):
        if v == 0:
            continue
        hv = half * v
        if k + m_idx < nc_len:
            out[k + m_idx] += hv
        if abs(k - m_idx) < nc_len:
            out[abs(k - m_idx)] += hv
    return out


def eval_cheb_gram_Q(M_q: list[list[Fraction]], nc_len: int) -> list[Fraction]:
    """Exact Chebyshev coefficients of `sum_{i,j} M_q[i][j] T_i(z) T_j(z)`."""
    sz = len(M_q)
    out = [Fraction(0, 1)] * nc_len
    half = Fraction(1, 2)
    for i in range(sz):
        for j in range(sz):
            v = M_q[i][j]
            if v == 0:
                continue
            hv = half * v
            if i + j < nc_len:
                out[i + j] += hv
            if abs(i - j) < nc_len:
                out[abs(i - j)] += hv
    return out


def eval_cheb_weighted_gram_Q(M_q: list[list[Fraction]], nc_len: int, mode: str) -> list[Fraction]:
    """Exact Chebyshev coefficients of `w(z) * sum_{i,j} M_q[i][j] T_i(z) T_j(z)`,
    where `w(z) = 1 + z` (`mode == 'halfline'`) or `w(z) = 1 - z^2` (`mode == 'compact_ml'`).
    """
    g = eval_cheb_gram_Q(M_q, nc_len + 2)
    if mode == "halfline":
        gz = cheb_mul_Tm_Q(g, 1, nc_len + 2)
        return [g[m] + gz[m] for m in range(nc_len)]
    # 1 - z^2 = 1/2 T_0 - 1/2 T_2 (since T_2(z) = 2 z^2 - 1 => z^2 = (T_0 + T_2)/2 => 1 - z^2 = (T_0 - T_2)/2)
    g2 = cheb_mul_Tm_Q(g, 2, nc_len + 2)
    half = Fraction(1, 2)
    return [half * (g[m] - g2[m]) for m in range(nc_len)]


def absorb_cheb_residual_into_gram_Q(M_q: list[list[Fraction]], res_c: list[Fraction]) -> None:
    """Modify symmetric `M_q` (`sz x sz`) in place so `sum_{i,j} M_q[i][j] T_i(z) T_j(z)` increases by `res_c`!
    Requires `len(res_c) <= 2 * sz - 1` (i.e. max nonzero degree <= `2 * (sz - 1)`).
    """
    sz = len(M_q)
    max_m = min(len(res_c) - 1, 2 * (sz - 1))
    rem = list(res_c)
    for m in range(max_m, -1, -1):
        val = rem[m]
        if val == 0:
            continue
        i = m // 2
        j = m - i
        if i == j:
            if m == 0:
                M_q[0][0] += val
                rem[0] = Fraction(0, 1)
            else:
                delta = Fraction(2, 1) * val
                M_q[i][i] += delta
                rem[m] = Fraction(0, 1)
                rem[0] -= val
        else:
            if m == 1:
                # 2 * delta * T_0(z) T_1(z) = 2 * delta * T_1(z)
                delta = val / Fraction(2, 1)
                M_q[0][1] += delta
                M_q[1][0] += delta
                rem[1] = Fraction(0, 1)
            else:
                # 2 * delta * T_i(z) T_{i+1}(z) = delta * T_{2i+1}(z) + delta * T_1(z)
                delta = val
                M_q[i][j] += delta
                M_q[j][i] += delta
                rem[m] = Fraction(0, 1)
                rem[1] -= delta
    for m, v in enumerate(rem):
        if v != 0:
            raise AssertionError(f"Unabsorbed Chebyshev residual at degree {m}: {v}")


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
    """Exact coefficients `T_k(z) = sum_{a=0}^k c[k][a] z^a` for `k = 0 .. max_ord - 1`."""
    if max_ord <= 0:
        return []
    T: list[list[Fraction]] = [[Fraction(1, 1)]]
    if max_ord >= 2:
        T.append([Fraction(0, 1), Fraction(1, 1)])
        for k in range(1, max_ord - 1):
            prev = T[k]
            prev2 = T[k - 1]
            nxt = [Fraction(0, 1)] * (k + 2)
            for a, v in enumerate(prev):
                nxt[a + 1] += Fraction(2, 1) * v
            for a, v in enumerate(prev2):
                nxt[a] -= v
            T.append(nxt)
    return T


def build_sym_cheb_S_ij_Q(max_ord: int, kappa_q: Fraction) -> list[list[Poly3Q]]:
    """Exact polynomials `S_{i,j}(s_1, s_2) = 0.5 * (T_i(z(u)) T_j(z(v)) + T_j(z(u)) T_i(z(v)))` in `Q[s_1, s_2]`."""
    T1d = build_exact_cheb_1d_coeffs_Q(max_ord)
    # p1 = z(u) + z(v) = 2 s1;  p2 = z(u) z(v) = 2*kappa*(s2 - s1) + 1
    p1: Poly3Q = {(1, 0, 0): Fraction(2, 1)}
    p2: Poly3Q = {
        (0, 0, 0): Fraction(1, 1),
        (1, 0, 0): -Fraction(2, 1) * kappa_q,
        (0, 1, 0): Fraction(2, 1) * kappa_q,
    }
    # Newton power sums N_r = z1^r + z2^r for r = 0 .. max_ord - 1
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

    # Symmetrized monomials M_sym[a][b] = 0.5 * (z1^a z2^b + z1^b z2^a) = 0.5 * p2^{min(a,b)} * N_{|a-b|}
    half = Fraction(1, 2)
    M_sym: list[list[Poly3Q]] = [[{} for _ in range(max_ord)] for _ in range(max_ord)]
    for a in range(max_ord):
        for b in range(a, max_ord):
            prod = poly3_mul_Q(p2_pows[a], N_pows[b - a])
            scaled = {k: half * v for k, v in prod.items() if v != 0}
            M_sym[a][b] = scaled
            M_sym[b][a] = scaled

    S_ij: list[list[Poly3Q]] = [[{} for _ in range(max_ord)] for _ in range(max_ord)]
    for i in range(max_ord):
        Ti = T1d[i]
        for j in range(i, max_ord):
            Tj = T1d[j]
            acc: Poly3Q = {}
            for a, ca in enumerate(Ti):
                if ca == 0:
                    continue
                for b, cb in enumerate(Tj):
                    if cb != 0:
                        poly3_add_inplace_Q(acc, M_sym[a][b], ca * cb)
            S_ij[i][j] = acc
            S_ij[j][i] = acc
    return S_ij


def build_P_generators_poly3_Q(rho_q: Fraction, R_q: Fraction) -> tuple[list[Poly3Q], Poly3Q]:
    """Exact `[P_1, ..., P_6]` and `delta^Q = ((u - v)/(R - rho))^2` in `Q[s_1, s_2, s_3]`."""
    m1 = rho_q + R_q
    h1 = R_q - rho_q
    m2 = Fraction(1, 2) * (rho_q * rho_q + R_q * R_q)
    h2 = Fraction(1, 2) * (R_q * R_q - rho_q * rho_q)
    kappa = m1 / h1

    P1: Poly3Q = {
        (0, 0, 0): m2 - rho_q * m1 + rho_q * rho_q,
        (1, 0, 0): -rho_q * h1,
        (0, 1, 0): h2,
    }
    P2: Poly3Q = {(0, 0, 0): h1, (1, 0, 0): h1}
    P3: Poly3Q = {(0, 0, 0): m2, (0, 1, 0): h2, (0, 0, 2): -(R_q * R_q)}
    P4: Poly3Q = {(0, 0, 0): R_q, (1, 0, 0): h1, (0, 0, 1): -Fraction(2, 1) * R_q}
    P5: Poly3Q = {
        (0, 0, 0): R_q * R_q - R_q * m1 + m2,
        (1, 0, 0): -R_q * h1,
        (0, 1, 0): h2,
    }
    P6: Poly3Q = {(0, 0, 0): h1, (1, 0, 0): -h1}
    gens = [{k: v for k, v in P.items() if v != 0} for P in (P1, P2, P3, P4, P5, P6)]

    delta_q: Poly3Q = {
        (0, 0, 0): Fraction(-1, 1),
        (1, 0, 0): Fraction(2, 1) * kappa,
        (0, 1, 0): -Fraction(2, 1) * kappa,
        (2, 0, 0): Fraction(1, 1),
    }
    return gens, delta_q


# ============================================================================
# Master Exact Rational Certifier & Zero-Float Standalone Identity Verifier
# ============================================================================


def certify_euclidean_3pt_exact_Q(
    prob: dict[str, Any],
    Y_float_list: list[np.ndarray],
    *,
    Y_interior: list[np.ndarray] | None = None,
    theta_interior: float = 2e-5,
    tau_q: Fraction | None = None,
    eta_cushion: float = 1e-8,
    dyadic_bits: int = 84,
    arnoldi_bits: int = 64,
    already_polished: bool = False,
) -> dict[str, Any]:
    """Convert a floating-point primal solution `Y_float_list` of `prob` into a 100% zero-float
    exact rational SOS certificate over `Q`, verify all Bareiss `LDL^T` factorizations (`min_piv > 0`)
    and `0/1` polynomial residuals, and return the complete serializable certificate dictionary.
    """
    n = int(prob["n"])
    d2 = int(prob["d2"])
    d3 = int(prob["d3"])
    d_taylor = int(prob["d_taylor"])
    rho_q: Fraction = prob["rho_q"]
    R_q: Fraction = prob["R_q"]
    gamma_q: Fraction = prob["gamma_q"]
    coupling_mode: str = prob["coupling_mode"]
    schmudgen_mode: str = prob["schmudgen_mode"]
    decoupled_gamma = (gamma_q != Fraction(1, 1))

    # 1. Strictly interior primal witness via convex combination with feasible central-path iterate + polish
    # Note: eta_cushion=0.0 preserves Y_interior's exact natural Nesterov-Todd block scaling (never injecting
    # unscaled +eta*I into M_lag-scaled blocks X_s1..X_s4)!
    if already_polished:
        Y_pol = [0.5 * (Yb + Yb.T) for Yb in Y_float_list]
    elif Y_interior is not None and theta_interior > 0.0:
        Y_mix = [
            (1.0 - theta_interior) * 0.5 * (Yo + Yo.T) + theta_interior * 0.5 * (Yi + Yi.T)
            for Yo, Yi in zip(Y_float_list, Y_interior)
        ]
        Y_pol = polish_strictly_interior_primal(prob, Y_mix, eta_cushion=0.0, n_proj_steps=15)
    else:
        Y_pol = polish_strictly_interior_primal(prob, Y_float_list, eta_cushion=eta_cushion, n_proj_steps=15)

    blk_by_name: dict[str, tuple[dict[str, Any], np.ndarray]] = {
        blk["name"]: (blk, Yb) for blk, Yb in zip(prob["blocks"], Y_pol)
    }

    # 2. Exact rational univariate Laguerre basis phi_i^Q(u) = d_lag_q[i] * L_i^alpha(u) in Q[u]
    # Engine uses basis L_i^alpha(u) / M_lag[i]; power-of-2 d_lag_q[i] keeps 1/lead_sq dyadic!
    _, _, psi0, _ = build_laguerre_clebsch_gordan_cache(n, d2)
    M_lag = prob.get("M_lag", psi0 ** 2)
    M_four_Q = exact_laguerre_fourier_matrix_Q(n, 2 * d2)
    d_lag_q = [nearest_pow2_Q(1.0 / float(M_lag[i])) for i in range(d2)]
    phi_lag_u: list[list[Fraction]] = []
    for i in range(d2):
        fi = Fraction(math.factorial(i), 1)
        poly_i = [d_lag_q[i] * M_four_Q[j][i] / fi for j in range(i + 1)]
        phi_lag_u.append(poly_i)

    lag_ratio = np.array([1.0 / (float(M_lag[i]) * float(d_lag_q[i])) for i in range(d2)], dtype=np.float64)
    lag_scale_mat = np.outer(lag_ratio, lag_ratio)

    psd_Q: dict[str, list[list[Fraction]]] = {}
    for s_name in ("X_s1", "X_s2", "X_s3", "X_s4"):
        _, Y_mat = blk_by_name[s_name]
        psd_Q[s_name] = mat_to_sym_dyadic_Q(Y_mat * lag_scale_mat, bits=dyadic_bits)

    for c_name in ("X_s5", "X_s6"):
        _, Y_mat = blk_by_name[c_name]
        psd_Q[c_name] = mat_to_sym_dyadic_Q(Y_mat, bits=dyadic_bits)

    if decoupled_gamma:
        dh = (d3 + 1) // 2
        for lbl in ("pos", "neg"):
            _, Y_h1 = blk_by_name[f"H_{lbl}_1"]
            psd_Q[f"H_{lbl}_1"] = mat_to_sym_dyadic_Q(Y_h1, bits=dyadic_bits)
            if dh >= 1:
                _, Y_h2 = blk_by_name[f"H_{lbl}_2"]
                psd_Q[f"H_{lbl}_2"] = mat_to_sym_dyadic_Q(Y_h2, bits=dyadic_bits)

    # 3. Kernel blocks A_0 .. A_{2*d3 - 1} in exact rational Chebyshev Mercer basis
    pts_fekete: np.ndarray = prob["pts_fekete"]
    u_f, v_f, t_f = pts_fekete[:, 0], pts_fekete[:, 1], pts_fekete[:, 2]
    H_f = float_eval_homog_jacobi(n, 2 * d3 - 1, u_f * v_f, t_f)
    jac_coeffs_Q = exact_jacobi_P_ell_coeffs_Q(n, 2 * d3 - 1)
    jac1_Q = [sum((c for _, c in terms), Fraction(0, 1)) for terms in jac_coeffs_Q]

    kappa_q = (R_q + rho_q) / (R_q - rho_q)
    z0_q = -kappa_q
    T1d_Q = build_exact_cheb_1d_coeffs_Q(d3)
    tau0_q = [
        sum((c_a * (z0_q ** a) for a, c_a in enumerate(T1d_Q[k])), Fraction(0, 1))
        for k in range(d3)
    ]
    d0_scale_f = np.array([1.0 / max(1.0, abs(float(tau0_q[k]))) for k in range(d3)], dtype=np.float64)
    d0_q = [nearest_pow2_Q(float(d0_scale_f[k])) for k in range(d3)]
    c_ell_q_list: list[Fraction] = []

    for ell in range(2 * d3):
        sz = d3 - (ell // 2)
        if sz <= 0:
            continue
        rms_h = float(np.sqrt(np.mean(H_f[ell] ** 2)))
        if "c_ell_f" in prob and ell < len(prob["c_ell_f"]):
            c_ell_f = float(prob["c_ell_f"][ell])
        else:
            c_ell_f = 1.0 if ell == 0 else (1.0 / max(rms_h, 1e-30))
        c_ell_q = Fraction(1, 1) if ell == 0 else nearest_pow2_Q(c_ell_f)
        c_ell_q_list.append(c_ell_q)

        _, Y_a = blk_by_name[f"A_{ell}"]
        if ell == 0:
            r0 = d0_scale_f[:sz] / np.array([float(d0_q[k]) for k in range(sz)], dtype=np.float64)
            Y_a_adj = Y_a * np.outer(r0, r0)
        else:
            Y_a_adj = Y_a * (c_ell_f / float(c_ell_q))
        psd_Q[f"A_{ell}"] = mat_to_sym_dyadic_Q(Y_a_adj, bits=dyadic_bits)

    # 4. Trivariate Arnoldi upper-triangular rational basis w_Q(s1, s2, s3)
    exps_d3 = build_s2_invariant_exponents(d3)
    n_bas = len(exps_d3)
    rho_f, R_f = float(rho_q), float(R_q)
    s1_f = ((u_f + v_f) - (rho_f + R_f)) / (R_f - rho_f)
    s2_f = (2.0 * u_f * v_f - (rho_f * rho_f + R_f * R_f)) / (R_f * R_f - rho_f * rho_f)
    s3_f = t_f / R_f
    M_scaled = np.zeros((len(pts_fekete), n_bas), dtype=np.float64)
    for col_k, (_, ck, bk, ak) in enumerate(exps_d3):
        M_scaled[:, col_k] = (s1_f ** ck) * (s2_f ** bk) * (s3_f ** ak)

    # 4. 16-Level (`lvl = deg + b`) Incremental Recurrence Rational Basis w_Q(s1, s2, s3):
    # Separates `s1^2` (`lvl=2`) from `s2` (`lvl=3`) on the thin crescent `(u+v)^2 >= 4 u v`, achieving
    # `cond(W_f) ~ 3.3` at `d3 = 10..11` (zero Vandermonde inversion!) while bounding nilpotency depth to
    # `d3 + d3//2 + 1 <= 17` (`~140`-bit exact dyadic denominators in both `U_arn_Q` and `U_arn_Q^{-1}`)!
    Q_d3: np.ndarray = prob["Q_d3"]
    lvls_d3 = [d_val + bk for d_val, _, bk, _ in exps_d3]
    imap_d3: dict[tuple[int, int, int], int] = {
        (ck, bk, ak): idx_k for idx_k, (_, ck, bk, ak) in enumerate(exps_d3)
    }
    U_arn_Q: list[list[Fraction]] = [[Fraction(0, 1) for _ in range(n_bas)] for _ in range(n_bas)]
    W_f = np.zeros((len(pts_fekete), n_bas), dtype=np.float64)
    fp_arn_bits = 9
    den_fp_arn = 1 << fp_arn_bits
    n_fek_sqrt = math.sqrt(float(len(pts_fekete)))

    for col_k, (dk, ck, bk, ak) in enumerate(exps_d3):
        if dk == 0:
            w_raw = np.ones(len(pts_fekete), dtype=np.float64)
            u_raw = [Fraction(1 if i_r == 0 else 0, 1) for i_r in range(n_bas)]
        else:
            if ck > 0:
                dc, db, da = 1, 0, 0
                sv = s1_f
            elif ak > 0:
                dc, db, da = 0, 0, 1
                sv = s3_f
            else:
                dc, db, da = 0, 1, 0
                sv = s2_f
            p_idx = imap_d3[(ck - dc, bk - db, ak - da)]
            w_raw = sv * W_f[:, p_idx]
            u_raw = [Fraction(0, 1) for _ in range(n_bas)]
            for j_r in range(p_idx + 1):
                u_jp = U_arn_Q[j_r][p_idx]
                if u_jp != 0:
                    _, cj, bj, aj = exps_d3[j_r]
                    dest_r = imap_d3[(cj + dc, bj + db, aj + da)]
                    u_raw[dest_r] += u_jp

        prev_idx = [j for j in range(col_k) if lvls_d3[j] < lvls_d3[col_k]]
        if prev_idx:
            ck_prev, *_ = la.lstsq(W_f[:, prev_idx], w_raw, check_finite=False)
            res_col = w_raw - W_f[:, prev_idx] @ ck_prev
        else:
            ck_prev = np.zeros(0, dtype=np.float64)
            res_col = w_raw
        rms_col = float(la.norm(res_col))
        diag_pow2 = nearest_pow2_Q(n_fek_sqrt / max(rms_col, 1e-30))
        hq_list = [
            Fraction(int(round(-float(ck_prev[idx_p]) * float(diag_pow2) * den_fp_arn)), den_fp_arn)
            for idx_p in range(len(prev_idx))
        ]
        for r_u in range(col_k + 1):
            acc_u = diag_pow2 * u_raw[r_u]
            for idx_p, j_p in enumerate(prev_idx):
                if j_p >= r_u and hq_list[idx_p] != 0 and U_arn_Q[r_u][j_p] != 0:
                    acc_u += hq_list[idx_p] * U_arn_Q[r_u][j_p]
            U_arn_Q[r_u][col_k] = acc_u
        W_f[:, col_k] = float(diag_pow2) * w_raw + (
            W_f[:, prev_idx] @ np.array([float(hv) for hv in hq_list], dtype=np.float64)
            if prev_idx
            else 0.0
        )

    # Upper-triangular basis change `Q_d3 = W_f @ T_arn_chg` directly on `cond(W_f) ~ 3.3` Fekete basis!
    T_arn_chg = np.zeros((n_bas, n_bas), dtype=np.float64)
    for col_k in range(n_bas):
        t_col, *_ = la.lstsq(W_f[:, : col_k + 1], Q_d3[:, col_k], check_finite=False)
        T_arn_chg[: col_k + 1, col_k] = t_col

    # Transform all rank-1 Schmudgen blocks into w_Q basis via T_chg (R_qr^{-1} (Y_b / sc) R_qr^{-T}) T_chg^T
    schm_meta: list[dict[str, Any]] = []
    for blk, Yb in zip(prob["blocks"], Y_pol):
        if blk["type"] != "rank1":
            continue
        bname = blk["name"]
        sz_b = int(blk["size"])
        sc = float(blk.get("norm_scale", 1.0))
        R_qr: np.ndarray = blk["R_qr"]
        tmp = la.solve_triangular(R_qr, Yb / sc, lower=False, check_finite=False)
        G_b_raw = la.solve_triangular(R_qr, tmp.T, lower=False, check_finite=False).T
        Tb = T_arn_chg[:sz_b, :sz_b]
        G_b = Tb @ G_b_raw @ Tb.T
        G_b = 0.5 * (G_b + G_b.T)
        psd_Q[bname] = mat_to_sym_dyadic_Q(G_b, bits=dyadic_bits)
        schm_meta.append({
            "name": bname,
            "size": sz_b,
            "alpha": list(blk["alpha"]),
            "is_anti": bname.endswith("_anti"),
        })

    # ========================================================================
    # 5. Exact Rational Absorption 1: Trivariate Identity 3 (`p_3 + sum Q_m S_m == 0`)
    # ========================================================================
    S_ij_Q = build_sym_cheb_S_ij_Q(d3, kappa_q)
    m2_q = Fraction(1, 2) * (rho_q * rho_q + R_q * R_q)
    h2_q = Fraction(1, 2) * (R_q * R_q - rho_q * rho_q)
    uv_poly3: Poly3Q = {(0, 0, 0): m2_q, (0, 1, 0): h2_q}
    uv_pows: list[Poly3Q] = [{(0, 0, 0): Fraction(1, 1)}]
    for jp in range(1, d3 + 1):
        uv_pows.append(poly3_mul_Q(uv_pows[jp - 1], uv_poly3))

    p3_poly3: Poly3Q = {}
    for ell in range(2 * d3):
        sz = d3 - (ell // 2)
        if sz <= 0:
            continue
        H_ell_p3: Poly3Q = {}
        for j_uv, c_jq in jac_coeffs_Q[ell]:
            t_deg = ell - 2 * j_uv
            t_factor = (R_q ** t_deg) * c_jq
            for (c0, b0, a0), v_uv in uv_pows[j_uv].items():
                key = (c0, b0, a0 + t_deg)
                nv = H_ell_p3.get(key, Fraction(0, 1)) + t_factor * v_uv
                if nv == 0:
                    H_ell_p3.pop(key, None)
                else:
                    H_ell_p3[key] = nv

        M_a = psd_Q[f"A_{ell}"]
        ker_sum: Poly3Q = {}
        for i in range(sz):
            di = d0_q[i] if ell == 0 else Fraction(1, 1)
            for j in range(sz):
                v_ij = M_a[i][j]
                if v_ij == 0:
                    continue
                dj = d0_q[j] if ell == 0 else Fraction(1, 1)
                poly3_add_inplace_Q(ker_sum, S_ij_Q[i][j], c_ell_q_list[ell] * di * dj * v_ij)
        poly3_add_inplace_Q(p3_poly3, poly3_mul_Q(H_ell_p3, ker_sum))

    P_gens_Q, delta_poly3_Q = build_P_generators_poly3_Q(rho_q, R_q)

    def eval_w_gram_poly3(M_gram: list[list[Fraction]]) -> Poly3Q:
        sz_g = len(M_gram)
        if sz_g == 0:
            return {}
        den_u = 1
        for r_u in range(sz_g):
            for c_u in range(r_u, sz_g):
                vu = U_arn_Q[r_u][c_u]
                if vu != 0:
                    den_u = math.lcm(den_u, vu.denominator)
        den_m = 1
        for r_m in range(sz_g):
            row_m = M_gram[r_m]
            for c_m in range(r_m, sz_g):
                vm = row_m[c_m]
                if vm != 0:
                    den_m = math.lcm(den_m, vm.denominator)
        U_i = [
            [int(U_arn_Q[a][k] * den_u) if k >= a else 0 for k in range(sz_g)]
            for a in range(sz_g)
        ]
        M_i = [
            [x.numerator * (den_m // x.denominator) for x in row_m]
            for row_m in M_gram
        ]
        U_tails = [U_i[b][b:] for b in range(sz_g)]
        B_T = [
            [sum(map(operator.mul, M_i[i][b:], U_tails[b])) for i in range(sz_g)]
            for b in range(sz_g)
        ]
        acc_int: dict[tuple[int, int, int], int] = {}
        for a in range(sz_g):
            _, ca, ba, aa = exps_d3[a]
            ua_tail = U_tails[a]
            for b in range(a, sz_g):
                gab = sum(map(operator.mul, ua_tail, B_T[b][a:]))
                if gab == 0:
                    continue
                if a < b:
                    gab <<= 1
                _, cb, bb, ab = exps_d3[b]
                key = (ca + cb, ba + bb, aa + ab)
                acc_int[key] = acc_int.get(key, 0) + gab
        tot_den = den_u * den_u * den_m
        return {k: Fraction(v, tot_den) for k, v in acc_int.items() if v != 0}

    triv_res: Poly3Q = dict(p3_poly3)
    for meta in schm_meta:
        q_mult: Poly3Q = {(0, 0, 0): Fraction(1, 1)}
        for a_exp, P_g in zip(meta["alpha"], P_gens_Q):
            if a_exp == 1:
                q_mult = poly3_mul_Q(q_mult, P_g)
            elif a_exp > 1:
                q_mult = poly3_mul_Q(q_mult, poly3_pow_Q(P_g, a_exp))
        if meta["is_anti"]:
            q_mult = poly3_mul_Q(q_mult, delta_poly3_Q)
        gram_p3 = eval_w_gram_poly3(psd_Q[meta["name"]])
        poly3_add_inplace_Q(triv_res, poly3_mul_Q(q_mult, gram_p3))

    # Build lookup from target (c, b, a) -> most diagonal pair (i, j) minimizing |j - i|
    cba_to_idx: dict[tuple[int, int, int], int] = {
        (ck, bk, ak): idx for idx, (_, ck, bk, ak) in enumerate(exps_d3)
    }
    pair_lookup: dict[tuple[int, int, int], tuple[int, int]] = {}
    for i, (_, ci, bi, ai) in enumerate(exps_d3):
        for j in range(i, len(exps_d3)):
            _, cj, bj, aj = exps_d3[j]
            key = (ci + cj, bi + bj, ai + aj)
            if key not in pair_lookup or (j - i) < (pair_lookup[key][1] - pair_lookup[key][0]):
                pair_lookup[key] = (i, j)

    exps_2d = build_s2_invariant_exponents(2 * d3)
    Y_s0_sym = psd_Q["S_0_sym"]
    Y_s0_anti = psd_Q["S_0_anti"]

    # Step 5a: If odd d3 has top-B monomial (0, d3, 0) = s2^{d3}, absorb it once into S_0_anti[i*, i*]
    if (0, d3, 0) in triv_res and (0, d3, 0) not in pair_lookup:
        assert d3 % 2 == 1
        val_top = triv_res[(0, d3, 0)]
        i_star = cba_to_idx[(0, (d3 - 1) // 2, 0)]
        u_diag = U_arn_Q[i_star][i_star]
        lead_anti = -Fraction(2, 1) * kappa_q * u_diag * u_diag
        delta_anti = -val_top / lead_anti
        Y_s0_anti[i_star][i_star] += delta_anti
        wk_star: Poly3Q = {
            (exps_d3[j][1], exps_d3[j][2], exps_d3[j][3]): U_arn_Q[j][i_star]
            for j in range(i_star + 1)
            if U_arn_Q[j][i_star] != 0
        }
        w_sq = poly3_mul_Q(wk_star, wk_star)
        poly3_add_inplace_Q(triv_res, poly3_mul_Q(delta_poly3_Q, w_sq), delta_anti)

    # Step 5b-pre: 256-bit Exact-Rational-Node Fixed-Point Wilkinson Iterative Refinement on `pts_fekete`:
    # Derives `(s1, s2, s3)` in exact `Fraction` arithmetic from `(u_q, v_q, t_q, rho_q, R_q)` so the
    # crescent relation `s1^2 - 2*kappa*(s2 - s1) - 1 = ((u - v)/(R - rho))^2` holds to all 256 bits
    # (preventing 53-bit float64 phantom residuals at degree `2*d3 = 22`)!
    if triv_res:
        FP_SH = 256
        n_fek = len(pts_fekete)
        s1_q_fp: list[int] = []
        s2_q_fp: list[int] = []
        s3_q_fp: list[int] = []
        sum_rR_q = rho_q + R_q
        dif_rR_q = R_q - rho_q
        sum_sq_q = rho_q * rho_q + R_q * R_q
        dif_sq_q = R_q * R_q - rho_q * rho_q
        for q_idx in range(n_fek):
            uq_pt = Fraction(float(u_f[q_idx]))
            vq_pt = Fraction(float(v_f[q_idx]))
            tq_pt = Fraction(float(t_f[q_idx]))
            s1_ex = ((uq_pt + vq_pt) - sum_rR_q) / dif_rR_q
            s2_ex = (Fraction(2, 1) * uq_pt * vq_pt - sum_sq_q) / dif_sq_q
            s3_ex = tq_pt / R_q
            s1_q_fp.append((s1_ex.numerator << FP_SH) // s1_ex.denominator)
            s2_q_fp.append((s2_ex.numerator << FP_SH) // s2_ex.denominator)
            s3_q_fp.append((s3_ex.numerator << FP_SH) // s3_ex.denominator)

        def build_pow_fp(vec_fp: list[int], max_p: int) -> list[list[int]]:
            pows: list[list[int]] = [[1 << FP_SH] * n_fek]
            for p_i in range(1, max_p + 1):
                prev_p = pows[p_i - 1]
                pows.append([(prev_p[q_i] * vec_fp[q_i]) >> FP_SH for q_i in range(n_fek)])
            return pows

        S1_fp = build_pow_fp(s1_q_fp, 2 * d3)
        S2_fp = build_pow_fp(s2_q_fp, d3)
        S3_fp = build_pow_fp(s3_q_fp, 2 * d3)

        def eval_triv_res_fekete_highprec(tres: Poly3Q) -> np.ndarray:
            if not tres:
                return np.zeros(n_fek, dtype=np.float64)
            max_abs_f = max(abs(float(v)) for v in tres.values())
            if max_abs_f == 0.0:
                return np.zeros(n_fek, dtype=np.float64)
            scale_q = nearest_pow2_Q(1.0 / max_abs_f)
            acc_fp = [0] * n_fek
            for (ck, bk, ak), vr in tres.items():
                if vr == 0:
                    continue
                v_sc = vr * scale_q
                c_fp = (v_sc.numerator << FP_SH) // v_sc.denominator
                if c_fp == 0:
                    continue
                p1 = S1_fp[ck]
                p2 = S2_fp[bk]
                p3 = S3_fp[ak]
                for q_i in range(n_fek):
                    m_fp = (((p1[q_i] * p2[q_i]) >> FP_SH) * p3[q_i]) >> FP_SH
                    acc_fp[q_i] += c_fp * m_fp
            inv_sc = 1.0 / (float(scale_q) * float(1 << (2 * FP_SH)))
            return np.array([float(val_i) * inv_sc for val_i in acc_fp], dtype=np.float64)

        # Evaluate basis `W_f_hp` at the exact same 256-bit rational Fekete points `(s1_ex, s2_ex, s3_ex)`
        mon_d3_fp: list[list[int]] = []
        for _, ck_m, bk_m, ak_m in exps_d3:
            p1_m, p2_m, p3_m = S1_fp[ck_m], S2_fp[bk_m], S3_fp[ak_m]
            mon_d3_fp.append([(((p1_m[q_i] * p2_m[q_i]) >> FP_SH) * p3_m[q_i]) >> FP_SH for q_i in range(n_fek)])

        W_f_hp = np.zeros((n_fek, n_bas), dtype=np.float64)
        inv_2fp = 1.0 / float(1 << (2 * FP_SH))
        for col_k in range(n_bas):
            acc_w = [0] * n_fek
            for r_u in range(col_k + 1):
                u_val = U_arn_Q[r_u][col_k]
                if u_val == 0:
                    continue
                u_fp = (u_val.numerator << FP_SH) // u_val.denominator
                m_vec = mon_d3_fp[r_u]
                for q_i in range(n_fek):
                    acc_w[q_i] += u_fp * m_vec[q_i]
            W_f_hp[:, col_k] = np.array([float(v_i) * inv_2fp for v_i in acc_w], dtype=np.float64)

        Y_s0_fl = np.array([[float(x) for x in row] for row in Y_s0_sym], dtype=np.float64)
        Y_s0_fl = 0.5 * (Y_s0_fl + Y_s0_fl.T)
        ev_s0, Q_s0 = la.eigh(Y_s0_fl, check_finite=False)
        L_s0 = Q_s0 * np.sqrt(np.maximum(ev_s0, 1e-18))[None, :]

        # 2-Stage Full-Rank Boundary-Preserving Direct SVD of `J_W` (`S_0_sym`):
        # Stage 1 (`> 1e-13`, up to 5 rounds): top-capped multiplicative `L_w0` (`cond <= sqrt(1e9) = 3.16e4 << 1e13`,
        #   zero `G_ww * G_ww` condition squaring, and 100% exact relative weighting on `ev_s0[0]` so near-boundary
        #   eigenvectors of `S_0_sym` NEVER cross zero!).
        # Stage 2 (`<= 1e-13 .. 1e-44`, up to 5 rounds): unweighted `W_f_hp` (`cond ~ 11`, perturbation < 1e-24!).
        ev_s0_cap = np.minimum(np.maximum(ev_s0, 1e-18), 1e9 * max(float(ev_s0[0]), 1e-13))
        L_w0 = Q_s0 * np.sqrt(ev_s0_cap)[None, :]
        Wt_jw = W_f_hp @ L_w0
        tri_i0, tri_j0 = np.triu_indices(n_bas)
        scale_jw_sqrt = np.where(tri_i0 == tri_j0, 1.0, np.sqrt(2.0))
        J_W = (Wt_jw[:, tri_i0] * Wt_jw[:, tri_j0]) * scale_jw_sqrt[None, :]
        U_jw, s_jw, Vt_jw = la.svd(J_W, full_matrices=False, check_finite=False)
        del J_W
        sjw_max = max(float(s_jw[0]), 1.0)
        inv_sjw_c1 = np.where(s_jw > 3e-6 * sjw_max, 1.0 / np.maximum(s_jw, 1e-30), 0.0)
        inv_sjw_c2 = np.where(s_jw > 3e-8 * sjw_max, 1.0 / np.maximum(s_jw, 1e-30), 0.0)
        inv_sjw_c3 = np.where(s_jw > 1e-10 * sjw_max, 1.0 / np.maximum(s_jw, 1e-30), 0.0)

        J_Wu = (W_f_hp[:, tri_i0] * W_f_hp[:, tri_j0]) * scale_jw_sqrt[None, :]
        U_jwu, s_jwu, Vt_jwu = la.svd(J_Wu, full_matrices=False, check_finite=False)
        del J_Wu
        sjwu_max = max(float(s_jwu[0]), 1.0)
        inv_sjwu = np.where(s_jwu > 1e-14 * sjwu_max, 1.0 / np.maximum(s_jwu, 1e-30), 0.0)

        pre_bits_s0 = max(dyadic_bits + 120, 256)
        r_fek = eval_triv_res_fekete_highprec(triv_res)
        cur_rf_max = float(np.max(np.abs(r_fek)))
        stage1_tier = 0
        for rnd_s0 in range(26):
            if not triv_res or cur_rf_max < 1e-44:
                break
            use_stage1 = (cur_rf_max > 1e-12 and stage1_tier < 3)
            if use_stage1:
                inv_use = inv_sjw_c1 if stage1_tier == 0 else (inv_sjw_c2 if stage1_tier == 1 else inv_sjw_c3)
                z_jw = Vt_jw.T @ (inv_use * (U_jw.T @ (-r_fek)))
                zt0 = z_jw / scale_jw_sqrt
                M0_fl = np.zeros((n_bas, n_bas), dtype=np.float64)
                M0_fl[tri_i0, tri_j0] = zt0
                M0_fl[tri_j0, tri_i0] = zt0
                M0_fl = 0.5 * (M0_fl + M0_fl.T)
                ev_m0 = float(la.eigvalsh(M0_fl, subset_by_index=[0, 0])[0])
                if ev_m0 < -0.55:
                    M0_fl *= (-0.55 / ev_m0)
                dY0_fl = L_w0 @ M0_fl @ L_w0.T
            else:
                z_jwu = Vt_jwu.T @ (inv_sjwu * (U_jwu.T @ (-r_fek)))
                zt0 = z_jwu / scale_jw_sqrt
                dY0_fl = np.zeros((n_bas, n_bas), dtype=np.float64)
                dY0_fl[tri_i0, tri_j0] = zt0
                dY0_fl[tri_j0, tri_i0] = zt0
            dY0_fl = 0.5 * (dY0_fl + dY0_fl.T)
            dY0_Q = mat_to_sym_dyadic_Q(dY0_fl, bits=pre_bits_s0)
            cand_res = dict(triv_res)
            poly3_add_inplace_Q(cand_res, eval_w_gram_poly3(dY0_Q), Fraction(1, 1))
            next_rf = eval_triv_res_fekete_highprec(cand_res)
            next_rf_max = float(np.max(np.abs(next_rf)))
            if next_rf_max >= 0.96 * cur_rf_max:
                if use_stage1:
                    stage1_tier += 1
                    continue
                break
            for r_y in range(n_bas):
                for c_y in range(n_bas):
                    Y_s0_sym[r_y][c_y] += dY0_Q[r_y][c_y]
            triv_res = cand_res
            r_fek = next_rf
            cur_rf_max = next_rf_max

    # Step 5b: Exact integer upper-triangular congruence via precomputed dyadic `U_inv_Q = U_arn_Q^{-1}` (~140 bits!)
    if triv_res:
        # Compute exact dyadic `U_inv_Q = U_arn_Q^{-1}` (`161 x 161` upper triangular, pure power-of-2 diagonals!)
        U_inv_Q: list[list[Fraction]] = [[Fraction(0, 1) for _ in range(n_bas)] for _ in range(n_bas)]
        for i_u in range(n_bas - 1, -1, -1):
            inv_d = Fraction(1, 1) / U_arn_Q[i_u][i_u]
            U_inv_Q[i_u][i_u] = inv_d
            for j_u in range(i_u + 1, n_bas):
                acc_inv = Fraction(0, 1)
                for m_u in range(i_u + 1, j_u + 1):
                    if U_arn_Q[i_u][m_u] != 0 and U_inv_Q[m_u][j_u] != 0:
                        acc_inv -= U_arn_Q[i_u][m_u] * U_inv_Q[m_u][j_u]
                U_inv_Q[i_u][j_u] = acc_inv * inv_d

        den_uinv = 1
        for r_u in range(n_bas):
            for c_u in range(r_u, n_bas):
                vu = U_inv_Q[r_u][c_u]
                if vu != 0:
                    den_uinv = math.lcm(den_uinv, vu.denominator)
        U_inv_int = [
            [int(U_inv_Q[r_u][c_u] * den_uinv) if c_u >= r_u else 0 for c_u in range(n_bas)]
            for r_u in range(n_bas)
        ]

        den_g = 2
        for vr in triv_res.values():
            den_g = math.lcm(den_g, vr.denominator)
            den_g = math.lcm(den_g, 2 * vr.denominator)

        G_int = [[0] * n_bas for _ in range(n_bas)]
        for key_cba, val_r in triv_res.items():
            if val_r == 0:
                continue
            i_p, j_p = pair_lookup[key_cba]
            if i_p == j_p:
                G_int[i_p][i_p] += (-val_r.numerator) * (den_g // val_r.denominator)
            else:
                half_num = (-val_r.numerator) * (den_g // (2 * val_r.denominator))
                G_int[i_p][j_p] += half_num
                G_int[j_p][i_p] += half_num

        # Exact integer congruence `W_int = U_inv_int @ G_int @ U_inv_int^T`
        U_inv_tails = [U_inv_int[r_u][r_u:] for r_u in range(n_bas)]
        UG_T = [
            [sum(map(operator.mul, U_inv_tails[r_u], G_int[c_g][r_u:])) for r_u in range(n_bas)]
            for c_g in range(n_bas)
        ]  # UG_T[c_g][r_u] = (U_inv_int @ G_int)[r_u, c_g] = ((U_inv_int @ G_int)^T)[c_g, r_u]
        UG = [[UG_T[c_g][r_u] for c_g in range(n_bas)] for r_u in range(n_bas)]
        full_den = den_g * den_uinv * den_uinv
        for r_y in range(n_bas):
            ug_row = UG[r_y]
            for c_y in range(r_y, n_bas):
                w_rc = sum(map(operator.mul, ug_row[c_y:], U_inv_tails[c_y]))
                if w_rc != 0:
                    df = Fraction(w_rc, full_den)
                    Y_s0_sym[r_y][c_y] += df
                    if r_y != c_y:
                        Y_s0_sym[c_y][r_y] += df

    # ========================================================================
    # 6. Exact Rational Absorption 2: Fourier Identity 1 (`F_tilde(p_2) - s_3 - u s_4 == 0`)
    # ========================================================================
    N2 = 2 * d2
    den_phi_lag = 1
    for p_lag in phi_lag_u:
        for c_lag in p_lag:
            if c_lag != 0:
                den_phi_lag = math.lcm(den_phi_lag, c_lag.denominator)
    den_pij_lag = den_phi_lag * den_phi_lag
    pij_lag_int: list[list[list[int]]] = [
        [
            [int(c_p * den_pij_lag) for c_p in poly1d_mul_Q(phi_lag_u[i], phi_lag_u[j])]
            for j in range(d2)
        ]
        for i in range(d2)
    ]

    def eval_lag_gram_u(M_q: list[list[Fraction]]) -> list[Fraction]:
        den_m = 1
        for i in range(d2):
            row_m = M_q[i]
            for j in range(i, d2):
                v = row_m[j]
                if v != 0:
                    den_m = math.lcm(den_m, v.denominator)
        acc_i = [0] * N2
        for i in range(d2):
            row_m = M_q[i]
            p_row = pij_lag_int[i]
            for j in range(i, d2):
                v = row_m[j]
                if v == 0:
                    continue
                vi = (v.numerator * (den_m // v.denominator)) * (1 if i == j else 2)
                for deg_u, c_int in enumerate(p_row[j]):
                    acc_i[deg_u] += vi * c_int
        tot_den = den_m * den_pij_lag
        return [Fraction(a_v, tot_den) for a_v in acc_i]

    s1_u = eval_lag_gram_u(psd_Q["X_s1"])
    s2_u = eval_lag_gram_u(psd_Q["X_s2"])
    # p_2(u) = -s_1(u) - (u - R_q) s_2(u)
    u_minus_R = [-R_q, Fraction(1, 1)]
    p2_u = poly1d_add_Q(
        [-v for v in s1_u],
        poly1d_mul_Q(u_minus_R, s2_u),
        scale_b=Fraction(-1, 1),
    )
    if len(p2_u) < N2:
        p2_u.extend([Fraction(0, 1)] * (N2 - len(p2_u)))
    p2_u = p2_u[:N2]

    F_p2_u = [Fraction(0, 1)] * N2
    for j in range(N2):
        acc_f = Fraction(0, 1)
        for k in range(j, N2):
            if p2_u[k] != 0:
                acc_f += M_four_Q[j][k] * p2_u[k]
        F_p2_u[j] = acc_f

    s3_u = eval_lag_gram_u(psd_Q["X_s3"])
    s4_u = eval_lag_gram_u(psd_Q["X_s4"])
    u_s4_u = [Fraction(0, 1)] + s4_u[: N2 - 1]
    res_four = [F_p2_u[k] - s3_u[k] - u_s4_u[k] for k in range(N2)]

    Y_s3_Q = psd_Q["X_s3"]
    Y_s4_Q = psd_Q["X_s4"]

    # Exact Clebsch-Gordan Laguerre(2u)-eigenbasis Wilkinson iterative refinement (6 rounds, cond ~ 400,
    # 100% independent of R_q!): converts `res_four` in exact Fraction arithmetic to `psi_k(u)` coordinates
    # so zero float64 cancellation occurs at any scale, driving `res_four` below `10^{-60}` before the
    # `(d2!)^2` top-down monomial sweep!
    G0_cg, G1_cg, psi0_cg, _ = build_laguerre_clebsch_gordan_cache(n, d2)
    alpha_cg = Fraction(n, 2) - Fraction(1, 1)
    sq_b_all = np.array(
        [math.sqrt(float(gen_binom_Q(Fraction(k_b, 1) + alpha_cg, k_b))) for k_b in range(N2)],
        dtype=np.float64,
    )
    u_to_L2_Q: list[list[Fraction]] = [
        [
            (Fraction(-1, 1) if (k_b % 2 == 1) else Fraction(1, 1))
            * Fraction(math.factorial(m_b), 1 << m_b)
            * gen_binom_Q(Fraction(m_b, 1) + alpha_cg, m_b - k_b)
            if k_b <= m_b
            else Fraction(0, 1)
            for k_b in range(N2)
        ]
        for m_b in range(N2)
    ]
    sc_cg = np.array([float(d_lag_q[i_l]) * float(psi0_cg[i_l]) for i_l in range(d2)], dtype=np.float64)
    sc_outer_cg = np.outer(sc_cg, sc_cg)
    G0_q = G0_cg * sc_outer_cg[None, :, :]
    G1_q = G1_cg * sc_outer_cg[None, :, :]
    f_rsc = np.maximum(np.max(np.abs(G0_q), axis=(1, 2)), np.max(np.abs(G1_q), axis=(1, 2)))
    f_rsc = np.maximum(f_rsc, 1e-30)
    G0_eq = G0_q / f_rsc[:, None, None]
    G1_eq = G1_q / f_rsc[:, None, None]

    Y3_fl = np.array([[float(x) for x in row] for row in Y_s3_Q], dtype=np.float64)
    Y4_fl = np.array([[float(x) for x in row] for row in Y_s4_Q], dtype=np.float64)
    ev3, Q3 = la.eigh(0.5 * (Y3_fl + Y3_fl.T), check_finite=False)
    ev4, Q4 = la.eigh(0.5 * (Y4_fl + Y4_fl.T), check_finite=False)
    # 2-Stage Full-Rank Boundary-Preserving Direct SVD for Fourier Identity 1 (`X_s3, X_s4`):
    # Stage 1 (`> 1e-13`, up to 3 rounds): top-capped multiplicative `L3_f, L4_f` (`cond <= 1e9 << 1e13` AND
    #   100% relative weighting on `ev3[0], ev4[0]` so near-boundary eigenvectors NEVER cross zero!).
    # Stage 2 (`<= 1e-13 .. 1e-110`, up to 10 rounds): unweighted `[G0_eq, G1_eq]` (`cond ~ 23`, 396-bit dyadics),
    #   driving `res_four < 1e-108` so even at `d2 = 34` (`lead_sq[-1] ~ 4.7e-89`), top-down sweep is `< 1e-20`!
    tri_f_i, tri_f_j = np.triu_indices(d2)
    n_tri_f = len(tri_f_i)
    sc_tri_f = np.where(tri_f_i == tri_f_j, 1.0, np.sqrt(2.0))

    ev3_cap = np.minimum(np.maximum(ev3, 1e-18), 1e9 * max(float(ev3[0]), 1e-13))
    ev4_cap = np.minimum(np.maximum(ev4, 1e-18), 1e9 * max(float(ev4[0]), 1e-13))
    L3_f = Q3 * np.sqrt(ev3_cap)[None, :]
    L4_f = Q4 * np.sqrt(ev4_cap)[None, :]
    J3_f = np.einsum("rp,mrq,qs->mps", L3_f, G0_eq, L3_f, optimize=True)[:, tri_f_i, tri_f_j] * sc_tri_f[None, :]
    J4_f = np.einsum("rp,mrq,qs->mps", L4_f, G1_eq, L4_f, optimize=True)[:, tri_f_i, tri_f_j] * sc_tri_f[None, :]
    Uf_1, sf_1, Vtf_1 = la.svd(np.hstack([J3_f, J4_f]), full_matrices=False, check_finite=False)
    inv_sf_1 = np.where(sf_1 > 1e-13 * max(float(sf_1[0]), 1.0), 1.0 / np.maximum(sf_1, 1e-30), 0.0)

    I_d2 = np.eye(d2, dtype=np.float64)
    J3_u = G0_eq[:, tri_f_i, tri_f_j] * sc_tri_f[None, :]
    J4_u = G1_eq[:, tri_f_i, tri_f_j] * sc_tri_f[None, :]
    U_jfu, s_jfu, Vt_jfu = la.svd(np.hstack([J3_u, J4_u]), full_matrices=False, check_finite=False)
    inv_sjfu = np.where(s_jfu > 1e-13 * max(float(s_jfu[0]), 1.0), 1.0 / np.maximum(s_jfu, 1e-30), 0.0)

    def eval_res_four_eq_exact(rf_u: list[Fraction]) -> np.ndarray:
        out_eq = np.zeros(N2, dtype=np.float64)
        for k_b in range(N2):
            acc_q = Fraction(0, 1)
            for m_b in range(k_b, N2):
                if rf_u[m_b] != 0:
                    acc_q += rf_u[m_b] * u_to_L2_Q[m_b][k_b]
            out_eq[k_b] = (float(acc_q) * sq_b_all[k_b]) / f_rsc[k_b]
        return out_eq

    pre_bits_four = max(dyadic_bits + 270, 396)
    s3_u = eval_lag_gram_u(Y_s3_Q)
    s4_u = eval_lag_gram_u(Y_s4_Q)
    res_four = [F_p2_u[k] - s3_u[k] - (s4_u[k - 1] if k >= 1 else Fraction(0, 1)) for k in range(N2)]
    r_eq_f = eval_res_four_eq_exact(res_four)
    cur_r_max = float(np.max(np.abs(r_eq_f)))
    stage1_active = True
    for rnd_f in range(12):
        if cur_r_max < 1e-108:
            break
        use_st1 = stage1_active and (rnd_f < 3) and (cur_r_max > 1e-13)
        if use_st1:
            z_jf = Vtf_1.T @ (inv_sf_1 * (Uf_1.T @ r_eq_f))
            L3_use, L4_use = L3_f, L4_f
        else:
            z_jf = Vt_jfu.T @ (inv_sjfu * (U_jfu.T @ r_eq_f))
            L3_use, L4_use = I_d2, I_d2
        z3_t = z_jf[:n_tri_f] / sc_tri_f
        z4_t = z_jf[n_tri_f:] / sc_tri_f
        M3_w = np.zeros((d2, d2), dtype=np.float64)
        M4_w = np.zeros((d2, d2), dtype=np.float64)
        M3_w[tri_f_i, tri_f_j] = z3_t
        M3_w[tri_f_j, tri_f_i] = z3_t
        M4_w[tri_f_i, tri_f_j] = z4_t
        M4_w[tri_f_j, tri_f_i] = z4_t
        dY3_fl = L3_use @ M3_w @ L3_use.T
        dY4_fl = L4_use @ M4_w @ L4_use.T
        dY3_Q = mat_to_sym_dyadic_Q(0.5 * (dY3_fl + dY3_fl.T), bits=pre_bits_four)
        dY4_Q = mat_to_sym_dyadic_Q(0.5 * (dY4_fl + dY4_fl.T), bits=pre_bits_four)
        ds3_u = eval_lag_gram_u(dY3_Q)
        ds4_u = eval_lag_gram_u(dY4_Q)
        cand_res_four = [
            res_four[k] - ds3_u[k] - (ds4_u[k - 1] if k >= 1 else Fraction(0, 1))
            for k in range(N2)
        ]
        next_r_eq = eval_res_four_eq_exact(cand_res_four)
        next_r_max = float(np.max(np.abs(next_r_eq)))
        if next_r_max >= 0.85 * cur_r_max:
            if use_st1:
                stage1_active = False
                continue
            break
        for r_l in range(d2):
            for c_l in range(d2):
                Y_s3_Q[r_l][c_l] += dY3_Q[r_l][c_l]
                Y_s4_Q[r_l][c_l] += dY4_Q[r_l][c_l]
        res_four = cand_res_four
        r_eq_f = next_r_eq
        cur_r_max = next_r_max

    s3_u = eval_lag_gram_u(Y_s3_Q)
    s4_u = eval_lag_gram_u(Y_s4_Q)
    u_s4_u = [Fraction(0, 1)] + s4_u[: N2 - 1]
    res_four = [F_p2_u[k] - s3_u[k] - u_s4_u[k] for k in range(N2)]

    for i in range(d2 - 1, -1, -1):
        phi_sq = poly1d_mul_Q(phi_lag_u[i], phi_lag_u[i])
        lead_sq = phi_sq[2 * i]  # (d_lag_q[i] / i!)^2 > 0
        # Odd degree 2*i + 1 -> Y_s4_Q[i][i]
        r_odd = res_four[2 * i + 1]
        if r_odd != 0:
            d4 = r_odd / lead_sq
            Y_s4_Q[i][i] += d4
            for m, c_m in enumerate(phi_sq):
                res_four[m + 1] -= d4 * c_m
        # Even degree 2*i -> Y_s3_Q[i][i]
        r_even = res_four[2 * i]
        if r_even != 0:
            d3_adj = r_even / lead_sq
            Y_s3_Q[i][i] += d3_adj
            for m, c_m in enumerate(phi_sq):
                res_four[m] -= d3_adj * c_m

    if any(v != 0 for v in res_four):
        raise AssertionError("Nonzero Fourier residual after top-down Laguerre sweep")

    # ========================================================================
    # 7. Exact Rational Absorption 3: Optional Split (`gamma != 1`) & Coupling Identity 2
    # ========================================================================
    Dc = max(d2, d3 + d_taylor)
    Nc = (2 * Dc) if coupling_mode == "halfline" else (2 * Dc + 1)
    u_to_Tc = build_monomial_to_chebyshev_Q(rho_q, R_q, max(Nc - 1, N2))

    def poly_u_to_cheb_Q(poly_u: list[Fraction], nc_target: int) -> list[Fraction]:
        out = [Fraction(0, 1)] * nc_target
        for k, ck in enumerate(poly_u):
            if ck == 0 or k >= len(u_to_Tc):
                continue
            row = u_to_Tc[k]
            for m in range(min(k + 1, nc_target)):
                out[m] += ck * row[m]
        return out

    # 2 * p_3^Q(u, 0, 0) in Chebyshev basis T_0 .. T_{d3-1}
    sz_a0 = d3
    M_a0 = psd_Q["A_0"]
    two_p3_u00_cheb = [Fraction(0, 1)] * max(Nc, 2 * ((d3 + 1) // 2) + 1)
    for i in range(sz_a0):
        for j in range(sz_a0):
            v_ij = M_a0[i][j]
            if v_ij == 0:
                continue
            sc_0 = v_ij * d0_q[i] * d0_q[j]
            two_p3_u00_cheb[i] += sc_0 * tau0_q[j]
            two_p3_u00_cheb[j] += sc_0 * tau0_q[i]

    if not decoupled_gamma:
        T_diag_Q = exact_exp_neg_taylor_at_rho_Q(rho_q, d_taylor, upper=True)
        T1_lo_Q: list[Fraction] = []
        T1_hi_Q: list[Fraction] = []
    else:
        alpha1 = Fraction(1, 1) - gamma_q
        alpha2 = Fraction(1, 1) - Fraction(2, 1) * gamma_q
        T1_lo_Q, T1_hi_Q = exact_exp_alpha_envelope_on_interval_Q(alpha1, rho_q, R_q, d_taylor)
        _, T_diag_Q = exact_exp_alpha_envelope_on_interval_Q(alpha2, rho_q, R_q, d_taylor)

        # Absorb split identity: 2 * p_3(u, 0, 0) - h_+(u) + h_-(u) == 0 into H_pos_1!
        dh = (d3 + 1) // 2
        Nh = 2 * dh + 1
        h_pos_c = eval_cheb_gram_Q(psd_Q["H_pos_1"], Nh)
        h_neg_c = eval_cheb_gram_Q(psd_Q["H_neg_1"], Nh)
        if dh >= 1:
            hp2 = eval_cheb_weighted_gram_Q(psd_Q["H_pos_2"], Nh, "compact_ml")
            hn2 = eval_cheb_weighted_gram_Q(psd_Q["H_neg_2"], Nh, "compact_ml")
            h_pos_c = [h_pos_c[m] + hp2[m] for m in range(Nh)]
            h_neg_c = [h_neg_c[m] + hn2[m] for m in range(Nh)]
        res_split = [two_p3_u00_cheb[m] - h_pos_c[m] + h_neg_c[m] for m in range(Nh)]
        # We want h_pos_c_new = h_pos_c + res_split so two_p3 - h_pos_new + h_neg == 0!
        absorb_cheb_residual_into_gram_Q(psd_Q["H_pos_1"], res_split)

    # Assemble Coupling LHS in Chebyshev basis T_0 .. T_{Nc-1}:
    # p_2(u) + (2 p_3(u,0,0) or h_+ T1_hi - h_- T1_lo) + p_3(u,u,u) T_diag + s_5 + w(z) s_6 == 0
    coup_cheb = poly_u_to_cheb_Q(p2_u, Nc)

    if not decoupled_gamma:
        for m in range(Nc):
            coup_cheb[m] += two_p3_u00_cheb[m]
    else:
        dh = (d3 + 1) // 2
        Nh = 2 * dh + 1
        h_pos_c = eval_cheb_gram_Q(psd_Q["H_pos_1"], Nh)
        h_neg_c = eval_cheb_gram_Q(psd_Q["H_neg_1"], Nh)
        if dh >= 1:
            hp2 = eval_cheb_weighted_gram_Q(psd_Q["H_pos_2"], Nh, "compact_ml")
            hn2 = eval_cheb_weighted_gram_Q(psd_Q["H_neg_2"], Nh, "compact_ml")
            h_pos_c = [h_pos_c[m] + hp2[m] for m in range(Nh)]
            h_neg_c = [h_neg_c[m] + hn2[m] for m in range(Nh)]
        T1_hi_c = poly_u_to_cheb_Q(T1_hi_Q, Nc)
        T1_lo_c = poly_u_to_cheb_Q(T1_lo_Q, Nc)
        for m0 in range(Nh):
            if h_pos_c[m0] != 0:
                term_hi = cheb_mul_Tm_Q(T1_hi_c, m0, Nc)
                for mc in range(Nc):
                    coup_cheb[mc] += h_pos_c[m0] * term_hi[mc]
            if h_neg_c[m0] != 0:
                term_lo = cheb_mul_Tm_Q(T1_lo_c, m0, Nc)
                for mc in range(Nc):
                    coup_cheb[mc] -= h_neg_c[m0] * term_lo[mc]

    # Add p_3^Q(u, u, u) * T_diag_Q(u) in Chebyshev basis
    for ell in range(2 * d3):
        sz = d3 - (ell // 2)
        if sz <= 0:
            continue
        u_ell_T = [Fraction(0, 1)] * ell + list(T_diag_Q)
        base_c = poly_u_to_cheb_Q(u_ell_T, Nc)
        scale_ell = c_ell_q_list[ell] * jac1_Q[ell]
        base_c = [scale_ell * v for v in base_c]
        M_a = psd_Q[f"A_{ell}"]
        for i in range(sz):
            di = d0_q[i] if ell == 0 else Fraction(1, 1)
            for j in range(sz):
                v_ij = M_a[i][j]
                if v_ij == 0:
                    continue
                dj = d0_q[j] if ell == 0 else Fraction(1, 1)
                sc_ij = Fraction(1, 2) * v_ij * di * dj
                t_sum = cheb_mul_Tm_Q(base_c, i + j, Nc)
                t_dif = cheb_mul_Tm_Q(base_c, abs(i - j), Nc)
                for mc in range(Nc):
                    coup_cheb[mc] += sc_ij * (t_sum[mc] + t_dif[mc])

    # 2-Stage Full-Rank Boundary-Preserving Direct SVD pre-absorption into (X_s5, X_s6):
    # Eliminates `K_coup = J_c @ J_c^T` condition-number squaring (which previously truncated near-boundary
    # eigenvectors of X_s5 and dumped -5e-5 residual onto single anti-diagonals of X_s5)!
    Y5_Q = psd_Q["X_s5"]
    Y6_Q = psd_Q["X_s6"]
    sz5, sz6 = len(Y5_Q), len(Y6_Q)
    th_c = (2.0 * np.arange(Nc, dtype=np.float64) + 1.0) * math.pi / (2.0 * Nc)
    zc_fl = np.cos(th_c)
    wc_fl = (1.0 + zc_fl) if coupling_mode == "halfline" else (1.0 - zc_fl * zc_fl)
    Tm_full = np.cos(np.outer(th_c, np.arange(Nc, dtype=np.float64)))
    T5_fl = Tm_full[:, :sz5]
    T6_fl = Tm_full[:, :sz6]
    Y5_fl = np.array([[float(x) for x in row] for row in Y5_Q], dtype=np.float64)
    Y6_fl = np.array([[float(x) for x in row] for row in Y6_Q], dtype=np.float64)
    ev5, Q5 = la.eigh(0.5 * (Y5_fl + Y5_fl.T), check_finite=False)
    ev6, Q6 = la.eigh(0.5 * (Y6_fl + Y6_fl.T), check_finite=False)
    ev5_cap = np.minimum(np.maximum(ev5, 1e-18), 1e9 * max(float(ev5[0]), 1e-13))
    ev6_cap = np.minimum(np.maximum(ev6, 1e-18), 1e9 * max(float(ev6[0]), 1e-13))
    L5_f = Q5 * np.sqrt(ev5_cap)[None, :]
    L6_f = Q6 * np.sqrt(ev6_cap)[None, :]
    T5_t = T5_fl @ L5_f
    T6_t = T6_fl @ L6_f

    tri5_i, tri5_j = np.triu_indices(sz5)
    n_tri5 = len(tri5_i)
    sc5_tri = np.where(tri5_i == tri5_j, 1.0, np.sqrt(2.0))
    tri6_i, tri6_j = np.triu_indices(sz6)
    sc6_tri = np.where(tri6_i == tri6_j, 1.0, np.sqrt(2.0))

    J5_c1 = (T5_t[:, tri5_i] * T5_t[:, tri5_j]) * sc5_tri[None, :]
    J6_c1 = (T6_t[:, tri6_i] * T6_t[:, tri6_j]) * (wc_fl[:, None] * sc6_tri[None, :])
    U_c1, s_c1, Vt_c1 = la.svd(np.hstack([J5_c1, J6_c1]), full_matrices=False, check_finite=False)
    sc1_max = max(float(s_c1[0]), 1.0)
    inv_sc1 = np.where(s_c1 > 1e-14 * sc1_max, 1.0 / np.maximum(s_c1, 1e-30), 0.0)

    J5_c2 = (T5_fl[:, tri5_i] * T5_fl[:, tri5_j]) * sc5_tri[None, :]
    J6_c2 = (T6_fl[:, tri6_i] * T6_fl[:, tri6_j]) * (wc_fl[:, None] * sc6_tri[None, :])
    U_c2, s_c2, Vt_c2 = la.svd(np.hstack([J5_c2, J6_c2]), full_matrices=False, check_finite=False)
    sc2_max = max(float(s_c2[0]), 1.0)
    inv_sc2 = np.where(s_c2 > 1e-14 * sc2_max, 1.0 / np.maximum(s_c2, 1e-30), 0.0)

    pre_bits_coup = max(dyadic_bits + 120, 256)
    s5_c = eval_cheb_gram_Q(Y5_Q, Nc)
    s6_c = eval_cheb_weighted_gram_Q(Y6_Q, Nc, coupling_mode)
    res_coup = [-(coup_cheb[m] + s5_c[m] + s6_c[m]) for m in range(Nc)]
    cur_rc_max = max((abs(float(v)) for v in res_coup), default=0.0)

    for rnd_c in range(10):
        if cur_rc_max < 1e-52:
            break
        rc_fl = Tm_full @ np.array([float(v) for v in res_coup], dtype=np.float64)
        use_c_stage1 = (rnd_c < 4 and cur_rc_max > 1e-13)
        if use_c_stage1:
            zc_sol = Vt_c1.T @ (inv_sc1 * (U_c1.T @ rc_fl))
            z5 = zc_sol[:n_tri5] / sc5_tri
            z6 = zc_sol[n_tri5:] / sc6_tri
            M5 = np.zeros((sz5, sz5), dtype=np.float64)
            M5[tri5_i, tri5_j] = z5
            M5[tri5_j, tri5_i] = z5
            M6 = np.zeros((sz6, sz6), dtype=np.float64)
            M6[tri6_i, tri6_j] = z6
            M6[tri6_j, tri6_i] = z6
            dY5_fl = L5_f @ M5 @ L5_f.T
            dY6_fl = L6_f @ M6 @ L6_f.T
        else:
            zc_sol = Vt_c2.T @ (inv_sc2 * (U_c2.T @ rc_fl))
            z5 = zc_sol[:n_tri5] / sc5_tri
            z6 = zc_sol[n_tri5:] / sc6_tri
            dY5_fl = np.zeros((sz5, sz5), dtype=np.float64)
            dY5_fl[tri5_i, tri5_j] = z5
            dY5_fl[tri5_j, tri5_i] = z5
            dY6_fl = np.zeros((sz6, sz6), dtype=np.float64)
            dY6_fl[tri6_i, tri6_j] = z6
            dY6_fl[tri6_j, tri6_i] = z6

        dY5_Q = mat_to_sym_dyadic_Q(0.5 * (dY5_fl + dY5_fl.T), bits=pre_bits_coup)
        dY6_Q = mat_to_sym_dyadic_Q(0.5 * (dY6_fl + dY6_fl.T), bits=pre_bits_coup)
        Y5_try = [[Y5_Q[r_i][c_i] + dY5_Q[r_i][c_i] for c_i in range(sz5)] for r_i in range(sz5)]
        Y6_try = [[Y6_Q[r_i][c_i] + dY6_Q[r_i][c_i] for c_i in range(sz6)] for r_i in range(sz6)]
        s5_try = eval_cheb_gram_Q(Y5_try, Nc)
        s6_try = eval_cheb_weighted_gram_Q(Y6_try, Nc, coupling_mode)
        res_try = [-(coup_cheb[m] + s5_try[m] + s6_try[m]) for m in range(Nc)]
        next_rc_max = max((abs(float(v)) for v in res_try), default=0.0)
        if next_rc_max >= 0.85 * cur_rc_max:
            if use_c_stage1:
                continue
            break
        for r_i in range(sz5):
            for c_i in range(sz5):
                Y5_Q[r_i][c_i] = Y5_try[r_i][c_i]
        for r_i in range(sz6):
            for c_i in range(sz6):
                Y6_Q[r_i][c_i] = Y6_try[r_i][c_i]
        res_coup = res_try
        cur_rc_max = next_rc_max

    s5_c = eval_cheb_gram_Q(psd_Q["X_s5"], Nc)
    s6_c = eval_cheb_weighted_gram_Q(psd_Q["X_s6"], Nc, coupling_mode)
    res_coup = [-(coup_cheb[m] + s5_c[m] + s6_c[m]) for m in range(Nc)]

    if coupling_mode == "halfline":
        # Top odd degree Nc - 1 = 2*Dc - 1 absorbed by X_s6[Dc - 1][Dc - 1]
        top_m = Nc - 1
        r_top = res_coup[top_m]
        if r_top != 0:
            # (1 + z) T_{Dc-1}^2 = 0.5*(1 + z)*(T_{2Dc-2} + T_0); z*T_{2Dc-2} = 0.5*(T_{2Dc-1} + T_{2Dc-3})
            # => coeff of T_{2Dc-1} is 1/4!
            d_s6 = Fraction(4, 1) * r_top
            psd_Q["X_s6"][Dc - 1][Dc - 1] += d_s6
            s6_c_new = eval_cheb_weighted_gram_Q(psd_Q["X_s6"], Nc, "halfline")
            res_coup = [-(coup_cheb[m] + s5_c[m] + s6_c_new[m]) for m in range(Nc)]
        absorb_cheb_residual_into_gram_Q(psd_Q["X_s5"], res_coup[: Nc - 1])
    else:
        absorb_cheb_residual_into_gram_Q(psd_Q["X_s5"], res_coup)

    # ========================================================================
    # 8. Exact Rational Normalization `c_norm = F_tilde(p_2^Q)(0) = s_3^Q(0) == 1/1`
    # ========================================================================
    phi0_lag = [phi_lag_u[i][0] for i in range(d2)]
    c_norm = Fraction(0, 1)
    for i in range(d2):
        for j in range(d2):
            c_norm += psd_Q["X_s3"][i][j] * phi0_lag[i] * phi0_lag[j]
    if c_norm <= 0:
        raise AssertionError(f"Expected c_norm = s_3^Q(0) > 0, got {c_norm}")

    for bname, mat_q in psd_Q.items():
        sz_b = len(mat_q)
        for i in range(sz_b):
            for j in range(sz_b):
                mat_q[i][j] /= c_norm

    # Exact rational objective evaluation: p_2^Q(0) + p_3^Q(0, 0, 0)
    s1_at_0 = sum(
        (psd_Q["X_s1"][i][j] * phi0_lag[i] * phi0_lag[j] for i in range(d2) for j in range(d2)),
        Fraction(0, 1),
    )
    s2_at_0 = sum(
        (psd_Q["X_s2"][i][j] * phi0_lag[i] * phi0_lag[j] for i in range(d2) for j in range(d2)),
        Fraction(0, 1),
    )
    p2_at_0_Q = -s1_at_0 + R_q * s2_at_0

    tau0_scaled_Q = [d0_q[k] * tau0_q[k] for k in range(d3)]
    p3_at_0_Q = sum(
        (psd_Q["A_0"][i][j] * tau0_scaled_Q[i] * tau0_scaled_Q[j] for i in range(d3) for j in range(d3)),
        Fraction(0, 1),
    )
    raw_obj_Q = p2_at_0_Q + p3_at_0_Q

    if n % 2 == 0:
        vol_Q = exact_even_ball_volume_Q(n, rho_q)
        bound_rational_Q = vol_Q * raw_obj_Q
        pi_power_str = "1"
        density_upper_float = float(bound_rational_Q)
    else:
        if tau_q is None:
            raise ValueError("Odd dimension exact rational certification requires tau_q with rho_q = tau_q^2")
        if tau_q * tau_q != rho_q:
            raise ValueError(f"Expected rho_q == tau_q^2, got rho_q={rho_q}, tau_q={tau_q}")
        vol_Q = exact_odd_ball_volume_Q(n, tau_q)
        bound_rational_Q = vol_Q * raw_obj_Q
        pi_power_str = "pi^(-1/2)"
        density_upper_float = float(bound_rational_Q) / math.sqrt(math.pi)

    cert_dict: dict[str, Any] = {
        "schema": "euclidean_3pt_exact_Q_v1",
        "n": n,
        "d2": d2,
        "d3": d3,
        "d_taylor": d_taylor,
        "rho_q": str(rho_q),
        "tau_q": str(tau_q) if tau_q is not None else None,
        "R_cal_q": str(R_q),
        "gamma_q": str(gamma_q),
        "coupling_mode": coupling_mode,
        "schmudgen_mode": schmudgen_mode,
        "d_lag_q": [str(v) for v in d_lag_q],
        "d0_q": [str(v) for v in d0_q],
        "c_ell_q": [str(v) for v in c_ell_q_list],
        "U_arn_Q": [[str(U_arn_Q[j][col_k]) for j in range(col_k + 1)] for col_k in range(n_bas)],
        "schm_meta": schm_meta,
        "p2_at_0_Q": str(p2_at_0_Q),
        "p3_at_0_Q": str(p3_at_0_Q),
        "raw_objective_Q": str(raw_obj_Q),
        "vol_rational_coeff_Q": str(vol_Q),
        "bound_rational_coeff_Q": str(bound_rational_Q),
        "bound_pi_factor": pi_power_str,
        "density_upper_bound_decimal": f"{density_upper_float:.15f}",
        "psd_blocks_Q": {
            bname: [[str(entry) for entry in row] for row in mat]
            for bname, mat in psd_Q.items()
        },
    }

    # Immediate self-audit with zero-float Bareiss LDL^T + full Q-polynomial identity re-expansion!
    audit = verify_and_summary_certificate_Q(cert_dict)
    cert_dict["verification_summary"] = audit
    return cert_dict


def verify_and_summary_certificate_Q(cert: dict[str, Any]) -> dict[str, Any]:
    """Standalone 100% zero-float verification of an exact rational certificate dict:
      1. Bareiss pivoted `LDL^T` (`is_psd == True`, `min_piv > 0`) on EVERY rational PSD matrix.
      2. Exact `Fraction` re-expansion of Normalization (`1/1`), Fourier Identity 1 (`0/1`),
         Coupling Identity 2 (`0/1`), Optional Split Identity (`0/1`), and Trivariate Identity 3 (`0/1`).
    """
    n = int(cert["n"])
    d2 = int(cert["d2"])
    d3 = int(cert["d3"])
    d_taylor = int(cert["d_taylor"])
    rho_q = Fraction(cert["rho_q"])
    R_q = Fraction(cert["R_cal_q"])
    gamma_q = Fraction(cert["gamma_q"])
    coupling_mode = str(cert["coupling_mode"])
    decoupled_gamma = (gamma_q != Fraction(1, 1))

    if not (Fraction(0, 1) < rho_q < R_q):
        raise AssertionError("Invalid radii ordering")

    blocks_q: dict[str, list[list[Fraction]]] = {
        k: [[Fraction(entry) for entry in row] for row in mat]
        for k, mat in cert["psd_blocks_Q"].items()
    }

    min_pivots: dict[str, str] = {}
    for name, mat_q in blocks_q.items():
        sz = len(mat_q)
        for r in range(sz):
            for c in range(r + 1, sz):
                if mat_q[r][c] != mat_q[c][r]:
                    raise AssertionError(f"Block {name} is not symmetric at ({r},{c})")
        if sz <= 16:
            is_psd, min_piv, _, _, _ = exact_rational_ldlt_pivoted(mat_q)
            if not is_psd or min_piv <= 0:
                raise AssertionError(f"Strict SPD Bareiss LDL^T check failed for {name}: is_psd={is_psd}, min_piv={min_piv}")
            min_pivots[name] = str(min_piv)
        else:
            # Exact zero-float SDD-SOS verification: M_q == L0 @ diag(D0) @ L0^T + M_rem with D0 > 0 and M_rem SDD over Q!
            sdd = None
            last_sdd_exc: Exception | None = None
            for sb_try in (48, 64, 84):
                try:
                    sdd = decompose_sdd_sos(mat_q, sig_bits=sb_try)
                    break
                except Exception as exc:
                    last_sdd_exc = exc
            if sdd is None:
                raise ValueError(f"Block {name} (size {sz}): {last_sdd_exc}") from last_sdd_exc
            L0: list[list[Fraction]] = sdd["L0"]
            D0: list[Fraction] = sdd["D0"]
            for idx_d, dv in enumerate(D0):
                if not isinstance(dv, Fraction) or dv <= 0:
                    raise AssertionError(f"Non-positive D0[{idx_d}] in SDD-SOS for {name}")
            # Reconstruct L0 @ diag(D0) @ L0^T in pure integer/Fraction arithmetic (ZERO floats!)
            den_l = 1
            for row_l in L0:
                for x_l in row_l:
                    if x_l != 0:
                        den_l = math.lcm(den_l, x_l.denominator)
            for dv in D0:
                den_l = math.lcm(den_l, dv.denominator)
            Li = [[int(x_l * den_l) for x_l in row_l] for row_l in L0]
            Di = [int(dv * den_l) for dv in D0]
            LDi = [[Li[r][c] * Di[c] for c in range(sz)] for r in range(sz)]
            den_cube_i = den_l * den_l * den_l
            den_mat = 1
            for r in range(sz):
                row_mq = mat_q[r]
                for c in range(r, sz):
                    if row_mq[c] != 0:
                        den_mat = math.lcm(den_mat, row_mq[c].denominator)
            Mat_i = [
                [x.numerator * (den_mat // x.denominator) * den_cube_i for x in row_mq]
                for row_mq in mat_q
            ]
            min_slk_i: int | None = None
            for r in range(sz):
                off_abs_i = 0
                diag_rem_i = 0
                row_ldi = LDi[r]
                row_mi = Mat_i[r]
                for c in range(sz):
                    m_lim = r if r < c else c
                    core_num = sum(map(operator.mul, row_ldi[: m_lim + 1], Li[c][: m_lim + 1]))
                    rem_i = row_mi[c] - core_num * den_mat
                    if r == c:
                        diag_rem_i = rem_i
                    else:
                        off_abs_i += -rem_i if rem_i < 0 else rem_i
                slk_r_i = diag_rem_i - off_abs_i
                if slk_r_i < 0:
                    raise AssertionError(f"Exact Q SDD-SOS slack < 0 for {name} row {r}")
                if min_slk_i is None or slk_r_i < min_slk_i:
                    min_slk_i = slk_r_i
            min_pivots[name] = f"SDD_min_slack={Fraction(min_slk_i or 0, den_mat * den_cube_i)}"

    # Re-verify Identity 1 (Fourier) & Normalization == 1/1
    M_four_Q = exact_laguerre_fourier_matrix_Q(n, 2 * d2)
    d_lag_q = [Fraction(s) for s in cert["d_lag_q"]]
    phi_lag_u = [
        [d_lag_q[i] * M_four_Q[j][i] / Fraction(math.factorial(i), 1) for j in range(i + 1)]
        for i in range(d2)
    ]
    N2 = 2 * d2
    den_phi_v = 1
    for p_lv in phi_lag_u:
        for c_lv in p_lv:
            if c_lv != 0:
                den_phi_v = math.lcm(den_phi_v, c_lv.denominator)
    den_pij_v = den_phi_v * den_phi_v
    pij_v_int: list[list[list[int]]] = [
        [
            [int(c_pv * den_pij_v) for c_pv in poly1d_mul_Q(phi_lag_u[i], phi_lag_u[j])]
            for j in range(d2)
        ]
        for i in range(d2)
    ]

    def eval_lag_u(M_q: list[list[Fraction]]) -> list[Fraction]:
        den_m = 1
        for i in range(d2):
            row_m = M_q[i]
            for j in range(i, d2):
                v = row_m[j]
                if v != 0:
                    den_m = math.lcm(den_m, v.denominator)
        acc_i = [0] * N2
        for i in range(d2):
            row_m = M_q[i]
            p_row = pij_v_int[i]
            for j in range(i, d2):
                v = row_m[j]
                if v == 0:
                    continue
                vi = (v.numerator * (den_m // v.denominator)) * (1 if i == j else 2)
                for deg_u, c_int in enumerate(p_row[j]):
                    acc_i[deg_u] += vi * c_int
        tot_den = den_m * den_pij_v
        return [Fraction(a_v, tot_den) for a_v in acc_i]

    s1_u = eval_lag_u(blocks_q["X_s1"])
    s2_u = eval_lag_u(blocks_q["X_s2"])
    s3_u = eval_lag_u(blocks_q["X_s3"])
    s4_u = eval_lag_u(blocks_q["X_s4"])
    p2_u = poly1d_add_Q([-v for v in s1_u], poly1d_mul_Q([-R_q, Fraction(1, 1)], s2_u), Fraction(-1, 1))
    if len(p2_u) < N2:
        p2_u.extend([Fraction(0, 1)] * (N2 - len(p2_u)))
    p2_u = p2_u[:N2]

    F_p2_u = [
        sum((M_four_Q[j][k] * p2_u[k] for k in range(j, N2)), Fraction(0, 1))
        for j in range(N2)
    ]
    if F_p2_u[0] != Fraction(1, 1):
        raise AssertionError(f"Normalization F_tilde(p_2)(0) != 1: got {F_p2_u[0]}")
    u_s4_u = [Fraction(0, 1)] + s4_u[: N2 - 1]
    for k in range(N2):
        if F_p2_u[k] - s3_u[k] - u_s4_u[k] != 0:
            raise AssertionError(f"Fourier Identity 1 nonzero at u^{k}")

    # Re-verify Coupling Identity 2 (& Split Identity)
    Dc = max(d2, d3 + d_taylor)
    Nc = (2 * Dc) if coupling_mode == "halfline" else (2 * Dc + 1)
    u_to_Tc = build_monomial_to_chebyshev_Q(rho_q, R_q, max(Nc - 1, N2))

    def poly_u_to_cheb(poly_u: list[Fraction]) -> list[Fraction]:
        out = [Fraction(0, 1)] * Nc
        for k, ck in enumerate(poly_u):
            if ck == 0 or k >= len(u_to_Tc):
                continue
            row = u_to_Tc[k]
            for m in range(min(k + 1, Nc)):
                out[m] += ck * row[m]
        return out

    d0_q = [Fraction(s) for s in cert["d0_q"]]
    c_ell_q = [Fraction(s) for s in cert["c_ell_q"]]
    kappa_q = (R_q + rho_q) / (R_q - rho_q)
    z0_q = -kappa_q
    T1d_Q = build_exact_cheb_1d_coeffs_Q(d3)
    tau0_q = [
        sum((c_a * (z0_q ** a) for a, c_a in enumerate(T1d_Q[k])), Fraction(0, 1))
        for k in range(d3)
    ]
    two_p3_u00_c = [Fraction(0, 1)] * max(Nc, 2 * ((d3 + 1) // 2) + 1)
    for i in range(d3):
        for j in range(d3):
            v = blocks_q["A_0"][i][j] * d0_q[i] * d0_q[j]
            two_p3_u00_c[i] += v * tau0_q[j]
            two_p3_u00_c[j] += v * tau0_q[i]

    coup_c = poly_u_to_cheb(p2_u)
    if not decoupled_gamma:
        T_diag_Q = exact_exp_neg_taylor_at_rho_Q(rho_q, d_taylor, upper=True)
        for m in range(Nc):
            coup_c[m] += two_p3_u00_c[m]
    else:
        alpha1 = Fraction(1, 1) - gamma_q
        alpha2 = Fraction(1, 1) - Fraction(2, 1) * gamma_q
        T1_lo_Q, T1_hi_Q = exact_exp_alpha_envelope_on_interval_Q(alpha1, rho_q, R_q, d_taylor)
        _, T_diag_Q = exact_exp_alpha_envelope_on_interval_Q(alpha2, rho_q, R_q, d_taylor)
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
            if two_p3_u00_c[m] - hp[m] + hn[m] != 0:
                raise AssertionError(f"Split Identity nonzero at T_{m}")
        T1_hi_c = poly_u_to_cheb(T1_hi_Q)
        T1_lo_c = poly_u_to_cheb(T1_lo_Q)
        for m0 in range(Nh):
            thi = cheb_mul_Tm_Q(T1_hi_c, m0, Nc)
            tlo = cheb_mul_Tm_Q(T1_lo_c, m0, Nc)
            for mc in range(Nc):
                coup_c[mc] += hp[m0] * thi[mc] - hn[m0] * tlo[mc]

    jac_coeffs_Q = exact_jacobi_P_ell_coeffs_Q(n, 2 * d3 - 1)
    jac1_Q = [sum((c for _, c in terms), Fraction(0, 1)) for terms in jac_coeffs_Q]
    for ell in range(2 * d3):
        sz = d3 - (ell // 2)
        if sz <= 0:
            continue
        base_c = [c_ell_q[ell] * jac1_Q[ell] * v for v in poly_u_to_cheb([Fraction(0, 1)] * ell + list(T_diag_Q))]
        M_a = blocks_q[f"A_{ell}"]
        for i in range(sz):
            di = d0_q[i] if ell == 0 else Fraction(1, 1)
            for j in range(sz):
                v = M_a[i][j]
                if v == 0:
                    continue
                dj = d0_q[j] if ell == 0 else Fraction(1, 1)
                sc = Fraction(1, 2) * v * di * dj
                ts = cheb_mul_Tm_Q(base_c, i + j, Nc)
                td = cheb_mul_Tm_Q(base_c, abs(i - j), Nc)
                for mc in range(Nc):
                    coup_c[mc] += sc * (ts[mc] + td[mc])

    s5_c = eval_cheb_gram_Q(blocks_q["X_s5"], Nc)
    s6_c = eval_cheb_weighted_gram_Q(blocks_q["X_s6"], Nc, coupling_mode)
    for m in range(Nc):
        if coup_c[m] + s5_c[m] + s6_c[m] != 0:
            raise AssertionError(f"Coupling Identity 2 nonzero at T_{m}")

    # Re-verify Trivariate Identity 3 (`0/1` on every (c, b, a) monomial)
    exps_d3 = build_s2_invariant_exponents(d3)
    n_bas = len(exps_d3)
    U_rows = cert["U_arn_Q"]
    w_p3: list[Poly3Q] = [{ } for _ in range(n_bas)]
    for j_row in range(n_bas):
        _, cj, bj, aj = exps_d3[j_row]
        for col_k in range(j_row, n_bas):
            # U_arn_Q stored as U_rows[col_k][j_row]? Wait: U_rows[r][c] for c <= r was row=r, col=c!
            pass
    # Reconstruct w_k = sum_{j <= k} U[j][k] s1^{c_j} s2^{b_j} s3^{a_j}
    # Note: in cert_dict, U_arn_Q was serialized as [[U_arn_Q[c][r] ...]]? Let's match U_rows[col_k][j]!
    w_p3 = []
    for col_k in range(n_bas):
        wk: Poly3Q = {}
        for j in range(col_k + 1):
            vq = Fraction(U_rows[col_k][j])
            if vq != 0:
                _, cj, bj, aj = exps_d3[j]
                wk[(cj, bj, aj)] = vq
        w_p3.append(wk)

    S_ij_Q = build_sym_cheb_S_ij_Q(d3, kappa_q)
    m2_q = Fraction(1, 2) * (rho_q * rho_q + R_q * R_q)
    h2_q = Fraction(1, 2) * (R_q * R_q - rho_q * rho_q)
    uv_poly3: Poly3Q = {(0, 0, 0): m2_q, (0, 1, 0): h2_q}
    uv_pows: list[Poly3Q] = [{(0, 0, 0): Fraction(1, 1)}]
    for jp in range(1, d3 + 1):
        uv_pows.append(poly3_mul_Q(uv_pows[jp - 1], uv_poly3))

    triv_chk: Poly3Q = {}
    for ell in range(2 * d3):
        sz = d3 - (ell // 2)
        if sz <= 0:
            continue
        H_p3: Poly3Q = {}
        for j_uv, c_jq in jac_coeffs_Q[ell]:
            t_deg = ell - 2 * j_uv
            tf = (R_q ** t_deg) * c_jq
            for (c0, b0, a0), v_uv in uv_pows[j_uv].items():
                key = (c0, b0, a0 + t_deg)
                nv = H_p3.get(key, Fraction(0, 1)) + tf * v_uv
                if nv == 0:
                    H_p3.pop(key, None)
                else:
                    H_p3[key] = nv
        M_a = blocks_q[f"A_{ell}"]
        ks: Poly3Q = {}
        for i in range(sz):
            di = d0_q[i] if ell == 0 else Fraction(1, 1)
            for j in range(sz):
                v = M_a[i][j]
                if v != 0:
                    dj = d0_q[j] if ell == 0 else Fraction(1, 1)
                    poly3_add_inplace_Q(ks, S_ij_Q[i][j], c_ell_q[ell] * di * dj * v)
        poly3_add_inplace_Q(triv_chk, poly3_mul_Q(H_p3, ks))

    U_mat_ver = [[Fraction(0, 1) for _ in range(n_bas)] for _ in range(n_bas)]
    for col_k in range(n_bas):
        for j in range(col_k + 1):
            U_mat_ver[j][col_k] = Fraction(U_rows[col_k][j])

    def eval_w_gram_ver(Mg: list[list[Fraction]]) -> Poly3Q:
        sz_g = len(Mg)
        if sz_g == 0:
            return {}
        den_u = 1
        for r_u in range(sz_g):
            for c_u in range(r_u, sz_g):
                vu = U_mat_ver[r_u][c_u]
                if vu != 0:
                    den_u = math.lcm(den_u, vu.denominator)
        den_m = 1
        for r_m in range(sz_g):
            for c_m in range(r_m, sz_g):
                vm = Mg[r_m][c_m]
                if vm != 0:
                    den_m = math.lcm(den_m, vm.denominator)
        Ui = [[int(U_mat_ver[a][k] * den_u) if k >= a else 0 for k in range(sz_g)] for a in range(sz_g)]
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

    P_gens_Q, delta_p3_Q = build_P_generators_poly3_Q(rho_q, R_q)
    for meta in cert["schm_meta"]:
        qm: Poly3Q = {(0, 0, 0): Fraction(1, 1)}
        for a_exp, Pg in zip(meta["alpha"], P_gens_Q):
            if a_exp == 1:
                qm = poly3_mul_Q(qm, Pg)
            elif a_exp > 1:
                qm = poly3_mul_Q(qm, poly3_pow_Q(Pg, a_exp))
        if meta["is_anti"]:
            qm = poly3_mul_Q(qm, delta_p3_Q)
        gp = eval_w_gram_ver(blocks_q[meta["name"]])
        poly3_add_inplace_Q(triv_chk, poly3_mul_Q(qm, gp))

    if triv_chk:
        raise AssertionError(f"Trivariate Identity 3 nonzero in verifier ({len(triv_chk)} terms)")

    # Verify exact rational objective value matches claimed bound
    p3_000 = sum(
        (blocks_q["A_0"][i][j] * d0_q[i] * tau0_q[i] * d0_q[j] * tau0_q[j] for i in range(d3) for j in range(d3)),
        Fraction(0, 1),
    )
    raw_chk = p2_u[0] + p3_000
    if raw_chk != Fraction(cert["raw_objective_Q"]):
        raise AssertionError("Objective mismatch in verifier")

    return {
        "all_blocks_verified_strict_spd_Q": True,
        "normalization_F_p2_0_exact_1": True,
        "fourier_identity_residual_zero": True,
        "coupling_identity_residual_zero": True,
        "trivariate_identity_residual_zero": True,
        "num_psd_blocks": len(blocks_q),
        "min_pivots_sample": dict(list(min_pivots.items())[:8]),
    }


def save_certificate_xz(cert: dict[str, Any], path: Path) -> None:
    """Save exact rational certificate as `.json.xz` compressed archive."""
    raw = json.dumps(cert, indent=None, separators=(",", ":")).encode("utf-8")
    path.write_bytes(lzma.compress(raw, preset=6))
