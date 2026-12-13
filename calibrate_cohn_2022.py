"""Mandatory Calibration & Baseline Sweep across All 12 Open Dimensions n in {4..7, 9..16}.

Verifies:
  1. 8-9 digit exact reproduction of Cohn-de Laat-Salmon (2022, Table 1.1) across all 12 open dimensions
     n in {4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16} at d_3 = 9, d_2 = 24, d_taylor = 24, r = 1 (rho = pi),
     and Cohn's published truncation radii R.
  2. Immediate baseline comparison of `compact_ml + schmudgen_deg3` at d_3 = 9 (even before optimizing
     rational (rho, R_cal, gamma) or increasing degree to d_3 = 10, 11) against Tutunov et al. (Dec 2025,
     arXiv:2512.04829, Table 1).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

from euclidean_3pt_engine import build_euclidean_3pt_problem, solve_euclidean_3pt_sdp


COHN_TABLE_1_1: dict[int, tuple[float, float]] = {
    3: (1.886835, 0.770270440),
    4: (1.664634, 0.636107333),
    5: (1.501370, 0.512645131),
    6: (1.470906, 0.410303282),
    7: (1.402837, 0.321147106),
    9: (1.383568, 0.19112042),
    10: (1.331593, 0.14341009),
    11: (1.209355, 0.10672529),
    12: (1.182417, 0.07971177),
    13: (1.140159, 0.06016444),
    14: (1.152887, 0.04506122),
    15: (1.120467, 0.03375644),
    16: (1.148582, 0.02499441),
}

TUTUNOV_2025_SOTA: dict[int, float] = {
    4: 0.63610277,
    5: 0.51226450,
    6: 0.41029050,
    7: 0.32111475,
    9: 0.19099063,
    10: 0.14340271,
    11: 0.10672201,
    12: 0.07970660,
    13: 0.06012103,
    14: 0.04501031,
    15: 0.03372585,
    16: 0.02492121,
}


def main() -> None:
    t_all = time.perf_counter()
    rho_pi = math.pi
    R_n4, cohn_n4 = COHN_TABLE_1_1[4]
    Rcal_n4 = math.pi * (R_n4 ** 2)

    print("=== Gate 1: n=4, d3=9 Exact Calibration (halfline vs compact_ml Putinar) ===")
    gate1_records = []
    for cmode in ("halfline", "compact_ml"):
        prob = build_euclidean_3pt_problem(
            4, 24, 9, rho_pi, Rcal_n4,
            d_taylor=24, coupling_mode=cmode, schmudgen_mode="putinar", cohn_s_deg_rule=True,
        )
        res = solve_euclidean_3pt_sdp(prob, max_iter=95, tol=1e-11, use_gpu=True, max_gpu_duty=0.74)
        print(
            f"  mode={cmode:10s} | ub={res['density_ub']:.9f} dual={res['density_dual']:.9f} "
            f"(Cohn={cohn_n4:.9f}, diff={res['density_ub']-cohn_n4:+.2e}) | "
            f"it={res['iters']:2d} rp={res['rp_rel']:.1e} rd={res['rd_rel']:.1e} t={res['solve_sec']:.2f}s",
            flush=True,
        )
        gate1_records.append({
            "coupling_mode": cmode,
            "density_ub": res["density_ub"],
            "density_dual": res["density_dual"],
            "cohn_2022": cohn_n4,
            "diff": res["density_ub"] - cohn_n4,
            "iters": res["iters"],
            "rp_rel": res["rp_rel"],
            "rd_rel": res["rd_rel"],
            "solve_sec": res["solve_sec"],
        })

    print("\n=== Gate 2: All 12 Open Dimensions n in {4..7, 9..16} at d3=9 (Calibration & Schmudgen3) ===")
    dim_records = []
    beat_count = 0
    for n in [4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16]:
        R_c, cohn_ub = COHN_TABLE_1_1[n]
        Rcal = math.pi * (R_c ** 2)
        tut_ub = TUTUNOV_2025_SOTA[n]

        p_cal = build_euclidean_3pt_problem(
            n, 24, 9, rho_pi, Rcal,
            d_taylor=24, coupling_mode="halfline", schmudgen_mode="putinar", cohn_s_deg_rule=True,
        )
        r_cal = solve_euclidean_3pt_sdp(p_cal, max_iter=95, tol=1e-11, use_gpu=True, max_gpu_duty=0.74)

        p_enh = build_euclidean_3pt_problem(
            n, 24, 9, rho_pi, Rcal,
            d_taylor=24, coupling_mode="compact_ml", schmudgen_mode="schmudgen_deg3", cohn_s_deg_rule=False,
        )
        r_enh = solve_euclidean_3pt_sdp(p_enh, max_iter=95, tol=1e-11, use_gpu=True, max_gpu_duty=0.74)

        beats_tut = r_enh["density_ub"] < tut_ub
        if beats_tut:
            beat_count += 1
        tag = "BEATS_SOTA" if beats_tut else "needs_rR_opt"
        print(
            f"  n={n:2d} | Calib={r_cal['density_ub']:.9f} (Cohn={cohn_ub:.9f}, d={r_cal['density_ub']-cohn_ub:+.2e}) | "
            f"Schm3(r=1)={r_enh['density_ub']:.9f} vs Tut25={tut_ub:.9f} ({r_enh['density_ub']-tut_ub:+.2e}) [{tag}] | "
            f"rp={r_enh['rp_rel']:.1e} t={r_enh['solve_sec']:.1f}s",
            flush=True,
        )
        dim_records.append({
            "n": n,
            "R_cohn": R_c,
            "cohn_2022": cohn_ub,
            "calib_ub": r_cal["density_ub"],
            "calib_dual": r_cal["density_dual"],
            "calib_rp": r_cal["rp_rel"],
            "calib_rd": r_cal["rd_rel"],
            "schm3_fixed_r1_ub": r_enh["density_ub"],
            "schm3_fixed_r1_dual": r_enh["density_dual"],
            "schm3_rp": r_enh["rp_rel"],
            "schm3_rd": r_enh["rd_rel"],
            "tutunov_2025": tut_ub,
            "diff_vs_tutunov_fixed_r1": r_enh["density_ub"] - tut_ub,
            "beats_tutunov_at_fixed_r1": beats_tut,
            "solve_sec": r_enh["solve_sec"],
        })

    out_path = Path(__file__).resolve().parent / "calibration_cohn_2022_report.json"
    out_path.write_text(
        json.dumps(
            {
                "gate1_n4_modes": gate1_records,
                "all_12_dims_d3_9": dim_records,
                "fixed_r1_sota_beats": beat_count,
                "total_sec": time.perf_counter() - t_all,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nCompleted 12-dim calibration ({beat_count}/12 already beat Tutunov 2025 at fixed r=1). Saved to {out_path}")


if __name__ == "__main__":
    main()
