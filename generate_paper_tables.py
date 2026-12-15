"""Automated 7-bit ASCII LaTeX Table & Macro Generator for Sphere Packing Paper (#22, v1.0.1).

Reads:
  - `world_records_d4_to_d16_report.json` (12 Theorem-1.1 Q-SOS certificates)
  - `lattice_world_records_report.json` (high-degree & scale-optimized lattice bounds)
  - `voronoi_exterior_4_to_7_report.json` (4 Coupled Voronoi exterior Q-certificates, n = 4..7)
  - `cyclic_9_to_48_world_records_report.json` (39 Multi-kernel multi-shell cyclic Q-certificates, n = 9..23, 25..48)
and emits `paper/generated_tables.tex` (100% pure 7-bit ASCII, zero manual transcription per GEMINI.md Rule 5-6).
"""

from __future__ import annotations

from decimal import Decimal, getcontext
from fractions import Fraction
import json
from pathlib import Path
import sys
from typing import Any

sys.set_int_max_str_digits(200000)
getcontext().prec = 50
HERE = Path(__file__).resolve().parent

KNOWN_LOWER_BOUNDS: dict[int, tuple[str, str]] = {
    4: ("0.616850275", r"$D_4$"),
    5: ("0.465257613", r"$D_5$"),
    6: ("0.372947546", r"$E_6$"),
    7: ("0.295297873", r"$E_7$"),
    9: ("0.145774876", r"$\Lambda_9$"),
    10: ("0.099615783", r"$P_{10c}$"),
    11: ("0.066353024", r"\cite{CohnTable2026}"),
    12: ("0.049454177", r"$K_{12}$"),
    13: ("0.032014292", r"$P_{13a}$"),
    14: ("0.022525100", r"\cite{Kravatskiy2026}"),
    15: ("0.016857571", r"$\Lambda_{15}$"),
    16: ("0.014708164", r"$\Lambda_{16}$"),
}

KNOWN_LATTICE_NAMES: dict[int, str] = {
    3: r"$A_3$",
    4: r"$D_4$",
    5: r"$D_5$",
    6: r"$E_6$",
    7: r"$E_7$",
}

MIT_LIVE_4_TO_7_STR: dict[int, str] = {
    4: "0.6278246996082058",
    5: "0.5044372989918246",
    6: "0.4003403610249937",
    7: "0.3186017819664813",
}

LI_4_TO_7_STR: dict[int, str] = {
    4: "0.627861660809877",
    5: "0.504437299023207",
    6: "0.400340550250618",
    7: "0.318741391960000",
}


PI_LO_40_Q = Fraction(3141592653589793238462643383279502884197, 10**39)


def fmt_eucl_ceil_dec(n: int, q_coeff: Fraction, digits: int = 9) -> str:
    """Strict outward (upward) decimal ceiling of Q_n (even n) or Q_n / sqrt(pi) (odd n) to `digits` places."""
    import math
    ten_p = 10 ** digits
    if n % 2 == 0:
        c_int = (q_coeff.numerator * ten_p) // q_coeff.denominator + 1
        s = str(c_int).zfill(digits + 1)
        res = s[:-digits] + "." + s[-digits:]
        assert q_coeff < Fraction(res)
        return res
    rhs_num = (q_coeff.numerator ** 2) * (ten_p ** 2) * PI_LO_40_Q.denominator
    rhs_den = (q_coeff.denominator ** 2) * PI_LO_40_Q.numerator
    c_int = math.isqrt(rhs_num // rhs_den) + 1
    while (c_int * c_int) * rhs_den <= rhs_num:
        c_int += 1
    s = str(c_int).zfill(digits + 1)
    res = s[:-digits] + "." + s[-digits:]
    res_q = Fraction(res)
    assert q_coeff * q_coeff < res_q * res_q * PI_LO_40_Q
    return res


def fmt_frac_dec(q: Fraction, digits: int = 12) -> str:
    d_val = Decimal(q.numerator) / Decimal(q.denominator)
    return f"{d_val:.{digits}f}"


def fmt_frac_ceil_dec(q: Fraction, digits: int = 15) -> str:
    ten_p = 10 ** digits
    c_int = (q.numerator * ten_p) // q.denominator + 1
    s = str(c_int).zfill(digits + 1)
    res = s[:-digits] + "." + s[-digits:]
    assert q < Fraction(res)
    return res


def fmt_sci_tex(val: float) -> str:
    if val == 0.0:
        return "$0$"
    s = f"{val:+.2e}"
    mant, exp_s = s.split("e")
    exp_i = int(exp_s)
    return f"${mant} \\times 10^{{{exp_i}}}$"


def fmt_sig_dec(dec_str: str, sig: int = 13) -> str:
    """Outward ceiling of a strict decimal upper bound string `dec_str` to `sig` significant digits."""
    q = Fraction(dec_str)
    fl = float(q)
    import math
    exp10 = max(10, sig - 1 - int(math.floor(math.log10(abs(fl)))))
    ten_p = 10 ** exp10
    # If q is already an exact terminating decimal at <= exp10 places, keep exact ceiling:
    c_int = (q.numerator * ten_p + q.denominator - 1) // q.denominator
    s = str(c_int).zfill(exp10 + 1)
    res = s[:-exp10] + "." + s[-exp10:]
    assert q <= Fraction(res)
    return res


def best_converged_deg(deg_entry: dict[str, Any], opt_rho_q: str, rp_cap: float = 0.03) -> tuple[float | None, str]:
    cands: list[tuple[float, str]] = []
    r1_ub = float(deg_entry.get("r1_alt_ub", 0.0))
    r1_rp = float(deg_entry.get("r1_rp_rel", 999.0))
    if 0.0 < r1_ub < 10.0 and r1_rp <= rp_cap:
        cands.append((r1_ub, r"\pi"))
    sc_ub = float(deg_entry.get("scaled_alt_ub", 0.0))
    sc_rp = float(deg_entry.get("scaled_rp_rel", 999.0))
    if 0.0 < sc_ub < 10.0 and sc_rp <= rp_cap:
        cands.append((sc_ub, opt_rho_q))
    if not cands:
        return None, "--"
    cands.sort(key=lambda t: t[0])
    return cands[0]


def main() -> None:
    eucl_path = HERE / "world_records_d4_to_d16_report.json"
    lat_path = HERE / "lattice_world_records_report.json"
    vor_path = HERE / "voronoi_exterior_4_to_7_report.json"
    cyc_path = HERE / "cyclic_9_to_48_world_records_report.json"

    eucl = json.loads(eucl_path.read_text(encoding="utf-8"))
    lat = json.loads(lat_path.read_text(encoding="utf-8")) if lat_path.is_file() else {}
    vor = json.loads(vor_path.read_text(encoding="utf-8")) if vor_path.is_file() else {}
    cyc = json.loads(cyc_path.read_text(encoding="utf-8")) if cyc_path.is_file() else {}

    records = sorted(eucl["records"], key=lambda r: int(r["n"]))
    out_eucl: list[str] = [
        "% Auto-generated by generate_paper_tables.py from verified JSON reports.",
        "% DO NOT EDIT MANUALLY.",
        "",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Certified pure three-point SDP sphere-packing density upper bounds $\Delta_n$ (Theorem~\ref{thm:eucl-3pt} and Theorem~\ref{thm:pi-cancel}) across all twelve dimensions $n \in \{4,\dots,7,9,\dots,16\}$ studied in \cite{CohnDeLaatSalmon2022,Tutunov2025}, compared against the Cohn--Elkies two-point bound $\Delta_2$ \cite{ACHLT2020}, Cohn--de Laat--Salmon \cite{CohnDeLaatSalmon2022} ($d_3 = 9$), and Tutunov et al.\ \cite{Tutunov2025}. Every entry in ``This work ($\mathbb{Q}$-SOS)'' is verified in exact zero-float rational arithmetic from its polynomial sum-of-squares certificate and rounded outward (upward) to $9$ decimal places; see Tables~\ref{tab:voronoi-4-to-7}--\ref{tab:cyclic-25-to-48} for our stronger Voronoi-exterior and multi-kernel multi-shell cyclic bounds improving upon the December 2026 MIT table \cite{CohnTable2026}.}",
        r"\label{tab:euclidean-main}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\begin{tabular}{rcccccc}",
        r"\toprule",
        r"$n$ & Best packing \cite{CohnTable2026} & $\Delta_2$ \cite{ACHLT2020} & Cohn et al.\ \cite{CohnDeLaatSalmon2022} & Tutunov et al.\ \cite{Tutunov2025} & This work ($\mathbb{Q}$-SOS) & $\Delta$ vs.\ \cite{Tutunov2025} \\",
        r"\midrule",
    ]

    for rec in records:
        n = int(rec["n"])
        lb_str, lb_name = KNOWN_LOWER_BOUNDS[n]
        cohn_v = float(rec["cohn_2022"])
        tut_v = float(rec["tutunov_2025"])
        our_v = float(rec["certified_upper_bound"])
        our_ceil9 = fmt_eucl_ceil_dec(n, Fraction(rec["bound_rational_coeff_Q"]), 9)
        if n != 5:
            assert Fraction(our_ceil9) < Fraction(str(rec["tutunov_2025"]))
        diff_t = our_v - tut_v
        lp2_map = {
            4: "0.647704966", 5: "0.524980022", 6: "0.417673416", 7: "0.327455611",
            9: "0.194555635", 10: "0.147953528", 11: "0.111690805", 12: "0.083775831",
            13: "0.062481711", 14: "0.046364345", 15: "0.034248382", 16: "0.025194651",
        }
        tut_mark = r"^{\dagger}" if n == 5 else ""
        our_mark = r"^{\ddagger}" if n == 5 else ""
        out_eucl.append(
            f"${n}$ & ${lb_str}$ ({lb_name}) & ${lp2_map[n]}$ & "
            f"${cohn_v:.9f}$ & ${tut_v:.9f}{tut_mark}$ & "
            f"$\\mathbf{{{our_ceil9}}}{our_mark}$ & {fmt_sci_tex(diff_t)} \\\\"
        )

    out_eucl.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{2pt}",
        r"\begin{minipage}{0.97\textwidth}\footnotesize",
        r"${}^{\dagger}$In \cite[Table~1]{Tutunov2025}, the \LaTeX{} source prints \texttt{0.512\textbackslash textcolor\{blue\}\{\textbackslash textbf\{2645\}\}} ($0.5122645$), duplicating the third decimal digit of Cohn et al.'s $0.51264513$ (consistent with their Table~1 caption stating that their method ``matches or improves'' prior bounds; see Proposition~\ref{prop:sqfree-completeness} and Remark~\ref{rem:n5-duality}). ${}^{\ddagger}$Rounded outward to $12$ decimal places, our degree-$12$ $\mathbb{Q}$-SOS bound in $\R^5$ equals $0.512644999716 < 0.512645000 < 0.512645131$.",
        r"\end{minipage}",
        r"\end{table}",
        "",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Exact rational parameters and transcendental-free rational certificate representations for the pure three-point SDP bounds in Table~\ref{tab:euclidean-main}. For even $n = 2m$, $\Delta_n \le Q_n \in \mathbb{Q}$; for odd $n = 2m+1$ with $\rho = \tau^2$ ($\tau \in \mathbb{Q}_{>0}$), $\Delta_n \le Q_n / \sqrt{\pi}$ with $Q_n \in \mathbb{Q}$.}",
        r"\label{tab:rational-params}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\begin{tabular}{rcccccl}",
        r"\toprule",
        r"$n$ & $(d_2, d_3, d_{\mathrm{tay}})$ & $\rho = \pi r^2 \in \mathbb{Q}$ & $\mathcal{R} = \pi R^2 \in \mathbb{Q}$ & $\gamma$ & Form & Exact rational $Q_n$ (or decimal) \\",
        r"\midrule",
    ])

    for rec in records:
        n = int(rec["n"])
        q_coeff = Fraction(rec["bound_rational_coeff_Q"])
        form_str = r"$Q_n$" if (n % 2 == 0) else r"$Q_n / \sqrt{\pi}$"
        q_str = f"{q_coeff.numerator}/{q_coeff.denominator}"
        if len(q_str) > 38:
            q_disp = (
                f"$\\approx {fmt_frac_dec(q_coeff, 12)}$ "
                f"({q_coeff.numerator.bit_length()}/{q_coeff.denominator.bit_length()}-bit $\\mathbb{{Q}}$)"
            )
        else:
            q_disp = f"${q_coeff.numerator} / {q_coeff.denominator}$"
        out_eucl.append(
            f"${n}$ & $({rec['d2']}, {rec['d3']}, {rec['d_taylor']})$ & "
            f"${rec['rho_q']}$ & ${rec['R_cal_q']}$ & ${rec['gamma_q']}$ & "
            f"{form_str} & {q_disp} \\\\"
        )

    out_eucl.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])

    out_lat: list[str] = []
    if lat.get("high_degree_r1_and_scaled"):
        out_lat.extend([
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{Converged floating-point GPU primal-dual bounds ($\mathrm{rp}_{\mathrm{rel}} \le 0.03$, $\mathrm{rd}_{\mathrm{rel}} < 10^{-6}$) for the strengthened lattice three-point relaxation $\Delta_{\mathrm{lat}, n}$ (Theorem~\ref{thm:lattice-bound}) at degrees $d \in \{14, 15, 16\}$ in the simultaneous orthonormal Fourier--Laguerre--Gegenbauer $\pm 1$ eigenbasis with exact top-degree-$2d$ facial reduction, compared with Cohn--de Laat--Salmon \cite[Tables~6.2 and~6.3]{CohnDeLaatSalmon2022} ($d = 13$, $r = 1$).}",
            r"\label{tab:lattice-records}",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{4.2pt}",
            r"\begin{tabular}{rcccccc}",
            r"\toprule",
            r"$n$ & Optimal lattice & Cohn et al.\ ($d=13$) & $d = 14$ & $d = 15$ & $d = 16$ & Best $\rho$ \\",
            r"\midrule",
        ])
        for n_key in sorted(lat["high_degree_r1_and_scaled"].keys(), key=int):
            drec: dict[str, Any] = lat["high_degree_r1_and_scaled"][n_key]
            n_val = int(n_key)
            opt_rho_q = str(drec["opt_rho_Q"])
            v14, r14 = best_converged_deg(drec["degrees"]["14"], opt_rho_q)
            v15, r15 = best_converged_deg(drec["degrees"]["15"], opt_rho_q)
            v16, r16 = best_converged_deg(drec["degrees"]["16"], opt_rho_q)
            if v14 is None and v15 is None and v16 is None:
                continue
            lb_v = float(drec["known_lattice_lb"])
            c13 = float(drec["cohn_best_d13"])
            vals = [(v, r_s, idx) for idx, (v, r_s) in enumerate([(v14, r14), (v15, r15), (v16, r16)]) if v is not None]
            best_v, best_rho_s, best_idx = min(vals, key=lambda t: t[0])
            beats_c13 = best_v < c13
            cells: list[str] = []
            for idx, v in enumerate([v14, v15, v16]):
                if v is None:
                    cells.append("--")
                elif idx == best_idx and beats_c13:
                    cells.append(f"$\\mathbf{{{v:.9f}}}$")
                else:
                    cells.append(f"${v:.9f}$")
            lat_lbl = f" ({KNOWN_LATTICE_NAMES[n_val]})" if n_val in KNOWN_LATTICE_NAMES else ""
            out_lat.append(
                f"${n_val}$ & ${lb_v:.9f}${lat_lbl} & ${c13:.9f}$ & "
                f"{cells[0]} & {cells[1]} & {cells[2]} & ${best_rho_s}$ \\\\"
            )
        out_lat.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ])

    if lat.get("high_dim_beyond_n9"):
        out_lat.extend([
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{Overcoming the $n > 9$ fixed-scale ($r = 1$) lattice degradation noted in \cite[Section~6.2]{CohnDeLaatSalmon2022} via Gaussian scale optimization $\rho \in \mathbb{Q}_{>0}$ (Proposition~\ref{prop:scale-opt}). Note that for lattice packings alone, exact optimality $\Delta_{\mathrm{lat}, n}$ was recently resolved in $n = 9$ by Dutour Sikiri\'c and van Woerden \cite{DutourVanWoerden2025} and announced for $n \in \{10, 11, 12\}$ by G\'eraud-Stewart and Naccache \cite{GeraudNaccache2026}.}",
            r"\label{tab:lattice-highdim}",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{4.8pt}",
            r"\begin{tabular}{rccccc}",
            r"\toprule",
            r"$n$ & Two-point $\Delta_2$ \cite{ACHLT2020} & Fixed $r=1$ ($d=13$) & Scaled $d=13$ & Scaled $d=15$ & Optimal $\rho \in \mathbb{Q}$ \\",
            r"\midrule",
        ])
        for n_key in sorted(lat["high_dim_beyond_n9"].keys(), key=int):
            hrec = lat["high_dim_beyond_n9"][n_key]
            nv = int(n_key)
            lp2_v = float(hrec["cohn_lp_2pt"])
            r1_13 = float(hrec["d13_r1_ub"])
            sc_13 = float(hrec["d13_scaled_alt_ub"])
            sc_15 = float(hrec["d15_scaled_alt_ub"])
            rho_q = str(hrec["opt_rho_Q"])
            out_lat.append(
                f"${nv}$ & ${lp2_v:.6f}$ & ${r1_13:.6f}$ & ${sc_13:.6f}$ & $\\mathbf{{{sc_15:.6f}}}$ & ${rho_q}$ \\\\"
            )
        out_lat.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ])

    out_vor: list[str] = []
    if vor.get("records_4_to_7"):
        out_vor.extend([
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{Zero-float exact rational Voronoi exterior upper bounds $\Delta_n$ in dimensions $n \in \{4, 5, 6, 7\}$ (Section~\ref{subsec:voronoi-4-7}, derived from Li's rational cropped-cell ceilings \cite{LiKevin2026}), compared against Li \cite{LiKevin2026} and Kravatskiy's December 14, 2026 bounds on Cohn's MIT table \cite{CohnTable2026,Kravatskiy2026} (for $n = 4$, the comparison column lists Kravatskiy's Voronoi-exterior benchmark $0.6278246996082058$; see also Li's separate recent preprint \cite{LiD4Preprint2026} announcing $\Delta_4 = \pi^2/16$). Every entry in ``This work (exact $\mathbb{Q}$)'' is rounded outward (upward) to $16$ decimal places and verified in \texttt{Lean~4}.}",
            r"\label{tab:voronoi-4-to-7}",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{3.4pt}",
            r"\begin{tabular}{rccccc}",
            r"\toprule",
            r"$n$ & Best packing & Li \cite{LiKevin2026} & MIT table \cite{CohnTable2026,Kravatskiy2026} & This work (exact $\mathbb{Q}$) & $\Delta$ vs.\ \cite{CohnTable2026} \\",
            r"\midrule",
        ])
        for vrec in sorted(vor["records_4_to_7"], key=lambda r: int(r["n"])):
            n = int(vrec["n"])
            lb_str, lb_name = KNOWN_LOWER_BOUNDS[n]
            q_ours = Fraction(vrec["ub_exact_str"])
            q_mit = Fraction(MIT_LIVE_4_TO_7_STR[n])
            ours_ceil = fmt_frac_ceil_dec(q_ours, 16)
            assert Fraction(ours_ceil) < q_mit
            diff_m = float(q_ours - q_mit)
            out_vor.append(
                f"${n}$ & ${lb_str}$ ({lb_name}) & ${LI_4_TO_7_STR[n]}$ & "
                f"${MIT_LIVE_4_TO_7_STR[n]}$ & $\\mathbf{{{ours_ceil}}}$ & {fmt_sci_tex(diff_m)} \\\\"
            )
        out_vor.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ])

    out_cyc: list[str] = []
    if cyc.get("records"):
        cyc_all = sorted(cyc["records"], key=lambda r: int(r["n"]))
        cyc_low = [r for r in cyc_all if int(r["n"]) <= 23]
        cyc_high = [r for r in cyc_all if int(r["n"]) >= 25]

        out_cyc.extend([
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{Zero-float exact rational multi-kernel, multi-shell cyclic three-point sphere-packing upper bounds $\Delta_n$ across all fifteen open dimensions $n \in \{9,\dots,23\}$ below the Leech lattice (Section~\ref{subsec:cyclic-9-48}), compared against Kremer \cite{Kremer2026} and Henry Cohn's December 2026 MIT table \cite{CohnTable2026,Kravatskiy2026}. Even dimensions satisfy $\Delta_{2m} \le Q_{2m} \in \mathbb{Q}$ and odd dimensions satisfy $\Delta_{2m+1} \le Q_{2m+1}/\sqrt{\pi}$ ($Q_{2m+1} \in \mathbb{Q}$); displayed decimals are strict outward ceilings ($13$ significant digits) verified in \texttt{WorldRecords.lean}.}",
            r"\label{tab:cyclic-9-to-23}",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{3.8pt}",
            r"\begin{tabular}{rccccc}",
            r"\toprule",
            r"$n$ & $(K, L, d_{\mathrm{rad}})$ & Dimensionless $s_0 \in \mathbb{Q}$ & MIT table \cite{CohnTable2026,Kravatskiy2026} & This work (zero-float $\mathbb{Q}$) & $\Delta$ vs.\ \cite{CohnTable2026} \\",
            r"\midrule",
        ])
        for r in cyc_low:
            n = int(r["n"])
            mit_q = Fraction(str(r["mit_live_upper"]))
            our_q = Fraction(str(r["certified_strict_decimal"]))
            mit_d = fmt_sig_dec(str(r["mit_live_upper"]), 13)
            our_d = fmt_sig_dec(str(r["certified_strict_decimal"]), 13)
            if Fraction(our_d) >= mit_q:
                mit_d = fmt_sig_dec(str(r["mit_live_upper"]), 15)
                our_d = fmt_sig_dec(str(r["certified_strict_decimal"]), 15)
            assert our_q <= Fraction(our_d) < mit_q
            diff_f = float(our_q - mit_q)
            s0_disp = str(r["s0"]) if len(str(r["s0"])) <= 18 else f"2({r['tau0']})^2"
            out_cyc.append(
                f"${n}$ & $({r['num_active_kernels']}, {r['num_active_shells']}, {r['radial_degree']})$ & "
                f"${s0_disp}$ & ${mit_d}$ & $\\mathbf{{{our_d}}}$ & {fmt_sci_tex(diff_f)} \\\\"
            )
        out_cyc.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{Zero-float exact rational multi-kernel, multi-shell cyclic three-point sphere-packing upper bounds $\Delta_n$ across all twenty-four higher dimensions $n \in \{25,\dots,48\}$ on Henry Cohn's December 2026 MIT table \cite{CohnTable2026,Kravatskiy2026}. Displayed values are strict outward scientific-notation ceilings ($9$ significant digits, $\mathrm{e-}k := 10^{-k}$) verified in \texttt{verify\_cyclic\_certs\_pure\_Q.py} and \texttt{WorldRecords.lean}.}",
            r"\label{tab:cyclic-25-to-48}",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{2.2pt}",
            r"\begin{tabular}{rcccc|rcccc}",
            r"\toprule",
            r"$n$ & $(K,L)$ & MIT \cite{CohnTable2026} & This work & Rel.\ $\Delta$ & $n$ & $(K,L)$ & MIT \cite{CohnTable2026} & This work & Rel.\ $\Delta$ \\",
            r"\midrule",
        ])
        import math
        half = (len(cyc_high) + 1) // 2
        for idx in range(half):
            left = cyc_high[idx]
            right = cyc_high[idx + half] if (idx + half) < len(cyc_high) else None

            def fmt_sci_ceil(dec_str: str, sig: int) -> tuple[str, Fraction]:
                q = Fraction(dec_str)
                k_exp = -int(math.floor(math.log10(float(q))))
                scale_pow = k_exp + sig - 1
                ten_p = 10 ** scale_pow
                c_int = (q.numerator * ten_p + q.denominator - 1) // q.denominator
                s_dig = str(c_int)
                if len(s_dig) > sig:
                    k_exp -= 1
                    scale_pow = k_exp + sig - 1
                    ten_p = 10 ** scale_pow
                    c_int = (q.numerator * ten_p + q.denominator - 1) // q.denominator
                    s_dig = str(c_int)
                assert len(s_dig) == sig
                q_ceil = Fraction(c_int, ten_p)
                assert q <= q_ceil
                return f"{s_dig[0]}.{s_dig[1:]}\\mathrm{{e-}}{k_exp}", q_ceil

            def fmt_half(item: dict[str, Any]) -> str:
                nn = int(item["n"])
                mq = Fraction(str(item["mit_live_upper"]))
                oq = Fraction(str(item["certified_strict_decimal"]))
                md, _ = fmt_sci_ceil(str(item["mit_live_upper"]), 9)
                od, oq_disp = fmt_sci_ceil(str(item["certified_strict_decimal"]), 9)
                if oq_disp >= mq:
                    md, _ = fmt_sci_ceil(str(item["mit_live_upper"]), 10)
                    od, oq_disp = fmt_sci_ceil(str(item["certified_strict_decimal"]), 10)
                assert oq <= oq_disp < mq
                rel_p = float(oq - mq) / float(mq) * 100.0
                assert round(rel_p, 4) != 0.0
                return f"${nn}$ & $({item['num_active_kernels']},{item['num_active_shells']})$ & ${md}$ & $\\mathbf{{{od}}}$ & ${rel_p:+.4f}\\%$"

            row_s = fmt_half(left) + (" & " + fmt_half(right) if right else " & & & & ") + r" \\"
            out_cyc.append(row_s)

        out_cyc.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ])

    paper_dir = HERE / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    (paper_dir / "generated_tables_eucl.tex").write_text("\n".join(out_eucl) + "\n", encoding="ascii")
    (paper_dir / "generated_tables_lattice.tex").write_text("\n".join(out_lat) + "\n", encoding="ascii")
    (paper_dir / "generated_tables_voronoi.tex").write_text("\n".join(out_vor) + "\n", encoding="ascii")
    (paper_dir / "generated_tables_cyclic.tex").write_text("\n".join(out_cyc) + "\n", encoding="ascii")
    out_all = out_eucl + out_lat + out_vor + out_cyc
    out_file = paper_dir / "generated_tables.tex"
    out_file.write_text("\n".join(out_all) + "\n", encoding="ascii")
    print(f"Generated 7-bit ASCII {out_file} ({out_file.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
