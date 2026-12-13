"""Splice auto-generated 7-bit ASCII LaTeX tables and exact verified numbers into `paper/main.tex`.

Enforces GEMINI.md Rule 5-6 (zero manual transcription):
  1. Runs `generate_paper_tables.py` to build section-aligned 7-bit ASCII LaTeX tables directly from
     verified JSON reports (`world_records_d4_to_d16_report.json`, `lattice_world_records_report.json`,
     `voronoi_exterior_4_to_7_report.json`, and `cyclic_9_to_48_world_records_report.json`).
  2. Inlines each table block into its corresponding section of `paper/main.tex` so `paper/main.tex`
     remains a single self-contained 7-bit ASCII file for arXiv / Zenodo / journal submission.
  3. Updates the inline `n = 4` outward-rounded 9-decimal example in Section 6.1 directly from the
     verified JSON fraction.
"""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import re

from generate_paper_tables import fmt_eucl_ceil_dec, main as build_tables

HERE = Path(__file__).resolve().parent


def _splice_marker(tex: str, tag: str, content: str) -> str:
    begin_m = f"% <<BEGIN_{tag}>>"
    end_m = f"% <<END_{tag}>>"
    block = f"{begin_m}\n{content.strip()}\n{end_m}"
    if begin_m in tex and end_m in tex:
        return re.sub(
            rf"{re.escape(begin_m)}[\s\S]*?{re.escape(end_m)}",
            lambda _: block,
            tex,
        )
    raise RuntimeError(f"Could not find marker {begin_m} .. {end_m} in paper/main.tex")


def main() -> None:
    build_tables()
    pdir = HERE / "paper"
    main_path = pdir / "main.tex"
    tex = main_path.read_text(encoding="ascii")

    tex = _splice_marker(tex, "AUTO_GENERATED_TABLES", (pdir / "generated_tables_eucl.tex").read_text(encoding="ascii"))
    tex = _splice_marker(tex, "LATTICE_AUTO_TABLES", (pdir / "generated_tables_lattice.tex").read_text(encoding="ascii"))
    tex = _splice_marker(tex, "VORONOI_AUTO_TABLE", (pdir / "generated_tables_voronoi.tex").read_text(encoding="ascii"))
    tex = _splice_marker(tex, "CYCLIC_AUTO_TABLES", (pdir / "generated_tables_cyclic.tex").read_text(encoding="ascii"))

    eucl = json.loads((HERE / "world_records_d4_to_d16_report.json").read_text(encoding="utf-8"))
    rec4 = next(r for r in eucl["records"] if int(r["n"]) == 4)
    ub4_ceil9 = fmt_eucl_ceil_dec(4, Fraction(rec4["bound_rational_coeff_Q"]), 9)
    ub4 = float(rec4["certified_upper_bound"])
    tut4 = float(rec4["tutunov_2025"])
    diff4 = ub4 - tut4
    tex = re.sub(
        r"to \$\\mathbf\{0\.636[0-9]+\}\$ \(an improvement of \$-[0-9.]+\s*\\times\s*10\^\{-5\}\$",
        f"to $\\\\mathbf{{{ub4_ceil9}}}$ (an improvement of ${diff4 * 1e5:.2f} \\\\times 10^{{-5}}$",
        tex,
    )

    tex.encode("ascii")
    main_path.write_text(tex, encoding="ascii")
    print(f"Spliced verified tables and numbers into {main_path} ({len(tex)} ASCII bytes)")


if __name__ == "__main__":
    main()
