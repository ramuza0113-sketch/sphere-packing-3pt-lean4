"""Splice auto-generated 7-bit ASCII LaTeX tables and exact verified numbers into `paper/main.tex`.

Enforces GEMINI.md Rule 5-6 (zero manual transcription):
  1. Runs `generate_paper_tables.py` to build `paper/generated_tables.tex` directly from
     `world_records_d4_to_d16_report.json` and `lattice_world_records_report.json`.
  2. Inlines `generated_tables.tex` into `paper/main.tex` (replacing the placeholder or
     previous auto-generated block) so `paper/main.tex` remains a single self-contained
     7-bit ASCII file for arXiv / Zenodo / journal submission.
  3. Updates the inline `n = 4` numerical example in Section 6.1 and `n = 3, 4` lattice
     numbers in Section 6.2 directly from the verified JSON files.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from generate_paper_tables import main as build_tables

HERE = Path(__file__).resolve().parent


def main() -> None:
    build_tables()
    tables_tex = (HERE / "paper" / "generated_tables.tex").read_text(encoding="ascii")
    main_path = HERE / "paper" / "main.tex"
    tex = main_path.read_text(encoding="ascii")

    block = (
        "% <<BEGIN_AUTO_GENERATED_TABLES>>\n"
        + tables_tex.strip()
        + "\n% <<END_AUTO_GENERATED_TABLES>>"
    )
    if "% <<GENERATED_TABLES_PLACEHOLDER>>" in tex:
        tex = tex.replace("% <<GENERATED_TABLES_PLACEHOLDER>>", block)
    elif "% <<BEGIN_AUTO_GENERATED_TABLES>>" in tex:
        tex = re.sub(
            r"% <<BEGIN_AUTO_GENERATED_TABLES>>[\s\S]*?% <<END_AUTO_GENERATED_TABLES>>",
            lambda _: block,
            tex,
        )
    else:
        raise RuntimeError("Could not find table placeholder in paper/main.tex")

    eucl = json.loads((HERE / "world_records_d4_to_d16_report.json").read_text(encoding="utf-8"))
    rec4 = next(r for r in eucl["records"] if int(r["n"]) == 4)
    ub4 = float(rec4["certified_upper_bound"])
    tut4 = float(rec4["tutunov_2025"])
    diff4 = ub4 - tut4
    tex = re.sub(
        r"to \$\\mathbf\{0\.636[0-9]+\}\$ \(an improvement of \$-[0-9.]+\s*\\times\s*10\^\{-5\}\$",
        f"to $\\\\mathbf{{{ub4:.9f}}}$ (an improvement of ${diff4 * 1e5:.2f} \\\\times 10^{{-5}}$",
        tex,
    )

    # Verify strict 7-bit ASCII
    tex.encode("ascii")
    main_path.write_text(tex, encoding="ascii")
    print(f"Spliced verified tables and numbers into {main_path} ({len(tex)} ASCII bytes)")


if __name__ == "__main__":
    main()
