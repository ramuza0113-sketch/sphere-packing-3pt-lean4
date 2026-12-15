# Dimensionless Rational Euclidean & Lattice Three-Point Sphere Packing Certificates (`SpherePackingCert` `v1.0.4`)

Author: Katsutoshi Hashimoto (Independent Researcher, Kyoto, Japan; ORCID: [`0009-0009-8292-5085`](https://orcid.org/0009-0009-8292-5085))

This repository accompanies the manuscript:

> Dimensionless Rational Reductions, Facial Reduction, and Certified Three-Point Upper Bounds for Euclidean and Lattice Sphere Packing (`v1.0.4`, December 15, 2026).
> Preprint Concept DOI: [`10.5281/zenodo.25161938`](https://doi.org/10.5281/zenodo.25161938) (cited as Reference `[23]` on Henry Cohn's MIT sphere-packing table [`cohn.mit.edu/sphere-packing/`](https://cohn.mit.edu/sphere-packing/))
> Software & Certificates Concept DOI: [`10.5281/zenodo.25161909`](https://doi.org/10.5281/zenodo.25161909)
> Repository: [`https://github.com/ramuza0113-sketch/sphere-packing-3pt-lean4`](https://github.com/ramuza0113-sketch/sphere-packing-3pt-lean4)

## Overview

1. Zero-float exact rational improvements across every open upper bound on Henry Cohn's December 2026 MIT sphere-packing table (`n in {5, 6, 7, 9..23, 25..48}`, plus Kravatskiy's Voronoi-exterior benchmark in `n = 4`):
   - Coupled Delaunay subface circumradius increment ($c - b \ge (2-b)^2/(4-b)$), sharp tangential-square Voronoi $2$-face exterior-gain share $\eta_5 = \eta_6 = 1$ ($Q_5 = 17/10$, $Q_6 = 26/15$) and $2\pi$ polar-sector convex-profile share ($> 0.80$ at $Q_7 = 37/21$), order-$50$ Fuss–Catalan ordered-simplex moment recurrences in $n \in \{5, 6\}$ (`0.5044372988368534` and `0.4003400174053491`), and $80{,}000$-leaf ($K_7 = 80$) $2$D-dyadic box-adapted Cauchy–Schwarz / $5$-node Curry–Schoenberg B-spline integration in $n = 7$ (`0.3185122199272240`, `certificates/cert_voronoi_7d_2dtree.json.xz`).
   - Multi-kernel, multi-shell dimensionless cyclic three-point certificates in $n \in \{9..23, 25..48\}$ (`certificates_cyclic/cert_cyclic_n{9..23,25..48}.json.xz`, `cyclic_9_to_48_world_records_report.json`): up to $K = 6$ rational cyclic kernels ($44$–$80$ knots), self-contained exact-$\mathbb{Q}$ `SDD-SOS` Bachoc–Vallentin $3$-point spherical-code shell certificates in $\mathbb{R}^9$ ($M \le 370$ at $\tau = 503/500$, $M \le 448$ at $\tau = 53/50$) and $\mathbb{R}^{16}$ ($M \le 7{,}512$ at $\tau = 500/499$, $M \le 8{,}078$ at $\tau = 101/100$), and degree-$155$ dimensionless $\pi$-cancelled radial Laguerre expansions.
2. Twelve zero-float exact rational $\mathbb{Q}$ sum-of-squares certificates for the pure truncated three-point SDP relaxation (`certificates/cert_euclidean_3pt_n{4,5,6,7,9,10,11,12,13,14,15,16}.json.xz`, `world_records_d4_to_d16_report.json`), strictly improving upon Cohn–de Laat–Salmon (`arXiv:2206.15373`) and Tutunov et al. (`arXiv:2512.04829`) across all 12 studied dimensions.
3. Four standalone zero-float Python standard-library verifiers (requiring only Python 3.10+ stdlib with zero floating-point operations):
   - `verify_sphere_packing_certs.py`: verifies all 12 pure three-point $\mathbb{Q}$-SOS certificates (1,028 PSD blocks, `0/1` polynomial residuals).
   - `voronoi_exterior_4_to_7_exact.py`: verifies all coupled Voronoi exterior bounds in $\mathbb{R}^4 \dots \mathbb{R}^7$ (including `certificates/cert_voronoi_7d_2dtree.json.xz`) in exact integer and `fractions.Fraction` arithmetic.
   - `verify_bv3pt_sdd_pure_Q.py`: verifies all 4 self-contained Bachoc–Vallentin 3-point spherical-code shell certificates over $\mathbb{Q}$ (`0/1` polynomial residuals).
   - `verify_cyclic_certs_pure_Q.py`: verifies all 39 multi-kernel, multi-shell cyclic certificates across $n \in \{9..23, 25..48\}$ via primitive integer Sturm sequences and $384$-bit directed integer interval arithmetic.
4. Pure-kernel `Lean 4` formalization (`lean4_formal/SpherePackingCert`, Lean `v4.35.0`, 96 audited declarations, zero external dependencies beyond `Init`, zero `sorry`, zero `native_decide`, zero custom axioms):
   - `SpherePackingCert/Basic.lean`: 17 core general theorems (`threePointPacking_sound`, `cyclicKernel_doubleSum_bound`, `cyclicThreePoint_sound`, `nestedCircumradius_diff_bound`, `tailSum_quadForm_eq`, `transitionPair_quarter_gain_bound`, `closedQuad_rho_excess_nonneg`, `telescopic_long_sector_weight_bound`, `latticeThreePoint_sound`, `latticeTopDegree_pointwise_zero`, `altTwoPowBinom_eq_negOnePow`, `evenPiCancel_crossMul`, `intSOS_quadForm_nonneg`, `sdd_bilinear_nonneg`, `intSDDSOS_quadForm_nonneg`, `allRangeFuel_iff`, `negOnePow_even`).
   - `SpherePackingCert/WorldRecords.lean`: 79 auto-generated kernel-checked `rfl` Mercer $A_0^{\mathbb{Q}}$ positivity certificates and exact integer cross-multiplied strict improvement theorems across all 12 pure three-point dimensions and all 43 certified MIT rows.
5. GPU preconditioned SDP engines and 106-bit double-double polisher (`euclidean_3pt_engine.py`, `dd106_mehrotra_polisher.py`, `exact_rational_certifier.py`, and `lattice_3pt_engine.py`).

## Quick Verification (Zero External Dependencies)

### 1. Standalone Zero-Float Rational Certificate Verification
```bash
python verify_sphere_packing_certs.py
python voronoi_exterior_4_to_7_exact.py
python verify_bv3pt_sdd_pure_Q.py
python verify_cyclic_certs_pure_Q.py
```

### 2. Pure-Kernel `Lean 4` Build & Axiom Audit (96 Declarations)
```bash
cd lean4_formal
lake build
lake env lean scripts/verify_axioms.lean
```

## License

Released under the MIT License.
