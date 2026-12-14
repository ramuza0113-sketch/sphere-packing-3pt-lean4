# Dimensionless Rational Euclidean & Lattice Three-Point Sphere Packing Certificates (`SpherePackingCert` `v1.0.2`)

Author: **Katsutoshi Hashimoto** (Independent Researcher, Kyoto, Japan; ORCID: [`0009-0009-8292-5085`](https://orcid.org/0009-0009-8292-5085))

This repository accompanies the manuscript:

> **Dimensionless Rational Reductions, Facial Reduction, and Certified Three-Point Upper Bounds for Euclidean and Lattice Sphere Packing** (`v1.0.2`, December 2026).
> - Preprint Concept DOI: [`10.5281/zenodo.25161938`](https://doi.org/10.5281/zenodo.25161938)
> - Software & Certificates Concept DOI: [`10.5281/zenodo.25161909`](https://doi.org/10.5281/zenodo.25161909)
> - Repository: [`https://github.com/ramuza0113-sketch/sphere-packing-3pt-lean4`](https://github.com/ramuza0113-sketch/sphere-packing-3pt-lean4)

It contains:
1. **Strict Zero-Float Improvements Across All 43 Open Rows of Henry Cohn's December 2026 MIT Sphere-Packing Table** (`n in {4..7, 9..23, 25..48}`):
   - **Coupled Voronoi Exterior Bounds in $n \in \{4, 5, 6, 7\}$** (`voronoi_exterior_4_to_7_exact.py`, `voronoi_exterior_4_to_7_report.json`): exact rational Delaunay subface circumradius coupling ($c - b \ge (2-b)^2/(4-b)$), closed-form positive-polynomial Taylor–Dirichlet simplex moments, and uncollapsed $7$-simplex orthogonal-increment slab bounds over $\mathbb{Q}$.
   - **Multi-Kernel, Multi-Shell Dimensionless Cyclic Three-Point Certificates in $n \in \{9..23, 25..48\}$** (`certificates_cyclic/cert_cyclic_n{9..23,25..48}.json.xz`, `cyclic_9_to_48_world_records_report.json`): up to $K = 6$ rational cyclic kernels ($44$–$80$ knots), self-contained exact-$\mathbb{Q}$ `SDD-SOS` Bachoc–Vallentin 3-point spherical-code shell certificates in $\mathbb{R}^9$ ($M \le 370$ at $\tau = 503/500$, $M \le 448$ at $\tau = 53/50$) and $\mathbb{R}^{16}$ ($M \le 7{,}512$ at $\tau = 500/499$, $M \le 8{,}078$ at $\tau = 101/100$), and degree-$155$ dimensionless $\pi$-cancelled radial Laguerre expansions.
2. **12 Zero-Float Exact Rational $\mathbb{Q}$ Sum-of-Squares Certificates for the Pure Truncated Three-Point SDP Relaxation** (`certificates/cert_euclidean_3pt_n{4,5,6,7,9,10,11,12,13,14,15,16}.json.xz`, `world_records_d4_to_d16_report.json`): strictly surpassing both Cohn–de Laat–Salmon (`arXiv:2206.15373`) and Tutunov et al. (`arXiv:2512.04829`) across all 12 studied dimensions.
3. **Standalone Zero-Float Pure-Stdlib Verifiers** (requiring **only** Python 3.10+ standard library with **zero floating-point operations**):
   - `verify_sphere_packing_certs.py`: verifies all 12 pure three-point $\mathbb{Q}$-SOS certificates (1,028 PSD blocks, `0/1` polynomial residuals).
   - `voronoi_exterior_4_to_7_exact.py`: verifies all 4 coupled Voronoi exterior bounds in $\mathbb{R}^4 \dots \mathbb{R}^7$ in exact `fractions.Fraction`.
   - `verify_bv3pt_sdd_pure_Q.py`: verifies all 4 self-contained Bachoc–Vallentin 3-point spherical-code shell certificates over $\mathbb{Q}$ (`0/1` univariate & trivariate polynomial residuals).
   - `verify_cyclic_certs_pure_Q.py`: verifies all 39 multi-kernel, multi-shell cyclic certificates across $n \in \{9..23, 25..48\}$ via primitive integer Sturm sequences and $384$-bit directed integer interval arithmetic.
4. **Pure-Kernel `Lean 4` Formalization** (`lean4_formal/SpherePackingCert`, Lean `v4.35.0`, **92 audited declarations**, zero external dependencies beyond `Init`, zero `sorry`, zero `native_decide`, zero custom axioms):
   - `SpherePackingCert/Basic.lean`: 13 core general theorems (`threePointPacking_sound`, `cyclicKernel_doubleSum_bound`, `cyclicThreePoint_sound`, `nestedCircumradius_diff_bound`, `latticeThreePoint_sound`, `latticeTopDegree_pointwise_zero`, `altTwoPowBinom_eq_negOnePow`, `evenPiCancel_crossMul`, `intSOS_quadForm_nonneg`, `sdd_bilinear_nonneg`, `intSDDSOS_quadForm_nonneg`, `allRangeFuel_iff`, `negOnePow_even`).
   - `SpherePackingCert/WorldRecords.lean`: 79 auto-generated kernel-checked `rfl` Mercer $A_0^{\mathbb{Q}}$ positivity certificates and exact integer cross-multiplied strict world-record theorems across all 12 pure three-point dimensions and all 43 open rows of Cohn's December 2026 MIT table.
5. **GPU Preconditioned SDP Engines & 106-Bit Double-Double Polisher**:
   - `euclidean_3pt_engine.py`, `dd106_mehrotra_polisher.py`, & `exact_rational_certifier.py`
   - `lattice_3pt_engine.py`: simultaneous orthonormal Fourier–Laguerre–Gegenbauer $\pm 1$ eigenbasis (`cond == 1.0`) GPU solver with exact top-degree-$2d$ facial reduction up to $d = 16$.

## Quick Verification (Zero External Dependencies)

### 1. Standalone Zero-Float Rational Certificate Verification
```bash
python verify_sphere_packing_certs.py
python voronoi_exterior_4_to_7_exact.py
python verify_bv3pt_sdd_pure_Q.py
python verify_cyclic_certs_pure_Q.py
```

### 2. Pure-Kernel `Lean 4` Build & Axiom Audit (92 Declarations)
```bash
cd lean4_formal
lake build
lake env lean scripts/verify_axioms.lean
```

## License

Released under the MIT License.
