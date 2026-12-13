# Dimensionless Rational Euclidean & Lattice Three-Point Sphere Packing Certificates (`SpherePackingCert`)

Author: **Katsutoshi Hashimoto** (Independent Researcher, Kyoto, Japan; ORCID: [`0009-0009-8292-5085`](https://orcid.org/0009-0009-8292-5085))

This repository accompanies the manuscript:

> **Dimensionless Rational Reductions, Facial Reduction, and Certified Three-Point Upper Bounds for Euclidean and Lattice Sphere Packing** (December 2026).
> - Preprint DOI: [`10.5281/zenodo.25161939`](https://doi.org/10.5281/zenodo.25161939)
> - Software & Certificates DOI: [`10.5281/zenodo.25161910`](https://doi.org/10.5281/zenodo.25161910)
> - Repository: [`https://github.com/ramuza0113-sketch/sphere-packing-3pt-lean4`](https://github.com/ramuza0113-sketch/sphere-packing-3pt-lean4)

It contains:
1. **12 Zero-Float Exact Rational $\mathbb{Q}$ Sum-of-Squares Certificates** (`certificates/cert_euclidean_3pt_n{4,5,6,7,9,10,11,12,13,14,15,16}.json.xz`) establishing improved general Euclidean sphere-packing density upper bounds $\Delta_n$ across all twelve open dimensions $n \in \{4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16\}$ (strictly surpassing both Cohn–de Laat–Salmon, `arXiv:2206.15373`, and Tutunov et al., `arXiv:2512.04829`).
2. **Standalone Zero-Float Pure-Stdlib Verifier** (`verify_sphere_packing_certs.py`): requires **only** Python 3.10+ standard library (`fractions`, `json`, `lzma`, `math`, `operator`, `pathlib`) with **zero floating-point arithmetic**, verifying every rational PSD matrix block (Bareiss pivoted $LDL^\top$ for $s \le 16$, exact integer-cleared `SDD-SOS` for $s > 16$), alternating Taylor rational envelopes, and `0/1` coefficient residuals across all polynomial identities.
3. **Pure-Kernel `Lean 4` Formalization** (`lean4_formal/SpherePackingCert`, Lean `v4.35.0`, zero external dependencies beyond `Init`, zero `sorry`, zero `native_decide`, zero custom axioms):
   - `SpherePackingCert/Basic.lean`: formal proofs of `threePointPacking_sound` (Theorem 2.1), `latticeThreePoint_sound` (Theorem 2.2), `latticeTopDegree_pointwise_zero` (exact top-degree-$2d$ facial reduction), `altTwoPowBinom_eq_negOnePow` (Laguerre–Fourier involution cancellation), `evenPiCancel_crossMul` (even-dimension $\pi$-cancellation), `intSOS_quadForm_nonneg`, `sdd_bilinear_nonneg`, and `intSDDSOS_quadForm_nonneg`.
   - `SpherePackingCert/WorldRecords.lean`: auto-generated kernel-checked `rfl` Mercer $A_0^{\mathbb{Q}}$ positivity certificates and exact integer cross-multiplied strict world-record theorems across all 12 dimensions ($46$ audited declarations in total).
4. **GPU Preconditioned SDP Engines & 106-Bit Double-Double Polisher**:
   - `euclidean_3pt_engine.py`, `dd106_mehrotra_polisher.py`, & `exact_rational_certifier.py`: Szegő–Chebyshev preconditioned Nesterov–Todd GPU solver, 106-bit IEEE-754 double-double Mehrotra predictor-corrector polisher, compact Markov–Lukács two-scale envelopes, and graded crescent recurrence rational certifier.
   - `lattice_3pt_engine.py`: simultaneous orthonormal Fourier–Laguerre–Gegenbauer $\pm 1$ eigenbasis (`cond == 1.0`) GPU solver with exact top-degree-$2d$ facial reduction up to $d = 16$.

## Quick Verification (Zero External Dependencies)

### 1. Standalone Zero-Float Rational Certificate Verification
```bash
python verify_sphere_packing_certs.py
```

### 2. Pure-Kernel `Lean 4` Build & Axiom Audit
```bash
cd lean4_formal
lake build
lake env lean scripts/verify_axioms.lean
```

## License

Released under the MIT License.
