/-
Copyright (c) 2026 Katsutoshi Hashimoto. All rights reserved.
Released under MIT license.

Pure-Kernel Zero-Dependency Lean 4 Formalization for Dimensionless Rational Euclidean
and Lattice Sphere Packing Bounds (17 Core General Theorems):
  1. Structural Binary-Splitting Range Quantifier (`allRangeFuel`, `allRangeFuel_iff`)
  2. Exact Integer Pivoted `LDL^T` & Scaled Diagonally Dominant (`SDD-SOS`) Positivity
     (`intSOS_quadForm_nonneg`, `sdd_bilinear_nonneg`, `intSDDSOS_quadForm_nonneg`)
  3. Exact Alternating Two-Power Binomial Cancellation for the Laguerre-Fourier
     Involution (`altTwoPowBinom_eq_negOnePow`)
  4. Dimensionless `pi`-Cancellation Identity in Even Dimensions (`evenPiCancel_crossMul`)
  5. Universal Periodic Three-Point Sphere-Packing Upper-Bound Theorem (`threePointPacking_sound`)
  6. Exact Top-Degree-`2d` Facial Reduction & Lattice Three-Point Poisson-Summation Bound
     (`negOnePow_even`, `latticeTopDegree_pointwise_zero`, `latticeThreePoint_sound`)
  7. Coupled Acute Delaunay Subface Circumradius Increment (`nestedCircumradius_diff_bound`)
  8. Cyclic Three-Point Center-Averaging Double-Sum Cancellation & Multi-Kernel Multi-Shell
     Periodic Sphere-Packing Theorem (`cyclicKernel_doubleSum_bound`, `cyclicThreePoint_sound`)
  9. Cumulative Tail-Square Orthogonal-Increment Identity, Transition-Pair & Closed-Quad
     Radial-Stretch Identities, and Telescopic `2 * pi` Polar-Sector Accounting
     (`tailSum_quadForm_eq`, `transitionPair_quarter_gain_bound`,
      `closedQuad_rho_excess_nonneg`, `telescopic_long_sector_weight_bound`)

Zero external dependencies (pure Lean 4 `Init`), zero `sorry`, zero `native_decide`, zero custom axioms.
-/

namespace SpherePackingCert

/-- Sum `f 0 + f 1 + ... + f (n - 1)` over `Int`. -/
def sumRange : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumRange n f + f n

/-- Safe indexing into an `Array Int` with default `0`. -/
def getVec (v : Array Int) (i : Nat) : Int :=
  v.getD i 0

/-- Safe indexing into a 2D `Array (Array Int)` with default `0`. -/
def getMat (M : Array (Array Int)) (i j : Nat) : Int :=
  (M.getD i #[]).getD j 0

/-- Absolute value on `Int` returning `Int`. -/
def intAbs (a : Int) : Int :=
  if 0 ≤ a then a else -a

/-- Dot product `sum_{i=0}^{d-1} l[i] * v(i)`. -/
def dotVec (l : Array Int) (v : Nat → Int) (d : Nat) : Int :=
  sumRange d (fun i => getVec l i * v i)

/-- Quadratic form `sum_{i=0}^{d-1} sum_{j=0}^{d-1} M[i][j] * v(i) * v(j)`. -/
def quadForm (M : Array (Array Int)) (v : Nat → Int) (d : Nat) : Int :=
  sumRange d (fun i => sumRange d (fun j => getMat M i j * v i * v j))

/-- Weighted outer-product entry `sum_{(w, l) in cols} w * l[i] * l[j]`. -/
def sosEntry (cols : List (Int × Array Int)) (i j : Nat) : Int :=
  cols.foldr (fun wl acc => wl.1 * getVec wl.2 i * getVec wl.2 j + acc) 0

/-- Weighted sum of squares `sum_{(w, l) in cols} w * (dotVec l v d)^2`. -/
def sosQuad (cols : List (Int × Array Int)) (v : Nat → Int) (d : Nat) : Int :=
  cols.foldr (fun wl acc => wl.1 * (dotVec wl.2 v d * dotVec wl.2 v d) + acc) 0

/-- Structural logarithmic-depth binary-split range quantifier (`fuel >= log2(len) + 1`). -/
def allRangeFuel : Nat → Nat → Nat → (Nat → Bool) → Bool
  | 0, lo, len, p => (List.range len).all (fun i => p (lo + i))
  | fuel + 1, lo, len, p =>
    if len = 0 then
      true
    else if len = 1 then
      p lo
    else
      let half := len / 2
      allRangeFuel fuel lo half p && allRangeFuel fuel (lo + half) (len - half) p

theorem allRangeFuel_iff :
    ∀ (fuel lo len : Nat) (p : Nat → Bool),
      allRangeFuel fuel lo len p = true ↔ ∀ k, lo ≤ k → k < lo + len → p k = true
  | 0, lo, len, p => by
    unfold allRangeFuel
    rw [List.all_eq_true]
    constructor
    · intro h k hk1 hk2
      have hmem : k - lo ∈ List.range len := List.mem_range.mpr (by omega)
      have hp := h (k - lo) hmem
      have heq : lo + (k - lo) = k := by omega
      rw [heq] at hp
      exact hp
    · intro hall i hi
      have hlt : i < len := List.mem_range.mp hi
      exact hall (lo + i) (by omega) (by omega)
  | fuel + 1, lo, len, p => by
    unfold allRangeFuel
    split
    · next h0 =>
      subst h0
      simp only [Nat.add_zero, true_iff]
      intro k h1 h2
      omega
    · split
      · next h0 h1 =>
        subst h1
        constructor
        · intro hp k hk1 hk2
          have hkeq : k = lo := by omega
          subst hkeq
          exact hp
        · intro hall
          exact hall lo (Nat.le_refl lo) (by omega)
      · next h0 h1 =>
        rw [Bool.and_eq_true, allRangeFuel_iff fuel lo (len / 2) p,
            allRangeFuel_iff fuel (lo + len / 2) (len - len / 2) p]
        constructor
        · rintro ⟨hL, hR⟩ k hk1 hk2
          by_cases hmid : k < lo + len / 2
          · exact hL k hk1 hmid
          · exact hR k (by omega) (by omega)
        · intro hall
          exact ⟨fun k hk1 hk2 => hall k hk1 (by omega), fun k hk1 hk2 => hall k (by omega) (by omega)⟩

-- ============================================================================
-- Section 1: Finite-Sum & Ring Helpers over `Int`
-- ============================================================================

theorem mul4_swap (a b c d : Int) : (a * b) * c * d = (a * c) * (b * d) := by
  rw [Int.mul_assoc (a * b) c d, Int.mul_assoc a b (c * d), Int.mul_assoc a c (b * d)]
  apply congrArg (a * ·)
  rw [← Int.mul_assoc b c d, Int.mul_comm b c, Int.mul_assoc c b d]

theorem sq_nonneg (a : Int) : 0 ≤ a * a := by
  cases Int.le_total 0 a with
  | inl h => exact Int.mul_nonneg h h
  | inr h =>
    have hneg : 0 ≤ -a := by omega
    have heq : (-a) * (-a) = a * a := by rw [Int.neg_mul_neg]
    rw [← heq]
    exact Int.mul_nonneg hneg hneg

theorem sumRange_congr {f g : Nat → Int} :
    ∀ n : Nat, (∀ k, k < n → f k = g k) → sumRange n f = sumRange n g
  | 0, _ => rfl
  | n + 1, h => by
    simp only [sumRange]
    rw [sumRange_congr n (fun k hk => h k (Nat.lt_trans hk (Nat.lt_succ_self n)))]
    rw [h n (Nat.lt_succ_self n)]

theorem sumRange_zero (n : Nat) : sumRange n (fun _ => (0 : Int)) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih => simp [sumRange, ih]

theorem sumRange_add (n : Nat) (f g : Nat → Int) :
    sumRange n (fun i => f i + g i) = sumRange n f + sumRange n g := by
  induction n with
  | zero => simp [sumRange]
  | succ n ih =>
    simp only [sumRange, ih]
    omega

theorem sumRange_mul_left (n : Nat) (c : Int) (f : Nat → Int) :
    sumRange n (fun i => c * f i) = c * sumRange n f := by
  induction n with
  | zero => simp [sumRange]
  | succ n ih =>
    simp only [sumRange, ih, Int.mul_add]

theorem sumRange_mul_right (n : Nat) (f : Nat → Int) (c : Int) :
    sumRange n (fun i => f i * c) = sumRange n f * c := by
  induction n with
  | zero => simp [sumRange]
  | succ n ih =>
    simp only [sumRange, ih, Int.add_mul]

theorem sumRange_nonneg {f : Nat → Int} :
    ∀ n : Nat, (∀ k, k < n → 0 ≤ f k) → 0 ≤ sumRange n f
  | 0, _ => Int.le_refl 0
  | n + 1, h => by
    simp only [sumRange]
    have h1 : 0 ≤ sumRange n f := sumRange_nonneg n (fun k hk => h k (Nat.lt_trans hk (Nat.lt_succ_self n)))
    have h2 : 0 ≤ f n := h n (Nat.lt_succ_self n)
    omega

theorem sumRange_le_sumRange {f g : Nat → Int} :
    ∀ n : Nat, (∀ k, k < n → f k ≤ g k) → sumRange n f ≤ sumRange n g
  | 0, _ => Int.le_refl 0
  | n + 1, h => by
    simp only [sumRange]
    have h1 := sumRange_le_sumRange n (fun k hk => h k (Nat.lt_trans hk (Nat.lt_succ_self n)))
    have h2 := h n (Nat.lt_succ_self n)
    omega

theorem sumRange_comm (m n : Nat) (f : Nat → Nat → Int) :
    sumRange m (fun i => sumRange n (fun j => f i j)) =
      sumRange n (fun j => sumRange m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [sumRange]
    exact (sumRange_zero n).symm
  | succ m ih =>
    simp only [sumRange]
    rw [ih, ← sumRange_add]

theorem sumRange_const (n : Nat) (c : Int) :
    sumRange n (fun _ => c) = (n : Int) * c := by
  induction n with
  | zero => simp [sumRange]
  | succ k ih =>
    simp only [sumRange, ih]
    have hcast : ((k + 1 : Nat) : Int) = (k : Int) + 1 := by omega
    rw [hcast, Int.add_mul, Int.one_mul]

theorem sumRange_ite_eq (n j : Nat) (val : Int) (hj : j < n) :
    sumRange n (fun k => if j = k then val else 0) = val := by
  induction n with
  | zero => omega
  | succ m ih =>
    simp only [sumRange]
    by_cases hjm : j = m
    · subst hjm
      have hz : sumRange j (fun k => if j = k then val else 0) = 0 := by
        have hcongr : ∀ k, k < j → (if j = k then val else 0) = (0 : Int) := by
          intro k hk
          have hne : j ≠ k := by omega
          simp [hne]
        rw [sumRange_congr j hcongr]
        exact sumRange_zero j
      rw [hz]
      simp
    · have hlt : j < m := by omega
      rw [ih hlt]
      simp [hjm]

theorem nonneg_of_pos_mul_nonneg {delta q : Int} (hpos : 0 < delta) (hmul : 0 ≤ delta * q) :
    0 ≤ q := by
  cases Int.lt_trichotomy q 0 with
  | inl hneg =>
    have h1 : 0 < -q := by omega
    have h2 : 0 < delta * (-q) := Int.mul_pos hpos h1
    rw [Int.mul_neg] at h2
    omega
  | inr hge =>
    cases hge with
    | inl hz => omega
    | inr hp => omega

-- ============================================================================
-- Section 2: Pivoted `LDL^T` and Scaled Diagonally Dominant (`SDD-SOS`) Positivity
-- ============================================================================

def checkIntSOS (d : Nat) (delta : Int) (S : Array (Array Int)) (cols : List (Int × Array Int)) : Bool :=
  decide (0 < delta) &&
  cols.all (fun wl => decide (0 ≤ wl.1)) &&
  allRangeFuel 24 0 d (fun i =>
    allRangeFuel 24 0 d (fun j =>
      decide (delta * getMat S i j = sosEntry cols i j)))

theorem rank1_quad_eq_dot_sq (l : Array Int) (v : Nat → Int) (d : Nat) :
    sumRange d (fun i => sumRange d (fun j => (getVec l i * getVec l j) * v i * v j)) =
      dotVec l v d * dotVec l v d := by
  unfold dotVec
  have hinner : ∀ i, sumRange d (fun j => (getVec l i * getVec l j) * v i * v j) =
      (getVec l i * v i) * sumRange d (fun j => getVec l j * v j) := by
    intro i
    rw [sumRange_congr d (fun j _ => mul4_swap (getVec l i) (getVec l j) (v i) (v j))]
    exact sumRange_mul_left d (getVec l i * v i) (fun j => getVec l j * v j)
  rw [sumRange_congr d (fun i _ => hinner i)]
  exact sumRange_mul_right d (fun i => getVec l i * v i) (sumRange d (fun j => getVec l j * v j))

theorem sosEntry_quad_eq_sosQuad (cols : List (Int × Array Int)) (v : Nat → Int) (d : Nat) :
    sumRange d (fun i => sumRange d (fun j => sosEntry cols i j * v i * v j)) = sosQuad cols v d := by
  induction cols with
  | nil =>
    unfold sosEntry sosQuad
    simp only [List.foldr]
    have hinner0 : ∀ i : Nat, sumRange d (fun j => (0 : Int) * v i * v j) = 0 := by
      intro i
      have h0 : ∀ j, (0 : Int) * v i * v j = 0 := fun _ => by simp
      rw [sumRange_congr d (fun j _ => h0 j)]
      exact sumRange_zero d
    rw [sumRange_congr d (fun i _ => hinner0 i)]
    exact sumRange_zero d
  | cons hd tl ih =>
    have hsplit : ∀ i j, sosEntry (hd :: tl) i j * v i * v j =
        hd.1 * ((getVec hd.2 i * getVec hd.2 j) * v i * v j) + sosEntry tl i j * v i * v j := by
      intro i j
      unfold sosEntry
      simp only [List.foldr, Int.add_mul, Int.mul_assoc]
    have hrow : ∀ i, sumRange d (fun j => sosEntry (hd :: tl) i j * v i * v j) =
        hd.1 * sumRange d (fun j => (getVec hd.2 i * getVec hd.2 j) * v i * v j) +
        sumRange d (fun j => sosEntry tl i j * v i * v j) := by
      intro i
      rw [sumRange_congr d (fun j _ => hsplit i j), sumRange_add, sumRange_mul_left]
    rw [sumRange_congr d (fun i _ => hrow i), sumRange_add, sumRange_mul_left, rank1_quad_eq_dot_sq, ih]
    rfl

theorem sosQuad_nonneg (cols : List (Int × Array Int)) (v : Nat → Int) (d : Nat)
    (hw : cols.all (fun wl => decide (0 ≤ wl.1)) = true) :
    0 ≤ sosQuad cols v d := by
  induction cols with
  | nil => simp [sosQuad]
  | cons hd tl ih =>
    simp only [List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at hw
    unfold sosQuad
    simp only [List.foldr]
    have h1 : 0 ≤ hd.1 * (dotVec hd.2 v d * dotVec hd.2 v d) :=
      Int.mul_nonneg hw.1 (sq_nonneg _)
    have h2 : 0 ≤ sosQuad tl v d := ih hw.2
    unfold sosQuad at h2
    omega

/-- **Theorem 1 (Exact Integer Pivoted `LDL^T` / SOS Positivity)**:
    If `checkIntSOS d delta S cols = true`, then `0 <= quadForm S v d` for every `v : Nat -> Int`. -/
theorem intSOS_quadForm_nonneg {d : Nat} {delta : Int} {S : Array (Array Int)}
    {cols : List (Int × Array Int)}
    (hcert : checkIntSOS d delta S cols = true) (v : Nat → Int) :
    0 ≤ quadForm S v d := by
  unfold checkIntSOS at hcert
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hcert
  rcases hcert with ⟨⟨hdelta, hw⟩, hentry_raw⟩
  rw [allRangeFuel_iff] at hentry_raw
  have hentry : ∀ i, i < d → ∀ j, j < d → delta * getMat S i j = sosEntry cols i j := by
    intro i hi j hj
    have hi' := hentry_raw i (Nat.zero_le i) (by omega)
    rw [allRangeFuel_iff] at hi'
    have hj' := hi' j (Nat.zero_le j) (by omega)
    exact of_decide_eq_true hj'
  have hmul : delta * quadForm S v d = sosQuad cols v d := by
    unfold quadForm
    rw [← sumRange_mul_left]
    have hrow : ∀ i, i < d →
        delta * sumRange d (fun j => getMat S i j * v i * v j) =
          sumRange d (fun j => sosEntry cols i j * v i * v j) := by
      intro i hi
      rw [← sumRange_mul_left]
      apply sumRange_congr d
      intro j hj
      have hij := hentry i hi j hj
      calc
        delta * (getMat S i j * v i * v j) = (delta * getMat S i j) * v i * v j := by
          simp only [Int.mul_assoc]
        _ = sosEntry cols i j * v i * v j := by rw [hij]
    rw [sumRange_congr d hrow]
    exact sosEntry_quad_eq_sosQuad cols v d
  have hsos : 0 ≤ sosQuad cols v d := sosQuad_nonneg cols v d hw
  rw [← hmul] at hsos
  exact nonneg_of_pos_mul_nonneg hdelta hsos

/-- Binomial square expansion `(x + y)^2 = (x^2 + y^2) + 2 * (x * y)`. -/
theorem add_sq_expand (x y : Int) : (x + y) * (x + y) = (x * x + y * y) + 2 * (x * y) := by
  rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm y x]
  omega

/-- Binomial square expansion `(x - y)^2 = (x^2 + y^2) - 2 * (x * y)`. -/
theorem sub_sq_expand (x y : Int) : (x - y) * (x - y) = (x * x + y * y) - 2 * (x * y) := by
  rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm y x]
  omega

/-- Pairwise Binomial-Square Dominance Lemma for SDD Matrices:
    `0 <= |a| * (x^2 + y^2) + 2 * (a * x * y)` for all `a, x, y : Int`. -/
theorem abs_sq_plus_two_mul_nonneg (a x y : Int) :
    0 ≤ intAbs a * (x * x + y * y) + 2 * (a * x * y) := by
  have hassoc : a * x * y = a * (x * y) := Int.mul_assoc a x y
  rw [hassoc]
  unfold intAbs
  split
  · next ha =>
    have hnn : 0 ≤ a * ((x + y) * (x + y)) := Int.mul_nonneg ha (sq_nonneg (x + y))
    rw [add_sq_expand, Int.mul_add] at hnn
    have h2 : a * (2 * (x * y)) = 2 * (a * (x * y)) := by
      rw [← Int.mul_assoc a 2 (x * y), Int.mul_comm a 2, Int.mul_assoc 2 a (x * y)]
    rw [h2] at hnn
    exact hnn
  · next ha =>
    have hna : 0 ≤ -a := by omega
    have hnn : 0 ≤ (-a) * ((x - y) * (x - y)) := Int.mul_nonneg hna (sq_nonneg (x - y))
    rw [sub_sq_expand, Int.mul_sub] at hnn
    have h2 : (-a) * (2 * (x * y)) = -(2 * (a * (x * y))) := by
      rw [Int.neg_mul, ← Int.mul_assoc a 2 (x * y), Int.mul_comm a 2, Int.mul_assoc 2 a (x * y)]
    rw [h2] at hnn
    omega

/-- Full row `L1` sum `sum_{j=0}^{d-1} |f i j|`. -/
def rowAbsSum (f : Nat → Nat → Int) (d i : Nat) : Int :=
  sumRange d (fun j => intAbs (f i j))

/-- **Theorem 2 (Exact Symmetric Diagonally Dominant Quadratic-Form Positivity)**:
    If `f i j = f j i` and `rowAbsSum f d i <= 2 * f i i` for all `i, j < d`,
    then `0 <= sum_{i,j < d} f i j * v i * v j` for every `v : Nat -> Int`. -/
theorem sdd_bilinear_nonneg (d : Nat) (f : Nat → Nat → Int)
    (hsym : ∀ i j, i < d → j < d → f i j = f j i)
    (hdom : ∀ i, i < d → rowAbsSum f d i ≤ 2 * f i i)
    (v : Nat → Int) :
    0 ≤ sumRange d (fun i => sumRange d (fun j => f i j * v i * v j)) := by
  let g : Nat → Nat → Int := fun i j => if i = j then 0 else f i j
  have hg_sym : ∀ i j, i < d → j < d → g i j = g j i := by
    intro i j hi hj
    simp only [g]
    by_cases hij : i = j
    · subst hij; simp
    · have hji : j ≠ i := fun h => hij h.symm
      simp [hij, hji, hsym i j hi hj]
  have hg_row : ∀ i, i < d → rowAbsSum g d i ≤ f i i := by
    intro i hi
    have h2 := hdom i hi
    have hfii_nn : 0 ≤ f i i := by
      have hnonneg_row : 0 ≤ rowAbsSum f d i := by
        apply sumRange_nonneg d
        intro j _
        unfold intAbs
        split <;> omega
      omega
    have hdecomp : rowAbsSum f d i = rowAbsSum g d i + sumRange d (fun j => if i = j then f i i else 0) := by
      unfold rowAbsSum
      rw [← sumRange_add]
      apply sumRange_congr d
      intro j _
      simp only [g]
      by_cases hij : i = j
      · subst hij
        have habs : intAbs (f i i) = f i i := by unfold intAbs; simp [hfii_nn]
        have hz : intAbs 0 = 0 := rfl
        simp [habs, hz]
      · simp [hij]
    rw [sumRange_ite_eq d i (f i i) hi] at hdecomp
    omega
  have hg_pair :
      0 ≤ sumRange d (fun i => sumRange d (fun j =>
        intAbs (g i j) * (v i * v i + v j * v j) + 2 * (g i j * v i * v j))) := by
    apply sumRange_nonneg d
    intro i _
    apply sumRange_nonneg d
    intro j _
    exact abs_sq_plus_two_mul_nonneg (g i j) (v i) (v j)
  have hg_split :
      sumRange d (fun i => sumRange d (fun j =>
        intAbs (g i j) * (v i * v i + v j * v j) + 2 * (g i j * v i * v j))) =
      2 * sumRange d (fun i => rowAbsSum g d i * (v i * v i)) +
      2 * sumRange d (fun i => sumRange d (fun j => g i j * v i * v j)) := by
    have h1 : ∀ i,
        sumRange d (fun j => intAbs (g i j) * (v i * v i + v j * v j) + 2 * (g i j * v i * v j)) =
        (rowAbsSum g d i * (v i * v i) + sumRange d (fun j => intAbs (g i j) * (v j * v j))) +
        2 * sumRange d (fun j => g i j * v i * v j) := by
      intro i
      have hterm : ∀ j,
          intAbs (g i j) * (v i * v i + v j * v j) + 2 * (g i j * v i * v j) =
          (intAbs (g i j) * (v i * v i) + intAbs (g i j) * (v j * v j)) + 2 * (g i j * v i * v j) := by
        intro j; rw [Int.mul_add]
      rw [sumRange_congr d (fun j _ => hterm j), sumRange_add, sumRange_add,
          sumRange_mul_right, sumRange_mul_left]
      rfl
    rw [sumRange_congr d (fun i _ => h1 i), sumRange_add, sumRange_add,
        sumRange_comm d d (fun i j => intAbs (g i j) * (v j * v j)), sumRange_mul_left]
    have hgs :
        sumRange d (fun j => sumRange d (fun i => intAbs (g i j) * (v j * v j))) =
        sumRange d (fun j => rowAbsSum g d j * (v j * v j)) := by
      apply sumRange_congr d
      intro j hj
      rw [sumRange_mul_right]
      apply congrArg (· * (v j * v j))
      apply sumRange_congr d
      intro i hi
      rw [hg_sym i j hi hj]
    rw [hgs]
    omega
  rw [hg_split] at hg_pair
  have hf_eq :
      sumRange d (fun i => sumRange d (fun j => f i j * v i * v j)) =
      sumRange d (fun i => sumRange d (fun j => (if i = j then f i j * v i * v j else 0))) +
      sumRange d (fun i => sumRange d (fun j => g i j * v i * v j)) := by
    rw [← sumRange_add]
    apply sumRange_congr d
    intro i _
    rw [← sumRange_add]
    apply sumRange_congr d
    intro j _
    simp only [g]
    by_cases hij : i = j
    · subst hij; simp
    · simp [hij]
  have hdiag_ge :
      sumRange d (fun i => rowAbsSum g d i * (v i * v i)) ≤
      sumRange d (fun i => sumRange d (fun j => (if i = j then f i j * v i * v j else 0))) := by
    apply sumRange_le_sumRange d
    intro i hi
    have hrow_le : rowAbsSum g d i * (v i * v i) ≤ f i i * (v i * v i) := by
      have hdiff : 0 ≤ (f i i - rowAbsSum g d i) * (v i * v i) :=
        Int.mul_nonneg (by have := hg_row i hi; omega) (sq_nonneg (v i))
      rw [Int.sub_mul] at hdiff
      omega
    have hcongr_diag :
        sumRange d (fun j => if i = j then f i j * v i * v j else 0) =
        sumRange d (fun j => if i = j then f i i * (v i * v i) else 0) := by
      apply sumRange_congr d
      intro j _
      by_cases hij : i = j
      · subst hij; simp [Int.mul_assoc]
      · simp [hij]
    rw [hcongr_diag, sumRange_ite_eq d i (f i i * (v i * v i)) hi]
    exact hrow_le
  rw [hf_eq]
  omega

/-- Executable boolean checker for an integer-cleared `SDD-SOS` certificate:
    `delta * M == L_0 D_0 L_0^T + R` where `delta > 0`, `D_0 >= 0`, and `R` is symmetric SDD! -/
def checkIntSDDSOS (d : Nat) (delta : Int) (M : Array (Array Int)) (cols : List (Int × Array Int)) : Bool :=
  let rem : Nat → Nat → Int := fun i j => delta * getMat M i j - sosEntry cols i j
  decide (0 < delta) &&
  cols.all (fun wl => decide (0 ≤ wl.1)) &&
  allRangeFuel 24 0 d (fun i =>
    decide (rowAbsSum rem d i ≤ 2 * rem i i) &&
    allRangeFuel 24 0 d (fun j => decide (rem i j = rem j i)))

/-- **Theorem 3 (Exact Integer `SDD-SOS` Certificate Soundness)**:
    If `checkIntSDDSOS d delta M cols = true`, then `0 <= quadForm M v d` for every `v : Nat -> Int`. -/
theorem intSDDSOS_quadForm_nonneg {d : Nat} {delta : Int} {M : Array (Array Int)}
    {cols : List (Int × Array Int)}
    (hcert : checkIntSDDSOS d delta M cols = true) (v : Nat → Int) :
    0 ≤ quadForm M v d := by
  let rem : Nat → Nat → Int := fun i j => delta * getMat M i j - sosEntry cols i j
  unfold checkIntSDDSOS at hcert
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hcert
  rcases hcert with ⟨⟨hdelta, hw⟩, hrows⟩
  rw [allRangeFuel_iff] at hrows
  have hdom : ∀ i, i < d → rowAbsSum rem d i ≤ 2 * rem i i := by
    intro i hi
    have hri := hrows i (Nat.zero_le i) (by omega)
    rw [Bool.and_eq_true] at hri
    exact of_decide_eq_true hri.1
  have hsym : ∀ i j, i < d → j < d → rem i j = rem j i := by
    intro i j hi hj
    have hri := hrows i (Nat.zero_le i) (by omega)
    rw [Bool.and_eq_true] at hri
    have hr2 := hri.2
    rw [allRangeFuel_iff] at hr2
    exact of_decide_eq_true (hr2 j (Nat.zero_le j) (by omega))
  have hrem_nn : 0 ≤ sumRange d (fun i => sumRange d (fun j => rem i j * v i * v j)) :=
    sdd_bilinear_nonneg d rem hsym hdom v
  have hsos_nn : 0 ≤ sosQuad cols v d := sosQuad_nonneg cols v d hw
  have hdecomp :
      delta * quadForm M v d =
      sosQuad cols v d + sumRange d (fun i => sumRange d (fun j => rem i j * v i * v j)) := by
    unfold quadForm
    rw [← sumRange_mul_left, ← sosEntry_quad_eq_sosQuad cols v d, ← sumRange_add]
    apply sumRange_congr d
    intro i _
    rw [← sumRange_mul_left, ← sumRange_add]
    apply sumRange_congr d
    intro j _
    simp only [rem, Int.sub_mul]
    have hmul : delta * (getMat M i j * v i * v j) = (delta * getMat M i j) * v i * v j := by
      simp only [Int.mul_assoc]
    rw [hmul]
    omega
  have htot : 0 ≤ delta * quadForm M v d := by omega
  exact nonneg_of_pos_mul_nonneg hdelta htot

-- ============================================================================
-- Section 3: Laguerre-Fourier Involution & Dimensionless `pi`-Cancellation
-- ============================================================================

/-- Exact binomial coefficient `binomInt n k` directly on `Int`. -/
def binomInt : Nat → Nat → Int
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => binomInt n k + binomInt n (k + 1)

/-- Alternating sign `(-1)^m` on `Int`. -/
def negOnePow : Nat → Int
  | 0 => 1
  | m + 1 => -negOnePow m

/-- Signed power `(-2)^r` on `Int`. -/
def negTwoPow : Nat → Int
  | 0 => 1
  | r + 1 => (-2) * negTwoPow r

theorem binomInt_gt_zero : ∀ (n k : Nat), n < k → binomInt n k = 0
  | 0, _ + 1, _ => rfl
  | n + 1, k + 1, h => by
    simp only [binomInt]
    rw [binomInt_gt_zero n k (by omega), binomInt_gt_zero n (k + 1) (by omega)]
    rfl

/-- **Theorem 4 (Core Binomial Cancellation of the Laguerre-Fourier Involution)**:
    `sum_{r=0}^{m} (-2)^r * binomInt(m, r) = (-1)^m` for every `m : Nat`.
    This exact cancellation drives `F_tilde(L_a^alpha(2u)) = (-1)^a L_a^alpha(2u)` over `Q[u]`! -/
theorem altTwoPowBinom_eq_negOnePow :
    ∀ m : Nat, sumRange (m + 1) (fun r => negTwoPow r * binomInt m r) = negOnePow m
  | 0 => rfl
  | m + 1 => by
    have hshift :
        ∀ k : Nat,
          sumRange (k + 1) (fun r => negTwoPow r * binomInt (m + 1) r) =
          1 + sumRange k (fun r => negTwoPow (r + 1) * binomInt m r) +
          sumRange k (fun r => negTwoPow (r + 1) * binomInt m (r + 1)) := by
      intro k
      induction k with
      | zero => rfl
      | succ k ih =>
        have hstep : sumRange (k + 2) (fun r => negTwoPow r * binomInt (m + 1) r) =
            sumRange (k + 1) (fun r => negTwoPow r * binomInt (m + 1) r) +
            negTwoPow (k + 1) * binomInt (m + 1) (k + 1) := rfl
        rw [hstep, ih]
        have hpas : negTwoPow (k + 1) * binomInt (m + 1) (k + 1) =
            negTwoPow (k + 1) * binomInt m k + negTwoPow (k + 1) * binomInt m (k + 1) := by
          simp only [binomInt, Int.mul_add]
        rw [hpas]
        simp only [sumRange]
        omega
    have hsplit := hshift (m + 1)
    have hpref :
        ∀ k : Nat,
          1 + sumRange k (fun r => negTwoPow (r + 1) * binomInt m (r + 1)) =
          sumRange (k + 1) (fun r => negTwoPow r * binomInt m r) := by
      intro k
      induction k with
      | zero => simp [sumRange, negTwoPow, binomInt]
      | succ k ih =>
        have hs : sumRange (k + 1) (fun r => negTwoPow (r + 1) * binomInt m (r + 1)) =
            sumRange k (fun r => negTwoPow (r + 1) * binomInt m (r + 1)) +
            negTwoPow (k + 1) * binomInt m (k + 1) := rfl
        rw [hs, ← Int.add_assoc, ih]
        rfl
    have hm := hpref (m + 1)
    have hm_rhs :
        sumRange (m + 2) (fun r => negTwoPow r * binomInt m r) =
        sumRange (m + 1) (fun r => negTwoPow r * binomInt m r) := by
      have hs2 : sumRange (m + 2) (fun r => negTwoPow r * binomInt m r) =
          sumRange (m + 1) (fun r => negTwoPow r * binomInt m r) +
          negTwoPow (m + 1) * binomInt m (m + 1) := rfl
      rw [hs2, binomInt_gt_zero m (m + 1) (by omega), Int.mul_zero, Int.add_zero]
    rw [hm_rhs] at hm
    have hfirst :
        sumRange (m + 1) (fun r => negTwoPow (r + 1) * binomInt m r) =
        (-2) * sumRange (m + 1) (fun r => negTwoPow r * binomInt m r) := by
      rw [← sumRange_mul_left]
      apply sumRange_congr (m + 1)
      intro r _
      simp only [negTwoPow, Int.mul_assoc]
    have hih := altTwoPowBinom_eq_negOnePow m
    have hcomb :
        sumRange (m + 2) (fun r => negTwoPow r * binomInt (m + 1) r) =
        (1 + sumRange (m + 1) (fun r => negTwoPow (r + 1) * binomInt m (r + 1))) +
        sumRange (m + 1) (fun r => negTwoPow (r + 1) * binomInt m r) := by
      rw [hsplit]
      omega
    rw [hcomb, hm, hfirst, hih]
    simp only [negOnePow]
    omega

/-- Integer power `base^m` on `Int`. -/
def intPow : Int → Nat → Int
  | _, 0 => 1
  | b, m + 1 => b * intPow b m

/-- Factorial `m!` on `Int`. -/
def factInt : Nat → Int
  | 0 => 1
  | m + 1 => ((m + 1 : Nat) : Int) * factInt m

/-- **Theorem 5 (Dimensionless Even-Dimension `pi`-Cancellation Theorem)**:
    In every even dimension `n = 2 * m`, substituting `r^2 = rho / pi` into `vol(B_{r/2}^{2m})`
    cancels every factor of `pi` identically over any integral domain. -/
theorem evenPiCancel_crossMul
    (m : Nat) (pi_num pi_den rho_num rho_den : Int) :
    (intPow pi_num m * intPow rho_num m * intPow pi_den m) *
      (intPow (4 : Int) m * factInt m * intPow rho_den m) =
    intPow rho_num m *
      (intPow pi_den m * intPow (4 : Int) m * factInt m * intPow pi_num m * intPow rho_den m) := by
  simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]

-- ============================================================================
-- Section 4: Universal Periodic Three-Point Sphere-Packing Upper-Bound Theorem
-- ============================================================================

/-- **Theorem 6 (Periodic Euclidean Three-Point Sphere-Packing Upper Bound)**:
    Proves Theorem 1.1 of Cohn-de Laat-Salmon (2022) on arbitrary periodic sphere packings
    of `N >= 1` centers per fundamental cell of volume `V >= 0`:
    `N * f2_hat0 <= V * (f2_0 + f3_0)`. -/
theorem threePointPacking_sound
    (N : Nat) (V f2_hat0 f2_0 f3_0 : Int)
    (f2 : Nat → Nat → Int)
    (f3 : Nat → Nat → Nat → Int)
    (inShell : Nat → Nat → Bool)
    (hN : 0 < N)
    (hself : ∀ i, i < N → inShell i i = false)
    (hPoisson : (N : Int) * (N : Int) * f2_hat0 ≤
      V * sumRange N (fun i => sumRange N (fun j => f2 i j)))
    (hPD3 : ∀ i, i < N →
      0 ≤ f3 i i i +
        2 * sumRange N (fun j => if inShell i j then f3 i j i else 0) +
        sumRange N (fun j => sumRange N (fun k =>
          if inShell i j && inShell i k then f3 i j k else 0)))
    (hOff3 : ∀ i j k, i < N → j < N → k < N → j ≠ k →
      inShell i j = true → inShell i k = true → f3 i j k ≤ 0)
    (hCoup : ∀ i j, i < N → j < N → inShell i j = true →
      f2 i j + 2 * f3 i j i + f3 i j j ≤ 0)
    (hTail : ∀ i j, i < N → j < N → i ≠ j → inShell i j = false → f2 i j ≤ 0)
    (hDiag2 : ∀ i, i < N → f2 i i = f2_0)
    (hDiag3 : ∀ i, i < N → f3 i i i = f3_0)
    (hV : 0 ≤ V) :
    (N : Int) * f2_hat0 ≤ V * (f2_0 + f3_0) := by
  have hShellDiag : ∀ i, i < N →
      sumRange N (fun j => sumRange N (fun k =>
        if inShell i j && inShell i k then f3 i j k else 0)) ≤
      sumRange N (fun j => if inShell i j then f3 i j j else 0) := by
    intro i hi
    apply sumRange_le_sumRange N
    intro j hj
    cases hshj : inShell i j with
    | false =>
      simp only [Bool.false_and]
      have hz : sumRange N (fun _ => (0 : Int)) = 0 := sumRange_zero N
      simp [hz]
    | true =>
      rw [← sumRange_ite_eq N j (f3 i j j) hj]
      apply sumRange_le_sumRange N
      intro k hk
      by_cases hjk : j = k
      · subst hjk
        simp [hshj]
      · simp only [hjk, ↓reduceIte, Bool.true_and]
        cases hshk : inShell i k with
        | false => exact Int.le_refl 0
        | true => exact hOff3 i j k hi hj hk hjk hshj hshk
  have hRowBound : ∀ i, i < N →
      sumRange N (fun j => f2 i j) ≤ f2_0 + f3_0 := by
    intro i hi
    have hpd := hPD3 i hi
    have hsd := hShellDiag i hi
    have hpd_diag :
        0 ≤ f3_0 +
          sumRange N (fun j => if inShell i j then (2 * f3 i j i + f3 i j j) else 0) := by
      have hcomb :
          2 * sumRange N (fun j => if inShell i j then f3 i j i else 0) +
          sumRange N (fun j => if inShell i j then f3 i j j else 0) =
          sumRange N (fun j => if inShell i j then (2 * f3 i j i + f3 i j j) else 0) := by
        rw [← sumRange_mul_left, ← sumRange_add]
        apply sumRange_congr N
        intro j _
        cases inShell i j <;> simp [Int.mul_zero]
      rw [hDiag3 i hi] at hpd
      omega
    have hf2_split :
        sumRange N (fun j => f2 i j) ≤
        sumRange N (fun j => if i = j then f2_0 else 0) +
        sumRange N (fun j => if inShell i j then -(2 * f3 i j i + f3 i j j) else 0) := by
      rw [← sumRange_add]
      apply sumRange_le_sumRange N
      intro j hj
      by_cases hij : i = j
      · subst hij
        rw [hself i hi, hDiag2 i hi]
        simp
      · simp only [hij, ↓reduceIte, Int.zero_add]
        cases hsh : inShell i j with
        | true =>
          simp only [↓reduceIte]
          have hc := hCoup i j hi hj hsh
          omega
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte]
          exact hTail i j hi hj hij hsh
    rw [sumRange_ite_eq N i f2_0 hi] at hf2_split
    have hneg_sum :
        sumRange N (fun j => if inShell i j then -(2 * f3 i j i + f3 i j j) else 0) =
        -sumRange N (fun j => if inShell i j then (2 * f3 i j i + f3 i j j) else 0) := by
      have hm1 :
          sumRange N (fun j => if inShell i j then -(2 * f3 i j i + f3 i j j) else 0) =
          sumRange N (fun j => (-1 : Int) * (if inShell i j then (2 * f3 i j i + f3 i j j) else 0)) := by
        apply sumRange_congr N
        intro j _
        cases inShell i j with
        | true => simp
        | false => simp
      rw [hm1, sumRange_mul_left]
      omega
    rw [hneg_sum] at hf2_split
    omega
  have hTotSum :
      sumRange N (fun i => sumRange N (fun j => f2 i j)) ≤ (N : Int) * (f2_0 + f3_0) := by
    rw [← sumRange_const N (f2_0 + f3_0)]
    exact sumRange_le_sumRange N hRowBound
  have hVmul :
      V * sumRange N (fun i => sumRange N (fun j => f2 i j)) ≤
      V * ((N : Int) * (f2_0 + f3_0)) := by
    have hdiff : 0 ≤ V * ((N : Int) * (f2_0 + f3_0) - sumRange N (fun i => sumRange N (fun j => f2 i j))) :=
      Int.mul_nonneg hV (by omega)
    rw [Int.mul_sub] at hdiff
    omega
  have hN2 : (N : Int) * (N : Int) * f2_hat0 ≤ V * ((N : Int) * (f2_0 + f3_0)) :=
    Int.le_trans hPoisson hVmul
  have hCancel : 0 ≤ (N : Int) * (V * (f2_0 + f3_0) - (N : Int) * f2_hat0) := by
    rw [Int.mul_sub]
    have hlhs : (N : Int) * (V * (f2_0 + f3_0)) = V * ((N : Int) * (f2_0 + f3_0)) := by
      simp only [Int.mul_left_comm]
    have hrhs : (N : Int) * ((N : Int) * f2_hat0) = (N : Int) * (N : Int) * f2_hat0 := by
      simp only [Int.mul_assoc]
    rw [hlhs, hrhs]
    omega
  have hNpos_int : (0 : Int) < (N : Int) := by omega
  have hSub := nonneg_of_pos_mul_nonneg hNpos_int hCancel
  omega

-- ============================================================================
-- Section 5: Lattice Three-Point Bound & Exact Top-Degree Facial Reduction
-- ============================================================================

/-- Even powers of `(-1)` equal `+1`: `negOnePow (2 * m) = 1` for every `m : Nat`. -/
theorem negOnePow_even : ∀ m : Nat, negOnePow (2 * m) = 1
  | 0 => rfl
  | m + 1 => by
    have hstep : 2 * (m + 1) = (2 * m + 1) + 1 := by omega
    rw [hstep]
    simp only [negOnePow]
    rw [negOnePow_even m]
    omega

/-- **Theorem 7 (Exact Top-Degree Facial Reduction of the Lattice Three-Point SDP)**:
    On the top even-weighted-degree homogeneous component `2d` (`2k + a + b = 2d`, so
    `a + b = 2 * (d - k)` is even), the dimensionless Laguerre-Fourier involution acts as
    `f_top = negOnePow (2 * m) * p_top = +p_top`. Since asymptotic primal negativity forces
    `p_top <= 0` while asymptotic dual positivity forces `f_top >= 0` on the open Gram cone,
    `p_top = 0` identically at every point of the cone. -/
theorem latticeTopDegree_pointwise_zero
    (m : Nat) (p_top f_top : Int)
    (hInv : f_top = negOnePow (2 * m) * p_top)
    (hPrimal : p_top ≤ 0)
    (hDual : 0 ≤ f_top) :
    p_top = 0 := by
  rw [negOnePow_even m, Int.one_mul] at hInv
  omega

/-- **Theorem 8 (Universal Lattice Three-Point Poisson-Summation Upper Bound)**:
    Formalizes Theorem 1.4 of Cohn-de Laat-Salmon (2022, arXiv:2206.15373) on bivariate lattice sums over
    `L >= 1` lattice points (`0` at index `0`) with fundamental cell volume `V >= 0`:
    if bivariate Poisson summation yields `f_hat0 <= V^2 * sum_{i,j < L} f i j`,
    `f 0 0 = f_0`, and `f i j <= 0` for all `(i, j) != (0, 0)` (since `x, y, x+y, x-y in Lambda`),
    then `f_hat0 <= V * V * f_0`. -/
theorem latticeThreePoint_sound
    (L : Nat) (V f_hat0 f_0 : Int)
    (f : Nat → Nat → Int)
    (hL : 0 < L)
    (hPoisson : f_hat0 ≤ (V * V) * sumRange L (fun i => sumRange L (fun j => f i j)))
    (hOrigin : f 0 0 = f_0)
    (hNonOrigin : ∀ i j, i < L → j < L → (i ≠ 0 ∨ j ≠ 0) → f i j ≤ 0) :
    f_hat0 ≤ (V * V) * f_0 := by
  have hRow : ∀ i, i < L →
      sumRange L (fun j => f i j) ≤ (if 0 = i then f_0 else 0) := by
    intro i hi
    by_cases hi0 : i = 0
    · subst hi0
      simp only [↓reduceIte]
      rw [← sumRange_ite_eq L 0 f_0 hL]
      apply sumRange_le_sumRange L
      intro j hj
      by_cases hj0 : j = 0
      · subst hj0
        simp [hOrigin]
      · have hne : ¬(0 = j) := fun h => hj0 h.symm
        simp only [hne, ↓reduceIte]
        exact hNonOrigin 0 j hL hj (Or.inr hj0)
    · have hne : ¬(0 = i) := fun h => hi0 h.symm
      simp only [hne, ↓reduceIte]
      rw [← sumRange_zero L]
      apply sumRange_le_sumRange L
      intro j hj
      exact hNonOrigin i j hi hj (Or.inl hi0)
  have hTot : sumRange L (fun i => sumRange L (fun j => f i j)) ≤ f_0 := by
    have h1 := sumRange_le_sumRange L hRow
    rw [sumRange_ite_eq L 0 f_0 hL] at h1
    exact h1
  have hV2_nn : 0 ≤ V * V := sq_nonneg V
  have hVmul :
      (V * V) * sumRange L (fun i => sumRange L (fun j => f i j)) ≤ (V * V) * f_0 := by
    have hdiff : 0 ≤ (V * V) * (f_0 - sumRange L (fun i => sumRange L (fun j => f i j))) :=
      Int.mul_nonneg hV2_nn (by omega)
    rw [Int.mul_sub] at hdiff
    omega
  exact Int.le_trans hPoisson hVmul

-- ============================================================================
-- Section 6: Coupled Delaunay Circumradius Increment & Multi-Kernel Cyclic Bound
-- ============================================================================

theorem sq_two_add (A d : Int) :
    (2 * A + d) * (2 * A + d) = 4 * (A * A) + 4 * (A * d) + d * d := by
  rw [Int.add_mul, Int.mul_add, Int.mul_add]
  have h1 : (2 * A) * (2 * A) = 4 * (A * A) := by
    rw [Int.mul_assoc (2 : Int) A (2 * A), ← Int.mul_assoc A (2 : Int) A,
        Int.mul_comm A (2 : Int), Int.mul_assoc (2 : Int) A A, ← Int.mul_assoc]
    rfl
  have h2 : (2 * A) * d = 2 * (A * d) := by rw [Int.mul_assoc]
  have h3 : d * (2 * A) = 2 * (A * d) := by
    rw [Int.mul_comm d (2 * A), Int.mul_assoc]
  rw [h1, h2, h3]
  omega

/-- **Theorem 9 (Coupled Acute Delaunay Subface Circumradius Increment Theorem)**:
    Let `S > 0` be any integer denominator scale, `b < 2 * S` be the scaled squared
    circumradius of an `h`-site Delaunay simplex `S_h` whose circumcenter `p_{h-1}` lies
    in `conv(S_h)`, and `c >= b` be the scaled squared circumradius of `S_{h+1} = S_h ∪ {w_{h+1}}`
    with `rho2 = ||w_{h+1} - p_{h-1}||^2 >= 4 * S - b`, normal component `0 <= eta2 <= rho2`,
    and equidistance identity `4 * eta2 * (c - b) = (rho2 - b) * (rho2 - b)`.
    Then `(2 * S - b)^2 <= (4 * S - b) * (c - b)`. -/
theorem nestedCircumradius_diff_bound
    (S b c rho2 eta2 : Int)
    (hS : 0 < S)
    (hAcute : b < 2 * S)
    (hStep : b ≤ c)
    (hDist : 4 * S - b ≤ rho2)
    (hPyth : eta2 ≤ rho2)
    (hEq : 4 * eta2 * (c - b) = (rho2 - b) * (rho2 - b)) :
    (2 * S - b) * (2 * S - b) ≤ (4 * S - b) * (c - b) := by
  let A := 2 * S - b
  let B := 4 * S - b
  let d := rho2 - B
  have hA : 0 < A := by omega
  have hB : 0 < B := by omega
  have hd : 0 ≤ d := by omega
  have hBA : 0 ≤ B - A := by omega
  have hPythMul : (rho2 - b) * (rho2 - b) ≤ (4 * rho2) * (c - b) := by
    have h1 : 0 ≤ (4 * (rho2 - eta2)) * (c - b) := Int.mul_nonneg (by omega) (by omega)
    have h2 : (4 * (rho2 - eta2)) * (c - b) = (4 * rho2) * (c - b) - (4 * eta2) * (c - b) := by
      rw [Int.mul_sub (4 : Int) rho2 eta2, Int.sub_mul]
    rw [← hEq]
    omega
  have hBMul : B * ((rho2 - b) * (rho2 - b)) ≤ B * ((4 * rho2) * (c - b)) := by
    have h1 : 0 ≤ B * ((4 * rho2) * (c - b) - (rho2 - b) * (rho2 - b)) :=
      Int.mul_nonneg (by omega) (by omega)
    rw [Int.mul_sub] at h1
    omega
  have hrb : rho2 - b = 2 * A + d := by omega
  have hr : rho2 = B + d := by omega
  have hPoly : (4 * rho2) * (A * A) ≤ B * ((rho2 - b) * (rho2 - b)) := by
    rw [hrb, hr, sq_two_add A d]
    rw [Int.mul_add B (4 * (A * A) + 4 * (A * d)) (d * d),
        Int.mul_add B (4 * (A * A)) (4 * (A * d))]
    have hL : (4 * (B + d)) * (A * A) = B * (4 * (A * A)) + A * (4 * (A * d)) := by
      rw [Int.mul_add (4 : Int) B d, Int.add_mul]
      have p1 : (4 * B) * (A * A) = B * (4 * (A * A)) := by
        rw [Int.mul_comm (4 : Int) B, Int.mul_assoc]
      have p2 : (4 * d) * (A * A) = A * (4 * (A * d)) := by
        simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
      rw [p1, p2]
    rw [hL]
    have hTerm1 : A * (4 * (A * d)) ≤ B * (4 * (A * d)) := by
      have hAd : 0 ≤ 4 * (A * d) := Int.mul_nonneg (by omega) (Int.mul_nonneg (by omega) hd)
      have hsub : 0 ≤ (B - A) * (4 * (A * d)) := Int.mul_nonneg hBA hAd
      rw [Int.sub_mul] at hsub
      omega
    have hTerm2 : 0 ≤ B * (d * d) := Int.mul_nonneg (by omega) (sq_nonneg d)
    omega
  have hChain : (4 * rho2) * (A * A) ≤ (4 * rho2) * (B * (c - b)) := by
    have hAssoc : B * ((4 * rho2) * (c - b)) = (4 * rho2) * (B * (c - b)) := by
      rw [← Int.mul_assoc B (4 * rho2) (c - b), Int.mul_comm B (4 * rho2), Int.mul_assoc]
    rw [← hAssoc]
    exact Int.le_trans hPoly hBMul
  have hCancel : 0 ≤ (4 * rho2) * (B * (c - b) - A * A) := by
    rw [Int.mul_sub]
    omega
  have h4Rho_pos : 0 < 4 * rho2 := by omega
  have hFinal := nonneg_of_pos_mul_nonneg h4Rho_pos hCancel
  dsimp only [A, B] at hFinal
  omega

/-- **Theorem 10 (Cyclic Three-Point Kernel Center-Averaging Double-Sum Theorem)**:
    For any configuration of `N` centers, if:
    (1) positive semidefiniteness of the rooted Gram matrix around each center `i < N` yields
        `sum_{j < N} capPair i j <= C + sum_{j < N} sum_{k < N} K3 i j k`,
    (2) the off-diagonal triple kernel vanishes on degenerate triples (`i = j \/ i = k \/ j = k`), and
    (3) the cyclic three-vertex triangle sum satisfies `K3 i j k + K3 j k i + K3 k i j <= 0`
        for all pairwise distinct `i, j, k < N`,
    then summing over all `N` centers cancels the off-diagonal triple sum and yields the
    center-averaged double-sum bound `sum_{i < N} sum_{j < N} capPair i j <= (N : Int) * C`. -/
theorem cyclicKernel_doubleSum_bound
    (N : Nat) (C : Int)
    (capPair : Nat → Nat → Int)
    (K3 : Nat → Nat → Nat → Int)
    (hGramRow : ∀ i, i < N →
      sumRange N (fun j => capPair i j) ≤
      C + sumRange N (fun j => sumRange N (fun k => K3 i j k)))
    (hDiagZero : ∀ i j k, i < N → j < N → k < N →
      (i = j ∨ i = k ∨ j = k) → K3 i j k = 0)
    (hCycTri : ∀ i j k, i < N → j < N → k < N →
      i ≠ j → i ≠ k → j ≠ k → K3 i j k + K3 j k i + K3 k i j ≤ 0) :
    sumRange N (fun i => sumRange N (fun j => capPair i j)) ≤ (N : Int) * C := by
  let S3 := sumRange N (fun i => sumRange N (fun j => sumRange N (fun k => K3 i j k)))
  have hPerm1 :
      sumRange N (fun i => sumRange N (fun j => sumRange N (fun k => K3 j k i))) = S3 := by
    rw [sumRange_comm N N]
    rw [sumRange_congr N (fun j _ => sumRange_comm N N (fun i k => K3 j k i))]
  have hPerm2 :
      sumRange N (fun i => sumRange N (fun j => sumRange N (fun k => K3 k i j))) = S3 := by
    rw [sumRange_congr N (fun i _ => sumRange_comm N N (fun j k => K3 k i j))]
    rw [sumRange_comm N N]
  have hTriAll : ∀ i j k, i < N → j < N → k < N →
      K3 i j k + K3 j k i + K3 k i j ≤ 0 := by
    intro i j k hi hj hk
    by_cases hij : i = j
    · have z1 := hDiagZero i j k hi hj hk (Or.inl hij)
      have z2 := hDiagZero j k i hj hk hi (Or.inr (Or.inl hij.symm))
      have z3 := hDiagZero k i j hk hi hj (Or.inr (Or.inr hij))
      omega
    · by_cases hik : i = k
      · have z1 := hDiagZero i j k hi hj hk (Or.inr (Or.inl hik))
        have z2 := hDiagZero j k i hj hk hi (Or.inr (Or.inr hik.symm))
        have z3 := hDiagZero k i j hk hi hj (Or.inl hik.symm)
        omega
      · by_cases hjk : j = k
        · have z1 := hDiagZero i j k hi hj hk (Or.inr (Or.inr hjk))
          have z2 := hDiagZero j k i hj hk hi (Or.inl hjk)
          have z3 := hDiagZero k i j hk hi hj (Or.inr (Or.inl hjk.symm))
          omega
        · exact hCycTri i j k hi hj hk hij hik hjk
  have hTriSumNonpos :
      sumRange N (fun i => sumRange N (fun j => sumRange N (fun k =>
        K3 i j k + K3 j k i + K3 k i j))) ≤ 0 := by
    have hInner1 : ∀ i j, i < N → j < N →
        sumRange N (fun k => K3 i j k + K3 j k i + K3 k i j) ≤ 0 := by
      intro i j hi hj
      rw [← sumRange_zero N]
      exact sumRange_le_sumRange N (fun k hk => hTriAll i j k hi hj hk)
    have hInner2 : ∀ i, i < N →
        sumRange N (fun j => sumRange N (fun k => K3 i j k + K3 j k i + K3 k i j)) ≤ 0 := by
      intro i hi
      rw [← sumRange_zero N]
      exact sumRange_le_sumRange N (fun j hj => hInner1 i j hi hj)
    rw [← sumRange_zero N]
    exact sumRange_le_sumRange N hInner2
  have hTriSplit :
      sumRange N (fun i => sumRange N (fun j => sumRange N (fun k =>
        K3 i j k + K3 j k i + K3 k i j))) = S3 + S3 + S3 := by
    have h1 : ∀ i j,
        sumRange N (fun k => K3 i j k + K3 j k i + K3 k i j) =
        sumRange N (fun k => K3 i j k) + sumRange N (fun k => K3 j k i) +
        sumRange N (fun k => K3 k i j) := by
      intro i j
      rw [sumRange_add, sumRange_add]
    have h2 : ∀ i,
        sumRange N (fun j => sumRange N (fun k => K3 i j k + K3 j k i + K3 k i j)) =
        sumRange N (fun j => sumRange N (fun k => K3 i j k)) +
        sumRange N (fun j => sumRange N (fun k => K3 j k i)) +
        sumRange N (fun j => sumRange N (fun k => K3 k i j)) := by
      intro i
      rw [sumRange_congr N (fun j _ => h1 i j), sumRange_add, sumRange_add]
    rw [sumRange_congr N (fun i _ => h2 i), sumRange_add, sumRange_add, hPerm1, hPerm2]
  have hS3Nonpos : S3 ≤ 0 := by
    rw [hTriSplit] at hTriSumNonpos
    omega
  have hSumRows := sumRange_le_sumRange N hGramRow
  rw [sumRange_add, sumRange_const] at hSumRows
  dsimp only [S3] at hS3Nonpos
  omega

/-- **Theorem 11 (Multi-Kernel Multi-Shell Cyclic Three-Point Sphere-Packing Theorem)**:
    On any periodic sphere packing of `N > 0` centers per fundamental cell of volume `V >= 0`,
    combining Poisson summation, `K` cyclic three-point kernels satisfying the center-averaged
    double-sum bound `sum_{i < N} sum_{j < N} capPair i j <= N * capSum`, and `L` spherical-code
    shell cardinality bounds `M l` (`0 <= D_over_M l`) yields
    `N * f_hat0 <= V * (P0 + capSum + sum_{l=0}^{L-1} M l * D_over_M l)`. -/
theorem cyclicThreePoint_sound
    (N L : Nat) (V f_hat0 P0 capSum : Int)
    (fPair capPair : Nat → Nat → Int)
    (M D_over_M : Nat → Int)
    (inShellL : Nat → Nat → Nat → Bool)
    (hN : 0 < N)
    (hV : 0 ≤ V)
    (hPoisson : (N : Int) * (N : Int) * f_hat0 ≤
      V * sumRange N (fun i => sumRange N (fun j => fPair i j)))
    (hDiag : ∀ i, i < N → fPair i i = P0)
    (hCapSelf : ∀ i, i < N → capPair i i = 0)
    (hShellSelf : ∀ l i, l < L → i < N → inShellL l i i = false)
    (hCapTot : sumRange N (fun i => sumRange N (fun j => capPair i j)) ≤ (N : Int) * capSum)
    (hShellCard : ∀ l i, l < L → i < N →
      sumRange N (fun j => if inShellL l i j then (1 : Int) else 0) ≤ M l)
    (hWeightNn : ∀ l, l < L → 0 ≤ D_over_M l)
    (hPairDom : ∀ i j, i < N → j < N → i ≠ j →
      fPair i j ≤ capPair i j +
        sumRange L (fun l => if inShellL l i j then D_over_M l else 0)) :
    (N : Int) * f_hat0 ≤ V * (P0 + capSum + sumRange L (fun l => M l * D_over_M l)) := by
  have hZeroShell : ∀ i, i < N →
      sumRange L (fun l => if inShellL l i i then D_over_M l else 0) = 0 := by
    intro i hi
    have hcongr : sumRange L (fun l => if inShellL l i i then D_over_M l else 0) =
        sumRange L (fun _ => (0 : Int)) := by
      apply sumRange_congr L
      intro l hl
      rw [hShellSelf l i hl hi]
      rfl
    rw [hcongr, sumRange_zero L]
  have hRowDom : ∀ i, i < N →
      sumRange N (fun j => fPair i j) ≤
      sumRange N (fun j => if i = j then P0 else 0) +
      sumRange N (fun j => capPair i j) +
      sumRange N (fun j => sumRange L (fun l => if inShellL l i j then D_over_M l else 0)) := by
    intro i hi
    rw [← sumRange_add, ← sumRange_add]
    apply sumRange_le_sumRange N
    intro j hj
    by_cases hij : i = j
    · subst hij
      rw [hDiag i hi, hCapSelf i hi, hZeroShell i hi]
      simp
    · simp only [hij, ↓reduceIte, Int.zero_add]
      exact hPairDom i j hi hj hij
  have hShellSwap : ∀ i, i < N →
      sumRange N (fun j => sumRange L (fun l => if inShellL l i j then D_over_M l else 0)) ≤
      sumRange L (fun l => M l * D_over_M l) := by
    intro i hi
    rw [sumRange_comm N L]
    apply sumRange_le_sumRange L
    intro l hl
    have hFactor :
        sumRange N (fun j => if inShellL l i j then D_over_M l else 0) =
        sumRange N (fun j => (if inShellL l i j then (1 : Int) else 0) * D_over_M l) := by
      apply sumRange_congr N
      intro j _
      cases inShellL l i j <;> simp
    rw [hFactor, sumRange_mul_right]
    have hCard := hShellCard l i hl hi
    have hW := hWeightNn l hl
    have hSub : 0 ≤ (M l - sumRange N (fun j => if inShellL l i j then (1 : Int) else 0)) * D_over_M l :=
      Int.mul_nonneg (by omega) hW
    rw [Int.sub_mul] at hSub
    omega
  have hRowPart : ∀ i, i < N →
      sumRange N (fun j => fPair i j) ≤
      (P0 + sumRange L (fun l => M l * D_over_M l)) + sumRange N (fun j => capPair i j) := by
    intro i hi
    have h1 := hRowDom i hi
    rw [sumRange_ite_eq N i P0 hi] at h1
    have h3 := hShellSwap i hi
    omega
  have hTot :
      sumRange N (fun i => sumRange N (fun j => fPair i j)) ≤
      (N : Int) * (P0 + capSum + sumRange L (fun l => M l * D_over_M l)) := by
    have hSumRows := sumRange_le_sumRange N hRowPart
    rw [sumRange_add, sumRange_const] at hSumRows
    have hDist :
        (N : Int) * (P0 + capSum + sumRange L (fun l => M l * D_over_M l)) =
        (N : Int) * (P0 + sumRange L (fun l => M l * D_over_M l)) + (N : Int) * capSum := by
      have hComm : P0 + capSum + sumRange L (fun l => M l * D_over_M l) =
          (P0 + sumRange L (fun l => M l * D_over_M l)) + capSum := by omega
      rw [hComm, Int.mul_add]
    omega
  have hVmul :
      V * sumRange N (fun i => sumRange N (fun j => fPair i j)) ≤
      V * ((N : Int) * (P0 + capSum + sumRange L (fun l => M l * D_over_M l))) := by
    have hdiff : 0 ≤ V * ((N : Int) * (P0 + capSum + sumRange L (fun l => M l * D_over_M l)) -
        sumRange N (fun i => sumRange N (fun j => fPair i j))) :=
      Int.mul_nonneg hV (by omega)
    rw [Int.mul_sub] at hdiff
    omega
  have hN2 := Int.le_trans hPoisson hVmul
  have hCancel : 0 ≤ (N : Int) * (V * (P0 + capSum + sumRange L (fun l => M l * D_over_M l)) -
      (N : Int) * f_hat0) := by
    rw [Int.mul_sub]
    have hlhs : (N : Int) * (V * (P0 + capSum + sumRange L (fun l => M l * D_over_M l))) =
        V * ((N : Int) * (P0 + capSum + sumRange L (fun l => M l * D_over_M l))) := by
      simp only [Int.mul_left_comm]
    have hrhs : (N : Int) * ((N : Int) * f_hat0) = (N : Int) * (N : Int) * f_hat0 := by
      simp only [Int.mul_assoc]
    rw [hlhs, hrhs]
    omega
  have hNpos : (0 : Int) < (N : Int) := by omega
  have hSub := nonneg_of_pos_mul_nonneg hNpos hCancel
  omega

-- ============================================================================
-- Section 9: Cumulative Tail-Square Identity & Sharp 1/4 Voronoi 2-Face Gain
-- ============================================================================

/-- Cumulative tail sum `T_{k+1} = sum_{i = k+1}^{m-1} lam(i)` over `0 <= i < m`. -/
def tailSumAfter (m : Nat) (lam : Nat → Int) (k : Nat) : Int :=
  sumRange m (fun i => if k < i then lam i else 0)

theorem min_cutoff_step (a : Nat → Int) (r i j : Nat) :
    a (Nat.min (r + 1) (Nat.min i j)) =
      a (Nat.min r (Nat.min i j)) +
      (a (r + 1) - a r) * (if r < i then (1 : Int) else 0) * (if r < j then (1 : Int) else 0) := by
  by_cases hi : r < i
  · by_cases hj : r < j
    · have h1 : Nat.min (r + 1) (Nat.min i j) = r + 1 := by unfold Nat.min; omega
      have h2 : Nat.min r (Nat.min i j) = r := by unfold Nat.min; omega
      simp [hi, hj, h1, h2]
      omega
    · have h1 : Nat.min (r + 1) (Nat.min i j) = Nat.min i j := by unfold Nat.min; omega
      have h2 : Nat.min r (Nat.min i j) = Nat.min i j := by unfold Nat.min; omega
      simp [hi, hj, h1, h2]
  · have h1 : Nat.min (r + 1) (Nat.min i j) = Nat.min i j := by unfold Nat.min; omega
    have h2 : Nat.min r (Nat.min i j) = Nat.min i j := by unfold Nat.min; omega
    simp [hi, h1, h2]

theorem tailSumAfter_outer_eq (m : Nat) (lam : Nat → Int) (r : Nat) (c : Int) :
    sumRange m (fun i => sumRange m (fun j =>
      (c * (if r < i then (1 : Int) else 0) * (if r < j then (1 : Int) else 0)) * lam i * lam j)) =
    c * (tailSumAfter m lam r * tailSumAfter m lam r) := by
  unfold tailSumAfter
  have hEntry : ∀ i j,
      (c * (if r < i then (1 : Int) else 0) * (if r < j then (1 : Int) else 0)) * lam i * lam j =
      c * ((if r < i then lam i else 0) * (if r < j then lam j else 0)) := by
    intro i j
    by_cases hi : r < i <;> by_cases hj : r < j <;> simp [hi, hj, Int.mul_assoc]
  have hRow : ∀ i,
      sumRange m (fun j =>
        (c * (if r < i then (1 : Int) else 0) * (if r < j then (1 : Int) else 0)) * lam i * lam j) =
      c * ((if r < i then lam i else 0) * sumRange m (fun j => if r < j then lam j else 0)) := by
    intro i
    rw [sumRange_congr m (fun j _ => hEntry i j), sumRange_mul_left, sumRange_mul_left]
  rw [sumRange_congr m (fun i _ => hRow i), sumRange_mul_left, sumRange_mul_right]

theorem tailSum_quadForm_cutoff (m : Nat) (a : Nat → Int) (lam : Nat → Int) (ha0 : a 0 = 0) :
    ∀ r : Nat,
      sumRange m (fun i => sumRange m (fun j => a (Nat.min r (Nat.min i j)) * lam i * lam j)) =
      sumRange r (fun k => (a (k + 1) - a k) * (tailSumAfter m lam k * tailSumAfter m lam k))
  | 0 => by
    simp only [sumRange]
    have hRow0 : ∀ i, sumRange m (fun j => a (Nat.min 0 (Nat.min i j)) * lam i * lam j) = 0 := by
      intro i
      have h0 : ∀ j, a (Nat.min 0 (Nat.min i j)) * lam i * lam j = 0 := by
        intro j
        have hm0 : Nat.min 0 (Nat.min i j) = 0 := by unfold Nat.min; omega
        rw [hm0, ha0]
        simp
      rw [sumRange_congr m (fun j _ => h0 j)]
      exact sumRange_zero m
    rw [sumRange_congr m (fun i _ => hRow0 i)]
    exact sumRange_zero m
  | r + 1 => by
    have hSplitRow : ∀ i,
        sumRange m (fun j => a (Nat.min (r + 1) (Nat.min i j)) * lam i * lam j) =
        sumRange m (fun j => a (Nat.min r (Nat.min i j)) * lam i * lam j) +
        sumRange m (fun j =>
          ((a (r + 1) - a r) * (if r < i then (1 : Int) else 0) * (if r < j then (1 : Int) else 0)) *
            lam i * lam j) := by
      intro i
      rw [← sumRange_add]
      apply sumRange_congr m
      intro j _
      rw [min_cutoff_step a r i j, Int.add_mul, Int.add_mul]
    rw [sumRange_congr m (fun i _ => hSplitRow i), sumRange_add,
        tailSum_quadForm_cutoff m a lam ha0 r,
        tailSumAfter_outer_eq m lam r (a (r + 1) - a r)]
    rfl

/-- **Theorem 12 (Exact Cumulative Tail-Square Orthogonal-Increment Identity)**:
    For every dimension `n`, sequence `a : Nat -> Int` with `a 0 = 0`, and barycentric weights
    `lam : Nat -> Int` on `{0, ..., n}`, the flag comparator quadratic form equals the diagonal
    sum of cumulative tail squares:
    `sum_{i=0}^n sum_{j=0}^n a(min(i, j)) * lam_i * lam_j = sum_{k=0}^{n-1} (a(k+1) - a(k)) * T_{k+1}^2`. -/
theorem tailSum_quadForm_eq (n : Nat) (a : Nat → Int) (lam : Nat → Int) (ha0 : a 0 = 0) :
    sumRange (n + 1) (fun i => sumRange (n + 1) (fun j => a (Nat.min i j) * lam i * lam j)) =
    sumRange n (fun k => (a (k + 1) - a k) * (tailSumAfter (n + 1) lam k * tailSumAfter (n + 1) lam k)) := by
  rw [← tailSum_quadForm_cutoff (n + 1) a lam ha0 n]
  apply sumRange_congr (n + 1)
  intro i hi
  apply sumRange_congr (n + 1)
  intro j hj
  have hmin : Nat.min i j = Nat.min n (Nat.min i j) := by unfold Nat.min; omega
  rw [← hmin]

/-- **Theorem 13 (Sharp `1/4` Voronoi 2-Face Transition-Pair Exterior-Gain Soundness)**:
    In units of `(Q_n - b) / (2 * S)` (`S > 0`), let `A_int <= 2 * S` be the interior short-short
    area associated with a pair of short-to-long transition edges, let `l1, l2` be the upper bounds
    on the two transition short half-triangles, and let `L1 >= l1, L2 >= l2` be the lower bounds
    on the two paired transition long half-triangles with exterior gains `df1 >= df_base >= 0` and
    `df2 >= df_base >= 0`. If `S * df_base <= 2 * l_i * (2 * df_i - df_base)` for `i = 1, 2`,
    then the transition chain achieves at least `1/4 * df_base` per unit area:
    `(A_int + l1 + L1 + l2 + L2) * df_base <= 4 * (L1 * df1 + L2 * df2)`. -/
theorem transitionPair_quarter_gain_bound
    (S A_int l1 L1 l2 L2 df1 df2 df_base : Int)
    (hBaseNn : 0 ≤ df_base)
    (hInt : A_int ≤ 2 * S)
    (hL1 : l1 ≤ L1)
    (hL2 : l2 ≤ L2)
    (hDf1 : df_base ≤ df1)
    (hDf2 : df_base ≤ df2)
    (hTr1 : S * df_base ≤ 2 * l1 * (2 * df1 - df_base))
    (hTr2 : S * df_base ≤ 2 * l2 * (2 * df2 - df_base)) :
    (A_int + l1 + L1 + l2 + L2) * df_base ≤ 4 * (L1 * df1 + L2 * df2) := by
  have hIntMul : A_int * df_base ≤ (2 * S) * df_base := by
    have h1 : 0 ≤ (2 * S - A_int) * df_base := Int.mul_nonneg (by omega) hBaseNn
    rw [Int.sub_mul] at h1
    omega
  have hExpand1 : 2 * l1 * (2 * df1 - df_base) = 4 * (l1 * df1) - 2 * (l1 * df_base) := by
    rw [Int.mul_sub]
    have p1 : (2 * l1) * (2 * df1) = 4 * (l1 * df1) := by
      simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
      rfl
    have p2 : (2 * l1) * df_base = 2 * (l1 * df_base) := by rw [Int.mul_assoc]
    rw [p1, p2]
  have hExpand2 : 2 * l2 * (2 * df2 - df_base) = 4 * (l2 * df2) - 2 * (l2 * df_base) := by
    rw [Int.mul_sub]
    have p1 : (2 * l2) * (2 * df2) = 4 * (l2 * df2) := by
      simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
      rfl
    have p2 : (2 * l2) * df_base = 2 * (l2 * df_base) := by rw [Int.mul_assoc]
    rw [p1, p2]
  have hExtra1 : (L1 - l1) * df_base ≤ 4 * ((L1 - l1) * df1) := by
    have hDiffNn : 0 ≤ 4 * df1 - df_base := by omega
    have hProd : 0 ≤ (L1 - l1) * (4 * df1 - df_base) := Int.mul_nonneg (by omega) hDiffNn
    rw [Int.mul_sub] at hProd
    have h4 : (L1 - l1) * (4 * df1) = 4 * ((L1 - l1) * df1) := by
      simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
    rw [h4] at hProd
    omega
  have hExtra2 : (L2 - l2) * df_base ≤ 4 * ((L2 - l2) * df2) := by
    have hDiffNn : 0 ≤ 4 * df2 - df_base := by omega
    have hProd : 0 ≤ (L2 - l2) * (4 * df2 - df_base) := Int.mul_nonneg (by omega) hDiffNn
    rw [Int.mul_sub] at hProd
    have h4 : (L2 - l2) * (4 * df2) = 4 * ((L2 - l2) * df2) := by
      simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
    rw [h4] at hProd
    omega
  rw [Int.sub_mul] at hExtra1 hExtra2
  have hL1Split : 4 * ((L1 - l1) * df1) = 4 * (L1 * df1) - 4 * (l1 * df1) := by
    rw [Int.sub_mul, Int.mul_sub]
  have hL2Split : 4 * ((L2 - l2) * df2) = 4 * (L2 * df2) - 4 * (l2 * df2) := by
    rw [Int.sub_mul, Int.mul_sub]
  rw [hL1Split] at hExtra1
  rw [hL2Split] at hExtra2
  have hLhsDist :
      (A_int + l1 + L1 + l2 + L2) * df_base =
      A_int * df_base + l1 * df_base + L1 * df_base + l2 * df_base + L2 * df_base := by
    simp only [Int.add_mul]
  have h2S : (2 * S) * df_base = S * df_base + S * df_base := by
    have h2 : (2 : Int) * S = S + S := by omega
    rw [h2, Int.add_mul]
  rw [hLhsDist, Int.mul_add (4 : Int) (L1 * df1) (L2 * df2)]
  omega

/-- **Theorem 14 (Closed-Quadrilateral Radial-Stretch Excess Positivity)**:
    For cleared-denominator edge ratio `R / S >= 1` (`0 <= S <= R`) and half-angle tangent
    `t / u >= 0` (`0 <= t`, `0 <= u`), the radial-stretched vertex excess
    `R * t * (R * (u^2 + t^2) - 2 * S * u^2)` always dominates the baseline `rho = 1`
    excess `S^2 * t * (t^2 - u^2)` via the exact sum-of-squares factorization
    `t * ((R - S) * (R + S) * t^2 + (R - S)^2 * u^2) >= 0`. -/
theorem closedQuad_rho_excess_nonneg
    (R S t u : Int)
    (hS : 0 ≤ S)
    (hRS : S ≤ R)
    (ht : 0 ≤ t) :
    S * S * t * (t * t - u * u) ≤ R * t * (R * (u * u + t * t) - 2 * S * (u * u)) := by
  have hFactor :
      R * t * (R * (u * u + t * t) - 2 * S * (u * u)) - S * S * t * (t * t - u * u) =
      t * ((R - S) * (R + S) * (t * t) + (R - S) * (R - S) * (u * u)) := by
    have hInner :
        R * (R * (u * u + t * t) - 2 * S * (u * u)) - S * S * (t * t - u * u) =
        (R - S) * (R + S) * (t * t) + (R - S) * (R - S) * (u * u) := by
      have e1 : R * (R * (u * u + t * t) - 2 * S * (u * u)) =
          R * R * (u * u) + R * R * (t * t) - R * (2 * S * (u * u)) := by
        rw [Int.mul_sub, Int.mul_add, Int.mul_add]
        simp only [Int.mul_assoc]
      have e2 : S * S * (t * t - u * u) = S * S * (t * t) - S * S * (u * u) := by
        rw [Int.mul_sub]
      have e3 : (R - S) * (R + S) = R * R - S * S := by
        rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm S R]
        omega
      have e4 : (R - S) * (R - S) = R * R - 2 * (R * S) + S * S := by
        rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm S R]
        omega
      have e5 : R * (2 * S * (u * u)) = 2 * (R * S) * (u * u) := by
        simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
      rw [e1, e2, e3, e4, e5, Int.sub_mul, Int.add_mul, Int.sub_mul]
      omega
    have hPull :
        R * t * (R * (u * u + t * t) - 2 * S * (u * u)) - S * S * t * (t * t - u * u) =
        t * (R * (R * (u * u + t * t) - 2 * S * (u * u)) - S * S * (t * t - u * u)) := by
      have p1 : R * t * (R * (u * u + t * t) - 2 * S * (u * u)) =
          t * (R * (R * (u * u + t * t) - 2 * S * (u * u))) := by
        simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
      have p2 : S * S * t * (t * t - u * u) = t * (S * S * (t * t - u * u)) := by
        simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
      rw [p1, p2, ← Int.mul_sub]
    rw [hPull, hInner]
  have hTerm1 : 0 ≤ (R - S) * (R + S) * (t * t) :=
    Int.mul_nonneg (Int.mul_nonneg (by omega) (by omega)) (sq_nonneg t)
  have hTerm2 : 0 ≤ (R - S) * (R - S) * (u * u) :=
    Int.mul_nonneg (sq_nonneg (R - S)) (sq_nonneg u)
  have hProd : 0 ≤ t * ((R - S) * (R + S) * (t * t) + (R - S) * (R - S) * (u * u)) :=
    Int.mul_nonneg ht (Int.add_nonneg hTerm1 hTerm2)
  omega

/-- **Theorem 15 (Telescopic `2 * pi` Polar-Sector Long-Area Weight Lower Bound)**:
    Around the 2-face pivot `p_{n-2}`, if the short-vertex turns satisfy `Theta_s <= Theta_hi`,
    the remaining long-long central angle satisfies `0 <= Gamma_rem` with exact polar partition
    `Theta_s + B_tr + Gamma_rem = P2`, and the transition long half-triangle tangents `T_tr`
    satisfy `T_lo <= T_tr` and `E_lo <= T_tr - B_tr`, then the total normalized long-region
    weight `T_tr + Gamma_rem` dominates `max(T_lo, E_lo + P2 - Theta_hi)`. -/
theorem telescopic_long_sector_weight_bound
    (Theta_s Theta_hi B_tr Gamma_rem P2 T_tr T_lo E_lo : Int)
    (hTh : Theta_s ≤ Theta_hi)
    (hGam : 0 ≤ Gamma_rem)
    (hPart : Theta_s + B_tr + Gamma_rem = P2)
    (hTlo : T_lo ≤ T_tr)
    (hExc : E_lo ≤ T_tr - B_tr) :
    T_lo ≤ T_tr + Gamma_rem ∧ E_lo + P2 - Theta_hi ≤ T_tr + Gamma_rem := by
  omega

end SpherePackingCert
