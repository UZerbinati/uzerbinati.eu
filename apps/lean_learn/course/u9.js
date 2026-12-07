/* Unit 9 — The real numbers. Analysis I in Lean, part 1: the field and order axioms
   as Mathlib lemmas; |x|, case splits and inequalities; suprema, the approximation
   property, Archimedes and countability. */
LeanCourse.unit({
  id: 'u9',
  order: 9,
  title: 'The real numbers',
  blurb: 'The axioms of ℝ, |x| and inequalities, suprema and countability, as Mathlib states them.',
  guide: [
    {
      title: 'Axioms as lemmas',
      text: `Every field and order axiom of ℝ, and every small consequence you prove from them in a first course, is a named lemma in Mathlib. A \`₀\` at the end of a name marks the version for types with a zero, such as ℝ; it usually asks for a hypothesis like \`a ≠ 0\`.

Many of these facts are equivalences. A proof \`P_iff_Q : P ↔ Q\` is used through its two directions, \`P_iff_Q.mp : P → Q\` and \`P_iff_Q.mpr : Q → P\`.

\`ZMod n\`, the integers modulo \`n\`, shows what each axiom is for: in \`ZMod 8\` a product vanishes with neither factor zero, and \`ZMod 7\` is a field on which no order obeys the order axioms.`,
      code: `mul_left_cancel₀ a_ne_zero ab_eq_ac
  -- b = c
mul_eq_zero.mp ab_eq_zero
  -- a = 0 ∨ b = 0
neg_pos.mpr c_neg  -- 0 < -c
(2 : ZMod 8) * 4 = 0  -- by decide`,
    },
    {
      title: 'Removing |x| and max',
      text: `On paper you remove a modulus or a maximum by cases on a sign. In Lean, \`rcases le_total a b with a_le_b | b_le_a\` makes the two cases, and in each you rewrite with the lemma whose hypothesis you now hold: \`abs_of_nonneg\`, \`abs_of_nonpos\`, \`max_eq_left\`, \`max_eq_right\`. The sign condition can be proved inside the \`rw\` with \`(by linarith)\`.

A bound on a modulus is two linear inequalities: \`abs_lt.mp abs_a_lt_b\` unpacks \`abs_a_lt_b : |a| < b\`, and \`rw [abs_lt]\` turns such a goal into \`-b < a ∧ a < b\`. After that, \`linarith\` does the work.`,
      code: `rcases le_total a b with a_le_b | b_le_a
rw [abs_of_nonneg (by linarith)]
obtain ⟨neg_b_lt_a, a_lt_b⟩ :=
  abs_lt.mp abs_a_lt_b`,
    },
    {
      title: 'Junk values and casts',
      text: `Every Lean function is total, so \`sSup s\` is a real number even when \`s\` has no supremum: \`sSup ∅ = 0\`, and the same junk \`0\` comes back for a set unbounded above.

Nothing false follows, because the theorems carry the conditions. \`le_csSup\` needs \`BddAbove s\`; \`csSup_le\` and the approximation property \`exists_lt_of_lt_csSup\` need \`s.Nonempty\`. When a \`csSup\` lemma will not apply, look for the missing hypothesis.

Archimedes, \`exists_nat_gt x\`, gives \`n : ℕ\` with \`x < ↑n\`. The \`↑\` is a **cast**: you write \`(n : ℝ)\`, Lean shows \`↑n\`, and casts run from ℕ to ℤ to ℚ to ℝ, never back.`,
      code: `Real.sSup_empty : sSup ∅ = 0
le_csSup : BddAbove s → a ∈ s →
    a ≤ sSup s
csSup_le : s.Nonempty →
    (∀ b ∈ s, b ≤ a) → sSup s ≤ a
exists_nat_gt x : ∃ n : ℕ, x < ↑n`,
    },
  ],
  cheats: [
    {
      name: '.mp / .mpr',
      use: 'mul_eq_zero.mp ab_eq_zero',
      text: 'The two directions of an `↔`: from `P_iff_Q : P ↔ Q` you get `P_iff_Q.mp : P → Q` and `P_iff_Q.mpr : Q → P` (also written `P_iff_Q.1` and `P_iff_Q.2`). An `↔` is not itself a function: apply `P_iff_Q.mp`, not `P_iff_Q`, to a proof of `P`.',
    },
    {
      name: 'have',
      use: 'have neg_c_pos : 0 < -c :=\n  neg_pos.mpr c_neg',
      text: 'Proves an intermediate fact and adds it to the context under the name you give it, like "we have" on paper; name it for what it says. `have name := t` lets Lean read the statement off the term `t`; `have name : P := by tac` proves `P` with tactics.',
    },
    {
      name: '₀ (suffix), mul_left_cancel₀, zpow_add₀',
      use: 'mul_left_cancel₀ a_ne_zero ab_eq_ac',
      text: 'A `₀` marks the version for types with a zero, such as ℝ, where `0` has no inverse; it usually takes `a_ne_zero : a ≠ 0`. `mul_left_cancel₀ a_ne_zero : a * b = a * c → b = c`, `mul_inv_cancel₀ a_ne_zero : a * a⁻¹ = 1`, `zpow_add₀ a_ne_zero m n : a ^ (m + n) = a ^ m * a ^ n`.',
    },
    {
      name: 'mul_eq_zero',
      use: 'rcases mul_eq_zero.mp ab_eq_zero with\n  a_eq_zero | b_eq_zero',
      text: '`a * b = 0 ↔ a = 0 ∨ b = 0`. Needs a type without zero divisors: it holds in ℝ, not in `ZMod 8`.',
    },
    {
      name: 'neg_add, add_lt_add_iff_right, mul_lt_mul_of_neg_right',
      use: '(add_lt_add_iff_right c).mpr a_lt_b',
      text: 'Axioms and their first consequences: `neg_add a b : -(a + b) = -a + -b`; `add_lt_add_iff_right c : a + c < b + c ↔ a < b`; `mul_lt_mul_of_neg_right : b < a → c < 0 → a * c < b * c`, so a negative factor flips `<`.',
    },
    {
      name: 'neg_pos, sub_pos',
      use: 'neg_pos.mpr c_neg',
      text: '`neg_pos : 0 < -a ↔ a < 0` and `sub_pos : 0 < a - b ↔ b < a`. Use `.mpr` to turn `c < 0` into `0 < -c`, or `a < b` into `0 < b - a`.',
    },
    {
      name: 'inv_eq_of_mul_eq_one_right',
      use: 'apply inv_eq_of_mul_eq_one_right',
      text: '`a * b = 1 → a⁻¹ = b`: inverses are unique, so to show `b` is `a⁻¹` check the product. The additive twin is `neg_eq_of_add_eq_zero_right : a + b = 0 → -a = b`.',
    },
    {
      name: '√x, Real.sq_sqrt',
      use: 'Real.sq_sqrt x_nonneg : √x ^ 2 = x',
      text: '`√x` is `Real.sqrt x`, typed `\\sqrt`. `Real.sq_sqrt` needs `x_nonneg : 0 ≤ x`, since for `x < 0` Mathlib sets `√x = 0`. On a numeral `norm_num` does it: `√2 ^ 2 = 2`.',
    },
    {
      name: 'ZMod n',
      use: '#eval (3 : ZMod 7)⁻¹  -- 5',
      text: 'ℤ/nℤ (`ZMod 0` is ℤ). `#eval` computes in it; `decide` checks equations and, for `n ≥ 1`, `∀ x : ZMod n, …`, but not `⁻¹`. `ring` does not know `8 = 0` in `ZMod 8`, and there is no `<`. `₀` lemmas on `ZMod 7` need `Fact (Nat.Prime 7)`.',
    },
    {
      name: 'abs_lt, abs_le',
      use: 'obtain ⟨neg_b_lt_a, a_lt_b⟩ :=\n  abs_lt.mp abs_a_lt_b',
      text: '`|a| < b ↔ -b < a ∧ a < b`, and the same with `≤`. Use `.mp` to unpack a bound on `|a|`; to prove one, use `.mpr ⟨neg_b_lt_a, a_lt_b⟩` or `rw [abs_lt]` (`rw` rewrites with an `↔` as with an `=`).',
    },
    {
      name: 'abs_add_le',
      use: 'abs_add_le a b',
      text: 'The triangle inequality `|a + b| ≤ |a| + |b|`; the old name `abs_add` no longer exists. Equality: `abs_add_eq_add_abs_iff a b`, same signs. Also `abs_mul a b : |a * b| = |a| * |b|`.',
    },
    {
      name: 'le_total, eq_or_ne',
      use: 'rcases le_total a b with a_le_b | b_le_a',
      text: '`le_total a b : a ≤ b ∨ b ≤ a` and `eq_or_ne a b : a = b ∨ a ≠ b`. With `rcases … with a_le_b | b_le_a` (or `a_eq_b | a_ne_b`) each makes two goals, one per case, as in "either `a = 0`, or we may divide by `a`".',
    },
    {
      name: 'abs_of_nonneg, abs_of_nonpos, max_eq_left, max_eq_right',
      use: 'rw [abs_of_nonneg (by linarith)]',
      text: '`0 ≤ a → |a| = a`, `a ≤ 0 → |a| = -a`, `b ≤ a → max a b = a` and `a ≤ b → max a b = b`. Rewrite with the one whose hypothesis you hold; inside `rw` it can be proved on the spot with `(by linarith)`.',
    },
    {
      name: '<;>',
      use: 'constructor <;> linarith',
      text: '`t <;> s` runs `s` on every goal that `t` produces: `constructor <;> linarith` splits an `∧` and proves both halves with `linarith`.',
    },
    {
      name: 'one_add_mul_le_pow',
      use: 'one_add_mul_le_pow (by linarith) n',
      text: 'Bernoulli: `-2 ≤ a → ∀ n : ℕ, 1 + n * a ≤ (1 + a) ^ n`. Mathlib asks only for `-2 ≤ a`; from `-1 ≤ a` pass `(by linarith)`.',
    },
    {
      name: 'sSup, sInf, Real.sSup_empty',
      use: 'rw [Real.sSup_empty]',
      text: 'Supremum and infimum of `s : Set ℝ`, defined for every set: the junk value `0` when `s` is empty (`Real.sSup_empty`, `Real.sInf_empty`) or unbounded (`Real.sSup_of_not_bddAbove`). The theorems carry the conditions.',
    },
    {
      name: 'BddAbove, upperBounds, Set.Nonempty',
      use: 'U_bounds a_mem_s : a ≤ U',
      text: '`s.Nonempty` is `∃ x, x ∈ s`. `U ∈ upperBounds s` bounds every element: from `U_bounds : U ∈ upperBounds s` and `a_mem_s : a ∈ s`, `U_bounds a_mem_s : a ≤ U`. `BddAbove s` is `(upperBounds s).Nonempty`, an `∃` that `rintro ⟨U, U_bounds⟩` unpacks. `BddBelow`, `lowerBounds`: the mirror images.',
    },
    {
      name: 'rintro',
      use: 'rintro ⟨U, U_bounds⟩',
      text: '`intro` with a pattern: assumes an `∃` or `∧` and unpacks it at once, like `intro s_bdd` then `obtain ⟨U, U_bounds⟩ := s_bdd`.',
    },
    {
      name: 'le_csSup, csSup_le',
      use: 'csSup_le s_nonempty a_bounds',
      text: 'An upper bound, `le_csSup s_bdd a_mem_s : a ≤ sSup s`, from `s_bdd : BddAbove s` and `a_mem_s : a ∈ s`; the least one, `csSup_le s_nonempty a_bounds : sSup s ≤ a`, from `s_nonempty : s.Nonempty` and `a_bounds : ∀ b ∈ s, b ≤ a`. The `c` is for "conditionally complete".',
    },
    {
      name: 'exists_lt_of_lt_csSup',
      use: 'exists_lt_of_lt_csSup s_nonempty',
      text: 'Approximation property: `b < sSup s → ∃ a ∈ s, b < a`, for nonempty `s`. Apply it with `b := sSup s - ε`.',
    },
    {
      name: 'csSup_union',
      use: 'csSup_union s_bdd s_nonempty\n  t_bdd t_nonempty',
      text: '`sSup (s ∪ t) = sSup s ⊔ sSup t` (`⊔` is `max` on ℝ), for `s` and `t` nonempty and bounded above; drop either hypothesis and junk values break it. `csInf_union` is the mirror image.',
    },
    {
      name: 'exists_nat_gt, exists_rat_btwn',
      use: 'obtain ⟨n, x_lt_n⟩ := exists_nat_gt x',
      text: 'Archimedes: `∃ n : ℕ, x < ↑n`; for powers, `pow_unbounded_of_one_lt x one_lt_y : ∃ n, x < y ^ n` from `one_lt_y : 1 < y`. Density of ℚ: from `x_lt_y : x < y`, `exists_rat_btwn x_lt_y : ∃ q : ℚ, x < ↑q ∧ ↑q < y`.',
    },
    {
      name: '↑ (cast)',
      use: '(n : ℝ)',
      text: 'Lean keeps `n : ℕ` and the real `(n : ℝ)` apart; it displays the conversion as `↑n`. Casts go from ℕ to ℤ to ℚ to ℝ, never back.',
    },
    {
      name: 'Set.range',
      use: 'Set.range f',
      text: 'The set of values of `f`. `⟨n, rfl⟩` proves `f n ∈ Set.range f`; `BddAbove (Set.range a)` says a sequence is bounded above.',
    },
    {
      name: 'Set.univ, sᶜ',
      use: 'Set.union_compl_self s',
      text: '`(Set.univ : Set ℝ)` is all of ℝ, and `Set.mem_univ x : x ∈ Set.univ`. `sᶜ`, typed `\\compl`, is the complement: `Set.union_compl_self s : s ∪ sᶜ = Set.univ`.',
    },
    {
      name: 'Set.Countable, Cardinal.not_countable_real, Function.cantor_surjective',
      use: 's_countable.union t_countable',
      text: '`s.Countable`: `s` injects into ℕ, so finite sets count. From `s_countable : s.Countable` and `t_countable : t.Countable`, `s_countable.union t_countable : (s ∪ t).Countable`. `Set.countable_univ` for a countable type such as ℚ, and `Set.countable_range f` for the values of `f` on one; `Cardinal.not_countable_real : ¬ (Set.univ : Set ℝ).Countable`. Cantor: no `f : α → Set α` is onto.',
    },
    {
      name: '⌊x⌋',
      use: 'Int.floor_le x',
      text: 'The floor `⌊x⌋ : ℤ`, typed `\\lfloor`. `Int.floor_le x : ↑⌊x⌋ ≤ x` and `Int.lt_floor_add_one x : x < ↑⌊x⌋ + 1`.',
    },
  ],
  lessons: [
    // ------------------------------------------------------------------
    {
      id: 'u9l1',
      title: 'Field and order axioms',
      items: [
        {
          id: 'u9l1-01',
          type: 'learn',
          title: 'Axioms are lemmas',
          text: `A first analysis course builds ℝ from axioms: field axioms for \`+\` and \`*\`, then order axioms for \`<\`. Mathlib has all of them, and their consequences, as named lemmas, so the small proofs you did by hand become single lines.

Cancelling a nonzero factor is \`mul_left_cancel₀\`. The \`₀\` marks lemmas for types with a zero, such as ℝ: since \`0\` has no inverse, they usually take a hypothesis like \`a_ne_zero : a ≠ 0\`. The inverse axiom itself is \`mul_inv_cancel₀ : a ≠ 0 → a * a⁻¹ = 1\`.`,
          code: `example (a b c : ℝ)
    (a_ne_zero : a ≠ 0)
    (ab_eq_ac : a * b = a * c) :
    b = c :=
  mul_left_cancel₀ a_ne_zero ab_eq_ac`,
          lean: `example (a b c : ℝ)
    (a_ne_zero : a ≠ 0)
    (ab_eq_ac : a * b = a * c) :
    b = c :=
  mul_left_cancel₀ a_ne_zero ab_eq_ac

example (a : ℝ) (a_ne_zero : a ≠ 0) :
    a * a⁻¹ = 1 :=
  mul_inv_cancel₀ a_ne_zero`,
        },
        {
          id: 'u9l1-02',
          type: 'match',
          prompt: 'Match each Mathlib lemma with the fact about ℝ it states.',
          pairs: [
            ['`mul_left_cancel₀`', 'cancel a nonzero factor'],
            ['`mul_eq_zero`', '`a * b = 0 ↔ a = 0 ∨ b = 0`'],
            ['`neg_add`', '`-(a + b) = -a + -b`'],
            ['`add_lt_add_iff_right`', 'add `c` to both sides of `<`'],
            ['`mul_lt_mul_of_neg_right`', 'times a negative flips `<`'],
          ],
          explain: 'The names follow the usual convention: `mul_eq_zero` is about a product equal to zero, `of_neg_right` names the hypothesis that the right factor is negative, and `iff` flags an `↔`. Not every `↔` says so: `mul_eq_zero` is one too.',
          lean: `example (a b c : ℝ)
    (a_ne_zero : a ≠ 0)
    (ab_eq_ac : a * b = a * c) :
    b = c :=
  mul_left_cancel₀ a_ne_zero ab_eq_ac

example (a b : ℝ) :
    a * b = 0 ↔ a = 0 ∨ b = 0 :=
  mul_eq_zero

example (a b : ℝ) : -(a + b) = -a + -b :=
  neg_add a b

example (a b c : ℝ) :
    a + c < b + c ↔ a < b :=
  add_lt_add_iff_right c

example (a b c : ℝ) (a_lt_b : a < b)
    (c_neg : c < 0) : b * c < a * c :=
  mul_lt_mul_of_neg_right a_lt_b c_neg`,
        },
        {
          id: 'u9l1-03',
          type: 'choice',
          prompt: 'For integer exponents `m n : ℤ`, the law of indices `a ^ (m + n) = a ^ m * a ^ n` is `zpow_add₀` in Mathlib. Which hypothesis does it take?',
          options: ['`a ≠ 0`', '`0 < a`', '`0 ≤ m` and `0 ≤ n`', 'none: it holds for every `a`'],
          answer: 0,
          explain: 'At `0` the law fails whatever value `0⁻¹` is given (Mathlib picks `0`): `0 ^ (1 + -1) = 0 ^ 0 = 1`, but `0 ^ 1 * 0 ^ (-1) = 0 * 0⁻¹ = 0`. Hence the `₀` and the hypothesis `a ≠ 0`; from `a_pos : 0 < a`, pass `a_pos.ne\' : a ≠ 0`.',
          lean: `example (a : ℝ) (a_ne_zero : a ≠ 0)
    (m n : ℤ) :
    a ^ (m + n) = a ^ m * a ^ n :=
  zpow_add₀ a_ne_zero m n

example (a : ℝ) (a_pos : 0 < a) (m n : ℤ) :
    a ^ (m + n) = a ^ m * a ^ n := by
  fail_if_success exact zpow_add₀ a_pos m n
  exact zpow_add₀ a_pos.ne' m n

-- the step a ^ (k + 1) = a ^ k * a, for k : ℤ
example (a : ℝ) (a_ne_zero : a ≠ 0)
    (k : ℤ) :
    a ^ (k + 1) = a ^ k * a :=
  zpow_add_one₀ a_ne_zero k

-- at 0 the law is false (0 * anything = 0)
example : (0 : ℝ) ^ ((1 : ℤ) + -1) = 1 := by
  norm_num
example (v : ℝ) : (0 : ℝ) ^ ((1 : ℤ) + -1) ≠
    (0 : ℝ) ^ (1 : ℤ) * v := by
  simp
-- Mathlib's choice v = 0⁻¹ = 0 is one case
example : (0 : ℝ)⁻¹ = 0 := inv_zero
example : (0 : ℝ) ^ (-1 : ℤ) = 0 := by norm_num
example : (0 : ℝ) ^ ((1 : ℤ) + -1) ≠
    (0 : ℝ) ^ (1 : ℤ) * (0 : ℝ) ^ (-1 : ℤ) := by
  norm_num`,
        },
        {
          id: 'u9l1-04',
          type: 'learn',
          title: 'Using an ↔, and have',
          text: `Many basic facts are equivalences, such as \`mul_eq_zero : a * b = 0 ↔ a = 0 ∨ b = 0\`. A proof \`P_iff_Q : P ↔ Q\` is not a function; use a direction, \`P_iff_Q.mp : P → Q\` or \`P_iff_Q.mpr : Q → P\`: \`mul_eq_zero.mp ab_eq_zero\` turns \`ab_eq_zero : a * b = 0\` into \`a = 0 ∨ b = 0\`. Signs too: \`neg_pos : 0 < -a ↔ a < 0\`, \`sub_pos : 0 < a - b ↔ b < a\`.

The tactic \`have\` records a step, like "we have" on paper: it proves a statement and adds it to the context, under a name that says what it proves. Leave out the statement and Lean reads it off the term, as for \`prod_pos\` below.`,
          code: `example (c : ℝ) (c_neg : c < 0) :
    0 < c ^ 2 := by
  have neg_c_pos : 0 < -c :=
    neg_pos.mpr c_neg
  have prod_pos :=
    mul_pos neg_c_pos neg_c_pos
  linarith`,
          lean: `-- have records a step in the context
example (c : ℝ) (c_neg : c < 0) :
    0 < c ^ 2 := by
  have neg_c_pos : 0 < -c :=
    neg_pos.mpr c_neg
  have prod_pos :=
    mul_pos neg_c_pos neg_c_pos
  -- prod_pos : 0 < -c * -c
  linarith

example (a b : ℝ) (ab_eq_zero : a * b = 0) :
    a = 0 ∨ b = 0 :=
  mul_eq_zero.mp ab_eq_zero

example (a : ℝ) : 0 < -a ↔ a < 0 := neg_pos
example (a b : ℝ) : 0 < a - b ↔ b < a := sub_pos

example (c : ℝ) (c_neg : c < 0) : 0 < -c :=
  neg_pos.mpr c_neg

example (a b : ℝ) (b_sub_a_pos : 0 < b - a) :
    a < b :=
  sub_pos.mp b_sub_a_pos`,
        },
        {
          id: 'u9l1-05',
          type: 'choice',
          prompt: '`add_lt_add_iff_right c : a + c < b + c ↔ a < b`. Given `a_lt_b : a < b`, which term proves `a + c < b + c`?',
          options: [
            '`(add_lt_add_iff_right c).mpr a_lt_b`',
            '`(add_lt_add_iff_right c).mp a_lt_b`',
            '`add_lt_add_iff_right c a_lt_b`',
            '`(add_lt_add_iff_right a).mpr a_lt_b`',
          ],
          answer: 0,
          explain: '`a_lt_b` proves the right-hand side `a < b`, so you need the right-to-left direction, `.mpr`. An `↔` cannot be applied to `a_lt_b` directly, and the explicit argument is the term added to both sides: with `a` you would get `a + a < b + a`.',
          lean: `example (a b c : ℝ) (a_lt_b : a < b) :
    a + c < b + c := by
  fail_if_success
    exact (add_lt_add_iff_right c).mp a_lt_b
  fail_if_success
    exact add_lt_add_iff_right c a_lt_b
  fail_if_success
    exact (add_lt_add_iff_right a).mpr a_lt_b
  exact (add_lt_add_iff_right c).mpr a_lt_b

-- .mp goes the other way: it cancels c
example (a b c : ℝ)
    (sum_lt : a + c < b + c) : a < b :=
  (add_lt_add_iff_right c).mp sum_lt`,
        },
        {
          id: 'u9l1-06',
          type: 'blank',
          prompt: 'Multiplying by a negative number reverses `<`. Prove it as on paper: `-c` and `b - a` are positive, hence so is their product.',
          code: `example (a b c : ℝ) (a_lt_b : a < b)
    (c_neg : c < 0) :
    b * c < a * c := by
  have neg_c_pos : 0 < -c :=
    neg_pos.___ c_neg
  have b_sub_a_pos : 0 < b - a :=
    sub_pos.___ a_lt_b
  have prod_pos :=
    mul_pos neg_c_pos b_sub_a_pos
  linarith`,
          bank: ['mpr', 'mpr', 'mp', 'mp', '1'],
          answer: ['mpr', 'mpr'],
          explain: '`c_neg : c < 0` is the right-hand side of `neg_pos`, so `.mpr` (not `.mp`, alias `.1`) gives `0 < -c`; likewise `sub_pos.mpr a_lt_b : 0 < b - a`. `linarith` multiplies out `prod_pos : 0 < -c * (b - a)` and treats `b * c` and `a * c` as unknowns. In one step: `mul_lt_mul_of_neg_right a_lt_b c_neg`.',
          lean: `example (a b c : ℝ) (a_lt_b : a < b)
    (c_neg : c < 0) :
    b * c < a * c := by
  have neg_c_pos : 0 < -c :=
    neg_pos.mpr c_neg
  have b_sub_a_pos : 0 < b - a :=
    sub_pos.mpr a_lt_b
  have prod_pos :=
    mul_pos neg_c_pos b_sub_a_pos
  linarith

example (a b c : ℝ) (a_lt_b : a < b)
    (c_neg : c < 0) :
    b * c < a * c := by
  fail_if_success
    have neg_c_pos : 0 < -c := neg_pos.mp c_neg
  fail_if_success
    have neg_c_pos : 0 < -c := neg_pos.1 c_neg
  have neg_c_pos : 0 < -c :=
    neg_pos.mpr c_neg
  fail_if_success
    have b_sub_a_pos : 0 < b - a :=
      sub_pos.mp a_lt_b
  have b_sub_a_pos : 0 < b - a :=
    sub_pos.mpr a_lt_b
  have prod_pos :=
    mul_pos neg_c_pos b_sub_a_pos
  linarith

-- the library does it in one step
example (a b c : ℝ) (a_lt_b : a < b)
    (c_neg : c < 0) : b * c < a * c :=
  mul_lt_mul_of_neg_right a_lt_b c_neg`,
        },
        {
          id: 'u9l1-07',
          type: 'order',
          prompt: 'A product is zero only if a factor is. Prove it by cancelling, as on paper; `eq_or_ne a 0 : a = 0 ∨ a ≠ 0` gives the two cases.',
          given: `example (a b : ℝ)
    (ab_eq_zero : a * b = 0) :
    a = 0 ∨ b = 0 := by`,
          lines: [
            '  rcases eq_or_ne a 0 with',
            '    a_eq_zero | a_ne_zero',
            '  · left',
            '    exact a_eq_zero',
            '  · right',
            '    apply mul_left_cancel₀ a_ne_zero',
            '    rw [ab_eq_zero, mul_zero]',
          ],
          distractors: ['    apply mul_left_cancel₀ ab_eq_zero', '    rw [mul_zero]'],
          explain: 'In the second case `apply mul_left_cancel₀ a_ne_zero` cancels `a`, leaving `a * b = a * 0`, and `rw [ab_eq_zero, mul_zero]` makes both sides `0`. The cancellation lemma wants a proof of `a ≠ 0`, not the equation `ab_eq_zero`; `rw [mul_zero]` alone leaves `a * b = 0`.',
          lean: `example (a b : ℝ)
    (ab_eq_zero : a * b = 0) :
    a = 0 ∨ b = 0 := by
  rcases eq_or_ne a 0 with
    a_eq_zero | a_ne_zero
  · left
    exact a_eq_zero
  · right
    fail_if_success
      apply mul_left_cancel₀ ab_eq_zero
    apply mul_left_cancel₀ a_ne_zero
    fail_if_success (rw [mul_zero]; done)
    rw [ab_eq_zero, mul_zero]`,
        },
        {
          id: 'u9l1-08',
          type: 'choice',
          prompt: 'In ℚ(√2) inverses stay inside: `(1 + √2)⁻¹ = √2 - 1`, where `√2` is `Real.sqrt 2`. Which lemma, applied to that goal, leaves the goal below?',
          goal: '⊢ (1 + √2) * (√2 - 1) = 1',
          options: ['`inv_eq_of_mul_eq_one_right`', '`neg_eq_of_add_eq_zero_right`', '`mul_inv_cancel₀`', '`inv_inv`'],
          answer: 0,
          explain: 'Inverses are unique, so to show `a⁻¹ = b` you check `a * b = 1`. Its additive twin `neg_eq_of_add_eq_zero_right` is how `neg_add` is proved on paper. To finish, `ring` is not enough, as it treats `√2` as an unknown: add `have sqrt_two_sq : √2 ^ 2 = 2 := by norm_num`, then `linarith`.',
          lean: `-- √2 is notation for Real.sqrt 2
example : √2 = Real.sqrt 2 := rfl

example : (1 + √2)⁻¹ = √2 - 1 := by
  fail_if_success apply neg_eq_of_add_eq_zero_right
  fail_if_success apply mul_inv_cancel₀
  fail_if_success apply inv_inv
  apply inv_eq_of_mul_eq_one_right
  -- ⊢ (1 + √2) * (√2 - 1) = 1
  fail_if_success (ring; done)
  have sqrt_two_sq : √2 ^ 2 = 2 := by norm_num
  linarith

-- the additive twin: -(a + b) = -a + -b
example (a b : ℝ) : -(a + b) = -a + -b := by
  apply neg_eq_of_add_eq_zero_right
  -- ⊢ a + b + (-a + -b) = 0
  ring`,
        },
        {
          id: 'u9l1-09',
          type: 'learn',
          title: 'Arithmetic mod n',
          text: `\`ZMod n\` is ℤ/nℤ, the integers modulo \`n\`, with its own \`+\`, \`*\` and \`⁻¹\`. Its arithmetic is computable, so \`#eval\` works in it; and for \`n ≥ 1\` it is finite, so \`decide\` can settle \`∀ x : ZMod 8, …\` by checking all eight cases. (\`ZMod 0\` is ℤ itself.)

It is a good laboratory for the axioms. In \`ZMod 8\`, \`2 * 4 = 0\` although neither factor is \`0\`, so not every field axiom can hold there.`,
          code: `#eval (5 : ZMod 8) + 4  -- 1
#eval (2 : ZMod 8) * 4  -- 0
example : (3 : ZMod 8) ^ 2 = 1 := by
  decide`,
          lean: `#eval (5 : ZMod 8) + 4  -- 1
#guard (5 : ZMod 8) + 4 = 1
#eval (2 : ZMod 8) * 4  -- 0
#guard (2 : ZMod 8) * 4 = 0
example : (3 : ZMod 8) ^ 2 = 1 := by
  decide`,
        },
        {
          id: 'u9l1-10',
          type: 'choice',
          prompt: '`decide` confirms that `x ^ 2 = 1` has four roots in `ZMod 8`: 1, 3, 5, 7. Which step of the usual proof that `x = 1 ∨ x = -1` breaks there?',
          options: [
            '`mul_eq_zero` on `(x - 1) * (x + 1) = 0`',
            '`ring` to factor `x ^ 2 - 1`',
            '`x ^ 2 = 1` gives `x ^ 2 - 1 = 0`',
            '`x - 1 = 0` gives `x = 1`',
          ],
          answer: 0,
          explain: '`mul_eq_zero` needs a type without zero divisors, and `ZMod 8` has them: `2 * 4 = 0`. For `x = 3` the factors are `2` and `4`, neither zero. The other steps hold in every commutative ring, so `ring` and the rearrangements still work.',
          lean: `#eval (Finset.univ.filter
    fun x : ZMod 8 => x ^ 2 = 1)  -- {1, 3, 5, 7}

example : (Finset.univ.filter
    fun x : ZMod 8 => x ^ 2 = 1) = {1, 3, 5, 7} := by
  decide

example : (2 : ZMod 8) * 4 = 0 := by decide
-- for x = 3 the factors are 2 and 4
example : ((3 : ZMod 8) - 1, (3 : ZMod 8) + 1) =
    (2, 4) := by decide

-- these steps are fine in ZMod 8
example (x : ZMod 8) :
    x ^ 2 - 1 = (x - 1) * (x + 1) := by ring
example (x : ZMod 8) (x_sq_eq_one : x ^ 2 = 1) :
    x ^ 2 - 1 = 0 := sub_eq_zero.mpr x_sq_eq_one
example (x : ZMod 8)
    (x_sub_one_eq_zero : x - 1 = 0) :
    x = 1 := sub_eq_zero.mp x_sub_one_eq_zero

-- this one is false there
example : ¬ ∀ a b : ZMod 8,
    a * b = 0 → a = 0 ∨ b = 0 := by
  decide`,
        },
        {
          id: 'u9l1-11',
          type: 'blank',
          prompt: 'In `ZMod 8`, `x ^ 2 - 1` has a second factorisation besides `(x - 1) * (x + 1)`. Pick the tactic that proves it.',
          code: `example : ∀ x : ZMod 8,
    (x - 3) * (x - 5) = x ^ 2 - 1 := by
  ___`,
          bank: ['decide', 'ring', 'linarith', 'omega'],
          answer: ['decide'],
          explain: '`ZMod 8` has eight elements and `decide` checks each. `ring` proves only identities true in every commutative ring; this one needs `8 = 0` and `15 = -1`, so it stops at `∀ (x : ZMod 8), 15 - x * 8 + x ^ 2 = -1 + x ^ 2`. `linarith` needs an order, and `omega` works in ℕ and ℤ.',
          lean: `example : ∀ x : ZMod 8,
    (x - 3) * (x - 5) = x ^ 2 - 1 := by
  decide

example : ∀ x : ZMod 8,
    (x - 3) * (x - 5) = x ^ 2 - 1 := by
  fail_if_success (ring; done)
  fail_if_success linarith
  fail_if_success omega
  decide

-- the identity needs arithmetic mod 8
example : (15 : ZMod 8) = -1 := by decide
example : (8 : ZMod 8) = 0 := by decide`,
        },
        {
          id: 'u9l1-12',
          type: 'choice',
          prompt: 'In an ordered field `0 < 1`, and sums of positives are positive. Which fact, checked by `decide`, shows that no order on `ZMod 7` can obey the order axioms?',
          options: ['seven `1`s add up to `0`', '`(2 : ZMod 7) * 4 = 1`', '`(0 : ZMod 7) ≠ 1`', '`(2 : ZMod 8) * 4 = 0`'],
          answer: 0,
          explain: '`1 + 1 + ⋯ + 1` (seven times) would be positive, yet it is `0`, and `0 < 0` is impossible. Inverses and `0 ≠ 1` hold in ℝ too, and `ZMod 8` is another ring. Mathlib defines no `<` on any `ZMod n`, so `(0 : ZMod 7) < 1` does not even elaborate.',
          lean: `-- seven 1s add up to 0
example : (1 : ZMod 7) + 1 + 1 + 1 + 1 + 1 + 1 = 0 := by
  decide

-- in an ordered field, 1 + ⋯ + 1 stays positive
example : (0 : ℝ) < 1 + 1 + 1 + 1 + 1 + 1 + 1 := by
  norm_num

-- the other three are true, but harmless:
-- their analogues hold in ℝ, or the ring is ZMod 8
example : (2 : ZMod 7) * 4 = 1 := by decide
example : (2 : ℝ) * (1 / 2) = 1 := by norm_num
example : (0 : ZMod 7) ≠ 1 := by decide
example : (0 : ℝ) ≠ 1 := by norm_num
example : (2 : ZMod 8) * 4 = 0 := by decide

-- no < on ZMod n: the statement does not elaborate
#check_failure ((0 : ZMod 7) < 1)
-- failed to synthesize LT (ZMod 7)
#check_failure ((0 : ZMod 0) < 1)

-- Mathlib's Field (ZMod 7) needs "7 is prime"
example : Field (ZMod 7) := by
  have seven_prime : Fact (Nat.Prime 7) :=
    ⟨by decide⟩
  infer_instance`,
        },
        {
          id: 'u9l1-13',
          type: 'type',
          prompt: 'Modulo 7 every nonzero class has an inverse. What does `#eval (3 : ZMod 7)⁻¹` print?',
          answer: '5',
          placeholder: 'value',
          explain: '`3 * 5 = 15 = 2 * 7 + 1`, so `5` is the inverse of `3` modulo 7. Lean functions are total, so `⁻¹` returns something even where no inverse exists: `(2 : ZMod 8)⁻¹` evaluates to `1`, a **junk value**, and `2 * 1` is not `1`. Mathlib does the same with `0⁻¹ = 0` in ℝ.',
          lean: `#eval (3 : ZMod 7)⁻¹  -- 5
#guard (3 : ZMod 7)⁻¹ = 5

example : (3 : ZMod 7) * 5 = 1 := by decide

#eval (2 : ZMod 8)⁻¹  -- 1
#guard (2 : ZMod 8)⁻¹ = 1
#guard (2 : ZMod 8) * (2 : ZMod 8)⁻¹ ≠ 1`,
        },
      ],
    },
    // ------------------------------------------------------------------
    {
      id: 'u9l2',
      title: 'Modulus and inequalities',
      items: [
        {
          id: 'u9l2-01',
          type: 'learn',
          title: 'The modulus in Mathlib',
          text: `\`|a|\` is the absolute value, and the facts you use about it on paper are lemmas named after their statements. The two you need most are equivalences, used through \`.mp\` and \`.mpr\`:

\`abs_lt : |a| < b ↔ -b < a ∧ a < b\`, and its twin \`abs_le\` with \`≤\`.

So a bound on \`|a|\` is two linear inequalities, ready for \`linarith\`. To prove a bound, \`abs_lt.mpr ⟨neg_b_lt_a, a_lt_b⟩\` works, and so does \`rw [abs_lt]\`: \`rw\` rewrites with an \`↔\` as it does with an \`=\`. Products split too: \`abs_mul a b : |a * b| = |a| * |b|\`.`,
          code: `example (x : ℝ)
    (abs_x_le_one : |x| ≤ 1) :
    -1 ≤ x ∧ x ≤ 1 :=
  abs_le.mp abs_x_le_one`,
          lean: `example (x : ℝ)
    (abs_x_le_one : |x| ≤ 1) :
    -1 ≤ x ∧ x ≤ 1 :=
  abs_le.mp abs_x_le_one

example (a b : ℝ) (neg_b_lt_a : -b < a)
    (a_lt_b : a < b) : |a| < b :=
  abs_lt.mpr ⟨neg_b_lt_a, a_lt_b⟩

example (x : ℝ) (x_pos : 0 < x)
    (x_lt_two : x < 2) :
    |x - 1| < 1 := by
  rw [abs_lt]
  constructor <;> linarith

example (a b : ℝ) : |a * b| = |a| * |b| :=
  abs_mul a b`,
        },
        {
          id: 'u9l2-02',
          type: 'match',
          prompt: 'Match each lemma about the modulus with its statement.',
          pairs: [
            ['`abs_lt`', '`|a| < b ↔ -b < a ∧ a < b`'],
            ['`abs_le`', '`|a| ≤ b ↔ -b ≤ a ∧ a ≤ b`'],
            ['`abs_mul`', '`|a * b| = |a| * |b|`'],
            ['`abs_sub_comm`', '`|a - b| = |b - a|`'],
            ['`abs_nonneg`', '`0 ≤ |a|`'],
          ],
          explain: 'The names read as the statements do: `abs` of a `mul`, `abs` of a `sub` that `comm`utes, `abs` that is `nonneg`. `abs_lt` and `abs_le` differ only in the relation, and their right-hand sides keep it: `<` gives `<` twice, `≤` gives `≤` twice.',
          lean: `example (a b : ℝ) :
    |a| < b ↔ -b < a ∧ a < b :=
  abs_lt

example (a b : ℝ) :
    |a| ≤ b ↔ -b ≤ a ∧ a ≤ b :=
  abs_le

example (a b : ℝ) : |a * b| = |a| * |b| :=
  abs_mul a b

example (a b : ℝ) : |a - b| = |b - a| :=
  abs_sub_comm a b

example (a : ℝ) : 0 ≤ |a| :=
  abs_nonneg a`,
        },
        {
          id: 'u9l2-03',
          type: 'blank',
          prompt: 'From `|x - 1| < 2`, deduce `-1 < x ∧ x < 3`: unpack the modulus into two linear inequalities. In the last line, `t <;> s` runs `s` on every goal that `t` leaves.',
          code: `example (x : ℝ)
    (dist_lt_two : |x - 1| < 2) :
    -1 < x ∧ x < 3 := by
  obtain ⟨lower, upper⟩ :=
    ___ dist_lt_two
  constructor <;> linarith`,
          bank: ['abs_lt.mp', 'abs_lt.mpr', 'abs_le.mp', 'abs_lt', 'abs_sub_comm'],
          answer: ['abs_lt.mp'],
          explain: '`abs_lt.mp dist_lt_two` turns `|x - 1| < 2` into `-2 < x - 1 ∧ x - 1 < 2`, which `obtain` splits into the bounds `lower` and `upper` for `linarith`. `.mpr` runs the other way, `abs_le` is about `≤`, and bare `abs_lt` is an `↔`, which cannot be applied to `dist_lt_two`.',
          lean: `example (x : ℝ)
    (dist_lt_two : |x - 1| < 2) :
    -1 < x ∧ x < 3 := by
  obtain ⟨lower, upper⟩ :=
    abs_lt.mp dist_lt_two
  -- lower : -2 < x - 1
  -- upper : x - 1 < 2
  constructor <;> linarith

example (x : ℝ)
    (dist_lt_two : |x - 1| < 2) :
    -1 < x ∧ x < 3 := by
  fail_if_success
    obtain ⟨lower, upper⟩ :=
      abs_lt.mpr dist_lt_two
  fail_if_success
    obtain ⟨lower, upper⟩ :=
      abs_le.mp dist_lt_two
  fail_if_success
    obtain ⟨lower, upper⟩ :=
      abs_lt dist_lt_two
  fail_if_success
    obtain ⟨lower, upper⟩ :=
      abs_sub_comm dist_lt_two
  obtain ⟨lower, upper⟩ :=
    abs_lt.mp dist_lt_two
  constructor <;> linarith`,
        },
        {
          id: 'u9l2-04',
          type: 'choice',
          prompt: 'Now the converse: to prove a bound on a modulus, rewrite it away. Which goal is left after `rw [abs_lt]`?',
          code: `example (x : ℝ) (x_pos : 0 < x)
    (x_lt_two : x < 2) :
    |x - 1| < 1 := by
  rw [abs_lt]`,
          options: [
            '`-1 < x - 1 ∧ x - 1 < 1`',
            '`-(x - 1) < 1 ∧ x - 1 < 1`',
            '`-1 < x - 1 ∨ x - 1 < 1`',
            '`0 < x ∧ x < 2`',
          ],
          answer: 0,
          explain: '`rw` replaces `|a| < b` by the right side of `abs_lt`, with `a := x - 1` and `b := 1`. Both inequalities are needed, hence `∧`, and both are linear, so `constructor <;> linarith` finishes from `x_pos` and `x_lt_two`.',
          lean: `example (x : ℝ) (x_pos : 0 < x)
    (x_lt_two : x < 2) :
    |x - 1| < 1 := by
  rw [abs_lt]
  fail_if_success
    guard_target = -(x - 1) < 1 ∧ x - 1 < 1
  fail_if_success
    guard_target = -1 < x - 1 ∨ x - 1 < 1
  fail_if_success guard_target = 0 < x ∧ x < 2
  guard_target = -1 < x - 1 ∧ x - 1 < 1
  constructor <;> linarith`,
        },
        {
          id: 'u9l2-05',
          type: 'type',
          prompt: 'Guess the Mathlib name of the triangle inequality `|a + b| ≤ |a| + |b|`: the function, the operation inside it, then the relation.',
          answer: 'abs_add_le',
          accept: ['abs_add_le a b', 'abs_add_le _ _', 'norm_add_le', 'norm_add_le a b'],
          placeholder: 'lemma name',
          explain: 'It is `abs` of an `add`, and the relation is `le`: `abs_add_le a b`. Older tutorials call it `abs_add`, a name that no longer exists in Mathlib, so their proofs stop at an unknown identifier.',
          lean: `example (a b : ℝ) : |a + b| ≤ |a| + |b| :=
  abs_add_le a b

example (a b : ℝ) : |a + b| ≤ |a| + |b| := by
  fail_if_success exact abs_add a b
  exact abs_add_le a b

-- on ℝ the norm is the modulus
example (a b : ℝ) : |a + b| ≤ |a| + |b| :=
  norm_add_le a b`,
        },
        {
          id: 'u9l2-06',
          type: 'choice',
          prompt: 'When is the triangle inequality an equality? Mathlib answers with `abs_add_eq_add_abs_iff a b : |a + b| = |a| + |b| ↔ …`. What is on the right?',
          options: ['`0 ≤ a ∧ 0 ≤ b ∨ a ≤ 0 ∧ b ≤ 0`', '`0 ≤ a ∧ 0 ≤ b`', '`0 ≤ a ∧ 0 ≤ b ∨ a < 0 ∧ b < 0`', '`0 ≤ a + b`'],
          answer: 0,
          explain: 'Equality means same signs, and two nonpositive numbers count: `|-1 + -2| = 3 = |-1| + |-2|`. `0` has both signs, so `a < 0 ∧ b < 0` is too strict: `|0 + -1| = |0| + |-1|`. Opposite signs cancel: `|1 + -1| = 0`, not `2`. Lean reads `∧` before `∨`, so no brackets are needed.',
          lean: `example (a b : ℝ) :
    |a + b| = |a| + |b| ↔
      0 ≤ a ∧ 0 ≤ b ∨ a ≤ 0 ∧ b ≤ 0 :=
  abs_add_eq_add_abs_iff a b

-- both negative: equality holds
example : |(-1 : ℝ) + -2| = |(-1 : ℝ)| + |(-2 : ℝ)| := by
  norm_num
-- opposite signs: it fails
example : |(1 : ℝ) + -1| ≠ |(1 : ℝ)| + |(-1 : ℝ)| := by
  norm_num

-- the other three answers are wrong
example : ¬ ∀ a b : ℝ,
    (|a + b| = |a| + |b| ↔ 0 ≤ a ∧ 0 ≤ b) := by
  intro eq_iff_nonneg
  have both_nonneg :=
    (eq_iff_nonneg (-1) (-2)).mp (by norm_num)
  norm_num at both_nonneg

-- a < 0 ∧ b < 0 misses a = 0, b = -1
example : ¬ ∀ a b : ℝ,
    (|a + b| = |a| + |b| ↔
      0 ≤ a ∧ 0 ≤ b ∨ a < 0 ∧ b < 0) := by
  intro eq_iff_signs
  have same_signs :=
    (eq_iff_signs 0 (-1)).mp (by norm_num)
  norm_num at same_signs

example : ¬ ∀ a b : ℝ,
    (|a + b| = |a| + |b| ↔ 0 ≤ a + b) := by
  intro eq_iff_sum_nonneg
  have abs_eq :=
    (eq_iff_sum_nonneg 2 (-1)).mpr (by norm_num)
  norm_num at abs_eq`,
        },
        {
          id: 'u9l2-07',
          type: 'learn',
          title: 'Splitting into cases',
          text: `On paper you remove a modulus or a maximum by cases. In Lean, \`le_total a b : a ≤ b ∨ b ≤ a\`, and \`rcases le_total a b with a_le_b | b_le_a\` turns one goal into two, naming the hypothesis of each case. In each case, rewrite with the lemma whose hypothesis you now hold:

\`max_eq_left : b ≤ a → max a b = a\`, \`max_eq_right : a ≤ b → max a b = b\`, \`abs_of_nonneg : 0 ≤ a → |a| = a\`, \`abs_of_nonpos : a ≤ 0 → |a| = -a\`.

Inside \`rw\`, a sign condition can be proved on the spot: \`rw [abs_of_nonneg (by linarith)]\`. After the \`rcases\` below, the goals are:`,
          code: `example (a b : ℝ) :
    max a b =
      (a + b) / 2 + |a - b| / 2 := by
  rcases le_total a b with
    a_le_b | b_le_a`,
          goal: `case inl
a b : ℝ
a_le_b : a ≤ b
⊢ max a b = (a + b) / 2 + |a - b| / 2

case inr
a b : ℝ
b_le_a : b ≤ a
⊢ max a b = (a + b) / 2 + |a - b| / 2`,
          lean: `example (a b : ℝ) :
    max a b =
      (a + b) / 2 + |a - b| / 2 := by
  rcases le_total a b with
    a_le_b | b_le_a
  · rw [max_eq_right a_le_b]
    rw [abs_of_nonpos (by linarith)]
    ring
  · rw [max_eq_left b_le_a]
    rw [abs_of_nonneg (by linarith)]
    ring`,
        },
        {
          id: 'u9l2-08',
          type: 'blank',
          prompt: 'Prove the formula for the maximum of two reals.',
          code: `example (a b : ℝ) :
    max a b =
      (a + b) / 2 + |a - b| / 2 := by
  rcases ___ a b with
    a_le_b | b_le_a
  · rw [___ a_le_b]
    rw [abs_of_nonpos (by linarith)]
    ring
  · rw [max_eq_left b_le_a]
    rw [___ (by linarith)]
    ring`,
          bank: ['le_total', 'max_eq_right', 'abs_of_nonneg', 'max_eq_left', 'abs_of_nonpos', 'le_refl'],
          answer: ['le_total', 'max_eq_right', 'abs_of_nonneg'],
          explain: 'With `a_le_b : a ≤ b` the maximum is `b`, so `max_eq_right`; with `b_le_a : b ≤ a`, `a - b` is nonnegative, so `abs_of_nonneg`, and `linarith` proves `0 ≤ a - b` from `b_le_a`. Picking the lemma whose hypothesis you hold is the whole art; `ring` does the rest.',
          lean: `example (a b : ℝ) :
    max a b =
      (a + b) / 2 + |a - b| / 2 := by
  rcases le_total a b with
    a_le_b | b_le_a
  · rw [max_eq_right a_le_b]
    rw [abs_of_nonpos (by linarith)]
    ring
  · rw [max_eq_left b_le_a]
    rw [abs_of_nonneg (by linarith)]
    ring

example (a b : ℝ) :
    max a b =
      (a + b) / 2 + |a - b| / 2 := by
  rcases le_total a b with
    a_le_b | b_le_a
  · fail_if_success rw [max_eq_left a_le_b]
    rw [max_eq_right a_le_b]
    rw [abs_of_nonpos (by linarith)]
    ring
  · rw [max_eq_left b_le_a]
    fail_if_success rw [abs_of_nonpos (by linarith)]
    rw [abs_of_nonneg (by linarith)]
    ring`,
        },
        {
          id: 'u9l2-09',
          type: 'order',
          prompt: 'For `-2 ≤ x` and `x ≤ 1`, `|x + 2| = x + 2` and `|x - 1| = 1 - x`, so the sum is `3` and `4 < |x + 2| + |x - 1|` has no solution there. Put the proof in order.',
          given: `example (x : ℝ) (neg_two_le_x : -2 ≤ x)
    (x_le_one : x ≤ 1) :
    ¬(4 < |x + 2| + |x - 1|) := by`,
          lines: ['  rw [abs_of_nonneg (by linarith)]', '  rw [abs_of_nonpos (by linarith)]', '  linarith'],
          distractors: ['  rw [abs_of_nonneg neg_two_le_x]', '  rw [abs_of_nonpos x_le_one]'],
          explain: '`rw` rewrites the first `|_|` it meets, `|x + 2|`, so `abs_of_nonneg` goes first. That leaves `¬4 < x + 2 + -(x - 1)`, that is `¬4 < 3`, and `linarith` proves a negated inequality as it stands. `neg_two_le_x` is no sign condition: it says `-2 ≤ x`, not `0 ≤ x + 2`.',
          lean: `example (x : ℝ) (neg_two_le_x : -2 ≤ x)
    (x_le_one : x ≤ 1) :
    ¬(4 < |x + 2| + |x - 1|) := by
  rw [abs_of_nonneg (by linarith)]
  rw [abs_of_nonpos (by linarith)]
  linarith

-- after both rewrites
example (x : ℝ) (neg_two_le_x : -2 ≤ x)
    (x_le_one : x ≤ 1) :
    ¬(4 < |x + 2| + |x - 1|) := by
  rw [abs_of_nonneg (by linarith)]
  rw [abs_of_nonpos (by linarith)]
  guard_target = ¬4 < x + 2 + -(x - 1)
  linarith

example (x : ℝ) (neg_two_le_x : -2 ≤ x)
    (x_le_one : x ≤ 1) :
    ¬(4 < |x + 2| + |x - 1|) := by
  fail_if_success linarith
  fail_if_success
    rw [abs_of_nonneg neg_two_le_x]
  fail_if_success rw [abs_of_nonpos x_le_one]
  fail_if_success rw [abs_of_nonpos (by linarith)]
  rw [abs_of_nonneg (by linarith)]
  rw [abs_of_nonpos (by linarith)]
  linarith`,
        },
        {
          id: 'u9l2-10',
          type: 'choice',
          prompt: 'The best real `c` with `c * n ^ 3 ≤ 2 ^ n` for every `n` is one quarter, that is `n ^ 3 ≤ 4 * 2 ^ n`. Over ℕ, which statement does `decide` prove?',
          options: [
            '`∀ n < 20, n ^ 3 ≤ 4 * 2 ^ n`',
            '`∀ n, n ^ 3 ≤ 4 * 2 ^ n`',
            '`∀ n < 20, n ^ 3 < 4 * 2 ^ n`',
            '`∀ n < 20, n ^ 3 ≤ 2 * 2 ^ n`',
          ],
          answer: 0,
          explain: '`decide` runs a finite check, so it needs the bound `n < 20`; an unbounded `∀ n` has no `Decidable` instance. Strict `<` fails at `n = 4` (`64 = 4 * 16`), and `2 * 2 ^ n` at `n = 3`. The `4` is on the right because `1 / 4 = 0` in ℕ.',
          lean: `example : ∀ n < 20, n ^ 3 ≤ 4 * 2 ^ n := by
  decide

-- no Decidable instance for every n
example : True := by
  fail_if_success
    have cube_le : ∀ n : ℕ, n ^ 3 ≤ 4 * 2 ^ n := by
      decide
  trivial

-- the other two are false
example : ¬ ∀ n < 20, n ^ 3 < 4 * 2 ^ n := by
  decide
example : ¬ ∀ n < 20, n ^ 3 ≤ 2 * 2 ^ n := by
  decide

-- the bound is tight at n = 4 only
#eval (List.range 20).filter
  fun n => n ^ 3 = 4 * 2 ^ n  -- [4]
#guard (List.range 20).filter
  (fun n => n ^ 3 = 4 * 2 ^ n) = [4]

-- why the 4 is not written as 1 / 4
#eval (1 / 4 : ℕ)  -- 0
#guard (1 / 4 : ℕ) = 0
-- 2 * 2 ^ n first fails at n = 3
#guard (List.range 20).find?
  (fun n => ¬ n ^ 3 ≤ 2 * 2 ^ n) = some 3`,
        },
        {
          id: 'u9l2-11',
          type: 'blank',
          prompt: 'Bernoulli: `one_add_mul_le_pow : -2 ≤ a → ∀ n : ℕ, 1 + n * a ≤ (1 + a) ^ n`. You have the usual hypothesis `neg_one_le_x : -1 ≤ x`. Fill the gap.',
          code: `example (x : ℝ) (neg_one_le_x : -1 ≤ x)
    (n : ℕ) :
    1 + n * x ≤ (1 + x) ^ n :=
  one_add_mul_le_pow ___ n`,
          bank: ['(by linarith)', 'neg_one_le_x', '(by positivity)', '(by norm_num)', '(by omega)'],
          answer: ['(by linarith)'],
          explain: 'Mathlib\'s version needs only `-2 ≤ x`, so `neg_one_le_x` has the wrong type, but `(by linarith)` proves `-2 ≤ x` from it on the spot; `norm_num` ignores hypotheses, `positivity` proves sign goals, `omega` stays in ℕ and ℤ. (`n * x` is `↑n * x`: Lean casts `n` into ℝ itself.)',
          lean: `example (x : ℝ) (neg_one_le_x : -1 ≤ x)
    (n : ℕ) :
    1 + n * x ≤ (1 + x) ^ n :=
  one_add_mul_le_pow (by linarith) n

example (x : ℝ) (neg_one_le_x : -1 ≤ x)
    (n : ℕ) :
    1 + n * x ≤ (1 + x) ^ n := by
  fail_if_success
    exact one_add_mul_le_pow neg_one_le_x n
  fail_if_success exact one_add_mul_le_pow (by positivity) n
  fail_if_success exact one_add_mul_le_pow (by omega) n
  exact one_add_mul_le_pow (by linarith) n

-- norm_num does not use neg_one_le_x
example (x : ℝ) (neg_one_le_x : -1 ≤ x) :
    -2 ≤ x := by
  fail_if_success (norm_num; done)
  linarith`,
        },
      ],
    },
    // ------------------------------------------------------------------
    {
      id: 'u9l3',
      title: 'Suprema and countability',
      items: [
        {
          id: 'u9l3-01',
          type: 'learn',
          title: 'Suprema in Mathlib',
          text: `For \`s : Set ℝ\`, \`sSup s\` is the supremum and \`sInf s\` the infimum. Lean functions are total, so \`sSup s\` is a real number for **every** set, even \`∅\` or a set unbounded above, which have no supremum at all. There Mathlib returns a junk value.

The theorems carry the conditions instead: \`BddAbove s\` (some real bounds \`s\` above) or \`s.Nonempty\` (\`s\` has an element). That is the \`c\` in \`csSup\`: ℝ is only "conditionally complete".`,
          code: `le_csSup : BddAbove s → a ∈ s →
    a ≤ sSup s
csSup_le : s.Nonempty →
    (∀ b ∈ s, b ≤ a) → sSup s ≤ a`,
          lean: `example (s : Set ℝ) (a : ℝ)
    (s_bdd : BddAbove s) (a_mem_s : a ∈ s) :
    a ≤ sSup s :=
  le_csSup s_bdd a_mem_s

example (s : Set ℝ) (a : ℝ)
    (s_nonempty : s.Nonempty)
    (a_bounds : ∀ b ∈ s, b ≤ a) :
    sSup s ≤ a :=
  csSup_le s_nonempty a_bounds`,
        },
        {
          id: 'u9l3-02',
          type: 'match',
          prompt: 'Match each piece of Mathlib notation with its meaning.',
          pairs: [
            ['`sSup s`', 'sup of s, when it has one'],
            ['`sInf s`', 'inf of s, when it has one'],
            ['`BddAbove s`', 's has an upper bound'],
            ['`s.Nonempty`', 's has an element'],
            ['`upperBounds s`', 'the set of upper bounds'],
          ],
          explain: '`sSup s` is a real number for every `s`, but it is the supremum only when `s` has one. `BddAbove s` is defined as `(upperBounds s).Nonempty`: the set of upper bounds has an element. `BddBelow s` and `lowerBounds s` are the mirror images.',
        },
        {
          id: 'u9l3-03',
          type: 'choice',
          prompt: 'The empty set has no supremum. What is `sSup (∅ : Set ℝ)` in Mathlib?',
          options: ['`0`', '`-1`', '`1`', 'none: Lean rejects the term'],
          answer: 0,
          explain: 'Mathlib picks `0` (the lemma `Real.sSup_empty`), and a set unbounded above gets `sSup s = 0` too. The term is accepted because `sSup` is total; the price is paid in the theorems, which ask for `BddAbove` or `Nonempty`.',
          lean: `#check sSup (∅ : Set ℝ)  -- sSup ∅ : ℝ

example : sSup (∅ : Set ℝ) = 0 :=
  Real.sSup_empty

-- An unbounded set gets the same junk value.
example : sSup {x : ℝ | 0 < x} = 0 := by
  apply Real.sSup_of_not_bddAbove
  rintro ⟨U, U_bounds⟩
  have one_le_U : (1 : ℝ) ≤ U :=
    U_bounds (show (0 : ℝ) < 1 by norm_num)
  have U_add_one_le_U : U + 1 ≤ U :=
    U_bounds (show (0 : ℝ) < U + 1 by linarith)
  linarith`,
        },
        {
          id: 'u9l3-04',
          type: 'choice',
          prompt: 'Suppose `csSup_le` had no `s.Nonempty` hypothesis. Applied to `s = ∅` and `a = -1`, which false statement would it prove?',
          options: [
            '`sSup (∅ : Set ℝ) ≤ -1`',
            '`sSup (∅ : Set ℝ) ≤ 0`',
            '`(-1 : ℝ) ∈ ∅`',
            '`∀ b ∈ (∅ : Set ℝ), b ≤ -1`',
          ],
          answer: 0,
          explain: 'The premise `∀ b ∈ ∅, b ≤ -1` holds vacuously, so the lemma would give `sSup ∅ ≤ -1`, that is `0 ≤ -1`. Every real bounds `∅` above and none is least, which is why `csSup_le` asks for `s.Nonempty`.',
          lean: `-- The premise holds vacuously...
example : ∀ b ∈ (∅ : Set ℝ), b ≤ -1 := by
  simp

-- ...but the conclusion is false.
example : ¬ sSup (∅ : Set ℝ) ≤ -1 := by
  rw [Real.sSup_empty]
  norm_num

-- (The second option is true: 0 ≤ 0.)
example : sSup (∅ : Set ℝ) ≤ 0 := by
  rw [Real.sSup_empty]

-- The real lemma needs s.Nonempty.
example (s : Set ℝ) (a : ℝ)
    (s_nonempty : s.Nonempty)
    (a_bounds : ∀ b ∈ s, b ≤ a) :
    sSup s ≤ a :=
  csSup_le s_nonempty a_bounds`,
        },
        {
          id: 'u9l3-05',
          type: 'choice',
          prompt: '`exists_lt_of_lt_csSup s_nonempty : b < sSup s → ∃ a ∈ s, b < a` is the approximation property. Which goal does the `apply` leave?',
          code: `example (s : Set ℝ)
    (s_nonempty : s.Nonempty)
    (ε : ℝ) (ε_pos : 0 < ε) :
    ∃ a ∈ s, sSup s - ε < a := by
  apply exists_lt_of_lt_csSup s_nonempty`,
          options: ['`sSup s - ε < sSup s`', '`∃ a ∈ s, sSup s - ε < a`', '`BddAbove s`', '`0 < ε`'],
          answer: 0,
          explain: '`apply` matches the conclusion `∃ a ∈ s, b < a` with the goal, so `b` becomes `sSup s - ε`, and leaves the premise; `linarith` finishes from `ε_pos`. No `BddAbove s` is needed: if `s` is unbounded, elements above `b` exist anyway.',
          lean: `example (s : Set ℝ)
    (s_nonempty : s.Nonempty)
    (ε : ℝ) (ε_pos : 0 < ε) :
    ∃ a ∈ s, sSup s - ε < a := by
  apply exists_lt_of_lt_csSup s_nonempty
  -- ⊢ sSup s - ε < sSup s
  linarith`,
        },
        {
          id: 'u9l3-06',
          type: 'learn',
          title: 'Archimedes and casts',
          text: `The Archimedean property is \`exists_nat_gt\`: every real is beaten by a natural number. In its statement \`↑n\` is a **cast**: \`n : ℕ\` and the real number \`(n : ℝ)\` are different terms, and Lean marks the conversion with \`↑\`. You write \`(n : ℝ)\`; Lean displays \`↑n\`.

The density of ℚ, \`exists_rat_btwn\`, casts a rational into ℝ in the same way.

\`BddAbove s\` is an \`∃\` (some \`U\` bounds \`s\`). To refute it, \`rintro ⟨U, U_bounds⟩\` assumes it and unpacks it at once, like \`intro s_bdd\` then \`obtain ⟨U, U_bounds⟩ := s_bdd\`.`,
          code: `exists_nat_gt (x : ℝ) :
    ∃ n : ℕ, x < ↑n
exists_rat_btwn : x < y →
    ∃ q : ℚ, x < ↑q ∧ ↑q < y`,
          lean: `example (x : ℝ) : ∃ n : ℕ, x < n :=
  exists_nat_gt x

example (x y : ℝ) (x_lt_y : x < y) :
    ∃ q : ℚ, x < q ∧ (q : ℝ) < y :=
  exists_rat_btwn x_lt_y`,
        },
        {
          id: 'u9l3-07',
          type: 'order',
          prompt: 'Order the proof that ℕ is not bounded above in ℝ. `Set.range f` is the set of values of `f`, and `U_bounds ⟨n, rfl⟩` applies the bound `U` to the value at `n`.',
          given: `example : ¬ BddAbove (Set.range
    (fun n : ℕ ↦ (n : ℝ))) := by`,
          lines: ['  rintro ⟨U, U_bounds⟩', '  obtain ⟨n, U_lt_n⟩ := exists_nat_gt U', '  have n_le_U := U_bounds ⟨n, rfl⟩', '  linarith'],
          distractors: ['  intro U U_bounds', '  have n_le_U := U_bounds n'],
          explain: '`BddAbove s` is an `∃`, so `rintro ⟨U, U_bounds⟩` unpacks it where `intro U U_bounds` cannot. Then `U_lt_n : U < ↑n` clashes with `n_le_U : (fun n => ↑n) n ≤ U`, which `linarith` reads as `↑n ≤ U`. For `2 ^ n`, `pow_unbounded_of_one_lt` plays the part of `exists_nat_gt`.',
          lean: `example : ¬ BddAbove (Set.range
    (fun n : ℕ ↦ (n : ℝ))) := by
  rintro ⟨U, U_bounds⟩
  obtain ⟨n, U_lt_n⟩ := exists_nat_gt U
  have n_le_U := U_bounds ⟨n, rfl⟩
  linarith

-- The same proof for 2 ^ n.
example : ¬ BddAbove (Set.range
    (fun n : ℕ ↦ (2 : ℝ) ^ n)) := by
  rintro ⟨U, U_bounds⟩
  obtain ⟨n, U_lt_pow⟩ :=
    pow_unbounded_of_one_lt U one_lt_two
  have pow_le_U := U_bounds ⟨n, rfl⟩
  linarith

example : ¬ BddAbove (Set.range
    (fun n : ℕ ↦ (n : ℝ))) := by
  fail_if_success intro U U_bounds
  rintro ⟨U, U_bounds⟩
  obtain ⟨n, U_lt_n⟩ := exists_nat_gt U
  fail_if_success have n_le_U := U_bounds n
  have n_le_U := U_bounds ⟨n, rfl⟩
  linarith`,
        },
        {
          id: 'u9l3-08',
          type: 'choice',
          prompt: 'For reals `a < b`, which hypothesis does this `obtain` call `lower`?',
          code: `example (a b : ℝ) (a_lt_b : a < b) :
    ∃ q : ℚ, a < q ∧ (q : ℝ) < b := by
  obtain ⟨q, lower, upper⟩ :=
    exists_rat_btwn a_lt_b`,
          options: ['`lower : a < ↑q`', '`lower : ↑a < q`', '`lower : a < ↑q ∧ ↑q < b`', '`lower : a < b`'],
          answer: 0,
          explain: 'The rational `q` is cast into ℝ, never the other way: there is no cast from ℝ to ℚ. The pattern `⟨q, lower, upper⟩` splits the `∃` and then the `∧`, so `lower : a < ↑q` and `upper : ↑q < b`, the two bounds on `q`: a rational in the open interval (a, b).',
          lean: `example (a b : ℝ) (a_lt_b : a < b) :
    ∃ q : ℚ, a < q ∧ (q : ℝ) < b := by
  obtain ⟨q, lower, upper⟩ :=
    exists_rat_btwn a_lt_b
  -- lower : a < ↑q
  -- upper : ↑q < b
  exact ⟨q, lower, upper⟩`,
        },
        {
          id: 'u9l3-09',
          type: 'learn',
          title: 'Countable sets',
          text: `\`s.Countable\` says the set \`s\` injects into ℕ, so finite sets count as countable too. \`Set.univ\` is the set of all elements of a type. For ℚ it is countable, \`Set.countable_univ\`; for ℝ it is not, \`Cardinal.not_countable_real\`. A union of two countable sets is countable, \`s_countable.union t_countable\`.

The complement of \`s\` is written \`sᶜ\` (type \`\\compl\`).`,
          code: `Set.countable_univ :
    (Set.univ : Set ℚ).Countable
Cardinal.not_countable_real :
    ¬ (Set.univ : Set ℝ).Countable
Set.Countable.union :
    s.Countable → t.Countable →
    (s ∪ t).Countable`,
          lean: `example : (Set.univ : Set ℚ).Countable :=
  Set.countable_univ

example : ¬ (Set.univ : Set ℝ).Countable :=
  Cardinal.not_countable_real

example (s t : Set ℝ)
    (s_countable : s.Countable)
    (t_countable : t.Countable) :
    (s ∪ t).Countable :=
  s_countable.union t_countable

-- Finite sets are countable.
example : ({1, 2, 3} : Set ℝ).Countable :=
  (Set.toFinite _).countable`,
        },
        {
          id: 'u9l3-10',
          type: 'order',
          prompt: 'Let `Q` be a countable set of reals, such as the rationals. Order the proof that its complement is uncountable. Here `Set.union_compl_self Q : Q ∪ Qᶜ = Set.univ`.',
          given: `example (Q : Set ℝ)
    (Q_countable : Q.Countable) :
    ¬ Qᶜ.Countable := by`,
          lines: [
            '  intro Qc_countable',
            '  apply Cardinal.not_countable_real',
            '  rw [← Set.union_compl_self Q]',
            '  exact Q_countable.union Qc_countable',
          ],
          distractors: ['  rw [Set.union_compl_self Q]', '  exact Qc_countable.union Q_countable'],
          explain: 'If `Qᶜ` were countable, so would be `Q ∪ Qᶜ`, all of ℝ. `rw [← …]` turns `Set.univ` into `Q ∪ Qᶜ`; `Q_countable.union Qc_countable` proves it countable, while `Qc_countable.union Q_countable` is about `Qᶜ ∪ Q`. For ℚ itself, `Q` is `Set.range ((↑) : ℚ → ℝ)`, countable by `Set.countable_range _`.',
          lean: `example (Q : Set ℝ)
    (Q_countable : Q.Countable) :
    ¬ Qᶜ.Countable := by
  intro Qc_countable
  apply Cardinal.not_countable_real
  fail_if_success rw [Set.union_compl_self Q]
  rw [← Set.union_compl_self Q]
  fail_if_success
    exact Qc_countable.union Q_countable
  exact Q_countable.union Qc_countable

-- So the irrationals are uncountable.
example : ¬ {x : ℝ | Irrational x}.Countable := by
  intro irrationals_countable
  apply Cardinal.not_countable_real
  rw [← Set.union_compl_self
    (Set.range ((↑) : ℚ → ℝ))]
  exact (Set.countable_range _).union
    irrationals_countable`,
        },
        {
          id: 'u9l3-11',
          type: 'choice',
          prompt: '`Function.cantor_surjective f : ¬ Function.Surjective f` is Cantor\'s theorem. Which `f` can you pass to it?',
          options: ['`f : ℕ → Set ℕ`', '`f : Set ℕ → ℕ`', '`f : Set ℕ → Set ℕ`', '`f : ℕ → ℕ`'],
          answer: 0,
          explain: '`cantor_surjective` takes `f : α → Set α`, and of these only `ℕ → Set ℕ` has that shape. For it the diagonal set `{n | n ∉ f n}` is never hit, so the subsets of ℕ are uncountable. The other maps can even be onto: `id` is, and so is `sInf : Set ℕ → ℕ`.',
          lean: `example (f : ℕ → Set ℕ) :
    ¬ Function.Surjective f :=
  Function.cantor_surjective f

-- The other maps can be onto.
example : Function.Surjective
    (fun s : Set ℕ ↦ sInf s) := by
  intro n
  exact ⟨{n}, csInf_singleton n⟩

example : Function.Surjective
    (id : Set ℕ → Set ℕ) :=
  Function.surjective_id

example : Function.Surjective
    (id : ℕ → ℕ) :=
  Function.surjective_id`,
        },
        {
          id: 'u9l3-12',
          type: 'choice',
          prompt: 'On paper, sup (S ∪ T) = max (sup S, sup T) for S, T nonempty and bounded above. `csSup_union` states `sSup (s ∪ t) = sSup s ⊔ sSup t` (`⊔` is max). Which hypotheses does it take?',
          options: [
            '`BddAbove` and `Nonempty`, for both',
            '`BddAbove s` and `BddAbove t` only',
            '`s.Nonempty` and `t.Nonempty` only',
            'none: `sSup` is total',
          ],
          answer: 0,
          explain: 'Exactly the paper\'s hypotheses, and junk values show why each is needed. Drop `Nonempty`: `s = ∅`, `t = {-1}` give `-1` on the left but `max 0 (-1) = 0` on the right. Drop `BddAbove`: `s = (0, ∞)`, `t = {5}` give `0` against `max 0 5 = 5`.',
          lean: `example (s t : Set ℝ)
    (s_bdd : BddAbove s) (s_nonempty : s.Nonempty)
    (t_bdd : BddAbove t) (t_nonempty : t.Nonempty) :
    sSup (s ∪ t) = sSup s ⊔ sSup t :=
  csSup_union s_bdd s_nonempty t_bdd t_nonempty

-- on ℝ, ⊔ is max
example (a b : ℝ) : a ⊔ b = max a b := rfl

-- BddAbove alone is not enough: s = ∅, t = {-1}
example : ¬ ∀ s t : Set ℝ,
    BddAbove s → BddAbove t →
    sSup (s ∪ t) = sSup s ⊔ sSup t := by
  intro sup_union_eq
  have union_eq := sup_union_eq ∅ {-1}
    bddAbove_empty bddAbove_singleton
  rw [Set.empty_union, Real.sSup_empty,
    csSup_singleton] at union_eq
  norm_num at union_eq

-- Nonempty alone is not enough: s = (0, ∞), t = {5}
example : ¬ ∀ s t : Set ℝ,
    s.Nonempty → t.Nonempty →
    sSup (s ∪ t) = sSup s ⊔ sSup t := by
  intro sup_union_eq
  have union_eq := sup_union_eq (Set.Ioi 0) {5}
    ⟨1, by norm_num⟩ ⟨5, rfl⟩
  have not_bdd :
      ¬ BddAbove (Set.Ioi (0 : ℝ) ∪ {5}) := by
    rintro ⟨U, U_bounds⟩
    have five_le_U : (5 : ℝ) ≤ U :=
      U_bounds (Or.inr rfl)
    have U_add_one_le_U : U + 1 ≤ U :=
      U_bounds (Or.inl
        (show (0 : ℝ) < U + 1 by linarith))
    linarith
  rw [Real.sSup_of_not_bddAbove not_bdd,
    Real.sSup_of_not_bddAbove (not_bddAbove_Ioi 0),
    csSup_singleton] at union_eq
  norm_num at union_eq`,
        },
        {
          id: 'u9l3-13',
          type: 'blank',
          prompt: 'The floor `⌊x⌋ : ℤ` is the largest integer `≤ x`, so every real lies in [⌊x⌋, ⌊x⌋ + 1). Fill in the two lemmas; their names spell their statements.',
          code: `example (x : ℝ) :
    ∃ n : ℤ, n ≤ x ∧ x < n + 1 := by
  use ⌊x⌋
  exact ⟨___ x, ___ x⟩`,
          goal: `case h
x : ℝ
⊢ ↑⌊x⌋ ≤ x ∧ x < ↑⌊x⌋ + 1`,
          bank: ['Int.floor_le', 'Int.lt_floor_add_one', 'Int.le_floor', 'Int.le_ceil', 'Int.ceil_le'],
          answer: ['Int.floor_le', 'Int.lt_floor_add_one'],
          explain: 'After `use ⌊x⌋` the goal is the two halves shown, and the names read them off: `floor_le` is `↑⌊x⌋ ≤ x`, `lt_floor_add_one` is `x < ↑⌊x⌋ + 1`. `Int.le_floor` is an `↔` about `z ≤ ⌊x⌋`, and the `ceil` lemmas are about `⌈x⌉`. The floor rounds down: `⌊-7 / 2⌋ = -4`.',
          lean: `-- the floor rounds down, towards −∞
#eval ⌊(-7 / 2 : ℚ)⌋  -- -4
#guard ⌊(-7 / 2 : ℚ)⌋ = -4

example (x : ℝ) :
    ∃ n : ℤ, n ≤ x ∧ x < n + 1 := by
  use ⌊x⌋
  -- ⊢ ↑⌊x⌋ ≤ x ∧ x < ↑⌊x⌋ + 1
  fail_if_success
    exact ⟨Int.le_floor x, Int.lt_floor_add_one x⟩
  fail_if_success
    exact ⟨Int.le_ceil x, Int.lt_floor_add_one x⟩
  fail_if_success
    exact ⟨Int.floor_le x, Int.le_ceil x⟩
  fail_if_success
    exact ⟨Int.floor_le x, Int.ceil_le x⟩
  exact ⟨Int.floor_le x, Int.lt_floor_add_one x⟩`,
        },
      ],
    },
  ],
});
