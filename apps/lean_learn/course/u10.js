/* Unit 10 — Sequences and limits. Analysis I in Lean, part 2: ε–N convergence by
   hand; Mathlib's Tendsto, the algebra of limits and monotone convergence; Cauchy
   sequences, subsequences and Bolzano–Weierstrass. */
LeanCourse.unit({
  id: 'u10',
  order: 10,
  title: 'Sequences and limits',
  blurb: 'ε–N limits, the algebra of limits, monotone and Cauchy sequences, and subsequences.',
  guide: [
    {
      title: 'ε–N, from paper to Lean',
      text: `Three things change when an ε–N proof moves into Lean. Indices start at \`0\` and \`(1 : ℝ) / 0 = 0\`, so Archimedes is stated with \`n + 1\`: \`exists_nat_one_div_lt\`. Facts about indices live in \`ℕ\` while estimates live in \`ℝ\`, and \`exact_mod_cast\` carries one to the other. And the step "since \`n ≥ N\`, \`1/(n+1) ≤ 1/(N+1)\`" is a single \`gcongr\`.

To show that something fails, \`unfold\` the definition and let \`push Not\` negate it.`,
      code: `-- Archimedes, from n = 0:
exists_nat_one_div_lt hε :
  ∃ n : ℕ, 1 / ((n : ℝ) + 1) < ε
-- an ℕ fact, used in ℝ:
exact_mod_cast hn
-- 1/(n+1) ≤ 1/(N+1) from hn:
gcongr`,
    },
    {
      title: 'Limits by algebra',
      text: `Mathlib writes \`a n → l\` as \`Tendsto a atTop (𝓝 l)\`, after \`open Filter Topology\`. You rarely prove such a limit from ε–N: you **build** it. Dot notation applies the algebra of limits to known limits, \`squeeze_zero\` sandwiches a sequence under one that tends to \`0\`, and \`tendsto_atTop_ciSup\` gives monotone convergence.

The limit comes out exactly as built, such as \`𝓝 (2 * 0)\`, so finish with \`simpa using\`. To identify a limit, get it twice and use \`tendsto_nhds_unique\`.`,
      code: `open Filter Topology
-- ha : Tendsto a atTop (𝓝 l)
-- hb : Tendsto b atTop (𝓝 m)
ha.add hb       -- a + b → l + m
ha.mul hb       -- a * b → l * m
ha.const_mul c  -- c * a → c * l
ha.div hb hm    -- a / b → l / m`,
    },
    {
      title: 'Cauchy and subsequences',
      text: `\`CauchySeq u\` says the terms of \`u\` crowd together; \`rw [Metric.cauchySeq_iff']\` unfolds it to ε–N form. Convergent implies Cauchy in any metric space (\`h.cauchySeq\`). The converse is what **completeness** means: it holds in \`ℝ\` and fails in \`ℚ\`.

A subsequence is \`a ∘ φ\` with \`StrictMono φ\`. Its indices never fall behind (\`hφ.id_le n : n ≤ φ n\`, up to \`id\`), it keeps the limit of \`a\` (\`ha.comp hφ.tendsto_atTop\`), and in \`ℝ\` every bounded sequence has a convergent one (\`tendsto_subseq_of_bounded\`).`,
      code: `-- convergent ⇒ Cauchy
h.cauchySeq
-- Cauchy ⇒ convergent (ℝ complete)
cauchySeq_tendsto_of_complete hc
-- a subsequence keeps the limit
ha.comp hφ.tendsto_atTop`,
    },
  ],
  cheats: [
    {
      name: 'div_zero, exists_nat_one_div_lt',
      use: 'exists_nat_one_div_lt hε',
      text: '`div_zero a : a / 0 = 0`, a junk value, so a claim about `1 / n` can hold trivially at `n = 0`. Hence Archimedes for reciprocals uses `n + 1`: from `hε : 0 < ε`, `∃ n : ℕ, 1 / (↑n + 1) < ε`.',
    },
    {
      name: 'exact_mod_cast, Nat.cast_le',
      use: 'exact_mod_cast hn',
      text: 'Closes a goal that is `hn` up to casts, such as `(N : ℝ) ≤ n` from `hn : N ≤ n` in `ℕ`, where `exact hn` is a type mismatch. By hand: `Nat.cast_le : (↑m ≤ ↑n) ↔ m ≤ n`, so `Nat.cast_le.mpr hn`.',
    },
    {
      name: 'gcongr',
      use: 'gcongr',
      text: 'Proves `f a ≤ f b` (or `<`) by matching both sides and reducing to `a ≤ b`, flipped under decreasing parts such as `1 / _`, and peels casts: `↑N ≤ ↑n` becomes `N ≤ n`. Side conditions go to `positivity`; what is left is closed from a hypothesis when possible.',
    },
    {
      name: 'unfold',
      use: 'unfold TendsToInf at h',
      text: 'Replaces a defined name by its definition, in the goal or a hypothesis. Use it before `push Not`, which does not look inside definitions: `¬TendsToInf a`, "not tending to ∞", becomes `∃ M, ∀ N, ∃ n ≥ N, a n ≤ M`.',
    },
    {
      name: 'le_abs_self',
      use: 'le_abs_self a : a ≤ |a|',
      text: 'A number is at most its absolute value. The other side is `neg_abs_le a : -|a| ≤ a`.',
    },
    {
      name: 'Real.dist_eq, Prod.dist_eq',
      use: 'rw [Real.dist_eq]',
      text: 'On `ℝ`, `dist x y = |x - y|`. On `ℝ × ℝ`, `dist x y = max (dist x.1 y.1) (dist x.2 y.2)`: the max metric. The Euclidean distance lives on `EuclideanSpace ℝ (Fin 2)`.',
    },
    {
      name: 'Tendsto',
      use: 'Tendsto a atTop (𝓝 l)',
      text: 'Mathlib\'s `a n → l` as `n → ∞`. Needs `open Filter Topology` for `atTop` and `𝓝`.',
    },
    {
      name: 'Tendsto.add, Tendsto.div, tendsto_const_nhds',
      use: 'ha.add hb',
      text: 'Dot notation: `ha.add hb`, `ha.mul hb`, `ha.const_mul c`, `ha.mul_const c` give `l + m`, `l * m`, `c * l`, `l * c`, written exactly so; `ha.div hb hm` needs only `hm : m ≠ 0`. A constant tends to itself: `tendsto_const_nhds`.',
    },
    {
      name: 'simpa using',
      use: 'simpa using h',
      text: 'Simplifies the goal and `h` alike, then closes the goal with `h`. Tidies built limits such as `𝓝 (2 * 0)` into `𝓝 0`.',
    },
    {
      name: 'squeeze_zero',
      use: 'squeeze_zero h0 hfg hg',
      text: '`∀ n, 0 ≤ f n`, `∀ n, f n ≤ g n` (`n = 0` included) and `g n → 0` give `f n → 0`. Ready-made `g`: `tendsto_one_div_add_atTop_nhds_zero_nat` for `1 / (n + 1)`, `tendsto_pow_atTop_nhds_zero_of_lt_one` for `r ^ n`, `0 ≤ r`, `r < 1`.',
    },
    {
      name: 'Monotone, Antitone',
      use: 'antitone_nat_of_succ_le h',
      text: '`Monotone a` is `m ≤ n → a m ≤ a n` for all `m n`; `Antitone a` reverses the conclusion. `monotone_nat_of_le_succ` and `antitone_nat_of_succ_le` reduce both to neighbouring terms.',
    },
    {
      name: '⨆, tendsto_atTop_ciSup',
      use: 'tendsto_atTop_ciSup hmono hbdd',
      text: '`Monotone a` and `BddAbove (Set.range a)` give `Tendsto a atTop (𝓝 (⨆ n, a n))`; `⨆ n, a n` is `sSup (Set.range a)`, junk `0` if unbounded. The twin `tendsto_atTop_ciInf` takes `Antitone` and `BddBelow`, with `⨅`.',
    },
    {
      name: 'tendsto_nhds_unique',
      use: 'tendsto_nhds_unique h1 h2',
      text: 'Limits are unique: if `h1` and `h2` say one sequence tends to `L` and to `M`, then `L = M`.',
    },
    {
      name: 'le_div_iff₀, div_le_iff₀',
      use: 'rw [le_div_iff₀ hc]',
      text: 'With `hc : 0 < c`, rewrites `a ≤ b / c` to `a * c ≤ b`; `div_le_iff₀` does `a / c ≤ b`. The old names without `₀` are gone.',
    },
    {
      name: '∑, Real.tendsto_sum_pi_div_four',
      use: '∑ i ∈ Finset.range k, f i',
      text: '`f 0 + ⋯ + f (k - 1)`: `Finset.range k` is `{0, …, k - 1}`, so `k` terms; over `ℚ`, `#eval` prints it. Madhava–Leibniz: the partial sums of `(-1) ^ i / (2 * i + 1)` tend to `π / 4`.',
    },
    {
      name: 'CauchySeq, Metric.cauchySeq_iff\'',
      use: 'rw [Metric.cauchySeq_iff\']',
      text: 'Mathlib\'s "`u` is Cauchy", defined with filters. The primed lemma turns it into `∀ ε > 0, ∃ N, ∀ n ≥ N, dist (u n) (u N) < ε`; the unprimed `Metric.cauchySeq_iff` compares any `u m`, `u n` with `m, n ≥ N`.',
    },
    {
      name: 'Tendsto.cauchySeq, cauchySeq_tendsto_of_complete',
      use: 'cauchySeq_tendsto_of_complete hc',
      text: 'Convergent ⇒ Cauchy in any metric space: `h.cauchySeq`. Cauchy ⇒ convergent, `∃ x, Tendsto u atTop (𝓝 x)`, needs `[CompleteSpace α]`: `ℝ`, `ℂ` and `ℝ × ℝ` have it, `ℚ` does not.',
    },
    {
      name: 'cauchySeq_of_le_geometric',
      use: 'cauchySeq_of_le_geometric r C hr h',
      text: 'Contraction estimate: from `hr : r < 1` and `h : ∀ n, dist (u n) (u (n + 1)) ≤ C * r ^ n` it proves `CauchySeq u`. The ratio `r` comes first, then `C`.',
    },
    {
      name: 'StrictMono, StrictMono.id_le',
      use: 'hφ.id_le n : n ≤ φ n',
      text: 'Strictly increasing: `a < b → φ a < φ b`. For `φ : ℕ → ℕ` it lists the indices of a subsequence `a ∘ φ`, and `(a ∘ φ) n` is `a (φ n)`. `hφ.id_le n : id n ≤ φ n`; write `have h : n ≤ φ n := hφ.id_le n` to drop the `id`, which `omega` does not see through.',
    },
    {
      name: 'Tendsto.comp',
      use: 'ha.comp hφ.tendsto_atTop',
      text: 'Composes limits. With `hφ.tendsto_atTop : Tendsto φ atTop atTop` it shows that the subsequence `a ∘ φ` has the same limit as `a`.',
    },
    {
      name: 'tendsto_subseq_of_bounded',
      use: 'tendsto_subseq_of_bounded hs hx',
      text: 'Bolzano–Weierstrass: if `hs : Bornology.IsBounded s` and `hx : ∀ n, x n ∈ s`, some subsequence `x ∘ φ` converges to a point of `closure s`. Needs `[ProperSpace X]` (closed balls compact), as `ℝ` and `ℝ × ℝ` have.',
    },
    {
      name: 'Set.Icc, Set.Ioc',
      use: 'Set.Ioc 0 1',
      text: 'Intervals: `Set.Icc a b` is [a, b] and `Set.Ioc a b` is (a, b]. The letters after `I` say whether each end is closed (`c`) or open (`o`), left end first, so `Set.Ioo a b` is (a, b).',
    },
    { name: 'pow_mul', use: 'rw [pow_mul]', text: '`a ^ (m * n) = (a ^ m) ^ n`. Its twin `pow_mul\'` gives `(a ^ n) ^ m`.' },
  ],
  lessons: [
    // ------------------------------------------------------------------
    {
      id: 'u10l1',
      title: 'ε–N convergence',
      items: [
        {
          id: 'u10l1-01',
          type: 'learn',
          title: 'Archimedes, from zero',
          text: `On paper you pick \`N > 1/ε\` and look at \`1/n\` for \`n ≥ 1\`. In Lean, \`n : ℕ\` starts at \`0\`, and dividing by zero is not an error: \`(1 : ℝ) / 0 = 0\` (the lemma \`div_zero\`), a junk value like \`sSup ∅ = 0\`.

So Mathlib's Archimedes for reciprocals, \`exists_nat_one_div_lt\`, uses \`1 / (n + 1)\`, whose denominator is never zero.

In goals, Lean prints the cast \`(n : ℝ)\` as \`↑n\`. A fact about indices, \`hn : N ≤ n\` in \`ℕ\`, is not yet a fact about reals: \`exact_mod_cast hn\` proves \`(N : ℝ) ≤ n\` from it, matching the two statements up to casts.`,
          code: `example : (1 : ℝ) / 0 = 0 := by
  norm_num

example (ε : ℝ) (hε : 0 < ε) :
    ∃ n : ℕ, 1 / ((n : ℝ) + 1) < ε :=
  exists_nat_one_div_lt hε`,
          lean: `example : (1 : ℝ) / 0 = 0 := by
  norm_num

example (ε : ℝ) (hε : 0 < ε) :
    ∃ n : ℕ, 1 / ((n : ℝ) + 1) < ε :=
  exists_nat_one_div_lt hε

#check exists_nat_one_div_lt

example : (1 : ℝ) / 0 = 0 := div_zero 1

example (N n : ℕ) (hn : N ≤ n) :
    (N : ℝ) ≤ n := by
  fail_if_success exact hn
  exact_mod_cast hn`,
        },
        {
          id: 'u10l1-02',
          type: 'choice',
          prompt: 'With `hε : 0 < ε`, which `n` proves the statement below for **every** `ε > 0`, with no Archimedes at all?',
          code: '∃ n : ℕ, (1 : ℝ) / n < ε',
          options: ['`0`', '`1`', '`ε`', 'none: it needs Archimedes'],
          answer: 0,
          explain: 'In Lean `(1 : ℝ) / 0 = 0 < ε`, so `use 0` and `simp [hε]` finish. The statement is true but says nothing about large `n`, which is why Mathlib\'s lemma uses `1 / (n + 1)`. `1` fails once `ε ≤ 1`, and `ε` is not a natural number.',
          lean: `example (ε : ℝ) (hε : 0 < ε) :
    ∃ n : ℕ, (1 : ℝ) / n < ε := by
  fail_if_success use ε
  use 0
  simp [hε]

-- n = 1 fails for ε = 1/2:
example : ¬((1 : ℝ) / (1 : ℕ) < 1 / 2) := by
  norm_num`,
        },
        {
          id: 'u10l1-03',
          type: 'blank',
          prompt: 'Indices live in `ℕ`, estimates in `ℝ`. Fill in the tactic that turns `hn : n ≥ N` into the real inequality.',
          code: `example (N n : ℕ) (hn : n ≥ N) :
    (N : ℝ) ≤ n := by
  ___ hn`,
          bank: ['exact_mod_cast', 'exact', 'apply', 'refine'],
          answer: ['exact_mod_cast'],
          explain: '`N ≤ n` in `ℕ` and `↑N ≤ ↑n` in `ℝ` are different statements, so `exact hn` is a type mismatch, and `linarith` cannot relate `↑N` to `hn` either. `exact_mod_cast` lines the casts up first; by hand, `Nat.cast_le.mpr hn` does the same job.',
          lean: `example (N n : ℕ) (hn : n ≥ N) :
    (N : ℝ) ≤ n := by
  fail_if_success exact hn
  fail_if_success apply hn
  fail_if_success refine hn
  fail_if_success linarith
  exact_mod_cast hn

example (N n : ℕ) (hn : n ≥ N) :
    (N : ℝ) ≤ n :=
  Nat.cast_le.mpr hn`,
        },
        {
          id: 'u10l1-04',
          type: 'learn',
          title: 'Monotone steps: gcongr',
          text: `On paper, \`n ≥ N\` gives \`1/n² ≤ 1/N²\` "because the function is decreasing". In Lean that step is \`gcongr\`. It matches the two sides, finds where they differ, and reduces the goal to an inequality between those parts, flipping it under \`1 / _\`.

It peels casts too: \`↑N ≤ ↑n\` becomes \`N ≤ n\` in \`ℕ\`. Side conditions, such as a denominator being positive, go to \`positivity\`, and what remains is closed from a hypothesis when one matches: here \`hn\`.`,
          code: `example (N n : ℕ) (hn : n ≥ N) :
    1 / ((n : ℝ) + 1) ^ 2
      ≤ 1 / ((N : ℝ) + 1) ^ 2 := by
  gcongr`,
          lean: `example (N n : ℕ) (hn : n ≥ N) :
    1 / ((n : ℝ) + 1) ^ 2
      ≤ 1 / ((N : ℝ) + 1) ^ 2 := by
  gcongr`,
        },
        {
          id: 'u10l1-05',
          type: 'choice',
          prompt: 'With no hypothesis about `n` and `N` in the context, what goal does `gcongr` leave?',
          code: `example (N n : ℕ) :
    1 / ((n : ℝ) + 1)
      ≤ 1 / ((N : ℝ) + 1) := by
  gcongr`,
          options: ['`N ≤ n`', '`↑N ≤ ↑n`', '`n ≤ N`', '`↑n + 1 ≤ ↑N + 1`'],
          answer: 0,
          explain: '`1 / x` is decreasing for `x > 0`, so the inequality flips to `↑N + 1 ≤ ↑n + 1`. `gcongr` keeps peeling: off come the `+ 1` and then the cast, leaving `N ≤ n` in `ℕ`, which is exactly what `hn : n ≥ N` would say.',
          lean: `-- h is only there to close the leftover goal
example (N n : ℕ) (h : N + 1 ≤ n) :
    1 / ((n : ℝ) + 1)
      ≤ 1 / ((N : ℝ) + 1) := by
  gcongr
  guard_target = N ≤ n
  omega`,
        },
        {
          id: 'u10l1-06',
          type: 'order',
          prompt: 'Put the proof that `1 / (n + 1) → 0` in order. Archimedes has already produced `N` with `hN : 1 / (↑N + 1) < ε`.',
          given: `example (a : ℕ → ℝ)
    (ha : ∀ n, a n = 1 / (n + 1)) :
    ConvergesTo a 0 := by
  intro ε hε
  obtain ⟨N, hN⟩ :=
    exists_nat_one_div_lt hε`,
          lines: [
            '  use N',
            '  intro n hn',
            '  rw [ha n, sub_zero]',
            '  rw [abs_of_nonneg (by positivity)]',
            '  exact lt_of_le_of_lt (by gcongr) hN',
          ],
          distractors: ['  use 1 / ε', '  exact hN'],
          explain: 'The witness is Archimedes\' `N`: the paper\'s `1/ε` is real, not natural. `rw [ha n]` goes first: on `|a n - 0|`, `positivity` cannot prove `0 ≤ a n - 0`, as it knows nothing about `a`. Then `abs_of_nonneg` removes the bars and `gcongr` turns `hn` into `1 / (↑n + 1) ≤ 1 / (↑N + 1)`. `hN` alone is about `N`.',
          lean: `def ConvergesTo (a : ℕ → ℝ) (l : ℝ) :
    Prop :=
  ∀ ε > 0, ∃ N, ∀ n ≥ N,
    |a n - l| < ε

example (a : ℕ → ℝ)
    (ha : ∀ n, a n = 1 / (n + 1)) :
    ConvergesTo a 0 := by
  intro ε hε
  obtain ⟨N, hN⟩ :=
    exists_nat_one_div_lt hε
  fail_if_success use 1 / ε
  use N
  intro n hn
  -- the bars cannot go first: 0 ≤ a n - 0 is unknown
  fail_if_success rw [abs_of_nonneg (by positivity)]
  rw [ha n, sub_zero]
  rw [abs_of_nonneg (by positivity)]
  fail_if_success exact hN
  exact lt_of_le_of_lt (by gcongr) hN`,
        },
        {
          id: 'u10l1-07',
          type: 'choice',
          prompt: 'Bounded times null: `ha : ∀ n, |a n| ≤ M`, `hM : 0 < M`, `hb : ConvergesTo b 0`, `hε : ε > 0`. To get `|a n| * |b n| ≤ M * |b n| < ε`, what do you ask `hb` for?',
          options: [
            '`hb (ε / M) (by positivity)`',
            '`hb ε hε`',
            '`hb (ε * M) (by positivity)`',
            '`hb (M / ε) (by positivity)`',
          ],
          answer: 0,
          explain: 'Then `M * |b n| < M * (ε / M) = ε`: divide by the bound in advance and it cancels at the end. Asking for `ε` only yields `M * ε`. `positivity` proves `0 < ε / M` because it uses `hε` and `hM` from the context.',
          lean: `def ConvergesTo (a : ℕ → ℝ) (l : ℝ) :
    Prop :=
  ∀ ε > 0, ∃ N, ∀ n ≥ N,
    |a n - l| < ε

example (a b : ℕ → ℝ) (M : ℝ)
    (hM : 0 < M)
    (ha : ∀ n, |a n| ≤ M)
    (hb : ConvergesTo b 0) :
    ConvergesTo (fun n ↦ a n * b n) 0 := by
  intro ε hε
  obtain ⟨N, hN⟩ := hb (ε / M) (by positivity)
  use N
  intro n hn
  have h1 := hN n hn
  -- rewrite with exactly these lemmas,
  -- in h1 and in the goal (⊢)
  simp only [sub_zero, abs_mul] at h1 ⊢
  calc |a n| * |b n|
      ≤ M * |b n| := by gcongr; apply ha
      -- ; runs the next tactic
    _ < M * (ε / M) := by gcongr
    _ = ε := by field_simp
      -- field_simp clears the denominator M,
      -- using hM`,
        },
        {
          id: 'u10l1-08',
          type: 'learn',
          title: 'Infinity, and saying no',
          text: `Tending to infinity gets its own definition: every bound \`M\` is eventually exceeded.

To show that a sequence does **not** do something, negate the definition. \`push Not\` does not look inside a name you defined, so first \`unfold TendsToInf at h\`, which replaces the name by its definition. Then \`push Not at h\` flips each quantifier, keeps \`n ≥ N\`, and turns \`¬M < a n\` into \`a n ≤ M\`. The state after it:`,
          code: `def TendsToInf (a : ℕ → ℝ) : Prop :=
  ∀ M, ∃ N, ∀ n ≥ N, M < a n

example (a : ℕ → ℝ)
    (h : ¬TendsToInf a) :
    ∃ M, ∀ N : ℕ, ∃ n ≥ N,
      a n ≤ M := by
  unfold TendsToInf at h
  push Not at h
  exact h`,
          goal: `a : ℕ → ℝ
h : ∃ M, ∀ (N : ℕ), ∃ n ≥ N, a n ≤ M
⊢ ∃ M, ∀ (N : ℕ), ∃ n ≥ N, a n ≤ M`,
          lean: `def TendsToInf (a : ℕ → ℝ) : Prop :=
  ∀ M, ∃ N, ∀ n ≥ N, M < a n

example (a : ℕ → ℝ)
    (h : ¬TendsToInf a) :
    ∃ M, ∀ N : ℕ, ∃ n ≥ N,
      a n ≤ M := by
  fail_if_success push Not at h
  unfold TendsToInf at h
  push Not at h
  exact h`,
        },
        {
          id: 'u10l1-09',
          type: 'choice',
          prompt: 'Now `h : ¬ConvergesTo a l`. What is `h` after `unfold ConvergesTo at h` and `push Not at h`?',
          options: [
            '`∃ ε > 0, ∀ (N : ℕ), ∃ n ≥ N, ε ≤ |a n - l|`',
            '`∀ ε > 0, ∃ N, ∀ n ≥ N, ε ≤ |a n - l|`',
            '`∃ ε > 0, ∀ (N : ℕ), ∃ n < N, ε ≤ |a n - l|`',
            '`∃ ε ≤ 0, ∀ (N : ℕ), ∃ n ≥ N, ε ≤ |a n - l|`',
          ],
          answer: 0,
          explain: 'Some `ε` such that, past every `N`, some term is still at least `ε` away from `l`. Each quantifier flips but keeps its condition, so `ε > 0` and `n ≥ N` survive, and `¬(x < ε)` becomes `ε ≤ x`. Negating a condition instead is the classic slip.',
          lean: `def ConvergesTo (a : ℕ → ℝ) (l : ℝ) :
    Prop :=
  ∀ ε > 0, ∃ N, ∀ n ≥ N,
    |a n - l| < ε

example (a : ℕ → ℝ) (l : ℝ)
    (h : ¬ConvergesTo a l) :
    ∃ ε > 0, ∀ N : ℕ, ∃ n ≥ N,
      ε ≤ |a n - l| := by
  unfold ConvergesTo at h
  push Not at h
  exact h`,
        },
        {
          id: 'u10l1-10',
          type: 'blank',
          prompt: 'A sequence that tends to ∞ is unbounded. With `h1 : M < a N` in hand, which lemma gives `linarith` the missing link?',
          code: `theorem unbdd (a : ℕ → ℝ)
    (h : TendsToInf a) :
    ∀ M, ∃ n, M < |a n| := by
  intro M
  obtain ⟨N, hN⟩ := h M
  use N
  have h1 := hN N (le_refl N)
  have h2 := ___ (a N)
  linarith`,
          bank: ['le_abs_self', 'abs_nonneg', 'neg_abs_le', 'abs_pos'],
          answer: ['le_abs_self'],
          explain: '`le_abs_self (a N) : a N ≤ |a N|`; the name reads as the statement: `le`, `abs`, `self`. With `M < a N` it gives `M < |a N|`. `abs_nonneg` only says `0 ≤ |a N|`, `neg_abs_le` bounds `a N` from below, and `abs_pos` is an `↔`, not a function.',
          lean: `def TendsToInf (a : ℕ → ℝ) : Prop :=
  ∀ M, ∃ N, ∀ n ≥ N, M < a n

theorem unbdd (a : ℕ → ℝ)
    (h : TendsToInf a) :
    ∀ M, ∃ n, M < |a n| := by
  intro M
  obtain ⟨N, hN⟩ := h M
  use N
  have h1 := hN N (le_refl N)
  fail_if_success
    (have h2 := abs_nonneg (a N); linarith)
  fail_if_success
    (have h2 := neg_abs_le (a N); linarith)
  have h2 := le_abs_self (a N)
  linarith`,
        },
        {
          id: 'u10l1-11',
          type: 'choice',
          prompt: 'Mathlib\'s `dist` on `ℝ × ℝ` is the max metric: `Prod.dist_eq` says `dist x y = max (dist x.1 y.1) (dist x.2 y.2)`. What is `dist ((0, 0) : ℝ × ℝ) (3, 4)`?',
          options: ['`4`', '`5`', '`7`', '`3`'],
          answer: 0,
          explain: 'It is `max (dist 0 3) (dist 0 4) = max 3 4 = 4`. The Euclidean `5` is the `dist` of `EuclideanSpace ℝ (Fin 2)`, and `7` is the taxicab distance. The three metrics are equivalent, so they have the same convergent sequences. `3` is the smaller gap, which is not a metric at all.',
          lean: `example : dist ((0, 0) : ℝ × ℝ) (3, 4) = 4 := by
  rw [Prod.dist_eq, Real.dist_eq, Real.dist_eq]
  norm_num

#check @Prod.dist_eq

-- the Euclidean distance is 5:
example : dist (!₂[0, 0] : EuclideanSpace ℝ (Fin 2))
    !₂[3, 4] = 5 := by
  rw [EuclideanSpace.dist_eq]
  simp [Fin.sum_univ_two, Real.dist_eq]
  rw [show (3 : ℝ) ^ 2 + 4 ^ 2 = 5 ^ 2 by norm_num]
  exact Real.sqrt_sq (by norm_num)`,
        },
        {
          id: 'u10l1-12',
          type: 'type',
          prompt: 'The Mandelbrot recursion, with an integer `c` so that `#eval` computes exactly. What does `#eval z 1 4` print?',
          code: `def z (c : ℤ) : ℕ → ℤ
  | 0 => c
  | n + 1 => z c n ^ 2 + c

#eval z 1 4`,
          answer: '677',
          placeholder: 'a number',
          explain: 'The index starts at `0`: `z 1 0 = 1`, then `2`, `5`, `26`, `677`, so `z 1 4` is the fifth term. The orbit of `1` is unbounded, so `1` is not in the Mandelbrot set, while `z (-1)` cycles `-1, 0, -1, 0, …` and stays bounded.',
          lean: `def z (c : ℤ) : ℕ → ℤ
  | 0 => c
  | n + 1 => z c n ^ 2 + c

#eval z 1 4  -- 677
#guard z 1 4 = 677
#eval (List.range 5).map (z 1)
-- [1, 2, 5, 26, 677]
#guard (List.range 5).map (z 1) = [1, 2, 5, 26, 677]
#eval (List.range 6).map (z (-1))
-- [-1, 0, -1, 0, -1, 0]
#guard (List.range 6).map (z (-1)) = [-1, 0, -1, 0, -1, 0]`,
        },
      ],
    },
    // ------------------------------------------------------------------
    {
      id: 'u10l2',
      title: 'Algebra of limits',
      items: [
        {
          id: 'u10l2-01',
          type: 'learn',
          title: 'Limits in Mathlib',
          text: `Mathlib writes \`a n → l\` as \`Tendsto a atTop (𝓝 l)\`: as \`n\` runs off to \`atTop\`, \`a n\` eventually lies in every neighbourhood of \`l\` (\`𝓝 l\`). It needs \`open Filter Topology\`.

The algebra of limits works by dot notation: \`ha.add hb\`, \`ha.mul hb\`, \`ha.const_mul c\` (for \`c * a n\`), \`ha.mul_const c\` (for \`a n * c\`); \`tendsto_const_nhds\` covers a constant sequence.

The limit comes out as built, say \`𝓝 (2 * 0)\`, which \`exact\` will not accept for \`𝓝 0\`. \`simpa using h\` simplifies the goal and \`h\` alike, then closes it with \`h\`.`,
          code: `open Filter Topology

example (a b : ℕ → ℝ) (l m : ℝ)
    (ha : Tendsto a atTop (𝓝 l))
    (hb : Tendsto b atTop (𝓝 m)) :
    Tendsto (fun n ↦ a n + b n)
      atTop (𝓝 (l + m)) :=
  ha.add hb`,
          lean: `open Filter Topology

example (a b : ℕ → ℝ) (l m : ℝ)
    (ha : Tendsto a atTop (𝓝 l))
    (hb : Tendsto b atTop (𝓝 m)) :
    Tendsto (fun n ↦ a n + b n)
      atTop (𝓝 (l + m)) :=
  ha.add hb

example (c : ℝ) :
    Tendsto (fun _ : ℕ ↦ c) atTop (𝓝 c) :=
  tendsto_const_nhds`,
        },
        {
          id: 'u10l2-02',
          type: 'match',
          prompt: 'From `ha : Tendsto a atTop (𝓝 l)` and `hb : Tendsto b atTop (𝓝 m)`, match each term with what it proves.',
          pairs: [
            ['`ha.add hb`', '`a n + b n` tends to `l + m`'],
            ['`ha.mul hb`', '`a n * b n` tends to `l * m`'],
            ['`ha.const_mul c`', '`c * a n` tends to `c * l`'],
            ['`ha.mul_const c`', '`a n * c` tends to `l * c`'],
            ['`tendsto_const_nhds`', '`fun _ ↦ c` tends to `c`'],
          ],
          explain: 'Each rule is named after the operation, and `const_mul` versus `mul_const` says which side the constant sits on: `c * a n` or `a n * c`. The limit is built in the same shape as the sequence.',
          lean: `open Filter Topology

variable (a b : ℕ → ℝ) (l m c : ℝ)
    (ha : Tendsto a atTop (𝓝 l))
    (hb : Tendsto b atTop (𝓝 m))

example : Tendsto (fun n ↦ a n + b n)
    atTop (𝓝 (l + m)) := ha.add hb
example : Tendsto (fun n ↦ a n * b n)
    atTop (𝓝 (l * m)) := ha.mul hb
example : Tendsto (fun n ↦ c * a n)
    atTop (𝓝 (c * l)) := ha.const_mul c
example : Tendsto (fun n ↦ a n * c)
    atTop (𝓝 (l * c)) := ha.mul_const c
example : Tendsto (fun _ : ℕ ↦ c)
    atTop (𝓝 c) := tendsto_const_nhds`,
        },
        {
          id: 'u10l2-03',
          type: 'choice',
          prompt: 'With `ha` (for `a n → l`), `hb` (for `b n → m`) and a constant `c : ℝ`, which term proves this limit?',
          code: `Tendsto (fun n ↦ c * a n + b n)
  atTop (𝓝 (c * l + m))`,
          options: [
            '`(ha.const_mul c).add hb`',
            '`(ha.mul_const c).add hb`',
            '`(ha.add hb).const_mul c`',
            '`ha.add (hb.const_mul c)`',
          ],
          answer: 0,
          explain: 'Build the sequence from the inside out: `ha.const_mul c` gives `c * a n → c * l`, then `.add hb` adds `b`. `mul_const` puts the `c` on the right, and the others build `c * (a n + b n)` and `a n + c * b n`. `exact` checks the shape, and does not know that `*` commutes.',
          lean: `open Filter Topology

example (a b : ℕ → ℝ) (l m c : ℝ)
    (ha : Tendsto a atTop (𝓝 l))
    (hb : Tendsto b atTop (𝓝 m)) :
    Tendsto (fun n ↦ c * a n + b n)
      atTop (𝓝 (c * l + m)) := by
  fail_if_success exact (ha.mul_const c).add hb
  fail_if_success exact (ha.add hb).const_mul c
  fail_if_success exact ha.add (hb.const_mul c)
  exact (ha.const_mul c).add hb`,
        },
        {
          id: 'u10l2-04',
          type: 'blank',
          prompt: '`hu.const_mul 2` says that `2 * u n` tends to `2 * 0`, but the goal says `0`. Pick the tactic that finishes the proof.',
          code: `example (u : ℕ → ℝ)
    (hu : Tendsto u atTop (𝓝 0)) :
    Tendsto (fun n ↦ 2 * u n)
      atTop (𝓝 0) := by
  ___ hu.const_mul 2`,
          bank: ['simpa using', 'exact', 'apply', 'refine'],
          answer: ['simpa using'],
          explain: '`exact`, `apply` and `refine` need the term\'s type to match the goal up to unfolding definitions, and no unfolding turns `2 * 0` into `0` for reals. `simpa using` first simplifies both sides (`mul_zero` makes `2 * 0` into `0`), and then they match.',
          lean: `open Filter Topology

example (u : ℕ → ℝ)
    (hu : Tendsto u atTop (𝓝 0)) :
    Tendsto (fun n ↦ 2 * u n)
      atTop (𝓝 0) := by
  fail_if_success exact hu.const_mul 2
  fail_if_success apply hu.const_mul 2
  fail_if_success refine hu.const_mul 2
  simpa using hu.const_mul 2`,
        },
        {
          id: 'u10l2-05',
          type: 'choice',
          prompt: 'The quotient rule is `ha.div hb`, giving `a n / b n → l / m`. Besides `ha` and `hb`, what does it ask for?',
          options: ['`m ≠ 0`', '`∀ n, b n ≠ 0`', '`m ≠ 0` and `∀ n, b n ≠ 0`', 'nothing else'],
          answer: 0,
          explain: 'Only the limit must be nonzero. In Mathlib `x / 0 = 0`, so `a n / b n` is defined for every `n` and a few zero terms do no harm. Without `m ≠ 0` the rule would be false: `1 / (1 / (n + 1)) = n + 1` does not tend to `1 / 0 = 0`.',
          lean: `open Filter Topology

example (a b : ℕ → ℝ) (l m : ℝ)
    (ha : Tendsto a atTop (𝓝 l))
    (hb : Tendsto b atTop (𝓝 m))
    (hm : m ≠ 0) :
    Tendsto (fun n ↦ a n / b n)
      atTop (𝓝 (l / m)) :=
  ha.div hb hm

-- why m ≠ 0 is needed
example : ¬ Tendsto (fun n : ℕ ↦
    (1 : ℝ) / (1 / ((n : ℝ) + 1)))
    atTop (𝓝 ((1 : ℝ) / 0)) := by
  intro h
  have h1 : Tendsto (fun n : ℕ ↦
      (n : ℝ) + 1) atTop (𝓝 0) := by
    simpa using h
  have h2 : Tendsto (fun n : ℕ ↦
      (n : ℝ) + 1) atTop atTop :=
    tendsto_atTop_add_const_right _ 1
      tendsto_natCast_atTop_atTop
  exact not_tendsto_nhds_of_tendsto_atTop h2 0 h1`,
        },
        {
          id: 'u10l2-06',
          type: 'learn',
          title: 'Sandwiches',
          text: `Sandwiching to \`0\` is \`squeeze_zero\`. It wants \`0 ≤ f n\` and \`f n ≤ g n\` for **every** \`n\`, not just eventually, and \`g n → 0\`; then \`f n → 0\`.

Two bounding sequences come ready-made. \`tendsto_one_div_add_atTop_nhds_zero_nat\` says \`1 / (n + 1) → 0\`, and \`tendsto_pow_atTop_nhds_zero_of_lt_one\` turns \`0 ≤ r\` and \`r < 1\` into \`r ^ n → 0\`. For instance, (n!)² / (2n)! ≤ (1/2)ⁿ for every \`n\`, including \`n = 0\`, so (n!)² / (2n)! tends to \`0\`.`,
          code: `squeeze_zero :
    (∀ n, 0 ≤ f n) →
    (∀ n, f n ≤ g n) →
    Tendsto g atTop (𝓝 0) →
    Tendsto f atTop (𝓝 0)`,
          lean: `open Filter Topology

example (f : ℕ → ℝ)
    (h0 : ∀ n, 0 ≤ f n)
    (hf : ∀ n, f n ≤ (1 / 2) ^ n) :
    Tendsto f atTop (𝓝 0) :=
  squeeze_zero h0 hf
    (tendsto_pow_atTop_nhds_zero_of_lt_one
      (by norm_num) (by norm_num))

example : Tendsto (fun n : ℕ ↦
    1 / ((n : ℝ) + 1)) atTop (𝓝 0) :=
  tendsto_one_div_add_atTop_nhds_zero_nat

-- (n!)^2 / (2n)! for n = 0, …, 5:
#eval (List.range 6).map fun n =>
  (Nat.factorial n : ℚ) ^ 2 / Nat.factorial (2 * n)
-- [1, 1 / 2, 1 / 6, 1 / 20, 1 / 70, 1 / 252]
#guard (List.range 30).all fun n =>
  (Nat.factorial n : ℚ) ^ 2 / Nat.factorial (2 * n)
    ≤ (1 / 2) ^ n`,
        },
        {
          id: 'u10l2-07',
          type: 'choice',
          prompt: 'On paper, 0 ≤ f n ≤ 1/n for f n = (n + 1)/(n² + n + 1). In Lean, with `n : ℕ` and `g n = 1 / n`, the hypothesis `∀ n, f n ≤ g n` of `squeeze_zero` is false. Why?',
          options: [
            'At `n = 0` it reads `1 ≤ 1 / 0`, i.e. `1 ≤ 0`',
            '`1 / n` does not tend to `0` in Lean',
            '`squeeze_zero` needs strict inequalities',
            '`f n` is negative at `n = 0`',
          ],
          answer: 0,
          explain: '`squeeze_zero` wants the bound for **every** `n`, and `n : ℕ` starts at `0`, where `f 0 = 1` but `1 / 0 = 0`. Paper proofs quietly start at `n = 1`. A bound that holds from `n = 0`, such as `2 * (1 / (n + 1))`, fixes it.',
          lean: `open Filter Topology

example : ¬ ∀ n : ℕ,
    ((n : ℝ) + 1) / (n ^ 2 + n + 1)
      ≤ 1 / n := by
  intro h
  have h0 := h 0
  norm_num at h0

-- 1 / n does tend to 0
example : Tendsto (fun n : ℕ ↦ 1 / (n : ℝ))
    atTop (𝓝 0) :=
  tendsto_one_div_atTop_nhds_zero_nat

-- the bound 2 * (1 / (n + 1)) holds for every n
example (n : ℕ) :
    ((n : ℝ) + 1) / (n ^ 2 + n + 1)
      ≤ 2 * (1 / ((n : ℝ) + 1)) := by
  rw [div_le_iff₀ (by positivity)]
  field_simp
  nlinarith`,
        },
        {
          id: 'u10l2-08',
          type: 'blank',
          prompt: 'Sandwich `f` under `2 * (1 / (n + 1))`, a bound that holds from `n = 0`. Here `h1` is Mathlib\'s `tendsto_one_div_add_atTop_nhds_zero_nat`. Which lemma goes in the gap?',
          code: `example (f : ℕ → ℝ)
    (h0 : ∀ n, 0 ≤ f n)
    (hf : ∀ n : ℕ,
      f n ≤ 2 * (1 / ((n : ℝ) + 1)))
    (h1 : Tendsto (fun n : ℕ ↦
      1 / ((n : ℝ) + 1)) atTop (𝓝 0)) :
    Tendsto f atTop (𝓝 0) := by
  apply ___ h0 hf
  simpa using h1.const_mul 2`,
          bank: ['squeeze_zero', 'tendsto_const_nhds', 'Metric.tendsto_atTop', 'exists_nat_one_div_lt'],
          answer: ['squeeze_zero'],
          explain: 'After `apply squeeze_zero h0 hf` only `2 * (1 / (n + 1)) → 0` is left, and `simpa using h1.const_mul 2` gives it. `tendsto_const_nhds` is for constant sequences and takes no hypotheses, `Metric.tendsto_atTop` is an `↔`, and `exists_nat_one_div_lt` is Archimedes, not a limit.',
          lean: `open Filter Topology

example (f : ℕ → ℝ)
    (h0 : ∀ n, 0 ≤ f n)
    (hf : ∀ n : ℕ,
      f n ≤ 2 * (1 / ((n : ℝ) + 1)))
    (h1 : Tendsto (fun n : ℕ ↦
      1 / ((n : ℝ) + 1)) atTop (𝓝 0)) :
    Tendsto f atTop (𝓝 0) := by
  fail_if_success apply tendsto_const_nhds h0 hf
  fail_if_success apply Metric.tendsto_atTop h0 hf
  fail_if_success apply exists_nat_one_div_lt h0 hf
  apply squeeze_zero h0 hf
  fail_if_success simpa using h1.mul_const 2
  simpa using h1.const_mul 2

-- h1 is the library lemma
example : Tendsto (fun n : ℕ ↦
    1 / ((n : ℝ) + 1)) atTop (𝓝 0) :=
  tendsto_one_div_add_atTop_nhds_zero_nat`,
        },
        {
          id: 'u10l2-09',
          type: 'learn',
          title: 'Monotone limits',
          text: `\`Monotone a\` says \`m ≤ n → a m ≤ a n\`, and \`Antitone a\` says \`m ≤ n → a n ≤ a m\`. \`⨆ n, a n\` is the supremum of the values, \`sSup (Set.range a)\`, and \`⨅ n, a n\` their infimum.

Monotone convergence comes as twins: \`tendsto_atTop_ciSup\` (monotone, bounded above) and \`tendsto_atTop_ciInf\` (antitone, bounded below). The √3 recursion \`a (n + 1) = (a n ^ 2 + 3) / (2 * a n)\` runs 1, 2, 7/4, 97/56, … from \`a 0 = 1\`: it rises once, so use its tail \`fun n ↦ a (n + 1)\`. Limits are unique: \`tendsto_nhds_unique\` turns two limits into an equation.`,
          code: `tendsto_atTop_ciInf :
    Antitone a →
    BddBelow (Set.range a) →
    Tendsto a atTop (𝓝 (⨅ n, a n))
tendsto_nhds_unique :
    Tendsto a atTop (𝓝 L) →
    Tendsto a atTop (𝓝 M) → L = M`,
          lean: `open Filter Topology

example (a : ℕ → ℝ) (h : Antitone a)
    (hb : BddBelow (Set.range a)) :
    Tendsto a atTop (𝓝 (⨅ n, a n)) :=
  tendsto_atTop_ciInf h hb

example (a : ℕ → ℝ) (h : Monotone a)
    (hb : BddAbove (Set.range a)) :
    Tendsto a atTop (𝓝 (⨆ n, a n)) :=
  tendsto_atTop_ciSup h hb

example (a : ℕ → ℝ) (L M : ℝ)
    (h1 : Tendsto a atTop (𝓝 L))
    (h2 : Tendsto a atTop (𝓝 M)) :
    L = M :=
  tendsto_nhds_unique h1 h2

-- the √3 recursion from a 0 = 1, on ℚ
def ar : ℕ → ℚ
  | 0 => 1
  | n + 1 => (ar n ^ 2 + 3) / (2 * ar n)
#eval (List.range 4).map ar
-- [1, 2, 7 / 4, 97 / 56]
#guard (List.range 4).map ar = [1, 2, 7 / 4, 97 / 56]

-- so it can rise at its first step
example (a : ℕ → ℝ) (h0 : a 0 = 1)
    (hrec : ∀ n, a (n + 1) =
      (a n ^ 2 + 3) / (2 * a n)) :
    ¬ Antitone a := by
  intro h
  have h1 := h (Nat.zero_le 1)
  rw [hrec 0, h0] at h1
  norm_num at h1

-- the range, and ⨆ as the sup of the range
example (a : ℕ → ℝ) :
    Set.range a = {a n | n} := rfl
example (a : ℕ → ℝ) :
    ⨆ n, a n = sSup (Set.range a) := rfl`,
        },
        {
          id: 'u10l2-10',
          type: 'choice',
          prompt: 'On paper you check `a (n + 1) ≤ a n`, but `Antitone a` compares every pair `m ≤ n`. From `h : ∀ n, a (n + 1) ≤ a n`, which term proves `Antitone a`?',
          options: ['`antitone_nat_of_succ_le h`', '`monotone_nat_of_le_succ h`', '`antitone_nat_of_le_succ h`', '`h`'],
          answer: 0,
          explain: 'Read the name: `antitone`, for `nat`-indexed sequences, `of` the hypothesis `succ_le`, that is `a (n + 1) ≤ a n`; Mathlib does the induction. `monotone_nat_of_le_succ` is the increasing twin, `antitone_nat_of_le_succ` does not exist, and `h` only compares neighbours.',
          lean: `example (a : ℕ → ℝ)
    (h : ∀ n, a (n + 1) ≤ a n) :
    Antitone a := by
  fail_if_success exact monotone_nat_of_le_succ h
  fail_if_success exact antitone_nat_of_le_succ h
  fail_if_success exact h
  exact antitone_nat_of_succ_le h

example (a : ℕ → ℝ)
    (h : ∀ n, a n ≤ a (n + 1)) :
    Monotone a :=
  monotone_nat_of_le_succ h`,
        },
        {
          id: 'u10l2-11',
          type: 'blank',
          prompt: 'The tail `b n = a (n + 1)` of the √3 recursion falls from term to term (`h`) and is bounded below (`hb`). Which lemma gives its limit?',
          code: `example (b : ℕ → ℝ)
    (h : ∀ n, b (n + 1) ≤ b n)
    (hb : BddBelow (Set.range b)) :
    Tendsto b atTop (𝓝 (⨅ n, b n)) :=
  ___ (antitone_nat_of_succ_le h) hb`,
          bank: ['tendsto_atTop_ciInf', 'tendsto_atTop_ciSup', 'tendsto_nhds_unique', 'squeeze_zero'],
          answer: ['tendsto_atTop_ciInf'],
          explain: 'Monotone convergence, falling version: `antitone_nat_of_succ_le h` turns the neighbour test into `Antitone b`, and `tendsto_atTop_ciInf` gives the limit `⨅ n, b n`. `ciSup` is the rising twin and needs `BddAbove`: `⨆` of an unbounded sequence is the junk `0`. `tendsto_nhds_unique` compares two limits.',
          lean: `open Filter Topology

example (b : ℕ → ℝ)
    (h : ∀ n, b (n + 1) ≤ b n)
    (hb : BddBelow (Set.range b)) :
    Tendsto b atTop (𝓝 (⨅ n, b n)) :=
  tendsto_atTop_ciInf (antitone_nat_of_succ_le h) hb

example (b : ℕ → ℝ)
    (h : ∀ n, b (n + 1) ≤ b n)
    (hb : BddBelow (Set.range b)) :
    Tendsto b atTop (𝓝 (⨅ n, b n)) := by
  have ha := antitone_nat_of_succ_le h
  fail_if_success exact tendsto_atTop_ciSup ha hb
  fail_if_success exact tendsto_nhds_unique ha hb
  fail_if_success exact squeeze_zero ha hb
  exact tendsto_atTop_ciInf ha hb

-- ⨆ of an unbounded sequence is the junk 0
example : ⨆ n : ℕ, (n : ℝ) = 0 := by
  apply Real.iSup_of_not_bddAbove
  rintro ⟨M, hM⟩
  obtain ⟨n, hn⟩ := exists_nat_gt M
  have := hM ⟨n, rfl⟩
  linarith`,
        },
        {
          id: 'u10l2-12',
          type: 'order',
          prompt: 'In the √3 recursion `a (n + 1) = (a n ^ 2 + 3) / (2 * a n)` with `a 0 > 0`, each new term is at least `√3`. `le_div_iff₀` clears the denominator; `norm_num` proves `√3 ^ 2 = 3`. Order the proof.',
          given: `example (x : ℝ) (hx : 0 < x) :
    √3 ≤ (x ^ 2 + 3) / (2 * x) := by`,
          lines: [
            '  have h3 : √3 ^ 2 = 3 := by norm_num',
            '  rw [le_div_iff₀ (by positivity)]',
            '  nlinarith [sq_nonneg (x - √3)]',
          ],
          distractors: [
            '  rw [div_le_iff₀ (by positivity)]',
            '  rw [le_div_iff (by positivity)]',
            '  nlinarith [sq_nonneg (x + √3)]',
          ],
          alt: [['  rw [le_div_iff₀ (by positivity)]', '  have h3 : √3 ^ 2 = 3 := by norm_num', '  nlinarith [sq_nonneg (x - √3)]']],
          explain: 'The `rw` turns the goal into `√3 * (2 * x) ≤ x ^ 2 + 3`; `div_le_iff₀` is for a fraction on the left, and `le_div_iff` without `₀` no longer exists. Then `(x - √3) ^ 2 ≥ 0` expands to exactly this, once `nlinarith` knows `√3 ^ 2 = 3`.',
          lean: `example (x : ℝ) (hx : 0 < x) :
    √3 ≤ (x ^ 2 + 3) / (2 * x) := by
  have h3 : √3 ^ 2 = 3 := by norm_num
  -- the two wrong rewrites fail
  have h2x : 0 < 2 * x := by positivity
  fail_if_success rw [div_le_iff₀ h2x]
  fail_if_success rw [le_div_iff h2x]
  -- nlinarith cannot go before the rw
  fail_if_success nlinarith [sq_nonneg (x - √3)]
  fail_if_success nlinarith [sq_nonneg (x + √3)]
  rw [le_div_iff₀ (by positivity)]
  fail_if_success nlinarith [sq_nonneg (x + √3)]
  nlinarith [sq_nonneg (x - √3)]

-- the alt order: rw first, then have
example (x : ℝ) (hx : 0 < x) :
    √3 ≤ (x ^ 2 + 3) / (2 * x) := by
  rw [le_div_iff₀ (by positivity)]
  -- nlinarith needs √3 ^ 2 = 3
  fail_if_success nlinarith [sq_nonneg (x - √3)]
  have h3 : √3 ^ 2 = 3 := by norm_num
  nlinarith [sq_nonneg (x - √3)]

-- by hand: Real.sq_sqrt needs 0 ≤ 3
example : √3 ^ 2 = 3 :=
  Real.sq_sqrt (by norm_num)`,
        },
        {
          id: 'u10l2-13',
          type: 'type',
          prompt: 'Last step of the √3 recursion: `b n = a (n + 1)` tends to `L`, and by the algebra of limits also to `(L ^ 2 + 3) / (2 * L)`. Type the lemma that fills the gap.',
          code: `example (b : ℕ → ℝ) (L : ℝ)
    (h1 : Tendsto b atTop (𝓝 L))
    (h2 : Tendsto b atTop
      (𝓝 ((L ^ 2 + 3) / (2 * L)))) :
    L = (L ^ 2 + 3) / (2 * L) :=
  ___ h1 h2`,
          answer: 'tendsto_nhds_unique',
          placeholder: 'lemma name',
          explain: 'A sequence of reals has at most one limit, so the two are equal. Every `a (n + 1) ≥ √3`, so `L ≥ √3 > 0`; that is also why `h2` holds, as the quotient rule needs `2 * L ≠ 0`. Clearing the denominator then gives `L ^ 2 = 3`, and `L > 0` rules out `-√3`: `L = √3`.',
          lean: `open Filter Topology

example (b : ℕ → ℝ) (L : ℝ)
    (h1 : Tendsto b atTop (𝓝 L))
    (h2 : Tendsto b atTop
      (𝓝 ((L ^ 2 + 3) / (2 * L)))) :
    L = (L ^ 2 + 3) / (2 * L) :=
  tendsto_nhds_unique h1 h2

-- where h1 and h2 come from
example (a : ℕ → ℝ) (L : ℝ) (hL : L ≠ 0)
    (hrec : ∀ n, a (n + 1) =
      (a n ^ 2 + 3) / (2 * a n))
    (ha : Tendsto a atTop (𝓝 L)) :
    L = (L ^ 2 + 3) / (2 * L) := by
  have h1 : Tendsto (fun n ↦ a (n + 1))
      atTop (𝓝 L) :=
    ha.comp (tendsto_add_atTop_nat 1)
  have h2 : Tendsto (fun n ↦ a (n + 1))
      atTop (𝓝 ((L ^ 2 + 3) / (2 * L))) := by
    simp only [hrec]
    exact ((ha.pow 2).add tendsto_const_nhds).div
      (ha.const_mul 2) (by simpa using hL)
  exact tendsto_nhds_unique h1 h2

-- and then L = √3
example (L : ℝ) (hL : 0 < L)
    (h : L = (L ^ 2 + 3) / (2 * L)) :
    L = √3 := by
  field_simp at h
  have h2 : L ^ 2 = 3 := by nlinarith
  rw [← h2, Real.sqrt_sq hL.le]`,
        },
      ],
    },
    // ------------------------------------------------------------------
    {
      id: 'u10l3',
      title: 'Cauchy and subsequences',
      items: [
        {
          id: 'u10l3-01',
          type: 'learn',
          title: 'Partial sums in Lean',
          text: `Mathlib writes a finite sum as \`∑ i ∈ Finset.range k, f i\`. Here \`Finset.range k\` is \`{0, 1, …, k - 1}\`, so the sum has \`k\` terms and starts at \`i = 0\`. Over \`ℚ\` the arithmetic is exact and computable, so \`#eval\` prints the value; over \`ℝ\` it cannot.

The Madhava–Leibniz series \`1 - 1/3 + 1/5 - ⋯\` sums to \`π / 4\`, and Mathlib knows it as \`Real.tendsto_sum_pi_div_four\`. As before, \`open Filter Topology\` goes at the top.`,
          code: `#eval ∑ i ∈ Finset.range 2,
    (-1 : ℚ) ^ i / (2 * i + 1)
-- 2 / 3

open Filter Topology

example : Tendsto (fun k : ℕ ↦
    ∑ i ∈ Finset.range k,
      (-1 : ℝ) ^ i / (2 * i + 1))
    atTop (𝓝 (Real.pi / 4)) :=
  Real.tendsto_sum_pi_div_four`,
          lean: `#eval ∑ i ∈ Finset.range 2,
    (-1 : ℚ) ^ i / (2 * i + 1)
-- 2 / 3
#guard ∑ i ∈ Finset.range 2,
    (-1 : ℚ) ^ i / (2 * i + 1) = 2 / 3

open Filter Topology

example : Tendsto (fun k : ℕ ↦
    ∑ i ∈ Finset.range k,
      (-1 : ℝ) ^ i / (2 * i + 1))
    atTop (𝓝 (Real.pi / 4)) :=
  Real.tendsto_sum_pi_div_four`,
        },
        {
          id: 'u10l3-02',
          type: 'choice',
          prompt: 'What does this print?',
          code: `#eval ∑ i ∈ Finset.range 3,
    (-1 : ℚ) ^ i / (2 * i + 1)`,
          options: ['`13 / 15`', '`2 / 3`', '`76 / 105`', '`23 / 15`'],
          answer: 0,
          explain: '`Finset.range 3` is `{0, 1, 2}`, so three terms: `1 - 1/3 + 1/5 = 13/15`. Four terms give `76/105`, and dropping the signs gives `23/15`. The partial sums alternate around the limit, so `2/3 < π / 4 < 13/15`.',
          lean: `#eval ∑ i ∈ Finset.range 3,
    (-1 : ℚ) ^ i / (2 * i + 1)
-- 13 / 15
#guard ∑ i ∈ Finset.range 3,
    (-1 : ℚ) ^ i / (2 * i + 1) = 13 / 15
#guard ∑ i ∈ Finset.range 4,
    (-1 : ℚ) ^ i / (2 * i + 1) = 76 / 105

-- the two partial sums bracket the limit
example : (2 / 3 : ℝ) < Real.pi / 4 ∧
    Real.pi / 4 < 13 / 15 := by
  constructor <;>
    linarith [Real.pi_gt_three, Real.pi_lt_d2]`,
        },
        {
          id: 'u10l3-03',
          type: 'learn',
          title: 'Cauchy, in Mathlib',
          text: `\`CauchySeq u\` says the terms of \`u\` get arbitrarily close **to each other**. Mathlib defines it with filters, and \`rw [Metric.cauchySeq_iff']\` turns it into ε–N form, comparing each later term with \`u N\`. (The unprimed \`Metric.cauchySeq_iff\` uses two indices \`m, n ≥ N\`, as on paper.)

Convergent implies Cauchy in any metric space: \`h.cauchySeq\` for \`h : Tendsto u atTop (𝓝 l)\`. The converse needs completeness, which \`ℝ\` has: \`cauchySeq_tendsto_of_complete hc\` gives \`∃ x, Tendsto u atTop (𝓝 x)\`. After the \`rw\` below, the goal is:`,
          code: `example (u : ℕ → ℝ) :
    CauchySeq u := by
  rw [Metric.cauchySeq_iff']`,
          goal: `u : ℕ → ℝ
⊢ ∀ ε > 0,
    ∃ N, ∀ n ≥ N, dist (u n) (u N) < ε`,
          lean: `open Filter Topology

example (u : ℕ → ℝ)
    (h : ∀ ε > 0, ∃ N, ∀ n ≥ N,
      dist (u n) (u N) < ε) :
    CauchySeq u := by
  rw [Metric.cauchySeq_iff']
  exact h

-- convergent ⇒ Cauchy ⇒ convergent
example (u : ℕ → ℝ) (l : ℝ)
    (h : Tendsto u atTop (𝓝 l)) :
    ∃ x, Tendsto u atTop (𝓝 x) :=
  cauchySeq_tendsto_of_complete h.cauchySeq`,
        },
        {
          id: 'u10l3-04',
          type: 'match',
          prompt: 'Match each lemma with the `dist` fact at its heart.',
          pairs: [
            ['`Metric.cauchySeq_iff\'`', '`dist (u n) (u N) < ε`'],
            ['`Metric.cauchySeq_iff`', '`dist (u m) (u n) < ε`'],
            ['`Metric.tendsto_atTop`', '`dist (u n) l < ε`'],
            ['`Real.dist_eq`', '`dist x y = |x - y|`'],
          ],
          explain: 'Cauchy compares terms with each other; a limit compares them with `l`. The primed form pins one term at `u N`, and the triangle inequality shows the two Cauchy forms are equivalent (with `ε / 2`). On `ℝ`, `Real.dist_eq` turns any `dist` into an absolute value.',
        },
        {
          id: 'u10l3-05',
          type: 'order',
          prompt: 'The Leibniz sums satisfy |s n − s m| ≤ 1/(2m + 1) ≤ 1/(m + 1) for m ≤ n. Prove that such an estimate makes `s` Cauchy; Archimedes has already produced `N`.',
          given: `example (s : ℕ → ℝ)
    (h : ∀ m n, m ≤ n →
      |s n - s m| ≤ 1 / (m + 1)) :
    CauchySeq s := by
  rw [Metric.cauchySeq_iff']
  intro ε hε
  obtain ⟨N, hN⟩ :=
    exists_nat_one_div_lt hε`,
          lines: ['  use N', '  intro n hn', '  rw [Real.dist_eq]', '  exact lt_of_le_of_lt (h N n hn) hN'],
          distractors: ['  exact lt_of_le_of_lt (h n N hn) hN', '  exact hN'],
          explain: 'The primed form compares each term with `s N`, so the estimate is used as `h N n hn : |s n - s N| ≤ 1 / (↑N + 1)`, and Archimedes\' `hN` finishes. `h n N` would need `n ≤ N`. `rw [Real.dist_eq]` displays `dist` as `|s n - s N|`. The same shape as the proof that `1 / (n + 1) → 0`.',
          lean: `example (s : ℕ → ℝ)
    (h : ∀ m n, m ≤ n →
      |s n - s m| ≤ 1 / (m + 1)) :
    CauchySeq s := by
  rw [Metric.cauchySeq_iff']
  intro ε hε
  obtain ⟨N, hN⟩ :=
    exists_nat_one_div_lt hε
  use N
  intro n hn
  rw [Real.dist_eq]
  exact lt_of_le_of_lt (h N n hn) hN

-- the order is forced, and the distractors fail
example (s : ℕ → ℝ)
    (h : ∀ m n, m ≤ n →
      |s n - s m| ≤ 1 / (m + 1)) :
    CauchySeq s := by
  rw [Metric.cauchySeq_iff']
  intro ε hε
  obtain ⟨N, hN⟩ :=
    exists_nat_one_div_lt hε
  fail_if_success intro n hn
  fail_if_success rw [Real.dist_eq]
  use N
  fail_if_success rw [Real.dist_eq]
  intro n hn
  fail_if_success exact hN
  fail_if_success exact lt_of_le_of_lt (h n N hn) hN
  rw [Real.dist_eq]
  -- ⊢ |s n - s N| < ε
  fail_if_success exact hN
  fail_if_success exact lt_of_le_of_lt (h n N hn) hN
  exact lt_of_le_of_lt (h N n hn) hN

-- the Leibniz estimate: 1 / (2m + 1) ≤ 1 / (m + 1)
example (m : ℕ) :
    1 / (2 * (m : ℝ) + 1) ≤ 1 / ((m : ℝ) + 1) := by
  gcongr
  linarith [(Nat.cast_nonneg m : (0 : ℝ) ≤ m)]`,
        },
        {
          id: 'u10l3-06',
          type: 'choice',
          prompt: '`cauchySeq_tendsto_of_complete` needs an instance `[CompleteSpace α]`. For which type does Mathlib have **no** such instance?',
          options: ['`ℚ`', '`ℝ`', '`ℂ`', '`ℝ × ℝ`'],
          answer: 0,
          explain: '`ℚ` has holes. The Leibniz partial sums are rational and Cauchy, yet their limit `π / 4` is irrational (`irrational_pi`), so in `ℚ` they converge to nothing. "Cauchy implies convergent" is exactly what completeness means, and `ℝ`, `ℂ` and `ℝ × ℝ` have it.',
          lean: `example : CompleteSpace ℝ := inferInstance
example : CompleteSpace ℂ := inferInstance
example : CompleteSpace (ℝ × ℝ) :=
  inferInstance

-- no instance for ℚ: it is not complete
example : True := by
  fail_if_success
    have : CompleteSpace ℚ := inferInstance
  trivial

#check irrational_pi`,
        },
        {
          id: 'u10l3-07',
          type: 'blank',
          prompt: '`cauchySeq_of_le_geometric r C` turns steps `≤ C * r ^ n`, with `r < 1`, into `CauchySeq`. Fill in `r` and `C` for the iteration `x (n + 1) = (x n ^ 5 + 2) / 6`, `x 0 = 0`.',
          code: `example (x : ℕ → ℝ)
    (h : ∀ n, dist (x n) (x (n + 1)) ≤
      1 / 3 * (5 / 6) ^ n) :
    CauchySeq x :=
  cauchySeq_of_le_geometric ___ ___
    (by norm_num) h`,
          bank: ['(5 / 6)', '(1 / 3)', '(6 / 5)', '(5 / 6) ^ n'],
          answer: ['(5 / 6)', '(1 / 3)'],
          explain: 'Read `h` as `C * r ^ n`: the ratio is `r = 5 / 6`, the constant is the first step, `C = x 1 - x 0 = 1 / 3`, and they go in that order; `by norm_num` proves `5 / 6 < 1`. With `6 / 5` the bound no longer matches `h` and the ratio is not below `1`; `(5 / 6) ^ n` uses an `n` not in scope.',
          lean: `example (x : ℕ → ℝ)
    (h : ∀ n, dist (x n) (x (n + 1)) ≤
      1 / 3 * (5 / 6) ^ n) :
    CauchySeq x := by
  fail_if_success
    exact cauchySeq_of_le_geometric
      (6 / 5) (1 / 3) _ h
  exact cauchySeq_of_le_geometric
    (5 / 6) (1 / 3) (by norm_num) h

-- and 6 / 5 is not below 1
example : ¬ ((6 : ℝ) / 5 < 1) := by norm_num

-- the bound holds for the iteration (on ℚ)
def xs : ℕ → ℚ
  | 0 => 0
  | n + 1 => (xs n ^ 5 + 2) / 6

#eval xs 1  -- 1 / 3
#guard (List.range 6).all fun n =>
  |xs n - xs (n + 1)| ≤ 1 / 3 * (5 / 6) ^ n`,
        },
        {
          id: 'u10l3-08',
          type: 'learn',
          title: 'Subsequences',
          text: `A subsequence of \`a : ℕ → ℝ\` is \`a ∘ φ\`, where \`φ : ℕ → ℕ\` lists the chosen indices and \`hφ : StrictMono φ\` says they strictly increase. By definition \`(a ∘ φ) n\` is \`a (φ n)\`. The even-indexed terms, for instance, are \`a ∘ (fun n ↦ 2 * n)\`.

The indices never fall behind: \`StrictMono.id_le\` states \`id ≤ φ\`, so \`hφ.id_le n : id n ≤ φ n\`, which Lean accepts as \`n ≤ φ n\`. And they go to infinity: \`hφ.tendsto_atTop : Tendsto φ atTop atTop\`.`,
          code: `example (φ : ℕ → ℕ)
    (hφ : StrictMono φ) (n : ℕ) :
    n ≤ φ n :=
  hφ.id_le n`,
          lean: `open Filter Topology

example (φ : ℕ → ℕ)
    (hφ : StrictMono φ) (n : ℕ) :
    n ≤ φ n :=
  hφ.id_le n

example (a : ℕ → ℝ) (φ : ℕ → ℕ) (n : ℕ) :
    (a ∘ φ) n = a (φ n) :=
  rfl

example (φ : ℕ → ℕ)
    (hφ : StrictMono φ) :
    Tendsto φ atTop atTop :=
  hφ.tendsto_atTop

example : StrictMono (fun n : ℕ ↦ 2 * n) := by
  intro a b h
  dsimp only
  omega`,
        },
        {
          id: 'u10l3-09',
          type: 'choice',
          prompt: 'Lean\'s sequences start at `a 0`. Which index map gives exactly the odd-indexed terms `a 1, a 3, a 5, …`?',
          options: ['`fun n ↦ 2 * n + 1`', '`fun n ↦ 2 * n - 1`', '`fun n ↦ 2 * n`', '`fun n ↦ n + 1`'],
          answer: 0,
          explain: 'In `ℕ`, `2 * 0 - 1 = 0`, so `2 * n - 1` lists `0, 1, 3, 5, …` and sneaks in `a 0`. It is still strictly increasing, which hides the slip. On paper the odd terms are `a (2n - 1)` for `n ≥ 1`; in Lean, shift the index instead: `2 * n + 1`.',
          lean: `#eval (List.range 4).map (fun n ↦ 2 * n + 1)
-- [1, 3, 5, 7]
#eval (List.range 4).map (fun n ↦ 2 * n - 1)
-- [0, 1, 3, 5]
#guard (List.range 4).map (fun n ↦ 2 * n + 1)
  = [1, 3, 5, 7]
#guard (List.range 4).map (fun n ↦ 2 * n - 1)
  = [0, 1, 3, 5]

-- both maps are strictly increasing
example : StrictMono (fun n : ℕ ↦ 2 * n + 1) := by
  intro a b h
  dsimp only
  omega

example : StrictMono (fun n : ℕ ↦ 2 * n - 1) := by
  intro a b h
  dsimp only
  omega`,
        },
        {
          id: 'u10l3-10',
          type: 'type',
          prompt: 'The even terms of `(-1) ^ n` are `(-1) ^ (2 * n)`. Which lemma rewrites this goal into `((-1) ^ 2) ^ n = 1`, ready for `norm_num`? Build its name from the left side, Mathlib\'s way.',
          goal: `n : ℕ
⊢ (-1) ^ (2 * n) = 1`,
          answer: 'pow_mul',
          accept: ['rw [pow_mul]', 'npow_mul', 'rw [npow_mul]'],
          placeholder: 'lemma name',
          explain: 'Read the name off the left side: a power (`pow`) whose exponent is a product (`mul`), `a ^ (m * n) = (a ^ m) ^ n`; its twin `pow_mul\'` gives `((-1) ^ n) ^ 2`. So `(-1) ^ n` diverges, yet its even subsequence is constant: divergent sequences can have convergent subsequences.',
          lean: `example (n : ℕ) : (-1 : ℝ) ^ (2 * n) = 1 := by
  rw [pow_mul]
  show ((-1 : ℝ) ^ 2) ^ n = 1
  norm_num`,
        },
        {
          id: 'u10l3-11',
          type: 'choice',
          prompt: 'Mathlib\'s Bolzano–Weierstrass, for a sequence `x` in a bounded set `s`, promises a limit `a ∈ closure s`, not `a ∈ s`. Why?',
          code: `tendsto_subseq_of_bounded
    (hs : Bornology.IsBounded s)
    (hx : ∀ n, x n ∈ s) :
    ∃ a ∈ closure s, ∃ φ : ℕ → ℕ,
      StrictMono φ ∧
      Tendsto (x ∘ φ) atTop (𝓝 a)`,
          options: [
            '`1 / (n + 1)` tends to `0`, outside (0, 1]',
            '`closure s` is always a subset of `s`',
            'the lemma needs `s` to be closed',
            'the subsequence `x ∘ φ` may diverge',
          ],
          answer: 0,
          explain: 'Points of `s` can pile up outside `s`: `1 / (n + 1)` lies in (0, 1], Mathlib\'s `Set.Ioc 0 1`, yet tends to `0`. `closure s` adds exactly such limits, here giving [0, 1], or `Set.Icc 0 1`. Closedness is not needed, and `s ⊆ closure s`, not the other way round.',
          lean: `open Filter Topology

example (n : ℕ) :
    (1 : ℝ) / (n + 1) ∈ Set.Ioc 0 1 := by
  constructor
  · positivity
  · rw [div_le_one₀ (by positivity)]
    linarith [(Nat.cast_nonneg n : (0 : ℝ) ≤ n)]

example : Tendsto (fun n : ℕ ↦ (1 : ℝ) / (n + 1))
    atTop (𝓝 0) :=
  tendsto_one_div_add_atTop_nhds_zero_nat

example : (0 : ℝ) ∉ Set.Ioc 0 1 := by simp

example (s : Set ℝ) : s ⊆ closure s :=
  subset_closure

example : closure (Set.Ioc (0 : ℝ) 1) = Set.Icc 0 1 :=
  closure_Ioc (by norm_num)

-- the lemma also needs [ProperSpace X]
example : ProperSpace ℝ := inferInstance

-- Bolzano–Weierstrass on (0, 1]: the limit lies in [0, 1]
example (x : ℕ → ℝ) (hx : ∀ n, x n ∈ Set.Ioc 0 1) :
    ∃ a ∈ Set.Icc (0 : ℝ) 1, ∃ φ : ℕ → ℕ,
      StrictMono φ ∧ Tendsto (x ∘ φ) atTop (𝓝 a) := by
  obtain ⟨a, ha, φ, hφ, hlim⟩ :=
    tendsto_subseq_of_bounded (Metric.isBounded_Ioc 0 1) hx
  rw [closure_Ioc (by norm_num)] at ha
  exact ⟨a, ha, φ, hφ, hlim⟩`,
        },
        {
          id: 'u10l3-12',
          type: 'blank',
          prompt: 'A subsequence of a convergent sequence has the same limit. `ha.comp` composes the limit `ha` with a limit of the index map. Finish the proof.',
          code: `example (a : ℕ → ℝ) (l : ℝ)
    (φ : ℕ → ℕ) (hφ : StrictMono φ)
    (ha : Tendsto a atTop (𝓝 l)) :
    Tendsto (a ∘ φ) atTop (𝓝 l) :=
  ha.comp ___`,
          bank: ['hφ.tendsto_atTop', 'hφ', 'hφ.id_le', 'ha'],
          answer: ['hφ.tendsto_atTop'],
          explain: '`φ` sends `atTop` to `atTop`, and `a` sends `atTop` to `𝓝 l`, so `a ∘ φ` sends `atTop` to `𝓝 l`. `Tendsto.comp` needs that first limit, `hφ.tendsto_atTop`. `hφ` only says `StrictMono φ`, and `hφ.id_le` is the inequality `id ≤ φ`: neither is a limit.',
          lean: `open Filter Topology

example (a : ℕ → ℝ) (l : ℝ)
    (φ : ℕ → ℕ) (hφ : StrictMono φ)
    (ha : Tendsto a atTop (𝓝 l)) :
    Tendsto (a ∘ φ) atTop (𝓝 l) := by
  fail_if_success exact ha.comp hφ
  fail_if_success exact ha.comp hφ.id_le
  fail_if_success exact ha.comp ha
  exact ha.comp hφ.tendsto_atTop`,
        },
        {
          id: 'u10l3-13',
          type: 'order',
          prompt: 'The same fact by hand, with `ConvergesTo` from earlier lessons. Put the proof in order.',
          given: `theorem sub_conv (a : ℕ → ℝ) (l : ℝ)
    (φ : ℕ → ℕ) (hφ : StrictMono φ)
    (ha : ConvergesTo a l) :
    ConvergesTo (a ∘ φ) l := by`,
          lines: [
            '  intro ε hε',
            '  obtain ⟨N, hN⟩ := ha ε hε',
            '  use N',
            '  intro n hn',
            '  have h1 : n ≤ φ n := hφ.id_le n',
            '  exact hN (φ n) (by omega)',
          ],
          distractors: ['  exact hN n hn', '  have h1 : φ n ≤ n := hφ.id_le n'],
          explain: 'The goal `|(a ∘ φ) n - l| < ε` is `|a (φ n) - l| < ε` by definition, so `hN` needs the index `φ n`, not `n`, and `φ n ≥ N`, which `omega` gets from `hn` and `h1 : n ≤ φ n`. Write that type out: `have h1 := hφ.id_le n` records `id n ≤ φ n`, and `omega` does not see through `id`.',
          lean: `def ConvergesTo (a : ℕ → ℝ) (l : ℝ) :
    Prop :=
  ∀ ε > 0, ∃ N, ∀ n ≥ N,
    |a n - l| < ε

theorem sub_conv (a : ℕ → ℝ) (l : ℝ)
    (φ : ℕ → ℕ) (hφ : StrictMono φ)
    (ha : ConvergesTo a l) :
    ConvergesTo (a ∘ φ) l := by
  intro ε hε
  obtain ⟨N, hN⟩ := ha ε hε
  use N
  intro n hn
  fail_if_success exact hN n hn
  fail_if_success
    have h1 : φ n ≤ n := hφ.id_le n
  -- without the type, h1 : id n ≤ φ n defeats omega
  fail_if_success
    (have h1 := hφ.id_le n; exact hN (φ n) (by omega))
  have h1 : n ≤ φ n := hφ.id_le n
  exact hN (φ n) (by omega)`,
        },
      ],
    },
  ],
});
