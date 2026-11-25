/* Unit 6 — Quantifiers. ∀ and ∃ in tactic mode (intro, application, specialize, use, obtain) and negation (exfalso, contradiction, by_contra, push Not). */
LeanCourse.unit({
  id: 'u6',
  order: 6,
  title: 'Quantifiers',
  blurb: 'For all, there exists, and not: intro, use, obtain, by_contra and push Not.',
  guide: [
    {
      title: 'Four moves',
      text: 'Almost every quantifier step is one of four moves. To **prove** `∀ x, P x`, fix an arbitrary point: `intro x`. To **use** `h : ∀ x, P x`, plug in a point: `h 3 : P 3`, or `specialize h 3`. To **prove** `∃ x, P x`, name a witness: `use 3`, or the pair `⟨3, proof⟩`. To **use** `h : ∃ x, P x`, unpack it: `obtain ⟨x, hx⟩ := h`.\n\nIn the goal view Lean writes `∀ (x : ℝ), P x` with brackets, and `∃ x, P x` with the type hidden.',
      code: `-- prove ∀:  intro x
-- use ∀:    h 3   or   specialize h 3
-- prove ∃:  use 3   or   ⟨3, proof⟩
-- use ∃:    obtain ⟨x, hx⟩ := h`,
    },
    {
      title: 'Binder shorthand',
      text: '`∀ ε > 0, P ε` is short for `∀ ε, ε > 0 → P ε`: a number, then a fact about it. So `intro ε hε` takes two names, and using `h` needs two arguments, `h 1 h1` with `h1 : 1 > 0`. Dually, `∃ δ > 0, Q δ` means `∃ δ, δ > 0 ∧ Q δ`, which unpacks into three pieces. The same shorthand works with `<`, `≥`, `≤` and `∈`.',
      code: `intro ε hε
obtain ⟨δ, hδ, hQ⟩ := h`,
    },
    {
      title: 'Negation',
      text: '`¬P` is `P → False`. `exfalso` turns any goal into `False`; `contradiction` closes a goal whose context holds `False`, or both `P` and `¬P`; `by_contra h` assumes the negation of the goal and asks for `False`.\n\n`push Not` moves `¬` inwards: `¬∀` becomes `∃¬`, `¬∃` becomes `∀¬`, `¬a ≤ b` becomes `b < a`. Conditions on bound variables survive: `¬∀ ε > 0, …` becomes `∃ ε > 0, ¬…`. Older code writes `push_neg`, now deprecated.',
      code: `-- h : ¬∀ ε > 0, ∃ δ > 0, δ < ε
push Not at h
-- h : ∃ ε > 0, ∀ δ > 0, ε ≤ δ`,
    },
    {
      title: 'Automation and ∀',
      text: '`linarith` and `nlinarith` only use hypotheses built from equalities and inequalities (possibly negated, or joined by `∧`). They never plug numbers into a `∀` hypothesis for you. Do it yourself and hand over the instances: `linarith [h 2, h 5]`.',
    },
  ],
  cheats: [
    { name: '∀', use: '∀ x : ℝ, P x', text: 'For all. Prove it with `intro x`; use `h : ∀ x, P x` as a function: `h 3 : P 3`.' },
    { name: '∀ ε > 0', use: '∀ ε > 0, P ε', text: 'Short for `∀ ε, ε > 0 → P ε`. Introduce both parts with `intro ε hε`. Also works with `<`, `≥`, `≤`, `∈`.' },
    { name: 'specialize', use: 'specialize h 3', text: 'Replaces `h : ∀ x, P x` by `h : P 3`. Several arguments are fine: `specialize h 1 h1`.' },
    { name: 'linarith [ ]', use: 'linarith [h 2, h 5]', text: 'Runs `linarith` with extra facts. Use it to pass instances of a `∀` hypothesis, which `linarith` never creates itself.' },
    { name: '∃', use: '∃ x : ℝ, P x', text: 'There exists. Prove it with `use` or `⟨w, proof⟩`; use `h : ∃ x, P x` with `obtain`.' },
    { name: 'use', use: 'use 3', text: 'Proves an `∃` goal by giving the witness. Leaves `P 3` to prove, after trying `rfl` and the hypotheses on it.' },
    { name: '⟨w, proof⟩', use: '⟨3, by norm_num⟩', text: 'A term-mode proof of `∃ x, P x`: the witness first, then a proof that it works.' },
    { name: 'obtain (∃)', use: 'obtain ⟨x, hx⟩ := h', text: 'Unpacks `h : ∃ x, P x` into a fresh `x` and `hx : P x`. For `∃ δ > 0, Q δ` use three names: `⟨δ, hδ, hQ⟩`.' },
    { name: 'exfalso', use: 'exfalso', text: 'Changes any goal to `False`.' },
    { name: 'contradiction', use: 'contradiction', text: 'Closes the goal when the context contains `False`, or both `P` and `¬P`.' },
    { name: 'by_contra', use: 'by_contra h', text: 'Proof by contradiction: adds `h : ¬goal` and makes the goal `False`. On a goal `¬Q` it adds `h : Q`.' },
    { name: 'push Not', use: 'push Not at h', text: 'Pushes `¬` inwards: `¬∀` to `∃¬`, `¬∃` to `∀¬`, `¬a ≤ b` to `b < a`, `¬a = b` to `a ≠ b`. Without `at h` it acts on the goal.' },
    { name: 'push_neg', use: 'push_neg at h', text: 'The older name of `push Not`, found in most books. It still works, but current Mathlib marks it deprecated.' },
    { name: 'not_forall', use: 'not_forall', text: 'The lemma `(¬∀ x, p x) ↔ ∃ x, ¬p x`.' },
    { name: 'not_exists', use: 'not_exists', text: 'The lemma `(¬∃ x, p x) ↔ ∀ x, ¬p x`.' },
  ],
  lessons: [
    // ------------------------------------------------------------------
    {
      id: 'u6l1',
      title: 'For all: ∀',
      items: [
        {
          id: 'u6l1-01',
          type: 'learn',
          title: 'A ∀ is a function',
          text: 'A proof of `∀ x : ℝ, P x` is a recipe: hand it any real `x` and it returns a proof of `P x`. That is a function, so `∀` behaves just like `→`.\n\nTo **prove** a `∀`, say "let `x` be arbitrary": `intro x`. Below is the goal after `intro x`; it concerns that fixed but arbitrary `x`. In the goal view Lean writes the binder with brackets, `∀ (x : ℝ), …`, which means the same.',
          code: `example : ∀ x : ℝ, x ^ 2 ≥ 0 := by
  intro x
  positivity`,
          goal: `x : ℝ
⊢ x ^ 2 ≥ 0`,
          lean: `example : ∀ x : ℝ, x ^ 2 ≥ 0 := by
  intro x
  positivity`,
        },
        {
          id: 'u6l1-02',
          type: 'choice',
          prompt: 'Which tactic is the right first move here?',
          goal: '⊢ ∀ (x : ℝ), x ^ 2 ≥ 0',
          options: ['`intro x`', '`constructor`', '`assumption`', '`exact x`'],
          answer: 0,
          explain: 'A goal `∀ x, …` is proved like an implication: `intro x` fixes an arbitrary `x`. `constructor` splits `∧` and `↔`, `assumption` has no hypothesis to use, and there is no `x` yet to hand to `exact`.',
          lean: `example : ∀ x : ℝ, x ^ 2 ≥ 0 := by
  fail_if_success constructor
  fail_if_success assumption
  intro x
  positivity`,
        },
        {
          id: 'u6l1-03',
          type: 'choice',
          prompt: 'In term mode, which term proves `∀ x : ℝ, x ^ 2 ≥ 0`? (Mathlib has `sq_nonneg x : 0 ≤ x ^ 2`.)',
          options: ['`fun x => sq_nonneg x`', '`sq_nonneg x`', '`fun x => x ^ 2 ≥ 0`', '`⟨x, sq_nonneg x⟩`'],
          answer: 0,
          explain: 'A proof of a `∀` is a function from points to proofs, as in Unit 3 (and `x ^ 2 ≥ 0` is by definition `0 ≤ x ^ 2`). A bare `sq_nonneg x` mentions an `x` that does not exist yet, and `fun x => x ^ 2 ≥ 0` returns the statement, not a proof of it.',
          lean: `example : ∀ x : ℝ, x ^ 2 ≥ 0 :=
  fun x => sq_nonneg x`,
        },
        {
          id: 'u6l1-04',
          type: 'learn',
          title: 'Using a ∀ hypothesis',
          text: 'A hypothesis `h : ∀ x, f x ≤ 1` is a function too: apply it to a point. `h 3 : f 3 ≤ 1`, exactly the goal below, and `h (a + b) : f (a + b) ≤ 1`. With several variables, pass several arguments: `h 1 2`.\n\nTo replace `h` itself by one instance, write `specialize h 3`; afterwards `h : f 3 ≤ 1`.\n\nAutomation such as `linarith` never plugs values into a `∀` by itself. Hand it the instances: `linarith [h 2, h 5]`.',
          code: `example (f : ℝ → ℝ)
    (h : ∀ x, f x ≤ 1) :
    f 3 ≤ 1 := by
  exact h 3`,
          goal: `f : ℝ → ℝ
h : ∀ (x : ℝ), f x ≤ 1
⊢ f 3 ≤ 1`,
          lean: `example (f : ℝ → ℝ) (h : ∀ x, f x ≤ 1) :
    f 3 ≤ 1 := by
  exact h 3`,
        },
        {
          id: 'u6l1-05',
          type: 'choice',
          prompt: 'Which line closes this goal?',
          goal: `f : ℝ → ℝ
h : ∀ (x : ℝ), f x ≤ 1
⊢ f 3 ≤ 1`,
          options: ['`exact h 3`', '`exact h`', '`exact 3 h`', '`intro 3`'],
          answer: 0,
          explain: '`h` alone has type `∀ x, f x ≤ 1`, not `f 3 ≤ 1`: Lean will not guess the point for you. To use a `∀`, apply it to a point, function first: `h 3` is exactly the goal, while `intro` is for proving a `∀`.',
          lean: `example (f : ℝ → ℝ) (h : ∀ x, f x ≤ 1) :
    f 3 ≤ 1 := by
  fail_if_success exact h
  exact h 3`,
        },
        {
          id: 'u6l1-06',
          type: 'type',
          prompt: 'With `h : ∀ x y : ℝ, f (x + y) = f x + f y`, type a term whose type is `f (1 + 2) = f 1 + f 2`.',
          answer: 'h 1 2',
          accept: ['(h 1 2)', 'h (1 : ℝ) (2 : ℝ)', 'by exact h 1 2'],
          placeholder: 'h …',
          explain: '`∀ x y` is a function of two arguments, so `h 1 2` sets `x := 1` and `y := 2`, in that order. As with `def`s in Unit 2, arguments are separated by spaces, not commas.',
          lean: `example (f : ℝ → ℝ)
    (h : ∀ x y : ℝ, f (x + y) = f x + f y) :
    f (1 + 2) = f 1 + f 2 :=
  h 1 2`,
        },
        {
          id: 'u6l1-07',
          type: 'blank',
          prompt: 'Turn `h` into the one fact you need, then let `linarith` finish.',
          code: `example (f : ℝ → ℝ)
    (h : ∀ x, f x ≤ 1) :
    f 2 + 3 ≤ 4 := by
  ___ h 2
  linarith`,
          bank: ['specialize', 'intro', 'exact', 'apply', 'use'],
          answer: ['specialize'],
          explain: '`specialize h 2` replaces `h` by `h : f 2 ≤ 1`, an inequality `linarith` can use. `exact h 2` and `apply h 2` fail because `f 2 ≤ 1` is not the goal; `intro` and `use` are for goals that are `∀` and `∃`.',
          lean: `example (f : ℝ → ℝ) (h : ∀ x, f x ≤ 1) :
    f 2 + 3 ≤ 4 := by
  specialize h 2
  linarith`,
        },
        {
          id: 'u6l1-08',
          type: 'choice',
          prompt: 'Plain `linarith` fails on this goal. Which call succeeds?',
          goal: `f : ℝ → ℝ
h : ∀ (x : ℝ), f x ≤ 1
⊢ f 2 + f 5 ≤ 2`,
          options: ['`linarith [h 2, h 5]`', '`linarith [h]`', '`linarith [h 2]`', '`nlinarith`'],
          answer: 0,
          explain: '`linarith` and `nlinarith` work with (in)equalities and never look inside a `∀`, so `h` is skipped even when passed in brackets. The instances `h 2 : f 2 ≤ 1` and `h 5 : f 5 ≤ 1` are inequalities, and both are needed.',
          lean: `example (f : ℝ → ℝ) (h : ∀ x, f x ≤ 1) :
    f 2 + f 5 ≤ 2 := by
  fail_if_success linarith
  fail_if_success linarith [h]
  fail_if_success linarith [h 2]
  fail_if_success nlinarith
  linarith [h 2, h 5]`,
        },
        {
          id: 'u6l1-09',
          type: 'learn',
          title: 'The ∀ ε > 0 shorthand',
          text: 'Analysts write `∀ ε > 0, P ε`. Lean reads it as `∀ ε, ε > 0 → P ε`: a number, then a fact about it. So `intro ε hε` introduces both; the goal after it is shown below.\n\nTo use `h : ∀ ε > 0, P ε` you supply both as well: `h 1 h1` with `h1 : 1 > 0`. Or let `apply h` read `ε` off the goal and leave `1 > 0` for you to prove.',
          code: `example (x : ℝ) :
    ∀ ε > 0, x - ε < x := by
  intro ε hε
  linarith`,
          goal: `x ε : ℝ
hε : ε > 0
⊢ x - ε < x`,
          lean: `example (x : ℝ) :
    ∀ ε > 0, x - ε < x := by
  intro ε hε
  linarith`,
        },
        {
          id: 'u6l1-10',
          type: 'choice',
          prompt: 'After `intro ε hε` on the goal `⊢ ∀ ε > 0, x - ε < x`, what is `hε`?',
          options: ['`hε : ε > 0`', '`hε : x - ε < x`', '`hε : ℝ`', '`hε : ∀ ε > 0, x - ε < x`'],
          answer: 0,
          explain: '`∀ ε > 0, Q` is shorthand for `∀ ε, ε > 0 → Q`. The first name gets the number `ε : ℝ`, the second gets the premise of the implication, `ε > 0`, and the goal becomes `x - ε < x`.',
          lean: `example (x : ℝ) :
    ∀ ε > 0, x - ε < x := by
  intro ε hε
  guard_hyp hε : ε > 0
  linarith`,
        },
        {
          id: 'u6l1-11',
          type: 'type',
          prompt: 'The goal is `⊢ ∀ ε > 0, x - ε < x`. Type the one tactic that introduces both the number and its hypothesis, named `ε` and `hε`.',
          answer: 'intro ε hε',
          accept: ['intros ε hε', 'rintro ε hε'],
          placeholder: 'intro …',
          explain: 'One `intro` can take several names; each name peels off one `∀` or one `→`. Here there are two layers: the number `ε` and the hypothesis `ε > 0`.',
          lean: `example (x : ℝ) :
    ∀ ε > 0, x - ε < x := by
  intro ε hε
  linarith`,
        },
        {
          id: 'u6l1-12',
          type: 'blank',
          prompt: 'Let Lean choose `ε := 1` by matching the goal; `norm_num` then proves `1 > 0`.',
          code: `example (x : ℝ)
    (h : ∀ ε > 0, x ≤ ε) :
    x ≤ 1 := by
  ___ h
  norm_num`,
          bank: ['apply', 'exact', 'intro', 'specialize', 'use'],
          answer: ['apply'],
          explain: '`apply h` matches the conclusion `x ≤ ε` with `x ≤ 1`, so `ε := 1`, and leaves the premise `1 > 0` as the new goal. `exact h` fails: `h` still needs a number and a proof before it proves `x ≤ 1`.',
          lean: `example (x : ℝ) (h : ∀ ε > 0, x ≤ ε) :
    x ≤ 1 := by
  apply h
  norm_num`,
        },
        {
          id: 'u6l1-13',
          type: 'order',
          prompt: 'Put the proof in order.',
          given: `example (f : ℝ → ℝ)
    (h : ∀ x, f x ≤ 1) :
    ∀ y, f y + 1 ≤ 2 := by`,
          lines: ['  intro y', '  specialize h y', '  linarith'],
          distractors: ['  use y', '  exact h y'],
          explain: 'Fix an arbitrary `y` first: you cannot specialise `h` to a `y` that does not exist yet. Then `specialize h y` gives `f y ≤ 1`, which `linarith` turns into the goal; `exact h y` fails, since `f y ≤ 1` is not `f y + 1 ≤ 2`.',
          lean: `example (f : ℝ → ℝ) (h : ∀ x, f x ≤ 1) :
    ∀ y, f y + 1 ≤ 2 := by
  intro y
  specialize h y
  linarith`,
        },
      ],
    },
    // ------------------------------------------------------------------
    {
      id: 'u6l2',
      title: 'There exists: ∃',
      items: [
        {
          id: 'u6l2-01',
          type: 'learn',
          title: 'Proving ∃: name a witness',
          text: 'To prove `∃ x, P x` you must exhibit an `x`. `use 4` plugs in the witness and leaves you to check `P 4`; below is the goal after `use 4`. It then tries `rfl` and your hypotheses on what is left, so a trivial check may vanish by itself. Arithmetic over `ℝ` does not, so finish with `norm_num`.\n\nThe goal view hides the type: `∃ x : ℝ, 3 * x = 12` is shown as `∃ x, 3 * x = 12`.',
          code: `example : ∃ x : ℝ, 3 * x = 12 := by
  use 4
  norm_num`,
          goal: '⊢ 3 * 4 = 12',
          lean: `example : ∃ x : ℝ, 3 * x = 12 := by
  use 4
  norm_num`,
        },
        {
          id: 'u6l2-02',
          type: 'choice',
          prompt: 'Which tactic is the right first move? (The goal view hides the type: here `x` ranges over `ℝ`.)',
          goal: '⊢ ∃ x, x + 5 = 8',
          options: ['`use 3`', '`intro x`', '`exact 3`', '`left`'],
          answer: 0,
          explain: 'An `∃` goal needs a witness, and `use 3` supplies one, leaving `3 + 5 = 8`. `intro` only works on `∀` and `→`, `exact 3` offers a number where a proof is required, and `left` is for `∨`.',
          lean: `example : ∃ x : ℝ, x + 5 = 8 := by
  fail_if_success intro x
  use 3
  norm_num`,
        },
        {
          id: 'u6l2-03',
          type: 'choice',
          prompt: 'What does the goal view show after `use 4`?',
          code: `example : ∃ x : ℝ, 5 * x = 20 := by
  use 4`,
          options: ['`⊢ 5 * 4 = 20`', '`No goals`', '`⊢ ∃ x, 5 * x = 20`', '`⊢ x = 4`'],
          answer: 0,
          explain: '`use` substitutes the witness into the statement, so you must now check `5 * 4 = 20`. Its automatic `rfl` does not do arithmetic on `ℝ`, so the goal survives; `norm_num` closes it.',
          lean: `example : ∃ x : ℝ, 5 * x = 20 := by
  use 4
  guard_target = (5 : ℝ) * 4 = 20
  norm_num`,
        },
        {
          id: 'u6l2-04',
          type: 'blank',
          prompt: 'Supply the witness, then check the arithmetic.',
          code: `example : ∃ x : ℝ, 2 * x + 1 = 7 := by
  ___ 3
  ___`,
          bank: ['use', 'norm_num', 'intro', 'exact', 'decide', 'obtain'],
          answer: ['use', 'norm_num'],
          explain: '`use 3` leaves `2 * 3 + 1 = 7`, a numerical fact over `ℝ`: a job for `norm_num`. `decide` cannot do it, because real numbers are not computable, so Lean has no algorithm to evaluate the equation.',
          lean: `example : ∃ x : ℝ, 2 * x + 1 = 7 := by
  use 3
  norm_num`,
        },
        {
          id: 'u6l2-05',
          type: 'learn',
          title: 'A witness and a proof',
          text: 'In term mode a proof of `∃ x, P x` is a pair: the witness, and evidence that it works. It is written with the angle brackets you used for `∧` in Unit 3. Small pieces of evidence can be proved inline with `by`.',
          code: `example : ∃ x : ℝ, 3 * x = 12 :=
  ⟨4, by norm_num⟩`,
          lean: `example : ∃ x : ℝ, 3 * x = 12 :=
  ⟨4, by norm_num⟩`,
        },
        {
          id: 'u6l2-06',
          type: 'choice',
          prompt: 'Which term proves `∃ x : ℝ, x + 2 = 5`?',
          options: ['`⟨3, by norm_num⟩`', '`⟨by norm_num, 3⟩`', '`by use 3`', '`3`'],
          answer: 0,
          explain: 'The witness comes first, then the proof that it works. `by use 3` stops at the goal `3 + 2 = 5`, which it cannot close by itself over `ℝ`, and a bare `3` is a number, not a proof.',
          lean: `example : ∃ x : ℝ, x + 2 = 5 :=
  ⟨3, by norm_num⟩`,
        },
        {
          id: 'u6l2-07',
          type: 'type',
          prompt: 'Type a term proving `∃ n : ℕ, n + n = 10`, using angle brackets and `rfl` as the evidence.',
          answer: '⟨5, rfl⟩',
          accept: ['⟨5, by rfl⟩', '⟨(5 : ℕ), rfl⟩', 'by exact ⟨5, rfl⟩'],
          placeholder: '⟨…, …⟩',
          explain: 'The witness is `5`, and `5 + 5 = 10` holds by computation in `ℕ`, so `rfl` proves it. Both halves go into one pair: `⟨5, rfl⟩`.',
          lean: 'example : ∃ n : ℕ, n + n = 10 := ⟨5, rfl⟩',
        },
        {
          id: 'u6l2-08',
          type: 'learn',
          title: 'Using ∃: obtain',
          text: 'A hypothesis `h : ∃ x, P x` says some `x` works, but not which. You cannot apply it to a number; you unpack it, as in "let `x` be such that `P x`". `obtain ⟨x, hx⟩ := h` gives a fresh `x` and `hx : P x`, the same syntax you used for `∧` in Unit 4. Below is the state right after the `obtain`.\n\n`∃ δ > 0, Q δ` is short for `∃ δ, δ > 0 ∧ Q δ`, so it unpacks into three pieces: `⟨δ, hδ, hQ⟩`.',
          code: `example (h : ∃ x : ℝ, x > 2) :
    ∃ y : ℝ, y > 1 := by
  obtain ⟨x, hx⟩ := h
  use x
  linarith`,
          goal: `x : ℝ
hx : x > 2
⊢ ∃ y, y > 1`,
          lean: `example (h : ∃ x : ℝ, x > 2) :
    ∃ y : ℝ, y > 1 := by
  obtain ⟨x, hx⟩ := h
  use x
  linarith`,
        },
        {
          id: 'u6l2-09',
          type: 'choice',
          prompt: 'Here `h : ∃ x, x ^ 2 = 2`, with `x : ℝ`. What does `obtain ⟨x, hx⟩ := h` give you?',
          options: ['`x : ℝ` and `hx : x ^ 2 = 2`', 'only `hx : ∃ x, x ^ 2 = 2`', 'a new goal `⊢ x ^ 2 = 2`', '`hx : x ^ 2 = 2` but no `x`'],
          answer: 0,
          explain: '`obtain` splits the pair: the witness becomes a new variable `x : ℝ` about which you know only `hx : x ^ 2 = 2`. You do not learn which number it is, and there is nothing new to prove.',
          lean: `example (h : ∃ x : ℝ, x ^ 2 = 2) :
    ∃ y : ℝ, y ^ 2 = 2 := by
  obtain ⟨x, hx⟩ := h
  exact ⟨x, hx⟩`,
        },
        {
          id: 'u6l2-10',
          type: 'choice',
          prompt: 'Here `h : ∃ δ > 0, δ < ε`. Which line gives you `δ`, `hδ : δ > 0` and `h1 : δ < ε`?',
          options: ['`obtain ⟨δ, hδ, h1⟩ := h`', '`obtain ⟨δ, hδ⟩ := h`', '`intro δ hδ h1`', '`use δ`'],
          answer: 0,
          explain: '`∃ δ > 0, δ < ε` means `∃ δ, δ > 0 ∧ δ < ε`, a witness and a pair of facts, and `⟨δ, hδ, h1⟩` unpacks both layers at once. With only two names, `hδ` would be the whole conjunction `δ > 0 ∧ δ < ε`.',
          lean: `example (ε : ℝ) (h : ∃ δ > 0, δ < ε) :
    0 < ε := by
  obtain ⟨δ, hδ, h1⟩ := h
  linarith

-- with two names, hδ is the conjunction
example (ε : ℝ) (h : ∃ δ > 0, δ < ε) :
    0 < ε := by
  obtain ⟨δ, hδ⟩ := h
  guard_hyp hδ : δ > 0 ∧ δ < ε
  linarith [hδ.1, hδ.2]`,
        },
        {
          id: 'u6l2-11',
          type: 'blank',
          prompt: 'Unpack the hypothesis, then reuse its witness.',
          code: `example (h : ∃ n : ℕ, n > 5) :
    ∃ m : ℕ, m > 3 := by
  ___ ⟨n, hn⟩ := h
  ___ n
  omega`,
          bank: ['obtain', 'use', 'intro', 'rcases', 'specialize', 'exact'],
          answer: ['obtain', 'use'],
          explain: '`obtain` unpacks `h` into `n` and `hn : n > 5`; `use n` offers that same `n` as the witness, leaving `n > 3`, which `omega` gets from `hn`. `rcases` does the same job, but its syntax is `rcases h with ⟨n, hn⟩`.',
          lean: `example (h : ∃ n : ℕ, n > 5) :
    ∃ m : ℕ, m > 3 := by
  obtain ⟨n, hn⟩ := h
  use n
  omega`,
        },
        {
          id: 'u6l2-12',
          type: 'order',
          prompt: 'Put the proof in order.',
          given: `example (f : ℝ → ℝ)
    (h : ∃ a, f a = 0) :
    ∃ b, f b < 1 := by`,
          lines: ['  obtain ⟨a, ha⟩ := h', '  use a', '  linarith'],
          distractors: ['  intro a', '  exact h'],
          explain: 'You can only `use a` once `a` exists, so unpack `h` first. After `use a` the goal is `f a < 1`, which `linarith` gets from `ha : f a = 0`; `exact h` fails, since `h` promises `f a = 0`, not `f b < 1`.',
          lean: `example (f : ℝ → ℝ) (h : ∃ a, f a = 0) :
    ∃ b, f b < 1 := by
  obtain ⟨a, ha⟩ := h
  use a
  linarith`,
        },
        {
          id: 'u6l2-13',
          type: 'match',
          prompt: 'Match each situation with the move that handles it.',
          pairs: [
            ['goal `∀ x, P x`', '`intro x`'],
            ['goal `∃ x, P x`', '`use 3`'],
            ['`h : ∀ x, P x`', '`specialize h 3`'],
            ['`h : ∃ x, P x`', '`obtain ⟨x, hx⟩ := h`'],
          ],
          explain: 'Prove a `∀` by fixing an arbitrary point, and use one by plugging in a point. Prove an `∃` by naming a witness, and use one by unpacking it: these four moves cover most quantifier steps.',
        },
      ],
    },
    // ------------------------------------------------------------------
    {
      id: 'u6l3',
      title: 'Negation, contradiction',
      items: [
        {
          id: 'u6l3-01',
          type: 'learn',
          title: 'Reaching False',
          text: 'Recall from Unit 3 that `¬P` means `P → False`. Two tactics deal with impossible situations.\n\n`exfalso` replaces any goal by `False`: once you can derive a contradiction, anything follows. `contradiction` closes the goal outright when the context is visibly inconsistent, for instance `h : False`, or `hp : P` together with `hnp : ¬P`.',
          code: `example (p q : Prop) (hp : p)
    (hnp : ¬p) : q := by
  contradiction`,
          lean: `example (p q : Prop) (hp : p)
    (hnp : ¬p) : q := by
  contradiction`,
        },
        {
          id: 'u6l3-02',
          type: 'choice',
          prompt: 'Which single tactic closes this goal?',
          goal: `p q : Prop
hp : p
hnp : ¬p
⊢ q`,
          options: ['`contradiction`', '`exfalso`', '`assumption`', '`left`'],
          answer: 0,
          explain: '`hp` and `hnp` contradict each other, and `contradiction` spots exactly that pattern. `exfalso` only changes the goal to `False` and closes nothing, `assumption` has no `q` to use, and `left` needs an `∨` goal.',
          lean: `example (p q : Prop) (hp : p)
    (hnp : ¬p) : q := by
  fail_if_success assumption
  contradiction`,
        },
        {
          id: 'u6l3-03',
          type: 'order',
          prompt: 'Prove `q` the long way: switch the goal to `False`, then use `hnp`.',
          given: `example (p q : Prop) (hp : p)
    (hnp : ¬p) : q := by`,
          lines: ['  exfalso', '  apply hnp', '  exact hp'],
          distractors: ['  exact hp hnp', '  intro hp'],
          explain: 'After `exfalso` the goal is `False`, and since `hnp : p → False`, `apply hnp` reduces it to `p`, which is `hp`. Before `exfalso`, `apply hnp` fails: its conclusion `False` is not `q`.',
          lean: `example (p q : Prop) (hp : p)
    (hnp : ¬p) : q := by
  exfalso
  apply hnp
  exact hp`,
        },
        {
          id: 'u6l3-04',
          type: 'learn',
          title: 'Proof by contradiction',
          text: '`by_contra h` is "suppose not": it adds `h : ¬(goal)` and leaves you to prove `False`. Below is the state right after `by_contra h`. The new hypothesis is the literal negation, such as `¬x ≤ 0`; a later card shows how to tidy it.\n\nIf the goal is already a negation `¬Q`, you get `h : Q` instead.',
          code: `example (x : ℝ) (h0 : x < 0) :
    x ≤ 0 := by
  by_contra h
  exact h (le_of_lt h0)`,
          goal: `x : ℝ
h0 : x < 0
h : ¬x ≤ 0
⊢ False`,
          lean: `example (x : ℝ) (h0 : x < 0) :
    x ≤ 0 := by
  by_contra h
  exact h (le_of_lt h0)`,
        },
        {
          id: 'u6l3-05',
          type: 'choice',
          prompt: 'The goal is `⊢ x ≤ 0`, with `x : ℝ`. After `by_contra h`, what is `h`?',
          options: ['`h : ¬x ≤ 0`', '`h : 0 < x`', '`h : x ≤ 0`', '`h : False`'],
          answer: 0,
          explain: '`by_contra` adds the negation of the goal exactly as written, and the goal becomes `False`. Rewriting `¬x ≤ 0` as `0 < x` is a separate step, which `push Not` will do for you.',
          lean: `example (x : ℝ) (h0 : x < 0) :
    x ≤ 0 := by
  by_contra h
  guard_hyp h : ¬x ≤ 0
  exact h (le_of_lt h0)`,
        },
        {
          id: 'u6l3-06',
          type: 'choice',
          prompt: 'The goal is `⊢ ¬∃ x : ℝ, x ^ 2 < 0`. After `by_contra h`, what is `h`?',
          options: ['`h : ∃ x, x ^ 2 < 0`', '`h : ¬∃ x, x ^ 2 < 0`', '`h : ¬¬∃ x, x ^ 2 < 0`', '`h : ∀ x, x ^ 2 ≥ 0`'],
          answer: 0,
          explain: 'On a goal `¬Q`, `by_contra h` gives `h : Q` rather than a clumsy `¬¬Q`; since `¬Q` is `Q → False`, `intro h` would do the same. To finish, `obtain ⟨x, hx⟩ := h` and then `linarith [sq_nonneg x]`.',
          lean: `example : ¬∃ x : ℝ, x ^ 2 < 0 := by
  by_contra h
  guard_hyp h : ∃ x : ℝ, x ^ 2 < 0
  obtain ⟨x, hx⟩ := h
  linarith [sq_nonneg x]`,
        },
        {
          id: 'u6l3-07',
          type: 'learn',
          title: 'Pushing negations inwards',
          text: 'Negation swaps quantifiers: "not every `x` works" means "some `x` fails". Mathlib calls these facts `not_forall : (¬∀ x, p x) ↔ ∃ x, ¬p x` and `not_exists : (¬∃ x, p x) ↔ ∀ x, ¬p x`.\n\nThe tactic `push Not` applies such rules everywhere, and also turns `¬a ≤ b` into `b < a` and `¬a = b` into `a ≠ b`. Write `push Not at h` for a hypothesis; below is the state after it. Older code says `push_neg`, which still works but is now deprecated.',
          code: `example (f : ℝ → ℝ)
    (h : ¬∀ x, f x ≤ 1) :
    ∃ x, 1 < f x := by
  push Not at h
  exact h`,
          goal: `f : ℝ → ℝ
h : ∃ x, 1 < f x
⊢ ∃ x, 1 < f x`,
          lean: `example (f : ℝ → ℝ) (h : ¬∀ x, f x ≤ 1) :
    ∃ x, 1 < f x := by
  push Not at h
  exact h`,
        },
        {
          id: 'u6l3-08',
          type: 'match',
          prompt: 'Match each negation with what `push Not` turns it into.',
          pairs: [
            ['`¬∀ x, P x`', '`∃ x, ¬P x`'],
            ['`¬∃ x, P x`', '`∀ x, ¬P x`'],
            ['`¬a ≤ b`', '`b < a`'],
            ['`¬a < b`', '`b ≤ a`'],
            ['`¬a = b`', '`a ≠ b`'],
          ],
          explain: 'Quantifiers swap as the `¬` moves inside, and a negated equation is written with `≠`. Order relations flip and change sides: not `a ≤ b` means `b < a` in a linear order such as `ℝ`.',
        },
        {
          id: 'u6l3-09',
          type: 'choice',
          prompt: 'Here `h : ¬∀ ε > 0, ∃ δ > 0, δ < ε`. What is `h` after `push Not at h`?',
          options: ['`∃ ε > 0, ∀ δ > 0, ε ≤ δ`', '`∃ ε ≤ 0, ∀ δ > 0, ε ≤ δ`', '`∀ ε > 0, ∃ δ > 0, ¬δ < ε`', '`∃ ε > 0, ∀ δ ≤ 0, ε ≤ δ`'],
          answer: 0,
          explain: 'Each quantifier flips but keeps its condition: `¬(ε > 0 → Q)` is `ε > 0 ∧ ¬Q`, so `∀ ε > 0` becomes `∃ ε > 0`, and finally `¬δ < ε` becomes `ε ≤ δ`. Negating the condition to `ε ≤ 0` is a classic slip.',
          lean: `example (h : ¬∀ ε > (0 : ℝ), ∃ δ > 0, δ < ε) :
    ∃ ε > (0 : ℝ), ∀ δ > 0, ε ≤ δ := by
  push Not at h
  exact h`,
        },
        {
          id: 'u6l3-10',
          type: 'type',
          prompt: 'Type the tactic call that turns `h : ¬∃ x, f x = 0` into `h : ∀ (x : ℝ), f x ≠ 0`.',
          answer: 'push Not at h',
          accept: ['push_neg at h', 'push ¬_ at h', 'push ¬ _ at h'],
          placeholder: 'push …',
          explain: '`push Not` moves the `¬` past the `∃`, which becomes `∀`, and writes `¬f x = 0` as `f x ≠ 0`. The `at h` aims it at the hypothesis rather than the goal (the deprecated `push_neg at h` also works).',
          lean: `example (f : ℝ → ℝ) (h : ¬∃ x, f x = 0) :
    ∀ x, f x ≠ 0 := by
  push Not at h
  guard_hyp h : ∀ x, f x ≠ 0
  exact h`,
        },
        {
          id: 'u6l3-11',
          type: 'type',
          prompt: 'Lemma names describe statements. Type the name of the Mathlib lemma `(¬∀ x, p x) ↔ ∃ x, ¬p x`.',
          answer: 'not_forall',
          accept: ['Classical.not_forall'],
          placeholder: 'not_…',
          explain: 'Read the left-hand side aloud, "not, for all", and you have the name. Its partner `not_exists` says `(¬∃ x, p x) ↔ ∀ x, ¬p x`, and `push Not` uses rules like these behind the scenes.',
          lean: `example (p : ℕ → Prop) :
    (¬∀ x, p x) ↔ ∃ x, ¬p x :=
  not_forall
#check @not_forall
#check @not_exists`,
        },
        {
          id: 'u6l3-12',
          type: 'blank',
          prompt: 'A classic: if `x ≤ ε` for every `ε > 0`, then `x ≤ 0`. Suppose not, tidy the negation, and try `ε = x / 2`.',
          code: `example (x : ℝ)
    (h : ∀ ε > 0, x ≤ ε) : x ≤ 0 := by
  ___ hx
  ___ Not at hx
  specialize h (x / 2) (by linarith)
  linarith`,
          bank: ['by_contra', 'push', 'intro', 'exfalso', 'contradiction', 'use'],
          answer: ['by_contra', 'push'],
          explain: 'Unlike `exfalso`, `by_contra hx` hands you a hypothesis, `hx : ¬x ≤ 0`, which `push Not at hx` tidies to `0 < x`. Then `x / 2 > 0`, so `h` yields `x ≤ x / 2`, and `linarith` sees the contradiction with `0 < x`.',
          lean: `example (x : ℝ)
    (h : ∀ ε > 0, x ≤ ε) : x ≤ 0 := by
  by_contra hx
  push Not at hx
  specialize h (x / 2) (by linarith)
  linarith`,
        },
        {
          id: 'u6l3-13',
          type: 'order',
          prompt: 'Put the proof in order.',
          given: `example (f : ℝ → ℝ)
    (h : ¬∀ x, f x ≤ 0) :
    ∃ x, f x + 1 > 1 := by`,
          lines: ['  push Not at h', '  obtain ⟨x, hx⟩ := h', '  use x', '  linarith'],
          distractors: ['  intro x', '  exact h'],
          explain: 'A negated `∀` cannot be unpacked, so `push Not` first turns it into `h : ∃ x, 0 < f x`. Then the usual routine: unpack, reuse the witness, and let `linarith` turn `0 < f x` into `f x + 1 > 1`.',
          lean: `example (f : ℝ → ℝ) (h : ¬∀ x, f x ≤ 0) :
    ∃ x, f x + 1 > 1 := by
  push Not at h
  obtain ⟨x, hx⟩ := h
  use x
  linarith`,
        },
      ],
    },
  ],
});
