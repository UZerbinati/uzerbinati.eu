/* Unit 6 — Quantifiers. ∀ and ∃ in tactic mode (intro, application, specialize, use, obtain) and negation (exfalso, contradiction, by_contra, push Not). */
LeanCourse.unit({
  id: 'u6',
  order: 6,
  title: 'Quantifiers',
  blurb: 'For all, there exists, and not: intro, use, obtain, by_contra and push Not.',
  guide: [
    {
      title: 'Four moves',
      text: 'Almost every quantifier step is one of four moves. To **prove** `∀ x, P x`, fix an arbitrary point: `intro x`. To **use** `forall_P : ∀ x, P x`, plug in a point: `forall_P 3 : P 3`, or `specialize forall_P 3`. To **prove** `∃ x, P x`, name a witness: `use 3`, or the pair `⟨3, proof⟩`. To **use** `exists_P : ∃ x, P x`, unpack it: `obtain ⟨x, Px⟩ := exists_P` gives a fresh `x` and `Px : P x`.\n\nIn the goal view Lean writes `∀ (x : ℝ), P x` with brackets, and `∃ x, P x` with the type hidden.',
      code: `-- prove ∀:  intro x
-- use ∀:    forall_P 3
--      or:  specialize forall_P 3
-- prove ∃:  use 3   or   ⟨3, proof⟩
-- use ∃:    obtain ⟨x, Px⟩ := exists_P`,
    },
    {
      title: 'Binder shorthand',
      text: '`∀ ε > 0, P ε` is short for `∀ ε, ε > 0 → P ε`: a number, then a fact about it. So `intro ε ε_pos` takes two names, and using `x_le_all : ∀ ε > 0, x ≤ ε` needs two arguments, `x_le_all 1 one_pos` with `one_pos : 1 > 0`. Dually, `exists_Q : ∃ δ > 0, Q δ` means `∃ δ, δ > 0 ∧ Q δ`, which unpacks into three pieces: `δ`, `δ_pos : δ > 0` and `Qδ : Q δ`. The same shorthand works with `<`, `≥`, `≤` and `∈`.',
      code: `intro ε ε_pos
obtain ⟨δ, δ_pos, Qδ⟩ := exists_Q`,
    },
    {
      title: 'Negation',
      text: '`¬P` is `P → False`. `exfalso` turns any goal into `False`; `contradiction` closes a goal whose context holds `False`, or both `P` and `¬P`; `by_contra` assumes the negation of the goal and asks for `False`. Name that assumption after the negated goal: on the goal `0 < x`, `by_contra not_x_pos` adds `not_x_pos : ¬0 < x`.\n\n`push Not` moves `¬` inwards: `¬∀` becomes `∃¬`, `¬∃` becomes `∀¬`, `¬a ≤ b` becomes `b < a`. Conditions on bound variables survive: `¬∀ ε > 0, …` becomes `∃ ε > 0, ¬…`. Older code writes `push_neg`, now deprecated. Either way the hypothesis keeps its name while its statement changes, so pick a name that stays true, like `no_small_δ` below.',
      code: `-- no_small_δ : ¬∀ ε > 0, ∃ δ > 0, δ < ε
push Not at no_small_δ
-- no_small_δ : ∃ ε > 0, ∀ δ > 0, ε ≤ δ`,
    },
    {
      title: 'Automation and ∀',
      text: '`linarith` and `nlinarith` only use hypotheses built from equalities and inequalities (possibly negated, or joined by `∧`). They never plug numbers into a `∀` hypothesis for you. Do it yourself and hand over the instances: with `f_le_one : ∀ x, f x ≤ 1`, write `linarith [f_le_one 2, f_le_one 5]`.',
    },
  ],
  cheats: [
    { name: '∀', use: '∀ x : ℝ, P x', text: 'For all. Prove it with `intro x`; use `f_le_one : ∀ x, f x ≤ 1` as a function: `f_le_one 3 : f 3 ≤ 1`.' },
    { name: '∀ ε > 0', use: '∀ ε > 0, P ε', text: 'Short for `∀ ε, ε > 0 → P ε`. Introduce both parts with `intro ε ε_pos`. Also works with `<`, `≥`, `≤`, `∈`.' },
    { name: 'specialize', use: 'specialize f_le_one 3', text: 'Replaces `f_le_one : ∀ x, f x ≤ 1` by `f_le_one : f 3 ≤ 1`: same name, one instance. Several arguments are fine: `specialize x_le_all 1 one_pos`.' },
    { name: 'linarith [ ]', use: 'linarith [f_le_one 2, f_le_one 5]', text: 'Runs `linarith` with extra facts. Use it to pass instances of a `∀` hypothesis, which `linarith` never creates itself.' },
    { name: '∃', use: '∃ x : ℝ, P x', text: 'There exists. Prove it with `use` or `⟨w, proof⟩`; use `f_has_root : ∃ x, f x = 0` with `obtain`.' },
    { name: 'use', use: 'use 3', text: 'Proves an `∃` goal by giving the witness. Leaves `P 3` to prove, after trying `rfl` and the hypotheses on it.' },
    { name: '⟨w, proof⟩', use: '⟨3, by norm_num⟩', text: 'A term-mode proof of `∃ x, P x`: the witness first, then a proof that it works.' },
    { name: 'obtain (∃)', use: 'obtain ⟨x, fx_eq_zero⟩ := f_has_root', text: 'Unpacks `f_has_root : ∃ x, f x = 0` into a fresh `x` and `fx_eq_zero : f x = 0`. For `∃ δ > 0, Q δ` use three names: `⟨δ, δ_pos, Qδ⟩`.' },
    { name: 'exfalso', use: 'exfalso', text: 'Changes any goal to `False`.' },
    { name: 'contradiction', use: 'contradiction', text: 'Closes the goal when the context contains `False`, or both `P` and `¬P`.' },
    { name: 'by_contra', use: 'by_contra not_x_pos', text: 'Proof by contradiction: on the goal `0 < x`, adds `not_x_pos : ¬0 < x` and makes the goal `False`. On a goal `¬Q` it adds a proof of `Q` instead.' },
    { name: 'push Not', use: 'push Not at not_x_pos', text: 'Pushes `¬` inwards: `¬∀` to `∃¬`, `¬∃` to `∀¬`, `¬a ≤ b` to `b < a`, `¬a = b` to `a ≠ b`. Without `at` it acts on the goal. The name stays: `not_x_pos : ¬0 < x` becomes `not_x_pos : x ≤ 0`.' },
    { name: 'push_neg', use: 'push_neg at not_x_pos', text: 'The older name of `push Not`, found in most books. It still works, but current Mathlib marks it deprecated.' },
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
          text: 'A hypothesis `f_le_one : ∀ x, f x ≤ 1` is a function too: apply it to a point. `f_le_one 3 : f 3 ≤ 1`, exactly the goal below, and `f_le_one (a + b) : f (a + b) ≤ 1`. With several variables, pass several arguments: `f_additive : ∀ x y, f (x + y) = f x + f y` gives `f_additive 1 2`.\n\nTo replace `f_le_one` itself by one instance, write `specialize f_le_one 3`; afterwards `f_le_one : f 3 ≤ 1`. The name stays and the statement shrinks, so the name is still true.\n\nAutomation such as `linarith` never plugs values into a `∀` by itself. Hand it the instances: `linarith [f_le_one 2, f_le_one 5]`.',
          code: `example (f : ℝ → ℝ)
    (f_le_one : ∀ x, f x ≤ 1) :
    f 3 ≤ 1 := by
  exact f_le_one 3`,
          goal: `f : ℝ → ℝ
f_le_one : ∀ (x : ℝ), f x ≤ 1
⊢ f 3 ≤ 1`,
          lean: `example (f : ℝ → ℝ)
    (f_le_one : ∀ x, f x ≤ 1) :
    f 3 ≤ 1 := by
  exact f_le_one 3`,
        },
        {
          id: 'u6l1-05',
          type: 'choice',
          prompt: 'Which line closes this goal?',
          goal: `f : ℝ → ℝ
f_le_one : ∀ (x : ℝ), f x ≤ 1
⊢ f 3 ≤ 1`,
          options: ['`exact f_le_one 3`', '`exact f_le_one`', '`exact 3 f_le_one`', '`intro 3`'],
          answer: 0,
          explain: '`f_le_one` alone has type `∀ x, f x ≤ 1`, not `f 3 ≤ 1`: Lean will not guess the point for you. To use a `∀`, apply it to a point, function first: `f_le_one 3` is exactly the goal, while `intro` is for proving a `∀`.',
          lean: `example (f : ℝ → ℝ)
    (f_le_one : ∀ x, f x ≤ 1) :
    f 3 ≤ 1 := by
  fail_if_success exact f_le_one
  exact f_le_one 3`,
        },
        {
          id: 'u6l1-06',
          type: 'type',
          prompt: 'With `f_additive : ∀ x y : ℝ, f (x + y) = f x + f y`, type a term whose type is `f (1 + 2) = f 1 + f 2`.',
          answer: 'f_additive 1 2',
          accept: ['(f_additive 1 2)', 'f_additive (1 : ℝ) (2 : ℝ)', 'by exact f_additive 1 2'],
          placeholder: 'f_additive …',
          explain: '`∀ x y` is a function of two arguments, so `f_additive 1 2` sets `x := 1` and `y := 2`, in that order. As with `def`s in Unit 2, arguments are separated by spaces, not commas.',
          lean: `example (f : ℝ → ℝ)
    (f_additive :
      ∀ x y : ℝ, f (x + y) = f x + f y) :
    f (1 + 2) = f 1 + f 2 :=
  f_additive 1 2`,
        },
        {
          id: 'u6l1-07',
          type: 'blank',
          prompt: 'Turn `f_le_one` into the one fact you need, then let `linarith` finish.',
          code: `example (f : ℝ → ℝ)
    (f_le_one : ∀ x, f x ≤ 1) :
    f 2 + 3 ≤ 4 := by
  ___ f_le_one 2
  linarith`,
          bank: ['specialize', 'intro', 'exact', 'apply', 'use'],
          answer: ['specialize'],
          explain: '`specialize f_le_one 2` turns it into `f_le_one : f 2 ≤ 1`, an inequality `linarith` can use. `exact f_le_one 2` and `apply f_le_one 2` fail because `f 2 ≤ 1` is not the goal; `intro` and `use` are for goals that are `∀` and `∃`.',
          lean: `example (f : ℝ → ℝ)
    (f_le_one : ∀ x, f x ≤ 1) :
    f 2 + 3 ≤ 4 := by
  specialize f_le_one 2
  linarith`,
        },
        {
          id: 'u6l1-08',
          type: 'choice',
          prompt: 'Plain `linarith` fails on this goal. Which call succeeds?',
          goal: `f : ℝ → ℝ
f_le_one : ∀ (x : ℝ), f x ≤ 1
⊢ f 2 + f 5 ≤ 2`,
          options: ['`linarith [f_le_one 2, f_le_one 5]`', '`linarith [f_le_one]`', '`linarith [f_le_one 2]`', '`nlinarith`'],
          answer: 0,
          explain: '`linarith` and `nlinarith` work with (in)equalities and never look inside a `∀`, so `f_le_one` is skipped even when passed in brackets. The instances `f_le_one 2 : f 2 ≤ 1` and `f_le_one 5 : f 5 ≤ 1` are inequalities, and both are needed.',
          lean: `example (f : ℝ → ℝ)
    (f_le_one : ∀ x, f x ≤ 1) :
    f 2 + f 5 ≤ 2 := by
  fail_if_success linarith
  fail_if_success linarith [f_le_one]
  fail_if_success linarith [f_le_one 2]
  fail_if_success nlinarith
  linarith [f_le_one 2, f_le_one 5]`,
        },
        {
          id: 'u6l1-09',
          type: 'learn',
          title: 'The ∀ ε > 0 shorthand',
          text: 'Analysts write `∀ ε > 0, P ε`. Lean reads it as `∀ ε, ε > 0 → P ε`: a number, then a fact about it. So `intro ε ε_pos` introduces both; the goal after it is shown below. (`ε > 0` is `0 < ε`, hence the name `ε_pos`.)\n\nTo use `x_le_all : ∀ ε > 0, x ≤ ε` you supply both as well: `x_le_all 1 one_pos : x ≤ 1`, with `one_pos : 1 > 0`. Or let `apply x_le_all` read `ε` off the goal and leave `1 > 0` for you to prove.',
          code: `example (x : ℝ) :
    ∀ ε > 0, x - ε < x := by
  intro ε ε_pos
  linarith`,
          goal: `x ε : ℝ
ε_pos : ε > 0
⊢ x - ε < x`,
          lean: `example (x : ℝ) :
    ∀ ε > 0, x - ε < x := by
  intro ε ε_pos
  linarith`,
        },
        {
          id: 'u6l1-10',
          type: 'choice',
          prompt: 'On the goal `⊢ ∀ ε > 0, x - ε < x`, one `intro` takes two names. What is the type of the second?',
          options: ['`ε > 0`', '`x - ε < x`', '`ℝ`', '`∀ ε > 0, x - ε < x`'],
          answer: 0,
          explain: '`∀ ε > 0, Q` is shorthand for `∀ ε, ε > 0 → Q`. The first name gets the number `ε : ℝ`, the second gets the premise of the implication, `ε > 0` (so call it `ε_pos`), and the goal becomes `x - ε < x`.',
          lean: `example (x : ℝ) :
    ∀ ε > 0, x - ε < x := by
  intro ε ε_pos
  guard_hyp ε_pos : ε > 0
  linarith`,
        },
        {
          id: 'u6l1-11',
          type: 'type',
          prompt: 'The goal is `⊢ ∀ ε > 0, x - ε < x`. Type the one tactic that introduces both the number and its hypothesis, named `ε` and `ε_pos`.',
          answer: 'intro ε ε_pos',
          accept: ['intros ε ε_pos', 'rintro ε ε_pos'],
          placeholder: 'intro …',
          explain: 'One `intro` can take several names; each name peels off one `∀` or one `→`. Here there are two layers: the number `ε` and the hypothesis `ε_pos : ε > 0`.',
          lean: `example (x : ℝ) :
    ∀ ε > 0, x - ε < x := by
  intro ε ε_pos
  linarith`,
        },
        {
          id: 'u6l1-12',
          type: 'blank',
          prompt: 'Let Lean choose `ε := 1` by matching the goal; `norm_num` then proves `1 > 0`.',
          code: `example (x : ℝ)
    (x_le_all : ∀ ε > 0, x ≤ ε) :
    x ≤ 1 := by
  ___ x_le_all
  norm_num`,
          bank: ['apply', 'exact', 'intro', 'specialize', 'use'],
          answer: ['apply'],
          explain: '`apply x_le_all` matches the conclusion `x ≤ ε` with `x ≤ 1`, so `ε := 1`, and leaves the premise `1 > 0` as the new goal. `exact x_le_all` fails: `x_le_all` still needs a number and a proof before it proves `x ≤ 1`.',
          lean: `example (x : ℝ)
    (x_le_all : ∀ ε > 0, x ≤ ε) :
    x ≤ 1 := by
  apply x_le_all
  norm_num`,
        },
        {
          id: 'u6l1-13',
          type: 'order',
          prompt: 'Put the proof in order.',
          given: `example (f : ℝ → ℝ)
    (f_le_one : ∀ x, f x ≤ 1) :
    ∀ y, f y + 1 ≤ 2 := by`,
          lines: ['  intro y', '  specialize f_le_one y', '  linarith'],
          distractors: ['  use y', '  exact f_le_one y'],
          explain: 'Fix an arbitrary `y` first: you cannot specialise `f_le_one` to a `y` that does not exist yet. Then `specialize f_le_one y` gives `f y ≤ 1`, which `linarith` turns into the goal; `exact f_le_one y` fails, since `f y ≤ 1` is not `f y + 1 ≤ 2`.',
          lean: `example (f : ℝ → ℝ)
    (f_le_one : ∀ x, f x ≤ 1) :
    ∀ y, f y + 1 ≤ 2 := by
  intro y
  specialize f_le_one y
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
          text: 'A hypothesis `exists_P : ∃ x, P x` says some `x` works, but not which. You cannot apply it to a number; you unpack it, as in "let `x` be such that `P x`". `obtain ⟨x, Px⟩ := exists_P` gives a fresh `x` and `Px : P x`, the same syntax you used for `∧` in Unit 4. Name the new fact for what it says about `x`, as below, where `x_gt_two : x > 2`; the goal view shows the state right after the `obtain`.\n\n`∃ δ > 0, Q δ` is short for `∃ δ, δ > 0 ∧ Q δ`, so it unpacks into three pieces: `⟨δ, δ_pos, Qδ⟩`.',
          code: `example
    (exists_gt_two : ∃ x : ℝ, x > 2) :
    ∃ y : ℝ, y > 1 := by
  obtain ⟨x, x_gt_two⟩ := exists_gt_two
  use x
  linarith`,
          goal: `x : ℝ
x_gt_two : x > 2
⊢ ∃ y, y > 1`,
          lean: `example
    (exists_gt_two : ∃ x : ℝ, x > 2) :
    ∃ y : ℝ, y > 1 := by
  obtain ⟨x, x_gt_two⟩ := exists_gt_two
  use x
  linarith`,
        },
        {
          id: 'u6l2-09',
          type: 'choice',
          prompt: 'Here `two_has_sqrt : ∃ x, x ^ 2 = 2`, with `x : ℝ`. What does `obtain ⟨x, x_sq_eq_two⟩ := two_has_sqrt` give you?',
          options: ['`x : ℝ` and `x_sq_eq_two : x ^ 2 = 2`', 'only `two_has_sqrt : ∃ x, x ^ 2 = 2`', 'a new goal `⊢ x ^ 2 = 2`', '`x_sq_eq_two : x ^ 2 = 2` but no `x`'],
          answer: 0,
          explain: '`obtain` splits the pair: the witness becomes a new variable `x : ℝ` about which you know only `x_sq_eq_two : x ^ 2 = 2`. You do not learn which number it is, and there is nothing new to prove.',
          lean: `example
    (two_has_sqrt : ∃ x : ℝ, x ^ 2 = 2) :
    ∃ y : ℝ, y ^ 2 = 2 := by
  obtain ⟨x, x_sq_eq_two⟩ := two_has_sqrt
  exact ⟨x, x_sq_eq_two⟩`,
        },
        {
          id: 'u6l2-10',
          type: 'choice',
          prompt: 'Here `exists_pos_lt_ε : ∃ δ > 0, δ < ε`. Which line gives you `δ`, `δ_pos : δ > 0` and `δ_lt_ε : δ < ε`?',
          options: ['`obtain ⟨δ, δ_pos, δ_lt_ε⟩ := exists_pos_lt_ε`', '`obtain ⟨δ, δ_pos⟩ := exists_pos_lt_ε`', '`intro δ δ_pos δ_lt_ε`', '`use δ`'],
          answer: 0,
          explain: '`∃ δ > 0, δ < ε` means `∃ δ, δ > 0 ∧ δ < ε`, a witness and a pair of facts, and `⟨δ, δ_pos, δ_lt_ε⟩` unpacks both layers at once. With only two names, `δ_pos` would be the whole conjunction `δ > 0 ∧ δ < ε`, and its name would lie.',
          lean: `example (ε : ℝ)
    (exists_pos_lt_ε : ∃ δ > 0, δ < ε) :
    0 < ε := by
  obtain ⟨δ, δ_pos, δ_lt_ε⟩ := exists_pos_lt_ε
  linarith

-- with two names, the second is the conjunction
example (ε : ℝ)
    (exists_pos_lt_ε : ∃ δ > 0, δ < ε) :
    0 < ε := by
  obtain ⟨δ, δ_pos_and_lt_ε⟩ := exists_pos_lt_ε
  guard_hyp δ_pos_and_lt_ε : δ > 0 ∧ δ < ε
  linarith [δ_pos_and_lt_ε.1, δ_pos_and_lt_ε.2]`,
        },
        {
          id: 'u6l2-11',
          type: 'blank',
          prompt: 'Unpack the hypothesis, then reuse its witness.',
          code: `example
    (exists_gt_5 : ∃ n : ℕ, n > 5) :
    ∃ m : ℕ, m > 3 := by
  ___ ⟨n, n_gt_5⟩ := exists_gt_5
  ___ n
  omega`,
          bank: ['obtain', 'use', 'intro', 'rcases', 'specialize', 'exact'],
          answer: ['obtain', 'use'],
          explain: '`obtain` unpacks `exists_gt_5` into `n` and `n_gt_5 : n > 5`; `use n` offers that same `n` as the witness, leaving `n > 3`, which `omega` gets from `n_gt_5`. `rcases` does the same job, but its syntax is `rcases exists_gt_5 with ⟨n, n_gt_5⟩`.',
          lean: `example
    (exists_gt_5 : ∃ n : ℕ, n > 5) :
    ∃ m : ℕ, m > 3 := by
  obtain ⟨n, n_gt_5⟩ := exists_gt_5
  use n
  omega`,
        },
        {
          id: 'u6l2-12',
          type: 'order',
          prompt: 'Put the proof in order.',
          given: `example (f : ℝ → ℝ)
    (f_has_root : ∃ a, f a = 0) :
    ∃ b, f b < 1 := by`,
          lines: ['  obtain ⟨a, fa_eq_zero⟩ := f_has_root', '  use a', '  linarith'],
          distractors: ['  intro a', '  exact f_has_root'],
          explain: 'You can only `use a` once `a` exists, so unpack `f_has_root` first. After `use a` the goal is `f a < 1`, which `linarith` gets from `fa_eq_zero : f a = 0`; `exact f_has_root` fails, since it promises `f a = 0`, not `f b < 1`.',
          lean: `example (f : ℝ → ℝ)
    (f_has_root : ∃ a, f a = 0) :
    ∃ b, f b < 1 := by
  obtain ⟨a, fa_eq_zero⟩ := f_has_root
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
            ['`forall_P : ∀ x, P x`', '`specialize forall_P 3`'],
            ['`exists_P : ∃ x, P x`', '`obtain ⟨x, Px⟩ := exists_P`'],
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
          text: 'Recall from Unit 3 that `¬P` means `P → False`. Two tactics deal with impossible situations.\n\n`exfalso` replaces any goal by `False`: once you can derive a contradiction, anything follows. `contradiction` closes the goal outright when the context is visibly inconsistent, for instance a hypothesis of type `False`, or `proof_p : p` together with `not_p : ¬p`.',
          code: `example (p q : Prop) (proof_p : p)
    (not_p : ¬p) : q := by
  contradiction`,
          lean: `example (p q : Prop) (proof_p : p)
    (not_p : ¬p) : q := by
  contradiction`,
        },
        {
          id: 'u6l3-02',
          type: 'choice',
          prompt: 'Which single tactic closes this goal?',
          goal: `p q : Prop
proof_p : p
not_p : ¬p
⊢ q`,
          options: ['`contradiction`', '`exfalso`', '`assumption`', '`left`'],
          answer: 0,
          explain: '`proof_p` and `not_p` contradict each other, and `contradiction` spots exactly that pattern. `exfalso` only changes the goal to `False` and closes nothing, `assumption` has no `q` to use, and `left` needs an `∨` goal.',
          lean: `example (p q : Prop) (proof_p : p)
    (not_p : ¬p) : q := by
  fail_if_success assumption
  contradiction`,
        },
        {
          id: 'u6l3-03',
          type: 'order',
          prompt: 'Prove `q` the long way: switch the goal to `False`, then use `not_p`.',
          given: `example (p q : Prop) (proof_p : p)
    (not_p : ¬p) : q := by`,
          lines: ['  exfalso', '  apply not_p', '  exact proof_p'],
          distractors: ['  exact proof_p not_p', '  intro proof_p'],
          explain: 'After `exfalso` the goal is `False`, and since `not_p : p → False`, `apply not_p` reduces it to `p`, which is `proof_p`. Before `exfalso`, `apply not_p` fails: its conclusion `False` is not `q`.',
          lean: `example (p q : Prop) (proof_p : p)
    (not_p : ¬p) : q := by
  exfalso
  apply not_p
  exact proof_p`,
        },
        {
          id: 'u6l3-04',
          type: 'learn',
          title: 'Proof by contradiction',
          text: '`by_contra` is "suppose not": it adds the negation of the goal as a hypothesis and leaves you to prove `False`. Name it after the negated goal: `x ≤ 0` is `x_nonpos`, so below `by_contra not_x_nonpos` adds `not_x_nonpos : ¬x ≤ 0`; the goal view is the state right after it. The new hypothesis is the literal negation; a later card shows how to tidy it.\n\nIf the goal is already a negation `¬Q`, you get a proof of `Q` instead.',
          code: `example (x : ℝ) (x_neg : x < 0) :
    x ≤ 0 := by
  by_contra not_x_nonpos
  exact not_x_nonpos (le_of_lt x_neg)`,
          goal: `x : ℝ
x_neg : x < 0
not_x_nonpos : ¬x ≤ 0
⊢ False`,
          lean: `example (x : ℝ) (x_neg : x < 0) :
    x ≤ 0 := by
  by_contra not_x_nonpos
  exact not_x_nonpos (le_of_lt x_neg)`,
        },
        {
          id: 'u6l3-05',
          type: 'choice',
          prompt: 'The goal is `⊢ x ≤ 0`, with `x : ℝ`. What is the type of the hypothesis that `by_contra` adds?',
          options: ['`¬x ≤ 0`', '`0 < x`', '`x ≤ 0`', '`False`'],
          answer: 0,
          explain: '`by_contra not_x_nonpos` adds the negation of the goal exactly as written, `not_x_nonpos : ¬x ≤ 0`, and the goal becomes `False`. Rewriting `¬x ≤ 0` as `0 < x` is a separate step, which `push Not` will do for you.',
          lean: `example (x : ℝ) (x_neg : x < 0) :
    x ≤ 0 := by
  by_contra not_x_nonpos
  guard_hyp not_x_nonpos : ¬x ≤ 0
  exact not_x_nonpos (le_of_lt x_neg)`,
        },
        {
          id: 'u6l3-06',
          type: 'choice',
          prompt: 'The goal is `⊢ ¬∃ x : ℝ, x ^ 2 < 0`. What is the type of the hypothesis that `by_contra` adds?',
          options: ['`∃ x, x ^ 2 < 0`', '`¬∃ x, x ^ 2 < 0`', '`¬¬∃ x, x ^ 2 < 0`', '`∀ x, x ^ 2 ≥ 0`'],
          answer: 0,
          explain: 'On a goal `¬Q`, `by_contra` gives a proof of `Q` rather than a clumsy `¬¬Q`; since `¬Q` is `Q → False`, `intro` would do the same. To finish: `by_contra exists_sq_neg`, `obtain ⟨x, x_sq_neg⟩ := exists_sq_neg`, then `linarith [sq_nonneg x]`.',
          lean: `example : ¬∃ x : ℝ, x ^ 2 < 0 := by
  by_contra exists_sq_neg
  guard_hyp exists_sq_neg : ∃ x : ℝ, x ^ 2 < 0
  obtain ⟨x, x_sq_neg⟩ := exists_sq_neg
  linarith [sq_nonneg x]`,
        },
        {
          id: 'u6l3-07',
          type: 'learn',
          title: 'Pushing negations inwards',
          text: 'Negation swaps quantifiers: "not every `x` works" means "some `x` fails". Mathlib calls these facts `not_forall : (¬∀ x, p x) ↔ ∃ x, ¬p x` and `not_exists : (¬∃ x, p x) ↔ ∀ x, ¬p x`.\n\nThe tactic `push Not` applies such rules everywhere, and also turns `¬a ≤ b` into `b < a` and `¬a = b` into `a ≠ b`. Write `push Not at not_f_le_one` for a hypothesis; below is the state after it. The statement changes but the name stays, so choose one that stays true: `f` is still not below `1` everywhere. Older code says `push_neg`, which still works but is now deprecated.',
          code: `example (f : ℝ → ℝ)
    (not_f_le_one : ¬∀ x, f x ≤ 1) :
    ∃ x, 1 < f x := by
  push Not at not_f_le_one
  exact not_f_le_one`,
          goal: `f : ℝ → ℝ
not_f_le_one : ∃ x, 1 < f x
⊢ ∃ x, 1 < f x`,
          lean: `example (f : ℝ → ℝ)
    (not_f_le_one : ¬∀ x, f x ≤ 1) :
    ∃ x, 1 < f x := by
  push Not at not_f_le_one
  exact not_f_le_one`,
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
          prompt: 'Here `no_small_δ : ¬∀ ε > 0, ∃ δ > 0, δ < ε`. What is its statement after `push Not at no_small_δ`?',
          options: ['`∃ ε > 0, ∀ δ > 0, ε ≤ δ`', '`∃ ε ≤ 0, ∀ δ > 0, ε ≤ δ`', '`∀ ε > 0, ∃ δ > 0, ¬δ < ε`', '`∃ ε > 0, ∀ δ ≤ 0, ε ≤ δ`'],
          answer: 0,
          explain: 'Each quantifier flips but keeps its condition: `¬(ε > 0 → Q)` is `ε > 0 ∧ ¬Q`, so `∀ ε > 0` becomes `∃ ε > 0`, and finally `¬δ < ε` becomes `ε ≤ δ`. Negating the condition to `ε ≤ 0` is a classic slip.',
          lean: `example
    (no_small_δ :
      ¬∀ ε > (0 : ℝ), ∃ δ > 0, δ < ε) :
    ∃ ε > (0 : ℝ), ∀ δ > 0, ε ≤ δ := by
  push Not at no_small_δ
  exact no_small_δ`,
        },
        {
          id: 'u6l3-10',
          type: 'type',
          prompt: 'Type the tactic call that turns `f_no_root : ¬∃ x, f x = 0` into `f_no_root : ∀ (x : ℝ), f x ≠ 0`.',
          answer: 'push Not at f_no_root',
          accept: ['push_neg at f_no_root', 'push ¬_ at f_no_root', 'push ¬ _ at f_no_root'],
          placeholder: 'push …',
          explain: '`push Not` moves the `¬` past the `∃`, which becomes `∀`, and writes `¬f x = 0` as `f x ≠ 0`. The `at f_no_root` aims it at the hypothesis rather than the goal; its name stays, and is still true (the deprecated `push_neg at f_no_root` also works).',
          lean: `example (f : ℝ → ℝ)
    (f_no_root : ¬∃ x, f x = 0) :
    ∀ x, f x ≠ 0 := by
  push Not at f_no_root
  guard_hyp f_no_root : ∀ x, f x ≠ 0
  exact f_no_root`,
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
    (x_le_all : ∀ ε > 0, x ≤ ε) :
    x ≤ 0 := by
  ___ not_x_nonpos
  ___ Not at not_x_nonpos
  specialize x_le_all (x / 2)
    (by linarith)
  linarith`,
          bank: ['by_contra', 'push', 'intro', 'exfalso', 'contradiction', 'use'],
          answer: ['by_contra', 'push'],
          explain: 'Unlike `exfalso`, `by_contra` hands you a hypothesis, `not_x_nonpos : ¬x ≤ 0`, which `push Not` tidies to `0 < x` under the same, still true, name. Then `x / 2 > 0`, so `x_le_all` yields `x ≤ x / 2`, and `linarith` sees the contradiction with `0 < x`.',
          lean: `example (x : ℝ)
    (x_le_all : ∀ ε > 0, x ≤ ε) :
    x ≤ 0 := by
  by_contra not_x_nonpos
  push Not at not_x_nonpos
  specialize x_le_all (x / 2)
    (by linarith)
  linarith`,
        },
        {
          id: 'u6l3-13',
          type: 'order',
          prompt: 'Put the proof in order.',
          given: `example (f : ℝ → ℝ)
    (not_f_nonpos : ¬∀ x, f x ≤ 0) :
    ∃ x, f x + 1 > 1 := by`,
          lines: ['  push Not at not_f_nonpos', '  obtain ⟨x, fx_pos⟩ := not_f_nonpos', '  use x', '  linarith'],
          distractors: ['  intro x', '  exact not_f_nonpos'],
          explain: 'A negated `∀` cannot be unpacked, so `push Not` first turns it into `not_f_nonpos : ∃ x, 0 < f x`, a new statement under the same name. Then the usual routine: unpack, reuse the witness, and let `linarith` turn `fx_pos : 0 < f x` into `f x + 1 > 1`.',
          lean: `example (f : ℝ → ℝ)
    (not_f_nonpos : ¬∀ x, f x ≤ 0) :
    ∃ x, f x + 1 > 1 := by
  push Not at not_f_nonpos
  obtain ⟨x, fx_pos⟩ := not_f_nonpos
  use x
  linarith`,
        },
      ],
    },
  ],
});
