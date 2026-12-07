/* Unit 8 — Mathlib for analysts. Reading and guessing lemma names, #check, exact? and apply?;
   sets ({x | p x}, ∈, ⊆, ∩, ∪, ext); and ε–N limits of sequences. */
LeanCourse.unit({
  id: 'u8',
  order: 8,
  title: 'Mathlib for analysts',
  blurb: 'Guess lemma names, let Lean search, work with sets, and prove an ε–N limit.',
  guide: [
    {
      title: 'Guessing a name',
      text: 'Mathlib has far too many lemmas to memorise, but their names are built from their statements, so you can usually **guess** them. Read a name as the conclusion first, then `_of_`, then the hypotheses in order. Obvious hypotheses, like the two positivity facts behind `mul_pos`, are left out.\n\nCommon words: `pos` is `0 < _`, `nonneg` is `0 ≤ _`, `lt` is `<`, `le` is `≤`, `abs` is `|_|`, `sq` is `_ ^ 2`, `comm` is commutativity. This course names hypotheses with the same words (`x_pos : 0 < x`, `a_lt_b : a < b`), so a proof such as `le_of_lt a_lt_b` reads almost as English.',
      code: `mul_pos : 0 < a → 0 < b →
    0 < a * b
le_of_lt : a < b → a ≤ b
lt_of_lt_of_le :
    a < b → b ≤ c → a < c
abs_nonneg a : 0 ≤ |a|`,
    },
    {
      title: 'Asking Lean',
      text: '`#check le_of_lt` prints a lemma\'s statement. Arguments in `( )` are explicit (you pass them), those in `{ }` are implicit (Lean infers them), and those in `[ ]` are class arguments you can skim past.\n\nWhen guessing fails, write `exact?` where the proof goes. It searches the library and suggests an `exact …` line that closes the goal. `apply?` also suggests lemmas that only make progress, as `refine …` lines. Either way, replace the search with its suggestion.',
      code: `example (x y : ℝ) (x_pos : 0 < x)
    (y_pos : 0 < y) : 0 < x * y := by
  exact?`,
    },
    {
      title: 'Sets are logic',
      text: '`Set ℝ` is the type of sets of reals, and `{x | p x}` builds one from a property. Underneath, every set statement is a logical one, so the tactics you already know handle them: `intro` for `⊆`, `obtain` and `⟨_, _⟩` for `∩`, `left`, `right` and `rcases` for `∪`, and `ext` to prove two sets equal.',
      code: `x ∈ {y | p y}  -- p x
x ∈ s ∩ t      -- x ∈ s ∧ x ∈ t
x ∈ s ∪ t      -- x ∈ s ∨ x ∈ t
s ⊆ t   -- ∀ x, x ∈ s → x ∈ t
s = t   -- ext x: x ∈ s ↔ x ∈ t`,
    },
    {
      title: 'Limits',
      text: 'The ε–N definition of `a n → l` reads exactly as on paper. To **prove** it, follow the quantifiers left to right: `intro ε ε_pos`, `use N`, `intro n n_ge_N`, then estimate. To **use** a hypothesis `a_to_l : ConvergesTo a l`, apply it: `a_to_l ε ε_pos` gives the `∃`, and `obtain` unpacks it.\n\nMathlib itself writes limits with filters, `Tendsto a atTop (𝓝 l)`. The lemma `Metric.tendsto_atTop` turns that into the same ε–N shape with `dist (a n) l`, and `Real.dist_eq` says `dist x y = |x - y|`.',
      code: `def ConvergesTo (a : ℕ → ℝ) (l : ℝ) :
    Prop :=
  ∀ ε > 0, ∃ N, ∀ n ≥ N,
    |a n - l| < ε`,
    },
  ],
  cheats: [
    { name: 'lemma names', use: 'lt_of_lt_of_le a_lt_b b_le_c', text: 'A name spells its statement: conclusion first, hypotheses after `_of_`. `pos` is `0 < _`, `nonneg` is `0 ≤ _`, `lt` is `<`, `le` is `≤`, `abs` is `|_|`.' },
    { name: '#check', use: '#check le_of_lt', text: 'Prints a lemma\'s statement. Arguments in `( )` are explicit, in `{ }` implicit (inferred by Lean), in `[ ]` class arguments.' },
    { name: 'exact?', use: 'exact?', text: 'Searches the library for a term that closes the goal and suggests an `exact …` line. Replace `exact?` with the suggestion. Fails if nothing closes the goal.' },
    { name: 'apply?', use: 'apply?', text: 'Like `exact?`, but also suggests lemmas that leave new goals, as `refine …` lines with `?_` holes. A search tool, never part of a finished proof.' },
    { name: 'Set', use: '{x : ℝ | 0 < x}', text: '`Set ℝ` is the type of sets of reals; set-builder notation makes one from a property. `a ∈ s` is a proposition.' },
    { name: 'Set.mem_ofPred_eq', use: 'rw [Set.mem_ofPred_eq] at x_mem', text: 'Rewrites `a ∈ {x | p x}` to `p a`. Older material calls it `Set.mem_setOf_eq`, a name that is now deprecated.' },
    { name: '⊆', use: 'intro x x_mem_s', text: '`s ⊆ t` means `∀ x, x ∈ s → x ∈ t`, so prove it with `intro x x_mem_s`. Use a hypothesis `s_sub_t : s ⊆ t` as a function: `s_sub_t x_mem_s : x ∈ t`.' },
    { name: '∩ and ∪', use: 'obtain ⟨x_mem_s, x_mem_t⟩ := x_mem_inter', text: '`x ∈ s ∩ t` is `x ∈ s ∧ x ∈ t` and `x ∈ s ∪ t` is `x ∈ s ∨ x ∈ t`: take them apart with `obtain`, `x_mem_inter.1` or `rcases`, and build them with `⟨_, _⟩`, `left` or `right`. Likewise `x ∉ s` is `¬(x ∈ s)`.' },
    { name: 'ext', use: 'ext x', text: 'Turns a goal `s = t` between sets into `x ∈ s ↔ x ∈ t` for a fresh `x`. Follow with `constructor`.' },
    { name: '|x|', use: 'abs_nonneg x : 0 ≤ |x|', text: 'Absolute value, typed with the `|` key. Useful lemmas: `abs_nonneg`, `abs_zero`, `abs_sub_comm`, `abs_mul`.' },
    { name: 'ε–N limit', use: '∀ ε > 0, ∃ N, ∀ n ≥ N, |a n - l| < ε', text: 'Convergence of `a` to `l`. Prove it with `intro ε ε_pos`, `use N`, `intro n n_ge_N`; use a hypothesis `a_to_l` of this shape as `a_to_l ε ε_pos`.' },
    { name: 'Metric.tendsto_atTop', use: 'rw [Metric.tendsto_atTop]', text: 'Turns Mathlib\'s `Tendsto u atTop (𝓝 a)` into `∀ ε > 0, ∃ N, ∀ n ≥ N, dist (u n) a < ε`. On `ℝ`, `Real.dist_eq` rewrites `dist x y` to `|x - y|`.' },
  ],
  lessons: [
    // ------------------------------------------------------------------
    {
      id: 'u8l1',
      title: 'Finding lemmas',
      items: [
        {
          id: 'u8l1-01',
          type: 'learn',
          title: 'Names are statements',
          text: 'Mathlib has hundreds of thousands of lemmas. Nobody memorises them; people **guess** them, because a name spells out its statement.\n\nRead the conclusion first. `mul_pos` says a product (`mul`) is positive (`pos`, meaning `0 < _`). Hypotheses come after `_of_`: `le_of_lt` concludes `≤` from `<`. When they are the obvious ones, as for `mul_pos`, the name leaves them out.',
          code: `mul_pos : 0 < a → 0 < b →
    0 < a * b
le_of_lt : a < b → a ≤ b`,
          lean: `example (a b : ℝ) (a_pos : 0 < a)
    (b_pos : 0 < b) : 0 < a * b :=
  mul_pos a_pos b_pos

example (a b : ℝ) (a_lt_b : a < b) :
    a ≤ b :=
  le_of_lt a_lt_b`,
        },
        {
          id: 'u8l1-02',
          type: 'match',
          prompt: 'Match each word that appears in lemma names with what it means.',
          pairs: [
            ['`pos`', '`0 < x`'],
            ['`nonneg`', '`0 ≤ x`'],
            ['`lt`', '`x < y`'],
            ['`le`', '`x ≤ y`'],
            ['`abs`', '`|x|`'],
          ],
          explain: 'With this vocabulary you can read names you have never seen: `abs_nonneg` must say `0 ≤ |x|`, and `sq_nonneg` must say `0 ≤ x ^ 2`. Both exist, exactly as named. This course names hypotheses with the same words, as in `x_pos : 0 < x` and `a_le_b : a ≤ b`.',
        },
        {
          id: 'u8l1-03',
          type: 'choice',
          prompt: 'Using the naming convention, what does `mul_nonneg` say?',
          options: ['`0 ≤ a → 0 ≤ b → 0 ≤ a * b`', '`0 < a → 0 < b → 0 < a * b`', '`0 ≤ a * b → 0 ≤ a`', '`a * b = b * a`'],
          answer: 0,
          explain: 'The conclusion is that a product (`mul`) is `nonneg`: `0 ≤ a * b`, from both factors being nonnegative. The strict version with `<` is `mul_pos`, and commutativity is `mul_comm`.',
          lean: `example (a b : ℝ) (a_nonneg : 0 ≤ a)
    (b_nonneg : 0 ≤ b) : 0 ≤ a * b :=
  mul_nonneg a_nonneg b_nonneg`,
        },
        {
          id: 'u8l1-04',
          type: 'choice',
          prompt: 'Which name fits `a < b → b ≤ c → a < c`?',
          options: ['`lt_of_lt_of_le`', '`lt_of_le_of_lt`', '`le_of_lt_of_le`', '`lt_trans`'],
          answer: 0,
          explain: 'Conclusion first (`lt`, for `a < c`), then the hypotheses in order after `_of_`: `lt` for `a < b`, then `le` for `b ≤ c`. `lt_of_le_of_lt` takes them the other way round, and `lt_trans` needs two strict inequalities. Named the same way, the proof reads `lt_of_lt_of_le a_lt_b b_le_c`.',
          lean: `example (a b c : ℝ) (a_lt_b : a < b)
    (b_le_c : b ≤ c) : a < c :=
  lt_of_lt_of_le a_lt_b b_le_c`,
        },
        {
          id: 'u8l1-05',
          type: 'learn',
          title: '#check and arguments',
          text: '`#check` followed by a lemma name prints its full statement, arguments included.\n\nArguments in `( )` are **explicit**: you pass them. Arguments in `{ }` are **implicit**: Lean works them out from the others. Class arguments in `[ ]` you can skim past. For `le_of_lt` Lean prints roughly the following (line breaks vary; `hab` is Mathlib\'s short name for a proof of `a < b`), so you write `le_of_lt a_lt_b`, never `le_of_lt a b a_lt_b`.',
          code: `#check le_of_lt
-- le_of_lt.{u_1} {α : Type u_1}
--   [Preorder α] {a b : α}
--   (hab : a < b) : a ≤ b`,
          lean: `#check le_of_lt

example (x : ℝ) (x_lt_one : x < 1) :
    x ≤ 1 :=
  le_of_lt x_lt_one`,
        },
        {
          id: 'u8l1-06',
          type: 'choice',
          prompt: '`add_comm` takes `a` and `b` explicitly and states `a + b = b + a`. For `x y : ℝ`, what does `add_comm x y` prove?',
          options: ['`x + y = y + x`', '`y + x = x + y`', '`∀ a b, a + b = b + a`', '`x + y`'],
          answer: 0,
          explain: 'Explicit arguments are substituted into the statement in order, `a := x` and `b := y`, which is why `rw [add_comm x y]` rewrites exactly `x + y`. Bare `add_comm`, with no arguments, is the general `∀` statement.',
          lean: `example (x y : ℝ) : x + y = y + x :=
  add_comm x y

example (x y : ℝ) : y + x = x + y := by
  fail_if_success exact add_comm x y
  exact add_comm y x`,
        },
        {
          id: 'u8l1-07',
          type: 'choice',
          prompt: '`abs_nonneg` takes one explicit argument: `abs_nonneg a : 0 ≤ |a|`. Which term proves `0 ≤ |x - 1|`?',
          options: ['`abs_nonneg (x - 1)`', '`abs_nonneg x - 1`', '`abs_nonneg x`', '`abs_nonneg`'],
          answer: 0,
          explain: 'Compound arguments need brackets: application binds tighter than `-`, so `abs_nonneg x - 1` means `(abs_nonneg x) - 1`, which is nonsense. `abs_nonneg x` proves `0 ≤ |x|`, and bare `abs_nonneg` still waits for its argument.',
          lean: `example (x : ℝ) : 0 ≤ |x - 1| :=
  abs_nonneg (x - 1)

example (x : ℝ) : 0 ≤ |x - 1| := by
  fail_if_success exact abs_nonneg x
  exact abs_nonneg (x - 1)`,
        },
        {
          id: 'u8l1-08',
          type: 'blank',
          prompt: 'In lemma names, `^` is `pow`. Guess the lemma that finishes this proof; its second argument is the exponent.',
          code: `example (x : ℝ) (x_pos : 0 < x) :
    0 < x ^ 3 := by
  exact ___ x_pos 3`,
          bank: ['pow_pos', 'pow_nonneg', 'mul_pos', 'sq_nonneg', 'abs_nonneg'],
          answer: ['pow_pos'],
          explain: 'The goal says a power (`pow`) is positive (`pos`): `pow_pos x_pos 3 : 0 < x ^ 3`, and it works for any exponent. `pow_nonneg` wants `0 ≤ x` and only gives `0 ≤ x ^ 3`; `mul_pos` is about products, `sq_nonneg` about squares.',
          lean: `example (x : ℝ) (x_pos : 0 < x) :
    0 < x ^ 3 := by
  exact pow_pos x_pos 3`,
        },
        {
          id: 'u8l1-09',
          type: 'type',
          prompt: 'Guess the Mathlib name of `0 ≤ a → 0 ≤ b → 0 ≤ a + b`.',
          answer: 'add_nonneg',
          accept: ['Left.add_nonneg', 'Right.add_nonneg'],
          placeholder: 'lemma name',
          explain: 'A sum (`add`) that is nonnegative (`nonneg`). When the hypotheses are the obvious ones, as here, the name leaves them out; `_of_` appears when they need saying, as in `le_of_lt`.',
          lean: `example (a b : ℝ) (a_nonneg : 0 ≤ a)
    (b_nonneg : 0 ≤ b) : 0 ≤ a + b :=
  add_nonneg a_nonneg b_nonneg`,
        },
        {
          id: 'u8l1-10',
          type: 'learn',
          title: 'Let Lean search',
          text: 'When you cannot guess a name, write `exact?` where the proof should go. Lean searches the library for a lemma that closes the goal, using your hypotheses, and answers **Try this** with an `exact …` line. Click (or tap) it and the suggestion replaces `exact?`.\n\nIf nothing closes the goal, `exact?` fails with "could not close the goal". Then try `apply?`: it also lists lemmas that only make progress, as `refine …` lines that leave new goals.',
          code: `example (x y : ℝ) (x_lt_y : x < y) :
    x ≤ y := by
  exact?`,
          lean: `example (x y : ℝ) (x_lt_y : x < y) :
    x ≤ y := by
  exact?`,
        },
        {
          id: 'u8l1-11',
          type: 'choice',
          prompt: '`exact?` found a proof and printed a suggestion. What should you do with the `exact?` line?',
          options: ['Replace it with the suggested line', 'Leave it: it already proves the goal', 'Delete it: the goal is closed now', 'Keep it, add the suggestion below it'],
          answer: 0,
          explain: '`exact?` redoes the whole library search every time the file is checked, which is slow, and a later Mathlib may find something else or nothing. The suggested line is a fast, stable proof; deleting `exact?` leaves the goal unproved, and any line after it finds no goal to work on.',
          lean: `example (x : ℝ) (x_lt_one : x < 1) :
    x ≤ 1 := by
  exact le_of_lt x_lt_one`,
        },
        {
          id: 'u8l1-12',
          type: 'type',
          prompt: '`exact?` reports that it could not close the goal. Type the search tactic that also shows partial suggestions.',
          answer: 'apply?',
          placeholder: 'tactic',
          explain: '`apply?` lists lemmas whose conclusion matches the goal even when they leave hypotheses to prove, written as `refine …` with `?_` holes; each `?_` becomes a new goal for you. Like `exact?`, it is a search tool, never part of a finished proof.',
          noLean: '`apply?` always leaves the goal admitted, so it cannot appear in a snippet that must compile cleanly.',
        },
        {
          id: 'u8l1-13',
          type: 'order',
          prompt: 'Put the proof in order. Work backwards from the goal `a ≤ c`.',
          given: `example (a b c : ℝ) (a_lt_b : a < b)
    (b_le_c : b ≤ c) : a ≤ c := by`,
          lines: ['  apply le_of_lt', '  apply lt_of_lt_of_le a_lt_b', '  exact b_le_c'],
          distractors: ['  exact le_of_lt a_lt_b', '  apply lt_of_le_of_lt a_lt_b'],
          explain: 'Each `apply` trades the goal for the lemma\'s remaining hypotheses: `apply le_of_lt` turns `a ≤ c` into `a < c`, and `apply lt_of_lt_of_le a_lt_b` leaves only `b ≤ c`, which is `b_le_c`. The distractors fail because `le_of_lt a_lt_b` proves `a ≤ b`, and `lt_of_le_of_lt` wants `a ≤ b` first.',
          lean: `example (a b c : ℝ) (a_lt_b : a < b)
    (b_le_c : b ≤ c) : a ≤ c := by
  apply le_of_lt
  apply lt_of_lt_of_le a_lt_b
  exact b_le_c`,
        },
      ],
    },
    // ------------------------------------------------------------------
    {
      id: 'u8l2',
      title: 'Sets in Mathlib',
      items: [
        {
          id: 'u8l2-01',
          type: 'learn',
          title: 'Sets from properties',
          text: '`Set ℝ` is the type of sets of real numbers. Set-builder notation works as on paper: `{x : ℝ | 0 < x}` is the set of positive reals, and `a ∈ s` is the proposition "`a` belongs to `s`".\n\nMembership in `{x | p x}` is, by definition, just `p a`. The lemma `Set.mem_ofPred_eq` rewrites one into the other. (Older tutorials call it `Set.mem_setOf_eq`; that name is deprecated.)',
          code: `example :
    (2 : ℝ) ∈ {x : ℝ | 0 < x} := by
  rw [Set.mem_ofPred_eq]
  norm_num`,
          lean: `example :
    (2 : ℝ) ∈ {x : ℝ | 0 < x} := by
  rw [Set.mem_ofPred_eq]
  norm_num`,
        },
        {
          id: 'u8l2-02',
          type: 'choice',
          prompt: 'What is the type of `{x : ℝ | x ^ 2 < 2}`?',
          options: ['`Set ℝ`', '`ℝ`', '`Prop`', '`ℝ → Bool`'],
          answer: 0,
          explain: 'Set-builder notation builds a **set** of reals, so its type is `Set ℝ`. The condition `x ^ 2 < 2` inside is a `Prop`, but the braces collect all the `x` that satisfy it.',
          lean: `#check ({x : ℝ | x ^ 2 < 2} : Set ℝ)`,
        },
        {
          id: 'u8l2-03',
          type: 'choice',
          prompt: 'Unfold the definition: `(3 : ℝ) ∈ {x : ℝ | 2 < x}` is the statement…',
          options: ['`2 < 3`', '`3 < 2`', '`2 < x`', '`{3} ⊆ ℝ`'],
          answer: 0,
          explain: 'Membership in `{x | p x}` plugs the element into the property: here `p 3`, that is `2 < 3`. The `x` is only a placeholder inside the braces, so it never survives into the statement.',
          lean: `example : (3 : ℝ) ∈ {x : ℝ | 2 < x} ↔
    (2 : ℝ) < 3 :=
  Iff.rfl

example : (3 : ℝ) ∈ {x : ℝ | 2 < x} := by
  rw [Set.mem_ofPred_eq]
  norm_num`,
        },
        {
          id: 'u8l2-04',
          type: 'blank',
          prompt: 'Rewrite the membership so that `linarith` can finish.',
          code: `example (x : ℝ) (one_lt_x : 1 < x) :
    x ∈ {y : ℝ | 0 < y} := by
  rw [___]
  linarith`,
          bank: ['Set.mem_ofPred_eq', 'Set.subset_def', 'Set.mem_inter_iff', 'sub_self'],
          answer: ['Set.mem_ofPred_eq'],
          explain: 'After the rewrite the goal is plain arithmetic, `0 < x`, which `linarith` gets from `one_lt_x`. `Set.mem_inter_iff` is about `∩` and `Set.subset_def` about `⊆`; neither pattern occurs in this goal, so `rw` would fail with them.',
          lean: `example (x : ℝ) (one_lt_x : 1 < x) :
    x ∈ {y : ℝ | 0 < y} := by
  rw [Set.mem_ofPred_eq]
  linarith`,
        },
        {
          id: 'u8l2-05',
          type: 'learn',
          title: 'Subsets, ∩ and ∪',
          text: '`s ⊆ t` means `∀ x, x ∈ s → x ∈ t`, so you start exactly as for a `∀` and an `→`: `intro x x_mem_s`. A hypothesis `s_sub_t : s ⊆ t` works like a function: `s_sub_t x_mem_s : x ∈ t`.\n\nUnderneath, `∩` is `∧`, `∪` is `∨`, and `x ∉ s` is `¬(x ∈ s)`. So `x_mem_inter.1`, `obtain ⟨x_mem_s, x_mem_t⟩ := x_mem_inter`, `⟨_, _⟩`, `left`, `right` and `rcases` all work on membership in `∩` and `∪`. After `intro x x_mem_inter` below, the goal state is:',
          code: `example (s t : Set ℝ) :
    s ∩ t ⊆ s := by
  intro x x_mem_inter
  exact x_mem_inter.1`,
          goal: `s t : Set ℝ
x : ℝ
x_mem_inter : x ∈ s ∩ t
⊢ x ∈ s`,
          lean: `example (s t : Set ℝ) :
    s ∩ t ⊆ s := by
  intro x x_mem_inter
  exact x_mem_inter.1`,
        },
        {
          id: 'u8l2-06',
          type: 'match',
          prompt: 'Match each set statement with the logic it unfolds to.',
          pairs: [
            ['`x ∈ s ∩ t`', '`x ∈ s ∧ x ∈ t`'],
            ['`x ∈ s ∪ t`', '`x ∈ s ∨ x ∈ t`'],
            ['`s ⊆ t`', '`∀ x, x ∈ s → x ∈ t`'],
            ['`x ∈ {y | p y}`', '`p x`'],
            ['`x ∉ s`', '`¬(x ∈ s)`'],
          ],
          explain: 'Intersection is "and", union is "or", inclusion is "for all, implies", and `∉` is "not". That is why sets need almost no new tactics: once you see the logic underneath, the tactics from units 4 and 6 do the work.',
        },
        {
          id: 'u8l2-07',
          type: 'choice',
          prompt: 'Which tactic is the natural first step here?',
          code: `example :
    {x : ℝ | 1 < x} ⊆
      {x : ℝ | 0 < x} := by`,
          options: ['`intro x one_lt_x`', '`ext x`', '`constructor`', '`left`'],
          answer: 0,
          explain: 'An inclusion is a `∀` followed by an `→`, so `intro x one_lt_x` gives you a point `x` and the fact that it lies in the first set, which by definition says `1 < x`. `ext` is for equalities of sets, and `constructor` and `left` need an `∧`, `↔` or `∨`.',
          lean: `example :
    {x : ℝ | 1 < x} ⊆
      {x : ℝ | 0 < x} := by
  intro x one_lt_x
  rw [Set.mem_ofPred_eq] at one_lt_x
  rw [Set.mem_ofPred_eq]
  linarith`,
        },
        {
          id: 'u8l2-08',
          type: 'blank',
          prompt: 'Swap the two halves of an intersection.',
          code: `example (s t : Set ℝ) :
    s ∩ t ⊆ t ∩ s := by
  intro x x_mem_inter
  ___ ⟨x_mem_s, x_mem_t⟩ :=
    x_mem_inter
  exact ⟨___, ___⟩`,
          bank: ['obtain', 'x_mem_t', 'x_mem_s', 'rcases', 'intro', 'x_mem_inter'],
          answer: ['obtain', 'x_mem_t', 'x_mem_s'],
          explain: '`x_mem_inter : x ∈ s ∩ t` is an `∧` underneath, so `obtain` splits it into `x_mem_s : x ∈ s` and `x_mem_t : x ∈ t` (`rcases` would need `with`, not `:=`). The goal `x ∈ t ∩ s` wants the `t` part first: `⟨x_mem_t, x_mem_s⟩`.',
          lean: `example (s t : Set ℝ) :
    s ∩ t ⊆ t ∩ s := by
  intro x x_mem_inter
  obtain ⟨x_mem_s, x_mem_t⟩ :=
    x_mem_inter
  exact ⟨x_mem_t, x_mem_s⟩`,
        },
        {
          id: 'u8l2-09',
          type: 'choice',
          prompt: 'Which tactic is the right next step?',
          goal: `s t : Set ℝ
x : ℝ
x_mem_s : x ∈ s
⊢ x ∈ s ∪ t`,
          options: ['`left`', '`right`', '`exact x_mem_s`', '`ext x`'],
          answer: 0,
          explain: '`x ∈ s ∪ t` is `x ∈ s ∨ x ∈ t`, so pick the side you can prove: `left` leaves `x ∈ s`, closed by `exact x_mem_s`, while `right` leaves `x ∈ t`, which you cannot prove. `exact x_mem_s` alone fails, since `x_mem_s` proves `x ∈ s`, not the disjunction.',
          lean: `example (s t : Set ℝ) : s ⊆ s ∪ t := by
  intro x x_mem_s
  fail_if_success exact x_mem_s
  left
  exact x_mem_s`,
        },
        {
          id: 'u8l2-10',
          type: 'type',
          prompt: 'Type the first tactic for the goal `s ∩ t ⊆ t`, calling the point `x` and its membership proof `x_mem_inter`.',
          answer: 'intro x x_mem_inter',
          accept: ['rintro x x_mem_inter', 'intros x x_mem_inter', 'intro x; intro x_mem_inter'],
          placeholder: 'tactic',
          explain: '`⊆` unfolds to `∀ x, x ∈ s ∩ t → x ∈ t`, so one `intro` with two names brings in both the point and the hypothesis. Then `exact x_mem_inter.2` finishes, since `x_mem_inter` is an `∧` underneath.',
          lean: `example (s t : Set ℝ) : s ∩ t ⊆ t := by
  intro x x_mem_inter
  exact x_mem_inter.2`,
        },
        {
          id: 'u8l2-11',
          type: 'learn',
          title: 'Equal sets: ext',
          text: 'Two sets are equal when they have the same elements. `ext x` turns a goal `s = t` into `x ∈ s ↔ x ∈ t` for a fresh `x`, and `constructor` splits the `↔` into its two directions. After `ext x` below, the goal state is:',
          code: `example (s : Set ℝ) :
    s ∩ s = s := by
  ext x
  constructor
  · intro x_mem_inter
    exact x_mem_inter.1
  · intro x_mem_s
    exact ⟨x_mem_s, x_mem_s⟩`,
          goal: `s : Set ℝ
x : ℝ
⊢ x ∈ s ∩ s ↔ x ∈ s`,
          lean: `example (s : Set ℝ) :
    s ∩ s = s := by
  ext x
  constructor
  · intro x_mem_inter
    exact x_mem_inter.1
  · intro x_mem_s
    exact ⟨x_mem_s, x_mem_s⟩`,
        },
        {
          id: 'u8l2-12',
          type: 'blank',
          prompt: 'Fill in the two tactics that set up a proof that two sets are equal.',
          code: `example (s t : Set ℝ) :
    s ∩ t = t ∩ s := by
  ___ x
  ___
  · intro x_mem_inter
    exact ⟨x_mem_inter.2, x_mem_inter.1⟩
  · intro x_mem_inter
    exact ⟨x_mem_inter.2, x_mem_inter.1⟩`,
          bank: ['ext', 'constructor', 'intro', 'funext', 'left', 'apply'],
          answer: ['ext', 'constructor'],
          explain: '`ext x` reduces `s ∩ t = t ∩ s` to `x ∈ s ∩ t ↔ x ∈ t ∩ s`, and `constructor` splits the `↔` into the two bullets. `intro x` fails because an equation is not a `∀`, and `left` needs an `∨`.',
          lean: `example (s t : Set ℝ) :
    s ∩ t = t ∩ s := by
  ext x
  constructor
  · intro x_mem_inter
    exact ⟨x_mem_inter.2, x_mem_inter.1⟩
  · intro x_mem_inter
    exact ⟨x_mem_inter.2, x_mem_inter.1⟩`,
        },
        {
          id: 'u8l2-13',
          type: 'order',
          prompt: 'If `s` and `t` both lie inside `u`, so does `s ∪ t`. Put the proof in order.',
          given: `example (s t u : Set ℝ)
    (s_sub_u : s ⊆ u)
    (t_sub_u : t ⊆ u) : s ∪ t ⊆ u := by`,
          lines: ['  intro x x_mem', '  rcases x_mem with x_mem_s | x_mem_t', '  · exact s_sub_u x_mem_s', '  · exact t_sub_u x_mem_t'],
          distractors: ['  ext x', '  · exact s_sub_u x_mem_t'],
          explain: '`intro` the point, then `rcases` splits the `∨` hidden in `x_mem : x ∈ s ∪ t`. An inclusion is a function: `s_sub_u x_mem_s : x ∈ u`, but `s_sub_u x_mem_t` fails, as `s_sub_u` needs a proof of `x ∈ s`. `ext` is for equalities, not inclusions.',
          lean: `example (s t u : Set ℝ)
    (s_sub_u : s ⊆ u)
    (t_sub_u : t ⊆ u) : s ∪ t ⊆ u := by
  intro x x_mem
  rcases x_mem with x_mem_s | x_mem_t
  · exact s_sub_u x_mem_s
  · exact t_sub_u x_mem_t`,
        },
      ],
    },
    // ------------------------------------------------------------------
    {
      id: 'u8l3',
      title: 'ε–N limits',
      items: [
        {
          id: 'u8l3-01',
          type: 'learn',
          title: 'Convergence, in Lean',
          text: 'Here is "`a n` tends to `l`" from your first analysis course, in Lean. Read it aloud: for every `ε > 0` there is an `N` such that for all `n ≥ N`, `|a n - l| < ε`.\n\nA sequence is just a function `ℕ → ℝ`, and `|x|` is the absolute value (type the `|` key). Mathlib has its own, more general limits; this hand-made definition is the one to learn with.',
          code: `def ConvergesTo (a : ℕ → ℝ) (l : ℝ) :
    Prop :=
  ∀ ε > 0, ∃ N, ∀ n ≥ N,
    |a n - l| < ε`,
          lean: `def ConvergesTo (a : ℕ → ℝ) (l : ℝ) :
    Prop :=
  ∀ ε > 0, ∃ N, ∀ n ≥ N,
    |a n - l| < ε

#check ConvergesTo`,
        },
        {
          id: 'u8l3-02',
          type: 'match',
          prompt: 'Match each piece of the definition with how you would read it.',
          pairs: [
            ['`∀ ε > 0,`', 'for every positive ε'],
            ['`∃ N,`', 'there is an index N'],
            ['`∀ n ≥ N,`', 'for every later index n'],
            ['`|a n - l| < ε`', 'a n is within ε of l'],
          ],
          explain: 'Lean reads quantifiers left to right, as you do. `∀ ε > 0,` is shorthand for `∀ ε, ε > 0 → …`, and `∀ n ≥ N,` for `∀ n, n ≥ N → …`.',
        },
        {
          id: 'u8l3-03',
          type: 'choice',
          prompt: 'In `∀ ε > 0, ∃ N, ∀ n ≥ N, |a n - l| < ε`, which variable may the choice of `N` depend on?',
          options: ['`ε`', '`n`', 'both `ε` and `n`', 'neither'],
          answer: 0,
          explain: 'A witness may depend only on what is quantified to its left: `N` is chosen after seeing `ε` (smaller `ε`, later `N`), and `n` only after `N`. In a proof the order is forced, as `intro ε` happens before `use N`.',
          noLean: 'This item is about reading quantifier order; there is no single statement to compile.',
        },
        {
          id: 'u8l3-04',
          type: 'choice',
          prompt: 'Swap two quantifiers: `∃ N, ∀ ε > 0, ∀ n ≥ N, |a n - l| < ε`. What does this say about `a`?',
          options: ['`a` is eventually equal to `l`', 'the same as convergence to `l`', '`a` is constant', 'nothing: Lean rejects it'],
          answer: 0,
          explain: 'Now one `N` must work for every `ε` at once, so for `n ≥ N` the distance `|a n - l|` is below every positive number, hence zero; terms before `N` stay free. That is far stronger than convergence: `1 / (n + 1)` tends to `0` but never equals it.',
          lean: `example (a : ℕ → ℝ) (l : ℝ) (M : ℕ)
    (a_eq_l_from_M : ∀ n ≥ M, a n = l) :
    ∃ N : ℕ, ∀ ε > 0, ∀ n ≥ N,
      |a n - l| < ε := by
  use M
  intro ε ε_pos n n_ge_M
  rw [a_eq_l_from_M n n_ge_M, sub_self,
    abs_zero]
  exact ε_pos`,
        },
        {
          id: 'u8l3-05',
          type: 'learn',
          title: 'A first limit',
          text: 'Let us prove that a sequence equal to `c` everywhere converges to `c`. Follow the quantifiers left to right: `intro` for `∀`, `use` for `∃`, `intro` again, then the algebra, where `sub_self : a - a = 0` and `abs_zero : |0| = 0` do what their names say. Any `N` works here, so take `0`.\n\nAfter `intro ε ε_pos` the goal state is:',
          code: `example (a : ℕ → ℝ) (c : ℝ)
    (a_eq_c : ∀ n, a n = c) :
    ∀ ε > 0, ∃ N : ℕ, ∀ n ≥ N,
      |a n - c| < ε := by
  intro ε ε_pos
  use 0
  intro n n_ge_zero
  rw [a_eq_c n, sub_self, abs_zero]
  exact ε_pos`,
          goal: `a : ℕ → ℝ
c : ℝ
a_eq_c : ∀ (n : ℕ), a n = c
ε : ℝ
ε_pos : ε > 0
⊢ ∃ N, ∀ n ≥ N, |a n - c| < ε`,
          lean: `example (a : ℕ → ℝ) (c : ℝ)
    (a_eq_c : ∀ n, a n = c) :
    ∀ ε > 0, ∃ N : ℕ, ∀ n ≥ N,
      |a n - c| < ε := by
  intro ε ε_pos
  use 0
  intro n n_ge_zero
  rw [a_eq_c n, sub_self, abs_zero]
  exact ε_pos`,
        },
        {
          id: 'u8l3-06',
          type: 'choice',
          prompt: 'After `intro ε ε_pos` and `use 0`, which tactic comes next?',
          goal: `a : ℕ → ℝ
c : ℝ
a_eq_c : ∀ (n : ℕ), a n = c
ε : ℝ
ε_pos : ε > 0
⊢ ∀ n ≥ 0, |a n - c| < ε`,
          options: ['`intro n n_ge_zero`', '`use 1`', '`exact ε_pos`', '`rw [sub_self]`'],
          answer: 0,
          explain: 'The goal starts with `∀ n ≥ 0,`, which is `∀ n, n ≥ 0 → …`, so `intro n n_ge_zero` brings in `n` and `n_ge_zero : n ≥ 0`. `use` is for `∃`, `ε_pos` proves `ε > 0` rather than this, and there is no `c - c` for `sub_self` to find until `rw [a_eq_c n]`.',
          lean: `example (a : ℕ → ℝ) (c : ℝ)
    (a_eq_c : ∀ n, a n = c) :
    ∀ ε > 0, ∃ N : ℕ, ∀ n ≥ N,
      |a n - c| < ε := by
  intro ε ε_pos
  use 0
  intro n n_ge_zero
  rw [a_eq_c n, sub_self, abs_zero]
  exact ε_pos`,
        },
        {
          id: 'u8l3-07',
          type: 'choice',
          prompt: 'What goal does `rw [sub_self, abs_zero]` leave here?',
          code: `example (c ε : ℝ) (ε_pos : ε > 0) :
    |c - c| < ε := by
  rw [sub_self, abs_zero]`,
          options: ['`0 < ε`', '`|0| < ε`', '`c < ε`', '`No goals`'],
          answer: 0,
          explain: '`sub_self` turns `c - c` into `0`, then `abs_zero` turns `|0|` into `0`. The result `0 < ε` is not closed by the `rfl` that `rw` tries at the end, so finish with `exact ε_pos`: `ε > 0` is notation for `0 < ε`, which is why it is called `pos`.',
          lean: `example (c ε : ℝ) (ε_pos : ε > 0) :
    |c - c| < ε := by
  rw [sub_self, abs_zero]
  exact ε_pos`,
        },
        {
          id: 'u8l3-08',
          type: 'order',
          prompt: 'With `ConvergesTo` defined as before, put the proof that a constant sequence converges in order. (`fun _ ↦ c` ignores its argument: `_` is a nameless variable.)',
          given: `theorem conv_const (c : ℝ) :
    ConvergesTo (fun _ ↦ c) c := by`,
          lines: ['  intro ε ε_pos', '  use 0', '  intro n n_ge_zero', '  rw [sub_self, abs_zero]', '  exact ε_pos'],
          distractors: ['  rw [abs_zero, sub_self]', '  use ε'],
          explain: '`intro` unfolds `ConvergesTo` by itself; then come the witness, the point and the algebra. Rewrites in `rw [...]` run left to right, so `abs_zero` must come after `sub_self` has produced `|0|`, and `use ε` fails because `N` is a natural number while `ε` is real.',
          lean: `def ConvergesTo (a : ℕ → ℝ) (l : ℝ) :
    Prop :=
  ∀ ε > 0, ∃ N, ∀ n ≥ N,
    |a n - l| < ε

theorem conv_const (c : ℝ) :
    ConvergesTo (fun _ ↦ c) c := by
  intro ε ε_pos
  use 0
  intro n n_ge_zero
  rw [sub_self, abs_zero]
  exact ε_pos`,
        },
        {
          id: 'u8l3-09',
          type: 'blank',
          prompt: 'If `|x| < ε`, then `ε` must be positive. Fill in the lemma.',
          code: `example (x ε : ℝ)
    (abs_x_lt_ε : |x| < ε) : 0 < ε := by
  exact lt_of_le_of_lt (___ x)
    abs_x_lt_ε`,
          bank: ['abs_nonneg', 'abs_zero', 'sq_nonneg', 'abs_pos', 'le_of_lt'],
          answer: ['abs_nonneg'],
          explain: '`lt_of_le_of_lt` chains `0 ≤ |x|` and `|x| < ε` into `0 < ε`, and `abs_nonneg x` is exactly the first fact. `sq_nonneg x` gives `0 ≤ x ^ 2`, which does not chain with `abs_x_lt_ε`, and `abs_zero` is the equation `|0| = 0`.',
          lean: `example (x ε : ℝ)
    (abs_x_lt_ε : |x| < ε) : 0 < ε := by
  exact lt_of_le_of_lt (abs_nonneg x)
    abs_x_lt_ε`,
        },
        {
          id: 'u8l3-10',
          type: 'type',
          prompt: 'Guess the name of the lemma `|a - b| = |b - a|`. Hint: the outer function, the operation inside, then the property.',
          answer: 'abs_sub_comm',
          placeholder: 'lemma name',
          explain: 'It is about `abs` of a `sub`, and the property is `comm`: the two sides swap. It is handy when an estimate gives you `|l - a n|` but the definition wants `|a n - l|`: `rw [abs_sub_comm]`.',
          lean: `example (x y : ℝ)
    (abs_sub_lt_one : |x - y| < 1) :
    |y - x| < 1 := by
  rw [abs_sub_comm]
  exact abs_sub_lt_one`,
        },
        {
          id: 'u8l3-11',
          type: 'learn',
          title: 'Using a limit',
          text: 'A hypothesis `a_to_l : ConvergesTo a l` is a `∀` statement, so it is a function: `a_to_l ε ε_pos` feeds it an `ε` and a proof of `ε > 0`, and gives back the `∃`. Then `obtain` unpacks the index and its property, and in the last line `le_refl N : N ≤ N` is the proof of `N ≥ N` that `close_after_N N` asks for.\n\nMathlib writes limits as `Tendsto a atTop (𝓝 l)`, using filters. The lemma `Metric.tendsto_atTop` turns that into this same ε–N shape, so what you learn here carries over.',
          code: `example (a : ℕ → ℝ) (l ε : ℝ)
    (a_to_l : ConvergesTo a l)
    (ε_pos : ε > 0) :
    ∃ N : ℕ, |a N - l| < ε := by
  obtain ⟨N, close_after_N⟩ :=
    a_to_l ε ε_pos
  use N
  exact close_after_N N (le_refl N)`,
          lean: `def ConvergesTo (a : ℕ → ℝ) (l : ℝ) :
    Prop :=
  ∀ ε > 0, ∃ N, ∀ n ≥ N,
    |a n - l| < ε

example (a : ℕ → ℝ) (l ε : ℝ)
    (a_to_l : ConvergesTo a l)
    (ε_pos : ε > 0) :
    ∃ N : ℕ, |a N - l| < ε := by
  obtain ⟨N, close_after_N⟩ :=
    a_to_l ε ε_pos
  use N
  exact close_after_N N (le_refl N)`,
        },
        {
          id: 'u8l3-12',
          type: 'choice',
          prompt: 'With `a_to_l : ConvergesTo a l` and `ε_pos : ε > 0`, what does `a_to_l ε ε_pos` prove?',
          options: ['`∃ N, ∀ n ≥ N, |a n - l| < ε`', '`∀ n ≥ N, |a n - l| < ε`', '`|a ε - l| < ε`', '`ConvergesTo a ε`'],
          answer: 0,
          explain: 'Applying `a_to_l` to `ε` and `ε_pos` peels off `∀ ε > 0,` and leaves the rest of the definition with your `ε` in it. The `∃ N` is still there: you get an actual index only after unpacking it with `obtain`.',
          lean: `def ConvergesTo (a : ℕ → ℝ) (l : ℝ) :
    Prop :=
  ∀ ε > 0, ∃ N, ∀ n ≥ N,
    |a n - l| < ε

example (a : ℕ → ℝ) (l ε : ℝ)
    (a_to_l : ConvergesTo a l)
    (ε_pos : ε > 0) :
    ∃ N, ∀ n ≥ N, |a n - l| < ε :=
  a_to_l ε ε_pos`,
        },
        {
          id: 'u8l3-13',
          type: 'type',
          prompt: 'Complete `obtain ⟨N, close_after_N⟩ := ___` to extract an index from `a_to_l : ConvergesTo a l` and `ε_pos : ε > 0`. Type the missing term.',
          answer: 'a_to_l ε ε_pos',
          accept: ['(a_to_l ε ε_pos)', 'a_to_l _ ε_pos'],
          placeholder: 'term',
          explain: 'Applying `a_to_l` gives `∃ N, ∀ n ≥ N, |a n - l| < ε`, and `obtain` names the witness `N` and its property `close_after_N : ∀ n ≥ N, |a n - l| < ε`. Every ε–N proof that uses a limit hypothesis starts like this.',
          lean: `def ConvergesTo (a : ℕ → ℝ) (l : ℝ) :
    Prop :=
  ∀ ε > 0, ∃ N, ∀ n ≥ N,
    |a n - l| < ε

example (a : ℕ → ℝ) (l ε : ℝ)
    (a_to_l : ConvergesTo a l)
    (ε_pos : ε > 0) :
    ∃ N : ℕ, |a N - l| < ε := by
  obtain ⟨N, close_after_N⟩ :=
    a_to_l ε ε_pos
  use N
  exact close_after_N N (le_refl N)`,
        },
      ],
    },
  ],
});
