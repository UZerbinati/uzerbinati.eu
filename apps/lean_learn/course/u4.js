/* Unit 4 — Tactic mode. `by`, reading the goal view, and the core tactics: intro, exact, apply,
   assumption, rfl, focusing with ·, constructor, left/right, obtain, rcases and cases. */
LeanCourse.unit({
  id: 'u4',
  order: 4,
  title: 'Tactic mode',
  blurb: 'Prove things one step at a time: by, intro, exact, apply and friends.',
  guide: [
    {
      title: 'Terms and tactics',
      text: 'In Unit 3 a proof was a term written after `:=`. Writing `:= by` switches to **tactic mode**: a list of instructions, one per line, all indented by the same amount. Lean runs them from top to bottom and assembles the proof term for you.\n\nThe two styles mix freely: `exact` accepts any term you could have written in Unit 3, such as `hpq hp` or `⟨hp, hq⟩`.',
      code: `example (p : Prop) : p → p := by
  intro h
  exact h`,
    },
    {
      title: 'Reading the goal view',
      text: 'Inside a `by` block the infoview shows the **goal state**. Above `⊢` is the **context**: the variables and hypotheses you may use. Read `hp : p` as "`hp` is a proof of `p`". After `⊢` is the **goal**, the statement you still owe.\n\nWhen there are several goals, each is listed with its own context and often a `case` tag; tactics act on the first one. `No goals` means the proof is finished.',
      code: `p q : Prop
hp : p
⊢ p ∨ q`,
    },
    {
      title: 'Which tactic?',
      text: 'Look at the shape of the goal, or of the hypothesis you want to use, and pick the tactic that takes that shape apart.\n\nIf a hypothesis is literally the goal: `exact h` or `assumption`. If `h : p → q` and the goal is `q`: `apply h`. If the goal is `a = b` and both sides compute to the same value: `rfl`.',
      code: `goal p → q    intro hp
goal p ∧ q    constructor
goal p ↔ q    constructor
goal p ∨ q    left  or  right
h : p ∧ q     obtain ⟨hp, hq⟩ := h
h : p ∨ q     rcases h with hp | hq`,
    },
  ],
  cheats: [
    { name: 'by', use: 'example (p : Prop) : p → p := by', text: 'Switches from writing a proof term to tactic mode: the indented lines below are tactics.' },
    { name: 'intro', use: 'intro hp hq', text: 'On a goal `p → q` (or `¬p`, which means `p → False`), assumes `p`, names it, and leaves `q`. Several names introduce several hypotheses, left to right.' },
    { name: 'exact', use: 'exact hpq hp', text: 'Closes the goal with a term whose type is exactly the goal. Fails if the term proves something else or still needs arguments.' },
    { name: 'apply', use: 'apply hpq', text: 'If `hpq : p → q` and the goal is `q`, matches the conclusion and leaves the premise `p` as the new goal (one goal per premise).' },
    { name: 'assumption', use: 'assumption', text: 'Closes the goal with any hypothesis in the context whose type matches it.' },
    { name: 'rfl', use: 'rfl', text: 'Closes `a = b` when both sides are equal by computation, such as `2 + 3 = 5` in `ℕ`. Does not know theorems like commutativity.' },
    { name: '·', use: '· exact hp', text: 'Focuses on the first goal; the indented block after it must close that goal. Type `\\.`; a plain `.` also works. Unrelated to the `·` in `(· + 1)`.' },
    { name: 'constructor', use: 'constructor', text: 'Splits a goal `p ∧ q` into goals `p` and `q` (tags `left`, `right`), and `p ↔ q` into `p → q` and `q → p` (tags `mp`, `mpr`).' },
    { name: 'left', use: 'left', text: 'On a goal `p ∨ q`, commits to proving `p`.' },
    { name: 'right', use: 'right', text: 'On a goal `p ∨ q`, commits to proving `q`.' },
    { name: 'obtain', use: 'obtain ⟨hp, hq⟩ := h', text: 'Takes apart `h : p ∧ q` into `hp : p` and `hq : q`.' },
    { name: 'rcases', use: 'rcases h with hp | hq', text: 'Takes apart a hypothesis by a pattern. For `h : p ∨ q` the pattern `hp | hq` gives two goals, one with `hp : p` and one with `hq : q`; for `∧` use `⟨hp, hq⟩`.' },
    { name: 'cases', use: `cases h with
| inl hp => exact …
| inr hq => exact …`, text: 'Splits `h : p ∨ q` into the two ways it could have been built, `Or.inl` and `Or.inr`, with one named alternative for each.' },
    { name: 'fail_if_success', use: 'fail_if_success exact hp', text: 'Succeeds only if the tactic after it fails, and changes nothing. The Open in Lean snippets use it to show that a wrong answer really is wrong.' },
  ],
  lessons: [
    // ------------------------------------------------------------------
    {
      id: 'u4l1',
      title: 'by and the goal view',
      items: [
        {
          id: 'u4l1-01',
          type: 'learn',
          title: 'Proofs as instructions',
          text: 'In Unit 3 you wrote proofs as terms: `fun h => h` is a proof of `p → p`.\n\nWriting `by` after `:=` switches to **tactic mode**. Instead of the proof itself you give Lean a list of instructions, one per line and indented, and Lean builds the term for you. Both of these prove the same statement.',
          code: `example (p : Prop) : p → p :=
  fun h => h

example (p : Prop) : p → p := by
  intro h
  exact h`,
          lean: `example (p : Prop) : p → p :=
  fun h => h

example (p : Prop) : p → p := by
  intro h
  exact h`,
        },
        {
          id: 'u4l1-02',
          type: 'learn',
          title: 'The goal view',
          text: 'Inside a `by` block, Lean\'s infoview shows the **goal state**. Above the `⊢` is the **context**: the variables and hypotheses you may use. After the `⊢` is the **goal**: what is left to prove.\n\nEach tactic changes the goal state, and the proof is finished when Lean reports `No goals`. In the tactic proof on the previous card, right after `by`, the infoview reads:',
          goal: `p : Prop
⊢ p → p`,
        },
        {
          id: 'u4l1-03',
          type: 'choice',
          prompt: 'In this goal state, which part is the statement you still have to prove?',
          goal: `x y : ℝ
hx : 0 < x
hxy : x < y
⊢ 0 < y`,
          options: ['`0 < y`', '`hx : 0 < x`', '`hxy : x < y`', '`x y : ℝ`'],
          answer: 0,
          explain: 'Everything above `⊢` is the context, what you have; the line after `⊢` is the goal, what you owe. Here `hx` and `hxy` are the facts that get you from one to the other.',
          lean: `example (x y : ℝ) (hx : 0 < x)
    (hxy : x < y) : 0 < y := by
  exact lt_trans hx hxy`,
        },
        {
          id: 'u4l1-04',
          type: 'match',
          prompt: 'Match each piece of tactic-mode notation with its meaning.',
          pairs: [
            ['`by`', 'switch to tactic mode'],
            ['`⊢`', 'what is left to prove'],
            ['`No goals`', 'the proof is complete'],
            ['`hp : p`', '`hp` is a proof of `p`'],
            ['`p : Prop`', '`p` is a statement'],
          ],
          explain: 'The colon means "has type" everywhere: `p : Prop` says `p` is a proposition, and `hp : p` says `hp` is a proof of it. The `⊢` separates what you have from what you want.',
        },
        {
          id: 'u4l1-05',
          type: 'learn',
          title: 'intro and exact',
          text: '`intro h` works on a goal `p → q`: it assumes `p`, names that assumption `h`, puts it in the context, and leaves the goal `q`. It is the tactic version of `fun h =>`, so it also works on `¬p`, which means `p → False`. Several names introduce several hypotheses, left to right: `intro hp hq`.\n\n`exact e` closes the goal with the term `e`, whose type must be exactly the goal. Any term from Unit 3 will do: `h`, `hpq hp`, `⟨hp, hq⟩`, `h.1`.\n\nAfter `intro hp` below, the goal state is:',
          code: `example (p q : Prop) (hq : q) :
    p → q := by
  intro hp
  exact hq`,
          goal: `p q : Prop
hq : q
hp : p
⊢ q`,
          lean: `example (p q : Prop) (hq : q) :
    p → q := by
  intro hp
  exact hq`,
        },
        {
          id: 'u4l1-06',
          type: 'choice',
          prompt: 'Which tactic closes this goal?',
          goal: `p q : Prop
hp : p
hq : q
⊢ q`,
          options: ['`exact hq`', '`exact hp`', '`exact q`', '`intro hq`'],
          answer: 0,
          explain: '`exact` needs a **proof** of the goal, and `hq : q` is one. `q` itself is the statement, not a proof (its type is `Prop`), and `intro` only works when the goal is an implication.',
          lean: `example (p q : Prop) (hp : p) (hq : q) :
    q := by
  fail_if_success exact hp
  fail_if_success exact q
  fail_if_success intro hq
  exact hq`,
        },
        {
          id: 'u4l1-07',
          type: 'choice',
          prompt: 'What is the goal after the line `intro hp hq`?',
          code: `example (p q : Prop) :
    p → q → p := by
  intro hp hq`,
          options: ['`⊢ p`', '`⊢ q → p`', '`⊢ q`', '`⊢ p → q → p`'],
          answer: 0,
          explain: '`→` associates to the right, so `p → q → p` is `p → (q → p)`. `intro hp hq` introduces `hp : p` and then `hq : q`, leaving the final conclusion `p`.',
          lean: `example (p q : Prop) :
    p → q → p := by
  intro hp hq
  show p
  exact hp`,
        },
        {
          id: 'u4l1-08',
          type: 'choice',
          prompt: 'What is the goal after `intro h`?',
          code: `example (p : Prop) :
    ¬(p ∧ ¬p) := by
  intro h`,
          options: ['`⊢ False`', '`⊢ p`', '`⊢ ¬p`', '`⊢ p ∧ ¬p`'],
          answer: 0,
          explain: '`¬A` is defined as `A → False`, so `intro h` assumes `h : p ∧ ¬p` and leaves the goal `False`. To prove `False`, find a contradiction in the context: here `exact h.2 h.1`.',
          lean: `example (p : Prop) :
    ¬(p ∧ ¬p) := by
  intro h
  show False
  exact h.2 h.1`,
        },
        {
          id: 'u4l1-09',
          type: 'type',
          prompt: 'Type the term to put after `exact` so that it closes this goal.',
          goal: `p q : Prop
hpq : p → q
hp : p
⊢ q`,
          answer: 'hpq hp',
          accept: ['(hpq hp)', 'hpq <| hp', 'hpq $ hp', 'exact hpq hp', 'exact (hpq hp)'],
          placeholder: 'a term',
          explain: 'A proof of `p → q` is a function, so applying it to `hp : p` gives a proof of `q`. `exact` accepts any term you could have written in term mode.',
          lean: `example (p q : Prop) (hpq : p → q)
    (hp : p) : q := by
  exact hpq hp`,
        },
        {
          id: 'u4l1-10',
          type: 'blank',
          prompt: 'Fill in the two tactics.',
          code: `example (p q r : Prop) (hqr : q → r)
    (hpq : p → q) : p → r := by
  ___ hp
  ___ hqr (hpq hp)`,
          bank: ['intro', 'exact', 'assume', 'fun', 'show', 'rfl'],
          answer: ['intro', 'exact'],
          explain: '`intro hp` turns the goal `p → r` into `r` with `hp : p` in the context; `exact` then hands over a complete proof of `r`. `assume hp` is Lean 3 (Mathlib\'s newer `assume` wants a statement, not a name), and `fun` belongs in terms, not tactic blocks.',
          lean: `example (p q r : Prop) (hqr : q → r)
    (hpq : p → q) : p → r := by
  intro hp
  exact hqr (hpq hp)`,
        },
        {
          id: 'u4l1-11',
          type: 'order',
          prompt: 'Put the proof in order.',
          given: `example (p q : Prop) :
    p → q → p ∧ q := by`,
          lines: ['  intro hp', '  intro hq', '  exact ⟨hp, hq⟩'],
          distractors: ['  exact hp', '  exact (hp, hq)'],
          explain: '`intro` names hypotheses in the order the arrows list them, so swapping the two `intro` lines would give `hp : q` and break the last line. A proof of `∧` is built with angle brackets `⟨hp, hq⟩`; round brackets `(hp, hq)` build pairs of data, not proofs.',
          lean: `example (p q : Prop) :
    p → q → p ∧ q := by
  intro hp
  intro hq
  exact ⟨hp, hq⟩`,
        },
        {
          id: 'u4l1-12',
          type: 'type',
          prompt: 'The goal is `⊢ p → q → p`. Type one line that introduces both hypotheses, as `hp : p` and `hq : q`.',
          answer: 'intro hp hq',
          accept: ['intros hp hq', 'rintro hp hq', 'intro hp; intro hq', 'intro hp <;> intro hq'],
          placeholder: 'tactic',
          explain: '`intro` takes several names and introduces them left to right: `intro hp hq` is `intro hp` followed by `intro hq`. Afterwards the goal is `p`, so `exact hp` finishes.',
          lean: `example (p q : Prop) : p → q → p := by
  intro hp hq
  exact hp`,
        },
      ],
    },
    // ------------------------------------------------------------------
    {
      id: 'u4l2',
      title: 'apply and several goals',
      items: [
        {
          id: 'u4l2-01',
          type: 'learn',
          title: 'apply: work backwards',
          text: '`exact h` needs `h` to prove the goal outright. `apply h` is more patient: if `h : p → q` and the goal is `q`, then `apply h` matches the conclusion `q` against the goal and leaves you to prove the premise `p`.\n\nThis is backward reasoning: to show `q`, it suffices to show `p`. After `apply hpq` below, the goal state is:',
          code: `example (p q : Prop) (hpq : p → q)
    (hp : p) : q := by
  apply hpq
  exact hp`,
          goal: `p q : Prop
hpq : p → q
hp : p
⊢ p`,
          lean: `example (p q : Prop) (hpq : p → q)
    (hp : p) : q := by
  apply hpq
  exact hp`,
        },
        {
          id: 'u4l2-02',
          type: 'choice',
          prompt: 'What is the goal after `apply hqr`?',
          goal: `p q r : Prop
hpq : p → q
hqr : q → r
hp : p
⊢ r`,
          options: ['`⊢ q`', '`⊢ p`', '`⊢ r`', '`No goals`'],
          answer: 0,
          explain: '`apply hqr` matches the conclusion `r` of `hqr : q → r` with the goal and asks for its premise, `q`. Then `apply hpq` would reduce that to `p`, and `exact hp` would finish.',
          lean: `example (p q r : Prop) (hpq : p → q)
    (hqr : q → r) (hp : p) : r := by
  apply hqr
  show q
  apply hpq
  exact hp`,
        },
        {
          id: 'u4l2-03',
          type: 'choice',
          prompt: 'In this goal state, which of these lines **fails**?',
          goal: `p q r : Prop
hpq : p → q
hqr : q → r
hp : p
⊢ r`,
          options: ['`exact hqr`', '`apply hqr`', '`exact hqr (hpq hp)`', '`apply hqr (hpq hp)`'],
          answer: 0,
          explain: '`hqr` proves `q → r`, not `r`, and `exact` refuses a proof that still wants arguments. `apply` accepts it and turns each missing premise into a new goal; given a complete proof, it simply closes the goal.',
          lean: `example (p q r : Prop) (hpq : p → q)
    (hqr : q → r) (hp : p) : r := by
  fail_if_success exact hqr
  exact hqr (hpq hp)

example (p q r : Prop) (hpq : p → q)
    (hqr : q → r) (hp : p) : r := by
  apply hqr (hpq hp)`,
        },
        {
          id: 'u4l2-04',
          type: 'blank',
          prompt: 'Fill in the two tactics.',
          code: `example (p q : Prop) (hp : p)
    (hpq : p → q) : q := by
  ___ hpq
  ___ hp`,
          bank: ['apply', 'exact', 'intro', 'rfl', 'assumption'],
          answer: ['apply', 'exact'],
          explain: '`apply hpq` reduces the goal `q` to `p`, and `exact hp` closes that. Starting with `exact hpq` fails, because `hpq` proves `p → q`, not `q`; `intro` needs a goal that is an implication.',
          lean: `example (p q : Prop) (hp : p)
    (hpq : p → q) : q := by
  apply hpq
  exact hp`,
        },
        {
          id: 'u4l2-05',
          type: 'learn',
          title: 'assumption and rfl',
          text: 'Two tactics that take no arguments.\n\n`assumption` searches the context for a hypothesis whose type matches the goal, and uses it.\n\n`rfl` closes a goal `a = b` when both sides are equal **by computation**, such as `2 + 3 = 5` in `ℕ`. It does not know theorems: `x + y = y + x` is true, but needs a proof (Unit 5).',
          code: `example (p q : Prop) (hp : p)
    (hq : q) : q := by
  assumption

example : 2 + 3 = 5 := by
  rfl`,
          lean: `example (p q : Prop) (hp : p)
    (hq : q) : q := by
  assumption

example : 2 + 3 = 5 := by
  rfl`,
        },
        {
          id: 'u4l2-06',
          type: 'choice',
          prompt: 'With `x y : ℕ`, which goal does `rfl` close?',
          options: ['`2 + 3 = 5`', '`x + y = y + x`', '`2 + 3 = 6`'],
          answer: 0,
          explain: '`rfl` works when both sides compute to the same value, as `2 + 3` does to `5`; `2 + 3 = 6` is simply false. With unknown `x` and `y` there is nothing to compute, so commutativity needs a theorem.',
          lean: `example : 2 + 3 = 5 := by
  rfl

example (x y : ℕ) : x + y = y + x := by
  fail_if_success rfl
  exact Nat.add_comm x y

example : 2 + 3 ≠ 6 := by
  decide`,
        },
        {
          id: 'u4l2-07',
          type: 'type',
          prompt: 'Type the three-letter tactic from this lesson that closes this goal by computation.',
          goal: `⊢ 7 * 6 = 42`,
          answer: 'rfl',
          placeholder: 'tactic',
          explain: 'In `ℕ`, `7 * 6` evaluates to `42`, so both sides are the same value and `rfl` closes the goal. This is the tactic twin of the term `rfl` from Unit 3.',
          lean: `example : 7 * 6 = 42 := by
  rfl`,
        },
        {
          id: 'u4l2-08',
          type: 'type',
          prompt: 'Type the tactic from this lesson that closes this goal without naming any hypothesis.',
          goal: `x y : ℝ
h₁ : 0 < x
h₂ : x < y
h₃ : 0 < y
⊢ 0 < y`,
          answer: 'assumption',
          accept: ['trivial'],
          placeholder: 'tactic',
          explain: '`assumption` scans the context for a hypothesis matching the goal, here `h₃`. It saves typing, but `exact h₃` tells a reader which fact you used.',
          lean: `example (x y : ℝ) (h₁ : 0 < x)
    (h₂ : x < y) (h₃ : 0 < y) :
    0 < y := by
  assumption`,
        },
        {
          id: 'u4l2-09',
          type: 'learn',
          title: 'Several goals and ·',
          text: '`apply` leaves one goal per premise. `And.intro` takes a proof of `p` and a proof of `q`, so `apply And.intro` on `p ∧ q` leaves two goals, tagged `left` and `right`. Lean works on the first; the rest wait their turn.\n\nA centred dot `·` focuses on the first goal, and the indented block after it must close that goal. Type it as `\\.`; a plain `.` works too. The goal state after `apply And.intro`:',
          code: `example (p q : Prop) (hp : p)
    (hq : q) : p ∧ q := by
  apply And.intro
  · exact hp
  · exact hq`,
          goal: `case left
p q : Prop
hp : p
hq : q
⊢ p

case right
p q : Prop
hp : p
hq : q
⊢ q`,
          lean: `example (p q : Prop) (hp : p)
    (hq : q) : p ∧ q := by
  apply And.intro
  · exact hp
  · exact hq`,
        },
        {
          id: 'u4l2-10',
          type: 'match',
          prompt: 'Match each tactic with what it does.',
          pairs: [
            ['`exact h`', 'close the goal with `h`'],
            ['`apply h`', 'ask for the premises of `h`'],
            ['`assumption`', 'find a matching hypothesis'],
            ['`rfl`', 'close `a = a` by computing'],
            ['`·`', 'focus on the first goal'],
          ],
          explain: '`exact` and `assumption` finish a goal; `apply` may create new ones; `rfl` only knows computation; `·` organises a proof with several goals.',
        },
        {
          id: 'u4l2-11',
          type: 'choice',
          prompt: 'How many goals are open right after `apply h`?',
          code: `example (p q r : Prop) (hp : p)
    (hq : q) (h : p → q → r) : r := by
  apply h`,
          options: ['Two: `p`, then `q`', 'One: `p ∧ q`', 'One: `p → q`', 'None: the goal is closed'],
          answer: 0,
          explain: '`apply h` matches the conclusion `r` and asks for **every** premise of `h`, each as its own goal, in order. Two `·` blocks, `exact hp` and `exact hq`, would close them.',
          lean: `example (p q r : Prop) (hp : p)
    (hq : q) (h : p → q → r) : r := by
  apply h
  · exact hp
  · exact hq`,
        },
        {
          id: 'u4l2-12',
          type: 'order',
          prompt: 'Prove that a product of positive reals is positive, using `mul_pos : 0 < a → 0 < b → 0 < a * b`.',
          given: `example (x y : ℝ) (hx : 0 < x)
    (hy : 0 < y) : 0 < x * y := by`,
          lines: ['  apply mul_pos', '  · exact hx', '  · exact hy'],
          distractors: ['  · exact x', '  apply mul_pos x y'],
          explain: '`apply mul_pos` leaves `0 < x` and then `0 < y`, in the order of the premises, and each `·` closes one. `x` is a number, not a proof that it is positive, and the explicit arguments of `mul_pos` are proofs.',
          lean: `example (x y : ℝ) (hx : 0 < x)
    (hy : 0 < y) : 0 < x * y := by
  apply mul_pos
  · exact hx
  · exact hy`,
        },
      ],
    },
    // ------------------------------------------------------------------
    {
      id: 'u4l3',
      title: 'Splitting ∧, ∨ and ↔',
      items: [
        {
          id: 'u4l3-01',
          type: 'learn',
          title: 'Building: constructor, left, right',
          text: 'To **prove** a compound statement, look at the shape of the goal.\n\n`constructor` splits `p ∧ q` into two goals, tagged `left` (prove `p`) and `right` (prove `q`): the same as `apply And.intro`. On `p ↔ q` it leaves `mp` (prove `p → q`) and `mpr` (prove `q → p`).\n\n`left` and `right` commit to one side of `p ∨ q`: after `left` the goal is `p`, after `right` it is `q`.',
          code: `example (p q : Prop) (hp : p)
    (hq : q) : p ∧ q := by
  constructor
  · exact hp
  · exact hq`,
          lean: `example (p q : Prop) (hp : p)
    (hq : q) : p ∧ q := by
  constructor
  · exact hp
  · exact hq

example (p q : Prop) (hq : q) :
    p ∨ q := by
  right
  exact hq`,
        },
        {
          id: 'u4l3-02',
          type: 'choice',
          prompt: 'Which tactic turns this goal into two goals?',
          goal: `x : ℝ
hx : 0 < x
⊢ 0 < x ∧ 0 ≤ x`,
          options: ['`constructor`', '`left`', '`intro h`', '`exact hx`'],
          answer: 0,
          explain: 'A goal `A ∧ B` needs two proofs, so `constructor` leaves `A` and then `B`. `left` and `right` are for `∨`, `intro` needs an implication, and `hx` proves only the first half.',
          lean: `example (x : ℝ) (hx : 0 < x) :
    0 < x ∧ 0 ≤ x := by
  fail_if_success left
  fail_if_success exact hx
  constructor
  · exact hx
  · exact le_of_lt hx`,
        },
        {
          id: 'u4l3-03',
          type: 'choice',
          prompt: 'After `constructor` on this goal, what are the two new goals?',
          goal: `p q : Prop
⊢ p ∧ q ↔ q ∧ p`,
          options: [
            '`p ∧ q → q ∧ p` and `q ∧ p → p ∧ q`',
            '`p ∧ q` and `q ∧ p`',
            '`p` and `q`',
            '`p → q` and `q → p`',
          ],
          answer: 0,
          explain: 'An `↔` is a pair of implications, one each way. `constructor` leaves `mp : p ∧ q → q ∧ p` and `mpr : q ∧ p → p ∧ q`, and each of them typically starts with `intro`.',
          lean: `example (p q : Prop) :
    p ∧ q ↔ q ∧ p := by
  constructor
  · show p ∧ q → q ∧ p
    intro h
    exact ⟨h.2, h.1⟩
  · show q ∧ p → p ∧ q
    intro h
    exact ⟨h.2, h.1⟩`,
        },
        {
          id: 'u4l3-04',
          type: 'type',
          prompt: 'Type the one-word tactic that picks the side of `∨` you can prove here.',
          goal: `p q : Prop
hq : q
⊢ p ∨ q`,
          answer: 'right',
          placeholder: 'tactic',
          explain: '`right` replaces the goal `p ∨ q` by `q`, which `hq` proves. Choose the side you can actually prove: after `left` you would be stuck proving `p` with nothing to go on.',
          lean: `example (p q : Prop) (hq : q) :
    p ∨ q := by
  right
  exact hq`,
        },
        {
          id: 'u4l3-05',
          type: 'learn',
          title: 'Using: obtain and rcases',
          text: 'To **use** a compound hypothesis, take it apart.\n\nFor `h : p ∧ q`, `obtain ⟨hp, hq⟩ := h` splits it into `hp : p` and `hq : q`. (`rcases h with ⟨hp, hq⟩` does the same.)\n\nFor `h : p ∨ q` you do not know which side holds, so you must handle both: `rcases h with hp | hq` leaves one goal with `hp : p` and a second with `hq : q`.',
          code: `example (p q r : Prop) (h : p ∨ q)
    (hpr : p → r) (hqr : q → r) :
    r := by
  rcases h with hp | hq
  · exact hpr hp
  · exact hqr hq`,
          lean: `example (p q r : Prop) (h : p ∨ q)
    (hpr : p → r) (hqr : q → r) :
    r := by
  rcases h with hp | hq
  · exact hpr hp
  · exact hqr hq`,
        },
        {
          id: 'u4l3-06',
          type: 'choice',
          prompt: 'With `h : p ∨ q` in the context, what does `rcases h with hp | hq` produce?',
          options: [
            'Two goals, one per side of `∨`',
            'One goal with `hp : p` and `hq : q`',
            'One goal with `hp : p ∨ q`',
            'An error: `rcases` is only for `∧`',
          ],
          answer: 0,
          explain: 'Knowing `p ∨ q` does not tell you which side holds, so you prove the goal twice: once assuming `hp : p`, once assuming `hq : q`. In a pattern, `|` separates alternatives and `⟨…, …⟩` lists the parts of an `∧`.',
          lean: `example (p q : Prop) (h : p ∨ q) :
    q ∨ p := by
  rcases h with hp | hq
  · exact Or.inr hp
  · exact Or.inl hq`,
        },
        {
          id: 'u4l3-07',
          type: 'match',
          prompt: 'Match each situation with the tactic that makes progress.',
          pairs: [
            ['goal `p ∧ q`', '`constructor`'],
            ['goal `p ∨ q`', '`left` or `right`'],
            ['goal `p → q`', '`intro hp`'],
            ['`h : p ∧ q`', '`obtain ⟨hp, hq⟩ := h`'],
            ['`h : p ∨ q`', '`rcases h with hp | hq`'],
          ],
          explain: 'Goals are built up (`constructor`, `left`, `right`, `intro`); hypotheses are taken apart (`obtain`, `rcases`). The shape of the formula tells you which tactic to reach for.',
        },
        {
          id: 'u4l3-08',
          type: 'blank',
          prompt: 'Take the hypothesis apart and finish the proof.',
          code: `example (x : ℝ) (h : 0 < x ∧ x < 1) :
    0 < x := by
  ___ ⟨hx0, hx1⟩ := h
  exact ___`,
          bank: ['obtain', 'rcases', 'cases', 'hx0', 'hx1', 'h.2'],
          answer: ['obtain', 'hx0'],
          explain: '`obtain ⟨hx0, hx1⟩ := h` splits the conjunction into `hx0 : 0 < x` and `hx1 : x < 1`, and the first is exactly the goal. The angle brackets mirror how you would build `h` with `⟨_, _⟩`; `rcases` writes it `rcases h with ⟨hx0, hx1⟩`.',
          lean: `example (x : ℝ) (h : 0 < x ∧ x < 1) :
    0 < x := by
  obtain ⟨hx0, hx1⟩ := h
  exact hx0`,
        },
        {
          id: 'u4l3-09',
          type: 'order',
          prompt: 'Prove that `∧` is symmetric.',
          given: `example (p q : Prop) :
    p ∧ q → q ∧ p := by`,
          lines: ['  intro h', '  obtain ⟨hp, hq⟩ := h', '  constructor', '  · exact hq', '  · exact hp'],
          distractors: ['  cases h with hp hq', '  exact ⟨hp, hq⟩'],
          explain: 'Read the shapes: an implication, so `intro`; a hypothesis `p ∧ q`, so `obtain`; a goal `q ∧ p`, so `constructor`, with `q` first. `cases h with hp hq` is Lean 3 syntax and does not parse in Lean 4.',
          lean: `example (p q : Prop) :
    p ∧ q → q ∧ p := by
  intro h
  obtain ⟨hp, hq⟩ := h
  constructor
  · exact hq
  · exact hp`,
        },
        {
          id: 'u4l3-10',
          type: 'learn',
          title: 'cases, with named branches',
          text: 'The core tactic `cases` also splits `h : p ∨ q`. It names each branch after the constructor that could have built `h`: `inl` (it was `Or.inl hp`, so `p` holds) and `inr` (it was `Or.inr hq`, so `q` holds).\n\nEach branch is written `| inl hp => …`: the constructor, a name for the proof it carries, then the tactics for that case.',
          code: `example (p q r : Prop) (h : p ∨ q)
    (hpr : p → r) (hqr : q → r) :
    r := by
  cases h with
  | inl hp => exact hpr hp
  | inr hq => exact hqr hq`,
          lean: `example (p q r : Prop) (h : p ∨ q)
    (hpr : p → r) (hqr : q → r) :
    r := by
  cases h with
  | inl hp => exact hpr hp
  | inr hq => exact hqr hq`,
        },
        {
          id: 'u4l3-11',
          type: 'blank',
          prompt: 'Name the two branches of `cases`.',
          code: `example (p q : Prop) (h : p ∨ q) :
    q ∨ p := by
  cases h with
  | ___ hp => exact Or.inr hp
  | ___ hq => exact Or.inl hq`,
          bank: ['inl', 'inr', 'left', 'right', 'mp', 'mpr'],
          answer: ['inl', 'inr'],
          explain: 'Branches of `cases` are named after the constructors of `Or`: `inl` carries a proof of the left side, `inr` of the right. `left` and `right` are tactics, and `mp`/`mpr` are the two halves of an `↔`.',
          lean: `example (p q : Prop) (h : p ∨ q) :
    q ∨ p := by
  cases h with
  | inl hp => exact Or.inr hp
  | inr hq => exact Or.inl hq`,
        },
        {
          id: 'u4l3-12',
          type: 'order',
          prompt: 'Prove that `∨` is symmetric, using `left` and `right`.',
          given: `example (p q : Prop) :
    p ∨ q → q ∨ p := by`,
          lines: ['  intro h', '  rcases h with hp | hq', '  · right', '    exact hp', '  · left', '    exact hq'],
          distractors: ['  cases h with hp hq', '  exact Or.inl hp'],
          explain: '`rcases` leaves one goal per side of the `∨`, first the `p` case. In each, choose the side of `q ∨ p` that the hypothesis proves: `hp : p` is the **right** side of `q ∨ p`.',
          lean: `example (p q : Prop) :
    p ∨ q → q ∨ p := by
  intro h
  rcases h with hp | hq
  · right
    exact hp
  · left
    exact hq`,
        },
        {
          id: 'u4l3-13',
          type: 'type',
          prompt: 'For `h : p ∨ q`, type the pattern that completes `rcases h with …`, giving `hp : p` in the first case and `hq : q` in the second.',
          answer: 'hp | hq',
          accept: ['(hp | hq)', '⟨hp⟩ | ⟨hq⟩'],
          placeholder: 'pattern',
          explain: 'In an `rcases` pattern, `|` separates the alternatives of an `∨`, and `⟨…, …⟩` lists the parts of an `∧`. So `hp | hq` reads: either `hp : p` or `hq : q`.',
          lean: `example (p q : Prop) (h : p ∨ q) :
    q ∨ p := by
  rcases h with hp | hq
  · right
    exact hp
  · left
    exact hq`,
        },
      ],
    },
  ],
});
