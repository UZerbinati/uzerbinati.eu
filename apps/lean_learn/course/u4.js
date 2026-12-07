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
      text: 'In Unit 3 a proof was a term written after `:=`. Writing `:= by` switches to **tactic mode**: a list of instructions, one per line, all indented by the same amount. Lean runs them from top to bottom and assembles the proof term for you.\n\nThe two styles mix freely: `exact` accepts any term you could have written in Unit 3, such as `p_to_q proof_p` or `⟨proof_p, proof_q⟩`.',
      code: `example (p : Prop) : p → p := by
  intro proof_p
  exact proof_p`,
    },
    {
      title: 'Reading the goal view',
      text: 'Inside a `by` block the infoview shows the **goal state**. Above `⊢` is the **context**: the variables and hypotheses you may use. Read `proof_p : p` as "`proof_p` is a proof of `p`". After `⊢` is the **goal**, the statement you still owe.\n\nWhen there are several goals, each is listed with its own context and often a `case` tag; tactics act on the first one. `No goals` means the proof is finished.',
      code: `p q : Prop
proof_p : p
⊢ p ∨ q`,
    },
    {
      title: 'Which tactic?',
      text: 'Look at the shape of the goal, or of the hypothesis you want to use, and pick the tactic that takes that shape apart.\n\nIf a hypothesis is literally the goal, as `proof_p : p` is for the goal `p`: `exact proof_p` or `assumption`. If `p_to_q : p → q` and the goal is `q`: `apply p_to_q`. If the goal is `a = b` and both sides compute to the same value: `rfl`.',
      code: `goal p → q    intro proof_p
goal p ∧ q    constructor
goal p ↔ q    constructor
goal p ∨ q    left  or  right
p_and_q : p ∧ q
  obtain ⟨proof_p, proof_q⟩ := p_and_q
p_or_q : p ∨ q
  rcases p_or_q with proof_p | proof_q`,
    },
  ],
  cheats: [
    { name: 'by', use: 'example (p : Prop) : p → p := by', text: 'Switches from writing a proof term to tactic mode: the indented lines below are tactics.' },
    { name: 'intro', use: 'intro proof_p proof_q', text: 'On a goal `p → q` (or `¬p`, which means `p → False`), assumes `p`, names it, and leaves `q`. Several names introduce several hypotheses, left to right.' },
    { name: 'exact', use: 'exact p_to_q proof_p', text: 'Closes the goal with a term whose type is exactly the goal. Fails if the term proves something else or still needs arguments.' },
    { name: 'apply', use: 'apply p_to_q', text: 'If `p_to_q : p → q` and the goal is `q`, matches the conclusion and leaves the premise `p` as the new goal (one goal per premise).' },
    { name: 'assumption', use: 'assumption', text: 'Closes the goal with any hypothesis in the context whose type matches it.' },
    { name: 'rfl', use: 'rfl', text: 'Closes `a = b` when both sides are equal by computation, such as `2 + 3 = 5` in `ℕ`. Does not know theorems like commutativity.' },
    { name: '·', use: '· exact proof_p', text: 'Focuses on the first goal; the indented block after it must close that goal. Type `\\.`; a plain `.` also works. Unrelated to the `·` in `(· + 1)`.' },
    { name: 'constructor', use: 'constructor', text: 'Splits a goal `p ∧ q` into goals `p` and `q` (tags `left`, `right`), and `p ↔ q` into `p → q` and `q → p` (tags `mp`, `mpr`).' },
    { name: 'left', use: 'left', text: 'On a goal `p ∨ q`, commits to proving `p`.' },
    { name: 'right', use: 'right', text: 'On a goal `p ∨ q`, commits to proving `q`.' },
    { name: 'obtain', use: 'obtain ⟨proof_p, proof_q⟩ := p_and_q', text: 'Takes apart `p_and_q : p ∧ q` into `proof_p : p` and `proof_q : q`.' },
    { name: 'rcases', use: 'rcases p_or_q with proof_p | proof_q', text: 'Takes apart a hypothesis by a pattern. For `p_or_q : p ∨ q` the pattern `proof_p | proof_q` gives two goals, one with `proof_p : p` and one with `proof_q : q`; for `∧` use `⟨proof_p, proof_q⟩`.' },
    { name: 'cases', use: `cases p_or_q with
| inl proof_p => exact …
| inr proof_q => exact …`, text: 'Splits `p_or_q : p ∨ q` into the two ways it could have been built, `Or.inl` and `Or.inr`, with one named alternative for each.' },
    { name: 'fail_if_success', use: 'fail_if_success exact proof_p', text: 'Succeeds only if the tactic after it fails, and changes nothing. The Open in Lean snippets use it to show that a wrong answer really is wrong.' },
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
          text: 'In Unit 3 you wrote proofs as terms: `fun proof_p => proof_p` is a proof of `p → p`.\n\nWriting `by` after `:=` switches to **tactic mode**. Instead of the proof itself you give Lean a list of instructions, one per line and indented, and Lean builds the term for you. Both of these prove the same statement.',
          code: `example (p : Prop) : p → p :=
  fun proof_p => proof_p

example (p : Prop) : p → p := by
  intro proof_p
  exact proof_p`,
          lean: `example (p : Prop) : p → p :=
  fun proof_p => proof_p

example (p : Prop) : p → p := by
  intro proof_p
  exact proof_p`,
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
x_pos : 0 < x
x_lt_y : x < y
⊢ 0 < y`,
          options: ['`0 < y`', '`x_pos : 0 < x`', '`x_lt_y : x < y`', '`x y : ℝ`'],
          answer: 0,
          explain: 'Everything above `⊢` is the context, what you have; the line after `⊢` is the goal, what you owe. Here `x_pos` and `x_lt_y` are the facts that get you from one to the other.',
          lean: `example (x y : ℝ) (x_pos : 0 < x)
    (x_lt_y : x < y) : 0 < y := by
  exact lt_trans x_pos x_lt_y`,
        },
        {
          id: 'u4l1-04',
          type: 'match',
          prompt: 'Match each piece of tactic-mode notation with its meaning.',
          pairs: [
            ['`by`', 'switch to tactic mode'],
            ['`⊢`', 'what is left to prove'],
            ['`No goals`', 'the proof is complete'],
            ['`proof_p : p`', '`proof_p` is a proof of `p`'],
            ['`p : Prop`', '`p` is a statement'],
          ],
          explain: 'The colon means "has type" everywhere: `p : Prop` says `p` is a proposition, and `proof_p : p` says `proof_p` is a proof of it. The `⊢` separates what you have from what you want.',
        },
        {
          id: 'u4l1-05',
          type: 'learn',
          title: 'intro and exact',
          text: '`intro proof_p` works on a goal `p → q`: it assumes `p`, names that assumption `proof_p`, puts it in the context, and leaves the goal `q`. It is the tactic version of `fun proof_p =>`, so it also works on `¬p`, which means `p → False`. Several names introduce several hypotheses, left to right: `intro proof_p proof_q`.\n\n`exact e` closes the goal with the term `e`, whose type must be exactly the goal. Any term from Unit 3 will do: `proof_q`, `p_to_q proof_p`, `⟨proof_p, proof_q⟩`, `p_and_q.1`.\n\nAfter `intro proof_p` below, the goal state is:',
          code: `example (p q : Prop) (proof_q : q) :
    p → q := by
  intro proof_p
  exact proof_q`,
          goal: `p q : Prop
proof_q : q
proof_p : p
⊢ q`,
          lean: `example (p q : Prop) (proof_q : q) :
    p → q := by
  intro proof_p
  exact proof_q`,
        },
        {
          id: 'u4l1-06',
          type: 'choice',
          prompt: 'Which tactic closes this goal?',
          goal: `p q : Prop
proof_p : p
proof_q : q
⊢ q`,
          options: ['`exact proof_q`', '`exact proof_p`', '`exact q`', '`intro proof_q`'],
          answer: 0,
          explain: '`exact` needs a **proof** of the goal, and `proof_q : q` is one. `q` itself is the statement, not a proof (its type is `Prop`), and `intro` only works when the goal is an implication.',
          lean: `example (p q : Prop) (proof_p : p)
    (proof_q : q) : q := by
  fail_if_success exact proof_p
  fail_if_success exact q
  fail_if_success intro proof_q
  exact proof_q`,
        },
        {
          id: 'u4l1-07',
          type: 'choice',
          prompt: 'What is the goal after the line `intro proof_p proof_q`?',
          code: `example (p q : Prop) :
    p → q → p := by
  intro proof_p proof_q`,
          options: ['`⊢ p`', '`⊢ q → p`', '`⊢ q`', '`⊢ p → q → p`'],
          answer: 0,
          explain: '`→` associates to the right, so `p → q → p` is `p → (q → p)`. `intro proof_p proof_q` introduces `proof_p : p` and then `proof_q : q`, leaving the final conclusion `p`.',
          lean: `example (p q : Prop) :
    p → q → p := by
  intro proof_p proof_q
  show p
  exact proof_p`,
        },
        {
          id: 'u4l1-08',
          type: 'choice',
          prompt: 'What is the goal after `intro p_and_not_p`?',
          code: `example (p : Prop) :
    ¬(p ∧ ¬p) := by
  intro p_and_not_p`,
          options: ['`⊢ False`', '`⊢ p`', '`⊢ ¬p`', '`⊢ p ∧ ¬p`'],
          answer: 0,
          explain: '`¬A` is defined as `A → False`, so `intro p_and_not_p` assumes `p_and_not_p : p ∧ ¬p` and leaves the goal `False`. To prove `False`, find a contradiction in the context: here `exact p_and_not_p.2 p_and_not_p.1`.',
          lean: `example (p : Prop) :
    ¬(p ∧ ¬p) := by
  intro p_and_not_p
  show False
  exact p_and_not_p.2 p_and_not_p.1`,
        },
        {
          id: 'u4l1-09',
          type: 'type',
          prompt: 'Type the term to put after `exact` so that it closes this goal.',
          goal: `p q : Prop
p_to_q : p → q
proof_p : p
⊢ q`,
          answer: 'p_to_q proof_p',
          accept: ['(p_to_q proof_p)', 'p_to_q <| proof_p', 'p_to_q $ proof_p', 'exact p_to_q proof_p', 'exact (p_to_q proof_p)'],
          placeholder: 'a term',
          explain: 'A proof of `p → q` is a function, so applying it to `proof_p : p` gives a proof of `q`. `exact` accepts any term you could have written in term mode.',
          lean: `example (p q : Prop) (p_to_q : p → q)
    (proof_p : p) : q := by
  exact p_to_q proof_p`,
        },
        {
          id: 'u4l1-10',
          type: 'blank',
          prompt: 'Fill in the two tactics.',
          code: `example (p q r : Prop) (q_to_r : q → r)
    (p_to_q : p → q) : p → r := by
  ___ proof_p
  ___ q_to_r (p_to_q proof_p)`,
          bank: ['intro', 'exact', 'assume', 'fun', 'show', 'rfl'],
          answer: ['intro', 'exact'],
          explain: '`intro proof_p` turns the goal `p → r` into `r` with `proof_p : p` in the context; `exact` then hands over a complete proof of `r`. `assume proof_p` is Lean 3 (Mathlib\'s newer `assume` wants a statement, not a name), and `fun` belongs in terms, not tactic blocks.',
          lean: `example (p q r : Prop) (q_to_r : q → r)
    (p_to_q : p → q) : p → r := by
  intro proof_p
  exact q_to_r (p_to_q proof_p)`,
        },
        {
          id: 'u4l1-11',
          type: 'order',
          prompt: 'Put the proof in order.',
          given: `example (p q : Prop) :
    p → q → p ∧ q := by`,
          lines: ['  intro proof_p', '  intro proof_q', '  exact ⟨proof_p, proof_q⟩'],
          distractors: ['  exact proof_p', '  exact (proof_p, proof_q)'],
          explain: '`intro` names hypotheses in the order the arrows list them, so swapping the two `intro` lines would give `proof_q : p` and `proof_p : q`, names that lie, and break the last line. A proof of `∧` is built with angle brackets `⟨proof_p, proof_q⟩`; round brackets `(proof_p, proof_q)` build pairs of data, not proofs.',
          lean: `example (p q : Prop) :
    p → q → p ∧ q := by
  intro proof_p
  intro proof_q
  exact ⟨proof_p, proof_q⟩`,
        },
        {
          id: 'u4l1-12',
          type: 'type',
          prompt: 'The goal is `⊢ p → q → p`. Type one line that introduces both hypotheses, as `proof_p : p` and `proof_q : q`.',
          answer: 'intro proof_p proof_q',
          accept: ['intros proof_p proof_q', 'rintro proof_p proof_q', 'intro proof_p; intro proof_q', 'intro proof_p <;> intro proof_q'],
          placeholder: 'tactic',
          explain: '`intro` takes several names and introduces them left to right: `intro proof_p proof_q` is `intro proof_p` followed by `intro proof_q`. Afterwards the goal is `p`, so `exact proof_p` finishes.',
          lean: `example (p q : Prop) : p → q → p := by
  intro proof_p proof_q
  exact proof_p`,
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
          text: '`exact` needs a proof of the goal itself. `apply` is more patient: if `p_to_q : p → q` and the goal is `q`, then `apply p_to_q` matches the conclusion `q` against the goal and leaves you to prove the premise `p`.\n\nThis is backward reasoning: to show `q`, it suffices to show `p`. After `apply p_to_q` below, the goal state is:',
          code: `example (p q : Prop) (p_to_q : p → q)
    (proof_p : p) : q := by
  apply p_to_q
  exact proof_p`,
          goal: `p q : Prop
p_to_q : p → q
proof_p : p
⊢ p`,
          lean: `example (p q : Prop) (p_to_q : p → q)
    (proof_p : p) : q := by
  apply p_to_q
  exact proof_p`,
        },
        {
          id: 'u4l2-02',
          type: 'choice',
          prompt: 'What is the goal after `apply q_to_r`?',
          goal: `p q r : Prop
p_to_q : p → q
q_to_r : q → r
proof_p : p
⊢ r`,
          options: ['`⊢ q`', '`⊢ p`', '`⊢ r`', '`No goals`'],
          answer: 0,
          explain: '`apply q_to_r` matches the conclusion `r` of `q_to_r : q → r` with the goal and asks for its premise, `q`. Then `apply p_to_q` would reduce that to `p`, and `exact proof_p` would finish.',
          lean: `example (p q r : Prop) (p_to_q : p → q)
    (q_to_r : q → r) (proof_p : p) :
    r := by
  apply q_to_r
  show q
  apply p_to_q
  exact proof_p`,
        },
        {
          id: 'u4l2-03',
          type: 'choice',
          prompt: 'In this goal state, which of these lines **fails**?',
          goal: `p q r : Prop
p_to_q : p → q
q_to_r : q → r
proof_p : p
⊢ r`,
          options: ['`exact q_to_r`', '`apply q_to_r`', '`exact q_to_r (p_to_q proof_p)`', '`apply q_to_r (p_to_q proof_p)`'],
          answer: 0,
          explain: '`q_to_r` proves `q → r`, not `r`, and `exact` refuses a proof that still wants arguments. `apply` accepts it and turns each missing premise into a new goal; given a complete proof, it simply closes the goal.',
          lean: `example (p q r : Prop) (p_to_q : p → q)
    (q_to_r : q → r) (proof_p : p) :
    r := by
  fail_if_success exact q_to_r
  exact q_to_r (p_to_q proof_p)

example (p q r : Prop) (p_to_q : p → q)
    (q_to_r : q → r) (proof_p : p) :
    r := by
  apply q_to_r (p_to_q proof_p)`,
        },
        {
          id: 'u4l2-04',
          type: 'blank',
          prompt: 'Fill in the two tactics.',
          code: `example (p q : Prop) (proof_p : p)
    (p_to_q : p → q) : q := by
  ___ p_to_q
  ___ proof_p`,
          bank: ['apply', 'exact', 'intro', 'rfl', 'assumption'],
          answer: ['apply', 'exact'],
          explain: '`apply p_to_q` reduces the goal `q` to `p`, and `exact proof_p` closes that. Starting with `exact p_to_q` fails, because `p_to_q` proves `p → q`, not `q`; `intro` needs a goal that is an implication.',
          lean: `example (p q : Prop) (proof_p : p)
    (p_to_q : p → q) : q := by
  apply p_to_q
  exact proof_p`,
        },
        {
          id: 'u4l2-05',
          type: 'learn',
          title: 'assumption and rfl',
          text: 'Two tactics that take no arguments.\n\n`assumption` searches the context for a hypothesis whose type matches the goal, and uses it.\n\n`rfl` closes a goal `a = b` when both sides are equal **by computation**, such as `2 + 3 = 5` in `ℕ`. It does not know theorems: `x + y = y + x` is true, but needs a proof (Unit 5).',
          code: `example (p q : Prop) (proof_p : p)
    (proof_q : q) : q := by
  assumption

example : 2 + 3 = 5 := by
  rfl`,
          lean: `example (p q : Prop) (proof_p : p)
    (proof_q : q) : q := by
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
x_pos : 0 < x
x_lt_y : x < y
y_pos : 0 < y
⊢ 0 < y`,
          answer: 'assumption',
          accept: ['trivial'],
          placeholder: 'tactic',
          explain: '`assumption` scans the context for a hypothesis matching the goal, here `y_pos`. It saves typing, but `exact y_pos` tells a reader which fact you used.',
          lean: `example (x y : ℝ) (x_pos : 0 < x)
    (x_lt_y : x < y) (y_pos : 0 < y) :
    0 < y := by
  assumption`,
        },
        {
          id: 'u4l2-09',
          type: 'learn',
          title: 'Several goals and ·',
          text: '`apply` leaves one goal per premise. `And.intro` takes a proof of `p` and a proof of `q`, so `apply And.intro` on `p ∧ q` leaves two goals, tagged `left` and `right`. Lean works on the first; the rest wait their turn.\n\nA centred dot `·` focuses on the first goal, and the indented block after it must close that goal. Type it as `\\.`; a plain `.` works too. The goal state after `apply And.intro`:',
          code: `example (p q : Prop) (proof_p : p)
    (proof_q : q) : p ∧ q := by
  apply And.intro
  · exact proof_p
  · exact proof_q`,
          goal: `case left
p q : Prop
proof_p : p
proof_q : q
⊢ p

case right
p q : Prop
proof_p : p
proof_q : q
⊢ q`,
          lean: `example (p q : Prop) (proof_p : p)
    (proof_q : q) : p ∧ q := by
  apply And.intro
  · exact proof_p
  · exact proof_q`,
        },
        {
          id: 'u4l2-10',
          type: 'match',
          prompt: 'Match each tactic with what it does.',
          pairs: [
            ['`exact x_pos`', 'close the goal with `x_pos`'],
            ['`apply p_to_q`', 'ask for the premise `p`'],
            ['`assumption`', 'find a matching hypothesis'],
            ['`rfl`', 'close `a = a` by computing'],
            ['`·`', 'focus on the first goal'],
          ],
          explain: '`exact` and `assumption` finish a goal; `apply` may create new ones; `rfl` only knows computation; `·` organises a proof with several goals.',
        },
        {
          id: 'u4l2-11',
          type: 'choice',
          prompt: 'How many goals are open right after `apply pq_to_r`?',
          code: `example (p q r : Prop)
    (proof_p : p) (proof_q : q)
    (pq_to_r : p → q → r) : r := by
  apply pq_to_r`,
          options: ['Two: `p`, then `q`', 'One: `p ∧ q`', 'One: `p → q`', 'None: the goal is closed'],
          answer: 0,
          explain: '`apply pq_to_r` matches the conclusion `r` and asks for **every** premise of `pq_to_r`, each as its own goal, in order. Two `·` blocks, `exact proof_p` and `exact proof_q`, would close them.',
          lean: `example (p q r : Prop)
    (proof_p : p) (proof_q : q)
    (pq_to_r : p → q → r) : r := by
  apply pq_to_r
  · exact proof_p
  · exact proof_q`,
        },
        {
          id: 'u4l2-12',
          type: 'order',
          prompt: 'Prove that a product of positive reals is positive, using `mul_pos : 0 < a → 0 < b → 0 < a * b`.',
          given: `example (x y : ℝ) (x_pos : 0 < x)
    (y_pos : 0 < y) : 0 < x * y := by`,
          lines: ['  apply mul_pos', '  · exact x_pos', '  · exact y_pos'],
          distractors: ['  · exact x', '  apply mul_pos x y'],
          explain: '`apply mul_pos` leaves `0 < x` and then `0 < y`, in the order of the premises, and each `·` closes one. `x` is a number, not a proof that it is positive, and the explicit arguments of `mul_pos` are proofs.',
          lean: `example (x y : ℝ) (x_pos : 0 < x)
    (y_pos : 0 < y) : 0 < x * y := by
  apply mul_pos
  · exact x_pos
  · exact y_pos`,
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
          code: `example (p q : Prop) (proof_p : p)
    (proof_q : q) : p ∧ q := by
  constructor
  · exact proof_p
  · exact proof_q`,
          lean: `example (p q : Prop) (proof_p : p)
    (proof_q : q) : p ∧ q := by
  constructor
  · exact proof_p
  · exact proof_q

example (p q : Prop) (proof_q : q) :
    p ∨ q := by
  right
  exact proof_q`,
        },
        {
          id: 'u4l3-02',
          type: 'choice',
          prompt: 'Which tactic turns this goal into two goals?',
          goal: `x : ℝ
x_pos : 0 < x
⊢ 0 < x ∧ 0 ≤ x`,
          options: ['`constructor`', '`left`', '`intro x_pos`', '`exact x_pos`'],
          answer: 0,
          explain: 'A goal `A ∧ B` needs two proofs, so `constructor` leaves `A` and then `B`. `left` and `right` are for `∨`, `intro` needs an implication, and `x_pos` proves only the first half.',
          lean: `example (x : ℝ) (x_pos : 0 < x) :
    0 < x ∧ 0 ≤ x := by
  fail_if_success left
  fail_if_success intro x_pos
  fail_if_success exact x_pos
  constructor
  · exact x_pos
  · exact le_of_lt x_pos`,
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
    intro p_and_q
    exact ⟨p_and_q.2, p_and_q.1⟩
  · show q ∧ p → p ∧ q
    intro q_and_p
    exact ⟨q_and_p.2, q_and_p.1⟩`,
        },
        {
          id: 'u4l3-04',
          type: 'type',
          prompt: 'Type the one-word tactic that picks the side of `∨` you can prove here.',
          goal: `p q : Prop
proof_q : q
⊢ p ∨ q`,
          answer: 'right',
          placeholder: 'tactic',
          explain: '`right` replaces the goal `p ∨ q` by `q`, which `proof_q` proves. Choose the side you can actually prove: after `left` you would be stuck proving `p` with nothing to go on.',
          lean: `example (p q : Prop) (proof_q : q) :
    p ∨ q := by
  right
  exact proof_q`,
        },
        {
          id: 'u4l3-05',
          type: 'learn',
          title: 'Using: obtain and rcases',
          text: 'To **use** a compound hypothesis, take it apart.\n\nFor `p_and_q : p ∧ q`, `obtain ⟨proof_p, proof_q⟩ := p_and_q` splits it into `proof_p : p` and `proof_q : q`. (`rcases p_and_q with ⟨proof_p, proof_q⟩` does the same.)\n\nFor `p_or_q : p ∨ q` you do not know which side holds, so you must handle both: `rcases p_or_q with proof_p | proof_q` leaves one goal with `proof_p : p` and a second with `proof_q : q`.',
          code: `example (p q r : Prop) (p_or_q : p ∨ q)
    (p_to_r : p → r) (q_to_r : q → r) :
    r := by
  rcases p_or_q with proof_p | proof_q
  · exact p_to_r proof_p
  · exact q_to_r proof_q`,
          lean: `example (p q r : Prop) (p_or_q : p ∨ q)
    (p_to_r : p → r) (q_to_r : q → r) :
    r := by
  rcases p_or_q with proof_p | proof_q
  · exact p_to_r proof_p
  · exact q_to_r proof_q`,
        },
        {
          id: 'u4l3-06',
          type: 'choice',
          prompt: 'With `p_or_q : p ∨ q` in the context, what does `rcases p_or_q with proof_p | proof_q` produce?',
          options: [
            'Two goals, one per side of `∨`',
            'One goal with `proof_p : p` and `proof_q : q`',
            'One goal with `proof_p : p ∨ q`',
            'An error: `rcases` is only for `∧`',
          ],
          answer: 0,
          explain: 'Knowing `p ∨ q` does not tell you which side holds, so you prove the goal twice: once assuming `proof_p : p`, once assuming `proof_q : q`. In a pattern, `|` separates alternatives and `⟨…, …⟩` lists the parts of an `∧`.',
          lean: `example (p q : Prop) (p_or_q : p ∨ q) :
    q ∨ p := by
  rcases p_or_q with proof_p | proof_q
  · exact Or.inr proof_p
  · exact Or.inl proof_q`,
        },
        {
          id: 'u4l3-07',
          type: 'match',
          prompt: 'Match each situation with the tactic that makes progress.',
          pairs: [
            ['goal `p ∧ q`', '`constructor`'],
            ['goal `p ∨ q`', '`left` or `right`'],
            ['goal `p → q`', '`intro proof_p`'],
            ['`p_and_q : p ∧ q`', '`obtain ⟨…⟩ := p_and_q`'],
            ['`p_or_q : p ∨ q`', '`rcases p_or_q with … | …`'],
          ],
          explain: 'Goals are built up (`constructor`, `left`, `right`, `intro`); hypotheses are taken apart (`obtain`, `rcases`). The shape of the formula tells you which tactic to reach for.',
        },
        {
          id: 'u4l3-08',
          type: 'blank',
          prompt: 'Take the hypothesis apart and finish the proof.',
          code: `example (x : ℝ)
    (x_bounds : 0 < x ∧ x < 1) :
    0 < x := by
  ___ ⟨x_pos, x_lt_one⟩ := x_bounds
  exact ___`,
          bank: ['obtain', 'rcases', 'cases', 'x_pos', 'x_lt_one', 'x_bounds.2'],
          answer: ['obtain', 'x_pos'],
          explain: '`obtain ⟨x_pos, x_lt_one⟩ := x_bounds` splits the conjunction into `x_pos : 0 < x` and `x_lt_one : x < 1`, and the first is exactly the goal. The angle brackets mirror how you would build `x_bounds` with `⟨_, _⟩`; `rcases` writes it `rcases x_bounds with ⟨x_pos, x_lt_one⟩`.',
          lean: `example (x : ℝ)
    (x_bounds : 0 < x ∧ x < 1) :
    0 < x := by
  obtain ⟨x_pos, x_lt_one⟩ := x_bounds
  exact x_pos`,
        },
        {
          id: 'u4l3-09',
          type: 'order',
          prompt: 'Prove that `∧` is symmetric.',
          given: `example (p q : Prop) :
    p ∧ q → q ∧ p := by`,
          lines: ['  intro p_and_q', '  obtain ⟨proof_p, proof_q⟩ := p_and_q', '  constructor', '  · exact proof_q', '  · exact proof_p'],
          distractors: ['  cases p_and_q with proof_p proof_q', '  exact ⟨proof_p, proof_q⟩'],
          explain: 'Read the shapes: an implication, so `intro`; a hypothesis `p ∧ q`, so `obtain`; a goal `q ∧ p`, so `constructor`, with `q` first. `cases p_and_q with proof_p proof_q` is Lean 3 syntax and does not parse in Lean 4.',
          lean: `example (p q : Prop) :
    p ∧ q → q ∧ p := by
  intro p_and_q
  obtain ⟨proof_p, proof_q⟩ := p_and_q
  constructor
  · exact proof_q
  · exact proof_p`,
        },
        {
          id: 'u4l3-10',
          type: 'learn',
          title: 'cases, with named branches',
          text: 'The core tactic `cases` also splits `p_or_q : p ∨ q`. It names each branch after the constructor that could have built `p_or_q`: `inl` (it was `Or.inl proof_p`, so `p` holds) and `inr` (it was `Or.inr proof_q`, so `q` holds).\n\nEach branch is written `| inl proof_p => …`: the constructor, a name for the proof it carries, then the tactics for that case.',
          code: `example (p q r : Prop) (p_or_q : p ∨ q)
    (p_to_r : p → r) (q_to_r : q → r) :
    r := by
  cases p_or_q with
  | inl proof_p => exact p_to_r proof_p
  | inr proof_q => exact q_to_r proof_q`,
          lean: `example (p q r : Prop) (p_or_q : p ∨ q)
    (p_to_r : p → r) (q_to_r : q → r) :
    r := by
  cases p_or_q with
  | inl proof_p => exact p_to_r proof_p
  | inr proof_q => exact q_to_r proof_q`,
        },
        {
          id: 'u4l3-11',
          type: 'blank',
          prompt: 'Name the two branches of `cases`.',
          code: `example (p q : Prop) (p_or_q : p ∨ q) :
    q ∨ p := by
  cases p_or_q with
  | ___ proof_p => exact Or.inr proof_p
  | ___ proof_q => exact Or.inl proof_q`,
          bank: ['inl', 'inr', 'left', 'right', 'mp', 'mpr'],
          answer: ['inl', 'inr'],
          explain: 'Branches of `cases` are named after the constructors of `Or`: `inl` carries a proof of the left side, `inr` of the right. `left` and `right` are tactics, and `mp`/`mpr` are the two halves of an `↔`.',
          lean: `example (p q : Prop) (p_or_q : p ∨ q) :
    q ∨ p := by
  cases p_or_q with
  | inl proof_p => exact Or.inr proof_p
  | inr proof_q => exact Or.inl proof_q`,
        },
        {
          id: 'u4l3-12',
          type: 'order',
          prompt: 'Prove that `∨` is symmetric, using `left` and `right`.',
          given: `example (p q : Prop) :
    p ∨ q → q ∨ p := by`,
          lines: ['  intro p_or_q', '  rcases p_or_q with proof_p | proof_q', '  · right', '    exact proof_p', '  · left', '    exact proof_q'],
          distractors: ['  cases p_or_q with proof_p proof_q', '  exact Or.inl proof_p'],
          explain: '`rcases` leaves one goal per side of the `∨`, first the `p` case. In each, choose the side of `q ∨ p` that the hypothesis proves: `proof_p : p` is the **right** side of `q ∨ p`.',
          lean: `example (p q : Prop) :
    p ∨ q → q ∨ p := by
  intro p_or_q
  rcases p_or_q with proof_p | proof_q
  · right
    exact proof_p
  · left
    exact proof_q`,
        },
        {
          id: 'u4l3-13',
          type: 'type',
          prompt: 'For `p_or_q : p ∨ q`, type the pattern that completes `rcases p_or_q with …`, giving `proof_p : p` in the first case and `proof_q : q` in the second.',
          answer: 'proof_p | proof_q',
          accept: ['(proof_p | proof_q)', '⟨proof_p⟩ | ⟨proof_q⟩'],
          placeholder: 'pattern',
          explain: 'In an `rcases` pattern, `|` separates the alternatives of an `∨`, and `⟨…, …⟩` lists the parts of an `∧`. So `proof_p | proof_q` reads: either `proof_p : p` or `proof_q : q`.',
          lean: `example (p q : Prop) (p_or_q : p ∨ q) :
    q ∨ p := by
  rcases p_or_q with proof_p | proof_q
  · right
    exact proof_p
  · left
    exact proof_q`,
        },
      ],
    },
  ],
});
