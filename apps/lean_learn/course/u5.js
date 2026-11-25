/* Unit 5 — Rewriting and automation. rw with hypotheses and library lemmas; simp, norm_num, decide and omega; ring, linarith, nlinarith, positivity and calc chains. */
LeanCourse.unit({
  id: 'u5',
  order: 5,
  title: 'Rewriting and automation',
  blurb: 'Substitute with rw, then let simp, norm_num, omega, ring and linarith do the sums.',
  guide: [
    {
      title: 'Rewriting with rw',
      text: 'If `h : a = b`, then `rw [h]` replaces every `a` in the goal by `b` and then tries `rfl`, so a goal that has become `b = b` closes on its own. If there is no `a` to find, `rw` fails.\n\n`rw [← h]` rewrites the other way (`b` becomes `a`), `rw [h] at h\'` rewrites inside a hypothesis, and `rw [h₁, h₂]` does several rewrites in turn.\n\nMathlib lemmas are equations too. Without arguments, `rw [add_comm]` grabs the first sum it meets; `rw [add_comm a b]` flips exactly `a + b`.',
      code: `example (x y : ℝ) (h : x = y)
    (hx : 0 < x) : 0 < y := by
  rw [← h]
  exact hx`,
    },
    {
      title: 'Which tool for which goal',
      text: 'Only numerals, in ℝ or ℚ: `norm_num`.\n\nA statement with no variables, about ℕ, ℤ or `Bool`: `decide`.\n\nLinear arithmetic in ℕ or ℤ, using hypotheses and truncated subtraction: `omega`.\n\nA tidy-up with standard identities such as `x + 0 = x`: `simp`, or `simp [h]` to use your own equation as well.\n\nA polynomial identity: `ring`. It never reads hypotheses.\n\nA linear (in)equality over ℝ that follows from hypotheses: `linarith`. With products: `nlinarith`, perhaps with a hint.\n\n`0 < e`, `0 ≤ e` or `e ≠ 0`: `positivity`.',
    },
    {
      title: 'Chains with calc',
      text: 'A `calc` block is the chain of (in)equalities you would write on a blackboard, one justified step per line. The first step names its left-hand side; after that, `_` stands for the previous right-hand side.\n\nLean glues the relations together. A single strict `<` anywhere in a chain of `<`, `≤` and `=` makes the conclusion strict.',
      code: `example (a b : ℝ) (hab : a ≤ b) :
    a + 1 < b + 2 := by
  calc a + 1 ≤ b + 1 := by linarith
    _ < b + 2 := by linarith`,
    },
  ],
  cheats: [
    { name: 'rw', use: 'rw [h]', text: 'With `h : a = b`: replace every `a` in the goal by `b`, then try `rfl`. Fails if the goal contains no `a`.' },
    { name: 'rw ←', use: 'rw [← h]', text: 'Rewrite right to left: every `b` becomes `a`. Type the arrow as `\\l` or `<-`.' },
    { name: 'rw … at', use: 'rw [h] at h\'', text: 'Rewrite inside the hypothesis `h\'` instead of the goal.' },
    { name: 'rw with a lemma', use: 'rw [add_comm a b]', text: 'Rewrite with a library equation. Explicit arguments pick out which subterm gets rewritten.' },
    { name: 'simp', use: 'simp', text: 'Simplify the goal with the lemmas Mathlib tags `@[simp]`; closes it if it becomes `True`. Fails if nothing changes.' },
    { name: 'simp at', use: 'simp at h', text: 'Simplify the hypothesis `h` instead of the goal.' },
    { name: 'simp [ ]', use: 'simp [h]', text: 'Simplify, also rewriting with `h` (or any lemmas listed). Plain `simp` ignores your hypotheses.' },
    { name: 'norm_num', use: 'norm_num', text: 'Evaluate numerals and prove numeric (in)equalities such as `(1 : ℝ) / 2 < 1`.' },
    { name: 'omega', use: 'omega', text: 'Linear arithmetic over ℕ and ℤ, using hypotheses. Understands truncated subtraction, and `/` and `%` by numerals.' },
    { name: 'ring', use: 'ring', text: 'Prove an identity of commutative rings by normalising both sides. Ignores hypotheses.' },
    { name: 'linarith', use: 'linarith', text: 'Prove a linear `<`, `≤` or `=` by combining hypotheses linearly. Works best over ℝ and ℚ.' },
    { name: 'nlinarith', use: 'nlinarith [sq_nonneg (a - b)]', text: 'Like `linarith`, but also multiplies hypotheses in pairs. Extra facts go in the brackets.' },
    { name: 'positivity', use: 'positivity', text: 'Prove `0 < e`, `0 ≤ e` or `e ≠ 0` from the way `e` is built: squares, sums, products, and so on.' },
    { name: 'calc', use: 'calc a = b := by rw [h]\n  _ = c := by ring', text: 'A chain of (in)equalities with one justified step per line; `_` is the previous right-hand side.' },
  ],
  lessons: [
    // ------------------------------------------------------------------
    {
      id: 'u5l1',
      title: 'Rewriting with rw',
      items: [
        {
          id: 'u5l1-01',
          type: 'learn',
          title: 'Equals for equals',
          text: 'Given `h : a = b`, the tactic `rw [h]` (short for rewrite) finds `a` in the goal and replaces **every** occurrence by `b`. Then it tries `rfl`, so a goal that has turned into `b = b` closes by itself.\n\nThe square brackets are required: they hold a list of equations.',
          code: `example (x y : ℝ) (h : x = y) :
    x + x = y + y := by
  rw [h]`,
          goal: `x y : ℝ
h : x = y
⊢ x + x = y + y`,
          lean: `example (x y : ℝ) (h : x = y) :
    x + x = y + y := by
  rw [h]`,
        },
        {
          id: 'u5l1-02',
          type: 'choice',
          prompt: 'What does `rw [h]` do to this goal?',
          goal: `x y : ℝ
h : x = 2 * y
⊢ x + 1 = 2 * y + 1`,
          options: [
            'Closes it',
            'Leaves `2 * y + 1 = 2 * y + 1`',
            'Leaves `x + 1 = x + 1`',
            'Error: `x` is not the whole goal',
          ],
          answer: 0,
          explain: '`rw [h]` swaps every `x` for `2 * y`, giving `2 * y + 1 = 2 * y + 1`, and then tries `rfl`, which closes it. The rewrite runs left to right: the left side of `h` is what gets replaced, wherever it sits in the goal.',
          lean: `example (x y : ℝ) (h : x = 2 * y) :
    x + 1 = 2 * y + 1 := by
  rw [h]`,
        },
        {
          id: 'u5l1-03',
          type: 'choice',
          prompt: 'Same `h`, different goal. What does `rw [h]` do now?',
          goal: `x y : ℝ
h : x = 2 * y
⊢ 2 * y = 6`,
          options: [
            'Error: no `x` in the goal',
            'Leaves `x = 6`',
            'Leaves the goal unchanged',
            'Closes it',
          ],
          answer: 0,
          explain: '`rw [h]` hunts for the left side, `x`, finds none and fails: a rewrite that cannot happen is an error, not a quiet no-op. To turn `2 * y` into `x` you need the reverse direction, which comes next.',
          lean: `example (x y : ℝ) (h : x = 2 * y)
    (h6 : x = 6) : 2 * y = 6 := by
  fail_if_success rw [h]
  rw [← h]
  exact h6`,
        },
        {
          id: 'u5l1-04',
          type: 'learn',
          title: 'Backwards, and in hypotheses',
          text: '`rw [← h]` uses `h : a = b` from right to left: it replaces `b` by `a`. Type the arrow as `\\l` (or write `<-`).\n\n`rw [h] at h\'` rewrites inside the hypothesis `h\'` instead of the goal. And `rw [h₁, h₂]` performs two rewrites, one after the other.\n\nHere are two proofs of the same fact.',
          code: `-- change the goal
example (x y : ℝ) (h : x = y)
    (hx : 0 < x) : 0 < y := by
  rw [← h]
  exact hx
-- or change the hypothesis
example (x y : ℝ) (h : x = y)
    (hx : 0 < x) : 0 < y := by
  rw [h] at hx
  exact hx`,
          lean: `-- change the goal
example (x y : ℝ) (h : x = y)
    (hx : 0 < x) : 0 < y := by
  rw [← h]
  exact hx
-- or change the hypothesis
example (x y : ℝ) (h : x = y)
    (hx : 0 < x) : 0 < y := by
  rw [h] at hx
  exact hx`,
        },
        {
          id: 'u5l1-05',
          type: 'match',
          prompt: 'Suppose `h : a = b`. Match each call to what it does.',
          pairs: [
            ['`rw [h]`', 'goal: `a` becomes `b`'],
            ['`rw [← h]`', 'goal: `b` becomes `a`'],
            ['`rw [h] at h\'`', 'in `h\'`: `a` becomes `b`'],
            ['`rw [h, h₂]`', 'two rewrites, in order'],
          ],
          explain: 'The arrow flips the direction; `at` moves the action from the goal to a hypothesis; a list runs its rewrites one after another.',
        },
        {
          id: 'u5l1-06',
          type: 'choice',
          prompt: 'Which line turns the goal into `0 < x`?',
          goal: `x y : ℝ
h : x = y
hx : 0 < x
⊢ 0 < y`,
          options: [
            '`rw [← h]`',
            '`rw [h]`',
            '`rw [h] at hx`',
            '`rw [← h] at hx`',
          ],
          answer: 0,
          explain: 'The goal mentions `y`, the right side of `h`, so rewrite right to left: `rw [← h]` turns `y` into `x`. `rw [h]` finds no `x` in the goal, `rw [← h] at hx` finds no `y` in `hx`, and `rw [h] at hx` works but changes `hx`, not the goal.',
          lean: `example (x y : ℝ) (h : x = y)
    (hx : 0 < x) : 0 < y := by
  fail_if_success rw [h]
  fail_if_success rw [← h] at hx
  rw [← h]
  exact hx`,
        },
        {
          id: 'u5l1-07',
          type: 'blank',
          prompt: 'This time, rewrite the hypothesis instead of the goal.',
          code: `example (x y : ℝ) (h : x = y)
    (hx : 0 < x) : 0 < y := by
  rw [___] at ___
  exact hx`,
          bank: ['h', 'hx', '← h', 'x'],
          answer: ['h', 'hx'],
          explain: '`rw [h] at hx` turns `hx : 0 < x` into `hx : 0 < y`, which is exactly the goal. The equation goes in the brackets; the hypothesis being changed goes after `at`.',
          lean: `example (x y : ℝ) (h : x = y)
    (hx : 0 < x) : 0 < y := by
  rw [h] at hx
  exact hx`,
        },
        {
          id: 'u5l1-08',
          type: 'type',
          prompt: 'Type the `rw` call that turns the goal into `a = 5`, so that `exact ha` can finish.',
          goal: `a b : ℝ
h : a = b + 1
ha : a = 5
⊢ b + 1 = 5`,
          answer: 'rw [← h]',
          accept: ['rw [←h]', 'rw [<-h]', 'rewrite [← h]', 'rewrite [←h]', 'rw [h.symm]', 'rw [Eq.symm h]'],
          placeholder: 'rw [...]',
          explain: 'The goal contains `b + 1`, the right side of `h`, so rewrite right to left: `rw [← h]` replaces `b + 1` by `a`. A rewrite can match a whole expression, not just a single variable.',
          lean: `example (a b : ℝ) (h : a = b + 1)
    (ha : a = 5) : b + 1 = 5 := by
  rw [← h]
  exact ha

-- h.symm : b + 1 = a does the same job
example (a b : ℝ) (h : a = b + 1)
    (ha : a = 5) : b + 1 = 5 := by
  rw [h.symm]
  exact ha`,
        },
        {
          id: 'u5l1-09',
          type: 'learn',
          title: 'Rewriting with lemmas',
          text: 'Any proof of an equation can go in the brackets, including Mathlib lemmas such as `mul_one a : a * 1 = a` or `mul_comm a b : a * b = b * a`.\n\nWithout arguments, `rw [mul_comm]` rewrites the **first** product it meets, which may not be the one you meant. Arguments pin it down: `rw [mul_comm a b]` flips exactly `a * b`.',
          code: `example (a b c : ℝ) :
    a * b * c = b * a * c := by
  rw [mul_comm a b]`,
          lean: `example (a b c : ℝ) :
    a * b * c = b * a * c := by
  rw [mul_comm a b]`,
        },
        {
          id: 'u5l1-10',
          type: 'type',
          prompt: 'Type the name of the Mathlib lemma `L` for which `rw [L]` closes this goal.',
          goal: `x : ℝ
⊢ x * 1 = x`,
          answer: 'mul_one',
          accept: ['mul_one x', 'MulOneClass.mul_one', 'rw [mul_one]', 'rw [mul_one x]'],
          placeholder: 'lemma name',
          explain: '`mul_one x : x * 1 = x`, so after the rewrite the goal reads `x = x` and `rw` closes it with `rfl`. Such names spell out the left side: `mul_one` is `_ * 1`, `zero_mul` is `0 * _`, `add_zero` is `_ + 0`.',
          lean: `example (x : ℝ) : x * 1 = x := by
  rw [mul_one]`,
        },
        {
          id: 'u5l1-11',
          type: 'choice',
          prompt: 'Which line closes this goal?',
          goal: `a b c : ℝ
⊢ a + b + c = b + a + c`,
          options: [
            '`rw [add_comm a b]`',
            '`rw [add_comm]`',
            '`rw [add_comm a c]`',
            '`rw [add_assoc]`',
          ],
          answer: 0,
          explain: 'Explicit arguments pin down the subterm: `add_comm a b` flips exactly `a + b`, while bare `add_comm` grabs the first sum it meets, the whole left side, giving `c + (a + b)`. There is no `a + c` to find, and `add_assoc` only regroups.',
          lean: `example (a b c : ℝ) :
    a + b + c = b + a + c := by
  rw [add_comm a b]

-- there is no a + c, so rw fails
example (a b c : ℝ) :
    a + b + c = b + a + c := by
  fail_if_success rw [add_comm a c]
  rw [add_comm a b]

-- bare add_comm flips the outer sum
example (a b c : ℝ) :
    a + b + c = b + a + c := by
  rw [add_comm]
  show c + (a + b) = b + a + c
  rw [add_comm c, add_comm a b]`,
        },
        {
          id: 'u5l1-12',
          type: 'order',
          prompt: 'Put the rewrites in an order that works. (`two_mul c : 2 * c = c + c`.)',
          given: `example (a b c : ℝ) (h₁ : a = b + c)
    (h₂ : b = c) : a = 2 * c := by`,
          lines: ['  rw [h₁]', '  rw [h₂]', '  rw [two_mul]'],
          alt: [
            ['  rw [two_mul]', '  rw [h₁]', '  rw [h₂]'],
            ['  rw [h₁]', '  rw [two_mul]', '  rw [h₂]'],
          ],
          distractors: ['  rw [← h₁]', '  exact h₂'],
          explain: 'A rewrite needs its pattern in the goal: `b` only appears once `rw [h₁]` has run, so `h₁` comes before `h₂`, while `two_mul` can go anywhere. The last rewrite leaves `c + c = c + c`, which `rfl` closes; in one line, `rw [h₁, h₂, two_mul]`.',
          lean: `example (a b c : ℝ) (h₁ : a = b + c)
    (h₂ : b = c) : a = 2 * c := by
  rw [h₁]
  rw [h₂]
  rw [two_mul]

-- two_mul may also go first, or in the middle
example (a b c : ℝ) (h₁ : a = b + c)
    (h₂ : b = c) : a = 2 * c := by
  rw [two_mul]
  rw [h₁]
  rw [h₂]

example (a b c : ℝ) (h₁ : a = b + c)
    (h₂ : b = c) : a = 2 * c := by
  rw [h₁]
  rw [two_mul]
  rw [h₂]

-- h₂ cannot go first: no b in the goal yet
example (a b c : ℝ) (h₁ : a = b + c)
    (h₂ : b = c) : a = 2 * c := by
  fail_if_success rw [h₂]
  rw [h₁, h₂, two_mul]`,
        },
      ],
    },
    // ------------------------------------------------------------------
    {
      id: 'u5l2',
      title: 'simp and the deciders',
      items: [
        {
          id: 'u5l2-01',
          type: 'learn',
          title: 'The simplifier',
          text: '`simp` rewrites with the thousands of lemmas Mathlib tags `@[simp]`, such as `x + 0 = x` and `x * 1 = x`, over and over until nothing changes. If the goal becomes `True`, it is closed. If no lemma applies at all, `simp` fails, reporting that it made no progress.\n\n`simp` ignores your hypotheses unless you hand them over: `simp [h]` adds `h` as an extra rewrite rule, and `simp at h` simplifies `h` instead of the goal.',
          code: `example (x y : ℝ) (h : x = y) :
    x * 1 + 0 = y := by
  simp [h]`,
          lean: `example (x y : ℝ) (h : x = y) :
    x * 1 + 0 = y := by
  simp [h]`,
        },
        {
          id: 'u5l2-02',
          type: 'choice',
          prompt: 'Which call closes this goal?',
          goal: `x y : ℝ
h : x = y
⊢ x + 0 = y`,
          options: [
            '`simp [h]`',
            '`simp`',
            '`simp at h`',
            '`rw [add_zero]`',
          ],
          answer: 0,
          explain: 'Plain `simp` stops at `x = y`, because it never reads `h` unless asked; `simp [h]` also rewrites `x` to `y` and finishes. `simp at h` finds nothing to simplify in `h`, and `rw [add_zero]` leaves `x = y`.',
          lean: `example (x y : ℝ) (h : x = y) :
    x + 0 = y := by
  simp [h]

-- plain simp stops at x = y
example (x y : ℝ) (h : x = y) :
    x + 0 = y := by
  simp
  exact h

-- nothing to simplify in h
example (x y : ℝ) (h : x = y) :
    x + 0 = y := by
  fail_if_success simp at h
  simp [h]`,
        },
        {
          id: 'u5l2-03',
          type: 'choice',
          prompt: 'What happens if you run `simp` here?',
          goal: `x y : ℝ
h : x = y
⊢ x = y`,
          options: [
            'It fails: no progress',
            'It closes the goal using `h`',
            'The goal becomes `y = y`',
            'The goal becomes `True`',
          ],
          answer: 0,
          explain: 'No `@[simp]` lemma applies to `x = y` and `simp` does not look at `h`, so it fails with a no-progress error; `exact h` is the right tool. Automation is for routine steps, not for reading your mind.',
          lean: `example (x y : ℝ) (h : x = y) :
    x = y := by
  fail_if_success simp
  exact h`,
        },
        {
          id: 'u5l2-04',
          type: 'type',
          prompt: 'Type the tactic call that simplifies the hypothesis `h` (not the goal) to `x = 5`.',
          goal: `x : ℝ
h : x * 1 + 0 = 5
⊢ x = 5`,
          answer: 'simp at h',
          accept: [
            'norm_num at h',
            'rw [mul_one, add_zero] at h',
            'rw [add_zero, mul_one] at h',
            'simp only [mul_one, add_zero] at h',
            'simp only [add_zero, mul_one] at h',
          ],
          placeholder: 'simp ...',
          explain: '`simp at h` works on `h` using `mul_one` and `add_zero`, leaving `h : x = 5`; then `exact h` finishes. Like `rw`, `simp` takes `at h` to change where it acts.',
          lean: `example (x : ℝ) (h : x * 1 + 0 = 5) :
    x = 5 := by
  simp at h
  exact h

-- norm_num at h does the same here
example (x : ℝ) (h : x * 1 + 0 = 5) :
    x = 5 := by
  norm_num at h
  exact h`,
        },
        {
          id: 'u5l2-05',
          type: 'learn',
          title: 'Three calculators',
          text: '`norm_num` evaluates numerals: it proves `(2 : ℝ) + 2 = 4`, `(1 : ℝ) / 2 < 1` or `(7 : ℝ) ≠ 0`, including in ℝ, where `#eval` cannot help.\n\n`decide` computes the truth of a statement with **no variables**, over ℕ, ℤ or `Bool`. It cannot run on ℝ.\n\n`omega` proves linear goals over ℕ and ℤ, using your hypotheses, and knows that ℕ subtraction truncates.',
          code: `example : (1 : ℝ) / 2 < 1 := by
  norm_num
example : 17 % 5 = 2 := by
  decide
example (n : ℕ) (h : 3 ≤ n) :
    n - 3 + 3 = n := by
  omega`,
          lean: `example : (1 : ℝ) / 2 < 1 := by
  norm_num
example : 17 % 5 = 2 := by
  decide
example (n : ℕ) (h : 3 ≤ n) :
    n - 3 + 3 = n := by
  omega`,
        },
        {
          id: 'u5l2-06',
          type: 'match',
          prompt: 'Match each tactic to its job.',
          pairs: [
            ['`simp`', 'rewrite with simp lemmas'],
            ['`norm_num`', 'numeral sums, even in ℝ'],
            ['`decide`', 'ℕ/ℤ/Bool, no variables'],
            ['`omega`', 'linear ℕ/ℤ with hypotheses'],
          ],
          explain: '`simp` normalises with library identities, `norm_num` does the numerical sums (in ℝ too), `decide` runs an algorithm on a statement with no variables in a computable type, and `omega` solves linear problems over ℕ and ℤ from your hypotheses.',
        },
        {
          id: 'u5l2-07',
          type: 'choice',
          prompt: 'Which tactic proves `(3 : ℝ) < 5`?',
          options: ['`norm_num`', '`decide`', '`omega`'],
          answer: 0,
          explain: '`norm_num` evaluates numerals in any ordered field. `decide` has to compute the answer, and Mathlib\'s order on ℝ is not computable; `omega` only speaks ℕ and ℤ.',
          lean: `example : (3 : ℝ) < 5 := by
  fail_if_success decide
  fail_if_success omega
  norm_num`,
        },
        {
          id: 'u5l2-08',
          type: 'choice',
          prompt: 'Which tactic closes this goal?',
          goal: `n : ℕ
h : n < 4
⊢ n + 1 ≤ 4`,
          options: ['`omega`', '`decide`', '`simp`'],
          answer: 0,
          explain: 'Without `h` the goal is false (try `n = 4`), so you need a tactic that reads hypotheses, and `omega` does. `simp` ignores `h`, and `decide` refuses any goal that contains a variable.',
          lean: `example (n : ℕ) (h : n < 4) :
    n + 1 ≤ 4 := by
  fail_if_success decide
  omega`,
        },
        {
          id: 'u5l2-09',
          type: 'choice',
          prompt: 'Which of these can `decide` prove?',
          options: [
            '`17 % 5 = 2`',
            '`(1 : ℝ) + 1 = 2`',
            '`n + 0 = n`, with `n : ℕ`',
            '`10 - 3 = 8`',
          ],
          answer: 0,
          explain: '`decide` evaluates a statement with no variables, in a type where the answer is computable. ℝ is out, `n` is a variable, and `10 - 3 = 8` is simply false (it is `7`), which no tactic can prove.',
          lean: `example : 17 % 5 = 2 := by decide

example : (1 : ℝ) + 1 = 2 := by
  fail_if_success decide
  norm_num

example (n : ℕ) : n + 0 = n := by
  fail_if_success decide
  rfl

example : 10 - 3 ≠ 8 := by decide`,
        },
        {
          id: 'u5l2-10',
          type: 'blank',
          prompt: 'Pick the right tool for each half.',
          code: `example (n m : ℕ) (h₁ : n < m)
    (h₂ : m < 5) :
    (1 : ℝ) / 2 < 1 ∧ n + 2 ≤ 5 := by
  constructor
  · ___
  · ___`,
          bank: ['norm_num', 'omega', 'decide', 'rfl'],
          answer: ['norm_num', 'omega'],
          explain: 'The left half is pure numerals in ℝ, so `norm_num`; the right half lives in ℕ and needs `h₁` and `h₂` (from `n < m < 5` we get `n ≤ 3`), so `omega`. Neither tool can do the other\'s job.',
          lean: `example (n m : ℕ) (h₁ : n < m)
    (h₂ : m < 5) :
    (1 : ℝ) / 2 < 1 ∧ n + 2 ≤ 5 := by
  constructor
  · norm_num
  · omega`,
        },
        {
          id: 'u5l2-11',
          type: 'type',
          prompt: 'Type the single tactic from this lesson that closes this goal. Mind the truncated ℕ subtraction.',
          goal: `n : ℕ
h : 5 ≤ n
⊢ n - 2 ≥ 3`,
          answer: 'omega',
          placeholder: 'tactic',
          explain: '`omega` knows that `n - 2` is truncated in ℕ and uses `h`: since `n ≥ 5`, `n - 2` really is `n` minus 2, which is at least 3. Truncated subtraction is a classic trap; `omega` is built for it.',
          lean: `example (n : ℕ) (h : 5 ≤ n) :
    n - 2 ≥ 3 := by
  omega`,
        },
        {
          id: 'u5l2-12',
          type: 'order',
          prompt: 'Put the lines in an order that works. Check what `h` says before you rewrite with it.',
          given: `example (x y : ℝ) (h : x + 0 = y) :
    y * 1 = x := by`,
          lines: ['  simp at h', '  simp', '  rw [h]'],
          alt: [
            ['  simp', '  simp at h', '  rw [h]'],
            ['  simp at h', '  rw [h]', '  simp'],
          ],
          distractors: ['  exact h', '  rw [mul_one] at h'],
          explain: 'As stated, `h` mentions `x + 0`, which the goal does not contain, so `rw [h]` must wait until `simp at h` has made it `x = y`. The plain `simp`, which strips the `* 1` from the goal, can go anywhere.',
          lean: `example (x y : ℝ) (h : x + 0 = y) :
    y * 1 = x := by
  simp at h
  simp
  rw [h]

-- the plain simp may go first or last
example (x y : ℝ) (h : x + 0 = y) :
    y * 1 = x := by
  simp
  simp at h
  rw [h]

example (x y : ℝ) (h : x + 0 = y) :
    y * 1 = x := by
  simp at h
  rw [h]
  simp

-- before simp at h there is no x + 0
example (x y : ℝ) (h : x + 0 = y) :
    y * 1 = x := by
  fail_if_success rw [h]
  simp at h
  simp
  rw [h]`,
        },
      ],
    },
    // ------------------------------------------------------------------
    {
      id: 'u5l3',
      title: 'ring, linarith and calc',
      items: [
        {
          id: 'u5l3-01',
          type: 'learn',
          title: 'ring: scrap-paper algebra',
          text: '`ring` proves any equation that holds in every commutative ring, by expanding both sides into a normal form and comparing. It is the algebra you would do on scrap paper.\n\nIt does **not** read hypotheses: if the identity needs `h : x = 2`, rewrite with `h` first. Over ℕ, `ring` treats a truncated `a - b` as an unknown, so do subtraction in ℤ or ℝ.',
          code: `example (a b : ℝ) : (a + b) ^ 2 =
    a ^ 2 + 2 * a * b + b ^ 2 := by
  ring`,
          lean: `example (a b : ℝ) : (a + b) ^ 2 =
    a ^ 2 + 2 * a * b + b ^ 2 := by
  ring`,
        },
        {
          id: 'u5l3-02',
          type: 'choice',
          prompt: 'Which tactic proves `(x + 1) * (x - 1) = x ^ 2 - 1` for `x : ℝ`?',
          options: ['`ring`', '`positivity`', '`omega`', '`decide`'],
          answer: 0,
          explain: 'A polynomial identity, true in every commutative ring: exactly `ring`\'s job. `positivity` only proves goals like `0 < e`, `omega` only knows ℕ and ℤ, and `decide` cannot compute with a real variable.',
          lean: `example (x : ℝ) :
    (x + 1) * (x - 1) = x ^ 2 - 1 := by
  fail_if_success positivity
  fail_if_success omega
  fail_if_success decide
  ring`,
        },
        {
          id: 'u5l3-03',
          type: 'choice',
          prompt: 'Which proof of this goal works?',
          goal: `x : ℝ
h : x = 2
⊢ x ^ 2 = 4`,
          options: [
            '`rw [h]`, then `norm_num`',
            '`ring`',
            '`simp`',
            '`positivity`',
          ],
          answer: 0,
          explain: '`ring` and `simp` never look at `h`, and without it the goal is false (take `x = 0`); `positivity` proves `0 < e`, not equations. So substitute first: `rw [h]` leaves `2 ^ 2 = 4`, which `norm_num` evaluates.',
          lean: `example (x : ℝ) (h : x = 2) :
    x ^ 2 = 4 := by
  rw [h]
  norm_num`,
        },
        {
          id: 'u5l3-04',
          type: 'learn',
          title: 'Inequalities',
          text: '`linarith` proves a linear goal (`<`, `≤` or `=`) by adding up hypotheses with nonnegative coefficients, as you would by hand. It works best over ℝ and ℚ.\n\n`nlinarith` also multiplies hypotheses in pairs, which cracks some nonlinear goals. You can feed it extra facts: `nlinarith [sq_nonneg (a - b)]`, where `sq_nonneg t : 0 ≤ t ^ 2`.\n\n`positivity` proves `0 < e`, `0 ≤ e` or `e ≠ 0` by reading how `e` is built.',
          code: `example (x y : ℝ) (h₁ : x < y)
    (h₂ : y ≤ 3) : x + 1 < 4 := by
  linarith
example (x : ℝ) : 0 < x ^ 2 + 1 := by
  positivity`,
          lean: `example (x y : ℝ) (h₁ : x < y)
    (h₂ : y ≤ 3) : x + 1 < 4 := by
  linarith
example (x : ℝ) : 0 < x ^ 2 + 1 := by
  positivity`,
        },
        {
          id: 'u5l3-05',
          type: 'match',
          prompt: 'Match each tactic to its speciality.',
          pairs: [
            ['`ring`', 'polynomial identities'],
            ['`linarith`', 'linear (in)equalities'],
            ['`nlinarith`', 'multiplies hypotheses too'],
            ['`positivity`', '`0 < e` from the shape of `e`'],
          ],
          explain: '`ring` handles equations of polynomials, `linarith` combines hypotheses linearly, `nlinarith` adds pairwise products first, and `positivity` reasons from the structure of the expression.',
        },
        {
          id: 'u5l3-06',
          type: 'choice',
          prompt: 'Which tactic closes this goal?',
          goal: `x y : ℝ
hx : 0 ≤ x
hy : 0 ≤ y
⊢ 0 ≤ x * y`,
          options: ['`nlinarith`', '`linarith`', '`ring`', '`omega`'],
          answer: 0,
          explain: 'To `linarith`, `x * y` is just an unknown; `nlinarith` multiplies `hx` by `hy` and gets exactly `0 ≤ x * y` (as does the term `mul_nonneg hx hy`). `ring` proves equations only, and `omega` only knows ℕ and ℤ.',
          lean: `example (x y : ℝ) (hx : 0 ≤ x)
    (hy : 0 ≤ y) : 0 ≤ x * y := by
  fail_if_success linarith
  nlinarith

example (x y : ℝ) (hx : 0 ≤ x)
    (hy : 0 ≤ y) : 0 ≤ x * y :=
  mul_nonneg hx hy`,
        },
        {
          id: 'u5l3-07',
          type: 'type',
          prompt: 'Type the tactic that proves this by linear arithmetic over ℝ.',
          goal: `x : ℝ
h : 2 * x + 3 ≤ 7
⊢ x ≤ 2`,
          answer: 'linarith',
          accept: ['nlinarith', 'linarith [h]', 'nlinarith [h]'],
          placeholder: 'tactic',
          explain: 'Subtract 3 and halve, `x ≤ (7 - 3) / 2 = 2`: `linarith` finds such combinations of hypotheses by itself. Over ℕ or ℤ `omega` would do the same job, but here `x` is real.',
          lean: `example (x : ℝ) (h : 2 * x + 3 ≤ 7) :
    x ≤ 2 := by
  linarith`,
        },
        {
          id: 'u5l3-08',
          type: 'choice',
          prompt: 'For `x : ℝ`, which goal can `positivity` prove?',
          options: [
            '`0 < x ^ 2 + 1`',
            '`0 < x - 1`',
            '`0 < x`',
            '`x ^ 2 + 1 = 2`',
          ],
          answer: 0,
          explain: 'A square is at least `0`, and adding `1` makes the sum positive: `positivity` reads this off the expression. The other three are false for some `x` (try `x = 0`), and `positivity` never proves equations anyway.',
          lean: `example (x : ℝ) : 0 < x ^ 2 + 1 := by
  positivity`,
        },
        {
          id: 'u5l3-09',
          type: 'type',
          prompt: 'Give `nlinarith` a hint that makes this immediate: type the term `t` in `nlinarith [t]`. (It is a square being `≥ 0`.)',
          goal: `a b : ℝ
⊢ 2 * a * b ≤ a ^ 2 + b ^ 2`,
          answer: 'sq_nonneg (a - b)',
          accept: [
            'sq_nonneg (b - a)',
            'sq_nonneg (a-b)',
            'sq_nonneg (b-a)',
            'pow_two_nonneg (a - b)',
            'pow_two_nonneg (b - a)',
            'mul_self_nonneg (a - b)',
            'mul_self_nonneg (b - a)',
            'nlinarith [sq_nonneg (a - b)]',
            'nlinarith [sq_nonneg (b - a)]',
          ],
          placeholder: 'sq_nonneg (...)',
          explain: '`sq_nonneg (a - b) : 0 ≤ (a - b) ^ 2`, and expanding the square gives `0 ≤ a ^ 2 - 2 * a * b + b ^ 2`: the goal, rearranged. The right hint turns a nonlinear problem into a linear one.',
          lean: `example (a b : ℝ) :
    2 * a * b ≤ a ^ 2 + b ^ 2 := by
  nlinarith [sq_nonneg (a - b)]`,
        },
        {
          id: 'u5l3-10',
          type: 'learn',
          title: 'calc: the blackboard chain',
          text: 'A `calc` block is the chain of (in)equalities you would write on a blackboard. The first step names its left-hand side; every later step starts with `_`, standing for the previous right-hand side. Each step carries its own proof after `:=`, a term or `by` some tactic.\n\n`linarith` alone could prove this example; `calc` is for when you want to see, and control, every step.',
          code: `example (a b : ℝ) (hab : a ≤ b) :
    a + 1 < b + 2 := by
  calc a + 1 ≤ b + 1 := by linarith
    _ < b + 2 := by linarith`,
          lean: `example (a b : ℝ) (hab : a ≤ b) :
    a + 1 < b + 2 := by
  calc a + 1 ≤ b + 1 := by linarith
    _ < b + 2 := by linarith`,
        },
        {
          id: 'u5l3-11',
          type: 'choice',
          prompt: 'A `calc` chain has the steps `a < b`, then `_ ≤ c`, then `_ = d`. What does it prove?',
          options: ['`a < d`', '`a ≤ d`', '`a = d`', '`b < d`'],
          answer: 0,
          explain: 'Steps compose left to right: `<` followed by `≤` is still strict (that is `lt_of_lt_of_le`), and an `=` step never changes the relation. One strict link makes the whole chain strict.',
          lean: `example (a b c d : ℝ) (h₁ : a < b)
    (h₂ : b ≤ c) (h₃ : c = d) :
    a < d := by
  calc a < b := h₁
    _ ≤ c := h₂
    _ = d := h₃`,
        },
        {
          id: 'u5l3-12',
          type: 'blank',
          prompt: 'Justify each step of the chain.',
          code: `example (a b : ℝ) (h : a = 2 * b) :
    a ^ 2 = 4 * b ^ 2 := by
  calc a ^ 2 = (2 * b) ^ 2 := by ___
    _ = 4 * b ^ 2 := by ___`,
          bank: ['rw [h]', 'ring', 'positivity', 'omega', 'decide'],
          answer: ['rw [h]', 'ring'],
          explain: 'The first step is a substitution: after `rw [h]` both sides read `(2 * b) ^ 2`, and `rfl` closes it. The second is algebra that needs no hypotheses, which is `ring`\'s job.',
          lean: `example (a b : ℝ) (h : a = 2 * b) :
    a ^ 2 = 4 * b ^ 2 := by
  calc a ^ 2 = (2 * b) ^ 2 := by rw [h]
    _ = 4 * b ^ 2 := by ring`,
        },
        {
          id: 'u5l3-13',
          type: 'order',
          prompt: 'Build the chain that proves `x + 1 < 4`.',
          given: `example (x y : ℝ) (h₁ : x < y)
    (h₂ : y ≤ 3) : x + 1 < 4 := by`,
          lines: [
            '  calc x + 1 < y + 1 := by linarith',
            '    _ ≤ 3 + 1 := by linarith',
            '    _ = 4 := by norm_num',
          ],
          distractors: [
            '  calc x + 1 = y + 1 := by linarith',
            '    _ ≤ 3 + 1 := h₂',
          ],
          explain: 'The chain reads `x + 1 < y + 1 ≤ 3 + 1 = 4`; strict then non-strict gives strict. `h₂` alone has the wrong shape for the middle step (it says `y ≤ 3`, not `y + 1 ≤ 3 + 1`), so that step needs `linarith`.',
          lean: `example (x y : ℝ) (h₁ : x < y)
    (h₂ : y ≤ 3) : x + 1 < 4 := by
  calc x + 1 < y + 1 := by linarith
    _ ≤ 3 + 1 := by linarith
    _ = 4 := by norm_num`,
        },
      ],
    },
  ],
});
