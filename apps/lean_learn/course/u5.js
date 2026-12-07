/* Unit 5 — Rewriting and automation. rw with hypotheses and library lemmas; simp, norm_num, decide and omega; ring, linarith, nlinarith, positivity and calc chains. */
LeanCourse.unit({
  id: 'u5',
  order: 5,
  title: 'Rewriting and automation',
  blurb: 'Substitute with rw, then let simp, norm_num, omega, ring and linarith do the sums.',
  guide: [
    {
      title: 'Rewriting with rw',
      text: 'If `a_eq_b : a = b`, then `rw [a_eq_b]` replaces every `a` in the goal by `b` and then tries `rfl`, so a goal that has become `b = b` closes on its own. If there is no `a` to find, `rw` fails.\n\n`rw [← a_eq_b]` rewrites the other way (`b` becomes `a`), `rw [a_eq_b] at pos` rewrites inside a hypothesis (`pos : 0 < a` becomes `pos : 0 < b`, under the same name), and `rw [a_eq_b, b_eq_c]` does several rewrites in turn.\n\nMathlib lemmas are equations too. Without arguments, `rw [add_comm]` grabs the first sum it meets; `rw [add_comm a b]` flips exactly `a + b`.',
      code: `example (x y : ℝ) (x_eq_y : x = y)
    (x_pos : 0 < x) : 0 < y := by
  rw [← x_eq_y]
  exact x_pos`,
    },
    {
      title: 'Which tool for which goal',
      text: 'Only numerals, in ℝ or ℚ: `norm_num`.\n\nA statement with no variables, about ℕ, ℤ or `Bool`: `decide`.\n\nLinear arithmetic in ℕ or ℤ, using hypotheses and truncated subtraction: `omega`.\n\nA tidy-up with standard identities such as `x + 0 = x`: `simp`, or `simp [a_eq_b]` to use your own equation as well.\n\nA polynomial identity: `ring`. It never reads hypotheses.\n\nA linear (in)equality over ℝ that follows from hypotheses: `linarith`. With products: `nlinarith`, perhaps with a hint.\n\n`0 < e`, `0 ≤ e` or `e ≠ 0`: `positivity`.',
    },
    {
      title: 'Chains with calc',
      text: 'A `calc` block is the chain of (in)equalities you would write on a blackboard, one justified step per line. The first step names its left-hand side; after that, `_` stands for the previous right-hand side.\n\nLean glues the relations together. A single strict `<` anywhere in a chain of `<`, `≤` and `=` makes the conclusion strict.',
      code: `example (a b : ℝ) (a_le_b : a ≤ b) :
    a + 1 < b + 2 := by
  calc a + 1 ≤ b + 1 := by linarith
    _ < b + 2 := by linarith`,
    },
  ],
  cheats: [
    { name: 'rw', use: 'rw [a_eq_b]', text: 'With `a_eq_b : a = b`: replace every `a` in the goal by `b`, then try `rfl`. Fails if the goal contains no `a`.' },
    { name: 'rw ←', use: 'rw [← a_eq_b]', text: 'Rewrite right to left: every `b` becomes `a`. Type the arrow as `\\l` or `<-`.' },
    { name: 'rw … at', use: 'rw [a_eq_b] at pos', text: 'Rewrite inside the hypothesis `pos` instead of the goal: `pos : 0 < a` becomes `pos : 0 < b`, keeping its name.' },
    { name: 'rw with a lemma', use: 'rw [add_comm a b]', text: 'Rewrite with a library equation. Explicit arguments pick out which subterm gets rewritten.' },
    { name: 'simp', use: 'simp', text: 'Simplify the goal with the lemmas Mathlib tags `@[simp]`; closes it if it becomes `True`. Fails if nothing changes.' },
    { name: 'simp at', use: 'simp at x_eq_5', text: 'Simplify the hypothesis `x_eq_5` instead of the goal, say from `x * 1 + 0 = 5` to `x = 5`.' },
    { name: 'simp [ ]', use: 'simp [a_eq_b]', text: 'Simplify, also rewriting with `a_eq_b` (or any lemmas listed). Plain `simp` ignores your hypotheses.' },
    { name: 'norm_num', use: 'norm_num', text: 'Evaluate numerals and prove numeric (in)equalities such as `(1 : ℝ) / 2 < 1`.' },
    { name: 'omega', use: 'omega', text: 'Linear arithmetic over ℕ and ℤ, using hypotheses. Understands truncated subtraction, and `/` and `%` by numerals.' },
    { name: 'ring', use: 'ring', text: 'Prove an identity of commutative rings by normalising both sides. Ignores hypotheses.' },
    { name: 'linarith', use: 'linarith', text: 'Prove a linear `<`, `≤` or `=` by combining hypotheses linearly. Works best over ℝ and ℚ.' },
    { name: 'nlinarith', use: 'nlinarith [sq_nonneg (a - b)]', text: 'Like `linarith`, but also multiplies hypotheses in pairs. Extra facts go in the brackets.' },
    { name: 'positivity', use: 'positivity', text: 'Prove `0 < e`, `0 ≤ e` or `e ≠ 0` from the way `e` is built: squares, sums, products, and so on.' },
    { name: 'calc', use: 'calc a = b := by rw [a_eq_b]\n  _ = c := by ring', text: 'A chain of (in)equalities with one justified step per line; `_` is the previous right-hand side.' },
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
          text: 'Given `a_eq_b : a = b`, the tactic `rw [a_eq_b]` (short for rewrite) finds `a` in the goal and replaces **every** occurrence by `b`. Then it tries `rfl`, so a goal that has turned into `b = b` closes by itself.\n\nThe square brackets are required: they hold a list of equations.',
          code: `example (x y : ℝ) (x_eq_y : x = y) :
    x + x = y + y := by
  rw [x_eq_y]`,
          goal: `x y : ℝ
x_eq_y : x = y
⊢ x + x = y + y`,
          lean: `example (x y : ℝ) (x_eq_y : x = y) :
    x + x = y + y := by
  rw [x_eq_y]`,
        },
        {
          id: 'u5l1-02',
          type: 'choice',
          prompt: 'What does `rw [x_eq]` do to this goal?',
          goal: `x y : ℝ
x_eq : x = 2 * y
⊢ x + 1 = 2 * y + 1`,
          options: [
            'Closes it',
            'Leaves `2 * y + 1 = 2 * y + 1`',
            'Leaves `x + 1 = x + 1`',
            'Error: `x` is not the whole goal',
          ],
          answer: 0,
          explain: '`rw [x_eq]` swaps every `x` for `2 * y`, giving `2 * y + 1 = 2 * y + 1`, and then tries `rfl`, which closes it. The rewrite runs left to right: the left side of `x_eq` is what gets replaced, wherever it sits in the goal.',
          lean: `example (x y : ℝ) (x_eq : x = 2 * y) :
    x + 1 = 2 * y + 1 := by
  rw [x_eq]`,
        },
        {
          id: 'u5l1-03',
          type: 'choice',
          prompt: 'Same `x_eq`, different goal. What does `rw [x_eq]` do now?',
          goal: `x y : ℝ
x_eq : x = 2 * y
⊢ 2 * y = 6`,
          options: [
            'Error: no `x` in the goal',
            'Leaves `x = 6`',
            'Leaves the goal unchanged',
            'Closes it',
          ],
          answer: 0,
          explain: '`rw [x_eq]` hunts for the left side, `x`, finds none and fails: a rewrite that cannot happen is an error, not a quiet no-op. To turn `2 * y` into `x` you need the reverse direction, which comes next.',
          lean: `example (x y : ℝ) (x_eq : x = 2 * y)
    (x_eq_6 : x = 6) : 2 * y = 6 := by
  fail_if_success rw [x_eq]
  rw [← x_eq]
  exact x_eq_6`,
        },
        {
          id: 'u5l1-04',
          type: 'learn',
          title: 'Backwards, and in hypotheses',
          text: '`rw [← a_eq_b]` uses `a_eq_b : a = b` from right to left: it replaces `b` by `a`. Type the arrow as `\\l` (or write `<-`).\n\n`rw [a_eq_b] at pos` rewrites inside the hypothesis `pos` instead of the goal. And `rw [a_eq_b, b_eq_c]` performs two rewrites, one after the other.\n\nHere are two proofs of the same fact. A rewrite changes what a hypothesis says but keeps its name, so in the second proof it is plain `pos`: a name `x_pos` would end up labelling `0 < y`.',
          code: `-- change the goal
example (x y : ℝ) (x_eq_y : x = y)
    (x_pos : 0 < x) : 0 < y := by
  rw [← x_eq_y]
  exact x_pos
-- or change the hypothesis
example (x y : ℝ) (x_eq_y : x = y)
    (pos : 0 < x) : 0 < y := by
  rw [x_eq_y] at pos
  exact pos`,
          lean: `-- change the goal
example (x y : ℝ) (x_eq_y : x = y)
    (x_pos : 0 < x) : 0 < y := by
  rw [← x_eq_y]
  exact x_pos
-- or change the hypothesis
example (x y : ℝ) (x_eq_y : x = y)
    (pos : 0 < x) : 0 < y := by
  rw [x_eq_y] at pos
  exact pos`,
        },
        {
          id: 'u5l1-05',
          type: 'match',
          prompt: 'Suppose `a_eq_b : a = b` and `pos : 0 < a`. Match each call to what it does.',
          pairs: [
            ['`rw [a_eq_b]`', 'goal: `a` becomes `b`'],
            ['`rw [← a_eq_b]`', 'goal: `b` becomes `a`'],
            ['`rw [a_eq_b] at pos`', 'in `pos`: `a` becomes `b`'],
            ['`rw [a_eq_b, b_eq_c]`', 'two rewrites, in order'],
          ],
          explain: 'The arrow flips the direction; `at` moves the action from the goal to a hypothesis; a list runs its rewrites one after another.',
        },
        {
          id: 'u5l1-06',
          type: 'choice',
          prompt: 'Which line turns the goal into `0 < x`?',
          goal: `x y : ℝ
x_eq_y : x = y
x_pos : 0 < x
⊢ 0 < y`,
          options: [
            '`rw [← x_eq_y]`',
            '`rw [x_eq_y]`',
            '`rw [x_eq_y] at x_pos`',
            '`rw [← x_eq_y] at x_pos`',
          ],
          answer: 0,
          explain: 'The goal mentions `y`, the right side of `x_eq_y`, so rewrite right to left: `rw [← x_eq_y]` turns `y` into `x`. `rw [x_eq_y]` finds no `x` in the goal, `rw [← x_eq_y] at x_pos` finds no `y` in `x_pos`, and `rw [x_eq_y] at x_pos` works but changes `x_pos`, not the goal.',
          lean: `example (x y : ℝ) (x_eq_y : x = y)
    (x_pos : 0 < x) : 0 < y := by
  fail_if_success rw [x_eq_y]
  fail_if_success rw [← x_eq_y] at x_pos
  rw [← x_eq_y]
  exact x_pos`,
        },
        {
          id: 'u5l1-07',
          type: 'blank',
          prompt: 'This time, rewrite the hypothesis instead of the goal.',
          code: `example (x y : ℝ) (x_eq_y : x = y)
    (pos : 0 < x) : 0 < y := by
  rw [___] at ___
  exact pos`,
          bank: ['x_eq_y', 'pos', '← x_eq_y', 'x'],
          answer: ['x_eq_y', 'pos'],
          explain: '`rw [x_eq_y] at pos` turns `pos : 0 < x` into `pos : 0 < y`, which is exactly the goal. The equation goes in the brackets; the hypothesis being changed goes after `at`. Its name stays, which is why it is plain `pos` and not `x_pos`.',
          lean: `example (x y : ℝ) (x_eq_y : x = y)
    (pos : 0 < x) : 0 < y := by
  rw [x_eq_y] at pos
  exact pos`,
        },
        {
          id: 'u5l1-08',
          type: 'type',
          prompt: 'Type the `rw` call that turns the goal into `a = 5`, so that `exact a_eq_5` can finish.',
          goal: `a b : ℝ
a_eq : a = b + 1
a_eq_5 : a = 5
⊢ b + 1 = 5`,
          answer: 'rw [← a_eq]',
          accept: ['rw [←a_eq]', 'rw [<-a_eq]', 'rewrite [← a_eq]', 'rewrite [←a_eq]', 'rw [a_eq.symm]', 'rw [Eq.symm a_eq]'],
          placeholder: 'rw [...]',
          explain: 'The goal contains `b + 1`, the right side of `a_eq`, so rewrite right to left: `rw [← a_eq]` replaces `b + 1` by `a`. A rewrite can match a whole expression, not just a single variable.',
          lean: `example (a b : ℝ) (a_eq : a = b + 1)
    (a_eq_5 : a = 5) : b + 1 = 5 := by
  rw [← a_eq]
  exact a_eq_5

-- a_eq.symm : b + 1 = a does the same job
example (a b : ℝ) (a_eq : a = b + 1)
    (a_eq_5 : a = 5) : b + 1 = 5 := by
  rw [a_eq.symm]
  exact a_eq_5`,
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
          given: `example (a b c : ℝ) (a_eq : a = b + c)
    (b_eq_c : b = c) : a = 2 * c := by`,
          lines: ['  rw [a_eq]', '  rw [b_eq_c]', '  rw [two_mul]'],
          alt: [
            ['  rw [two_mul]', '  rw [a_eq]', '  rw [b_eq_c]'],
            ['  rw [a_eq]', '  rw [two_mul]', '  rw [b_eq_c]'],
          ],
          distractors: ['  rw [← a_eq]', '  exact b_eq_c'],
          explain: 'A rewrite needs its pattern in the goal: `b` only appears once `rw [a_eq]` has run, so `a_eq` comes before `b_eq_c`, while `two_mul` can go anywhere. The last rewrite leaves `c + c = c + c`, which `rfl` closes; in one line, `rw [a_eq, b_eq_c, two_mul]`.',
          lean: `example (a b c : ℝ) (a_eq : a = b + c)
    (b_eq_c : b = c) : a = 2 * c := by
  rw [a_eq]
  rw [b_eq_c]
  rw [two_mul]

-- two_mul may also go first, or in the middle
example (a b c : ℝ) (a_eq : a = b + c)
    (b_eq_c : b = c) : a = 2 * c := by
  rw [two_mul]
  rw [a_eq]
  rw [b_eq_c]

example (a b c : ℝ) (a_eq : a = b + c)
    (b_eq_c : b = c) : a = 2 * c := by
  rw [a_eq]
  rw [two_mul]
  rw [b_eq_c]

-- b_eq_c cannot go first: no b in the goal yet
example (a b c : ℝ) (a_eq : a = b + c)
    (b_eq_c : b = c) : a = 2 * c := by
  fail_if_success rw [b_eq_c]
  rw [a_eq, b_eq_c, two_mul]`,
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
          text: '`simp` rewrites with the thousands of lemmas Mathlib tags `@[simp]`, such as `x + 0 = x` and `x * 1 = x`, over and over until nothing changes. If the goal becomes `True`, it is closed. If no lemma applies at all, `simp` fails, reporting that it made no progress.\n\n`simp` ignores your hypotheses unless you hand them over: `simp [x_eq_y]` adds `x_eq_y` as an extra rewrite rule, and `simp at` followed by a hypothesis\'s name simplifies that hypothesis instead of the goal.',
          code: `example (x y : ℝ) (x_eq_y : x = y) :
    x * 1 + 0 = y := by
  simp [x_eq_y]`,
          lean: `example (x y : ℝ) (x_eq_y : x = y) :
    x * 1 + 0 = y := by
  simp [x_eq_y]`,
        },
        {
          id: 'u5l2-02',
          type: 'choice',
          prompt: 'Which call closes this goal?',
          goal: `x y : ℝ
x_eq_y : x = y
⊢ x + 0 = y`,
          options: [
            '`simp [x_eq_y]`',
            '`simp`',
            '`simp at x_eq_y`',
            '`rw [add_zero]`',
          ],
          answer: 0,
          explain: 'Plain `simp` stops at `x = y`, because it never reads `x_eq_y` unless asked; `simp [x_eq_y]` also rewrites `x` to `y` and finishes. `simp at x_eq_y` finds nothing to simplify in `x_eq_y`, and `rw [add_zero]` leaves `x = y`.',
          lean: `example (x y : ℝ) (x_eq_y : x = y) :
    x + 0 = y := by
  simp [x_eq_y]

-- plain simp stops at x = y
example (x y : ℝ) (x_eq_y : x = y) :
    x + 0 = y := by
  simp
  exact x_eq_y

-- nothing to simplify in x_eq_y
example (x y : ℝ) (x_eq_y : x = y) :
    x + 0 = y := by
  fail_if_success simp at x_eq_y
  simp [x_eq_y]`,
        },
        {
          id: 'u5l2-03',
          type: 'choice',
          prompt: 'What happens if you run `simp` here?',
          goal: `x y : ℝ
x_eq_y : x = y
⊢ x = y`,
          options: [
            'It fails: no progress',
            'It closes the goal using `x_eq_y`',
            'The goal becomes `y = y`',
            'The goal becomes `True`',
          ],
          answer: 0,
          explain: 'No `@[simp]` lemma applies to `x = y` and `simp` does not look at `x_eq_y`, so it fails with a no-progress error; `exact x_eq_y` is the right tool. Automation is for routine steps, not for reading your mind.',
          lean: `example (x y : ℝ) (x_eq_y : x = y) :
    x = y := by
  fail_if_success simp
  exact x_eq_y`,
        },
        {
          id: 'u5l2-04',
          type: 'type',
          prompt: 'Type the tactic call that simplifies the hypothesis `x_eq_5` (not the goal) to `x = 5`.',
          goal: `x : ℝ
x_eq_5 : x * 1 + 0 = 5
⊢ x = 5`,
          answer: 'simp at x_eq_5',
          accept: [
            'norm_num at x_eq_5',
            'rw [mul_one, add_zero] at x_eq_5',
            'rw [add_zero, mul_one] at x_eq_5',
            'simp only [mul_one, add_zero] at x_eq_5',
            'simp only [add_zero, mul_one] at x_eq_5',
          ],
          placeholder: 'simp ...',
          explain: '`simp at x_eq_5` works on `x_eq_5` using `mul_one` and `add_zero`, leaving `x_eq_5 : x = 5`; then `exact x_eq_5` finishes. Like `rw`, `simp` takes `at` and a hypothesis\'s name to change where it acts.',
          lean: `example (x : ℝ)
    (x_eq_5 : x * 1 + 0 = 5) :
    x = 5 := by
  simp at x_eq_5
  exact x_eq_5

-- norm_num at x_eq_5 does the same here
example (x : ℝ)
    (x_eq_5 : x * 1 + 0 = 5) :
    x = 5 := by
  norm_num at x_eq_5
  exact x_eq_5`,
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
example (n : ℕ) (three_le_n : 3 ≤ n) :
    n - 3 + 3 = n := by
  omega`,
          lean: `example : (1 : ℝ) / 2 < 1 := by
  norm_num
example : 17 % 5 = 2 := by
  decide
example (n : ℕ) (three_le_n : 3 ≤ n) :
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
n_lt_4 : n < 4
⊢ n + 1 ≤ 4`,
          options: ['`omega`', '`decide`', '`simp`'],
          answer: 0,
          explain: 'Without `n_lt_4` the goal is false (try `n = 4`), so you need a tactic that reads hypotheses, and `omega` does. `simp` ignores `n_lt_4`, and `decide` refuses any goal that contains a variable.',
          lean: `example (n : ℕ) (n_lt_4 : n < 4) :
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
          code: `example (n m : ℕ) (n_lt_m : n < m)
    (m_lt_5 : m < 5) :
    (1 : ℝ) / 2 < 1 ∧ n + 2 ≤ 5 := by
  constructor
  · ___
  · ___`,
          bank: ['norm_num', 'omega', 'decide', 'rfl'],
          answer: ['norm_num', 'omega'],
          explain: 'The left half is pure numerals in ℝ, so `norm_num`; the right half lives in ℕ and needs `n_lt_m` and `m_lt_5` (from `n < m < 5` we get `n ≤ 3`), so `omega`. Neither tool can do the other\'s job.',
          lean: `example (n m : ℕ) (n_lt_m : n < m)
    (m_lt_5 : m < 5) :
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
five_le_n : 5 ≤ n
⊢ n - 2 ≥ 3`,
          answer: 'omega',
          placeholder: 'tactic',
          explain: '`omega` knows that `n - 2` is truncated in ℕ and uses `five_le_n`: since `n ≥ 5`, `n - 2` really is `n` minus 2, which is at least 3. Truncated subtraction is a classic trap; `omega` is built for it.',
          lean: `example (n : ℕ) (five_le_n : 5 ≤ n) :
    n - 2 ≥ 3 := by
  omega`,
        },
        {
          id: 'u5l2-12',
          type: 'order',
          prompt: 'Put the lines in an order that works. Check what `x_eq_y` literally says before you rewrite with it.',
          given: `example (x y : ℝ) (x_eq_y : x + 0 = y) :
    y * 1 = x := by`,
          lines: ['  simp at x_eq_y', '  simp', '  rw [x_eq_y]'],
          alt: [
            ['  simp', '  simp at x_eq_y', '  rw [x_eq_y]'],
            ['  simp at x_eq_y', '  rw [x_eq_y]', '  simp'],
          ],
          distractors: ['  exact x_eq_y', '  rw [mul_one] at x_eq_y'],
          explain: 'As stated, `x_eq_y` mentions `x + 0`, which the goal does not contain, so `rw [x_eq_y]` must wait until `simp at x_eq_y` has made it `x = y`. The plain `simp`, which strips the `* 1` from the goal, can go anywhere.',
          lean: `example (x y : ℝ) (x_eq_y : x + 0 = y) :
    y * 1 = x := by
  simp at x_eq_y
  simp
  rw [x_eq_y]

-- the plain simp may go first or last
example (x y : ℝ) (x_eq_y : x + 0 = y) :
    y * 1 = x := by
  simp
  simp at x_eq_y
  rw [x_eq_y]

example (x y : ℝ) (x_eq_y : x + 0 = y) :
    y * 1 = x := by
  simp at x_eq_y
  rw [x_eq_y]
  simp

-- before simp at x_eq_y there is no x + 0
example (x y : ℝ) (x_eq_y : x + 0 = y) :
    y * 1 = x := by
  fail_if_success rw [x_eq_y]
  simp at x_eq_y
  simp
  rw [x_eq_y]`,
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
          text: '`ring` proves any equation that holds in every commutative ring, by expanding both sides into a normal form and comparing. It is the algebra you would do on scrap paper.\n\nIt does **not** read hypotheses: if the identity needs `x_eq_two : x = 2`, rewrite with `x_eq_two` first. Over ℕ, `ring` treats a truncated `a - b` as an unknown, so do subtraction in ℤ or ℝ.',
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
x_eq_two : x = 2
⊢ x ^ 2 = 4`,
          options: [
            '`rw [x_eq_two]`, then `norm_num`',
            '`ring`',
            '`simp`',
            '`positivity`',
          ],
          answer: 0,
          explain: '`ring` and `simp` never look at `x_eq_two`, and without it the goal is false (take `x = 0`); `positivity` proves `0 < e`, not equations. So substitute first: `rw [x_eq_two]` leaves `2 ^ 2 = 4`, which `norm_num` evaluates.',
          lean: `example (x : ℝ) (x_eq_two : x = 2) :
    x ^ 2 = 4 := by
  rw [x_eq_two]
  norm_num`,
        },
        {
          id: 'u5l3-04',
          type: 'learn',
          title: 'Inequalities',
          text: '`linarith` proves a linear goal (`<`, `≤` or `=`) by adding up hypotheses with nonnegative coefficients, as you would by hand. It works best over ℝ and ℚ.\n\n`nlinarith` also multiplies hypotheses in pairs, which cracks some nonlinear goals. You can feed it extra facts: `nlinarith [sq_nonneg (a - b)]`, where `sq_nonneg t : 0 ≤ t ^ 2`.\n\n`positivity` proves `0 < e`, `0 ≤ e` or `e ≠ 0` by reading how `e` is built.',
          code: `example (x y : ℝ) (x_lt_y : x < y)
    (y_le_3 : y ≤ 3) : x + 1 < 4 := by
  linarith
example (x : ℝ) : 0 < x ^ 2 + 1 := by
  positivity`,
          lean: `example (x y : ℝ) (x_lt_y : x < y)
    (y_le_3 : y ≤ 3) : x + 1 < 4 := by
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
x_nonneg : 0 ≤ x
y_nonneg : 0 ≤ y
⊢ 0 ≤ x * y`,
          options: ['`nlinarith`', '`linarith`', '`ring`', '`omega`'],
          answer: 0,
          explain: 'To `linarith`, `x * y` is just an unknown; `nlinarith` multiplies `x_nonneg` by `y_nonneg` and gets exactly `0 ≤ x * y` (as does the term `mul_nonneg x_nonneg y_nonneg`). `ring` proves equations only, and `omega` only knows ℕ and ℤ.',
          lean: `example (x y : ℝ) (x_nonneg : 0 ≤ x)
    (y_nonneg : 0 ≤ y) :
    0 ≤ x * y := by
  fail_if_success linarith
  nlinarith

example (x y : ℝ) (x_nonneg : 0 ≤ x)
    (y_nonneg : 0 ≤ y) : 0 ≤ x * y :=
  mul_nonneg x_nonneg y_nonneg`,
        },
        {
          id: 'u5l3-07',
          type: 'type',
          prompt: 'Type the tactic that proves this by linear arithmetic over ℝ.',
          goal: `x : ℝ
x_bound : 2 * x + 3 ≤ 7
⊢ x ≤ 2`,
          answer: 'linarith',
          accept: ['nlinarith', 'linarith [x_bound]', 'nlinarith [x_bound]'],
          placeholder: 'tactic',
          explain: 'Subtract 3 and halve, `x ≤ (7 - 3) / 2 = 2`: `linarith` finds such combinations of hypotheses by itself. Over ℕ or ℤ `omega` would do the same job, but here `x` is real.',
          lean: `example (x : ℝ)
    (x_bound : 2 * x + 3 ≤ 7) :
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
          code: `example (a b : ℝ) (a_le_b : a ≤ b) :
    a + 1 < b + 2 := by
  calc a + 1 ≤ b + 1 := by linarith
    _ < b + 2 := by linarith`,
          lean: `example (a b : ℝ) (a_le_b : a ≤ b) :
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
          lean: `example (a b c d : ℝ) (a_lt_b : a < b)
    (b_le_c : b ≤ c) (c_eq_d : c = d) :
    a < d := by
  calc a < b := a_lt_b
    _ ≤ c := b_le_c
    _ = d := c_eq_d`,
        },
        {
          id: 'u5l3-12',
          type: 'blank',
          prompt: 'Justify each step of the chain.',
          code: `example (a b : ℝ) (a_eq : a = 2 * b) :
    a ^ 2 = 4 * b ^ 2 := by
  calc a ^ 2 = (2 * b) ^ 2 := by
        ___
    _ = 4 * b ^ 2 := by ___`,
          bank: ['rw [a_eq]', 'ring', 'positivity', 'omega', 'decide'],
          answer: ['rw [a_eq]', 'ring'],
          explain: 'The first step is a substitution: after `rw [a_eq]` both sides read `(2 * b) ^ 2`, and `rfl` closes it. The second is algebra that needs no hypotheses, which is `ring`\'s job.',
          lean: `example (a b : ℝ) (a_eq : a = 2 * b) :
    a ^ 2 = 4 * b ^ 2 := by
  calc a ^ 2 = (2 * b) ^ 2 := by
        rw [a_eq]
    _ = 4 * b ^ 2 := by ring`,
        },
        {
          id: 'u5l3-13',
          type: 'order',
          prompt: 'Build the chain that proves `x + 1 < 4`.',
          given: `example (x y : ℝ) (x_lt_y : x < y)
    (y_le_3 : y ≤ 3) : x + 1 < 4 := by`,
          lines: [
            '  calc x + 1 < y + 1 := by linarith',
            '    _ ≤ 3 + 1 := by linarith',
            '    _ = 4 := by norm_num',
          ],
          distractors: [
            '  calc x + 1 = y + 1 := by linarith',
            '    _ ≤ 3 + 1 := y_le_3',
          ],
          explain: 'The chain reads `x + 1 < y + 1 ≤ 3 + 1 = 4`; strict then non-strict gives strict. `y_le_3` alone has the wrong shape for the middle step (it says `y ≤ 3`, not `y + 1 ≤ 3 + 1`), so that step needs `linarith`.',
          lean: `example (x y : ℝ) (x_lt_y : x < y)
    (y_le_3 : y ≤ 3) : x + 1 < 4 := by
  calc x + 1 < y + 1 := by linarith
    _ ≤ 3 + 1 := by linarith
    _ = 4 := by norm_num`,
        },
      ],
    },
  ],
});
