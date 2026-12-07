/* Unit 7 — Induction. ℕ as an inductive type, proofs by induction, and your own inductive types and structures. */
LeanCourse.unit({
  id: 'u7',
  order: 7,
  title: 'Induction',
  blurb: 'Prove things for every n : ℕ, then build your own types with inductive and structure.',
  guide: [
    {
      title: 'Recursion, but for proofs',
      text: 'ℕ is an inductive type: every natural number is `0` or `k + 1`. You define a function on ℕ by giving both cases (recursion), and you prove a statement about every `n : ℕ` the same way (induction).\n\n`induction n with` leaves two goals. In `zero` you prove the statement for `0`. In `succ` you prove it for `k + 1`, and you may use `claim_k`, the statement for that same `k`: not for `k + 1` (that is the goal), and not for every `k` (that would be circular). Textbooks call `claim_k` the induction hypothesis, and Mathlib names it `ih`.',
      code: `induction n with
| zero =>
  -- ⊢ P 0
  simp [f]
| succ k claim_k =>
  -- claim_k : P k ⊢ P (k + 1)
  rw [f]
  omega`,
    },
    {
      title: 'The step-case rhythm',
      text: '**Unfold** one step of the definition with `rw [f]`, which rewrites with its defining equation for `k + 1`. **Expose** the left side of `claim_k` if it is hidden (for instance with `mul_add`), then **use** it with `rw [claim_k]`. **Finish** with `ring` for a polynomial identity, or `omega` for a linear one. `omega` reads `claim_k` from the context by itself, so it needs no `rw [claim_k]`.\n\nBase cases usually fall to `rfl` or `simp [f]`.',
      code: `| succ k claim_k =>
  rw [sumTo, mul_add, claim_k]
  ring`,
    },
    {
      title: 'Your own types',
      text: '`inductive` lists constructors; `structure` is an inductive type with one constructor whose arguments are named fields. Build values with `Weekday.sat` (or `.sat` when the type is known), `⟨1, 2⟩`, `Point.mk 1 2` or `{ x := 1, y := 2 }`, and read fields with `p.x`.\n\nDefine functions with `match`, one line per pattern, `_` last. Prove things with `cases`, which makes one goal per constructor.',
      code: `structure Point where
  x : ℝ
  y : ℝ

def Point.swap (p : Point) : Point :=
  ⟨p.y, p.x⟩`,
    },
  ],
  cheats: [
    { name: 'induction', use: 'induction n with', text: 'Proof by induction on `n : ℕ`. Follow it with `| zero => …` (prove it for `0`) and `| succ k claim_k => …` (prove it for `k + 1`, where `claim_k` is the statement for `k`).' },
    { name: '| succ k claim_k =>', use: '| succ k claim_k =>', text: 'The step case of an induction on ℕ. You choose the names: `k` is the new number, `claim_k` the induction hypothesis. The two alternatives may come in either order.' },
    { name: 'rw [f]', use: 'rw [sumTo]', text: 'For a function defined by pattern matching, rewrites with its defining equations, so `sumTo (k + 1)` becomes `sumTo k + (k + 1)`. The usual first move in a step case.' },
    { name: 'simp [f]', use: 'simp [sumTo]', text: 'Simplifies with the defining equations of `f` plus the standard simp lemmas. Good for base cases such as `2 * sumTo 0 = 0 * (0 + 1)`.' },
    { name: 'mul_add', use: 'rw [mul_add]', text: 'The lemma `a * (b + c) = a * b + a * c`. Its mirror image is `add_mul`.' },
    { name: 'inductive', use: 'inductive Light where', text: 'Declares a new type by listing its constructors, one `| name` each. ℕ itself is inductive, with constructors `zero` and `succ`.' },
    { name: 'deriving', use: 'deriving Repr, DecidableEq', text: 'After a type declaration, asks Lean to generate standard instances: `Repr` prints values for `#eval`, `DecidableEq` lets you test equality with `#guard` or `decide`.' },
    { name: '.sat', use: 'isWeekend .sat', text: 'A constructor written with a leading dot: Lean looks it up in the type it expects, so `.sat` means `Weekday.sat`. In patterns write `.sat` or `Weekday.sat`, never a bare `sat`.' },
    { name: 'match', use: 'match d with', text: 'Case analysis inside a definition: one `| pattern => value` line per case, tried top to bottom. `_` matches anything, so it goes last.' },
    { name: 'cases', use: 'cases c with', text: 'On a value of an inductive type: one goal per constructor, tagged with its name. Like `induction`, but with no induction hypothesis.' },
    { name: 'structure', use: 'structure Point where', text: 'A type with a single constructor (`Point.mk`) and named fields, listed underneath as `x : ℝ` and `y : ℝ`.' },
    { name: '⟨a, b⟩', use: '(⟨1, 2⟩ : Point)', text: 'Anonymous constructor: builds a value of the expected structure from its fields, in the order they are declared. The same brackets build `∧` and `∃` proofs.' },
    { name: 'p.x', use: 'p.x', text: 'Field access: `p.x` is `Point.x p`. The dot works for any function in the type’s namespace, as in `c.next` for `Light.next c`.' },
    { name: '{ x := … }', use: '{ x := 1, y := 2 }', text: 'Structure instance notation: build a structure by naming each field.' },
  ],
  lessons: [
    // ------------------------------------------------------------------
    {
      id: 'u7l1',
      title: 'Induction on ℕ',
      items: [
        {
          id: 'u7l1-01',
          type: 'learn',
          title: 'ℕ is an inductive type',
          text: 'Lean builds ℕ from two constructors: `Nat.zero`, and `Nat.succ n`, the successor of `n`. So every natural number is either `0` or `k + 1` for some `k`, and Lean’s tactics write `Nat.succ k` as `k + 1`. The code below is Lean’s own declaration; in Lesson 3 you will write your own.\n\nYou met this shape in Unit 2, where `fact` matched on `| 0 => …` and `| n + 1 => …`. Recursion defines a function case by case; induction proves a statement case by case.',
          code: `inductive Nat where
  | zero : Nat
  | succ (n : Nat) : Nat`,
          lean: `#eval Nat.succ (Nat.succ Nat.zero)  -- 2
#guard Nat.succ (Nat.succ Nat.zero) = 2`,
        },
        {
          id: 'u7l1-02',
          type: 'choice',
          prompt: 'What does `#eval Nat.succ 4` print?',
          options: ['`5`', '`4`', '`Nat.succ 4`', '`3`'],
          answer: 0,
          explain: '`Nat.succ` is the successor constructor, so `Nat.succ 4` is the number `4 + 1`, and `#eval` shows `5`. Constructors are ordinary functions: you can apply them like any other.',
          lean: `#eval Nat.succ 4  -- 5
#guard Nat.succ 4 = 5`,
        },
        {
          id: 'u7l1-03',
          type: 'learn',
          title: 'The induction tactic',
          text: '`induction n with` replaces the goal by two. In `zero`, the base case, you prove the statement for `0`. In `succ`, the step case, you prove it for `k + 1`, and you may use `claim_k`, the same statement for `k`. You choose the names `k` and `claim_k`. Textbooks call `claim_k` the induction hypothesis, and Mathlib names it `ih`.\n\nBase cases usually close by computation, with `rfl`, or with `simp [f]`, which simplifies using the defining equations of `f`. In the step, `rw [twice]` unfolds one step of the definition (`twice (k + 1)` becomes `twice k + 2`), and `omega` finishes, using `claim_k`.',
          code: `def twice : ℕ → ℕ
  | 0 => 0
  | n + 1 => twice n + 2

theorem twice_eq (n : ℕ) :
    twice n = 2 * n := by
  induction n with
  | zero => rfl
  | succ k claim_k =>
    rw [twice]
    omega`,
          goal: `case zero
⊢ twice 0 = 2 * 0

case succ
k : ℕ
claim_k : twice k = 2 * k
⊢ twice (k + 1) = 2 * (k + 1)`,
          lean: `def twice : ℕ → ℕ
  | 0 => 0
  | n + 1 => twice n + 2

theorem twice_eq (n : ℕ) :
    twice n = 2 * n := by
  induction n with
  | zero => rfl
  | succ k claim_k =>
    rw [twice]
    omega`,
        },
        {
          id: 'u7l1-04',
          type: 'match',
          prompt: 'Match each term or goal tag with what it stands for.',
          pairs: [
            ['`Nat.zero`', '`0`'],
            ['`Nat.succ k`', '`k + 1`'],
            ['`Nat.succ (Nat.succ 0)`', '`2`'],
            ['`case zero`', 'goal for `0`'],
            ['`case succ`', '`k + 1` goal, with `claim_k`'],
          ],
          explain: '`zero` and `succ` are the two constructors of ℕ, and `induction` names its two goals after them.',
        },
        {
          id: 'u7l1-05',
          type: 'choice',
          prompt: 'What is the goal in the `zero` case?',
          code: `theorem lt_pow (n : ℕ) :
    n < 2 ^ n := by
  induction n with`,
          options: ['`⊢ 0 < 2 ^ 0`', '`⊢ 0 < 1`', '`⊢ k < 2 ^ k`', '`⊢ n < 2 ^ n`'],
          answer: 0,
          explain: 'Lean replaces `n` by `0` and stops there: it does not evaluate `2 ^ 0` for you (that is a job for `norm_num`). `n` itself has gone from the goal, and `k < 2 ^ k` belongs to the other case, as its hypothesis.',
          lean: `theorem lt_pow (n : ℕ) : n < 2 ^ n := by
  induction n with
  | zero =>
    guard_target = 0 < 2 ^ 0
    norm_num
  | succ k claim_k =>
    guard_hyp claim_k : k < 2 ^ k
    guard_target = k + 1 < 2 ^ (k + 1)
    rw [pow_succ]
    omega`,
        },
        {
          id: 'u7l1-06',
          type: 'choice',
          prompt: 'Same theorem. What is the goal in the `succ` case?',
          code: `  induction n with
  | zero => norm_num
  | succ k claim_k =>
    -- here`,
          options: ['`⊢ k + 1 < 2 ^ (k + 1)`', '`⊢ k + 1 < 2 ^ k + 1`', '`⊢ k < 2 ^ k`', '`⊢ n + 1 < 2 ^ (n + 1)`'],
          answer: 0,
          explain: 'Every `n` becomes `k + 1`, brackets included: `2 ^ k + 1` would mean `(2 ^ k) + 1`. The variable is the `k` you named in `| succ k claim_k`, and `k < 2 ^ k` is not the goal but the hypothesis `claim_k`.',
          lean: `theorem lt_pow (n : ℕ) : n < 2 ^ n := by
  induction n with
  | zero => norm_num
  | succ k claim_k =>
    guard_target = k + 1 < 2 ^ (k + 1)
    rw [pow_succ]
    omega`,
        },
        {
          id: 'u7l1-07',
          type: 'type',
          prompt: 'Still the same proof. In the `succ` case, what is the type of `claim_k`? Type the part after `claim_k :`.',
          answer: 'k < 2 ^ k',
          accept: ['k<2^k', 'k < 2^k', 'k<2 ^ k', 'k <2 ^ k', 'k< 2 ^ k', 'claim_k : k < 2 ^ k'],
          placeholder: 'k < …',
          explain: 'The induction hypothesis is the statement itself for the smaller number: `k < 2 ^ k`. The work of the step is getting from there to `k + 1 < 2 ^ (k + 1)`.',
          lean: `theorem lt_pow (n : ℕ) : n < 2 ^ n := by
  induction n with
  | zero => norm_num
  | succ k claim_k =>
    guard_hyp claim_k : k < 2 ^ k
    rw [pow_succ]
    omega`,
        },
        {
          id: 'u7l1-08',
          type: 'choice',
          prompt: '`cases n` also splits `n : ℕ` into `0` and `k + 1`. What does `induction n` give you that `cases n` does not?',
          options: ['The hypothesis `claim_k` for `k`', 'A third goal for negative `n`', 'A free proof of the `zero` case', 'Nothing: they are synonyms'],
          answer: 0,
          explain: '`cases` is a plain case split, so in the `succ` case you only learn that `n` is `k + 1`; `induction` also hands you `claim_k`, the statement for `k`. Use `cases` when both cases are easy on their own, and `induction` when the step needs the smaller case.',
          lean: `-- cases: two goals, but no claim_k
example (n : ℕ) : n = 0 ∨ 0 < n := by
  cases n with
  | zero =>
    left
    rfl
  | succ k =>
    right
    omega`,
        },
        {
          id: 'u7l1-09',
          type: 'choice',
          prompt: 'After `rw [twice]` the step case of `twice_eq` looks like this. Why does `omega` close it?',
          goal: `case succ
k : ℕ
claim_k : twice k = 2 * k
⊢ twice k + 2 = 2 * (k + 1)`,
          options: ['It uses `claim_k` from the context', 'It unfolds `twice` by itself', 'The goal holds by `rfl`', '`omega` proves every ℕ equation'],
          answer: 0,
          explain: '`omega` treats `twice k` as an unknown number `t`, reads `claim_k : t = 2 * k` from the context, and then `t + 2 = 2 * (k + 1)` is linear arithmetic. It does not unfold your definitions, which is why `rw [twice]` came first.',
          lean: `def twice : ℕ → ℕ
  | 0 => 0
  | n + 1 => twice n + 2

example (k : ℕ)
    (claim_k : twice k = 2 * k) :
    twice k + 2 = 2 * (k + 1) := by
  omega`,
        },
        {
          id: 'u7l1-10',
          type: 'blank',
          prompt: 'Fill in the skeleton of `lt_pow`. (`pow_succ` rewrites `2 ^ (k + 1)` as `2 ^ k * 2`.)',
          code: `theorem lt_pow (n : ℕ) :
    n < 2 ^ n := by
  ___ n with
  | ___ => norm_num
  | ___ k claim_k =>
    rw [pow_succ]
    omega`,
          bank: ['induction', 'zero', 'succ', 'cases', '0', 'k + 1'],
          answer: ['induction', 'zero', 'succ'],
          explain: 'The alternatives are named after ℕ’s constructors, `zero` and `succ`, never after numbers like `0` or `k + 1`. `cases` gives no induction hypothesis, so `| succ k claim_k` names one variable too many, which is an error; and `omega` needs `claim_k : k < 2 ^ k` to finish.',
          lean: `theorem lt_pow (n : ℕ) :
    n < 2 ^ n := by
  induction n with
  | zero => norm_num
  | succ k claim_k =>
    rw [pow_succ]
    omega`,
        },
        {
          id: 'u7l1-11',
          type: 'type',
          prompt: 'In `twice_eq` you would rather call the number `m`, and so its claim `claim_m`. Type the whole line that opens the step case, from `|` to `=>`.',
          answer: '| succ m claim_m =>',
          accept: ['|succ m claim_m =>', '| succ m claim_m=>', '|succ m claim_m=>', '| @succ m claim_m =>'],
          placeholder: '| …',
          explain: 'An alternative names the constructor, then its new variables in order: first the number, then the induction hypothesis. Lean 3’s `induction n with m claim_m` is not Lean 4: each case gets its own `|` line.',
          lean: `def twice : ℕ → ℕ
  | 0 => 0
  | n + 1 => twice n + 2

theorem twice_eq (n : ℕ) :
    twice n = 2 * n := by
  induction n with
  | zero => rfl
  | succ m claim_m =>
    rw [twice]
    omega`,
        },
        {
          id: 'u7l1-12',
          type: 'order',
          prompt: '`pow2` doubles at every step. Put the proof that it is always positive in order.',
          given: `def pow2 : ℕ → ℕ
  | 0 => 1
  | n + 1 => 2 * pow2 n

theorem pow2_pos (n : ℕ) :
    0 < pow2 n := by`,
          lines: ['  induction n with', '  | zero => simp [pow2]', '  | succ k claim_k =>', '    rw [pow2]', '    omega'],
          alt: [['  induction n with', '  | succ k claim_k =>', '    rw [pow2]', '    omega', '  | zero => simp [pow2]']],
          distractors: ['  cases n with', '    exact claim_k'],
          explain: 'In the step, `rw [pow2]` turns `pow2 (k + 1)` into `2 * pow2 k`, and `omega` combines that with `claim_k : 0 < pow2 k`; `exact claim_k` fails, as the goal is about `2 * pow2 k`. The two cases may come in either order, but it must be `induction`: `cases` gives no induction hypothesis.',
          lean: `def pow2 : ℕ → ℕ
  | 0 => 1
  | n + 1 => 2 * pow2 n

theorem pow2_pos (n : ℕ) :
    0 < pow2 n := by
  induction n with
  | zero => simp [pow2]
  | succ k claim_k =>
    rw [pow2]
    omega`,
        },
      ],
    },
    // ------------------------------------------------------------------
    {
      id: 'u7l2',
      title: 'Proofs by induction',
      items: [
        {
          id: 'u7l2-01',
          type: 'learn',
          title: 'Gauss, by induction',
          text: '`sumTo n` is `0 + 1 + ⋯ + n`. Gauss says it equals `n * (n + 1) / 2`; we state it multiplied out, since division on ℕ (which rounds down) is awkward in proofs.\n\nThe base case is `2 * sumTo 0 = 0 * (0 + 1)`: `simp [sumTo]` evaluates `sumTo 0` with the first defining equation and tidies up the rest. The step case is where the work is; the next cards take it apart.',
          code: `def sumTo : ℕ → ℕ
  | 0 => 0
  | n + 1 => sumTo n + (n + 1)

theorem gauss (n : ℕ) :
    2 * sumTo n = n * (n + 1) := by
  induction n with
  | zero => simp [sumTo]
  | succ k claim_k =>
    rw [sumTo, mul_add, claim_k]
    ring`,
          lean: `def sumTo : ℕ → ℕ
  | 0 => 0
  | n + 1 => sumTo n + (n + 1)

theorem gauss (n : ℕ) :
    2 * sumTo n = n * (n + 1) := by
  induction n with
  | zero => simp [sumTo]
  | succ k claim_k =>
    rw [sumTo, mul_add, claim_k]
    ring`,
        },
        {
          id: 'u7l2-02',
          type: 'type',
          prompt: 'Warm-up: what does `#eval sumTo 4` print?',
          answer: '10',
          explain: '`sumTo 4 = 0 + 1 + 2 + 3 + 4 = 10`, and Gauss checks out: `2 * 10 = 4 * 5`. Evaluating a few small cases is a cheap sanity check before you try to prove anything.',
          lean: `def sumTo : ℕ → ℕ
  | 0 => 0
  | n + 1 => sumTo n + (n + 1)

#eval sumTo 4  -- 10
#guard sumTo 4 = 10`,
        },
        {
          id: 'u7l2-03',
          type: 'choice',
          prompt: 'This is the step case of `gauss`. Which tactic should come first?',
          goal: `case succ
k : ℕ
claim_k : 2 * sumTo k = k * (k + 1)
⊢ 2 * sumTo (k + 1) =
    (k + 1) * (k + 1 + 1)`,
          options: ['`rw [sumTo]`', '`rw [claim_k]`', '`ring`', '`exact claim_k`'],
          answer: 0,
          explain: '`claim_k` talks about `sumTo k` but the goal about `sumTo (k + 1)`, so first unfold with `rw [sumTo]`, which uses the defining equation `sumTo (k + 1) = sumTo k + (k + 1)`. Until then `rw [claim_k]` finds nothing to rewrite, and `ring` cannot see inside `sumTo`.',
          lean: `def sumTo : ℕ → ℕ
  | 0 => 0
  | n + 1 => sumTo n + (n + 1)

theorem gauss (n : ℕ) :
    2 * sumTo n = n * (n + 1) := by
  induction n with
  | zero => simp [sumTo]
  | succ k claim_k =>
    guard_target = 2 * sumTo (k + 1) = (k + 1) * (k + 1 + 1)
    fail_if_success rw [claim_k]
    rw [sumTo, mul_add, claim_k]
    ring`,
        },
        {
          id: 'u7l2-04',
          type: 'learn',
          title: 'Unfold, expose, use, finish',
          text: 'Every step case has the same rhythm. **Unfold** one step of the definition: `rw [sumTo]`. **Expose** the left side of `claim_k`, here with `mul_add : a * (b + c) = a * b + a * c`. **Use** it: `rw [claim_k]`. **Finish**: what remains is a polynomial identity, so `ring`.\n\nBelow, `R` stands for the right-hand side `(k + 1) * (k + 1 + 1)`, which never changes.',
          code: `-- ⊢ 2 * sumTo (k + 1) = R
rw [sumTo]
-- ⊢ 2 * (sumTo k + (k + 1)) = R
rw [mul_add]
-- ⊢ 2 * sumTo k + 2 * (k + 1) = R
rw [claim_k]
-- ⊢ k * (k + 1) + 2 * (k + 1) = R
ring`,
        },
        {
          id: 'u7l2-05',
          type: 'choice',
          prompt: 'After `rw [sumTo]` the goal is `2 * (sumTo k + (k + 1)) = …`. Why must `rw [mul_add]` come before `rw [claim_k]`?',
          options: ['So that `2 * sumTo k` appears', '`rw` cannot look inside brackets', '`ring` needs the brackets gone', 'To unfold `sumTo` once more'],
          answer: 0,
          explain: '`rw [claim_k]` rewrites only a literal copy of the left side of `claim_k`, `2 * sumTo k`, and `2 * (sumTo k + (k + 1))` contains none. `mul_add` turns it into `2 * sumTo k + 2 * (k + 1)`: `rw` looks inside brackets happily, but finds only what is literally there.',
          lean: `def sumTo : ℕ → ℕ
  | 0 => 0
  | n + 1 => sumTo n + (n + 1)

example (k : ℕ)
    (claim_k : 2 * sumTo k = k * (k + 1)) :
    2 * (sumTo k + (k + 1)) = (k + 1) * (k + 1 + 1) := by
  fail_if_success rw [claim_k]
  rw [mul_add, claim_k]
  ring`,
        },
        {
          id: 'u7l2-06',
          type: 'blank',
          prompt: 'Complete the step case of `gauss`.',
          code: `theorem gauss (n : ℕ) :
    2 * sumTo n = n * (n + 1) := by
  induction n with
  | zero => simp [sumTo]
  | succ k claim_k =>
    rw [___, mul_add, ___]
    ___`,
          bank: ['sumTo', 'claim_k', 'ring', 'omega', '← claim_k', 'rfl'],
          answer: ['sumTo', 'claim_k', 'ring'],
          explain: 'Unfold with `sumTo`, distribute with `mul_add`, substitute with `claim_k`, and `k * (k + 1) + 2 * (k + 1) = (k + 1) * (k + 1 + 1)` is left: a polynomial identity, so `ring`. `omega` cannot finish it, because it is not linear in `k`.',
          lean: `def sumTo : ℕ → ℕ
  | 0 => 0
  | n + 1 => sumTo n + (n + 1)

theorem gauss (n : ℕ) :
    2 * sumTo n = n * (n + 1) := by
  induction n with
  | zero => simp [sumTo]
  | succ k claim_k =>
    rw [sumTo, mul_add, claim_k]
    ring`,
        },
        {
          id: 'u7l2-07',
          type: 'type',
          prompt: 'Type the name of the Mathlib lemma that `gauss` uses to turn `a * (b + c)` into `a * b + a * c`.',
          answer: 'mul_add',
          accept: ['left_distrib', 'Nat.mul_add', 'Nat.left_distrib'],
          placeholder: 'lemma name',
          explain: '`mul_add` reads like the left-hand side it rewrites: a `mul` of an `add`. Its mirror image `add_mul` turns `(a + b) * c` into `a * c + b * c`.',
          lean: `#check (mul_add : ∀ a b c : ℕ, a * (b + c) = a * b + a * c)
#check (add_mul : ∀ a b c : ℕ, (a + b) * c = a * c + b * c)`,
        },
        {
          id: 'u7l2-08',
          type: 'match',
          prompt: 'Match each tactic with its job in an induction proof.',
          pairs: [
            ['`rw [sumTo]`', 'unfold one step only'],
            ['`simp [sumTo]`', 'settle the base case'],
            ['`ring`', 'polynomial identity'],
            ['`omega`', 'linear, reads `claim_k`'],
          ],
          explain: '`rw [f]` unfolds exactly one step, while `simp [f]` unfolds as far as it can and tidies up, which suits base cases. `ring` ignores hypotheses but handles any polynomial identity; `omega` uses hypotheses but only linear arithmetic.',
        },
        {
          id: 'u7l2-09',
          type: 'choice',
          prompt: 'Proving `ap n = 3 * n + 1`: after `rw [ap]` the step case looks like this. Which tactic closes it?',
          code: `def ap : ℕ → ℕ
  | 0 => 1
  | n + 1 => ap n + 3`,
          goal: `case succ
k : ℕ
claim_k : ap k = 3 * k + 1
⊢ ap k + 3 = 3 * (k + 1) + 1`,
          options: ['`omega`', '`ring`', '`rfl`', '`exact claim_k`'],
          answer: 0,
          explain: 'The goal is linear in the unknowns `ap k` and `k`, and `omega` reads `claim_k` from the context, so it closes it in one go. `ring` ignores hypotheses, so to it `ap k` is a mystery, and `exact claim_k` fails because `claim_k` proves a different equation.',
          lean: `def ap : ℕ → ℕ
  | 0 => 1
  | n + 1 => ap n + 3

theorem ap_eq (n : ℕ) : ap n = 3 * n + 1 := by
  induction n with
  | zero => rfl
  | succ k claim_k =>
    rw [ap]
    omega`,
        },
        {
          id: 'u7l2-10',
          type: 'order',
          prompt: '`oddSum` from Unit 2 adds up the first `n` odd numbers. Put the proof that this is `n ^ 2` in order.',
          given: `def oddSum : ℕ → ℕ
  | 0 => 0
  | n + 1 => oddSum n + (2 * n + 1)

theorem oddSum_eq (n : ℕ) :
    oddSum n = n ^ 2 := by`,
          lines: ['  induction n with', '  | zero => rfl', '  | succ k claim_k =>', '    rw [oddSum, claim_k]', '    ring'],
          alt: [['  induction n with', '  | succ k claim_k =>', '    rw [oddSum, claim_k]', '    ring', '  | zero => rfl']],
          distractors: ['    rw [claim_k, oddSum]', '    omega'],
          explain: 'Unfold `oddSum (k + 1)` before using `claim_k : oddSum k = k ^ 2`; the other way round, `rw [claim_k]` finds no `oddSum k`. What is left, `k ^ 2 + (2 * k + 1) = (k + 1) ^ 2`, is for `ring`: `omega` cannot handle squares.',
          lean: `def oddSum : ℕ → ℕ
  | 0 => 0
  | n + 1 => oddSum n + (2 * n + 1)

theorem oddSum_eq (n : ℕ) :
    oddSum n = n ^ 2 := by
  induction n with
  | zero => rfl
  | succ k claim_k =>
    rw [oddSum, claim_k]
    ring`,
        },
        {
          id: 'u7l2-11',
          type: 'blank',
          prompt: 'Back to `pow2` (`| 0 => 1 | n + 1 => 2 * pow2 n`). Show that it really is `2 ^ n`.',
          code: `theorem pow2_eq (n : ℕ) :
    pow2 n = 2 ^ n := by
  induction n with
  | zero => ___
  | succ k claim_k =>
    rw [___, ___]
    ring`,
          bank: ['rfl', 'pow2', 'claim_k', 'omega', 'pow_succ', '← claim_k'],
          answer: ['rfl', 'pow2', 'claim_k'],
          explain: 'Both sides of `pow2 0 = 2 ^ 0` compute to `1`, so `rfl` closes it. In the step, `rw [pow2, claim_k]` leaves `2 * 2 ^ k = 2 ^ (k + 1)`, and `ring` knows that: it handles powers whose exponent is `k + 1`.',
          lean: `def pow2 : ℕ → ℕ
  | 0 => 1
  | n + 1 => 2 * pow2 n

theorem pow2_eq (n : ℕ) :
    pow2 n = 2 ^ n := by
  induction n with
  | zero => rfl
  | succ k claim_k =>
    rw [pow2, claim_k]
    ring`,
        },
      ],
    },
    // ------------------------------------------------------------------
    {
      id: 'u7l3',
      title: 'Your own types',
      items: [
        {
          id: 'u7l3-01',
          type: 'learn',
          title: 'Your own inductive type',
          text: '`inductive` declares a new type by listing every way to build a value. `Weekday` has seven constructors that take no arguments; ℕ is declared the same way, except that `succ` takes one.\n\nThe constructors live in the type’s namespace: write `Weekday.tue`, or just `.tue` where Lean already expects a `Weekday`. `deriving Repr` gives the type a printer, so `#eval` can show its values.',
          code: `inductive Weekday where
  | mon | tue | wed | thu
  | fri | sat | sun
  deriving Repr

#eval Weekday.tue  -- Weekday.tue`,
          lean: `inductive Weekday where
  | mon | tue | wed | thu
  | fri | sat | sun
  deriving Repr

#eval Weekday.tue  -- Weekday.tue`,
        },
        {
          id: 'u7l3-02',
          type: 'choice',
          prompt: 'Which of these is a term of type `Weekday`?',
          options: ['`Weekday.sat`', '`Weekday`', '`Weekday.mk`', '`"sat"`'],
          answer: 0,
          explain: 'Constructors live in their type’s namespace, so `Weekday.sat : Weekday`, while `Weekday` itself is a type (`Weekday : Type`). There is no `Weekday.mk`, since the only constructors are the seven days listed, and `"sat"` is a `String`.',
          lean: `inductive Weekday where
  | mon | tue | wed | thu
  | fri | sat | sun
  deriving Repr

#check (Weekday.sat : Weekday)
#check (Weekday : Type)`,
        },
        {
          id: 'u7l3-03',
          type: 'learn',
          title: 'match and cases',
          text: 'Define functions on your type by pattern matching: `match d with`, then one `| pattern => value` line per case, tried from top to bottom. `_` matches anything, so it goes last. Write constructors with the dot, `.mon`: a bare `mon` would be read as a new variable.\n\nIn proofs, `cases d` does the same split: one goal per constructor, tagged with its name. It is induction without an induction hypothesis, since no constructor of `Weekday` contains a smaller `Weekday`.',
          code: `def isMonday (d : Weekday) : Bool :=
  match d with
  | .mon => true
  | _ => false

#eval isMonday .mon  -- true`,
          lean: `inductive Weekday where
  | mon | tue | wed | thu
  | fri | sat | sun
  deriving Repr

def isMonday (d : Weekday) : Bool :=
  match d with
  | .mon => true
  | _ => false

#eval isMonday .mon  -- true
#guard isMonday .mon = true`,
        },
        {
          id: 'u7l3-04',
          type: 'type',
          prompt: 'What does `#eval isMonday .tue` print?',
          answer: 'false',
          explain: '`.tue` does not match `.mon`, so evaluation falls through to `_ => false`. Patterns are tried from top to bottom, and the first one that fits wins.',
          lean: `inductive Weekday where
  | mon | tue | wed | thu
  | fri | sat | sun
  deriving Repr

def isMonday (d : Weekday) : Bool :=
  match d with
  | .mon => true
  | _ => false

#eval isMonday .tue  -- false
#guard isMonday .tue = false`,
        },
        {
          id: 'u7l3-05',
          type: 'order',
          prompt: 'Build `isWeekend`, which is `true` on Saturday and Sunday and `false` on every other day.',
          given: 'def isWeekend (d : Weekday) : Bool :=',
          lines: ['  match d with', '  | .sat => true', '  | .sun => true', '  | _ => false'],
          alt: [['  match d with', '  | .sun => true', '  | .sat => true', '  | _ => false']],
          distractors: ['  | sat => true', '  | _ => true'],
          explain: 'Patterns are tried top to bottom, so the catch-all `_` goes last: a line after it could never be reached, and Lean rejects that. Without the dot, `sat` is read as a new variable that matches every day, with the same problem.',
          lean: `inductive Weekday where
  | mon | tue | wed | thu
  | fri | sat | sun
  deriving Repr

def isWeekend (d : Weekday) : Bool :=
  match d with
  | .sat => true
  | .sun => true
  | _ => false

#eval isWeekend .sat  -- true
#guard isWeekend .sat = true
#guard isWeekend .sun = true
#guard isWeekend .mon = false`,
        },
        {
          id: 'u7l3-06',
          type: 'choice',
          prompt: 'With `c : Light` in the context, what does `cases c` leave you with?',
          code: `inductive Light where
  | red | amber | green`,
          options: ['Three goals: `red`, `amber`, `green`', 'Two goals, `zero` and `succ`', 'One goal, plus an induction hypothesis', 'An error: `cases` is only for `∨`'],
          answer: 0,
          explain: '`cases` makes one goal per constructor, tagged with its name, and in each one `c` is replaced by that constructor. `zero` and `succ` are ℕ’s constructors, and an induction hypothesis needs `induction` on a type whose constructors contain smaller values of the same type.',
          lean: `inductive Light where
  | red | amber | green

example (c : Light) :
    c = .red ∨ c = .amber ∨ c = .green := by
  cases c with
  | red => exact Or.inl rfl
  | amber => exact Or.inr (Or.inl rfl)
  | green => exact Or.inr (Or.inr rfl)`,
        },
        {
          id: 'u7l3-07',
          type: 'blank',
          prompt: 'A simplified traffic light: `Light.next` sends red → green → amber → red, and `c.next` is short for `Light.next c`. Prove that three steps bring you back.',
          code: `theorem next3 (c : Light) :
    c.next.next.next = c := by
  ___ c with
  | red => rfl
  | amber => rfl
  | green => ___`,
          bank: ['cases', 'rfl', 'intro', 'omega', 'exact', 'claim_k'],
          answer: ['cases', 'rfl'],
          explain: '`cases c` gives one goal per colour, and in each `c` is a concrete constructor, so `c.next.next.next` simply computes and `rfl` closes the goal. Checking every case like this needs no induction hypothesis such as `claim_k`, and there is none: no constructor of `Light` contains a smaller `Light`.',
          lean: `inductive Light where
  | red | amber | green

def Light.next : Light → Light
  | .red => .green
  | .green => .amber
  | .amber => .red

theorem next3 (c : Light) :
    c.next.next.next = c := by
  cases c with
  | red => rfl
  | amber => rfl
  | green => rfl`,
        },
        {
          id: 'u7l3-08',
          type: 'learn',
          title: 'Structures',
          text: 'A `structure` is an inductive type with a single constructor, `Point.mk`, whose arguments have names: the **fields**. Build a point with `⟨1, 2⟩` (the brackets you used for `∧`), with `Point.mk 1 2`, or with `{ x := 1, y := 2 }`. Read a field with `p.x`.\n\nLean computes fields of a constructor directly, so `(⟨a, b⟩ : Point).x = a` holds by `rfl`.',
          code: `structure Point where
  x : ℝ
  y : ℝ

example : Point := ⟨1, 2⟩
example (p : Point) : ℝ := p.x`,
          lean: `structure Point where
  x : ℝ
  y : ℝ

example : Point := ⟨1, 2⟩
example : Point := Point.mk 1 2
example : Point := { x := 1, y := 2 }
example (p : Point) : ℝ := p.x
example (a b : ℝ) : (⟨a, b⟩ : Point).x = a := rfl`,
        },
        {
          id: 'u7l3-09',
          type: 'choice',
          prompt: 'Which of these does NOT build a `Point`?',
          options: ['`(1, 2)`', '`⟨1, 2⟩`', '`Point.mk 1 2`', '`{ x := 1, y := 2 }`'],
          answer: 0,
          explain: '`(1, 2)` is a pair in a product type such as `ℕ × ℕ`, a different type from `Point`. Angle brackets are different: `⟨1, 2⟩` means "the constructor of whatever type is expected here", so it adapts to `Point`.',
          lean: `structure Point where
  x : ℝ
  y : ℝ

example : Point := ⟨1, 2⟩
example : Point := Point.mk 1 2
example : Point := { x := 1, y := 2 }`,
        },
        {
          id: 'u7l3-10',
          type: 'match',
          prompt: 'Match each piece of syntax with what it does.',
          pairs: [
            ['`inductive`', 'lists the constructors'],
            ['`structure`', 'record with named fields'],
            ['`⟨1, 2⟩`', 'anonymous constructor'],
            ['`p.x`', 'field access'],
            ['`.sat`', 'short for `Weekday.sat`'],
          ],
          explain: 'A `structure` is an `inductive` with one constructor; `⟨…⟩` calls that constructor, `p.x` reads a field, and the leading dot finds a constructor in the expected type.',
        },
        {
          id: 'u7l3-11',
          type: 'type',
          prompt: 'With `p : Point` in the context, type the term for its `y`-coordinate.',
          answer: 'p.y',
          accept: ['Point.y p', 'p.2'],
          placeholder: 'p…',
          explain: 'A field is read with a dot: `p.y` is short for `Point.y p`. Each field is also a function, here `Point.y : Point → ℝ`.',
          lean: `structure Point where
  x : ℝ
  y : ℝ

example (p : Point) : ℝ := p.y
example (p : Point) : p.y = Point.y p := rfl`,
        },
        {
          id: 'u7l3-12',
          type: 'blank',
          prompt: 'Define the reflection in the line y = x: it swaps the two coordinates.',
          code: `def Point.swap (p : Point) : Point :=
  ⟨___, ___⟩`,
          bank: ['p.y', 'p.x', 'x', 'y', 'p', 'Point.x'],
          answer: ['p.y', 'p.x'],
          explain: 'An anonymous constructor fills the fields in the order the structure declares them, `x` then `y`, so `⟨p.y, p.x⟩` puts the old `y` in the new `x` slot. Each slot needs a real number: `p.y` and `p.x` are, but `p`, `Point.x` and a bare `x` or `y` are not.',
          lean: `structure Point where
  x : ℝ
  y : ℝ

def Point.swap (p : Point) : Point :=
  ⟨p.y, p.x⟩

example (p : Point) : p.swap.x = p.y := rfl
example (p : Point) : p.swap.y = p.x := rfl`,
        },
      ],
    },
  ],
});
