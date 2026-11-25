/* Unit 1 — First words. Lean as a calculator (#eval), types and #check, and typing mathematical symbols. */
LeanCourse.unit({
  id: 'u1',
  order: 1,
  title: 'First words',
  blurb: 'Use Lean as a calculator, meet types, and learn to type ∀, →, ℝ and friends.',
  guide: [
    {
      title: 'Two commands',
      text: '`#eval` computes a value and prints it. `#check` reports a type and computes nothing. Everything after `--` on a line is a comment, which Lean ignores.\n\nTo try these yourself, put `import Mathlib` at the top of a file (live.lean-lang.org works in a browser), or open any exercise in Lean.',
      code: `#eval 7 / 2       -- 3
#check 7 / 2      -- 7 / 2 : ℕ
#check (7 : ℚ)    -- 7 : ℚ`,
    },
    {
      title: 'Numbers live in types',
      text: 'A bare numeral is a natural number, in `ℕ`. There `/` rounds down, `%` is the remainder, `-` stops at `0`, and `n / 0 = 0`.\n\nAscribe a type to leave ℕ: `(2 : ℤ)` for negatives, `(7 : ℚ)` for exact fractions. ℝ is for proving, not evaluating: division on ℝ is `noncomputable`, so `#eval` refuses it.',
      code: `#eval 2 - 5          -- 0
#eval (2 : ℤ) - 5    -- -3
#eval (7 : ℚ) / 2    -- 7 / 2`,
    },
    {
      title: 'Statements are Props',
      text: '`2 + 2 = 4` has type `Prop`: it is a statement, settled by a proof. A false statement such as `2 + 2 = 5` is still a perfectly good `Prop`.\n\n`==` is a computable test that returns a `Bool`. Mind the case: `true : Bool`, but `True : Prop`.',
      code: `#check 2 + 2 = 5
-- 2 + 2 = 5 : Prop
#check 2 + 2 == 4
-- 2 + 2 == 4 : Bool`,
    },
    {
      title: 'Typing symbols',
      text: 'Type a backslash, a short name and a space, and the editor (or this app) turns it into the symbol. ASCII `->`, `<->`, `<=`, `>=` also work, and `ℕ ℤ ℚ ℝ` are notation for `Nat Int Rat Real`.\n\nRead `∀ x : ℝ, x ^ 2 ≥ 0` as "for every real x, x squared is at least 0".',
      code: `\\to      →     \\l       ←
\\and     ∧     \\or      ∨
\\not     ¬     \\iff     ↔
\\le      ≤     \\ge      ≥
\\ne      ≠     \\in      ∈
\\forall  ∀     \\exists  ∃
\\R       ℝ     \\N       ℕ
\\Z       ℤ     \\sub     ⊆
\\<       ⟨     \\>       ⟩`,
    },
  ],
  cheats: [
    { name: '#eval', use: '#eval 7 / 2', text: 'Computes an expression and prints its value. Fine on `ℕ`, `ℤ`, `ℚ`, `Bool` and `String`; not for `ℝ`.' },
    { name: '#check', use: '#check (3 : ℝ)', text: 'Prints the type of an expression. Computes nothing, so it works on anything, statements included.' },
    { name: '-- comment', use: '#eval 1 + 1  -- 2', text: 'Everything after `--` on a line is ignored by Lean.' },
    { name: '#guard', use: '#guard 7 / 2 = 3', text: 'Checks that a computable statement is true, and reports an error if it is not. The Open in Lean snippets use it to pin down every value `#eval` prints.' },
    { name: '(e : T)', use: '(2 : ℤ) - 5', text: 'Type ascription: tells Lean which type you mean. A numeral with nothing else to go on is in `ℕ`.' },
    { name: '/ and % on ℕ', use: '7 / 2 = 3    7 % 2 = 1', text: 'Floor division and remainder on natural numbers. Division by zero gives `0`.' },
    { name: '- on ℕ', use: '2 - 5 = 0', text: 'Truncated subtraction: `a - b = 0` whenever `a ≤ b`. Use `ℤ` for honest subtraction.' },
    { name: '^', use: '2 ^ 10', text: 'Power. `x ^ 2` is x squared.' },
    { name: '++', use: '"ab" ++ "cd"', text: 'Joins two strings, exactly as written: no space is added.' },
    { name: '&& and ||', use: 'true && false', text: '"and" and "or" on `Bool` values.' },
    { name: '==', use: '2 + 2 == 4', text: 'A computable equality test returning a `Bool`. Compare `=`, which builds a `Prop`.' },
    { name: 'Prop', use: '2 + 2 = 4 : Prop', text: 'The type of statements. A `Prop` may be false; the true ones are those with a proof.' },
    { name: 'Type', use: 'ℝ : Type', text: 'The type of types such as `ℕ`, `ℝ`, `Bool` and `String`.' },
    { name: 'Backslash input', use: '\\to →   \\and ∧   \\R ℝ', text: 'Backslash, name, space: the editor (and this app) turns it into a symbol. The full table is in the guide.' },
    { name: 'ASCII spellings', use: '->   <->   <=   >=', text: 'Plain-text spellings of `→ ↔ ≤ ≥`. Also `Nat`, `Int`, `Rat`, `Real` for `ℕ ℤ ℚ ℝ`.' },
    { name: '∀ and ∃', use: '∀ x : ℝ, x ^ 2 ≥ 0', text: '"for every" and "there exists". The binder `x : ℝ` names the variable and its type; the comma starts the statement.' },
    { name: '→ ∧ ∨ ¬ ↔', use: 'x ≤ y → x + 1 ≤ y + 1', text: 'Read: implies, and, or, not, if and only if. Later units show how to prove each.' },
  ],
  lessons: [
    // ------------------------------------------------------------------ l1
    {
      id: 'u1l1',
      title: 'Lean as a calculator',
      items: [
        {
          id: 'u1l1-01',
          type: 'learn',
          title: 'Meet #eval',
          text: 'Lines that start with `#` are **commands**: questions you put to Lean. `#eval e` computes `e` and prints the value. Here the value is shown after `--`, which starts a comment that Lean ignores.\n\nThe usual precedence holds: `*` before `+`, and `^` is a power.',
          code: `#eval 2 + 2          -- 4
#eval 2 ^ 10         -- 1024
#eval (2 + 3) * 4    -- 20`,
          lean: `#eval 2 + 2          -- 4
#eval 2 ^ 10         -- 1024
#eval (2 + 3) * 4    -- 20
#guard 2 + 2 = 4
#guard 2 ^ 10 = 1024
#guard (2 + 3) * 4 = 20`,
        },
        {
          id: 'u1l1-02',
          type: 'choice',
          prompt: 'What does `#eval 2 + 3 * 4` print?',
          options: ['`14`', '`20`', '`2 + 3 * 4`'],
          answer: 0,
          explain: 'Multiplication binds tighter than addition, so this is `2 + 12`; write `(2 + 3) * 4` when you mean 20. `#eval` always prints the computed value, never the expression.',
          lean: `#eval 2 + 3 * 4  -- 14
#guard 2 + 3 * 4 = 14`,
        },
        {
          id: 'u1l1-03',
          type: 'learn',
          title: 'Numbers default to ℕ',
          text: 'A bare numeral such as `7` is a natural number, of type `ℕ`, unless something says otherwise. ℕ has no fractions and no negatives, so Lean makes every operation total: `/` rounds down, `%` is the remainder, `-` stops at `0`, and even `7 / 0` is defined, as `0`.\n\nTo leave ℕ, say which numbers you mean: `(2 : ℤ)` is the integer 2.',
          code: `#eval 7 / 2          -- 3
#eval 7 % 2          -- 1
#eval 2 - 5          -- 0
#eval (2 : ℤ) - 5    -- -3`,
          lean: `#eval 7 / 2          -- 3
#eval 7 % 2          -- 1
#eval 2 - 5          -- 0
#eval (2 : ℤ) - 5    -- -3
#guard 7 / 2 = 3
#guard 7 % 2 = 1
#guard 2 - 5 = 0
#guard (2 : ℤ) - 5 = -3`,
        },
        {
          id: 'u1l1-04',
          type: 'choice',
          prompt: 'What does `#eval 7 / 2` print?',
          options: ['`3`', '`3.5`', '`4`', '`7 / 2`'],
          answer: 0,
          explain: 'On ℕ, `/` is floor division: 7 = 2 · 3 + 1, so `7 / 2 = 3` and `7 % 2 = 1`; there is no 3.5 in ℕ. Remember this when a formula like `n * (n + 1) / 2` turns up in a proof.',
          lean: `#eval 7 / 2  -- 3
#guard 7 / 2 = 3
#guard 7 % 2 = 1`,
        },
        {
          id: 'u1l1-05',
          type: 'choice',
          prompt: 'What does `#eval 2 - 5` print?',
          options: ['`0`', '`-3`', '`3`', 'An error: `-3` is not in ℕ'],
          answer: 0,
          explain: 'Subtraction on ℕ is **truncated**: `a - b = 0` whenever `a ≤ b`, so there is no error, just a different function from the subtraction you know on ℤ. Many failed proofs about ℕ start right here.',
          lean: `#eval 2 - 5  -- 0
#guard 2 - 5 = 0`,
        },
        {
          id: 'u1l1-06',
          type: 'type',
          prompt: 'What does `#eval 3 - 5 + 5` print? Type the number.',
          answer: '5',
          placeholder: 'a number',
          explain: 'Lean reads it as `(3 - 5) + 5`, and `3 - 5 = 0` on ℕ, so the result is `5`, not `3`. On ℕ the identity `a - b + b = a` needs the hypothesis `b ≤ a`.',
          lean: `#eval 3 - 5 + 5  -- 5
#guard 3 - 5 + 5 = 5`,
        },
        {
          id: 'u1l1-07',
          type: 'type',
          prompt: 'Replace `?` so that Lean prints `-3`. Type the missing type.',
          code: '#eval (2 : ?) - 5    -- -3',
          answer: 'ℤ',
          accept: ['Int', 'ℚ', 'Rat', 'Int8', 'Int16', 'Int32', 'Int64', 'ISize'],
          placeholder: 'a type',
          explain: 'The ascription `(2 : ℤ)` makes `2` an integer, so Lean reads `5` as an integer too and subtracts honestly. `ℚ` also prints `-3`; with `ℕ` you would get `0`.',
          lean: `#eval (2 : ℤ) - 5  -- -3
#guard (2 : ℤ) - 5 = -3
#guard (2 : ℚ) - 5 = -3
#guard (2 : ℕ) - 5 = 0`,
        },
        {
          id: 'u1l1-08',
          type: 'match',
          prompt: 'Match each `#eval` input to what Lean prints.',
          pairs: [
            ['`7 / 2`', '`3`'],
            ['`7 % 2`', '`1`'],
            ['`2 - 5`', '`0`'],
            ['`(2 : ℤ) - 5`', '`-3`'],
            ['`2 ^ 10`', '`1024`'],
          ],
          explain: 'On ℕ, `/` rounds down, `%` keeps the remainder and `-` truncates at `0`; ℤ has negatives.',
        },
        {
          id: 'u1l1-09',
          type: 'learn',
          title: 'Strings and Booleans',
          text: 'Text has type `String` and is written in double quotes; `++` glues two strings together, exactly as written. Truth values have type `Bool`: `true` and `false`, combined with `&&` (and) and `||` (or).\n\n`#eval` prints a string with its quotes.',
          code: `#eval "Lean" ++ " 4"   -- "Lean 4"
#eval true && false    -- false
#eval true || false    -- true`,
          lean: `#eval "Lean" ++ " 4"   -- "Lean 4"
#eval true && false    -- false
#eval true || false    -- true
#guard "Lean" ++ " 4" = "Lean 4"
#guard (true && false) = false
#guard (true || false) = true`,
        },
        {
          id: 'u1l1-10',
          type: 'choice',
          prompt: 'What does `#eval "Lean" ++ "4"` print?',
          options: ['`"Lean4"`', '`"Lean 4"`', '`"4Lean"`', 'An error: `++` is for lists'],
          answer: 0,
          explain: '`++` concatenates exactly what it is given, left then right, and adds no space. For `"Lean 4"`, put the space inside one of the strings: `"Lean" ++ " 4"`.',
          lean: `#eval "Lean" ++ "4"  -- "Lean4"
#guard "Lean" ++ "4" = "Lean4"`,
        },
        {
          id: 'u1l1-11',
          type: 'blank',
          prompt: 'Fill in what Lean prints.',
          code: `#eval false || true    -- ___
#eval true && false    -- ___`,
          bank: ['true', 'false', 'True', 'False'],
          answer: ['true', 'false'],
          explain: '`||` is `true` if at least one side is; `&&` needs both. `Bool` values are lower-case; the capitalised `True` and `False` are statements, of type `Prop`, a different thing altogether.',
          lean: `#eval false || true    -- true
#eval true && false    -- false
#guard (false || true) = true
#guard (true && false) = false`,
        },
        {
          id: 'u1l1-12',
          type: 'order',
          prompt: 'Tap the lines into order so that the outputs read, top to bottom: `3`, `0`, `-3`, `false`.',
          lines: [
            '#eval 7 / 2',
            '#eval 2 - 5',
            '#eval (2 : ℤ) - 5',
            '#eval true && false',
          ],
          distractors: ['#eval 7 % 2'],
          explain: 'Floor division gives `3`, truncated subtraction gives `0`, subtraction on ℤ gives `-3`, and `&&` with a `false` side gives `false`. The spare line, `7 % 2`, is the remainder: `1`.',
          lean: `#eval 7 / 2            -- 3
#eval 2 - 5            -- 0
#eval (2 : ℤ) - 5      -- -3
#eval true && false    -- false
#guard 7 / 2 = 3
#guard 2 - 5 = 0
#guard (2 : ℤ) - 5 = -3
#guard (true && false) = false
#guard 7 % 2 = 1`,
        },
        {
          id: 'u1l1-13',
          type: 'type',
          prompt: 'What does `#eval 7 / 0` print? Type the number.',
          answer: '0',
          placeholder: 'a number',
          explain: 'Lean defines `n / 0 = 0` so that `/` is a total function; theorems about division simply carry a hypothesis such as `b ≠ 0` where it matters. Mathlib does the same on ℝ, where `x / 0 = 0` too.',
          lean: `#eval 7 / 0  -- 0
#guard 7 / 0 = 0
example (x : ℝ) : x / 0 = 0 := div_zero x`,
        },
      ],
    },
    // ------------------------------------------------------------------ l2
    {
      id: 'u1l2',
      title: 'Types and #check',
      items: [
        {
          id: 'u1l2-01',
          type: 'learn',
          title: 'Every term has a type',
          text: 'In Lean every expression has a **type**. Read `x : T` as "x has type T", much like x ∈ T, except that a term has exactly one type: `(3 : ℕ)` and `(3 : ℝ)` are different objects.\n\n`#check e` reports the type of `e` and computes nothing. Writing `(3 : ℝ)` is a **type ascription**: it tells Lean which 3 you mean.',
          code: `#check 3          -- 3 : ℕ
#check (3 : ℝ)    -- 3 : ℝ
#check "hi"       -- "hi" : String`,
          lean: `#check 3          -- 3 : ℕ
#check (3 : ℝ)    -- 3 : ℝ
#check "hi"       -- "hi" : String`,
        },
        {
          id: 'u1l2-02',
          type: 'choice',
          prompt: 'How do you read `x : ℝ`?',
          options: ['`x` has type `ℝ`: a real number', '`x` is defined to be `ℝ`', '`x` is a subset of `ℝ`'],
          answer: 0,
          explain: 'The colon means "has type", so `x : ℝ` makes `x` an element, not a subset: `ℝ` plays the role of the set that x lives in. Definitions use `:=` instead, which you meet in Unit 2.',
          lean: `variable (x : ℝ)
#check x  -- x : ℝ`,
        },
        {
          id: 'u1l2-03',
          type: 'choice',
          prompt: 'What does `#check (3 : ℝ)` print?',
          options: ['`3 : ℝ`', '`3 : ℕ`', '`3.0`', 'An error: reals cannot be computed'],
          answer: 0,
          explain: '`#check` only reports a type and never computes, so it is perfectly happy with real numbers. The ascription `(3 : ℝ)` overrides the default ℕ.',
          lean: '#check (3 : ℝ)  -- 3 : ℝ',
        },
        {
          id: 'u1l2-04',
          type: 'type',
          prompt: '`#check (2 : ℝ) + 3` prints `2 + 3 : ?`. Type the missing type.',
          answer: 'ℝ',
          accept: ['Real'],
          placeholder: 'a type',
          explain: 'Both sides of `+` must have the same type, so once `2` is a real, Lean reads `3` as a real too. One ascription is enough for the whole expression.',
          lean: `#check (2 : ℝ) + 3  -- 2 + 3 : ℝ
#check ((2 : ℝ) + 3 : ℝ)`,
        },
        {
          id: 'u1l2-05',
          type: 'learn',
          title: 'Types for everything',
          text: 'The number systems are `ℕ`, `ℤ`, `ℚ` and `ℝ`; alongside them live `Bool` and `String`. Types are terms too, of type `Type`.\n\nA statement has type `Prop` (proposition). `2 + 2 = 4` is a `Prop`: a claim, which may be true or false and is settled by a proof. `==` is different: it is a test that computes a `Bool`. Mind the case: `true : Bool`, but `True : Prop`.',
          code: `#check ℝ           -- ℝ : Type
#check True        -- True : Prop
#check 2 + 2 = 4
-- 2 + 2 = 4 : Prop
#check 2 + 2 == 4
-- 2 + 2 == 4 : Bool`,
          lean: `#check ℝ           -- ℝ : Type
#check True        -- True : Prop
#check 2 + 2 = 4   -- 2 + 2 = 4 : Prop
#check 2 + 2 == 4  -- 2 + 2 == 4 : Bool`,
        },
        {
          id: 'u1l2-06',
          type: 'match',
          prompt: 'Match each term to its type.',
          pairs: [
            ['`3`', '`ℕ`'],
            ['`(3 : ℝ)`', '`ℝ`'],
            ['`true && false`', '`Bool`'],
            ['`2 + 2 = 4`', '`Prop`'],
            ['`ℝ`', '`Type`'],
          ],
          explain: 'Numerals default to `ℕ` and an ascription changes that; `&&` computes a `Bool`; an equation is a `Prop`; and a number system is itself a term of type `Type`.',
        },
        {
          id: 'u1l2-07',
          type: 'choice',
          prompt: 'Lean accepts `#check 2 + 2 = 5` without complaint. Why?',
          options: ['A false statement is still a `Prop`', '`#check` rounds `5` down to `4`', 'Arithmetic on ℕ wraps around', '`#check` only reads the left side'],
          answer: 0,
          explain: '`#check` asks only whether the term is well formed and what its type is. Truth is a separate matter, settled by a proof (the subject of Unit 3), and `2 + 2 = 5` has none.',
          lean: '#check 2 + 2 = 5  -- 2 + 2 = 5 : Prop',
        },
        {
          id: 'u1l2-08',
          type: 'choice',
          prompt: 'Which of these has type `Bool`?',
          options: ['`2 + 2 == 4`', '`2 + 2 = 4`', '`True`', '`ℕ`'],
          answer: 0,
          explain: '`==` runs a test and returns `true` or `false`, a `Bool`. `2 + 2 = 4` and `True` are propositions, things one proves (mind the case: `true : Bool`, but `True : Prop`), and `ℕ` is a `Type`.',
          lean: `#check 2 + 2 == 4  -- 2 + 2 == 4 : Bool
#check 2 + 2 = 4   -- 2 + 2 = 4 : Prop
#check True        -- True : Prop
#check ℕ           -- ℕ : Type`,
        },
        {
          id: 'u1l2-09',
          type: 'blank',
          prompt: 'Fill in the types that `#check` reports.',
          code: `#check 2 + 2 = 4   -- 2 + 2 = 4 : ___
#check "a" ++ "b"  -- "a" ++ "b" : ___
#check ℚ           -- ℚ : ___`,
          bank: ['Prop', 'String', 'Type', 'Bool', 'True', 'ℚ'],
          answer: ['Prop', 'String', 'Type'],
          explain: 'An equation is a statement, so its type is `Prop`, not `Bool` and not `True`: `#check` reports what kind of thing a term is, not whether it holds. Joining strings gives a `String`, and `ℚ`, being a type, has type `Type`.',
          lean: `#check (2 + 2 = 4 : Prop)
#check ("a" ++ "b" : String)
#check (ℚ : Type)`,
        },
        {
          id: 'u1l2-10',
          type: 'type',
          prompt: '`#check 7 / 2` prints `7 / 2 : ?`. Type the missing type.',
          answer: 'ℕ',
          accept: ['Nat'],
          placeholder: 'a type',
          explain: 'With no ascription, numerals are natural numbers, so this `/` is floor division and `#eval 7 / 2` gives `3`. Whenever arithmetic surprises you, `#check` the expression first.',
          lean: `#check 7 / 2  -- 7 / 2 : ℕ
#check (7 / 2 : ℕ)`,
        },
        {
          id: 'u1l2-11',
          type: 'learn',
          title: '#eval and the reals',
          text: '`#eval` runs code, and a real number is not finite data: Mathlib builds ℝ from Cauchy sequences of rationals. Division on ℝ, and deciding `=` or `<` between reals, are marked `noncomputable`, so `#eval (1 : ℝ) / 3` is refused. Even where `#eval` on ℝ runs, it prints the first terms of a Cauchy sequence, not a number.\n\nFacts about ℝ are proved, not computed. For exact fractions, use ℚ.',
          code: `#check (1 : ℝ) / 3  -- 1 / 3 : ℝ
#eval (1 : ℚ) / 3   -- 1 / 3
#eval (7 : ℚ) / 2   -- 7 / 2`,
          lean: `#check (1 : ℝ) / 3  -- 1 / 3 : ℝ
#eval (1 : ℚ) / 3   -- 1 / 3
#eval (7 : ℚ) / 2   -- 7 / 2
#guard (1 : ℚ) / 3 * 3 = 1
#guard (7 : ℚ) / 2 * 2 = 7`,
        },
        {
          id: 'u1l2-12',
          type: 'choice',
          prompt: 'Why does Lean refuse `#eval (1 : ℝ) / 3`?',
          options: ['Division on `ℝ` is `noncomputable`', '`1 / 3` has no finite decimal', 'You must write `1.0 / 3.0`', '`#eval` needs a `#check` first'],
          answer: 0,
          explain: 'Mathlib defines the inverse on ℝ, and hence `/`, without an algorithm, and marks it `noncomputable`: there is no code to run. Decimals are not the issue, since `#eval (1 : ℚ) / 3` prints `1 / 3` exactly, and a bare `1.0` is a `Float`, not a real.',
          lean: `#check (1 : ℝ) / 3  -- 1 / 3 : ℝ
#eval (1 : ℚ) / 3   -- 1 / 3
#guard (1 : ℚ) / 3 * 3 = 1
-- a bare 1.0, with no type given, is a Float
def bare := 1.0
example : Float := bare`,
        },
        {
          id: 'u1l2-13',
          type: 'type',
          prompt: 'Replace `?` so that Lean prints the exact value `7 / 2`. Type the missing type.',
          code: '#eval (7 : ?) / 2    -- 7 / 2',
          answer: 'ℚ',
          accept: ['Rat'],
          placeholder: 'a type',
          explain: 'ℕ and ℤ divide with rounding (both print `3`), and division on ℝ cannot be evaluated at all. ℚ stores a numerator and a denominator, so `#eval (7 : ℚ) / 2` prints `7 / 2`.',
          lean: `#eval (7 : ℚ) / 2  -- 7 / 2
#guard (7 : ℚ) / 2 * 2 = 7
#guard (7 : ℤ) / 2 = 3
#guard 7 / 2 = 3`,
        },
      ],
    },
    // ------------------------------------------------------------------ l3
    {
      id: 'u1l3',
      title: 'Typing maths',
      items: [
        {
          id: 'u1l3-01',
          type: 'learn',
          title: 'Backslash input',
          text: 'Lean code is full of symbols. In a Lean editor (VS Code, or live.lean-lang.org in a browser) you type a backslash and a short name, then a space, and it turns into the symbol. The answer boxes in this app understand the same abbreviations.',
          code: `\\to      →     \\l       ←
\\and     ∧     \\or      ∨
\\not     ¬     \\iff     ↔
\\le      ≤     \\ge      ≥
\\ne      ≠     \\in      ∈
\\forall  ∀     \\exists  ∃
\\R       ℝ     \\N       ℕ
\\Z       ℤ     \\sub     ⊆
\\<       ⟨     \\>       ⟩`,
        },
        {
          id: 'u1l3-02',
          type: 'match',
          prompt: 'Match each abbreviation to the symbol it produces.',
          pairs: [
            ['`\\to`', '`→`'],
            ['`\\and`', '`∧`'],
            ['`\\or`', '`∨`'],
            ['`\\not`', '`¬`'],
            ['`\\iff`', '`↔`'],
          ],
          explain: 'The names are the words you would say aloud: to (implies), and, or, not, iff.',
        },
        {
          id: 'u1l3-03',
          type: 'match',
          prompt: 'Match each abbreviation to its symbol.',
          pairs: [
            ['`\\forall`', '`∀`'],
            ['`\\exists`', '`∃`'],
            ['`\\in`', '`∈`'],
            ['`\\sub`', '`⊆`'],
            ['`\\R`', '`ℝ`'],
          ],
          explain: 'Capital letters give the number systems: `\\N`, `\\Z`, `\\Q`, `\\R`. Note that `\\sub` gives `⊆`, the subset symbol Mathlib uses almost everywhere.',
        },
        {
          id: 'u1l3-04',
          type: 'choice',
          prompt: 'You type `\\<` and then a space. What appears?',
          options: ['`⟨`', '`<`', '`≤`', '`←`'],
          answer: 0,
          explain: '`\\<` and `\\>` give the angle brackets `⟨ ⟩`, which Lean uses to build pairs and proofs (Unit 3). For `≤` type `\\le`, for `←` type `\\l`; a plain `<` is simply the key on your keyboard.',
          noLean: 'Editor input, not Lean code.',
        },
        {
          id: 'u1l3-05',
          type: 'learn',
          title: 'ASCII fallbacks',
          text: 'No symbol to hand? Lean accepts plain ASCII spellings of the commonest ones, and they mean exactly the same thing. The blackboard letters are notation for ordinary names: `ℕ` is `Nat`, `ℤ` is `Int`, `ℚ` is `Rat`, `ℝ` is `Real`.\n\nWhen Lean prints a statement back to you, it uses the symbols, whichever spelling you typed.',
          code: `->     means   →
<->    means   ↔
<=     means   ≤
>=     means   ≥`,
          lean: `#check ∀ x y : Real, x <= y -> x + 1 <= y + 1
#check ∀ x y : ℝ, x ≤ y → x + 1 ≤ y + 1
example : (∀ x y : Real, x <= y -> x + 1 <= y + 1) =
    (∀ x y : ℝ, x ≤ y → x + 1 ≤ y + 1) := rfl`,
        },
        {
          id: 'u1l3-06',
          type: 'choice',
          prompt: 'Which ASCII spelling does Lean accept for `x ≤ y`?',
          options: ['`x <= y`', '`x =< y`', '`x le y`'],
          answer: 0,
          explain: '`<=` and `>=` are built-in spellings of `≤` and `≥`, just as `->` is of `→`, and Lean displays `≤` either way. `=<` is Prolog, not Lean.',
          lean: `#check (2 : ℝ) <= 3
example : ((2 : ℝ) <= 3) = ((2 : ℝ) ≤ 3) := rfl`,
        },
        {
          id: 'u1l3-07',
          type: 'learn',
          title: 'Reading statements aloud',
          text: '`∀ x : ℝ, x ^ 2 ≥ 0` reads "for every real number x, x squared is at least 0". The binder `x : ℝ` names a variable and its type; the comma ends the binder and the statement follows.\n\n`∃` reads "there exists", `→` reads "implies" (or "if … then"), and `¬` reads "not".',
          code: `∀ x : ℝ, x ^ 2 ≥ 0
-- every real has square ≥ 0
∃ n : ℕ, n > 100
-- some natural number exceeds 100`,
          lean: `#check ∀ x : ℝ, x ^ 2 ≥ 0
#check ∃ n : ℕ, n > 100`,
        },
        {
          id: 'u1l3-08',
          type: 'choice',
          prompt: 'How does `∀ n : ℕ, n ≤ n ^ 2` read aloud?',
          options: ['For every natural n, n is at most n²', 'For every natural n, n is less than n²', 'There is a natural n with n at most n²', 'For every real n, n is at most n²'],
          answer: 0,
          explain: '`∀` is "for every", the binder `n : ℕ` says n ranges over the naturals, and `≤` is "at most", so equality is allowed (n = 0, 1). The binder type matters: over ℝ the claim fails at n = 1/2.',
          lean: `#check ∀ n : ℕ, n ≤ n ^ 2
example : ∀ n : ℕ, n ≤ n ^ 2 :=
  fun n => Nat.le_self_pow two_ne_zero n`,
        },
        {
          id: 'u1l3-09',
          type: 'type',
          prompt: 'Change one symbol in `∀ x : ℝ, x ^ 2 ≥ 0` so that it says "there is a real x with x² ≥ 0". Type the new symbol.',
          answer: '∃',
          accept: ['exists', '∃ x : ℝ, x ^ 2 ≥ 0', 'exists x : ℝ, x ^ 2 ≥ 0'],
          placeholder: 'one symbol',
          explain: '`∃` (`\\exists`) reads "there exists"; `∀` (`\\forall`) reads "for all". The binder `x : ℝ` and the comma stay exactly as they were.',
          lean: `#check ∃ x : ℝ, x ^ 2 ≥ 0
example : ∃ x : ℝ, x ^ 2 ≥ 0 := ⟨0, by norm_num⟩`,
        },
        {
          id: 'u1l3-10',
          type: 'blank',
          prompt: 'Build the statement "every non-zero real has a positive square".',
          code: '#check ___ x : ℝ, x ≠ 0 ___ x ^ 2 > 0',
          bank: ['∀', '→', '∃', '∧', '∨'],
          answer: ['∀', '→'],
          explain: '"Every" is `∀`, and "non-zero, therefore positive square" is an implication, `→`. With `∧` you would claim that every real is non-zero, which is false; with `∃` you would claim it only for some x.',
          lean: `#check ∀ x : ℝ, x ≠ 0 → x ^ 2 > 0

example : ∀ x : ℝ, x ≠ 0 → x ^ 2 > 0 := by
  intro x hx
  positivity`,
        },
        {
          id: 'u1l3-11',
          type: 'order',
          prompt: 'Tap the lines into the statement "for all reals x and y, if x ≤ y then x + 1 ≤ y + 1".',
          given: '#check',
          lines: [
            '  ∀ x y : ℝ,',
            '  x ≤ y →',
            '  x + 1 ≤ y + 1',
          ],
          distractors: ['  ∃ x y : ℝ,', '  x ≤ y ∧'],
          explain: 'The binder comes first (`∀ x y : ℝ,` introduces both variables), then hypothesis `→` conclusion. With `∧` you would claim both inequalities for every x and y; with `∃`, only for some pair.',
          lean: `#check
  ∀ x y : ℝ,
  x ≤ y →
  x + 1 ≤ y + 1

example : ∀ x y : ℝ,
    x ≤ y → x + 1 ≤ y + 1 := by
  intro x y h
  linarith`,
        },
        {
          id: 'u1l3-12',
          type: 'choice',
          prompt: 'How does `¬∃ x : ℝ, x ^ 2 < 0` read?',
          options: ['No real number has a negative square', 'Some real has a non-negative square', 'Every real has a negative square', 'Some real has a negative square'],
          answer: 0,
          explain: '`¬` negates everything after it: "it is not the case that some real x has x² < 0", so no real has a negative square. Moving `¬` inside, past the `∃`, gives a different and much weaker statement.',
          lean: `#check ¬∃ x : ℝ, x ^ 2 < 0

example : ¬∃ x : ℝ, x ^ 2 < 0 := by
  push Not
  intro x
  exact sq_nonneg x`,
        },
        {
          id: 'u1l3-13',
          type: 'type',
          prompt: '`ℝ` is notation for an ordinary name you can type in plain ASCII. What is that name?',
          answer: 'Real',
          placeholder: 'a name',
          explain: 'Mathlib defines `ℝ` as notation for `Real`, just as `ℕ` is `Nat`, `ℤ` is `Int` and `ℚ` is `Rat`. You will see these names inside the names of definitions and lemmas, such as `Real.sqrt` or `Nat.succ_ne_zero`.',
          lean: `example : ℝ = Real := rfl
#check (Real : Type)
#check Real.sqrt
#check Nat.succ_ne_zero`,
        },
      ],
    },
  ],
});
