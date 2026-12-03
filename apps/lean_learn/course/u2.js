/* Unit 2 — Functions. Defining functions with def, application and precedence, function types,
   fun, currying and partial application, (· + 1) and ∘, pattern matching and recursion on ℕ,
   if … then … else, and lists with length and map. */
LeanCourse.unit({
  id: 'u2',
  order: 2,
  title: 'Functions',
  blurb: 'Define functions with def and fun, apply them, recurse, and map them over lists.',
  guide: [
    {
      title: 'Anatomy of a def',
      text: 'A definition has five parts: the keyword `def`, a name, the arguments with their types, a colon and the type of the result, then `:=` and the body. Arguments of the same type may share brackets: `(w h : ℕ)` means `(w : ℕ) (h : ℕ)`.\n\nLean reads a file from top to bottom, so a function must be defined before anything uses it.',
      code: `def area (w h : ℕ) : ℕ := w * h

#eval area 3 4   -- 12`,
    },
    {
      title: 'Application and brackets',
      text: 'Where maths writes f(x) and f(x, y), Lean writes `f x` and `f x y`: the function, then its arguments, separated by spaces. Application binds tighter than `+`, `-`, `*`, `/` and `^`, so `double 3 + 1` means `(double 3) + 1`.\n\nAn argument that is not a single name or number needs brackets: `double (3 + 1)`, `double (double 3)`, `myAbs (-5)`. Without them, `myAbs -5` is read as the subtraction `myAbs - 5`.',
      code: `#eval double 3 + 1       -- 7
#eval double (3 + 1)     -- 8
#eval double (double 3)  -- 12`,
    },
    {
      title: 'Functions are values',
      text: 'A function from ℕ to ℕ has type `ℕ → ℕ`. The arrow associates to the right: `ℕ → ℕ → ℕ` is `ℕ → (ℕ → ℕ)`. So a two-argument function takes its arguments one at a time (currying), and `area 3` is itself a function, of type `ℕ → ℕ`.\n\nThree ways to write a function without a `def`: `fun x => x + 1` (or `fun x ↦ x + 1`), the shorthand `(· + 1)`, and composition `f ∘ g`, which applies `g` first.',
      code: `#check area 3   -- area 3 : ℕ → ℕ
#eval (fun x : ℕ => x * x) 5  -- 25
#eval (double ∘ double) 5     -- 20`,
    },
    {
      title: 'Recursion, if and lists',
      text: 'A definition by cases gives one line per pattern, each starting with `|`. Every natural number is `0` or `n + 1`, so those two patterns cover ℕ, and the `n + 1` case may call the function on the smaller `n`. Lean checks that the recursion terminates.\n\n`if c then a else b` chooses by a condition. Lists are written `[1, 2, 3]`; `l.length` counts the entries and `l.map f` applies `f` to each one.',
      code: `def fact : ℕ → ℕ
  | 0 => 1
  | n + 1 => (n + 1) * fact n

#eval fact 5               -- 120
#eval [1, 2, 3].map fact   -- [1, 2, 6]`,
    },
  ],
  cheats: [
    { name: 'def', use: 'def double (n : ℕ) : ℕ := 2 * n', text: 'Defines a named function: the arguments with their types, a colon and the type of the result, then `:=` and the body.' },
    { name: 'application', use: 'area 3 4', text: 'Apply a function by writing its arguments after it, separated by spaces. Binds tighter than `+`, `-`, `*`, `/` and `^`: `double 3 + 1` is 7. Bracket compound arguments: `double (3 + 1)`, `myAbs (-5)`.' },
    { name: '→', use: 'ℕ → ℕ → ℕ', text: 'The type of functions. Associates to the right, so `ℕ → ℕ → ℕ` is `ℕ → (ℕ → ℕ)`: a function that returns a function. Type `\\to` or `->`.' },
    { name: 'partial application', use: 'area 3', text: 'Give a function fewer arguments than it takes and you get a function of the rest: `area 3 : ℕ → ℕ`.' },
    { name: 'fun', use: 'fun x => x * x', text: 'An anonymous function, x ↦ x². `fun x ↦ x * x` means the same. Apply it like any other function: `(fun x : ℕ => x * x) 5` is 25.' },
    { name: '(· + 1)', use: '[1, 2].map (· * 10)', text: 'Shorthand for `fun x => x + 1`: the dot `·` marks where the argument goes. The surrounding brackets are part of the notation.' },
    { name: '∘', use: '(f ∘ g) x', text: 'Composition: `(f ∘ g) x = f (g x)`, so `g` acts first. Type `\\circ`.' },
    { name: 'pattern matching', use: `def fact : ℕ → ℕ
  | 0 => 1
  | n + 1 => (n + 1) * fact n`, text: 'Defines a function case by case. For ℕ the patterns `0` and `n + 1` cover everything, and the `n + 1` case may call the function on `n`.' },
    { name: 'if then else', use: 'if x < 0 then -x else x', text: 'Chooses between two values of the same type by a condition. The `else` branch is compulsory.' },
    { name: 'List', use: '[1, 2, 3]', text: 'A list literal, here of type `List ℕ`. All entries share one type; order and repeats matter.' },
    { name: '.length', use: '[1, 2, 3].length', text: 'The number of entries, repeats included: here 3.' },
    { name: '.map', use: '[1, 2, 3].map double', text: 'Applies a function to every entry and keeps the order: here `[2, 4, 6]`.' },
  ],
  lessons: [
    // ------------------------------------------------------------------
    {
      id: 'u2l1',
      title: 'Defining with def',
      items: [
        {
          id: 'u2l1-01',
          type: 'learn',
          title: 'Your first function',
          text: 'Where maths says "let f(n) = 2n", Lean says `def`. You give the name, the argument with its type, the type of the result, then `:=` and the formula.\n\nTo use the function, write the argument after its name, separated by a space: `double 3`. No brackets around a plain argument, no commas.',
          code: `def double (n : ℕ) : ℕ := 2 * n

#eval double 3    -- 6
#eval double 10   -- 20`,
          lean: `def double (n : ℕ) : ℕ := 2 * n

#eval double 3    -- 6
#eval double 10   -- 20
#guard double 3 = 6
#guard double 10 = 20`,
        },
        {
          id: 'u2l1-02',
          type: 'match',
          prompt: 'Match each piece of `def double (n : ℕ) : ℕ := 2 * n` to its role.',
          pairs: [
            ['`double`', 'the name'],
            ['`(n : ℕ)`', 'the argument and its type'],
            ['`: ℕ` before `:=`', 'the type of the result'],
            ['`:=`', 'is defined as'],
            ['`2 * n`', 'the formula (the body)'],
          ],
          explain: 'Every `def` has this shape: name, arguments with their types, a colon and the result type, then `:=` and the body. Theorems will turn out to have exactly the same shape.',
        },
        {
          id: 'u2l1-03',
          type: 'choice',
          prompt: 'With `def double (n : ℕ) : ℕ := 2 * n`, how do you apply `double` to 7?',
          options: ['`double 7`', '`double [7]`', '`double := 7`', '`7 double`'],
          answer: 0,
          explain: 'Application is juxtaposition: the function, a space, then the argument. `[7]` is a list, not a number; `:=` only appears in definitions; and the function always comes first.',
          lean: `def double (n : ℕ) : ℕ := 2 * n

#eval double 7  -- 14
#guard double 7 = 14
-- a list is not a natural number:
#check_failure double [7]`,
        },
        {
          id: 'u2l1-04',
          type: 'learn',
          title: 'Application comes first',
          text: 'Application binds tighter than `+`, `-`, `*`, `/` and `^`, so `double 3 + 1` means `(double 3) + 1`, which is 7.\n\nAn argument that is more than a single name or number needs brackets: `double (3 + 1)` is 8, and `double (double 3)` is 12.',
          code: `def double (n : ℕ) : ℕ := 2 * n

#eval double 3 + 1       -- 7
#eval double (3 + 1)     -- 8
#eval double (double 3)  -- 12`,
          lean: `def double (n : ℕ) : ℕ := 2 * n

#eval double 3 + 1       -- 7
#eval double (3 + 1)     -- 8
#eval double (double 3)  -- 12
#guard double 3 + 1 = 7
#guard double (3 + 1) = 8
#guard double (double 3) = 12`,
        },
        {
          id: 'u2l1-05',
          type: 'choice',
          prompt: 'Which expression evaluates to 10?',
          code: 'def double (n : ℕ) : ℕ := 2 * n',
          options: ['`double (2 + 3)`', '`double 2 + 3`', '`(double 2) + 3`', '`double 3 + 2`'],
          answer: 0,
          explain: 'Only brackets around `2 + 3` make it a single argument. `double 2 + 3` already means `(double 2) + 3`, which is 7, and `double 3 + 2` is 8.',
          lean: `def double (n : ℕ) : ℕ := 2 * n

#eval double (2 + 3)  -- 10
#guard double (2 + 3) = 10
#guard double 2 + 3 = 7
#guard (double 2) + 3 = 7
#guard double 3 + 2 = 8`,
        },
        {
          id: 'u2l1-06',
          type: 'type',
          prompt: 'What does the last line print?',
          code: `def double (n : ℕ) : ℕ := 2 * n

#eval double 4 + 3`,
          answer: '11',
          placeholder: 'a number',
          explain: 'Application binds tighter than `+`, so this is `(double 4) + 3 = 8 + 3`. To double 7 you would need brackets: `double (4 + 3)`.',
          lean: `def double (n : ℕ) : ℕ := 2 * n

#eval double 4 + 3  -- 11
#guard double 4 + 3 = 11
#guard double (4 + 3) = 14`,
        },
        {
          id: 'u2l1-07',
          type: 'learn',
          title: 'Several arguments',
          text: 'A function of two variables takes two arguments, written one after the other, both when you define it and when you use it. Arguments of the same type may share brackets: `(w h : ℕ)` is short for `(w : ℕ) (h : ℕ)`.',
          code: `def area (w h : ℕ) : ℕ := w * h

#eval area 3 4       -- 12
#eval area 2 5 + 1   -- 11`,
          lean: `def area (w h : ℕ) : ℕ := w * h

#eval area 3 4       -- 12
#eval area 2 5 + 1   -- 11
#guard area 3 4 = 12
#guard area 2 5 + 1 = 11`,
        },
        {
          id: 'u2l1-08',
          type: 'choice',
          prompt: 'On paper you would write area(3, 4). Which is the Lean way?',
          options: ['`area 3 4`', '`area (3, 4)`', '`area 3, 4`', '`area [3, 4]`'],
          answer: 0,
          explain: 'Arguments go one after another, separated by spaces. `(3, 4)` is a single argument, a pair, and `[3, 4]` is a list; neither is a natural number, so Lean reports a type error.',
          lean: `def area (w h : ℕ) : ℕ := w * h

#eval area 3 4  -- 12
#guard area 3 4 = 12
-- a pair and a list are not natural numbers:
#check_failure area (3, 4)
#check_failure area [3, 4]`,
        },
        {
          id: 'u2l1-09',
          type: 'choice',
          prompt: 'Why does `#eval double double 3` fail?',
          options: [
            'It gives `double` a function, not a number',
            'Lean needs commas between arguments',
            'A function may be used once per line',
            '12 is too large for `ℕ`',
          ],
          answer: 0,
          explain: 'Application associates to the left: `double double 3` means `(double double) 3`. Lean stops at `double double`: `double` expects a natural number and is handed a function. You want `double (double 3)`, which is 12.',
          lean: `def double (n : ℕ) : ℕ := 2 * n

#eval double (double 3)  -- 12
#guard double (double 3) = 12
-- double expects a number, not a function:
#check_failure double double 3`,
        },
        {
          id: 'u2l1-10',
          type: 'blank',
          prompt: 'Complete the definition of the perimeter of a `w` by `h` rectangle.',
          code: `def perim (w h : ℕ) ___ ℕ ___
  2 * w + 2 * h`,
          bank: [':', ':=', '=', '→', ','],
          answer: [':', ':='],
          explain: 'A single colon announces the type of the result; `:=` (read "is defined as") introduces the body. A plain `=` would make a statement, not a definition, and Lean rejects it here.',
          lean: `def perim (w h : ℕ) : ℕ :=
  2 * w + 2 * h

#eval perim 3 4  -- 14
#guard perim 3 4 = 14`,
        },
        {
          id: 'u2l1-11',
          type: 'type',
          prompt: 'What does the last line print?',
          code: `def double (n : ℕ) : ℕ := 2 * n
def area (w h : ℕ) : ℕ := w * h

#eval area (double 2) 3`,
          answer: '12',
          placeholder: 'a number',
          explain: 'The brackets make `double 2`, which is 4, the first argument, so this is `area 4 3 = 12`. An argument that is itself an application needs its own brackets.',
          lean: `def double (n : ℕ) : ℕ := 2 * n
def area (w h : ℕ) : ℕ := w * h

#eval area (double 2) 3  -- 12
#guard area (double 2) 3 = 12`,
        },
        {
          id: 'u2l1-12',
          type: 'order',
          prompt: 'Order the lines: define `double`, then `quad` using it, so that `#eval quad 3` prints 12.',
          lines: [
            'def double (n : ℕ) : ℕ :=',
            '  2 * n',
            'def quad (n : ℕ) : ℕ :=',
            '  double (double n)',
            '#eval quad 3',
          ],
          distractors: ['  double double n'],
          explain: 'Lean reads top to bottom, so `double` must be defined before `quad` uses it. Inside `quad`, `double (double n)` needs its brackets; `double double n` would hand `double` a function where it expects a number.',
          lean: `def double (n : ℕ) : ℕ :=
  2 * n
def quad (n : ℕ) : ℕ :=
  double (double n)
#eval quad 3  -- 12
#guard quad 3 = 12`,
        },
      ],
    },
    // ------------------------------------------------------------------
    {
      id: 'u2l2',
      title: 'Function types and fun',
      items: [
        {
          id: 'u2l2-01',
          type: 'learn',
          title: 'Functions have types',
          text: 'A function from ℕ to ℕ has type `ℕ → ℕ`, read "ℕ to ℕ". So `double : ℕ → ℕ`, just as `3 : ℕ`: functions are values like any other, and can even be the input of another function.\n\nYou can also write a function without naming it: `fun x => 3 * x` is the function x ↦ 3x. Lean accepts `↦` in place of `=>`.',
          code: `#check (double : ℕ → ℕ)

#eval (fun x : ℕ => x * x) 5  -- 25

def triple : ℕ → ℕ :=
  fun x ↦ 3 * x`,
          lean: `def double (n : ℕ) : ℕ := 2 * n

#check (double : ℕ → ℕ)

#eval (fun x : ℕ => x * x) 5  -- 25

def triple : ℕ → ℕ :=
  fun x ↦ 3 * x

#eval triple 4  -- 12`,
        },
        {
          id: 'u2l2-02',
          type: 'choice',
          prompt: 'What is the type of `fun x : ℕ => x + 1`?',
          options: ['`ℕ → ℕ`', '`ℕ`', '`Prop`', '`x + 1`'],
          answer: 0,
          explain: 'It takes a natural number and returns one, so its type is `ℕ → ℕ`. It is not a number itself: only applying it, as in `(fun x : ℕ => x + 1) 2`, gives the `ℕ` value 3.',
          lean: `#check ((fun x : ℕ => x + 1) : ℕ → ℕ)

#eval (fun x : ℕ => x + 1) 2  -- 3
#guard (fun x : ℕ => x + 1) 2 = 3`,
        },
        {
          id: 'u2l2-03',
          type: 'type',
          prompt: 'What does this print?',
          code: '#eval (fun x : ℕ => x * x + 1) 3',
          answer: '10',
          placeholder: 'a number',
          explain: 'Applying a `fun` substitutes the argument for the variable: `3 * 3 + 1 = 10`. This substitution step is called beta reduction.',
          lean: `#eval (fun x : ℕ => x * x + 1) 3  -- 10
#guard (fun x : ℕ => x * x + 1) 3 = 10`,
        },
        {
          id: 'u2l2-04',
          type: 'blank',
          prompt: 'Define the squaring function using `fun`.',
          code: `def square : ℕ → ℕ :=
  ___ x ___ x * x`,
          bank: ['fun', '=>', ',', '→', ':='],
          answer: ['fun', '=>'],
          explain: 'Lean 4 writes `fun x => body` (or `fun x ↦ body`). The Lean 3 comma, `fun x, body`, no longer parses, and `→` builds types, not functions.',
          lean: `def square : ℕ → ℕ :=
  fun x => x * x

#eval square 7  -- 49
#guard square 7 = 49`,
        },
        {
          id: 'u2l2-05',
          type: 'learn',
          title: 'One argument at a time',
          text: '`area` has type `ℕ → ℕ → ℕ`. The arrow associates to the right, so this is `ℕ → (ℕ → ℕ)`: feed `area` one number and you get back a function waiting for the other. This is called currying.\n\nSo `area 3` makes sense on its own: it is the function h ↦ 3h. And `area 3 4` is just `(area 3) 4`. A `fun` takes several arguments the same way: `fun w h => w * h` is `area` again.',
          code: `def area (w h : ℕ) : ℕ := w * h

#check area 3     -- area 3 : ℕ → ℕ
#eval (area 3) 4  -- 12`,
          lean: `def area (w h : ℕ) : ℕ := w * h

#check area 3     -- area 3 : ℕ → ℕ
#eval (area 3) 4  -- 12
#guard (area 3) 4 = 12
example : area = fun (w h : ℕ) => w * h :=
  rfl`,
        },
        {
          id: 'u2l2-06',
          type: 'choice',
          prompt: 'Which type is the same as `ℕ → ℕ → ℕ`?',
          options: ['`ℕ → (ℕ → ℕ)`', '`(ℕ → ℕ) → ℕ`', '`(ℕ → ℕ) → (ℕ → ℕ)`'],
          answer: 0,
          explain: '`→` associates to the right, so unbracketed arrows group from the right: a function that returns a function. `(ℕ → ℕ) → ℕ` is different: it takes a function as its input.',
          lean: `def area (w h : ℕ) : ℕ := w * h

#check (area : ℕ → (ℕ → ℕ))
-- a function of a function is something else:
#check_failure (area : (ℕ → ℕ) → ℕ)`,
        },
        {
          id: 'u2l2-07',
          type: 'match',
          prompt: 'With `def area (w h : ℕ) : ℕ := w * h`, match each expression to its type.',
          pairs: [
            ['`area`', '`ℕ → ℕ → ℕ`'],
            ['`area 3`', '`ℕ → ℕ`'],
            ['`area 3 4`', '`ℕ`'],
            ['`area 3 4 = 12`', '`Prop`'],
          ],
          explain: 'Each argument you supply removes one arrow. With all of them supplied you have a number, and an equation between numbers is a statement, of type `Prop`.',
          lean: `def area (w h : ℕ) : ℕ := w * h

#check (area : ℕ → ℕ → ℕ)
#check (area 3 : ℕ → ℕ)
#check (area 3 4 : ℕ)
#check (area 3 4 = 12 : Prop)`,
        },
        {
          id: 'u2l2-08',
          type: 'type',
          prompt: 'What is the type of `vol 2`?',
          code: `def vol (a b c : ℕ) : ℕ :=
  a * b * c`,
          answer: 'ℕ → ℕ → ℕ',
          accept: ['Nat → Nat → Nat', 'ℕ → (ℕ → ℕ)', 'Nat → (Nat → Nat)', '(ℕ → ℕ → ℕ)', '(Nat → Nat → Nat)'],
          placeholder: 'a type',
          explain: '`vol` has type `ℕ → ℕ → ℕ → ℕ`, and supplying one argument uses up the first arrow, leaving a function of the other two. This is partial application, and it needs no special syntax.',
          lean: `def vol (a b c : ℕ) : ℕ :=
  a * b * c

#check (vol 2 : ℕ → ℕ → ℕ)
#eval vol 2 3 4  -- 24
#guard vol 2 3 4 = 24`,
        },
        {
          id: 'u2l2-09',
          type: 'learn',
          title: 'The dot and the circle',
          text: '`(· + 1)` is shorthand for `fun x => x + 1`: the centred dot `·` marks the slot where the argument goes, and the brackets are part of the notation.\n\nComposition is `∘`, typed `\\circ`. As in maths, `(f ∘ g) x = f (g x)`: the right-hand function acts first.',
          code: `def inc : ℕ → ℕ := (· + 1)

#eval inc 4             -- 5
#eval (double ∘ inc) 4  -- 10
#eval (inc ∘ double) 4  -- 9`,
          lean: `def double (n : ℕ) : ℕ := 2 * n
def inc : ℕ → ℕ := (· + 1)

#eval inc 4             -- 5
#eval (double ∘ inc) 4  -- 10
#eval (inc ∘ double) 4  -- 9
#guard (double ∘ inc) 4 = 10
#guard (inc ∘ double) 4 = 9`,
        },
        {
          id: 'u2l2-10',
          type: 'choice',
          prompt: 'What does the last line print?',
          code: `def double (n : ℕ) : ℕ := 2 * n
def inc : ℕ → ℕ := (· + 1)

#eval (inc ∘ double) 5`,
          options: ['`11`', '`12`', '`10`', '`6`'],
          answer: 0,
          explain: '`(inc ∘ double) 5 = inc (double 5) = inc 10 = 11`. The function nearest the argument acts first; applying them left to right would give 12.',
          lean: `def double (n : ℕ) : ℕ := 2 * n
def inc : ℕ → ℕ := (· + 1)

#eval (inc ∘ double) 5  -- 11
#guard (inc ∘ double) 5 = 11
#guard (double ∘ inc) 5 = 12`,
        },
        {
          id: 'u2l2-11',
          type: 'blank',
          prompt: 'Fill the gaps so that `addTen 5 = 15` and `quad 3 = 12`.',
          code: `def addTen : ℕ → ℕ := (___ + 10)
def quad : ℕ → ℕ := double ___ double`,
          bank: ['·', '∘', 'x', '→', 'fun'],
          answer: ['·', '∘'],
          explain: '`(· + 10)` is `fun x => x + 10`, with `·` marking the argument; a bare `x` would be an unknown name. `double ∘ double` is the composite x ↦ double (double x) = 4x.',
          lean: `def double (n : ℕ) : ℕ := 2 * n
def addTen : ℕ → ℕ := (· + 10)
def quad : ℕ → ℕ := double ∘ double

#eval addTen 5  -- 15
#eval quad 3    -- 12
#guard addTen 5 = 15
#guard quad 3 = 12`,
        },
        {
          id: 'u2l2-12',
          type: 'order',
          prompt: 'A function can take a function as input. Order the lines so that the last one prints 12.',
          given: 'def double (n : ℕ) : ℕ := 2 * n',
          lines: [
            'def twice (f : ℕ → ℕ) (x : ℕ) : ℕ :=',
            '  f (f x)',
            '#eval twice double 3',
          ],
          distractors: ['  f f x', '#eval twice 3 double'],
          explain: '`twice f x` applies `f` two times, so `twice double 3 = double (double 3) = 12`. Arguments come in the order of the header, function first, and `f (f x)` needs its brackets.',
          lean: `def double (n : ℕ) : ℕ := 2 * n
def twice (f : ℕ → ℕ) (x : ℕ) : ℕ :=
  f (f x)
#eval twice double 3  -- 12
#guard twice double 3 = 12`,
        },
        {
          id: 'u2l2-13',
          type: 'type',
          prompt: 'What is the type of `twice`?',
          code: `def twice (f : ℕ → ℕ) (x : ℕ) : ℕ :=
  f (f x)`,
          answer: '(ℕ → ℕ) → ℕ → ℕ',
          accept: ['(ℕ → ℕ) → (ℕ → ℕ)', '(Nat → Nat) → Nat → Nat', '(Nat → Nat) → (Nat → Nat)'],
          placeholder: 'a type',
          explain: 'The first argument is a function, so its type `ℕ → ℕ` needs brackets: `ℕ → ℕ → ℕ → ℕ` would take three numbers. Read as `(ℕ → ℕ) → (ℕ → ℕ)`, `twice` turns a function into a function.',
          lean: `def twice (f : ℕ → ℕ) (x : ℕ) : ℕ :=
  f (f x)

#check (twice : (ℕ → ℕ) → ℕ → ℕ)
#check (twice : (ℕ → ℕ) → (ℕ → ℕ))`,
        },
      ],
    },
    // ------------------------------------------------------------------
    {
      id: 'u2l3',
      title: 'Recursion and lists',
      items: [
        {
          id: 'u2l3-01',
          type: 'learn',
          title: 'Definition by cases',
          text: 'To define a function case by case, put its type after the colon and give one line per case, each starting with `|`. Every natural number is either `0` or `n + 1` for some `n`, so these two cases cover ℕ.\n\nThe second case calls `fact` again, on the smaller number `n`. That is recursion, and Lean checks that it terminates.\n\n`fact 5 = 120` is a `Prop`, but an equation between natural numbers can be settled by computing, so `#eval` prints `true` or `false`, just as it would for `==`.',
          code: `def fact : ℕ → ℕ
  | 0 => 1
  | n + 1 => (n + 1) * fact n

#eval fact 5          -- 120
#eval fact 5 = 120    -- true`,
          lean: `def fact : ℕ → ℕ
  | 0 => 1
  | n + 1 => (n + 1) * fact n

#eval fact 5          -- 120
#eval fact 5 = 120    -- true
#guard fact 5 = 120`,
        },
        {
          id: 'u2l3-02',
          type: 'choice',
          prompt: 'Following the definition, what does `fact 3` unfold to?',
          code: `def fact : ℕ → ℕ
  | 0 => 1
  | n + 1 => (n + 1) * fact n`,
          options: ['`3 * (2 * (1 * 1))`', '`3 * 2 * 1 * 0`', '`3 + 2 + 1 + 1`', '`3 * fact 3`'],
          answer: 0,
          explain: 'Each step uses the `n + 1` case on a smaller number until `fact 0` reaches the base case `1`. The base case matters: had it been `0`, every factorial would collapse to 0.',
          lean: `def fact : ℕ → ℕ
  | 0 => 1
  | n + 1 => (n + 1) * fact n

#eval fact 3  -- 6
#guard fact 3 = 3 * (2 * (1 * 1))`,
        },
        {
          id: 'u2l3-03',
          type: 'blank',
          prompt: 'Complete `pow2` so that `pow2 n` is 2ⁿ, and `#eval pow2 10` prints 1024.',
          code: `def pow2 : ℕ → ℕ
  | 0 => ___
  | n + 1 => 2 * ___ n`,
          bank: ['1', 'pow2', '0', '2', 'n'],
          answer: ['1', 'pow2'],
          explain: 'The base case is 2⁰ = 1, and 2ⁿ⁺¹ = 2 · 2ⁿ, so the step doubles the value at `n`. Starting from 0 or 2 gives a different function, which Lean happily accepts: it checks types, not intentions.',
          lean: `def pow2 : ℕ → ℕ
  | 0 => 1
  | n + 1 => 2 * pow2 n

#eval pow2 10  -- 1024
#guard pow2 10 = 1024`,
        },
        {
          id: 'u2l3-04',
          type: 'type',
          prompt: 'What does `#eval oddSum 4` print?',
          code: `def oddSum : ℕ → ℕ
  | 0 => 0
  | n + 1 => oddSum n + (2 * n + 1)`,
          answer: '16',
          placeholder: 'a number',
          explain: '`oddSum n` adds the first `n` odd numbers: 1 + 3 + 5 + 7 = 16. It is always n², which you will be able to prove by induction in Unit 7.',
          lean: `def oddSum : ℕ → ℕ
  | 0 => 0
  | n + 1 => oddSum n + (2 * n + 1)

#eval oddSum 4  -- 16
#guard oddSum 4 = 16`,
        },
        {
          id: 'u2l3-05',
          type: 'order',
          prompt: 'Assemble the factorial so that the last line prints 24.',
          lines: [
            'def fact : ℕ → ℕ',
            '  | 0 => 1',
            '  | n + 1 => (n + 1) * fact n',
            '#eval fact 4',
          ],
          alt: [[
            'def fact : ℕ → ℕ',
            '  | n + 1 => (n + 1) * fact n',
            '  | 0 => 1',
            '#eval fact 4',
          ]],
          distractors: ['  | 0 => 0', '  | n + 1 => (n + 1) * fact (n + 1)'],
          explain: 'The two cases may come in either order, since `0` and `n + 1` never overlap. The base case must be 1, and calling `fact (n + 1)` inside the `n + 1` case never gets smaller, so Lean would reject it.',
          lean: `def fact : ℕ → ℕ
  | 0 => 1
  | n + 1 => (n + 1) * fact n
#eval fact 4  -- 24
#guard fact 4 = 24`,
        },
        {
          id: 'u2l3-06',
          type: 'learn',
          title: 'if … then … else',
          text: 'To choose by a condition, use `if … then … else`. The condition can be any statement Lean can decide by computing, such as `x < 0` or `n % 2 = 0`. Both branches must have the same type, and the `else` is compulsory: a function must return something in every case.\n\nWatch the minus sign. `myAbs -5` is read as the subtraction `myAbs - 5`; a negative argument needs brackets.',
          code: `def myAbs (x : ℤ) : ℤ :=
  if x < 0 then -x else x

#eval myAbs (-5)   -- 5
#eval myAbs 7      -- 7`,
          lean: `def myAbs (x : ℤ) : ℤ :=
  if x < 0 then -x else x

#eval myAbs (-5)   -- 5
#eval myAbs 7      -- 7
#guard myAbs (-5) = 5
#guard myAbs 7 = 7`,
        },
        {
          id: 'u2l3-07',
          type: 'choice',
          prompt: 'Which line prints `5`?',
          code: `def myAbs (x : ℤ) : ℤ :=
  if x < 0 then -x else x`,
          options: ['`#eval myAbs (-5)`', '`#eval myAbs -5`', '`#eval -myAbs 5`', '`#eval myAbs 5 - 10`'],
          answer: 0,
          explain: 'Application binds tighter than minus: `myAbs -5` is `myAbs - 5`, which is not a number, and `-myAbs 5` is `-(myAbs 5) = -5`. Brackets make `-5` the argument.',
          lean: `def myAbs (x : ℤ) : ℤ :=
  if x < 0 then -x else x

#eval myAbs (-5)  -- 5
#guard myAbs (-5) = 5
#guard -myAbs 5 = -5
#guard myAbs 5 - 10 = -5`,
        },
        {
          id: 'u2l3-08',
          type: 'type',
          prompt: '`n % 2` is the remainder when `n` is divided by 2. What does `#eval collatz 7` print?',
          code: `def collatz (n : ℕ) : ℕ :=
  if n % 2 = 0 then n / 2
  else 3 * n + 1`,
          answer: '22',
          placeholder: 'a number',
          explain: '`7 % 2` is 1, so the condition is false and the `else` branch runs: `3 * 7 + 1 = 22`. For an even input such as 6 the `then` branch gives `6 / 2 = 3`.',
          lean: `def collatz (n : ℕ) : ℕ :=
  if n % 2 = 0 then n / 2
  else 3 * n + 1

#eval collatz 7  -- 22
#eval collatz 6  -- 3
#guard collatz 7 = 22
#guard collatz 6 = 3`,
        },
        {
          id: 'u2l3-09',
          type: 'learn',
          title: 'Lists',
          text: 'A list is written `[1, 2, 3]`. All entries share one type, so this one is a `List ℕ`; order and repetitions matter.\n\nFunctions about lists are reached with a dot: `l.length` is the number of entries, and `l.map f` applies `f` to every entry.',
          code: `#eval [1, 2, 3].length     -- 3
#eval [1, 2].map double    -- [2, 4]
#eval [1, 2].map (· + 5)   -- [6, 7]`,
          lean: `def double (n : ℕ) : ℕ := 2 * n

#eval [1, 2, 3].length     -- 3
#eval [1, 2].map double    -- [2, 4]
#eval [1, 2].map (· + 5)   -- [6, 7]
#guard [1, 2, 3].length = 3
#guard [1, 2].map double = [2, 4]
#guard [1, 2].map (· + 5) = [6, 7]`,
        },
        {
          id: 'u2l3-10',
          type: 'choice',
          prompt: 'What does `#eval [3, 1, 4, 1, 5].length` print?',
          options: ['`5`', '`4`', '`14`', '`[3, 1, 4, 1, 5]`'],
          answer: 0,
          explain: '`length` counts entries, repeats included, so both 1s count. Unlike a set, a list remembers order and multiplicity.',
          lean: `#eval [3, 1, 4, 1, 5].length  -- 5
#guard [3, 1, 4, 1, 5].length = 5`,
        },
        {
          id: 'u2l3-11',
          type: 'match',
          prompt: 'Match each expression to its value (`fact`, `collatz` and `myAbs` as in this lesson).',
          pairs: [
            ['`[5, 7].length`', '`2`'],
            ['`[5, 7].map (· + 1)`', '`[6, 8]`'],
            ['`fact 4`', '`24`'],
            ['`collatz 6`', '`3`'],
            ['`myAbs (-4)`', '`4`'],
          ],
          explain: '`length` counts entries and `map` transforms each one, keeping the order. `fact 4` recurses down to its base case, `collatz 6` takes the even branch, and the brackets hand `-4` to `myAbs`.',
          lean: `def fact : ℕ → ℕ
  | 0 => 1
  | n + 1 => (n + 1) * fact n
def collatz (n : ℕ) : ℕ :=
  if n % 2 = 0 then n / 2
  else 3 * n + 1
def myAbs (x : ℤ) : ℤ :=
  if x < 0 then -x else x

#guard [5, 7].length = 2
#guard [5, 7].map (· + 1) = [6, 8]
#guard fact 4 = 24
#guard collatz 6 = 3
#guard myAbs (-4) = 4`,
        },
        {
          id: 'u2l3-12',
          type: 'blank',
          prompt: 'Complete the line so that it prints `[2, 4, 6]`. Here `double n` is 2n, `pow2 n` is 2ⁿ and `fact n` is n!.',
          code: '#eval [1, 2, 3].___ ___',
          bank: ['map', 'double', 'length', 'pow2', 'fact'],
          answer: ['map', 'double'],
          explain: '`map double` doubles each entry. `map pow2` would give `[2, 4, 8]`, `map fact` gives `[1, 2, 6]`, and `length` returns a single number rather than a list.',
          lean: `def double (n : ℕ) : ℕ := 2 * n
def pow2 : ℕ → ℕ
  | 0 => 1
  | n + 1 => 2 * pow2 n
def fact : ℕ → ℕ
  | 0 => 1
  | n + 1 => (n + 1) * fact n

#eval [1, 2, 3].map double  -- [2, 4, 6]
#guard [1, 2, 3].map double = [2, 4, 6]
#guard [1, 2, 3].map pow2 = [2, 4, 8]
#guard [1, 2, 3].map fact = [1, 2, 6]`,
        },
        {
          id: 'u2l3-13',
          type: 'type',
          prompt: 'What does this print?',
          code: '#eval [1, 2, 3].map (fun x => x * x)',
          answer: '[1, 4, 9]',
          placeholder: 'a list',
          explain: '`map` applies the function to each entry and keeps the order: [1², 2², 3²]. The result is again a list, of the same length.',
          lean: `#eval [1, 2, 3].map (fun x => x * x)  -- [1, 4, 9]
#guard [1, 2, 3].map (fun x => x * x) = [1, 4, 9]`,
        },
      ],
    },
  ],
});
