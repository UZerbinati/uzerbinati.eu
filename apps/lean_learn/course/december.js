/* The December calendar: from 1 to 31 December the app turns snowy
   and the Learn tab gets a calendar with one door a day. Behind each door is the
   number of the day: a fact about it and a few lines of Lean that check it.

   Secular on purpose, so every student can enjoy it: snow, frost and numbers,
   counting down to the end of the year. No Christmas imagery or vocabulary.

   Each door: { n, title, text, code, lean? }. `text` uses the course markup
   (`code`, **bold**); `code` is shown and opens in the real Lean; `lean`, when
   present, is what tools/build-check.mjs compiles instead (the same code with
   #guard lines pinning the #eval output that `code` quotes in a comment).
   tools/validate.mjs checks the shape, and app.js shows nothing if this file
   is missing. */
window.LeanDecember = {
  doors: [
    {
      n: 1,
      title: '1 + 1 = 2',
      text: 'Whitehead and Russell reach 1 + 1 = 2 several hundred pages into Principia Mathematica. In Lean both sides compute to the same natural number, so `rfl` (reflexivity) is the whole proof.',
      code: 'example : 1 + 1 = 2 := rfl',
    },
    {
      n: 2,
      title: '√2 is irrational',
      text: 'Probably the oldest proof that a number is not a fraction: if √2 = p/q in lowest terms, then p and q are both even. In Mathlib, `Irrational x` says that x is not the image of any rational under the cast from ℚ to ℝ.',
      code: `example : Irrational √2 :=
  irrational_sqrt_two`,
    },
    {
      n: 3,
      title: 'π > 3',
      text: 'Mathlib defines π as twice the zero of `Real.cos` between 1 and 2, so every digit of π is a theorem to be proved. `Real.pi_gt_three` is the classic bound, and `Real.pi_gt_d2` gives 3.14 < π.',
      code: `example : 3 < Real.pi :=
  Real.pi_gt_three
example : 3.14 < Real.pi :=
  Real.pi_gt_d2`,
    },
    {
      n: 4,
      title: 'Four squares',
      text: 'Lagrange (1770): every natural number is a sum of four squares, such as 7 = 2² + 1² + 1² + 1². Mathlib calls it `Nat.sum_four_squares`. Door 7 shows why three squares are not enough.',
      code: `example (n : ℕ) : ∃ a b c d : ℕ,
    a^2 + b^2 + c^2 + d^2 = n :=
  Nat.sum_four_squares n`,
    },
    {
      n: 5,
      title: 'A Fibonacci fixed point',
      text: 'Mathlib starts with `Nat.fib 0 = 0` and `Nat.fib 1 = 1`, so the sequence runs 0, 1, 1, 2, 3, 5, 8, … Apart from 0 and 1, the only n with fib n = n is 5: from n = 6 on, fib n > n.',
      code: `#eval (List.range 8).map Nat.fib
-- [0, 1, 1, 2, 3, 5, 8, 13]
example : Nat.fib 5 = 5 := rfl`,
      lean: `#guard (List.range 8).map Nat.fib
  = [0, 1, 1, 2, 3, 5, 8, 13]
example : Nat.fib 5 = 5 := rfl`,
    },
    {
      n: 6,
      title: 'π²/6',
      text: 'Euler (1734): 1 + 1/4 + 1/9 + 1/16 + … = π²/6. Mathlib sums from n = 0, which is harmless: 1/0 = 0 is Lean’s junk value, so the extra term adds nothing.',
      code: `example :
    HasSum (fun n : ℕ ↦ 1 / (n:ℝ)^2)
      (Real.pi ^ 2 / 6) :=
  hasSum_zeta_two`,
    },
    {
      n: 7,
      title: 'Not three squares',
      text: 'The four squares of door 4 are all needed: 7 is not a sum of three. Squares from 3² = 9 on are too big, so `decide` can try every case. Legendre and Gauss: n is a sum of three squares exactly when it is not of the form 4ᵃ(8b + 7).',
      code: `example : ∀ a < 3, ∀ b < 3, ∀ c < 3,
    a^2 + b^2 + c^2 ≠ 7 := by
  decide`,
    },
    {
      n: 8,
      title: '8 and 9',
      text: '8 = 2³ and 9 = 3² are consecutive perfect powers. Catalan conjectured in 1844 that they are the only such pair, and Mihăilescu proved it in 2002. Checking this one instance is the easy part.',
      code: 'example : 3^2 - 2^3 = 1 := by norm_num',
    },
    {
      n: 9,
      title: '0.999… = 1',
      text: '0.999… means 9/10 + 9/100 + …, a geometric series with ratio 1/10, so it sums to (9/10)/(1 − 1/10) = 1. In Mathlib, `tsum_geometric_of_lt_one` says ∑ rᵏ = (1 − r)⁻¹ when 0 ≤ r < 1.',
      code: `example : ∑' k : ℕ,
    9/10 * (1/10 : ℝ)^k = 1 := by
  rw [tsum_mul_left,
    tsum_geometric_of_lt_one
      (by norm_num) (by norm_num)]
  norm_num`,
    },
    {
      n: 10,
      title: 'Gauss’s sum',
      text: 'The young Gauss is said to have added 1 to 100 in seconds by pairing 1 + 100, 2 + 99, … Mathlib sums over `Finset.range n`, that is 0 to n − 1; `Finset.sum_range_id_mul_two` doubles the sum to avoid dividing in ℕ.',
      code: `example (n : ℕ) :
    (∑ i ∈ Finset.range n, i) * 2
      = n * (n - 1) :=
  Finset.sum_range_id_mul_two n
#eval ∑ i ∈ Finset.range 101, i
-- 5050`,
      lean: `example (n : ℕ) :
    (∑ i ∈ Finset.range n, i) * 2
      = n * (n - 1) :=
  Finset.sum_range_id_mul_two n
#guard ∑ i ∈ Finset.range 101, i = 5050`,
    },
    {
      n: 11,
      title: 'Squares of ones',
      text: '11² = 121, 111² = 12321, and so on: up to nine ones, the square counts up and back down. With ten ones the carries spoil the pattern. Lean’s natural numbers have no size limit, so `#eval` computes this exactly.',
      code: `#eval 111111111 ^ 2
-- 12345678987654321`,
      lean: '#guard 111111111 ^ 2 = 12345678987654321',
    },
    {
      n: 12,
      title: 'A snowflake’s symmetries',
      text: 'An ideal snowflake has 6 rotations and 6 reflections: 12 symmetries, forming the dihedral group of order 12. In Mathlib that group is `DihedralGroup 6`, and `DihedralGroup.nat_card` counts its elements.',
      code: `example : Nat.card (DihedralGroup 6)
    = 12 := by
  rw [DihedralGroup.nat_card]`,
    },
    {
      n: 13,
      title: 'Wilson’s theorem',
      text: 'For a prime p, (p − 1)! ≡ −1 (mod p), and no composite number does this. Ibn al-Haytham knew it around the year 1000; Lagrange proved it in 1771. For 13: 12! + 1 = 479001601 = 13 · 36846277. Mathlib states it in `ZMod p` as `ZMod.wilsons_lemma`.',
      code: `example : 13 ∣ Nat.factorial 12 + 1 :=
  by decide`,
    },
    {
      n: 14,
      title: 'Kuratowski’s 14',
      text: 'Start from one subset of ℝ and take closures and complements, again and again: you get at most 14 different sets, and some subsets reach 14. It stays finite because taking the closure twice changes nothing, and neither does taking the closure of the interior twice.',
      code: `example (s : Set ℝ) :
    closure (closure s) = closure s :=
  closure_closure`,
    },
    {
      n: 15,
      title: '2⁴ − 1 is not prime',
      text: '15 = 3 · 5. If 2ⁿ − 1 is prime then n is prime, since 2ᵃ − 1 divides 2ᵃᵇ − 1; in Mathlib that is `Nat.Prime.of_mersenne`. The converse fails: 2¹¹ − 1 = 2047 = 23 · 89. Door 31 has a prime one.',
      code: `example : ¬ Nat.Prime (2^4 - 1) := by
  norm_num`,
    },
    {
      n: 16,
      title: '2⁴ = 4²',
      text: '16 = 2⁴ = 4². That is the only way two different positive integers can satisfy aᵇ = bᵃ, a fact known since the eighteenth century. Over the positive reals, the solutions with a ≠ b lie on one curve, which crosses the line a = b at (e, e).',
      code: 'example : 2^4 = 4^2 := by norm_num',
    },
    {
      n: 17,
      title: 'Gauss’s 17-gon',
      text: '17 = 2^(2²) + 1 is a Fermat prime, so a regular 17-gon can be drawn with ruler and compass, as Gauss found in 1796, aged 18. Fermat guessed that every 2^(2ⁿ) + 1 is prime; Euler found the factor 641 of 2^(2⁵) + 1.',
      code: `example : Nat.Prime (2^2^2 + 1) := by
  norm_num
example : 641 ∣ 2^2^5 + 1 := by
  norm_num`,
    },
    {
      n: 18,
      title: 'Twice its digit sum',
      text: '18 = 2 · (1 + 8), and apart from 0 no other number is twice the sum of its digits. A number with d ≥ 4 digits is at least 10ᵈ⁻¹, far more than 18d, so checking below 1000 settles it.',
      code: `#eval (List.range 1000).filter
  fun n ↦ n = 2 * (Nat.digits 10 n).sum
-- [0, 18]`,
      lean: `#guard (List.range 1000).filter
  (fun n ↦ n = 2 * (Nat.digits 10 n).sum)
  = [0, 18]`,
    },
    {
      n: 19,
      title: 'Nineteen fourth powers',
      text: 'Every natural number is a sum of at most 19 fourth powers: Waring’s problem for fourth powers, settled in 1986 by Balasubramanian, Deshouillers and Dress. 79 needs all 19, because 3⁴ = 81 is already too big: 79 = 4 · 2⁴ + 15 · 1⁴.',
      code: `example : 79 = 4 * 2^4 + 15 * 1^4 := by
  norm_num`,
    },
    {
      n: 20,
      title: 'Twenty routes',
      text: 'Crossing a 3 × 3 grid of city blocks by a shortest route takes 6 steps, 3 of them east. Choose which 3: C(6, 3) = 20 routes. These numbers fill Pascal’s triangle, known in Iran as Khayyam’s and in China as Yang Hui’s. Lean can unfold `Nat.choose`, so `rfl` checks it.',
      code: 'example : Nat.choose 6 3 = 20 := rfl',
    },
    {
      n: 21,
      title: 'Binet’s formula',
      text: 'Fibonacci numbers from powers: fib n = (φⁿ − ψⁿ)/√5, with φ = (1 + √5)/2 and ψ = (1 − √5)/2. Since |ψ| < 1, fib n is the integer nearest φⁿ/√5: for n = 8, 21.009… rounds to 21.',
      code: `open goldenRatio in
example (n : ℕ) : (Nat.fib n : ℝ) =
    (φ ^ n - ψ ^ n) / √5 :=
  Real.coe_fib_eq n`,
    },
    {
      n: 22,
      title: '22/7',
      text: 'Archimedes trapped π between 223/71 and 22/7 with polygons of 96 sides; in fifth-century China, Zu Chongzhi found 355/113, right to six decimal places. Mathlib’s `Real.pi_lt_d4` says π < 3.1416, and `linarith` turns that into π < 22/7 = 3.142857…',
      code: `example : Real.pi < 22 / 7 := by
  linarith [Real.pi_lt_d4]`,
    },
    {
      n: 23,
      title: 'The birthday problem',
      text: 'With 23 people in a room, the chance that two share a birthday is just over 1/2 (about 0.507, ignoring 29 February). All birthdays differ with probability ∏ (365 − i)/365 over i < 23; `norm_num` checks it in exact fractions.',
      code: `example : (1 : ℚ) / 2 < 1 -
    ∏ i ∈ Finset.range 23,
      (365 - i : ℚ) / 365 := by
  norm_num [Finset.prod_range_succ]`,
    },
    {
      n: 24,
      title: 'The cannonball problem',
      text: '1² + 2² + … + 24² = 4900 = 70²: a square pyramid of 4900 cannonballs can be laid out flat as a square. Lucas asked in 1875 whether 24 is the only such n > 1, and Watson proved it in 1918.',
      code: `example : ∑ i ∈ Finset.range 25, i^2
    = 70^2 := by
  decide`,
    },
    {
      n: 25,
      title: '3² + 4² = 5²',
      text: 'Squares have infinitely many solutions of a² + b² = c². Higher powers have none in positive integers: Fermat’s Last Theorem. Sophie Germain made the first general progress, around 1820; Wiles, with Taylor’s help, finished it in 1994. Mathlib has the cases n = 3 and n = 4, and Kevin Buzzard’s project is formalising the rest.',
      code: `example : 3^2 + 4^2 = 5^2 := by
  norm_num
example : FermatLastTheoremFor 4 :=
  fermatLastTheoremFour`,
    },
    {
      n: 26,
      title: 'Between square and cube',
      text: '25 = 5² and 27 = 3³, so 26 sits between a square and a cube. Fermat challenged other mathematicians to show it is the only such number: y² + 2 = x³ has no other solution in positive integers.',
      code: `example : 26 = 5^2 + 1 ∧
    26 = 3^3 - 1 := by
  norm_num`,
    },
    {
      n: 27,
      title: 'Collatz from 27',
      text: 'Halve n if it is even, otherwise take 3n + 1. From 27 it takes 111 steps to reach 1, climbing to 9232 on the way. Whether every start n ≥ 1 reaches 1 is the Collatz conjecture, still open. In Lean, `f^[k]` is f applied k times.',
      code: `def collatz (n : ℕ) : ℕ :=
  if 2 ∣ n then n / 2 else 3 * n + 1
#eval (List.range 200).find?
  fun k ↦ collatz^[k] 27 = 1
-- some 111`,
      lean: `def collatz (n : ℕ) : ℕ :=
  if 2 ∣ n then n / 2 else 3 * n + 1
#guard (List.range 200).find?
  (fun k ↦ collatz^[k] 27 = 1) = some 111
#guard ((List.range 112).map
  (collatz^[·] 27)).max? = some 9232`,
    },
    {
      n: 28,
      title: 'A perfect number',
      text: '28 = 1 + 2 + 4 + 7 + 14, the sum of its proper divisors. Euclid: if 2ᵖ − 1 is prime, then 2ᵖ⁻¹(2ᵖ − 1) is perfect (28 = 4 · 7). Euler: every even perfect number has this form. Nobody knows whether an odd one exists.',
      code: `example : Nat.Perfect 28 := by
  decide`,
    },
    {
      n: 29,
      title: 'Two squares',
      text: '29 = 2² + 5². Fermat’s two-squares theorem: an odd prime is a sum of two squares exactly when it leaves remainder 1 on division by 4. Mathlib’s `Nat.Prime.sq_add_sq` says such squares exist for every prime p with `p % 4 ≠ 3`.',
      code: `example : ∃ a b : ℕ, a^2 + b^2 = 29 :=
  ⟨2, 5, by norm_num⟩`,
    },
    {
      n: 30,
      title: 'Coprime means prime',
      text: 'Every number from 2 to 29 that shares no factor with 30 is prime. 30 is the largest number with this property: for every n > 30, some composite number below n is coprime to n.',
      code: `#eval (List.range 30).filter
  fun k ↦ Nat.Coprime 30 k
-- [1, 7, 11, 13, 17, 19, 23, 29]`,
      lean: `#guard (List.range 30).filter
  (fun k ↦ Nat.Coprime 30 k)
  = [1, 7, 11, 13, 17, 19, 23, 29]`,
    },
    {
      n: 31,
      title: 'A Mersenne prime',
      text: '31 = 2⁵ − 1 is a Mersenne prime. Most of the largest known primes have this form, certified by the Lucas–Lehmer test, which Mathlib proves correct and can run inside `norm_num`. That was the last door: see you next December.',
      code: `example : (mersenne 5).Prime :=
  lucas_lehmer_sufficiency 5
    (by norm_num) (by norm_num)`,
    },
  ],
};
