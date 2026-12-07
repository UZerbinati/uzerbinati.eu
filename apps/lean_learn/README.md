# Lean Learn

A phone-first, three-minutes-a-day course in Lean 4 and Mathlib, in the style of
a gamified language app and the look of uzerbinati.eu. Served at
<https://www.uzerbinati.eu/apps/lean_learn/>.

- **Installable**: open the link on a phone and *Add to Home Screen* (iOS: Share
  menu; Android/Chrome: *Install app*). It then opens full-screen and works
  offline (`sw.js`).
- **Progress on the device, accounts optional**: progress (XP, streak,
  completed lessons, which exercises you got wrong) lives in the browser's
  `localStorage`. A free account (*Me → Create account*: email and password,
  Firebase) keeps a merged copy online, so progress survives a lost phone and
  syncs between devices; with a teacher's class code it also shows up in that
  teacher's *Class* view. Without
  an account, *Me → Send summary* and *Copy backup / Restore* still work.
- **iPhone caveat**: an app added to the Home Screen gets its own, empty
  storage; it does not see what was done in Safari. With an account, signing
  in again in the Home Screen app brings everything back; without one, the app
  asks for *Copy backup* before installing and offers *Restore* on first launch.
  Safari may also clear a site's storage after about a week without a visit,
  so on iPhone it is best to install early and use the Home Screen app.
- **No build step, no dependencies**: Jekyll copies this folder verbatim
  (none of the files has front matter).

## Layout

| Path | What it is |
| --- | --- |
| `index.html` | App shell, PWA meta tags, script order |
| `app.css` | All styling; colour tokens at the top (light + dark) |
| `app.js` | The app: path, lesson runner, six exercise types, XP/streak, practice, reference, profile, account pages, class view |
| `sync.js` | Accounts and sync: the progress merge, and Firebase over REST (no SDK) |
| `course/course.js` | Tiny registry; each unit file calls `LeanCourse.unit({...})` |
| `course/u1.js` … `u10.js` | The course, one unit per file |
| `course/december.js` | The December calendar: 31 doors, each a number fact with Lean |
| `sw.js` | Offline cache (stale-while-revalidate) |
| `manifest.webmanifest`, `icons/` | Home-screen install |
| `tools/validate.mjs` | Schema/phone-fit checker for the course |
| `tools/build-check.mjs` | Collects every exercise's Lean snippet into one file to compile |
| `tools/firestore.rules` | Security rules for the accounts, to paste into the Firebase console |
| `tools/test-sync.mjs` | Property tests of the merge (`node tools/test-sync.mjs`) |

`README.md` and `tools/` are excluded from the Jekyll build in `_config.yml`.

## Gameplay

- Each unit has 3 lessons and a **unit review** (∎) that samples 10 exercises
  from the unit, weakest first; finishing it opens the next unit.
- 5 hearts per lesson; a wrong answer costs one and the exercise comes back at
  the end of the lesson. Practice sessions have unlimited hearts.
- XP: 10 per lesson (15 for a review), +5 for no mistakes. A daily goal (10–50
  XP) fills the ring in the top bar; any finished session extends the streak.
- **Practice** draws from finished lessons, weakest first, and keeps a
  *Fix your mistakes* queue.
- **Me → Unlock every lesson** (teacher mode) opens the whole path.
- With an account, progress syncs at launch, after every session and when
  the app comes back to the front; *Me* shows when it last synced.
- Every exercise has **Open in Lean ↗** (its snippet in live.lean-lang.org,
  with Mathlib) and **Report a problem** (an email to `REPORT_TO` in `app.js`).
- A lesson in progress survives a reload (or the phone evicting the page while
  Lean is open in another tab), and the phone's Back gesture asks before
  leaving a lesson instead of dropping it.
- Typed answers accept Lean's own backslash input (`\to`, `\and`, `\R`, …);
  the table is a subset of vscode-lean4's `abbreviations.json`.

## The December calendar

From 1 to 31 December (the device's local date) the app turns snowy, whatever
the weather outside:
snow drifts down behind the Learn path, the lesson circles get snow caps, and
an ice crystal appears by the name. The Learn tab gets a card, and the crystal
links from anywhere to **the December calendar** (`#/calendar`): 31 doors, one
opening each day, each with the number of the day, a fact about it and a few
lines of Lean (`course/december.js`, compiled by `tools/build-check.mjs` like
the course). Missed doors stay openable; a dot on the crystal means today's
door is still closed.

It is secular on purpose, so that no student feels left out: snow, frost and
numbers, counting down to the end of the year, with no Christmas imagery or
vocabulary. Opening doors earns no XP, so it never keeps a streak alive by
itself. Opened doors are remembered per browser (`leanlearn.december`), not
synced. **Me → December calendar** (shown only in December) turns it all off,
and reduced motion turns off the snow and the door animation.

To preview it at any time of year, add `?december=N` (N from 1 to 31) to the
address, e.g. `…/apps/lean_learn/?december=5`. A preview does not save the
doors it opens.

## Accounts and the class view

Accounts use the Firebase project `uzerbinati-e7503` (its API key and project
id are at the top of `sync.js`; they are meant to be public, the rules protect
the data). Each learner's progress is one Firestore document, `students/{uid}`
(with the class code in a field `cls`); each class is `classes/{code}`;
signing in, syncing and the class view are plain `fetch` calls to Firebase's
REST APIs, so the site still has no dependencies.

**One-time setup** (Firebase console, <https://console.firebase.google.com/>):

1. **Rules.** *Firestore Database → Rules*: replace everything with the
   contents of `tools/firestore.rules` and press *Publish*. Until then sign-in
   works but Me shows "Not synced. The server refused…". The rules let a
   learner read and write only their own document (three fields, at most
   200 kB; a real record is 20–60 kB) and let a teacher read them all;
   nothing else is open.
2. **Make yourself a teacher.** Create an account in the app, then *Me → Copy
   ID*. In *Firestore Database → Data*: *Start collection* `teachers`, document
   ID = that ID, one field (say `name`, string, your name), *Save*. Reopen the
   app: *Me* now has **Class progress**. Add co-teachers the same way.
3. **Make a class.** *Class progress → New class*, give it a name: it gets a
   six-character code (say `K7QM2X`) and an invite link
   (`…/apps/lean_learn/#/join/K7QM2X`). Students type the code when they create
   their account (or later under *Me → Join one*), or just open the link. The
   class page then shows each of them: lessons, streak, XP, accuracy, a summary
   per student, and the exercises the class gets wrong most. Make one class per
   group or year; each teacher sees only their own classes.
4. *(Optional)* *Authentication → Templates*: set the sender name and wording
   of the password-reset email (it comes from `noreply@uzerbinati-e7503.firebaseapp.com`,
   so students should check their spam folder).
5. *(Optional)* Restrict the browser API key to this site: Google Cloud console
   → *APIs & Services → Credentials* → the browser key → *Website
   restrictions*: `https://www.uzerbinati.eu/*`, **and**
   `https://uzerbinati-e7503.firebaseapp.com/*` (the password-reset link opens
   a Firebase page that uses the same key; without it "Forgot password?"
   breaks). Add `http://127.0.0.1:8765/*` to keep testing locally.
6. *(Before a big sign-up session)* Firebase allows about 100 new accounts per
   hour from one network address. For a lecture hall on one Wi-Fi, schedule a
   temporary increase under *Authentication → Settings*, or let some students
   use mobile data.

To remove a student: first delete (or disable) their user under
*Authentication → Users*, then their document under `students`. In that order
their devices cannot write the document back (each device checks with the
server before re-creating a missing record, and a deleted account fails that
check). Learners can delete their own account from *Me*.

Anyone can make an account on the public site (to sync their own progress),
but only people with one of your codes appear in your classes; the rules
accept a code only if that class exists. If someone shares the code too
widely, make a new class and pass the new code to your students. Each
student's *Me* tab and their entry in the class view show the same **Account
ID**, to check who is who.

**For students**: open the app (on iPhone, add it to the Home Screen first and
use it from there), tap **Me → Create account**, fill in name, email, a
password of at least 6 characters and the class code, and tap *Create
account*. On another device, *Me → Sign in* with the same email and password.

**What is stored**: the email (Firebase Authentication, never shown to the
teacher), the name the learner typed, and the progress record. No analytics.
The sign-up page says so.

**How sync works.** Progress is merged, never overwritten, so a phone and a
laptop (or Safari and the Home Screen app) can each be used offline:

- XP, XP per day and answer counts are kept per device (`ledger`); a device
  only adds to its own entry, so merging takes the larger value entry by
  entry and nothing is lost or counted twice;
- a lesson is done if it is done anywhere; for each exercise the most recent
  record wins; name and daily goal: the latest change wins;
- *Reset all progress* while signed in starts a new epoch, which replaces the
  account's progress on every device at its next sync;
- writes are compare-and-swap (Firestore preconditions), so two devices saving
  at once re-read and merge instead of overwriting each other;
- signing out with progress that has not reached the account yet asks first;
  if another account then signs in on that device, the unsent progress is set
  aside and merged back the next time its own account signs in there.

The merge is a join (commutative, associative, idempotent); `node
tools/test-sync.mjs` checks this on random data and simulates classes of
devices syncing in random orders.

## Checking the course

```sh
node tools/validate.mjs          # structure, widths, markup; exit 1 on error
node tools/validate.mjs u4       # one unit
node tools/build-check.mjs       # writes tools/Check.lean (git-ignored)
node tools/build-check.mjs out.lean u4   # one unit's snippets only
```

`tools/Check.lean` puts every exercise's `lean` snippet (the code that should
compile *if the marked answer is right*) into its own namespace after
`import Mathlib`. Compile it from inside any project that depends on Mathlib:

```sh
cd ~/some-mathlib-project
lake env lean ~/Maths/uzerbinati.eu/apps/lean_learn/tools/Check.lean
```

A clean run means every marked answer compiles against your Mathlib. An error
lands inside a namespace named after the faulty exercise, e.g.
`LeanLearn.u5l2_07`. (`Check.lean` is generated; do not edit it.)

## Writing or editing exercises

Each unit is a plain object:

```js
LeanCourse.unit({
  id: 'u4', order: 4, title: 'Tactic mode', blurb: '…',
  guide: [{ title, text, code? }, …],          // the unit's guidebook
  cheats: [{ name, use, text }, …],            // feeds the Reference tab
  lessons: [{ id: 'u4l1', title, items: [ … ] }, …],
});
```

Item types (every item has `id: 'u4l1-07'` and `type`):

| type | fields | the learner… |
| --- | --- | --- |
| `learn` | `title, text, code?, goal?, lean?` | reads a teaching card |
| `choice` | `prompt, code?, goal?, options[2–4], answer (index), explain, lean?` | picks one (options are shuffled; `keepOrder: true` to stop that) |
| `blank` | `prompt, code` with `___` gaps, `bank`, `answer[]`, `accept?[[]]`, `explain, lean` | taps tiles into the gaps |
| `order` | `prompt, given?, lines[]` (correct order, with indentation), `distractors?`, `alt?[[]]`, `explain, lean` | taps proof lines into order |
| `match` | `prompt, pairs[[l, r]]` (3–5), `explain?` | pairs them up |
| `type` | `prompt, code?, goal?, answer, accept?[], placeholder?, explain, lean?` | types a short answer |

- Markup in prose fields: `` `code` ``, `**bold**`, blank line = new paragraph.
- Code lines are at most 40 characters (phones are narrow); `validate.mjs`
  enforces it.
- `goal` is drawn as Lean's infoview: hypotheses, then a line starting `⊢`.
- Typed answers are compared after expanding `\to`-style abbreviations,
  mapping ASCII (`->`, `<=`, `=>`, …) to Unicode and ignoring spacing that
  Lean ignores; any other correct answer must go in `accept`.
- `lean` is a complete snippet (no `import`) that compiles with the marked
  answer; use `#guard` to pin down `#eval` results.

To add a unit: create `course/u11.js`, then add its `<script>` tag to
`index.html` and its path to `OPTIONAL` in `sw.js`.

### Naming proofs

Hypotheses and other proofs are named for the learner, not for Lean: a name
says what the proof proves, so nobody has to decode `hpq` or `h₂`. Mathlib's
terse habit (`h`, `hp`, `hpq`, `hε`, `h₁`) is taught once, at the end of
Unit 3 (`u3l3-14`), so that learners can read Mathlib; the course itself keeps
the readable names everywhere, Write Lean tasks included.

- **Stories** (Unit 3's learn cards): statements are Capitalised
  (`Rain Wet : Prop`), their proofs lowercase (`rain : Rain`,
  `rain_wets : Rain → Wet`).
- **Letters**: `proof_p : p`, `p_to_q : p → q`, `pq_to_r : p → q → r`,
  `p_and_q : p ∧ q`, `p_or_q : p ∨ q`, `not_p : ¬p`, `p_iff_q : p ↔ q`; the
  two functions given to `Or.elim` are `case_p` and `case_q`.
- **Order and signs**, in Mathlib's lemma vocabulary, so the names rehearse
  Unit 8's lemma-name guessing: `x_pos : 0 < x`, `x_nonneg : 0 ≤ x`,
  `x_neg : x < 0`, `x_nonpos : x ≤ 0`, `x_ne_zero : x ≠ 0`, `a_lt_b : a < b`,
  `a_le_b : a ≤ b`, `a_ne_b : a ≠ b`, `one_lt_x : 1 < x`, `x_lt_two : x < 2`,
  `n_ge_N : n ≥ N`. Small numbers are words, as in Mathlib (`zero`, `one`,
  `two`); others may be digits (`a_eq_5`).
- **Equations**: `a_eq_b : a = b`; when a side is a longer expression, name
  the subject: `x_eq : x = 2 * y`, `sum_eq : …`.
- **Properties**, subject first: `f_cont : Continuous f`,
  `a_mono : Monotone a`, `s_nonempty : s.Nonempty`, `s_bdd : BddAbove s`,
  `s_sub_t : s ⊆ t`, `n_even : Even n`, `x_mem_s : x ∈ s`,
  `a_to_l : Tendsto a atTop (𝓝 l)` (also for `ConvergesTo a l`).
- **Quantified hypotheses**: a short phrase for what they say:
  `f_le_one : ∀ x, f x ≤ 1`, `f_has_root : ∃ x, f x = 0`,
  `x_le_all : ∀ ε > 0, x ≤ ε`.
- **Names that tactics introduce** follow the same rules: `intro proof_p`,
  `intro ε ε_pos`, `intro n n_ge_N`,
  `obtain ⟨x, fx_eq_zero⟩ := f_has_root`,
  `obtain ⟨N, close_after_N⟩ := a_to_l ε ε_pos`,
  `rcases p_or_q with proof_p | proof_q`,
  `rcases le_total a b with a_le_b | b_le_a`, `by_contra not_x_pos`, and
  `have x_sq_nonneg : 0 ≤ x ^ 2 := …` rather than `have h : …`. An anonymous
  `have :` (giving `this`) only where `this` is the point.
- **Induction**: the step case is `| succ k claim_k =>`, `claim_k` being the
  claim for `k` (textbooks and Mathlib say `ih`, the induction hypothesis);
  for a tree, `claim_l` and `claim_r`.
- **Quoted Lean** is quoted as Lean prints it. Output that shows the
  exercise's own hypotheses (goal views, `exact?`'s "Try this") uses the
  exercise's names; Mathlib's own binder names (`h₁ h₂` in `le_trans`'s
  source) stay as they are.
- **Phone limits still hold** (40-character code lines, typed answers of at
  most 40 characters, tiles of at most 22, match items of at most 26): put one
  hypothesis per line before shortening a name, and if a name must shrink,
  pick a shorter phrase (`x_pos`), never a cryptic one.
- A name never lies about its type, except in `u3l2-13`, whose point is that
  Lean does not read names.

## Deploying

Commit and push; the site's Pages workflow publishes it. After a deploy,
installed copies pick up the new version on their second launch (the service
worker serves the cached copy first and refreshes it in the background).
