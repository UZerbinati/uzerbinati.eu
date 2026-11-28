/* Lean Learn — a phone-first, three-minutes-a-day course in Lean 4 + Mathlib.
 *
 * No build step, no dependencies, no server of our own: the course lives in
 * course/u*.js, progress lives in this device's localStorage, and sw.js makes
 * the whole thing work offline once installed to the home screen. An optional
 * account (sync.js, Firebase over REST) keeps a merged copy of the progress
 * online, for other devices and for the teacher.
 *
 * Layout of this file:
 *   1. helpers (DOM, dates, markup, Lean highlighting)
 *   2. state (load/save, XP ledger, streak)
 *   3. course model (path order, unlocking)
 *   4. views: learn path, guide, practice, reference, me, account, class
 *   5. the lesson runner and the six exercise types
 *   6. boot (router, theme, sync, service worker, install prompt)
 */
(() => {
  'use strict';

  // sync.js loads first; without it (an update cut short offline) stop cleanly.
  const Sync = window.LeanSync;
  if (!Sync) {
    document.getElementById('view').textContent = 'Lean Learn did not finish updating. Connect to the internet and reload.';
    return;
  }

  const VERSION = '1.3.0';
  const STORE_KEY = 'leanlearn.v1';
  const HEARTS = 5;
  const REVIEW_SIZE = 10;
  const PRACTICE_SIZE = 10;
  const LIVE_LEAN = 'https://live.lean-lang.org/#code=';
  // Where the "Report a problem" link on each exercise sends its email.
  const REPORT_TO = 'umberto@simula.no';

  /* ═══════════════════════════ 1. Helpers ═══════════════════════════ */

  const $ = (sel, root = document) => root.querySelector(sel);

  function h(tag, props, ...kids) {
    const el = document.createElement(tag);
    if (props)
      for (const [k, v] of Object.entries(props)) {
        if (v == null || v === false) continue;
        if (k === 'class') el.className = v;
        else if (k === 'html') el.innerHTML = v;
        else if (k === 'text') el.textContent = v;
        else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
        else el.setAttribute(k, v === true ? '' : String(v));
      }
    for (const kid of kids.flat(Infinity)) {
      if (kid == null || kid === false) continue;
      el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
    }
    return el;
  }
  const svg = (markup) => {
    const s = h('span', { class: 'ico', html: markup });
    return s.firstChild;
  };

  function shuffle(a) {
    const b = a.slice();
    for (let i = b.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [b[i], b[j]] = [b[j], b[i]];
    }
    return b;
  }
  // A shuffle that never hands the learner the answer already in order.
  function shuffleAway(a, isSolved) {
    if (a.length < 2) return a.slice();
    for (let k = 0; k < 12; k++) {
      const b = shuffle(a);
      if (!isSolved(b)) return b;
    }
    return a.slice().reverse();
  }
  const sameList = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);

  function dayKey(d = new Date()) {
    return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
  }
  function addDays(key, n) {
    const [y, m, d] = key.split('-').map(Number);
    return dayKey(new Date(y, m - 1, d + n));
  }
  const today = () => dayKey();

  /* Markup: `code`, **bold**, blank line = paragraph. Content is ours, but it is
     escaped anyway so a stray < in a Lean snippet can never become HTML. */
  const esc = (s) =>
    String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
  function inline(s) {
    return String(s ?? '')
      .split('`')
      .map((part, i) => (i % 2 ? `<code>${esc(part)}</code>` : esc(part).replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')))
      .join('');
  }
  function md(s) {
    return String(s ?? '')
      .trim()
      .split(/\n\s*\n/)
      .map((p) => `<p>${inline(p).replace(/\n/g, '<br>')}</p>`)
      .join('');
  }

  /* Lean highlighting: enough to make a proof scannable on a small screen —
     keywords bold, tactics in the accent, comments soft. */
  const KW = new Set(
    'theorem lemma example def by fun match with if then else let have show calc at from in do where inductive structure namespace end open variable section instance class deriving abbrev noncomputable return termination_by decreasing_by'.split(
      ' ',
    ),
  );
  const TAC = new Set(
    'intro intros rintro exact apply refine rw rwa rewrite simp simp_all simpa dsimp norm_num ring ring_nf linarith nlinarith positivity omega decide constructor cases rcases obtain use left right exfalso contradiction by_contra by_cases push_neg specialize induction assumption rfl unfold ext gcongr trivial field_simp exact? apply? symm subst funext congr aesop tauto contrapose exists change refine\' nth_rw norm_cast push_cast split_ifs next'.split(
      ' ',
    ),
  );
  function hlLean(code) {
    const re = /(--[^\n]*)|("(?:[^"\\\n]|\\.)*")|([A-Za-z_][A-Za-z0-9_'.!?]*)|(\d+(?:\.\d+)?)|([\s\S])/g;
    let out = '';
    let m;
    while ((m = re.exec(code))) {
      if (m[1]) out += `<span class="com">${esc(m[1])}</span>`;
      else if (m[2]) out += `<span class="str">${esc(m[2])}</span>`;
      else if (m[3]) {
        const w = m[3];
        if (w === 'sorry') out += `<span class="sorry">${w}</span>`;
        else if (KW.has(w)) out += `<span class="kw">${w}</span>`;
        else if (TAC.has(w)) out += `<span class="tac">${esc(w)}</span>`;
        else out += esc(w);
      } else if (m[4]) out += `<span class="num">${m[4]}</span>`;
      else out += esc(m[5]);
    }
    return out;
  }
  const codeBlock = (code, extra = '') => h('pre', { class: `code ${extra}`.trim(), html: hlLean(String(code).replace(/\s+$/, '')) });

  /* The infoview, as Lean draws it: context above, ⊢ goal below. */
  function goalBlock(g) {
    const text = String(g).replace(/\s+$/, '');
    const n = (text.match(/⊢/g) || []).length;
    const body = text
      .split('\n')
      .map((line) => {
        const ts = line.match(/^(\s*)⊢(.*)$/);
        if (ts) return `${ts[1]}<span class="ts">⊢</span>${esc(ts[2])}`;
        if (/^case\s/.test(line)) return `<span class="case">${esc(line)}</span>`;
        const hy = line.match(/^(\S[^:⊢]*?)( : )(.*)$/);
        if (hy) return `<span class="hyp">${esc(hy[1])}</span>${esc(hy[2])}${esc(hy[3])}`;
        return esc(line);
      })
      .join('\n');
    return h(
      'div',
      { class: 'goal', role: 'group', 'aria-label': 'Lean goal state' },
      h('div', { class: 'goal-head' }, h('span', {}, 'Tactic state'), h('span', {}, n > 1 ? `${n} goals` : n ? '1 goal' : '')),
      h('pre', { html: body }),
    );
  }

  /* Lean's own backslash input, a curated subset of the official table in
     vscode-lean4 (lean4-unicode-input/src/abbreviations.json). */
  const ABBR = {
    to: '→', r: '→', l: '←', '->': '→', '<-': '←', iff: '↔', '<->': '↔', lr: '↔', and: '∧', or: '∨',
    not: '¬', neg: '¬', forall: '∀', all: '∀', exists: '∃', ex: '∃', N: 'ℕ', Z: 'ℤ', Q: 'ℚ', R: 'ℝ',
    C: 'ℂ', nat: 'ℕ', le: '≤', ge: '≥', ne: '≠', '<': '⟨', '>': '⟩', in: '∈', notin: '∉', sub: '⊆',
    ss: '⊆', subseteq: '⊆', ssub: '⊂', cap: '∩', cup: '∪', inter: '∩', union: '∪', circ: '∘', comp: '∘',
    x: '×', times: '×', '|-': '⊢', vdash: '⊢', a: 'α', b: 'β', g: 'γ', de: 'δ', e: 'ε', eps: 'ε',
    alpha: 'α', beta: 'β', gamma: 'γ', delta: 'δ', epsilon: 'ε', theta: 'θ', lambda: 'λ', mu: 'μ',
    pi: 'π', sigma: 'σ', phi: 'φ', psi: 'ψ', omega: 'ω', Gamma: 'Γ', Delta: 'Δ', Sigma: 'Σ', Pi: 'Π',
    Omega: 'Ω', lam: 'λ', fun: 'λ', mapsto: '↦', '-1': '⁻¹', inv: '⁻¹', '.': '·', cdot: '·', sum: '∑',
    prod: '∏', infty: '∞', sqrt: '√', langle: '⟨', rangle: '⟩', '|': '∣', empty: '∅', emptyset: '∅',
    top: '⊤', bot: '⊥',
    // Long forms, so that (as in Lean) \le waits to see whether you meant \leq.
    leq: '≤', geq: '≥', neq: '≠', leftarrow: '←', gets: '←', rightarrow: '→', leftrightarrow: '↔',
    lnot: '¬', subset: '⊆', nexists: '∄',
  };
  const ABBR_KEYS = Object.keys(ABBR);
  const extendable = (a) => ABBR_KEYS.some((k) => k !== a && k.startsWith(a));

  // Convert as you type, the way the Lean editor does: as soon as an
  // abbreviation is complete and cannot grow, or when a space ends it.
  function liveAbbrev(input) {
    const pos = input.selectionStart ?? input.value.length;
    const v = input.value;
    const before = v.slice(0, pos);
    let rep = null;
    let cut = 0;
    const open = before.match(/\\([^\s\\]*)$/);
    if (open) {
      const a = open[1];
      if (a && ABBR[a] && !extendable(a)) {
        rep = ABBR[a];
        cut = a.length + 1;
      } else if (a.length > 1 && !ABBR_KEYS.some((k) => k.startsWith(a))) {
        const p = a.slice(0, -1);
        if (ABBR[p]) {
          rep = ABBR[p] + a.slice(-1);
          cut = a.length + 1;
        }
      }
    } else {
      const done = before.match(/\\([^\s\\]+)(\s)$/);
      if (done && ABBR[done[1]]) {
        rep = ABBR[done[1]] + done[2];
        cut = done[0].length;
      }
    }
    if (rep == null) return;
    input.value = before.slice(0, pos - cut) + rep + v.slice(pos);
    const np = pos - cut + rep.length;
    try {
      input.setSelectionRange(np, np);
    } catch {}
  }
  // Expand whatever is left (e.g. a trailing "\to" when Check is pressed).
  function expandAll(s) {
    return String(s).replace(/\\([^\s\\]+)/g, (whole, a) => {
      for (let n = a.length; n > 0; n--) {
        const p = a.slice(0, n);
        if (ABBR[p]) return ABBR[p] + a.slice(n);
      }
      return whole;
    });
  }

  /* Typed answers: forgiving about spacing and ASCII spellings, strict about
     everything Lean is strict about. */
  const WORDCH = /[\p{L}\p{N}_'?!.]/u;
  // Words after which Lean needs no space before ( or ⟨ (`exact⟨h, h'⟩` parses);
  // after any other identifier the space is application and must stay:
  // `sq_nonneg (a - b)` is Lean, `sq_nonneg(a - b)` is not.
  const NOSPACE_BEFORE_PAREN = new Set([...KW, ...TAC, 'with', 'at', 'using', 'only', 'from']);
  function norm(s) {
    let t = expandAll(String(s ?? ''));
    t = t
      // iOS "smart punctuation" turns ' into ’ in text fields.
      .replace(/[‘’]/g, "'")
      .replace(/<->/g, '↔')
      .replace(/->/g, '→')
      .replace(/<-/g, '←')
      .replace(/<=/g, '≤')
      .replace(/>=/g, '≥')
      .replace(/!=/g, '≠')
      .replace(/λ/g, ' fun ')
      .replace(/\(\s*\.\s/g, '(· ')
      .replace(/\s+/g, ' ')
      .trim();
    // `fun x ↦ e` and `fun x => e` are the same term; in match/induction arms
    // only `=>` is Lean, so the two are identified inside a `fun` alone.
    if (/(^|[^\p{L}\p{N}_])fun /u.test(t)) t = t.replace(/↦/g, '=>');
    // Keep a space only where Lean needs one: between two words (`intro h`),
    // and between an identifier and the argument bracket it is applied to.
    let out = '';
    for (let i = 0; i < t.length; i++) {
      const c = t[i];
      if (c !== ' ') out += c;
      else {
        const a = out[out.length - 1];
        const b = t[i + 1];
        if (!a || !b || !WORDCH.test(a)) continue;
        if (WORDCH.test(b)) out += ' ';
        else if (b === '(' || b === '⟨') {
          const word = (out.match(/[\p{L}\p{N}_'?!.]+$/u) || [''])[0];
          if (!NOSPACE_BEFORE_PAREN.has(word) && !/^\d/.test(word)) out += ' ';
        }
      }
    }
    return out;
  }

  /* Small sounds, synthesised so there are no audio files to cache. */
  let actx = null;
  function tone(freqs, dur = 0.12, type = 'sine', gap = 0.09, vol = 0.07) {
    if (!S.settings.sound) return;
    try {
      // iOS can leave a context 'interrupted' (a call, Siri) and sometimes never
      // recovers it; if a resume did not take, start a new context on this tap.
      if (actx && actx.state !== 'running' && actx._resumed) {
        actx.close().catch(() => {});
        actx = null;
      }
      actx = actx || new (window.AudioContext || window.webkitAudioContext)();
      if (actx.state !== 'running') {
        actx._resumed = true;
        actx.resume().catch(() => {});
      } else actx._resumed = false;
      const t0 = actx.currentTime + 0.01;
      freqs.forEach((f, i) => {
        const o = actx.createOscillator();
        const g = actx.createGain();
        o.type = type;
        o.frequency.value = f;
        const t = t0 + i * gap;
        g.gain.setValueAtTime(0.0001, t);
        g.gain.exponentialRampToValueAtTime(vol, t + 0.015);
        g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
        o.connect(g).connect(actx.destination);
        o.start(t);
        o.stop(t + dur + 0.03);
      });
    } catch {}
  }
  const sfx = {
    tap: () => tone([880], 0.04, 'sine', 0, 0.025),
    right: () => tone([659.25, 987.77], 0.16),
    wrong: () => tone([196, 155.6], 0.2, 'triangle', 0.11, 0.06),
    done: () => tone([523.25, 659.25, 783.99, 1046.5], 0.24, 'sine', 0.1),
    door: () => tone([783.99, 1174.66, 1567.98], 0.2, 'sine', 0.07, 0.05),
  };
  function buzz(p) {
    if (S.settings.haptics && navigator.vibrate)
      try {
        navigator.vibrate(p);
      } catch {}
  }

  // A visually hidden live region for things a screen reader would otherwise miss.
  function announce(msg) {
    const el = $('#sr-live');
    if (!el) return;
    el.textContent = '';
    setTimeout(() => (el.textContent = msg), 30);
  }

  let toastTimer = 0;
  function toast(msg) {
    const t = $('#toast');
    t.textContent = msg;
    t.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => t.classList.remove('show'), 2200);
  }

  function sheet({ title, body, actions }) {
    const root = $('#sheet-root');
    // Focus goes back to whatever opened the sheet, so a keyboard or screen-reader
    // user keeps their place (e.g. in the class list).
    const opener = document.activeElement;
    const close = () => {
      root.replaceChildren();
      if (opener && opener !== document.body && opener.isConnected) opener.focus({ preventScroll: true });
    };
    const scrim = h(
      'div',
      {
        class: 'scrim',
        onclick: (e) => {
          if (e.target === scrim) close();
        },
        onkeydown: (e) => {
          if (e.key === 'Escape' && !run) close();
        },
      },
      h(
        'div',
        { class: 'sheet', role: 'dialog', 'aria-modal': 'true', 'aria-label': title },
        h('h2', { text: title }),
        body,
        h(
          'div',
          { class: 'row' },
          actions.map((a) =>
            h(
              'button',
              {
                class: `btn ${a.kind || ''}`,
                onclick: () => {
                  if (a.run?.() !== false) close();
                },
              },
              a.label,
            ),
          ),
        ),
      ),
    );
    root.replaceChildren(scrim);
    // Without preventScroll, focusing the buttons at the bottom of a long sheet
    // would open it scrolled past its title.
    $('.sheet .btn', root)?.focus({ preventScroll: true });
    return close;
  }

  const ICON = {
    flame:
      '<svg viewBox="0 0 24 24" aria-hidden="true"><path class="icon-fill" d="M12 22c4.4 0 7-3 7-7 0-3.5-2.2-6-4-8 0 2.5-1.2 4-2.6 4.5C13 8 12 5 9 2c.3 3.2-1.7 5.2-3 7.2C5 10.7 5 12.5 5 15c0 4 2.6 7 7 7z"/></svg>',
    bolt: '<svg viewBox="0 0 24 24" aria-hidden="true"><path class="icon-fill" d="M13.5 2 4.5 13.5h6.2L9.8 22l9.7-12.2h-6.4L13.5 2z"/></svg>',
    heart:
      '<svg viewBox="0 0 24 24" aria-hidden="true"><path class="icon-fill" d="M12 20.5s-7.5-4.6-9.2-9.6C1.6 7.3 4 4 7.4 4c2 0 3.6 1.1 4.6 2.7C13 5.1 14.6 4 16.6 4 20 4 22.4 7.3 21.2 10.9c-1.7 5-9.2 9.6-9.2 9.6z"/></svg>',
  };
  function ring(p) {
    const C = 87.96;
    return svg(
      `<svg class="ring" viewBox="0 0 36 36" aria-hidden="true"><circle class="track" cx="18" cy="18" r="14"/><circle class="fill" cx="18" cy="18" r="14" stroke-dasharray="${C}" stroke-dashoffset="${(C * (1 - Math.max(0, Math.min(1, p)))).toFixed(2)}" transform="rotate(-90 18 18)"/></svg>`,
    );
  }

  /* ═══════════════════════════ 2. State ═══════════════════════════ */

  /* XP, XP per day and answer counts are kept per device in `ledger` (see
     sync.js); `xp`, `days` and `stats` are their totals, recomputed by tally()
     and stored only so the rest of the app can read them directly. */
  const fresh = () => ({
    v: 1,
    epoch: 0, // when progress was last reset; a newer reset wins a sync
    ledger: {},
    xp: 0,
    days: {},
    stats: { answered: 0, firstTry: 0 },
    goal: 20,
    goalAt: 0,
    streak: { count: 0, last: null },
    lessons: {},
    items: {},
    settings: { sound: true, haptics: true, theme: 'auto', unlockAll: false, december: true },
    name: '',
    nameAt: 0,
    cls: '', // the class joined (its code), its name, and when that changed
    clsName: '',
    clsAt: 0,
    owner: null, // the account this progress last synced with
    ownerSync: '', // fingerprint of the record last confirmed in that account
    joinTo: null, // signed in, not yet synced: the account this progress is meant for
    welcomed: false,
    iosRestoreSeen: false,
    nudgeSeen: false,
  });
  const isObj = (x) => x && typeof x === 'object' && !Array.isArray(x);
  const nat = (x) => (Number.isFinite(x) && x > 0 ? Math.floor(x) : 0);
  // A timestamp for a change that must beat the one it replaces, even on a
  // device whose clock is behind the device that made the previous change.
  const stamp = (prev) => Math.max(Date.now(), (prev || 0) + 1);

  /* This browser's name in the ledger. A restored backup gets a new one, so it
     never continues another copy's counters. The display mode is part of it in
     case a platform ever copies storage between the browser and the installed app. */
  const DEVICE_KEY = 'leanlearn.device';
  let deviceId = null;
  function device(renew) {
    if (!deviceId || renew) {
      let id = null;
      try {
        if (!renew) id = localStorage.getItem(DEVICE_KEY);
      } catch {}
      if (!id || !/^[a-z0-9]{8,16}$/.test(id)) {
        id = Array.from(crypto.getRandomValues(new Uint8Array(6)), (b) => b.toString(36).padStart(2, '0')).join('');
        try {
          localStorage.setItem(DEVICE_KEY, id);
        } catch {}
      }
      const app = matchMedia('(display-mode: standalone)').matches || navigator.standalone === true;
      deviceId = `${id}-${app ? 'app' : 'web'}`;
    }
    return deviceId;
  }
  function mine() {
    const d = device();
    if (!S.ledger[d]) S.ledger[d] = { xp: 0, a: 0, f: 0, days: {} };
    return S.ledger[d];
  }
  const withTotals = (s) => Object.assign(s, Sync.tally(s.ledger));

  // Accept saved, restored or downloaded data field by field, only where it has
  // the right shape, so a damaged backup can never crash every later launch.
  function sanitize(d) {
    const f = fresh();
    if (!isObj(d)) return f;
    const D = Sync.clean(d);
    // Saved before the ledger existed: all of it was earned on this device.
    if (!isObj(d.ledger) && (nat(d.xp) || isObj(d.stats))) {
      const st = isObj(d.stats) ? d.stats : {};
      D.ledger = { [device()]: { xp: nat(d.xp), a: nat(st.answered), f: nat(st.firstTry), days: Sync.cleanDays(d.days) } };
    }
    return withTotals({
      ...f,
      ...D,
      settings: { ...f.settings, ...(isObj(d.settings) ? d.settings : {}) },
      owner: typeof d.owner === 'string' ? d.owner : null,
      ownerSync: typeof d.ownerSync === 'string' ? d.ownerSync : '',
      joinTo: typeof d.joinTo === 'string' ? d.joinTo : null,
      welcomed: !!d.welcomed,
      iosRestoreSeen: !!d.iosRestoreSeen,
      nudgeSeen: !!d.nudgeSeen,
    });
  }
  // Replace the synced part of the state (a copy, so nothing is shared).
  function applySynced(D) {
    withTotals(Object.assign(S, JSON.parse(JSON.stringify(D))));
  }
  let lastRaw = null; // what this tab last read or wrote, to spot writes by another tab
  function load() {
    try {
      const raw = localStorage.getItem(STORE_KEY);
      lastRaw = raw;
      if (raw) return sanitize(JSON.parse(raw));
    } catch {}
    return fresh();
  }
  let S = load();

  // The signed-in account, if any: { uid, email, id (ID token), refresh, exp,
  // syncedAt, teacher }. Kept apart from the progress so a backup never carries it.
  const ACCOUNT_KEY = 'leanlearn.account';
  function loadAccount() {
    try {
      const a = JSON.parse(localStorage.getItem(ACCOUNT_KEY) || 'null');
      if (isObj(a) && typeof a.uid === 'string' && typeof a.refresh === 'string' && typeof a.email === 'string') return a;
    } catch {}
    return null;
  }
  let acct = loadAccount();
  function saveAccount() {
    try {
      if (acct) localStorage.setItem(ACCOUNT_KEY, JSON.stringify(acct));
      else localStorage.removeItem(ACCOUNT_KEY);
    } catch {}
  }

  function save() {
    try {
      const raw = JSON.stringify(S);
      localStorage.setItem(STORE_KEY, raw);
      lastRaw = raw; // only once written: resync() compares against storage
    } catch {}
  }
  // Private browsing with storage blocked, or site data disabled: say so.
  const canSave = (() => {
    try {
      localStorage.setItem('leanlearn.probe', '1');
      localStorage.removeItem('leanlearn.probe');
      return true;
    } catch {
      return false;
    }
  })();

  const todayXP = () => S.days[today()] || 0;
  /* Every finished session earns XP, so the streak is the run of consecutive
     days with XP. Day keys are ISO dates, so they compare as strings. Days after
     tomorrow are ignored: a device whose clock was set ahead may have synced XP
     onto them, and they must not anchor everyone's streak. A clock that steps
     back a day (travel, a manual fix) keeps the streak. */
  const pastDays = (days) => Object.fromEntries(Object.entries(days).filter(([k]) => k <= addDays(today(), 1)));
  const streakOf = (D = S) => Sync.streakFrom(pastDays(D.days), D.streak);
  function streakNow(D = S) {
    const s = streakOf(D);
    const t = today();
    return s.last === t || s.last === addDays(t, -1) || s.last === addDays(t, 1) ? s.count : 0;
  }
  // XP lands on today, in this device's ledger entry; the first session of a
  // day extends (or restarts) the streak.
  function award(xp) {
    const t = today();
    const before = todayXP();
    const e = mine();
    e.xp += xp;
    e.days[t] = (e.days[t] || 0) + xp;
    e.days = Sync.cleanDays(e.days); // keeps a year
    withTotals(S);
    S.streak = streakOf();
    const streakUp = before === 0; // the first XP of the day extends the run
    return { streakUp, goalHit: before < S.goal && todayXP() >= S.goal };
  }
  function recordItem(id, ok, firstAttempt) {
    const r = S.items[id] || { s: 2, n: 0, w: 0 };
    r.n++;
    if (ok) r.s = Math.min(5, r.s + (firstAttempt ? 1 : 0));
    else {
      r.w++;
      r.s = Math.max(0, r.s - 2);
    }
    r.t = today();
    S.items[id] = r;
    if (firstAttempt) {
      const e = mine();
      e.a++;
      S.stats.answered++;
      if (ok) {
        e.f++;
        S.stats.firstTry++;
      }
    }
  }

  /* ═══════════════════════════ 3. Course model ═══════════════════════════ */

  const units = (window.LeanCourse?.units || []).slice().sort((a, b) => a.order - b.order);
  const nodes = [];
  const itemHome = new Map();
  const itemById = new Map();
  units.forEach((u, ui) => {
    u.n = ui + 1;
    u.lessons.forEach((l, li) => {
      nodes.push({ key: l.id, unit: u, lesson: l, kind: 'lesson', n: li + 1 });
      l.items.forEach((it) => {
        itemHome.set(it.id, { unit: u, lesson: l });
        itemById.set(it.id, it);
      });
    });
    nodes.push({ key: `${u.id}r`, unit: u, kind: 'review' });
  });
  const nodeByKey = new Map(nodes.map((n) => [n.key, n]));
  const lessonCount = nodes.filter((n) => n.kind === 'lesson').length;
  const isDone = (key, D = S) => !!D.lessons[key]?.done;
  function isOpen(node) {
    if (S.settings.unlockAll) return true;
    const i = nodes.indexOf(node);
    return i === 0 || isDone(nodes[i - 1].key);
  }
  // The first node not done; it is always open (its predecessor is done).
  const currentNode = (D = S) => nodes.find((n) => !isDone(n.key, D)) || null;
  const graded = (items) => items.filter((x) => x.type !== 'learn');

  // Weakest first, with a little noise so two sessions are never identical.
  function pickWeak(pool, k) {
    const score = (it) => {
      const r = S.items[it.id];
      return (r ? r.s : 2.5) - (r?.w ? 0.75 : 0) + Math.random() * 1.6;
    };
    return shuffle(
      pool
        .map((it) => [score(it), it])
        .sort((a, b) => a[0] - b[0])
        .slice(0, k)
        .map((x) => x[1]),
    );
  }
  const practicePool = () =>
    nodes.filter((n) => n.kind === 'lesson' && isDone(n.key)).flatMap((n) => graded(n.lesson.items));
  const mistakePool = () =>
    practicePool().filter((it) => {
      const r = S.items[it.id];
      return r && r.w > 0 && r.s < 3;
    });

  /* ═══════════════════════════ 4. Views ═══════════════════════════ */

  const view = $('#view');
  // replaceChildren would print a null child as the text "null": drop them.
  const show = (...kids) => view.replaceChildren(...kids.flat(Infinity).filter((k) => k != null && k !== false));
  let run = null; // the lesson in progress, if any
  let openPopover = null;
  let scrolledToCurrent = false;

  function renderStats() {
    const st = streakNow();
    const hot = (streakOf().last || '') >= today();
    $('#stats').replaceChildren(
      h(
        'span',
        { class: `stat streak${hot ? '' : ' cold'}`, role: 'img', title: hot ? `${st}-day streak` : 'Do a lesson today to keep your streak', 'aria-label': `${st} day streak` },
        svg(ICON.flame),
        String(st),
      ),
      h('span', { class: 'stat xp', role: 'img', title: 'Total XP', 'aria-label': `${S.xp} XP` }, svg(ICON.bolt), String(S.xp)),
      h('span', { class: 'stat', role: 'img', title: `Daily goal: ${todayXP()} / ${S.goal} XP`, 'aria-label': `Daily goal ${todayXP()} of ${S.goal} XP` }, ring(todayXP() / S.goal)),
    );
  }

  function setTab(name) {
    document.querySelectorAll('.tabbar a').forEach((a) => {
      if (a.dataset.tab === name) a.setAttribute('aria-current', 'page');
      else a.removeAttribute('aria-current');
    });
  }

  /* ── Learn: the winding path ── */

  const OFFSETS = [0, 1, 0, -1];
  function viewLearn() {
    setTab('learn');
    const cur = currentNode();
    const parts = [];

    if (!units.length) {
      parts.push(h('div', { class: 'box' }, h('h1', {}, 'No lessons found'), h('p', {}, 'The course files did not load. Check your connection and reload.')));
      view.replaceChildren(...parts);
      return;
    }

    if (!canSave)
      parts.push(
        h(
          'div',
          { class: 'box warn', role: 'note' },
          h('strong', {}, 'Progress is not being saved. '),
          'This browser is blocking website storage (private browsing, or site data turned off), so XP and streaks vanish when you close it.',
        ),
      );
    if (isIOS() && isStandalone() && !hasProgress() && !S.iosRestoreSeen && !acct) {
      const dismiss = () => {
        S.iosRestoreSeen = true;
        save();
        viewLearn();
      };
      parts.push(
        h(
          'div',
          { class: 'welcome' },
          h('button', { class: 'close', 'aria-label': 'Dismiss: started in Safari?', onclick: dismiss }, '×'),
          h('span', { class: 'kicker' }, 'Started in Safari?'),
          h(
            'div',
            { class: 'md', html: md('The Home Screen app keeps its own progress. **Sign in** if you made an account; otherwise, in Safari, open **Me → Copy backup** and paste it here.') },
          ),
          h(
            'div',
            { class: 'row', style: 'margin-top:.7rem' },
            h('a', { class: 'btn small primary', href: '#/account/signin' }, 'Sign in'),
            h('button', { class: 'btn small', onclick: restore }, 'Restore backup'),
            h('button', { class: 'btn small', onclick: dismiss }, 'Start fresh'),
          ),
        ),
      );
    }
    const doneCount = nodes.filter((n) => n.kind === 'lesson' && isDone(n.key)).length;
    if (!acct && canSave && !S.nudgeSeen && doneCount >= 2) {
      const dismiss = () => {
        S.nudgeSeen = true;
        save();
        viewLearn();
      };
      parts.push(
        h(
          'div',
          { class: 'welcome' },
          h('button', { class: 'close', 'aria-label': 'Dismiss: keep your progress safe', onclick: dismiss }, '×'),
          h('span', { class: 'kicker' }, 'Keep it safe'),
          h(
            'div',
            {
              class: 'md',
              html: md('Your progress lives only on this device. A free account keeps it if the phone is lost or reset, brings it to your other devices, and lets your teacher follow along.'),
            },
          ),
          h(
            'div',
            { class: 'row', style: 'margin-top:.7rem' },
            h('a', { class: 'btn small primary', href: '#/account/signup', onclick: () => ((S.nudgeSeen = true), save()) }, 'Create account'),
            h('button', { class: 'btn small', onclick: dismiss }, 'Not now'),
          ),
        ),
      );
    }
    if (!S.welcomed) {
      parts.push(
        h(
          'div',
          { class: 'welcome' },
          h(
            'button',
            {
              class: 'close',
              'aria-label': 'Dismiss welcome',
              onclick: () => {
                S.welcomed = true;
                save();
                viewLearn();
              },
            },
            '×',
          ),
          h('span', { class: 'kicker' }, 'Welcome'),
          h('h2', { style: 'margin:.3rem 0 .4rem' }, 'Lean, three minutes at a time'),
          h(
            'div',
            {
              class: 'md',
              html: md(
                `${lessonCount} short lessons take you from \`#eval 2 + 2\` to an ε–N proof in Mathlib. Every answer comes with the reason, and every snippet opens in the real Lean.\n\nTap the first circle to begin.${installTip() ? ` ${installTip()}` : ''}`,
              ),
            },
          ),
        ),
      );
    }
    const dec = decemberCard();
    if (dec) parts.push(dec);

    units.forEach((u) => {
      const own = nodes.filter((n) => n.unit === u);
      const isCur = cur && cur.unit === u;
      const path = h('div', { class: 'path' });
      own.forEach((n, i) => {
        const off = OFFSETS[i % OFFSETS.length] * 3.4;
        path.append(nodeEl(n, off, cur));
      });
      parts.push(
        h(
          'section',
          { class: 'unit', id: u.id, 'aria-label': `Unit ${u.n}: ${u.title}` },
          h(
            'div',
            { class: `unit-head${isCur ? ' current' : ''}` },
            h('div', { class: 't' }, h('span', { class: 'kicker' }, `Unit ${u.n}`), h('h2', { text: u.title }), h('p', { text: u.blurb })),
            h('a', { class: 'btn small guide-btn', href: `#/guide/${u.id}`, 'aria-label': `Unit ${u.n} guide` }, 'Guide'),
          ),
          path,
        ),
      );
    });
    parts.push(h('p', { class: 'course-end' }, cur ? 'More units on the way.' : 'You have finished every unit. ∎'));
    view.replaceChildren(...parts);
    openPopover = null;

    if (!scrolledToCurrent && cur) {
      scrolledToCurrent = true;
      const el = $(`[data-key="${cur.key}"]`);
      if (el && nodes.indexOf(cur) > 0) requestAnimationFrame(() => el.scrollIntoView({ block: 'center' }));
    }
  }

  function nodeEl(n, off, cur) {
    const done = isDone(n.key);
    const open = isOpen(n);
    const current = cur === n;
    const review = n.kind === 'review';
    const face = done ? '✓' : review ? '∎' : String(n.n);
    const title = review ? 'Unit review' : n.lesson.title;
    const label = `${title}${done ? ', completed' : !open ? ', locked' : ''}`;
    const btn = h(
      'button',
      {
        class: `node${done ? ' done' : ''}${!open ? ' locked' : ''}${review ? ' review' : ''}`,
        'aria-label': label,
        'aria-expanded': 'false',
        onclick: (e) => {
          e.stopPropagation();
          togglePopover(wrap, n, off, btn);
        },
      },
      face,
    );
    const wrap = h(
      'div',
      { class: `node-wrap${current ? ' current' : ''}${review ? ' is-review' : ''}`, 'data-key': n.key, style: `left:${off}rem` },
      current ? h('span', { class: 'start-bubble' }, done ? 'AGAIN' : 'START') : null,
      btn,
      h('span', { class: 'node-label' }, title),
    );
    return wrap;
  }

  function togglePopover(wrap, n, off, btn) {
    const was = openPopover;
    closePopover();
    if (was && was.key === n.key) return;
    sfx.tap();
    const done = isDone(n.key);
    const open = isOpen(n);
    const review = n.kind === 'review';
    const rec = S.lessons[n.key];
    const count = review ? REVIEW_SIZE : graded(n.lesson.items).length;
    const title = review ? `Unit ${n.unit.n} review` : n.lesson.title;
    let blurb;
    if (!open) blurb = review ? 'Finish this unit’s lessons to unlock its review.' : 'Finish the lessons above to unlock this one.';
    else if (review) blurb = `${REVIEW_SIZE} mixed exercises from the whole unit, weakest first. Passing it opens the next unit.`;
    else blurb = `Lesson ${n.n} of ${n.unit.lessons.length} · ${count} exercises · about 3 minutes`;
    if (done && rec) blurb += ` · best ${Math.round((rec.best || 0) * 100)}%`;
    const pop = h(
      'div',
      { class: 'popover', style: `--arrow:${off}rem`, role: 'dialog', 'aria-label': title, onclick: (e) => e.stopPropagation() },
      h('h3', { text: title }),
      h('p', { text: blurb }),
      open
        ? h('a', { class: `btn block ${done ? '' : 'primary'}`, href: `#/lesson/${n.key}` }, `${done ? 'Practise again' : 'Start'} · +${review ? 15 : 10} XP`)
        : h('button', { class: 'btn block', disabled: true }, 'Locked'),
    );
    wrap.after(pop);
    btn.setAttribute('aria-expanded', 'true');
    openPopover = { key: n.key, el: pop, btn };
    const smooth = !matchMedia('(prefers-reduced-motion: reduce)').matches;
    requestAnimationFrame(() => pop.scrollIntoView({ block: 'nearest', behavior: smooth ? 'smooth' : 'auto' }));
  }
  function closePopover() {
    if (!openPopover) return;
    openPopover.el.remove();
    openPopover.btn.setAttribute('aria-expanded', 'false');
    openPopover = null;
  }
  document.addEventListener('click', () => closePopover());

  /* ── Guide ── */

  function viewGuide(uid) {
    setTab('learn');
    const u = units.find((x) => x.id === uid);
    if (!u) return go('#/learn');
    const next = nodes.find((n) => n.unit === u && !isDone(n.key) && isOpen(n));
    view.replaceChildren(
      h('a', { class: 'back', href: `#/learn` }, '← Learn'),
      h('div', { style: 'margin-top:1rem' }, h('span', { class: 'kicker' }, `Unit ${u.n} · guide`)),
      h('h1', { class: 'page-title', style: 'margin-top:.2rem' }, u.title),
      h('p', { class: 'muted' }, u.blurb),
      u.guide.map((g) =>
        h('section', { class: 'guide-sec' }, h('h2', { text: g.title }), h('div', { class: 'md', html: md(g.text) }), g.code ? codeBlock(g.code) : null),
      ),
      u.cheats?.length
        ? h(
            'section',
            { class: 'guide-sec' },
            h('h2', {}, 'In this unit'),
            u.cheats.map((c) => cheatEl(c)),
          )
        : null,
      next ? h('a', { class: 'btn block primary', href: `#/lesson/${next.key}`, style: 'margin:1.2rem 0 2rem' }, next.kind === 'review' ? 'Start the unit review' : `Start: ${next.lesson.title}`) : null,
    );
  }
  const cheatEl = (c) =>
    h('div', { class: 'cheat' }, h('span', { class: 'name' }, c.name), codeBlock(c.use, 'use'), h('div', { class: 'md', html: md(c.text) }));

  /* ── Practice ── */

  function viewPractice() {
    setTab('practice');
    const pool = practicePool();
    const mist = mistakePool();
    view.replaceChildren(
      h('h1', { class: 'page-title' }, 'Practice'),
      h('p', { class: 'muted' }, 'Short mixed sessions from lessons you have finished. No hearts to lose.'),
      h(
        'div',
        { class: 'card-list' },
        h(
          'div',
          { class: 'box', style: 'margin:0' },
          h('h2', {}, 'Quick practice'),
          h('p', {}, `${PRACTICE_SIZE} exercises, weakest first. ${pool.length ? `${pool.length} to draw from.` : ''}`),
          pool.length >= 4
            ? h('a', { class: 'btn block primary', href: '#/drill/mix' }, 'Start · +10 XP')
            : h('button', { class: 'btn block', disabled: true }, 'Finish a lesson first'),
        ),
        h(
          'div',
          { class: 'box', style: 'margin:0' },
          h('h2', {}, 'Fix your mistakes'),
          h('p', {}, mist.length ? `${mist.length} exercise${mist.length > 1 ? 's' : ''} you got wrong and have not yet mastered.` : 'Nothing to fix. Exercises you get wrong will collect here.'),
          mist.length
            ? h('a', { class: 'btn block primary', href: '#/drill/mistakes' }, 'Start · +10 XP')
            : h('button', { class: 'btn block', disabled: true }, 'All clear'),
        ),
      ),
    );
  }

  /* ── December calendar ──
     From 1 to 31 December the app turns snowy (snow behind the path, snow-capped
     lessons) and the Learn tab gets a calendar: one door a day, each with the
     number of the day, a fact about it and a few lines of Lean
     (course/december.js). Secular on purpose: snow, frost and numbers, counting
     down to the end of the year. Opening a door earns no XP, so it can never keep
     a streak alive on its own. Me → Settings turns the whole thing off.

     ?december=N (1–31) previews the calendar as on N December, at any time of
     year; doors opened in a preview are not saved. */
  const DOORS = Array.isArray(window.LeanDecember?.doors) ? window.LeanDecember.doors : [];
  const DEC_PREVIEW = (() => {
    const m = /[?&]december=(\d{1,2})(?:&|$)/.exec(location.search);
    const n = m ? +m[1] : 0;
    return n >= 1 && n <= 31 ? n : 0;
  })();
  // The day of December (1–31), or 0 in any other month.
  function decDay() {
    if (DEC_PREVIEW) return DEC_PREVIEW;
    const d = new Date();
    return d.getMonth() === 11 ? d.getDate() : 0;
  }
  const decOn = () => DOORS.length === 31 && decDay() > 0 && S.settings.december !== false;
  const doorByN = (n) => DOORS.find((d) => d.n === n);

  // The doors opened this year, by this browser. Cosmetic, so not synced.
  // This tab also keeps its own copy, in case storage is blocked or full.
  const DEC_KEY = 'leanlearn.december';
  const previewOpened = new Set();
  const sessionOpened = new Set();
  function openedDoors() {
    if (DEC_PREVIEW) return previewOpened;
    const doors = new Set(sessionOpened);
    try {
      const o = JSON.parse(localStorage.getItem(DEC_KEY) || 'null');
      const y = new Date().getFullYear();
      if (isObj(o) && Array.isArray(o[y])) for (const n of o[y]) if (Number.isInteger(n) && n >= 1 && n <= 31) doors.add(n);
    } catch {}
    return doors;
  }
  function markOpened(n) {
    if (DEC_PREVIEW) return void previewOpened.add(n);
    sessionOpened.add(n);
    const doors = openedDoors();
    try {
      localStorage.setItem(DEC_KEY, JSON.stringify({ [new Date().getFullYear()]: [...doors].sort((a, b) => a - b) }));
    } catch {}
  }

  // A six-armed ice crystal, and a Koch snowflake (finite area, infinite edge).
  const FLAKE = `<svg class="flake" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round">${[0, 60, 120, 180, 240, 300]
    .map((a) => `<path transform="rotate(${a} 12 12)" d="M12 12V2.6M12 6.2 9.6 3.8M12 6.2l2.4-2.4M12 9.4l-1.9-1.9M12 9.4l1.9-1.9"/>`)
    .join('')}</svg>`;
  const KOCH = (() => {
    let pts = [0, 1, 2].map((k) => [Math.cos(-Math.PI / 2 + (2 * Math.PI * k) / 3), Math.sin(-Math.PI / 2 + (2 * Math.PI * k) / 3)]);
    for (let level = 0; level < 3; level++) {
      const next = [];
      pts.forEach((a, i) => {
        const b = pts[(i + 1) % pts.length];
        const [dx, dy] = [(b[0] - a[0]) / 3, (b[1] - a[1]) / 3];
        const p = [a[0] + dx, a[1] + dy];
        const q = [a[0] + 2 * dx, a[1] + 2 * dy];
        // The third side, turned 60° outwards, makes the bump.
        const c = Math.cos(-Math.PI / 3);
        const s = Math.sin(-Math.PI / 3);
        next.push(a, p, [p[0] + dx * c - dy * s, p[1] + dx * s + dy * c], q);
      });
      pts = next;
    }
    const d = `M${pts.map(([x, y]) => `${x.toFixed(3)} ${y.toFixed(3)}`).join('L')}Z`;
    return `<svg class="koch" viewBox="-1.06 -1.06 2.12 2.12" aria-hidden="true"><path d="${d}"/></svg>`;
  })();

  // Snow drifting down behind the page (decorative; reduced motion hides it),
  // and an ice crystal by the name that leads to the calendar from anywhere:
  // the Learn tab opens scrolled to the current lesson, past the card at its top.
  // A dot on the crystal says today's door is still closed.
  let snowEl = null;
  let decLink = null;
  let seasonDay = null;
  // Returns true when the day (or on/off) changed since the last call, so a
  // page left open over midnight can be redrawn.
  function applySeason() {
    const on = decOn();
    const dayNow = on ? decDay() : 0;
    const moved = seasonDay !== null && dayNow !== seasonDay;
    seasonDay = dayNow;
    document.body.classList.toggle('december', on);
    if (on) {
      const day = decDay();
      const waiting = !openedDoors().has(day);
      if (!decLink) {
        decLink = h('a', { class: 'dec-link', href: '#/calendar' }, svg(FLAKE), h('span', { class: 'dot' }));
        $('.brand')?.after(decLink);
      }
      decLink.classList.toggle('waiting', waiting);
      decLink.setAttribute('aria-label', waiting ? `December calendar: door ${day} is ready` : 'December calendar');
      decLink.title = waiting ? `Door ${day} is ready` : 'December calendar';
    } else if (decLink) {
      decLink.remove();
      decLink = null;
    }
    if (on && !snowEl) {
      const flakes = [];
      for (let i = 0; i < 24; i++) {
        const t = 11 + ((i * 5) % 9); // seconds to fall
        flakes.push(
          h('i', {
            style: `left:${((i * 41.7 + 7) % 100).toFixed(1)}%;--s:${3 + ((i * 7) % 5)}px;--t:${t}s;--d:${(-(i * 3.7) % t).toFixed(1)}s;--w:${((i % 5) - 2) * 9}px`,
          }),
        );
      }
      snowEl = h('div', { class: 'snow', 'aria-hidden': 'true' }, flakes);
      document.body.prepend(snowEl);
    } else if (!on && snowEl) {
      snowEl.remove();
      snowEl = null;
    }
    return moved;
  }

  // The card at the top of the Learn tab.
  function decemberCard() {
    if (!decOn()) return null;
    const day = decDay();
    const opened = openedDoors();
    const closed = DOORS.filter((d) => d.n <= day && !opened.has(d.n)).length;
    let head;
    let sub;
    if (!opened.has(day)) {
      head = `Door ${day} is ready`;
      sub = closed > 1 ? `${closed} doors to open, today’s included` : 'A number, a fact and a few lines of Lean';
    } else if (closed) {
      head = `${closed} earlier door${closed > 1 ? 's' : ''} to open`;
      sub = day < 31 ? `Door ${day + 1} opens tomorrow` : 'Today’s was the last door';
    } else if (day < 31) {
      head = `Door ${day + 1} opens tomorrow`;
      sub = 'Every door so far is open';
    } else {
      head = 'Every door is open';
      sub = 'See you next December';
    }
    return h(
      'a',
      { class: `dec-card${opened.has(day) ? '' : ' fresh'}`, href: '#/calendar' },
      svg(FLAKE),
      h('span', { class: 't' }, h('span', { class: 'kicker' }, 'December calendar'), h('strong', {}, head), h('small', {}, sub)),
      h('span', { class: 'go', 'aria-hidden': 'true' }, '→'),
    );
  }

  // Doors are scattered over a 5 × 7 grid, as on a paper calendar; 0 is a snowflake.
  const DOOR_GRID = [14, 3, 0, 27, 9, 21, 30, 6, 17, 1, 11, 25, 19, 0, 8, 4, 0, 13, 29, 23, 16, 7, 31, 2, 20, 26, 12, 22, 10, 0, 5, 18, 28, 15, 24];

  function doorLabel(n, day, opened) {
    if (opened.has(n)) return `Door ${n}: ${doorByN(n).title}`;
    if (n > day) return `Door ${n}, opens on ${n} December`;
    return `Door ${n}${n === day ? ', today' : ''}, ready to open`;
  }
  function paintDoor(btn, n, day, opened) {
    btn.className = `door${opened.has(n) ? ' open' : n > day ? ' shut' : ' ready'}${n === day ? ' today' : ''}`;
    btn.setAttribute('aria-label', doorLabel(n, day, opened));
  }

  function viewCalendar() {
    setTab('learn');
    if (!decOn()) return go('#/learn', true);
    const day = decDay();
    const opened = openedDoors();
    const grid = h('div', { class: 'cal-grid' });
    for (const n of DOOR_GRID) {
      if (!n) {
        grid.append(h('span', { class: 'cal-deco', html: KOCH }));
        continue;
      }
      const btn = h('button', { 'data-n': n, onclick: () => openDoor(n, btn) }, h('span', { class: 'num' }, n), svg(FLAKE));
      paintDoor(btn, n, day, opened);
      grid.append(btn);
    }
    const todayBtn = !opened.has(day)
      ? h('button', { class: 'btn block primary dec-today', style: 'margin-top:1rem', onclick: () => openDoor(day, grid.querySelector(`[data-n="${day}"]`)) }, `Open door ${day}`)
      : null;
    show(
      h('a', { class: 'back', href: '#/learn' }, '← Learn'),
      h('div', { style: 'margin-top:1rem' }, h('span', { class: 'kicker' }, `December ${new Date().getFullYear()}`)),
      h('h1', { class: 'page-title', style: 'margin-top:.2rem' }, 'The December calendar'),
      h(
        'p',
        { class: 'muted' },
        'A door a day until the 31st. Behind each one: the number of the day, a fact about it, and a few lines of Lean you can run. Missed a day? Earlier doors stay open.',
      ),
      DEC_PREVIEW
        ? h('div', { class: 'box warn', role: 'note' }, h('strong', {}, 'Preview. '), `The calendar as it looks on ${DEC_PREVIEW} December. Doors opened now are not saved.`)
        : null,
      todayBtn,
      grid,
      h(
        'p',
        { class: 'muted cal-foot' },
        'The empty squares hold Koch snowflakes: a finite area inside an infinitely long edge. The calendar and the snow can be turned off in ',
        h('a', { href: '#/me' }, 'Me → Settings'),
        '.',
      ),
    );
  }

  let doorBusy = false;
  function openDoor(n, btn) {
    if (!decOn()) return go('#/learn', true); // the page outlived December
    const day = decDay();
    if (n > day) {
      sfx.tap();
      toast(`No peeking: door ${n} opens on ${n} December`);
      return;
    }
    if (doorBusy) return;
    const first = !openedDoors().has(n);
    if (!first || !btn) return doorSheet(n);
    markOpened(n);
    applySeason();
    sfx.door();
    buzz(15);
    const reveal = () => {
      doorBusy = false;
      if (location.hash !== '#/calendar') return;
      // Today's door is open: the shortcut above the grid has done its job. Hand
      // focus to the door first, so closing the sheet returns there, not to <body>.
      const shortcut = n === day ? $('#view .dec-today') : null;
      if (shortcut) {
        if (document.activeElement === shortcut) btn.focus({ preventScroll: true });
        shortcut.remove();
      }
      doorSheet(n);
    };
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) {
      paintDoor(btn, n, day, openedDoors());
      return reveal();
    }
    // The closed face swings open on a pseudo-element, over the open door.
    const cs = getComputedStyle(btn);
    btn.style.setProperty('--face', cs.backgroundColor);
    btn.style.setProperty('--face-ink', cs.color);
    btn.style.setProperty('--face-line', cs.borderColor);
    paintDoor(btn, n, day, openedDoors());
    btn.classList.add('opening');
    doorBusy = true;
    setTimeout(() => {
      btn.classList.remove('opening');
      reveal();
    }, 480);
  }

  function doorSheet(n) {
    const d = doorByN(n);
    if (!d) return;
    sheet({
      title: d.title,
      body: [
        h('span', { class: 'kicker door-kicker' }, `Door ${n} · ${n} December`),
        h('div', { class: 'md', html: md(d.text) }),
        codeBlock(d.code),
        h('p', { class: 'door-link' }, leanLink(d.code, 'Open in Lean ↗')),
      ],
      actions: [{ label: 'Close', kind: 'primary' }],
    });
  }

  /* ── Reference ── */

  const REF_SYMBOLS = ['to', 'l', 'iff', 'and', 'or', 'not', 'forall', 'exists', 'N', 'Z', 'Q', 'R', 'le', 'ge', 'ne', '<', '>', 'in', 'sub', 'cap', 'cup', 'circ', 'x', 'mapsto', 'lam', 'e', 'de', '.', '-1', '|-'];
  function viewRef() {
    setTab('ref');
    const list = h('div');
    const input = h('input', {
      class: 'search',
      type: 'search',
      placeholder: 'Search tactics: rw, ∃, induction…',
      'aria-label': 'Search the reference',
      autocapitalize: 'off',
      autocorrect: 'off',
      spellcheck: 'false',
      oninput: () => fill(input.value),
    });
    function fill(q) {
      const needle = q.trim().toLowerCase();
      const hit = (c) => !needle || `${c.name} ${c.use} ${c.text}`.toLowerCase().includes(needle);
      const secs = units
        .map((u) => {
          const cs = (u.cheats || []).filter(hit);
          return cs.length ? h('section', { class: 'guide-sec' }, h('h2', {}, `${u.n} · ${u.title}`), cs.map(cheatEl)) : null;
        })
        .filter(Boolean);
      list.replaceChildren(...(secs.length ? secs : [h('p', { class: 'muted' }, 'Nothing matches.')]));
    }
    fill('');
    view.replaceChildren(
      h('h1', { class: 'page-title' }, 'Reference'),
      h('p', { class: 'muted' }, 'Every tactic and command in the course, grouped by unit.'),
      input,
      list,
      h(
        'section',
        { class: 'guide-sec' },
        h('h2', {}, 'Typing symbols'),
        h('p', { class: 'muted' }, 'Type a backslash and a name, in this app or in any Lean editor.'),
        h(
          'div',
          { class: 'abbr-grid' },
          REF_SYMBOLS.map((k) => h('span', {}, h('b', {}, ABBR[k]), ` \\${k}`)),
        ),
      ),
      h(
        'section',
        { class: 'guide-sec' },
        h('h2', {}, 'Going further'),
        h(
          'div',
          { class: 'md' },
          h(
            'p',
            {},
            h('a', { href: 'https://live.lean-lang.org/', target: '_blank', rel: 'noopener' }, 'Lean in your browser'),
            ' · ',
            h('a', { href: 'https://adam.math.hhu.de/#/g/leanprover-community/nng4', target: '_blank', rel: 'noopener' }, 'Natural Number Game'),
            ' · ',
            h('a', { href: 'https://leanprover-community.github.io/mathematics_in_lean/', target: '_blank', rel: 'noopener' }, 'Mathematics in Lean'),
            ' · ',
            h('a', { href: 'https://lean-lang.org/theorem_proving_in_lean4/', target: '_blank', rel: 'noopener' }, 'Theorem Proving in Lean 4'),
            ' · ',
            h('a', { href: 'https://loogle.lean-lang.org/', target: '_blank', rel: 'noopener' }, 'Loogle'),
            ' · ',
            h('a', { href: 'https://leanprover-community.github.io/mathlib4_docs/', target: '_blank', rel: 'noopener' }, 'Mathlib docs'),
          ),
        ),
      ),
    );
  }

  /* ── Me ── */

  let installEvent = null;
  const isStandalone = () => matchMedia('(display-mode: standalone)').matches || navigator.standalone === true;
  const isIOS = () => /iphone|ipad|ipod/i.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
  let installed = false;
  const hasProgress = () => S.xp > 0 || Object.keys(S.lessons).length > 0;
  // On iPhone a Home Screen app gets its own, empty storage: progress made in
  // Safari does not follow it there, hence the account-or-backup advice.
  const iosBackupFirst = () =>
    acct
      ? '**After adding it**, sign in again in the Home Screen app (it starts with its own, empty storage) and your progress follows.'
      : '**Before you add it:** the Home Screen app keeps its own progress and starts empty. Make an account (above), or tap **Copy backup** below, first; then sign in, or **Restore**, in the new app.';
  function installTip() {
    if (isStandalone()) return '';
    if (isIOS())
      return !hasProgress()
        ? 'To keep it on your phone, tap Share, then **Add to Home Screen**.'
        : acct
          ? 'To keep it on your phone, tap Share → **Add to Home Screen**, then sign in there.'
          : 'To keep it on your phone, make an account or copy a backup first (**Me**), then tap Share → **Add to Home Screen** and sign in or restore there.';
    if (installEvent) return 'You can install it from **Me → Install app**.';
    return '';
  }

  function viewMe() {
    setTab('me');
    const doneLessons = nodes.filter((n) => n.kind === 'lesson' && isDone(n.key)).length;
    const acc = S.stats.answered ? Math.round((100 * S.stats.firstTry) / S.stats.answered) : null;

    const week = [];
    for (let k = 6; k >= 0; k--) {
      const key = addDays(today(), -k);
      week.push({ key, xp: S.days[key] || 0, d: new Date(...key.split('-').map((x, i) => (i === 1 ? x - 1 : +x))) });
    }
    const top = Math.max(S.goal * 1.25, ...week.map((w) => w.xp));
    const chart = h(
      'div',
      { class: 'week', role: 'img', 'aria-label': `XP over the last 7 days: ${week.map((w) => w.xp).join(', ')}. Daily goal ${S.goal}.` },
      // Bars grow up from just above the weekday letters; 4.4rem is the tallest.
      h('div', { class: 'goal-line', style: `bottom:calc(1.25rem + 4.4rem * ${(S.goal / top).toFixed(3)})` }),
      week.map((w, i) =>
        h(
          'div',
          { class: `col${i === 6 ? ' today' : ''}` },
          h('span', { class: 'v' }, w.xp || ''),
          h('div', { class: `b${w.xp ? '' : ' zero'}`, style: `height:calc(4.4rem * ${(w.xp / top).toFixed(3)})` }),
          h('span', { class: 'd' }, w.d.toLocaleDateString('en-GB', { weekday: 'narrow' })),
        ),
      ),
    );

    const seg = (opts, cur, set) =>
      h(
        'div',
        { class: 'seg', role: 'group' },
        opts.map(([v, label]) =>
          h(
            'button',
            {
              'aria-pressed': String(v === cur),
              onclick: () => {
                set(v);
                save();
                viewMe();
                renderStats();
              },
            },
            label,
          ),
        ),
      );
    const toggle = (key, label, sub) =>
      h(
        'div',
        { class: 'toggle' },
        h('span', {}, label, sub ? h('small', {}, sub) : null),
        h(
          'button',
          {
            class: 'switch',
            role: 'switch',
            'aria-checked': String(!!S.settings[key]),
            'aria-label': label,
            onclick: () => {
              S.settings[key] = !S.settings[key];
              save();
              applySeason();
              viewMe();
            },
          },
        ),
      );

    let installBox = null;
    if (isStandalone()) installBox = h('p', { class: 'muted' }, 'Installed on this device. It works offline.');
    else if (installed) installBox = h('p', { class: 'muted' }, 'Installed. Open Lean Learn from your home screen.');
    else if (installEvent)
      installBox = h(
        'button',
        {
          class: 'btn block primary',
          onclick: async () => {
            installEvent.prompt();
            try {
              await installEvent.userChoice;
            } catch {}
            installEvent = null;
            viewMe();
          },
        },
        'Install app',
      );
    else if (isIOS())
      installBox = h('div', {
        class: 'md',
        html: md(
          `In Safari, tap **Share**, then **Add to Home Screen**. It opens full-screen and, once opened online, works offline.${hasProgress() ? `\n\n${iosBackupFirst()}` : ''}`,
        ),
      });
    else if (coarse()) installBox = h('div', { class: 'md', html: md('In Chrome, open the menu (⋮) and choose **Install app** or **Add to Home screen**.') });
    else installBox = h('div', { class: 'md', html: md('Open this page on your phone and add it to the home screen (Chrome: menu → **Install app**; Safari: Share → **Add to Home Screen**).') });

    show(
      h('h1', { class: 'page-title' }, S.name ? S.name : 'Your progress'),
      h(
        'div',
        { class: 'statgrid' },
        h('div', {}, h('b', { style: 'color:var(--terra)' }, String(streakNow())), h('span', {}, 'day streak')),
        h('div', {}, h('b', { style: 'color:var(--blue)' }, String(S.xp)), h('span', {}, 'total XP')),
        h('div', {}, h('b', {}, `${doneLessons}/${lessonCount}`), h('span', {}, 'lessons')),
        h('div', {}, h('b', {}, acc == null ? '–' : `${acc}%`), h('span', {}, 'right first time')),
      ),
      accountBox(),
      h('div', { class: 'box' }, h('h2', {}, 'This week'), chart, h('p', { class: 'muted', style: 'font-size:.78rem;margin:0' }, `Dashed line: your daily goal of ${S.goal} XP.`)),
      h(
        'div',
        { class: 'box' },
        h('h2', {}, 'Daily goal'),
        seg(
          [
            [10, 'Casual 10'],
            [20, 'Steady 20'],
            [30, 'Keen 30'],
            [50, 'Intense 50'],
          ],
          S.goal,
          (v) => {
            S.goal = v;
            S.goalAt = stamp(S.goalAt);
            syncSoon();
          },
        ),
      ),
      h(
        'div',
        { class: 'box' },
        h('h2', {}, 'Settings'),
        toggle('sound', 'Sound effects'),
        toggle('haptics', 'Vibration', 'On phones that support it'),
        toggle('unlockAll', 'Unlock every lesson', 'Teacher mode: jump to any lesson'),
        DOORS.length && decDay() ? toggle('december', 'December calendar', 'Snow, and a door a day until the 31st') : null,
        h('div', { class: 'toggle' }, h('span', {}, 'Theme')),
        seg(
          [
            ['auto', 'Auto'],
            ['light', 'Light'],
            ['dark', 'Dark'],
          ],
          S.settings.theme,
          (v) => {
            S.settings.theme = v;
            applyTheme();
          },
        ),
      ),
      h('div', { class: 'box' }, h('h2', {}, 'On your phone'), installBox),
      h(
        'div',
        { class: 'box' },
        h('h2', {}, 'Share and back up'),
        h(
          'p',
          { class: 'muted', style: 'font-size:.85rem' },
          acct
            ? 'Your progress is saved on this device and in your account. You can also send a summary, or copy a backup code.'
            : 'Progress is stored only on this device (and not at all in private browsing). Send a summary to your teacher, or copy a backup code to move to another phone.',
        ),
        h('label', { for: 'name-in', style: 'display:block;font-size:.85rem;margin:.6rem 0 .25rem' }, acct ? 'Your name (your teacher sees it)' : 'Your name (shown in the summary)'),
        h('input', {
          id: 'name-in',
          class: 'name-in',
          type: 'text',
          value: S.name,
          autocomplete: 'name',
          maxlength: '60',
          onchange: (e) => {
            S.name = e.target.value.trim().slice(0, 60);
            S.nameAt = stamp(S.nameAt);
            save();
            syncSoon();
          },
        }),
        h('div', { class: 'row', style: 'margin-top:.9rem' }, h('button', { class: 'btn primary', onclick: shareProgress }, 'Send summary')),
        h('div', { class: 'row' }, h('button', { class: 'btn small', onclick: backup }, 'Copy backup'), h('button', { class: 'btn small', onclick: restore }, 'Restore')),
        h('div', { class: 'row' }, h('button', { class: 'btn small ghost', style: 'color:var(--terra)', onclick: resetAll }, 'Reset all progress')),
      ),
      h(
        'p',
        { class: 'muted', style: 'font-size:.78rem;text-align:center;margin:1.5rem 0 2rem' },
        'Lean Learn ',
        VERSION,
        ' · ',
        h('a', { href: '../../' }, 'uzerbinati.eu'),
      ),
    );
  }

  // D: this learner's state, or (in the class view) a student's synced record with totals.
  function summaryText(D = S) {
    const doneLessons = nodes.filter((n) => n.kind === 'lesson' && isDone(n.key, D)).length;
    const acc = D.stats.answered ? Math.round((100 * D.stats.firstTry) / D.stats.answered) : null;
    const cur = currentNode(D);
    const week = [];
    for (let k = 6; k >= 0; k--) week.push(D.days[addDays(today(), -k)] || 0);
    // The lessons whose exercises have cost the most wrong answers.
    const byLesson = new Map();
    for (const [id, r] of Object.entries(D.items)) {
      if (!r.w) continue;
      const home = itemHome.get(id);
      if (!home) continue;
      byLesson.set(home.lesson, (byLesson.get(home.lesson) || 0) + r.w);
    }
    const tricky = [...byLesson.entries()]
      .sort((a, b) => b[1] - a[1])
      .slice(0, 3)
      .map(([l]) => l.title);
    return [
      `Lean Learn progress${D.name ? ` for ${D.name}` : ''} (${today()})`,
      cur ? `Now on: unit ${cur.unit.n}, ${cur.kind === 'review' ? 'unit review' : cur.lesson.title}` : 'Finished every unit',
      `Lessons: ${doneLessons}/${lessonCount} · streak: ${streakNow(D)} days · XP: ${D.xp}`,
      `Right first time: ${acc == null ? 'n/a' : `${acc}%`} of ${D.stats.answered} exercises`,
      `Last 7 days (XP): ${week.join(', ')}`,
      tricky.length ? `Trickiest lessons: ${tricky.join('; ')}` : null,
    ]
      .filter(Boolean)
      .join('\n');
  }
  async function copy(text, done) {
    try {
      await navigator.clipboard.writeText(text);
      toast(done);
    } catch {
      sheet({ title: 'Copy this', body: h('textarea', { class: 'name-in', readonly: true }, text), actions: [{ label: 'Done', kind: 'primary' }] });
    }
  }
  async function shareProgress() {
    const text = summaryText();
    if (navigator.share) {
      try {
        await navigator.share({ title: 'Lean Learn progress', text });
        return;
      } catch (e) {
        if (e && e.name === 'AbortError') return;
      }
    }
    copy(text, 'Summary copied');
  }
  const encode = (o) => btoa(unescape(encodeURIComponent(JSON.stringify(o))));
  const decode = (s) => JSON.parse(decodeURIComponent(escape(atob(s.trim()))));
  function backup() {
    copy(`LEANLEARN1:${encode(S)}`, 'Backup code copied');
  }
  function restore() {
    const ta = h('textarea', { class: 'name-in', placeholder: 'Paste a backup code (LEANLEARN1:…)', autocapitalize: 'off', spellcheck: 'false' });
    sheet({
      title: 'Restore from backup',
      body: h('div', {}, h('p', { class: 'muted' }, acct ? 'This replaces the progress on this device, then adds it to your account.' : 'This replaces the progress on this device.'), ta),
      actions: [
        { label: 'Cancel' },
        {
          label: 'Restore',
          kind: 'primary',
          run: () => {
            try {
              // Tolerate a code pasted with surrounding text or line breaks (Messages, email).
              const m = ta.value.match(/LEANLEARN1:\s*([A-Za-z0-9+/=\s]+)/);
              const d = decode((m ? m[1] : ta.value).replace(/\s+/g, ''));
              if (!isObj(d) || d.v !== 1 || !Number.isFinite(d.xp)) throw new Error('bad');
              // A fresh ledger name first: this copy must not continue the
              // counters of the device the backup came from.
              device(true);
              S = sanitize(d);
              S.owner = null; // joins the account signed in here, if any
              S.ownerSync = '';
              S.joinTo = acct ? acct.uid : null;
              S.welcomed = true;
              save();
              applyTheme();
              route();
              syncSoon();
              toast('Progress restored');
            } catch {
              toast('That code did not work');
              return false;
            }
          },
        },
      ],
    });
  }
  function resetAll() {
    sheet({
      title: 'Reset all progress?',
      body: h(
        'p',
        {},
        acct
          ? 'XP, streak and every completed lesson will be erased, here and in your account (so on all your devices). This cannot be undone.'
          : 'XP, streak and every completed lesson on this device will be erased. This cannot be undone.',
      ),
      actions: [
        { label: 'Keep it' },
        {
          label: 'Erase',
          kind: 'danger',
          run: () => {
            // Signed in, the reset is the account's: a new epoch, owned by it,
            // replaces the account's progress at the next sync. Signed out, it is
            // this device's only: with no owner, a later sign-in merges, so the
            // account keeps its progress.
            const keep = {
              settings: S.settings,
              name: S.name,
              nameAt: S.nameAt,
              goal: S.goal,
              goalAt: S.goalAt,
              cls: S.cls,
              clsName: S.clsName,
              clsAt: S.clsAt,
              nudgeSeen: S.nudgeSeen,
              owner: acct ? acct.uid : null,
            };
            const epoch = stamp(S.epoch);
            S = fresh();
            Object.assign(S, keep);
            S.epoch = epoch;
            S.welcomed = true;
            S.iosRestoreSeen = true;
            save();
            clearSnapshot();
            renderStats();
            viewMe();
            sync();
            toast('Progress erased');
          },
        },
      ],
    });
  }

  /* ── Account and sync ──
     Signing in is optional. When signed in, sync() reads the account's copy of
     the progress, merges it with this device's (sync.js explains the merge),
     keeps the result here and writes it back. It runs at launch, when the app
     comes back to the front or online, after every session, and after a change
     of name or goal. */

  const syncState = { busy: null, again: false, keepalive: false, err: null, tried: 0, paused: false };

  /* S.ownerSync fingerprints the record as last confirmed in the owner's
     account; it is saved with the progress, so it survives a restart. Progress
     that differs from it has not reached the account yet. */
  function fingerprint(D) {
    const str = Sync.stable(D);
    let h1 = 0xdeadbeef;
    let h2 = 0x41c6ce57;
    for (let i = 0; i < str.length; i++) {
      const c = str.charCodeAt(i);
      h1 = Math.imul(h1 ^ c, 2654435761);
      h2 = Math.imul(h2 ^ c, 1597334677);
    }
    h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909);
    h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909);
    return (4294967296 * (2097151 & h2) + (h1 >>> 0)).toString(36);
  }
  // Also unsent: progress on a device signed in to an account whose first sync
  // has not succeeded yet (it is meant for that account, see joinTo).
  const unsent = () => (S.owner ? fingerprint(Sync.pick(S)) !== S.ownerSync : !!S.joinTo && hasProgress());

  /* Progress of an account that never reached it (signed out offline, then
     someone else signed in on this device) is set aside here, and comes back
     the next time that account signs in on this device: { [uid]: { owned,
     loose } }, `owned` for progress that had synced with the account before
     (it keeps the account's resets), `loose` for progress that never had (it
     joins the account's, like progress made signed out). */
  const PENDING_KEY = 'leanlearn.pending';
  function readPending() {
    try {
      const all = JSON.parse(localStorage.getItem(PENDING_KEY) || 'null');
      return isObj(all) ? all : {};
    } catch {
      return {};
    }
  }
  function writePending(all) {
    try {
      if (Object.keys(all).length) localStorage.setItem(PENDING_KEY, JSON.stringify(all));
      else localStorage.removeItem(PENDING_KEY);
    } catch {}
  }
  // Progress from two places joins whatever either reset (used for signed-out
  // progress and set-aside progress, which have no common history with the account).
  function join(x, y) {
    const e = Math.max(x.epoch, y.epoch);
    return Sync.merge({ ...x, epoch: e }, { ...y, epoch: e });
  }

  async function idToken() {
    const a = acct;
    if (!a) throw new Sync.SyncError('SIGNED_OUT', 0);
    if (a.id && a.exp - Date.now() > 2 * 60 * 1000) return a.id;
    try {
      const r = await Sync.refresh(a.refresh);
      if (acct !== a) throw new Sync.SyncError('SIGNED_OUT', 0);
      Object.assign(a, { id: r.id, refresh: r.refresh, exp: r.exp });
      saveAccount();
      return a.id;
    } catch (e) {
      if (Sync.signedOutBy(e) && acct === a) {
        const gone = e.code === 'USER_NOT_FOUND' || e.code === 'USER_DISABLED';
        if (gone && (S.owner === a.uid || S.joinTo === a.uid)) {
          // The account was deleted or switched off: the progress here is
          // nobody's now, so a later sign-in merges it instead of replacing it.
          S.owner = null;
          S.ownerSync = '';
          S.joinTo = null;
          save();
        }
        forgetAccount(gone ? 'This account no longer exists. Your progress stays on this device.' : 'Signed out: please sign in again');
      }
      throw e;
    }
  }
  // Run a request with the ID token. If Firestore rejects the token (after the
  // clock moved back, say), get a fresh one and try once more.
  async function authed(fn) {
    const a = acct;
    try {
      return await fn(await idToken());
    } catch (e) {
      if (e.code !== 'UNAUTHENTICATED' || !a || acct !== a) throw e;
      a.exp = 0;
      return fn(await idToken());
    }
  }

  function forgetAccount(message) {
    acct = null;
    saveAccount();
    syncState.err = null;
    if (message) toast(message);
    redraw();
  }

  // A new session: called after the sign-in or sign-up request succeeds.
  function adopt(sess, name) {
    const holder = S.owner || (hasProgress() ? S.joinTo : null);
    if (holder && holder !== sess.uid) {
      // This device holds another account's progress. Set aside whatever of it
      // never reached that account, then start this one clean.
      if (unsent()) {
        const all = readPending();
        const e = isObj(all[holder]) ? all[holder] : {};
        const rec = Sync.pick(S);
        if (S.owner) e.owned = e.owned ? Sync.merge(Sync.clean(e.owned), rec) : rec;
        else e.loose = e.loose ? join(Sync.clean(e.loose), rec) : rec;
        all[holder] = e;
        writePending(all);
      }
      device(true);
      applySynced(Sync.clean({}));
      S.owner = null;
      S.ownerSync = '';
      S.joinTo = null;
    }
    // This account's own set-aside progress comes back, as it was.
    const all = readPending();
    const back = isObj(all[sess.uid]) ? all[sess.uid] : null;
    if (back) {
      delete all[sess.uid];
      writePending(all);
      if (back.owned) {
        const o = Sync.clean(back.owned);
        if (S.owner === sess.uid) applySynced(Sync.merge(Sync.pick(S), o));
        else if (!S.owner && !hasProgress()) {
          // The account's own again: the next sync merges it with the
          // account's resets respected, and until then it counts as unsent.
          applySynced(Sync.merge({ ...Sync.pick(S), epoch: o.epoch }, o));
          S.owner = sess.uid;
          S.ownerSync = '';
        } else applySynced(join(Sync.pick(S), o));
      }
      if (back.loose) {
        const l = Sync.clean(back.loose);
        if (S.owner) applySynced(Sync.merge(Sync.pick(S), { ...l, epoch: S.epoch }));
        else applySynced(join(Sync.pick(S), l));
      }
    }
    if (!S.owner) S.joinTo = sess.uid;
    if (name) {
      S.name = name;
      S.nameAt = stamp(S.nameAt);
    }
    save();
    acct = { uid: sess.uid, email: sess.email, id: sess.id, refresh: sess.refresh, exp: sess.exp, syncedAt: 0 };
    syncState.err = null;
    saveAccount();
  }

  let syncTimer = 0;
  function syncSoon() {
    if (!acct) return;
    clearTimeout(syncTimer);
    syncTimer = setTimeout(() => sync(), 1200);
  }
  // One sync at a time; asking while one runs makes it go round once more.
  // Never rejects: the outcome is in syncState.err and on the Me tab.
  function sync({ keepalive = false } = {}) {
    if (!acct || syncState.paused) return Promise.resolve();
    if (keepalive) syncState.keepalive = true;
    if (syncState.busy) {
      syncState.again = true;
      return syncState.busy;
    }
    syncState.tried = Date.now();
    syncState.busy = (async () => {
      try {
        for (let round = 0; round < 3; round++) {
          syncState.again = false;
          await syncOnce();
          if (!syncState.again || !acct) break;
        }
        syncState.err = null;
      } catch (e) {
        syncState.err = e;
        // A sync asked for while this one was failing gets its turn.
        if (syncState.again && navigator.onLine) setTimeout(syncSoon, 0);
      } finally {
        syncState.busy = null;
        syncState.keepalive = false;
        paintSyncStatus();
      }
    })();
    paintSyncStatus();
    return syncState.busy;
  }

  async function syncOnce() {
    for (let tries = 0; tries < 4; tries++) {
      const a = acct;
      if (!a || syncState.paused) return;
      const remote = await authed((t) => Sync.getStudent(t, a.uid));
      if (acct !== a || syncState.paused) return;
      if (!remote && (S.owner === a.uid || a.syncedAt)) {
        // The account's record is gone although this device has synced with
        // it: the account may have been deleted. An ID token outlives that by
        // up to an hour, so ask the server first; for a deleted account the
        // refresh fails and signs this device out instead of writing it back.
        a.exp = 0;
        await idToken();
        if (acct !== a) return;
      }
      // Decide with the state as it is now, not as it was before the request:
      // a lesson may have finished meanwhile.
      const local = Sync.pick(S);
      const ours = !S.owner || S.owner === a.uid;
      let next;
      if (!ours) next = remote ? remote.data : Sync.clean({});
      else if (!remote) next = local;
      else if (!S.owner) next = join(local, remote.data); // progress made signed out joins the account's
      else next = Sync.merge(local, remote.data);

      const json = Sync.stable(next);
      if (json !== Sync.stable(local) || S.owner !== a.uid) {
        if (!ours) device(true);
        applySynced(next);
        S.owner = a.uid;
        S.joinTo = null;
        save();
        redraw();
      }
      if (remote && json === Sync.stable(remote.data)) return synced(a, next);
      try {
        await authed((t) => Sync.putStudent(t, a.uid, next, remote ? remote.updateTime : null, syncState.keepalive));
      } catch (e) {
        if (e.code === 'CONFLICT') continue; // another device wrote first: read again
        throw e;
      }
      return synced(a, next);
    }
    throw new Sync.SyncError('CONFLICT', 409);
  }
  function synced(a, D) {
    if (acct !== a) return;
    a.syncedAt = Date.now();
    saveAccount();
    S.ownerSync = fingerprint(D);
    save();
    // Progress made while the requests were out goes in another round.
    if (unsent()) syncState.again = true;
  }

  async function checkTeacher() {
    const a = acct;
    if (!a) return;
    try {
      const t = await authed((tok) => Sync.isTeacher(tok, a.uid));
      if (acct === a && a.teacher !== t) {
        a.teacher = t;
        saveAccount();
        redraw();
      }
    } catch {}
  }

  async function signOut(e) {
    if (!acct) return;
    const btn = e && e.currentTarget;
    if (btn) btn.disabled = true;
    // One last save, but never wait long for it.
    await Promise.race([sync(), new Promise((r) => setTimeout(r, 4000))]);
    if (btn) btn.disabled = false;
    if (!acct) return;
    const bye = () => forgetAccount('Signed out. Your progress stays on this device.');
    if (!syncState.busy && !unsent()) return bye();
    sheet({
      title: 'Not saved to your account yet',
      body: h(
        'div',
        {},
        h('p', {}, `Your latest progress has not reached your account.${syncState.err ? ` ${Sync.explain(syncState.err)}` : ''}`),
        h('p', {}, 'If you sign out now it stays on this device, and goes to your account the next time you sign in here.'),
      ),
      // After the sheet has closed, so that Me redraws signed out.
      actions: [{ label: 'Stay signed in', kind: 'primary' }, { label: 'Sign out', run: () => queueMicrotask(bye) }],
    });
  }

  // Show state that changed underneath (another tab, a sync), unless the learner
  // is in the middle of something: a lesson, a sheet, a popover, typing.
  function redraw() {
    if (run) return;
    renderStats();
    const typing = document.activeElement && /^(INPUT|TEXTAREA)$/.test(document.activeElement.tagName);
    if (openPopover || typing || $('#sheet-root').children.length) return;
    const m = (location.hash || '#/learn').match(/^#\/(learn|practice|me)$/);
    if (!m) return;
    if (m[1] === 'learn') viewLearn();
    else if (m[1] === 'practice') viewPractice();
    else viewMe();
  }

  function ago(t) {
    const s = (Date.now() - t) / 1000;
    if (s < 60) return 'just now';
    if (s < 3600) return `${Math.floor(s / 60)} min ago`;
    if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
    return `on ${new Date(t).toLocaleDateString('en-GB', { day: 'numeric', month: 'short' })}`;
  }
  function syncStatusText() {
    if (!acct) return '';
    if (syncState.busy) return 'Syncing…';
    if (syncState.err)
      return syncState.err.code === 'PERMISSION_DENIED' && S.cls
        ? 'Not synced. The server refused: its access rules may not be set up yet, or your class was removed (change or leave it below).'
        : `Not synced. ${Sync.explain(syncState.err)}`;
    return acct.syncedAt ? `Synced ${ago(acct.syncedAt)}.` : 'Not synced yet.';
  }
  function paintSyncStatus() {
    const el = $('#sync-status');
    if (el) el.textContent = syncStatusText();
  }

  function accountBox() {
    if (!canSave) return null; // a sign-in could not be kept
    if (!acct)
      return h(
        'div',
        { class: 'box' },
        h('h2', {}, 'Keep your progress safe'),
        h(
          'p',
          { class: 'muted', style: 'font-size:.85rem' },
          'With a free account your progress is saved online: it survives a lost or reset phone, follows you to your other devices, and your teacher can see how you are getting on.',
        ),
        h('div', { class: 'row' }, h('a', { class: 'btn primary', href: '#/account/signup' }, 'Create account'), h('a', { class: 'btn', href: '#/account/signin' }, 'Sign in')),
      );
    return h(
      'div',
      { class: 'box' },
      h('h2', {}, 'Your account'),
      h('p', { class: 'acct-email' }, 'Signed in as ', h('strong', { text: acct.email })),
      h('p', { id: 'sync-status', class: 'muted', style: 'font-size:.85rem' }, syncStatusText()),
      h(
        'p',
        { class: 'acct-class' },
        S.cls
          ? ['Class: ', h('strong', { text: S.clsName || S.cls }), ` (${S.cls}) · `, h('a', { href: '#/account/class' }, 'Change')]
          : ['Not in a class. ', h('a', { href: '#/account/class' }, 'Join one'), ' with the code from your teacher.'],
      ),
      acct.teacher ? h('a', { class: 'btn block primary', href: '#/class', style: 'margin:.4rem 0 .6rem' }, 'Class progress') : null,
      h('div', { class: 'row' }, h('button', { class: 'btn small', onclick: () => sync().then(() => announce(syncStatusText())) }, 'Sync now'), h('button', { class: 'btn small', onclick: signOut }, 'Sign out')),
      h('p', { class: 'acct-id muted' }, 'Account ID ', h('code', { text: acct.uid })),
      h(
        'div',
        { class: 'row' },
        h('button', { class: 'btn small ghost', onclick: () => copy(acct.uid, 'Account ID copied') }, 'Copy ID'),
        h('a', { class: 'btn small ghost', href: '#/account/delete', style: 'color:var(--terra-ink)' }, 'Delete account'),
      ),
    );
  }

  /* ── Sign up, sign in, delete: pages rather than sheets, so the phone's
        keyboard and password manager behave as on any login page. ── */

  // Where the account pages return to when done: back to the screen that
  // opened them (so Back never meets the form again), or Me after a cold start.
  let acctFromApp = false;
  let acctSwapping = false;
  let joinCode = ''; // from an invite link, #/join/CODE

  function setClass(k) {
    S.cls = k ? k.code : '';
    S.clsName = k ? k.name : '';
    S.clsAt = stamp(S.clsAt);
    save();
  }
  // Look a typed code up; throws CLASS_NOT_FOUND if there is no such class.
  async function findClass(raw) {
    const code = Sync.normCode(raw);
    const k = Sync.CODE.test(code) ? await Sync.getClass(code) : null;
    if (!k) throw new Sync.SyncError('CLASS_NOT_FOUND', 404);
    return k;
  }
  const classField = (value) =>
    h(
      'div',
      { class: 'field' },
      h('label', { for: 'f-class' }, 'Class code ', h('span', { class: 'muted' }, '(from your teacher; optional)')),
      h('input', {
        id: 'f-class',
        name: 'class',
        class: 'name-in code-in',
        type: 'text',
        value: value || '',
        maxlength: '16',
        autocomplete: 'off',
        autocapitalize: 'characters',
        autocorrect: 'off',
        spellcheck: 'false',
        placeholder: 'e.g. K7QM2X',
      }),
    );
  function leaveAccountPage() {
    if (!location.hash.startsWith('#/account')) return;
    if (acctFromApp) history.back();
    else go('#/me', true);
  }

  function viewAccount(mode) {
    setTab('me');
    const needsAcct = mode === 'delete' || mode === 'class';
    if (!['signup', 'signin', 'delete', 'class'].includes(mode) || needsAcct === !acct) return go('#/me', true);
    if (!acctSwapping) acctFromApp = navFromApp;
    acctSwapping = false;
    if (mode === 'class') return viewJoinClass();
    const swap = (to) => (e) => {
      e.preventDefault();
      acctSwapping = true;
      go(`#/account/${to}`, true);
    };
    const field = (label, attrs) =>
      h('div', { class: 'field' }, h('label', { for: `f-${attrs.name}` }, label), h('input', { id: `f-${attrs.name}`, class: 'name-in', ...attrs }));
    const emailAttrs = { name: 'email', type: 'email', autocomplete: 'username', inputmode: 'email', autocapitalize: 'off', autocorrect: 'off', spellcheck: 'false' };

    const msg = h('p', { class: 'form-msg', role: 'alert' });
    const say = (text, good) => {
      msg.textContent = text || '';
      msg.classList.toggle('good', !!good);
    };
    const nameF = mode === 'signup' ? field('Your name', { name: 'name', type: 'text', autocomplete: 'name', maxlength: '60', value: S.name }) : null;
    // The class code: always offered at sign-up; at sign-in only after an invite link.
    const codeF = mode === 'signup' || (mode === 'signin' && joinCode) ? classField(joinCode) : null;
    const codeIn = codeF && $('input', codeF);
    const emailF =
      mode === 'delete' ? field('Email', { ...emailAttrs, value: acct.email, readonly: true }) : field('Email', emailAttrs);
    // autocapitalize/autocorrect off too: once revealed, the field is plain text,
    // which phone keyboards would otherwise capitalise, correct and learn.
    const pwF = field(mode === 'delete' ? 'Password, to confirm' : 'Password', {
      name: 'password',
      type: 'password',
      autocomplete: mode === 'signup' ? 'new-password' : 'current-password',
      autocapitalize: 'off',
      autocorrect: 'off',
      spellcheck: 'false',
    });
    const pwIn = $('input', pwF);
    const showPw = h(
      'button',
      {
        type: 'button',
        class: 'btn small ghost show-pw',
        onclick: () => {
          const on = pwIn.type === 'password';
          pwIn.type = on ? 'text' : 'password';
          showPw.textContent = on ? 'Hide password' : 'Show password';
        },
      },
      'Show password',
    );
    const label = { signup: 'Create account', signin: 'Sign in', delete: 'Delete account' }[mode];
    const submit = h('button', { class: `btn block ${mode === 'delete' ? 'danger' : 'primary'}`, type: 'submit' }, label);
    const busy = (on) => {
      submit.disabled = on;
      submit.textContent = on ? 'One moment…' : label;
    };

    const nameIn = nameF && $('input', nameF);
    const emailIn = $('input', emailF);
    // A message, with focus on the field to fix (so the keyboard stays up).
    const fix = (input, text) => {
      say(text);
      input.focus();
    };

    async function onSubmit(e) {
      e.preventDefault();
      if (submit.disabled) return;
      const name = nameIn ? nameIn.value.trim().slice(0, 60) : '';
      const email = emailIn.value.trim();
      const pw = pwIn.value;
      if (mode === 'signup' && !name) return fix(nameIn, 'Type your name, so your teacher knows who you are.');
      if (!email) return fix(emailIn, 'Type your email address.');
      if (!pw) return fix(pwIn, mode === 'delete' ? 'Type your password to confirm.' : 'Type your password.');
      if (mode === 'signup' && pw.length < 6) return fix(pwIn, 'Choose a password of at least 6 characters.');
      say('');
      busy(true);
      try {
        if (mode === 'delete') {
          const a = acct;
          // Stop this device syncing first: a sync in flight could otherwise
          // write the record back after it is deleted.
          syncState.paused = true;
          clearTimeout(syncTimer);
          try {
            await syncState.busy;
            // Signing in again proves it is the owner, and gives the fresh
            // credentials that deleting an account requires.
            const sess = await Sync.signIn(a.email, pw);
            if (acct !== a || sess.uid !== a.uid) throw new Sync.SyncError('USER_NOT_FOUND', 0);
            // The account first: from then on no device can renew its token,
            // so none can write the record back once it is gone. The fresh ID
            // token is still accepted for the record itself.
            await Sync.deleteUser(sess.id);
            let left = false;
            try {
              await Sync.deleteStudent(sess.id, sess.uid);
            } catch {
              left = true;
            }
            S.owner = null;
            S.ownerSync = '';
            S.joinTo = null;
            save();
            forgetAccount(
              left
                ? 'Account deleted, but its saved progress could not be removed: ask your teacher to remove it.'
                : 'Account deleted. Your progress stays on this device.',
            );
          } finally {
            syncState.paused = false;
          }
          return leaveAccountPage();
        }
        // A class code is checked before the account is made, so a typo
        // costs nothing.
        const klass = codeIn && codeIn.value.trim() ? await findClass(codeIn.value) : null;
        const sess = mode === 'signup' ? await Sync.signUp(email, pw) : await Sync.signIn(email, pw);
        adopt(sess, name);
        if (klass) setClass(klass);
        joinCode = '';
        await sync();
        checkTeacher();
        const ok = !syncState.err;
        const joined = klass ? ` You joined ${klass.name || klass.code}.` : '';
        toast(`${mode === 'signup' ? (ok ? 'Account created: progress saved.' : 'Account created.') : ok ? 'Signed in: progress synced.' : 'Signed in.'}${joined}`);
        leaveAccountPage();
      } catch (err) {
        busy(false);
        const at = err.code === 'CLASS_NOT_FOUND' ? codeIn : /EMAIL/.test(err.code || '') && mode !== 'delete' ? emailIn : pwIn;
        fix(at, Sync.explain(err));
      }
    }

    async function forgot() {
      const email = emailIn.value.trim();
      if (!email) return fix(emailIn, 'Type your email address above, then tap “Forgot password?” again.');
      say('Sending…', true);
      try {
        await Sync.sendReset(email);
        say('If there is an account for that address, a link to choose a new password is on its way. Check the spam folder too.', true);
      } catch (err) {
        say(Sync.explain(err));
      }
    }

    // What happens to the progress already on this device.
    const here = !hasProgress()
      ? ''
      : S.owner || S.joinTo
        ? ' This device holds progress from an account. With that account it syncs; with another, it is put aside (and comes back when that account signs in here).'
        : ' The progress on this device will be added to your account.';
    let intro;
    if (mode === 'signup') intro = `Your progress is saved in your account and syncs between your devices. With your teacher’s class code, they can follow it too.${here}`;
    else if (mode === 'signin') intro = here.trim() || 'Welcome back.';
    else
      intro =
        'This deletes your account and its copy of your progress, so your teacher no longer sees it. The progress on this device stays (Reset all progress erases it).';

    show(
      h('a', { class: 'back', href: '#/me' }, '← Me'),
      h('h1', { class: 'page-title' }, mode === 'signup' ? 'Create an account' : mode === 'signin' ? 'Sign in' : 'Delete your account'),
      h('p', { class: 'muted' }, intro),
      h('form', { class: 'acct-form', novalidate: true, onsubmit: onSubmit }, nameF, emailF, pwF, showPw, codeF, msg, submit),
      mode === 'signin' ? h('button', { type: 'button', class: 'btn small ghost', onclick: forgot }, 'Forgot password?') : null,
      mode === 'signup'
        ? h('p', { class: 'muted fine' }, 'Already have an account? ', h('a', { href: '#/account/signin', onclick: swap('signin') }, 'Sign in'))
        : mode === 'signin'
          ? h('p', { class: 'muted fine' }, 'New here? ', h('a', { href: '#/account/signup', onclick: swap('signup') }, 'Create an account'))
          : h('p', { class: 'fine' }, h('a', { href: '#/me' }, 'Keep my account')),
      mode === 'signup'
        ? h(
            'p',
            { class: 'muted fine' },
            'What is stored: your email (to sign in), the name above and your progress (lessons, XP, which exercises you got right), in Google Firebase. If you join a class, its teacher sees your name and progress, not your email. You can delete the account at any time from Me.',
          )
        : null,
    );
    if (navFromApp) focusQuiet($('h1', view));
  }

  // #/account/class: join a class, change it, or leave it.
  function viewJoinClass() {
    const f = classField(joinCode || S.cls);
    const codeIn = $('input', f);
    $('label', f).replaceChildren('Class code');
    const msg = h('p', { class: 'form-msg', role: 'alert' });
    const fix = (text) => {
      msg.textContent = text;
      codeIn.focus();
    };
    const submit = h('button', { class: 'btn block primary', type: 'submit' }, 'Join class');
    const busy = (on) => {
      submit.disabled = on;
      submit.textContent = on ? 'One moment…' : 'Join class';
    };
    async function onSubmit(e) {
      e.preventDefault();
      if (submit.disabled) return;
      if (!codeIn.value.trim()) return fix('Type the class code your teacher gave you.');
      busy(true);
      try {
        const k = await findClass(codeIn.value);
        setClass(k);
        joinCode = '';
        await sync();
        toast(`You joined ${k.name || k.code}`);
        leaveAccountPage();
      } catch (err) {
        busy(false);
        fix(Sync.explain(err));
      }
    }
    const leave = async () => {
      setClass(null);
      joinCode = '';
      await sync();
      toast('You left the class');
      leaveAccountPage();
    };
    const head = h('h1', { class: 'page-title' }, 'Your class');
    show(
      h('a', { class: 'back', href: '#/me' }, '← Me'),
      head,
      h(
        'p',
        { class: 'muted' },
        S.cls
          ? ['You are in ', h('strong', { text: S.clsName || S.cls }), ` (${S.cls}). To move to another class, type its code.`]
          : 'Type the code your teacher gave you. They will then see your progress.',
      ),
      h('form', { class: 'acct-form', novalidate: true, onsubmit: onSubmit }, f, msg, submit),
      S.cls ? h('button', { type: 'button', class: 'btn small ghost', style: 'color:var(--terra-ink)', onclick: leave }, 'Leave class') : null,
      h('p', { class: 'muted fine' }, 'Your teacher sees your name and progress (lessons, XP, which exercises you got right), not your email.'),
    );
    if (navFromApp) focusQuiet(head);
  }

  /* ── Class: every student's progress, for a teacher account ── */

  function whenText(day) {
    if (!day) return 'not started';
    const t = today();
    if (day === t) return 'today';
    if (day === addDays(t, -1)) return 'yesterday';
    const [y, m, d] = day.split('-').map(Number);
    const [ty, tm, td] = t.split('-').map(Number);
    const n = Math.round((new Date(ty, tm - 1, td) - new Date(y, m - 1, d)) / 864e5);
    return n > 0 && n < 14 ? `${n} days ago` : new Date(y, m - 1, d).toLocaleDateString('en-GB', { day: 'numeric', month: 'short' });
  }
  // The exercises with the most wrong answers, over one or more records.
  function hardest(Ds, k) {
    const agg = new Map();
    for (const D of Ds)
      for (const [id, r] of Object.entries(D.items)) {
        if (!r.w || !itemById.has(id)) continue;
        const a = agg.get(id) || { w: 0, who: 0 };
        // Each student's numbers are their own to write: cap one student's
        // weight, and rank by how many students stumbled first.
        a.w += Math.min(r.w, r.n || r.w, 20);
        a.who++;
        agg.set(id, a);
      }
    return [...agg.entries()].sort((x, y) => y[1].who - x[1].who || y[1].w - x[1].w).slice(0, k);
  }
  function hardList(pairs, many) {
    const plural = (n, w) => `${n} ${w}${n === 1 ? '' : 's'}`;
    return h(
      'ol',
      { class: 'hard' },
      pairs.map(([id, a]) => {
        const it = itemById.get(id);
        const home = itemHome.get(id);
        return h(
          'li',
          {},
          h('span', { class: 'kicker' }, `Unit ${home.unit.n} · ${home.lesson.title}`),
          h('div', { class: 'md', html: inline(it.prompt || it.title || id) }),
          h('small', { class: 'muted' }, many ? `${plural(a.w, 'wrong answer')} from ${plural(a.who, 'student')}` : plural(a.w, 'wrong answer')),
        );
      }),
    );
  }

  let classSeq = 0;
  async function viewClass() {
    setTab('me');
    const seq = ++classSeq;
    const focusHead = navFromApp;
    const back = h('a', { class: 'back', href: '#/me' }, '← Me');
    const head = h('h1', { class: 'page-title' }, 'Class');
    const stale = () => seq !== classSeq || location.hash !== '#/class';
    const put = (...kids) => {
      show(back, head, ...kids);
      if (focusHead) focusQuiet(head);
    };
    if (!acct) return put(h('p', {}, 'Sign in with a teacher account to see your classes.'));
    view.replaceChildren(back, head, h('p', { class: 'muted' }, 'Loading…'));
    let classes;
    let list;
    try {
      const uid = acct.uid;
      if (!(await authed((t) => Sync.isTeacher(t, uid))))
        return stale() || put(h('div', { class: 'box warn' }, 'Only a teacher account can have classes. Teachers are listed in the “teachers” collection of the Firebase project (see the README).'));
      classes = await authed((t) => Sync.myClasses(t, uid));
      list = classes.length ? await authed((t) => Sync.classStudents(t, classes.map((c) => c.code))) : [];
    } catch (e) {
      return stale() || put(h('div', { class: 'box warn' }, Sync.explain(e)));
    }
    if (stale()) return;

    const rows = list
      .map((st) => {
        const D = withTotals({ ...st.data });
        const days = Object.keys(pastDays(D.days)).sort();
        const acc = D.stats.answered ? Math.round((100 * D.stats.firstTry) / D.stats.answered) : null;
        return {
          uid: st.uid,
          cls: st.cls,
          name: D.name || st.name || 'No name',
          D,
          acc,
          last: days.length ? days[days.length - 1] : null,
          done: nodes.filter((n) => n.kind === 'lesson' && isDone(n.key, D)).length,
        };
      })
      .sort((a, b) => (b.last || '').localeCompare(a.last || '') || a.name.localeCompare(b.name));

    const open = (r) => {
      const mostWrong = hardest([r.D], 5);
      sheet({
        title: r.name,
        body: h(
          'div',
          { class: 'student-sheet' },
          h('pre', { class: 'summary', text: summaryText(r.D) }),
          // To check who this is: the student sees the same ID on their Me tab.
          h('p', { class: 'acct-id muted' }, 'Account ID ', h('code', { text: r.uid })),
          mostWrong.length ? h('h3', {}, 'Most wrong answers') : null,
          mostWrong.length ? hardList(mostWrong, false) : null,
        ),
        actions: [{ label: 'Close', kind: 'primary' }],
      });
    };
    const studentRow = (r) =>
      h(
        'button',
        { class: 'student', onclick: () => open(r) },
        h('span', { class: 'st-top' }, h('strong', { text: r.uid === acct.uid ? `${r.name} (you)` : r.name }), h('span', { class: 'muted', text: whenText(r.last) })),
        h('span', { class: 'st-bar', 'aria-hidden': 'true' }, h('span', { style: `width:${((100 * r.done) / lessonCount).toFixed(1)}%` })),
        h('span', { class: 'st-meta muted' }, `${r.done}/${lessonCount} lessons · ${streakNow(r.D)}-day streak · ${r.D.xp} XP${r.acc == null ? '' : ` · ${r.acc}% first try`}`),
      );

    // A new class gets a fresh code; students join with it or with its link.
    const newClass = () => {
      const nameIn = h('input', { class: 'name-in', type: 'text', maxlength: '60', placeholder: 'e.g. Lean seminar 2026', 'aria-label': 'Class name' });
      const note = h('p', { class: 'form-msg', role: 'alert' });
      let working = false;
      const close = sheet({
        title: 'New class',
        body: h('div', {}, h('p', { class: 'muted' }, 'Give it a name your students will recognise. It gets a code to share with them.'), nameIn, note),
        actions: [
          { label: 'Cancel' },
          {
            label: 'Create',
            kind: 'primary',
            run: () => {
              if (working) return false;
              const name = nameIn.value.trim().slice(0, 60);
              if (!name) {
                note.textContent = 'Give the class a name.';
                nameIn.focus();
                return false;
              }
              working = true;
              note.textContent = 'Creating…';
              authed((t) => Sync.createClass(t, acct.uid, name)).then(
                () => {
                  close();
                  viewClass();
                },
                (e) => {
                  working = false;
                  note.textContent = Sync.explain(e);
                },
              );
              return false;
            },
          },
        ],
      });
      nameIn.focus();
    };

    const link = (code) => `${location.href.split('#')[0]}#/join/${code}`;
    const count = (code) => rows.filter((r) => r.cls === code).length;
    const plural = (n, w) => `${n} ${w}${n === 1 ? '' : 's'}`;
    const classCard = (c) =>
      h(
        'div',
        { class: 'box class-card' },
        h('span', { class: 'kicker' }, plural(count(c.code), 'student')),
        h('h2', { text: c.name || 'Class' }),
        h('p', { class: 'class-code', 'aria-label': `Code: ${c.code.split('').join(' ')}` }, c.code),
        h('p', { class: 'muted fine' }, 'Students type this code when they make an account (or later under Me → Class), or open the invite link.'),
        h(
          'div',
          { class: 'row' },
          h('button', { class: 'btn small', onclick: () => copy(link(c.code), 'Invite link copied') }, 'Copy invite link'),
          navigator.share
            ? h('button', { class: 'btn small', onclick: () => navigator.share({ title: `Join ${c.name || 'my class'} on Lean Learn`, url: link(c.code) }).catch(() => {}) }, 'Share')
            : null,
        ),
      );

    const top = hardest(
      rows.map((r) => r.D),
      8,
    );
    const many = classes.length > 1;
    put(
      h(
        'div',
        { class: 'row class-bar' },
        h('span', { class: 'muted' }, classes.length ? `${plural(rows.length, 'student')}, latest first` : 'No classes yet'),
        h('button', { class: 'btn small', onclick: viewClass }, 'Refresh'),
        h('button', { class: 'btn small', onclick: newClass }, 'New class'),
      ),
      classes.length ? null : h('div', { class: 'box' }, 'Create a class to get a code for your students: they appear here once they join it.'),
      classes.map(classCard),
      classes.length && !rows.length ? h('div', { class: 'box' }, 'No students yet. Share the code or the invite link.') : null,
      many
        ? classes.map((c) =>
            rows.some((r) => r.cls === c.code)
              ? [h('h2', { class: 'class-head', text: c.name || c.code }), h('div', { class: 'class-list' }, rows.filter((r) => r.cls === c.code).map(studentRow))]
              : null,
          )
        : rows.length
          ? h('div', { class: 'class-list' }, rows.map(studentRow))
          : null,
      rows.length
        ? h(
            'div',
            { class: 'box' },
            h('h2', {}, 'Hardest exercises'),
            top.length ? h('p', { class: 'muted fine' }, 'The exercises most students got wrong.') : h('p', { class: 'muted' }, 'No wrong answers recorded yet.'),
            top.length ? hardList(top, true) : null,
          )
        : null,
    );
  }

  /* ═══════════════════════════ 5. The lesson runner ═══════════════════════════ */

  /* A lesson in progress is snapshotted after every step, so a reload (or iOS
     evicting the page while "Open in Lean" is in front) resumes where it was. */
  const RUN_KEY = 'leanlearn.run';
  function snapshot() {
    if (!run || run.phase === 'end') return;
    const queue = (run.phase === 'answer' && run.cur ? [run.cur] : []).concat(run.queue);
    try {
      localStorage.setItem(
        RUN_KEY,
        JSON.stringify({
          hash: run.hash,
          at: Date.now(),
          ids: run.items.map((x) => x.id),
          queue: queue.map((q) => [q.item.id, q.again ? 1 : 0]),
          total: run.total,
          progress: run.progress,
          hearts: run.hearts === Infinity ? -1 : run.hearts,
          mistakes: run.mistakes,
          answered: run.answered,
          firstTry: run.firstTry,
          started: run.started,
        }),
      );
    } catch {}
  }
  function clearSnapshot() {
    try {
      localStorage.removeItem(RUN_KEY);
    } catch {}
  }
  function takeSnapshot(hash) {
    try {
      const s = JSON.parse(localStorage.getItem(RUN_KEY) || 'null');
      if (!s || s.hash !== hash || !(Date.now() - s.at < 6 * 3600e3)) return null;
      const items = s.ids.map((id) => itemById.get(id));
      const queue = s.queue.map(([id, again]) => ({ item: itemById.get(id), again: !!again }));
      // The course may have been updated since; then start afresh.
      if (!queue.length || items.some((x) => !x) || queue.some((q) => !q.item)) return null;
      return { ...s, items, queue };
    } catch {
      return null;
    }
  }

  function startLesson(key) {
    const n = nodeByKey.get(key);
    if (!n || !isOpen(n)) return go('#/learn', true);
    const spec = { kind: n.kind, key, unit: n.unit, title: n.kind === 'review' ? `Unit ${n.unit.n} review` : n.lesson.title, hearts: HEARTS };
    const snap = takeSnapshot(location.hash);
    if (snap) return begin({ ...spec, items: snap.items, resume: snap });
    const items = n.kind === 'review' ? pickWeak(n.unit.lessons.flatMap((l) => graded(l.items)), REVIEW_SIZE) : n.lesson.items.slice();
    begin({ ...spec, items });
  }
  function startDrill(mode) {
    const spec = { kind: 'practice', key: `drill-${mode}`, title: mode === 'mistakes' ? 'Fix your mistakes' : 'Quick practice', hearts: Infinity };
    const snap = takeSnapshot(location.hash);
    if (snap) return begin({ ...spec, items: snap.items, resume: snap });
    const pool = mode === 'mistakes' ? mistakePool() : practicePool();
    if (!pool.length) return go('#/practice', true);
    begin({ ...spec, items: pickWeak(pool, PRACTICE_SIZE) });
  }

  function begin(spec) {
    closePopover();
    document.body.classList.add('in-lesson');
    const r = spec.resume;
    run = {
      ...spec,
      hash: location.hash,
      // Entered by a tap inside the app (so Back returns there), or by a link/reload?
      fromApp: spec.fromApp ?? navFromApp,
      queue: r ? r.queue : spec.items.map((item) => ({ item, again: false })),
      total: r ? r.total : spec.items.length,
      progress: r ? r.progress : 0,
      hearts: r ? (r.hearts < 0 ? Infinity : r.hearts) : spec.hearts,
      mistakes: r ? r.mistakes : 0,
      answered: r ? r.answered : 0,
      firstTry: r ? r.firstTry : 0,
      started: r ? r.started : Date.now(),
      cur: null,
      ctl: null,
      phase: 'answer',
    };
    delete run.resume;
    const bar = h('span');
    const hearts = h('span', { class: `hearts${run.hearts === Infinity ? ' infinite' : ''}`, role: 'img', 'aria-label': 'Hearts' });
    const ex = h('div', { class: 'lesson-inner' });
    const foot = h('div', { class: 'lesson-foot' });
    const body = h('div', { class: 'lesson-body' }, ex);
    const screen = h(
      'div',
      { class: 'lesson' },
      h(
        'div',
        { class: 'lesson-top' },
        h('button', { class: 'icon-btn', 'aria-label': 'Quit lesson', onclick: quitAsk }, '×'),
        h('div', { class: 'bar', role: 'progressbar', 'aria-label': 'Lesson progress', 'aria-valuemin': '0', 'aria-valuemax': '100' }, bar),
        hearts,
      ),
      body,
      foot,
    );
    run.el = { screen, bar, hearts, ex, foot, body };
    view.replaceChildren(screen);
    startViewportFit();
    drawHearts();
    if (r) toast('Picking up where you left off');
    next();
  }

  const hasStarted = () => run && run.phase !== 'end' && (run.progress > 0 || run.mistakes > 0);
  function quitAsk() {
    if (!hasStarted()) return leave();
    sheet({
      title: 'Leave this lesson?',
      body: h('p', {}, 'Your progress in this lesson will be lost.'),
      actions: [{ label: 'Keep going', kind: 'primary' }, { label: 'Leave', run: () => leave() }],
    });
  }
  function leave() {
    const r = run;
    const back = r?.kind === 'practice' ? '#/practice' : '#/learn';
    // Back on the path, centre whatever is next rather than the old position.
    if (r && r.kind !== 'practice') scrolledToCurrent = false;
    run = null;
    clearSnapshot();
    stopViewportFit();
    // Pop the lesson off the history rather than pushing a new page on top, so
    // the phone's Back never replays a finished lesson.
    if (r && r.fromApp && location.hash === r.hash) history.back();
    else go(back, true);
  }

  /* iOS keeps fixed elements under the on-screen keyboard; pin the lesson to
     the visual viewport so Check stays above it. */
  let vvOff = null;
  function startViewportFit() {
    const vv = window.visualViewport;
    if (!vv || vvOff) return;
    const st = document.documentElement.style;
    const fit = () => {
      st.setProperty('--vvh', `${vv.height}px`);
      st.setProperty('--vvt', `${vv.offsetTop}px`);
    };
    vv.addEventListener('resize', fit);
    vv.addEventListener('scroll', fit);
    fit();
    vvOff = () => {
      vv.removeEventListener('resize', fit);
      vv.removeEventListener('scroll', fit);
      st.removeProperty('--vvh');
      st.removeProperty('--vvt');
      vvOff = null;
    };
  }
  const stopViewportFit = () => vvOff && vvOff();

  function drawHearts() {
    const el = run.el.hearts;
    el.replaceChildren(svg(ICON.heart), run.hearts === Infinity ? '∞' : String(run.hearts));
    el.setAttribute('aria-label', run.hearts === Infinity ? 'Unlimited hearts' : `${run.hearts} hearts left`);
  }
  function drawBar() {
    const p = Math.round((100 * run.progress) / run.total);
    run.el.bar.style.width = `${p}%`;
    run.el.bar.parentElement.setAttribute('aria-valuenow', String(p));
  }
  // Move focus to the new content so a screen reader reads it; no visible ring.
  function focusQuiet(el) {
    if (!el) return;
    el.tabIndex = -1;
    el.classList.add('focus-target');
    el.focus({ preventScroll: true });
  }

  function next() {
    drawBar();
    if (!run.queue.length) return finish();
    const { item, again } = run.queue.shift();
    run.cur = { item, again };
    run.phase = 'answer';
    run.ctl = null;
    const ex = run.el.ex;
    ex.replaceChildren();
    ex.classList.remove('locked-ui');
    run.el.body.scrollTop = 0;
    snapshot();

    if (item.type === 'learn') {
      const title = h('h1', { text: item.title });
      ex.append(
        h(
          'div',
          { class: 'learn' },
          h('span', { class: 'kicker ex-kicker' }, 'New idea'),
          title,
          h('div', { class: 'md', html: md(item.text) }),
          item.code ? codeBlock(item.code) : null,
          item.goal ? goalBlock(item.goal) : null,
          item.lean ? h('p', { style: 'font-size:.85rem' }, leanLink(item.lean, 'Try it in Lean ↗')) : null,
        ),
      );
      footer(
        h(
          'button',
          {
            class: 'btn block primary',
            onclick: () => {
              if (!run || run.cur?.item !== item) return;
              run.progress++;
              next();
            },
          },
          'Continue',
        ),
      );
      focusQuiet(title);
      return;
    }

    const kicker = again ? h('span', { class: 'kicker ex-kicker again' }, 'Previous mistake') : h('span', { class: 'kicker ex-kicker' }, KICKER[item.type] || '');
    const prompt = h('div', { class: 'prompt md', html: md(item.prompt) });
    ex.append(kicker, prompt);
    const checkBtn = h('button', { class: 'btn block primary', disabled: true, onclick: check }, 'Check');
    const ready = (ok) => {
      checkBtn.disabled = !ok;
    };
    const R = RENDER[item.type];
    // Bind callbacks to this run, so a match that completes after the learner
    // has left (its settle is on a timer) cannot touch the next lesson.
    const me = run;
    run.ctl = R
      ? R(ex, item, ready, (res) => {
          if (run === me && me.phase === 'answer' && me.cur.item === item) settle(res);
        })
      : null;
    footer(checkBtn);
    if (!R) ex.append(h('p', {}, `Unknown exercise type “${item.type}”.`));
    focusQuiet(prompt);
  }
  const KICKER = { choice: 'Choose', blank: 'Fill the gaps', order: 'Build the proof', match: 'Match the pairs', type: 'Type it' };

  function footer(...kids) {
    const f = run.el.foot;
    f.className = 'lesson-foot';
    f.replaceChildren(h('div', { class: 'inner' }, kids));
  }

  function check() {
    if (!run || run.phase !== 'answer' || !run.ctl) return;
    settle(run.ctl.check());
  }

  function settle(res) {
    if (!run || run.phase !== 'answer') return;
    const { item, again } = run.cur;
    run.phase = 'feedback';
    run.el.ex.classList.add('locked-ui');
    run.el.ex.querySelectorAll('button').forEach((b) => (b.disabled = true));
    run.el.ex.querySelector('input')?.setAttribute('readonly', '');
    const first = !again;
    const clean = res.ok && !res.stumbled;
    if (first) {
      run.answered++;
      if (clean) run.firstTry++;
    }
    recordItem(item.id, clean, first);
    if (res.ok) {
      run.progress++;
      sfx.right();
      buzz(12);
    } else {
      run.mistakes++;
      run.queue.push({ item, again: true });
      sfx.wrong();
      buzz([40, 60, 40]);
      if (run.hearts !== Infinity) {
        run.hearts--;
        drawHearts();
        run.el.hearts.classList.remove('hit');
        void run.el.hearts.offsetWidth;
        run.el.hearts.classList.add('hit');
      }
    }
    save();
    snapshot();
    drawBar();
    const active = document.activeElement;
    if (active && active.blur && active.tagName === 'INPUT') active.blur();

    const praise = ['Correct', 'Exactly', 'Nicely done', 'Spot on', 'Q.E.D.', 'Well reasoned'];
    const title = res.ok ? (res.stumbled ? 'Got there' : praise[Math.floor(Math.random() * praise.length)]) : 'Not quite';
    const f = run.el.foot;
    f.className = `lesson-foot feedback${res.ok ? '' : ' wrong'}`;
    const cont = h('button', { class: 'btn block primary', onclick: afterFeedback }, 'Continue');
    const head = h(
      'h2',
      {},
      h('span', { class: 'mark', 'aria-hidden': 'true' }, res.ok ? '✓' : '×'),
      title,
      !res.ok && run.hearts !== Infinity ? h('span', { class: 'sr-only' }, `, ${run.hearts} ${run.hearts === 1 ? 'heart' : 'hearts'} left`) : null,
    );
    // Continue sits outside the scroller, so a long explanation can never push it off screen.
    f.replaceChildren(
      h(
        'div',
        { class: 'inner' },
        h(
          'div',
          { class: 'fb-scroll' },
          head,
          !res.ok && res.correct ? [h('div', { class: 'answer-label' }, 'Answer:'), res.correct] : null,
          item.explain ? h('div', { class: 'explain md', html: md(item.explain) }) : null,
          h(
            'div',
            { class: 'links' },
            item.lean ? leanLink(item.lean, 'Open in Lean ↗') : null,
            h(
              'a',
              {
                class: 'report',
                href: `mailto:${REPORT_TO}?subject=${encodeURIComponent(`Lean Learn: problem with ${item.id}`)}&body=${encodeURIComponent(`Exercise ${item.id}\n\nWhat looks wrong:\n`)}`,
              },
              'Report a problem',
            ),
          ),
        ),
        cont,
      ),
    );
    focusQuiet(head);
  }

  function afterFeedback() {
    if (!run || run.phase !== 'feedback') return;
    if (run.hearts <= 0) return failed();
    next();
  }

  const leanLink = (code, label) =>
    h('a', { href: LIVE_LEAN + encodeURIComponent(`import Mathlib\n\n${String(code).trim()}\n`), target: '_blank', rel: 'noopener' }, label);

  function finish() {
    run.phase = 'end';
    clearSnapshot();
    const secs = Math.round((Date.now() - run.started) / 1000);
    const acc = run.answered ? run.firstTry / run.answered : 1;
    // A stumble in a match counts against "perfect" exactly as it does against accuracy.
    const perfect = run.firstTry === run.answered;
    const bonus = perfect && run.kind !== 'practice';
    let xp = run.kind === 'review' ? 15 : 10;
    if (bonus) xp += 5;
    const { streakUp, goalHit } = award(xp);
    if (run.kind !== 'practice') {
      const prev = S.lessons[run.key] || { best: 0, times: 0 };
      S.lessons[run.key] = { done: true, best: Math.max(prev.best || 0, acc), times: (prev.times || 0) + 1, last: today() };
    }
    save();
    syncSoon();
    // Ask the browser not to evict our storage (Chrome grants it to installed apps).
    try {
      navigator.storage?.persist?.().catch(() => {});
    } catch {}
    renderStats();
    sfx.done();
    buzz([20, 40, 20]);

    const headline = run.kind === 'review' ? 'Unit review complete' : run.kind === 'practice' ? 'Practice complete' : 'Lesson complete';
    const notes = [];
    if (perfect) notes.push(h('p', {}, 'No mistakes.', bonus ? h('strong', {}, ' +5 bonus XP.') : null));
    if (streakUp) notes.push(h('p', { class: 'streak-note' }, `${S.streak.count}-day streak`));
    if (goalHit) notes.push(h('p', {}, `Daily goal of ${S.goal} XP reached.`));
    const head = h('h1', {}, headline);
    run.el.ex.classList.remove('locked-ui');
    run.el.ex.replaceChildren(
      h(
        'div',
        { class: 'done-screen' },
        h('div', { class: 'qed', 'aria-hidden': 'true' }, '∎'),
        head,
        h('p', { class: 'muted' }, run.title),
        h(
          'div',
          { class: 'tiles3' },
          h('div', { class: 'xp' }, h('span', { class: 'lbl' }, 'XP'), h('span', { class: 'val' }, `+${xp}`)),
          h('div', {}, h('span', { class: 'lbl' }, 'Accuracy'), h('span', { class: 'val' }, `${Math.round(acc * 100)}%`)),
          h('div', {}, h('span', { class: 'lbl' }, 'Time'), h('span', { class: 'val' }, `${Math.floor(secs / 60)}:${String(secs % 60).padStart(2, '0')}`)),
        ),
        notes,
      ),
    );
    run.el.bar.style.width = '100%';
    footer(h('button', { class: 'btn block primary', onclick: leave }, 'Continue'));
    focusQuiet(head);
  }

  function failed() {
    run.phase = 'end';
    clearSnapshot();
    syncSoon(); // the answers are recorded even though the lesson is not done
    const spec = { kind: run.kind, key: run.key, unit: run.unit, title: run.title, items: run.items, hearts: HEARTS, fromApp: run.fromApp };
    const unit = run.unit;
    const head = h('h1', {}, 'Out of hearts');
    run.el.ex.classList.remove('locked-ui');
    run.el.ex.replaceChildren(
      h(
        'div',
        { class: 'done-screen failed' },
        h('div', { class: 'qed', 'aria-hidden': 'true' }, '↯'),
        head,
        h('p', { class: 'muted' }, 'Every mistake is a step. Read the unit guide, then have another go: the exercises will be the same.'),
      ),
    );
    footer(
      h(
        'div',
        { class: 'row' },
        unit ? h('a', { class: 'btn', href: `#/guide/${unit.id}` }, 'Guide') : null,
        h('button', { class: 'btn primary', onclick: () => begin({ ...spec, items: spec.kind === 'review' ? shuffle(spec.items) : spec.items }) }, 'Try again'),
      ),
    );
    focusQuiet(head);
  }

  /* ── Exercise types. Each gets (container, item, ready(bool), settle(result))
        and returns { check() → {ok, correct?}, key?(n) }. ── */

  const extras = (it) => [it.code && it.type !== 'blank' ? codeBlock(it.code) : null, it.goal ? goalBlock(it.goal) : null];

  function exChoice(box, it, ready) {
    const order = it.keepOrder ? it.options.map((_, i) => i) : shuffle(it.options.map((_, i) => i));
    let sel = -1;
    const pick = (k) => {
      sel = k;
      btns.forEach((b, j) => b.setAttribute('aria-checked', String(j === k)));
      sfx.tap();
      ready(true);
    };
    const btns = order.map((oi, k) =>
      h('button', { class: 'option', role: 'radio', 'aria-checked': 'false', onclick: () => pick(k) }, h('span', { class: 'key', 'aria-hidden': 'true' }, k + 1), h('span', { class: 'txt', html: inline(it.options[oi]) })),
    );
    box.append(...extras(it).filter(Boolean), h('div', { class: 'options', role: 'radiogroup', 'aria-label': 'Options' }, btns));
    return {
      key: (n) => n >= 1 && n <= btns.length && pick(n - 1),
      check() {
        const ok = order[sel] === it.answer;
        btns[sel].classList.add(ok ? 'is-right' : 'is-wrong');
        if (!ok) btns[order.indexOf(it.answer)].classList.add('is-right');
        return { ok, correct: h('div', { class: 'md', html: md(it.options[it.answer]) }) };
      },
    };
  }

  function exBlank(box, it, ready) {
    const parts = it.code.split('___');
    const n = parts.length - 1;
    const filled = Array(n).fill(null);
    const slots = [];
    const pre = h('pre', { class: 'code' });
    parts.forEach((p, i) => {
      pre.insertAdjacentHTML('beforeend', hlLean(p));
      if (i < n) {
        const s = h('button', { class: 'slot', 'aria-label': `Gap ${i + 1}`, onclick: () => unfill(i) });
        slots.push(s);
        pre.append(s);
      }
    });
    const order = shuffle(it.bank.map((_, i) => i));
    const tiles = new Map();
    const bank = h(
      'div',
      { class: 'bank', 'aria-label': 'Tiles' },
      order.map((bi) => {
        const t = h('button', { class: 'tile', onclick: () => fill(bi) }, it.bank[bi]);
        tiles.set(bi, t);
        return t;
      }),
    );
    function fill(bi) {
      const i = filled.indexOf(null);
      if (i < 0) return;
      filled[i] = bi;
      sfx.tap();
      update();
    }
    function unfill(i) {
      if (filled[i] == null) return;
      filled[i] = null;
      sfx.tap();
      update();
    }
    function update() {
      const nx = filled.indexOf(null);
      slots.forEach((s, i) => {
        s.textContent = filled[i] == null ? '' : it.bank[filled[i]];
        s.classList.toggle('filled', filled[i] != null);
        s.classList.toggle('next', i === nx);
        s.setAttribute('aria-label', filled[i] == null ? `Gap ${i + 1}, empty` : `Gap ${i + 1}: ${it.bank[filled[i]]}. Tap to clear`);
      });
      tiles.forEach((t, bi) => t.classList.toggle('used', filled.includes(bi)));
      ready(nx < 0);
    }
    box.append(it.goal ? goalBlock(it.goal) : '', pre, bank);
    update();
    return {
      check() {
        const got = filled.map((bi) => it.bank[bi]);
        const ok = [it.answer, ...(it.accept || [])].some((a) => sameList(a, got));
        let html = '';
        parts.forEach((p, i) => {
          html += hlLean(p);
          if (i < n) html += `<span class="hl">${esc(it.answer[i])}</span>`;
        });
        return { ok, correct: h('pre', { class: 'code', html }) };
      },
    };
  }

  function exOrder(box, it, ready) {
    const all = [...it.lines.map((t) => ({ t, real: true })), ...(it.distractors || []).map((t) => ({ t, real: false }))];
    const want = it.lines.map((s) => s.trim());
    const order = shuffleAway(
      all.map((_, i) => i),
      (b) => sameList(b.slice(0, want.length).map((i) => all[i].t.trim()), want),
    );
    const built = [];
    const build = h('div', { class: 'build', 'aria-label': 'Your proof', 'aria-live': 'polite', style: `min-height:calc(${it.lines.length} * 3.25rem + 1rem)` });
    const tiles = new Map();
    const bank = h(
      'div',
      { class: 'order-bank', 'aria-label': 'Lines to place' },
      order.map((i) => {
        const t = h('button', { class: 'tile', onclick: () => add(i) }, all[i].t.trim());
        tiles.set(i, t);
        return t;
      }),
    );
    const indent = (s) => s.length - s.trimStart().length;
    // Nothing moves under the finger: placed lines leave a gap in the bank, and
    // the build area is tall enough for the whole proof from the start. Only
    // removing a line shifts the ones below it up, so a second tap at the same
    // spot within 350 ms (a double tap) is ignored there.
    let lastTap = { t: -1e9, y: -1e9 };
    const settled = (e) => {
      const t = performance.now();
      const y = e && e.detail ? e.clientY : NaN; // keyboard "clicks" have detail 0
      const bounce = t - lastTap.t < 350 && Math.abs(y - lastTap.y) < 24;
      lastTap = { t, y };
      return !bounce;
    };
    function add(i) {
      if (built.includes(i)) return;
      built.push(i);
      sfx.tap();
      draw();
    }
    function remove(k, e) {
      if (!settled(e)) return;
      built.splice(k, 1);
      sfx.tap();
      draw();
    }
    function draw() {
      build.replaceChildren(
        ...built.map((i, k) =>
          h('button', { class: 'tile', style: `padding-left:calc(0.75rem + ${indent(all[i].t)}ch)`, 'aria-label': `Line ${k + 1}: ${all[i].t.trim()}. Tap to remove`, onclick: (e) => remove(k, e) }, all[i].t.trim()),
        ),
      );
      tiles.forEach((t, i) => {
        const used = built.includes(i);
        t.classList.toggle('used', used);
        t.disabled = used;
      });
      ready(built.length > 0);
    }
    box.append(it.goal ? goalBlock(it.goal) : '', it.given ? codeBlock(it.given, 'given') : '', build, bank);
    draw();
    return {
      check() {
        const got = built.map((i) => all[i].t.trim());
        const ok = sameList(got, want) || (it.alt || []).some((a) => sameList(got, a.map((s) => s.trim())));
        const full = (it.given ? `${it.given.replace(/\s+$/, '')}\n` : '') + it.lines.join('\n');
        return { ok, correct: codeBlock(full) };
      },
    };
  }

  function exMatch(box, it, ready, settle) {
    const n = it.pairs.length;
    const L = shuffle([...Array(n).keys()]);
    const R = shuffle([...Array(n).keys()]);
    let selL = null;
    let selR = null;
    let matched = 0;
    let stumbles = 0;
    const lbtn = new Map();
    const rbtn = new Map();
    const mk = (side, i, map) => {
      const b = h('button', { class: 'tile', 'aria-pressed': 'false', html: inline(it.pairs[i][side]), onclick: () => tap(side, i) });
      map.set(i, b);
      return b;
    };
    function tap(side, i) {
      if (side === 0) selL = selL === i ? null : i;
      else selR = selR === i ? null : i;
      lbtn.forEach((b, k) => b.setAttribute('aria-pressed', String(k === selL)));
      rbtn.forEach((b, k) => b.setAttribute('aria-pressed', String(k === selR)));
      sfx.tap();
      if (selL == null || selR == null) return;
      const a = lbtn.get(selL);
      const b = rbtn.get(selR);
      if (selL === selR) {
        [a, b].forEach((x) => {
          x.classList.add('ok');
          x.setAttribute('aria-pressed', 'false');
          x.disabled = true;
        });
        matched++;
        buzz(8);
        announce(`Matched: ${a.textContent} with ${b.textContent}`);
        if (matched === n) setTimeout(() => settle({ ok: true, stumbled: stumbles > 0 }), 250);
      } else {
        stumbles++;
        buzz(30);
        announce('Not a pair');
        [a, b].forEach((x) => {
          x.classList.remove('bad');
          void x.offsetWidth;
          x.classList.add('bad');
          x.setAttribute('aria-pressed', 'false');
          setTimeout(() => x.classList.remove('bad'), 450);
        });
      }
      selL = selR = null;
    }
    box.append(
      h(
        'div',
        { class: 'match' },
        h('div', { class: 'col', role: 'group', 'aria-label': 'Left column' }, L.map((i) => mk(0, i, lbtn))),
        h('div', { class: 'col', role: 'group', 'aria-label': 'Right column' }, R.map((i) => mk(1, i, rbtn))),
      ),
    );
    ready(false);
    return { check: () => ({ ok: matched === n }) };
  }

  const SYMS = ['→', '←', '↔', '∀', '∃', '¬', '∧', '∨', '⟨', '⟩', '≤', '≥', '≠', '∈', '⊆', 'ℕ', 'ℤ', 'ℝ', '↦', '·', 'ε', 'δ', '⁻¹', '|'];
  const coarse = () => matchMedia('(pointer: coarse)').matches;
  function exType(box, it, ready) {
    const input = h('input', {
      class: 'type-in',
      type: 'text',
      inputmode: 'text',
      autocapitalize: 'off',
      autocomplete: 'off',
      autocorrect: 'off',
      spellcheck: 'false',
      enterkeyhint: 'go',
      placeholder: it.placeholder || 'Type your answer',
      'aria-label': 'Your answer',
    });
    input.addEventListener('input', () => {
      liveAbbrev(input);
      ready(input.value.trim().length > 0);
    });
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        if (input.value.trim()) check();
      }
    });
    const insert = (s) => {
      const a = input.selectionStart ?? input.value.length;
      const b = input.selectionEnd ?? a;
      input.value = input.value.slice(0, a) + s + input.value.slice(b);
      input.focus();
      try {
        input.setSelectionRange(a + s.length, a + s.length);
      } catch {}
      ready(input.value.trim().length > 0);
    };
    const bar = h(
      'div',
      { class: 'symbar', 'aria-label': 'Symbols' },
      SYMS.map((s) => h('button', { type: 'button', 'aria-label': `Insert ${s}`, onpointerdown: (e) => e.preventDefault(), onclick: () => insert(s) }, s)),
    );
    box.append(...extras(it).filter(Boolean), input, bar, h('p', { class: 'hint' }, 'Tip: as in Lean, ', h('code', {}, '\\to'), ' gives →, ', h('code', {}, '\\and'), ' gives ∧, ', h('code', {}, '\\R'), ' gives ℝ.'));
    if (!coarse()) setTimeout(() => input.focus(), 50);
    return {
      check() {
        const v = norm(input.value);
        const ok = [it.answer, ...(it.accept || [])].some((a) => norm(a) === v);
        input.value = expandAll(input.value);
        return { ok, correct: codeBlock(it.answer) };
      },
    };
  }

  const RENDER = { choice: exChoice, blank: exBlank, order: exOrder, match: exMatch, type: exType };

  // Keyboard: Enter checks/continues, 1–4 picks an option, Esc quits. A control
  // reached with Tab keeps its own Enter (so keyboard users can pick an option);
  // one that merely holds focus after a click does not.
  const kbFocus = (el) => {
    try {
      return el.matches(':focus-visible');
    } catch {
      return false;
    }
  };
  document.addEventListener('keydown', (e) => {
    if (!run || e.metaKey || e.ctrlKey || e.altKey) return;
    if ($('#sheet-root').children.length) return;
    const typing = e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement;
    if (e.key === 'Enter' && !typing) {
      const ctrl = e.target.closest?.('button, a[href]');
      if (ctrl && (ctrl.tagName === 'A' || kbFocus(ctrl))) return;
      const b = $('.lesson-foot .btn.primary:not(:disabled)');
      if (b && ctrl !== b) {
        e.preventDefault();
        b.click();
      }
    } else if (/^[1-9]$/.test(e.key) && !typing && run.phase === 'answer' && run.ctl?.key) run.ctl.key(+e.key);
    else if (e.key === 'Escape') quitAsk();
  });

  /* ═══════════════════════════ 6. Boot ═══════════════════════════ */

  // `replace` for redirects, so Back never lands on a page that bounces again.
  function go(hash, replace) {
    if (location.hash === hash) route();
    else if (replace) location.replace(hash);
    else location.hash = hash;
  }

  let navFromApp = false; // was this route reached by an in-app navigation?
  function route(e) {
    const m = (location.hash || '#/learn').match(/^#\/([a-z]+)(?:\/([\w-]+))?/);
    const [name, arg] = m ? [m[1], m[2]] : ['learn'];
    // Back (button or edge swipe) during a lesson: put the lesson back and ask,
    // exactly as the × does, instead of silently dropping it.
    if (hasStarted() && location.hash !== run.hash) {
      history.pushState(null, '', run.hash);
      quitAsk();
      return;
    }
    navFromApp = !!e;
    $('#sheet-root').replaceChildren();
    if (run) {
      run = null;
      clearSnapshot();
      stopViewportFit();
    }
    if (name !== 'lesson' && name !== 'drill') {
      document.body.classList.remove('in-lesson');
      renderStats();
    }
    document.body.dataset.view = name; // the snow falls only on the Learn tab
    applySeason(); // every navigation, so the theme starts on 1 December without a reload
    switch (name) {
      case 'lesson':
        return startLesson(arg);
      case 'drill':
        return startDrill(arg);
      case 'guide':
        viewGuide(arg);
        break;
      case 'calendar':
        viewCalendar();
        break;
      case 'practice':
        viewPractice();
        break;
      case 'ref':
        viewRef();
        break;
      case 'me':
        viewMe();
        break;
      case 'account':
        viewAccount(arg);
        break;
      case 'join':
        // An invite link: offer the code on the sign-up (or class) page, and
        // come back to Me afterwards, not to the link.
        joinCode = Sync.normCode(arg);
        acctFromApp = false;
        acctSwapping = true;
        return go(acct ? '#/account/class' : '#/account/signup', true);
      case 'class':
        viewClass();
        break;
      default:
        viewLearn();
    }
    if (name !== 'learn') window.scrollTo(0, 0);
  }

  function applyTheme() {
    const t = S.settings.theme;
    if (t === 'auto') document.documentElement.removeAttribute('data-theme');
    else document.documentElement.setAttribute('data-theme', t);
    const dark = t === 'dark' || (t === 'auto' && matchMedia('(prefers-color-scheme: dark)').matches);
    $('meta[name="theme-color"]')?.setAttribute('content', dark ? '#111213' : '#ffffff');
  }
  matchMedia('(prefers-color-scheme: dark)').addEventListener?.('change', applyTheme);

  window.addEventListener('beforeinstallprompt', (e) => {
    e.preventDefault();
    installEvent = e;
    if (run) return;
    if (/^#\/me/.test(location.hash)) viewMe();
    else if (!S.welcomed && !openPopover && /^(#\/learn)?$/.test(location.hash)) viewLearn();
  });
  window.addEventListener('appinstalled', () => {
    installEvent = null;
    installed = true;
    toast('Installed: open Lean Learn from your home screen');
    if (!run && /^#\/me/.test(location.hash)) viewMe();
  });
  window.addEventListener('hashchange', route);

  // Another tab, or the installed app, may have saved progress meanwhile: take
  // it rather than overwrite it with this tab's stale copy. Also catches the
  // streak and daily ring rolling over at midnight.
  function resync() {
    let raw = null;
    try {
      raw = localStorage.getItem(STORE_KEY);
    } catch {}
    const changed = raw !== lastRaw;
    if (changed) {
      S = load();
      applyTheme();
    }
    const newDay = applySeason();
    if (run) return;
    renderStats();
    // Redraw the page only if its data (or, in December, the day) changed, and
    // never under an open sheet (e.g. Restore, while the learner fetches the code
    // from another app).
    if ((changed || newDay) && !openPopover && !$('#sheet-root').children.length && /^(#\/(learn|practice|me|calendar))?$/.test(location.hash)) route();
  }
  window.addEventListener('storage', (e) => {
    if (e.key === STORE_KEY) resync();
    else if (e.key === DEC_KEY) applySeason(); // a door opened in another tab
    else if (e.key === ACCOUNT_KEY) {
      // Another tab signed in or out, or refreshed the token.
      const a = loadAccount();
      if (a && acct && a.uid === acct.uid) Object.assign(acct, a);
      else {
        acct = a;
        syncState.err = null;
        redraw();
      }
    }
  });
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') {
      resync();
      if (acct && Date.now() - syncState.tried > 20000) sync();
    } else if (acct && (S.owner !== acct.uid || unsent())) sync({ keepalive: true });
  });
  window.addEventListener('online', () => {
    if (acct) sync();
  });
  // iOS Safari only applies :active (the press-down) when a touch listener exists.
  document.addEventListener('touchstart', () => {}, { passive: true });

  if ('serviceWorker' in navigator && (location.protocol === 'https:' || location.hostname === 'localhost' || location.hostname === '127.0.0.1')) {
    window.addEventListener('load', () => navigator.serviceWorker.register('sw.js').catch(() => {}));
  }

  applyTheme();
  route();
  if (acct) {
    sync();
    checkTeacher();
  }
})();
