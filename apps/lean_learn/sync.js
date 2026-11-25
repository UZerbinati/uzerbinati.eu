/* Lean Learn: accounts and progress sync, over Firebase's REST APIs.
 *
 * There is no Firebase SDK: signing in is one POST to Identity Toolkit, and a
 * learner's progress is one Firestore document, students/{uid}, read and
 * written over Firestore's REST API with the learner's ID token. The security
 * rules (tools/firestore.rules) let each learner read and write only their own
 * document, and let a teacher (a uid listed in the teachers collection) read
 * them all. The API key below is meant to be public; the rules guard the data.
 *
 * Progress is merged, never overwritten, so a phone and a laptop (or Safari and
 * the Home Screen app, which on iPhone have separate storage) can each be used
 * offline and then sync. The merge is a join (commutative, associative,
 * idempotent), so the order in which devices sync does not matter:
 * - XP, XP per day and answer counts are kept per device, in `ledger`. A device
 *   only ever adds to its own entry, so merging takes the larger of each number
 *   entry by entry: nothing is counted twice and nothing is lost. The totals the
 *   app shows are sums over devices (`tally`).
 * - Lessons: done if done anywhere; best score and counts are maxima.
 * - Exercises: the most recent record's strength wins; counts are maxima.
 * - Name, daily goal and class: the most recent change wins.
 * - Reset starts a new `epoch`; a newer epoch replaces an older one outright.
 *
 * This file is also loaded by tools/test-sync.mjs, outside the browser.
 */
(() => {
  'use strict';

  const FIREBASE = {
    apiKey: 'AIzaSyCfBMs68r8RMT12MZv1dxE59GS1rPmIWbU',
    projectId: 'uzerbinati-e7503',
  };
  const KEEP_DAYS = 370; // daily XP older than a year is never shown
  const GOALS = [10, 20, 30, 50];
  // Class codes: 4–12 capital letters and digits (tools/firestore.rules checks the same).
  const CODE = /^[A-Z0-9]{4,12}$/;
  const normCode = (s) =>
    String(s || '')
      .toUpperCase()
      .replace(/[^A-Z0-9]/g, '');
  // A new code: six characters, none that look alike (0/O, 1/I/L).
  function newCode() {
    const abc = 'ABCDEFGHJKMNPQRSTUVWXYZ23456789';
    return Array.from(crypto.getRandomValues(new Uint8Array(6)), (b) => abc[b % abc.length]).join('');
  }

  /* ── The progress record: cleaning, tallying, merging ── */

  const isObj = (x) => x != null && typeof x === 'object' && !Array.isArray(x);
  const nat = (x) => (Number.isFinite(x) && x > 0 ? Math.floor(x) : 0);
  const DAY = /^\d{4}-\d{2}-\d{2}$/;
  const dayOr = (x) => (typeof x === 'string' && DAY.test(x) ? x : null);
  const laterDay = (a, b) => (a == null ? b : b == null ? a : a > b ? a : b);
  // Keys come from stored or downloaded JSON: never let one set a prototype.
  const entries = (o) => (isObj(o) ? Object.entries(o).filter(([k]) => k !== '__proto__') : []);

  function dayKey(d) {
    return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
  }
  function addDays(key, n) {
    const [y, m, d] = key.split('-').map(Number);
    return dayKey(new Date(y, m - 1, d + n));
  }

  function cleanDays(o) {
    const kept = entries(o)
      .filter(([k, v]) => DAY.test(k) && nat(v) > 0)
      .sort((a, b) => (a[0] < b[0] ? -1 : 1))
      .slice(-KEEP_DAYS);
    const out = {};
    for (const [k, v] of kept) out[k] = nat(v);
    return out;
  }
  function cleanLedger(o) {
    const out = {};
    for (const [dev, e] of entries(o)) {
      if (!/^[A-Za-z0-9_-]{1,40}$/.test(dev) || !isObj(e)) continue;
      out[dev] = { xp: nat(e.xp), a: nat(e.a), f: nat(e.f), days: cleanDays(e.days) };
    }
    return out;
  }
  function cleanLessons(o) {
    const out = {};
    for (const [k, r] of entries(o)) {
      if (!isObj(r)) continue;
      out[k] = {
        done: !!r.done,
        best: Number.isFinite(r.best) ? Math.max(0, Math.min(1, r.best)) : 0,
        times: nat(r.times),
        last: dayOr(r.last),
      };
    }
    return out;
  }
  function cleanItems(o) {
    const out = {};
    for (const [k, r] of entries(o)) {
      if (!isObj(r)) continue;
      out[k] = { s: Number.isFinite(r.s) ? Math.max(0, Math.min(5, r.s)) : 2, n: nat(r.n), w: nat(r.w), t: dayOr(r.t) };
    }
    return out;
  }
  // The synced part of the app's state, in a known shape whatever came in.
  function clean(d) {
    if (!isObj(d)) d = {};
    return {
      epoch: nat(d.epoch),
      ledger: cleanLedger(d.ledger),
      lessons: cleanLessons(d.lessons),
      items: cleanItems(d.items),
      streak: isObj(d.streak) ? { count: nat(d.streak.count), last: dayOr(d.streak.last) } : { count: 0, last: null },
      name: typeof d.name === 'string' ? d.name.trim().slice(0, 60) : '',
      nameAt: nat(d.nameAt),
      goal: GOALS.includes(d.goal) ? d.goal : 20,
      goalAt: nat(d.goalAt),
      cls: typeof d.cls === 'string' && CODE.test(d.cls) ? d.cls : '',
      clsName: typeof d.cls === 'string' && CODE.test(d.cls) && typeof d.clsName === 'string' ? d.clsName.trim().slice(0, 60) : '',
      clsAt: nat(d.clsAt),
    };
  }
  const SYNCED = ['epoch', 'ledger', 'lessons', 'items', 'streak', 'name', 'nameAt', 'goal', 'goalAt', 'cls', 'clsName', 'clsAt'];
  const pick = (S) => clean(Object.fromEntries(SYNCED.map((k) => [k, S[k]])));

  // Totals over devices: what the app shows as XP, the week chart, accuracy.
  function tally(ledger) {
    let xp = 0;
    let answered = 0;
    let firstTry = 0;
    const days = {};
    for (const e of Object.values(ledger)) {
      xp += e.xp;
      answered += e.a;
      firstTry += e.f;
      for (const [k, v] of Object.entries(e.days)) days[k] = (days[k] || 0) + v;
    }
    return { xp, days: cleanDays(days), stats: { answered, firstTry } };
  }

  // Every finished session awards XP, so the days with XP are the days the
  // streak counts. Count back from the last one; the stored streaks only matter
  // for a streak longer than the year of days kept.
  function streakFrom(days, ...hints) {
    const ks = Object.keys(days).filter((k) => days[k] > 0);
    if (!ks.length) return { count: 0, last: null };
    const last = ks.reduce(laterDay);
    let count = 0;
    for (let k = last; days[k] > 0; k = addDays(k, -1)) count++;
    for (const h of hints) if (h && h.last === last) count = Math.max(count, h.count);
    return { count, last };
  }

  const newer = (x, y, at, v) => (x[at] !== y[at] ? (x[at] > y[at] ? x : y) : String(x[v]) >= String(y[v]) ? x : y);

  function merge(a, b) {
    a = clean(a);
    b = clean(b);
    if (a.epoch !== b.epoch) {
      // A newer reset wins outright; its streak is still recomputed, as below,
      // so that merging the result again changes nothing.
      const w = a.epoch > b.epoch ? a : b;
      return { ...w, streak: streakFrom(tally(w.ledger).days, w.streak) };
    }

    const ledger = {};
    for (const dev of new Set([...Object.keys(a.ledger), ...Object.keys(b.ledger)])) {
      const x = a.ledger[dev];
      const y = b.ledger[dev];
      if (!x || !y) {
        ledger[dev] = x || y;
        continue;
      }
      const days = { ...x.days };
      for (const [k, v] of Object.entries(y.days)) days[k] = Math.max(days[k] || 0, v);
      ledger[dev] = { xp: Math.max(x.xp, y.xp), a: Math.max(x.a, y.a), f: Math.max(x.f, y.f), days: cleanDays(days) };
    }

    const lessons = {};
    for (const k of new Set([...Object.keys(a.lessons), ...Object.keys(b.lessons)])) {
      const x = a.lessons[k];
      const y = b.lessons[k];
      lessons[k] =
        x && y ? { done: x.done || y.done, best: Math.max(x.best, y.best), times: Math.max(x.times, y.times), last: laterDay(x.last, y.last) } : x || y;
    }

    // Strength (s) is not a counter, so it comes from the more recent record
    // (the later day; on the same day, the higher strength). The result keeps
    // exactly that record's (day, strength), which keeps the merge associative.
    const items = {};
    for (const k of new Set([...Object.keys(a.items), ...Object.keys(b.items)])) {
      const x = a.items[k];
      const y = b.items[k];
      if (!x || !y) {
        items[k] = x || y;
        continue;
      }
      const tx = x.t || '';
      const ty = y.t || '';
      const win = tx !== ty ? (tx > ty ? x : y) : x.s >= y.s ? x : y;
      items[k] = { s: win.s, n: Math.max(x.n, y.n), w: Math.max(x.w, y.w), t: win.t };
    }

    // A stored streak counts only if it ends on a day its own record has XP on
    // (always so for real data); otherwise the order of merges would matter.
    const hint = (x) => (x.streak.last && tally(x.ledger).days[x.streak.last] > 0 ? x.streak : null);
    const nm = newer(a, b, 'nameAt', 'name');
    const gl = newer(a, b, 'goalAt', 'goal');
    // Code and class name travel together, from the same record.
    const ck = (x) => `${x.cls}\u0000${x.clsName}`;
    const cw = a.clsAt !== b.clsAt ? (a.clsAt > b.clsAt ? a : b) : ck(a) >= ck(b) ? a : b;
    return {
      epoch: a.epoch,
      ledger,
      lessons,
      items,
      streak: streakFrom(tally(ledger).days, hint(a), hint(b)),
      name: nm.name,
      nameAt: nm.nameAt,
      goal: gl.goal,
      goalAt: gl.goalAt,
      cls: cw.cls,
      clsName: cw.clsName,
      clsAt: cw.clsAt,
    };
  }

  // Key-sorted JSON, to tell whether two records hold the same data.
  function stable(x) {
    if (Array.isArray(x)) return `[${x.map(stable).join(',')}]`;
    if (isObj(x))
      return `{${Object.keys(x)
        .sort()
        .map((k) => `${JSON.stringify(k)}:${stable(x[k])}`)
        .join(',')}}`;
    return JSON.stringify(x === undefined ? null : x);
  }

  /* ── Firebase over REST ── */

  const ID = 'https://identitytoolkit.googleapis.com/v1/accounts:';
  const TOKEN = 'https://securetoken.googleapis.com/v1/token';
  const DB = `https://firestore.googleapis.com/v1/projects/${FIREBASE.projectId}/databases/(default)/documents`;
  const KEY = `?key=${encodeURIComponent(FIREBASE.apiKey)}`;

  class SyncError extends Error {
    constructor(code, status) {
      super(code);
      this.code = code;
      this.status = status;
    }
  }

  // Identity Toolkit puts its code in `message` ("WEAK_PASSWORD : Password
  // should be…"); Firestore puts it in `status` ("PERMISSION_DENIED").
  async function call(url, { method = 'POST', body, form, token, kind = 'auth', keepalive = false } = {}) {
    const headers = {};
    let payload;
    if (token) headers.Authorization = `Bearer ${token}`;
    if (form) {
      headers['Content-Type'] = 'application/x-www-form-urlencoded';
      payload = new URLSearchParams(form).toString();
    } else if (body) {
      headers['Content-Type'] = 'application/json';
      payload = JSON.stringify(body);
    }
    // keepalive lets a save started as the app goes to the background finish,
    // but browsers cap such requests at 64 KB.
    const alive = keepalive && !!payload && payload.length < 60000;
    // A request on a dead connection can hang for minutes: give up after 20 s.
    // (On a frozen page the timer does not run, so a keepalive save still lands.)
    const ctl = typeof AbortController === 'function' ? new AbortController() : null;
    const timer = ctl ? setTimeout(() => ctl.abort(), 20000) : 0;
    let res;
    let data = null;
    try {
      try {
        res = await fetch(url, { method, headers, body: payload, cache: 'no-store', keepalive: alive, signal: ctl ? ctl.signal : undefined });
      } catch {
        throw new SyncError('NETWORK', 0);
      }
      try {
        data = await res.json();
      } catch {
        // A body cut off by the timeout must not pass for an empty answer.
        if (ctl && ctl.signal.aborted) throw new SyncError('NETWORK', 0);
      }
    } finally {
      clearTimeout(timer);
    }
    if (!res.ok) {
      // runQuery wraps its error in an array: [{ error: {…} }].
      const wrap = Array.isArray(data) ? data.find((x) => x && x.error) : data;
      const e = wrap && wrap.error;
      let code = '';
      if (typeof e === 'string') code = e;
      else if (e && kind === 'db') code = e.status || '';
      else if (e) code = String(e.message || '').split(/[\s:]/)[0] || e.status || '';
      throw new SyncError(code || `HTTP_${res.status}`, res.status);
    }
    return data || {};
  }

  const session = (r) => ({
    uid: r.localId,
    email: r.email,
    id: r.idToken,
    refresh: r.refreshToken,
    exp: Date.now() + (Number(r.expiresIn) || 3600) * 1000,
  });
  const signUp = async (email, password) => session(await call(`${ID}signUp${KEY}`, { body: { email, password, returnSecureToken: true } }));
  const signIn = async (email, password) => session(await call(`${ID}signInWithPassword${KEY}`, { body: { email, password, returnSecureToken: true } }));
  async function refresh(refreshToken) {
    const r = await call(`${TOKEN}${KEY}`, { form: { grant_type: 'refresh_token', refresh_token: refreshToken } });
    return { uid: r.user_id, id: r.id_token, refresh: r.refresh_token || refreshToken, exp: Date.now() + (Number(r.expires_in) || 3600) * 1000 };
  }
  // With email-enumeration protection on, this succeeds whether or not the
  // address has an account, so the app never learns which.
  const sendReset = (email) => call(`${ID}sendOobCode${KEY}`, { body: { requestType: 'PASSWORD_RESET', email } });
  const deleteUser = (idToken) => call(`${ID}delete${KEY}`, { body: { idToken } });

  const studentUrl = (uid) => `${DB}/students/${encodeURIComponent(uid)}`;
  function readDoc(doc) {
    const f = (doc && doc.fields) || {};
    let p = null;
    try {
      p = JSON.parse((f.progress && f.progress.stringValue) || 'null');
    } catch {}
    const uid = String(doc.name || '').split('/').pop();
    return { uid, name: (f.name && f.name.stringValue) || '', cls: (f.cls && f.cls.stringValue) || '', data: clean(p), updateTime: doc.updateTime || null };
  }
  async function getStudent(token, uid) {
    try {
      return readDoc(await call(studentUrl(uid), { method: 'GET', token, kind: 'db' }));
    } catch (e) {
      if (e.code === 'NOT_FOUND') return null;
      throw e;
    }
  }
  // Writes only if the document is still the version that was read (or still
  // absent), so two devices saving at once cannot overwrite each other: the
  // loser gets CONFLICT, reads again, merges again.
  const MAX_PROGRESS = 200000; // characters; tools/firestore.rules allows the same
  async function putStudent(token, uid, data, updateTime, keepalive) {
    const progress = JSON.stringify(data);
    // A real record is 20–60 kB; say so plainly rather than as a refusal.
    if (progress.length > MAX_PROGRESS) throw new SyncError('TOO_LARGE', 0);
    const pre = updateTime ? `currentDocument.updateTime=${encodeURIComponent(updateTime)}` : 'currentDocument.exists=false';
    const fields = { v: { integerValue: '1' }, name: { stringValue: data.name }, progress: { stringValue: progress } };
    // The class code also sits outside the record, where the rules can check
    // it and the teacher's query can find it.
    if (data.cls) fields.cls = { stringValue: data.cls };
    const body = { fields };
    try {
      const d = await call(`${studentUrl(uid)}?${pre}`, { method: 'PATCH', body, token, kind: 'db', keepalive });
      return d.updateTime || null;
    } catch (e) {
      if (['FAILED_PRECONDITION', 'ALREADY_EXISTS', 'NOT_FOUND', 'ABORTED'].includes(e.code)) throw new SyncError('CONFLICT', e.status);
      throw e;
    }
  }
  async function deleteStudent(token, uid) {
    try {
      await call(studentUrl(uid), { method: 'DELETE', token, kind: 'db' });
    } catch (e) {
      if (e.code !== 'NOT_FOUND') throw e;
    }
  }
  async function isTeacher(token, uid) {
    try {
      await call(`${DB}/teachers/${encodeURIComponent(uid)}`, { method: 'GET', token, kind: 'db' });
      return true;
    } catch (e) {
      if (e.code === 'NOT_FOUND' || e.code === 'PERMISSION_DENIED') return false;
      throw e;
    }
  }

  /* ── Classes: classes/{code} = { teacher: uid, name }. Anyone may look a code
        up (to join it); only a teacher may create one, and list their own. ── */

  const str = (f, k) => (f[k] && f[k].stringValue) || '';
  // Is this a class? No sign-in needed, so the sign-up form can check the code
  // before the account exists.
  async function getClass(code) {
    if (!CODE.test(code)) return null;
    try {
      const d = await call(`${DB}/classes/${code}`, { method: 'GET', kind: 'db' });
      const f = d.fields || {};
      return { code, name: str(f, 'name'), teacher: str(f, 'teacher') };
    } catch (e) {
      if (e.code === 'NOT_FOUND') return null;
      throw e;
    }
  }
  async function createClass(token, uid, name) {
    for (let tries = 0; tries < 4; tries++) {
      const code = newCode();
      const body = { fields: { teacher: { stringValue: uid }, name: { stringValue: name } } };
      try {
        await call(`${DB}/classes/${code}?currentDocument.exists=false`, { method: 'PATCH', body, token, kind: 'db' });
        return { code, name, teacher: uid };
      } catch (e) {
        if (e.code !== 'ALREADY_EXISTS' && e.code !== 'FAILED_PRECONDITION') throw e; // taken: draw again
      }
    }
    throw new SyncError('CODE_TAKEN', 409);
  }
  const query = async (token, structuredQuery) => {
    const rows = await call(`${DB}:runQuery`, { body: { structuredQuery }, token, kind: 'db' });
    const list = Array.isArray(rows) ? rows : [];
    // A query that fails part-way still answers 200, with the error as a row.
    const failed = list.find((r) => r && r.error);
    if (failed) throw new SyncError(failed.error.status || 'UNKNOWN', failed.error.code || 0);
    return list.filter((r) => r && r.document).map((r) => r.document);
  };
  const eq = (field, value) => ({ fieldFilter: { field: { fieldPath: field }, op: 'EQUAL', value: { stringValue: value } } });
  async function myClasses(token, uid) {
    const docs = await query(token, { from: [{ collectionId: 'classes' }], where: eq('teacher', uid) });
    return docs
      .map((d) => ({ code: String(d.name || '').split('/').pop(), name: str(d.fields || {}, 'name'), teacher: uid }))
      .sort((a, b) => a.name.localeCompare(b.name) || a.code.localeCompare(b.code));
  }
  // The students who joined any of these classes (Firestore takes up to 30
  // values in one IN filter).
  async function classStudents(token, codes) {
    const out = [];
    for (let i = 0; i < codes.length; i += 30) {
      const values = codes.slice(i, i + 30).map((c) => ({ stringValue: c }));
      const docs = await query(token, {
        from: [{ collectionId: 'students' }],
        where: { fieldFilter: { field: { fieldPath: 'cls' }, op: 'IN', value: { arrayValue: { values } } } },
      });
      for (const d of docs) out.push(readDoc(d));
    }
    return out;
  }

  // What to tell the learner, by error code.
  function explain(e) {
    const code = (e && e.code) || '';
    const msg = {
      NETWORK: 'No connection. Try again when you are online.',
      EMAIL_EXISTS: 'There is already an account with this email. Sign in instead.',
      INVALID_EMAIL: 'That email address does not look right.',
      MISSING_EMAIL: 'Type your email address.',
      MISSING_PASSWORD: 'Type your password.',
      WEAK_PASSWORD: 'Choose a password of at least 6 characters.',
      PASSWORD_DOES_NOT_MEET_REQUIREMENTS: 'That password is too weak: try a longer one.',
      INVALID_LOGIN_CREDENTIALS: 'Wrong email or password.',
      INVALID_PASSWORD: 'Wrong email or password.',
      EMAIL_NOT_FOUND: 'Wrong email or password.',
      TOO_MANY_ATTEMPTS_TRY_LATER: 'Too many attempts from this network. Try again later (it can take up to an hour), or use mobile data.',
      TOO_LARGE: 'Your progress record is too large to save online. Please tell your teacher.',
      USER_DISABLED: 'This account has been switched off.',
      USER_NOT_FOUND: 'This account no longer exists.',
      TOKEN_EXPIRED: 'Please sign in again.',
      INVALID_REFRESH_TOKEN: 'Please sign in again.',
      CREDENTIAL_TOO_OLD_LOGIN_AGAIN: 'Please sign in again.',
      OPERATION_NOT_ALLOWED: 'Accounts are switched off for this app.',
      PERMISSION_DENIED: 'The server refused: its access rules may not be set up yet.',
      CLASS_NOT_FOUND: 'That class code was not found. Check it with your teacher, or leave the field empty.',
      CODE_TAKEN: 'Could not make a new class code. Try again.',
      UNAUTHENTICATED: 'Please sign in again.',
      RESOURCE_EXHAUSTED: 'The server is busy. Try again later.',
      UNAVAILABLE: 'The server is not answering. Try again later.',
    }[code];
    return msg || `Something went wrong (${code || 'unknown error'}).`;
  }
  // Errors after which the saved sign-in can never work again.
  const signedOutBy = (e) => ['TOKEN_EXPIRED', 'INVALID_REFRESH_TOKEN', 'USER_DISABLED', 'USER_NOT_FOUND', 'INVALID_ID_TOKEN'].includes(e && e.code);

  window.LeanSync = {
    KEEP_DAYS,
    clean,
    cleanDays,
    pick,
    tally,
    streakFrom,
    merge,
    stable,
    SyncError,
    signUp,
    signIn,
    refresh,
    sendReset,
    deleteUser,
    getStudent,
    putStudent,
    deleteStudent,
    isTeacher,
    CODE,
    normCode,
    getClass,
    createClass,
    myClasses,
    classStudents,
    explain,
    signedOutBy,
  };
})();
