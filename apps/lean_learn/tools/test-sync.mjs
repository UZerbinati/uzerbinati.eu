// Property tests for the progress merge in sync.js (no network).
//   node tools/test-sync.mjs [seeds]
// 1. clean() is idempotent and survives hostile input.
// 2. merge() is a join: commutative, associative, idempotent.
// 3. Simulated devices earn XP offline and sync in random orders against a
//    compare-and-swap server, as app.js does: at the end every device shows
//    exactly the XP, answers and lessons earned anywhere, nothing twice.
// 4. A reset on one device wins everywhere; progress made signed out joins.
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const src = readFileSync(new URL('../sync.js', import.meta.url), 'utf8');
const ctx = { window: {}, fetch: () => Promise.reject(new Error('no network in tests')), URLSearchParams, console };
vm.createContext(ctx);
vm.runInContext(src, ctx);
const S = ctx.window.LeanSync;
// Objects made inside the vm have the vm's prototypes; compare by key-sorted JSON.
const eq = (a, b) => S.stable(a) === S.stable(b);

let failures = 0;
const fail = (msg) => {
  failures++;
  if (failures <= 20) console.log('  FAIL', msg);
};

// Deterministic PRNG so failures reproduce.
function rng(seed) {
  let s = seed >>> 0 || 1;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 2 ** 32);
}
const DAYS = Array.from({ length: 12 }, (_, i) => `2026-11-${String(10 + i).padStart(2, '0')}`);

function randomRecord(r, devs = ['a-web', 'b-app', 'c-web']) {
  const pick = (xs) => xs[Math.floor(r() * xs.length)];
  const ledger = {};
  for (const d of devs)
    if (r() < 0.7) {
      const days = {};
      for (const k of DAYS) if (r() < 0.3) days[k] = 5 + Math.floor(r() * 30);
      ledger[d] = { xp: Math.floor(r() * 400), a: Math.floor(r() * 50), f: Math.floor(r() * 40), days };
    }
  const lessons = {};
  for (const k of ['u1l1', 'u1l2', 'u1l3', 'u1r', 'u2l1']) if (r() < 0.5) lessons[k] = { done: r() < 0.8, best: Math.round(r() * 100) / 100, times: Math.floor(r() * 4), last: pick(DAYS) };
  const items = {};
  for (const k of ['i1', 'i2', 'i3', 'i4']) if (r() < 0.6) items[k] = { s: Math.floor(r() * 6), n: Math.floor(r() * 9), w: Math.floor(r() * 4), t: r() < 0.9 ? pick(DAYS) : null };
  return S.clean({
    epoch: r() < 0.8 ? 0 : pick([0, 100, 200]),
    ledger,
    lessons,
    items,
    streak: { count: Math.floor(r() * 5), last: r() < 0.7 ? pick(DAYS) : null },
    name: pick(['', 'Ada', 'Bo']),
    nameAt: Math.floor(r() * 3),
    goal: pick([10, 20, 30, 50]),
    goalAt: Math.floor(r() * 3),
    cls: pick(['', 'ABCD', 'K7QM2X', 'bad code']),
    clsName: pick(['', 'Lean', 'Seminar']),
    clsAt: Math.floor(r() * 3),
  });
}

/* 1. clean */
{
  const hostile = [
    null,
    42,
    'x',
    [],
    { ledger: { '__proto__': { xp: 5 }, 'bad id!': { xp: 1 }, ok: { xp: -3, a: 'x', f: Infinity, days: { 'not-a-day': 3, '2026-01-01': -1, '2026-01-02': 2.7 } } } },
    JSON.parse('{"lessons":{"__proto__":{"done":true}},"items":{"__proto__":{"s":3}},"streak":"x","goal":7,"name":42}'),
    { items: { a: { s: 99, n: -1, w: NaN, t: 'yesterday' } }, lessons: { l: { done: 'yes', best: 7, times: 1.5, last: 5 } } },
  ];
  for (const h of hostile) {
    let c;
    try {
      c = S.clean(h);
    } catch (e) {
      fail(`clean threw on ${JSON.stringify(h)}: ${e.message}`);
      continue;
    }
    if (!eq(S.clean(c), c)) fail(`clean not idempotent on ${JSON.stringify(h)}`);
    if (Object.getPrototypeOf(c.ledger) !== Object.getPrototypeOf({}) && Object.getPrototypeOf(c.ledger) !== ctx.Object?.prototype) {
      // vm objects: prototype is the context's Object.prototype, never user data.
      if (Object.getPrototypeOf(c.ledger) && 'xp' in Object.getPrototypeOf(c.ledger)) fail('clean let __proto__ set a prototype');
    }
    for (const part of ['ledger', 'lessons', 'items'])
      if (Object.prototype.hasOwnProperty.call(c[part], '__proto__')) fail(`clean kept a __proto__ key in ${part}`);
  }
  const c = S.clean(hostile[4]);
  if (!eq(Object.keys(c.ledger), ['ok'])) fail(`clean kept bad ledger ids: ${Object.keys(c.ledger)}`);
  if (!eq(c.ledger.ok, { xp: 0, a: 0, f: 0, days: { '2026-01-02': 2 } })) fail(`clean ledger entry: ${JSON.stringify(c.ledger.ok)}`);
}

/* 2. merge is a join */
const seeds = Number(process.argv[2]) || 400;
for (let seed = 1; seed <= seeds; seed++) {
  const r = rng(seed);
  const a = randomRecord(r);
  const b = randomRecord(r);
  const c = randomRecord(r);
  const ab = S.merge(a, b);
  if (!eq(ab, S.merge(b, a))) fail(`seed ${seed}: merge not commutative`);
  if (!eq(S.merge(ab, c), S.merge(a, S.merge(b, c)))) fail(`seed ${seed}: merge not associative`);
  if (!eq(S.merge(ab, ab), ab)) fail(`seed ${seed}: merge not idempotent`);
  if (!eq(S.merge(ab, a), ab) && a.epoch <= ab.epoch) {
    // Absorption: merging in an input again changes nothing.
    fail(`seed ${seed}: merge(merge(a,b), a) != merge(a,b)`);
  }
}

/* 3. devices syncing at random against a compare-and-swap server */
function simulate(seed, { devices = 3, steps = 300, resetAt = -1 } = {}) {
  const r = rng(seed * 7919);
  const server = { doc: null, version: 0 };
  const truth = { xp: 0, a: 0, f: 0, lessons: new Set(), epoch: 0 };
  const devs = Array.from({ length: devices }, (_, i) => ({ id: `d${i}-web`, state: S.clean({}), owner: 'u1' }));
  let day = 0;

  function award(dev, xp, a, f) {
    const e = (dev.state.ledger[dev.id] ||= { xp: 0, a: 0, f: 0, days: {} });
    e.xp += xp;
    e.a += a;
    e.f += f;
    e.days[DAYS[day]] = (e.days[DAYS[day]] || 0) + xp;
    // A device that has not yet heard of a reset earns into the old epoch,
    // which the reset discards when the device next syncs: by design.
    if (dev.state.epoch !== truth.epoch) return false;
    truth.xp += xp;
    truth.a += a;
    truth.f += f;
    return true;
  }
  // The app's syncOnce, minus the network: read, merge, write if unchanged since.
  function sync(dev) {
    for (let tries = 0; tries < 4; tries++) {
      const remote = server.doc && { data: JSON.parse(server.doc), version: server.version };
      const local = S.clean(dev.state);
      const next = remote ? S.merge(local, S.clean(remote.data)) : local;
      dev.state = JSON.parse(JSON.stringify(next));
      if (remote && eq(next, S.clean(remote.data))) return;
      // Another device may write between our read and our write.
      if (r() < 0.15 && remote) {
        const other = devs[Math.floor(r() * devs.length)];
        if (other !== dev) sync(other);
      }
      if ((remote ? remote.version : 0) !== server.version) continue;
      server.doc = JSON.stringify(next);
      server.version++;
      return;
    }
  }

  for (let step = 0; step < steps; step++) {
    const dev = devs[Math.floor(r() * devs.length)];
    const x = r();
    if (step === resetAt) {
      // Reset on this device: new epoch, nothing kept; truth restarts.
      dev.state = S.clean({ epoch: 1000 + step });
      truth.xp = truth.a = truth.f = 0;
      truth.lessons = new Set();
      truth.epoch = 1000 + step;
      sync(dev);
    } else if (x < 0.45) {
      const lesson = `u1l${1 + Math.floor(r() * 3)}`;
      const counts = award(dev, 10 + (r() < 0.5 ? 5 : 0), 6, Math.floor(r() * 6));
      dev.state.lessons[lesson] = { done: true, best: 1, times: 1, last: DAYS[day] };
      if (counts) truth.lessons.add(lesson);
    } else if (x < 0.8) sync(dev);
    else if (x < 0.85 && day < DAYS.length - 1) day++;
  }
  // Two rounds bring everyone up to date.
  for (let k = 0; k < 2; k++) for (const d of devs) sync(d);

  const want = S.stable({ xp: truth.xp, a: truth.a, f: truth.f });
  for (const d of devs) {
    const t = S.tally(d.state.ledger);
    const got = S.stable({ xp: t.xp, a: t.stats.answered, f: t.stats.firstTry });
    if (got !== want) fail(`simulate seed ${seed}${resetAt >= 0 ? ' (reset)' : ''}: ${d.id} has ${got}, expected ${want}`);
    const done = Object.keys(d.state.lessons).filter((k) => d.state.lessons[k].done).sort();
    if (!eq(done, [...truth.lessons].sort())) fail(`simulate seed ${seed}: ${d.id} lessons ${done} vs ${[...truth.lessons].sort()}`);
    if (!eq(d.state, devs[0].state)) fail(`simulate seed ${seed}: devices disagree after syncing`);
    const sumDays = Object.values(t.days).reduce((s, v) => s + v, 0);
    if (sumDays !== t.xp) fail(`simulate seed ${seed}: days sum ${sumDays} != xp ${t.xp}`);
  }
}
for (let seed = 1; seed <= Math.ceil(seeds / 4); seed++) simulate(seed);
for (let seed = 1; seed <= Math.ceil(seeds / 8); seed++) simulate(seed, { resetAt: 150 });

/* 4. streak and adoption */
{
  const days = { '2026-11-10': 10, '2026-11-11': 10, '2026-11-13': 15, '2026-11-14': 10 };
  const s = S.streakFrom(days, { count: 1, last: '2026-11-14' });
  if (!eq(s, { count: 2, last: '2026-11-14' })) fail(`streakFrom: ${JSON.stringify(s)}`);
  const long = S.streakFrom(days, { count: 400, last: '2026-11-14' });
  if (long.count !== 400) fail('streakFrom ignored a longer stored streak with the same last day');
  // Signed-out progress joins an account that was reset: app.js equalises epochs first.
  const account = S.clean({ epoch: 500, ledger: { 'x-web': { xp: 30, a: 3, f: 3, days: { '2026-11-12': 30 } } } });
  const anon = S.clean({ epoch: 0, ledger: { 'y-app': { xp: 20, a: 2, f: 1, days: { '2026-11-12': 20 } } } });
  const e = Math.max(anon.epoch, account.epoch);
  const joined = S.merge({ ...anon, epoch: e }, { ...account, epoch: e });
  if (S.tally(joined.ledger).xp !== 50) fail(`adoption: joined xp ${S.tally(joined.ledger).xp}, expected 50`);
  // Without equalising, the older epoch would be dropped: that is the reset rule.
  if (S.tally(S.merge(anon, account).ledger).xp !== 30) fail('reset rule: newer epoch should replace older');
}

/* 5. size: a heavy year of use stays far below the 400 kB the rules allow */
{
  const ledger = {};
  for (let d = 0; d < 6; d++) {
    const days = {};
    for (let i = 0; i < 370; i++) days[`2026-${String(1 + (i % 12)).padStart(2, '0')}-${String(1 + (i % 28)).padStart(2, '0')}${i}`.slice(0, 10)] = 50;
    ledger[`dev${d}abcdefgh-app`] = { xp: 99999, a: 9999, f: 9999, days };
  }
  const items = Object.fromEntries(Array.from({ length: 320 }, (_, i) => [`u8l3-${String(i).padStart(2, '0')}`, { s: 3, n: 40, w: 12, t: '2026-11-25' }]));
  const lessons = Object.fromEntries(Array.from({ length: 32 }, (_, i) => [`u${i}l1`, { done: true, best: 0.9166666666666666, times: 30, last: '2026-11-25' }]));
  const size = JSON.stringify(S.clean({ ledger, items, lessons, name: 'x'.repeat(60) })).length;
  console.log(`record size, six devices and a full year: ${(size / 1024).toFixed(1)} kB`);
  if (size > 200000) fail(`record too large: ${size}`);
}

console.log(failures ? `${failures} failure(s)` : `merge ok: ${seeds} random triples, ${Math.ceil(seeds / 4) + Math.ceil(seeds / 8)} simulated classes`);
process.exit(failures ? 1 : 0);
