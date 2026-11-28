/* Offline support for Lean Learn.
 *
 * Stale-while-revalidate: every request in this folder is answered from the
 * cache at once (so the app opens instantly, and on the Tube), while a fresh
 * copy is fetched in the background for next time. After a deploy, the first
 * launch still shows the old version and the second shows the new one; no
 * version bump is needed for that. Bump CACHE only to force-drop old files.
 *
 * Details that matter:
 * - The background fetch uses `cache: 'no-cache'`, so it revalidates with the
 *   server instead of taking GitHub Pages' 10-minute HTTP cache copy.
 * - Every navigation inside the scope (with or without index.html, with any
 *   query string) is stored and served under one key, the scope URL, so the
 *   app shell cannot fork into stale copies.
 * - The core files are installed all-or-nothing: a failed install keeps the
 *   previous worker and cache rather than half a new one.
 * - Requests to other origins (Firebase, for accounts and sync) are left alone.
 */
const CACHE = 'leanlearn-v1';
const CORE = ['./', 'app.css', 'app.js', 'sync.js', 'course/course.js', 'manifest.webmanifest'];
const OPTIONAL = [
  'course/u1.js',
  'course/u2.js',
  'course/u3.js',
  'course/u4.js',
  'course/u5.js',
  'course/u6.js',
  'course/u7.js',
  'course/u8.js',
  'course/u9.js',
  'course/u10.js',
  'course/december.js',
  'icons/icon.svg',
  'icons/icon-192.png',
  'icons/icon-512.png',
  'icons/apple-touch-icon.png',
];

const SCOPE = new URL(self.registration.scope);
const SHELL = SCOPE.href;

self.addEventListener('install', (e) => {
  e.waitUntil(
    caches
      .open(CACHE)
      .then(async (c) => {
        await c.addAll(CORE.map((u) => new Request(u, { cache: 'reload' })));
        await Promise.all(OPTIONAL.map((u) => c.add(new Request(u, { cache: 'reload' })).catch(() => {})));
      })
      .then(() => self.skipWaiting()),
  );
});

self.addEventListener('activate', (e) => {
  e.waitUntil(
    caches
      .keys()
      .then((keys) => Promise.all(keys.filter((k) => k.startsWith('leanlearn-') && k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  );
});

self.addEventListener('fetch', (e) => {
  const req = e.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== SCOPE.origin || !url.pathname.startsWith(SCOPE.pathname)) return;

  const isShell = req.mode === 'navigate' || url.pathname === SCOPE.pathname || url.pathname === `${SCOPE.pathname}index.html`;
  const key = isShell ? SHELL : url.origin + url.pathname;

  const update = fetch(key, { cache: 'no-cache', credentials: 'same-origin' }).then(async (res) => {
    if (res && res.ok && res.type === 'basic') {
      const c = await caches.open(CACHE);
      await c.put(key, res.clone());
    }
    return res;
  });
  e.waitUntil(update.catch(() => {}));

  e.respondWith(
    (async () => {
      const c = await caches.open(CACHE);
      const hit = await c.match(key);
      if (hit) return hit;
      try {
        return await update;
      } catch {
        return (isShell && (await c.match(SHELL))) || Response.error();
      }
    })(),
  );
});
