const CACHE = "omnia-mobile-shell-v10";
const APP_SHELL = "./";
const FILES = [
  APP_SHELL,
  "./styles.css",
  "./app.js",
  "./manifest.webmanifest",
  "./icons/omnia-192.png",
  "./icons/omnia-512.png"
];

self.addEventListener("install", event => {
  event.waitUntil(
    caches.open(CACHE).then(cache => cache.addAll(FILES))
  );
  self.skipWaiting();
});

self.addEventListener("activate", event => {
  event.waitUntil(
    caches.keys().then(keys =>
      Promise.all(
        keys
          .filter(key => key.startsWith("omnia-mobile-shell-") && key !== CACHE)
          .map(key => caches.delete(key))
      )
    )
  );
  self.clients.claim();
});

self.addEventListener("fetch", event => {
  const request = event.request;
  const url = new URL(request.url);

  if (request.method !== "GET" || url.origin !== self.location.origin) return;
  if (url.pathname.includes("/v1/") || url.pathname.endsWith("/health")) return;

  const isShellFile = FILES.some(
    file => new URL(file, self.registration.scope).pathname === url.pathname
  );
  if (!isShellFile && request.mode !== "navigate") return;

  event.respondWith(
    caches.match(request).then(cached => {
      if (cached) return cached;
      return fetch(request).catch(() => {
        if (request.mode === "navigate") {
          return caches.match(new URL(APP_SHELL, self.registration.scope));
        }
        throw new Error("Offline asset unavailable");
      });
    })
  );
});
