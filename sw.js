const CACHE = "omnia-mobile-shell-v100";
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

self.addEventListener("push", event => {
  let payload = {};
  try { payload = event.data ? event.data.json() : {}; } catch {
    payload = {body: event.data ? event.data.text() : "У вас новое уведомление."};
  }
  const title = payload.title || "OMNIA AI";
  const options = {
    body: payload.body || "Новое уведомление OMNIA.",
    icon: "./icons/omnia-192.png",
    badge: "./icons/omnia-192.png",
    data: {url: payload.url || "./"},
    tag: payload.tag || "omnia-push"
  };
  event.waitUntil(self.registration.showNotification(title, options));
});

self.addEventListener("notificationclick", event => {
  event.notification.close();
  const requested = new URL(event.notification.data?.url || "./", self.registration.scope);
  // Notifications may only navigate inside this installed OMNIA app.
  const target = requested.origin === self.location.origin &&
    requested.href.startsWith(self.registration.scope)
      ? requested.href
      : self.registration.scope;
  event.waitUntil(clients.matchAll({type:"window", includeUncontrolled:true}).then(async windows => {
    for (const client of windows) {
      if (client.url.startsWith(self.registration.scope) && "focus" in client) {
        // Reuse the existing app window, but do not leave it on a stale screen.
        try {
          if (client.url !== target && "navigate" in client) await client.navigate(target);
        } catch {
          // Focusing the app is still useful if the browser refuses navigation.
        }
        return client.focus();
      }
    }
    return clients.openWindow(target);
  }));
});
