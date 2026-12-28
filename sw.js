const CACHE = "omnia-mobile-shell-v124";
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
  try {
    const parsed = event.data ? event.data.json() : {};
    payload = parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : {};
  } catch {
    const text = event.data ? event.data.text() : "У вас новое уведомление.";
    payload = {body: typeof text === "string" ? text : "У вас новое уведомление."};
  }

  const safeText = (value, fallback, limit) =>
    typeof value === "string" && value.trim()
      ? value.trim().slice(0, limit)
      : fallback;
  const title = safeText(payload.title, "OMNIA AI", 100);
  const options = {
    body: safeText(payload.body, "Новое уведомление OMNIA.", 1000),
    icon: "./icons/omnia-192.png",
    badge: "./icons/omnia-192.png",
    data: {url: safeText(payload.url, "./", 2048)},
    tag: safeText(payload.tag, "omnia-push", 100)
  };
  event.waitUntil(self.registration.showNotification(title, options));
});

self.addEventListener("notificationclick", event => {
  event.notification.close();
  const scopeUrl = new URL(self.registration.scope);
  let requested;
  try {
    const requestedUrl = event.notification.data?.url;
    requested = new URL(
      typeof requestedUrl === "string" ? requestedUrl : "./",
      scopeUrl
    );
  } catch {
    requested = new URL("./", scopeUrl);
  }
  // Notifications may only navigate inside this installed OMNIA app scope.
  const target = requested.origin === scopeUrl.origin &&
    requested.pathname.startsWith(scopeUrl.pathname)
      ? requested.href
      : scopeUrl.href;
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
