import test from "node:test";
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import vm from "node:vm";

const source = await readFile(new URL("../sw.js", import.meta.url), "utf8");

function createWorker() {
  const handlers = new Map();
  const notifications = [];
  const opened = [];
  const scope = "https://omnia.example/app/";
  const workerClients = {
    matchAll: async () => [],
    openWindow: async url => {
      opened.push(url);
      return {url};
    }
  };
  const self = {
    location: {origin: "https://omnia.example"},
    registration: {
      scope,
      showNotification: async (title, options) => notifications.push({title, options})
    },
    clients: workerClients,
    addEventListener: (name, handler) => handlers.set(name, handler),
    skipWaiting: () => Promise.resolve()
  };
  vm.runInNewContext(source, {
    self,
    clients: workerClients,
    caches: {},
    URL,
    Promise,
    fetch
  });
  return {handlers, notifications, opened, scope};
}

test("push event safely handles JSON null and uses notification defaults", async () => {
  const worker = createWorker();
  let pending;
  worker.handlers.get("push")({
    data: {json: () => null, text: () => "null"},
    waitUntil: promise => { pending = promise; }
  });
  await pending;
  assert.equal(worker.notifications.length, 1);
  assert.equal(worker.notifications[0].title, "OMNIA AI");
  assert.equal(worker.notifications[0].options.body, "Новое уведомление OMNIA.");
  assert.equal(worker.notifications[0].options.data.url, "./");
});

test("push event bounds untrusted notification fields", async () => {
  const worker = createWorker();
  let pending;
  worker.handlers.get("push")({
    data: {json: () => ({
      title: "  " + "T".repeat(150),
      body: "B".repeat(1400),
      url: "U".repeat(3000),
      tag: "G".repeat(150)
    })},
    waitUntil: promise => { pending = promise; }
  });
  await pending;
  const {title, options} = worker.notifications[0];
  assert.equal(title.length, 100);
  assert.equal(options.body.length, 1000);
  assert.equal(options.data.url.length, 2048);
  assert.equal(options.tag.length, 100);
});

for (const invalidUrl of ["https://outside.example/phishing", "http://[invalid", "javascript:alert(1)"]) {
  test(`notification click falls back to app scope for invalid/outside URL: ${invalidUrl}`, async () => {
    const worker = createWorker();
    let pending;
    worker.handlers.get("notificationclick")({
      notification: {data: {url: invalidUrl}, close() {}},
      waitUntil: promise => { pending = promise; }
    });
    await pending;
    assert.deepEqual(worker.opened, [worker.scope]);
  });
}

test("notification click preserves a valid route inside the app scope", async () => {
  const worker = createWorker();
  let pending;
  worker.handlers.get("notificationclick")({
    notification: {data: {url: "https://omnia.example/app/history?from=push"}, close() {}},
    waitUntil: promise => { pending = promise; }
  });
  await pending;
  assert.deepEqual(worker.opened, ["https://omnia.example/app/history?from=push"]);
});
