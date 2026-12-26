const $ = (id) => document.getElementById(id);
const store = {
  read(key, fallback) { try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; } },
  write(key, value) { localStorage.setItem(key, JSON.stringify(value)); }
};
function renderMessages() {
  const messages = store.read("omnia.messages", []);
  $("messages").innerHTML = "";
  const intro = document.createElement("article");
  intro.className = "message assistant";
  intro.innerHTML = "<strong>OMNIA</strong><p>Локальный режим активен. Настоящая языковая модель пока не подключена.</p>";
  $("messages").append(intro);
  messages.forEach(item => {
    const el = document.createElement("article");
    el.className = "message " + (item.role === "user" ? "user" : "assistant");
    const name = document.createElement("strong");
    name.textContent = item.role === "user" ? "Вы" : "OMNIA";
    const p = document.createElement("p");
    p.textContent = item.text;
    el.append(name, p);
    $("messages").append(el);
  });
  $("messages").scrollTop = $("messages").scrollHeight;
}
$("chat-form").addEventListener("submit", event => {
  event.preventDefault();
  const text = $("prompt").value.trim();
  if (!text) return;
  const messages = store.read("omnia.messages", []);
  messages.push({role:"user", text, at:Date.now()});
  store.write("omnia.messages", messages);
  $("prompt").value = "";
  renderMessages();
});
function renderMemory() {
  const items = store.read("omnia.memory", []);
  $("memory-list").innerHTML = "";
  items.forEach((item, index) => {
    const el = document.createElement("div");
    el.className = "memory-item";
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "Удалить";
    remove.setAttribute("aria-label", "Удалить заметку");
    remove.addEventListener("click", () => {
      const next = store.read("omnia.memory", []);
      next.splice(index, 1);
      store.write("omnia.memory", next);
      renderMemory();
    });
    const content = document.createElement("span");
    content.textContent = item.text;
    el.append(remove, content);
    $("memory-list").append(el);
  });
}
$("memory-form").addEventListener("submit", event => {
  event.preventDefault();
  const text = $("memory-text").value.trim();
  if (!text) return;
  const items = store.read("omnia.memory", []);
  items.unshift({text, at:Date.now()});
  store.write("omnia.memory", items);
  $("memory-text").value = "";
  renderMemory();
});
document.querySelectorAll(".tab").forEach(button => button.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach(tab => tab.classList.toggle("active", tab === button));
  document.querySelectorAll(".view").forEach(view => view.hidden = view.id !== "view-" + button.dataset.view);
}));
$("clear-button").addEventListener("click", () => {
  if (!confirm("Удалить сообщения и заметки OMNIA на этом устройстве?")) return;
  localStorage.removeItem("omnia.messages");
  localStorage.removeItem("omnia.memory");
  renderMessages();
  renderMemory();
});
let installPrompt;
window.addEventListener("beforeinstallprompt", event => {
  event.preventDefault();
  installPrompt = event;
  $("install-button").hidden = false;
});
$("install-button").addEventListener("click", async () => {
  if (!installPrompt) return;
  installPrompt.prompt();
  await installPrompt.userChoice;
  installPrompt = null;
  $("install-button").hidden = true;
});
if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => navigator.serviceWorker.register("./sw.js").catch(() => {}));
}
renderMessages();
renderMemory();