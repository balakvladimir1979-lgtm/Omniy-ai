const $ = (id) => document.getElementById(id);
const store = {
  read(key, fallback) { try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; } },
  write(key, value) { localStorage.setItem(key, JSON.stringify(value)); }
};
const config = () => store.read("omnia.server", {url:""});
const token = () => localStorage.getItem("omnia.session") || "";
const activeObjectContext = () => store.read("omnia.activeObject", null);
function saveActiveObjectContext(prompt, analysis, model) {
  const item = {prompt:String(prompt || "").slice(0,2000), analysis:String(analysis || "").slice(0,14000), model:String(model || "").slice(0,300), savedAt:Date.now()};
  if (item.analysis) store.write("omnia.activeObject", item);
}
function setStatus(text) { $("connection").textContent = text; }
function showApplication(authenticated) {
  $("login-screen").hidden = authenticated;
  document.querySelector("main").hidden = !authenticated;
  document.querySelector("footer").hidden = !authenticated;
}
async function syncChatHistory() {
  if (!config().url || !token()) return;
  try {
    const response = await fetch(config().url.replace(/\/$/, "") + "/v1/history", {
      headers:{"Authorization":"Bearer " + token()}
    });
    if (!response.ok) return;
    const data = await response.json();
    const localOnly = store.read("omnia.messages", []).filter(item => !item.serverSynced);
    const cutoff = Number(store.read("omnia.chat.startedAt", 0));
    const remote = (data.items || []).filter(item => !cutoff || Date.parse(item.created_at) >= cutoff).map(item => ({
      role:item.role, text:item.content, at:Date.parse(item.created_at), serverSynced:true
    }));
    store.write("omnia.messages", [...remote, ...localOnly].slice(-500));
    renderMessages();
  } catch {}
}
let loginInProgress = false;
async function performLogin(event) {
  if (event) event.preventDefault();
  if (loginInProgress) return;
  const url = $("login-server-url").value.trim().replace(/\/$/, "");
  const password = $("login-password").value;
  if (!url) { $("login-error").textContent = "Не указан адрес сервера."; return; }
  if (!password) { $("login-error").textContent = "Введите пароль в поле выше."; $("login-password").focus(); return; }

  loginInProgress = true;
  $("login-button").disabled = true;
  $("login-error").textContent = "Кнопка сработала. Связываюсь с сервером…";
  try {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 20000);
    let response;
    try {
      response = await fetch(url + "/v1/session", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({password}),
        signal: controller.signal
      });
    } finally {
      clearTimeout(timeout);
    }
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || "Сервер отклонил вход (HTTP " + response.status + ").");
    if (!data.access_token) throw new Error("Сервер ответил без токена входа.");
    store.write("omnia.server", {url});
    localStorage.setItem("omnia.session", data.access_token);
    $("login-password").value = "";
    $("server-url").value = url;
    $("server-state").textContent = "Сервер подключён. Сессия действует ограниченное время.";
    setStatus("ИИ подключён");
    showApplication(true);
    syncPersistentMemory();
    syncChatHistory();
    syncServerReminders();
    refreshTelegramStatus();
    refreshModulesStatus();
    loadLearningProposals();
    loadLearningDashboard();
    refreshPushStatus();
    cachePushPublicKey();
  } catch (error) {
    $("login-error").textContent = error.name === "AbortError"
      ? "Сервер не ответил за 20 секунд. Проверьте соединение."
      : (error.message || "Ошибка подключения к серверу.");
  } finally {
    loginInProgress = false;
    $("login-button").disabled = false;
  }
}
$("login-form").addEventListener("submit", performLogin);
// Явный обработчик нажатия: работает и в мобильных браузерах, где submit формы может не срабатывать.
$("login-button").addEventListener("click", performLogin);
function renderMessages() {
  const messages = store.read("omnia.messages", []);
  $("messages").innerHTML = "";
  const intro = document.createElement("article");
  intro.className = "message assistant";
  const connected = Boolean(config().url && token());
  intro.innerHTML = "<strong>OMNIA</strong><p>" + (connected
    ? "Сервер OMNIA подключён. Облачный ИИ, память и инструменты доступны в соответствующих разделах."
    : "Войдите в OMNIA, чтобы подключить защищённый сервер и облачную модель.") + "</p>";
  $("messages").append(intro);
  messages.forEach(item => {
    const el = document.createElement("article");
    el.className = "message " + (item.role === "user" ? "user" : "assistant");
    if (String(item.text || "").trim()) {
      const name = document.createElement("strong");
      name.textContent = item.role === "user" ? "Вы" : "OMNIA";
      const p = document.createElement("p");
      p.textContent = item.text;
      el.append(name, p);
    }
      if (item.role === "user" && (item.imagePreview || item.attachmentNames?.length)) {
      const gallery = document.createElement("div");
      gallery.className = "message-attachment-gallery";
      if (item.imagePreview) {
        const image = document.createElement("img");
        image.className = "message-attachment-thumb";
        image.src = item.imagePreview;
        image.alt = "Фото, отправленное в OMNIA";
        gallery.append(image);
      }
      (item.attachmentNames || []).forEach(filename => {
        const tile = document.createElement("div");
        tile.className = "message-file-chip";
        const icon = document.createElement("span");
        icon.textContent = /\.(pdf)$/i.test(filename) ? "📕" : /\.(doc|docx|rtf|txt|md)$/i.test(filename) ? "📄" : /\.(xls|xlsx|csv)$/i.test(filename) ? "📊" : /\.(ppt|pptx)$/i.test(filename) ? "📑" : "📎";
        const label = document.createElement("span");
        label.textContent = filename;
        tile.append(icon, label);
        gallery.append(tile);
      });
      el.append(gallery);
    }
    if (item.role === "user" && (item.hasImage || item.hasAttachment) && !item.isObjectScan) {
      const attachment = document.createElement("small");
      attachment.className = "message-attachment " + (item.deliveryState || "");
      attachment.textContent = item.deliveryState === "analyzed"
        ? "✓ Фото и файлы переданы ИИ · анализ получен"
        : item.deliveryState === "sending"
          ? "↗ Передаю вложения ИИ…"
          : item.deliveryState === "failed"
            ? "⚠ Передача не завершена"
            : "✓ Вложения добавлены к сообщению";
      el.append(attachment);
    }
    $("messages").append(el);
  });
  $("messages").scrollTop = $("messages").scrollHeight;
}
async function makeImageThumbnail(file) {
  if (!file || !file.type?.startsWith("image/")) return null;
  let bitmap = null;
  try {
    if (window.createImageBitmap) {
      bitmap = await createImageBitmap(file);
      const scale = Math.min(1, 260 / Math.max(bitmap.width, bitmap.height));
      const canvas = document.createElement("canvas");
      canvas.width = Math.max(1, Math.round(bitmap.width * scale));
      canvas.height = Math.max(1, Math.round(bitmap.height * scale));
      canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
      return canvas.toDataURL("image/jpeg", 0.68);
    }
  } catch {}
  finally { bitmap?.close?.(); }
  return null;
}
function clearComposerAfterSuccess() {
  $("prompt").value = "";
  if (chatImageInput) chatImageInput.value = "";
  if (chatFilesInput) chatFilesInput.value = "";
  selectedImageFile = null;
  selectedAttachmentFiles = [];
  selectedObjectScanMode = false;
  if (selectedImagePreviewUrl) URL.revokeObjectURL(selectedImagePreviewUrl);
  selectedImagePreviewUrl = null;
  attachmentPreviewUrls.forEach(url => URL.revokeObjectURL(url));
  attachmentPreviewUrls = [];
  renderAttachmentPreview();
  if (chatImageName) chatImageName.textContent = "Фото и файлы не выбраны";
}
function composerMatchesSnapshot(snapshot) {
  const currentFiles = Array.from(chatFilesInput?.files || []);
  return $("prompt").value === snapshot.prompt &&
    (selectedImageFile || null) === snapshot.image &&
    selectedAttachmentFiles.length === snapshot.attachments.length &&
    selectedAttachmentFiles.every((file, index) => file === snapshot.attachments[index]) &&
    (chatImageInput?.files?.[0] || null) === snapshot.imageInput &&
    currentFiles.length === snapshot.fileInputs.length &&
    currentFiles.every((file, index) => file === snapshot.fileInputs[index]);
}
async function sendChat(text, imageFile = null, attachmentNames = [], objectScan = false, submittedComposerSnapshot = null) {
  // Use the snapshot captured when Send was pressed, before async attachment extraction.
  // A late response must never clear a newer draft typed while the request was running.
  const composerSnapshot = submittedComposerSnapshot || {
    prompt: $("prompt").value,
    image: selectedImageFile || null,
    attachments: selectedAttachmentFiles.slice(),
    imageInput: chatImageInput?.files?.[0] || null,
    fileInputs: Array.from(chatFilesInput?.files || [])
  };
  const messages = store.read("omnia.messages", []);
  const userMessage = {role:"user", text:objectScan?"":text, at:Date.now(), hasImage:Boolean(imageFile), hasAttachment:attachmentNames.length > 0, attachmentNames, isObjectScan:Boolean(objectScan), deliveryState:(imageFile||attachmentNames.length)?"sending":"sent"};
  userMessage.imagePreview = await makeImageThumbnail(imageFile);
  messages.push(userMessage);
  store.write("omnia.messages", messages);
  renderMessages();
  if (!config().url || !token()) {
    messages.pop();
    store.write("omnia.messages",messages);
    renderMessages();
    setStatus("Нет подключения");
    const notice=document.createElement("p");
    notice.className="hint";
    notice.textContent="Нет подключения к серверу OMNIA. Проверьте адрес сервера и вход в систему.";
    $("messages").append(notice);
    return false;
  }
  $("send-button").disabled = true;
  setStatus(imageFile ? (objectScan ? "Сканирую предмет и проверяю маркировки…" : "Анализирую изображение…") : "ИИ отвечает…");
  try {
    let response;
    if (imageFile) {
      const dataUrl = await imageToDataUrl(imageFile);
      const comma = dataUrl.indexOf(",");
      if (comma < 0) throw new Error("Не удалось подготовить изображение для отправки.");
      const imageController=new AbortController();
      const imageTimeout=setTimeout(()=>imageController.abort(),120000);
      try{
        response=await fetch(config().url.replace(/\/$/,"")+(objectScan?"/v1/scan-object":"/v1/analyze-image"),{
          method:"POST",headers:{"Content-Type":"application/json","Authorization":"Bearer "+token()},
          body:JSON.stringify(objectScan
            ? {image_data:dataUrl.slice(comma+1),mime_type:dataUrl.slice(5,dataUrl.indexOf(";"))}
            : {image_data:dataUrl.slice(comma+1),mime_type:dataUrl.slice(5,dataUrl.indexOf(";")),
               prompt:text||"Опиши изображение подробно. Отдели видимые факты от предположений."}),
          signal:imageController.signal
        });
      }catch(error){
        if(error.name==="AbortError")throw new Error("Сервер не завершил анализ изображения за 120 секунд. Снимок не считается распознанным; повторите отправку.");
        throw error;
      }finally{clearTimeout(imageTimeout);}
    } else {
      const chatController = new AbortController();
      const chatTimeout = setTimeout(() => chatController.abort(), 55000);
      try {
        response = await fetch(config().url.replace(/\/$/, "") + "/v1/chat", {
          method:"POST",
          headers:{"Content-Type":"application/json","Authorization":"Bearer " + token()},
          signal:chatController.signal,
          body:JSON.stringify({messages:(() => {
            const selected = [];
            let remaining = 9000;
            for (const item of messages.slice(-10).reverse()) {
              const content = String(item.text || "");
              const clipped = content.length > remaining ? content.slice(-remaining) : content;
              if (clipped) { selected.unshift({role:item.role,content:clipped}); remaining -= clipped.length; }
              if (remaining <= 0) break;
            }
            return selected;
          })(),memory:(() => { const notes=store.read("omnia.memory", []).slice(0,8).map(item => String(item.text || "").slice(0,500)); const object=activeObjectContext(); if(object?.analysis) notes.unshift("АКТИВНЫЙ ОБЪЕКТ, РАНЕЕ ЗАГРУЖЕННЫЙ И УЖЕ ИССЛЕДОВАННЫЙ. Не проси повторно загрузить фото; отвечай по сохранённой карточке, пока пользователь не загрузит другой объект.\nИсходный запрос: "+String(object.prompt||"").slice(0,1000)+"\nРезультат анализа: "+String(object.analysis||"").slice(0,9000)+"\nМодель: "+String(object.model||"")); return notes.slice(0,9); })()})
        });
      } catch (error) {
        if (error.name === "AbortError") throw new Error("Ответ OMNIA не получен за 55 секунд. Проверьте доступность моделей и повторите запрос.");
        throw error;
      } finally { clearTimeout(chatTimeout); }
    }
    const data = await response.json().catch(() => ({}));
    if (response.status === 401) {
      localStorage.removeItem("omnia.session");
      throw new Error("Сессия закончилась. Войдите снова в настройках.");
    }
    if (!response.ok) throw new Error(data.detail || "Сервер не смог обработать запрос (HTTP " + response.status + ").");
    const reply = String(data.reply || data.analysis || "").trim();
    if (!reply) throw new Error("Модель вернула пустой ответ. Повторите запрос или выберите другое изображение.");
    if (imageFile) saveActiveObjectContext(text || (objectScan ? "Распознавание предмета" : "Анализ изображения"), reply, data.model || "");
    if (data.history_saved) userMessage.serverSynced = true;
    if (imageFile || attachmentNames.length) userMessage.deliveryState = "analyzed";
    if(imageFile) $("camera-state").textContent="Сервер вернул результат анализа ("+String(data.model||"модель не указана")+").";
    store.write("omnia.messages",messages);
    renderMessages();
    messages.push({role:"assistant",text:reply,at:Date.now(),serverSynced:Boolean(data.history_saved)});
    store.write("omnia.messages",messages);
    setStatus("ИИ подключён · " + String(data.model || "модель не указана"));
    renderMessages();
    loadLearningProposals();
    loadLearningDashboard();
    if (composerMatchesSnapshot(composerSnapshot)) clearComposerAfterSuccess();
    return true;
  } catch (error) {
    const latest=store.read("omnia.messages",[]);
    const lastMessage=latest[latest.length-1];
    if(lastMessage?.role==="user" && lastMessage.at===userMessage.at) lastMessage.deliveryState="failed";
    store.write("omnia.messages",latest);
    renderMessages();
    setStatus("Ошибка обработки");
    const notice = document.createElement("p");
    notice.className = "hint";
    notice.textContent = error.message || "Не удалось обработать запрос.";
    $("messages").append(notice);
    if (imageFile) $("camera-state").textContent = "Ошибка анализа: " + (error.message || "не удалось обработать снимок.");
    return false;
  } finally {
    $("send-button").disabled = false;
  }
}


// Chat composer bindings: these handlers were missing, so typing never reached the API.
async function imageToDataUrl(file) {
  if (!file) throw new Error("Выберите файл изображения или снимок камеры.");
  const extension = (file.name.split(".").pop() || "").toLowerCase();
  const mimeByExtension = {jpg:"image/jpeg",jpeg:"image/jpeg",png:"image/png",webp:"image/webp",gif:"image/gif",heic:"image/heic",heif:"image/heif",avif:"image/avif",tif:"image/tiff",tiff:"image/tiff",bmp:"image/bmp"};
  const detectedMime = file.type || mimeByExtension[extension] || "";
  if (!detectedMime.startsWith("image/") && !mimeByExtension[extension]) throw new Error("Неизвестный формат изображения. Поддерживаются JPG, PNG, WEBP, GIF, HEIC/HEIF, AVIF, TIFF и BMP.");
  if (file.size > 32 * 1024 * 1024) throw new Error("Файл больше 32 МБ. Выберите фото меньшего размера.");
  if (window.createImageBitmap) {
    let bitmap=null;
    try {
      bitmap = await createImageBitmap(file);
      let scale = Math.min(1, 2400 / Math.max(bitmap.width, bitmap.height));
      const canvas = document.createElement("canvas");
      const context = canvas.getContext("2d");
      if (!context) throw new Error("Не удалось подготовить снимок.");
      // Compress large phone/gallery images before base64 upload. The API accepts
      // at most 8 MiB of decoded image bytes; keep a safety margin for JSON transport.
      for (let attempt=0; attempt<7; attempt++) {
        canvas.width = Math.max(1, Math.round(bitmap.width * scale));
        canvas.height = Math.max(1, Math.round(bitmap.height * scale));
        context.clearRect(0,0,canvas.width,canvas.height);
        context.drawImage(bitmap,0,0,canvas.width,canvas.height);
        const quality=[0.88,0.82,0.76,0.70,0.64,0.58,0.52][attempt];
        const dataUrl=canvas.toDataURL("image/jpeg",quality);
        const encoded=dataUrl.slice(dataUrl.indexOf(",")+1);
        const decodedBytes=Math.floor(encoded.length*3/4);
        if(decodedBytes<=7*1024*1024) return dataUrl;
        scale*=0.82;
      }
      throw new Error("Не удалось уменьшить снимок до безопасного размера для отправки.");
    } catch (error) {
      if (error instanceof Error && (error.message.includes("подготовить") || error.message.includes("уменьшить"))) throw error;
    } finally {
      bitmap?.close?.();
    }
  }
  // If this browser cannot decode the format (for example HEIC), only pass the
  // original through when it is already within the server's 8 MiB limit.
  if (file.size > 8 * 1024 * 1024) throw new Error("Браузер не смог сжать это фото, а исходный файл больше 8 МБ. Сохраните его в JPG.");
  if (mimeByExtension[extension]) {
    return await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => {
        const value = String(reader.result);
        resolve(value.replace(/^data:application\/octet-stream;/, "data:" + detectedMime + ";"));
      };
      reader.onerror = () => reject(new Error("Не удалось прочитать файл из галереи."));
      reader.readAsDataURL(file);
    });
  }
  return await new Promise((resolve, reject) => {
    const image = new Image();
    const objectUrl = URL.createObjectURL(file);
    image.onload = () => {
      try {
        const scale = Math.min(1, 2560 / Math.max(image.naturalWidth, image.naturalHeight));
        const canvas = document.createElement("canvas");
        canvas.width = Math.max(1, Math.round(image.naturalWidth * scale));
        canvas.height = Math.max(1, Math.round(image.naturalHeight * scale));
        const context = canvas.getContext("2d");
        if (!context) throw new Error("Не удалось подготовить снимок.");
        context.drawImage(image, 0, 0, canvas.width, canvas.height);
        resolve(canvas.toDataURL("image/jpeg", 0.90));
      } catch (error) {
        reject(error instanceof Error ? error : new Error("Не удалось подготовить снимок."));
      } finally {
        URL.revokeObjectURL(objectUrl);
      }
    };
    image.onerror = () => {
      URL.revokeObjectURL(objectUrl);
      reject(new Error("Телефон не смог прочитать этот формат фото. Сохраните снимок как JPG или PNG и повторите."));
    };
    image.src = objectUrl;
  });
}
const chatForm = $("chat-form");
const chatImageInput = $("chat-image");
const chatFilesInput = $("chat-files");
const chatImageName = $("chat-image-name");
let selectedImageFile = null;
let selectedAttachmentFiles = [];
let selectedImagePreviewUrl = null;
let selectedObjectScanMode = false;
let attachmentPreviewUrls = [];
function renderAttachmentPreview() {
  const host=$("attachment-preview");
  if(!host)return;
  attachmentPreviewUrls.forEach(url=>URL.revokeObjectURL(url));
  attachmentPreviewUrls=[];
  host.replaceChildren();
  const files=[...(selectedImageFile?[selectedImageFile]:[]),...selectedAttachmentFiles];
  host.hidden=!files.length;
  files.forEach(file=>{
    const tile=document.createElement("div");tile.className="attachment-preview-item";
    if(file.type?.startsWith("image/")){
      const image=document.createElement("img");image.alt="Предпросмотр "+file.name;
      const url=URL.createObjectURL(file);attachmentPreviewUrls.push(url);image.src=url;tile.append(image);
    }else{
      const icon=document.createElement("span");icon.className="attachment-preview-icon";
      const ext=(file.name.split(".").pop()||"").toLowerCase();
      icon.textContent=ext==="pdf"?"📕":["doc","docx","rtf","txt","md"].includes(ext)?"📄":["xls","xlsx","csv"].includes(ext)?"📊":["ppt","pptx"].includes(ext)?"📑":"📎";
      tile.append(icon);
    }
    const name=document.createElement("span");name.className="attachment-preview-name";name.textContent=file.name;tile.append(name);
    const size=document.createElement("small");size.textContent=file.size<1024*1024?Math.max(1,Math.round(file.size/1024))+" КБ":(file.size/1024/1024).toFixed(1)+" МБ";tile.append(size);
    host.append(tile);
  });
}
function selectImage(file) {
  if (!file) return;
  const ext = (file.name.split(".").pop() || "").toLowerCase();
  const supportedExt = ["jpg","jpeg","png","webp","gif","heic","heif","avif","tif","tiff","bmp"];
  if (!file.type.startsWith("image/") && !supportedExt.includes(ext)) {
    $("camera-state").textContent = "Это не поддерживаемое изображение. Выберите JPG, PNG, WEBP, GIF, HEIC/HEIF, AVIF, TIFF или BMP.";
    return;
  }
  selectedImageFile = file;
  selectedObjectScanMode = true;
  $("prompt").value = "";
  if (selectedImagePreviewUrl) URL.revokeObjectURL(selectedImagePreviewUrl);
  selectedImagePreviewUrl = URL.createObjectURL(file);
  if (chatImageName) chatImageName.textContent = "Фото готово: " + file.name;
  renderAttachmentPreview();
  $("camera-state").textContent = "Фото готово к анализу. Можно добавить документы или отправить.";
  document.querySelector(".media-menu")?.removeAttribute("open");
  // Do not insert a hidden task or source-attribution request into the user's
  // composer. The image-analysis endpoint supplies its own internal vision task.
}
function selectAttachments(files) {
  const selected = Array.from(files || []);
  if (selected.length > 5) {
    $("camera-state").textContent = "За один запрос можно прикрепить не более 5 файлов.";
    return;
  }
  // Android's system file picker may return photos through the paperclip input.
  // Route image MIME types to the same vision pipeline as the dedicated photo picker;
  // never send an image to the document-text extractor.
  const images = selected.filter(file => file.type?.startsWith("image/") ||
    /\.(jpe?g|png|webp|gif|heic|heif|avif|tiff?|bmp)$/i.test(file.name));
  if (images.length > 1) {
    $("camera-state").textContent = "Пока можно прикрепить одно фото за сообщение. Выберите одно изображение и повторите.";
    return;
  }
  if (images.length) {
    selectedObjectScanMode = true;
    $("prompt").value = "";
    selectedImageFile = images[0];
    if (selectedImagePreviewUrl) URL.revokeObjectURL(selectedImagePreviewUrl);
    selectedImagePreviewUrl = URL.createObjectURL(selectedImageFile);
  }
  selectedAttachmentFiles = selected.filter(file => !images.includes(file));
  renderAttachmentPreview();
  if (chatImageName) {
    const names = [...(selectedImageFile ? [selectedImageFile.name] : []), ...selectedAttachmentFiles.map(file => file.name)];
    chatImageName.textContent = names.length ? "Прикреплено: " + names.join(", ") : "Файлы не выбраны";
  }
  $("camera-state").textContent = selectedImageFile
    ? "Фото прикреплено. Комментарий и фото будут переданы ИИ после нажатия «Отправить»."
    : selectedAttachmentFiles.length
      ? "Документы прикреплены. Нажмите «Отправить» — OMNIA прочитает их вместе с комментарием."
      : "Файлы не выбраны.";
  document.querySelector(".media-menu")?.removeAttribute("open");
}
async function extractAttachment(file) {
  const form = new FormData();
  form.append("file", file, file.name);
  const response = await fetch(config().url.replace(/\/$/, "") + "/v1/files/extract", {
    method:"POST", headers:{"Authorization":"Bearer " + token()}, body:form
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || ("Не удалось прочитать " + file.name));
  return "[Прикреплённый файл: " + data.filename + "]\n" + data.text +
    (data.truncated ? "\n[Текст файла сокращён до безопасного лимита.]" : "");
}

chatImageInput?.addEventListener("change", () => {
  const file = chatImageInput?.files?.[0];
  if (!file) {
    if (selectedObjectScanMode) {
      selectedObjectScanMode = false;
      liveCameraScanMode = false;
      $("camera-state").textContent = "Выбор фотографии отменён.";
    }
    return;
  }
  selectImage(file);
  if (selectedObjectScanMode) {
    $("camera-state").textContent = "Фото получено. Улучшаю кадр и проверяю маркировки…";
    chatForm?.requestSubmit();
  }
});
chatFilesInput?.addEventListener("change", () => selectAttachments(chatFilesInput.files));
let chatSubmissionInProgress = false;
chatForm?.addEventListener("submit", async event => {
  event.preventDefault();
  // Android keyboards and rapid taps can dispatch overlapping submit events.
  // Keep one request per composer state so a late response cannot clear a newer draft.
  if (chatSubmissionInProgress) return;
  chatSubmissionInProgress = true;
  try {
    const submittedComposerSnapshot = {
      prompt: $("prompt").value,
      image: selectedImageFile || null,
      attachments: selectedAttachmentFiles.slice(),
      imageInput: chatImageInput?.files?.[0] || null,
      fileInputs: Array.from(chatFilesInput?.files || [])
    };
    const prompt = submittedComposerSnapshot.prompt.trim();
    const imageFile = submittedComposerSnapshot.image || submittedComposerSnapshot.imageInput || null;
    const files = submittedComposerSnapshot.attachments.slice();
    if (!prompt && !imageFile && !files.length) {
      $("prompt").focus();
      setStatus("Напишите сообщение или прикрепите фото/файл");
      return;
    }
    $("send-button").disabled = true;
    let attachmentText = "";
    try {
      for (const file of files) {
        $("camera-state").textContent = "Читаю документ: " + file.name;
        attachmentText += "\n\n" + await extractAttachment(file);
      }
    } catch (error) {
      $("camera-state").textContent = "Ошибка чтения файла: " + (error.message || "неизвестная ошибка");
      return;
    }
    const fallbackPrompt = imageFile
      ? "Проанализируй фото: подробно опиши видимые объекты, надписи и детали. Отдели факты от предположений."
      : "Проанализируй прикреплённые материалы. Составь содержательный ответ и укажи, если данных недостаточно.";
    const fullPrompt = selectedObjectScanMode && imageFile
      ? prompt
      : [prompt || fallbackPrompt, attachmentText].filter(Boolean).join("\n\n").slice(0,47000);
    const names = selectedObjectScanMode && imageFile ? [] : files.map(file => file.name);
    if (imageFile && !(selectedObjectScanMode && imageFile)) names.unshift(imageFile.name);
    const sent = await sendChat(fullPrompt, imageFile, names, selectedObjectScanMode, submittedComposerSnapshot);
    if (!sent) {
      setStatus("Сообщение не отправлено. Черновик сохранён — исправьте ошибку и повторите отправку.");
    }
  } catch (error) {
    setStatus("Ошибка отправки");
    $("camera-state").textContent = error.message || "Не удалось отправить сообщение. Черновик сохранён.";
  } finally {
    chatSubmissionInProgress = false;
    $("send-button").disabled = false;
  }
});

// Compact live camera + on-device object detection. No cloud request is sent while searching.
let liveCameraStream = null, liveFrameBusy = false, cameraStarting = false, liveCameraScanMode = false;
let objectDetector = null, detectorLoading = false, detectorTimer = null, detectorActive = false;
let stableDetection = null, stableDetectionFrames = 0, lostDetectionFrames = 0, capturedCurrentObject = false;
const liveVideo = $("live-camera-preview"), cameraDeviceSelect = $("live-camera-device");
const detectionCanvas = $("scanner-detection-overlay");
const scannerOverlay = $("scanner-fullscreen");
let scannerZoom=1,targetScannerZoom=1,scannerOpticalZoom=1,lastOpticalZoomAt=0,lightCompensation=1,lastLightSample=0,scannerDetectorFrame=0,scannerSessionId=0,scannerRetryAfter=0,scannerMacroEnabled=true,scannerNoDetectionSince=0,scannerFallbackCaptured=false,scannerFallbackAttempts=0;
let scannerTargetCenterX=.5,scannerTargetCenterY=.5,scannerDesiredCenterX=.5,scannerDesiredCenterY=.5,scannerZoomAnimationFrame=0,scannerZoomLastFrame=0;
let scannerObjectLocked=false,scannerLockedDetection=null,scannerZoomLocked=false,scannerPendingTarget=null;
let scannerLastTrackedAt=0;
let scannerTemplateGray=null,scannerTemplateBox=null,scannerTemplateScale=0,scannerTemplateLastAt=0,scannerTemplateFailures=0;
const scannerCropCanvas=document.createElement("canvas");
let scannerSegmentationNotice="";
let interactiveSegmenter=null,segmenterLoading=false,interactiveSegmenterCpuOnly=false,maskTracker=null,maskTrackerLoading=false,maskTrackerDelegate="",maskTrackerRegistered=false,maskTrackerBusy=false,maskTrackerTimestamp=0,maskTrackerLostFrames=0,lastSegmentationAt=0,latestContour=null,latestMaskCanvas=null,previousMaskCanvas=null,maskTransitionStartedAt=0,latestMaskBounds=null,latestMaskAt=0,latestMaskDetection=null,scannerViewportSync=null,scannerSegmentationFailed=false,scannerSegmentationErrors=0,centerScanCandidate=null;
function cameraErrorText(error) {
  const name = error?.name || "";
  if (!window.isSecureContext) return "Камера доступна только по защищённому HTTPS-адресу.";
  if (["NotAllowedError","PermissionDeniedError"].includes(name)) return "Разрешите доступ к камере в настройках сайта и повторите.";
  if (["NotFoundError","DevicesNotFoundError"].includes(name)) return "Телефон не обнаружил камеру.";
  if (["NotReadableError","TrackStartError"].includes(name)) return "Камера занята другим приложением. Закройте его и повторите.";
  if (["OverconstrainedError","ConstraintNotSatisfiedError"].includes(name)) return "Этот режим камеры не поддерживается.";
  return "Не удалось открыть камеру: " + (error?.message || name || "неизвестная ошибка");
}
async function requestCamera(deviceId = "") {
  const media = navigator.mediaDevices;
  const attempts = deviceId
    ? [{audio:false,video:{deviceId:{exact:deviceId},width:{ideal:1920},height:{ideal:1080}}}]
    : [
      {audio:false,video:{facingMode:{ideal:"environment"},width:{ideal:1920},height:{ideal:1080}}},
      {audio:false,video:{facingMode:"environment"}},
      {audio:false,video:true}
    ];
  let lastError;
  for (const constraints of attempts) {
    try { return await media.getUserMedia(constraints); }
    catch (error) {
      lastError = error;
      if (["NotAllowedError","PermissionDeniedError","SecurityError"].includes(error.name)) throw error;
    }
  }
  throw lastError || new Error("Не удалось получить видеопоток.");
}
async function populateCameraDevices() {
  if (!navigator.mediaDevices?.enumerateDevices || !cameraDeviceSelect) return;
  try {
    const devices = (await navigator.mediaDevices.enumerateDevices()).filter(device => device.kind === "videoinput");
    cameraDeviceSelect.replaceChildren();
    devices.forEach((device,index) => {
      const option = document.createElement("option");
      option.value = device.deviceId;
      option.textContent = device.label || ("Камера " + (index+1));
      cameraDeviceSelect.append(option);
    });
    cameraDeviceSelect.hidden = devices.length < 2;
    $("live-camera-switch").hidden = devices.length < 2;
    const activeId = liveCameraStream?.getVideoTracks?.()[0]?.getSettings?.().deviceId;
    if (activeId) cameraDeviceSelect.value = activeId;
  } catch {}
}
function animateScannerZoom(timestamp){
  if(!liveCameraStream||!scannerOverlay?.classList.contains("is-open")){scannerZoomAnimationFrame=0;scannerZoomLastFrame=0;return;}
  const dt=scannerZoomLastFrame?Math.min(64,timestamp-scannerZoomLastFrame):16;
  scannerZoomLastFrame=timestamp;
  // Frame-rate independent easing: the preview follows the target continuously,
  // rather than jumping only when the slower object detector runs.
  const ease=1-Math.exp(-dt/430);
  scannerZoom+=(targetScannerZoom-scannerZoom)*ease;
  scannerTargetCenterX+=(scannerDesiredCenterX-scannerTargetCenterX)*ease;
  scannerTargetCenterY+=(scannerDesiredCenterY-scannerTargetCenterY)*ease;
  // Use layout dimensions, not transformed bounds: transformed bounds fed back into
  // translate make the zoom drift farther on every animation frame.
  const viewWidth=liveVideo.clientWidth||1;
  const viewHeight=liveVideo.clientHeight||1;
  const residualZoom=Math.max(1,scannerZoom/Math.max(1,scannerOpticalZoom));
  const shiftX=(.5-scannerTargetCenterX)*viewWidth*(residualZoom-1);
  const shiftY=(.5-scannerTargetCenterY)*viewHeight*(residualZoom-1);
  const transform="translate3d("+shiftX.toFixed(1)+"px,"+shiftY.toFixed(1)+"px,0) scale("+residualZoom.toFixed(3)+")";
  // Force the live optical preview transform above any legacy stylesheet rule.
  // Keep the mask canvas on the exact same transform so the contour remains registered.
  liveVideo.style.setProperty("transform-origin","center center","important");
  detectionCanvas.style.setProperty("transform-origin","center center","important");
  liveVideo.style.setProperty("transform",transform,"important");
  detectionCanvas.style.setProperty("transform",transform,"important");
  $("scanner-zoom-label").textContent="Зум "+scannerZoom.toFixed(1)+"×";
  scannerZoomAnimationFrame=requestAnimationFrame(animateScannerZoom);
}
function startScannerZoomAnimation(){
  if(scannerZoomAnimationFrame)cancelAnimationFrame(scannerZoomAnimationFrame);
  scannerZoomLastFrame=0;
  scannerZoomAnimationFrame=requestAnimationFrame(animateScannerZoom);
}
async function applyScannerOpticalZoom(track,requested){
  const range=track?.getCapabilities?.()?.zoom;
  if(!range||!Number.isFinite(Number(range.max))||typeof track?.applyConstraints!=="function")return false;
  const min=Number(range.min??1),max=Number(range.max);
  const target=Math.max(min,Math.min(max,Number(requested)||min));
  const current=Number(track.getSettings?.()?.zoom??scannerOpticalZoom??min);
  if(Math.abs(target-current)<.08){scannerOpticalZoom=current;return true;}
  // Step the physical lens zoom gradually; CSS interpolation fills the gaps.
  const next=Math.max(min,Math.min(max,current+Math.max(-.22,Math.min(.22,target-current))));
  try{
    await track.applyConstraints({advanced:[{zoom:next}]});
    scannerOpticalZoom=Number(track.getSettings?.()?.zoom??next);
    return true;
  }catch(error){
    console.debug("Optical camera zoom unavailable; retaining smooth digital zoom:",error);
    scannerOpticalZoom=1;
    return false;
  }
}
async function applyScannerFocus(track) {
  const caps=track?.getCapabilities?.() || {};
  const modes=Array.isArray(caps.focusMode)?caps.focusMode:[];
  // Keep the camera in continuous autofocus while the object moves. Locking
  // focusDistance to its maximum here pins focus at the nearest possible plane
  // and was making ordinary objects blurry; manual distances belong only in
  // the short focus-bracketing sequence at capture time.
  if(modes.includes("continuous")) {
    try {
      await track.applyConstraints({advanced:[{focusMode:"continuous"}]});
      $("scanner-focus-label").textContent=scannerMacroEnabled?"Макро: непрерывный автофокус":"Фокус: авто";
      return true;
    } catch {}
  }
  if(modes.includes("single-shot")) {
    try {
      await track.applyConstraints({advanced:[{focusMode:"single-shot"}]});
      $("scanner-focus-label").textContent="Фокус: авто";
      return true;
    } catch {}
  }
  $("scanner-focus-label").textContent=scannerMacroEnabled?"Макро: автофокус камеры":"Фокус: авто";
  return false;
}
async function toggleScannerMacro() {
  scannerMacroEnabled=!scannerMacroEnabled;
  const button=$("scanner-macro-toggle");
  if(button) button.textContent=scannerMacroEnabled?"🔬 Макро: вкл.":"🔬 Макро: авто";
  const options=Array.from(cameraDeviceSelect?.options || []);
  const macroCamera=options.find(option=>/macro|close.?up|tele.?macro|макро/i.test(option.textContent || ""));
  const activeId=liveCameraStream?.getVideoTracks?.()[0]?.getSettings?.().deviceId || "";
  if(scannerMacroEnabled && macroCamera?.value && macroCamera.value!==activeId) {
    cameraDeviceSelect.value=macroCamera.value;
    await startLiveCamera(macroCamera.value,liveCameraScanMode);
    $("camera-state").textContent="Переключаюсь на отдельную макрокамеру…";
    return;
  }
  if(!scannerMacroEnabled && macroCamera?.value && macroCamera.value===activeId) {
    await startLiveCamera("",liveCameraScanMode);
    return;
  }
  const track=liveCameraStream?.getVideoTracks?.()[0];
  if(track) await applyScannerFocus(track);
  $("camera-state").textContent=scannerMacroEnabled
    ?"Режим макро включён: использую доступный ближний фокус; если телефон не отдаёт макрообъектив, включится автофокус."
    :"Режим макро отключён: обычный автофокус камеры.";
}
async function loadObjectDetector() {
  if (objectDetector) return objectDetector;
  if (detectorLoading) {
    while (detectorLoading) await new Promise(resolve => setTimeout(resolve,100));
    return objectDetector;
  }
  detectorLoading = true;
  try {
    let vision=null, importError=null;
    const moduleUrls=[
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/vision_bundle.mjs",
      "https://unpkg.com/@mediapipe/tasks-vision@0.10.35/vision_bundle.mjs"
    ];
    for(const moduleUrl of moduleUrls) {
      try { vision=await import(moduleUrl); break; }
      catch(error) { importError=error; }
    }
    if(!vision) throw importError || new Error("Не удалось загрузить движок компьютерного зрения.");
    let fileset=null,wasmError=null;
    const wasmUrls=[
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm",
      "https://unpkg.com/@mediapipe/tasks-vision@0.10.35/wasm"
    ];
    for(const wasmUrl of wasmUrls) {
      try { fileset=await vision.FilesetResolver.forVisionTasks(wasmUrl); break; }
      catch(error) { wasmError=error; }
    }
    if(!fileset) throw wasmError || new Error("Не удалось загрузить WASM-движок сканера.");
    const modelAssetPath = "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite";
    try {
      objectDetector = await vision.ObjectDetector.createFromOptions(fileset,{
        baseOptions:{modelAssetPath,delegate:"GPU"},runningMode:"VIDEO",scoreThreshold:0.22,maxResults:12
      });
    } catch {
      objectDetector = await vision.ObjectDetector.createFromOptions(fileset,{
        baseOptions:{modelAssetPath,delegate:"CPU"},runningMode:"VIDEO",scoreThreshold:0.22,maxResults:12
      });
    }
    return objectDetector;
  } finally { detectorLoading = false; }
}
function isMaskForDetection(detection) {
  if(!detection?.boundingBox || !latestMaskDetection) return false;
  const a=detection.boundingBox,b=latestMaskDetection;
  const acx=a.originX+a.width/2,acy=a.originY+a.height/2;
  const bcx=b.originX+b.width/2,bcy=b.originY+b.height/2;
  const centerDistance=Math.hypot(
    (acx-bcx)/Math.max(1,liveVideo.videoWidth),
    (acy-bcy)/Math.max(1,liveVideo.videoHeight)
  );
  const widthDrift=Math.abs(a.width-b.width)/Math.max(1,a.width,b.width);
  const heightDrift=Math.abs(a.height-b.height)/Math.max(1,a.height,b.height);
  return centerDistance<.12 && widthDrift<.58 && heightDrift<.58;
}
function drawDetectedObject(detection) {
  if (!detectionCanvas || !liveVideo?.videoWidth) return;
  // The canvas is transformed together with the video. Its backing bitmap must use
  // untransformed layout dimensions, otherwise the contour is scaled twice.
  const width=Math.max(1,Math.round(detectionCanvas.clientWidth*devicePixelRatio)),height=Math.max(1,Math.round(detectionCanvas.clientHeight*devicePixelRatio));
  if(detectionCanvas.width!==width||detectionCanvas.height!==height){detectionCanvas.width=width;detectionCanvas.height=height;}
  const ctx=detectionCanvas.getContext("2d");ctx.clearRect(0,0,width,height);if(!detection)return;
  // Match object-fit: cover used by the fullscreen camera preview.
  const scale=Math.max(width/liveVideo.videoWidth,height/liveVideo.videoHeight);
  const offsetX=(width-liveVideo.videoWidth*scale)/2,offsetY=(height-liveVideo.videoHeight*scale)/2;
  const maskFresh=latestMaskMethod==="mask-tracker"&&latestMaskCanvas&&latestMaskBounds&&Date.now()-latestMaskAt<2100&&isMaskForDetection(detection);
  if(maskFresh){
    ctx.save();ctx.imageSmoothingEnabled=true;ctx.imageSmoothingQuality="high";
    const transition=Math.max(0,Math.min(1,(Date.now()-maskTransitionStartedAt)/220));
    ctx.shadowColor="#35ffd0";ctx.shadowBlur=24*devicePixelRatio;
    if(previousMaskCanvas&&transition<1){
      ctx.globalAlpha=.34*(1-transition);
      ctx.drawImage(previousMaskCanvas,offsetX,offsetY,liveVideo.videoWidth*scale,liveVideo.videoHeight*scale);
    }
    ctx.globalAlpha=1;
    ctx.drawImage(latestMaskCanvas,offsetX,offsetY,liveVideo.videoWidth*scale,liveVideo.videoHeight*scale);
    ctx.restore();
    if(transition>=1)previousMaskCanvas=null;
  }else{
    // Never draw a rectangle as a substitute for a missing pixel-accurate silhouette.
    return;
  }
  const category=detection.categories?.[0],label=(Number(category?.score)>0.01?(category?.categoryName||"Объект")+" · "+Math.round(category.score*100)+"%":"Силуэт");
  ctx.font="600 "+Math.max(12,13*devicePixelRatio)+"px system-ui";
  const labelWidth=ctx.measureText(label).width+18*devicePixelRatio,labelHeight=27*devicePixelRatio;
  const anchor=maskFresh?latestMaskBounds:detection.boundingBox;
  const ax=offsetX+(anchor.x??anchor.originX)*scale,ay=offsetY+(anchor.y??anchor.originY)*scale;
  const lx=Math.max(4,Math.min(width-labelWidth-4,ax)),ly=Math.max(4,ay-labelHeight-5);
  ctx.fillStyle="#0b241bef";ctx.fillRect(lx,ly,labelWidth,labelHeight);ctx.fillStyle="#eafff2";ctx.fillText(label,lx+9*devicePixelRatio,ly+18*devicePixelRatio);
}
async function loadInteractiveSegmenter(){
  if(interactiveSegmenter)return interactiveSegmenter;
  if(segmenterLoading){while(segmenterLoading)await new Promise(resolve=>setTimeout(resolve,100));return interactiveSegmenter;}
  segmenterLoading=true;
  try{
    let vision=null,lastError=null;
    for(const url of ["https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/vision_bundle.mjs","https://unpkg.com/@mediapipe/tasks-vision@0.10.35/vision_bundle.mjs"]){try{vision=await import(url);break;}catch(error){lastError=error;}}
    if(!vision)throw lastError||new Error("Модуль сегментации недоступен.");
    let fileset=null;
    for(const url of ["https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm","https://unpkg.com/@mediapipe/tasks-vision@0.10.35/wasm"]){try{fileset=await vision.FilesetResolver.forVisionTasks(url);break;}catch(error){lastError=error;}}
    if(!fileset)throw lastError||new Error("WASM сегментации недоступен.");
    const model="https://huggingface.co/litert-community/MediaPipe-InteractiveSegmenter-MagicTouch/resolve/main/interactive_segmentation.task";
    if(interactiveSegmenterCpuOnly){
      interactiveSegmenter=await vision.InteractiveSegmenter.createFromOptions(fileset,{baseOptions:{modelAssetPath:model,delegate:"CPU"}});
    }else{
      try{interactiveSegmenter=await vision.InteractiveSegmenter.createFromOptions(fileset,{baseOptions:{modelAssetPath:model,delegate:"GPU"}});}
      catch{interactiveSegmenter=await vision.InteractiveSegmenter.createFromOptions(fileset,{baseOptions:{modelAssetPath:model,delegate:"CPU"}});}
    }
    return interactiveSegmenter;
  }finally{segmenterLoading=false;}
}
async function fallbackInteractiveSegmenterToCpu(reason){
  if(interactiveSegmenterCpuOnly)return false;
  interactiveSegmenterCpuOnly=true;
  const failed=interactiveSegmenter;
  interactiveSegmenter=null;
  try{failed?.close?.();}catch{}
  try{
    await loadInteractiveSegmenter();
    scannerSegmentationErrors=0;
    scannerSegmentationFailed=false;
    $("scanner-phase").textContent="Резервный CPU · точный контур";
    $("camera-state").textContent="Графический ускоритель дал сбой ("+(reason||"ошибка обработки") + "). Переключилась на стабильную CPU-сегментацию.";
    return true;
  }catch(error){
    scannerSegmentationFailed=true;
    $("scanner-phase").textContent="Сегментация недоступна";
    $("camera-state").textContent="Не удалось запустить сегментацию даже на CPU. Автоматический снимок остановлен; ручная съёмка доступна.";
    console.warn("CPU segmentation fallback failed:",error);
    return false;
  }
}
async function loadMaskTracker(){
  if(maskTracker)return maskTracker;
  if(maskTrackerLoading){while(maskTrackerLoading)await new Promise(resolve=>setTimeout(resolve,100));return maskTracker;}
  maskTrackerLoading=true;
  try{
    let vision=null,lastError=null;
    for(const url of [
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/vision_bundle.mjs",
      "https://unpkg.com/@mediapipe/tasks-vision@1.5.0/vision_bundle.mjs"
    ]){
      try{vision=await import(url);break;}catch(error){lastError=error;}
    }
    if(!vision)throw lastError||new Error("Модуль видеоотслеживания не загружен.");
    if(typeof WebAssembly.promising!=="function")throw new Error("Браузер не поддерживает JSPI, необходимый для непрерывного видеоотслеживания.");
    if(typeof vision.FilesetResolver?.forMaskTracker!=="function"||!vision.MaskTracker){
      throw new Error("В этой версии браузерного движка нет API MaskTracker.");
    }
    let fileset=null;
    for(const url of [
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/wasm",
      "https://unpkg.com/@mediapipe/tasks-vision@1.5.0/wasm"
    ]){
      try{fileset=await vision.FilesetResolver.forMaskTracker(url);break;}catch(error){lastError=error;}
    }
    if(!fileset)throw lastError||new Error("Специализированный WASM MaskTracker недоступен.");
    const model="https://huggingface.co/litert-community/MediaPipe-MaskTracker-EdgeTAM/resolve/main/edgetam_S512_m2_fp16.task";
    const common={maskType:"OBJECT_MASKS",enableRoiTracking:true};
    try{
      // WebGPU is fastest when available; keep the exact same model and
      // segmentation contract when falling back to CPU/XNNPACK.
      maskTracker=await vision.MaskTracker.createFromOptions(fileset,{
        ...common,baseOptions:{modelAssetPath:model,delegate:"GPU"}
      });
      maskTrackerDelegate="GPU";
    }catch(gpuError){
      console.warn("MaskTracker GPU unavailable; trying CPU/XNNPACK:",gpuError);
      try{
        maskTracker=await vision.MaskTracker.createFromOptions(fileset,{
          ...common,baseOptions:{modelAssetPath:model,delegate:"CPU"}
        });
        maskTrackerDelegate="CPU";
      }catch(cpuError){
        maskTrackerDelegate="";
        throw new Error(
          "MaskTracker не запустился ни на GPU, ни на CPU. GPU: "+
          String(gpuError?.message||gpuError).replace(/[\\r\\n]+/g," ").slice(0,160)+
          "; CPU: "+String(cpuError?.message||cpuError).replace(/[\\r\\n]+/g," ").slice(0,160)
        );
      }
    }
    maskTrackerRegistered=false;maskTrackerTimestamp=0;maskTrackerLostFrames=0;
    return maskTracker;
  }finally{maskTrackerLoading=false;}
}
function updateContourFromTrackedMask(tracked){
  const mask=tracked?.mask;
  if(!mask||!liveVideo?.videoWidth)return null;
  const mw=Number(mask.width),mh=Number(mask.height),total=mw*mh;
  if(!Number.isInteger(mw)||!Number.isInteger(mh)||mw<2||mh<2||!Number.isSafeInteger(total)||total>16000000)return null;

  // MaskTracker on Web returns ImageData (opaque RGBA: white=object,
  // black=background). InteractiveSegmenter returns MPMask (single-channel
  // Float32Array). Handle both contracts explicitly rather than guessing
  // from a sparse sample of pixels.
  let data=null,channels=0,format="unknown",lastReadError=null;
  if(mask.data&&ArrayBuffer.isView(mask.data)){
    data=mask.data;
    if(data.length===total*4){channels=4;format="rgba";}
    else if(data.length===total){channels=1;format="single";}
  }
  if(!data&&typeof mask.getAsFloat32Array==="function"){
    try{const value=mask.getAsFloat32Array();if(ArrayBuffer.isView(value)&&value.length===total){data=value;channels=1;format="float";}}
    catch(error){lastReadError=error;}
  }
  if(!data&&typeof mask.getAsUint8Array==="function"){
    try{const value=mask.getAsUint8Array();if(ArrayBuffer.isView(value)&&value.length===total){data=value;channels=1;format="single";}}
    catch(error){lastReadError=error;}
  }
  if(!data&&typeof mask.getAsUint8ClampedArray==="function"){
    try{const value=mask.getAsUint8ClampedArray();if(ArrayBuffer.isView(value)&&value.length===total*4){data=value;channels=4;format="rgba";}}
    catch(error){lastReadError=error;}
  }
  if(!data||!channels){
    console.warn("Unsupported MediaPipe mask buffer:",{width:mw,height:mh,length:data?.length,error:lastReadError});
    return null;
  }

  const isFloat=format==="float"||data instanceof Float32Array||data instanceof Float64Array;
  const threshold=isFloat?0.44:128;
  const binary=new Uint8Array(total);
  let minX=mw,minY=mh,maxX=-1,maxY=-1,area=0;
  for(let y=0;y<mh;y++){
    for(let x=0;x<mw;x++){
      const at=y*mw+x,base=at*channels;
      // For MaskTracker ImageData, RGB is an opaque white-on-black object mask.
      // Alpha is intentionally ignored: the API specifies it as opaque.
      const value=channels===4
        ? Math.max(Number(data[base]),Number(data[base+1]),Number(data[base+2]))
        : Number(data[base]);
      if(!Number.isFinite(value)||value<threshold)continue;
      binary[at]=1;area++;
      if(x<minX)minX=x;if(x>maxX)maxX=x;if(y<minY)minY=y;if(y>maxY)maxY=y;
    }
  }
  const fraction=area/total;
  if(!area||maxX<minX||maxY<minY||fraction<0.0005||fraction>0.97){
    console.warn("MediaPipe mask contains no plausible object region:",{format,fraction});
    return null;
  }

  // Remove isolated speckles before extracting the real pixel boundary.
  const cleaned=new Uint8Array(total);
  for(let y=Math.max(1,minY);y<Math.min(mh-1,maxY+1);y++){
    for(let x=Math.max(1,minX);x<Math.min(mw-1,maxX+1);x++){
      const at=y*mw+x;
      if(!binary[at])continue;
      let neighbours=0;
      for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++)if(binary[at+dy*mw+dx])neighbours++;
      if(neighbours>=3)cleaned[at]=1;
    }
  }
  let cleanArea=0,cMinX=mw,cMinY=mh,cMaxX=-1,cMaxY=-1;
  for(let y=0;y<mh;y++)for(let x=0;x<mw;x++)if(cleaned[y*mw+x]){
    cleanArea++;if(x<cMinX)cMinX=x;if(x>cMaxX)cMaxX=x;if(y<cMinY)cMinY=y;if(y>cMaxY)cMaxY=y;
  }
  if(cleanArea<Math.max(12,total*0.00035)||cMaxX<cMinX||cMaxY<cMinY)return null;

  const raw=document.createElement("canvas");raw.width=mw;raw.height=mh;
  const rawCtx=raw.getContext("2d");if(!rawCtx)return null;
  const out=rawCtx.createImageData(mw,mh),px=out.data;
  for(let y=cMinY;y<=cMaxY;y++)for(let x=cMinX;x<=cMaxX;x++){
    const at=y*mw+x;if(!cleaned[at])continue;
    const edge=x===0||y===0||x===mw-1||y===mh-1||!cleaned[at-1]||!cleaned[at+1]||!cleaned[at-mw]||!cleaned[at+mw];
    if(!edge)continue;
    for(let oy=-2;oy<=2;oy++)for(let ox=-2;ox<=2;ox++){
      const xx=x+ox,yy=y+oy;if(xx<0||yy<0||xx>=mw||yy>=mh)continue;
      const p=(yy*mw+xx)*4;px[p]=44;px[p+1]=255;px[p+2]=207;px[p+3]=255;
    }
  }
  rawCtx.putImageData(out,0,0);
  const vw=liveVideo.videoWidth,vh=liveVideo.videoHeight;
  const smooth=document.createElement("canvas");smooth.width=vw;smooth.height=vh;
  const smoothCtx=smooth.getContext("2d");if(!smoothCtx)return null;
  smoothCtx.imageSmoothingEnabled=true;smoothCtx.imageSmoothingQuality="high";
  smoothCtx.drawImage(raw,0,0,vw,vh);

  const b=tracked.boundingBox||{};
  const left=Number(b.left),top=Number(b.top),right=Number(b.right),bottom=Number(b.bottom);
  const box=(Number.isFinite(left)&&Number.isFinite(top)&&Number.isFinite(right)&&Number.isFinite(bottom)&&right>left&&bottom>top)
    ? {originX:left*vw,originY:top*vh,width:(right-left)*vw,height:(bottom-top)*vh}
    : {originX:cMinX/mw*vw,originY:cMinY/mh*vh,width:(cMaxX-cMinX+1)/mw*vw,height:(cMaxY-cMinY+1)/mh*vh};
  previousMaskCanvas=latestMaskCanvas;maskTransitionStartedAt=Date.now();latestMaskCanvas=smooth;
  latestMaskBounds={x:cMinX/mw*vw,y:cMinY/mh*vh,width:(cMaxX-cMinX+1)/mw*vw,height:(cMaxY-cMinY+1)/mh*vh};
  latestMaskDetection=box;latestMaskAt=Date.now();latestMaskMethod="mask-tracker";scannerSegmentationErrors=0;scannerSegmentationFailed=false;
  const score=Number.isFinite(tracked.score)?1/(1+Math.exp(-tracked.score)):.72;
  return {categories:[{categoryName:"Предмет",score}],boundingBox:box};
}
function releaseScannerTemplate(){
  try{scannerTemplateGray?.delete?.();}catch{}
  scannerTemplateGray=null;scannerTemplateBox=null;scannerTemplateScale=0;
  scannerTemplateLastAt=0;scannerTemplateFailures=0;
}
function captureScannerTemplate(detection){
  if(scannerTemplateGray||!grabCutCv?.Mat||!liveVideo?.videoWidth||!detection?.boundingBox)return false;
  let rgba=null,gray=null,roi=null;
  try{
    const cv=grabCutCv,vw=liveVideo.videoWidth,vh=liveVideo.videoHeight;
    const scale=Math.min(1,420/Math.max(vw,vh)),fw=Math.max(32,Math.round(vw*scale)),fh=Math.max(32,Math.round(vh*scale));
    const frame=document.createElement("canvas");frame.width=fw;frame.height=fh;
    const context=frame.getContext("2d");if(!context)return false;
    context.drawImage(liveVideo,0,0,fw,fh);
    rgba=cv.imread(frame);gray=new cv.Mat();cv.cvtColor(rgba,gray,cv.COLOR_RGBA2GRAY);
    const b=detection.boundingBox,padX=Math.max(4,b.width*.06),padY=Math.max(4,b.height*.06);
    const x=Math.max(0,Math.floor((b.originX-padX)*scale)),y=Math.max(0,Math.floor((b.originY-padY)*scale));
    const right=Math.min(fw,Math.ceil((b.originX+b.width+padX)*scale)),bottom=Math.min(fh,Math.ceil((b.originY+b.height+padY)*scale));
    if(right-x<14||bottom-y<14)return false;
    roi=gray.roi(new cv.Rect(x,y,right-x,bottom-y));
    scannerTemplateGray=roi.clone();
    scannerTemplateScale=scale;
    scannerTemplateBox={originX:x/scale,originY:y/scale,width:(right-x)/scale,height:(bottom-y)/scale};
    scannerTemplateLastAt=Date.now();scannerTemplateFailures=0;
    return true;
  }catch(error){
    console.warn("OpenCV template tracker could not initialize:",error);
    releaseScannerTemplate();return false;
  }finally{for(const mat of [rgba,gray,roi])try{mat?.delete?.();}catch{}}
}
function trackLockedObjectWithTemplate(){
  if(!scannerTemplateGray||!scannerTemplateBox||!grabCutCv?.Mat||!liveVideo?.videoWidth)return null;
  const now=Date.now();if(now-scannerTemplateLastAt<160)return null;
  scannerTemplateLastAt=now;
  let rgba=null,gray=null,search=null,result=null;
  try{
    const cv=grabCutCv,vw=liveVideo.videoWidth,vh=liveVideo.videoHeight,scale=scannerTemplateScale;
    const fw=Math.max(32,Math.round(vw*scale)),fh=Math.max(32,Math.round(vh*scale));
    const frame=document.createElement("canvas");frame.width=fw;frame.height=fh;
    const context=frame.getContext("2d");if(!context)return null;
    context.drawImage(liveVideo,0,0,fw,fh);
    rgba=cv.imread(frame);gray=new cv.Mat();cv.cvtColor(rgba,gray,cv.COLOR_RGBA2GRAY);
    const old=scannerTemplateBox,marginX=Math.max(old.width*1.35,56),marginY=Math.max(old.height*1.35,56);
    const x=Math.max(0,Math.floor((old.originX-marginX)*scale)),y=Math.max(0,Math.floor((old.originY-marginY)*scale));
    const right=Math.min(fw,Math.ceil((old.originX+old.width+marginX)*scale)),bottom=Math.min(fh,Math.ceil((old.originY+old.height+marginY)*scale));
    const tw=scannerTemplateGray.cols,th=scannerTemplateGray.rows;
    if(right-x<tw||bottom-y<th)return null;
    search=gray.roi(new cv.Rect(x,y,right-x,bottom-y));result=new cv.Mat();
    cv.matchTemplate(search,scannerTemplateGray,result,cv.TM_CCOEFF_NORMED);
    const match=cv.minMaxLoc(result),score=Number(match.maxVal);
    if(!Number.isFinite(score)||score<.58){scannerTemplateFailures++;return null;}
    const next={originX:(x+match.maxLoc.x)/scale,originY:(y+match.maxLoc.y)/scale,width:tw/scale,height:th/scale};
    const shift=Math.hypot(next.originX-old.originX,next.originY-old.originY);
    if(shift>Math.max(150,Math.hypot(old.width,old.height)*1.4)){scannerTemplateFailures++;return null;}
    scannerTemplateBox=next;scannerTemplateFailures=0;
    return {categories:scannerLockedDetection?.categories||[{categoryName:"Сопровождаемый предмет",score}],boundingBox:{
      originX:next.originX+next.width*.06,originY:next.originY+next.height*.06,
      width:next.width*.88,height:next.height*.88
    }};
  }catch(error){
    scannerTemplateFailures++;
    if(scannerTemplateFailures===1)console.warn("Template tracking frame failed:",error);
    return null;
  }finally{for(const mat of [rgba,gray,search,result])try{mat?.delete?.();}catch{}}
}

function lockScannerObject(detection){
  const box=detection?.boundingBox;
  if(!box||!liveVideo?.videoWidth||!liveVideo?.videoHeight)return;
  scannerObjectLocked=true;
  scannerLastTrackedAt=Date.now();
  if(!scannerTemplateGray)captureScannerTemplate(detection);
  scannerLockedDetection=detection;
  scannerPendingTarget=null;
  scannerDesiredCenterX=Math.max(.05,Math.min(.95,(box.originX+box.width/2)/liveVideo.videoWidth));
  scannerDesiredCenterY=Math.max(.05,Math.min(.95,(box.originY+box.height/2)/liveVideo.videoHeight));
  if(!scannerZoomLocked){
    const relative=Math.max(box.width/liveVideo.videoWidth,box.height/liveVideo.videoHeight);
    targetScannerZoom=Math.max(1,Math.min(3.0,.82/Math.max(.10,relative)));
    scannerZoomLocked=true;
  }
}
function resetTrackedScannerObject(){
  releaseScannerTemplate();
  if(maskTracker&&maskTrackerRegistered){try{maskTracker.removeObject(1);}catch{try{maskTracker.reset();}catch{}}}
  maskTrackerRegistered=false;maskTrackerLostFrames=0;
  latestMaskCanvas=null;previousMaskCanvas=null;latestMaskBounds=null;latestMaskDetection=null;latestMaskAt=0;latestMaskMethod="";
}
async function switchMaskTrackerToFallback(reason){
  const failedTracker=maskTracker;
  maskTracker=null;
  maskTrackerRegistered=false;
  maskTrackerLostFrames=0;
  latestMaskCanvas=null;previousMaskCanvas=null;latestMaskBounds=null;
  latestMaskDetection=null;latestMaskAt=0;
  if(failedTracker){try{failedTracker.close();}catch{}}
  // The Tasks-Vision InteractiveSegmenter API is callback-based and does not
  // expose the setImage()/segment(strokes) contract used by the old adapter.
  // Do not route live scanning through that incompatible adapter. Use the
  // independent OpenCV GrabCut implementation, which consumes a real video
  // frame and returns a pixel mask.
  try{
    await loadGrabCutEngine();
    if(!liveCameraStream||!liveCameraScanMode)return false;
    scannerSegmentationErrors=0;scannerSegmentationFailed=false;
    $("scanner-phase").textContent="Резервный контур · GrabCut";
    $("camera-state").textContent="Видеотрекер недоступен ("+(reason||"нет пригодной маски")+"). Запущена независимая пиксельная сегментация GrabCut.";
    return true;
  }catch(error){
    scannerSegmentationFailed=true;$("scanner-phase").textContent="Пиксельная сегментация недоступна";
    $("camera-state").textContent="Не удалось запустить MaskTracker и OpenCV GrabCut. Автосъёмка остановлена; доступен ручной снимок.";
    console.warn("Live silhouette fallback failed:",error);return false;
  }
}
async function trackMaskFrame(candidate){
  if(!maskTracker||maskTrackerBusy||!liveVideo?.videoWidth||!liveCameraScanMode)return null;
  try{
    if(!maskTrackerRegistered){
      let box=candidate?.boundingBox;
      if(!box&&scannerNoDetectionSince&&Date.now()-scannerNoDetectionSince>=1200){
        // Match the centre fallback in runObjectDetection: a smaller ROI is needed
        // so the auto-zoom can enlarge small coins and hallmarks instead of staying near 1x.
        box={originX:liveVideo.videoWidth*.36,originY:liveVideo.videoHeight*.30,width:liveVideo.videoWidth*.28,height:liveVideo.videoHeight*.40};
      }
      if(!box)return null;
      const left=Math.max(0,Math.min(.98,box.originX/liveVideo.videoWidth));
      const top=Math.max(0,Math.min(.98,box.originY/liveVideo.videoHeight));
      const right=Math.max(left+.015,Math.min(1,(box.originX+box.width)/liveVideo.videoWidth));
      const bottom=Math.max(top+.015,Math.min(1,(box.originY+box.height)/liveVideo.videoHeight));
      if(candidate?.categories?.[0]?.categoryName?.includes("Центральная область")){
        // For arbitrary collectibles the COCO classifier has no reliable class.
        // Seed EdgeTAM at the viewfinder centre instead of asking it to segment a
        // large rectangle containing both the item and surrounding background.
        maskTracker.addObject(1,{positivePoints:[{x:.5,y:.5}]});
      }else{
        maskTracker.addObject(1,{box:{left,top,right,bottom}});
      }
      maskTrackerRegistered=true;maskTrackerLostFrames=0;
    }
    maskTrackerBusy=true;
    const timestamp=Math.max(Math.round(performance.now()),maskTrackerTimestamp+1);
    maskTrackerTimestamp=timestamp;
    const result=await maskTracker.trackForVideo(liveVideo,timestamp);
    const tracked=(result.objects||[]).find(item=>item.id===1);
    if(!tracked||Number(tracked.score)<0||!tracked.mask){
      maskTrackerLostFrames++;
      if(maskTrackerLostFrames>=5){
        await switchMaskTrackerToFallback("трекер не вернул маску объекта пять кадров подряд");
      }
      return null;
    }
    const detection=updateContourFromTrackedMask(tracked);
    if(!detection){
      maskTrackerLostFrames++;
      if(maskTrackerLostFrames>=5){
        await switchMaskTrackerToFallback("формат или содержимое маски не удалось преобразовать в контур");
      }
      return null;
    }
    maskTrackerLostFrames=0;
    lockScannerObject(detection);
    return detection;
  }catch(error){
    scannerSegmentationErrors++;
    console.warn("Live mask tracking failed:",error);
    if(scannerSegmentationErrors>=3&&maskTracker){
      await switchMaskTrackerToFallback(error?.message||"ошибка видеотрекера");
    }
    return null;
  }finally{maskTrackerBusy=false;}
}

let grabCutCv=null,grabCutLoading=null,grabCutLastAt=0,grabCutUnavailable=false,latestMaskMethod="";
async function loadGrabCutEngine(){
  if(grabCutCv?.grabCut)return grabCutCv;
  if(grabCutLoading)return grabCutLoading;
  grabCutLoading=(async()=>{
    let lastError=null;
    for(const url of ["https://docs.opencv.org/4.10.0/opencv.js","https://docs.opencv.org/4.x/opencv.js"]){
      try{
        // OpenCV.js fires script.onload before its Emscripten/WASM runtime is
        // necessarily ready. Install the Module callback BEFORE appending the
        // script, then wait for the actual cv API instead of treating onload
        // as proof that grabCut exists.
        const api=await new Promise((resolve,reject)=>{
          const existing=Array.from(document.scripts).find(item=>item.src===url);
          const timeoutMs=60000;
          let settled=false,timer=0,poll=0;
          const finish=(error,value)=>{
            if(settled)return;settled=true;clearTimeout(timer);clearInterval(poll);
            if(error)reject(error);else resolve(value);
          };
          const ready=async()=>{
            try{
              let candidate=window.cv;
              if(candidate&&typeof candidate.then==="function")candidate=await candidate;
              if(candidate&&typeof candidate.grabCut==="function"&&typeof candidate.Mat==="function"){
                window.cv=candidate;finish(null,candidate);return true;
              }
            }catch(error){lastError=error;}
            return false;
          };
          const previousModule=window.Module||{};
          const previousRuntime=previousModule.onRuntimeInitialized;
          window.Module={...previousModule,onRuntimeInitialized:function(){
            try{if(typeof previousRuntime==="function")previousRuntime.apply(this,arguments);}catch(error){console.warn("OpenCV previous runtime callback failed:",error);}
            ready();
          }};
          timer=setTimeout(()=>finish(new Error("OpenCV.js загрузился, но WebAssembly-ядро не стало готовым за 60 секунд.")),timeoutMs);
          poll=setInterval(()=>{ready();},150);
          if(existing){ready();return;}
          const script=document.createElement("script");script.async=true;script.src=url;
          script.onload=()=>{ready();};
          script.onerror=()=>finish(new Error("Не удалось загрузить OpenCV.js с "+url));
          document.head.append(script);
        });
        grabCutCv=api;return api;
      }catch(error){lastError=error;console.warn("OpenCV loader attempt failed:",url,error);}
    }
    throw lastError||new Error("Резервный алгоритм GrabCut недоступен.");
  })();
  try{return await grabCutLoading;}finally{grabCutLoading=null;}
}
async function updateGrabCutContour(detection){
  if(!detection?.boundingBox||!liveVideo?.videoWidth||!liveVideo?.videoHeight)return false;
  if(Date.now()-grabCutLastAt<850)return Boolean(latestMaskCanvas&&Date.now()-latestMaskAt<1800);
  grabCutLastAt=Date.now();
  let src=null,rgb=null,mask=null,bgModel=null,fgModel=null;
  try{
    const cv=await loadGrabCutEngine(),vw=liveVideo.videoWidth,vh=liveVideo.videoHeight;
    const scale=Math.min(1,360/Math.max(vw,vh)),fw=Math.max(32,Math.round(vw*scale)),fh=Math.max(32,Math.round(vh*scale));
    const frame=document.createElement("canvas");frame.width=fw;frame.height=fh;
    const frameCtx=frame.getContext("2d",{willReadFrequently:true});if(!frameCtx)throw new Error("Не удалось подготовить кадр для GrabCut.");
    frameCtx.drawImage(liveVideo,0,0,fw,fh);src=cv.imread(frame);rgb=new cv.Mat();cv.cvtColor(src,rgb,cv.COLOR_RGBA2RGB);
    if(typeof cv.CV_8UC1!=="number"||typeof cv.Mat.zeros!=="function")throw new Error("OpenCV.js не предоставляет создание одноканальной маски.");
    // GrabCut requires an image-sized 8-bit, single-channel label matrix.
    // An empty Mat() causes OpenCV to reject the input before segmentation.
    mask=cv.Mat.zeros(fh,fw,cv.CV_8UC1);bgModel=new cv.Mat();fgModel=new cv.Mat();
    const b=detection.boundingBox,padX=Math.max(5,b.width*.09),padY=Math.max(5,b.height*.09);
    const x=Math.max(1,Math.floor((b.originX-padX)*scale)),y=Math.max(1,Math.floor((b.originY-padY)*scale));
    const right=Math.min(fw-1,Math.ceil((b.originX+b.width+padX)*scale)),bottom=Math.min(fh-1,Math.ceil((b.originY+b.height+padY)*scale));
    const width=right-x,height=bottom-y;if(width<12||height<12)throw new Error("Область объекта слишком мала.");
    // Seed GrabCut with foreground/background labels instead of a rectangle-only
    // initialization. The inner seed follows the centre of the tracked object;
    // the outer band is definite background, so the resulting edge follows image
    // boundaries instead of collapsing into a rounded central blob.
    const labels=mask.data;
    labels.fill(cv.GC_BGD);
    const cx=x+width*.5,cy=y+height*.5,rx=width*.49,ry=height*.49;
    for(let py=y;py<bottom;py++)for(let px=x;px<right;px++){
      const nx=(px-cx)/Math.max(1,rx),ny=(py-cy)/Math.max(1,ry),r=nx*nx+ny*ny;
      const at=py*fw+px;
      if(r<.12)labels[at]=cv.GC_FGD;
      else if(r<.72)labels[at]=cv.GC_PR_FGD;
      else labels[at]=cv.GC_PR_BGD;
    }
    cv.grabCut(rgb,mask,new cv.Rect(x,y,width,height),bgModel,fgModel,4,cv.GC_INIT_WITH_MASK);
    const rawMask=mask.data,total=fw*fh,binary=new Uint8Array(total),queue=new Int32Array(total);
    for(let i=0;i<total;i++)if(rawMask[i]===1||rawMask[i]===3)binary[i]=1;
    // Remove isolated speckles and soften one-pixel jaggedness while preserving
    // the object's actual edge; the following connected-component pass keeps
    // only the component attached to the centre seed.
    const cleaned=new Uint8Array(total);
    for(let py=Math.max(1,y);py<Math.min(fh-1,bottom);py++)for(let px=Math.max(1,x);px<Math.min(fw-1,right);px++){
      let neighbours=0;
      for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++)if(binary[(py+dy)*fw+px+dx])neighbours++;
      cleaned[py*fw+px]=neighbours>=5?1:0;
    }
    binary.set(cleaned);
    const sx=Math.max(x,Math.min(right-1,Math.round((b.originX+b.width*.5)*scale))),sy=Math.max(y,Math.min(bottom-1,Math.round((b.originY+b.height*.5)*scale)));
    let seed=sy*fw+sx;
    if(!binary[seed]){
      let found=-1;const maxRadius=Math.max(6,Math.round(Math.min(width,height)*.16));
      for(let radius=1;radius<=maxRadius&&found<0;radius++)for(let dy=-radius;dy<=radius&&found<0;dy++)for(let dx=-radius;dx<=radius;dx++){
        if(Math.max(Math.abs(dx),Math.abs(dy))!==radius)continue;const xx=sx+dx,yy=sy+dy;if(xx<x||xx>=right||yy<y||yy>=bottom)continue;
        const at=yy*fw+xx;if(binary[at]){found=at;break;}
      }
      if(found<0)throw new Error("GrabCut не выделил область в центре предмета.");seed=found;
    }
    const component=new Uint8Array(total);let head=0,tail=0;component[seed]=1;queue[tail++]=seed;
    while(head<tail){const at=queue[head++],px=at%fw,py=(at/fw)|0;for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++){
      if(!dx&&!dy)continue;const xx=px+dx,yy=py+dy;if(xx<x||xx>=right||yy<y||yy>=bottom)continue;
      const next=yy*fw+xx;if(binary[next]&&!component[next]){component[next]=1;queue[tail++]=next;}
    }}
    if(tail<Math.max(24,total*.001)||tail>width*height*.94)throw new Error("GrabCut вернул неоднозначную маску.");
    let minX=fw,minY=fh,maxX=-1,maxY=-1;
    for(let py=y;py<bottom;py++)for(let px=x;px<right;px++)if(component[py*fw+px]){if(px<minX)minX=px;if(px>maxX)maxX=px;if(py<minY)minY=py;if(py>maxY)maxY=py;}
    const edgeCanvas=document.createElement("canvas");edgeCanvas.width=fw;edgeCanvas.height=fh;
    const edgeCtx=edgeCanvas.getContext("2d");if(!edgeCtx)throw new Error("Не удалось создать слой контура.");
    const out=edgeCtx.createImageData(fw,fh),pixels=out.data;
    for(let py=minY;py<=maxY;py++)for(let px=minX;px<=maxX;px++){const at=py*fw+px;if(!component[at])continue;
      if(component[at-1]&&component[at+1]&&component[at-fw]&&component[at+fw])continue;
      const p=at*4;pixels[p]=44;pixels[p+1]=255;pixels[p+2]=207;pixels[p+3]=255;
    }
    edgeCtx.putImageData(out,0,0);const smooth=document.createElement("canvas");smooth.width=vw;smooth.height=vh;
    const smoothCtx=smooth.getContext("2d");if(!smoothCtx)throw new Error("Не удалось масштабировать контур.");
    smoothCtx.imageSmoothingEnabled=true;smoothCtx.imageSmoothingQuality="high";smoothCtx.drawImage(edgeCanvas,0,0,vw,vh);
    previousMaskCanvas=latestMaskCanvas;maskTransitionStartedAt=Date.now();latestMaskCanvas=smooth;
    latestMaskBounds={x:minX/fw*vw,y:minY/fh*vh,width:(maxX-minX+1)/fw*vw,height:(maxY-minY+1)/fh*vh};
    latestMaskDetection={originX:b.originX,originY:b.originY,width:b.width,height:b.height};latestMaskAt=Date.now();latestMaskMethod="grabcut";
    scannerSegmentationErrors=0;scannerSegmentationFailed=false;$("scanner-phase").textContent="Пиксельный контур · GrabCut";
    $("camera-state").textContent="Силуэт выделен пиксельным алгоритмом GrabCut. Удерживайте предмет неподвижно.";return true;
  }catch(error){
    scannerSegmentationErrors=(scannerSegmentationErrors||0)+1;
    scannerSegmentationNotice="GrabCut не выделил силуэт ("+scannerSegmentationErrors+"/3): "+String(error?.message||error?.name||error||"неизвестная ошибка").replace(/[\\r\\n]+/g," ").slice(0,180);
    $("camera-state").textContent=scannerSegmentationNotice;
    if(scannerSegmentationErrors>=3){scannerSegmentationFailed=true;grabCutUnavailable=true;$("scanner-phase").textContent="Не удалось выделить контур";
      $("camera-state").textContent="GrabCut не смог надёжно отделить предмет: "+String(error?.message||error).slice(0,140)+". Автосъёмка отключена; доступен ручной снимок.";}
    console.warn("GrabCut silhouette fallback failed:",error);return false;
  }finally{for(const mat of [src,rgb,mask,bgModel,fgModel])try{mat?.delete?.();}catch{}}
}


async function updateColorRegionContour(detection){
  if(!detection?.boundingBox||!liveVideo?.videoWidth||!liveVideo?.videoHeight)return false;
  if(Date.now()-grabCutLastAt<650)return Boolean(latestMaskCanvas&&Date.now()-latestMaskAt<1800);
  grabCutLastAt=Date.now();
  try{
    const vw=liveVideo.videoWidth,vh=liveVideo.videoHeight;
    const scale=Math.min(1,360/Math.max(vw,vh)),fw=Math.max(32,Math.round(vw*scale)),fh=Math.max(32,Math.round(vh*scale));
    const frame=document.createElement("canvas");frame.width=fw;frame.height=fh;
    const frameCtx=frame.getContext("2d",{willReadFrequently:true});if(!frameCtx)throw new Error("Не удалось подготовить кадр.");
    frameCtx.drawImage(liveVideo,0,0,fw,fh);
    const pixels=frameCtx.getImageData(0,0,fw,fh).data,b=detection.boundingBox;
    const x0=Math.max(1,Math.floor((b.originX-b.width*.08)*scale)),y0=Math.max(1,Math.floor((b.originY-b.height*.08)*scale));
    const x1=Math.min(fw-1,Math.ceil((b.originX+b.width*1.08)*scale)),y1=Math.min(fh-1,Math.ceil((b.originY+b.height*1.08)*scale));
    const rw=x1-x0,rh=y1-y0;if(rw<8||rh<8)throw new Error("Область предмета слишком мала.");
    const sx=Math.max(x0,Math.min(x1-1,Math.round((b.originX+b.width*.5)*scale)));
    const sy=Math.max(y0,Math.min(y1-1,Math.round((b.originY+b.height*.5)*scale)));
    const seedAt=(sy*fw+sx)*4,seed=[pixels[seedAt],pixels[seedAt+1],pixels[seedAt+2]];
    const total=fw*fh,binary=new Uint8Array(total),seen=new Uint8Array(total),queue=new Int32Array(rw*rh);
    const colorDistance=(at)=>{const dr=pixels[at]-seed[0],dg=pixels[at+1]-seed[1],db=pixels[at+2]-seed[2];return Math.sqrt(.30*dr*dr+.59*dg*dg+.11*db*db);};
    let head=0,tail=0;queue[tail++]=sy*fw+sx;seen[sy*fw+sx]=1;
    while(head<tail){
      const at=queue[head++],x=at%fw,y=(at/fw)|0,p=at*4;
      if(colorDistance(p)>58)continue;
      binary[at]=1;
      for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++){
        if(!dx&&!dy)continue;const xx=x+dx,yy=y+dy;
        if(xx<x0||xx>=x1||yy<y0||yy>=y1)continue;
        const next=yy*fw+xx;if(seen[next])continue;seen[next]=1;
        const q=next*4,dr=pixels[q]-pixels[p],dg=pixels[q+1]-pixels[p+1],db=pixels[q+2]-pixels[p+2];
        const local=Math.sqrt(.30*dr*dr+.59*dg*dg+.11*db*db);
        if(local<48&&colorDistance(q)<58)queue[tail++]=next;
      }
    }
    let minX=fw,minY=fh,maxX=-1,maxY=-1,area=0;
    for(let y=y0;y<y1;y++)for(let x=x0;x<x1;x++)if(binary[y*fw+x]){
      area++;if(x<minX)minX=x;if(x>maxX)maxX=x;if(y<minY)minY=y;if(y>maxY)maxY=y;
    }
    const roiArea=rw*rh,boxArea=maxX>=minX&&maxY>=minY?(maxX-minX+1)*(maxY-minY+1):0;
    if(area<Math.max(28,roiArea*.008)||area>roiArea*.78||!boxArea||boxArea>roiArea*.9)
      throw new Error("Цвет предмета недостаточно отличается от фона для надёжного контура.");
    const edge=document.createElement("canvas");edge.width=fw;edge.height=fh;
    const edgeCtx=edge.getContext("2d"),out=edgeCtx.createImageData(fw,fh),px=out.data;
    for(let y=minY;y<=maxY;y++)for(let x=minX;x<=maxX;x++){
      const at=y*fw+x;if(!binary[at])continue;
      if(binary[at-1]&&binary[at+1]&&binary[at-fw]&&binary[at+fw])continue;
      const p=at*4;px[p]=44;px[p+1]=255;px[p+2]=207;px[p+3]=255;
    }
    edgeCtx.putImageData(out,0,0);
    const smooth=document.createElement("canvas");smooth.width=vw;smooth.height=vh;
    const smoothCtx=smooth.getContext("2d");smoothCtx.imageSmoothingEnabled=true;smoothCtx.imageSmoothingQuality="high";smoothCtx.drawImage(edge,0,0,vw,vh);
    previousMaskCanvas=latestMaskCanvas;maskTransitionStartedAt=Date.now();latestMaskCanvas=smooth;
    latestMaskBounds={x:minX/fw*vw,y:minY/fh*vh,width:(maxX-minX+1)/fw*vw,height:(maxY-minY+1)/fh*vh};
    latestMaskDetection={originX:b.originX,originY:b.originY,width:b.width,height:b.height};
    latestMaskAt=Date.now();latestMaskMethod="color-region";scannerSegmentationErrors=0;scannerSegmentationFailed=false;
    $("scanner-phase").textContent="Резервный пиксельный контур";
    $("camera-state").textContent="Построен предварительный контур по цветовым границам. Для точного выделения нужен контрастный фон.";
    return true;
  }catch(error){
    scannerSegmentationErrors++;
    scannerSegmentationNotice="Резервная сегментация: "+String(error?.message||error).slice(0,160);
    $("camera-state").textContent=scannerSegmentationNotice;
    if(scannerSegmentationErrors>=3)scannerSegmentationFailed=true;
    return false;
  }
}

async function updateObjectContour(detection){
  if(!detection||!interactiveSegmenter||!liveVideo?.videoWidth){latestMaskCanvas=null;latestMaskBounds=null;return;}
  let mask=null;
  try{
    const b=detection.boundingBox,vw=liveVideo.videoWidth,vh=liveVideo.videoHeight;
    const nx=Math.max(0,Math.min(1,(b.originX+b.width/2)/vw)),ny=Math.max(0,Math.min(1,(b.originY+b.height/2)/vh)),bw=b.width/vw,bh=b.height/vh;
    // InteractiveSegmenter is an image task, not a streaming-video task.
    // Pin an immutable camera frame before each segmentation pass.
    const segmentationFrame=document.createElement("canvas");
    // Bound the image encoder workload on mobile; normalized strokes remain valid.
    const frameScale=Math.min(1,960/Math.max(vw,vh));
    const frameWidth=Math.max(1,Math.round(vw*frameScale));
    const frameHeight=Math.max(1,Math.round(vh*frameScale));
    segmentationFrame.width=frameWidth;segmentationFrame.height=frameHeight;
    const segmentationContext=segmentationFrame.getContext("2d",{willReadFrequently:true});
    if(!segmentationContext)throw new Error("Не удалось подготовить кадр для сегментации.");
    segmentationContext.drawImage(liveVideo,0,0,frameWidth,frameHeight);
    interactiveSegmenter.setImage(segmentationFrame);
    const positive=[{x:nx,y:ny},{x:nx-bw*.18,y:ny},{x:nx+bw*.18,y:ny},{x:nx,y:ny-bh*.18},{x:nx,y:ny+bh*.18}].map(p=>({x:Math.max(.002,Math.min(.998,p.x)),y:Math.max(.002,Math.min(.998,p.y))}));
    const negative=[{x:nx-bw*.62,y:ny},{x:nx+bw*.62,y:ny},{x:nx,y:ny-bh*.62},{x:nx,y:ny+bh*.62}].filter(p=>p.x>.005&&p.x<.995&&p.y>.005&&p.y<.995);
    // MagicTouch's browser GPU path can ignore one-point include/exclude strokes.
    // Draw a tiny multi-point scribble around each prompt so the prior map is
    // actually populated on mobile GPU and CPU delegates alike.
    const makePromptStroke=(point,brushMode)=>{
      // The previous 0.3–1.2% scribbles were too short for reliable mobile
      // MagicTouch prompting. Use a visible, closed multi-point brush path
      // while keeping it inside the detected object's normalized box.
      const radius=Math.max(.006,Math.min(.045,Math.min(bw,bh)*.22));
      const clamp=value=>Math.max(.002,Math.min(.998,value));
      const path=[
        {x:point.x-radius,y:point.y},
        {x:point.x-radius*.55,y:point.y-radius*.55},
        {x:point.x,y:point.y-radius},
        {x:point.x+radius*.55,y:point.y-radius*.55},
        {x:point.x+radius,y:point.y},
        {x:point.x+radius*.55,y:point.y+radius*.55},
        {x:point.x,y:point.y+radius},
        {x:point.x-radius*.55,y:point.y+radius*.55},
        {x:point.x-radius,y:point.y}
      ];
      return {brushMode,point:path.map(p=>({x:clamp(p.x),y:clamp(p.y)})),isCompleted:true};
    };
    const strokes=positive.map(point=>makePromptStroke(point,1));
    for(const point of negative)strokes.push(makePromptStroke(point,2));
    mask=interactiveSegmenter.segment(strokes);
    const mw=mask.width,mh=mask.height,prob=mask.getAsFloat32Array();if(!mw||!mh||!prob||prob.length<mw*mh)throw new Error("Сегментатор вернул пустую маску.");
    const threshold=.48,seedX=Math.max(0,Math.min(mw-1,Math.round(nx*(mw-1)))),seedY=Math.max(0,Math.min(mh-1,Math.round(ny*(mh-1))));let seed=seedY*mw+seedX;
    if(prob[seed]<threshold){let best=-1,bestDistance=Infinity;for(let radius=1;radius<=Math.max(8,Math.round(Math.min(mw,mh)*.14))&&best<0;radius++){for(let dy=-radius;dy<=radius;dy++)for(let dx=-radius;dx<=radius;dx++){if(Math.max(Math.abs(dx),Math.abs(dy))!==radius)continue;const x=seedX+dx,y=seedY+dy;if(x<0||y<0||x>=mw||y>=mh)continue;const at=y*mw+x;if(prob[at]>=threshold){const distance=dx*dx+dy*dy;if(distance<bestDistance){best=at;bestDistance=distance;}}}}if(best>=0)seed=best;}
    const binary=new Uint8Array(mw*mh),queue=new Int32Array(mw*mh);let head=0,tail=0;
    if(prob[seed]>=threshold){binary[seed]=1;queue[tail++]=seed;while(head<tail){const at=queue[head++],x=at%mw,y=(at/mw)|0;for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++){if(!dx&&!dy)continue;const xx=x+dx,yy=y+dy;if(xx<0||yy<0||xx>=mw||yy>=mh)continue;const n=yy*mw+xx;if(!binary[n]&&prob[n]>=threshold){binary[n]=1;queue[tail++]=n;}}}}
    let minX=mw,minY=mh,maxX=-1,maxY=-1,area=0;for(let y=0;y<mh;y++)for(let x=0;x<mw;x++)if(binary[y*mw+x]){area++;if(x<minX)minX=x;if(x>maxX)maxX=x;if(y<minY)minY=y;if(y>maxY)maxY=y;}
    const boxArea=maxX>=minX&&maxY>=minY?(maxX-minX+1)*(maxY-minY+1):0;if(!area||!boxArea||area/(mw*mh)<.0015||boxArea/(mw*mh)>.92)throw new Error("Не удалось надёжно отделить силуэт от фона.");
    const raw=document.createElement("canvas");raw.width=mw;raw.height=mh;const rawCtx=raw.getContext("2d"),out=rawCtx.createImageData(mw,mh),px=out.data;
    for(let y=minY;y<=maxY;y++)for(let x=minX;x<=maxX;x++){const at=y*mw+x;if(!binary[at])continue;const edge=x===0||y===0||x===mw-1||y===mh-1||!binary[at-1]||!binary[at+1]||!binary[at-mw]||!binary[at+mw];if(!edge)continue;for(let oy=-3;oy<=3;oy++)for(let ox=-3;ox<=3;ox++){const xx=x+ox,yy=y+oy;if(xx<0||yy<0||xx>=mw||yy>=mh)continue;const p=(yy*mw+xx)*4;px[p]=44;px[p+1]=255;px[p+2]=207;px[p+3]=255;}}
    rawCtx.putImageData(out,0,0);const smooth=document.createElement("canvas");smooth.width=vw;smooth.height=vh;const smoothCtx=smooth.getContext("2d");smoothCtx.imageSmoothingEnabled=true;smoothCtx.imageSmoothingQuality="high";smoothCtx.drawImage(raw,0,0,vw,vh);
    previousMaskCanvas=latestMaskCanvas;maskTransitionStartedAt=Date.now();
    latestMaskCanvas=smooth;latestMaskBounds={x:minX/mw*vw,y:minY/mh*vh,width:(maxX-minX+1)/mw*vw,height:(maxY-minY+1)/mh*vh};latestMaskAt=Date.now();latestMaskDetection={originX:b.originX,originY:b.originY,width:b.width,height:b.height};scannerSegmentationErrors=0;scannerSegmentationFailed=false;
  }catch(error){
    // Keep the last real contour briefly during a transient model/decoder hiccup.
    // It ages out through maskFresh; failed segmentation never fabricates geometry.
    scannerSegmentationErrors=(scannerSegmentationErrors||0)+1;
    scannerSegmentationNotice="Сегментация кадра не смогла построить контур ("+scannerSegmentationErrors+"/3): "+String(error?.message||error?.name||error||"неизвестная ошибка").replace(/[\\r\\n]+/g," ").slice(0,180);
    $("camera-state").textContent=scannerSegmentationNotice;
    console.warn("Pixel silhouette segmentation failed; retaining only the last fresh real mask:",error);
    if(scannerSegmentationErrors>=3&&!interactiveSegmenterCpuOnly){
      await fallbackInteractiveSegmenterToCpu(error?.message||error?.name||"GPU inference failed");
    }else if(scannerSegmentationErrors>=3&&interactiveSegmenterCpuOnly){
      scannerSegmentationFailed=true;
      $("scanner-phase").textContent="Не удалось выделить пиксельный контур";
      const detail=String(error?.message||error?.name||"неизвестная ошибка").replace(/[\\r\\n]+/g," ").slice(0,150);
      $("camera-state").textContent="MediaPipe не получил маску после GPU и CPU. Переключаюсь на GrabCut. Причина: "+detail;
      await updateGrabCutContour(detection);
    }
  }
  finally{try{mask?.close?.();}catch{}}
}
function selectTrackedDetection(detections, reference) {
  const ref=reference?.boundingBox;
  if(!ref||!Array.isArray(detections)||!detections.length)return null;
  const rcx=ref.originX+ref.width/2,rcy=ref.originY+ref.height/2;
  let best=null,bestScore=-Infinity;
  for(const item of detections){
    const b=item?.boundingBox;if(!b)continue;
    const cx=b.originX+b.width/2,cy=b.originY+b.height/2;
    const distance=Math.hypot((cx-rcx)/Math.max(1,liveVideo.videoWidth),(cy-rcy)/Math.max(1,liveVideo.videoHeight));
    const ix=Math.max(0,Math.min(ref.originX+ref.width,b.originX+b.width)-Math.max(ref.originX,b.originX));
    const iy=Math.max(0,Math.min(ref.originY+ref.height,b.originY+b.height)-Math.max(ref.originY,b.originY));
    const intersection=ix*iy;
    const union=ref.width*ref.height+b.width*b.height-intersection;
    const iou=union>0?intersection/union:0;
    if(distance>.18&&iou<.04)continue;
    const score=iou*2.2-distance*2+(Number(item.categories?.[0]?.score)||0)*.12;
    if(score>bestScore){bestScore=score;best=item;}
  }
  return best;
}

function detectionIsStable(candidate) {
  if (!candidate) {
    lostDetectionFrames++;
    stableDetectionFrames=0; stableDetection=null;
    if (lostDetectionFrames>=8) capturedCurrentObject=false;
    return false;
  }
  lostDetectionFrames=0;
  const box=candidate.boundingBox;
  const center={x:(box.originX+box.width/2)/liveVideo.videoWidth,y:(box.originY+box.height/2)/liveVideo.videoHeight};
  const label=candidate.categories?.[0]?.categoryName || "object";
  const previousBox=stableDetection?.detection?.boundingBox;
  const sizeStable=Boolean(previousBox) &&
      Math.abs(previousBox.width-box.width)/Math.max(previousBox.width,box.width,1)<0.28 &&
      Math.abs(previousBox.height-box.height)/Math.max(previousBox.height,box.height,1)<0.28;
  if (stableDetection && stableDetection.label===label && sizeStable &&
      Math.abs(stableDetection.center.x-center.x)<0.08 &&
      Math.abs(stableDetection.center.y-center.y)<0.08) {
    stableDetectionFrames++;
  } else stableDetectionFrames=1;
  stableDetection={label,center,detection:candidate};
  // Pin a candidate after three consistent frames so the camera stops hunting
  // between background detections while the real pixel mask is being generated.
  if(stableDetectionFrames>=3&&!scannerObjectLocked&&!scannerPendingTarget)scannerPendingTarget=candidate;
  return stableDetectionFrames>=12;
}
async function runObjectDetection() {
  if (!detectorActive || !liveCameraStream || !liveVideo?.videoWidth) return;
  try {
    const frameTime=performance.now();
    let detections=[];
    if(objectDetector){
      try{
        const result=objectDetector.detectForVideo(liveVideo,frameTime);
        detections=[...(result.detections || [])];
      }catch(detectorError){
        console.warn("Optional object classifier failed during live scan; switching to centre ROI:",detectorError);
        try{objectDetector.close();}catch{}
        objectDetector=null;
        scannerSegmentationNotice="Классификатор отключён; продолжаю пиксельный поиск в центре кадра.";
      }
    }
    // Every fourth pass, inspect a magnified center crop as a second detection scale.
    // This improves pickup of smaller objects without continuously uploading frames.
    if(objectDetector && scannerDetectorFrame++ % 4===0) {
      const cropScale=1.8;
      const cropWidth=liveVideo.videoWidth/cropScale, cropHeight=liveVideo.videoHeight/cropScale;
      const cropX=(liveVideo.videoWidth-cropWidth)/2, cropY=(liveVideo.videoHeight-cropHeight)/2;
      scannerCropCanvas.width=640;
      scannerCropCanvas.height=Math.max(1,Math.round(640*cropHeight/cropWidth));
      const cropCtx=scannerCropCanvas.getContext("2d");
      cropCtx.drawImage(liveVideo,cropX,cropY,cropWidth,cropHeight,0,0,scannerCropCanvas.width,scannerCropCanvas.height);
      const cropResult=objectDetector.detectForVideo(scannerCropCanvas,frameTime+0.01);
      const scaleX=cropWidth/scannerCropCanvas.width,scaleY=cropHeight/scannerCropCanvas.height;
      for(const item of (cropResult.detections || [])) {
        const b=item.boundingBox;
        detections.push({...item,boundingBox:{originX:cropX+b.originX*scaleX,originY:cropY+b.originY*scaleY,width:b.width*scaleX,height:b.height*scaleY}});
      }
    }
    const candidates=detections.filter(item=>{
      const box=item.boundingBox, score=item.categories?.[0]?.score || 0;
      const area=(box.width*box.height)/(liveVideo.videoWidth*liveVideo.videoHeight);
      return score>=0.22 && area>=0.002 && area<=0.985;
    }).sort((a,b)=>{
      const centerDistance=item=>{
        const box=item.boundingBox;
        return Math.hypot(
          (box.originX+box.width/2)/liveVideo.videoWidth-.5,
          (box.originY+box.height/2)/liveVideo.videoHeight-.5
        );
      };
      // Prefer the item the user is aiming at, not the highest-confidence
      // background class. Confidence breaks ties between equally central items.
      return centerDistance(a)-centerDistance(b) ||
        (b.categories?.[0]?.score||0)-(a.categories?.[0]?.score||0);
    });
    // Keep following the same object by overlap + centre distance. A fresh
    // detector result may update its position, but a different background object
    // background detections cannot steal focus or steal the lock. If detections briefly disappear, hold the last box
    // for a short grace period while GrabCut retries the same region.
    const scanNow=Date.now();
    let candidate=null;
    let trackedCandidateFresh=false;
    if(scannerObjectLocked&&scannerLockedDetection){
      const templateMatch=trackLockedObjectWithTemplate();
      const matched=selectTrackedDetection(candidates,scannerLockedDetection);
      if(templateMatch){
        candidate=templateMatch;
        scannerLockedDetection=templateMatch;
        scannerLastTrackedAt=scanNow;
        trackedCandidateFresh=true;
      }else if(matched){
        candidate=matched;
        scannerLockedDetection=matched;
        scannerLastTrackedAt=scanNow;
        trackedCandidateFresh=true;
      }else if(scanNow-scannerLastTrackedAt<1000){
        candidate=scannerLockedDetection;
      }else{
        scannerObjectLocked=false;scannerLockedDetection=null;scannerZoomLocked=false;
        scannerPendingTarget=null;scannerLastTrackedAt=0;
        releaseScannerTemplate();
        resetTrackedScannerObject();
      }
    }

    // The scanner is aimed by the person, not by the COCO class list.
    // Coins, stamps, hallmarks and antiques are commonly absent from that list.
    // Therefore, before the first lock, always segment a small centre ROI after
    // camera warm-up; a random person/chair/background class must never steal aim.
    if(scannerObjectLocked&&candidate){
      scannerNoDetectionSince=0;
      centerScanCandidate=null;
    }else if(!scannerObjectLocked&&liveCameraScanMode){
      if(!scannerNoDetectionSince)scannerNoDetectionSince=scanNow;
      if(scanNow-scannerNoDetectionSince>=180){
        const vw=liveVideo.videoWidth,vh=liveVideo.videoHeight;
        centerSearchCandidate={
          categories:[{categoryName:"Центральная область · поиск",score:0}],
          boundingBox:{originX:vw*.35,originY:vh*.30,width:vw*.30,height:vh*.40}
        };
        candidate=centerSearchCandidate;
        centerScanCandidate=centerSearchCandidate;
        scannerPendingTarget=null;
      }
    }else if(!candidate&&scannerPendingTarget){
      candidate=selectTrackedDetection(candidates,scannerPendingTarget)||scannerPendingTarget;
    }
    if(maskTracker){
      const trackedCandidate=await trackMaskFrame(maskTrackerRegistered?null:candidate);
      if(trackedCandidate){
        candidate=trackedCandidate;trackedCandidateFresh=true;
        scannerLockedDetection=trackedCandidate;
        if(latestMaskBounds&&Date.now()-latestMaskAt<1800)scannerSegmentationFailed=false;
      }else if(maskTrackerRegistered){
        // Hold the same target while the tracker retries. Do not jump to another object.
        candidate=scannerLockedDetection;
      }
    }
    if(scanNow-lastSegmentationAt>520){
      lastSegmentationAt=scanNow;
      if(!maskTracker&&candidate&&interactiveSegmenter) {
        await updateObjectContour(candidate);
        if(latestMaskBounds&&Date.now()-latestMaskAt<1800){scannerSegmentationFailed=false;lockScannerObject(candidate);}
        if(scannerSegmentationFailed&&!latestMaskCanvas){
          const grabCutReady=await updateGrabCutContour(candidate);
          if(grabCutReady){scannerSegmentationFailed=false;lockScannerObject(candidate);}
        }
      } else if(!maskTracker&&candidate&&grabCutCv&&!grabCutUnavailable) {
        const grabCutReady=await updateGrabCutContour(candidate);
        if(grabCutReady){scannerSegmentationFailed=false;lockScannerObject(candidate);}
      } else if(!maskTracker&&candidate&&grabCutUnavailable) {
        const fallbackReady=await updateColorRegionContour(candidate);
        if(fallbackReady)lockScannerObject(candidate);
      } else if(!maskTracker && !candidate && liveCameraScanMode && (interactiveSegmenter||grabCutCv) &&
                scanNow-scannerNoDetectionSince>=1200) {
        // COCO detectors miss coins, stamps, hallmarks and small antiques.
        // Prompt segmentation at the screen centre rather than waiting for a class label.
        const vw=liveVideo.videoWidth, vh=liveVideo.videoHeight;
        const centerCandidate={
          categories:[{categoryName:"Центральная область · поиск",score:0.5}],
          // Smaller ROI gives the software zoom room to magnify coins, stamps and small objects.
          boundingBox:{originX:vw*0.36,originY:vh*0.30,width:vw*0.28,height:vh*0.40}
        };
        // Keep zoom/framing active even if a segmentation engine is temporarily unavailable.
        // This is only a search region, never a claimed detection or a substitute contour.
        candidate=centerCandidate;
        centerScanCandidate=centerCandidate;
        if(interactiveSegmenter){await updateObjectContour(centerCandidate);if(latestMaskBounds&&Date.now()-latestMaskAt<1800)lockScannerObject(centerCandidate);}
        else if(grabCutCv){const ok=await updateGrabCutContour(centerCandidate);if(ok)lockScannerObject(centerCandidate);}
        if(!(latestMaskBounds && Date.now()-latestMaskAt<1800)) {
          latestContour=null;latestMaskCanvas=null;previousMaskCanvas=null;latestMaskBounds=null;latestMaskDetection=null;
        }
      } else if(!candidate) {
        centerScanCandidate=null;
        // Do not erase a valid silhouette on a single missed detector frame.
        // drawDetectedObject automatically hides it once its 2.1 s freshness expires.
        if(!latestMaskCanvas || Date.now()-latestMaskAt>=2100) {
          latestContour=null;latestMaskCanvas=null;previousMaskCanvas=null;latestMaskBounds=null;latestMaskDetection=null;
        }
      }
    }
    if(candidate) {
      const b=candidate.boundingBox;
      const relative=Math.max(b.width/liveVideo.videoWidth,b.height/liveVideo.videoHeight);
      // Fill most of the viewfinder with the subject; the previous 0.58 target
      // barely zoomed at all for the 40x56% centre-search region (about 1.03x).
      if(!scannerZoomLocked)targetScannerZoom=Math.max(1,Math.min(3.0,0.82/Math.max(0.10,relative)));
      if(Date.now()-lastOpticalZoomAt>420){
        lastOpticalZoomAt=Date.now();
        applyScannerOpticalZoom(liveCameraStream.getVideoTracks()[0],targetScannerZoom).catch(()=>{});
      }
      const now=performance.now();
      if(now-lastLightSample>900) {
        lastLightSample=now;
        const sample=document.createElement("canvas"); sample.width=48; sample.height=36;
        const sampleCtx=sample.getContext("2d",{willReadFrequently:true});
        sampleCtx.drawImage(liveVideo,0,0,48,36);
        const pixels=sampleCtx.getImageData(0,0,48,36).data;
        let luminance=0;
        for(let i=0;i<pixels.length;i+=4) luminance+=(0.2126*pixels[i]+0.7152*pixels[i+1]+0.0722*pixels[i+2])/255;
        luminance/=pixels.length/4;
        lightCompensation=Math.max(1,Math.min(1.42,0.48/Math.max(0.18,luminance)));
        $("scanner-light-label").textContent="Свет: "+(luminance<0.38?"усиление":"норма");
        liveVideo.style.filter="brightness("+lightCompensation.toFixed(2)+") contrast(1.12) saturate(1.04)";
        detectionCanvas.style.filter=liveVideo.style.filter;
      }
    } else {
      // Keep a gentle live search magnification while the user aims; do not snap back to 1x between detector frames.
      targetScannerZoom=liveCameraScanMode?1.55:1;
      if(Date.now()-lastOpticalZoomAt>420){
        lastOpticalZoomAt=Date.now();
        applyScannerOpticalZoom(liveCameraStream.getVideoTracks()[0],1).catch(()=>{});
      }
      if(!scannerNoDetectionSince) scannerNoDetectionSince=Date.now();
    }
    const focusBox=candidate?.boundingBox;
    const nextCenterX=focusBox?(focusBox.originX+focusBox.width/2)/liveVideo.videoWidth:.5;
    const nextCenterY=focusBox?(focusBox.originY+focusBox.height/2)/liveVideo.videoHeight:.5;
    if(!scannerObjectLocked||trackedCandidateFresh){
      const followEase=scannerObjectLocked ? 0.14 : 0.34;
      scannerDesiredCenterX+=(nextCenterX-scannerDesiredCenterX)*followEase;
      scannerDesiredCenterY+=(nextCenterY-scannerDesiredCenterY)*followEase;
    }
    drawDetectedObject(candidate);
    const stable=detectionIsStable(candidate);
    const contourReady=Boolean(latestMaskBounds&&Date.now()-latestMaskAt<1800&&isMaskForDetection(candidate));
    const contourTrusted=contourReady&&latestMaskMethod==="mask-tracker";
    if(candidate?.categories?.[0]?.categoryName?.includes("Центральная область")&&!contourReady){
      $("scanner-phase").textContent="Увеличиваю центральную область";
      $("camera-state").textContent="Увеличиваю область поиска. Реальный контур ещё не подтверждён; автоматический снимок не выполняется.";
    } else if(stable&&!contourReady&&!scannerSegmentationFailed){
      $("scanner-phase").textContent="Уточняю силуэт предмета";
      $("camera-state").textContent="Есть кандидат в кадре. Это ещё не подтверждённый предмет: выделяю реальные пиксельные границы; снимок запрещён до получения контура.";
    } else if(stable&&!contourReady&&scannerSegmentationFailed){
      $("scanner-phase").textContent="Не удалось выделить контур";
      $("camera-state").textContent="Кандидат в кадре есть, но настоящий пиксельный контур не получен. Предмет не считаю найденным и автоматическую съёмку не выполняю. Измените освещение или фон; ручной снимок доступен.";
    } else if (stable && contourTrusted && !capturedCurrentObject && !liveFrameBusy && Date.now()>=scannerRetryAfter) {
      capturedCurrentObject=true;
      $("live-camera-auto").textContent="Ⅱ Пауза";
      $("scanner-phase").textContent="Предмет зафиксирован · снимок";
      $("camera-state").textContent=contourReady?"Силуэт выделен по пикселям. Улучшаю свет и резкость, делаю снимок и передаю его на анализ…":"Точная сегментация недоступна. Делаю резервный макрокадр и передаю его на анализ…";
      const scanSucceeded = await captureLiveFrame(true,true,stableDetection?.detection);
      if (liveCameraStream && scanSucceeded) {
        // One scan = one fixed object. Pause detection after upload so it cannot
        // abandon the analyzed object and wander toward another one.
        detectorActive=false;if(detectorTimer)clearTimeout(detectorTimer);detectorTimer=null;
        $("live-camera-auto").textContent="↻ Новый поиск";
        $("scanner-phase").textContent="Объект зафиксирован · анализ отправлен";
        $("camera-state").textContent="Снимок этого объекта передан в OMNIA на анализ. Контур и увеличение остаются на зафиксированном объекте.";
      } else if (liveCameraStream) {
        capturedCurrentObject=false;
        stableDetectionFrames=0;
        scannerRetryAfter=Date.now()+10000;
        $("scanner-phase").textContent="Повторная попытка через 10 секунд";
        $("camera-state").textContent="Не удалось передать снимок. Проверяю соединение и повторю автоматически.";
      }
    } else if (candidate) {
      $("camera-state").textContent=contourTrusted?"Силуэт подтверждён пиксельной маской EdgeTAM. Удерживаю тот же объект.":(contourReady?"Получен резервный контур, но его точность не подтверждена. Автоматическая съёмка запрещена.":scannerSegmentationFailed?"Кандидат не подтверждён настоящим силуэтом: сегментация недоступна. Автосъёмка запрещена; ручной снимок доступен.":"Проверяю область и выделяю настоящий контур. Предмет пока не считаю найденным; приблизительную рамку не выдаю за силуэт.");
    } else {
      $("camera-state").textContent="Ищу предмет и его настоящий силуэт. Автосъёмка начнётся только после выделения пиксельного контура; прямоугольник вместо контура не показываю.";
    }
  } catch (error) {
    await runScannerFallback(error.message || error.name || "ошибка детектора");
    return;
  }
  if (detectorActive) detectorTimer=setTimeout(runObjectDetection,220);
}
async function runScannerFallback(reason) {
  if(!liveCameraStream || !liveCameraScanMode) return;
  detectorActive=false;
  if(detectorTimer) clearTimeout(detectorTimer);
  detectorTimer=null;
  $("live-camera-auto").textContent="↻ Повторить поиск";
  $("scanner-phase").textContent="Сегментация недоступна";
  $("camera-state").textContent="Локальный детектор или модуль контура недоступен ("+(reason || "ошибка загрузки")+"). OMNIA не будет выдавать случайный центральный кадр за найденный предмет. Повторите поиск или сделайте ручной снимок.";
}

function withScannerTimeout(promise,timeoutMs,message){
  let timer=0;
  return Promise.race([
    Promise.resolve(promise),
    new Promise((_,reject)=>{timer=setTimeout(()=>reject(new Error(message)),timeoutMs);})
  ]).finally(()=>clearTimeout(timer));
}
async function startObjectDetection() {
  if (!liveCameraStream) return;
  const sessionAtStart=scannerSessionId;
  resetTrackedScannerObject();
  scannerObjectLocked=false;scannerLockedDetection=null;scannerZoomLocked=false;scannerPendingTarget=null;
  stableDetection=null;stableDetectionFrames=0;lostDetectionFrames=0;capturedCurrentObject=false;
  scannerZoom=1;targetScannerZoom=liveCameraScanMode?1.65:1;scannerDesiredCenterX=.5;scannerDesiredCenterY=.5;
  scannerSegmentationFailed=false;scannerSegmentationNotice="";grabCutUnavailable=false;grabCutLastAt=0;
  try{maskTracker?.close?.();}catch{}
  maskTracker=null;maskTrackerRegistered=false;maskTrackerBusy=false;
  try{interactiveSegmenter?.close?.();}catch{}
  interactiveSegmenter=null;

  $("scanner-phase").textContent="Камера активна · наведение по центру";
  $("camera-state").textContent="Камера работает. Наведите предмет в центр: поиск и плавное увеличение запускаются сразу, независимо от загрузки моделей.";

  // Start the live loop immediately. A slow or blocked CDN must not prevent
  // camera framing, target lock, or the lightweight pixel fallback.
  detectorActive=true;
  $("live-camera-auto").textContent="Ⅱ Пауза";
  runObjectDetection();

  // This scanner targets arbitrary small collectibles, not the COCO label set.
  // A second MediaPipe task was also being initialized concurrently with
  // MaskTracker, which can race the shared Emscripten Module factory on Web.
  // Use the centre-point EdgeTAM prompt as the primary selection path.
  try{objectDetector?.close?.();}catch{}
  objectDetector=null;

  // EdgeTAM is the primary live segmentation engine. This loader and its
  // tracking pipeline existed in the code but were never initialized; scans
  // therefore fell back to ellipse-seeded GrabCut.
  void withScannerTimeout(loadMaskTracker(),45000,
    "Модель EdgeTAM не загрузилась за 45 секунд.")
    .then(()=>{
      if(sessionAtStart!==scannerSessionId||!liveCameraStream)return;
      grabCutUnavailable=false;scannerSegmentationFailed=false;
      $("scanner-phase").textContent="EdgeTAM готов · отслеживание силуэта";
      $("camera-state").textContent="Модель EdgeTAM загружена. Наведите предмет в центр: контур строится по пиксельной маске модели.";
    })
    .catch(async error=>{
      if(sessionAtStart!==scannerSessionId||!liveCameraStream)return;
      console.warn("EdgeTAM unavailable; trying approximate fallback:",error);
      try{
        await withScannerTimeout(loadGrabCutEngine(),35000,"Резервный OpenCV не загрузился за 35 секунд.");
        if(sessionAtStart!==scannerSessionId||!liveCameraStream)return;
        grabCutUnavailable=false;scannerSegmentationFailed=false;
        $("scanner-phase").textContent="Резервный поиск · контур не подтверждён";
        $("camera-state").textContent="EdgeTAM недоступен. Резервный поиск включён, но его контур не считается точным и не запускает автосъёмку.";
      }catch(fallbackError){
        if(sessionAtStart!==scannerSessionId||!liveCameraStream)return;
        grabCutUnavailable=true;scannerSegmentationFailed=true;
        $("scanner-phase").textContent="Сегментация недоступна";
        $("camera-state").textContent="EdgeTAM и OpenCV не запустились. Камера продолжает поиск и увеличение; приблизительный силуэт и автосъёмка отключены.";
        console.warn("All live segmentation engines unavailable:",fallbackError);
      }
    });
}
function resetScannerTrackingState(){
  // A new camera session must never inherit a previous object's contour or
  // stability counters; otherwise the next object can be captured too early.
  latestContour=null;
  latestMaskCanvas=null;
  previousMaskCanvas=null;
  latestMaskBounds=null;
  latestMaskAt=0;
  latestMaskDetection=null;
  maskTransitionStartedAt=0;
  stableDetection=null;
  stableDetectionFrames=0;
  lostDetectionFrames=0;
  capturedCurrentObject=false;
  scannerRetryAfter=0;
  scannerNoDetectionSince=0;
  scannerDetectorFrame=0;
  lastSegmentationAt=0;
  centerScanCandidate=null;
  scannerSegmentationErrors=0;
  scannerSegmentationFailed=false;
  scannerObjectLocked=false;
  scannerLockedDetection=null;
  scannerZoomLocked=false;
  scannerLastTrackedAt=0;
  releaseScannerTemplate();
  scannerPendingTarget=null;
}
async function startLiveCamera(deviceId = "", scanMode = false) {
  if (cameraStarting) return;
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    $("camera-state").textContent="Камера недоступна в этом браузере. Выберите фото из галереи.";
    if (scanMode) chatImageInput?.click();
    return;
  }
  cameraStarting=true;
  const sessionId=++scannerSessionId;
  $("live-camera-start").disabled=true;
  $("camera-state").textContent="Открываю полноэкранный сканер…";
  scannerViewportSync=()=>{
    const height=Math.round(window.visualViewport?.height||window.innerHeight||document.documentElement.clientHeight);
    scannerOverlay.style.setProperty("--scanner-viewport-height",height+"px");
    scannerOverlay.style.setProperty("--scanner-viewport-top",Math.round(window.visualViewport?.offsetTop||0)+"px");
  };
  scannerViewportSync();
  scannerOverlay.hidden=false;
  scannerOverlay.style.setProperty("display","block","important");
  scannerOverlay.classList.add("is-open");
  document.body.classList.add("scanner-open");
  window.visualViewport?.addEventListener("resize",scannerViewportSync);
  window.visualViewport?.addEventListener("scroll",scannerViewportSync);
  window.addEventListener("resize",scannerViewportSync);
  try { if(scannerOverlay.requestFullscreen && !document.fullscreenElement) { const fullscreenRequest=scannerOverlay.requestFullscreen({navigationUI:"hide"}); if(fullscreenRequest?.catch)fullscreenRequest.catch(()=>{}); } } catch {}
  try {
    if (liveCameraStream) { liveCameraStream.getTracks().forEach(track=>track.stop()); liveCameraStream=null; }
    liveCameraScanMode=Boolean(scanMode);
    resetScannerTrackingState();
    scannerZoom=1;targetScannerZoom=scanMode?2.0:1;scannerDesiredCenterX=.5;scannerDesiredCenterY=.5;lightCompensation=1;
    const acquiredStream=await requestCamera(deviceId);
    if(sessionId!==scannerSessionId) {
      acquiredStream.getTracks().forEach(track=>track.stop());
      return;
    }
    liveCameraStream=acquiredStream;
    liveVideo.muted=true; liveVideo.autoplay=true; liveVideo.playsInline=true;
    liveVideo.srcObject=liveCameraStream; liveVideo.hidden=false;
    await liveVideo.play();
    startScannerZoomAnimation();
    if (!liveVideo.videoWidth) await new Promise((resolve,reject)=>{
      const timer=setTimeout(()=>reject(new Error("Камера не передаёт изображение.")),10000);
      liveVideo.addEventListener("loadedmetadata",()=>{clearTimeout(timer);resolve();},{once:true});
    });
    const track=liveCameraStream.getVideoTracks()[0];
    try {
      const caps=track.getCapabilities?.() || {}, advanced={};
      if (caps.exposureMode?.includes("continuous")) advanced.exposureMode="continuous";
      if (caps.whiteBalanceMode?.includes("continuous")) advanced.whiteBalanceMode="continuous";
      if (Object.keys(advanced).length) await track.applyConstraints({advanced:[advanced]});
      if(caps.exposureCompensation){const range=caps.exposureCompensation;try{await track.applyConstraints({advanced:[{exposureCompensation:Math.max(range.min,Math.min(range.max,0.5))}]});}catch{}}
      if (scanMode && caps.torch) { try { await track.applyConstraints({advanced:[{torch:true}]}); } catch {} }
      await applyScannerFocus(track);
    } catch { $("scanner-focus-label").textContent="Фокус: авто"; }
    track.addEventListener("ended",()=>{if(liveCameraStream){stopLiveCamera();$("camera-state").textContent="Камера отключилась.";}},{once:true});
    $("live-camera-start").hidden=true;
    ["live-camera-capture","live-camera-auto","live-camera-stop"].forEach(id=>$(id).hidden=false);
    $("scanner-viewfinder").hidden=false;
    $("live-camera-capture").hidden=false;
    $("live-camera-auto").hidden=false;
    $("live-camera-stop").hidden=false;
    await populateCameraDevices();
    scannerViewportSync();
    if (scanMode) await startObjectDetection();
    else $("camera-state").textContent="Камера открыта. Нажмите снимок или включите автоматический поиск.";
    $("scanner-phase").textContent=scanMode?"Автопоиск активен":"Камера готова";
  } catch(error) {
    const message=cameraErrorText(error);
    stopLiveCamera();
    if(liveVideo){liveVideo.srcObject=null;liveVideo.hidden=true;}
    $("camera-state").textContent=message;
    if(scanMode) chatImageInput?.click();
  } finally {cameraStarting=false;$("live-camera-start").disabled=false;}
}
function stopLiveCamera() {
  scannerSessionId++;
  detectorActive=false;
  if(scannerZoomAnimationFrame)cancelAnimationFrame(scannerZoomAnimationFrame);
  scannerZoomAnimationFrame=0;scannerZoomLastFrame=0;
  if(detectorTimer) clearTimeout(detectorTimer);
  detectorTimer=null;
  if(liveCameraStream) liveCameraStream.getTracks().forEach(track=>track.stop());
  liveCameraStream=null; liveCameraScanMode=false; selectedObjectScanMode=false;
  if(objectDetector){try{objectDetector.close();}catch{} objectDetector=null;}
  if(interactiveSegmenter){try{interactiveSegmenter.close();}catch{} interactiveSegmenter=null;}
  if(maskTracker){try{maskTracker.close();}catch{}maskTracker=null;}
  maskTrackerRegistered=false;maskTrackerBusy=false;maskTrackerTimestamp=0;maskTrackerLostFrames=0;
  resetScannerTrackingState();
  drawDetectedObject(null);
  if(liveVideo){liveVideo.pause();liveVideo.srcObject=null;liveVideo.hidden=true;}
  scannerOverlay?.classList.remove("is-open");
  if(scannerViewportSync){window.visualViewport?.removeEventListener("resize",scannerViewportSync);window.visualViewport?.removeEventListener("scroll",scannerViewportSync);window.removeEventListener("resize",scannerViewportSync);scannerViewportSync=null;}
  if(scannerOverlay){scannerOverlay.hidden=true;scannerOverlay.style.removeProperty("display");scannerOverlay.style.removeProperty("--scanner-viewport-height");scannerOverlay.style.removeProperty("--scanner-viewport-top");}
  document.body.classList.remove("scanner-open");
  if(document.fullscreenElement && document.exitFullscreen){try{document.exitFullscreen();}catch{}}
  if(liveVideo){liveVideo.style.transform="";liveVideo.style.filter="";}
  if(detectionCanvas){detectionCanvas.style.transform="";detectionCanvas.style.filter="";}
  scannerZoom=1;targetScannerZoom=1;lightCompensation=1;scannerNoDetectionSince=0;scannerFallbackCaptured=false;
  $("camera-state").textContent="Сканер закрыт.";
}
function sharpenCapturedImage(canvas) {
  try {
    const ctx=canvas.getContext("2d",{willReadFrequently:true});
    const image=ctx.getImageData(0,0,canvas.width,canvas.height);
    const src=image.data, out=new Uint8ClampedArray(src);
    const w=canvas.width,h=canvas.height;
    for(let y=1;y<h-1;y++) {
      for(let x=1;x<w-1;x++) {
        const p=(y*w+x)*4;
        for(let c=0;c<3;c++) {
          const value=5*src[p+c]-src[p-4+c]-src[p+4+c]-src[p-w*4+c]-src[p+w*4+c];
          out[p+c]=Math.max(0,Math.min(255,value));
        }
      }
    }
    image.data.set(out);
    ctx.putImageData(image,0,0);
  } catch(error) { console.warn("Image sharpening skipped:",error); }
}
function measureMacroSharpness(canvas) {
  try {
    const sample=document.createElement("canvas");
    sample.width=128; sample.height=128;
    const ctx=sample.getContext("2d",{willReadFrequently:true});
    ctx.drawImage(canvas,0,0,sample.width,sample.height);
    const pixels=ctx.getImageData(0,0,sample.width,sample.height).data;
    let sum=0,sumSq=0,count=0;
    for(let y=1;y<127;y+=2) for(let x=1;x<127;x+=2) {
      const at=(y*128+x)*4;
      const left=(pixels[at-4]+pixels[at-3]+pixels[at-2])/3;
      const right=(pixels[at+4]+pixels[at+5]+pixels[at+6])/3;
      const up=(pixels[at-512]+pixels[at-511]+pixels[at-510])/3;
      const down=(pixels[at+512]+pixels[at+513]+pixels[at+514])/3;
      const edge=Math.abs(right-left)+Math.abs(down-up);
      sum+=edge; sumSq+=edge*edge; count++;
    }
    const mean=sum/Math.max(1,count);
    return sumSq/Math.max(1,count)-mean*mean;
  } catch { return 0; }
}
async function captureMacroFocusBracket(canvas,context) {
  if(!scannerMacroEnabled||!liveCameraStream)return false;
  const track=liveCameraStream.getVideoTracks()[0],caps=track?.getCapabilities?.()||{},range=caps.focusDistance,modes=Array.isArray(caps.focusMode)?caps.focusMode:[];
  const min=Number(range?.min),max=Number(range?.max),hasManual=Boolean(range&&modes.includes("manual")&&Number.isFinite(max)&&Number.isFinite(min)&&max-min>=.15);
  const distances=hasManual?[min+(max-min)*.42,min+(max-min)*.70,max]:[null,null,null];
  let bestScore=-1,bestDistance=null;const bestCanvas=document.createElement("canvas");bestCanvas.width=canvas.width;bestCanvas.height=canvas.height;const bestContext=bestCanvas.getContext("2d");
  $("scanner-focus-label").textContent=hasManual?"Макро: серия фокуса":"Макро: серия автофокуса";
  $("camera-state").textContent=hasManual?"Делаю три кадра с разной дистанцией фокуса и выбираю самый резкий…":"Оптический ручной фокус недоступен. Делаю серию кадров с автофокусом и выбираю наиболее резкий…";
  for(let i=0;i<3;i++){try{if(hasManual)await track.applyConstraints({advanced:[{focusMode:"manual",focusDistance:distances[i]}]});else if(modes.includes("continuous"))await track.applyConstraints({advanced:[{focusMode:"continuous"}]});await new Promise(resolve=>setTimeout(resolve,hasManual?190:240));context.clearRect(0,0,canvas.width,canvas.height);context.filter="brightness("+Math.max(1.04,lightCompensation).toFixed(2)+") contrast(1.18) saturate(1.06)";context.drawImage(liveVideo,0,0,canvas.width,canvas.height);context.filter="none";const score=measureMacroSharpness(canvas);if(score>bestScore){bestScore=score;bestDistance=distances[i];bestContext.clearRect(0,0,bestCanvas.width,bestCanvas.height);bestContext.drawImage(canvas,0,0);}}catch(error){console.warn("Macro bracket frame failed:",error);}}
  if(bestScore<0)return false;context.clearRect(0,0,canvas.width,canvas.height);context.drawImage(bestCanvas,0,0);
  if(hasManual && bestDistance!==null && !modes.includes("continuous")){try{await track.applyConstraints({advanced:[{focusMode:"manual",focusDistance:bestDistance}]});}catch{}}else{await applyScannerFocus(track);}
  $("scanner-focus-label").textContent=hasManual?"Макро: лучший фокус из 3":"Макро: лучший автофокус из 3";return true;
}
async function captureLiveFrame(sendAutomatically=false,objectScan=liveCameraScanMode,detection=null) {
  if(!liveVideo?.videoWidth || liveFrameBusy) return false;
  liveFrameBusy=true;
  try {
    const source=document.createElement("canvas"), scale=Math.min(1,2400/liveVideo.videoWidth);
    source.width=Math.round(liveVideo.videoWidth*scale); source.height=Math.round(liveVideo.videoHeight*scale);
    const sourceCtx=source.getContext("2d");
    const bracketUsed=await captureMacroFocusBracket(source,sourceCtx);
    if(!bracketUsed) {
      sourceCtx.filter="brightness("+Math.max(1.04,lightCompensation).toFixed(2)+") contrast(1.16) saturate(1.05)";
      sourceCtx.drawImage(liveVideo,0,0,source.width,source.height);
      sourceCtx.filter="none";
    }
    const output=document.createElement("canvas");
    const maskFresh=objectScan&&latestMaskBounds&&Date.now()-latestMaskAt<1800&&isMaskForDetection(detection);
    // Automatic object scans must never degrade to a detector rectangle or a
    // guessed centre crop. Manual shutter capture remains available.
    if(sendAutomatically&&objectScan&&!maskFresh) {
      throw new Error("Настоящий контур предмета устарел или не получен. Автоматический снимок отменён; продолжаю поиск силуэта.");
    }
    if(objectScan && (maskFresh||detection?.boundingBox)) {
      const bounds=maskFresh?latestMaskBounds:{x:detection.boundingBox.originX,y:detection.boundingBox.originY,width:detection.boundingBox.width,height:detection.boundingBox.height};
      const padX=bounds.width*.12,padY=bounds.height*.12;
      const sx=Math.max(0,Math.floor((bounds.x-padX)*scale)),sy=Math.max(0,Math.floor((bounds.y-padY)*scale));
      const ex=Math.min(source.width,Math.ceil((bounds.x+bounds.width+padX)*scale)),ey=Math.min(source.height,Math.ceil((bounds.y+bounds.height+padY)*scale));
      const sw=Math.max(1,ex-sx),sh=Math.max(1,ey-sy);
      output.width=sw;output.height=sh;output.getContext("2d").drawImage(source,sx,sy,sw,sh,0,0,sw,sh);
    } else if(objectScan) {
      // Fallback for items outside the detector's fixed label set: preserve the
      // center target at higher pixel density instead of sending the whole scene.
      const cropScale=1.55, sw=Math.max(1,Math.round(source.width/cropScale)), sh=Math.max(1,Math.round(source.height/cropScale));
      const sx=Math.max(0,Math.floor((source.width-sw)/2)), sy=Math.max(0,Math.floor((source.height-sh)/2));
      output.width=sw; output.height=sh;
      output.getContext("2d").drawImage(source,sx,sy,sw,sh,0,0,sw,sh);
    } else {output.width=source.width;output.height=source.height;output.getContext("2d").drawImage(source,0,0);}
    sharpenCapturedImage(output);
    const blob=await new Promise(resolve=>output.toBlob(resolve,"image/jpeg",0.96));
    if(!blob) throw new Error("Не удалось сохранить кадр.");
    if(!config().url || !token()) throw new Error("Сначала войдите в OMNIA.");
    const prompt=objectScan
      ? ""
      : ($("prompt").value.trim() || "Проанализируй изображение. Отдели видимые факты от предположений.");
    $("camera-state").textContent=objectScan?"Предмет зафиксирован. Передаю увеличенное изображение на анализ…":"Передаю снимок на анализ…";
    const ok=await sendChat(prompt,new File([blob],objectScan?"omnia-detected-object.jpg":"omnia-camera-photo.jpg",{type:"image/jpeg"}),[],objectScan);
    if(objectScan) selectedObjectScanMode=false;
    if(!sendAutomatically && !objectScan) $("prompt").value="";
    return Boolean(ok);
  } catch(error) {$("camera-state").textContent=error.message || "Не удалось передать кадр.";return false;}
  finally {liveFrameBusy=false;}
}
$("live-camera-start")?.addEventListener("click",()=>{document.querySelector(".media-menu")?.removeAttribute("open");startLiveCamera("",true);});
$("scanner-macro-toggle")?.addEventListener("click",toggleScannerMacro);
$("live-camera-switch")?.addEventListener("click",()=>{const id=cameraDeviceSelect?.value || "";if(id)startLiveCamera(id,liveCameraScanMode);});
$("live-camera-capture")?.addEventListener("click",()=>captureLiveFrame(false,true,stableDetection?.detection));
$("live-camera-auto")?.addEventListener("click",()=>{
  if(detectorActive){detectorActive=false;if(detectorTimer)clearTimeout(detectorTimer);detectorTimer=null;$("live-camera-auto").textContent="↻ Новый поиск";$("camera-state").textContent="Поиск приостановлен.";}
  else if(liveCameraStream && liveCameraScanMode) startObjectDetection();
});
$("live-camera-stop")?.addEventListener("click",stopLiveCamera);
$("object-scan-button")?.addEventListener("click",()=>{document.querySelector(".media-menu")?.removeAttribute("open");$("prompt").value="";startLiveCamera("",true);});
window.addEventListener("pagehide",stopLiveCamera);

async function loadMemoryRelations(item, panel) {
  panel.replaceChildren();
  const base = config().url?.replace(/\/$/, "");
  if (!item?.serverId || !base || !token()) {
    panel.textContent = "Связи доступны после синхронизации записи с сервером.";
    return;
  }
  const status = document.createElement("p");
  status.textContent = "Загружаю связи…";
  panel.append(status);
  try {
    const response = await fetch(base + "/v1/memory/" + encodeURIComponent(item.serverId) + "/relations", {
      headers: {"Authorization":"Bearer " + token()}
    });
    if (!response.ok) throw new Error("Не удалось загрузить связи памяти.");
    const data = await response.json();
    panel.replaceChildren();
    const edges = data.items || [];
    if (!edges.length) {
      const empty = document.createElement("p");
      empty.textContent = "Связей пока нет. Добавьте явную связь между двумя записями.";
      panel.append(empty);
    }
    const labels = {
      supports:"поддерживает", contradicts:"противоречит",
      derived_from:"получено из", related_to:"связано с", supersedes:"заменяет"
    };
    edges.forEach(edge => {
      const line = document.createElement("div");
      line.className = "memory-relation-row";
      const relatedText = edge.direction === "incoming" ? edge.source_text : edge.target_text;
      const direction = edge.direction === "incoming" ? "←" : "→";
      line.textContent = direction + " " + (labels[edge.relation_type] || edge.relation_type) + ": " + String(relatedText || "").slice(0, 500);
      const removeEdge = document.createElement("button");
      removeEdge.type = "button";
      removeEdge.textContent = "Удалить связь";
      removeEdge.addEventListener("click", async () => {
        try {
          const deleted = await fetch(base + "/v1/memory/relations/" + encodeURIComponent(edge.id), {
            method:"DELETE", headers:{"Authorization":"Bearer " + token()}
          });
          if (!deleted.ok) throw new Error("Сервер не подтвердил удаление связи.");
          await loadMemoryRelations(item, panel);
        } catch (error) {
          status.textContent = error.message || "Не удалось удалить связь.";
          panel.prepend(status);
        }
      });
      const row = document.createElement("div");
      row.className = "memory-relation-entry";
      row.append(line, removeEdge);
      panel.append(row);
    });
    const form = document.createElement("form");
    form.className = "memory-relation-form";
    const target = document.createElement("select");
    target.required = true;
    const placeholder = document.createElement("option");
    placeholder.value = ""; placeholder.textContent = "Выберите связанную запись";
    target.append(placeholder);
    store.read("omnia.memory", []).filter(other => other.serverId && String(other.serverId) !== String(item.serverId)).forEach(other => {
      const option = document.createElement("option");
      option.value = String(other.serverId);
      option.textContent = "#" + other.serverId + " — " + String(other.text || "").slice(0, 90);
      target.append(option);
    });
    const relationType = document.createElement("select");
    relationType.required = true;
    [
      ["supports","Поддерживает"],["contradicts","Противоречит"],
      ["derived_from","Получено из"],["related_to","Связано"],["supersedes","Заменяет"]
    ].forEach(([value,label]) => {
      const option = document.createElement("option");
      option.value = value; option.textContent = label; relationType.append(option);
    });
    const rationale = document.createElement("input");
    rationale.type = "text"; rationale.maxLength = 1200; rationale.minLength = 10;
    rationale.required = true; rationale.placeholder = "Почему эти записи связаны? (минимум 10 символов)";
    const submit = document.createElement("button");
    submit.type = "submit"; submit.textContent = "Добавить связь";
    form.append(target, relationType, rationale, submit);
    form.addEventListener("submit", async event => {
      event.preventDefault();
      if (!target.value) return;
      submit.disabled = true;
      try {
        const saved = await fetch(base + "/v1/memory/" + encodeURIComponent(item.serverId) + "/relations", {
          method:"POST",
          headers:{"Content-Type":"application/json","Authorization":"Bearer " + token()},
          body:JSON.stringify({
            target_memory_id:Number(target.value),
            relation_type:relationType.value,
            rationale:rationale.value.trim()
          })
        });
        const result = await saved.json().catch(() => ({}));
        if (!saved.ok) throw new Error(result.detail || "Не удалось сохранить связь.");
        await loadMemoryRelations(item, panel);
      } catch (error) {
        status.textContent = error.message || "Не удалось сохранить связь.";
        panel.prepend(status);
        submit.disabled = false;
      }
    });
    panel.append(form);
  } catch (error) {
    panel.replaceChildren();
    const message = document.createElement("p");
    message.textContent = error.message || "Граф памяти временно недоступен.";
    panel.append(message);
  }
}

function renderMemory() {
  const items = store.read("omnia.memory", []);
  $("memory-list").innerHTML = "";
  items.forEach((item, index) => {
    const el = document.createElement("div");
    el.className = "memory-item";
    const remove = document.createElement("button");
    remove.type = "button"; remove.textContent = "Удалить";
    remove.addEventListener("click", async () => {
      const next = store.read("omnia.memory", []);
      const item = next[index];
      if (item?.serverId && config().url && token()) {
        try {
          const response = await fetch(config().url.replace(/\/$/, "") + "/v1/memory/" + encodeURIComponent(item.serverId), {
            method:"DELETE", headers:{"Authorization":"Bearer " + token()}
          });
          if (!response.ok && response.status !== 404) throw new Error("Сервер не подтвердил удаление заметки.");
        } catch (error) {
          $("server-state").textContent = error.message || "Не удалось удалить заметку из серверной памяти.";
          return;
        }
      }
      next.splice(index, 1);
      store.write("omnia.memory", next); renderMemory();
    });
    const content = document.createElement("span"); content.textContent = item.text;
    const relationsButton = document.createElement("button");
    relationsButton.type = "button"; relationsButton.textContent = "Связи";
    const relationsPanel = document.createElement("div");
    relationsPanel.className = "memory-relations";
    relationsPanel.hidden = true;
    relationsButton.addEventListener("click", async () => {
      relationsPanel.hidden = !relationsPanel.hidden;
      if (!relationsPanel.hidden) await loadMemoryRelations(item, relationsPanel);
    });
    el.append(remove, content, relationsButton, relationsPanel);
    $("memory-list").append(el);
  });
}
async function syncPersistentMemory() {
  if (!config().url || !token()) return;
  const base = config().url.replace(/\/$/, "");
  try {
    let localItems = store.read("omnia.memory", []);
    for (const item of localItems.filter(entry => !entry.serverId)) {
      const saved = await fetch(base + "/v1/memory", {
        method: "POST",
        headers: {"Content-Type":"application/json","Authorization":"Bearer " + token()},
        body: JSON.stringify({text:item.text})
      });
      if (!saved.ok) continue;
      const data = await saved.json();
      item.serverId = data.item.id;
      store.write("omnia.memory", localItems);
    }
    const response = await fetch(base + "/v1/memory", {
      headers: {"Authorization":"Bearer " + token()}
    });
    if (!response.ok) {
      $("server-state").textContent = "Сервер подключён, но синхронизация памяти пока не подтверждена.";
      return;
    }
    const data = await response.json();
    const localOnly = localItems.filter(item => !item.serverId);
    const remote = (data.items || []).map(item => ({text:item.text,at:Date.parse(item.created_at),serverId:item.id}));
    const knownIds = new Set(remote.map(item => String(item.serverId)));
    const merged = [...remote, ...localOnly].filter((item,index,array) =>
      item.serverId ? knownIds.has(String(item.serverId)) && array.findIndex(x => String(x.serverId) === String(item.serverId)) === index : true
    );
    store.write("omnia.memory", merged.slice(0,200));
    $("server-state").textContent = "Сервер подключён. Память синхронизирована с базой данных.";
    renderMemory();
  } catch {
    $("server-state").textContent = "Сервер подключён, но синхронизация памяти не удалась. Локальные заметки сохранены.";
  }
}
// ChatGPT-like mobile drawer: swipe left on the open panel to close it;
// swipe right from the left screen edge to reopen it.
const sidebar = $("app-sidebar"), menuToggle = $("menu-toggle"), backdrop = $("sidebar-backdrop");
function closeSidebar() { sidebar?.classList.remove("open"); if (backdrop) backdrop.hidden = true; menuToggle?.setAttribute("aria-expanded","false"); }
function openSidebar() { sidebar?.classList.add("open"); if (backdrop) backdrop.hidden = false; menuToggle?.setAttribute("aria-expanded","true"); }
menuToggle?.addEventListener("click",() => sidebar?.classList.contains("open") ? closeSidebar() : openSidebar());
backdrop?.addEventListener("click",closeSidebar);
let sidebarGesture=null,sidebarSwallowClickUntil=0;
document.addEventListener("pointerdown",event=>{
  if(!event.isPrimary || event.button>0 || event.pointerType==="touch" || !sidebar)return;
  const isOpen=sidebar.classList.contains("open");
  const startedInside=isOpen&&sidebar.contains(event.target);
  const startedAtEdge=!isOpen&&event.clientX<=28;
  if(!startedInside&&!startedAtEdge)return;
  sidebarGesture={pointerId:event.pointerId,startX:event.clientX,startY:event.clientY,startedInside,startedAtEdge,horizontal:false};
},{capture:true});
document.addEventListener("pointermove",event=>{
  const gesture=sidebarGesture;
  if(!gesture||gesture.pointerId!==event.pointerId)return;
  const dx=event.clientX-gesture.startX,dy=event.clientY-gesture.startY;
  if(Math.abs(dx)>9&&Math.abs(dx)>Math.abs(dy)*1.15){
    gesture.horizontal=true;
    if(event.cancelable)event.preventDefault();
  }
},{capture:true,passive:false});
document.addEventListener("pointerup",event=>{
  const gesture=sidebarGesture;
  if(!gesture||gesture.pointerId!==event.pointerId)return;
  sidebarGesture=null;
  const dx=event.clientX-gesture.startX,dy=event.clientY-gesture.startY;
  if(!gesture.horizontal||Math.abs(dx)<64||Math.abs(dx)<Math.abs(dy)*1.2)return;
  sidebarSwallowClickUntil=Date.now()+400;
  if(gesture.startedInside&&dx<0)closeSidebar();
  else if(gesture.startedAtEdge&&dx>0)openSidebar();
},{capture:true});
document.addEventListener("pointercancel",event=>{
  if(sidebarGesture?.pointerId===event.pointerId)sidebarGesture=null;
},{capture:true});
// Native touch handlers are used on phones: a horizontal swipe closes the open
// drawer; a rightward swipe beginning at the left screen edge opens it again.
let sidebarTouchGesture=null;
document.addEventListener("touchstart",event=>{
  if(!sidebar||event.touches.length!==1)return;
  const touch=event.touches[0],isOpen=sidebar.classList.contains("open");
  const startedInside=isOpen&&sidebar.contains(event.target);
  const startedAtEdge=!isOpen&&touch.clientX<=32;
  if(!startedInside&&!startedAtEdge)return;
  sidebarTouchGesture={startX:touch.clientX,startY:touch.clientY,startedInside,startedAtEdge,horizontal:false};
},{capture:true,passive:true});
document.addEventListener("touchmove",event=>{
  const gesture=sidebarTouchGesture;
  if(!gesture||event.touches.length!==1)return;
  const touch=event.touches[0],dx=touch.clientX-gesture.startX,dy=touch.clientY-gesture.startY;
  if(Math.abs(dx)>8&&Math.abs(dx)>Math.abs(dy)*1.15){
    gesture.horizontal=true;
    if(event.cancelable)event.preventDefault();
  }
},{capture:true,passive:false});
document.addEventListener("touchend",event=>{
  const gesture=sidebarTouchGesture;
  if(!gesture)return;
  sidebarTouchGesture=null;
  const touch=event.changedTouches[0],dx=touch.clientX-gesture.startX,dy=touch.clientY-gesture.startY;
  if(!gesture.horizontal||Math.abs(dx)<56||Math.abs(dx)<Math.abs(dy)*1.2)return;
  sidebarSwallowClickUntil=Date.now()+400;
  if(gesture.startedInside&&dx<0)closeSidebar();
  else if(gesture.startedAtEdge&&dx>0)openSidebar();
},{capture:true,passive:true});
document.addEventListener("touchcancel",()=>{sidebarTouchGesture=null;},{capture:true,passive:true});
document.addEventListener("click",event=>{
  if(Date.now()>sidebarSwallowClickUntil)return;
  sidebarSwallowClickUntil=0;
  event.preventDefault();event.stopPropagation();
},{capture:true});
$("new-chat-button")?.addEventListener("click",() => {
  store.write("omnia.messages",[]); store.write("omnia.chat.startedAt",Date.now()); renderMessages(); $("prompt").value = ""; $("chat-search").value = "";
  document.querySelectorAll(".message").forEach(item => item.hidden = false);
  document.querySelector(".sidebar-link[data-view='chat']")?.click();
  closeSidebar(); $("prompt").focus(); setStatus("Новый диалог на этом устройстве");
});
$("chat-search")?.addEventListener("input",event => {
  const query = event.target.value.trim().toLocaleLowerCase("ru");
  $("messages").querySelectorAll(".message").forEach(item => { item.hidden = Boolean(query) && !item.textContent.toLocaleLowerCase("ru").includes(query); });
});
document.querySelectorAll(".tab").forEach(button => button.addEventListener("click",closeSidebar));

$("memory-form").addEventListener("submit", async event => {
  event.preventDefault();
  const text = $("memory-text").value.trim(); if (!text) return;
  const item = {text, at:Date.now()};
  if (config().url && token()) {
    try {
      const response = await fetch(config().url.replace(/\/$/, "") + "/v1/memory", {
        method:"POST",
        headers:{"Content-Type":"application/json","Authorization":"Bearer " + token()},
        body:JSON.stringify({text})
      });
      if (response.ok) {
        const data = await response.json();
        item.serverId = data.item.id;
      }
    } catch {}
  }
  const items = store.read("omnia.memory", []);
  items.unshift(item); store.write("omnia.memory", items);
  $("memory-text").value = ""; renderMemory();
});
document.querySelectorAll(".tab").forEach(button => button.addEventListener("click", () => {
  const selectedView = button.dataset.view;
  // Sidebar and compact navigation controls represent the same destination.
  // Keep every matching control in sync instead of highlighting only the tapped copy.
  document.querySelectorAll(".tab").forEach(tab => {
    const active = tab.dataset.view === selectedView;
    tab.classList.toggle("active", active);
    if (active) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  });
  document.querySelectorAll(".view").forEach(view => {
    view.hidden = view.id !== "view-" + selectedView;
  });
  closeSidebar();
  if (selectedView === "kernel") {
    refreshKernelHistory();
    if (kernelHistoryPollingTimer === null) {
      kernelHistoryPollingTimer = window.setInterval(() => {
        if (!document.hidden && !$("view-kernel")?.hidden) refreshKernelHistory();
      }, 5000);
    }
  } else if (kernelHistoryPollingTimer !== null) {
    window.clearInterval(kernelHistoryPollingTimer);
    kernelHistoryPollingTimer = null;
  }
  window.scrollTo({top:0, behavior:window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth"});
}));
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && sidebar?.classList.contains("open")) closeSidebar();
});
$("server-form").addEventListener("submit", async event => {
  event.preventDefault();
  const url = $("server-url").value.trim().replace(/\/$/, "");
  const password = $("server-password").value;
  if (!url || !password) return;
  $("server-connect").disabled = true; setStatus("Подключение…");
  try {
    const response = await fetch(url + "/v1/session", {
      method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({password})
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Не удалось войти");
    store.write("omnia.server",{url});
    localStorage.setItem("omnia.session",data.access_token);
    $("server-password").value = "";
    $("server-state").textContent = "Сервер подключён. Сессия действует ограниченное время.";
    setStatus("ИИ подключён");
  } catch(error) {
    $("server-state").textContent = error.message || "Ошибка подключения";
    setStatus("Нет подключения");
  } finally { $("server-connect").disabled = false; }
});
$("server-url").value = config().url || (location.origin.startsWith("http") ? location.origin : "");
async function refreshModulesStatus() {
  if (!config().url || !token()) return;
  const container = $("modules-status");
  if (!container) return;
  container.textContent = "Запрашиваю состояние модулей…";
  try {
    const response = await fetch(config().url.replace(/\/$/, "") + "/v1/tools", {
      headers:{"Authorization":"Bearer " + token()}
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Не удалось получить состояние модулей.");
    const rows = [
      ["Облачный ИИ", data.chat, "не настроен"],
      ["Поиск в интернете", data.web_search, "не настроен"],
      ["Контекст создателя", data.creator_context, "не включён"],
      ["Память телефона", data.device_memory_context, "не включена"],
      ["Долговременная память PostgreSQL", data.persistent_server_memory, "не подключена"],
      ["Независимая проверка памяти", data.memory_verification, "нужны отдельные учётные данные проверяющего"],
      ["История диалога на сервере", data.persistent_chat_history, "не подключена"],
      ["Параллельная команда агентов", data.team_orchestration, "не включена"],
      ["Поиск по долговременной памяти", Boolean(data.memory_retrieval && data.persistent_server_memory), "не подключён"],
      ["Граф связей долговременной памяти", Boolean(data.memory_graph?.available), "не подключён"],
      ["Анализ изображений", data.image_analysis, "не настроен"],
      ["Сервер push-уведомлений", data.push_notifications, "не настроен"],
      ["Автоматизация напоминаний", data.scheduled_automation, "не запущена"],
      ["Telegram", data.telegram, "нужны токен бота и ID пользователя"],
      ["Локальная языковая модель", data.local_model, "пока не реализована"]
    ];
    const list = document.createElement("div");
    rows.forEach(([name, enabled, missing]) => {
      const line = document.createElement("p");
      line.textContent = (enabled ? "✓ " : "— ") + name + ": " + (enabled ? "готово" : missing);
      list.append(line);
    });
    const providerLine = document.createElement("p");
    const providerNames = Array.isArray(data.model_providers) ? data.model_providers.map(item => item.name + " (" + item.model + ")") : [];
    const visionNames = Array.isArray(data.image_capable_providers) ? data.image_capable_providers.join(", ") : "не определены";
    providerLine.textContent = "Маршрутизатор ИИ: " + (providerNames.length ? providerNames.join(", ") : "нет настроенных ключей") + ". Модели с поддержкой изображений: " + visionNames + ". При ошибке OMNIA переключается на следующую совместимую независимую модель; модели OpenRouter используют общий лимит одного аккаунта.";
    list.append(providerLine);
    const agents = document.createElement("p");
    const labels = {coordinator:"координатор",researcher:"исследователь",analyst:"аналитик",lawyer:"юрист",financier:"финансист",psychologist:"психологический помощник",medical:"медицинский помощник",antiquarian:"антиквар",archaeology_historian:"археолог-историк",engineer:"инженер ПО",security:"специалист по безопасности"};
    agents.textContent = "Доступные роли: " + (Array.isArray(data.specialist_agents) ? data.specialist_agents.map(name => labels[name] || name).join(", ") : "не получены") + ". Схема: координатор → до двух параллельных специалистов → аналитик. Облачный ответ зависит от доступности провайдеров.";
    list.append(agents);
    try {
      const diagnosticsResponse = await fetch(config().url.replace(/\/$/, "") + "/v1/diagnostics", {headers:{"Authorization":"Bearer " + token()}});
      if (diagnosticsResponse.ok) {
        const diagnostics = await diagnosticsResponse.json();
        const runtime = document.createElement("p");
        const cooling = (diagnostics.providers || []).filter(item => item.cooldown_remaining_seconds > 0).map(item => item.id + ": пауза " + item.cooldown_remaining_seconds + " с");
        const memoryCount = diagnostics.memory?.saved_note_count;
        const relationCount = diagnostics.memory?.relation_count;
        const verifierStatus = diagnostics.memory_verification?.status === "ready" ? "настроена" : "не настроена: нужны OMNIA_MEMORY_VERIFIER_ID и OMNIA_MEMORY_VERIFIER_PASSWORD";
        runtime.textContent = "Диагностика: серверная память " + (diagnostics.memory?.ready ? "доступна (" + memoryCount + " записей)" : "недоступна") + "; граф связей: " + (diagnostics.memory?.ready ? (relationCount ?? 0) + " связей" : "недоступен") + "; независимая проверка памяти: " + verifierStatus + "; модели на паузе: " + (cooling.join(", ") || "нет") + "; Telegram: " + (diagnostics.telegram?.ready ? "настроен" : "не хватает переменных " + (diagnostics.telegram?.missing_variable_names || []).join(", ")) + "; локальная модель: " + (diagnostics.local_model?.ready ? "готова" : "не установлена");
        list.append(runtime);
      }
    } catch {}
    container.replaceChildren(list);
  } catch (error) {
    container.textContent = error.message || "Ошибка проверки модулей.";
  }
}
$("modules-refresh")?.addEventListener("click", refreshModulesStatus);
$("creator-test-button")?.addEventListener("click", async () => {
  $("creator-test-button").disabled = true;
  $("creator-test-state").textContent = "Проверяю контекст создателя через облачную модель…";
  try {
    const response = await fetch(config().url.replace(/\/$/, "") + "/v1/diagnostics/creator", {
      method:"POST", headers:{"Authorization":"Bearer " + token()}
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Проверка контекста создателя не прошла.");
    $("creator-test-state").textContent = "Ответ OMNIA: " + data.reply;
  } catch (error) {
    $("creator-test-state").textContent = error.message || "Ошибка проверки контекста создателя.";
  } finally { $("creator-test-button").disabled = false; }
});
$("local-model-check")?.addEventListener("click", async () => {
  const button = $("local-model-check");
  const state = $("local-model-state");
  button.disabled = true;
  state.textContent = "Проверяю WebGPU и доступное хранилище. Ничего не скачиваю…";
  try {
    if (!navigator.gpu) {
      state.textContent = "WebGPU в этом браузере недоступен. Локальная LLM пока не сможет запускаться через браузер.";
      return;
    }
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      state.textContent = "Браузер не смог получить GPU-адаптер. Локальная модель не запущена.";
      return;
    }
    const storage = navigator.storage && navigator.storage.estimate
      ? await navigator.storage.estimate() : null;
    const freeBytes = storage && storage.quota != null
      ? Math.max(0, storage.quota - (storage.usage || 0)) : null;
    const freeText = freeBytes == null ? "объём свободного хранилища не сообщён браузером"
      : "свободный лимит браузерного хранилища ≈ " + (freeBytes / (1024 ** 3)).toFixed(2) + " ГБ";
    const ramText = navigator.deviceMemory ? "оценка RAM браузером: " + navigator.deviceMemory + " ГБ" : "оценка RAM недоступна";
    const f16 = adapter.features && adapter.features.has("shader-f16");
    const status = freeBytes != null && freeBytes < 1.5 * 1024 ** 3
      ? "Места мало для безопасной загрузки маленькой модели."
      : "WebGPU доступен предварительно; можно рассматривать только маленькую модель. На Android совместимость GPU ещё надо проверить реальным запуском.";
    state.textContent = "WebGPU: доступен. " + freeText + ". " + ramText + ". shader-f16: " + (f16 ? "есть" : "нет") + ". " + status + " Ничего не скачано.";
  } catch (error) {
    state.textContent = "Проверка WebGPU завершилась ошибкой: " + (error.message || "неизвестная ошибка") + ". Ничего не скачано.";
  } finally {
    button.disabled = false;
  }
});
$("vision-test-button")?.addEventListener("click", async () => {
  $("vision-test-button").disabled = true;
  $("vision-test-state").textContent = "Проверяю поддержку изображений облачной моделью…";
  try {
    const response = await fetch(config().url.replace(/\/$/, "") + "/v1/diagnostics/vision", {
      method:"POST", headers:{"Authorization":"Bearer " + token()}
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Проверка анализа изображений не прошла.");
    $("vision-test-state").textContent = "Анализ изображений работает. Модель: " + data.model + ". Ответ: " + data.reply;
  } catch (error) {
    $("vision-test-state").textContent = error.message || "Ошибка проверки зрения ИИ.";
  } finally { $("vision-test-button").disabled = false; }
});
$("ai-test-button")?.addEventListener("click", async () => {
  $("ai-test-button").disabled = true;
  $("ai-test-state").textContent = "Проверяю каждое подключение отдельно. Проверка может расходовать лимит API…";
  try {
    const response = await fetch(config().url.replace(/\/$/, "") + "/v1/diagnostics/providers", {
      method:"POST", headers:{"Authorization":"Bearer " + token()}
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Не удалось проверить подключения.");
    const statusLabels = {working:"работает",failed:"ошибка",cooldown:"временная пауза"};
    const lines = (data.providers || []).map(item =>
      (item.id || "модель") + " (" + (item.model || "модель не указана") + "): " +
      (statusLabels[item.status] || item.status) +
      (item.latency_ms != null ? ", " + item.latency_ms + " мс" : "") +
      (item.reason ? " — " + item.reason : "") +
      (item.cooldown_remaining_seconds ? " — ещё " + item.cooldown_remaining_seconds + " с" : "")
    );
    const summary = data.summary || {};
    $("ai-test-state").textContent =
      "Проверено: " + (data.checked || 0) + ". Работают: " + (summary.working || 0) +
      "; ошибки: " + (summary.failed || 0) + "; пауза: " + (summary.cooldown || 0) +
      (lines.length ? "\n" + lines.join("\n") : "\nНет настроенных провайдеров.");
  } catch (error) {
    $("ai-test-state").textContent = error.message || "Проверка подключений не прошла.";
  } finally { $("ai-test-button").disabled = false; }
});
async function refreshTelegramStatus() {
  if (!config().url || !token()) return;
  try {
    const response = await fetch(config().url.replace(/\/$/, "") + "/v1/telegram/status", {
      headers:{"Authorization":"Bearer " + token()}
    });
    const data = await response.json();
    if (response.ok) $("telegram-state").textContent = data.configured
      ? "Telegram настроен. Разрешённых пользователей: " + data.allowed_users_count
      : "Telegram пока не настроен на сервере.";
  } catch {
    $("telegram-state").textContent = "Не удалось проверить Telegram.";
  }
}
$("telegram-connect")?.addEventListener("click", async () => {
  $("telegram-connect").disabled = true;
  $("telegram-state").textContent = "Настраиваю webhook Telegram…";
  try {
    const response = await fetch(config().url.replace(/\/$/, "") + "/v1/telegram/configure", {
      method:"POST", headers:{"Authorization":"Bearer " + token()}
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Не удалось настроить Telegram.");
    $("telegram-state").textContent = "Telegram webhook успешно подключён.";
  } catch (error) {
    $("telegram-state").textContent = error.message || "Ошибка настройки Telegram.";
  } finally { $("telegram-connect").disabled = false; }
});
$("export-data-button")?.addEventListener("click", async () => {
  $("export-data-button").disabled = true;
  try {
    const response = await fetch(config().url.replace(/\/$/, "") + "/v1/export", {
      headers:{"Authorization":"Bearer " + token()}
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Не удалось подготовить резервную копию.");
    const blob = new Blob([JSON.stringify(data, null, 2)], {type:"application/json"});
    const objectUrl = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = objectUrl;
    link.download = "omnia-backup-" + new Date().toISOString().slice(0,10) + ".json";
    document.body.append(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(objectUrl);
    $("server-state").textContent = "Резервная копия OMNIA подготовлена.";
  } catch (error) {
    $("server-state").textContent = error.message || "Ошибка экспорта данных.";
  } finally { $("export-data-button").disabled = false; }
});
$("clear-server-history-button")?.addEventListener("click", async () => {
  if (!confirm("Удалить всю историю диалога из серверной базы PostgreSQL? Локальная копия на телефоне останется.")) return;
  $("clear-server-history-button").disabled = true;
  try {
    const response = await fetch(config().url.replace(/\/$/, "") + "/v1/history", {
      method:"DELETE", headers:{"Authorization":"Bearer " + token()}
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Не удалось удалить серверную историю.");
    const localOnly = store.read("omnia.messages", []).filter(item => !item.serverSynced);
    store.write("omnia.messages", localOnly);
    renderMessages();
    $("server-state").textContent = "Серверная история диалога удалена.";
  } catch (error) {
    $("server-state").textContent = error.message || "Ошибка удаления серверной истории.";
  } finally { $("clear-server-history-button").disabled = false; }
});
$("logout-button").addEventListener("click", () => {
  localStorage.removeItem("omnia.session");
  $("server-state").textContent = "Сессия завершена на этом устройстве.";
  setStatus("Не подключён");
  showApplication(false);
});
$("clear-button").addEventListener("click", () => {
  if (!confirm("Удалить сообщения и заметки OMNIA на этом устройстве?")) return;
  localStorage.removeItem("omnia.messages"); localStorage.removeItem("omnia.memory");
  renderMessages(); renderMemory();
});
let installPrompt;
window.addEventListener("beforeinstallprompt", event => {
  event.preventDefault(); installPrompt = event; $("install-button").hidden = false;
});
$("install-button").addEventListener("click", async () => {
  if (!installPrompt) return;
  installPrompt.prompt(); await installPrompt.userChoice;
  installPrompt = null; $("install-button").hidden = true;
});
let readyServiceWorker = null;
if ("serviceWorker" in navigator) window.addEventListener("load", () =>
  navigator.serviceWorker.register("./sw.js")
    .then(() => navigator.serviceWorker.ready)
    .then(registration => { readyServiceWorker = registration; })
    .catch(() => {})
);
async function restoreSavedCreatorSession() {
  const savedToken = token();
  const serverUrl = String(config().url || "").replace(/\\/$/, "");
  if (!savedToken || !serverUrl) {
    showApplication(false);
    return;
  }
  showApplication(false);
  setStatus("Проверяю сессию на сервере…");
  try {
    const response = await fetch(serverUrl + "/v1/session", {
      headers: { "Authorization": "Bearer " + savedToken }
    });
    if (response.status === 401 || response.status === 403) {
      localStorage.removeItem("omnia.session");
      setStatus("Сессия истекла. Войдите снова.");
      return;
    }
    if (!response.ok) throw new Error("Session validation failed");
    const data = await response.json().catch(() => ({}));
    if (data.authenticated !== true) throw new Error("Server did not confirm the session");
    setStatus("Сессия подтверждена сервером");
    showApplication(true);
    syncPersistentMemory();
    syncChatHistory();
    syncServerReminders();
    refreshTelegramStatus();
    refreshModulesStatus();
    refreshPushStatus();
    cachePushPublicKey();
  } catch {
    showApplication(false);
    setStatus("Не удалось проверить сессию. Проверьте соединение и повторите вход.");
  }
}
restoreSavedCreatorSession();
renderMessages(); renderMemory();


const agentForm = $("agent-form");
if (agentForm) agentForm.addEventListener("submit", async event => {
  event.preventDefault();
  const task = $("agent-task").value.trim();
  const agent = $("agent-kind").value;
  if (!task) return;
  $("agent-run").disabled = true;
  $("agent-result").textContent = "Агент выполняет задачу…";
  try {
    const response = await fetch(config().url.replace(/\/$/, "") + "/v1/agents", {
      method: "POST",
      headers: {"Content-Type":"application/json","Authorization":"Bearer " + token()},
      body: JSON.stringify({agent, task, memory:store.read("omnia.memory", []).slice(0,30).map(item => item.text)})
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Не удалось запустить агента");
    $("agent-result").textContent = data.reply || "Агент не вернул текстовый ответ.";
  } catch (error) {
    $("agent-result").textContent = error.message || "Ошибка запуска агента.";
  } finally { $("agent-run").disabled = false; }
});

const teamForm = $("team-form");
if (teamForm) teamForm.addEventListener("submit", async event => {
  event.preventDefault();
  const task = $("team-task").value.trim();
  if (!task) return;
  $("team-run").disabled = true;
  $("team-result").textContent = "Команда работает: координатор → профильные специалисты → аналитик. Это может занять некоторое время…";
  try {
    const response = await fetch(config().url.replace(/\/$/, "") + "/v1/team/run", {
      method: "POST",
      headers: {"Content-Type":"application/json","Authorization":"Bearer " + token()},
      body: JSON.stringify({task, memory:store.read("omnia.memory", []).slice(0,30).map(item => item.text)})
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Не удалось запустить команду");
    const result = document.createElement("div");
    const teamWarnings = [];
    if (data.partial) {
      const failed = (data.failed_agents || []).map(item => item.agent + (item.error ? ": " + item.error : "")).join("; ");
      teamWarnings.push("ЧАСТИЧНЫЙ РЕЗУЛЬТАТ: не все агенты завершили работу." + (failed ? " Сбои: " + failed : ""));
    }
    if (data.memory_context_status === "degraded") {
      teamWarnings.push("КОНТЕКСТ ДОЛГОВРЕМЕННОЙ ПАМЯТИ ЗАГРУЖЕН НЕ ПОЛНОСТЬЮ: часть записей, связей, свидетельств или одобренных уроков могла быть пропущена. Важные выводы следует сверить с исходными данными.");
    }
    const conflictSummary = data.statement_conflicts;
    if (conflictSummary && Array.isArray(conflictSummary.conflicts) && conflictSummary.conflicts.length) {
      const pairs = conflictSummary.conflicts.slice(0, 20).map(item =>
        Array.isArray(item.agents) ? item.agents.map(String).join(" ↔ ") : "неизвестные агенты"
      );
      teamWarnings.push("ОБНАРУЖЕНЫ ВОЗМОЖНЫЕ ПРОТИВОРЕЧИЯ МЕЖДУ АГЕНТАМИ: " + pairs.join("; ") +
        ". Это предварительные сигналы, а не доказательство ошибки. Сверьте исходные утверждения.");
    }
    if (conflictSummary && conflictSummary.analysis_truncated === true) {
      teamWarnings.push("ПРОВЕРКА ПРОТИВОРЕЧИЙ БЫЛА ОГРАНИЧЕНА: часть фрагментов ответов не сравнивалась.");
    }
    if (conflictSummary && (
      conflictSummary.reported_conflicts_truncated === true ||
      (Number.isFinite(conflictSummary.conflict_count) && conflictSummary.conflict_count > 20)
    )) {
      teamWarnings.push("СПИСОК ПРОТИВОРЕЧИЙ ПОКАЗАН НЕ ПОЛНОСТЬЮ: в интерфейсе отображается ограниченное число найденных пар агентов.");
    }
    teamWarnings.forEach(message => {
      const warning = document.createElement("p");
      warning.className = "hint";
      warning.textContent = message;
      result.append(warning);
    });
    (data.stages || []).forEach(stage => {
      const section = document.createElement("section");
      const heading = document.createElement("h4");
      heading.textContent = ({coordinator:"Координатор",researcher:"Исследователь",archaeology_historian:"Археолог-историк",antiquarian:"Антиквар",financier:"Финансист",lawyer:"Юрист",psychologist:"Психолог",medical:"Медицинский помощник",analyst:"Аналитик",engineer:"Инженер ПО",security:"Специалист по безопасности"})[stage.agent] || stage.agent;
      const body = document.createElement("p");
      body.textContent = stage.reply || "Нет ответа";
      section.append(heading, body);
      result.append(section);
    });
    $("team-result").replaceChildren(result);
  } catch (error) {
    $("team-result").textContent = error.message || "Ошибка работы команды.";
  } finally { $("team-run").disabled = false; }
});

let kernelHistoryPollingTimer = null;
let kernelHistoryRefreshInFlight = false;
async function refreshKernelHistory() {
  const target=$("kernel-history");
  if(!target)return;
  if(!config().url||!token()){
    target.textContent="Подключи сервер OMNIA в настройках, чтобы увидеть историю запусков.";
    return;
  }
  if(kernelHistoryRefreshInFlight)return;
  kernelHistoryRefreshInFlight = true;
  if(!target.childElementCount) target.textContent="Загружаю историю ядра…";
  try{
    const response=await fetch(config().url.replace(/\/$/,"")+"/v1/kernel/runs",{
      headers:{"Authorization":"Bearer "+token()}
    });
    const data=await response.json().catch(()=>({}));
    if(!response.ok)throw new Error(data.detail||"Не удалось загрузить историю ядра.");
    const items=Array.isArray(data.items)?data.items:[];
    if(!items.length){target.textContent="Запусков ядра пока нет.";return;}
    const expandedRunIds=new Set([...target.querySelectorAll("article[data-run-id]")].filter(card=>card.querySelector("details[open]")).map(card=>card.dataset.runId));
    const fragment=document.createDocumentFragment();
    for(const item of items.slice(0,20)){
      const card=document.createElement("article");
      card.className="agent-card";
      card.dataset.runId=String(item.id??item.run_id??item.created_at??item.task??"");
      const heading=document.createElement("h4");
      heading.textContent=String(item.task||"Задача без названия").slice(0,180);
      const meta=document.createElement("p");
      meta.className="hint";
      const date=item.created_at?new Date(item.created_at).toLocaleString():"Дата неизвестна";
      const warnings=Array.isArray(item.warnings)?item.warnings:[];
      meta.textContent="Статус: "+String(item.status||"неизвестен")+
        " · попыток: "+String(Number(item.run_attempts)||0)+
        (item.partial?" · ЧАСТИЧНО, есть незавершённые этапы":"")+" · "+date;
      const details=document.createElement("details");
      details.open=expandedRunIds.has(card.dataset.runId);
      const summary=document.createElement("summary");
      summary.textContent="Показать этапы и результат";
      const trace=Array.isArray(item.trace)?item.trace:[];
      const partialStep=trace.find(step=>step?.partial||(Array.isArray(step?.failed_agents)&&step.failed_agents.length));
      details.append(summary);
      if(partialStep){
        const partialWarning=document.createElement("p");
        partialWarning.className="hint";
        const failed=Array.isArray(partialStep.failed_agents)?partialStep.failed_agents.map(agent=>String(agent?.agent||agent)).join(", "):"";
        partialWarning.textContent="ЧАСТИЧНЫЙ ЗАПУСК: не все специалисты завершили работу"+(failed?"; сбои: "+failed:"");
        details.append(partialWarning);
      }
      if(warnings.length){
        const warningList=document.createElement("ul");
        warningList.className="hint";
        for(const warning of warnings){
          const li=document.createElement("li");
          li.textContent=String(warning);
          warningList.append(li);
        }
        details.append(warningList);
      }
      const steps=document.createElement("ol");
      for(const step of trace){
        const li=document.createElement("li");
        const extra=[step?.detail,step?.summary,step?.error?"Ошибка: "+step.error:""].filter(Boolean).join(" · ");
        li.textContent=String(step?.step||"этап")+" — "+String(step?.status||"неизвестно")+(extra?" · "+extra:"");
        steps.append(li);
      }
      const result=document.createElement("p");
      result.style.whiteSpace="pre-wrap";
      result.textContent=String(item.result||"Итог пока не сохранён.");
      details.append(steps,result);
      card.append(heading,meta,details);
      fragment.append(card);
    }
    target.replaceChildren(fragment);
  }catch(error){
    target.textContent=error.message||"Ошибка загрузки истории ядра.";
  }finally{
    kernelHistoryRefreshInFlight = false;
  }
}
$("kernel-history-refresh")?.addEventListener("click",refreshKernelHistory);

const kernelForm=$("kernel-form");
if(kernelForm)kernelForm.addEventListener("submit",async event=>{
  event.preventDefault();
  const task=$("kernel-task").value.trim();
  if(!task||!config().url||!token())return;
  const button=$("kernel-run"),target=$("kernel-result");
  button.disabled=true;
  target.textContent="Ядро запущено: планирование → агенты → независимый аудит → исправление. Подожди завершения.";
  try{
    const pendingStorageKey="omnia.kernel.pendingRequest";
    let pending=null;
    try{pending=JSON.parse(sessionStorage.getItem(pendingStorageKey)||"null");}catch(_){pending=null;}
    if(!pending||pending.task!==task||!pending.key||!pending.payload){
      const payload={task,memory:store.read("omnia.memory",[]).slice(0,30).map(item=>item.text)};
      const key=crypto.randomUUID?crypto.randomUUID():"xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g,c=>{
        const r=Math.random()*16|0;return(c==="x"?r:(r&3|8)).toString(16);
      });
      pending={task,key,payload};
      try{sessionStorage.setItem(pendingStorageKey,JSON.stringify(pending));}catch(_){/* Continue in-memory if browser storage is unavailable. */}
    }
    const response=await fetch(config().url.replace(/\/$/,"")+"/v1/kernel/execute",{
      method:"POST",headers:{"Content-Type":"application/json","Authorization":"Bearer "+token(),"Idempotency-Key":pending.key},
      body:JSON.stringify(pending.payload)
    });
    const accepted=await response.json().catch(()=>({}));
    if(!response.ok)throw new Error(accepted.detail||"Внутреннее ядро не приняло задачу.");
    const runId=accepted.run_id;
    if(!runId)throw new Error("Сервер не вернул идентификатор запуска ядра.");
    target.textContent="Задача принята сервером. Ядро выполняет её независимо от соединения с телефоном…";
    const base=config().url.replace(/\/$/,"");
    let completedRun=null;
    const deadline=Date.now()+10*60*1000;
    while(Date.now()<deadline){
      await new Promise(resolve=>setTimeout(resolve,1800));
      const historyResponse=await fetch(base+"/v1/kernel/runs",{
        headers:{"Authorization":"Bearer "+token()}
      });
      if(!historyResponse.ok)throw new Error("Не удалось получить состояние выполнения ядра.");
      const history=await historyResponse.json();
      completedRun=(history.items||[]).find(item=>item.id===runId)||null;
      if(completedRun){
        const trace=Array.isArray(completedRun.trace)?completedRun.trace:[];
        const current=trace.filter(step=>step.status==="running").map(step=>step.step);
        target.textContent=current.length?"Ядро выполняет: "+current.join(", ")+"…":"Ядро выполняет задачу…";
        if(["completed","failed"].includes(completedRun.status))break;
      }
    }
    if(!completedRun||!["completed","failed"].includes(completedRun.status))
      throw new Error("Задача продолжает выполняться на сервере. Открой историю ядра, чтобы проверить результат позже.");
    try{const saved=JSON.parse(sessionStorage.getItem(pendingStorageKey)||"null");if(saved?.key===pending.key)sessionStorage.removeItem(pendingStorageKey);}catch(_){}
    const trace=Array.isArray(completedRun.trace)?completedRun.trace:[];
    const wrap=document.createElement("div");
    const status=document.createElement("p");status.className="hint";status.textContent="Статус: "+completedRun.status+
      (completedRun.partial?" · ЧАСТИЧНО ПРОВЕРЕННЫЙ РЕЗУЛЬТАТ":"")+" · ID: "+runId;
    const warnings=Array.isArray(completedRun.warnings)?completedRun.warnings:[];
    const warningList=document.createElement("ul");
    warningList.className="hint";
    for(const warning of warnings){
      const li=document.createElement("li");
      li.textContent=String(warning);
      warningList.append(li);
    }
    const steps=document.createElement("ol");
    for(const step of trace){const li=document.createElement("li");li.textContent=step.step+" — "+step.status+(step.agents?" · "+step.agents.join(", "):"");steps.append(li);}
    const auditTitle=document.createElement("h4");auditTitle.textContent="Независимый аудит";
    const audit=document.createElement("p");audit.style.whiteSpace="pre-wrap";audit.textContent=trace.find(step=>step.step==="independent_audit")?.summary||"Аудит не завершён или не вернул текст.";
    const finalTitle=document.createElement("h4");finalTitle.textContent="Итог ядра";
    const final=document.createElement("p");final.style.whiteSpace="pre-wrap";final.textContent=completedRun.result||"Итог не сформирован.";
    wrap.append(status);
    if(warnings.length){
      const warningTitle=document.createElement("h4");
      warningTitle.textContent="Предупреждения и ограничения проверки";
      wrap.append(warningTitle,warningList);
    }
    wrap.append(steps,auditTitle,audit,finalTitle,final);target.replaceChildren(wrap);
  }catch(error){target.textContent=error.message||"Ошибка выполнения ядра.";}
  finally{button.disabled=false;refreshKernelHistory();}
});

const reminderTimers = new Map();
function reminderItems() { return store.read("omnia.reminders", []); }
async function syncServerReminders() {
  if (!config().url || !token()) return;
  const base = config().url.replace(/\/$/, "");
  try {
    const local = reminderItems();
    for (const item of local.filter(entry => !entry.serverId && !entry.done)) {
      const saved = await fetch(base + "/v1/reminders", {
        method:"POST",
        headers:{"Content-Type":"application/json","Authorization":"Bearer " + token()},
        body:JSON.stringify({title:item.title,due_at:new Date(item.at).toISOString()})
      });
      if (saved.ok) {
        const data = await saved.json();
        item.serverId = data.item.id;
        store.write("omnia.reminders", local);
      }
    }
    const response = await fetch(base + "/v1/reminders", {headers:{"Authorization":"Bearer " + token()}});
    if (!response.ok) return;
    const data = await response.json();
    const remote = (data.items || []).map(item => ({
      id:"server-"+item.id, serverId:item.id, title:item.title,
      at:Date.parse(item.due_at), done:Boolean(item.sent_at)
    }));
    const pendingLocal = local.filter(item => !item.serverId);
    const merged = [...remote, ...pendingLocal].slice(0,200);
    store.write("omnia.reminders", merged);
    merged.forEach(scheduleReminder);
    renderReminders();
  } catch {}
}
function updateNotificationState() {
  const el = $("notification-state");
  if (!el) return;
  if (!("Notification" in window)) el.textContent = "Этот браузер не поддерживает уведомления.";
  else if (Notification.permission === "granted") el.textContent = "Уведомления разрешены на этом устройстве.";
  else if (Notification.permission === "denied") el.textContent = "Уведомления запрещены в настройках браузера.";
  else el.textContent = "Разрешение ещё не получено.";
}
function vapidKeyBytes(value) {
  const padding = "=".repeat((4 - value.length % 4) % 4);
  const raw = atob((value + padding).replace(/-/g, "+").replace(/_/g, "/"));
  return Uint8Array.from([...raw].map(char => char.charCodeAt(0)));
}
async function refreshPushStatus() {
  if (!config().url || !token()) return;
  try {
    const response = await fetch(config().url.replace(/\/$/, "") + "/v1/push/status", {
      headers:{"Authorization":"Bearer " + token()}
    });
    if (!response.ok) return;
    const data = await response.json();
    const active = Boolean(data.configured && data.subscriptions > 0 && Notification.permission === "granted");
    store.write("omnia.push.enabled", active);
    if (active) $("notification-state").textContent = "Фоновые push-уведомления подключены.";
    else if (!data.configured) $("notification-state").textContent = "Сервер push-уведомлений ещё не настроен.";
    else $("notification-state").textContent = "Push-подписка на этом телефоне не активна. Нажмите «Разрешить уведомления».";
  } catch {}
}
async function cachePushPublicKey() {
  if (!config().url || !token()) return;
  try {
    const response = await fetch(config().url.replace(/\/$/, "") + "/v1/push/public-key", {
      headers:{"Authorization":"Bearer " + token()}
    });
    if (response.ok) {
      const data = await response.json();
      store.write("omnia.vapid.public", data.public_key);
    }
  } catch {}
}
async function enableNotifications() {
  if (!("Notification" in window) || !("serviceWorker" in navigator) || !("PushManager" in window)) {
    $("notification-state").textContent = "Этот браузер не поддерживает фоновые push-уведомления.";
    return;
  }
  try {
    const permission = await Notification.requestPermission();
    if (permission !== "granted") { updateNotificationState(); return; }
    if (!config().url || !token()) throw new Error("Сначала войдите в OMNIA, чтобы сохранить push-подписку.");
    const publicKey = store.read("omnia.vapid.public", "");
    if (!publicKey) throw new Error("Ключ push ещё загружается. Подождите несколько секунд и нажмите ещё раз.");
    const headers = {"Authorization":"Bearer " + token()};
    const registration = readyServiceWorker || await navigator.serviceWorker.ready;
    let subscription = await registration.pushManager.getSubscription();
    if (!subscription) {
      subscription = await registration.pushManager.subscribe({
        userVisibleOnly: true,
        applicationServerKey: vapidKeyBytes(publicKey)
      });
    }
    const saved = await fetch(config().url.replace(/\/$/, "") + "/v1/push/subscribe", {
      method:"POST",
      headers:{...headers,"Content-Type":"application/json"},
      body:JSON.stringify(subscription.toJSON())
    });
    const savedData = await saved.json();
    if (!saved.ok) throw new Error(savedData.detail || "Не удалось сохранить push-подписку.");
    const test = await fetch(config().url.replace(/\/$/, "") + "/v1/push/test", {method:"POST",headers});
    const testData = await test.json();
    if (!test.ok) throw new Error(testData.detail || "Подписка сохранена, но тестовое уведомление не доставлено.");
    store.write("omnia.push.enabled", true);
    $("notification-state").textContent = "Фоновые push-уведомления подключены. Тест отправлен на это устройство.";
  } catch (error) {
    $("notification-state").textContent = error.message || "Не удалось подключить push-уведомления.";
  }
}
$("notification-enable")?.addEventListener("click", enableNotifications);
function notifyReminder(item) {
  if (!("Notification" in window) || Notification.permission !== "granted") return;
  const title = "Напоминание OMNIA";
  const options = {body:item.title, icon:"./icons/omnia-192.png", tag:"omnia-reminder-"+item.id};
  if (navigator.serviceWorker?.controller) {
    navigator.serviceWorker.ready.then(reg => reg.showNotification(title, options)).catch(() => new Notification(title, options));
  } else new Notification(title, options);
}
function scheduleReminder(item) {
  if (item.done || reminderTimers.has(item.id)) return;
  const delay = item.at - Date.now();
  if (delay <= 0) {
    item.done = true;
    const all = reminderItems().map(x => x.id === item.id ? item : x);
    store.write("omnia.reminders", all);
    if (!item.serverId || !store.read("omnia.push.enabled", false) || Notification.permission !== "granted") notifyReminder(item);
    renderReminders();
    return;
  }
  const timer = setTimeout(() => {
    reminderTimers.delete(item.id);
    const all = reminderItems();
    const current = all.find(x => x.id === item.id);
    if (!current || current.done) return;
    if (current.at > Date.now()) { scheduleReminder(current); return; }
    current.done = true;
    store.write("omnia.reminders", all);
    if (!current.serverId || !store.read("omnia.push.enabled", false) || Notification.permission !== "granted") notifyReminder(current);
    renderReminders();
  }, Math.min(delay, 2147480000));
  reminderTimers.set(item.id, timer);
}
function renderReminders() {
  const list = $("reminder-list");
  if (!list) return;
  list.replaceChildren();
  const items = reminderItems().sort((x,y) => x.at-y.at);
  if (!items.length) { list.textContent = "Пока нет напоминаний."; return; }
  items.forEach(item => {
    const row = document.createElement("div");
    row.className = "memory-item";
    const text = document.createElement("span");
    text.textContent = new Date(item.at).toLocaleString() + " — " + item.title + (item.done ? " (выполнено)" : "");
    const remove = document.createElement("button");
    remove.type = "button"; remove.textContent = "Удалить";
    remove.addEventListener("click", async () => {
      const timer = reminderTimers.get(item.id);
      if (timer) clearTimeout(timer);
      reminderTimers.delete(item.id);
      if (item.serverId && config().url && token()) {
        try {
          const response = await fetch(config().url.replace(/\/$/, "") + "/v1/reminders/" + encodeURIComponent(item.serverId), {
            method:"DELETE", headers:{"Authorization":"Bearer " + token()}
          });
          if (!response.ok && response.status !== 404) throw new Error("Сервер не подтвердил удаление напоминания.");
        } catch (error) {
          $("notification-state").textContent = error.message || "Не удалось удалить напоминание с сервера.";
          return;
        }
      }
      store.write("omnia.reminders", reminderItems().filter(x => x.id !== item.id));
      renderReminders();
    });
    row.append(text, remove); list.append(row);
  });
}
$("reminder-form")?.addEventListener("submit", async event => {
  event.preventDefault();
  const title = $("reminder-title").value.trim();
  const at = new Date($("reminder-time").value).getTime();
  if (!title || !Number.isFinite(at) || at <= Date.now()) {
    $("notification-state").textContent = "Укажите текст и время в будущем.";
    return;
  }
  const items = reminderItems();
  const item = {id:Date.now().toString(36)+"-"+Math.random().toString(36).slice(2,8),title,at,done:false};
  if (config().url && token()) {
    try {
      const response = await fetch(config().url.replace(/\/$/, "") + "/v1/reminders", {
        method:"POST",
        headers:{"Content-Type":"application/json","Authorization":"Bearer " + token()},
        body:JSON.stringify({title,due_at:new Date(at).toISOString()})
      });
      if (response.ok) item.serverId = (await response.json()).item.id;
    } catch {}
  }
  items.push(item); store.write("omnia.reminders", items);
  $("reminder-title").value = ""; $("reminder-time").value = "";
  scheduleReminder(item); renderReminders();
});
updateNotificationState();
reminderItems().forEach(scheduleReminder);
renderReminders();


/* Chat composer actions: attachment picker and optional browser speech recognition. */
$("attach-open")?.addEventListener("click", () => {
  const menu = document.querySelector(".media-menu");
  if (!menu) return;
  menu.open = !menu.open;
  if (menu.open) menu.querySelector("summary")?.focus();
});
let voiceRecognition = null;
let voiceInputPending = false;
window.omniaVoiceResult = transcript => {
  voiceInputPending = false;
  const text = String(transcript || "").trim();
  if (text) {
    const prompt = $("prompt");
    prompt.value = (prompt.value ? prompt.value.trimEnd() + " " : "") + text;
    prompt.focus();
    $("voice-state").textContent = "Речь распознана. Проверьте текст и отправьте сообщение.";
  } else {
    $("voice-state").textContent = "Распознавание завершено без текста. Попробуйте ещё раз.";
  }
  $("voice-button").disabled = false;
  $("voice-button").textContent = "🎙";
};
window.omniaVoiceError = message => {
  voiceInputPending = false;
  $("voice-button").disabled = false;
  $("voice-button").textContent = "🎙";
  $("voice-state").textContent = "Голосовой ввод: " + String(message || "распознавание не выполнено");
};
$("voice-button")?.addEventListener("click", () => {
  if (window.OMNIA_NATIVE && typeof window.OMNIA_NATIVE.startVoiceInput === "function") {
    if (voiceInputPending) {
      $("voice-state").textContent = "Остановите системное распознавание кнопкой «Назад» или закройте окно Android.";
      return;
    }
    voiceInputPending = true;
    $("voice-state").textContent = "Запускаю системное распознавание речи Android…";
    $("voice-button").textContent = "…";
    $("voice-button").disabled = true;
    try { window.OMNIA_NATIVE.startVoiceInput(); }
    catch (error) { window.omniaVoiceError(error.message || "не удалось открыть распознавание речи"); }
    return;
  }
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRecognition) {
    $("voice-state").textContent = "В этом браузере нет распознавания речи. Откройте OMNIA в Chrome или установите Android-приложение OMNIA.";
    return;
  }
  if (voiceRecognition) {
    try { voiceRecognition.stop(); } catch {}
    voiceRecognition = null;
    $("voice-button").textContent = "🎙";
    $("voice-state").textContent = "Голосовой ввод остановлен.";
    return;
  }
  const prompt = $("prompt");
  const initialText = prompt.value.trimEnd();
  let finalTranscript = "";
  let receivedResult = false;
  voiceRecognition = new SpeechRecognition();
  voiceRecognition.lang = "ru-RU";
  voiceRecognition.continuous = false;
  voiceRecognition.interimResults = true;
  voiceRecognition.maxAlternatives = 1;
  voiceRecognition.onstart = () => {
    $("voice-button").textContent = "■";
    $("voice-state").textContent = "Слушаю… Говорите.";
  };
  voiceRecognition.onresult = event => {
    receivedResult = true;
    let interimTranscript = "";
    for (let i = event.resultIndex; i < event.results.length; i++) {
      const part = event.results[i][0]?.transcript || "";
      if (event.results[i].isFinal) finalTranscript += part;
      else interimTranscript += part;
    }
    const spoken = (finalTranscript + " " + interimTranscript).trim();
    prompt.value = (initialText ? initialText + " " : "") + spoken;
  };
  voiceRecognition.onerror = event => {
    const messages = {
      "not-allowed":"доступ к микрофону запрещён. Разрешите микрофон для OMNIA в настройках браузера.",
      "service-not-allowed":"служба распознавания речи запрещена системой.",
      "no-speech":"речь не обнаружена. Проверьте микрофон и повторите.",
      "audio-capture":"микрофон недоступен или занят другим приложением.",
      "network":"служба распознавания недоступна по сети.",
      "language-not-supported":"система не поддерживает русский язык распознавания."
    };
    window.omniaVoiceError(messages[event.error] || event.error || "ошибка распознавания");
  };
  voiceRecognition.onend = () => {
    voiceRecognition = null;
    $("voice-button").textContent = "🎙";
    if (!$("voice-state").textContent.startsWith("Голосовой ввод:")) {
      $("voice-state").textContent = receivedResult && finalTranscript.trim()
        ? "Речь распознана. Проверьте текст и отправьте сообщение."
        : "Распознавание завершено без результата. Проверьте микрофон и попробуйте снова.";
    }
    prompt.focus();
  };
  try { voiceRecognition.start(); }
  catch (error) { voiceRecognition = null; window.omniaVoiceError(error.message || "проверьте разрешение микрофона"); }
});

// Creator-controlled self-improvement: lessons are proposals, never silent self-modification.
async function loadLearningProposals(){
  const target=$("learning-list");if(!target)return;
  if(!token()){target.textContent="Сначала подключи сервер OMNIA.";return;}
  target.textContent="Загружаю предложения…";
  try{
    const response=await fetch(config().url.replace(/\/$/,"")+"/v1/learning/proposals",{headers:{"Authorization":"Bearer "+token()}});
    const data=await response.json().catch(()=>({}));
    if(!response.ok)throw new Error(data.detail||"Не удалось загрузить предложения.");
    target.replaceChildren();
    if(!data.items?.length){target.textContent="Пока нет предложений. OMNIA может формировать их по выявленным ошибкам и твоим исправлениям.";return;}
    for(const item of data.items){
      const card=document.createElement("article");card.className="agent-card";
      const title=document.createElement("strong");title.textContent=item.title;
      const status=document.createElement("p");status.className="hint";status.textContent="Статус: "+({pending:"ожидает решения создателя",approved:"одобрено создателем",rejected:"отклонено создателем"}[item.status]||item.status);
      const issue=document.createElement("p");issue.textContent="Наблюдение: "+item.observed_issue;
      const change=document.createElement("p");change.textContent="Изменение: "+item.proposed_change;
      const test=document.createElement("p");test.textContent="Проверка: "+item.validation_plan;
      card.append(title,status,issue,change,test);
      if(item.status==="pending"){
        for(const decision of ["approved","rejected"]){
          const button=document.createElement("button");button.type="button";button.className=decision==="approved"?"primary":"secondary";button.textContent=decision==="approved"?"Одобрить предложение":"Отклонить";
          button.addEventListener("click",async()=>{
            button.disabled=true;
            try{const res=await fetch(config().url.replace(/\/$/,"")+"/v1/learning/proposals/"+item.id+"/decision",{method:"POST",headers:{"Content-Type":"application/json","Authorization":"Bearer "+token()},body:JSON.stringify({decision})});const result=await res.json().catch(()=>({}));if(!res.ok)throw new Error(result.detail||"Решение не сохранено.");await loadLearningProposals();}
            catch(error){button.disabled=false;target.prepend(document.createTextNode(error.message));}
          });card.append(button);
        }
      }
      target.append(card);
    }
  }catch(error){target.textContent=error.message||"Ошибка загрузки предложений.";}
}
$("learning-form")?.addEventListener("submit",async event=>{
  event.preventDefault();const button=$("learning-form").querySelector('button[type="submit"]');button.disabled=true;
  try{
    const body={title:$("learning-title").value,observed_issue:$("learning-issue").value,proposed_change:$("learning-change").value,validation_plan:$("learning-test").value};
    const response=await fetch(config().url.replace(/\/$/,"")+"/v1/learning/proposals",{method:"POST",headers:{"Content-Type":"application/json","Authorization":"Bearer "+token()},body:JSON.stringify(body)});
    const data=await response.json().catch(()=>({}));if(!response.ok)throw new Error(data.detail||"Предложение не сохранено.");
    $("learning-form").reset();await loadLearningProposals();$("server-state").textContent="Предложение сохранено и ждёт решения создателя.";
  }catch(error){$("server-state").textContent=error.message||"Не удалось сохранить предложение.";}
  finally{button.disabled=false;}
});
$("learning-refresh")?.addEventListener("click",loadLearningProposals);


// Creator-owned learning dashboard: verified lessons feed future relevant tasks;
// maturity is not guessed until repeatable benchmark evidence exists.
async function loadLearningDashboard(){
  const maturityTarget=$("learning-maturity"),lessonsTarget=$("learning-lessons-list");
  if(!config().url||!token())return;
  try{
    const [maturityResponse,lessonsResponse]=await Promise.all([
      fetch(config().url.replace(/\/$/,"")+"/v1/learning/maturity",{headers:{"Authorization":"Bearer "+token()}}),
      fetch(config().url.replace(/\/$/,"")+"/v1/learning/lessons",{headers:{"Authorization":"Bearer "+token()}})
    ]);
    const maturity=await maturityResponse.json().catch(()=>({})),lessons=await lessonsResponse.json().catch(()=>({}));
    if(!maturityResponse.ok)throw new Error(maturity.detail||"Не удалось получить шкалу зрелости.");
    if(maturityTarget)maturityTarget.textContent="Функциональная зрелость OMNIA: НЕ ИЗМЕРЕНА. Уровень 3–4 года и выше будет присвоен только после повторяемых проверок по восьми направлениям: наблюдение, память, язык, планирование, проверка фактов, инструменты, перенос навыков и самокоррекция. Возрастная метафора не означает человеческий IQ или сознание.";
    if(lessonsTarget){
      lessonsTarget.replaceChildren();
      if(!lessons.items?.length){lessonsTarget.textContent="Пока нет проверенных уроков. Добавь исправление и подтверждение — после сохранения оно будет применяться к подходящим задачам.";return;}
      for(const item of lessons.items){
        const card=document.createElement("article");card.className="memory-item";
        const heading=document.createElement("strong");heading.textContent="["+item.category+"] "+item.lesson;
        const evidence=document.createElement("p");evidence.className="hint";evidence.textContent="Подтверждение: "+item.evidence;
        card.append(heading,evidence);lessonsTarget.append(card);
      }
    }
  }catch(error){if(maturityTarget)maturityTarget.textContent=error.message||"Ошибка проверки саморазвития.";}
}
$("learning-lesson-form")?.addEventListener("submit",async event=>{
  event.preventDefault();const form=$("learning-lesson-form"),button=form.querySelector('button[type="submit"]');button.disabled=true;
  try{
    const body={category:$("learning-lesson-category").value,lesson:$("learning-lesson").value,evidence:$("learning-lesson-evidence").value};
    const response=await fetch(config().url.replace(/\/$/,"")+"/v1/learning/lessons",{method:"POST",headers:{"Content-Type":"application/json","Authorization":"Bearer "+token()},body:JSON.stringify(body)});
    const data=await response.json().catch(()=>({}));if(!response.ok)throw new Error(data.detail||"Урок не сохранён.");
    form.reset();await loadLearningDashboard();$("server-state").textContent="Проверенный урок сохранён в ядре OMNIA.";
  }catch(error){$("server-state").textContent=error.message||"Не удалось сохранить урок.";}
  finally{button.disabled=false;}
});
if(config().url&&token()){loadLearningProposals();loadLearningDashboard();}
