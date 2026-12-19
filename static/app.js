/* static/app.js - the whole front end: three fetches and some DOM.
   All retrieval, routing and prompting happens on the server. */

const sessionId = "web-" + Math.random().toString(36).slice(2, 10);

const els = {
  messages: document.getElementById("messages"),
  form: document.getElementById("chat-form"),
  question: document.getElementById("question"),
  send: document.getElementById("send"),
  documents: document.getElementById("documents"),
  uploadForm: document.getElementById("upload-form"),
  files: document.getElementById("files"),
  uploadHint: document.getElementById("upload-hint"),
  reindex: document.getElementById("reindex"),
  reset: document.getElementById("reset"),
  chipOllama: document.getElementById("chip-ollama"),
  chipIndex: document.getElementById("chip-index"),
  banner: document.getElementById("mode-banner"),
};

/* ---------- rendering ---------- */

function bubble(text, role, extra) {
  const article = document.createElement("article");
  article.className = "message " + role;

  const box = document.createElement("div");
  box.className = "bubble";

  const p = document.createElement("p");
  p.textContent = text;
  box.appendChild(p);

  if (extra && extra.sources && extra.sources.length) {
    const sources = document.createElement("div");
    sources.className = "sources";
    extra.sources.forEach((source) => {
      const chip = document.createElement("span");
      chip.className = "source";
      const label = document.createElement("b");
      label.textContent = "[" + source.number + "] ";
      chip.appendChild(label);
      chip.appendChild(document.createTextNode(source.source + (source.chunk ? " #" + source.chunk : "")));
      chip.title = source.preview || "";
      sources.appendChild(chip);
    });
    box.appendChild(sources);
  }

  if (extra && extra.steps && extra.steps.length) {
    const details = document.createElement("details");
    details.className = "trace";
    const summary = document.createElement("summary");
    summary.textContent = "agent trace (" + extra.steps.length + " steps)";
    details.appendChild(summary);

    const body = document.createElement("div");
    body.className = "trace-body";
    extra.steps.forEach((step) => {
      const line = document.createElement("div");
      line.className = "trace-line" + (step.ok === false ? " bad" : "");
      const name = document.createElement("span");
      name.className = "step";
      name.textContent = step.name;
      const detail = document.createElement("span");
      detail.className = "detail";
      detail.textContent = step.detail;
      line.appendChild(name);
      line.appendChild(detail);
      body.appendChild(line);
    });

    if (typeof extra.latency_ms === "number") {
      const foot = document.createElement("div");
      foot.className = "trace-foot";
      foot.textContent =
        "route: " + extra.route +
        " | grounded: " + (extra.grounded ? "yes" : "no") +
        (extra.revised ? " | revised once" : "") +
        " | " + extra.latency_ms + " ms";
      body.appendChild(foot);
    }

    details.appendChild(body);
    box.appendChild(details);
  }

  article.appendChild(box);
  els.messages.appendChild(article);
  els.messages.scrollTop = els.messages.scrollHeight;
  return article;
}

function setChip(el, text, kind) {
  el.textContent = text;
  el.className = "chip" + (kind ? " " + kind : "");
}

/* ---------- documents + health ---------- */

function renderDocuments(documents) {
  els.documents.innerHTML = "";
  if (!documents.length) {
    const li = document.createElement("li");
    li.className = "muted";
    li.textContent = "No documents indexed yet.";
    els.documents.appendChild(li);
    return;
  }
  documents.forEach((item) => {
    const li = document.createElement("li");
    const name = document.createElement("span");
    name.textContent = item.source;
    const count = document.createElement("span");
    count.className = "count";
    count.textContent = item.chunks + " ch";
    li.appendChild(name);
    li.appendChild(count);
    els.documents.appendChild(li);
  });
}

function showMode(health) {
  const provider = health.provider_info || {};
  const mode = health.mode;

  if (mode === "offline") {
    setChip(els.chipOllama, "offline mode: no model", "warn");
    els.chipOllama.title = health.mode_reason || "";
    els.banner.hidden = false;
    const reason = health.mode_reason ? "Reason: " + health.mode_reason + " " : "";
    els.banner.textContent =
      "Offline mode. " + reason +
      "Answers are quoted word for word from the indexed documents, with the passage each " +
      "sentence came from. The index uses local TF-IDF vectors, so retrieval matches words, " +
      "not meaning. Retrieval, chunking and citations still work. Run python check.py to see " +
      "the exact API response.";
    return;
  }

  if (mode === "hybrid") {
    setChip(els.chipOllama, (provider.chat_model || "model") + " (lexical index)", "warn");
    els.chipOllama.title = health.embed_reason || "";
    els.banner.hidden = false;
    els.banner.textContent =
      "Answers are written by " + (provider.chat_model || "the model") +
      ". The index uses local TF-IDF vectors (words and character n-grams, " +
      "1024 dimensions, cosine similarity) because no embedding model is available to this key. " +
      "Retrieval therefore matches words, not meaning. Add an embedding model to get semantic search.";
    return;
  }

  els.banner.hidden = true;
  const label = health.provider === "gemini" ? "Gemini" : "Ollama";
  if (provider.ok) {
    setChip(els.chipOllama, label + " ok: " + provider.chat_model, "ok");
  } else if (provider.error) {
    setChip(els.chipOllama, label + " unavailable", "bad");
    els.chipOllama.title = provider.error;
  } else {
    setChip(els.chipOllama, "missing model: " + (provider.missing || []).join(", "), "warn");
    els.chipOllama.title = "missing: " + (provider.missing || []).join(", ");
  }
}

async function refresh() {
  try {
    const health = await (await fetch("/api/health")).json();
    showMode(health);

    const index = health.index || {};
    if (index.chunks) {
      setChip(els.chipIndex, index.documents + " docs / " + index.chunks + " chunks", "ok");
    } else {
      setChip(els.chipIndex, "index empty", "warn");
    }
  } catch (error) {
    setChip(els.chipOllama, "backend error", "bad");
  }

  try {
    const data = await (await fetch("/api/documents")).json();
    renderDocuments(data.documents || []);
  } catch (error) {
    /* the health chip already reports the problem */
  }
}

/* ---------- chat ---------- */

els.form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = els.question.value.trim();
  if (!text) return;

  els.question.value = "";
  bubble(text, "user");

  const pending = bubble("thinking...", "assistant");
  pending.querySelector(".bubble").classList.add("loading");
  els.send.disabled = true;

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, session_id: sessionId }),
    });
    const data = await response.json();

    pending.remove();

    if (!response.ok) {
      const message = (data && data.detail) || "request failed";
      const errorBox = bubble("Error: " + message, "assistant");
      errorBox.querySelector(".bubble").classList.add("error");
      return;
    }

    bubble(data.answer, "assistant", data);
    refresh();
  } catch (error) {
    pending.remove();
    bubble("Error: could not reach the backend (" + error.message + ")", "assistant");
  } finally {
    els.send.disabled = false;
    els.question.focus();
  }
});

els.question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    els.form.requestSubmit();
  }
});

/* ---------- upload, reindex, reset ---------- */

els.uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!els.files.files.length) {
    els.uploadHint.textContent = "Pick at least one file first.";
    return;
  }

  const body = new FormData();
  Array.from(els.files.files).forEach((file) => body.append("files", file));
  els.uploadHint.textContent = "Uploading and embedding...";

  try {
    const response = await fetch("/api/upload", { method: "POST", body });
    const data = await response.json();
    if (!response.ok) {
      els.uploadHint.textContent = "Upload failed: " + ((data && data.detail) || response.status);
      return;
    }
    const report = data.report || {};
    els.uploadHint.textContent =
      "Indexed " + (report.chunks || 0) + " chunks from " + (report.documents || 0) + " document(s)." +
      ((data.rejected && data.rejected.length) ? " Skipped: " + data.rejected.join(", ") : "");
    els.files.value = "";
    renderDocuments(data.documents || []);
    refresh();
  } catch (error) {
    els.uploadHint.textContent = "Upload failed: " + error.message;
  }
});

els.reindex.addEventListener("click", async () => {
  els.reindex.disabled = true;
  els.reindex.textContent = "Rebuilding...";
  try {
    const response = await fetch("/api/reindex", { method: "POST" });
    const data = await response.json();
    if (!response.ok) {
      els.uploadHint.textContent = "Rebuild failed: " + ((data && data.detail) || response.status);
    } else {
      const report = data.report || {};
      els.uploadHint.textContent =
        "Rebuilt: " + (report.chunks || 0) + " chunks from " + (report.documents || 0) + " document(s).";
      renderDocuments(data.documents || []);
    }
  } catch (error) {
    els.uploadHint.textContent = "Rebuild failed: " + error.message;
  } finally {
    els.reindex.disabled = false;
    els.reindex.textContent = "Rebuild index";
    refresh();
  }
});

els.reset.addEventListener("click", async () => {
  await fetch("/api/reset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId }),
  });
  els.messages.innerHTML = "";
  bubble("New conversation. The index is unchanged.", "assistant");
});

refresh();
