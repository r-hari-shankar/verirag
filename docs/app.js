// VeriRAG demo UI. Demo mode replays recorded traces; live mode streams
// real SSE events from a running backend (POST /api/chat/stream).

const $ = (sel) => document.querySelector(sel);
const chatLog = $("#chat-log");
const pipelineSteps = [...document.querySelectorAll("#pipeline-steps li")];
const samplesEl = $("#samples");
const backendUrl = $("#backend-url");
const backendStatus = $("#backend-status");

let mode = "demo";
let busy = false;

// ---------- pipeline visualisation ----------
function resetPipeline() {
  pipelineSteps.forEach((li) => li.classList.remove("active", "done"));
}

function lightNode(node) {
  pipelineSteps.forEach((li) => {
    if (li.dataset.node === node) {
      li.classList.add("active");
    } else if (li.classList.contains("active")) {
      li.classList.remove("active");
      li.classList.add("done");
    }
  });
}

// ---------- chat rendering ----------
function addMsg(cls, html) {
  const div = document.createElement("div");
  div.className = `msg ${cls}`;
  div.innerHTML = html;
  chatLog.appendChild(div);
  chatLog.scrollTop = chatLog.scrollHeight;
  return div;
}

function addTrace(event) {
  const div = document.createElement("div");
  div.className = "trace-event";
  div.innerHTML = `<span class="tnode">${escapeHtml(event.node)}</span> · ${escapeHtml(event.summary)}`;
  chatLog.appendChild(div);
  chatLog.scrollTop = chatLog.scrollHeight;
  lightNode(event.node);
}

function addFinal(answer, citations) {
  let html = `<p>${escapeHtml(answer)}</p>`;
  if (citations && citations.length) {
    html += `<div class="citations"><strong>Sources</strong>`;
    for (const c of citations) {
      html += `<div>[${c.id}] ${escapeHtml(c.source)}</div>`;
    }
    html += `</div>`;
  }
  addMsg("agent", html);
  pipelineSteps.forEach((li) => { li.classList.remove("active"); });
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---------- demo mode ----------
async function runDemoTrace(trace) {
  busy = true;
  resetPipeline();
  addMsg("user", escapeHtml(trace.question));
  await sleep(400);
  for (const ev of trace.events) {
    if (ev.type === "trace") {
      addTrace(ev.event);
      await sleep(900);
    } else if (ev.type === "final") {
      addFinal(ev.answer, ev.citations);
    }
  }
  busy = false;
}

// ---------- live mode ----------
async function runLive(question) {
  busy = true;
  resetPipeline();
  addMsg("user", escapeHtml(question));
  const base = (backendUrl.value || "http://localhost:8000").replace(/\/$/, "");
  try {
    const res = await fetch(`${base}/api/chat/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || `HTTP ${res.status}`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const frames = buffer.split("\n\n");
      buffer = frames.pop();
      for (const frame of frames) {
        const line = frame.split("\n").find((l) => l.startsWith("data: "));
        if (!line) continue;
        const payload = JSON.parse(line.slice(6));
        if (payload.type === "trace") addTrace(payload.event);
        if (payload.type === "final") addFinal(payload.answer, payload.citations);
      }
    }
  } catch (err) {
    addMsg("agent", `<p>⚠️ Could not reach the backend: ${escapeHtml(err.message)}.
      Make sure it's running (see the README) and that the URL above is correct.</p>`);
  }
  busy = false;
}

// ---------- wiring ----------
function renderSamples() {
  samplesEl.innerHTML = "";
  if (mode !== "demo") return;
  DEMO_TRACES.forEach((trace, i) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = trace.question;
    btn.onclick = () => { if (!busy) runDemoTrace(DEMO_TRACES[i]); };
    samplesEl.appendChild(btn);
  });
}

document.querySelectorAll('input[name="mode"]').forEach((radio) => {
  radio.addEventListener("change", async () => {
    mode = radio.value;
    backendUrl.disabled = mode !== "live";
    backendStatus.textContent = "";
    backendStatus.className = "";
    renderSamples();
    if (mode === "live") {
      const base = (backendUrl.value || "http://localhost:8000").replace(/\/$/, "");
      try {
        const health = await (await fetch(`${base}/api/health`)).json();
        backendStatus.textContent = health.llm
          ? `connected · ${health.llm}` : "connected · no LLM key set";
        backendStatus.className = health.llm ? "ok" : "err";
      } catch {
        backendStatus.textContent = "backend unreachable";
        backendStatus.className = "err";
      }
    }
  });
});

$("#chat-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const input = $("#chat-text");
  const question = input.value.trim();
  if (!question || busy) return;
  input.value = "";
  if (mode === "live") {
    runLive(question);
  } else {
    // In demo mode, free-text questions replay the closest recorded trace.
    const lower = question.toLowerCase();
    const match = DEMO_TRACES.find((t) =>
      t.question.toLowerCase().split(" ").filter((w) => w.length > 4)
        .some((w) => lower.includes(w))) || DEMO_TRACES[0];
    runDemoTrace({ ...match, question });
  }
});

renderSamples();

// Point GitHub links at the real repo (set at deploy time).
const REPO_URL = window.VERIRAG_REPO || "https://github.com/r-hari-shankar/verirag";
["#gh-link", "#gh-link-2"].forEach((sel) => { const a = $(sel); if (a) a.href = REPO_URL; });
