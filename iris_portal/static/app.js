import { drawPipeline, drawDevices } from "/static/graphs.js?v=3";
import { openHousehold, wireHousehold } from "/static/household.js?v=5";
import { openTools, wireTools } from "/static/tools.js?v=1";
import { openCameras, wireCameras } from "/static/cameras.js?v=2";

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];

const state = {
  settings: null,
  choices: null,
  status: null,
  session: Number(localStorage.getItem("iris.session")) || null,
  busy: false,
  recall: JSON.parse(localStorage.getItem("iris.recall") || "[]"),
  recallAt: -1,
  history: [],
  open: new Set(JSON.parse(localStorage.getItem("iris.open") || '["portal","kitchen"]')),
  tabs: {},
  selected: null,
  timers: { status: 0, graphs: 0, history: 0 },
};

// -- utilities ---------------------------------------------------------------

async function api(path, opts = {}) {
  const go = () => fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  let res;
  try {
    res = await go();
  } catch (err) {
    // A phone on Wi-Fi drops the odd request; a read is safe to repeat.
    if (opts.method && opts.method !== "GET") throw err;
    await new Promise((r) => setTimeout(r, 600));
    res = await go();
  }
  if (!res.ok) {
    let body = null;
    try { body = await res.json(); } catch { /* not JSON */ }
    const err = new Error(body?.error || body?.detail || `${res.status} ${res.statusText}`);
    err.status = res.status;
    err.problems = body?.problems || [];
    throw err;
  }
  return res.json();
}

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

function md(src) {
  // Enough Markdown for a butler: paragraphs, lists, bold, italics, code.
  const inline = (s) => esc(s)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,!?:;]|$)/g, "$1<em>$2</em>");
  const out = [];
  let list = null;
  for (const raw of String(src).split("\n")) {
    const line = raw.trimEnd();
    const ul = line.match(/^\s*[-*•]\s+(.*)/), ol = line.match(/^\s*\d+[.)]\s+(.*)/);
    if (ul || ol) {
      const kind = ul ? "ul" : "ol";
      if (!list || list.kind !== kind) { if (list) out.push(`</${list.kind}>`); list = { kind }; out.push(`<${kind}>`); }
      out.push(`<li>${inline((ul || ol)[1])}</li>`);
      continue;
    }
    if (list) { out.push(`</${list.kind}>`); list = null; }
    if (line.trim()) out.push(`<p>${inline(line)}</p>`);
  }
  if (list) out.push(`</${list.kind}>`);
  return out.join("");
}

const pad = (n) => String(n).padStart(2, "0");
function hhmm(iso) { const d = new Date(iso); return isNaN(d) ? "" : `${pad(d.getHours())}:${pad(d.getMinutes())}`; }
function dayLabel(iso) {
  const d = new Date(iso); if (isNaN(d)) return "";
  const today = new Date(); today.setHours(0, 0, 0, 0);
  const that = new Date(d); that.setHours(0, 0, 0, 0);
  const diff = Math.round((today - that) / 864e5);
  if (diff === 0) return "today";
  if (diff === 1) return "yesterday";
  return d.toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short" });
}
function since(iso) {
  if (!iso) return "never";
  const s = (Date.now() - new Date(iso)) / 1000;
  if (s < 90) return "just now";
  if (s < 5400) return `${Math.round(s / 60)} min ago`;
  if (s < 172800) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} d ago`;
}

function toast(msg, ms = 2600) {
  const t = $("#toast");
  t.textContent = msg; t.hidden = false;
  clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), ms);
}

function scramble(node) {
  // The Nous header's letter-scramble, on hover and once at load.
  if (!document.body.classList.contains("animate")) return;
  const final = node.dataset.text || (node.dataset.text = node.textContent);
  const glyphs = "▚▞▖▗▘▝░▒#$%&*+=/\\<>_";
  let frame = 0;
  cancelAnimationFrame(node._raf);
  const step = () => {
    frame++;
    node.textContent = [...final].map((ch, i) => (ch === " " || i < frame / 2 ? ch : glyphs[(Math.random() * glyphs.length) | 0])).join("");
    if (frame / 2 < final.length) node._raf = requestAnimationFrame(step);
    else node.textContent = final;
  };
  step();
}

// -- display settings --------------------------------------------------------

function applyDisplay(s) {
  document.documentElement.dataset.theme = s.theme;
  $('meta[name="theme-color"]').content = getComputedStyle(document.documentElement).getPropertyValue("--bg").trim();
  document.body.classList.toggle("no-texture", !s.texture);
  document.body.classList.toggle("no-art", s.terminal_art === false);
  document.body.classList.toggle("animate", !!s.animate);
  const chip = $("#actions-chip");
  chip.classList.toggle("on", !!s.actions);
  chip.innerHTML = `actions <b>${s.actions ? "on" : "off"}</b>`;
  const op = (s.operator || "you").toLowerCase().replace(/[^a-z]/g, "") || "you";
  $("#prompt-tag").textContent = `${op}@iris:${s.room}`;
  const model = s.provider === "gemini" ? s.gemini_model : s.openai_model;
  $("#term-meta").textContent = `${model} · ${roomName(s.room)} · ${s.operator}`;
}

function roomName(id) { return (state.choices?.room?.[id] || id).replace(/^the /, ""); }

// -- status bar --------------------------------------------------------------

async function refreshStatus() {
  try {
    const st = (state.status = await api("/api/status"));
    const svc = Object.values(st.services);
    const up = svc.filter((s) => s.up).length;
    const voiceUp = st.services.kitchen_voice?.up;
    $("#st-voice").innerHTML = `<span class="dot ${voiceUp ? "up" : "down"}"></span>${esc(st.provider)} · ${esc(st.voice)}`;
    const stations = Object.values(st.stations);
    const online = stations.filter((s) => s.reachable).length;
    $("#st-stations").innerHTML = `<span class="dot ${online === stations.length ? "up" : online ? "partial" : "down"}"></span>${online}/${stations.length} online`;
    $("#st-services").innerHTML = `<span class="dot ${up === svc.length ? "up" : "partial"}"></span>${up}/${svc.length} up`;
    $("#st-services").parentElement.title = svc.map((s) => `${s.up ? "●" : "○"} ${s.label} :${s.port}`).join("\n");
  } catch (err) {
    $("#st-voice").innerHTML = `<span class="dot down"></span>portal offline`;
  }
}

function tickClock() {
  const d = new Date();
  $("#st-clock").textContent = `${pad(d.getHours())}:${pad(d.getMinutes())}`;
  $("#st-date").textContent = d.toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short" });
}

// -- graphs ------------------------------------------------------------------

function inspector(box, node, rows) {
  if (!node) { box.hidden = true; return; }
  const status = node.status ? `<span class="dot ${node.status}"></span>` : "";
  const dl = rows.filter(([, v]) => v !== undefined && v !== null && v !== "")
    .map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(Array.isArray(v) ? v.join(", ") : v)}</dd>`).join("");
  const ins = node.ins || (node.io?.length === 1 && node.io[0] === "in" ? node.caps : []);
  const outs = node.outs || (node.io?.length === 1 && node.io[0] === "out" ? node.caps : []);
  const caps = node.caps?.length
    ? `<div class="caps">${node.caps.map((c) => `<span class="${outs?.includes(c) ? "out" : ins?.includes(c) ? "in" : ""}">${esc(c)}</span>`).join("")}</div>`
    : "";
  box.innerHTML = `<header>${status}<b>${esc(node.label)}</b><button class="icon-btn" aria-label="Close">✕</button></header>${caps}<dl>${dl}</dl>`;
  box.hidden = false;
  $("button", box).onclick = (e) => { e.stopPropagation(); box.hidden = true; };
}

const graphs = { pipe: null, topo: null, sel: { pipe: null, topo: null } };

const visible = (n) => n.getBoundingClientRect().width > 0;

function drawGraphs() {
  const { pipe, topo } = graphs;
  if (pipe && visible($("#pipeline-svg"))) {
    const select = drawPipeline($("#pipeline-svg"), pipe, (n) => {
      graphs.sel.pipe = n?.id || null;
      inspector($("#pipeline-inspector"), n, n ? [
        ["stage", pipe.columns[n.col]], ["runs", n.sub], ["status", n.status], ["what", n.info],
        ["role", n.active === true ? "active path" : n.active === false ? "standby" : ""],
      ] : []);
    });
    if (graphs.sel.pipe && !$("#pipeline-inspector").hidden) select(graphs.sel.pipe);
  }
  if (topo && visible($("#devices-svg"))) {
    const select = drawDevices($("#devices-svg"), topo, (n) => {
      graphs.sel.topo = n?.id || null;
      inspector($("#devices-inspector"), n, n ? [
        ["room", topo.rooms[n.room] || n.room], ["what", n.sub], ["ip", n.ip], ["status", n.status],
        ["inputs", n.ins], ["outputs", n.outs],
        ...Object.entries(n.detail || {}).map(([k, v]) => [k.replace(/_/g, " "), typeof v === "boolean" ? (v ? "yes" : "no") : v]),
      ] : []);
    });
    if (graphs.sel.topo && !$("#devices-inspector").hidden) select(graphs.sel.topo);
    // On a canvas wider than the screen, open on Iris's core rather than the
    // kitchen's edge.
    const sc = $("#devices-svg").parentElement;
    if (!sc.dataset.placed && sc.scrollWidth > sc.clientWidth) {
      sc.scrollLeft = (sc.scrollWidth - sc.clientWidth) / 2;
      sc.dataset.placed = "1";
    }
  }
}

// -- small screens -----------------------------------------------------------

const PHONE = matchMedia("(max-width: 820px), (max-height: 500px) and (pointer: coarse)");

function setView(view) {
  document.body.dataset.view = view;
  localStorage.setItem("iris.view", view);
  $$(".tabbar [data-view]").forEach((b) => b.classList.toggle("on", b.dataset.view === view));
  if (view === "terminal" && !liveFragment) scrollDown();
}

function setGraph(which) {
  $("#graphs").dataset.show = which;
  localStorage.setItem("iris.graph", which);
  $$(".graph-switch [data-graph]").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.graph === which)));
}

function wireSmallScreens() {
  setView(localStorage.getItem("iris.view") || "overview");
  setGraph(localStorage.getItem("iris.graph") || "pipeline");
  $$(".graph-switch [data-graph]").forEach((b) => (b.onclick = () => setGraph(b.dataset.graph)));
  $$(".tabbar [data-view]").forEach((b) => (b.onclick = () => setView(b.dataset.view)));
  $("#tab-settings").onclick = () => openDrawer(openSettings);
  $("#tab-household").onclick = () => openDrawer(openHousehold);
  $("#tab-tools").onclick = () => openDrawer(openTools);
  $("#tab-cameras").onclick = () => openDrawer(openCameras);

  // The on-screen keyboard shrinks the visual viewport; size the app to it so
  // the prompt stays above the keyboard on browsers that overlay it (Safari).
  const vv = window.visualViewport;
  const fit = () => {
    document.documentElement.style.setProperty("--app-h", `${Math.round(vv ? vv.height : innerHeight)}px`);
    if (PHONE.matches && document.body.classList.contains("typing")) { scrollTo(0, 0); scrollDown(); }
  };
  (vv || window).addEventListener("resize", fit);
  fit();

  const input = $("#term-input");
  input.addEventListener("focus", () => PHONE.matches && document.body.classList.add("typing"));
  input.addEventListener("blur", () => document.body.classList.remove("typing"));
  if (matchMedia("(pointer: coarse)").matches) input.placeholder = "ask Iris anything…";
}

function watchGraphSizes() {
  let t = 0;
  const ro = new ResizeObserver(() => { clearTimeout(t); t = setTimeout(drawGraphs, 120); });
  ro.observe($("#pipeline-svg"));
  ro.observe($("#devices-svg"));
}

async function refreshGraphs() {
  try {
    const [pipe, topo] = await Promise.all([api("/api/pipeline"), api("/api/topology")]);
    graphs.pipe = pipe;
    graphs.topo = topo;
    drawGraphs();
    $("#stack").innerHTML = pipe.stack.map((s) => `<span><i>${esc(s.k)}</i>${esc(s.v)}</span>`).join("");
    const svcUp = Object.values(pipe.services).filter((s) => s.up).length;
    $("#pipeline-meta").textContent = `live: ${pipe.provider} · wake “${pipe.wake}” · ${svcUp}/${Object.keys(pipe.services).length} services`;
    const devs = topo.nodes.filter((n) => !["core", "hub"].includes(n.kind));
    const ins = devs.filter((n) => n.io.includes("in")).length, outs = devs.filter((n) => n.io.includes("out")).length;
    const stations = devs.filter((n) => n.kind === "station");
    const rooms = Object.keys(topo.rooms).filter((r) => !["server", "remote"].includes(r)).length;
    $("#device-foot").innerHTML = [
      `<span>endpoints <b>${devs.length}</b></span>`,
      `<span>inputs <b>${ins}</b></span>`,
      `<span>outputs <b>${outs}</b></span>`,
      `<span>stations <b>${stations.filter((s) => s.status === "up").length}/${stations.length}</b> up</span>`,
      `<span>rooms <b>${rooms}</b></span>`,
      `<span>links <b>${topo.edges.length}</b></span>`,
    ].join("");
  } catch (err) {
    console.error(err);
    $("#pipeline-meta").textContent = `could not load the overview: ${err.message}`;
  }
}

// -- history -----------------------------------------------------------------

async function refreshHistory() {
  try {
    const { groups } = await api("/api/history");
    state.history = groups;
    renderHistory();
  } catch (err) {
    $("#history-groups").innerHTML = `<div class="empty">history unavailable: ${esc(err.message)}</div>`;
  }
}

function renderHistory() {
  const q = $("#history-search").value.trim().toLowerCase();
  const total = state.history.reduce((a, g) => a + g.conversations.length, 0);
  $("#history-meta").textContent = `${total} in ${state.settings.history_days} d`;
  const wrap = $("#history-groups");
  wrap.innerHTML = "";
  for (const g of state.history) {
    const convs = g.conversations.filter((c) => !q || `${c.title} ${(c.people || []).join(" ")}`.toLowerCase().includes(q));
    const open = state.open.has(g.id) || (q && convs.length);
    const div = document.createElement("section");
    div.className = `group ${open ? "open" : ""}`;
    const tab = state.tabs[g.id] || "talk";
    div.innerHTML = `
      <button class="group-head">
        <span class="chev">▸</span>
        <span class="group-title"><b>${esc(g.label)}</b><small>${esc(g.device)} · ${esc(g.input)}</small></span>
        <span class="badge">${convs.length}</span>
      </button>
      <div class="group-body"></div>`;
    $(".group-head", div).onclick = () => {
      state.open.has(g.id) ? state.open.delete(g.id) : state.open.add(g.id);
      localStorage.setItem("iris.open", JSON.stringify([...state.open]));
      div.classList.toggle("open");
    };
    const body = $(".group-body", div);
    if (g.note) body.insertAdjacentHTML("beforeend", `<p class="group-note">${esc(g.note)}</p>`);
    if (g.events?.length && state.settings.history_events) {
      const tabs = document.createElement("div");
      tabs.className = "group-tabs";
      tabs.innerHTML = `<button data-t="talk" class="${tab === "talk" ? "on" : ""}">talk</button><button data-t="events" class="${tab === "events" ? "on" : ""}">events · ${g.events.length}</button>`;
      tabs.onclick = (e) => { const t = e.target.dataset.t; if (t) { state.tabs[g.id] = t; renderHistory(); } };
      body.appendChild(tabs);
    }
    if (tab === "events" && g.events?.length) {
      for (const e of g.events.slice(0, 120)) {
        body.insertAdjacentHTML("beforeend", `<div class="ev k-${esc(e.kind)}"><time title="${esc(e.at)}">${hhmm(e.at)}</time><span>${esc(e.text)} <span style="color:var(--t4)">· ${esc(dayLabel(e.at))}</span></span></div>`);
      }
    } else if (!convs.length) {
      body.insertAdjacentHTML("beforeend", `<div class="empty" style="padding-left:38px">${q ? "no match" : "nothing in this window"}</div>`);
    } else {
      let lastDay = "";
      const limit = g._limit || 40;
      for (const c of convs.slice(0, limit)) {
        const day = dayLabel(c.started);
        if (day !== lastDay) { body.insertAdjacentHTML("beforeend", `<div class="day">${esc(day)}</div>`); lastDay = day; }
        const btn = document.createElement("button");
        btn.className = `conv ${state.selected === c.id ? "sel" : ""}`;
        const people = [...new Set(c.people || [])].map((p) => `<span class="p">${esc(p)}</span>`).join("");
        const extra = [
          c.state ? `<span class="st-${esc(c.state)}">${esc(c.kind)} · ${esc(c.state)}</span>` : "",
          c.room ? `<span>@${esc(roomName(c.room))}</span>` : "",
          c.source === "journal" ? `<span>journal</span>` : "",
          `<span>${c.count} line${c.count === 1 ? "" : "s"}</span>`,
        ].join("");
        btn.innerHTML = `<time>${hhmm(c.started)}</time><span class="t">${esc(c.title)}</span><span class="m">${people}${extra}</span>`;
        btn.onclick = () => openConversation(c.id, g);
        body.appendChild(btn);
      }
      if (convs.length > limit) {
        const more = document.createElement("button");
        more.className = "chip more";
        more.textContent = `${convs.length - limit} more`;
        more.onclick = () => { g._limit = limit + 60; renderHistory(); };
        body.appendChild(more);
      }
    }
    wrap.appendChild(div);
  }
}

// -- terminal ----------------------------------------------------------------

const out = () => $("#term-out");
let liveFragment = null;

function bootScreen() {
  const st = state.status;
  const art = [
    "  ██╗██████╗ ██╗███████╗",
    "  ██║██╔══██╗██║██╔════╝",
    "  ██║██████╔╝██║███████╗",
    "  ██║██╔══██╗██║╚════██║",
    "  ██║██║  ██║██║███████║",
    "  ╚═╝╚═╝  ╚═╝╚═╝╚══════╝",
  ].join("\n");
  const hints = [
    "How warm is it in my bedroom, and what's the CO2?",
    "Who has been in the kitchen today?",
    "Who did I talk to this week?",
    "Which devices can you control?",
    "What's on the shopping list?",
    "Set a 10 minute timer for the pasta",
  ];
  const div = document.createElement("div");
  div.className = "boot";
  div.innerHTML = `<pre>${art}</pre>
    <p class="kv">home agent · <b>${esc(st?.name || "Iris")}</b> · live voice <b>${esc(st?.live_model || "—")}</b> · wake word <b>“${esc(st?.wake || "alexa")}”</b></p>
    <p class="kv">typing as <b>${esc(state.settings.operator)}</b> in <b>${esc(roomName(state.settings.room))}</b> · actions <b>${state.settings.actions ? "on — she can change things" : "off — read-only tools only"}</b></p>
    <p>Same instructions, memory and tools as the stations. Tool calls show inline; open one to see what came back.</p>
    <div class="hints">${hints.map((h) => `<button>${esc(h)}</button>`).join("")}</div>`;
  $$(".hints button", div).forEach((b) => (b.onclick = () => { $("#term-input").value = b.textContent; autoGrow(); $("#term-input").focus(); }));
  return div;
}

function exchange(userText, who, opts = {}) {
  const x = document.createElement("div");
  x.className = `x ${opts.cls || ""}`;
  x.innerHTML = `<div class="x-user"><span class="who">${who}</span><span class="txt"></span></div><div class="x-steps" hidden></div>`;
  $(".x-user .txt", x).textContent = userText;
  return x;
}

function addStep(x, name, args) {
  const steps = $(".x-steps", x);
  steps.hidden = false;
  const d = document.createElement("details");
  d.className = "step";
  const a = Object.keys(args || {}).length ? JSON.stringify(args) : "";
  d.innerHTML = `<summary><span class="ic">⚙</span><span class="nm">${esc(name)}</span><span class="args">${esc(a)}</span><span class="ms">…</span></summary><pre>…</pre>`;
  steps.appendChild(d);
  return d;
}

function finishStep(d, result, refused, ms) {
  if (!d) return;
  if (refused) {
    d.classList.add("refused");
    $(".ic", d).textContent = "⊘";
    $(".ms", d).innerHTML = `<span class="flag">refused</span>`;
  } else {
    $(".ms", d).textContent = ms != null ? `${ms} ms` : "";
  }
  let pretty = result;
  try { pretty = JSON.stringify(JSON.parse(result), null, 2); } catch { /* plain text */ }
  $("pre", d).textContent = pretty;
}

function addReply(x, txt, foot) {
  const r = document.createElement("div");
  r.className = "x-iris";
  r.innerHTML = `<span class="who">IRIS ▸</span><div class="txt">${md(txt)}</div>`;
  x.appendChild(r);
  if (foot) x.insertAdjacentHTML("beforeend", `<div class="x-foot">${esc(foot)}</div>`);
}

function scrollDown() { const o = out(); o.scrollTop = o.scrollHeight; }

function userTag(name, room) {
  const op = String(name || "you").toLowerCase().replace(/[^a-z]/g, "") || "you";
  return `<b>${esc(op)}</b>@iris:${esc(room)} ▸`;
}

function renderLines(conv, container, { live = false } = {}) {
  let x = null, pendingStep = null;
  const station = conv.station;
  for (const l of conv.lines) {
    if (l.role === "user") {
      const tag = station === "portal" ? userTag(l.who, l.meta?.room || state.settings.room)
        : l.who === "heard" ? `<b>heard</b>@${esc(station)} ▸`
        : `<b>${esc(l.who)}</b>@${esc(station)} ▸`;
      x = exchange(l.text, tag, { cls: l.who === "heard" ? "x-heard" : "" });
      const heard = l.audio ? ` <button type="button" class="x-audio" data-audio="${l.audio}" title="the audio this line was transcribed from">▶ audio</button>` : "";
      x.insertAdjacentHTML("afterbegin", `<div class="x-sys">${esc(dayLabel(l.at))} ${hhmm(l.at)}${heard}</div>`);
      container.appendChild(x);
    } else if (l.role === "tool") {
      if (!x) { x = exchange("", ""); container.appendChild(x); }
      pendingStep = addStep(x, l.text, l.meta?.args);
      finishStep(pendingStep, l.meta?.result ?? "", l.meta?.refused, l.meta?.ms);
    } else if (l.role === "iris") {
      if (!x) { x = document.createElement("div"); x.className = "x"; container.appendChild(x); }
      const foot = l.meta?.ms ? `— ${(l.meta.ms / 1000).toFixed(1)} s · ${l.meta.model}` : "";
      addReply(x, l.text, foot);
      if (station !== "portal") x = null;
    } else if (l.role === "error") {
      (x || container).insertAdjacentHTML("beforeend", `<div class="x-error">${esc(l.text)}</div>`);
    } else {
      container.insertAdjacentHTML("beforeend", `<div class="x x-sys">· ${esc(hhmm(l.at))} ${esc(l.text)}</div>`);
    }
  }
  if (live) scrollDown();
}

async function restoreSession() {
  out().innerHTML = "";
  if (state.session) {
    try {
      const conv = await api(`/api/conversation/portal:${state.session}`);
      renderLines(conv, out(), { live: true });
      if (!conv.lines.length) out().appendChild(bootScreen());
      return;
    } catch {
      state.session = null;
      localStorage.removeItem("iris.session");
    }
  }
  out().appendChild(bootScreen());
}

async function openConversation(cid, group) {
  try {
    const conv = await api(`/api/conversation/${encodeURIComponent(cid).replace(/%3A/g, ":")}`);
    if (!liveFragment) {
      liveFragment = document.createDocumentFragment();
      while (out().firstChild) liveFragment.appendChild(out().firstChild);
    }
    out().innerHTML = "";
    renderLines(conv, out());
    out().scrollTop = 0;
    state.selected = cid;
    $("#replay-bar").hidden = false;
    const isPortal = cid.startsWith("portal:");
    $("#replay-label").textContent = `viewing · ${group.label} · ${group.device} · ${dayLabel(conv.started)} ${hhmm(conv.started)}${conv.source === "journal" ? " · from the journal" : ""}`;
    const cont = $("#replay-continue");
    cont.hidden = !isPortal || conv.session === state.session;
    cont.onclick = () => { state.session = conv.session; localStorage.setItem("iris.session", conv.session); closeReplay(true); };
    renderHistory();
    if (PHONE.matches) setView("terminal");
    else $("#history-groups .conv.sel")?.scrollIntoView({ block: "nearest" });
  } catch (err) {
    toast(`could not open: ${err.message}`);
  }
}

function closeReplay(reload = false) {
  $("#replay-bar").hidden = true;
  state.selected = null;
  out().innerHTML = "";
  if (liveFragment && !reload) out().appendChild(liveFragment);
  liveFragment = null;
  if (reload) restoreSession();
  renderHistory();
  scrollDown();
}

const SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏";

async function send(text) {
  if (state.busy || !text.trim()) return;
  if (liveFragment) closeReplay();
  state.busy = true;
  $("#term-send").disabled = true;
  $(".boot", out())?.remove();
  state.recall = [text, ...state.recall.filter((r) => r !== text)].slice(0, 50);
  localStorage.setItem("iris.recall", JSON.stringify(state.recall));
  state.recallAt = -1;

  const x = exchange(text, userTag(state.settings.operator, state.settings.room));
  out().appendChild(x);
  const status = document.createElement("div");
  status.className = "status-line";
  status.innerHTML = `<span class="spin">⠋</span><span class="st">sending</span>`;
  x.appendChild(status);
  let f = 0;
  const spinner = setInterval(() => { $(".spin", status).textContent = SPIN[f++ % SPIN.length]; }, 80);
  scrollDown();

  const steps = [];
  try {
    const res = await fetch("/api/prompt", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, session: state.session }),
    });
    if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl); buf = buf.slice(nl + 1);
        if (!line.trim()) continue;
        const ev = JSON.parse(line);
        if (ev.t === "session") {
          if (state.session !== ev.id) { state.session = ev.id; localStorage.setItem("iris.session", ev.id); }
        } else if (ev.t === "status") {
          $(".st", status).textContent = ev.text;
        } else if (ev.t === "tool") {
          steps.push(addStep(x, ev.name, ev.args));
          x.appendChild(status);
          $(".st", status).textContent = `running ${ev.name}`;
        } else if (ev.t === "result") {
          const d = [...steps].reverse().find((s) => $(".nm", s).textContent === ev.name && $(".ms", s).textContent === "…");
          finishStep(d, ev.result, ev.refused, ev.ms);
        } else if (ev.t === "reply") {
          status.remove();
          addReply(x, ev.text, `— ${(ev.ms / 1000).toFixed(1)} s · ${ev.model}`);
        } else if (ev.t === "error") {
          status.remove();
          x.insertAdjacentHTML("beforeend", `<div class="x-error">${esc(ev.text)}</div>`);
        }
        scrollDown();
      }
    }
  } catch (err) {
    status.remove();
    x.insertAdjacentHTML("beforeend", `<div class="x-error">${esc(err.message)}</div>`);
  } finally {
    clearInterval(spinner);
    status.remove();
    state.busy = false;
    $("#term-send").disabled = false;
    scrollDown();
    clearTimeout(state.timers.history);
    state.timers.history = setTimeout(refreshHistory, 400);
  }
}

function autoGrow() {
  const t = $("#term-input");
  t.style.height = "auto";
  t.style.height = Math.min(180, t.scrollHeight) + "px";
}

function wireTerminal() {
  const input = $("#term-input");
  $("#term-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const v = input.value;
    input.value = ""; autoGrow();
    send(v);
  });
  input.addEventListener("input", autoGrow);
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#term-form").requestSubmit(); }
    else if (e.key === "ArrowUp" && !input.value.includes("\n") && (input.selectionStart === 0 || !input.value)) {
      if (state.recallAt < state.recall.length - 1) { state.recallAt++; input.value = state.recall[state.recallAt]; autoGrow(); e.preventDefault(); }
    } else if (e.key === "ArrowDown" && state.recallAt >= 0) {
      state.recallAt--; input.value = state.recallAt >= 0 ? state.recall[state.recallAt] : ""; autoGrow(); e.preventDefault();
    } else if (e.key === "Escape" && liveFragment) closeReplay();
  });
  $("#new-session").onclick = () => {
    state.session = null;
    localStorage.removeItem("iris.session");
    if (liveFragment) { liveFragment = null; $("#replay-bar").hidden = true; state.selected = null; }
    out().innerHTML = "";
    out().appendChild(bootScreen());
    renderHistory();
    input.focus();
  };
  $("#replay-close").onclick = () => closeReplay();
  $("#actions-chip").onclick = async () => {
    const on = !state.settings.actions;
    if (on && !confirm("Allow Iris to change things from the portal — devices, timers, memory, messages?")) return;
    await saveSettings({ actions: on });
    toast(on ? "actions on: Iris may act on the house from here" : "actions off: read-only tools only");
  };
}

// -- live events -------------------------------------------------------------

function wireEvents() {
  const es = new EventSource("/api/events");
  es.onmessage = (m) => {
    const ev = JSON.parse(m.data);
    if (ev.t === "unprompted") {
      const div = document.createElement("div");
      div.className = "x x-unprompted";
      div.innerHTML = `<b>IRIS ◉</b>${md(ev.text)}`;
      (liveFragment || out()).appendChild(div);
      scrollDown();
      toast(`Iris: ${ev.text}`, 6000);
    } else if (ev.t === "display" && ev.timers) {
      const t = ev.timers.map((x) => `⏱ ${x.label} ${Math.floor(x.left / 60)}:${pad(x.left % 60)}`).join("  ");
      if (t) toast(t, 3000);
    }
  };
}

// -- settings ----------------------------------------------------------------

async function saveSettings(changes) {
  const { settings } = await api("/api/settings", { method: "PUT", body: JSON.stringify(changes) });
  const before = state.settings;
  state.settings = settings;
  applyDisplay(settings);
  $("#settings-meta").innerHTML = `<span class="saved-flash">saved ${hhmm(new Date().toISOString())}</span>`;
  if (["history_days", "history_iris", "history_errands", "history_events"].some((k) => k in changes)) refreshHistory();
  if ("poll_seconds" in changes) schedule();
  if (["provider", "gemini_model", "openai_model", "voice_provider"].some((k) => k in changes)) refreshGraphs();
  if ("voice_provider" in changes && before.voice_provider !== settings.voice_provider) {
    toast(`voice provider is now ${settings.voice_provider}; kitchen-voice picks it up when it restarts`, 5000);
  }
  if ("answer_alexa" in changes) {
    toast(`stations answer to ${settings.wake_words.map((w) => `“${w}”`).join(" or ")} within a few seconds`, 5000);
  }
  if ("gemini_voice" in changes && before.gemini_voice !== settings.gemini_voice) {
    toast(`Iris switches to ${settings.gemini_voice} once every station is quiet`, 5000);
    followVoiceSwitch();
  }
  renderSettings();
  return settings;
}

function voiceSwitching(s) {
  const v = s.voice_switch || {};
  return v.live && v.live !== s.gemini_voice;
}

function voiceHint(s) {
  const v = s.voice_switch || {};
  if (!voiceSwitching(s)) return "Gemini Live's voice, written to kitchen_voice/gemini_voice. A new one needs a restart, which kitchen-voice makes by itself once no station has a conversation, a timer or a reply going.";
  const wait = v.chosen === s.gemini_voice && v.waiting_for ? `; waiting for ${esc(v.waiting_for)}` : "; kitchen-voice has not seen it yet";
  return `Speaking as ${esc(v.live)} until the restart onto ${esc(s.gemini_voice)}${wait}.`;
}

// Until kitchen-voice is back speaking with the chosen voice: the hint says
// what it is waiting for, and the toast says when it has switched.
let voiceFollow = null;
function followVoiceSwitch() {
  clearInterval(voiceFollow);
  const until = Date.now() + 15 * 60 * 1000;
  voiceFollow = setInterval(async () => {
    try {
      const { settings } = await api("/api/settings");
      state.settings = settings;
      const hint = $("#voice-hint");
      if (hint) { hint.innerHTML = voiceHint(settings); hint.parentElement.classList.toggle("pending", voiceSwitching(settings)); }
      if (!voiceSwitching(settings)) {
        clearInterval(voiceFollow);
        voiceFollow = null;
        toast(`Iris is speaking as ${settings.gemini_voice}`, 5000);
      }
    } catch (err) { /* kitchen-voice or the portal mid-restart; try again */ }
    if (voiceFollow && Date.now() > until) { clearInterval(voiceFollow); voiceFollow = null; }
  }, 3000);
}

function row(label, control, hint) {
  return `<div class="s-row"><label>${label}</label>${control}${hint ? `<div class="hint">${hint}</div>` : ""}</div>`;
}
function select(key, options, value) {
  const opts = Array.isArray(options) ? options.map((o) => [o, o]) : Object.entries(options);
  return `<select data-key="${key}">${opts.map(([v, l]) => `<option value="${esc(v)}" ${v === value ? "selected" : ""}>${esc(l)}</option>`).join("")}</select>`;
}
function seg(key, options, value) {
  return `<span class="seg" data-key="${key}">${options.map((o) => `<button type="button" data-v="${esc(o)}" class="${o === value ? "on" : ""}">${esc(o)}</button>`).join("")}</span>`;
}
function toggle(key, value, warn) {
  return `<button type="button" class="toggle ${warn ? "warn" : ""} ${value ? "on" : ""}" data-key="${key}" aria-pressed="${!!value}"></button>`;
}
function wakeTune(sid, t) {
  const same = t.threshold === t.default.threshold && t.frames === t.default.frames;
  return `<span class="wake-tune" data-station="${esc(sid)}">` +
    `<span class="wake-end">hears more</span>` +
    `<input type="range" min="0.3" max="0.95" step="0.05" value="${t.threshold}" data-wake="threshold" aria-label="${esc(sid)} wake threshold">` +
    `<span class="wake-end">fooled less</span>` +
    `<output>${t.threshold.toFixed(2)}</output>` +
    `<select data-wake="frames" title="frames in a row">${[1, 2, 3, 4].map((n) => `<option value="${n}" ${n === t.frames ? "selected" : ""}>${n} frame${n > 1 ? "s" : ""}</option>`).join("")}</select>` +
    `<button type="button" data-wake-reset ${same ? "disabled" : ""}>default</button></span>`;
}
function num(key, value, min, max) { return `<input type="number" data-key="${key}" value="${value}" min="${min}" max="${max}">`; }
function txt(key, value, list) { return `<input type="text" data-key="${key}" value="${esc(value)}" ${list ? `list="${list}"` : ""} spellcheck="false">`; }

const THEME_SWATCH = { teal: ["#041c1c", "#ffe6cb"], amber: ["#170d02", "#ffac02"], rose: ["#1a0812", "#ffd1df"], mono: ["#0b0b0b", "#eaeaea"] };

function renderSettings() {
  const s = state.settings, c = state.choices, st = state.status || {};
  const rooms = Object.fromEntries(Object.entries(c.room).map(([k, v]) => [k, v.replace(/^the /, "")]));
  const sec = (n, title, desc, body) => `<section class="s-section"><h3><span class="num">${n}</span>${title}</h3>${desc ? `<p class="s-desc">${desc}</p>` : ""}${body}</section>`;
  $("#settings-form").innerHTML = [
    sec("01", "Who & where", "The portal is a station like the others: Iris applies this person's rights and private notes, and takes “here” to mean this room.",
      row("Typing as", select("operator", c.operator, s.operator), "Only the owner (access.yaml) may control every room.") +
      row("Room", select("room", rooms, s.room), "What “the TV”, “the light” and “here” mean; music plays on that room's player.") +
      row("Reply language", seg("language", c.language, s.language))),
    sec("02", "Text model", "The portal's twin of Iris runs on a chat model; the live voice keeps its own.",
      row("Provider", seg("provider", c.provider, s.provider)) +
      row("Gemini model", txt("gemini_model", s.gemini_model, "gemini-models")) +
      row("OpenAI model", txt("openai_model", s.openai_model)) +
      row("Tool rounds", num("max_rounds", s.max_rounds, 1, 12), "Most questions need one or two; a cap stops a loop.")),
    sec("03", "Permissions", null,
      row("Allow actions", toggle("actions", s.actions, true),
        "Off: only tools that look (sensors, devices, timers, memory, calendar, camera, Hermes). On: Iris may switch devices, set timers, play music, write memory and send WhatsApp messages from here.")),
    sec("04", "History", null,
      row("Window (days)", num("history_days", s.history_days, 1, 90), "Full kitchen transcripts are kept 7 days; older days exist only as summaries.") +
      row("Show Iris's lines", toggle("history_iris", s.history_iris)) +
      row("WhatsApp errands", toggle("history_errands", s.history_errands)) +
      row("Station events", toggle("history_events", s.history_events), "Wake words, connects and outages, from the kitchen-voice journal.")),
    sec("05", "Display", null,
      row("Theme", `<span class="theme-swatches" data-key="theme">${c.theme.map((t) => `<button type="button" data-v="${t}" title="${t}" class="${t === s.theme ? "on" : ""}" style="background:${THEME_SWATCH[t][0]}"><i style="background:${THEME_SWATCH[t][1]}"></i></button>`).join("")}</span>`) +
      row("Scanlines & dither", toggle("texture", s.texture)) +
      row("Terminal art", toggle("terminal_art", s.terminal_art !== false), "Iris, goddess of the rainbow and messenger of the gods: wood engraving from Petiscus, Der Olymp, Leipzig 1878 (public domain), drawn in the theme colour.") +
      row("Motion", toggle("animate", s.animate), "Flowing links, pulsing status, letter scramble.") +
      row("Refresh (seconds)", num("poll_seconds", s.poll_seconds, 5, 300))),
    sec("06", "Live agent", "Iris herself, as the kitchen-voice service runs her.",
      row("Voice provider", seg("voice_provider", c.voice_provider, s.voice_provider), "Writes kitchen_voice/voice_model. Applies the next time kitchen-voice restarts; nothing is restarted from here.") +
      row("Name", `<span class="ro">${esc(st.name || "Iris")}</span>`) +
      row("Wake word", `<span class="ro">${(s.wake_words || [st.wake || "alexa"]).map((w) => `“${esc(w)}”`).join(" or ")}</span>`) +
      (s.wake_words && s.wake_words.some((w) => w !== "alexa")
        ? row("Answer to “Alexa” too", toggle("answer_alexa", s.answer_alexa),
          "Writes kitchen_voice/wake_words; both stations follow within a few seconds, between conversations. Off: “Alexa” is not listened for at all.")
        : row("Answer to “Alexa” too", `<span class="ro">only wake word for now</span>`,
          "Switchable once the Iris wake word is installed.")) +
      Object.entries(s.wake_tuning || {}).map(([sid, t]) => row(`Wake sensitivity · ${esc(sid)}`, wakeTune(sid, t),
        `How sure the wake word model must be (default ${t.default.threshold.toFixed(2)}) and for how many 80 ms frames in a row (default ${t.default.frames}). ` +
        "Lower or fewer: answers quieter and farther voices, and is fooled by the TV more often. Applies within a few seconds, between conversations.")).join("") +
      row("Live model", `<span class="ro">${esc(st.live_model || "—")}</span>`) +
      (s.voice_provider === "gemini"
        ? row("Voice", `<span class="voice-pick">${select("gemini_voice", c.gemini_voice, s.gemini_voice)}<button type="button" id="voice-sample" ${c.voice_samples.includes(s.gemini_voice) ? "" : "disabled"} title="Play a sample">▶ hear</button></span>`,
          `<span id="voice-hint">${voiceHint(s)}</span>`)
        : row("Voice", `<span class="ro">${esc(st.voice || "—")}</span>`, "The picker is for Gemini's voices; switch the provider to Gemini to use it.")) +
      row("Stations", `<span class="ro">${Object.entries(st.stations || {}).map(([k, v]) => `${esc(k)} ${v.reachable ? "●" : "○"}`).join(" · ")}</span>`)),
    `<datalist id="gemini-models"><option value="gemini-flash-latest"><option value="gemini-flash-lite-latest"><option value="gemini-3.5-flash"><option value="gemini-3.8-flash"><option value="gemini-pro-latest"><option value="gemini-3.1-pro-preview"></datalist>`,
  ].join("");

  const form = $("#settings-form");
  $$(".wake-tune", form).forEach((w) => {
    const sid = w.dataset.station, range = $('[data-wake="threshold"]', w), frames = $('[data-wake="frames"]', w);
    const send = (t) => saveSettings({ wake_tuning: { [sid]: t } }).then(() =>
      toast(`${sid}: wake threshold ${state.settings.wake_tuning[sid].threshold.toFixed(2)} over ${state.settings.wake_tuning[sid].frames} frame(s)`, 4000));
    range.addEventListener("input", () => { $("output", w).textContent = Number(range.value).toFixed(2); });
    range.addEventListener("change", () => send({ threshold: Number(range.value), frames: Number(frames.value) }));
    frames.addEventListener("change", () => send({ threshold: Number(range.value), frames: Number(frames.value) }));
    $("[data-wake-reset]", w).addEventListener("click", () => send({ ...state.settings.wake_tuning[sid].default }));
  });
  $$("select[data-key], input[data-key]", form).forEach((i) => i.addEventListener("change", () => {
    const v = i.type === "number" ? Number(i.value) : i.value;
    if (i.dataset.key === "gemini_voice" && !confirm(`Give Iris the voice ${v}? kitchen-voice restarts onto it by itself once no station has a conversation, a timer or a reply going; the stations are offline for about 15 seconds.`)) {
      i.value = state.settings.gemini_voice;
      return;
    }
    saveSettings({ [i.dataset.key]: v });
  }));
  const sample = $("#voice-sample", form);
  if (sample) sample.onclick = () => new Audio(`/api/voice-sample/${encodeURIComponent($('[data-key="gemini_voice"]', form).value)}`).play();
  const voiceHintEl = $("#voice-hint", form);
  if (voiceHintEl && voiceSwitching(s)) {
    voiceHintEl.parentElement.classList.add("pending");
    if (!voiceFollow) followVoiceSwitch();
  }
  $$(".seg, .theme-swatches", form).forEach((g) => g.addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    const key = g.dataset.key, v = b.dataset.v;
    if (key === "voice_provider" && v !== state.settings.voice_provider &&
        !confirm(`Switch the live voice to ${v}? It takes effect when kitchen-voice next restarts.`)) return;
    saveSettings({ [key]: v });
  }));
  $$(".toggle", form).forEach((b) => b.addEventListener("click", () => {
    const key = b.dataset.key, on = !state.settings[key];
    if (key === "actions" && on && !confirm("Allow Iris to change things from the portal — devices, timers, memory, messages?")) return;
    saveSettings({ [key]: on });
  }));
}

function openSettings(open) {
  $("#settings").classList.toggle("open", open);
  $("#settings").setAttribute("aria-hidden", String(!open));
  $("#scrim").hidden = !open;
  if (open) { $("#settings-meta").textContent = "changes save as you make them"; renderSettings(); }
}

// -- layout bits ---------------------------------------------------------------

function closeMax() {
  $$(".panel.max").forEach((p) => p.classList.remove("max"));
  $$("[data-expand]").forEach((b) => (b.textContent = "⤢"));
}

const DRAWERS = [openSettings, openHousehold, openTools, openCameras];

function closeDrawers() { DRAWERS.forEach((f) => f(false)); }

function openDrawer(which) {
  DRAWERS.filter((f) => f !== which).forEach((f) => f(false));
  which(true);
}

function wireChrome() {
  $("#open-settings").onclick = () => openDrawer(openSettings);
  $("#close-settings").onclick = () => openSettings(false);
  $("#open-household").onclick = () => openDrawer(openHousehold);
  $("#open-tools").onclick = () => openDrawer(openTools);
  $("#open-cameras").onclick = () => openDrawer(openCameras);
  wireHousehold({ api, esc, toast });
  wireTools({ api, esc, toast });
  wireCameras({ api, esc, toast });
  const lineAudio = new Audio();
  lineAudio.onended = () => $$(".x-audio.playing").forEach((b) => { b.classList.remove("playing"); b.textContent = "▶ audio"; });
  out().addEventListener("click", (e) => {
    const b = e.target.closest(".x-audio");
    if (!b) return;
    const was = b.classList.contains("playing");
    lineAudio.pause();
    lineAudio.onended();
    if (was) return;
    lineAudio.src = `/api/voices/${b.dataset.audio}.wav`;
    lineAudio.play().then(() => { b.classList.add("playing"); b.textContent = "■ audio"; })
      .catch(() => toast("that audio is gone: it is kept a week"));
  });
  $("#scrim").onclick = () => { closeDrawers(); closeMax(); };
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { closeDrawers(); closeMax(); $("#scrim").hidden = true; }
  });
  $$("[data-jump]").forEach((b) => (b.onclick = () => {
    if (PHONE.matches) { setView(b.dataset.jump === "graphs" ? "overview" : b.dataset.jump); return; }
    const t = document.getElementById(b.dataset.jump);
    t.scrollIntoView({ behavior: "smooth", block: "start" });
    if (b.dataset.jump === "terminal") setTimeout(() => $("#term-input").focus(), 300);
  }));
  $$("[data-expand]").forEach((b) => (b.onclick = () => {
    const p = document.getElementById(b.dataset.expand);
    const max = !p.classList.contains("max");
    p.classList.toggle("max", max);
    b.textContent = max ? "⤡" : "⤢";
    $("#scrim").hidden = !max;
  }));
  $("#history-refresh").onclick = () => { refreshHistory(); toast("history refreshed"); };
  $("#history-search").addEventListener("input", renderHistory);
  $$("[data-scramble]").forEach((n) => {
    n.dataset.text = n.textContent;
    (n.closest(".cell, .panel-head") || n).addEventListener("mouseenter", () => scramble(n));
  });
}

function schedule() {
  clearInterval(state.timers.status);
  clearInterval(state.timers.graphs);
  const s = state.settings.poll_seconds * 1000;
  state.timers.status = setInterval(refreshStatus, s);
  state.timers.graphs = setInterval(refreshGraphs, Math.max(30000, s * 4));
}

async function main() {
  const { settings, choices } = await api("/api/settings");
  state.settings = settings;
  state.choices = choices;
  applyDisplay(settings);
  wireChrome();
  wireTerminal();
  wireSmallScreens();
  tickClock();
  setInterval(tickClock, 1000 * 15);
  await refreshStatus();
  await restoreSession();
  $$("[data-scramble]").forEach((n, i) => setTimeout(() => scramble(n), 80 * i));
  refreshGraphs();
  watchGraphSizes();
  refreshHistory();
  wireEvents();
  schedule();
  setInterval(() => { if (!state.busy) refreshHistory(); }, 90000);
}

main().catch((err) => {
  document.body.insertAdjacentHTML("beforeend", `<div class="toast">portal failed to start: ${esc(err.message)}</div>`);
  console.error(err);
});
