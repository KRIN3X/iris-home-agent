// Live camera views. A tile streams only while it is on: closing the drawer,
// hiding the tab or the server's time limit stops it, since the bedroom phone
// keeps its camera running for as long as anyone reads its stream.

let ctx = null;
const st = { list: [], limit: 600, on: new Map() };

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const body = () => $("#cameras-body");

function clock(s) { return `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`; }

function tile(c) {
  const esc = ctx.esc;
  return `<article class="cam" data-id="${esc(c.id)}">
    <header class="cam-head">
      <span class="cam-name">${esc(c.name)}</span>
      <span class="cam-sub">${esc(c.sub)}</span>
      <span class="cam-state"></span>
      <button type="button" class="chip cam-go">watch</button>
    </header>
    <div class="cam-view"><p class="cam-msg">${c.wakes ? "Off. Watching wakes the phone's camera." : "Off."}</p></div>
    ${c.switch ? `<footer class="cam-foot">
      <span class="cam-rec-label">Frigate recording</span>
      <span class="cam-rec-note">${recNote(c.recording)}</span>
      <button type="button" class="toggle warn ${c.recording ? "on" : ""}" data-rec="${esc(c.id)}"
        aria-pressed="${!!c.recording}" aria-label="Frigate recording" ${c.recording == null ? "disabled" : ""}></button>
    </footer>` : ""}
  </article>`;
}

function recNote(on) {
  if (on == null) return "Frigate is not answering";
  return on ? "on: the phone's camera streams all day and drains it" : "off: the camera runs only while watched or looked through";
}

async function setRecording(id, btn) {
  const on = !btn.classList.contains("on");
  btn.disabled = true;
  const note = $(".cam-rec-note", btn.closest(".cam-foot"));
  note.textContent = on ? "turning on…" : "turning off…";
  let now = !on;
  try {
    const d = await ctx.api(`/api/cameras/${encodeURIComponent(id)}/recording`,
      { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ on }) });
    now = d.recording;
  } catch (err) {
    note.textContent = err.message;
    btn.disabled = false;
    return;
  }
  const c = st.list.find((x) => x.id === id);
  if (c) c.recording = now;
  btn.classList.toggle("on", now);
  btn.setAttribute("aria-pressed", String(now));
  note.textContent = recNote(now);
  btn.disabled = false;
}

function render() {
  const D = st.list;
  $("#cameras-meta").textContent = `${D.length} camera${D.length === 1 ? "" : "s"} · each view stops after ${Math.round(st.limit / 60)} min`;
  body().innerHTML = D.length
    ? `<div class="hh-pane cams">
        <p class="hint">Live, straight from go2rtc, while a view is on. Watching records nothing; Frigate records a camera only while its switch is on. A phone's camera takes a few
          seconds to wake, and while it is watched here Iris's “look at this” shares the same stream.</p>
        <div class="cam-grid">${D.map(tile).join("")}</div>
      </div>`
    : `<p class="hh-empty">No cameras.</p>`;
}

function setState(id, text, cls = "") {
  const t = $(`.cam[data-id="${CSS.escape(id)}"]`, body());
  if (!t) return null;
  const s = $(".cam-state", t);
  s.textContent = text;
  s.className = `cam-state ${cls}`;
  return t;
}

function stop(id, msg) {
  const v = st.on.get(id);
  if (!v) return;
  clearInterval(v.timer);
  v.img.removeAttribute("src");
  v.img.remove();
  st.on.delete(id);
  const t = setState(id, "");
  if (!t) return;
  $(".cam-go", t).textContent = "watch";
  const view = $(".cam-view", t);
  view.classList.remove("live");
  view.innerHTML = `<p class="cam-msg">${ctx.esc(msg)}</p>`;
}

export function stopAll(msg = "Off.") { [...st.on.keys()].forEach((id) => stop(id, msg)); }

async function failed(id) {
  let why = "";
  try {
    const d = await ctx.api("/api/cameras");
    why = d.cameras.find((c) => c.id === id)?.error || "";
  } catch { /* the message below is enough */ }
  stop(id, why ? `No picture: ${why}.` : "No picture. Its camera app may be closed, or too many views are open.");
}

function start(id) {
  const t = $(`.cam[data-id="${CSS.escape(id)}"]`, body());
  const c = st.list.find((x) => x.id === id);
  if (!t || !c) return;
  const view = $(".cam-view", t);
  view.innerHTML = `<p class="cam-msg">${c.wakes ? "Waking the camera…" : "Connecting…"}</p>`;
  const img = new Image();
  img.alt = `${c.name} live`;
  img.hidden = true;
  view.appendChild(img);
  $(".cam-go", t).textContent = "stop";
  const v = { img, since: 0, timer: 0 };
  st.on.set(id, v);
  setState(id, "starting", "wait");
  img.onerror = () => { if (st.on.get(id) === v) failed(id); };
  const began = Date.now();
  v.timer = setInterval(() => {
    if (st.on.get(id) !== v) return;
    const s = (Date.now() - began) / 1000;
    if (!v.since && img.naturalWidth) {
      v.since = Date.now();
      img.hidden = false;
      view.classList.add("live");
      $(".cam-msg", view)?.remove();
    }
    if (v.since) setState(id, `live · ${clock((Date.now() - v.since) / 1000)}`, "live");
    else if (s > 25) failed(id);
    if (s > st.limit) stop(id, `Stopped after ${Math.round(st.limit / 60)} minutes. Watch again to carry on.`);
  }, 250);
  img.src = `/api/cameras/${encodeURIComponent(id)}/live?t=${began}`;
}

async function load() {
  try {
    const d = await ctx.api("/api/cameras");
    st.list = d.cameras;
    st.limit = d.limit;
    render();
  } catch (err) {
    body().innerHTML = `<p class="hh-empty">${ctx.esc(err.message)}</p>`;
  }
}

export function openCameras(open = true) {
  const d = $("#cameras");
  const was = d.classList.contains("open");
  d.classList.toggle("open", open);
  d.setAttribute("aria-hidden", String(!open));
  $("#scrim").hidden = !open;
  if (!open) { if (was) stopAll(); return; }
  if (!was) load();
}

export function wireCameras(helpers) {
  ctx = helpers;
  $("#close-cameras").onclick = () => openCameras(false);
  body().addEventListener("click", (e) => {
    const rec = e.target.closest("[data-rec]");
    if (rec) { setRecording(rec.dataset.rec, rec); return; }
    const b = e.target.closest(".cam-go");
    if (!b) return;
    const id = b.closest(".cam").dataset.id;
    if (st.on.has(id)) stop(id, "Off.");
    else start(id);
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stopAll("Stopped while the portal was in the background.");
  });
}
