// Every tool Iris has: what it does, where she has it, what it takes, and how
// often she has reached for it lately.

let ctx = null;
const st = { data: null, at: 0, q: "", kind: "all", where: "", sort: "group", open: new Set() };

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const body = () => $("#tools-body");

function ago(iso) {
  if (!iso) return "";
  const s = (Date.now() - new Date(iso)) / 1000;
  if (s < 90) return "just now";
  if (s < 90 * 60) return `${Math.round(s / 60)} min ago`;
  if (s < 36 * 3600) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} days ago`;
}

function when(iso) { return iso ? iso.slice(5, 16).replace("T", " ") : ""; }

function lead(text) {
  const first = text.split(/(?<=[.!?])\s+/)[0];
  return first.length > 180 ? `${first.slice(0, 177)}…` : first;
}

function count(t) { return st.where ? t.uses.by[st.where] || 0 : t.uses.total; }

function lastAt(t) {
  return st.where ? t.uses.recent.find((c) => c.where === st.where)?.at : t.uses.last;
}

function shown() {
  const q = st.q.trim().toLowerCase();
  return st.data.tools.filter((t) =>
    (st.kind === "all" || (st.kind === "changes") === t.changes)
    && (!st.where || t.where.includes(st.where))
    && (!q || `${t.name} ${t.description} ${t.group}`.toLowerCase().includes(q)));
}

function kindTag(t) {
  if (t.builtin) return `<i class="tl-kind">built in</i>`;
  return t.changes ? `<i class="tl-kind ch">changes</i>` : `<i class="tl-kind">looks</i>`;
}

function params(t) {
  if (!t.params.length) return `<p class="tl-none">Takes nothing.</p>`;
  const esc = ctx.esc;
  return `<table class="tl-params">
    <thead><tr><th>parameter</th><th>type</th><th>what it is</th></tr></thead>
    <tbody>${t.params.map((p) => `<tr>
      <td><code>${esc(p.name)}</code>${p.required ? "" : `<small>optional</small>`}</td>
      <td>${p.enum.length ? p.enum.map((v) => `<code>${esc(v)}</code>`).join(" ") : esc(p.type)}</td>
      <td>${esc(p.description)}</td>
    </tr>`).join("")}</tbody>
  </table>`;
}

function usage(t) {
  const esc = ctx.esc;
  if (t.builtin) return "";
  if (!t.uses.total) return `<p class="tl-none">Not called in the last ${st.data.days} days.</p>`;
  const by = Object.entries(t.uses.by).sort((a, b) => b[1] - a[1])
    .map(([w, n]) => `<i>${esc(w === "?" ? "unknown" : w)} ${n}</i>`).join("");
  return `<div class="tl-by">${by}</div>
    <ol class="tl-recent">${t.uses.recent.map((c) => `<li>
      <time>${esc(when(c.at))}</time><i>${esc(c.where || "?")}</i>
      <code>${esc(c.args || "no arguments")}</code>${c.refused ? `<b>refused</b>` : ""}
    </li>`).join("")}</ol>`;
}

function tool(t) {
  const esc = ctx.esc;
  const n = count(t);
  const last = lastAt(t);
  const use = t.builtin ? "not logged" : n ? `<b>${n}×</b>${last ? ` · ${esc(ago(last))}` : ""}` : "unused";
  const needs = [
    t.guarded && "Refused when the speech was too faint to be sure of.",
    t.needs_actions && `In the portal only with Actions on (${st.data.actions ? "they are on" : "they are off"}).`,
  ].filter(Boolean);
  return `<details class="tl-tool${n || t.builtin ? "" : " unused"}" data-name="${esc(t.name)}" ${st.open.has(t.name) ? "open" : ""}>
    <summary>
      <span class="tl-name">${esc(t.name)}</span>
      <span class="tl-tags">${kindTag(t)}${t.where.map((w) => `<i>${esc(w)}</i>`).join("")}</span>
      <span class="tl-use">${use}</span>
      <span class="tl-lead">${esc(lead(t.description))}</span>
    </summary>
    <div class="tl-more">
      <p class="tl-desc">${esc(t.description)}</p>
      ${needs.map((s) => `<p class="tl-need">${esc(s)}</p>`).join("")}
      <h4>Parameters</h4>${params(t)}
      ${t.builtin ? "" : `<h4>Last ${st.data.days} days</h4>${usage(t)}`}
    </div>
  </details>`;
}

function renderList() {
  const list = shown();
  const sections = st.sort === "used"
    ? [["Most used first", [...list].sort((a, b) => count(b) - count(a) || a.name.localeCompare(b.name))]]
    : st.data.groups.map((g) => [g, list.filter((t) => t.group === g)]).filter(([, ts]) => ts.length);
  $(".tl-list", body()).innerHTML = sections.length
    ? sections.map(([g, ts]) => `<h3 class="hh-group">${ctx.esc(g)} <small>${ts.length}</small></h3>${ts.map(tool).join("")}`).join("")
    : `<p class="hh-empty">No tool matches.</p>`;
  $(".tl-count", body()).textContent = `${list.length} of ${st.data.tools.length}`;
}

function render() {
  const D = st.data;
  const esc = ctx.esc;
  $("#tools-meta").textContent = `${D.tools.length} tools · ${D.tools.filter((t) => t.changes).length} change things`;
  const seg = (k, opts) => `<span class="seg" data-k="${k}">${opts.map(([v, label]) =>
    `<button type="button" data-v="${v}" class="${st[k] === v ? "on" : ""}">${label}</button>`).join("")}</span>`;
  body().innerHTML = `
    <div class="hh-pane tl">
      <p class="hint">What Iris can do, station by station. <b>Looks</b> only reads; <b>changes</b> touches the house, a list or
        what she remembers. Usage covers the last ${D.days} days: the journal does not say which station a call came from,
        so it is put down to the one whose wake word came last.</p>
      <div class="tl-filter">
        <input type="search" class="tl-q" placeholder="search tools" value="${esc(st.q)}" autocomplete="off">
        ${seg("kind", [["all", "all"], ["looks", "looks"], ["changes", "changes"]])}
        <select data-k="where"><option value="">everywhere</option>${D.stations.map((s) =>
          `<option value="${esc(s.id)}" ${st.where === s.id ? "selected" : ""}>at ${esc(s.name)} (${D.tools.filter((t) => t.where.includes(s.id)).length})</option>`).join("")}</select>
        ${seg("sort", [["group", "by group"], ["used", "most used"]])}
        <span class="hh-meta tl-count"></span>
      </div>
      <div class="tl-list"></div>
    </div>`;
  renderList();
}

async function load() {
  if (!st.data) body().innerHTML = `<p class="hh-empty">Reading the last fortnight of the journal…</p>`;
  try {
    st.data = await ctx.api("/api/tools");
    st.at = Date.now();
    render();
  } catch (err) {
    if (st.data) ctx.toast(err.message, 4000);
    else body().innerHTML = `<p class="hh-empty">${ctx.esc(err.message)}</p>`;
  }
}

export function openTools(open = true) {
  const d = $("#tools");
  d.classList.toggle("open", open);
  d.setAttribute("aria-hidden", String(!open));
  $("#scrim").hidden = !open;
  if (!open) return;
  if (st.data) render();
  if (Date.now() - st.at > 60_000) load();
}

export function wireTools(helpers) {
  ctx = helpers;
  $("#close-tools").onclick = () => openTools(false);
  const b = body();
  b.addEventListener("input", (e) => {
    if (!e.target.matches(".tl-q")) return;
    st.q = e.target.value;
    renderList();
  });
  b.addEventListener("change", (e) => {
    if (!e.target.matches("select[data-k]")) return;
    st[e.target.dataset.k] = e.target.value;
    renderList();
  });
  b.addEventListener("click", (e) => {
    const btn = e.target.closest(".seg [data-v]");
    if (!btn) return;
    const k = btn.closest("[data-k]").dataset.k;
    st[k] = btn.dataset.v;
    $$("button", btn.parentElement).forEach((x) => x.classList.toggle("on", x === btn));
    renderList();
  });
  // toggle does not bubble.
  b.addEventListener("toggle", (e) => {
    const name = e.target.dataset?.name;
    if (!name) return;
    if (e.target.open) st.open.add(name); else st.open.delete(name);
  }, true);
}
