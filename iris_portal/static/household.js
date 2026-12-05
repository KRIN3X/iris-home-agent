// What Iris knows about the household: the people (people.yaml), her standing
// rules and what she remembers (memory.db). Edits reach her next wake word.

let ctx = null;
const st = { tab: "people", people: null, rules: null, memory: null, sel: null, raw: null, filter: { who: "", q: "" } };

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const body = () => $("#household-body");

function fail(err) {
  const more = err.problems?.length ? `<ul>${err.problems.map((p) => `<li>${ctx.esc(p)}</li>`).join("")}</ul>` : "";
  const box = $(".hh-error", body());
  if (box) { box.innerHTML = `${ctx.esc(err.message)}${more}`; box.hidden = false; box.scrollIntoView({ block: "nearest" }); }
  ctx.toast(err.message, 4000);
}

function grow(t) { t.style.height = "auto"; t.style.height = `${t.scrollHeight + 2}px`; }
function growAll(root) { $$("textarea.grow", root).forEach((t) => { grow(t); t.addEventListener("input", () => grow(t)); }); }

function lock(editable) {
  if (editable) return "";
  return `<p class="hh-lock">Read-only: only ${ctx.esc(st.people?.owner || st.rules?.owner || st.memory?.owner || "the owner")} can change what Iris knows. Switch “Typing as” in Settings.</p>`;
}

function day(iso) { return iso ? iso.slice(0, 10) : ""; }

// -- people ------------------------------------------------------------------------

const EMPTY = {
  label: "", call_them: "", relation: "", also_called: [], greet: false, born: "", age: null, speaks: [],
  address_as: "", character: "composed", care: [], family: "", notes: [], morning: "", news: [], routines: [],
  spoken_routines: [], other: [], says: "",
};

function lines(key, items, hint) {
  return `<div class="hh-field wide"><label>${key}</label>${hint ? `<div class="hint">${hint}</div>` : ""}
    <div class="hh-lines" data-key="${key}">${(items.length ? items : [""]).map((v) => line(v)).join("")}</div>
    <button type="button" class="chip hh-add-line" data-key="${key}">+ add</button></div>`;
}
function line(v) {
  return `<div class="hh-line"><textarea class="grow" rows="1">${ctx.esc(v)}</textarea><button type="button" class="icon-btn hh-x" aria-label="Remove">✕</button></div>`;
}
function onOff(r) {
  return `<button type="button" class="toggle hh-switch ${r.off ? "" : "on"}" aria-pressed="${!r.off}" title="${r.off ? "paused: no reminders" : "on: Iris reminds in the window"}" aria-label="Reminders for ${ctx.esc(r.what || "this routine")}"></button>`;
}
function routine(r) {
  return `<div class="hh-routine ${r.off ? "off" : ""}" data-saved="${ctx.esc(r.what)}">
    ${onOff(r)}
    <input data-r="what" placeholder="what (as said when recording it)" value="${ctx.esc(r.what)}">
    <input data-r="between" placeholder="07:00-11:00" value="${ctx.esc(r.between)}">
    <textarea data-r="remind" class="grow" rows="1" placeholder="reminder to say (leave empty to only track)">${ctx.esc(r.remind)}</textarea>
    <button type="button" class="icon-btn hh-x" aria-label="Remove">✕</button></div>`;
}
function text(key, label, value, hint, attrs = "") {
  return `<div class="hh-field"><label for="hh-${key}">${label}</label><input id="hh-${key}" data-key="${key}" value="${ctx.esc(value ?? "")}" ${attrs}>${hint ? `<div class="hint">${hint}</div>` : ""}</div>`;
}

function personForm(p, isNew) {
  const P = st.people;
  const chars = P.characters.map((c) => `<button type="button" data-v="${c}" class="${(p.character || "composed") === c ? "on" : ""}">${c}</button>`).join("");
  const label = isNew
    ? `<div class="hh-field"><label for="hh-label">Face label</label><input id="hh-label" data-key="label" list="hh-faces" value="${ctx.esc(p.label)}" placeholder="as Frigate spells it">
       <datalist id="hh-faces">${P.unprofiled.map((f) => `<option value="${ctx.esc(f)}">`).join("")}</datalist>
       <div class="hint">${P.unprofiled.length ? `Recognised faces with no profile yet: ${P.unprofiled.map(ctx.esc).join(", ")}.` : "The name Frigate's face library uses, exactly."}</div></div>`
    : "";
  const spoken = p.spoken_routines.length
    ? `<div class="hh-field wide"><label>Routines set by voice</label><div class="hint">Iris keeps these in habits.db; a spoken one replaces a written one of the same name.</div>
        ${p.spoken_routines.map((r) => `<div class="hh-spoken ${r.off ? "off" : ""}" data-what="${ctx.esc(r.what)}">${onOff(r)}<span><b>${ctx.esc(r.what)}</b> ${ctx.esc(r.between)}${r.remind ? ` · “${ctx.esc(r.remind)}”` : ""} <small>by ${ctx.esc(r.set_by || "?")}, ${day(r.at)}</small></span><button type="button" class="chip hh-drop-spoken" data-what="${ctx.esc(r.what)}">drop</button></div>`).join("")}</div>`
    : "";
  return `
    <form class="hh-form" id="hh-person" data-new="${isNew ? 1 : 0}" data-label="${ctx.esc(p.label)}">
      <header class="hh-form-head">
        <button type="button" class="chip hh-back">‹ people</button>
        <h3>${isNew ? "New person" : ctx.esc(p.call_them || p.label)}${isNew ? "" : ` <small>${ctx.esc(p.label)}</small>`}</h3>
      </header>
      ${lock(P.can_edit)}
      <div class="hh-error" hidden></div>
      ${p.says ? `<p class="hh-says"><span>Iris is told</span>${ctx.esc(p.says)}</p>` : ""}
      <fieldset ${P.can_edit ? "" : "disabled"}>
      <div class="hh-grid">
        ${label}
        ${text("call_them", "Call them", p.call_them, "What Iris says out loud.")}
        ${text("relation", "Relation", p.relation, "Who they are to the household.")}
        ${text("also_called", "Also called", p.also_called.join(", "), "Every other name that should reach them, comma separated.")}
        ${text("born", "Born", p.born, "1950, or 1950-03-04. Age is worked out from it.", 'inputmode="numeric"')}
        ${text("speaks", "Speaks", p.speaks.join(", "), "Preferred first. One language means: do not drift out of it.")}
        ${text("address_as", "Address as", p.address_as, "“sir”, “Signor Bruno”. Not used above composed.")}
        ${text("morning", "Morning", p.morning, "Hours in which the first sighting is “the morning”, e.g. 06:30-11:30.")}
        ${text("family", "Family", p.family, "Their people, in a sentence.")}
        <div class="hh-field"><label>Character</label><span class="seg" data-key="character">${chars}</span><div class="hint">How much of the housekeeper's formality to drop with them.</div></div>
        <div class="hh-field"><label>Greet by name</label><button type="button" class="toggle ${p.greet ? "on" : ""}" data-key="greet" aria-pressed="${p.greet}"></button><div class="hint">Off unless recognition of them is reliable: a wrong name is what people remember.</div></div>
      </div>
      ${lines("care", p.care, "Caretaking guidance, one item each. Read to Iris only while they are in the room.")}
      ${lines("notes", p.notes, "Anything else worth knowing, one item each.")}
      ${lines("news", p.news, "Topics the morning greeting offers news on.")}
      <div class="hh-field wide"><label>Routines</label><div class="hint">Tracked daily; the reminder is said in the window if there is no record yet. Switch one off to pause it — kept as it is, but Iris neither reminds nor mentions it until it is back on.</div>
        <div class="hh-routines">${p.routines.map(routine).join("")}</div>
        <button type="button" class="chip hh-add-routine">+ add routine</button></div>
      ${spoken}
      ${p.other.length ? `<p class="hint">Also in the file: ${p.other.map(ctx.esc).join(", ")} — kept as written; edit them in the file.</p>` : ""}
      </fieldset>
      <footer class="hh-actions">
        ${P.can_edit ? `<button type="submit" class="send">${isNew ? "add person" : "save"}</button>` : ""}
        ${P.can_edit && !isNew ? `<button type="button" class="chip warn hh-delete">delete person</button>` : ""}
        <span class="spacer"></span>
        <button type="button" class="chip hh-raw">edit people.yaml</button>
      </footer>
    </form>`;
}

function readPerson(form) {
  const out = {};
  $$("input[data-key]", form).forEach((i) => (out[i.dataset.key] = i.value));
  out.character = $(".seg[data-key=character] button.on", form)?.dataset.v || "composed";
  out.greet = $(".toggle[data-key=greet]", form).classList.contains("on");
  for (const box of $$(".hh-lines", form)) out[box.dataset.key] = $$("textarea", box).map((t) => t.value);
  out.routines = $$(".hh-routine", form).map((r) => ({
    ...Object.fromEntries($$("[data-r]", r).map((i) => [i.dataset.r, i.value])),
    off: !$(".hh-switch", r).classList.contains("on"),
  }));
  return out;
}

function showSwitch(b, off) {
  b.classList.toggle("on", !off);
  b.setAttribute("aria-pressed", String(!off));
  b.title = off ? "paused: no reminders" : "on: Iris reminds in the window";
  b.parentElement.classList.toggle("off", off);
}

async function switchRoutine(form, b) {
  const off = b.classList.contains("on");
  const row = b.parentElement;
  const spoken = row.classList.contains("hh-spoken");
  const what = spoken ? row.dataset.what : row.dataset.saved;
  const typed = spoken ? what : $("[data-r=what]", row).value.trim();
  // A row not yet in the file, or renamed in the form, goes in with the next save.
  if (form.dataset.new === "1" || !what || typed.toLowerCase() !== what.toLowerCase()) { showSwitch(b, off); return; }
  b.disabled = true;
  try {
    const out = await ctx.api("/api/people/routine", {
      method: "POST",
      body: JSON.stringify({ label: form.dataset.label, what, off, spoken, version: st.people.version }),
    });
    st.people.version = out.version;
    const p = st.people.people.find((x) => x.label === form.dataset.label);
    const kept = p && (spoken ? p.spoken_routines : p.routines).find((r) => r.what.toLowerCase() === what.toLowerCase());
    if (kept) kept.off = off;
    showSwitch(b, off);
    renderCards();
    ctx.toast(off ? `${what} paused — Iris won't remind or bring it up` : `${what} is back on`);
  } catch (err) { fail(err); } finally { b.disabled = false; }
}

function wirePerson(form) {
  growAll(form);
  form.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    if (b.classList.contains("hh-x")) { b.parentElement.remove(); return; }
    if (b.classList.contains("hh-add-line")) {
      const box = $(`.hh-lines[data-key="${b.dataset.key}"]`, form);
      box.insertAdjacentHTML("beforeend", line(""));
      growAll(box); box.lastElementChild.querySelector("textarea").focus(); return;
    }
    if (b.classList.contains("hh-add-routine")) {
      const box = $(".hh-routines", form);
      box.insertAdjacentHTML("beforeend", routine({ what: "", between: "", remind: "" }));
      growAll(box); box.lastElementChild.querySelector("input").focus(); return;
    }
    if (b.closest(".seg")) { $$(".seg button", b.closest(".seg")).forEach((x) => x.classList.toggle("on", x === b)); return; }
    if (b.classList.contains("hh-switch")) { switchRoutine(form, b); return; }
    if (b.classList.contains("toggle")) { b.classList.toggle("on"); b.setAttribute("aria-pressed", b.classList.contains("on")); return; }
    if (b.classList.contains("hh-back")) { st.sel = null; renderPeople(); return; }
    if (b.classList.contains("hh-raw")) { openRaw(); return; }
    if (b.classList.contains("hh-delete")) { deletePerson(form.dataset.label); return; }
    if (b.classList.contains("hh-drop-spoken")) { dropSpoken(form.dataset.label, b.dataset.what); }
  });
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const isNew = form.dataset.new === "1";
    const f = readPerson(form);
    const label = isNew ? f.label : form.dataset.label;
    delete f.label;
    try {
      const out = await ctx.api("/api/people", { method: "POST", body: JSON.stringify({ label, form: f, version: st.people.version, new: isNew }) });
      ctx.toast(`${isNew ? "added" : "saved"} ${out.label} — Iris reads it at her next wake word`);
      st.sel = out.label;
      await loadPeople();
    } catch (err) { fail(err); }
  });
}

async function deletePerson(label) {
  if (!confirm(`Remove ${label} from people.yaml? What Iris remembers about them stays; a backup of the file is kept.`)) return;
  try {
    await ctx.api(`/api/people?label=${encodeURIComponent(label)}&version=${encodeURIComponent(st.people.version)}`, { method: "DELETE" });
    ctx.toast(`removed ${label}`);
    st.sel = null;
    await loadPeople();
  } catch (err) { fail(err); }
}

async function dropSpoken(label, what) {
  if (!confirm(`Drop the spoken routine “${what}”?`)) return;
  try {
    await ctx.api(`/api/people/routine?label=${encodeURIComponent(label)}&what=${encodeURIComponent(what)}`, { method: "DELETE" });
    await loadPeople();
  } catch (err) { fail(err); }
}

async function openRaw() {
  try {
    st.raw = await ctx.api("/api/people/raw");
    body().innerHTML = `
      <form class="hh-form hh-raw-form" id="hh-raw">
        <header class="hh-form-head"><button type="button" class="chip hh-back">‹ people</button><h3>people.yaml</h3></header>
        ${lock(st.raw.can_edit)}
        <p class="hint">The whole file, comments and all. It is checked the way Iris reads it before it is saved, and the previous version is kept in iris_portal/backups.</p>
        <div class="hh-error" hidden></div>
        <textarea class="hh-code" spellcheck="false" ${st.raw.can_edit ? "" : "readonly"}>${ctx.esc(st.raw.text)}</textarea>
        <footer class="hh-actions">${st.raw.can_edit ? `<button type="submit" class="send">save file</button>` : ""}<span class="spacer"></span></footer>
      </form>`;
    const form = $("#hh-raw");
    $(".hh-back", form).onclick = () => renderPeople();
    form.onsubmit = async (e) => {
      e.preventDefault();
      try {
        await ctx.api("/api/people/raw", { method: "PUT", body: JSON.stringify({ text: $("textarea", form).value, version: st.raw.version }) });
        ctx.toast("people.yaml saved");
        await loadPeople();
      } catch (err) { fail(err); }
    };
  } catch (err) { fail(err); }
}

function tags(p) {
  const all = [...p.routines, ...p.spoken_routines];
  const paused = all.filter((r) => r.off).length;
  return (p.label !== (p.call_them || p.label) ? `<i>${ctx.esc(p.label)}</i>` : "")
    + p.speaks.map((s) => `<i>${ctx.esc(s)}</i>`).join("")
    + (all.length ? `<i>${all.length} routine${all.length === 1 ? "" : "s"}${paused ? ` · ${paused} paused` : ""}</i>` : "")
    + (p.greet ? "<i>greets</i>" : "");
}

function renderCards() {
  for (const p of st.people.people) {
    const el = $(`.hh-card[data-label="${CSS.escape(p.label)}"] .hh-tags`, body());
    if (el) el.innerHTML = tags(p);
  }
}

function renderPeople() {
  const P = st.people;
  const list = P.people.map((p) => `
    <button class="hh-card ${st.sel === p.label ? "sel" : ""}" data-label="${ctx.esc(p.label)}">
      <b>${ctx.esc(p.call_them || p.label)}</b>
      <small>${ctx.esc(p.relation || "—")}</small>
      <span class="hh-tags">${tags(p)}</span>
    </button>`).join("");
  const person = st.sel === "+" ? { ...EMPTY } : P.people.find((p) => p.label === st.sel);
  body().innerHTML = `
    <div class="hh-split ${person ? "has-sel" : ""}">
      <aside class="hh-list">
        ${list}
        ${P.can_edit ? `<button class="hh-card hh-new ${st.sel === "+" ? "sel" : ""}" data-label="+"><b>+ add person</b><small>${P.unprofiled.length ? `${P.unprofiled.length} recognised face${P.unprofiled.length === 1 ? "" : "s"} without a profile` : "a new face label"}</small></button>` : ""}
        <button class="chip hh-raw-open">edit people.yaml as text</button>
      </aside>
      <section class="hh-detail">${person ? personForm(person, st.sel === "+") : `<p class="hh-empty">Pick someone to see and change what Iris knows about them.</p>`}</section>
    </div>`;
  $$(".hh-card", body()).forEach((c) => (c.onclick = () => { st.sel = c.dataset.label; renderPeople(); $(".hh-detail", body())?.scrollTo(0, 0); }));
  $(".hh-raw-open", body()).onclick = openRaw;
  if ($("#hh-person")) wirePerson($("#hh-person"));
  if (!P.structured) body().insertAdjacentHTML("afterbegin", `<p class="hh-lock">Part of people.yaml is laid out in a way the form cannot edit safely; use the file editor for those entries.</p>`);
}

async function loadPeople() {
  st.people = await ctx.api("/api/people");
  if (st.sel && st.sel !== "+" && !st.people.people.some((p) => p.label === st.sel)) st.sel = null;
  if (st.tab === "people") renderPeople();
}

// -- rules -----------------------------------------------------------------------------

function where(value, stations) {
  return `<select data-k="station"><option value="">everywhere</option>${Object.entries(stations).map(([id, name]) => `<option value="${ctx.esc(id)}" ${id === value ? "selected" : ""}>${ctx.esc(name)}</option>`).join("")}</select>`;
}

function renderRules() {
  const R = st.rules;
  body().innerHTML = `
    <div class="hh-pane">
      ${lock(R.can_edit)}
      <p class="hint">Standing rules on how Iris behaves, briefed at the start of every conversation and taking precedence over her own prompt — except that no rule stops an alarm or lets anyone control a device they may not. ${R.rules.length} of ${R.max_rules}.</p>
      <div class="hh-error" hidden></div>
      ${R.can_edit ? `<form class="hh-item hh-add" id="hh-add-rule">
        <textarea class="grow" rows="2" maxlength="${R.max_chars}" placeholder="e.g. Keep answers to one or two sentences." data-k="rule"></textarea>
        <div class="hh-item-foot">${where("", R.stations)}<span class="spacer"></span><button class="send" type="submit">add rule</button></div>
      </form>` : ""}
      ${R.rules.length ? R.rules.map((r) => `
        <form class="hh-item" data-id="${r.id}">
          <div class="hh-num">#${r.id}</div>
          <textarea class="grow" rows="1" maxlength="${R.max_chars}" data-k="rule" ${R.can_edit ? "" : "readonly"}>${ctx.esc(r.rule)}</textarea>
          <div class="hh-item-foot">
            ${R.can_edit ? where(r.station, R.stations) : `<span class="hh-meta">${ctx.esc(r.where)}</span>`}
            <span class="hh-meta">by ${ctx.esc(r.set_by || "?")} · ${day(r.at)}</span>
            <span class="spacer"></span>
            ${R.can_edit ? `<button class="chip hh-save" type="submit" disabled>save</button><button class="chip warn hh-del" type="button">delete</button>` : ""}
          </div>
        </form>`).join("") : `<p class="hh-empty">No standing rules. Iris behaves as her prompt says.</p>`}
    </div>`;
  growAll(body());
  const add = $("#hh-add-rule");
  if (add) add.onsubmit = async (e) => {
    e.preventDefault();
    try {
      await ctx.api("/api/rules", { method: "POST", body: JSON.stringify({ rule: $("[data-k=rule]", add).value, station: $("[data-k=station]", add).value }) });
      ctx.toast("rule added — it applies from Iris's next conversation");
      await loadRules();
    } catch (err) { fail(err); }
  };
  $$(".hh-item[data-id]", body()).forEach((f) => {
    const save = $(".hh-save", f);
    f.addEventListener("input", () => save && (save.disabled = false));
    f.addEventListener("change", () => save && (save.disabled = false));
    f.onsubmit = async (e) => {
      e.preventDefault();
      try {
        await ctx.api(`/api/rules/${f.dataset.id}`, { method: "PUT", body: JSON.stringify({ rule: $("[data-k=rule]", f).value, station: $("[data-k=station]", f).value }) });
        ctx.toast(`rule #${f.dataset.id} saved`);
        await loadRules();
      } catch (err) { fail(err); }
    };
    const del = $(".hh-del", f);
    if (del) del.onclick = async () => {
      if (!confirm(`Delete rule #${f.dataset.id}?`)) return;
      try { await ctx.api(`/api/rules/${f.dataset.id}`, { method: "DELETE" }); await loadRules(); } catch (err) { fail(err); }
    };
  });
}

async function loadRules() {
  st.rules = await ctx.api("/api/rules");
  if (st.tab === "rules") renderRules();
}

// -- memory -----------------------------------------------------------------------------

function whoSelect(value, list, all = false) {
  return `<select data-k="person">${all ? `<option value="">everyone</option>` : ""}${list.map((p) => `<option value="${ctx.esc(p.label)}" ${p.label === value ? "selected" : ""}>${ctx.esc(p.name)}${p.name !== p.label ? ` (${ctx.esc(p.label)})` : ""}</option>`).join("")}</select>`;
}

function renderMemory() {
  const M = st.memory, F = st.filter;
  const q = F.q.trim().toLowerCase();
  const shown = M.facts.filter((f) => (!F.who || f.person === F.who) && (!q || f.fact.toLowerCase().includes(q)));
  const groups = new Map();
  for (const f of shown) { if (!groups.has(f.person)) groups.set(f.person, []); groups.get(f.person).push(f); }
  body().innerHTML = `
    <div class="hh-pane">
      ${lock(M.can_edit)}
      <p class="hint">What Iris picked up in conversation. The newest ${M.brief} per person are in her briefing whenever they are in the room; a private one only when that person is the one speaking, or alone.</p>
      <div class="hh-error" hidden></div>
      <div class="hh-filter">${whoSelect(F.who, M.people, true)}<input type="search" placeholder="search facts…" value="${ctx.esc(F.q)}" data-k="q"></div>
      ${M.can_edit ? `<form class="hh-item hh-add" id="hh-add-fact">
        <textarea class="grow" rows="1" placeholder="e.g. Doesn't eat anything spicy." data-k="fact"></textarea>
        <div class="hh-item-foot">${whoSelect(F.who || M.people[0]?.label, M.people)}<label class="hh-priv"><button type="button" class="toggle" data-k="private" aria-pressed="false"></button>private</label><span class="spacer"></span><button class="send" type="submit">remember</button></div>
      </form>` : ""}
      ${shown.length ? [...groups].map(([person, facts]) => `
        <h4 class="hh-group">${ctx.esc(facts[0].name)} <small>${facts.length}</small></h4>
        ${facts.map((f, i) => `
          <form class="hh-item ${i >= M.brief ? "dim" : ""}" data-id="${f.id}">
            ${f.hidden ? `<p class="hh-meta">a private note for ${ctx.esc(f.name)}</p>` : `<textarea class="grow" rows="1" data-k="fact" ${M.can_edit ? "" : "readonly"}>${ctx.esc(f.fact)}</textarea>`}
            <div class="hh-item-foot">
              ${M.can_edit ? whoSelect(f.person, M.people) : ""}
              ${M.can_edit ? `<label class="hh-priv"><button type="button" class="toggle ${f.private ? "on" : ""}" data-k="private" aria-pressed="${f.private}"></button>private</label>` : f.private ? `<span class="hh-meta">private</span>` : ""}
              <span class="hh-meta">${f.told_by ? `told by ${ctx.esc(f.told_by)} · ` : ""}${day(f.at)}${i >= M.brief ? " · not in the briefing" : ""}</span>
              <span class="spacer"></span>
              ${M.can_edit ? `<button class="chip hh-save" type="submit" disabled>save</button><button class="chip warn hh-del" type="button">forget</button>` : ""}
            </div>
          </form>`).join("")}`).join("") : `<p class="hh-empty">${M.facts.length ? "Nothing matches." : "Iris has not been told anything yet."}</p>`}
    </div>`;
  growAll(body());
  const filter = $(".hh-filter", body());
  $("select", filter).onchange = (e) => { F.who = e.target.value; renderMemory(); };
  $("input", filter).oninput = (e) => {
    F.q = e.target.value;
    clearTimeout(renderMemory._t);
    renderMemory._t = setTimeout(() => { renderMemory(); const i = $(".hh-filter input", body()); i.focus(); i.setSelectionRange(i.value.length, i.value.length); }, 250);
  };
  $$(".hh-item", body()).forEach((f) => {
    const save = $(".hh-save", f);
    const dirty = () => save && (save.disabled = false);
    f.addEventListener("input", dirty);
    f.addEventListener("change", dirty);
    $$(".toggle", f).forEach((t) => (t.onclick = () => { t.classList.toggle("on"); t.setAttribute("aria-pressed", t.classList.contains("on")); dirty(); }));
  });
  const read = (f) => ({ person: $("[data-k=person]", f)?.value, fact: $("[data-k=fact]", f)?.value, private: $(".toggle[data-k=private]", f)?.classList.contains("on") });
  const add = $("#hh-add-fact");
  if (add) add.onsubmit = async (e) => {
    e.preventDefault();
    try {
      const out = await ctx.api("/api/memory", { method: "POST", body: JSON.stringify(read(add)) });
      ctx.toast(out.already_known ? "already known — refreshed" : "remembered");
      await loadMemory();
    } catch (err) { fail(err); }
  };
  $$(".hh-item[data-id]", body()).forEach((f) => {
    f.onsubmit = async (e) => {
      e.preventDefault();
      try {
        await ctx.api(`/api/memory/${f.dataset.id}`, { method: "PUT", body: JSON.stringify(read(f)) });
        ctx.toast("saved");
        await loadMemory();
      } catch (err) { fail(err); }
    };
    const del = $(".hh-del", f);
    if (del) del.onclick = async () => {
      if (!confirm("Forget this?")) return;
      try { await ctx.api(`/api/memory/${f.dataset.id}`, { method: "DELETE" }); await loadMemory(); } catch (err) { fail(err); }
    };
  });
}

async function loadMemory() {
  st.memory = await ctx.api("/api/memory");
  if (st.tab === "memory") renderMemory();
}

// -- voices: the kitchen's utterances, listened back to and labelled in bulk ------------------

const vr = { show: "unlabelled", days: 7, heard: "", picked: new Set(), anchor: null, queue: [], playing: null };
const audio = new Audio();
audio.preload = "none";

function hhmm(iso) { return iso ? iso.slice(11, 16) : ""; }

function stateTag(i) {
  if (i.state === "unlabelled") return "";
  const who = i.label === st.voices.not_a_person ? "not a person" : nameOf(i.label);
  const where = { queued: "queued for training", "in profile": "in the voice profile", "in profile already": "in the voice profile",
    "too short to learn from": "too short to learn from", "not a person": "learnt by nobody" }[i.state] || i.state;
  return `<i class="vr-label">${ctx.esc(who)} · ${ctx.esc(where)}</i>`;
}

function nameOf(label) { return st.voices.people.find((p) => p.label === label)?.name || label || "unknown"; }

function shownVoices() {
  const V = st.voices;
  return V.items.filter((i) => !vr.heard || (vr.heard === "?" ? !i.heard_as : i.heard_as === vr.heard));
}

function renderVoices() {
  const V = st.voices;
  const shown = shownVoices();
  for (const id of [...vr.picked]) if (!shown.some((i) => i.id === id)) vr.picked.delete(id);
  const heardAs = [...new Set(V.items.map((i) => i.heard_as || "?"))];
  const byDay = new Map();
  for (const i of shown) { const d = day(i.at); if (!byDay.has(d)) byDay.set(d, []); byDay.get(d).push(i); }
  const who = V.people.map((p) => `<option value="${ctx.esc(p.label)}">${ctx.esc(p.name)}${p.name !== p.label ? ` (${ctx.esc(p.label)})` : ""}</option>`).join("");
  body().innerHTML = `
    <div class="hh-pane vr">
      ${lock(V.can_edit)}
      <p class="hint">Every line heard in the kitchen, with the audio it was transcribed from (kept ${V.audio_days} days, like the transcripts). Tick the ones you recognise (shift-click for a run), listen, and say who it was for all of them at once. The transcript changes at once; the kitchen's voice profiles learn from them within ${Math.round(V.apply_every / 60) || 1} minute. <b>Not a person</b> is for the radio, the television or Iris herself: no profile learns from it, and it is taken out of any it went into.</p>
      <div class="hh-error" hidden></div>
      <div class="vr-filter">
        <span class="seg" data-k="show">${["unlabelled", "labelled", "all"].map((s) => `<button type="button" data-v="${s}" class="${vr.show === s ? "on" : ""}">${s}${s === "unlabelled" ? ` ${V.counts.unlabelled}` : ""}</button>`).join("")}</span>
        <select data-k="heard"><option value="">heard as anyone</option>${heardAs.map((h) => `<option value="${ctx.esc(h)}" ${vr.heard === h ? "selected" : ""}>heard as ${ctx.esc(h === "?" ? "unknown" : nameOf(h))}</option>`).join("")}</select>
        <select data-k="days">${[1, 3, 7].map((d) => `<option value="${d}" ${vr.days === d ? "selected" : ""}>last ${d} day${d === 1 ? "" : "s"}</option>`).join("")}</select>
        ${V.counts.queued ? `<span class="hh-meta">${V.counts.queued} waiting for the kitchen to learn them</span>` : ""}
      </div>
      <div class="vr-bar">
        <label class="vr-all"><input type="checkbox" ${shown.length && vr.picked.size === shown.length ? "checked" : ""}> <span class="vr-count">${vr.picked.size} of ${shown.length} selected</span></label>
        <button type="button" class="chip vr-play" ${vr.picked.size ? "" : "disabled"}>${vr.queue.length ? "■ stop" : "▶ play selected"}</button>
        <span class="spacer"></span>
        ${V.can_edit ? `
          <select class="vr-who">${who}<option value="+">someone else…</option></select>
          <input class="vr-name" placeholder="their name" hidden>
          <button type="button" class="send vr-apply" ${vr.picked.size ? "" : "disabled"}>label selected</button>
          <button type="button" class="chip vr-noise" ${vr.picked.size ? "" : "disabled"}>not a person</button>
          <button type="button" class="chip vr-clear" ${vr.picked.size ? "" : "disabled"}>clear label</button>` : ""}
      </div>
      <div class="vr-list">
        ${shown.length ? [...byDay].map(([d, items]) => `
          <h4 class="hh-group">${ctx.esc(d)} <small>${items.length}</small></h4>
          ${items.map((i) => `
            <div class="vr-row ${vr.picked.has(i.id) ? "sel" : ""} ${vr.playing === i.id ? "playing" : ""}" data-id="${i.id}">
              <input type="checkbox" class="vr-pick" ${vr.picked.has(i.id) ? "checked" : ""} aria-label="select">
              <button type="button" class="icon-btn vr-listen" title="listen" aria-label="listen">${vr.playing === i.id ? "■" : "▶"}</button>
              <span class="vr-time">${hhmm(i.at)}</span>
              <span class="vr-text">${ctx.esc(i.text)}</span>
              <span class="vr-meta">heard as ${ctx.esc(i.heard_as ? nameOf(i.heard_as) : "unknown")}${i.heard_as && i.scores[i.heard_as] ? ` ${i.scores[i.heard_as].toFixed(2)}` : ""} · ${i.seconds.toFixed(1)} s${i.trainable ? "" : " · short"} ${stateTag(i)}</span>
            </div>`).join("")}`).join("")
        : `<p class="hh-empty">${V.counts.all ? "Nothing here with these filters." : "No kitchen audio yet: it is kept from now on, for every line heard after the wake word."}</p>`}
      </div>
    </div>`;
  wireVoices();
}

function play(id) {
  vr.playing = id;
  audio.src = `/api/voices/${id}.wav`;
  audio.play().catch((err) => { ctx.toast(`could not play: ${err.message}`); vr.playing = null; vr.queue = []; renderVoices(); });
  renderVoices();
  $(`.vr-row[data-id="${id}"]`, body())?.scrollIntoView({ block: "nearest" });
}

function stop() { audio.pause(); vr.playing = null; vr.queue = []; }

audio.onended = () => {
  if (st.tab !== "voices") { stop(); return; }
  if (vr.queue.length) { play(vr.queue.shift()); return; }
  vr.playing = null;
  if (st.tab === "voices") renderVoices();
};

function wireVoices() {
  const root = body();
  const shown = shownVoices();
  $$(".seg[data-k=show] button", root).forEach((b) => (b.onclick = () => { vr.show = b.dataset.v; vr.picked.clear(); loadVoices(); }));
  $("select[data-k=heard]", root).onchange = (e) => { vr.heard = e.target.value; renderVoices(); };
  $("select[data-k=days]", root).onchange = (e) => { vr.days = Number(e.target.value); loadVoices(); };
  $(".vr-all input", root).onchange = (e) => { vr.picked = new Set(e.target.checked ? shown.map((i) => i.id) : []); renderVoices(); };
  $(".vr-play", root).onclick = () => {
    if (vr.queue.length || vr.playing) { stop(); renderVoices(); return; }
    const ids = shown.filter((i) => vr.picked.has(i.id)).map((i) => i.id).reverse();
    vr.queue = ids.slice(1);
    play(ids[0]);
  };
  $$(".vr-row", root).forEach((row) => {
    const id = Number(row.dataset.id);
    $(".vr-listen", row).onclick = (e) => {
      e.stopPropagation();
      if (vr.playing === id) { stop(); renderVoices(); } else { vr.queue = []; play(id); }
    };
    row.onclick = (e) => {
      if (e.target.closest(".vr-listen")) return;
      if (e.shiftKey && vr.anchor !== null) {
        const ids = shown.map((i) => i.id);
        const [a, b] = [ids.indexOf(vr.anchor), ids.indexOf(id)].sort((x, y) => x - y);
        if (a >= 0) { ids.slice(a, b + 1).forEach((x) => vr.picked.add(x)); renderVoices(); return; }
      }
      if (vr.picked.has(id)) vr.picked.delete(id); else vr.picked.add(id);
      vr.anchor = id;
      renderVoices();
    };
  });
  const whoSel = $(".vr-who", root), name = $(".vr-name", root);
  if (!whoSel) return;
  whoSel.onchange = () => { name.hidden = whoSel.value !== "+"; if (!name.hidden) name.focus(); };
  const send = async (label, what) => {
    const lines = [...vr.picked];
    try {
      const out = await ctx.api("/api/voices/label", { method: "POST", body: JSON.stringify({ lines, label }) });
      ctx.toast(`${out.labelled} line${out.labelled === 1 ? "" : "s"} ${what}`);
      vr.picked.clear();
      await loadVoices();
    } catch (err) { fail(err); }
  };
  $(".vr-apply", root).onclick = () => {
    const label = whoSel.value === "+" ? name.value.trim() : whoSel.value;
    if (!label) { name.focus(); return; }
    send(label, `labelled ${whoSel.value === "+" ? label : nameOf(label)} — the kitchen learns them within a minute`);
  };
  $(".vr-noise", root).onclick = () => send(st.voices.not_a_person, "marked not a person");
  $(".vr-clear", root).onclick = () => send(null, "unlabelled");
}

async function loadVoices() {
  st.voices = await ctx.api(`/api/voices?days=${vr.days}&show=${vr.show}`);
  if (st.tab === "voices") renderVoices();
}

// -- shell ----------------------------------------------------------------------------------

const LOAD = { people: loadPeople, rules: loadRules, memory: loadMemory, voices: loadVoices };

async function show(tab) {
  st.tab = tab;
  localStorage.setItem("iris.hh", tab);
  $$(".hh-tabs [data-hh]", $("#household")).forEach((b) => b.setAttribute("aria-selected", String(b.dataset.hh === tab)));
  body().innerHTML = `<p class="hh-empty">loading…</p>`;
  try {
    await LOAD[tab]();
    const P = st.people, R = st.rules, M = st.memory, V = st.voices;
    $("#household-meta").textContent = [P && `${P.people.length} people`, R && `${R.rules.length} rules`, M && `${M.facts.length} facts`,
      V && `${V.counts.unlabelled} voices to review`].filter(Boolean).join(" · ");
  } catch (err) {
    body().innerHTML = `<p class="hh-empty">could not load: ${ctx.esc(err.message)}</p>`;
  }
}

export function openHousehold(open = true) {
  const d = $("#household");
  d.classList.toggle("open", open);
  d.setAttribute("aria-hidden", String(!open));
  $("#scrim").hidden = !open;
  if (open) show(st.tab);
}

export function wireHousehold(helpers) {
  ctx = helpers;
  st.tab = localStorage.getItem("iris.hh") || "people";
  $$(".hh-tabs [data-hh]").forEach((b) => (b.onclick = () => show(b.dataset.hh)));
  $("#close-household").onclick = () => openHousehold(false);
}
