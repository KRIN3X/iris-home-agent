// The two overview graphs, drawn as plain SVG from what the server reports.
// Nothing here knows the house: columns, rooms and links all come from the API.

const NS = "http://www.w3.org/2000/svg";

function el(name, attrs = {}, parent) {
  const node = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
}

function text(parent, x, y, value, cls, maxWidth) {
  const t = el("text", { x, y, class: cls }, parent);
  t.textContent = String(value ?? "");
  if (maxWidth) fit(t, maxWidth);
  return t;
}

function fit(t, maxWidth) {
  // Measured, not counted: the condensed and mono faces differ by half.
  const full = t.textContent;
  if (!full || t.getComputedTextLength() <= maxWidth) return;
  let lo = 0, hi = full.length;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    t.textContent = full.slice(0, mid) + "…";
    if (t.getComputedTextLength() <= maxWidth) lo = mid; else hi = mid - 1;
  }
  t.textContent = full.slice(0, lo).trimEnd() + "…";
}

function wrap(parent, x, y, value, cls, maxWidth, lineH) {
  // Up to two lines; the second is cut to fit. A single word too long for a
  // line (a model id) is broken after its last hyphen that fits.
  const t = el("text", { x, y, class: cls }, parent);
  let words = String(value ?? "").split(" ");
  t.textContent = words[0];
  if (t.getComputedTextLength() > maxWidth && words[0].includes("-")) {
    const parts = words[0].split(/(?<=-)/);
    let head = "";
    for (const p of parts) {
      t.textContent = head + p;
      if (t.getComputedTextLength() > maxWidth && head) break;
      head += p;
    }
    words = [head, words[0].slice(head.length), ...words.slice(1)].filter(Boolean);
  }
  let line = "";
  let i = 0;
  for (; i < words.length; i++) {
    const next = line ? `${line} ${words[i]}` : words[i];
    t.textContent = next;
    if (t.getComputedTextLength() > maxWidth && line) break;
    line = next;
  }
  t.textContent = line;
  fit(t, maxWidth);
  if (i < words.length) text(parent, x, y + lineH, words.slice(i).join(" "), cls, maxWidth);
  return i < words.length ? 2 : 1;
}

function size(svg) {
  const r = svg.getBoundingClientRect();
  return { W: Math.max(320, Math.round(r.width)), H: Math.max(220, Math.round(r.height)) };
}

function defs(svg) {
  const d = el("defs", {}, svg);
  const p = el("pattern", { id: "hatch", width: 4, height: 4, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" }, d);
  el("line", { x1: 0, y1: 0, x2: 0, y2: 4, stroke: "currentColor", "stroke-width": 1, opacity: 0.35 }, p);
}

function rounded(points, r = 8) {
  // An orthogonal polyline with its corners rounded.
  let d = `M ${points[0][0]} ${points[0][1]}`;
  for (let i = 1; i < points.length - 1; i++) {
    const [px, py] = points[i - 1], [cx, cy] = points[i], [nx, ny] = points[i + 1];
    const d1 = Math.hypot(cx - px, cy - py), d2 = Math.hypot(nx - cx, ny - cy);
    const rr = Math.min(r, d1 / 2, d2 / 2);
    const ax = cx - ((cx - px) / d1) * rr, ay = cy - ((cy - py) / d1) * rr;
    const bx = cx + ((nx - cx) / d2) * rr, by = cy + ((ny - cy) / d2) * rr;
    d += ` L ${ax} ${ay} Q ${cx} ${cy} ${bx} ${by}`;
  }
  const last = points[points.length - 1];
  return d + ` L ${last[0]} ${last[1]}`;
}

function bezier(p1, n1, p2, n2) {
  const dist = Math.hypot(p2[0] - p1[0], p2[1] - p1[1]);
  const k = Math.max(26, dist * 0.42);
  const c1 = [p1[0] + n1[0] * k, p1[1] + n1[1] * k];
  const c2 = [p2[0] + n2[0] * k, p2[1] + n2[1] * k];
  const mid = [
    0.125 * p1[0] + 0.375 * c1[0] + 0.375 * c2[0] + 0.125 * p2[0],
    0.125 * p1[1] + 0.375 * c1[1] + 0.375 * c2[1] + 0.125 * p2[1],
  ];
  return { d: `M ${p1[0]} ${p1[1]} C ${c1[0]} ${c1[1]}, ${c2[0]} ${c2[1]}, ${p2[0]} ${p2[1]}`, mid };
}

function wireHover(svg, nodes, edges, onSelect) {
  // Hovering a node lights its links and dims everything it does not touch.
  const byNode = new Map();
  for (const e of edges) {
    for (const id of [e.src, e.dst]) {
      if (!byNode.has(id)) byNode.set(id, []);
      byNode.get(id).push(e);
    }
  }
  const all = () => svg.querySelectorAll(".g-node, .g-edge, .g-edge-label");
  const focus = (id) => {
    const linked = new Set([id]);
    const hot = new Set();
    for (const e of byNode.get(id) || []) { linked.add(e.src); linked.add(e.dst); hot.add(e.key); }
    for (const n of all()) {
      const nid = n.dataset.id, key = n.dataset.key;
      if (nid) n.classList.toggle("dim", !linked.has(nid));
      if (key) {
        const on = hot.has(key);
        n.classList.toggle("dim", !on && n.classList.contains("g-edge"));
        n.classList.toggle("hot", on && n.classList.contains("g-edge"));
        n.classList.toggle("show", on && n.classList.contains("g-edge-label"));
      }
    }
  };
  const clear = () => {
    for (const n of all()) n.classList.remove("dim", "hot", "show");
    const sel = svg.querySelector(".g-node.sel");
    if (sel) focus(sel.dataset.id);
  };
  for (const g of svg.querySelectorAll(".g-node")) {
    g.addEventListener("mouseenter", () => focus(g.dataset.id));
    g.addEventListener("mouseleave", clear);
    g.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const was = g.classList.contains("sel");
      svg.querySelectorAll(".g-node.sel").forEach((n) => n.classList.remove("sel"));
      if (!was) { g.classList.add("sel"); focus(g.dataset.id); onSelect(nodes.get(g.dataset.id)); }
      else { clear(); onSelect(null); }
    });
  }
  svg.onclick = () => {
    svg.querySelectorAll(".g-node.sel").forEach((n) => n.classList.remove("sel"));
    clear();
    onSelect(null);
  };
  return (id) => {
    const g = id && [...svg.querySelectorAll(".g-node")].find((n) => n.dataset.id === id);
    if (!g) return false;
    g.classList.add("sel");
    focus(id);
    onSelect(nodes.get(id));
    return true;
  };
}

// -- pipeline ---------------------------------------------------------------

export function drawPipeline(svg, data, onSelect) {
  svg.textContent = "";
  defs(svg);
  const cols = data.columns.length;
  const rows = Math.max(...data.nodes.map((n) => n.row)) + 1;
  const { W, H } = size(svg);
  const M = 12, top = 44, bottom = 12;
  const colW = (W - 2 * M) / cols;
  const nodeW = Math.min(210, colW - Math.max(16, colW * 0.14));
  const nodeH = Math.max(52, Math.min(60, (H - top - bottom) / rows - 16));
  // On a tall, narrow screen the rows would drift apart; cap the spacing and
  // centre what is left.
  const rowH = rows > 1 ? Math.min((H - top - bottom - nodeH) / (rows - 1), nodeH + 44) : 0;
  const slack = Math.max(0, (H - top - bottom - nodeH - rowH * (rows - 1)) / 2);
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

  const pos = new Map();
  for (const n of data.nodes) {
    const x = M + n.col * colW + (colW - nodeW) / 2;
    const y = top + slack + n.row * rowH;
    pos.set(n.id, { x, y, w: nodeW, h: nodeH, n });
  }

  const gCols = el("g", {}, svg);
  data.columns.forEach((c, i) => {
    const x = M + i * colW + (colW - nodeW) / 2;
    text(gCols, x, 22, `${String(i + 1).padStart(2, "0")} ${c}`, "g-col-title", nodeW);
    el("line", { x1: x, y1: 30, x2: x + nodeW, y2: 30, stroke: "currentColor", class: "g-rule", opacity: 0.18 }, gCols);
    if (i) el("line", { x1: M + i * colW, y1: 38, x2: M + i * colW, y2: H - 8, stroke: "currentColor", opacity: 0.06, "stroke-dasharray": "2 4" }, gCols);
  });

  const occupied = new Set(data.nodes.map((n) => `${n.col}:${n.row}`));
  const gEdges = el("g", {}, svg);
  const edges = [];
  // Square routing through the gap between two columns, one lane per link,
  // so links that share a gap run side by side instead of on top of each other.
  const gapLanes = new Map();
  for (const e of data.edges) {
    const a = pos.get(e.src), b = pos.get(e.dst);
    if (!a || !b || b.n.col - a.n.col !== 1 || a.n.row === b.n.row) continue;
    const k = a.n.col;
    if (!gapLanes.has(k)) gapLanes.set(k, []);
    gapLanes.get(k).push(`${e.src}>${e.dst}`);
  }
  const laneX = (col, key) => {
    const list = gapLanes.get(col) || [key];
    const i = list.indexOf(key), n = list.length;
    const gap = colW - nodeW, step = Math.min(6, (gap - 12) / Math.max(1, n - 1));
    return M + (col + 1) * colW + (i - (n - 1) / 2) * step;
  };
  for (const e of data.edges) {
    const a = pos.get(e.src), b = pos.get(e.dst);
    if (!a || !b) continue;
    const key = `${e.src}>${e.dst}`;
    const p1 = [a.x + a.w, a.y + a.h / 2], p2 = [b.x, b.y + b.h / 2];
    let d;
    const span = b.n.col - a.n.col;
    if (span === 1) {
      if (a.n.row === b.n.row) d = `M ${p1[0]} ${p1[1]} L ${p2[0]} ${p2[1]}`;
      else {
        const gx = laneX(a.n.col, key);
        d = rounded([p1, [gx, p1[1]], [gx, p2[1]], p2], 6);
      }
    } else if (span === 0) {
      const down = b.n.row > a.n.row;
      const q1 = [a.x + a.w / 2, down ? a.y + a.h : a.y], q2 = [b.x + b.w / 2, down ? b.y : b.y + b.h];
      d = `M ${q1[0]} ${q1[1]} L ${q2[0]} ${q2[1]}`;
    } else {
      let clear = a.n.row === b.n.row;
      for (let c = a.n.col + 1; clear && c < b.n.col; c++) if (occupied.has(`${c}:${a.n.row}`)) clear = false;
      if (clear) {
        d = `M ${p1[0]} ${p1[1]} L ${p2[0]} ${p2[1]}`;
      } else {
        // Over the nodes in between, along the gap above the higher row.
        const lane = top + slack + Math.min(a.n.row, b.n.row) * rowH - (rowH - nodeH) / 2 - (Math.min(a.n.row, b.n.row) === 0 ? 2 : 0);
        const gx1 = M + (a.n.col + 1) * colW - (colW - nodeW) / 4;
        const gx2 = M + b.n.col * colW + (colW - nodeW) / 4;
        d = rounded([p1, [gx1, p1[1]], [gx1, lane], [gx2, lane], [gx2, p2[1]], p2], 7);
      }
    }
    const active = (a.n.active !== false) && (b.n.active !== false);
    el("path", { d, class: `g-edge p ${active ? "flow" : ""}`, "data-key": key }, gEdges);
    edges.push({ ...e, key });
  }

  const gNodes = el("g", {}, svg);
  for (const { x, y, w, h, n } of pos.values()) {
    const cls = ["g-node", n.active ? "active" : "", n.active === false ? "inactive" : ""].join(" ");
    const g = el("g", { class: cls, "data-id": n.id, transform: `translate(${x},${y})` }, gNodes);
    el("rect", { class: "box", width: w, height: h }, g);
    if (n.active) el("rect", { x: 0, y: 0, width: 3, height: h, fill: "currentColor", class: "bar" }, g).style.fill = "var(--mid)";
    text(g, 10, 19, n.label, "label", w - 26);
    wrap(g, 10, 34, n.sub, "sub", w - 16, 11);
    if (n.status) el("circle", { class: `st ${n.status}`, cx: w - 9, cy: 9, r: 3 }, g);
    const tip = el("title", {}, g);
    tip.textContent = `${n.label} — ${n.sub}`;
  }

  const nodes = new Map(data.nodes.map((n) => [n.id, n]));
  return wireHover(svg, nodes, edges, onSelect);
}

// -- devices ----------------------------------------------------------------

export function drawDevices(svg, data, onSelect) {
  svg.textContent = "";
  defs(svg);
  const { W, H } = size(svg);
  const M = 8, G = Math.max(18, W * 0.028);
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

  const byRoom = new Map();
  for (const n of data.nodes) {
    if (!byRoom.has(n.room)) byRoom.set(n.room, []);
    byRoom.get(n.room).push(n);
  }
  const rooms = [...byRoom.keys()].filter((r) => r !== "server" && r !== "remote");
  const kitchenFirst = rooms.includes("kitchen") ? "kitchen" : rooms[0];
  const right = rooms.filter((r) => r !== kitchenFirst);

  const zones = [];
  const side = (W - 2 * M - 2 * G) * 0.3, mid = W - 2 * M - 2 * G - 2 * side;
  const L = { x: M, w: side }, C = { x: M + side + G, w: mid }, R = { x: M + side + G + mid + G, w: side };
  const cardH = Math.max(42, Math.min(54, H / 9));
  const remoteN = (byRoom.get("remote") || []).length;
  const remoteStack = remoteN > 1 && (mid - 16 * (remoteN + 1)) / remoteN < 160;
  const remoteH = remoteStack ? 30 + remoteN * (cardH + 8) + 4 : Math.max(86, Math.min(110, H * 0.26));
  if (kitchenFirst) zones.push({ room: kitchenFirst, x: L.x, y: M, w: L.w, h: H - 2 * M });
  zones.push({ room: "server", x: C.x, y: M, w: C.w, h: H - 2 * M - remoteH - 12 });
  zones.push({ room: "remote", x: C.x, y: H - M - remoteH, w: C.w, h: remoteH });
  if (right.length) {
    const need = right.map((r) => 34 + byRoom.get(r).length * 56);
    const total = need.reduce((a, b) => a + b, 0);
    const avail = H - 2 * M - (right.length - 1) * 12;
    let y = M;
    right.forEach((r, i) => {
      const h = Math.max(need[i], (need[i] / total) * avail);
      const hh = i === right.length - 1 ? H - M - y : Math.min(h, avail);
      zones.push({ room: r, x: R.x, y, w: R.w, h: hh });
      y += hh + 12;
    });
  }

  const gZones = el("g", {}, svg);
  for (const z of zones) {
    const g = el("g", { class: `g-zone ${z.room === "server" ? "server" : ""}` }, gZones);
    el("rect", { x: z.x, y: z.y, width: z.w, height: z.h }, g);
    const count = (byRoom.get(z.room) || []).length;
    const t = text(g, z.x + z.w - 12, z.y + 19, `${count} node${count === 1 ? "" : "s"}`, "zone-sub");
    t.setAttribute("text-anchor", "end");
    text(g, z.x + 12, z.y + 19, data.rooms[z.room] || z.room, "zone-title", z.w - 80);
  }

  const pos = new Map();
  for (const z of zones) {
    const list = byRoom.get(z.room) || [];
    if (z.room === "server") {
      const core = list.find((n) => n.kind === "core");
      const hubs = list.filter((n) => n.kind !== "core");
      const coreW = Math.min(250, z.w - 40), coreH = cardH + 10;
      if (core) pos.set(core.id, { x: z.x + (z.w - coreW) / 2, y: z.y + 34, w: coreW, h: coreH, n: core });
      const order = ["ha", "ma", "frigate", "hermes"];
      hubs.sort((a, b) => (order.indexOf(a.id) + 99) % 99 - (order.indexOf(b.id) + 99) % 99);
      const hubTop = z.y + 34 + coreH + 30;
      const hubRows = Math.ceil(hubs.length / 2);
      const hubStep = hubRows > 1 ? Math.min(cardH + 40, (z.y + z.h - 12 - cardH - hubTop) / (hubRows - 1)) : 0;
      const hubW = (z.w - 16 * 3) / 2;
      hubs.forEach((n, i) => {
        const col = i % 2, row = Math.floor(i / 2);
        pos.set(n.id, { x: z.x + 16 + col * (hubW + 16), y: hubTop + row * hubStep, w: hubW, h: cardH, n });
      });
    } else if (z.room === "remote" && remoteStack) {
      list.forEach((n, i) => pos.set(n.id, { x: z.x + 16, y: z.y + 30 + i * (cardH + 8), w: z.w - 32, h: cardH, n }));
    } else if (z.room === "remote") {
      const w = (z.w - 16 * (list.length + 1)) / Math.max(1, list.length);
      const y = z.y + 30 + Math.max(0, (z.h - 30 - cardH - 8) / 2);
      list.forEach((n, i) => pos.set(n.id, { x: z.x + 16 + i * (w + 16), y, w, h: cardH, n }));
    } else {
      const order = { station: 0, sensor: 1, actuator: 2 };
      list.sort((a, b) => (order[a.kind] ?? 3) - (order[b.kind] ?? 3));
      const avail = z.h - 34 - 10;
      const step = Math.min(cardH + 26, Math.max(cardH + 6, avail / Math.max(1, list.length)));
      const h = Math.min(cardH, step - 6);
      const startY = z.y + 32 + Math.max(0, (avail - step * list.length) / 2);
      list.forEach((n, i) => pos.set(n.id, { x: z.x + 12, y: startY + i * step, w: z.w - 24, h, n }));
    }
  }

  const anchor = (r, other) => {
    const cx = r.x + r.w / 2, cy = r.y + r.h / 2;
    if (other[0] < r.x - 6) return { p: [r.x, cy], n: [-1, 0] };
    if (other[0] > r.x + r.w + 6) return { p: [r.x + r.w, cy], n: [1, 0] };
    if (other[1] > cy) return { p: [cx, r.y + r.h], n: [0, 1] };
    return { p: [cx, r.y], n: [0, -1] };
  };

  const gEdges = el("g", {}, svg);
  const gLabels = el("g", {}, svg);
  const edges = [];
  data.edges.forEach((e, i) => {
    const a = pos.get(e.src), b = pos.get(e.dst);
    if (!a || !b) return;
    const ca = [a.x + a.w / 2, a.y + a.h / 2], cb = [b.x + b.w / 2, b.y + b.h / 2];
    const A = anchor(a, cb), B = anchor(b, ca);
    const { d, mid } = bezier(A.p, A.n, B.p, B.n);
    const key = `e${i}`;
    el("path", { d, class: `g-edge flow ${e.dir}`, "data-key": key }, gEdges);
    const t = text(gLabels, mid[0], mid[1] + 3, e.label, "g-edge-label");
    t.setAttribute("text-anchor", "middle");
    t.dataset.key = key;
    edges.push({ ...e, key });
  });

  const gNodes = el("g", {}, svg);
  for (const { x, y, w, h, n } of pos.values()) {
    const g = el("g", { class: `g-node k-${n.kind}`, "data-id": n.id, transform: `translate(${x},${y})` }, gNodes);
    el("rect", { class: "box", width: w, height: h }, g);
    const io = n.io.includes("in") && n.io.includes("out") ? "both" : n.io[0];
    if (io) {
      const bar = el("rect", { x: 0, y: 0, width: 3, height: h }, g);
      bar.style.fill = io === "in" ? "var(--mid)" : io === "out" ? "var(--out)" : "var(--duplex)";
    }
    if (n.kind === "core") {
      el("circle", { cx: 26, cy: h / 2, r: 13, fill: "none", stroke: "currentColor" }, g).style.stroke = "var(--mid)";
      el("circle", { cx: 26, cy: h / 2, r: 4 }, g).style.fill = "var(--mid)";
      const l = el("text", { x: 50, y: h / 2 - 3, class: "label" }, g);
      l.textContent = "IRIS CORE";
      l.style.fontFamily = "var(--f-pixel)";
      l.style.fontSize = "18px";
      l.style.letterSpacing = ".08em";
      text(g, 50, h / 2 + 14, n.sub, "sub", w - 60);
    } else {
      const tags = io === "both" ? ["IN", "OUT"] : io ? [io.toUpperCase()] : [];
      const tagsW = tags.reduce((a, t) => a + t.length * 6 + 12, 0);
      const ly = h / 2 - 3, sy = h / 2 + 13;
      text(g, 12, ly, n.label, "label", w - 12 - tagsW - 16);
      const capLine = n.kind === "sensor" && n.caps?.length ? n.caps.join(" · ") : n.sub;
      text(g, 12, sy, capLine, "sub", w - 22);
      let tx = w - 14;
      for (const tag of tags.reverse()) {
        const tw = tag.length * 6 + 8;
        tx -= tw;
        const tg = el("g", { transform: `translate(${tx},${ly - 10})` }, g);
        const r = el("rect", { width: tw, height: 13, fill: "none" }, tg);
        r.style.stroke = tag === "IN" ? "color-mix(in srgb, var(--mid) 50%, transparent)" : "color-mix(in srgb, var(--out) 60%, transparent)";
        const t = text(tg, tw / 2, 9.5, tag, "tag");
        t.setAttribute("text-anchor", "middle");
        t.style.fill = tag === "IN" ? "var(--mid)" : "var(--out)";
        tx -= 4;
      }
    }
    el("circle", { class: `st ${n.status}`, cx: w - 8, cy: 8, r: 3 }, g);
    const tip = el("title", {}, g);
    tip.textContent = `${n.label} — ${n.sub}`;
  }

  const nodes = new Map(data.nodes.map((n) => [n.id, n]));
  return wireHover(svg, nodes, edges, onSelect);
}
