const $ = id => document.getElementById(id);
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
let job = location.hash.slice(1), files = [], shown = "", timer;

async function api(path, options) {
  let r;
  try { r = await fetch("/api/orders" + path, options); }
  catch { throw new Error("No connection. Check your internet and try again."); }
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw Object.assign(new Error(typeof d.detail === "string" ? d.detail : "Something went wrong. Please try again."), { status: r.status });
  return d;
}
const post = (path, body = {}) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
const say = m => { $("alert").textContent = m || ""; $("alert").hidden = !m; if (m) $("alert").scrollIntoView({ block: "center" }); };

function view(name, step) {
  for (const s of ["order", "wait", "need", "check", "result"]) $(s).hidden = s !== name;
  [...$("steps").children].forEach((li, i) => i === step ? li.setAttribute("aria-current", "step") : li.removeAttribute("aria-current"));
}

// ---- order form ----
function addFiles(list) {
  say();
  for (const f of list) {
    if (files.length >= 10) { say("Only the first 10 photos were added."); break; }
    if (f.size > 15e6) { say(`${f.name} is larger than 15 MB.`); continue; }
    files.push(f);
  }
  thumbs();
}
function thumbs() {
  $("thumbs").replaceChildren(...files.map((f, i) => {
    const url = URL.createObjectURL(f), img = el("img", { src: url, alt: f.name });
    img.onload = () => URL.revokeObjectURL(url);
    img.onerror = () => img.replaceWith(el("span", { textContent: "Photo " + (i + 1) }));  // HEIC outside Safari
    return el("li", {}, img, el("button", { type: "button", textContent: "×", ariaLabel: `Remove ${f.name}`, onclick: () => { files.splice(i, 1); thumbs(); } }));
  }));
}
$("photos").onchange = e => { addFiles(e.target.files); e.target.value = ""; };
for (const t of ["dragover", "dragleave", "drop"]) $("drop").addEventListener(t, e => {
  e.preventDefault(); $("drop").classList.toggle("over", t === "dragover");
  if (t === "drop") addFiles(e.dataTransfer.files);
});
// the drawings show the visitor's own numbers, and play again when they come into view or into use
const inches = () => $("unit").value === "in";
const tags = () => {
  const [around, across, unit] = inches() ? ["7", "2.2", "in"] : ["17.7", "56", "mm"];  // the average the server uses when nothing is typed in
  $("circ").placeholder = around; $("flat").placeholder = across; $("flat-unit").textContent = unit;
  $("circ-tag").textContent = `${$("circ").value.trim().slice(0, 6) || around} ${$("unit").value}`;
  $("flat-tag").textContent = `${$("flat").value.trim().slice(0, 6) || across} ${unit}`;
};
$("circ").oninput = $("flat").oninput = tags;
$("unit").onchange = () => {  // numbers already typed in keep their size
  for (const [box, k, digits] of [[$("circ"), 2.54, 1], [$("flat"), 25.4, 0]]) {
    const v = box.value.trim().replace(",", "."), part = v.match(/^(?:(\d+)[ -]+)?(\d+)\/(\d+)$/);  // 7 1/4
    const x = part ? +(part[1] || 0) + part[2] / part[3] : Number(v);
    if (x && isFinite(x)) box.value = +(inches() ? x / k : x * k).toFixed(inches() ? 2 : digits);
  }
  tags();
};
tags();
const replay = card => card.getAnimations({ subtree: true }).forEach(a => { a.currentTime = 0; a.play(); });
const seen = new IntersectionObserver(list => list.forEach(e => e.isIntersecting && replay(e.target)), { threshold: .5 });
for (const card of document.querySelectorAll(".size")) {
  seen.observe(card);
  card.addEventListener("pointerenter", () => replay(card));
  card.addEventListener("focusin", e => card.contains(e.relatedTarget) || replay(card));
}
$("form").onsubmit = async e => {
  e.preventDefault();
  if (!$("watch").value.trim()) { say("Tell us which watch."); return $("watch").focus(); }
  const d = new FormData($("form"));
  files.forEach(f => d.append("photos", f, f.name));
  [...$("own").files].slice(0, 5).forEach(f => d.append("watch_photos", f, f.name));
  say(); $("send").disabled = true; $("send").textContent = "Uploading…";
  try {
    job = (await api("", { method: "POST", body: d })).id;
    history.pushState(null, "", "#" + job);
    poll();
  } catch (x) { say(x.message); }
  $("send").disabled = false; $("send").textContent = "Continue to preview";
};

// ---- following the order ----
async function poll() {
  clearTimeout(timer);
  const id = job;
  if (!id) return;
  try {
    const s = await api("/" + id);
    if (id !== job) return;
    show(s);
    if (!["done", "failed"].includes(s.stage)) timer = setTimeout(poll, s.stage === "design" || (s.stage === "preview" && s.design_ready === s.design) ? 60000 : 1200);
  } catch (x) {
    if (x.status === 404) { say(x.message); job = ""; history.replaceState(null, "", "/"); view("order", 0); }
    else timer = setTimeout(poll, 4000);
  }
}
function waiting(title, text, value, max, step) {
  view("wait", step);
  $("wait-title").textContent = title; $("wait-text").textContent = text;
  value == null ? $("bar").removeAttribute("value") : ($("bar").value = value);
  $("bar").max = max || 10;
}
function show(s) {
  if (s.spec && s.fit) panel(s);
  more(s);
  if (s.stage === "analysing") waiting(s.spec ? `Found the ${s.spec.brand || ""} ${s.spec.reference || s.spec.model || "watch"}` : "Looking up the watch",
    (s.sample ? `Reading the specs and scaling an example wrist to ${s.average ? "an average" : "your"} size.` : "Reading the specs and measuring your photos.") + " This can take a minute for a watch I haven't seen before.", null, 10, 1);
  else if (s.stage === "design") { $("need-text").textContent = `${s.need || ""} Send a link or a picture of the watch and I'll carry on from there. ${s.sample ? s.average ? "" : "Your wrist size is kept." : "Your wrist photos are kept."}`; view("need", 1); }
  else if (s.stage === "preview") {
    const key = `${job}/${s.design}`;
    if (shown !== key) { shown = key; previews(s); } else redraw(s);
    design(s); view("check", 1);
  }
  else if (s.stage === "queued") waiting("Next in line", "Another order is rendering. Yours starts right after.", null, 10, 2);
  else if (s.stage === "rendering") {
    waiting(`Rendering, ${s.images.length} of 10`, "Each photo takes about 6 seconds.", s.images.length, 10, 2);
    if (s.images.length) { gallery(s); $("result").hidden = false; $("wait").hidden = false; }
  } else if (s.stage === "done") { gallery(s); view("result", 3); }
  else { say(s.error); view("order", 0); $("panel").hidden = true; document.querySelector("main").classList.remove("split"); job = ""; history.replaceState(null, "", "/"); }
}

// ---- what the watch looks like ----
function design(s) {
  const img = $("design-img"), p = s.spec, ready = s.design_ready === s.design, src = `/api/orders/${job}/design.png?v=${s.design}`;
  $("design-name").textContent = [p.brand, p.model, p.reference].filter(Boolean).join(" ");
  $("design-notes").replaceChildren(...(s.notes || []).map(t => el("li", { textContent: t })));
  $("design-wait").hidden = ready; img.hidden = !ready;
  if (ready && img.getAttribute("src") !== src) { img.src = src; img.alt = `3D model of the ${$("design-name").textContent}, seen from the front`; }
}
function more(s) {
  const f = $("more"), home = { design: "need", preview: "look-side", done: "result" }[s.stage];
  f.hidden = !home || !s.can_change;
  if (!home) return;
  if (f.parentElement !== $(home)) $(home).append(f);
  $("more-title").textContent = s.stage === "design" ? "Show me the watch" : "Something not right? Show me the watch";
}
$("more").onsubmit = async e => {
  e.preventDefault();
  const d = new FormData(), btn = $("more-send"), pics = [...$("more-files").files].slice(0, 5);
  d.append("text", $("more-text").value.trim());
  pics.forEach(f => d.append("watch_photos", f, f.name));
  if (!d.get("text") && !pics.length) return say("Add a link, a picture or some details first.");
  if (pics.some(f => f.size > 15e6)) return say("One of the pictures is larger than 15 MB.");
  say(); btn.disabled = true; btn.textContent = "Sending…";
  try { await api(`/${job}/design`, { method: "POST", body: d }); $("more").reset(); poll(); }
  catch (x) { say(x.message); }
  btn.disabled = false; btn.textContent = "Update the watch";
};

// ---- previews ----
let redraw = () => {};  // loads the previews again, once the drawn watch is ready to replace the plain disc
const MOVES = [  // name, from, to, ends
  ["Along the arm", -70, 40, "Elbow", "Hand"], ["Around the wrist", -45, 45, "Thumb side", "Little finger side"], ["Rotate", -25, 25, "Clockwise", "Counter-clockwise"]];
function previews(s) {
  const moves = {}, id = job, loads = [];
  let drawn = s.design_ready === s.design;
  $("go-title").textContent = s.sample ? s.average ? "See it on a wrist" : "See it at your size" : "See it on your wrist";
  $("disc-title").textContent = s.sample ? "Place the watch on the example wrist" : "Does the watch sit right on your wrist?";
  $("disc-text").textContent = (s.sample ? `You added no photos, so this is someone else's arm, scaled to ${s.average ? "an average man's wrist, 7 inches (17.7 cm) around" : "your measurements"}. ` : "")
    + "Drag the watch to move it, or use the sliders. Your pictures are rendered with the watch in this place.";
  const count = () => {
    const n = Object.keys(moves).length;
    $("go").disabled = !n;
    $("go-help").textContent = n ? `10 pictures ${s.sample ? "on the example wrist" : `from ${n} photo${n > 1 ? "s" : ""}`}, in about ${Math.max(10, n * 6 + 5)} seconds` : "Choose at least one photo first";
  };
  const card = i => {
    const p = s.photos[i], start = s.moves?.[i] || [0, 0, 0], name = s.sample ? "picture" : "photo";
    const url = ([tilt, shift, twist]) => `/api/orders/${id}/preview/${i}.jpg?tilt=${tilt}&shift=${shift}&twist=${twist}&v=${s.design}${drawn ? "d" : ""}`;
    const img = el("img", { src: url(start), alt: `Preview of the watch on ${name} ${i + 1}`, draggable: false }), body = el("div", { className: "body" });
    const stage = el("div", { className: "stage" }, img), box = el("article", { className: "shot" }, stage, body);
    if (!p.ok) {
      box.classList.add("off");
      body.append(el("p", { textContent: p.reason }));
      if (p.can_force) body.append(el("button", { type: "button", textContent: "Use anyway", onclick: async e => {
        e.target.disabled = true;
        try { s.photos[i] = await post(`/${id}/photos/${i}/use`); box.replaceWith(card(i)); count(); }
        catch (x) { say(x.message); e.target.disabled = false; }
      } }));
      return box;
    }
    let want = [...start];  // [around, along, rotate], as the server takes them
    moves[i] = want;
    // one request at a time, always ending on the latest position
    let busy = false, have = url(want);
    const load = () => {
      const next = url(want);
      if (busy || next === have) return;
      busy = true; have = next;
      const pic = new Image();
      pic.onload = pic.onerror = () => { if (pic.naturalWidth) img.src = pic.src; busy = false; load(); };
      pic.src = next;
    };
    loads.push(load);
    const order = [1, 0, 2];  // slider -> place in want
    const sliders = MOVES.map(([label, min, max, a, b], k) => {
      const flip = k === 2 ? -1 : 1;  // counter-clockwise is positive for the server; here right turns clockwise
      const input = el("input", { type: "range", min, max, step: 1, value: flip * want[order[k]], ariaLabel: `${label}, ${name} ${i + 1}`,
        oninput: () => set(order[k], flip * +input.value) });
      return { input, flip, row: el("div", { className: "tilt" }, el("span", { className: "name", textContent: label }), input,
        el("div", { className: "ends" }, el("span", { textContent: k === 2 ? b : a }), el("span", { textContent: k === 2 ? a : b }))) };
    });
    const grip = el("div", { className: "grip", title: "Drag the watch" });
    const place = () => {
      grip.style.left = 45 + want[1] / 1.5 + "%";
      grip.style.top = 50 - 18 * Math.sin((p.roll + want[0]) * Math.PI / 180) + "%";
      sliders.forEach(({ input, flip }, k) => { input.value = flip * want[order[k]]; });
      reset.disabled = !want.some(Boolean);
    };
    const set = (k, v) => {
      const [, min, max] = MOVES[order.indexOf(k)];
      want = want.map((x, n) => n === k ? Math.round(Math.min(max, Math.max(min, v))) : x);
      if (use.checked) moves[i] = want;
      place(); load();
    };
    const reset = el("button", { type: "button", className: "reset", textContent: "Reset", ariaLabel: `Put the watch back, ${name} ${i + 1}`, onclick: () => [0, 1, 2].forEach(k => set(k, 0)) });
    const use = el("input", { type: "checkbox", checked: true, onchange: () => {
      use.checked ? moves[i] = want : delete moves[i];
      sliders.forEach(x => { x.input.disabled = !use.checked; }); box.classList.toggle("off", !use.checked); count();
    } });
    let from = null;
    grip.onpointerdown = e => { if (!use.checked) return; e.preventDefault(); grip.setPointerCapture(e.pointerId); from = [e.clientX, e.clientY, ...want]; };
    grip.onpointermove = e => {
      if (!from) return;
      const mm = 150 / stage.clientWidth;  // the preview is 150 mm across
      set(1, from[3] + (e.clientX - from[0]) * mm); set(0, from[2] - (e.clientY - from[1]) * mm * 2.2);
    };
    grip.onpointerup = grip.onpointercancel = () => { from = null; };
    stage.append(grip);
    if (p.forced) body.append(el("p", { className: "help", textContent: "The angle is a guess for this photo, so check the watch." }));
    body.append(el("div", { className: "pick" }, el("label", {}, use, `Use ${name} ${i + 1}`), reset), ...sliders.map(x => x.row));
    place();
    return box;
  };
  $("previews").replaceChildren(...s.photos.map((_, i) => card(i)));
  count();
  redraw = now => { const ready = now.design_ready === now.design; if (ready !== drawn) { drawn = ready; loads.forEach(f => f()); } };
  $("go").onclick = async () => {
    $("go").disabled = true; say();
    try { await post(`/${id}/render`, { moves }); waiting("Starting the render", "", null, 10, 2); poll(); }
    catch (x) { say(x.message); $("go").disabled = false; }
  };
}

// ---- pictures ----
function gallery(s) {
  const g = $("gallery"), base = `/api/orders/${job}/images/`, v = "?v=" + (s.round || 0), key = job + v;
  if (g.dataset.job !== key) { g.replaceChildren(); g.dataset.job = key; }
  const have = new Set([...g.children].map(b => b.dataset.name));
  for (const n of s.images) if (!have.has(n)) {
    const alt = `Picture ${parseInt(n)}: the watch on ${s.sample ? "an example" : "your"} wrist`;
    const b = el("button", { type: "button", onclick: () => {
      const z = $("zoom"); z.querySelector("img").src = base + n + v; z.querySelector("img").alt = alt;
      z.querySelector("a").href = base + n + v + "&download=true"; z.showModal();
    } }, el("img", { src: base + n + v, alt }));
    b.dataset.name = n; g.append(b);
  }
  $("result-title").textContent = s.stage === "done" ? s.sample ? `${s.images.length} pictures on an example wrist, at ${s.average ? "average" : "your"} size` : `Your ${s.images.length} pictures` : "Ready so far";
  $("zip").hidden = s.stage !== "done"; $("zip").href = `/api/orders/${job}/images.zip`;
}
$("zoom").querySelector("button").onclick = () => $("zoom").close();
$("zoom").onclick = e => { if (e.target === $("zoom")) $("zoom").close(); };

// ---- spec, fit, chat ----
const rows = (dl, list) => dl.replaceChildren(...list.flatMap(([k, v]) => [el("dt", { textContent: k }), el("dd", { textContent: v })]));
function panel(s) {
  const p = s.spec, est = new Set(p.estimated_fields), mm = k => `${p[k]} mm${est.has(k) ? " (est.)" : ""}`;
  $("panel").hidden = false; document.querySelector("main").classList.add("split");
  $("fit-head").textContent = s.fit.headline;
  $("fit-points").replaceChildren(...s.fit.points.map(t => el("li", { textContent: t })));
  $("spec-head").textContent = [p.brand, p.reference || p.model].filter(Boolean).join(" ") || "Spec sheet";
  rows($("spec"), [["Model", p.model], ["Diameter", mm("case_diameter_mm")], ["Lug to lug", mm("lug_to_lug_mm")], ["Thickness", mm("thickness_mm")],
    ["Strap width", mm("lug_width_mm")], ["Case", [p.case_finish, p.case_color].filter(Boolean).join(" ")], ["Dial", p.dial_color], ["Hands", p.hands_color],
    ["Crystal", p.crystal], ["Strap", [p.strap?.color, p.strap?.type].filter(Boolean).join(" ")]].filter(r => r[1]));
  $("notes").replaceChildren(...(s.notes || []).map(t => el("li", { textContent: t })));
  const hosts = [...new Set((p.source_urls || []).map(u => { try { return new URL(u).hostname.replace(/^www\./, ""); } catch { return ""; } }))].filter(Boolean);
  $("sources").textContent = hosts.length ? "From " + hosts.join(", ") : "From the specs you pasted";
  rows($("times"), Object.entries(s.timings || {}).map(([k, v]) => [k, v.toFixed(1) + " s"]));
  if ($("log").childElementCount < s.chat.length) { $("log").replaceChildren(); s.chat.forEach(m => line(m.who, m.text)); }
}
const line = (who, text) => { const p = el("p", { className: who, textContent: text }); $("log").append(p); $("log").scrollTop = 1e6; return p; };
$("ask").onsubmit = async e => {
  e.preventDefault();
  const text = $("q").value.trim(), btn = $("ask").querySelector("button");
  if (!text || btn.disabled) return;
  $("q").value = ""; btn.disabled = true;
  line("visitor", text); const wait = line("assistant", "Thinking…");
  try { wait.textContent = (await post(`/${job}/chat`, { message: text })).reply; }
  catch (x) { wait.textContent = x.message; }
  btn.disabled = false;
};

addEventListener("popstate", () => location.reload());
view("order", 0);
if (job) poll();
