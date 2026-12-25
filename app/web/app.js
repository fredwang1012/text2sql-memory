// The knowledge editor's page. Everything shown comes from /api/state; every change posts to the server and
// draws the state it sends back. Text from the database, the model and the store is only ever set as text.
"use strict";

let state = null;
let view = { type: "table", name: null };
const edits = new Map(); // text typed into a description box and not saved yet, by "table" or "table.column"
let busy = false;
let chosen = null; // the question the person picked to answer next, when it is not the first in the queue

const $ = (id) => document.getElementById(id);

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (value === true) node.setAttribute(key, "");
    else if (value !== false && value != null) node.setAttribute(key, value);
  }
  for (const child of children.flat(Infinity)) {
    if (child != null && child !== false) node.append(child);
  }
  return node;
}

// Replace what a node holds; like el(), it takes nested lists and skips what is missing.
function fill(node, ...children) {
  node.replaceChildren(...children.flat(Infinity).filter((child) => child != null && child !== false));
}

function toast(message, isError = false) {
  const box = $("toast");
  box.textContent = message;
  box.className = isError ? "toast error" : "toast";
  box.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { box.hidden = true; }, isError ? 9000 : 3000);
}

async function request(path, body) {
  const options = body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  };
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("The editor is not running any more. Start it again and reload this page.");
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `The editor answered ${response.status}.`);
  return data;
}

// Post a change and draw the new state. Returns the server's result, or null when it failed (a toast says why).
async function change(path, body) {
  try {
    const data = await request(path, body);
    state = data.state;
    render();
    return data.result === undefined || data.result === null ? true : data.result;
  } catch (error) {
    toast(error.message, true);
    return null;
  }
}

function currentQuestion() {
  return state.questions.find((q) => q.id === chosen) || state.questions[0];
}

function currentTable() {
  return state.tables.find((t) => t.name === view.name) || state.tables[0];
}

// ---- header ----

function renderHeader() {
  const c = state.counts;
  $("source").textContent = `${state.db_id} (${state.db_file}) · descriptions written by ${state.describer}`;
  const share = (n) => (c.columns ? `${(100 * n) / c.columns}%` : "0%");
  fill($("progress"), 
    el("div", { class: "bar", role: "img", "aria-label": `${c.reviewed} of ${c.columns} columns reviewed` },
      el("span", { class: "done", style: `width:${share(c.reviewed)}` }),
      el("span", { class: "drafted", style: `width:${share(c.described - c.reviewed)}` })),
    el("p", { class: "muted", text: `${c.reviewed} of ${c.columns} columns reviewed, ${c.described - c.reviewed} still drafts, `
      + `${c.columns - c.described} not described, ${c.questions} ${c.questions === 1 ? "question" : "questions"} open` }),
  );
  const only = $("reviewed-only").checked ? "1" : "0";
  $("export-sql").href = `/api/export/schema.sql?reviewed=${only}`;
  $("export-yaml").href = `/api/export/knowledge.yaml?reviewed=${only}`;
  $("draft-all").disabled = busy;
}

// ---- navigation ----

function renderNav() {
  const buttons = state.tables.map((t) => {
    const done = t.columns.filter((c) => c.item && c.item.status !== "draft").length;
    const asking = t.columns.some((c) => c.question);
    return el("button", {
      type: "button", "aria-current": view.type === "table" && currentTable().name === t.name ? "true" : "false",
      onclick: () => { view = { type: "table", name: t.name }; render(); },
    }, el("span", { class: "mono", text: t.name }),
    el("span", { class: "count" }, asking ? el("span", { class: "dot", title: "The chatbot has a question here" }) : null,
      `${done}/${t.columns.length}`));
  });
  fill($("nav"), buttons, el("hr"), el("button", {
    type: "button", "aria-current": view.type === "rules" ? "true" : "false",
    onclick: () => { view = { type: "rules" }; render(); },
  }, el("span", { text: "Other rules" }), el("span", { class: "count", text: String(state.rules.length) })));
}

// ---- one table ----

function valuesLine(c) {
  const parts = [`${c.distinct} distinct`];
  if (c.nulls) parts.push(`${c.nulls} empty`);
  if (c.top.length && c.top.every(([, n]) => n === 1)) {
    parts.push(`for example ${c.top.map(([v]) => v).join(", ")}`);
  } else if (c.top.length) {
    parts.push((c.all_values_shown ? "values: " : "most common: ") + c.top.map(([v, n]) => `${v} (${n})`).join(", "));
  }
  if (!c.all_values_shown && c.low !== null) parts.push(`from ${c.low} to ${c.high}`);
  return parts.join(" · ");
}

function statusButtons(item) {
  if (!item) return [];
  const buttons = [];
  if (item.status === "draft") {
    buttons.push(el("button", { type: "button", text: "Approve",
      onclick: () => change("/api/status", { id: item.id, status: "reviewed" }) }));
  }
  if (item.status !== "certified") {
    buttons.push(el("button", { type: "button", text: "Certify",
      onclick: () => change("/api/status", { id: item.id, status: "certified" }) }));
  }
  buttons.push(el("button", { type: "button", class: "link", text: `History (v${item.version})`,
    onclick: () => showHistory(item.id) }));
  buttons.push(el("button", { type: "button", class: "link danger", text: "Remove",
    onclick: () => confirmBox(`Remove "${item.title}"?`, "Its history is kept, and it can be drafted or written again.",
      "Remove", () => change("/api/reject", { id: item.id })) }));
  return buttons;
}

function descriptionBox(key, item, label, save) {
  const box = el("textarea", { rows: "2", "aria-label": label, placeholder: "Not described yet. Write what it means, or draft it." });
  box.value = edits.has(key) ? edits.get(key) : (item ? item.body : "");
  const button = el("button", { type: "button", class: "primary", text: "Save", onclick: async () => {
    if (await save(box.value)) { edits.delete(key); toast("Saved and marked reviewed."); render(); }
  } });
  const sync = () => {
    const changed = box.value.trim() !== (item ? item.body : "");
    if (changed) edits.set(key, box.value); else edits.delete(key);
    button.disabled = !changed || !box.value.trim();
  };
  box.addEventListener("input", sync);
  sync();
  return [box, button];
}

function columnCard(table, c) {
  const key = `${table.name}.${c.name}`;
  const [box, save] = descriptionBox(key, c.item, `What ${key} means`,
    (body) => change("/api/describe", { table: table.name, column: c.name, body }));
  const status = c.item ? c.item.status : "none";
  return el("section", { class: c.question ? "card asking" : "card", id: `col-${c.name}` },
    el("div", { class: "card-head" },
      el("h3", { text: c.name }),
      el("span", { class: "tag", text: c.type || "no type" }),
      c.pk ? el("span", { class: "tag", text: "primary key" }) : null,
      c.ref ? el("span", { class: "tag", text: `→ ${c.ref}` }) : null,
      el("span", { class: `pill ${status}`, text: c.item ? status : "not described" })),
    el("p", { class: "muted values", text: valuesLine(c) }),
    box,
    el("div", { class: "row" }, save, statusButtons(c.item),
      c.question ? null : el("button", { type: "button", class: "link", text: "Tell the chatbot about it",
        onclick: async () => { if (await change("/api/chat/ask", { table: table.name, column: c.name })) $("chat-text").focus(); } }),
      c.item ? el("span", { class: "muted", text: `from ${c.item.provenance.replaceAll("+", " + ")}` }) : null),
    c.question ? el("div", { class: "ask" },
      el("span", { text: `The chatbot asks: ${c.question.text}` }),
      el("button", { type: "button", text: "Answer", onclick: () => {
        chosen = c.question.id;
        renderChat();
        $("chat-text").focus();
      } })) : null,
    c.related.length ? el("div", { class: "related" }, el("span", { class: "muted", text: "Rules that mention it:" }),
      c.related.map((r) => el("button", { type: "button", class: "chip", text: r.title, title: `${r.kind}, ${r.status}`,
        onclick: () => editRule(state.rules.find((rule) => rule.id === r.id)) }))) : null,
  );
}

function renderTable() {
  const table = currentTable();
  if (!table) {
    fill($("main"), el("div", { class: "empty", text: "This database has no tables." }));
    return;
  }
  const [box, save] = descriptionBox(table.name, table.item, `What the table ${table.name} holds`,
    (body) => change("/api/describe", { table: table.name, column: null, body }));
  const described = table.columns.filter((c) => c.item).length;
  fill($("main"), 
    el("div", { class: "table-head" },
      el("h2", { class: "mono", text: table.name }),
      el("span", { class: "muted", text: `${table.row_count} rows${table.sampled ? ", values from the first 50,000" : ""}` }),
      el("button", { type: "button", disabled: busy, text: described ? "Draft what is missing" : "Draft this table",
        onclick: () => draftTables([table.name], false) }),
      described ? el("button", { type: "button", class: "link", disabled: busy, text: "Redo untouched drafts",
        onclick: () => draftTables([table.name], true) }) : null),
    el("section", { class: "card" },
      el("div", { class: "card-head" }, el("h3", { text: "The table" }),
        el("span", { class: `pill ${table.item ? table.item.status : "none"}`, text: table.item ? table.item.status : "not described" })),
      box, el("div", { class: "row" }, save, statusButtons(table.item))),
    table.columns.map((c) => columnCard(table, c)),
  );
}

// ---- other rules ----

function ruleCard(rule) {
  return el("section", { class: "card" },
    el("div", { class: "card-head" },
      el("h3", { text: rule.title }), el("span", { class: "tag", text: rule.kind }),
      el("span", { class: `pill ${rule.status}`, text: rule.status })),
    el("p", { class: "rule-body", text: rule.body }),
    rule.sql ? el("pre", { class: "sql", text: rule.sql }) : null,
    rule.terms.length ? el("p", { class: "muted", text: `Terms: ${rule.terms.join(", ")}` }) : null,
    el("div", { class: "row" },
      el("button", { type: "button", text: "Edit", onclick: () => editRule(rule) }), statusButtons(rule),
      el("span", { class: "muted", text: `${rule.id} · from ${rule.provenance.replaceAll("+", " + ")} · used ${rule.uses} times` })));
}

function renderRules() {
  fill($("main"), 
    el("div", { class: "table-head" },
      el("h2", { text: "Other rules" }),
      el("span", { class: "muted", text: "Metrics, join paths, conventions, examples and value hints in the same store." }),
      el("button", { type: "button", class: "primary", text: "Add a rule", onclick: () => editRule(null) })),
    state.rules.length ? state.rules.map(ruleCard)
      : el("div", { class: "empty", text: "No rules yet. Add one, or import a knowledge file with `python -m app.cli seed`." }),
  );
}

function editRule(rule) {
  if (rule === undefined) return;
  const field = (label, control) => [el("label", { text: label }), control];
  const kind = el("select", {}, state.kinds.map((k) => el("option", { value: k, text: k, selected: (rule ? rule.kind : "convention") === k })));
  const title = el("input", { type: "text", value: rule ? rule.title : "" });
  const terms = el("input", { type: "text", value: rule ? rule.terms.join(", ") : "" });
  const body = el("textarea", { rows: "5" });
  body.value = rule ? rule.body : "";
  const sql = el("textarea", { rows: "4", class: "mono" });
  sql.value = rule && rule.sql ? rule.sql : "";
  const form = el("form", { method: "dialog", onsubmit: async (event) => {
    event.preventDefault();
    const sent = { kind: kind.value, title: title.value, body: body.value, sql: sql.value,
      terms: terms.value.split(",").map((t) => t.trim()).filter(Boolean) };
    if (rule) sent.id = rule.id;
    if (await change("/api/rule", sent)) { $("dialog").close(); toast("Saved."); }
  } },
  el("h2", { text: rule ? `Edit ${rule.id}` : "Add a rule" }),
  field("Kind", kind), field("Title", title),
  field("Terms a question would use, separated by commas", terms),
  field("What the model should know", body), field("SQL (for a metric or an example)", sql),
  el("div", { class: "row" }, el("button", { type: "submit", class: "primary", text: "Save" }),
    el("button", { type: "button", text: "Cancel", onclick: () => $("dialog").close() })));
  openDialog(form);
}

// ---- dialogs ----

function openDialog(...content) {
  const dialog = $("dialog");
  fill(dialog, content);
  if (!dialog.open) dialog.showModal();
}

function confirmBox(title, detail, action, run) {
  openDialog(el("h2", { text: title }), el("p", { text: detail }),
    el("div", { class: "row" },
      el("button", { type: "button", class: "primary", text: action, onclick: () => { $("dialog").close(); run(); } }),
      el("button", { type: "button", text: "Cancel", onclick: () => $("dialog").close() })));
}

async function showHistory(id) {
  try {
    const data = await request(`/api/history?id=${encodeURIComponent(id)}`);
    openDialog(el("h2", { text: `History of ${id}` }),
      data.versions.slice().reverse().map((v) => el("div", { class: "version" },
        el("p", { class: "muted", text: `Version ${v.version} · ${v.status} · from ${v.provenance.replaceAll("+", " + ")} · ${v.updated.replace("T", " ").slice(0, 16)} UTC` }),
        el("p", { class: "rule-body", text: v.body }))),
      el("div", { class: "row" }, el("button", { type: "button", text: "Close", onclick: () => $("dialog").close() })));
  } catch (error) {
    toast(error.message, true);
  }
}

// ---- drafting ----

async function draftTables(names, redo) {
  if (busy) return;
  busy = true;
  const totals = { added: 0, replaced: 0, kept: 0, questions: 0 };
  let failed = false;
  for (const [index, name] of names.entries()) {
    toast(`Drafting ${name} (${index + 1} of ${names.length})…`);
    render();
    const counts = await change("/api/draft", { table: name, redo });
    if (!counts) { failed = true; break; }
    for (const key of Object.keys(totals)) totals[key] += counts[key];
  }
  busy = false;
  render();
  if (!failed) {
    const written = totals.added + totals.replaced;
    toast(`${written} ${written === 1 ? "description" : "descriptions"} drafted, ${totals.kept} kept as they were, `
      + `${totals.questions} ${totals.questions === 1 ? "question" : "questions"} for you.`);
  }
}

function draftAll() {
  const names = state.tables.map((t) => t.name);
  const cost = state.uses_model
    ? `This sends ${names.length} ${names.length === 1 ? "request" : "requests"} to ${state.describer}, one per table.`
    : "No model is used, so this costs nothing.";
  confirmBox("Draft every table?", `${cost} Descriptions that are already there are kept.`, "Draft",
    () => draftTables(names, false));
}

// ---- chat ----

function renderChat() {
  const log = $("chat-log");
  const bubbles = state.chat.map((m) => el("div", { class: `bubble ${m.role === "user" ? "user" : "bot"}`, text: m.text }));
  const next = currentQuestion();
  if (next) {
    bubbles.push(el("div", { class: "bubble bot pending" },
      el("button", { type: "button", class: "link about", text: `${next.table}.${next.column}`, onclick: () => {
        view = { type: "table", name: next.table };
        render();
        const card = $(`col-${next.column}`);
        if (card) card.scrollIntoView({ block: "center" });
      } }), next.text));
  } else if (!state.counts.described) {
    bubbles.push(el("div", { class: "bubble bot", text: "Nothing is described yet. Press “Draft all tables” and I will "
      + "write a first description of every table and column, then ask you about the ones I could not work out." }));
  } else {
    bubbles.push(el("div", { class: "bubble bot", text: "I have no questions left. To add something, press "
      + "“Tell the chatbot about it” on a column, or edit its description directly." }));
  }
  fill(log, bubbles);
  log.scrollTop = log.scrollHeight;
  $("chat-text").disabled = !next;
  $("chat-send").disabled = !next || busy;
  $("chat-skip").disabled = !next || busy;
  $("chat-left").textContent = state.questions.length > 1 ? `${state.questions.length - 1} more after this` : "";
}

async function sendAnswer(event) {
  event.preventDefault();
  const next = currentQuestion();
  const text = $("chat-text").value.trim();
  if (!next || !text || busy) return;
  busy = true;
  renderChat();
  const done = await change("/api/chat/answer", { question_id: next.id, text });
  busy = false;
  if (done) $("chat-text").value = "";
  render();
  $("chat-text").focus();
}

// ---- start ----

function render() {
  renderHeader();
  renderNav();
  if (view.type === "rules") renderRules(); else renderTable();
  renderChat();
}

$("draft-all").addEventListener("click", draftAll);
$("reviewed-only").addEventListener("change", renderHeader);
$("chat-form").addEventListener("submit", sendAnswer);
$("chat-text").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); $("chat-form").requestSubmit(); }
});
$("chat-skip").addEventListener("click", () => {
  const next = currentQuestion();
  if (next && !busy) change("/api/chat/skip", { question_id: next.id });
});
window.addEventListener("beforeunload", (event) => { if (edits.size) event.preventDefault(); });

request("/api/state").then((data) => { state = data; render(); }).catch((error) => toast(error.message, true));
