/* Knowledge graph with an ontology, interactive app. No build step.
   One graph canvas (graph.js) and a side panel that changes per step. */
import { h, $, api, fmtDay, addDays, dayOffset, plural, sleep } from './ui.js';
import { createGraph, CLASS_ORDER, CLASS_VAR, CLASS_MEANING, REL_VAR } from './graph.js';

const SCHEDULE_START = '2026-12-01';
const SCHEDULE_END = '2026-12-15';

const STEPS = [
  { id: 'ontology', label: 'Ontology' },
  { id: 'build', label: 'Build' },
  { id: 'review', label: 'Review' },
  { id: 'blast', label: 'Blast radius' },
  { id: 'provenance', label: 'Provenance' },
  { id: 'ask', label: 'Ask' },
];

const STAGE_INFO = {
  catalogue: { label: 'Catalogue', text: 'Load the service catalogue, the people directory and the on-call schedule. These are the source of record.' },
  extract: { label: 'Extract', text: 'Read the wiki pages and the postmortem, and pull out facts that use only the types in the ontology.' },
  resolve: { label: 'Resolve', text: 'Turn each name a document used into the id of a node that already exists.' },
  validate: { label: 'Validate', text: 'Check every fact against the ontology and against the source of record.' },
  load: { label: 'Load', text: 'Write the accepted facts to the graph, each edge tagged with this run.' },
};

const STATUS_TEXT = {
  accepted: 'loads into the graph',
  known: 'a structured source already says this',
  review: 'a person decides',
  rejected: 'breaks the ontology',
  dismissed: 'a reviewer ruled it out',
};
const STATUS_TAG = { accepted: 't-accepted', known: 't-known', review: 't-review', rejected: 't-rejected', dismissed: 't-dismissed' };
const MATCH_TAG = { 'exact id': 't-ok', 'alias table': 't-info', 'new node': 't-info', unresolved: 't-warn' };
const MATCH_TEXT = {
  'exact id': 'the name is already a node id',
  'alias table': 'found in the alias table',
  'new node': 'created from the text (incidents only)',
  unresolved: 'no node found, goes to review',
};

const GUARD_EXAMPLES = [
  { label: 'Safe read', cypher: "MATCH (s:Service)-[:DEPENDS_ON]->(d:Database {id: 'orders-db'})\nRETURN s.name AS service" },
  { label: 'Delete everything', cypher: 'MATCH (n) DETACH DELETE n' },
  { label: 'Unknown label', cypher: 'MATCH (s:Microservice)-[:DEPENDS_ON]->(d:Database)\nRETURN s.name' },
  { label: 'Unknown relationship', cypher: 'MATCH (s:Service)-[:CALLS]->(d:Database)\nRETURN s.name' },
  { label: 'Call a procedure', cypher: 'CALL db.labels() YIELD label\nRETURN label' },
  { label: 'Change a property', cypher: "MATCH (t:Team {id: 'payments'})\nSET t.name = 'x'\nRETURN t.name" },
];

const ASK_EXAMPLES = [
  { q: 'Which services break if orders-db goes down?',
    cypher: "MATCH (s:Service)-[:DEPENDS_ON*1..4]->(:Database {id: 'orders-db'})\nRETURN DISTINCT s.name AS service" },
  { q: 'Who is on call for the team that owns checkout-service on 2026-12-10?',
    cypher: "MATCH (:Service {id: 'checkout-service'})-[:OWNED_BY]->(t:Team)<-[oc:ON_CALL_FOR]-(p:Person)\nWHERE oc.valid_from <= date('2026-12-10') AND date('2026-12-10') < oc.valid_to\nRETURN p.name AS person, t.name AS team" },
  { q: 'Which incidents affected the orders database?',
    cypher: "MATCH (i:Incident)-[:AFFECTED]->(d:Database {id: 'orders-db'})\nRETURN i.name AS incident, d.name AS database" },
  { q: 'What does the web frontend depend on, directly or through other services?',
    cypher: "MATCH (:Service {id: 'web-frontend'})-[:DEPENDS_ON*1..4]->(c:Component)\nRETURN DISTINCT c.name AS component" },
];

// ---------------------------------------------------------------- state
const S = {
  step: 'ontology',
  status: null, ontology: null, documents: [], facts: [], graph: { nodes: [], edges: [] },
  stageResult: {}, buildView: null, extractLive: false, busy: null,
  docSel: null, factFilter: 'all', selectedRel: null, edgeId: null,
  pick: {}, addedIds: [], flash: null,
  date: null,
  blast: { id: '', rows: null, cypher: '', at: null, error: null, loading: false },
  ask: { question: '', result: null, example: null },
  guard: { text: GUARD_EXAMPLES[0].cypher, result: null, run: null, note: '' },
  banner: null, loadErrors: [],
};

let G = null; // the graph, or null when the library did not load
const gx = (fn) => { if (G) fn(G); };
let blastSeq = 0;
let blastTimer = 0;
const reduceMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;

// ---------------------------------------------------------------- helpers
const nodeById = (id) => S.graph.nodes.find((n) => n.id === id);
const nodeName = (id) => (nodeById(id) ? nodeById(id).name : id);
const doneStages = () => (S.status ? S.status.done : []);
const stageList = () => (S.status ? S.status.stages : Object.keys(STAGE_INFO));
const nextStage = () => stageList().find((s) => !doneStages().includes(s)) || null;
const reviewFacts = () => S.facts.filter((f) => f.status === 'review');
const edgeById = (id) => S.graph.edges.find((e) => e.id === id) || null;
const isExtracted = (e) => !!(e.props && e.props.run);

function announce(msg) {
  const el = $('#live');
  el.textContent = '';
  setTimeout(() => { el.textContent = msg; }, 30);
}

function notify(message, kind = 'ok', extra = null) {
  S.banner = { message, kind, extra };
  renderBanner();
  if (kind === 'error') {
    const el = $('#alert');
    el.textContent = '';
    setTimeout(() => { el.textContent = message; }, 30);
  } else {
    announce(message);
  }
}

function clearBanner() { S.banner = null; renderBanner(); }

function renderBanner() {
  const el = $('#banner');
  if (!S.banner) { el.hidden = true; el.replaceChildren(); return; }
  el.hidden = false;
  el.dataset.kind = S.banner.kind;
  el.replaceChildren(
    ...[h('div', { class: 'msg' }, S.banner.kind === 'error' ? h('strong', null, 'Something went wrong. ') : null, S.banner.message),
    S.banner.extra || null].filter(Boolean),
    h('button', { type: 'button', class: 'btn small x', 'aria-label': 'Dismiss message', onclick: clearBanner }, 'Dismiss'),
  );
}

/** Run an async action with a busy flag, and show any error to the learner. */
async function act(key, fn) {
  if (S.busy) return;
  S.busy = key;
  renderPanel();
  try {
    await fn();
  } catch (e) {
    notify(e.message || String(e), 'error');
  } finally {
    S.busy = null;
    renderAll();
  }
}

// ---------------------------------------------------------------- small components
const entity = (name, type) => h('span', { class: 'ent' }, h('span', null, name), type ? h('span', { class: 'ty' }, `(${type})`) : null);
const relTag = (rel) => h('span', { class: 'rel', 'data-rel': rel }, rel);
const triple = (f) => h('div', { class: 'triple' }, entity(f.subject, f.subject_type), relTag(f.relation), entity(f.object, f.object_type));
const statusTag = (s) => h('span', { class: `tag ${STATUS_TAG[s] || 't-none'}` }, h('i', { 'aria-hidden': 'true' }), s);
const matchTag = (m) => h('span', { class: `tag ${MATCH_TAG[m] || 't-none'}`, title: MATCH_TEXT[m] || '' }, h('i', { 'aria-hidden': 'true' }), m);
const tag = (cls, text) => h('span', { class: `tag ${cls}` }, h('i', { 'aria-hidden': 'true' }), text);

function btn(label, onclick, opts = {}) {
  const { primary, disabled, busyKey, fid, cls, ariaPressed, title } = opts;
  const busy = busyKey && S.busy === busyKey;
  return h('button', {
    type: 'button', class: `btn ${primary ? 'primary' : ''} ${cls || ''}`.trim(),
    disabled: disabled || (S.busy && !busy), 'aria-busy': busy ? 'true' : null,
    'aria-pressed': ariaPressed == null ? null : String(ariaPressed),
    'data-fid': fid, title, onclick,
  }, busy ? 'Working' : label);
}

function box(title, ...kids) {
  return h('div', { class: 'box' }, title ? h('h3', null, title) : null, ...kids);
}

function table(headers, rows, opts = {}) {
  // data-label lets the stylesheet turn each row into a small card on narrow screens
  rows.forEach((tr) => [...tr.children].forEach((td, i) => td.setAttribute('data-label', headers[i] || '')));
  return h('div', { class: 'tablewrap' }, h('table', { class: 'stack' },
    opts.caption ? h('caption', { class: 'sr-only' }, opts.caption) : null,
    h('thead', null, h('tr', null, headers.map((x) => h('th', { scope: 'col' }, x)))),
    h('tbody', null, rows)));
}

// ---------------------------------------------------------------- tabs, badges, legend
function renderTabs() {
  const bar = $('#steps');
  bar.replaceChildren(...STEPS.map((s, i) => {
    const selected = S.step === s.id;
    const count = s.id === 'review' ? reviewFacts().length : 0;
    return h('button', {
      type: 'button', role: 'tab', id: `tab-${s.id}`, 'aria-selected': String(selected),
      'aria-controls': 'panel', tabindex: selected ? '0' : '-1', dataset: { step: s.id },
      onclick: () => go(s.id),
      onkeydown: (e) => {
        const k = e.key;
        if (!['ArrowRight', 'ArrowLeft', 'Home', 'End'].includes(k)) return;
        e.preventDefault();
        let j = k === 'Home' ? 0 : k === 'End' ? STEPS.length - 1 : (i + (k === 'ArrowRight' ? 1 : -1) + STEPS.length) % STEPS.length;
        go(STEPS[j].id);
        $(`#tab-${STEPS[j].id}`).focus();
      },
    }, h('span', { class: 'n', 'aria-hidden': 'true' }, String(i + 1)), h('span', null, s.label),
    count ? h('span', { class: 'count', title: `${count} waiting` }, `${count}`, h('span', { class: 'sr-only' }, ' waiting for review')) : null);
  }));
  $('#panel').setAttribute('aria-labelledby', `tab-${S.step}`);
}

function renderBadges() {
  const st = S.status;
  const store = $('#badge-store .v'), llm = $('#badge-llm .v');
  if (!st) { store.textContent = 'Unknown'; llm.textContent = 'Unknown'; return; }
  store.textContent = st.store === 'neo4j' ? 'Neo4j' : 'In-memory graph';
  $('#badge-store').title = st.store === 'neo4j' ? 'Cypher runs on a Neo4j database' : 'The same logic runs in Python, with no database to install';
  const live = st.mode ? st.mode === 'live' : (st.live_llm && S.extractLive);
  llm.textContent = live ? 'Gemini live' : 'Sample extraction';
  $('#badge-llm').title = st.live_llm ? 'A Gemini key is set, so live extraction is available' : 'No Gemini API key is set, so extraction reads the hand-written sample';
}

function renderLegend() {
  const onto = G && G.mode() === 'ontology';
  const classes = onto ? ['Component', ...CLASS_ORDER] : CLASS_ORDER;
  const nodes = h('div', { class: 'grp' }, h('strong', null, 'Nodes'),
    classes.map((c) => h('span', { class: 'it' }, h('span', { class: 'sw', style: `background:var(${CLASS_VAR[c]})` }), `${c}, ${CLASS_MEANING[c]}`)));
  const rels = h('div', { class: 'grp' }, h('strong', null, 'Edges'),
    Object.entries(REL_VAR).map(([r, v]) => h('span', { class: 'it' }, h('span', { class: 'sw line', style: `border-color:var(${v})` }), r)),
    onto ? h('span', { class: 'it' }, h('span', { class: 'sw line dash', style: 'border-color:var(--ink2)' }), 'is a') : null);
  const extra = [];
  if (!onto) {
    extra.push(h('div', { class: 'grp' }, h('strong', null, 'Time'),
      h('span', { class: 'it' }, h('span', { class: 'sw line dash', style: 'border-color:var(--r-oncall); opacity:.45' }),
        `on-call edge outside the chosen date (${fmtDay(S.date || '')})`)));
  }
  if (S.step === 'blast' && !onto) {
    extra.push(h('div', { class: 'grp' }, h('strong', null, 'Highlights'),
      h('span', { class: 'it' }, h('span', { class: 'sw ring' }), 'affected service, with its hop count'),
      h('span', { class: 'it' }, h('span', { class: 'sw', style: 'border:3px solid var(--ink); background:transparent' }), 'owning team or person on call')));
  }
  if (S.step === 'provenance' && !onto) {
    extra.push(h('div', { class: 'grp' }, h('strong', null, 'Sources'),
      h('span', { class: 'it' }, h('span', { class: 'sw line', style: 'border-color:var(--ink)' }), 'solid edge, read from text'),
      h('span', { class: 'it' }, h('span', { class: 'sw line', style: 'border-color:var(--ink); opacity:.4' }), 'faded edge, from a structured source')));
  }
  $('#legend').replaceChildren(nodes, rels, ...extra);
}

const GRAPH_HINT = {
  ontology: 'Click a relationship line to see its rules.',
  build: 'Nodes stay in place while edges are added.',
  review: 'New edges are highlighted after each decision.',
  blast: 'Click a Service or Database to start.',
  provenance: 'Click any edge to see where it came from.',
  ask: 'The graph the questions run against.',
};

// ---------------------------------------------------------------- graph sync
function drawGraph() {
  if (!G) return;
  if (S.step === 'ontology' && S.ontology) G.showOntology(S.ontology);
  else G.showInstances(S.graph);
  applyGraphState();
  const empty = $('#graph-empty');
  const none = G.mode() === 'instances' && S.graph.nodes.length === 0;
  empty.hidden = !none;
  if (none) empty.replaceChildren(h('p', null, 'The graph is empty. Open Build and run the catalogue stage.'));
  $('#graph-hint').textContent = GRAPH_HINT[S.step] || '';
  renderLegend();
}

function applyGraphState() {
  if (!G) return;
  if (G.mode() === 'ontology') {
    G.selectEdge(S.selectedRel);
    return;
  }
  G.setDate(S.date);
  G.clearFocus();
  if (S.step === 'blast' && S.blast.id && S.blast.rows && S.blast.at) {
    G.blast({ origin: S.blast.id, rows: S.blast.rows, graph: S.graph, at: S.blast.at });
  } else if (S.step === 'blast' && S.blast.id) {
    G.pickNode(S.blast.id);
  } else if (S.step === 'provenance') {
    G.quietStructured();
  }
  G.selectEdge(S.edgeId);
  if (S.flash && Date.now() < S.flash.until) G.markAdded(S.flash.ids, S.flash.until - Date.now());
}

function flashAdded(ids, ms = 3200) {
  if (!ids.length) return;
  S.flash = { ids, until: Date.now() + ms };
  if (G) G.markAdded(ids, ms);
}

function onGraphEdge(d) {
  if (G.mode() === 'ontology') {
    S.selectedRel = d.kind === 'isa' ? d.raw : d.raw;
    G.selectEdge(S.selectedRel);
    renderPanel();
    announce(d.kind === 'isa' ? `${d.source.slice(2)} is a ${d.target.slice(2)}` : `Selected ${d.raw}`);
    return;
  }
  S.edgeId = d.raw;
  G.selectEdge(d.raw);
  renderInspector();
  if (S.step === 'provenance') renderPanel();
  announce(`Selected edge ${d.relation} from ${nodeName(d.s)} to ${nodeName(d.t)}`);
}

function onGraphNode(d) {
  if (G.mode() === 'ontology') return;
  if (S.step === 'blast') {
    if (d.type === 'Service' || d.type === 'Database') setBlast(d.raw);
    else announce('Blast radius starts from a Service or a Database. Pick one of those.');
  }
}

// ---------------------------------------------------------------- inspector (any edge)
const inspector = h('div', { class: 'inspector', id: 'inspector' });

function renderInspector() {
  const e = S.edgeId ? edgeById(S.edgeId) : null;
  if (!e) {
    inspector.replaceChildren(h('div', { class: 'box alt' }, h('h3', null, 'Edge details'),
      h('p', { class: 'sticky-empty' }, 'Click any edge in the graph to see where it came from.')));
    return;
  }
  const p = e.props || {};
  const none = (v) => (v == null || v === '' ? h('span', { class: 'muted' }, 'Not recorded') : String(v));
  const origin = isExtracted(e) ? 'Read from a document by the extraction run' : 'Loaded from a structured source';
  inspector.replaceChildren(h('div', { class: 'box alt' },
    h('h3', null, 'Edge details'),
    h('div', { class: 'triple' }, entity(nodeName(e.source)), relTag(e.relation), entity(nodeName(e.target))),
    h('p', { class: 'cap' }, origin),
    h('dl', { class: 'kv' },
      h('dt', null, 'source'), h('dd', null, none(p.source)),
      h('dt', null, 'run'), h('dd', null, none(p.run)),
      h('dt', null, 'evidence'), h('dd', null, p.evidence ? h('blockquote', { style: 'margin:0' }, p.evidence) : none(null)),
      h('dt', null, 'extracted_at'), h('dd', null, none(p.extracted_at)),
      h('dt', null, 'valid_from'), h('dd', null, none(p.valid_from)),
      h('dt', null, 'valid_to'), h('dd', null, none(p.valid_to))),
    p.valid_to ? h('p', { class: 'cap' }, 'valid_to is exclusive, so the edge stops applying on that day.') : null));
}

function placeInspector() {
  inspector.remove();
  if (S.step === 'ontology') return;
  const slot = S.step === 'provenance' ? $('#inspector-panel-slot') : $('#inspector-slot');
  if (slot) slot.append(inspector);
  renderInspector();
}

// ---------------------------------------------------------------- panel rendering
function renderPanel() {
  const active = document.activeElement;
  const fid = active && active.dataset ? active.dataset.fid : null;
  const body = $('#panel-body');
  inspector.remove();
  let view;
  try { view = VIEWS[S.step](); } catch (e) { view = h('div', { class: 'box' }, h('p', null, `This step could not be drawn: ${e.message}`)); }
  body.replaceChildren(view);
  placeInspector();
  if (fid) {
    const el = body.querySelector(`[data-fid="${fid}"]`);
    if (el && !el.disabled) el.focus({ preventScroll: true });
  }
}

function renderAll() {
  renderTabs();
  renderBadges();
  renderPanel();
  drawGraph();
}

async function go(step) {
  if (S.step === step) return;
  S.step = step;
  clearBanner();
  renderAll();
  if (step === 'blast' && S.blast.id) queryImpact();
}

// ---------------------------------------------------------------- data refresh
async function refreshStatus() { S.status = await api('/api/status'); }
async function refreshFacts() { S.facts = (await api('/api/facts')).facts; }
async function refreshGraph() { S.graph = await api('/api/graph'); }

async function refreshAfterWrite() {
  const [st, facts, graph] = await Promise.all([api('/api/status'), api('/api/facts'), api('/api/graph')]);
  S.status = st; S.facts = facts.facts; S.graph = graph;
}

// ---------------------------------------------------------------- VIEW 1, ontology
function viewOntology() {
  const o = S.ontology;
  if (!o) return h('div', null, h('h2', null, 'The ontology'), h('p', null, 'The ontology could not be loaded. See the message above.'));
  const sel = S.selectedRel;
  let detail;
  if (sel && sel.startsWith('isa:')) {
    const c = o.classes.find((x) => `isa:${x.name}` === sel);
    detail = box(`${c.name} is a ${c.parent}`,
      h('p', null, `Every ${c.name} is also a ${c.parent}. A rule that accepts a ${c.parent} accepts any of its kinds, so DEPENDS_ON can point to a Service or to a Database.`),
      h('p', { class: 'cap' }, `${c.parent} is only a parent. No node is stored as a plain ${c.parent}, and the extractor never offers it.`));
  } else if (sel) {
    const r = o.relations.find((x) => x.name === sel);
    detail = box(r.name, h('dl', { class: 'kv' },
      h('dt', null, 'Domain'), h('dd', null, `${r.domain}, where the relationship starts`),
      h('dt', null, 'Range'), h('dd', null, `${r.range}, where it points`),
      h('dt', null, 'Max per subject'), h('dd', null, r.max_per_subject == null ? 'No limit' : `${r.max_per_subject}`),
      h('dt', null, 'Definition'), h('dd', null, r.definition),
      h('dt', null, 'Source of record'), h('dd', null, r.source_of_record === 'text'
        ? 'Text. Documents may add this relationship.'
        : `${r.source_of_record}. Text can only be compared with it, never loaded over it.`)));
  } else {
    detail = h('p', { class: 'note' }, 'Select a relationship in the list or on the graph to see its rules.');
  }
  return h('div', null,
    h('h2', { id: 'panel-title' }, 'The ontology'),
    h('p', { class: 'lede' }, 'The ontology lists which kinds of thing exist and how they may connect. The extractor offers only these types, the validator rejects anything that breaks these rules, and the question step shows the model this schema and nothing else.'),
    box('Classes',
      h('ul', { class: 'list' }, o.classes.map((c) => h('li', { class: 'row' },
        h('span', { class: 'sw', style: `background:var(${CLASS_VAR[c.name]})` }),
        h('strong', null, c.name),
        h('span', { class: 'muted' }, c.parent ? `is a ${c.parent}` : c.concrete ? 'top-level class' : 'parent class, never stored on its own'))))),
    box('Relationships',
      h('ul', { class: 'list' }, o.relations.map((r) => h('li', null, h('button', {
        type: 'button', class: 'relbtn', 'aria-pressed': String(sel === r.name), 'data-fid': `rel-${r.name}`,
        onclick: () => { S.selectedRel = r.name; G && G.selectEdge(r.name); renderPanel(); announce(`Selected ${r.name}`); },
      }, entity(r.domain), relTag(r.name), entity(r.range)))))),
    detail,
    box('The schema text',
      h('pre', { class: 'wrap', tabindex: '0', 'aria-label': 'Schema text sent to the language model' }, o.schema_text),
      h('p', { class: 'cap' }, 'This is what the language model sees. The extraction prompt and the question prompt both contain this exact text.')));
}

// ---------------------------------------------------------------- VIEW 2, build
function stageSummary(stage) {
  const r = S.stageResult[stage];
  const st = S.status || {};
  switch (stage) {
    case 'catalogue': {
      const n = S.graph.nodes.filter((x) => x.type !== 'Incident').length, e = S.graph.edges.filter((x) => !isExtracted(x)).length;
      return `${plural(n, 'node')} and ${plural(e, 'edge')} loaded from structured sources.`;
    }
    case 'extract': return `${plural(S.facts.length, 'fact')} read from ${plural(S.documents.length, 'document')} (${st.mode === 'live' ? 'Gemini' : 'sample'}).`;
    case 'resolve': return `${plural(S.facts.length * 2, 'name')} matched to node ids.`;
    case 'validate': { const c = st.counts || {}; return `${c.accepted || 0} accepted, ${c.known || 0} known, ${c.review || 0} to review, ${c.rejected || 0} rejected.`; }
    case 'load': return r ? `${plural(r.loaded, 'fact')} loaded as ${r.run}.` : `${plural(S.graph.edges.filter(isExtracted).length, 'edge')} loaded as ${st.run_id}.`;
    default: return '';
  }
}

function viewBuild() {
  const done = doneStages(), next = nextStage(), live = S.status && S.status.live_llm;
  const rows = stageList().map((stage, i) => {
    const isDone = done.includes(stage), isNext = stage === next;
    const info = STAGE_INFO[stage];
    const acts = h('div', { class: 'acts' });
    if (isDone) {
      acts.append(h('span', { class: 'tag t-ok' }, h('i', { 'aria-hidden': 'true' }), 'Done'),
        btn('Show output', () => { S.buildView = stage; renderPanel(); }, { cls: 'small', ariaPressed: viewStage() === stage, fid: `show-${stage}` }));
    } else {
      acts.append(btn(`Run ${info.label.toLowerCase()}`, () => runStage(stage), { primary: isNext, disabled: !isNext, busyKey: `stage:${stage}`, fid: `run-${stage}` }));
    }
    const extra = [];
    if (stage === 'extract') {
      extra.push(h('fieldset', { class: 'extra' }, h('legend', null, 'Extraction source'),
        h('label', { class: 'radio' }, h('input', { type: 'radio', name: 'src', checked: !S.extractLive, disabled: isDone || !!S.busy, onchange: () => { S.extractLive = false; renderBadges(); } }), 'Sample, hand-written'),
        h('label', { class: 'radio' }, h('input', { type: 'radio', name: 'src', checked: S.extractLive, disabled: !live || isDone || !!S.busy, onchange: () => { S.extractLive = true; renderBadges(); } }), 'Gemini live'),
        h('p', { class: 'cap', id: 'src-note' }, live
          ? 'The sample is hand-written to include typical mistakes, so every later check has something to catch. Live extraction sends the documents to Gemini.'
          : 'Live extraction needs GOOGLE_API_KEY or GEMINI_API_KEY in .env, so it is switched off. The sample is hand-written to include typical mistakes (a reversed direction, a name with no match, a stale owner), so every later check has something to catch.')));
    }
    return h('li', { class: 'stage', 'data-state': isDone ? 'done' : isNext ? 'next' : 'wait' },
      h('span', { class: 'no', 'aria-hidden': 'true' }, String(i + 1)),
      h('div', { class: 'what' }, h('b', null, info.label), h('span', null, info.text),
        isDone ? h('span', { class: 'muted' }, ' ', stageSummary(stage)) : null),
      acts, ...extra);
  });
  return h('div', null,
    h('h2', { id: 'panel-title' }, 'Build the graph'),
    h('p', { class: 'lede' }, 'Five stages, in order. Each one keeps its output, so you can look at what it did before running the next.'),
    h('ol', { class: 'list' }, rows),
    h('div', { class: 'row' },
      btn('Run all', runAll, { primary: !!next && done.length === 0, disabled: !next, busyKey: 'all', fid: 'run-all' }),
      btn('Reset', resetAll, { busyKey: 'reset', fid: 'reset', title: 'Empty the graph and start again. Saved aliases are kept.' })),
    buildOutput());
}

function viewStage() { return S.buildView && doneStages().includes(S.buildView) ? S.buildView : doneStages().slice(-1)[0] || null; }

function buildOutput() {
  const stage = viewStage();
  if (!stage) return h('p', { class: 'note' }, 'Run the catalogue stage to start. The output of each stage appears here.');
  const body = { catalogue: outCatalogue, extract: outExtract, resolve: outResolve, validate: outValidate, load: outLoad }[stage]();
  return h('section', { 'aria-label': `Output of the ${stage} stage` }, h('h3', null, `Output of the ${STAGE_INFO[stage].label.toLowerCase()} stage`), body);
}

function outCatalogue() {
  const counts = {};
  for (const n of S.graph.nodes) counts[n.type] = (counts[n.type] || 0) + 1;
  const relCounts = {};
  for (const e of S.graph.edges) if (!isExtracted(e)) relCounts[e.relation] = (relCounts[e.relation] || 0) + 1;
  return h('div', null,
    table(['Node type', 'Count'], CLASS_ORDER.filter((c) => c !== 'Incident').map((c) => h('tr', null, h('td', null, c), h('td', null, String(counts[c] || 0))))),
    h('div', { style: 'height:8px' }),
    table(['Edge type', 'Count', 'Comes from'], Object.entries(relCounts).map(([r, n]) => h('tr', null, h('td', null, relTag(r)), h('td', null, String(n)),
      h('td', null, S.ontology ? (S.ontology.relations.find((x) => x.name === r) || {}).source_of_record : ''))), { caption: 'Edges loaded from structured sources' }),
    h('p', { class: 'note' }, 'There are no DEPENDS_ON or AFFECTED edges yet. No structured system records which service depends on which database. That knowledge sits in wiki pages and postmortems, so the next stage reads text.'));
}

function evidenceSegments(text, facts) {
  const ranges = [];
  facts.forEach((f, i) => {
    const s = f.evidence ? text.indexOf(f.evidence) : -1;
    if (s >= 0) ranges.push({ s, e: s + f.evidence.length, i });
  });
  const cuts = [...new Set([0, text.length, ...ranges.flatMap((r) => [r.s, r.e])])].sort((a, b) => a - b);
  const out = [];
  for (let k = 0; k < cuts.length - 1; k++) {
    const a = cuts[k], b = cuts[k + 1];
    const ids = ranges.filter((r) => r.s <= a && r.e >= b).map((r) => r.i);
    out.push({ text: text.slice(a, b), ids });
  }
  return { segments: out, missing: facts.map((f, i) => i).filter((i) => !ranges.some((r) => r.i === i)) };
}

function outExtract() {
  const docs = S.documents;
  if (!docs.length) return h('p', { class: 'note' }, 'No documents were loaded.');
  const sel = docs.find((d) => d.id === S.docSel) || docs[0];
  const facts = S.facts.filter((f) => f.doc === sel.id);
  const { segments, missing } = evidenceSegments(sel.text, facts);
  const marks = [];
  const factEls = [];
  const light = (i, on) => {
    marks.forEach((m) => m.classList.toggle('active', on && m.dataset.facts.split(',').includes(String(i))));
    factEls.forEach((li, j) => li.classList.toggle('active', on && j === i));
  };
  const textEl = h('div', { class: 'doctext' }, segments.map((sg) => {
    if (!sg.ids.length) return sg.text;
    const m = h('mark', { dataset: { facts: sg.ids.join(',') } }, sg.text);
    m.addEventListener('mouseenter', () => { marks.forEach((x) => x.classList.remove('active')); sg.ids.forEach((i) => factEls[i] && factEls[i].classList.add('active')); m.classList.add('active'); });
    m.addEventListener('mouseleave', () => light(-1, false));
    marks.push(m);
    return m;
  }));
  const list = h('ul', { class: 'list', 'aria-label': `Facts extracted from ${sel.id}` }, facts.map((f, i) => {
    const li = h('li', { class: 'fact', tabindex: '0' }, triple(f),
      f.evidence ? h('div', { class: 'why' }, 'Evidence, ', h('q', null, f.evidence)) : null,
      missing.includes(i) ? h('div', { class: 'why' }, 'This sentence was not found word for word in the document.') : null);
    li.addEventListener('mouseenter', () => light(i, true));
    li.addEventListener('mouseleave', () => light(i, false));
    li.addEventListener('focus', () => light(i, true));
    li.addEventListener('blur', () => light(i, false));
    factEls.push(li);
    return li;
  }));
  return h('div', { class: 'docgrid' },
    h('p', null, S.status.mode === 'live'
      ? 'These facts came from a live Gemini run. Hover or focus a fact to see its evidence sentence.'
      : 'These facts come from the hand-written sample. Hover or focus a fact to see its evidence sentence in the document.'),
    h('div', { class: 'chips', role: 'group', 'aria-label': 'Documents' }, docs.map((d) => h('button', {
      type: 'button', class: 'chip', 'aria-pressed': String(d.id === sel.id), 'data-fid': `doc-${d.id}`,
      onclick: () => { S.docSel = d.id; renderPanel(); },
    }, d.id, ' ', h('span', { class: 'ct' }, String(S.facts.filter((f) => f.doc === d.id).length))))),
    box(sel.id, textEl),
    h('h4', null, plural(facts.length, 'fact'), ' from this document'),
    facts.length ? list : h('p', { class: 'note' }, 'No facts were extracted from this document.'));
}

function outResolve() {
  const seen = new Map();
  for (const f of S.facts) {
    for (const end of ['subject', 'object']) {
      const key = `${f[`${end}_type`]}|${f[end]}`;
      if (!seen.has(key)) seen.set(key, { name: f[end], type: f[`${end}_type`], id: f[`${end}_id`], match: f[`${end}_match`], n: 0 });
      seen.get(key).n += 1;
    }
  }
  const rows = [...seen.values()];
  const counts = {};
  rows.forEach((r) => { counts[r.match] = (counts[r.match] || 0) + 1; });
  return h('div', null,
    h('p', null, 'Each name is looked up inside one type only, cheapest way first. The Checkout team and the checkout-service service are different nodes, and a match across types would join facts to the wrong thing.'),
    h('div', { class: 'chips', 'aria-label': 'Match methods' }, Object.entries(counts).map(([m, n]) => h('span', { class: 'row' }, matchTag(m), h('span', { class: 'muted' }, `${n}`)))),
    table(['Name in the document', 'Type', 'Resolved to', 'How it matched'], rows.map((r) => h('tr', null,
      h('td', null, r.name), h('td', null, r.type),
      h('td', null, r.id ? h('code', null, r.id) : h('span', { class: 'muted' }, 'No node')),
      h('td', null, matchTag(r.match)))), { caption: 'Names found in the documents and the node each one resolved to' }),
    h('p', { class: 'cap' }, 'Order of matching, exact id first, then the alias table. Incidents are the only type text may create. A name with no match goes to review.'));
}

function outValidate() {
  const f = S.factFilter;
  const statuses = ['accepted', 'known', 'review', 'rejected', 'dismissed'];
  const count = (s) => S.facts.filter((x) => x.status === s).length;
  const shown = S.facts.filter((x) => x.status && (f === 'all' || x.status === f));
  const chip = (id, label, n) => h('button', {
    type: 'button', class: 'chip', 'aria-pressed': String(f === id), 'data-fid': `flt-${id}`,
    onclick: () => { S.factFilter = id; renderPanel(); },
  }, label, ' ', h('span', { class: 'ct' }, String(n)));
  return h('div', null,
    h('p', null, 'Every fact ends in one state. Text may add DEPENDS_ON and AFFECTED. The other relationships belong to a structured source, so text is only compared with it.'),
    h('ul', { class: 'list' }, statuses.map((s) => h('li', { class: 'row' }, statusTag(s), h('span', { class: 'muted' }, STATUS_TEXT[s])))),
    h('div', { class: 'chips', role: 'group', 'aria-label': 'Filter facts by status' },
      chip('all', 'All', S.facts.filter((x) => x.status).length), statuses.map((s) => chip(s, s, count(s)))),
    shown.length ? h('ul', { class: 'list', 'aria-label': 'Facts' }, shown.map((x) => h('li', { class: 'box' },
      h('div', { class: 'row between' }, triple(x), statusTag(x.status)),
      h('p', { class: 'cap' }, 'Reason, ', x.reason, '. From ', x.doc, '.')))) : h('p', { class: 'note' }, 'No facts have this status.'));
}

function outLoad() {
  const added = S.graph.edges.filter((e) => isExtracted(e) && e.props.run === (S.status && S.status.run_id));
  return h('div', null,
    h('p', null, `The accepted facts are now edges in the graph, each tagged with the run ${S.status.run_id || ''}. Those edges are highlighted on the graph for a few seconds.`),
    added.length ? h('ul', { class: 'list', 'aria-label': 'Edges added by this run' }, added.map((e) => h('li', { class: 'box' },
      h('div', { class: 'row between' },
        h('div', { class: 'triple' }, entity(nodeName(e.source)), relTag(e.relation), entity(nodeName(e.target))),
        btn('Inspect', () => { S.edgeId = e.id; G && G.selectEdge(e.id); renderInspector(); announce('Edge selected, details are under the graph'); }, { cls: 'small', fid: `insp-${e.id}` }))))) :
      h('p', { class: 'note' }, 'No edges from this run are in the graph.'),
    h('p', { class: 'cap' }, `To see where an edge came from, open Provenance. ${plural(reviewFacts().length, 'fact')} ${reviewFacts().length === 1 ? 'waits' : 'wait'} in review.`));
}

// build actions
function stageNote(stage, res) {
  const r = res.result;
  if (stage === 'catalogue') return `Catalogue loaded, ${plural(S.graph.nodes.length, 'node')} and ${plural(S.graph.edges.length, 'edge')}.`;
  if (stage === 'extract') return `Extraction finished, ${plural(r.facts, 'fact')} from ${plural(r.documents, 'document')}.`;
  if (stage === 'resolve') return `Resolve finished. ${Object.entries(r).map(([k, v]) => `${v} ${k}`).join(', ')}.`;
  if (stage === 'validate') return `Validation finished. ${Object.entries(r).map(([k, v]) => `${v} ${k}`).join(', ')}.`;
  return `Load finished, ${plural(r.loaded, 'fact')} written as ${r.run}.`;
}

async function runOne(stage) {
  const beforeIds = new Set(S.graph.edges.map((e) => e.id));
  const res = await api(`/api/stage/${stage}`, { method: 'POST', body: stage === 'extract' ? { live: S.extractLive } : undefined });
  S.status = res.status;
  S.stageResult[stage] = res.result;
  if (stage !== 'catalogue') await refreshFacts();
  if (stage === 'catalogue' || stage === 'load') await refreshGraph();
  if (stage === 'extract') S.docSel = S.documents[0] ? S.documents[0].id : null;
  S.buildView = stage;
  if (stage === 'load') S.addedIds = S.graph.edges.filter((e) => !beforeIds.has(e.id)).map((e) => e.id);
  return res;
}

function afterBuild(stage, note) {
  renderAll();
  if (stage === 'load') flashAdded(S.addedIds);
  notify(note, 'ok');
}

async function runStage(stage) {
  await act(`stage:${stage}`, async () => {
    const res = await runOne(stage);
    S.busy = null;
    afterBuild(stage, stageNote(stage, res));
  });
}

async function runAll() {
  await act('all', async () => {
    let last = null, note = '';
    while (nextStage()) {
      last = nextStage();
      const res = await runOne(last);
      note = stageNote(last, res);
    }
    S.buildView = 'load';
    S.busy = null;
    afterBuild(last, `All stages finished. ${note}`);
  });
}

async function resetAll() {
  await act('reset', async () => {
    const res = await api('/api/reset', { method: 'POST' });
    S.status = res.status;
    S.facts = []; S.stageResult = {}; S.buildView = null; S.docSel = null; S.edgeId = null; S.addedIds = [];
    S.blast = { id: '', rows: null, cypher: '', at: null, error: null, loading: false };
    S.pick = {};
    await refreshGraph();
    S.busy = null;
    notify('Reset. The graph is empty. Aliases you approved earlier stay saved in data/aliases.csv, so they still apply on the next run.', 'ok');
  });
}

// ---------------------------------------------------------------- VIEW 3, review
function describeChange(beforeStatus, beforeEdges, wasLoaded) {
  const moves = {};
  for (const f of S.facts) {
    const was = beforeStatus[f.key];
    if (was && f.status && was !== f.status) moves[`${was} to ${f.status}`] = (moves[`${was} to ${f.status}`] || 0) + 1;
  }
  const parts = Object.entries(moves).map(([k, n]) => `${plural(n, 'fact')} moved from ${k}`);
  const added = S.graph.edges.filter((e) => !beforeEdges.has(e.id));
  let text = parts.length ? parts.join(', ') + '.' : 'No other fact changed.';
  if (moves['review to accepted']) text += wasLoaded ? ` The accepted ${moves['review to accepted'] === 1 ? 'fact was' : 'facts were'} loaded, ${plural(added.length, 'edge')} added to the graph.` : ' It loads with the next load stage.';
  return { text, added };
}

async function reviewAction(key, call, intro) {
  await act(`rv:${key}`, async () => {
    const beforeStatus = Object.fromEntries(S.facts.map((f) => [f.key, f.status]));
    const beforeEdges = new Set(S.graph.edges.map((e) => e.id));
    const wasLoaded = doneStages().includes('load');
    const res = await call();
    S.status = res.status;
    await Promise.all([refreshFacts(), refreshGraph()]);
    const { text, added } = describeChange(beforeStatus, beforeEdges, wasLoaded);
    S.busy = null;
    renderAll();
    flashAdded(added.map((e) => e.id));
    notify(`${intro} ${text}`, 'ok');
  });
}

function viewReview() {
  const need = !doneStages().includes('validate');
  const items = reviewFacts();
  const head = [h('h2', { id: 'panel-title' }, 'Review queue'),
    h('p', { class: 'lede' }, 'These facts could be right, but a person has to decide. Approving an alias saves the name, so every future document that uses it resolves without review. Dismissing a fact keeps it out of the graph for good.')];
  if (need) return h('div', null, ...head, h('p', { class: 'note' }, 'Nothing to review yet. Open Build and run the stages up to validate.'));
  if (!items.length) return h('div', null, ...head, h('p', { class: 'note' }, 'The queue is empty. Every fact has been accepted, is already known, was rejected or was dismissed.'));
  return h('div', null, ...head, h('ul', { class: 'list' }, items.map((f) => reviewCard(f))));
}

function reviewCard(f) {
  const unresolved = ['subject', 'object'].filter((end) => f[`${end}_match`] === 'unresolved');
  const fixes = unresolved.map((end) => {
    const type = f[`${end}_type`], name = f[end];
    const pickKey = `${f.key}:${end}`;
    const options = S.graph.nodes.filter((n) => n.type === type).sort((a, b) => a.name.localeCompare(b.name));
    const selId = `sel-${f.key.replace(/\W/g, '_')}-${end}`;
    const approve = btn('Approve alias', () => {
      const id = S.pick[pickKey];
      if (!id) return;
      reviewAction(f.key, () => api('/api/review/alias', { method: 'POST', body: { alias: name, type, id } }), `Saved "${name}" as ${id}.`);
    }, { primary: true, disabled: !S.pick[pickKey], busyKey: `rv:${f.key}`, fid: `ap-${pickKey}` });
    const select = h('select', { id: selId, 'data-fid': `sl-${pickKey}`, onchange: (e) => { S.pick[pickKey] = e.target.value; approve.disabled = !e.target.value || !!S.busy; } },
      h('option', { value: '' }, `Choose a ${type}`),
      options.map((n) => h('option', { value: n.id, selected: S.pick[pickKey] === n.id }, `${n.name} (${n.id})`)));
    return h('div', { class: 'fix' },
      h('label', { for: selId }, 'The name ', h('strong', null, `"${name}"`), ` is a ${type}, but no ${type} has that name or alias. This means`),
      h('div', { class: 'row' }, select, approve));
  });
  const owner = /^(conflicts with|only the)/.test(f.reason);
  return h('li', { class: 'rv' },
    h('div', { class: 'row between' }, triple(f), statusTag('review')),
    h('p', { class: 'cap' }, 'Why it is here, ', f.reason, '.'),
    f.evidence ? h('blockquote', null, f.evidence, h('div', { class: 'cap' }, `From ${f.doc}`)) : null,
    owner ? h('p', { class: 'cap' }, 'Ownership belongs to the service catalogue. A wiki page cannot change it. If the page is right, fix the catalogue, not the graph.') : null,
    ...fixes,
    h('div', { class: 'row' }, btn('Dismiss', () => reviewAction(f.key, () => api('/api/review/dismiss', { method: 'POST', body: { key: f.key } }), 'Dismissed.'), { busyKey: `rv:${f.key}`, fid: `dm-${f.key}` })));
}

// ---------------------------------------------------------------- VIEW 4, blast radius
function components() {
  const by = (t) => S.graph.nodes.filter((n) => n.type === t).sort((a, b) => a.name.localeCompare(b.name));
  return { Database: by('Database'), Service: by('Service') };
}

function setBlast(id) {
  S.blast.id = id; S.blast.rows = null; S.blast.error = null;
  if (S.step !== 'blast') return;
  queryImpact();
  renderPanel(); drawGraph();
}

function setDate(iso, announceIt = true) {
  if (!iso || iso < SCHEDULE_START || iso > SCHEDULE_END) return;
  S.date = iso;
  gx((g) => g.setDate(iso));
  renderLegend();
  $('#date').value = iso;
  const slider = $('#date-slider');
  if (slider) { slider.value = String(dayOffset(iso, SCHEDULE_START)); $('#date-out').textContent = fmtDay(iso); slider.setAttribute('aria-valuetext', fmtDay(iso)); }
  if (S.step === 'blast' && S.blast.id) {
    clearTimeout(blastTimer);
    blastTimer = setTimeout(queryImpact, 120);
  }
  if (announceIt) announce(`On-call date ${fmtDay(iso)}`);
}

async function queryImpact() {
  const id = S.blast.id;
  if (!id) return;
  const seq = ++blastSeq;
  S.blast.loading = true;
  try {
    const res = await api(`/api/impact?id=${encodeURIComponent(id)}&at=${encodeURIComponent(S.date)}`);
    if (seq !== blastSeq) return;
    S.blast.rows = res.rows; S.blast.cypher = res.cypher; S.blast.at = res.at; S.blast.error = null;
    announce(`${plural(res.rows.length, 'service')} affected on ${fmtDay(res.at)}`);
  } catch (e) {
    if (seq !== blastSeq) return;
    S.blast.rows = null; S.blast.error = e.message;
    notify(e.message, 'error');
  } finally {
    if (seq === blastSeq) { S.blast.loading = false; if (S.step === 'blast') { renderPanel(); applyGraphState(); } }
  }
}

function scheduleFor(teamIds) {
  const at = S.blast.at || S.date;
  return teamIds.map((t) => {
    const entries = S.graph.edges.filter((e) => e.relation === 'ON_CALL_FOR' && e.target === t)
      .sort((a, b) => (a.props.valid_from < b.props.valid_from ? -1 : 1));
    return { team: t, entries: entries.map((e) => ({ person: nodeName(e.source), from: e.props.valid_from, to: e.props.valid_to, active: e.props.valid_from <= at && at < e.props.valid_to })) };
  });
}

function viewBlast() {
  const comps = components();
  const b = S.blast;
  const offset = dayOffset(S.date || SCHEDULE_START, SCHEDULE_START);
  const hasDeps = S.graph.edges.some((e) => e.relation === 'DEPENDS_ON');
  const select = h('select', { id: 'comp', 'data-fid': 'comp', onchange: (e) => setBlast(e.target.value) },
    h('option', { value: '' }, 'Choose a Database or Service'),
    h('optgroup', { label: 'Databases' }, comps.Database.map((n) => h('option', { value: n.id, selected: b.id === n.id }, `${n.name} (${n.id})`))),
    h('optgroup', { label: 'Services' }, comps.Service.map((n) => h('option', { value: n.id, selected: b.id === n.id }, `${n.name} (${n.id})`))));
  const slider = h('input', {
    type: 'range', id: 'date-slider', class: 'slider', min: '0', max: String(dayOffset(SCHEDULE_END, SCHEDULE_START)), step: '1', value: String(offset),
    'aria-label': 'On-call date', 'aria-valuetext': fmtDay(S.date), oninput: (e) => setDate(addDays(SCHEDULE_START, Number(e.target.value)), false),
    onchange: (e) => announce(`On-call date ${fmtDay(addDays(SCHEDULE_START, Number(e.target.value)))}`),
  });
  const head = [
    h('h2', { id: 'panel-title' }, 'Blast radius'),
    h('p', { class: 'lede' }, 'If one component fails, which services stop working, who owns them, and who is on call for those teams on the chosen day. The query follows DEPENDS_ON edges backwards, one hop at a time.'),
    h('div', { class: 'box' },
      h('label', { for: 'comp' }, h('strong', null, 'Failing component')),
      h('div', { class: 'row' }, select,
        comps.Database.find((n) => n.id === 'orders-db') ? btn('Try Orders database', () => setBlast('orders-db'), { cls: 'small', fid: 'try-orders' }) : null),
      h('div', { style: 'height:10px' }),
      h('label', { for: 'date-slider' }, h('strong', null, 'On-call date '), h('span', { id: 'date-out' }, fmtDay(S.date))),
      slider,
      h('div', { class: 'tick' }, h('span', null, fmtDay(SCHEDULE_START, false)), h('span', null, fmtDay(SCHEDULE_END, false))),
      h('p', { class: 'cap' }, 'The date also sits in the top bar. Step through 7 and 8 December to see the Payments on-call person change.')),
  ];
  if (!S.graph.nodes.length) return h('div', null, ...head, h('p', { class: 'note' }, 'The graph is empty. Open Build and run the stages first.'));
  if (!b.id) return h('div', null, ...head, h('p', { class: 'note' }, hasDeps ? 'Pick a component in the list or click it on the graph.' : 'Pick a component. Services will show no dependants until the load stage has added DEPENDS_ON edges.'));
  if (b.error) return h('div', null, ...head, h('p', { class: 'note' }, `The query failed. ${b.error}`));
  if (!b.rows) return h('div', null, ...head, h('p', { class: 'note', role: 'status' }, 'Running the query.'));
  const rows = b.rows;
  const teams = [...new Set(rows.map((r) => r.team).filter(Boolean))];
  const sched = scheduleFor(teams);
  return h('div', null, ...head,
    h('p', { role: 'status' }, rows.length
      ? `${plural(rows.length, 'service')} depend on ${nodeName(b.id)}, directly or through other services, on ${fmtDay(b.at)}.`
      : `Nothing depends on ${nodeName(b.id)} yet.${hasDeps ? '' : ' Run the load stage to add DEPENDS_ON edges.'}`),
    rows.length ? table(['Service', 'Hops', 'Path', 'Team', 'On call'], rows.map((r) => {
      const tr = h('tr', { tabindex: '0' },
        h('td', null, h('div', null, r.name, h('span', { class: 'mono muted', style: 'display:block' }, r.service))),
        h('td', null, String(r.hops)),
        h('td', null, h('span', { class: 'path' }, r.path.map((id, i) => [i ? h('span', { 'aria-label': 'then' }, '→') : null, h('span', null, nodeName(id))]))),
        h('td', null, nodeName(r.team)),
        h('td', null, r.on_call.length ? r.on_call.join(', ') : tag('t-warn', 'Nobody scheduled')));
      const on = (v) => () => { tr.dataset.hover = v ? '1' : ''; G && G.focusRow(v ? r.path : null); };
      tr.addEventListener('mouseenter', on(true)); tr.addEventListener('mouseleave', on(false));
      tr.addEventListener('focus', on(true)); tr.addEventListener('blur', on(false));
      return tr;
    }), { caption: 'Services affected by the failing component' }) : null,
    sched.length ? box('On-call schedule for these teams',
      h('ul', { class: 'list' }, sched.map((s) => h('li', null, h('strong', null, nodeName(s.team)),
        h('ul', { class: 'list', style: 'margin-top:4px' }, s.entries.map((e) => h('li', { class: 'row' },
          `${e.person}, ${fmtDay(e.from, false)} to ${fmtDay(e.to, false)}`, e.active ? tag('t-ok', 'On call on this date') : null)))))),
      h('p', { class: 'cap' }, 'The end date is not included, so a handover happens on the day the next entry starts.')) : null,
    h('details', null, h('summary', null, 'Show the Cypher'),
      h('pre', { tabindex: '0', 'aria-label': 'Cypher query run by the Neo4j store' }, b.cypher),
      h('p', { class: 'cap' }, 'The Neo4j store runs this query with the component id and the date as parameters. The in-memory store does the same walk in Python.')));
}

// ---------------------------------------------------------------- VIEW 5, provenance
async function undoRun() {
  await act('undo', async () => {
    const run = S.status.run_id;
    if (!run) throw new Error('There is no run to undo. Run the load stage first.');
    gx((g) => g.markRemoving());
    await sleep(reduceMotion() ? 0 : 700);
    const res = await api('/api/undo-run', { method: 'POST' });
    S.status = res.status;
    await Promise.all([refreshGraph(), refreshFacts()]);
    if (S.edgeId && !edgeById(S.edgeId)) S.edgeId = null;
    S.blast.rows = null;
    S.busy = null;
    renderAll();
    notify(`Removed ${plural(res.result, 'edge')} from ${run}. The ${plural(S.graph.edges.length, 'edge')} from structured sources stay.`, 'ok');
  });
}

function viewProvenance() {
  const ex = S.graph.edges.filter(isExtracted), st = S.graph.edges.filter((e) => !isExtracted(e));
  const run = S.status && S.status.run_id;
  const item = (e) => h('li', null, h('button', {
    type: 'button', class: 'relbtn', 'aria-pressed': String(S.edgeId === e.id), 'data-fid': `edge-${e.id}`,
    onclick: () => { S.edgeId = e.id; G && G.selectEdge(e.id); renderPanel(); announce('Edge selected'); },
  }, entity(nodeName(e.source)), relTag(e.relation), entity(nodeName(e.target))));
  return h('div', null,
    h('h2', { id: 'panel-title' }, 'Provenance'),
    h('p', { class: 'lede' }, 'Every edge records where it came from. Edges read from text carry the document, the run, the sentence and the time. Edges from structured sources carry the source system, and on-call edges carry their dates.'),
    h('div', { id: 'inspector-panel-slot' }),
    box('Undo the current run',
      h('p', null, run ? `The current run is ${run}. Undoing it deletes the ${plural(ex.length, 'edge')} read from text, and the incident nodes only they used.` : 'There is no run to undo. Run the load stage in Build first.'),
      h('div', { class: 'row' }, btn('Undo the current run', undoRun, { primary: true, disabled: !run, busyKey: 'undo', fid: 'undo' })),
      h('p', { class: 'cap' }, 'Edges from the catalogue, the people directory and the on-call schedule stay, because they were not written by a run.')),
    box(`Edges read from text (${ex.length})`, ex.length ? h('ul', { class: 'list' }, ex.map(item)) : h('p', { class: 'muted' }, 'None in the graph.')),
    box(`Edges from structured sources (${st.length})`, st.length ? h('ul', { class: 'list' }, st.map(item)) : h('p', { class: 'muted' }, 'None in the graph. Run the catalogue stage first.')));
}

// ---------------------------------------------------------------- VIEW 6, ask
function checksList(checks) {
  return h('ul', { class: 'checks', 'aria-label': 'Guard checks' }, checks.map((c) => h('li', { class: c.ok ? 'pass' : 'fail' },
    h('span', { class: 'res' }, c.ok ? 'Pass' : 'Fail'),
    h('div', null, h('strong', null, c.name), h('div', { class: 'cap' }, c.detail)))));
}

function resultRows(rows) {
  if (!rows.length) return h('p', { class: 'note' }, 'The query ran and returned no rows.');
  const cols = [...new Set(rows.flatMap((r) => Object.keys(r)))];
  return table(cols, rows.map((r) => h('tr', null, cols.map((c) => h('td', null, r[c] == null ? '' : typeof r[c] === 'object' ? JSON.stringify(r[c]) : String(r[c]))))), { caption: 'Query results' });
}

async function doGuard(run = false) {
  await act('guard', async () => {
    const cy = S.guard.text;
    if (!cy.trim()) throw new Error('Type or pick a Cypher query first.');
    if (run) {
      const res = await api('/api/ask', { method: 'POST', body: { question: 'Query from the guard box', cypher: cy } });
      S.guard.run = res;
      S.guard.result = { cypher_final: res.cypher_final, checks: res.checks };
    } else {
      S.guard.result = await api('/api/guard', { method: 'POST', body: { cypher: cy } });
      S.guard.run = null;
    }
    S.busy = null;
    renderPanel();
    const bad = S.guard.result.checks.filter((c) => !c.ok);
    announce(bad.length ? `Blocked. Failed check, ${bad.map((c) => c.name).join(', ')}` : 'Every check passed');
  });
}

async function doAsk() {
  await act('ask', async () => {
    const q = S.ask.question.trim();
    if (!q) throw new Error('Type a question first.');
    S.ask.result = await api('/api/ask', { method: 'POST', body: { question: q } });
    S.busy = null;
    renderPanel();
  });
}

function viewAsk() {
  const st = S.status || {};
  const canAsk = st.store === 'neo4j' && st.live_llm;
  const missing = [];
  if (st.store !== 'neo4j') missing.push('Neo4j (run docker compose up -d and set NEO4J_URI in .env)');
  if (!st.live_llm) missing.push('a GOOGLE_API_KEY or GEMINI_API_KEY in .env');
  const qInput = h('input', { type: 'text', id: 'q', 'data-fid': 'q', value: S.ask.question, placeholder: 'Ask about the graph',
    oninput: (e) => { S.ask.question = e.target.value; }, onkeydown: (e) => { if (e.key === 'Enter' && canAsk) doAsk(); } });
  const gArea = h('textarea', { id: 'gq', 'data-fid': 'gq', spellcheck: 'false', 'aria-describedby': 'g-help', oninput: (e) => { S.guard.text = e.target.value; } });
  gArea.value = S.guard.text;
  const r = S.ask.result;
  const g = S.guard.result;
  return h('div', null,
    h('h2', { id: 'panel-title' }, 'Ask in plain English'),
    h('p', { class: 'lede' }, 'A model writes Cypher from your question. It sees the ontology and never the data. The query then passes through a guard, and every check is shown, so you can see which one stops a bad query.'),
    box('Example questions',
      h('div', { class: 'chips' }, ASK_EXAMPLES.map((ex, i) => h('button', {
        type: 'button', class: 'chip', 'data-fid': `ex-${i}`,
        onclick: () => { S.ask.question = ex.q; S.ask.example = i; S.guard.text = ex.cypher; S.guard.note = `Hand-written example of the Cypher a model could return for "${ex.q}"`; S.guard.result = null; S.guard.run = null; S.ask.result = null; renderPanel(); announce('Question and example Cypher filled in'); },
      }, ex.q))),
      h('label', { for: 'q' }, h('strong', null, 'Your question')),
      h('div', { style: 'height:4px' }),
      qInput,
      h('div', { style: 'height:8px' }),
      h('div', { class: 'row' }, btn('Ask', doAsk, { primary: true, disabled: !canAsk, busyKey: 'ask', fid: 'ask' }),
        canAsk ? null : h('span', { class: 'cap', id: 'ask-why' }, `Asking needs ${missing.join(' and ')}.`))),
    r ? askResult(r) : null,
    box('Test the guard',
      h('p', null, 'Type Cypher or pick an example. The guard checks it without running it.'),
      h('div', { class: 'chips', role: 'group', 'aria-label': 'Example queries' }, GUARD_EXAMPLES.map((ex) => h('button', {
        type: 'button', class: 'chip', 'data-fid': `gx-${ex.label}`,
        onclick: () => { S.guard.text = ex.cypher; S.guard.note = ''; gArea.value = ex.cypher; doGuard(); },
      }, ex.label))),
      h('div', { style: 'height:8px' }),
      h('label', { for: 'gq', class: 'sr-only' }, 'Cypher to test'),
      gArea,
      S.guard.note ? h('p', { class: 'cap' }, S.guard.note) : null,
      h('p', { class: 'cap', id: 'g-help' }, st.store === 'neo4j'
        ? 'Neo4j is connected, so a last check asks the database to EXPLAIN the query and confirm it is read only.'
        : 'No database is connected, so the guard runs its four text checks only. With Neo4j connected, a fifth check asks the database to EXPLAIN the query.'),
      h('div', { class: 'row' }, btn('Test the guard', () => doGuard(false), { primary: true, busyKey: 'guard', fid: 'guard-go' }),
        st.store === 'neo4j' ? btn('Guard and run', () => doGuard(true), { busyKey: 'guard', fid: 'guard-run' }) : null),
      g ? h('div', { class: 'out', role: 'region', 'aria-label': 'Guard result' },
        h('div', { style: 'height:8px' }),
        checksList(g.checks),
        g.cypher_final
          ? h('div', null, h('h4', { style: 'margin-top:10px' }, 'Final query, ready to run'), h('pre', { tabindex: '0' }, g.cypher_final))
          : h('p', { class: 'note t-bad', style: 'margin-top:10px;border-color:var(--bad)' }, 'Blocked. Nothing would run.'),
        S.guard.run && S.guard.run.cypher_final ? resultBlock(S.guard.run) : null) : null));
}

function resultBlock(r) {
  return h('div', null, h('h4', { style: 'margin-top:10px' }, 'Result rows'), r.error ? h('p', { class: 'note' }, r.error) : resultRows(r.rows));
}

function askResult(r) {
  return box('Answer',
    h('h4', null, 'Cypher the model wrote'), h('pre', { tabindex: '0' }, r.cypher_raw),
    h('h4', { style: 'margin-top:10px' }, 'Guard checks'), checksList(r.checks),
    h('h4', { style: 'margin-top:10px' }, 'Final query'),
    r.cypher_final ? h('pre', { tabindex: '0' }, r.cypher_final) : h('p', { class: 'note' }, 'Blocked. Nothing ran.'),
    r.error ? h('p', { class: 'note' }, r.error) : null,
    r.cypher_final && !r.error ? [h('h4', { style: 'margin-top:10px' }, 'Result rows'), resultRows(r.rows)] : null);
}

const VIEWS = { ontology: viewOntology, build: viewBuild, review: viewReview, blast: viewBlast, provenance: viewProvenance, ask: viewAsk };

// ---------------------------------------------------------------- theme + init
function setupTheme() {
  const btnEl = $('#theme');
  const sync = () => {
    const dark = document.documentElement.dataset.theme === 'dark';
    btnEl.textContent = dark ? 'Light theme' : 'Dark theme';
    btnEl.setAttribute('aria-pressed', String(dark));
  };
  sync();
  btnEl.addEventListener('click', () => {
    const dark = document.documentElement.dataset.theme !== 'dark';
    document.documentElement.dataset.theme = dark ? 'dark' : 'light';
    try { localStorage.setItem('kg-theme', dark ? 'dark' : 'light'); } catch (e) { /* storage blocked, the choice lasts for this visit */ }
    sync();
    gx((g) => g.restyle());
    announce(dark ? 'Dark theme' : 'Light theme');
  });
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', (e) => {
    let saved = null;
    try { saved = localStorage.getItem('kg-theme'); } catch (err) { /* ignore */ }
    if (saved) return;
    document.documentElement.dataset.theme = e.matches ? 'dark' : 'light';
    sync();
    gx((g) => g.restyle());
  });
}

async function init() {
  setupTheme();
  try {
    G = createGraph($('#cy'), { onEdge: onGraphEdge, onNode: onGraphNode, onBackground: () => { if (G.mode() === 'instances' && S.edgeId) { S.edgeId = null; G.selectEdge(null); renderInspector(); if (S.step === 'provenance') renderPanel(); } }, onRelayout: () => applyGraphState() });
  } catch (e) {
    G = null;
    $('#graph-empty').hidden = false;
    $('#graph-empty').replaceChildren(h('p', null, e.message));
  }
  $('#fit').addEventListener('click', () => gx((g) => g.fit()));
  $('#date').addEventListener('change', (e) => {
    if (!e.target.value || e.target.value < SCHEDULE_START || e.target.value > SCHEDULE_END) {
      notify(`The on-call schedule covers ${fmtDay(SCHEDULE_START)} to ${fmtDay(SCHEDULE_END)}. Pick a date in that range.`, 'error');
      e.target.value = S.date;
      return;
    }
    setDate(e.target.value);
  });
  renderTabs();
  const tasks = {
    status: api('/api/status'), ontology: api('/api/ontology'), documents: api('/api/documents'),
    facts: api('/api/facts'), graph: api('/api/graph'),
  };
  const errors = [];
  for (const [k, p] of Object.entries(tasks)) {
    try {
      const v = await p;
      if (k === 'status') S.status = v;
      else if (k === 'ontology') S.ontology = v;
      else if (k === 'documents') S.documents = v.documents;
      else if (k === 'facts') S.facts = v.facts;
      else S.graph = v;
    } catch (e) { errors.push(`${k}, ${e.message}`); }
  }
  S.date = (S.status && S.status.demo_date) || '2026-12-10';
  $('#date').value = S.date;
  renderAll();
  if (errors.length) {
    notify(`Some data could not be loaded. ${errors.join('. ')}`, 'error',
      h('button', { type: 'button', class: 'btn small', onclick: () => location.reload() }, 'Retry'));
  }
  window.__kgGraph = G; // read-only handle for the browser test harness
  document.body.dataset.ready = '1';
}

init();
