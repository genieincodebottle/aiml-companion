/* The one graph canvas. It draws either the ontology (classes) or the loaded
   graph (nodes), and answers highlight calls from the step panels.

   Node positions are computed, not simulated, so adding edges never moves a
   node. Wide screens use one column per class, narrow screens one row per class.
   Classes: Person, Team, Service, Database, Incident (and Component, only in
   the ontology view). */

export const CLASS_ORDER = ['Person', 'Team', 'Service', 'Database', 'Incident'];
export const CLASS_VAR = {
  Service: '--c-service', Database: '--c-database', Team: '--c-team',
  Person: '--c-person', Incident: '--c-incident', Component: '--c-component',
};
export const CLASS_MEANING = {
  Service: 'runs code and can fail',
  Database: 'stores data a service reads or writes',
  Team: 'owns services',
  Person: 'belongs to a team, may be on call',
  Incident: 'a failure written up in a postmortem',
  Component: 'parent of Service and Database',
};
export const REL_VAR = {
  DEPENDS_ON: '--r-depends', OWNED_BY: '--r-owned', MEMBER_OF: '--r-member',
  ON_CALL_FOR: '--r-oncall', AFFECTED: '--r-affected',
};

// A demo-friendly order inside each class. It keeps the dependency lines short
// for the sample data. Ids that are not listed fall back to alphabetical order.
const PREFERRED = [
  'payments-service', 'checkout-service', 'web-frontend', 'search-service',
  'payments', 'checkout', 'web', 'search',
  'ravi', 'tom', 'asha', 'mei', 'leo',
  'orders-db', 'catalog-db',
];
const rank = (id) => { const i = PREFERRED.indexOf(id); return i === -1 ? 1000 : i; };
const byRank = (a, b) => rank(a.id) - rank(b.id) || a.id.localeCompare(b.id);

const PER_ROW_LIMIT = { Person: 5, Team: 4, Service: 3, Database: 3, Incident: 3 };
const X_GAP_NARROW = { Person: 64, Team: 84, Service: 124, Database: 124, Incident: 124 };

export function instancePositions(nodes, edges, narrow) {
  const groups = {};
  for (const c of CLASS_ORDER) groups[c] = [];
  for (const n of nodes) (groups[n.type] || (groups[n.type] = [])).push(n);
  for (const c of Object.keys(groups)) groups[c].sort(byRank);
  const pos = {};
  if (!narrow) {
    const ROWH = 76;
    // Row units. People take consecutive rows, a team sits at the mean row of its
    // members and a service on the row of its owning team, so ownership lines stay short.
    const row = {};
    (groups.Person || []).forEach((n, i) => { row[n.id] = i; });
    const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
    const anchored = (list, rel, fromType) => list.map((n) => {
      const ys = edges.filter((e) => e.relation === rel && (fromType === 'in' ? e.target === n.id : e.source === n.id))
        .map((e) => row[fromType === 'in' ? e.source : e.target]).filter((v) => v != null);
      return ys.length ? mean(ys) : null;
    });
    const settle = (list, desired) => {
      // fall back to "below everything so far" for nodes with no anchor, then keep one row apart
      let floor = Math.max(-1, ...Object.values(row)) ;
      const want = list.map((n, i) => (desired[i] != null ? desired[i] : (floor += 1)));
      const order = list.map((n, i) => i).sort((a, b) => want[a] - want[b] || a - b);
      let prev = -Infinity;
      for (const i of order) { const y = Math.max(want[i], prev + 1); row[list[i].id] = y; prev = y; }
    };
    settle(groups.Team || [], anchored(groups.Team || [], 'MEMBER_OF', 'in'));
    settle(groups.Service || [], anchored(groups.Service || [], 'OWNED_BY', 'out'));
    const svc = (groups.Service || []).map((n) => row[n.id]);
    const lo = svc.length ? Math.min(...svc) : 0, span = svc.length ? Math.max(...svc) - lo : 0;
    const dbs = groups.Database || [];
    settle(dbs, dbs.map((n, i) => lo + (i + 0.5) * (Math.max(span, dbs.length - 1) / dbs.length)));
    // Incidents sit above the Database column, so the canvas needs no fifth column.
    const top = Math.min(0, ...Object.values(row));
    (groups.Incident || []).forEach((n, i) => { row[n.id] = top - 1.3 - i; });
    const all = Object.values(row);
    const mid = all.length ? (Math.min(...all) + Math.max(...all)) / 2 : 0;
    const X = { Person: 0, Team: 175, Service: 365, Database: 585, Incident: 585 };
    CLASS_ORDER.forEach((c) => {
      (groups[c] || []).forEach((n) => {
        pos[n.id] = { x: X[c], y: ((row[n.id] != null ? row[n.id] : 0) - mid) * ROWH };
      });
    });
    return pos;
  }
  let y = 0;
  for (const c of CLASS_ORDER) {
    const list = groups[c] || [];
    if (!list.length) continue;
    const rows = Math.ceil(list.length / PER_ROW_LIMIT[c]);
    const perRow = Math.ceil(list.length / rows);
    list.forEach((n, i) => {
      const r = Math.floor(i / perRow), j = i % perRow;
      const inThisRow = Math.min(perRow, list.length - r * perRow);
      pos[n.id] = { x: (j - (inThisRow - 1) / 2) * X_GAP_NARROW[c], y: y + r * 54 };
    });
    y += rows * 54 + 22;
  }
  return pos;
}

function ontologyPositions(narrow) {
  if (!narrow) {
    const X = 156, Y = 112;
    return {
      Person: { x: 0, y: 0 }, Team: { x: 1.35 * X, y: 0 }, Service: { x: 2.7 * X, y: 0 },
      Database: { x: 4.05 * X, y: 0 }, Component: { x: 3.4 * X, y: -Y }, Incident: { x: 1.35 * X, y: -Y },
    };
  }
  return {
    Component: { x: 0, y: 0 }, Incident: { x: 128, y: 0 },
    Service: { x: -78, y: 96 }, Database: { x: 78, y: 96 },
    Team: { x: -78, y: 210 }, Person: { x: 78, y: 210 },
  };
}

const FONT_PX = 13, MAX_TEXT = 120, LINE = 16;
let measureCtx = null;
/** Node size from its label. Cytoscape's own 'label' sizing is deprecated, so measure here. */
export function measureLabel(label, fontFamily) {
  if (!measureCtx) measureCtx = document.createElement('canvas').getContext('2d');
  measureCtx.font = `600 ${FONT_PX}px ${fontFamily || 'sans-serif'}`;
  let widest = 0, lines = 0;
  for (const para of String(label).split('\n')) {
    let line = '';
    for (const word of para.split(/\s+/)) {
      const next = line ? `${line} ${word}` : word;
      if (line && measureCtx.measureText(next).width > MAX_TEXT) {
        widest = Math.max(widest, measureCtx.measureText(line).width); lines += 1; line = word;
      } else line = next;
    }
    widest = Math.max(widest, measureCtx.measureText(line).width); lines += 1;
  }
  return { w: Math.max(44, Math.ceil(Math.min(widest, MAX_TEXT + 40)) + 18), h: Math.max(28, lines * LINE + 14) };
}

function readTheme() {
  const cs = getComputedStyle(document.documentElement);
  const v = (n) => cs.getPropertyValue(n).trim();
  const t = {
    ink: v('--ink'), ink2: v('--ink2'), card: v('--card'), cardAlt: v('--card-alt'),
    border: v('--border-strong'), ok: v('--ok'), accent: v('--accent'), onFill: v('--c-on-fill'),
    font: v('--font'), cls: {}, rel: {},
  };
  for (const [k, name] of Object.entries(CLASS_VAR)) t.cls[k] = v(name);
  for (const [k, name] of Object.entries(REL_VAR)) t.rel[k] = v(name);
  return t;
}

function buildStyle(t, reduceMotion, narrow) {
  const dur = reduceMotion ? 0 : 180;
  const st = [
    { selector: 'node', style: {
      shape: 'round-rectangle', 'corner-radius': 4, width: 'data(w)', height: 'data(h)',
      padding: '7px', label: 'data(label)', 'text-wrap': 'wrap', 'text-max-width': `${MAX_TEXT}px`,
      'text-valign': 'center', 'text-halign': 'center', 'font-size': 13, 'font-family': t.font,
      'font-weight': 600, color: t.onFill, 'background-color': t.cls.Component,
      'border-width': 1.5, 'border-color': t.ink2, 'min-width': 44, 'min-height': 28,
      'transition-property': 'opacity', 'transition-duration': dur,
      'underlay-opacity': 0, 'underlay-padding': 7, 'underlay-shape': 'round-rectangle',
    } },
    { selector: 'edge', style: {
      width: 2, 'curve-style': 'bezier', 'control-point-step-size': 46,
      'line-color': t.ink2, 'target-arrow-color': t.ink2, 'target-arrow-shape': 'triangle', 'arrow-scale': 1.1,
      label: 'data(label)', 'font-size': 12, 'font-family': t.font, color: t.ink,
      'text-rotation': 'autorotate', 'text-background-color': t.cardAlt, 'text-background-opacity': 0.92,
      'text-background-padding': '2px', 'text-background-shape': 'roundrectangle',
      'overlay-padding': 7, 'underlay-opacity': 0, 'underlay-padding': 6,
      'transition-property': 'opacity', 'transition-duration': dur,
    } },
    { selector: 'edge[kind = "isa"]', style: {
      'line-style': 'dashed', 'line-dash-pattern': [6, 4], 'target-arrow-fill': 'hollow',
      'line-color': t.ink2, 'target-arrow-color': t.ink2, width: 1.8,
    } },
  ];
  for (const [cls, col] of Object.entries(t.cls)) {
    st.push({ selector: `node[type = "${cls}"]`, style: { 'background-color': col, 'border-color': col } });
  }
  st.push({ selector: 'node[type = "Component"]', style: {
    'background-color': t.cardAlt, color: t.ink, 'border-style': 'dashed', 'border-width': 2,
    'border-color': t.cls.Component,
  } });
  for (const [rel, col] of Object.entries(t.rel)) {
    st.push({ selector: `edge[relation = "${rel}"][kind != "isa"]`, style: { 'line-color': col, 'target-arrow-color': col } });
  }
  // Person edges run in parallel into each team, so their labels pile up. The legend colour
  // names them, and the label shows when the edge is hovered, selected or on the blast path.
  st.push({ selector: 'edge[kind = "data"][relation = "MEMBER_OF"], edge[kind = "data"][relation = "ON_CALL_FOR"], edge[?short]', style: { label: '' } },
    { selector: 'edge.hover[!short], edge.sel[!short], edge.path[!short], edge.link[!short], edge.focus[!short]', style: { label: 'data(label)', 'z-index': 40 } });
  if (narrow) {
    // On a phone the edges between rows are too short for any label, so only a hovered or selected edge shows one.
    st.push({ selector: 'edge[kind = "data"]', style: { label: '' } },
      { selector: 'edge.hover, edge.sel', style: { label: 'data(label)' } });
  }
  st.push(
    // structured-source edges, in the provenance step
    { selector: 'edge.quiet', style: { opacity: 0.4, width: 1.5 } },
    { selector: 'edge.off', style: { 'line-style': 'dashed', 'line-dash-pattern': [5, 5], opacity: 0.35 } },
    { selector: '.dim', style: { opacity: 0.14 } },
    { selector: 'node.origin', style: { 'border-width': 4, 'border-color': t.ink, 'border-style': 'double' } },
    { selector: 'node.hop1', style: { 'border-width': 4, 'border-color': t.ok, 'underlay-color': t.ok, 'underlay-opacity': 0.4 } },
    { selector: 'node.hop2', style: { 'border-width': 4, 'border-color': t.ok, 'underlay-color': t.ok, 'underlay-opacity': 0.24 } },
    { selector: 'node.hop3', style: { 'border-width': 4, 'border-color': t.ok, 'underlay-color': t.ok, 'underlay-opacity': 0.12 } },
    { selector: 'node.related', style: { 'border-width': 2.5, 'border-color': t.ink } },
    { selector: 'node.oncall', style: { 'border-width': 4, 'border-color': t.ink, 'underlay-color': t.ink, 'underlay-opacity': 0.2 } },
    { selector: 'edge.path', style: { 'line-color': t.ok, 'target-arrow-color': t.ok, width: 4.5, 'z-index': 20 } },
    { selector: 'edge.link', style: { width: 3, 'z-index': 10 } },
    { selector: 'edge.focus', style: { width: 6, 'underlay-color': t.ok, 'underlay-opacity': 0.3 } },
    { selector: 'node.focus', style: { 'underlay-color': t.ok, 'underlay-opacity': 0.5 } },
    { selector: 'edge.added', style: { 'line-color': t.ok, 'target-arrow-color': t.ok, width: 5, 'underlay-color': t.ok, 'underlay-opacity': 0.3, 'z-index': 20 } },
    { selector: 'edge.removing', style: { 'line-style': 'dotted', opacity: 0.3 } },
    { selector: 'edge.sel', style: { width: 5, 'underlay-color': t.accent, 'underlay-opacity': 0.45, 'z-index': 30 } },
    { selector: 'node.pick', style: { 'border-width': 4, 'border-color': t.ink } },
  );
  return st;
}

export function createGraph(el, handlers) {
  if (typeof window.cytoscape === 'undefined') {
    throw new Error('The graph library did not load from the CDN. The lists in the step panel still work.');
  }
  const mqNarrow = window.matchMedia('(max-width: 960px)');
  const mqMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  let theme = readTheme();
  const cy = window.cytoscape({
    container: el, elements: [], style: buildStyle(theme, mqMotion.matches, mqNarrow.matches),
    layout: { name: 'preset' }, minZoom: 0.25, maxZoom: 2.5,
    boxSelectionEnabled: false, autounselectify: true,
  });
  const state = { at: null, mode: 'instances', ontology: null, data: { nodes: [], edges: [] }, byKey: new Map(), timers: new Set() };

  const nid = (id) => `n:${id}`;
  const eid = (id) => `e:${id}`;

  function restyle() {
    theme = readTheme();
    cy.style(buildStyle(theme, mqMotion.matches, mqNarrow.matches));
  }

  function fit() {
    cy.resize();
    if (!cy.elements().length) return;
    cy.fit(cy.elements(), mqNarrow.matches ? 8 : 14);
    if (cy.zoom() > 1.15) { cy.zoom(1.15); cy.center(); }
  }

  function applyDate() {
    cy.edges().forEach((e) => {
      const out = e.data('relation') === 'ON_CALL_FOR' && !!state.at && !!e.data('vf') && !(e.data('vf') <= state.at && state.at < e.data('vt'));
      e.toggleClass('off', out);
    });
  }

  function drawInstances() {
    const { nodes, edges } = state.data;
    const pos = instancePositions(nodes, edges, mqNarrow.matches);
    cy.batch(() => {
      cy.elements().remove();
      cy.add(nodes.map((n) => ({
        group: 'nodes',
        data: { id: nid(n.id), raw: n.id, type: n.type, label: n.name, base: n.name, ...measureLabel(n.name, theme.font) },
        position: pos[n.id] || { x: 0, y: 0 },
      })));
      state.byKey = new Map();
      for (const e of edges) {
        if (!cy.getElementById(nid(e.source)).length || !cy.getElementById(nid(e.target)).length) continue;
        const k = `${e.source}|${e.relation}|${e.target}`;
        const pa = pos[e.source] || { x: 0, y: 0 }, pb = pos[e.target] || { x: 0, y: 0 };
        const sameColumn = Math.abs(pa.x - pb.x) < 30 && Math.abs(pa.y - pb.y) < 110 && !mqNarrow.matches;
        cy.add({ group: 'edges', data: {
          id: eid(e.id), raw: e.id, source: nid(e.source), target: nid(e.target), s: e.source, t: e.target,
          relation: e.relation, label: e.relation, kind: 'data', extracted: !!(e.props && e.props.run),
          short: sameColumn, vf: e.props && e.props.valid_from, vt: e.props && e.props.valid_to,
        } });
        if (!state.byKey.has(k)) state.byKey.set(k, []);
        state.byKey.get(k).push(eid(e.id));
      }
    });
    cy.userPanningEnabled(true);
    applyDate();
  }

  function drawOntology() {
    const o = state.ontology;
    const pos = ontologyPositions(mqNarrow.matches);
    cy.batch(() => {
      cy.elements().remove();
      cy.add(o.classes.map((c) => ({
        group: 'nodes', data: { id: nid(c.name), raw: c.name, type: c.name, label: c.name, base: c.name, ...measureLabel(c.name, theme.font) },
        position: pos[c.name] || { x: 0, y: 0 },
      })));
      for (const c of o.classes) {
        if (c.parent) cy.add({ group: 'edges', data: {
          id: `isa:${c.name}`, raw: `isa:${c.name}`, source: nid(c.name), target: nid(c.parent),
          relation: 'is a', label: 'is a', kind: 'isa' } });
      }
      for (const r of o.relations) {
        cy.add({ group: 'edges', data: {
          id: `rel:${r.name}`, raw: r.name, source: nid(r.domain), target: nid(r.range),
          relation: r.name, label: r.name, kind: 'rel' } });
      }
    });
  }

  function redraw() {
    if (state.mode === 'ontology' && state.ontology) drawOntology(); else drawInstances();
    fit();
  }

  cy.on('tap', 'edge', (evt) => handlers.onEdge && handlers.onEdge(evt.target.data()));
  cy.on('tap', 'node', (evt) => handlers.onNode && handlers.onNode(evt.target.data()));
  cy.on('tap', (evt) => { if (evt.target === cy && handlers.onBackground) handlers.onBackground(); });
  cy.on('mouseover', 'node, edge', (evt) => { el.style.cursor = 'pointer'; if (evt.target.isEdge()) evt.target.addClass('hover'); });
  cy.on('mouseout', 'node, edge', (evt) => { el.style.cursor = ''; if (evt.target.isEdge()) evt.target.removeClass('hover'); });

  // Redraw when the layout switches between columns and rows, and when the box changes size.
  mqNarrow.addEventListener('change', () => { restyle(); redraw(); handlers.onRelayout && handlers.onRelayout(); });
  mqMotion.addEventListener('change', restyle);
  let raf = 0;
  new ResizeObserver(() => {
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(() => { fit(); });
  }).observe(el);

  const setLabel = (n, text) => n.data({ label: text, ...measureLabel(text, theme.font) });
  const clearTimers = () => { state.timers.forEach(clearTimeout); state.timers.clear(); };

  return {
    isNarrow: () => mqNarrow.matches,
    reducedMotion: () => mqMotion.matches,
    restyle,
    fit,
    mode: () => state.mode,
    showOntology(onto) {
      state.mode = 'ontology'; state.ontology = onto; redraw();
    },
    showInstances(data) {
      state.mode = 'instances'; state.data = data; redraw();
    },
    setDate(iso) { state.at = iso; applyDate(); },
    clearFocus() {
      cy.elements().removeClass('dim origin hop1 hop2 hop3 path link related oncall focus quiet pick');
      cy.nodes().forEach((n) => setLabel(n, n.data('base')));
    },
    clearSelection() { cy.elements().removeClass('sel'); },
    selectEdge(rawId) {
      cy.elements().removeClass('sel');
      if (rawId == null) return;
      const id = state.mode === 'ontology' ? (rawId.startsWith('isa:') ? rawId : `rel:${rawId}`) : eid(rawId);
      cy.getElementById(id).addClass('sel');
    },
    pickNode(rawId) {
      cy.nodes().removeClass('pick');
      if (rawId) cy.getElementById(nid(rawId)).addClass('pick');
    },
    /* Blast radius. rows come from /api/impact, graph from /api/graph. */
    blast({ origin, rows, graph, at }) {
      this.clearFocus();
      cy.elements().addClass('dim');
      const lift = (ele, ...cls) => { ele.removeClass('dim'); cls.forEach((c) => ele.addClass(c)); };
      const o = cy.getElementById(nid(origin));
      lift(o, 'origin'); setLabel(o, `${o.data('base')}\nfailing`);
      const nameToId = new Map(graph.nodes.map((n) => [n.name, n.id]));
      const dayOk = (p) => p.valid_from <= at && at < p.valid_to;
      for (const r of rows) {
        const cls = r.hops === 1 ? 'hop1' : r.hops === 2 ? 'hop2' : 'hop3';
        const n = cy.getElementById(nid(r.service));
        lift(n, cls); setLabel(n, `${n.data('base')}\nhop ${r.hops}`);
        for (let i = 0; i < r.path.length - 1; i++) {
          for (const id of state.byKey.get(`${r.path[i + 1]}|DEPENDS_ON|${r.path[i]}`) || []) lift(cy.getElementById(id), 'path');
        }
        if (r.team) {
          lift(cy.getElementById(nid(r.team)), 'related');
          for (const id of state.byKey.get(`${r.service}|OWNED_BY|${r.team}`) || []) lift(cy.getElementById(id), 'link');
          for (const name of r.on_call) {
            const pid = nameToId.get(name);
            if (!pid) continue;
            lift(cy.getElementById(nid(pid)), 'oncall');
            for (const e of graph.edges) {
              if (e.relation === 'ON_CALL_FOR' && e.source === pid && e.target === r.team && dayOk(e.props)) {
                lift(cy.getElementById(eid(e.id)), 'link');
              }
            }
          }
        }
      }
    },
    focusRow(path) {
      cy.elements().removeClass('focus');
      if (!path) return;
      path.forEach((id) => cy.getElementById(nid(id)).addClass('focus'));
      for (let i = 0; i < path.length - 1; i++) {
        for (const id of state.byKey.get(`${path[i + 1]}|DEPENDS_ON|${path[i]}`) || []) cy.getElementById(id).addClass('focus');
      }
    },
    /* Provenance step: fade the structured edges, keep the extracted ones strong. */
    quietStructured() {
      this.clearFocus();
      cy.edges().forEach((e) => { if (!e.data('extracted')) e.addClass('quiet'); });
    },
    markAdded(ids, ms = 3000) {
      cy.elements().removeClass('added');
      ids.forEach((i) => cy.getElementById(eid(i)).addClass('added'));
      clearTimers();
      const t = setTimeout(() => { cy.elements().removeClass('added'); state.timers.delete(t); }, ms);
      state.timers.add(t);
    },
    markRemoving() { cy.edges().filter((e) => e.data('extracted')).addClass('removing'); },
    edgeCount: () => cy.edges().length,
    nodeCount: () => cy.nodes().length,
    // for the test harness: the screen position of an edge midpoint or a node
    _edgeMid(rawId) {
      const id = state.mode === 'ontology' ? (rawId.startsWith('isa:') ? rawId : `rel:${rawId}`) : eid(rawId);
      const e = cy.getElementById(id);
      return e.length ? e.renderedMidpoint() : null;
    },
    _nodePos(rawId) { const n = cy.getElementById(nid(rawId)); return n.length ? n.renderedPosition() : null; },
    _style: (kind, rawId, prop) => { const e = cy.getElementById(kind === 'node' ? nid(rawId) : eid(rawId)); return e.length ? e.style(prop) : null; },
    _count: (cls) => cy.elements(`.${cls}`).length,
    _classes(kind, rawId) {
      const e = cy.getElementById(kind === 'node' ? nid(rawId) : eid(rawId));
      return e.length ? e.classes() : null;
    },
  };
}
