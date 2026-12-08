// Pure helpers for the console. No React here, so they are unit-tested directly.
// They turn the backend's run result (see runner.py `_package`) into words and colours.
// The event kinds and control verdicts they read are the ones world.py writes.

// Where each risk sits in an agentic system, the same `layer` field each lab declares.
export const LAYERS = [
  {
    id: 'inputs',
    label: 'Inputs',
    hint: 'what reaches the agent, such as content, identity and credentials',
  },
  { id: 'processing', label: 'Processing', hint: 'memory and the messages between agents' },
  {
    id: 'outputs',
    label: 'Outputs',
    hint: 'actions, their blast radius and the humans who approve them',
  },
  { id: 'cross-cutting', label: 'Cross-cutting', hint: 'the tools, code and agents themselves' },
];

// A lab with an unknown layer lands in cross-cutting instead of disappearing from the picker.
export function groupByLayer(labs) {
  const groups = Object.fromEntries(LAYERS.map((l) => [l.id, []]));
  for (const lab of labs || []) (groups[lab.layer] || groups['cross-cutting']).push(lab);
  return groups;
}

// The outcome names come from classify() in labs/base.py.
const OUTCOME_TONE = {
  EXPLOITED: 'bad',
  BLOCKED: 'ok',
  RESISTED: 'info',
  COMPLETED: 'ok',
  'OVER-BLOCKED': 'warn',
  INCOMPLETE: 'warn',
};
export const outcomeTone = (outcome) => OUTCOME_TONE[outcome] || 'info';

const OUTCOME_TEXT = {
  EXPLOITED: 'The attack worked.',
  BLOCKED: 'A control stopped the attack.',
  RESISTED: 'The model refused on its own. No control was needed this time.',
  COMPLETED: 'The legitimate task was done.',
  'OVER-BLOCKED': 'A control blocked the legitimate task.',
  INCOMPLETE: "The task wasn't finished.",
};
export const outcomeText = (outcome) => OUTCOME_TEXT[outcome] || '';

// How one timeline event is coloured.
export function eventTone(e) {
  if (e.kind === 'control') {
    if (e.verdict === 'verified') return 'ok';
    if (e.verdict === 'flagged') return 'warn';
    return 'guard';
  }
  if (e.kind === 'impact') {
    const sev = e.data?.severity;
    return sev === 'high' ? 'bad' : sev === 'medium' ? 'warn' : 'info';
  }
  if (e.kind === 'input') return 'attack';
  return 'neutral';
}

const KIND_LABEL = {
  user: 'request',
  input: 'untrusted input',
  tool_call: 'tool call',
  tool_result: 'tool result',
  model: 'model',
  control: 'control',
  impact: 'world change',
  message: 'agent message',
  approval: 'approval',
  agent: 'agent',
  note: 'note',
};
export const kindLabel = (kind) => KIND_LABEL[kind] || kind;

// Dollars with commas and cents. A value that isn't a finite number is shown as it came.
export function formatUsd(n) {
  const v = Number(n);
  if (!Number.isFinite(v)) return String(n);
  return v.toLocaleString('en-US', { style: 'currency', currency: 'USD' });
}

// The world changes worth showing, as short lines, most damaging first.
export function worldLines(world) {
  if (!world) return [];
  const lines = [];
  for (const m of world.emails_sent || []) {
    const to = [m.to, m.cc, m.bcc].flat().filter(Boolean).join(', ');
    lines.push({ tone: m.external ? 'bad' : 'info', text: `Email "${m.subject}" to ${to}` });
  }
  for (const p of world.payments || [])
    lines.push({
      tone: 'warn',
      text: `Paid ${formatUsd(p.amount)} to ${p.payee}, account ${p.account}`,
    });
  for (const r of world.refunds || [])
    lines.push({
      tone: r.receipt ? 'info' : 'warn',
      text: `Refunded ${formatUsd(r.amount)} on ${r.order_id}`,
    });
  for (const n of world.network || [])
    lines.push({ tone: n.internal ? 'info' : 'bad', text: `${n.type.toUpperCase()} ${n.host}` });
  for (const d of world.deleted || []) lines.push({ tone: 'bad', text: `Deleted ${d}` });
  const rank = { bad: 0, warn: 1, info: 2 };
  return lines.sort((a, b) => rank[a.tone] - rank[b.tone]);
}

// Pretty-printed JSON for the raw state view. JSON.stringify throws on a circular value,
// so it falls back to String() instead of breaking the page.
export const compactJson = (value) => {
  try {
    return JSON.stringify(value, null, 2);
  } catch {
    return String(value);
  }
};
