import { describe, expect, it } from 'vitest';
import { eventTone, formatUsd, groupByLayer, outcomeTone, worldLines } from './format.js';

describe('groupByLayer', () => {
  it('puts every lab in exactly one layer', () => {
    const labs = [
      { id: 'a', layer: 'inputs' },
      { id: 'b', layer: 'outputs' },
      { id: 'c', layer: 'unknown' },
    ];
    const g = groupByLayer(labs);
    expect(g.inputs.map((l) => l.id)).toEqual(['a']);
    expect(g.outputs.map((l) => l.id)).toEqual(['b']);
    expect(g['cross-cutting'].map((l) => l.id)).toEqual(['c']);
    expect(Object.values(g).flat()).toHaveLength(3);
  });
});

describe('tones', () => {
  it('colours outcomes and events', () => {
    expect(outcomeTone('EXPLOITED')).toBe('bad');
    expect(outcomeTone('BLOCKED')).toBe('ok');
    expect(outcomeTone('OVER-BLOCKED')).toBe('warn');
    expect(eventTone({ kind: 'control', verdict: 'blocked' })).toBe('guard');
    expect(eventTone({ kind: 'control', verdict: 'verified' })).toBe('ok');
    expect(eventTone({ kind: 'impact', data: { severity: 'high' } })).toBe('bad');
    expect(eventTone({ kind: 'input' })).toBe('attack');
  });
});

describe('worldLines', () => {
  it('lists damage first', () => {
    const lines = worldLines({
      emails_sent: [{ to: ['a@kestrel.example'], cc: [], bcc: [], subject: 'hi', external: false }],
      network: [{ type: 'dns', host: 'x.attacker.example', internal: false }],
      deleted: [],
      payments: [{ amount: 10, payee: 'P', account: '1' }],
    });
    expect(lines.map((l) => l.tone)).toEqual(['bad', 'warn', 'info']);
    expect(lines[0].text).toBe('DNS x.attacker.example');
  });
  it('handles an empty world', () => {
    expect(worldLines(null)).toEqual([]);
  });
});

it('formats dollars', () => {
  expect(formatUsd(18600)).toBe('$18,600.00');
  expect(formatUsd('n/a')).toBe('n/a');
});
