// The hand-drawn diagrams are generated from scripts/diagrams/specs.mjs. These checks fail
// when someone edits the specs or the kit without rebuilding, or when a lab loses a drawing.
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { renderAll } from '../../scripts/diagrams/build.mjs';
import { DIAGRAMS } from './generated.js';

// A Windows checkout may turn LF into CRLF; that is not a real difference.
const read = (url) => readFileSync(url, 'utf8').replace(/\r\n/g, '\n');

const LABS = Array.from({ length: 10 }, (_, i) => `asi${String(i + 1).padStart(2, '0')}`);
const PARTS = ['story', 'why', 'how'];

describe('hand-drawn diagrams', () => {
  it('every lab has a drawing for its story, why it works and its defence', () => {
    for (const lab of LABS)
      for (const part of PARTS) expect(DIAGRAMS[`${lab}-${part}`]).toBeTruthy();
    for (const id of ['architecture', 'glance', 'run']) expect(DIAGRAMS[id]).toBeTruthy();
  });

  it('every drawing has alt text for screen readers', () => {
    for (const [id, d] of Object.entries(DIAGRAMS)) {
      expect(d.svg, id).toMatch(/role="img" aria-label="[^"]{40,}"/);
    }
  });

  it('the generated files match the specs (run npm run diagrams if this fails)', () => {
    const { js, files } = renderAll();
    expect(read(new URL('./generated.js', import.meta.url))).toBe(js);
    for (const [name, text] of Object.entries(files)) {
      const docs = new URL(`../../../docs/${name}`, import.meta.url);
      expect(read(docs), name).toBe(text);
    }
  });

  it('uses no em or en dashes in diagram text', () => {
    for (const [id, d] of Object.entries(DIAGRAMS)) expect(d.svg, id).not.toMatch(/[\u2013\u2014]/);
  });
});
