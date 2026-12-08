// A small kit for hand-drawn diagrams, written for this project.
//
// Every diagram is plain SVG. Shapes are drawn as slightly bowed pencil strokes with a
// fainter second pass, corners overshoot a little, and a light displacement filter
// roughens the strokes only, so text stays crisp. Randomness is seeded from the diagram
// id, so regenerating gives byte-identical output.
//
// Colours are CSS classes, not hex values: the console styles them from its theme, and
// standalone files (for GitHub) carry their own <style> block. Class names:
//   k-*  stroke colour   (ink, muted, bad, good, warn, and the four kinds below)
//   f-*  fill            (paper, bad, good, note, dot, and the four kinds below)
//   t-*  text colour     (ink, muted, bad, good, warn, and the four kinds below)
// Meaning: bad = the attacker's path, good = a control or the safe result,
// warn = an explanation (sticky note), muted = a group or zone.
// A neutral part also gets a colour for the kind of thing it is, so a drawing reads at a glance:
//   blue = an input or source (a person, a request, the console), yellow = an agent or the model,
//   orange = data and state (memory, stores, files, records), green = a tool, an output or a real
//   action. Anything else stays ink.
const KINDS = new Set(['blue', 'yellow', 'orange', 'green']);
// Parts that get a light tint of their own colour by default.
const tinted = (tone) => tone === 'bad' || tone === 'good' || KINDS.has(tone);
// Body text under a title: muted for plain and kind parts, ink under bad or good.
const bodyTone = (tone) =>
  tone === 'ink' || tone === 'muted' || KINDS.has(tone) ? 'muted' : 'ink';

// Advance widths (per 1000 units) of Patrick Hand, for wrapping text inside boxes.
const CHARS =
  ' !"#$%&\'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~·•…’‘“”\u2013×';
const ADVANCES = [
  230, 247, 303, 457, 507, 643, 530, 164, 334, 364, 404, 480, 202, 404, 214, 423, 448, 363, 468,
  448, 375, 423, 399, 495, 433, 367, 232, 232, 396, 572, 400, 368, 550, 488, 507, 548, 475, 442,
  375, 480, 468, 235, 370, 523, 372, 595, 532, 556, 481, 655, 454, 459, 468, 550, 562, 616, 601,
  442, 507, 303, 420, 296, 370, 571, 220, 392, 412, 388, 390, 398, 359, 445, 420, 224, 235, 415,
  266, 680, 452, 403, 428, 463, 385, 385, 344, 400, 400, 463, 448, 423, 428, 339, 176, 328, 529,
  200, 352, 571, 220, 190, 315, 303, 420, 490,
];
const WIDTH = new Map([...CHARS].map((ch, i) => [ch, ADVANCES[i]]));

export function textWidth(str, size) {
  let units = 0;
  for (const ch of str) units += WIDTH.get(ch) ?? 480;
  return (units / 1000) * size;
}

// Greedy word wrap. '\n' forces a break.
export function wrap(str, size, maxWidth) {
  const out = [];
  for (const para of String(str).split('\n')) {
    let line = '';
    for (const word of para.split(' ')) {
      const next = line ? `${line} ${word}` : word;
      if (line && textWidth(next, size) > maxWidth) {
        out.push(line);
        line = word;
      } else line = next;
    }
    out.push(line);
  }
  return out;
}

function hashSeed(text) {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

// Small, fast, seeded PRNG (mulberry32).
function seeded(seed) {
  let a = seed;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const n = (v) => (Math.round(v * 10) / 10).toString();
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

const SIZE = { title: 18.5, body: 15.5, label: 15, note: 15.5 };
const LINE = (size) => Math.round(size * 1.28);
const PAD = 11;

export class Sketch {
  constructor({ id, w, h, alt, title }) {
    Object.assign(this, { id, w, h, alt, title });
    this.rand = seeded(hashSeed(id));
    this.shapes = [];
    this.words = [];
  }

  j(amount) {
    return (this.rand() * 2 - 1) * amount;
  }

  // One pencil stroke from p to q: ends jittered, middle bowed, optionally overshooting.
  strokeD(x1, y1, x2, y2, { bow = 1, over = 0 } = {}) {
    const len = Math.hypot(x2 - x1, y2 - y1) || 1;
    const ux = (x2 - x1) / len;
    const uy = (y2 - y1) / len;
    const a = [x1 - ux * over + this.j(0.9), y1 - uy * over + this.j(0.9)];
    const b = [x2 + ux * over * 0.6 + this.j(0.9), y2 + uy * over * 0.6 + this.j(0.9)];
    const bend = this.j(bow + len * 0.006);
    const cx = (a[0] + b[0]) / 2 - uy * bend;
    const cy = (a[1] + b[1]) / 2 + ux * bend;
    return `M${n(a[0])} ${n(a[1])}Q${n(cx)} ${n(cy)} ${n(b[0])} ${n(b[1])}`;
  }

  path(d, stroke, { width = 1.7, dash, opacity, fill } = {}) {
    const attrs = [
      `d="${d}"`,
      fill ? `class="${fill}"` : `class="${stroke}" fill="none"`,
      fill ? '' : `stroke-width="${width}"`,
      dash ? `stroke-dasharray="${dash}"` : '',
      opacity ? `opacity="${opacity}"` : '',
    ];
    this.shapes.push(`<path ${attrs.filter(Boolean).join(' ')}/>`);
  }

  // Two passes over the same line: a firm one and a faint one, like a real pencil.
  pencil(x1, y1, x2, y2, stroke, { width = 1.7, dash, over = 3, bow = 1 } = {}) {
    this.path(this.strokeD(x1, y1, x2, y2, { over, bow }), stroke, { width, dash });
    this.path(this.strokeD(x1, y1, x2, y2, { over: over * 0.6, bow }), stroke, {
      width: width * 0.6,
      dash,
      opacity: 0.45,
    });
  }

  text(x, y, str, { size = SIZE.body, tone = 'ink', anchor = 'start', maxWidth, gap } = {}) {
    const lines = maxWidth ? wrap(str, size, maxWidth) : String(str).split('\n');
    const lh = gap || LINE(size);
    lines.forEach((line, i) => {
      this.words.push(
        `<text x="${n(x)}" y="${n(y + i * lh)}" font-size="${size}" text-anchor="${anchor}" class="t-${tone}">${esc(line)}</text>`
      );
    });
    return lines.length * lh;
  }

  // A box with an optional title and body, both wrapped to its width. Height grows to fit.
  // Returns the node, which arrows connect to.
  box(
    x,
    y,
    w,
    {
      title,
      body,
      tone = 'ink',
      fill,
      dashed,
      h,
      align = 'center',
      valign,
      titleSize,
      bodySize,
    } = {}
  ) {
    const ts = titleSize || SIZE.title;
    const bs = bodySize || SIZE.body;
    const inner = w - PAD * 2;
    const tl = title ? wrap(title, ts, inner) : [];
    const bl = body ? wrap(body, bs, inner) : [];
    const contentH = tl.length * LINE(ts) + bl.length * LINE(bs) + (tl.length && bl.length ? 3 : 0);
    const height = h || Math.round(contentH + PAD * 2 + 2);
    const fillClass = fill === undefined ? (tinted(tone) ? `f-${tone}` : null) : fill;
    if (fillClass) this.path(this.blobD(x, y, w, height), null, { fill: fillClass });
    const dash = dashed ? '7 5' : undefined;
    const k = `k-${tone}`;
    this.pencil(x, y, x + w, y, k, { dash });
    this.pencil(x + w, y, x + w, y + height, k, { dash });
    this.pencil(x + w, y + height, x, y + height, k, { dash });
    this.pencil(x, y + height, x, y, k, { dash });
    const tx = align === 'center' ? x + w / 2 : x + PAD;
    const anchor = align === 'center' ? 'middle' : 'start';
    const top = valign === 'top' ? y + PAD : y + (height - contentH) / 2;
    tl.forEach((line, i) => {
      const ty = top + i * LINE(ts) + LINE(ts) * 0.74;
      this.text(tx, ty, line, { size: ts, tone: tone === 'muted' ? 'muted' : tone, anchor });
    });
    const bodyTop = top + tl.length * LINE(ts) + (tl.length ? 3 : 0);
    bl.forEach((line, i) => {
      const ty = bodyTop + i * LINE(bs) + LINE(bs) * 0.74;
      this.text(tx, ty, line, { size: bs, tone: bodyTone(tone), anchor });
    });
    return { x, y, w, h: height };
  }

  blobD(x, y, w, h) {
    const p = () => this.j(1.6);
    return `M${n(x + p())} ${n(y + p())}L${n(x + w + p())} ${n(y + p())}L${n(x + w + p())} ${n(y + h + p())}L${n(x + p())} ${n(y + h + p())}Z`;
  }

  // A sticky note: an explanation, not part of the system.
  note(x, y, w, str, { heading, size = SIZE.note } = {}) {
    const lines = wrap(str, size, w - PAD * 2);
    const head = heading ? LINE(size) + 2 : 0;
    const h = Math.round(lines.length * LINE(size) + head + PAD * 2);
    this.path(this.blobD(x, y, w, h), null, { fill: 'f-note' });
    this.pencil(x, y, x + w, y, 'k-warn', { width: 1.3, over: 2 });
    this.pencil(x + w, y, x + w, y + h, 'k-warn', { width: 1.3, over: 2 });
    this.pencil(x + w, y + h, x, y + h, 'k-warn', { width: 1.3, over: 2 });
    this.pencil(x, y + h, x, y, 'k-warn', { width: 1.3, over: 2 });
    let ty = y + PAD + size * 0.8;
    if (heading) {
      this.text(x + PAD, ty, heading, { size, tone: 'warn' });
      ty += head;
    }
    this.text(x + PAD, ty, lines.join('\n'), { size });
    return { x, y, w, h };
  }

  // A stick figure with a name under it. (cx, top) is the top of the head.
  person(cx, top, label, { tone = 'ink', maxWidth = 104, quote } = {}) {
    const k = `k-${tone}`;
    const r = 10;
    const cy = top + r;
    const pts = [];
    for (let i = 0; i <= 14; i++) {
      const a = (i / 14) * Math.PI * 2 + 0.3;
      pts.push([cx + Math.cos(a) * (r + this.j(0.8)), cy + Math.sin(a) * (r + this.j(0.8))]);
    }
    this.path(`M${pts.map((p) => `${n(p[0])} ${n(p[1])}`).join('L')}`, k, { width: 1.8 });
    this.pencil(cx, cy + r, cx, cy + r + 24, k, { over: 0 });
    this.pencil(cx - 14, cy + r + 9, cx + 14, cy + r + 9, k, { over: 0 });
    this.pencil(cx, cy + r + 24, cx - 11, cy + r + 42, k, { over: 0 });
    this.pencil(cx, cy + r + 24, cx + 11, cy + r + 42, k, { over: 0 });
    let lh = label
      ? this.text(cx, cy + r + 62, label, { anchor: 'middle', tone, maxWidth, size: SIZE.label })
      : 0;
    // What the person says, under their name.
    if (quote)
      lh += this.text(cx, cy + r + 62 + lh, quote, {
        anchor: 'middle',
        tone: 'muted',
        maxWidth,
        size: SIZE.label,
      });
    return { x: cx - 18, y: top, w: 36, h: 2 * r + 46 + lh };
  }

  // A database or store, drawn as a cylinder.
  store(x, y, w, h, { title, body, tone = 'ink' } = {}) {
    const k = `k-${tone}`;
    const ry = 9;
    const ell = (cy, half) => {
      const pts = [];
      const steps = 18;
      for (let i = 0; i <= steps; i++) {
        const a = half ? (i / steps) * Math.PI : (i / steps) * Math.PI * 2;
        pts.push([
          x + w / 2 + Math.cos(a) * (w / 2 + this.j(0.6)),
          cy + Math.sin(a) * (ry + this.j(0.5)),
        ]);
      }
      return `M${pts.map((p) => `${n(p[0])} ${n(p[1])}`).join('L')}`;
    };
    if (tinted(tone)) this.path(this.blobD(x, y + ry, w, h - ry * 2), null, { fill: `f-${tone}` });
    this.path(ell(y + ry, false), k);
    this.pencil(x, y + ry, x, y + h - ry, k, { over: 0 });
    this.pencil(x + w, y + ry, x + w, y + h - ry, k, { over: 0 });
    this.path(ell(y + h - ry, true), k);
    const inner = { x, y: y + ry * 2, w, h: h - ry * 3 };
    let ty = inner.y + 6 + SIZE.title * 0.8;
    if (title) {
      ty += this.text(x + w / 2, ty, title, {
        anchor: 'middle',
        tone,
        size: SIZE.title,
        maxWidth: w - 16,
      });
    }
    if (body)
      this.text(x + w / 2, ty, body, {
        anchor: 'middle',
        tone: bodyTone(tone),
        maxWidth: w - 16,
      });
    return { x, y, w, h };
  }

  // Where the straight line from a node's centre towards (tx, ty) leaves the node.
  static edge(node, tx, ty, margin = 7) {
    if (!node.w) return [node.x, node.y];
    const cx = node.x + node.w / 2;
    const cy = node.y + node.h / 2;
    const dx = tx - cx;
    const dy = ty - cy;
    const sx = dx ? (node.w / 2 + margin) / Math.abs(dx) : Infinity;
    const sy = dy ? (node.h / 2 + margin) / Math.abs(dy) : Infinity;
    const s = Math.min(sx, sy);
    return [cx + dx * s, cy + dy * s];
  }

  static side(node, s, margin = 7) {
    const { x, y, w, h } = node;
    const at = s.length > 1 ? Number(s.slice(1)) : 0.5;
    if (s[0] === 'r') return [x + w + margin, y + h * at];
    if (s[0] === 'l') return [x - margin, y + h * at];
    if (s[0] === 't') return [x + w * at, y - margin];
    return [x + w * at, y + h + margin];
  }

  // An arrow between two nodes (or points). from/to may name a side: 'r', 'l', 't', 'b',
  // optionally with a position along it, such as 'b0.3'.
  arrow(
    a,
    b,
    {
      tone = 'ink',
      bend = 0,
      label,
      labelAt = 0.5,
      labelDy = -8,
      dashed,
      from,
      to,
      width = 1.8,
      block,
      blockLabel,
    } = {}
  ) {
    const ca = a.w ? [a.x + a.w / 2, a.y + a.h / 2] : [a.x, a.y];
    const cb = b.w ? [b.x + b.w / 2, b.y + b.h / 2] : [b.x, b.y];
    const p = from ? Sketch.side(a, from) : Sketch.edge(a, cb[0], cb[1]);
    const q = to ? Sketch.side(b, to) : Sketch.edge(b, ca[0], ca[1]);
    const len = Math.hypot(q[0] - p[0], q[1] - p[1]) || 1;
    const ux = (q[0] - p[0]) / len;
    const uy = (q[1] - p[1]) / len;
    const bendBy = bend + this.j(2);
    const c = [(p[0] + q[0]) / 2 - uy * bendBy, (p[1] + q[1]) / 2 + ux * bendBy];
    const k = `k-${tone}`;
    const d = `M${n(p[0] + this.j(0.8))} ${n(p[1] + this.j(0.8))}Q${n(c[0])} ${n(c[1])} ${n(q[0])} ${n(q[1])}`;
    this.path(d, k, { width, dash: dashed ? '7 5' : undefined });
    const ang = Math.atan2(q[1] - c[1], q[0] - c[0]);
    for (const s of [-1, 1]) {
      const a2 = ang + Math.PI + s * (0.42 + this.j(0.06));
      this.path(
        this.strokeD(q[0], q[1], q[0] + Math.cos(a2) * 12, q[1] + Math.sin(a2) * 12, { bow: 0.3 }),
        k,
        {
          width,
        }
      );
    }
    const at = (t) => [
      (1 - t) * (1 - t) * p[0] + 2 * (1 - t) * t * c[0] + t * t * q[0],
      (1 - t) * (1 - t) * p[1] + 2 * (1 - t) * t * c[1] + t * t * q[1],
    ];
    const [mx, my] = at(labelAt);
    if (label) this.label(mx, my + labelDy, label, { tone: tone === 'muted' ? 'muted' : tone });
    // block: a control stops the arrow at this point along it (0 to 1).
    if (block !== undefined) {
      const [bx, by] = at(block);
      this.cross(bx, by, { label: blockLabel });
    }
    return { x: mx, y: my };
  }

  // Text on a paper-coloured patch, so a line running under it does not cut through.
  label(x, y, str, { tone = 'ink', size = SIZE.label, anchor = 'middle', maxWidth = 190 } = {}) {
    const lines = wrap(str, size, maxWidth);
    const w = Math.max(...lines.map((l) => textWidth(l, size))) + 10;
    const h = lines.length * LINE(size) + 4;
    const left = anchor === 'middle' ? x - w / 2 : anchor === 'end' ? x - w + 5 : x - 5;
    const top = y - h / 2 - size * 0.15;
    this.words.push(
      `<rect x="${n(left)}" y="${n(top)}" width="${n(w)}" height="${n(h)}" class="f-paper" rx="3"/>`
    );
    this.text(x, top + 2 + size * 0.85, lines.join('\n'), { size, tone, anchor });
  }

  // A hand-drawn cross: the control stops what crosses this point.
  cross(cx, cy, { tone = 'good', s = 11, label, labelDx = 0, labelDy = 30 } = {}) {
    const k = `k-${tone}`;
    this.path(this.strokeD(cx - s, cy - s, cx + s, cy + s, { bow: 1 }), k, { width: 3.2 });
    this.path(this.strokeD(cx + s, cy - s, cx - s, cy + s, { bow: 1 }), k, { width: 3.2 });
    if (label) this.label(cx + labelDx, cy + labelDy, label, { tone, maxWidth: 160 });
  }

  // A hand-drawn tick: allowed, or the safe result happened.
  tick(cx, cy, { tone = 'good', s = 9, label, labelDx = 14, labelDy = 5 } = {}) {
    const k = `k-${tone}`;
    this.path(this.strokeD(cx - s, cy, cx - s * 0.3, cy + s * 0.8, { bow: 0.4 }), k, { width: 3 });
    this.path(this.strokeD(cx - s * 0.3, cy + s * 0.8, cx + s * 1.1, cy - s * 0.9, { bow: 1 }), k, {
      width: 3,
    });
    if (label)
      this.label(cx + labelDx, cy + labelDy, label, { tone, anchor: 'start', maxWidth: 160 });
  }

  // A small step number in a hand-drawn circle, so a story can be read in order.
  step(cx, cy, num, { tone = 'ink' } = {}) {
    const r = 11;
    const pts = [];
    for (let i = 0; i <= 14; i++) {
      const a = (i / 14) * Math.PI * 2 + 0.5;
      pts.push([cx + Math.cos(a) * (r + this.j(0.7)), cy + Math.sin(a) * (r + this.j(0.7))]);
    }
    this.words.push(`<circle cx="${n(cx)}" cy="${n(cy)}" r="${r}" class="f-paper"/>`);
    this.path(`M${pts.map((p) => `${n(p[0])} ${n(p[1])}`).join('L')}`, `k-${tone}`, { width: 1.6 });
    this.text(cx, cy + 5, String(num), { size: 15, tone, anchor: 'middle' });
  }

  // A short hand-drawn underline or divider.
  rule(x1, y1, x2, y2, { tone = 'muted', dashed } = {}) {
    this.pencil(x1, y1, x2, y2, `k-${tone}`, {
      width: 1.3,
      dash: dashed ? '6 6' : undefined,
      over: 0,
    });
  }

  svg({ style = '', header = 0 } = {}) {
    const id = this.id;
    const H = this.h + header;
    const head = header
      ? `<text x="24" y="36" font-size="25" class="t-ink" font-family="'Patrick Hand', 'Comic Sans MS', cursive">${esc(this.title)}</text>`
      : '';
    return [
      `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${this.w} ${H}"${style ? ` width="${this.w}" height="${H}"` : ''} role="img" aria-label="${esc(this.alt)}">`,
      `<title>${esc(this.alt)}</title>`,
      style,
      `<defs><filter id="r-${id}" x="-2%" y="-2%" width="104%" height="104%"><feTurbulence type="fractalNoise" baseFrequency="0.032" numOctaves="2" seed="7" result="n"/><feDisplacementMap in="SourceGraphic" in2="n" scale="2.2" xChannelSelector="R" yChannelSelector="G"/></filter>`,
      `<pattern id="d-${id}" width="18" height="18" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r="0.9" class="f-dot"/></pattern></defs>`,
      `<rect width="${this.w}" height="${H}" class="f-paper"/><rect width="${this.w}" height="${H}" fill="url(#d-${id})"/>`,
      head,
      `<g${header ? ` transform="translate(0 ${header})"` : ''}>`,
      `<g filter="url(#r-${id})" stroke-linecap="round" stroke-linejoin="round">${this.shapes.join('')}</g>`,
      `<g font-family="'Patrick Hand', 'Comic Sans MS', cursive">${this.words.join('')}</g>`,
      '</g></svg>',
    ].join('');
  }
}
