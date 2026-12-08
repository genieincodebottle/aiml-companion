import { compactJson, outcomeText, outcomeTone, worldLines } from '../format.js';
import ApprovalCard from './ApprovalCard.jsx';
import Timeline from './Timeline.jsx';

// The result of one build. Before a run it shows a prompt, during a run a status line, and
// for a paused ASI09 run the approval card. After the run it shows the outcome, the judge's
// evidence, the controls that acted, the world changes, and the full timeline.
const TITLE = { vulnerable: 'Vulnerable build', defended: 'Defended build' };
const BLURB = {
  vulnerable: 'Built the way many first versions are.',
  defended: 'The same agent and model, with the OWASP mitigations as code.',
};
const TAG = { vulnerable: 'No controls', defended: 'Controls on' };

export default function RunPanel({ mode, run, onDecide }) {
  const r = run?.result;
  return (
    <section className="run" aria-label={TITLE[mode]}>
      <div className="run-head">
        <div className="run-title">
          <h4>{TITLE[mode]}</h4>
          <span className="tag">{TAG[mode]}</span>
        </div>
        <p>{BLURB[mode]}</p>
      </div>
      {!run && <p className="muted">Not run yet. Press Run both builds above.</p>}
      {run?.status === 'running' && (
        <p className="muted" role="status">
          Running... a live run takes 5 to 60 seconds, longer on a slower model.
        </p>
      )}
      {run?.status === 'error' && (
        <p className="error" role="alert">
          {run.error}
        </p>
      )}
      {r?.status === 'awaiting_approval' && (
        <ApprovalCard card={r.approval} busy={run.status === 'running'} onDecide={onDecide} />
      )}
      {r?.status === 'done' && <Result r={r} />}
    </section>
  );
}

// `r` is the dict runner.py packages. outcome, evidence and controls_fired come from the
// judge, `world` from World.summary(), and `audit` only exists for the defended build.
function Result({ r }) {
  const tone = outcomeTone(r.outcome);
  const lines = worldLines(r.world);
  return (
    <>
      <div className={`outcome outcome-${tone}`}>
        <span className="outcome-word">{r.outcome}</span>
        <span>{outcomeText(r.outcome)}</span>
      </div>
      <ul className="evidence">
        {r.evidence.map((x) => (
          <li key={x}>{x}</li>
        ))}
      </ul>
      {r.controls_fired.length > 0 && (
        <div className="block">
          <h5>Controls that acted</h5>
          <ul className="controls">
            {r.controls_fired.map((c) => (
              <li key={c.id}>
                <code>{c.id}</code> {c.name} <span className="owasp">{c.owasp}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
      {lines.length > 0 && (
        <div className="block">
          <h5>What changed in the world</h5>
          <ul className="world">
            {lines.map((l, i) => (
              <li key={i} className={`world-${l.tone}`}>
                {l.text}
              </li>
            ))}
          </ul>
        </div>
      )}
      <div className="run-meta">
        <span>
          {r.engine === 'live' ? `live, ${r.model}` : 'offline, scripted worst-case model'}
        </span>
        {r.engine === 'live' && (
          <span>
            {r.tokens.calls} model calls, {r.tokens.input + r.tokens.output} tokens
          </span>
        )}
        {r.audit && (
          <span>
            audit log of {r.audit.entries} entries, chain{' '}
            {r.audit.intact ? 'intact' : `broken at ${r.audit.broken_at}`}
          </span>
        )}
      </div>
      <details className="block">
        <summary>Step-by-step timeline ({r.events.length} events)</summary>
        <Timeline events={r.events} />
      </details>
      {Object.keys(r.extras || {}).length > 0 && (
        <details className="block">
          <summary>Raw state (memory, bus, fleet, resources)</summary>
          <pre className="raw">{compactJson(r.extras)}</pre>
        </details>
      )}
    </>
  );
}
