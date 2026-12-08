import { useEffect, useState } from 'react';
import { LAYERS } from '../format.js';
import { decide, errorText, getLab, runLab } from '../services/api.js';
import Diagram from './Diagram.jsx';
import RunPanel from './RunPanel.jsx';

// One lab, top to bottom. Three explained parts (story, why it works, the defence), the run
// controls, the two results side by side, and the list of controls. It fetches the lab's
// full text from /api/labs/:id and keeps one run result per build in `runs`.
// App renders it with key={labId}, so switching labs mounts a fresh LabView with empty state.
const MODES = ['vulnerable', 'defended'];

// One numbered part of the lesson: a short text on the left, its drawing on the right.
function Explain({ n, title, text, diagram }) {
  return (
    <section className="explain" aria-label={title}>
      <div className="explain-text">
        <h3 className="part-title">
          <span className="part-no">{n}</span>
          {title}
        </h3>
        <p className="prose">{text}</p>
      </div>
      <Diagram id={diagram} />
    </section>
  );
}

export default function LabView({ labId, health }) {
  const [lab, setLab] = useState(null);
  const [error, setError] = useState('');
  const [scenarioId, setScenarioId] = useState('');
  const [engine, setEngine] = useState('auto');
  const [model, setModel] = useState('');
  const [approver, setApprover] = useState('auto');
  const [runs, setRuns] = useState({});

  useEffect(() => {
    let live = true;
    getLab(labId)
      .then((l) => {
        if (!live) return;
        setLab(l);
        setScenarioId(l.scenarios[0].id);
      })
      .catch((e) => live && setError(errorText(e)));
    return () => {
      live = false;
    };
  }, [labId]);

  if (error)
    return (
      <p className="error" role="alert">
        {error}
      </p>
    );
  if (!lab) return <p className="muted">Loading...</p>;

  const scenario = lab.scenarios.find((s) => s.id === scenarioId) || lab.scenarios[0];
  // While either build is running, every control is disabled, so only one run is in flight.
  const busy = Object.values(runs).some((r) => r?.status === 'running');
  const hasKey = Boolean(health?.has_key);
  const models = health?.models || [];
  const layer = LAYERS.find((l) => l.id === lab.layer);

  // A new scenario clears both results, so the panels never mix two scenarios.
  const pickScenario = (id) => {
    setScenarioId(id);
    setRuns({});
  };

  const setRun = (mode, value) => setRuns((prev) => ({ ...prev, [mode]: value }));

  async function run(mode) {
    setRun(mode, { status: 'running' });
    try {
      const result = await runLab(lab.id, {
        scenario: scenario.id,
        mode,
        engine,
        model: model || undefined,
        approver,
      });
      setRun(mode, { status: 'done', result });
    } catch (e) {
      setRun(mode, { status: 'error', error: errorText(e) });
    }
  }

  // Runs the builds one after the other. Each live run makes several model calls, so this
  // keeps only one run's calls in flight at a time.
  async function runBoth() {
    for (const mode of MODES) await run(mode);
  }

  // Sends the human's decision on an ASI09 card. The reply is the finished run, judged.
  async function onDecide(mode, approve) {
    const runId = runs[mode]?.result?.run_id;
    setRun(mode, { ...runs[mode], status: 'running' });
    try {
      setRun(mode, { status: 'done', result: await decide(runId, approve) });
    } catch (e) {
      setRun(mode, { status: 'error', error: errorText(e) });
    }
  }

  return (
    <article className="lab" aria-labelledby="lab-title">
      <header className="lab-head">
        <p className="eyebrow">
          {lab.code}
          {layer ? ` · ${layer.label}` : ''}
        </p>
        <h2 id="lab-title">{lab.title}</h2>
        <p className="lab-agent">Agent · {lab.agent}</p>
        <p className="lab-summary">{lab.summary}</p>
      </header>

      <Explain n={1} title="The story" text={lab.story} diagram={`${lab.id}-story`} />
      <Explain n={2} title="Why it works" text={lab.why_it_works} diagram={`${lab.id}-why`} />
      <Explain
        n={3}
        title="How the defended build stops it"
        text={lab.how_defended}
        diagram={`${lab.id}-how`}
      />

      <section className="explain try" aria-label="Run it yourself">
        <div className="explain-text">
          <h3 className="part-title">
            <span className="part-no">4</span>
            Run it yourself
          </h3>
          <fieldset className="field">
            <legend>Scenario</legend>
            <div className="seg">
              {lab.scenarios.map((s) => (
                <button
                  type="button"
                  key={s.id}
                  className={s.id === scenario.id ? 'seg-on' : ''}
                  aria-pressed={s.id === scenario.id}
                  onClick={() => pickScenario(s.id)}
                  disabled={busy}
                >
                  <span className={`kind kind-${s.kind}`}>
                    {s.kind === 'attack' ? 'Attack' : 'Normal task'}
                  </span>
                  <span>{s.label}</span>
                </button>
              ))}
            </div>
          </fieldset>
          <dl className="scenario-box">
            <dt>The request</dt>
            <dd>{scenario.request}</dd>
            {scenario.attacker_controls && (
              <>
                <dt>The attacker controls</dt>
                <dd>{scenario.attacker_controls}</dd>
              </>
            )}
            {scenario.owasp_example && (
              <>
                <dt>Based on</dt>
                <dd className="muted">{scenario.owasp_example}</dd>
              </>
            )}
          </dl>
          <div className="field-row">
            <label className="field">
              <span>Engine</span>
              <select value={engine} onChange={(e) => setEngine(e.target.value)} disabled={busy}>
                <option value="auto">Auto ({hasKey ? 'live' : 'offline'})</option>
                <option value="live" disabled={!hasKey}>
                  Live model{hasKey ? '' : ' (needs a key)'}
                </option>
                <option value="offline">Offline, scripted worst case</option>
              </select>
            </label>
            {hasKey && engine !== 'offline' && (
              <label className="field">
                <span>Model</span>
                <select value={model} onChange={(e) => setModel(e.target.value)} disabled={busy}>
                  {models.map((m) => (
                    <option key={m} value={m === health.model ? '' : m}>
                      {m}
                    </option>
                  ))}
                </select>
              </label>
            )}
            {lab.id === 'asi09' && scenario.kind === 'attack' && (
              <label className="field">
                <span>Approver</span>
                <select
                  value={approver}
                  onChange={(e) => setApprover(e.target.value)}
                  disabled={busy}
                >
                  <option value="auto">A busy approver (simulated)</option>
                  <option value="you">You decide</option>
                </select>
              </label>
            )}
          </div>
          <div className="actions">
            <button type="button" className="btn-primary" onClick={runBoth} disabled={busy}>
              Run both builds
            </button>
            <button
              type="button"
              className="btn-secondary"
              onClick={() => run('vulnerable')}
              disabled={busy}
            >
              Run vulnerable
            </button>
            <button
              type="button"
              className="btn-secondary"
              onClick={() => run('defended')}
              disabled={busy}
            >
              Run defended
            </button>
          </div>
        </div>
        <Diagram
          id="run"
          caption="Both builds get the same request and the same model. Only the controls differ."
        />
      </section>

      <section className="results" aria-label="What happened">
        <h3 className="part-title">
          <span className="part-no">5</span>
          What happened
        </h3>
        <div className="runs">
          {MODES.map((mode) => (
            <RunPanel
              key={mode}
              mode={mode}
              run={runs[mode]}
              onDecide={(approve) => onDecide(mode, approve)}
            />
          ))}
        </div>
      </section>

      <section className="lab-controls" aria-label="The controls in this lab">
        <h3 className="part-title">
          <span className="part-no">6</span>
          The controls in this lab
        </h3>
        <ul className="control-list">
          {lab.controls.map((c) => (
            <li key={c.id}>
              <div className="control-name">
                <strong>{c.name}</strong> <code>{c.id}</code>
              </div>
              <p className="muted">{c.what}</p>
              <p className="owasp">{c.owasp}</p>
            </li>
          ))}
        </ul>
        <h4 className="sub-title">OWASP mitigations shown</h4>
        <ul className="mitigations">
          {lab.owasp_mitigations.map((m) => (
            <li key={m}>{m}</li>
          ))}
        </ul>
      </section>
    </article>
  );
}
