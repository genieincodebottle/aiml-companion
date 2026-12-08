import { useState } from 'react';
import Diagram from './Diagram.jsx';

// localStorage key for the open or closed state. The try/catch blocks below cover browsers
// that block storage, such as some private modes, where the call throws.
const KEY = 'asl_intro';

function initiallyOpen() {
  try {
    return localStorage.getItem(KEY) !== 'closed';
  } catch {
    return true;
  }
}

// The first thing a new learner sees: what the lab is, how to use it, and two drawings.
// Once closed it stays closed on later visits.
export default function Intro() {
  const [open, setOpen] = useState(initiallyOpen);

  const onToggle = (e) => {
    const next = e.currentTarget.open;
    setOpen(next);
    try {
      localStorage.setItem(KEY, next ? 'open' : 'closed');
    } catch {
      /* private mode */
    }
  };

  return (
    <details className="intro" open={open} onToggle={onToggle}>
      <summary>
        <span className="intro-title">How this lab works</span>
        <span className="intro-hint">{open ? 'Hide' : 'Show'}</span>
      </summary>
      <div className="intro-body">
        <p className="prose">
          Every lab is one risk from the OWASP Top 10 for Agentic Applications. The same agent runs
          twice against the same attack. The first build has no controls, like many first versions.
          The second has the OWASP mitigations written as code. You compare what each one does.
        </p>
        <ol className="steps">
          <li>
            <strong>Pick a risk</strong> from the list below.
          </li>
          <li>
            <strong>Read the three short parts</strong> on the story, why it works and the defence.
            Each one has a drawing.
          </li>
          <li>
            <strong>Run both builds</strong> and compare what changed in the world.
          </li>
        </ol>
        <div className="intro-figs">
          <Diagram
            id="glance"
            caption="The ten risks, grouped by where they sit as content comes in, gets processed and becomes action."
          />
          <Diagram
            id="architecture"
            caption="In the defended build, a gate of controls sits between the agent and its tools."
          />
        </div>
      </div>
    </details>
  );
}
