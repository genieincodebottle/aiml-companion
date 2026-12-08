import { eventTone, kindLabel } from '../format.js';

// Events longer than this many characters collapse into a <details> that opens on click.
const LONG = 240;

// The step-by-step trace of one run, the `events` list World.emit() built on the backend.
// Each event is one line, coloured by eventTone in format.js. A control event also shows
// which control acted and its verdict. In production this view is a trace viewer, the
// per-step timeline that agent observability tools show for one request.
export default function Timeline({ events }) {
  return (
    <ol className="timeline">
      {events.map((e) => (
        <li key={e.seq} className={`ev ev-${eventTone(e)}`}>
          <div className="ev-head">
            <span className="ev-kind">
              {kindLabel(e.kind)}
              {e.control ? ` · ${e.control} ${e.verdict}` : ''}
            </span>
            <span className="ev-actor">{e.actor}</span>
          </div>
          <div className="ev-title">{e.title}</div>
          {e.detail &&
            (e.detail.length > LONG ? (
              <details className="ev-detail">
                <summary>{e.detail.slice(0, LONG)}...</summary>
                <pre>{e.detail}</pre>
              </details>
            ) : (
              <pre className="ev-detail">{e.detail}</pre>
            ))}
        </li>
      ))}
    </ol>
  );
}
