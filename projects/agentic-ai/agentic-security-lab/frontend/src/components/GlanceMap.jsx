import { LAYERS, groupByLayer } from '../format.js';

// The lab picker, grouped by where each risk sits in an agentic system: content flows in,
// is processed, and becomes action. The drawing of the same idea is in the intro.
// The layers come from format.js, and each lab's `layer` field puts its button in a column.
// The first three columns are numbered as stages. Cross-cutting (index 3) spans the full width.
export default function GlanceMap({ labs, selected, onSelect }) {
  const groups = groupByLayer(labs);
  return (
    <nav className="glance" aria-label="The ten risks, by where they sit in an agent">
      <h2 className="section-title">Pick a risk</h2>
      <div className="glance-grid">
        {LAYERS.map((layer, i) => (
          <div className={`glance-col ${i === 3 ? 'glance-wide' : ''}`} key={layer.id}>
            <div className="glance-head">
              <h3>
                {i < 3 ? `${i + 1}. ` : ''}
                {layer.label}
              </h3>
              <p>{layer.hint}</p>
            </div>
            <div className="chips">
              {groups[layer.id].map((lab) => (
                <button
                  type="button"
                  key={lab.id}
                  className={`chip ${lab.id === selected ? 'chip-on' : ''}`}
                  aria-pressed={lab.id === selected}
                  onClick={() => onSelect(lab.id)}
                >
                  <span className="chip-code">{lab.code}</span>
                  <span className="chip-title">{lab.title}</span>
                </button>
              ))}
            </div>
          </div>
        ))}
      </div>
    </nav>
  );
}
