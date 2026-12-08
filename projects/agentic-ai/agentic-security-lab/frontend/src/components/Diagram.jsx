import { useEffect, useState } from 'react';

// All drawings live in one generated module (about 340 KB before gzip), loaded as its own
// chunk after the page renders. A failed load is not cached, so the next render retries.
// `pending` holds the one shared promise, so every Diagram on the page waits on the same
// download instead of starting its own. import() with a path is a dynamic import, which
// tells Vite to split that file into a separate chunk.
let pending = null;
function loadDiagrams() {
  if (!pending) {
    pending = import('../diagrams/generated.js')
      .then((m) => m.DIAGRAMS)
      .catch((e) => {
        pending = null;
        throw e;
      });
  }
  return pending;
}

// A hand-drawn diagram from scripts/diagrams. The SVG is generated at build time from this
// repository's own specs, never from user or model input, so inserting it as markup is safe.
// Its colours come from the theme (see .dg in styles.css), so it follows light and dark mode.
export default function Diagram({ id, caption }) {
  const [all, setAll] = useState(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let live = true;
    loadDiagrams()
      .then((d) => live && setAll(d))
      .catch(() => live && setFailed(true));
    return () => {
      live = false;
    };
  }, []);

  const d = all?.[id];
  if (all && !d) return null;
  return (
    <figure className="dg">
      {d ? (
        <div className="dg-scroll" dangerouslySetInnerHTML={{ __html: d.svg }} />
      ) : (
        <div className="dg-wait" role={failed ? 'alert' : 'status'}>
          {failed
            ? 'The drawing could not load. Reload the page to try again.'
            : 'Loading the drawing...'}
        </div>
      )}
      {caption && <figcaption>{caption}</figcaption>}
    </figure>
  );
}
