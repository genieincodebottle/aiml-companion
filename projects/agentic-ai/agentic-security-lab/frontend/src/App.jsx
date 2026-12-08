// The top of the console. It loads the backend's health and lab list once, keeps the theme
// and the selected lab, and lays out the page, header, banners, intro, lab picker and the
// open lab. The selected lab lives in the URL hash (#asi05), so a link opens that lab and
// the back button works. No routing library is needed for one view.
import { useCallback, useEffect, useState } from 'react';
import GlanceMap from './components/GlanceMap.jsx';
import Header from './components/Header.jsx';
import Intro from './components/Intro.jsx';
import LabView from './components/LabView.jsx';
import { errorText, getHealth, getLabs } from './services/api.js';

const THEME_KEY = 'asl_theme';

function initialTheme() {
  try {
    const saved = localStorage.getItem(THEME_KEY);
    if (saved === 'light' || saved === 'dark') return saved;
  } catch {
    /* private mode */
  }
  return window.matchMedia?.('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
}

// The regex accepts only "#asi" plus two digits. Anything else in the hash falls back to asi01.
const labFromHash = () => (window.location.hash.match(/^#(asi\d{2})$/) || [])[1] || 'asi01';

export default function App() {
  const [health, setHealth] = useState(null);
  const [labs, setLabs] = useState([]);
  const [error, setError] = useState('');
  const [labId, setLabId] = useState(labFromHash);
  const [theme, setTheme] = useState(initialTheme);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem(THEME_KEY, theme);
    } catch {
      /* private mode */
    }
  }, [theme]);

  useEffect(() => {
    // `live` goes false on unmount, so a response that arrives late doesn't set state on a
    // component that's gone. The same guard appears in LabView and Diagram.
    let live = true;
    Promise.all([getHealth(), getLabs()])
      .then(([h, l]) => {
        if (!live) return;
        setHealth(h);
        setLabs(l);
      })
      .catch((e) => live && setError(`Can't reach the backend (${errorText(e)})`));
    const onHash = () => setLabId(labFromHash());
    window.addEventListener('hashchange', onHash);
    return () => {
      live = false;
      window.removeEventListener('hashchange', onHash);
    };
  }, []);

  const select = useCallback((id) => {
    window.location.hash = id;
    setLabId(id);
  }, []);

  return (
    <div className="app">
      <Header
        health={health}
        theme={theme}
        onTheme={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
      />
      {error && (
        <div className="banner banner-bad" role="alert">
          {error}. Start it with <code>uv run uvicorn main:app --port 8010</code> in backend/.
        </div>
      )}
      {health?.engine === 'offline' && (
        <div className="banner">
          <strong>Offline mode.</strong> Runs use the scripted worst-case model, which always does
          what the attacker wants. Set <code>GOOGLE_API_KEY</code> in backend/.env to watch a real
          model.
        </div>
      )}
      {health?.engine === 'unavailable' && (
        <div className="banner banner-warn">
          LAB_MODE is live but no API key is set, so runs will be refused. Add a key or choose
          Offline per run.
        </div>
      )}
      <main className="main">
        <Intro />
        <GlanceMap labs={labs} selected={labId} onSelect={select} />
        {labs.length > 0 && <LabView key={labId} labId={labId} health={health} />}
      </main>
      <footer className="footer">
        Built on the OWASP Top 10 for Agentic Applications 2026 (CC BY-SA 4.0). Every attack runs
        against a simulated company, and only the model call leaves this machine.
      </footer>
    </div>
  );
}
