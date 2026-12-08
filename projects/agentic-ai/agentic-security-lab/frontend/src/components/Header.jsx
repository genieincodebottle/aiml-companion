// The page header. The tag on the right shows which engine runs will use, read from
// /api/health. "Live, no key" means LAB_MODE is live but no key is set, so runs are refused.
export default function Header({ health, theme, onTheme }) {
  let engine = 'Connecting';
  if (health?.engine === 'live') engine = `Live, ${health.model}`;
  else if (health?.engine === 'offline') engine = 'Offline mode';
  else if (health?.engine === 'unavailable') engine = 'Live, no key';
  return (
    <header className="header">
      <div className="brand">
        <h1>Agentic Security Lab</h1>
        <p className="subtitle">The OWASP Top 10 for Agentic Applications, attacked and defended</p>
      </div>
      <div className="header-right">
        <span className={`tag tag-${health?.engine || 'idle'}`}>{engine}</span>
        <button
          type="button"
          className="btn-secondary"
          onClick={onTheme}
          aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
        >
          {theme === 'dark' ? 'Light' : 'Dark'}
        </button>
      </div>
    </header>
  );
}
