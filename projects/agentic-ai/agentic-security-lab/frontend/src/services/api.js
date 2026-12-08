// The console's only link to the backend. Each export calls one endpoint in backend/main.py.
// The base URL is the relative path /api, and Vite's dev server forwards it to the backend
// (see vite.config.js). Hosting the built console needs a proxy that does the same.
// A run is one request and one response. The backend runs the whole agent loop, steps 1 to
// 12, and returns the full trace at the end, so there's no streaming to handle here.
import axios from 'axios';

// A live run makes several model calls; a slower model can take a minute or more.
const client = axios.create({ baseURL: '/api', timeout: 300_000 });

// The backend's error text is written for people; show it rather than "Request failed".
export function errorText(err) {
  const detail = err?.response?.data?.detail;
  // FastAPI's 422 validation errors send detail as a list of {msg} objects, others as text.
  if (Array.isArray(detail)) return detail.map((d) => d.msg).join('; ');
  return detail || err?.message || 'request failed';
}

export const getHealth = () => client.get('/health').then((r) => r.data);
export const getLabs = () => client.get('/labs').then((r) => r.data);
export const getLab = (id) => client.get(`/labs/${id}`).then((r) => r.data);

// Step 1 of a run. Resolves with the packaged result from runner.py, or a card to approve.
export const runLab = (id, { scenario, mode, engine, model, approver }) =>
  client.post(`/labs/${id}/run`, { scenario, mode, engine, model, approver }).then((r) => r.data);

// Resumes an ASI09 run that paused for a human. A run id works once.
export const decide = (runId, approve) =>
  client.post(`/runs/${runId}/decision`, { approve }).then((r) => r.data);
