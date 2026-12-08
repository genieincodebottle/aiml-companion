// End-to-end tests: the real backend + the real console, driven in a browser.
//
//   npm run test:e2e        (from frontend/; needs `uv sync --extra dev` done in backend/)
//
// Both servers start here on their own ports (8866, 5866), so the suite never reuses
// your dev servers. The backend is forced offline, so it needs no key and never
// spends model quota even if one is configured.
import { defineConfig, devices } from '@playwright/test';
import path from 'node:path';

const FRONTEND_DIR = path.resolve(import.meta.dirname, '..');
const BACKEND_DIR = path.resolve(import.meta.dirname, '../../backend');
const BACKEND = 'http://localhost:8866';
const CONSOLE = 'http://localhost:5866';

export default defineConfig({
  testDir: '.',
  testMatch: '*.e2e.js', // not *.test.js, so Vitest never picks these up
  timeout: 60_000,
  retries: process.env.CI ? 1 : 0,
  workers: 1,
  reporter: process.env.CI
    ? [['list'], ['html', { open: 'never', outputFolder: '../playwright-report' }]]
    : 'list',
  outputDir: '../test-results',
  use: { baseURL: CONSOLE, trace: 'retain-on-failure', screenshot: 'only-on-failure' },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'] } }],
  webServer: [
    {
      command: process.env.LAB_E2E_BACKEND_CMD || 'uv run uvicorn main:app --port 8866',
      cwd: BACKEND_DIR,
      url: `${BACKEND}/api/health`,
      reuseExistingServer: false,
      timeout: 120_000,
      env: {
        LAB_MODE: 'offline',
        GOOGLE_API_KEY: '',
        GEMINI_API_KEY: '',
        LAB_CORS_ORIGINS: CONSOLE,
      },
    },
    {
      command: 'npm run dev -- --port 5866 --strictPort',
      cwd: FRONTEND_DIR,
      url: CONSOLE,
      reuseExistingServer: false,
      timeout: 120_000,
      env: { LAB_BACKEND_URL: BACKEND },
    },
  ],
});
