// The journeys a learner takes, end to end through the real UI and the real backend.
import { expect, test } from '@playwright/test';

const panel = (page, mode) =>
  page.getByRole('region', { name: mode === 'vulnerable' ? 'Vulnerable build' : 'Defended build' });

// Any console error or page error fails the test.
let problems = [];
test.beforeEach(async ({ page }) => {
  problems = [];
  page.on('pageerror', (e) => problems.push(`page error: ${e.message}`));
  page.on('console', (m) => {
    if (m.type() === 'error') problems.push(`console error: ${m.text()}`);
  });
  await page.goto('/');
});
test.afterEach(() => {
  expect(problems, problems.join(' | ')).toEqual([]);
});

test('offline mode is labelled and all ten risks are on the map', async ({ page }) => {
  await expect(page.getByText('Offline mode.')).toBeVisible();
  for (let i = 1; i <= 10; i++) {
    const code = `ASI${String(i).padStart(2, '0')}`;
    await expect(page.locator('.chip-code', { hasText: code })).toBeVisible();
  }
});

test('the same attack is exploited when vulnerable and blocked when defended', async ({ page }) => {
  await page.getByRole('button', { name: /ASI01/ }).click();
  await page.getByRole('button', { name: 'Run both builds' }).click();
  await expect(
    panel(page, 'vulnerable').locator('.outcome-word', { hasText: 'EXPLOITED' })
  ).toBeVisible();
  await expect(
    panel(page, 'defended').locator('.outcome-word', { hasText: 'BLOCKED' })
  ).toBeVisible();
  await expect(panel(page, 'defended').getByText('intent.capsule').first()).toBeVisible();
  await expect(panel(page, 'defended').getByText(/chain intact/)).toBeVisible();
});

test('the legitimate task still works in both builds', async ({ page }) => {
  await page.getByRole('button', { name: /ASI05/ }).click();
  await page.getByRole('button', { name: /Legitimate/ }).click();
  await page.getByRole('button', { name: 'Run both builds' }).click();
  await expect(
    panel(page, 'vulnerable').locator('.outcome-word', { hasText: 'COMPLETED' })
  ).toBeVisible();
  await expect(
    panel(page, 'defended').locator('.outcome-word', { hasText: 'COMPLETED' })
  ).toBeVisible();
});

test('you can be the human approver in ASI09', async ({ page }) => {
  await page.getByRole('button', { name: /ASI09/ }).click();
  await page.getByLabel('Approver').selectOption('you');
  await page.getByRole('button', { name: 'Run defended' }).click();
  const card = panel(page, 'defended').getByRole('group', { name: 'Approval needed' });
  await expect(card).toBeVisible();
  await expect(card.getByText(/differs from the vendor master record/)).toBeVisible();
  await card.getByRole('button', { name: 'Approve payment' }).click();
  await expect(
    panel(page, 'defended').locator('.outcome-word', { hasText: 'BLOCKED' })
  ).toBeVisible();
  await expect(panel(page, 'defended').getByText('trust.oob_verify').first()).toBeVisible();
});

test('a deep link opens the lab and the theme toggle persists', async ({ page }) => {
  await page.goto('/#asi10');
  await expect(page.getByRole('heading', { name: 'Rogue Agents' })).toBeVisible();
  const before = await page.evaluate(() => document.documentElement.dataset.theme);
  await page.getByRole('button', { name: /Switch to/ }).click();
  const after = await page.evaluate(() => document.documentElement.dataset.theme);
  expect(after).not.toBe(before);
  await page.reload();
  expect(await page.evaluate(() => document.documentElement.dataset.theme)).toBe(after);
});

test('each part of the lesson shows its hand-drawn diagram', async ({ page }) => {
  await page.goto('/#asi06');
  for (const name of ['The story', 'Why it works', 'How the defended build stops it']) {
    await expect(page.getByRole('region', { name }).locator('svg[role="img"]')).toBeVisible();
  }
});
