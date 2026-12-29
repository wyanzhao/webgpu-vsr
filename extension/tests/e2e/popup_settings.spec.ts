import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test as base, type BrowserContext, type Page, type Worker } from '@playwright/test';
import { TEST_ORIGIN, expect, launchExtensionContext } from './fixtures';

/**
 * Popup -> UPDATE_SETTINGS -> chrome.storage.local, and persistence of those settings across
 * (a) service-worker termination and (b) a full browser restart with the same profile.
 * The browser is managed here (not by extensionTest) because the test relaunches it.
 */
const test = base.extend<{ userDataDir: string }>({
  // eslint-disable-next-line no-empty-pattern
  userDataDir: async ({}, use) => {
    const dir = mkdtempSync(join(tmpdir(), 'webgpu-vsr-popup-'));
    await use(dir);
    rmSync(dir, { recursive: true, force: true });
  },
});

const SITE_PAGE = '<!doctype html><title>site</title><p>no video here</p>';

async function launch(userDataDir: string): Promise<{ context: BrowserContext; worker: Worker; extensionId: string }> {
  const context = await launchExtensionContext(userDataDir);
  await context.route(`${TEST_ORIGIN}/site/**`, (route) => route.fulfill({ status: 200, contentType: 'text/html', body: SITE_PAGE }));
  const worker = context.serviceWorkers()[0] ?? (await context.waitForEvent('serviceworker'));
  return { context, worker, extensionId: new URL(worker.url()).host };
}

async function openPopup(context: BrowserContext, extensionId: string, query = ''): Promise<Page> {
  const page = await context.newPage();
  await page.goto(`chrome-extension://${extensionId}/popup.html${query}`);
  await expect(page.locator('body')).toHaveAttribute('data-ready', 'true');
  return page;
}

async function storedSettings(worker: Worker): Promise<unknown> {
  return worker.evaluate(async () => (await chrome.storage.local.get('settings')).settings);
}

const EXPECTED = {
  enabled: false,
  vsrEnabled: true,
  qualityLevel: 2,
  modelProfile: 'highbitrate',
  sharpness: 0.8,
  hudEnabled: true,
  fastFp16: true,
  vsrOnAne: false,
  anePrecision: 'int8',
  qualityLock: false,
  autoAne: false,
  profiles: {},
  trueHdrEnabled: true,
  trueHdrLuminance: 1200,
  trueHdrContrast: 140,
  trueHdrSaturation: 125,
  trueHdrMiddleGray: 65,
  trueHdrDebanding: false,
  vfgEnabled: true,
  vfgShotCutDetection: false,
  siteOverrides: { localhost: false },
};

async function expectPopupFits(page: Page): Promise<void> {
  const box = await page.evaluate(() => ({
    scrollHeight: document.body.scrollHeight,
    clientHeight: document.body.clientHeight,
    scrollWidth: document.body.scrollWidth,
    clientWidth: document.body.clientWidth,
  }));
  expect(box.scrollHeight).toBeLessThanOrEqual(580);
  expect(box.scrollHeight).toBeLessThanOrEqual(box.clientHeight + 1);
  expect(box.scrollWidth).toBeLessThanOrEqual(box.clientWidth + 1);
}

async function expectPopupShows(page: Page): Promise<void> {
  await expect(page.locator('#enabled')).not.toBeChecked();
  await expect(page.locator('#vsr-enabled')).toBeChecked();
  await expect(page.locator('#vsr-body')).toBeVisible();
  await expect(page.locator('#quality')).toHaveValue('2');
  await expect(page.locator('#model-profile')).toHaveValue('highbitrate');
  await expect(page.locator('#sharpness')).toHaveValue('0.8');
  await expect(page.locator('#sharpness-value')).toHaveText('0.80');
  await expect(page.locator('#hud')).toBeChecked();
  await expect(page.locator('#fast-fp16')).toBeChecked();
  await expect(page.locator('#truehdr-enabled')).toBeChecked();
  await expect(page.locator('#truehdr-body')).toBeVisible();
  await expect(page.locator('#truehdr-luminance')).toHaveValue('1200');
  await expect(page.locator('#truehdr-luminance-value')).toHaveText('1200 nits');
  await expect(page.locator('#truehdr-debanding')).not.toBeChecked();
  await expect(page.locator('#truehdr-contrast')).toHaveValue('140');
  await expect(page.locator('#truehdr-contrast-value')).toHaveText('140');
  await expect(page.locator('#truehdr-saturation')).toHaveValue('125');
  await expect(page.locator('#truehdr-saturation-value')).toHaveText('125');
  await expect(page.locator('#truehdr-middle-gray')).toHaveValue('65');
  await expect(page.locator('#truehdr-middle-gray-value')).toHaveText('65');
  await expect(page.locator('#vfg-enabled')).toBeChecked();
  await expect(page.locator('#vfg-body')).toBeVisible();
  await expect(page.locator('#vfg-shot-cut')).not.toBeChecked();
  await expect(page.locator('#status')).toHaveText('Off');
}

test('popup writes settings to chrome.storage.local and they persist across SW termination and browser restart', async ({ userDataDir }) => {
  let { context, worker, extensionId } = await launch(userDataDir);
  try {
    // A real site tab so the per-site switch has a hostname.
    const site = await context.newPage();
    await site.goto(`${TEST_ORIGIN}/site/index.html`);
    const tabId = await worker.evaluate(async (url) => (await chrome.tabs.query({ url }))[0]?.id ?? -1, `${TEST_ORIGIN}/site/index.html`);
    expect(tabId).toBeGreaterThanOrEqual(0);

    const popup = await openPopup(context, extensionId, `?tabId=${tabId}`);
    await expect(popup.locator('#enabled')).toBeChecked();
    await expect(popup.locator('#quality')).toHaveValue('1');
    await expect(popup.locator('#site-host')).toHaveText('localhost');
    await expect(popup.locator('#site-enabled')).toBeEnabled();
    await expect(popup.locator('#site-enabled')).toBeChecked();

    // Default card visibility: VSR expanded, TrueHDR & VFG collapsed
    await expect(popup.locator('#vsr-enabled')).toBeChecked();
    await expect(popup.locator('#vsr-body')).toBeVisible();
    await expect(popup.locator('#truehdr-enabled')).not.toBeChecked();
    await expect(popup.locator('#truehdr-body')).toBeHidden();
    await expect(popup.locator('#vfg-enabled')).not.toBeChecked();
    await expect(popup.locator('#vfg-body')).toBeHidden();

    // Regression: popup must fit inside browser popover height budget (580 px) without clipping
    // or horizontal overflow in the default state.
    await expectPopupFits(popup);

    // Each control round-trips through the service worker into storage.
    await popup.locator('#quality').selectOption('2');
    await expect.poll(async () => ((await storedSettings(worker)) as { qualityLevel: number }).qualityLevel).toBe(2);
    await popup.locator('#model-profile').selectOption('highbitrate');
    await expect.poll(async () => ((await storedSettings(worker)) as { modelProfile: string }).modelProfile).toBe('highbitrate');
    await popup.locator('#sharpness').fill('0.8');
    await expect.poll(async () => ((await storedSettings(worker)) as { sharpness: number }).sharpness).toBe(0.8);
    await popup.locator('#hud').click();
    await expect.poll(async () => ((await storedSettings(worker)) as { hudEnabled: boolean }).hudEnabled).toBe(true);
    await popup.locator('#fast-fp16').click();
    await expect.poll(async () => ((await storedSettings(worker)) as { fastFp16: boolean }).fastFp16).toBe(true);

    // TrueHDR card: enable, expand tuning, test sliders + Reset to NVIDIA defaults, then set target values
    await popup.locator('#truehdr-enabled').click();
    await expect(popup.locator('#truehdr-body')).toBeVisible();
    await expect.poll(async () => ((await storedSettings(worker)) as { trueHdrEnabled: boolean }).trueHdrEnabled).toBe(true);
    await popup.locator('#truehdr-luminance').fill('1500');
    await expect.poll(async () => ((await storedSettings(worker)) as { trueHdrLuminance: number }).trueHdrLuminance).toBe(1500);
    await popup.locator('summary.tuning-summary').click();
    await popup.locator('#truehdr-contrast').fill('160');
    await expect.poll(async () => ((await storedSettings(worker)) as { trueHdrContrast: number }).trueHdrContrast).toBe(160);
    await popup.locator('#truehdr-debanding').click();
    await expect.poll(async () => ((await storedSettings(worker)) as { trueHdrDebanding: boolean }).trueHdrDebanding).toBe(false);
    // Reset button restores NVIDIA 1.3 defaults (650 nits, 100/100/50, debanding ON)
    await popup.locator('#truehdr-reset').click();
    await expect.poll(async () => {
      const s = (await storedSettings(worker)) as Record<string, unknown>;
      return [s.trueHdrLuminance, s.trueHdrContrast, s.trueHdrSaturation, s.trueHdrMiddleGray, s.trueHdrDebanding];
    }).toEqual([650, 100, 100, 50, true]);
    await expect(popup.locator('#truehdr-luminance-value')).toHaveText('650 nits');
    await expect(popup.locator('#truehdr-debanding')).toBeChecked();

    // Now set the persisted target TrueHDR + VFG values
    await popup.locator('#truehdr-luminance').fill('1200');
    await expect.poll(async () => ((await storedSettings(worker)) as { trueHdrLuminance: number }).trueHdrLuminance).toBe(1200);
    await popup.locator('#truehdr-contrast').fill('140');
    await expect.poll(async () => ((await storedSettings(worker)) as { trueHdrContrast: number }).trueHdrContrast).toBe(140);
    await popup.locator('#truehdr-saturation').fill('125');
    await expect.poll(async () => ((await storedSettings(worker)) as { trueHdrSaturation: number }).trueHdrSaturation).toBe(125);
    await popup.locator('#truehdr-middle-gray').fill('65');
    await expect.poll(async () => ((await storedSettings(worker)) as { trueHdrMiddleGray: number }).trueHdrMiddleGray).toBe(65);
    await popup.locator('#truehdr-debanding').click();
    await expect.poll(async () => ((await storedSettings(worker)) as { trueHdrDebanding: boolean }).trueHdrDebanding).toBe(false);

    // VFG card: enable & toggle shot-cut detection
    await popup.locator('#vfg-enabled').click();
    await expect(popup.locator('#vfg-body')).toBeVisible();
    await expect.poll(async () => ((await storedSettings(worker)) as { vfgEnabled: boolean }).vfgEnabled).toBe(true);
    await popup.locator('#vfg-shot-cut').click();
    await expect.poll(async () => ((await storedSettings(worker)) as { vfgShotCutDetection: boolean }).vfgShotCutDetection).toBe(false);

    // VSR toggle collapse/expand check
    await popup.locator('#vsr-enabled').click();
    await expect(popup.locator('#vsr-body')).toBeHidden();
    await expect.poll(async () => ((await storedSettings(worker)) as { vsrEnabled: boolean }).vsrEnabled).toBe(false);
    await popup.locator('#vsr-enabled').click();
    await expect(popup.locator('#vsr-body')).toBeVisible();
    await expect.poll(async () => ((await storedSettings(worker)) as { vsrEnabled: boolean }).vsrEnabled).toBe(true);

    await popup.locator('#site-enabled').click();
    await expect.poll(async () => ((await storedSettings(worker)) as { siteOverrides: object }).siteOverrides).toEqual({ localhost: false });
    await expect.poll(() => worker.evaluate((id) => chrome.action.getBadgeText({ tabId: id }), tabId)).toBe('OFF');
    await popup.locator('#enabled').click();
    await expect.poll(() => storedSettings(worker)).toEqual(EXPECTED);
    await expectPopupShows(popup);

    // (a) Terminate the service worker through the DevTools protocol (Target.closeTarget), then
    // talk to the extension again: a fresh worker must serve the persisted settings. A marker
    // global set before termination proves the new worker is a new execution context.
    await worker.evaluate(() => {
      (self as unknown as { __webgpuVsrMarker?: string }).__webgpuVsrMarker = 'before-termination';
    });
    expect(await worker.evaluate(() => (self as unknown as { __webgpuVsrMarker?: string }).__webgpuVsrMarker ?? null)).toBe('before-termination');
    const cdp = await context.newCDPSession(popup);
    const swTargets = async (): Promise<Array<{ targetId: string; url: string }>> =>
      (await cdp.send('Target.getTargets')).targetInfos.filter((t) => t.type === 'service_worker' && t.url.startsWith(`chrome-extension://${extensionId}/`));
    const [original] = await swTargets();
    expect(original).toBeDefined();
    expect((await cdp.send('Target.closeTarget', { targetId: original!.targetId })).success).toBe(true);
    // Stopped: the worker target is gone until something wakes the extension up again.
    await expect.poll(async () => (await swTargets()).length).toBe(0);

    await popup.reload();
    await expect(popup.locator('body')).toHaveAttribute('data-ready', 'true');
    await expectPopupShows(popup);
    // Regression: even with VSR + TrueHDR + VFG all expanded, popup still fits in 580 px.
    await expectPopupFits(popup);
    expect(await popup.evaluate(() => chrome.runtime.sendMessage({ type: 'GET_SETTINGS' }))).toEqual({ type: 'GET_SETTINGS_RESPONSE', settings: EXPECTED });
    // The worker is running again (Chrome keeps the target id of a registration's version; the
    // marker below shows that the global scope is new).
    await expect.poll(async () => (await swTargets()).length).toBe(1);
    worker = context.serviceWorkers()[0] ?? (await context.waitForEvent('serviceworker'));
    expect(await worker.evaluate(() => (self as unknown as { __webgpuVsrMarker?: string }).__webgpuVsrMarker ?? null)).toBeNull();
    expect(await storedSettings(worker)).toEqual(EXPECTED);

    // (b) Full browser restart with the same profile.
    await context.close();
    ({ context, worker, extensionId } = await launch(userDataDir));
    expect(await storedSettings(worker)).toEqual(EXPECTED); // onInstalled/onStartup did not clobber
    const again = await openPopup(context, extensionId);
    await expectPopupShows(again);

    // And the popup still writes after the restart.
    await again.locator('#enabled').click();
    await expect.poll(async () => ((await storedSettings(worker)) as { enabled: boolean }).enabled).toBe(true);
    await expect(again.locator('#status')).not.toHaveText('Off');
  } finally {
    await context.close();
  }
});

test('presets, site-scoped live edits and forgetting restore the global model', async ({ userDataDir }) => {
  const { context, worker, extensionId } = await launch(userDataDir);
  try {
    const page = await context.newPage();
    await page.goto(TEST_ORIGIN + '/site/profiles');
    const id = await worker.evaluate(async () => (await chrome.tabs.query({ active: true }))[0]!.id);
    const popup = await openPopup(context, extensionId, '?tabId=' + id);
    await popup.locator('#profile-name').click();
    await popup.locator('#save-site').click();
    await expect(popup.locator('#profile-name')).toContainText('localhost');
    await popup.locator('#preset').selectOption('smooth');
    await expect(popup.locator('#quality')).toHaveValue('2');
    await expect(popup.locator('#quality-lock')).toBeChecked();
    await expect(popup.locator('#vfg-enabled')).toBeChecked();
    expect(await storedSettings(worker)).toMatchObject({ qualityLevel: 1, profiles: { 'site:localhost': { qualityLevel: 2 } } });
    await popup.locator('#forget').click();
    await expect(popup.locator('#quality')).toHaveValue('1');
    await expect(popup.locator('#quality-lock')).not.toBeChecked();
  } finally {
    await context.close();
  }
});

test('two profile edits made before the first write returns are both kept', async ({ userDataDir }) => {
  const { context, worker, extensionId } = await launch(userDataDir);
  try {
    const page = await context.newPage();
    await page.goto(TEST_ORIGIN + '/site/quick-edits');
    const id = await worker.evaluate(async () => (await chrome.tabs.query({ active: true }))[0]!.id);
    const popup = await openPopup(context, extensionId, '?tabId=' + id);
    await popup.locator('#profile-name').click();
    await popup.locator('#save-site').click();
    await expect(popup.locator('#profile-name')).toContainText('localhost');
    await popup.evaluate(() => {
      const quality = document.querySelector<HTMLSelectElement>('#quality')!;
      const vfg = document.querySelector<HTMLInputElement>('#vfg-enabled')!;
      quality.value = '2';
      quality.dispatchEvent(new Event('change'));
      vfg.checked = true;
      vfg.dispatchEvent(new Event('change'));
    });
    await expect.poll(async () => ((await storedSettings(worker)) as { profiles: Record<string, unknown> }).profiles['site:localhost'])
      .toMatchObject({ vfgEnabled: true });
    expect(await storedSettings(worker)).toMatchObject({ profiles: { 'site:localhost': { qualityLevel: 2, vfgEnabled: true } } });
    await expect(popup.locator('#quality')).toHaveValue('2');
    await expect(popup.locator('#vfg-enabled')).toBeChecked();
  } finally {
    await context.close();
  }
});

test('a registered Core ML host enables the Neural Engine switches without WebNN', async ({ userDataDir }) => {
  const { context, worker, extensionId } = await launch(userDataDir);
  try {
    const without = await openPopup(context, extensionId);
    expect(await without.evaluate(() => 'ml' in navigator)).toBe(false);
    await expect(without.locator('#vsr-on-ane')).toBeDisabled();
    await expect(without.locator('#ane-flags-row')).toBeVisible();
    await expect(without.locator('#ane-precision-row')).toBeHidden();

    // Stands in for native-benchmark/Host: a length-prefixed error reply to an empty setup.
    const host = join(userDataDir, 'host.sh');
    writeFileSync(host, `#!/bin/sh\nprintf '\\020\\000\\000\\000{"error":"test"}'\n`, { mode: 0o755 });
    mkdirSync(join(userDataDir, 'NativeMessagingHosts'), { recursive: true });
    writeFileSync(join(userDataDir, 'NativeMessagingHosts', 'com.metalvsr.coreml.json'), JSON.stringify({
      name: 'com.metalvsr.coreml', description: 'test', type: 'stdio', path: host,
      allowed_origins: [`chrome-extension://${extensionId}/`],
    }));
    const popup = await openPopup(context, extensionId);
    await expect(popup.locator('#vsr-on-ane')).toBeEnabled();
    await expect(popup.locator('#auto-ane')).toBeEnabled();
    await expect(popup.locator('#ane-sub')).toContainText('Core ML host');
    await expect(popup.locator('#ane-flags-row')).toBeHidden();
    await expect(popup.locator('#ane-precision')).toHaveValue('int8');
    await popup.locator('#ane-precision').selectOption('fp16');
    await expect.poll(async () => ((await storedSettings(worker)) as { anePrecision: string }).anePrecision).toBe('fp16');
    await expect(popup.locator('#ane-precision-sub')).toContainText('original network');
    await expectPopupFits(popup);
  } finally {
    await context.close();
  }
});

test('screen profile follows the playing tab, exported stats omit browsing context', async ({ userDataDir }) => {
  const { serveStatic } = await import('./fixtures');
  const { playerPage, tabIdFor, waitForTelemetry, servePage } = await import('./session_helpers');
  const { context, worker, extensionId } = await launch(userDataDir);
  try {
    await serveStatic(context);
    const url = await servePage(context, 'screen-setting', playerPage([
      { id: 'probe', width: 1200, height: 675, clip: 'clip_540p30.webm', loop: true },
    ]));
    const page = await context.newPage();
    await page.goto(url);
    const id = await tabIdFor(worker, url);
    await waitForTelemetry(worker, id, t => !!t.displayHz && t.presentedFrames > 5);
    const popup = await openPopup(context, extensionId, '?tabId=' + id);
    await popup.locator('#profile-name').click();
    await popup.locator('#save-screen').click();
    await expect(popup.locator('#profile-name')).toContainText('Editing screen');
    await popup.locator('#quality').selectOption('2');
    await expect.poll(async () => {
      const stored = await storedSettings(worker) as { profiles: Record<string, { qualityLevel: number }> };
      return Object.values(stored.profiles)[0]?.qualityLevel;
    }).toBe(2);
    await page.bringToFront();
    await waitForTelemetry(worker, id, t => t.activeModel.includes('medium'));
    await popup.bringToFront();
    const download = popup.waitForEvent('download', { timeout: 8000 });
    await popup.locator('#export').click();
    const { readFileSync } = await import('node:fs');
    const json = readFileSync(await (await download).path(), 'utf8');
    expect(json).not.toMatch(/localhost|screen-setting|aneFallback/);
    expect(JSON.parse(json)[0]).toHaveProperty('displayHz');
    await popup.locator('#forget').click();
    await page.bringToFront();
    await waitForTelemetry(worker, id, t => t.activeModel.includes('low'));
  } finally {
    await context.close();
  }
});
