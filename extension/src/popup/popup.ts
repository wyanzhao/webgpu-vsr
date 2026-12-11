/**
 * Action popup: settings controls and the active tab's live session readout.
 *
 * Writes go through UPDATE_SETTINGS (the service worker serialises read-modify-write of
 * chrome.storage.local); content scripts pick changes up via storage.onChanged and the
 * SETTINGS_CHANGED broadcast. The tab readout polls GET_TAB_STATE once per second.
 *
 * The target tab is the active tab of the current window, or `?tabId=<id>` when the popup page is
 * opened directly (e.g. in its own tab for inspection).
 */

import { LOG_PREFIX, httpHostname } from '../shared/env';
import { sendRequest, type SessionTelemetry, type TabState, type VideoReport } from '../shared/messages';
import {
  DEFAULT_SETTINGS,
  MODEL_PROFILE_LABELS,
  QUALITY_LABELS,
  coerceModelProfile,
  coerceQualityLevel,
  coerceTrueHdrContrast,
  coerceTrueHdrLuminance,
  coerceTrueHdrMiddleGray,
  coerceTrueHdrSaturation,
  loadSettings,
  siteOverrideFor,
  watchSettings,
  type ModelProfile,
  type SettingsPatch,
  type UserSettings,
} from '../shared/settings';

const $ = <T extends HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`popup element #${id} missing`);
  return el as T;
};

const ui = {
  status: $<HTMLSpanElement>('status'),
  enabled: $<HTMLInputElement>('enabled'),
  site: $<HTMLInputElement>('site-enabled'),
  siteHost: $<HTMLSpanElement>('site-host'),
  hud: $<HTMLInputElement>('hud'),
  vsrEnabled: $<HTMLInputElement>('vsr-enabled'),
  vsrBody: $<HTMLDivElement>('vsr-body'),
  modelProfile: $<HTMLSelectElement>('model-profile'),
  modelProfileSub: $<HTMLSpanElement>('model-profile-sub'),
  quality: $<HTMLSelectElement>('quality'),
  qualitySub: $<HTMLSpanElement>('quality-sub'),
  fastFp16: $<HTMLInputElement>('fast-fp16'),
  aneRow: $<HTMLDivElement>('ane-row'),
  aneSub: $<HTMLSpanElement>('ane-sub'),
  vsrOnAne: $<HTMLInputElement>('vsr-on-ane'),
  aneFlagsRow: $<HTMLDivElement>('ane-flags-row'),
  aneFlags: $<HTMLButtonElement>('ane-flags'),
  sharpness: $<HTMLInputElement>('sharpness'),
  sharpnessValue: $<HTMLOutputElement>('sharpness-value'),
  trueHdrEnabled: $<HTMLInputElement>('truehdr-enabled'),
  trueHdrDisplayBadge: $<HTMLSpanElement>('truehdr-display-badge'),
  trueHdrBody: $<HTMLDivElement>('truehdr-body'),
  trueHdrLuminance: $<HTMLInputElement>('truehdr-luminance'),
  trueHdrLuminanceValue: $<HTMLOutputElement>('truehdr-luminance-value'),
  trueHdrDebanding: $<HTMLInputElement>('truehdr-debanding'),
  trueHdrContrast: $<HTMLInputElement>('truehdr-contrast'),
  trueHdrContrastValue: $<HTMLOutputElement>('truehdr-contrast-value'),
  trueHdrSaturation: $<HTMLInputElement>('truehdr-saturation'),
  trueHdrSaturationValue: $<HTMLOutputElement>('truehdr-saturation-value'),
  trueHdrMiddleGray: $<HTMLInputElement>('truehdr-middle-gray'),
  trueHdrMiddleGrayValue: $<HTMLOutputElement>('truehdr-middle-gray-value'),
  trueHdrReset: $<HTMLButtonElement>('truehdr-reset'),
  vfgEnabled: $<HTMLInputElement>('vfg-enabled'),
  vfgBody: $<HTMLDivElement>('vfg-body'),
  vfgShotCut: $<HTMLInputElement>('vfg-shot-cut'),
  videos: $<HTMLUListElement>('videos'),
  error: $<HTMLParagraphElement>('error'),
};

const QUALITY_SUBTITLES: Record<UserSettings['qualityLevel'], string> = {
  1: 'Folded U-Net (16-64 ch), 2x internal',
  2: 'Folded U-Net (32-64 ch), 2x internal',
  3: 'Unfolded U-Net (32-64 ch), full-res 2x',
};

const MODEL_PROFILE_SUBTITLES: Record<ModelProfile, string> = {
  streaming: 'VSR 1.3 tuned for YouTube / Bilibili streams',
  highbitrate: 'VSR 1.3 detail-preserving for high-bitrate video',
  standard: 'Classic RTX VSR balanced reconstruction',
};

let settings: UserSettings | null = null;
let tabState: TabState | null = null;
let tabId: number | null = null;
let tabHost: string | null = null;
let pendingWrites = 0;
let pollTimer: number | null = null;
let displayHasHdr = typeof window.matchMedia === 'function' ? window.matchMedia('(dynamic-range: high)').matches : false;

function host(): string | null {
  return tabHost ?? tabState?.host ?? null;
}

function showError(message: string | null): void {
  ui.error.hidden = message === null;
  ui.error.textContent = message ?? '';
}

function dims(w: number, h: number): string {
  return `${w}×${h}`;
}

function formatActiveTitle(t: SessionTelemetry | null): string {
  const stages = t?.activeStages;
  if (!stages) return 'Super-resolving';
  const tags: string[] = [];
  if (stages.vsr) tags.push(t?.vsrBackend === 'ane' ? 'VSR (ANE)' : 'VSR');
  if (stages.trueHdr) tags.push('HDR');
  if (stages.vfg === 'active') tags.push('2×');
  return tags.length > 0 ? `Active · ${tags.join(' + ')}` : 'Active';
}

function describeVideo(v: VideoReport): { title: string; detail: string } {
  const t = v.telemetry;
  switch (v.state) {
    case 'active': {
      if (!t) {
        return {
          title: 'Active',
          detail: `${dims(v.sourceWidth, v.sourceHeight)} → ${dims(v.targetWidth, v.targetHeight)}`,
        };
      }
      const range = t.dynamicRange === 'hdr-edr' ? ` · EDR ${t.hdrPeakNits ? `${Math.round(t.hdrPeakNits)} nit` : 'P3'}` : '';
      const fpsText =
        t.activeStages?.vfg === 'active' && typeof t.sourceFps === 'number' && t.sourceFps > 0
          ? `${t.sourceFps.toFixed(1)} → ${t.fps.toFixed(1)} fps`
          : `${t.fps.toFixed(1)} fps`;
      const timing = t.timingSource === 'timestamp' ? 'GPU timestamps' : 'CPU cadence';
      const aneText = t.vsrBackend === 'ane' && typeof t.aneMs === 'number' ? ` · ANE ${t.aneMs.toFixed(2)} ms` : '';
      const detail =
        `${dims(t.inputWidth, t.inputHeight)} → ${dims(t.outputWidth, t.outputHeight)} · ${t.activeModel}${range}\n` +
        `GPU ${t.gpuTimeMeanMs.toFixed(2)} ms (p95 ${t.gpuTimeP95Ms.toFixed(2)})${aneText} · ${fpsText} · ${t.droppedFrames} dropped · ${timing}`;
      return { title: formatActiveTitle(t), detail };
    }
    case 'eligible':
      return {
        title: 'Eligible',
        detail: `${dims(v.sourceWidth, v.sourceHeight)} → ${dims(v.targetWidth, v.targetHeight)} · waiting for the GPU session`,
      };
    case 'error':
      return { title: 'GPU session failed', detail: v.error ?? 'unknown error' };
    case 'ineligible':
    default:
      return {
        title: `Not applied (check ${v.point ?? '?'} of 8)`,
        detail: `${v.reasonText ?? v.reason ?? ''}${v.sourceWidth > 0 ? ` · ${dims(v.sourceWidth, v.sourceHeight)}` : ''}`,
      };
  }
}

function renderStatus(videos: VideoReport[]): void {
  let state: string;
  let text: string;
  const h = host();
  if (!settings) {
    state = 'pending';
    text = '…';
  } else if (!settings.enabled) {
    state = 'off';
    text = 'Off';
  } else if (h && siteOverrideFor(settings, h) === false) {
    state = 'off';
    text = 'Off for site';
  } else if (!settings.vsrEnabled && !settings.trueHdrEnabled && !settings.vfgEnabled) {
    state = 'off';
    text = 'Off';
  } else if (videos.some((v) => v.state === 'active')) {
    state = 'active';
    text = 'Active';
  } else if (videos.some((v) => v.state === 'error')) {
    state = 'error';
    text = 'Error';
  } else if (videos.some((v) => v.state === 'eligible')) {
    state = 'ready';
    text = 'Ready';
  } else if (videos.length > 0) {
    state = 'skipped';
    text = 'Not applied';
  } else {
    state = 'off';
    text = 'No video';
  }
  ui.status.dataset.state = state;
  ui.status.textContent = text;
}

function syncRange(input: HTMLInputElement, output: HTMLOutputElement, value: number, format: (v: number) => string): void {
  if (document.activeElement !== input) input.value = String(value);
  output.value = format(Number(input.value));
}

/** Both flags are needed: WebNN itself, and Core ML honouring deviceType 'npu'. */
const WEBNN_FLAG_URL = 'chrome://flags/#web-machine-learning-neural-network';
const ANE_FLAG_URL = 'chrome://flags/#webnn-coreml-explicit-gpu-or-npu';

/** Chrome/Chromium builds only: Safari has no WebNN and runs the same popup. */
function isChromium(): boolean {
  return typeof navigator !== 'undefined' && /(?:Headless)?Chrome\//.test(navigator.userAgent) && typeof chrome?.tabs?.create === 'function';
}

function renderAne(s: UserSettings, videos: VideoReport[]): void {
  const chromium = isChromium();
  ui.aneRow.hidden = !chromium;
  if (!chromium) {
    ui.aneFlagsRow.hidden = true;
    return;
  }
  const webnn = 'ml' in navigator;
  ui.vsrOnAne.checked = s.vsrOnAne;
  // Without WebNN the switch can still be turned off, never on.
  ui.vsrOnAne.disabled = !webnn && !s.vsrOnAne;
  const fallback = videos.map((v) => v.telemetry?.aneFallback).find((r): r is string => typeof r === 'string');
  const running = videos.some((v) => v.telemetry?.vsrBackend === 'ane');
  const runningWithVfg = videos.some((v) => v.telemetry?.vsrBackend === 'ane' && v.telemetry?.activeStages?.vfg === 'active');
  if (!webnn) {
    ui.aneSub.textContent = 'Needs WebNN: enable #web-machine-learning-neural-network and #webnn-coreml-explicit-gpu-or-npu';
  } else if (fallback) {
    ui.aneSub.textContent = `Using WebGPU: ${fallback}`;
  } else if (runningWithVfg) {
    ui.aneSub.textContent = 'Running on the Neural Engine (with GPU Frame Gen)';
  } else if (running) {
    ui.aneSub.textContent = 'Running on the Neural Engine (1 frame latency)';
  } else {
    ui.aneSub.textContent = 'Experimental: VSR on the ANE via WebNN';
  }
  ui.aneFlagsRow.hidden = webnn && !(fallback && /flags/.test(fallback));
}

function render(): void {
  const videos = tabState ? tabState.frames.flatMap((f) => f.videos) : [];
  renderStatus(videos);
  if (settings) {
    const h = host();
    ui.enabled.checked = settings.enabled;
    ui.hud.checked = settings.hudEnabled;
    ui.site.disabled = h === null;
    ui.site.checked = h === null ? false : siteOverrideFor(settings, h) !== false;
    ui.siteHost.textContent = h ?? 'No website in this tab';
    ui.siteHost.title = h ?? '';

    // VSR card
    ui.vsrEnabled.checked = settings.vsrEnabled;
    ui.vsrBody.hidden = !settings.vsrEnabled;
    ui.fastFp16.checked = settings.fastFp16;
    renderAne(settings, videos);
    ui.modelProfile.value = settings.modelProfile;
    ui.modelProfile.title = MODEL_PROFILE_LABELS[settings.modelProfile];
    ui.modelProfileSub.textContent =
      settings.qualityLevel === 3 && settings.modelProfile !== 'standard'
        ? 'High uses classic RTX VSR unfolded weights'
        : MODEL_PROFILE_SUBTITLES[settings.modelProfile];
    ui.quality.value = String(settings.qualityLevel);
    ui.quality.title = QUALITY_LABELS[settings.qualityLevel];
    ui.qualitySub.textContent = QUALITY_SUBTITLES[settings.qualityLevel];
    syncRange(ui.sharpness, ui.sharpnessValue, settings.sharpness, (v) => v.toFixed(2));

    // TrueHDR card
    ui.trueHdrEnabled.checked = settings.trueHdrEnabled;
    ui.trueHdrBody.hidden = !settings.trueHdrEnabled;
    ui.trueHdrDisplayBadge.hidden = displayHasHdr;
    ui.trueHdrDebanding.checked = settings.trueHdrDebanding;
    syncRange(ui.trueHdrLuminance, ui.trueHdrLuminanceValue, settings.trueHdrLuminance, (v) => `${Math.round(v)} nits`);
    syncRange(ui.trueHdrContrast, ui.trueHdrContrastValue, settings.trueHdrContrast, (v) => String(Math.round(v)));
    syncRange(ui.trueHdrSaturation, ui.trueHdrSaturationValue, settings.trueHdrSaturation, (v) => String(Math.round(v)));
    syncRange(ui.trueHdrMiddleGray, ui.trueHdrMiddleGrayValue, settings.trueHdrMiddleGray, (v) => String(Math.round(v)));

    // VFG card
    ui.vfgEnabled.checked = settings.vfgEnabled;
    ui.vfgBody.hidden = !settings.vfgEnabled;
    ui.vfgShotCut.checked = settings.vfgShotCutDetection;
  }

  const items: HTMLLIElement[] = [];
  if (tabId === null) {
    const li = document.createElement('li');
    li.className = 'empty';
    li.textContent = 'No active tab';
    items.push(li);
  } else if (videos.length === 0) {
    const li = document.createElement('li');
    li.className = 'empty';
    li.textContent = tabState?.host ? 'No video found on this page' : 'This page cannot be enhanced (no content script)';
    items.push(li);
  } else {
    for (const v of videos) {
      const { title, detail } = describeVideo(v);
      const li = document.createElement('li');
      li.dataset.videoId = v.id;
      const t = document.createElement('div');
      t.className = 'video-title';
      t.dataset.state = v.state;
      t.textContent = title;
      const d = document.createElement('div');
      d.className = 'video-detail';
      d.textContent = detail;
      li.append(t, d);
      items.push(li);
    }
  }
  ui.videos.replaceChildren(...items);
}

async function update(patch: SettingsPatch): Promise<void> {
  pendingWrites++;
  try {
    const response = await sendRequest({ type: 'UPDATE_SETTINGS', patch });
    settings = response.settings;
    showError(null);
  } catch (err) {
    showError(`Could not save settings: ${err instanceof Error ? err.message : String(err)}`);
    settings = await loadSettings().catch(() => settings);
  } finally {
    pendingWrites--;
    render();
  }
}

async function refreshTabState(): Promise<void> {
  if (tabId === null) return;
  try {
    const response = await sendRequest({ type: 'GET_TAB_STATE', tabId });
    tabState = response.state;
    if (pendingWrites === 0) settings = response.settings;
    render();
  } catch (err) {
    console.warn(`${LOG_PREFIX} tab state unavailable`, err);
  }
}

async function resolveTab(): Promise<void> {
  const param = new URLSearchParams(location.search).get('tabId');
  if (param !== null && /^\d+$/.test(param)) {
    tabId = Number(param);
    try {
      const tab = await chrome.tabs.get(tabId);
      tabHost = httpHostname(tab.url);
    } catch {
      tabHost = null;
    }
    return;
  }
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (tab && typeof tab.id === 'number' && !(tab.url ?? '').startsWith(chrome.runtime.getURL(''))) {
    tabId = tab.id;
    tabHost = httpHostname(tab.url);
  }
}

function bind(): void {
  ui.enabled.addEventListener('change', () => void update({ enabled: ui.enabled.checked }));
  ui.hud.addEventListener('change', () => void update({ hudEnabled: ui.hud.checked }));
  ui.site.addEventListener('change', () => {
    const h = host();
    if (h) void update({ siteOverrides: { [h]: ui.site.checked } });
  });

  // VSR controls
  ui.vsrEnabled.addEventListener('change', () => void update({ vsrEnabled: ui.vsrEnabled.checked }));
  ui.fastFp16.addEventListener('change', () => void update({ fastFp16: ui.fastFp16.checked }));
  ui.vsrOnAne.addEventListener('change', () => void update({ vsrOnAne: ui.vsrOnAne.checked }));
  ui.aneFlags.addEventListener('click', () => {
    const url = 'ml' in navigator ? ANE_FLAG_URL : WEBNN_FLAG_URL;
    chrome.tabs.create({ url }).catch((err: unknown) => {
      ui.aneSub.textContent = `Open ${url} manually (${err instanceof Error ? err.message : String(err)})`;
    });
  });
  ui.modelProfile.addEventListener('change', () => {
    const p = coerceModelProfile(ui.modelProfile.value);
    if (p !== null) void update({ modelProfile: p });
  });
  ui.quality.addEventListener('change', () => {
    const q = coerceQualityLevel(Number(ui.quality.value));
    if (q !== null) void update({ qualityLevel: q });
  });
  ui.sharpness.addEventListener('input', () => {
    ui.sharpnessValue.value = Number(ui.sharpness.value).toFixed(2);
  });
  ui.sharpness.addEventListener('change', () => void update({ sharpness: Number(ui.sharpness.value) }));

  // TrueHDR controls
  ui.trueHdrEnabled.addEventListener('change', () => void update({ trueHdrEnabled: ui.trueHdrEnabled.checked }));
  ui.trueHdrDebanding.addEventListener('change', () => void update({ trueHdrDebanding: ui.trueHdrDebanding.checked }));
  ui.trueHdrLuminance.addEventListener('input', () => {
    ui.trueHdrLuminanceValue.value = `${Math.round(Number(ui.trueHdrLuminance.value))} nits`;
  });
  ui.trueHdrLuminance.addEventListener('change', () => {
    const v = coerceTrueHdrLuminance(Number(ui.trueHdrLuminance.value));
    if (v !== null) void update({ trueHdrLuminance: v });
  });
  ui.trueHdrContrast.addEventListener('input', () => {
    ui.trueHdrContrastValue.value = String(Math.round(Number(ui.trueHdrContrast.value)));
  });
  ui.trueHdrContrast.addEventListener('change', () => {
    const v = coerceTrueHdrContrast(Number(ui.trueHdrContrast.value));
    if (v !== null) void update({ trueHdrContrast: v });
  });
  ui.trueHdrSaturation.addEventListener('input', () => {
    ui.trueHdrSaturationValue.value = String(Math.round(Number(ui.trueHdrSaturation.value)));
  });
  ui.trueHdrSaturation.addEventListener('change', () => {
    const v = coerceTrueHdrSaturation(Number(ui.trueHdrSaturation.value));
    if (v !== null) void update({ trueHdrSaturation: v });
  });
  ui.trueHdrMiddleGray.addEventListener('input', () => {
    ui.trueHdrMiddleGrayValue.value = String(Math.round(Number(ui.trueHdrMiddleGray.value)));
  });
  ui.trueHdrMiddleGray.addEventListener('change', () => {
    const v = coerceTrueHdrMiddleGray(Number(ui.trueHdrMiddleGray.value));
    if (v !== null) void update({ trueHdrMiddleGray: v });
  });
  ui.trueHdrReset.addEventListener('click', () => {
    void update({
      trueHdrLuminance: DEFAULT_SETTINGS.trueHdrLuminance,
      trueHdrContrast: DEFAULT_SETTINGS.trueHdrContrast,
      trueHdrSaturation: DEFAULT_SETTINGS.trueHdrSaturation,
      trueHdrMiddleGray: DEFAULT_SETTINGS.trueHdrMiddleGray,
      trueHdrDebanding: DEFAULT_SETTINGS.trueHdrDebanding,
    });
  });

  // VFG controls
  ui.vfgEnabled.addEventListener('change', () => void update({ vfgEnabled: ui.vfgEnabled.checked }));
  ui.vfgShotCut.addEventListener('change', () => void update({ vfgShotCutDetection: ui.vfgShotCut.checked }));

  if (typeof window.matchMedia === 'function') {
    const mq = window.matchMedia('(dynamic-range: high)');
    const onHdrChange = (e: MediaQueryListEvent): void => {
      displayHasHdr = e.matches;
      render();
    };
    mq.addEventListener?.('change', onHdrChange);
  }

  watchSettings((next) => {
    if (pendingWrites > 0) return;
    settings = next;
    render();
  });
  window.addEventListener('pagehide', () => {
    if (pollTimer !== null) window.clearInterval(pollTimer);
  });
}

async function init(): Promise<void> {
  bind();
  try {
    settings = (await sendRequest({ type: 'GET_SETTINGS' })).settings;
  } catch (err) {
    console.warn(`${LOG_PREFIX} service worker unavailable, reading storage`, err);
    settings = await loadSettings();
  }
  try {
    await resolveTab();
  } catch (err) {
    console.warn(`${LOG_PREFIX} active tab unavailable`, err);
  }
  render();
  await refreshTabState();
  pollTimer = window.setInterval(() => void refreshTabState(), 1000);
  document.body.dataset.ready = 'true';
}

void init().catch((err: unknown) => {
  showError(`Popup failed to start: ${err instanceof Error ? err.message : String(err)}`);
});
