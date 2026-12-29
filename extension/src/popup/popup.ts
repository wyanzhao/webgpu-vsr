/**
 * Action popup: settings controls and the active tab's live session readout.
 *
 * Writes go through UPDATE_SETTINGS (the service worker serialises read-modify-write of
 * chrome.storage.local); content scripts pick changes up via storage.onChanged. The tab readout
 * polls GET_TAB_STATE once per second.
 *
 * The target tab is the active tab of the current window, or `?tabId=<id>` when the popup page is
 * opened directly (e.g. in its own tab for inspection).
 */

import { executionLabels } from '../shared/ane_execution';
import { CORE_ML_HOST, LOG_PREFIX, httpHostname } from '../shared/env';
import { sendRequest, type SessionTelemetry, type TabState, type VideoReport } from '../shared/messages';
import {
  DEFAULT_SETTINGS,
  MODEL_PROFILE_LABELS,
  PROFILE_LIMIT,
  QUALITY_LABELS,
  activeProfile,
  applySettingsPatch,
  captureProfile,
  coerceModelProfile,
  displayKey,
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
  anePrecisionRow: $<HTMLDivElement>('ane-precision-row'),
  anePrecision: $<HTMLSelectElement>('ane-precision'),
  anePrecisionSub: $<HTMLSpanElement>('ane-precision-sub'),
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
/** Writes started so far; tells a tab-state poll that its settings are out of date. */
let writes = 0;
/** The optional Core ML host answered; it needs no WebNN. */
let nativeHost = false;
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
  else if (stages.vfg !== 'off') {
    tags.push(({ 'bypassed-display-hz': 'Display limit', 'bypassed-rate': 'Playback speed',
      'bypassed-high-fps': 'High FPS', degraded: 'Real frames first' })[stages.vfg]);
  }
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
      const lines = [detail];
      if (t.webnnMs) {
        const runtime = t.activeModel.includes('-coreml-') ? 'Core ML' : 'WebNN';
        const depth = t.aneDepth ? ` · Depth ${t.aneDepth}` : '';
        lines.push(`Map ${(t.mapMs ?? 0).toFixed(1)} ms · ${runtime} ${t.webnnMs.toFixed(1)} ms mean${depth}`);
      }
      if (t.refreshTicks) lines.push(`Display-paced · ${t.refreshSubmits} submissions`);
      if (t.aneExecution) lines.push(executionLabels[t.aneExecution]);
      if ((t.droppedFrames || t.callbackDrops) && t.ringDrops !== undefined) {
        lines.push(`Callback gaps ${t.callbackDrops ?? 0} · GPU drops ${t.ringDrops} · ANE ${t.aneDrops ?? 0}`);
      }
      lines.push(`Submitted ${t.presentedFrames}`);
      return { title: formatActiveTitle(t), detail: lines.join('\n') };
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

function renderStatus(videos: VideoReport[], settings: UserSettings | null): void {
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
  setText(ui.status, text);
}

/** The popup renders every second; writing equal text again would make live regions repeat it. */
function setText(el: HTMLElement, text: string): void {
  if (el.textContent !== text) el.textContent = text;
}

function syncRange(input: HTMLInputElement, output: HTMLOutputElement, value: number, format: (v: number) => string): void {
  if (document.activeElement !== input) input.value = String(value);
  setText(output, format(Number(input.value)));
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
  $('auto-row').hidden = !chromium;
  // Only the host has both kinds of networks.
  ui.anePrecisionRow.hidden = !chromium || !nativeHost;
  ui.anePrecision.value = s.anePrecision;
  ui.anePrecisionSub.textContent = s.anePrecision === 'fp16'
    ? `The original network, about half as fast${s.qualityLevel === 3 ? ', up to 720p' : ''}`
    : 'About twice as fast, close to the original';
  $<HTMLInputElement>('auto-ane').checked = s.autoAne;
  $<HTMLInputElement>('auto-ane').disabled = !('ml' in navigator) && !nativeHost && !s.autoAne;
  if (!chromium) {
    ui.aneFlagsRow.hidden = true;
    return;
  }
  const webnn = 'ml' in navigator;
  ui.vsrOnAne.checked = s.autoAne ? videos.some(v => v.telemetry?.vsrBackend === 'ane') : s.vsrOnAne;
  const available = webnn || nativeHost;
  // Without a backend the switch can still be turned off, never on.
  ui.vsrOnAne.disabled = s.autoAne || (!available && !s.vsrOnAne);
  const fallback = videos.map((v) => v.telemetry?.aneFallback).find((r): r is string => typeof r === 'string');
  const active = videos.filter((v) => v.telemetry?.vsrBackend === 'ane');
  const states = active.map(v => v.telemetry?.aneExecution);
  const execution = states.find(s => s === 'slow' || s === 'cpu' || s === 'gpu') ?? states[0] ?? 'unknown';
  const vfg = active.filter((v) => v.telemetry?.activeStages?.vfg === 'active');
  if (!available) {
    ui.aneSub.textContent = 'Needs WebNN: enable #web-machine-learning-neural-network and #webnn-coreml-explicit-gpu-or-npu';
  } else if (fallback) {
    ui.aneSub.textContent = `Using WebGPU: ${fallback}`;
  } else if (active.length) {
    ui.aneSub.textContent = executionLabels[execution] + (!vfg.length ? '' : vfg.every((v) => v.telemetry?.aneFlow) ? ' · with Frame Gen' : ' · GPU Frame Gen');
  } else if (s.autoAne) {
    ui.aneSub.textContent = 'Automatic selection · WebGPU for standalone Low';
  } else {
    ui.aneSub.textContent = `Experimental: VSR on the ANE via ${nativeHost ? 'the Core ML host' : 'WebNN'}`;
  }
  ui.aneFlagsRow.hidden = available && !(fallback && /flags/.test(fallback));
}

let screenKey = '';
let scope = '';

function effective(): UserSettings | null {
  return settings && scope ? { ...settings, ...settings.profiles[scope] } : settings;
}

function render(): void {
  const raw = settings;
  const videos = tabState ? tabState.frames.flatMap(f => f.videos) : [];
  const live = videos.find(v => v.state === 'active' && v.telemetry)?.telemetry;
  if (live?.displayHz) screenKey = displayKey(live.displayHz, screen.width, screen.height, devicePixelRatio);
  scope = raw ? activeProfile(raw, host(), screenKey) : '';
  const selected = effective();
  renderStatus(videos, selected);
  const rate = live?.playbackRate ?? 1;
  const hz = live?.displayHz ? ' · ' + Math.round(live.displayHz) + ' Hz' : '';
  $('live-rate').textContent = live ? `${live.inputHeight}p → ${live.outputHeight}p · ${rate}× · ${live.fps.toFixed(1)} fps${hz}` : 'Waiting for video';
  const ane = live?.aneP95Ms ? ` · ANE job ${live.aneP95Ms.toFixed(1)} ms` : '';
  $('live-timing').textContent = live ? `P95 · Real frame ${(live.realP95Ms ?? 0).toFixed(1)} ms${ane} · ${live.droppedFrames} drops` : '';
  $<HTMLButtonElement>('export').disabled = !live;
  $('profile-name').textContent = scope ? 'Editing ' + scope.replace(':', ' · ')
    : isChromium() ? 'Quality lock, auto ANE & profiles' : 'Quality lock & profiles';
  $('scope-label').textContent = (screenKey || 'Play video to detect display') + ' · Site overrides screen. Master, VSR and HUD switches are global.';
  $<HTMLButtonElement>('save-site').disabled = !host();
  $<HTMLButtonElement>('save-screen').disabled = !live?.displayHz;
  $<HTMLButtonElement>('forget').disabled = !scope;
  renderControls(selected, videos);
}

function renderControls(settings: UserSettings | null, videos: VideoReport[]): void {
  $<HTMLInputElement>('quality-lock').checked = settings?.qualityLock ?? false;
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
  // Rebuilding an equal list would move a screen reader's cursor out of it.
  const next = ui.videos.cloneNode() as HTMLUListElement;
  next.append(...items);
  if (!next.isEqualNode(ui.videos)) ui.videos.replaceChildren(...items);
}

async function update(patch: SettingsPatch): Promise<void> {
  if (scope && settings && !patch.profiles && patch.enabled === undefined && patch.vsrEnabled === undefined &&
      patch.hudEnabled === undefined && !patch.siteOverrides) {
    patch = { profiles: { [scope]: captureProfile(applySettingsPatch(effective()!, patch)) } };
  }
  // A profile edit writes a whole snapshot, so the next edit must already see this one.
  if (settings) {
    settings = applySettingsPatch(settings, patch);
    render();
  }
  pendingWrites++;
  writes++;
  let saved: UserSettings | null = null;
  try {
    saved = (await sendRequest({ type: 'UPDATE_SETTINGS', patch })).settings;
    showError(null);
  } catch (err) {
    showError(`Could not save settings: ${err instanceof Error ? err.message : String(err)}`);
    saved = await loadSettings().catch(() => null);
  } finally {
    pendingWrites--;
    // An earlier response does not contain the writes still on their way.
    if (pendingWrites === 0 && saved) settings = saved;
    render();
  }
}

async function refreshTabState(): Promise<void> {
  if (tabId === null) return;
  try {
    const writesBefore = writes;
    const response = await sendRequest({ type: 'GET_TAB_STATE', tabId });
    tabState = response.state;
    if (pendingWrites === 0 && writes === writesBefore) settings = response.settings;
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

function saveProfile(key: string): void {
  const current = effective();
  if (!key || !current) return;
  if (!current.profiles[key] && Object.keys(current.profiles).length >= PROFILE_LIMIT) {
    showError('Profile limit reached. Forget an existing profile first.');
    return;
  }
  void update({ profiles: { [key]: captureProfile(current) } });
}

function bind(): void {
  $('quality-lock').onchange = () => void update({ qualityLock: $<HTMLInputElement>('quality-lock').checked });
  $('auto-ane').onchange = () => void update({ autoAne: $<HTMLInputElement>('auto-ane').checked });
  $('save-site').onclick = () => { if (host()) saveProfile('site:' + host()); };
  $('save-screen').onclick = () => saveProfile(screenKey);
  $('forget').onclick = () => { if (scope) void update({ profiles: { [scope]: null } }); };
  $('export').onclick = () => {
    const samples = tabState?.frames.flatMap(f => f.videos.flatMap(v => {
      if (!v.telemetry) return [];
      const t = { ...v.telemetry };
      delete t.aneFallback;
      return [t];
    }));
    const a = document.createElement('a');
    a.download = 'vsr-playback.json';
    a.href = URL.createObjectURL(new Blob([JSON.stringify(samples, null, 2)], { type: 'application/json' }));
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  const preset = $<HTMLSelectElement>('preset');
  preset.onchange = () => {
    const mode = preset.value;
    preset.value = '';
    if (!mode) return;
    void update({
      qualityLevel: mode === 'eco' ? 1 : 2,
      modelProfile: mode === 'film' ? 'highbitrate' : 'streaming',
      sharpness: mode === 'animation' ? 0.15 : 0.25,
      qualityLock: true, vfgEnabled: mode === 'smooth', fastFp16: false,
      ...(mode === 'eco' ? { trueHdrEnabled: false } : {}),
    });
  };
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
  ui.anePrecision.addEventListener('change', () => void update({ anePrecision: ui.anePrecision.value as UserSettings['anePrecision'] }));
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

/** The host answers an empty setup with an error and exits; Chrome rejects if none is registered. */
async function probeNativeHost(): Promise<void> {
  if (!isChromium() || !chrome.runtime.sendNativeMessage) return;
  try {
    await chrome.runtime.sendNativeMessage(CORE_ML_HOST, {});
    nativeHost = true;
    render();
  } catch {
    // Not installed: the switches keep pointing at the WebNN flags.
  }
}

async function init(): Promise<void> {
  bind();
  void probeNativeHost();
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
