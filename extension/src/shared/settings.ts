/**
 * User settings: schema, defaults, validation and chrome.storage.local persistence.
 *
 * Settings live only in `chrome.storage.local` under one key ({@link SETTINGS_STORAGE_KEY}).
 * Nothing here caches state in memory, so every reader (service worker after a restart,
 * popup, content scripts) sees the persisted value. Stored values are treated as untrusted:
 * every read goes through {@link sanitizeSettings}.
 */

import type { AnePrecision, ModelId } from '../pipeline/types';

/** 1 = RTX VSR Low, 2 = RTX VSR Medium, 3 = RTX VSR High (unfolded). Stored quality 0 migrates to Low. */
export type QualityLevel = 1 | 2 | 3;

/**
 * NVIDIA VideoFX 1.3 VSR model profile:
 * - 'streaming': VSR 1.3 StreamingSR (broadcast_*), tuned for compressed YouTube/Bilibili streams
 * - 'highbitrate': VSR 1.3 HighBitrate (lossless_*), preserves fine texture on clean/high-bitrate streams
 * - 'standard': Classic RTX VSR (low/medium)
 */
export type ModelProfile = 'streaming' | 'highbitrate' | 'standard';

export const MODEL_PROFILES: readonly ModelProfile[] = Object.freeze(['streaming', 'highbitrate', 'standard']);

/** NVIDIA TrueHDR SDK 1.3 parameter bounds (nvVFXTrueHDR.h). */
export const TRUEHDR_LUMINANCE_MIN = 400;
export const TRUEHDR_LUMINANCE_MAX = 2000;
export const TRUEHDR_CONTRAST_MIN = 0;
export const TRUEHDR_CONTRAST_MAX = 200;
export const TRUEHDR_SATURATION_MIN = 0;
export const TRUEHDR_SATURATION_MAX = 200;
export const TRUEHDR_MIDDLE_GRAY_MIN = 10;
export const TRUEHDR_MIDDLE_GRAY_MAX = 100;

/** Canonical key order used by sanitizeSettingsPatch and message validation. */
export const SETTINGS_PATCH_KEYS = [
  'enabled',
  'vsrEnabled',
  'qualityLevel',
  'modelProfile',
  'sharpness',
  'hudEnabled',
  'fastFp16',
  'vsrOnAne',
  'anePrecision',
  'trueHdrEnabled',
  'trueHdrLuminance',
  'trueHdrContrast',
  'trueHdrSaturation',
  'trueHdrMiddleGray',
  'trueHdrDebanding',
  'vfgEnabled',
  'vfgShotCutDetection',
  'siteOverrides',
  'qualityLock',
  'autoAne',
  'profiles',
] as const;

export interface UserSettings {
  enabled: boolean;
  /** Enable RTX Video Super Resolution upscaling (default true). */
  vsrEnabled: boolean;
  qualityLevel: QualityLevel;
  modelProfile: ModelProfile;
  /** Residual gain control in [0, 1]; 0.5 is the network's native output (gain 2*sharpness). */
  sharpness: number;
  hudEnabled: boolean;
  /** Optional native FP16 kernel mode (faster, visually identical; exact f32 when false). */
  fastFp16: boolean;
  /**
   * Experimental (Chrome): run the VSR U-Net body on the Apple Neural Engine through WebNN with or
   * without frame generation. Needs chrome://flags/#web-machine-learning-neural-network and
   * #webnn-coreml-explicit-gpu-or-npu; otherwise the session reports an error (only autoAne falls back to WebGPU).
   */
  vsrOnAne: boolean;
  anePrecision: AnePrecision;
  /** Enable RTX Video Auto HDR (TrueHDR SDR-to-HDR). */
  trueHdrEnabled: boolean;
  /** Target HDR display peak luminance in nits (400..2000, default 650). */
  trueHdrLuminance: number;
  /** TrueHDR contrast control (0..200, default 100). */
  trueHdrContrast: number;
  /** TrueHDR saturation control (0..200, default 100). */
  trueHdrSaturation: number;
  /** TrueHDR middle-gray reference (10..100, default 50). */
  trueHdrMiddleGray: number;
  /** Run DL-Debander before inverse tone mapping (default true; NVIDIA DebandingOff = 0). */
  trueHdrDebanding: boolean;
  /** Enable 2x Video Frame Generation (FGX_Small) with 1-frame lookahead. */
  vfgEnabled: boolean;
  /** Automatic scene-cut fallback via uncertainty_p95 (default true). */
  vfgShotCutDetection: boolean;
  /** Per-hostname explicit enable (true) / disable (false). Absent = follow the site rule. */
  siteOverrides: Record<string, boolean>;
  /** Under load, pause frame generation before skipping TrueHDR debanding. */
  qualityLock: boolean;
  /** Choose WebGPU or the Neural Engine per configuration; overrides vsrOnAne. */
  autoAne: boolean;
  /** Rendering settings by `site:<host>` or `screen:<class>`; a site profile wins over a screen one. */
  profiles: Record<string, PlaybackProfile>;
}

/**
 * A validated partial update. `siteOverrides` entries are merged per host; a `null` value removes
 * the override for that host (the site then follows its rule again).
 */
export interface SettingsPatch {
  enabled?: boolean;
  vsrEnabled?: boolean;
  qualityLevel?: QualityLevel;
  modelProfile?: ModelProfile;
  sharpness?: number;
  hudEnabled?: boolean;
  fastFp16?: boolean;
  vsrOnAne?: boolean;
  anePrecision?: AnePrecision;
  trueHdrEnabled?: boolean;
  trueHdrLuminance?: number;
  trueHdrContrast?: number;
  trueHdrSaturation?: number;
  trueHdrMiddleGray?: number;
  trueHdrDebanding?: boolean;
  vfgEnabled?: boolean;
  vfgShotCutDetection?: boolean;
  siteOverrides?: Record<string, boolean | null>;
  qualityLock?: boolean;
  autoAne?: boolean;
  profiles?: Record<string, PlaybackProfile | null>;
}

export const SETTINGS_STORAGE_KEY = 'settings';

export const DEFAULT_SETTINGS: Readonly<UserSettings> = Object.freeze({
  enabled: true,
  vsrEnabled: true,
  qualityLevel: 1,
  modelProfile: 'streaming',
  sharpness: 0.25,
  hudEnabled: false,
  fastFp16: false,
  vsrOnAne: false,
  anePrecision: 'int8',
  trueHdrEnabled: false,
  trueHdrLuminance: 650,
  trueHdrContrast: 100,
  trueHdrSaturation: 100,
  trueHdrMiddleGray: 50,
  trueHdrDebanding: true,
  vfgEnabled: false,
  vfgShotCutDetection: true,
  siteOverrides: Object.freeze({}) as Record<string, boolean>,
  autoAne: false,
  qualityLock: false,
  profiles: Object.freeze({}),
});

/** Upper bound on stored overrides so a corrupted or hostile value cannot grow without limit. */
export const MAX_SITE_OVERRIDES = 2000;

export const QUALITY_LABELS: Readonly<Record<QualityLevel, string>> = Object.freeze({
  1: 'RTX VSR Low',
  2: 'RTX VSR Medium',
  3: 'RTX VSR High',
});

export const MODEL_PROFILE_LABELS: Readonly<Record<ModelProfile, string>> = Object.freeze({
  streaming: 'Streaming (VSR 1.3)',
  highbitrate: 'High-Bitrate (VSR 1.3)',
  standard: 'Standard (Classic)',
});

/** Model / pipeline identifier used by the GPU pipelines for each quality level (standard profile). */
export const QUALITY_PIPELINE_IDS: Readonly<Record<QualityLevel, string>> = Object.freeze({
  1: 'rtx-vsr-low',
  2: 'rtx-vsr-medium',
  3: 'rtx-vsr-high',
});

export function modelIdForSettings(qualityLevel: QualityLevel, profile: ModelProfile): ModelId {
  if (qualityLevel === 3) return 'high';
  const size = qualityLevel === 2 ? 'medium' : 'low';
  if (profile === 'standard') return size;
  return `${profile}-${size}` as ModelId;
}

export function defaultSettings(): UserSettings {
  return { ...DEFAULT_SETTINGS, profiles: {}, siteOverrides: {} };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/**
 * Canonical hostname key: lower-case, no trailing dot, no port, max 253 chars and only characters
 * valid in a DNS name or an IPv6 literal. Returns null for anything else.
 */
export function normalizeHostname(host: unknown): string | null {
  if (typeof host !== 'string') return null;
  let h = host.trim().toLowerCase();
  if (h.endsWith('.')) h = h.slice(0, -1);
  if (h.length === 0 || h.length > 253) return null;
  if (/^\[[0-9a-f:.]+\]$/.test(h)) return h;
  if (!/^[a-z0-9_-]+(\.[a-z0-9_-]+)*$/.test(h)) return null;
  return h;
}

/** Coerces a quality value; non-integers are rounded, out-of-range values clamped, junk -> null. */
export function coerceQualityLevel(value: unknown): QualityLevel | null {
  if (typeof value !== 'number' || !Number.isFinite(value)) return null;
  const q = Math.min(3, Math.max(1, Math.round(value)));
  return q as QualityLevel;
}

/** Validates a model profile string; returns null for unknown or non-string values. */
export function coerceModelProfile(value: unknown): ModelProfile | null {
  if (value === 'streaming' || value === 'highbitrate' || value === 'standard') return value;
  return null;
}

/** Clamps sharpness into [0, 1]; non-finite or non-number -> null. */
export function coerceSharpness(value: unknown): number | null {
  if (typeof value !== 'number' || !Number.isFinite(value)) return null;
  return Math.min(1, Math.max(0, value));
}

/** Rounds and clamps an integer control into [min, max]; non-finite or non-number -> null. */
export function coerceIntRange(value: unknown, min: number, max: number): number | null {
  if (typeof value !== 'number' || !Number.isFinite(value)) return null;
  return Math.min(max, Math.max(min, Math.round(value)));
}

export function coerceTrueHdrLuminance(value: unknown): number | null {
  return coerceIntRange(value, TRUEHDR_LUMINANCE_MIN, TRUEHDR_LUMINANCE_MAX);
}

export function coerceTrueHdrContrast(value: unknown): number | null {
  return coerceIntRange(value, TRUEHDR_CONTRAST_MIN, TRUEHDR_CONTRAST_MAX);
}

export function coerceTrueHdrSaturation(value: unknown): number | null {
  return coerceIntRange(value, TRUEHDR_SATURATION_MIN, TRUEHDR_SATURATION_MAX);
}

export function coerceTrueHdrMiddleGray(value: unknown): number | null {
  return coerceIntRange(value, TRUEHDR_MIDDLE_GRAY_MIN, TRUEHDR_MIDDLE_GRAY_MAX);
}

function sanitizeOverrides(raw: unknown): Record<string, boolean> {
  const out: Record<string, boolean> = {};
  if (!isRecord(raw)) return out;
  let count = 0;
  for (const [key, value] of Object.entries(raw)) {
    if (count >= MAX_SITE_OVERRIDES) break;
    const host = normalizeHostname(key);
    if (host === null || typeof value !== 'boolean') continue;
    out[host] = value;
    count++;
  }
  return out;
}

// Store only rendering parameters. Site blocking, master switch and HUD stay global.
const PROFILE_FIELDS = [
  'qualityLevel', 'modelProfile', 'sharpness', 'fastFp16', 'vsrOnAne', 'anePrecision', 'autoAne', 'qualityLock',
  'trueHdrEnabled', 'trueHdrDebanding', 'trueHdrLuminance', 'trueHdrContrast',
  'trueHdrSaturation', 'trueHdrMiddleGray', 'vfgEnabled', 'vfgShotCutDetection',
] as const;
export type PlaybackProfile = Pick<UserSettings, typeof PROFILE_FIELDS[number]>;
export const PROFILE_LIMIT = 100;

export function captureProfile(settings: UserSettings): PlaybackProfile {
  return Object.fromEntries(PROFILE_FIELDS.map(k => [k, settings[k]])) as PlaybackProfile;
}

/**
 * Screen class from the measured refresh rate and `screen` / `devicePixelRatio` values. Page zoom
 * scales devicePixelRatio, so it is snapped to the 1x or 2x a macOS display really has.
 */
export function displayKey(hz: number, cssWidth: number, cssHeight: number, pixelRatio: number): string {
  if (!(hz > 0)) return '';
  const scale = pixelRatio > 1.5 ? 2 : 1;
  return 'screen:' + (Math.max(cssWidth, cssHeight) * scale >= 3800 ? '4k' : 'compact') + (hz >= 85 ? '-fast' : '-standard');
}

export function activeProfile(settings: UserSettings, host: string | null, screen: string): string {
  const site = host ? 'site:' + host : '';
  return settings.profiles[site] ? site : settings.profiles[screen] ? screen : '';
}

function readProfiles(raw: unknown, patch: boolean): Record<string, PlaybackProfile | null> {
  const result: Record<string, PlaybackProfile | null> = {};
  if (!isRecord(raw)) return result;
  let count = 0;
  for (const [key, value] of Object.entries(raw)) {
    if (count >= PROFILE_LIMIT) break;
    if (!/^screen:(compact|4k)-(fast|standard)$/.test(key) &&
        !(key.startsWith('site:') && normalizeHostname(key.slice(5)) === key.slice(5))) continue;
    if (value === null && patch) result[key] = null;
    else if (isRecord(value)) {
      // Never recurse into a nested profiles dictionary.
      const clean = captureProfile(sanitizeSettings({ ...value, profiles: undefined, siteOverrides: undefined }));
      // Profiles saved before the precision could be chosen have no value for it.
      if (!PROFILE_FIELDS.every(k => clean[k] === value[k] || (k === 'anePrecision' && value[k] === undefined))) continue;
      result[key] = clean;
    } else continue;
    count++;
  }
  return result;
}

export function isAnePrecision(v: unknown): v is AnePrecision {
  return v === 'int8' || v === 'fp16';
}

/** Turns any stored value into valid settings, falling back to the default per field. */
export function sanitizeSettings(raw: unknown): UserSettings {
  const base = defaultSettings();
  if (!isRecord(raw)) return base;
  return {
    enabled: typeof raw.enabled === 'boolean' ? raw.enabled : base.enabled,
    vsrEnabled: typeof raw.vsrEnabled === 'boolean' ? raw.vsrEnabled : base.vsrEnabled,
    qualityLevel: coerceQualityLevel(raw.qualityLevel) ?? base.qualityLevel,
    modelProfile: coerceModelProfile(raw.modelProfile) ?? base.modelProfile,
    sharpness: coerceSharpness(raw.sharpness) ?? base.sharpness,
    hudEnabled: typeof raw.hudEnabled === 'boolean' ? raw.hudEnabled : base.hudEnabled,
    fastFp16: typeof raw.fastFp16 === 'boolean' ? raw.fastFp16 : base.fastFp16,
    vsrOnAne: typeof raw.vsrOnAne === 'boolean' ? raw.vsrOnAne : base.vsrOnAne,
    anePrecision: isAnePrecision(raw.anePrecision) ? raw.anePrecision : base.anePrecision,
    trueHdrEnabled: typeof raw.trueHdrEnabled === 'boolean' ? raw.trueHdrEnabled : base.trueHdrEnabled,
    trueHdrLuminance: coerceTrueHdrLuminance(raw.trueHdrLuminance) ?? base.trueHdrLuminance,
    trueHdrContrast: coerceTrueHdrContrast(raw.trueHdrContrast) ?? base.trueHdrContrast,
    trueHdrSaturation: coerceTrueHdrSaturation(raw.trueHdrSaturation) ?? base.trueHdrSaturation,
    trueHdrMiddleGray: coerceTrueHdrMiddleGray(raw.trueHdrMiddleGray) ?? base.trueHdrMiddleGray,
    trueHdrDebanding: typeof raw.trueHdrDebanding === 'boolean' ? raw.trueHdrDebanding : base.trueHdrDebanding,
    vfgEnabled: typeof raw.vfgEnabled === 'boolean' ? raw.vfgEnabled : base.vfgEnabled,
    vfgShotCutDetection: typeof raw.vfgShotCutDetection === 'boolean' ? raw.vfgShotCutDetection : base.vfgShotCutDetection,
    siteOverrides: sanitizeOverrides(raw.siteOverrides),
    autoAne: raw.autoAne === true,
    qualityLock: raw.qualityLock === true,
    profiles: readProfiles(raw.profiles, false) as Record<string, PlaybackProfile>,
  };
}

/**
 * Validates an untrusted patch. Unknown keys and invalid values are dropped; returns null when the
 * input is not an object at all. Keys are populated in {@link SETTINGS_PATCH_KEYS} order.
 */
export function sanitizeSettingsPatch(raw: unknown): SettingsPatch | null {
  if (!isRecord(raw)) return null;
  const patch: SettingsPatch = {};
  if (typeof raw.enabled === 'boolean') patch.enabled = raw.enabled;
  if (typeof raw.vsrEnabled === 'boolean') patch.vsrEnabled = raw.vsrEnabled;
  const q = coerceQualityLevel(raw.qualityLevel);
  if (q !== null) patch.qualityLevel = q;
  const p = coerceModelProfile(raw.modelProfile);
  if (p !== null) patch.modelProfile = p;
  const s = coerceSharpness(raw.sharpness);
  if (s !== null) patch.sharpness = s;
  if (typeof raw.hudEnabled === 'boolean') patch.hudEnabled = raw.hudEnabled;
  if (typeof raw.fastFp16 === 'boolean') patch.fastFp16 = raw.fastFp16;
  if (typeof raw.vsrOnAne === 'boolean') patch.vsrOnAne = raw.vsrOnAne;
  if (isAnePrecision(raw.anePrecision)) patch.anePrecision = raw.anePrecision;
  if (typeof raw.trueHdrEnabled === 'boolean') patch.trueHdrEnabled = raw.trueHdrEnabled;
  const lum = coerceTrueHdrLuminance(raw.trueHdrLuminance);
  if (lum !== null) patch.trueHdrLuminance = lum;
  const con = coerceTrueHdrContrast(raw.trueHdrContrast);
  if (con !== null) patch.trueHdrContrast = con;
  const sat = coerceTrueHdrSaturation(raw.trueHdrSaturation);
  if (sat !== null) patch.trueHdrSaturation = sat;
  const mg = coerceTrueHdrMiddleGray(raw.trueHdrMiddleGray);
  if (mg !== null) patch.trueHdrMiddleGray = mg;
  if (typeof raw.trueHdrDebanding === 'boolean') patch.trueHdrDebanding = raw.trueHdrDebanding;
  if (typeof raw.vfgEnabled === 'boolean') patch.vfgEnabled = raw.vfgEnabled;
  if (typeof raw.vfgShotCutDetection === 'boolean') patch.vfgShotCutDetection = raw.vfgShotCutDetection;
  if (isRecord(raw.siteOverrides)) {
    const overrides: Record<string, boolean | null> = {};
    let any = false;
    for (const [key, value] of Object.entries(raw.siteOverrides)) {
      const host = normalizeHostname(key);
      if (host === null) continue;
      if (typeof value === 'boolean' || value === null) {
        overrides[host] = value;
        any = true;
      }
    }
    if (any) patch.siteOverrides = overrides;
  }
  if (typeof raw.qualityLock === 'boolean') patch.qualityLock = raw.qualityLock;
  if (typeof raw.autoAne === 'boolean') patch.autoAne = raw.autoAne;
  const profiles = readProfiles(raw.profiles, true);
  if (Object.keys(profiles).length) patch.profiles = profiles;
  return patch;
}

/** Applies a (validated or untrusted) patch to settings and returns new sanitized settings. */
export function applySettingsPatch(current: UserSettings, rawPatch: unknown): UserSettings {
  const base = sanitizeSettings(current);
  const patch = sanitizeSettingsPatch(rawPatch);
  if (!patch) return base;
  const siteOverrides = { ...base.siteOverrides };
  if (patch.siteOverrides) {
    for (const [host, value] of Object.entries(patch.siteOverrides)) {
      if (value === null) delete siteOverrides[host];
      else siteOverrides[host] = value;
    }
  }
  const profiles = { ...base.profiles };
  for (const [key, value] of Object.entries(patch.profiles ?? {})) {
    if (value === null) delete profiles[key];
    else profiles[key] = value;
  }
  return sanitizeSettings({ ...base, ...patch, siteOverrides, profiles });
}

export function settingsEqual(a: UserSettings, b: UserSettings): boolean {
  if (
    a.autoAne !== b.autoAne ||
    a.qualityLock !== b.qualityLock ||
    (a.profiles !== b.profiles && JSON.stringify(a.profiles) !== JSON.stringify(b.profiles)) ||
    a.enabled !== b.enabled ||
    a.vsrEnabled !== b.vsrEnabled ||
    a.qualityLevel !== b.qualityLevel ||
    a.modelProfile !== b.modelProfile ||
    a.sharpness !== b.sharpness ||
    a.hudEnabled !== b.hudEnabled ||
    a.fastFp16 !== b.fastFp16 ||
    a.vsrOnAne !== b.vsrOnAne ||
    a.anePrecision !== b.anePrecision ||
    a.trueHdrEnabled !== b.trueHdrEnabled ||
    a.trueHdrLuminance !== b.trueHdrLuminance ||
    a.trueHdrContrast !== b.trueHdrContrast ||
    a.trueHdrSaturation !== b.trueHdrSaturation ||
    a.trueHdrMiddleGray !== b.trueHdrMiddleGray ||
    a.trueHdrDebanding !== b.trueHdrDebanding ||
    a.vfgEnabled !== b.vfgEnabled ||
    a.vfgShotCutDetection !== b.vfgShotCutDetection
  ) {
    return false;
  }
  const ak = Object.keys(a.siteOverrides);
  const bk = Object.keys(b.siteOverrides);
  if (ak.length !== bk.length) return false;
  return ak.every((k) => b.siteOverrides[k] === a.siteOverrides[k]);
}

/** Explicit user override for `host`, or undefined when the site follows its rule. */
export function siteOverrideFor(settings: UserSettings, host: string): boolean | undefined {
  const key = normalizeHostname(host);
  if (key === null) return undefined;
  return Object.prototype.hasOwnProperty.call(settings.siteOverrides, key) ? settings.siteOverrides[key] : undefined;
}

/** Minimal storage surface (chrome.storage.local satisfies it); injectable for tests. */
export interface SettingsStorageArea {
  get(keys: string): Promise<Record<string, unknown>>;
  set(items: Record<string, unknown>): Promise<void>;
}

export interface StorageChangeLike {
  oldValue?: unknown;
  newValue?: unknown;
}

/** Minimal chrome.storage.onChanged surface. */
export interface StorageChangedEvent {
  addListener(cb: (changes: Record<string, StorageChangeLike>, areaName: string) => void): void;
  removeListener(cb: (changes: Record<string, StorageChangeLike>, areaName: string) => void): void;
}

function localArea(): SettingsStorageArea {
  return chrome.storage.local as unknown as SettingsStorageArea;
}

export async function loadSettings(area: SettingsStorageArea = localArea()): Promise<UserSettings> {
  const stored = await area.get(SETTINGS_STORAGE_KEY);
  return sanitizeSettings(stored[SETTINGS_STORAGE_KEY]);
}

/**
 * Read-modify-write of a patch. Returns the settings that were written. Callers that may race
 * (the service worker handling several UPDATE_SETTINGS) serialise calls with {@link SerialQueue}.
 */
export async function saveSettings(patch: unknown, area: SettingsStorageArea = localArea()): Promise<UserSettings> {
  const current = await loadSettings(area);
  const next = applySettingsPatch(current, patch);
  await area.set({ [SETTINGS_STORAGE_KEY]: next });
  return next;
}

/**
 * Install-time initialisation: keeps every valid stored field, fills missing/invalid ones with
 * defaults, and writes only when the stored value is missing or differs from its sanitized form.
 * Returns the effective settings and whether a write happened.
 */
export async function initializeSettings(
  area: SettingsStorageArea = localArea(),
): Promise<{ settings: UserSettings; wrote: boolean }> {
  const stored = await area.get(SETTINGS_STORAGE_KEY);
  const raw = stored[SETTINGS_STORAGE_KEY];
  const settings = sanitizeSettings(raw);
  const needsWrite = !isRecord(raw) || JSON.stringify(raw) !== JSON.stringify(settings);
  if (needsWrite) await area.set({ [SETTINGS_STORAGE_KEY]: settings });
  return { settings, wrote: needsWrite };
}

/**
 * Calls `onChange` with sanitized settings whenever the stored settings change in the local area.
 * Returns an unsubscribe function.
 */
export function watchSettings(
  onChange: (settings: UserSettings) => void,
  events: StorageChangedEvent = chrome.storage.onChanged as unknown as StorageChangedEvent,
): () => void {
  const listener = (changes: Record<string, StorageChangeLike>, areaName: string): void => {
    if (areaName !== 'local') return;
    const change = changes[SETTINGS_STORAGE_KEY];
    if (!change) return;
    onChange(sanitizeSettings(change.newValue));
  };
  events.addListener(listener);
  return () => events.removeListener(listener);
}

/** Runs async tasks strictly one after another (used for read-modify-write of settings). */
export class SerialQueue {
  private tail: Promise<unknown> = Promise.resolve();

  run<T>(task: () => Promise<T>): Promise<T> {
    const result = this.tail.then(task, task);
    this.tail = result.catch(() => undefined);
    return result;
  }
}
