/**
 * VideoSRSession frame loop against a fake GPU device, a fake VideoFrame and the real
 * CanvasOverlay on the fake DOM (tests/unit/fake_dom.ts):
 * - the validated-first-frame gate: the native video is hidden only after the first frame's
 *   error scopes came back clean, and any GPU error fails the session with the video restored;
 * - every VideoFrame the loop creates is closed, on every exit path;
 * - the sharpness setting reaches the pipeline on initialisation and on a settings change.
 */
import { HIDDEN_OBJECT_POSITION } from '../../src/content/overlay';
import type { SessionTelemetry } from '../../src/shared/messages';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { GpuSessionFactory, pipelineIdForTier, type SessionPipeline } from '../../src/content/session';
import type { ComposedFeatures, ComposedInterpolateOptions, ComposedPipelineConfig, ComposedPresentOptions } from '../../src/pipeline/composed_pipeline';
import type { TrueHdrParams } from '../../src/pipeline/truehdr_pipeline';
import type { CanvasMode } from '../../src/pipeline/types';
import { ContentController, type VideoSessionContext, type VideoSessionHandle } from '../../src/content/index';
import { EligibilityLatches } from '../../src/content/eligibility';
import { defaultSiteRule } from '../../src/content/site_rules';
import { GpuDeviceManager } from '../../src/pipeline/device';
import type { GpuContext, QualityTier, SRComputePipeline } from '../../src/pipeline/types';
import { defaultSettings, type UserSettings } from '../../src/shared/settings';
import { FakeEnv, FakeNode } from './fake_dom';

// ---------------------------------------------------------------------------------------------
// Fakes
// ---------------------------------------------------------------------------------------------

class FakeVideoFrame {
  static created = 0;
  static closed = 0;
  static maxOpen = 0;
  static throwNext: Error | null = null;
  static transfer = 'bt709';
  static visibleRectOverride: { width: number; height: number } | null = null;
  readonly colorSpace = { transfer: FakeVideoFrame.transfer };
  readonly displayWidth: number;
  readonly displayHeight: number;
  readonly visibleRect: { width: number; height: number };
  private open = true;

  constructor(source: { videoWidth: number; videoHeight: number }) {
    if (FakeVideoFrame.throwNext) {
      const e = FakeVideoFrame.throwNext;
      FakeVideoFrame.throwNext = null;
      throw e;
    }
    FakeVideoFrame.created++;
    const live = FakeVideoFrame.created - FakeVideoFrame.closed;
    if (live > FakeVideoFrame.maxOpen) FakeVideoFrame.maxOpen = live;
    this.displayWidth = source.videoWidth;
    this.displayHeight = source.videoHeight;
    this.visibleRect = FakeVideoFrame.visibleRectOverride ?? { width: source.videoWidth, height: source.videoHeight };
  }

  close(): void {
    if (!this.open) return;
    this.open = false;
    FakeVideoFrame.closed++;
  }

  static get live(): number {
    return FakeVideoFrame.created - FakeVideoFrame.closed;
  }
}

type ScopeResult = { message: string } | null;

class FakeDevice {
  readonly features = new Set(['shader-f16']);
  lose!: (info: GPUDeviceLostInfo) => void;
  readonly lost = new Promise<GPUDeviceLostInfo>((resolve) => { this.lose = resolve; });
  readonly destroy = vi.fn();
  /** Results of the next popErrorScope() calls in call order (default: no error). */
  readonly popResults: Array<Promise<ScopeResult>> = [];
  readonly openScopes: string[] = [];
  submits = 0;
  private readonly workDone: Array<() => void> = [];
  readonly queue = {
    submit: (): void => void this.submits++,
    onSubmittedWorkDone: (): Promise<void> => new Promise<void>((r) => this.workDone.push(r)),
    writeBuffer: (): void => undefined,
  };

  pushErrorScope(filter: string): void {
    this.openScopes.push(filter);
  }
  popErrorScope(): Promise<ScopeResult> {
    this.openScopes.pop();
    return this.popResults.shift() ?? Promise.resolve(null);
  }
  importExternalTexture(): object {
    return {};
  }
  createCommandEncoder(): object {
    return { finish: () => ({}), resolveQuerySet: () => undefined, copyBufferToBuffer: () => undefined };
  }
  createBuffer(d: { size: number }): object {
    return { size: d.size, destroy: () => undefined };
  }
  createQuerySet(d: { count: number }): object {
    return { count: d.count, destroy: () => undefined };
  }
  /** The GPU finishes everything submitted so far. */
  completeAll(): void {
    for (const r of this.workDone.splice(0)) r();
  }
  /** The GPU finishes only the oldest outstanding submission. */
  completeOne(): void {
    this.workDone.shift()?.();
  }
}

class FakePipeline implements SRComputePipeline {
  readonly id: string;
  readonly scaleFactor = 2;
  readonly inits: number[][] = [];
  readonly sharpness: number[] = [];
  executed = 0;
  destroyed = false;
  failExecute = false;

  constructor(
    readonly tier: QualityTier,
    readonly fastFp16 = false,
  ) {
    this.id = pipelineIdForTier(tier, fastFp16);
  }
  async initialize(_device: GPUDevice, w: number, h: number, ow: number, oh: number): Promise<void> {
    this.inits.push([w, h, ow, oh]);
  }
  execute(): void {
    if (this.failExecute) throw new Error('encoder failure');
    this.executed++;
  }
  setSharpness(s: number): void {
    this.sharpness.push(s);
  }
  memoryBytes(): number {
    return 0;
  }
  destroy(): void {
    this.destroyed = true;
  }
}

class FakeVideo extends FakeNode {
  readyState = 4;
  paused = false;
  mediaKeys: unknown = null;
  playbackRate = 1;
  callback: ((now: number, meta: { presentedFrames: number; mediaTime: number }) => void) | null = null;
  private handles = 0;
  /** Every inline object-position the page or the extension wrote, in order. */
  readonly objectPositionWrites: string[] = [];

  constructor() {
    super();
    const set = this.style.setProperty.bind(this.style);
    this.style.setProperty = (name: string, value: string, priority = '') => {
      if (name === 'object-position') this.objectPositionWrites.push(value);
      set(name, value, priority);
    };
  }
  requestVideoFrameCallback(cb: FakeVideo['callback']): number {
    this.callback = cb;
    return ++this.handles;
  }
  cancelVideoFrameCallback(): void {
    this.callback = null;
  }
}

const flush = async (): Promise<void> => {
  for (let i = 0; i < 5; i++) await new Promise((r) => setTimeout(r, 0));
};

interface Rig {
  session: VideoSessionHandle;
  factory: GpuSessionFactory;
  fx: FakeEnv;
  parent: FakeNode;
  video: FakeVideo;
  device: FakeDevice;
  pipes: FakePipeline[];
  calls: { errors: string[]; active: number; evaluations: number; telemetry: SessionTelemetry[] };
  latches: EligibilityLatches;
  settings: { current: UserSettings };
  /** Delivers one requestVideoFrameCallback callback (if one is pending). */
  frame(): boolean;
  /** Advances the fake clock by `ms`. */
  tick(ms: number): void;
}

function rig(initial: Partial<UserSettings> = {}, deviceManager?: GpuDeviceManager): Rig {
  const fx = new FakeEnv();
  const canvasContext = { configure: vi.fn(), unconfigure: vi.fn(), getCurrentTexture: () => ({ createView: () => ({}) }) };
  fx.canvasContext = canvasContext;
  const body = new FakeNode();
  body.connectedRoot = true;
  const parent = new FakeNode();
  body.appendChild(parent);
  const video = new FakeVideo();
  parent.appendChild(video);
  parent.rect = { left: 0, top: 0, width: 800, height: 450 };
  video.rect = { left: 0, top: 0, width: 800, height: 450 };
  video.videoWidth = 640;
  video.videoHeight = 360;
  video.style.setProperty('object-position', '40% 60%');
  video.objectPositionWrites.length = 0;

  const device = new FakeDevice();
  const gpu = { adapter: {}, device, hasTimestamps: false, storageFormat: 'bgra8unorm' } as unknown as GpuContext;
  const manager = {
    current: gpu,
    acquire: async () => gpu,
    release: () => undefined,
    onLost: () => () => undefined,
    onRestored: () => () => undefined,
    whenRecovered: async () => undefined,
  } as unknown as GpuDeviceManager;
  const pipes: FakePipeline[] = [];
  let clock = 1000;
  let presented = 0;
  const settings = { current: { ...defaultSettings(), ...initial } };
  const calls = { errors: [] as string[], active: 0, evaluations: 0, telemetry: [] as SessionTelemetry[] };
  const latches = new EligibilityLatches();
  const context: VideoSessionContext = {
    id: 'v1',
    video: video as unknown as HTMLVideoElement,
    siteRule: defaultSiteRule(),
    latches,
    getSettings: () => settings.current,
    getEligibility: () => {
      throw new Error('not used');
    },
    reportTelemetry: (telemetry) => void calls.telemetry.push(telemetry),
    reportActive: () => void calls.active++,
    reportError: (m) => void calls.errors.push(m),
    requestEvaluation: () => void calls.evaluations++,
  };
  const factory = new GpuSessionFactory({
    deviceManager: deviceManager ?? manager,
    createPipeline: (tier, _gpu, fastFp16) => {
      const p = new FakePipeline(tier, fastFp16);
      pipes.push(p);
      return p;
    },
    now: () => clock,
    overlayEnvironment: fx.env(),
  });
  const session = factory.create(context);
  return {
    session,
    factory,
    fx,
    parent,
    video,
    device,
    pipes,
    calls,
    latches,
    settings,
    frame: () => {
      const cb = video.callback;
      if (!cb) return false;
      video.callback = null;
      presented++;
      cb(clock, { presentedFrames: presented, mediaTime: presented / 60 });
      return true;
    },
    tick: (ms) => {
      clock += ms;
    },
  };
}

/** Attach, let the first pipeline build and its first frame be submitted. */
async function startSession(r: Rig): Promise<void> {
  r.session.attach();
  await flush();
  expect(r.pipes).toHaveLength(1);
  expect(r.pipes[0]!.executed).toBe(1);
}

beforeEach(() => {
  vi.stubGlobal('chrome', { runtime: { id: 'test-extension', sendMessage: async () => undefined } });
  FakeVideoFrame.created = 0;
  FakeVideoFrame.closed = 0;
  FakeVideoFrame.maxOpen = 0;
  FakeVideoFrame.throwNext = null;
  FakeVideoFrame.transfer = 'bt709';
  FakeVideoFrame.visibleRectOverride = null;
  vi.stubGlobal('VideoFrame', FakeVideoFrame);
  vi.stubGlobal('GPUBufferUsage', { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, STORAGE: 128, QUERY_RESOLVE: 512 });
  vi.stubGlobal('GPUTextureUsage', { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 });
  vi.stubGlobal('GPUMapMode', { READ: 1, WRITE: 2 });
});

afterEach(() => {
  vi.unstubAllGlobals();
});

// ---------------------------------------------------------------------------------------------
// Validated first frame and GPU errors
// ---------------------------------------------------------------------------------------------

function pausedController() {
  const r = rig();
  r.video.paused = true;
  r.video.rect.height = 600;
  r.video.style.removeProperty('object-position');
  const doc = Object.assign(r.fx.doc, {
    documentElement: r.parent,
    querySelectorAll: (selector: string) => selector === 'video' ? [r.video] : [r.parent, r.video],
  });
  let periodic!: () => void;
  vi.stubGlobal('document', doc);
  vi.stubGlobal('window', {
    document: doc,
    location: { origin: 'https://example.com' },
    devicePixelRatio: 1,
    getComputedStyle: r.fx.env().getComputedStyle,
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
    setTimeout,
    clearTimeout,
    setInterval: (cb: () => void) => { periodic = cb; return 1; },
    clearInterval: () => undefined,
  });
  const controller = new ContentController({
    settings: r.settings.current, siteRule: defaultSiteRule(), hostname: 'example.com', isTopFrame: true,
    getUrl: () => 'https://example.com/player', send: async () => undefined,
    sessionFactory: { isGpuAvailable: () => true, create: () => r.session },
  });
  return {
    r,
    controller,
    async tick() {
      periodic();
      await new Promise((resolve) => setTimeout(resolve, 40));
    },
  };
}

describe('controller disable during detach grace', () => {
  it.each(['extension', 'frame site', 'top-level site', 'site rule'] as const)(
    'destroys the session and removes every extension node immediately when disabled by %s', async (disabledBy) => {
      const r = rig({ hudEnabled: true, siteOverrides: disabledBy === 'site rule' ? { 'example.com': true } : {} });
      const doc = Object.assign(r.fx.doc, {
        documentElement: r.parent,
        querySelectorAll: (selector: string) => selector === 'video' ? (r.video.isConnected ? [r.video] : []) : [r.parent, r.video],
      });
      let periodic!: () => void;
      vi.stubGlobal('document', doc);
      vi.stubGlobal('window', {
        document: doc, location: { origin: 'https://example.com' }, devicePixelRatio: 1,
        getComputedStyle: r.fx.env().getComputedStyle,
        addEventListener: () => undefined, removeEventListener: () => undefined, setTimeout, clearTimeout,
        setInterval: (cb: () => void) => { periodic = cb; return 1; }, clearInterval: () => undefined,
      });
      const create = vi.fn(() => r.session);
      const destroy = vi.spyOn(r.session, 'destroy');
      const detach = vi.spyOn(r.session, 'detach');
      const controller = new ContentController({
        settings: r.settings.current, siteRule: { ...defaultSiteRule(), enabled: disabledBy !== 'site rule' },
        hostname: 'example.com', topHostname: 'top.example', isTopFrame: false,
        getUrl: () => 'https://example.com/player', send: async () => undefined,
        sessionFactory: { isGpuAvailable: () => true, create },
      });
      try {
        controller.start();
        await flush();
        r.device.completeAll();
        await flush();
        expect(r.parent.children).toHaveLength(3); // video, canvas and HUD
        expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
        const id = controller.reports()[0]!.id;
        r.video.remove();
        periodic();
        expect(detach).toHaveBeenCalledTimes(1);
        expect(controller.reports()).toEqual([]);
        expect(r.parent.children).toHaveLength(2); // canvas and hidden HUD survive detach
        expect(destroy).not.toHaveBeenCalled();
        controller.applySettings({
          ...r.settings.current,
          enabled: disabledBy !== 'extension',
          siteOverrides: disabledBy === 'frame site' ? { 'example.com': false } :
            disabledBy === 'top-level site' ? { 'top.example': false } : {},
        });
        expect(r.parent.children).toEqual([]);
        expect(destroy).toHaveBeenCalledTimes(1);
        expect(r.pipes[0]!.destroyed).toBe(true);
        expect(r.video.callback).toBeNull();
        expect(r.video.style.getPropertyValue('object-position')).toBe('40% 60%');
        r.device.completeAll();
        await flush();
        expect(r.parent.children).toEqual([]);
        r.parent.appendChild(r.video);
        periodic();
        expect(controller.reports()[0]!.id).toBe(id);
        expect(create).toHaveBeenCalledTimes(1);
        expect(r.parent.children).toEqual([r.video]);
      } finally {
        controller.stop();
      }
    },
  );
});

describe('VideoSRSession: validated first frame', () => {
  it('recovers to healthy C when B is lost inside its restored callback', async () => {
    const first = new FakeDevice();
    const replacement = new FakeDevice();
    const healthy = new FakeDevice();
    const requestDevice = vi.fn().mockResolvedValueOnce(first).mockResolvedValueOnce(replacement).mockResolvedValueOnce(healthy);
    const sleep = vi.fn(async (_ms: number) => undefined);
    const manager = new GpuDeviceManager({
      gpu: { requestAdapter: async () => ({ features: new Set(['shader-f16']), limits: {}, requestDevice }) } as unknown as GPU,
      sleep,
    });
    const restored = vi.fn((ctx: GpuContext) => {
      if (ctx.device === replacement as unknown as GPUDevice) {
        replacement.lose({ reason: 'unknown', message: 'B lost during notification' } as GPUDeviceLostInfo);
      }
    });
    const unsubscribe = manager.onRestored(restored);
    const r = rig({}, manager);
    const configured = r.fx.canvasContext as { configure: ReturnType<typeof vi.fn> };
    try {
      await startSession(r);
      first.completeAll();
      await flush();
      first.lose({ reason: 'unknown', message: 'A lost' } as GPUDeviceLostInfo);
      await Promise.resolve();
      await manager.whenRecovered();
      expect(manager.current?.device).toBe(healthy);
      expect(requestDevice).toHaveBeenCalledTimes(3);
      expect(sleep.mock.calls).toEqual([[1000], [2000]]);
      expect(restored.mock.calls.map(([ctx]) => ctx.device)).toEqual([replacement, healthy]);
      await flush();
      expect(configured.configure.mock.calls.at(-1)?.[0].device).toBe(healthy);
      expect(healthy.submits).toBe(1);
      healthy.completeAll();
      await flush();
      expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
      expect(r.calls.errors).toEqual([]);
    } finally {
      unsubscribe();
      r.session.destroy();
      await manager.whenRecovered();
    }
    expect(manager.referenceCount).toBe(0);
  });

  it('exhausts two replacement attempts lost during notification and restores native playback once', async () => {
    vi.stubGlobal('navigator', { gpu: {} });
    const first = new FakeDevice();
    const replacements = [new FakeDevice(), new FakeDevice()];
    const requestDevice = vi.fn().mockResolvedValueOnce(first)
      .mockResolvedValueOnce(replacements[0]).mockResolvedValueOnce(replacements[1])
      .mockRejectedValue(new Error('no more devices'));
    const sleep = vi.fn(async (_ms: number) => undefined);
    const manager = new GpuDeviceManager({
      gpu: { requestAdapter: async () => ({ features: new Set(['shader-f16']), limits: {}, requestDevice }) } as unknown as GPU,
      sleep, maxAttempts: 2,
    });
    manager.onRestored((ctx) => {
      (ctx.device as unknown as FakeDevice).lose({ reason: 'unknown', message: 'replacement lost' } as GPUDeviceLostInfo);
    });
    const r = rig({}, manager);
    try {
      await startSession(r);
      first.completeAll();
      await flush();
      expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
      first.lose({ reason: 'unknown', message: 'A lost' } as GPUDeviceLostInfo);
      await flush();
      await manager.whenRecovered();
      await flush();
      expect(requestDevice).toHaveBeenCalledTimes(3);
      expect(sleep.mock.calls).toEqual([[1000], [2000]]);
      expect(manager.current).toBeNull();
      expect(r.factory.isGpuAvailable()).toBe(false);
      expect(r.calls.evaluations).toBe(1);
      expect(r.video.callback).toBeNull();
      expect(r.video.style.getPropertyValue('object-position')).toBe('40% 60%');
      await manager.whenRecovered();
      await flush();
      expect(r.calls.evaluations).toBe(1);
    } finally {
      r.session.destroy();
    }
  });

  it('ignores an older recovery completion when B is lost in nested microtasks and binds healthy C', async () => {
    vi.stubGlobal('navigator', { gpu: {} });
    const first = new FakeDevice();
    const replacement = new FakeDevice();
    const healthy = new FakeDevice();
    const requestDevice = vi.fn().mockResolvedValueOnce(first).mockResolvedValueOnce(replacement).mockResolvedValueOnce(healthy);
    let resume!: () => void;
    const delay = new Promise<void>((resolve) => { resume = resolve; });
    const sleep = vi.fn((_ms: number) => sleep.mock.calls.length === 1 ? Promise.resolve() : delay);
    const manager = new GpuDeviceManager({
      gpu: { requestAdapter: async () => ({ features: new Set(['shader-f16']), limits: {}, requestDevice }) } as unknown as GPU,
      sleep,
    });
    manager.onRestored((ctx) => {
      if (ctx.device === replacement as unknown as GPUDevice) {
        queueMicrotask(() => queueMicrotask(() => queueMicrotask(() => queueMicrotask(() => {
          replacement.lose({ reason: 'unknown', message: 'B lost in nested microtasks' } as GPUDeviceLostInfo);
        }))));
      }
    });
    const r = rig({}, manager);
    const configured = r.fx.canvasContext as { configure: ReturnType<typeof vi.fn> };
    try {
      await startSession(r);
      first.lose({ reason: 'unknown', message: 'A lost' } as GPUDeviceLostInfo);
      await flush();
      expect(manager.current).toBeNull();
      expect(r.calls.evaluations).toBe(0);
      expect(r.factory.isGpuAvailable()).toBe(true);
      resume();
      await manager.whenRecovered();
      await flush();
      expect(manager.current?.device).toBe(healthy);
      expect(configured.configure.mock.calls.at(-1)?.[0].device).toBe(healthy);
      expect(sleep.mock.calls).toEqual([[1000], [2000]]);
      expect(r.calls.evaluations).toBe(0);
      expect(r.factory.isGpuAvailable()).toBe(true);
      expect(healthy.submits).toBe(1);
      healthy.completeAll();
      await flush();
      expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
    } finally {
      resume();
      r.session.destroy();
    }
  });

  it('skips an already-lost replacement B and renders on healthy C after A is lost', async () => {
    const first = new FakeDevice();
    const lostReplacement = new FakeDevice();
    const healthy = new FakeDevice();
    const requestDevice = vi.fn().mockResolvedValueOnce(first).mockResolvedValueOnce(lostReplacement).mockResolvedValueOnce(healthy);
    const sleep = vi.fn(async (_ms: number) => undefined);
    const manager = new GpuDeviceManager({
      gpu: { requestAdapter: async () => ({ features: new Set(['shader-f16']), limits: {}, requestDevice }) } as unknown as GPU,
      sleep,
    });
    const restored = vi.fn();
    const unsubscribe = manager.onRestored(restored);
    const r = rig({}, manager);
    const configured = r.fx.canvasContext as { configure: ReturnType<typeof vi.fn> };
    try {
      await startSession(r);
      first.completeAll();
      await flush();
      lostReplacement.lose({ reason: 'unknown', message: 'B already lost' } as GPUDeviceLostInfo);
      first.lose({ reason: 'unknown', message: 'A lost' } as GPUDeviceLostInfo);
      await flush();
      await manager.whenRecovered();
      expect(manager.current?.device).toBe(healthy);
      expect(sleep.mock.calls).toEqual([[1000], [2000]]);
      expect(restored).toHaveBeenCalledExactlyOnceWith(manager.current, manager.generation);
      expect(configured.configure.mock.calls.map(([config]) => config.device)).toEqual([first, healthy]);
      expect(lostReplacement.submits).toBe(0);
      expect(healthy.submits).toBe(1);
      healthy.completeAll();
      await flush();
      expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
      expect(r.calls.errors).toEqual([]);
    } finally {
      unsubscribe();
      r.session.destroy();
      await manager.whenRecovered();
    }
    expect(manager.referenceCount).toBe(0);
  });

  it('rebinds and renders after device loss before initial acquisition settles', async () => {
    const first = new FakeDevice();
    const healthy = new FakeDevice();
    let recover!: () => void;
    const recoveryDelay = new Promise<void>((resolve) => { recover = resolve; });
    const requestDevice = vi.fn().mockResolvedValueOnce(first).mockResolvedValueOnce(healthy);
    const manager = new GpuDeviceManager({
      gpu: { requestAdapter: async () => ({ features: new Set(['shader-f16']), limits: {}, requestDevice }) } as unknown as GPU,
      sleep: () => recoveryDelay,
    });
    const r = rig({}, manager);
    const configured = r.fx.canvasContext as { configure: ReturnType<typeof vi.fn> };
    const acquired = vi.fn();
    const acquire = manager.acquire.bind(manager);
    vi.spyOn(manager, 'acquire').mockImplementation(async () => {
      const gpu = await acquire();
      acquired();
      return gpu;
    });
    const lost = vi.fn(() => expect(acquired).not.toHaveBeenCalled());
    const unsubscribe = manager.onLost(lost);
    try {
      first.lose({ reason: 'unknown', message: 'lost during initial acquisition' } as GPUDeviceLostInfo);
      r.session.attach();
      await flush();
      expect(lost).toHaveBeenCalledTimes(1);
      expect(acquired).toHaveBeenCalledTimes(1);
      expect(manager.current).toBeNull();
      expect(configured.configure).not.toHaveBeenCalled();
      recover();
      await manager.whenRecovered();
      await flush();
      expect(manager.current?.device).toBe(healthy);
      expect(configured.configure).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ device: healthy }));
      expect(r.pipes).toHaveLength(1);
      expect(r.pipes[0]!.executed).toBe(1);
      expect(first.submits).toBe(0);
      expect(healthy.submits).toBe(1);
      healthy.completeAll();
      await flush();
      expect(r.calls.active).toBe(1);
      expect(r.calls.errors).toEqual([]);
      expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
    } finally {
      unsubscribe();
      r.session.destroy();
      recover();
      await manager.whenRecovered();
    }
    expect(manager.referenceCount).toBe(0);
    expect(healthy.destroy).toHaveBeenCalledTimes(1);
  });

  it('ignores a restored notification for a context that is no longer current', async () => {
    const first = new FakeDevice();
    const healthy = new FakeDevice();
    let recover!: () => void;
    const recoveryDelay = new Promise<void>((resolve) => { recover = resolve; });
    const requestDevice = vi.fn().mockResolvedValueOnce(first).mockResolvedValueOnce(healthy);
    const manager = new GpuDeviceManager({
      gpu: { requestAdapter: async () => ({ features: new Set(['shader-f16']), limits: {}, requestDevice }) } as unknown as GPU,
      sleep: () => recoveryDelay,
    });
    let notify!: (gpu: GpuContext, generation: number) => void;
    const onRestored = manager.onRestored.bind(manager);
    vi.spyOn(manager, 'onRestored').mockImplementation((listener) => {
      notify = listener;
      return onRestored(listener);
    });
    const r = rig({}, manager);
    const configured = r.fx.canvasContext as { configure: ReturnType<typeof vi.fn> };
    try {
      await startSession(r);
      const stale = manager.current!;
      first.lose({ reason: 'unknown', message: 'A lost' } as GPUDeviceLostInfo);
      await flush();
      expect(manager.current).toBeNull();
      notify(stale, manager.generation);
      expect(configured.configure).toHaveBeenCalledTimes(1);
      expect(first.submits).toBe(1);
      recover();
      await manager.whenRecovered();
      await flush();
      expect(configured.configure.mock.calls.map(([config]) => config.device)).toEqual([first, healthy]);
      expect(healthy.submits).toBe(1);
    } finally {
      r.session.destroy();
      recover();
      await manager.whenRecovered();
    }
  });

  it('ignores a cancelled medium build rejection after returning to active low quality', async () => {
    const r = rig({ qualityLevel: 1 });
    let initialize: ReturnType<typeof vi.spyOn> | undefined;
    try {
      await startSession(r);
      r.device.completeAll();
      await flush();
      expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
      let rejectMedium!: (error: Error) => void;
      initialize = vi.spyOn(FakePipeline.prototype, 'initialize').mockReturnValueOnce(
        new Promise<void>((_resolve, reject) => (rejectMedium = reject)),
      );
      r.settings.current = { ...r.settings.current, qualityLevel: 2 };
      r.session.updateSettings(r.settings.current);
      expect(r.frame()).toBe(true);
      await flush();
      expect(r.pipes).toHaveLength(2);
      expect(r.pipes[1]!.tier).toBe('streaming-medium');
      r.settings.current = { ...r.settings.current, qualityLevel: 1 };
      r.session.updateSettings(r.settings.current);
      rejectMedium(new Error('obsolete medium build failed'));
      await flush();
      expect(r.calls.errors).toEqual([]);
      expect(r.pipes).toHaveLength(2);
      expect(r.pipes[0]!.destroyed).toBe(false);
      expect(r.pipes[1]!.destroyed).toBe(true);
      r.device.completeAll();
      await flush();
      expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
      expect(r.calls.telemetry.at(-1)?.activeModel).toBe('rtx-vsr-streaming-low');
    } finally {
      initialize?.mockRestore();
      r.session.destroy();
    }
  });

  it('defers the first medium redraw when its pipeline becomes ready with a full ring', async () => {
    const r = rig({ qualityLevel: 1 });
    let initialize: ReturnType<typeof vi.spyOn> | undefined;
    try {
      await startSession(r);
      expect(r.pipes[0]!.tier).toBe('streaming-low');
      expect(r.frame()).toBe(true);
      expect(r.frame()).toBe(true);
      expect(r.device.submits).toBe(3);
      r.video.paused = true;
      let releaseMedium!: () => void;
      initialize = vi.spyOn(FakePipeline.prototype, 'initialize').mockReturnValueOnce(
        new Promise<void>((resolve) => (releaseMedium = resolve)),
      );
      r.settings.current = { ...r.settings.current, qualityLevel: 2 };
      r.session.updateSettings(r.settings.current);
      expect(r.pipes).toHaveLength(1);
      r.device.completeOne();
      await flush();
      expect(r.pipes).toHaveLength(2);
      expect(r.pipes[0]!.executed).toBe(4);
      expect(r.pipes[1]!.tier).toBe('streaming-medium');
      expect(r.pipes[1]!.executed).toBe(0);
      expect(r.device.submits).toBe(4);
      releaseMedium();
      await flush();
      expect(r.pipes[0]!.destroyed).toBe(true);
      expect(r.pipes[1]!.executed).toBe(0);
      expect(r.device.submits).toBe(4);
      r.device.completeAll();
      await flush();
      expect(r.pipes[1]!.executed).toBe(1);
      expect(r.device.submits).toBe(5);
      r.device.completeAll();
      await flush();
      expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
      expect(r.device.submits).toBe(5);
    } finally {
      initialize?.mockRestore();
      r.session.destroy();
    }
  });

  it('redraws a paused frame when fresh intersections recover unchanged placement', async () => {
    const r = rig();
    r.parent.computed.position = 'relative';
    try {
      await startSession(r);
      r.device.completeAll();
      await flush();
      const canvas = r.parent.children[0]!;
      const intersections = (): void => r.fx.fireIntersections([r.video, canvas].map((target) => ({
        target, intersectionRect: target.getBoundingClientRect(),
      })));
      intersections();
      r.video.paused = true;
      r.device.completeAll();
      await flush();
      const submits = r.device.submits;
      expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
      r.video.rect.left += 100;
      r.parent.rect.left += 100;
      r.session.refreshGeometry();
      await flush();
      expect(r.video.style.getPropertyValue('object-position')).toBe('40% 60%');
      expect(r.device.submits).toBe(submits);
      intersections();
      await flush();
      expect(r.device.submits).toBe(submits + 1);
      r.device.completeAll();
      await flush();
      expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
      expect(r.device.submits).toBe(submits + 1);
    } finally {
      r.session.destroy();
    }
  });

  it('redraws a paused presented frame after the canvas is removed and periodically remounted', async () => {
    const r = rig();
    try {
      await startSession(r);
      r.device.completeAll();
      await flush();
      expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
      r.video.paused = true;
      r.device.completeAll();
      await flush();
      const canvas = r.parent.children[0]!;
      const submits = r.device.submits;
      canvas.remove();
      r.fx.fireChildList(r.parent);
      expect(r.video.style.getPropertyValue('object-position')).toBe('40% 60%');
      r.session.refreshGeometry();
      await flush();
      expect(r.parent.children[0]).toBe(canvas);
      expect(r.device.submits).toBe(submits + 1);
      expect(r.video.style.getPropertyValue('object-position')).toBe('40% 60%');
      r.device.completeAll();
      await flush();
      expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
      expect(canvas.style.getPropertyValue('visibility')).toBe('visible');
    } finally {
      r.session.destroy();
    }
  });

  it.each(['scopes first', 'completion first'] as const)('telemetry counts each completed and validated frame once (%s)', async (order) => {
    const r = rig();
    try {
      await startSession(r);
      r.tick(500);
      r.device.completeAll();
      await flush();
      expect(r.calls.telemetry.at(-1)?.presentedFrames).toBe(1);
      expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
      const furtherFrames = 4;
      for (let i = 0; i < furtherFrames; i++) {
        let release!: (v: ScopeResult) => void;
        if (order === 'completion first') {
          r.device.popResults.push(new Promise((res) => (release = res)), Promise.resolve(null));
        }
        r.tick(500);
        expect(r.frame()).toBe(true);
        await flush();
        expect(r.calls.telemetry.at(-1)?.presentedFrames).toBe(1 + i);
        r.device.completeAll();
        await flush();
        if (order === 'completion first') {
          expect(r.calls.telemetry.at(-1)?.presentedFrames).toBe(1 + i);
          r.tick(500);
          release(null);
          await flush();
        }
        expect(r.calls.telemetry.at(-1)?.presentedFrames).toBe(2 + i);
      }
      expect(r.calls.telemetry.at(-1)?.presentedFrames).toBe(1 + furtherFrames);
      expect(r.calls.active).toBe(1);
    } finally {
      r.session.destroy();
    }
  });

  it('a replacement completion presents after a stale first validation', async () => {
    const r = rig();
    let release!: (v: ScopeResult) => void;
    r.device.popResults.push(new Promise((res) => (release = res)), Promise.resolve(null));
    await startSession(r);
    r.video.paused = true;
    r.video.dispatch('seeking');
    r.video.dispatch('seeked');
    expect(r.pipes[0]!.executed).toBe(2);
    release(null);
    await flush();
    expect(r.video.style.getPropertyValue('object-position')).toBe('40% 60%');
    r.device.completeAll();
    await flush();
    expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
    r.session.destroy();
  });

  it('first validation keeps the native picture visible until GPU completion', async () => {
    const r = rig();
    await startSession(r);
    expect(r.video.style.getPropertyValue('object-position')).toBe('40% 60%');
    r.device.completeAll();
    await flush();
    expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
    r.session.destroy();
  });

  it('a paused resize retries after pending first validation and a full ring', async () => {
    const r = rig();
    let release!: (v: ScopeResult) => void;
    r.device.popResults.push(new Promise((res) => (release = res)), Promise.resolve(null));
    await startSession(r);
    r.frame();
    r.frame();
    r.video.paused = true;
    r.video.rect.width = 1000;
    r.video.rect.height = 600;
    r.fx.fireResize();
    await flush();
    release(null);
    await flush();
    expect(r.video.style.getPropertyValue('object-position')).toBe('40% 60%');
    r.device.completeAll();
    await flush();
    expect(r.video.style.getPropertyValue('object-position')).toBe('40% 60%');
    expect(r.pipes).toHaveLength(2);
    expect(r.pipes[1]!.executed).toBe(1);
    r.device.completeAll();
    await flush();
    expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
    r.session.destroy();
  });

  it.each(['sharpness', 'resize', 'seeked'] as const)('a full ring coalesces paused %s redraws until a slot is available', async (change) => {
    const r = rig();
    await startSession(r);
    r.frame();
    r.frame();
    r.video.paused = true;
    for (let i = 0; i < 3; i++) {
      if (change === 'sharpness') r.session.updateSettings({ ...r.settings.current, sharpness: 0.1 * i });
      if (change === 'resize') {
        r.video.rect.width = 900 + i;
        r.video.rect.height = 600;
        r.fx.fireResize();
      }
      if (change === 'seeked') r.video.dispatch('seeked');
    }
    await flush();
    expect(r.device.submits).toBe(3);
    r.device.completeAll();
    await flush();
    expect(r.device.submits).toBe(4);
    r.device.completeAll();
    await flush();
    expect(r.device.submits).toBe(4);
    r.session.destroy();
  });

  it.each(['missing runtime id', 'sendMessage invalidated'] as const)(
    'destroys a paused unchanged session after %s on periodic evaluation', async (invalidation) => {
      const r = rig({ hudEnabled: true });
      r.video.paused = true;
      const doc = Object.assign(r.fx.doc, {
        documentElement: r.parent,
        querySelectorAll: (selector: string) => selector === 'video' ? [r.video] : [r.parent, r.video],
      });
      let periodic!: () => void;
      vi.stubGlobal('document', doc);
      vi.stubGlobal('window', {
        document: doc, location: { origin: 'https://example.com' }, devicePixelRatio: 1,
        getComputedStyle: r.fx.env().getComputedStyle,
        addEventListener: vi.fn(), removeEventListener: vi.fn(), setTimeout, clearTimeout,
        setInterval: (cb: () => void) => { periodic = cb; return 1; }, clearInterval: vi.fn(),
      });
      const runtime = { id: 'test-extension' as string | undefined, sendMessage: vi.fn(async () => undefined) };
      vi.stubGlobal('chrome', { runtime });
      let context!: VideoSessionContext;
      const send = vi.fn(async () => undefined);
      const controller = new ContentController({
        settings: r.settings.current, siteRule: defaultSiteRule(), hostname: 'example.com', isTopFrame: true,
        getUrl: () => 'https://example.com/player', send,
        sessionFactory: { isGpuAvailable: () => true, create: (next) => { context = next; return r.session; } },
      });
      try {
        controller.start();
        await flush();
        r.device.completeAll();
        await flush();
        context.reportActive();
        expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
        expect(r.parent.children).toHaveLength(3);
        await new Promise((resolve) => setTimeout(resolve, 60));
        const reports = send.mock.calls.length;
        periodic();
        await new Promise((resolve) => setTimeout(resolve, 90));
        expect(send).toHaveBeenCalledTimes(reports);
        if (invalidation === 'missing runtime id') runtime.id = undefined;
        else runtime.sendMessage.mockImplementation(() => { throw new Error('Extension context invalidated.'); });
        for (let i = 0; i < 3; i++) {
          periodic();
          await new Promise((resolve) => setTimeout(resolve, 40));
        }
        expect(r.pipes[0]!.destroyed).toBe(true);
        expect(r.video.style.getPropertyValue('object-position')).toBe('40% 60%');
        expect(r.video.style.getPropertyValue('position')).toBe('');
        expect(r.parent.children).toEqual([r.video]);
        expect(controller.reports()).toEqual([]);
      } finally {
        controller.stop();
      }
    },
  );

  it('periodic evaluation refreshes paused object-position geometry and redraws the still frame', async () => {
    const { r, controller, tick } = pausedController();
    try {
      controller.start();
      await flush();
      r.device.completeAll();
      await flush();
      const canvas = r.parent.children[0]!;
      expect(canvas.style.getPropertyValue('top')).toBe('75px');
      const submits = r.device.submits;
      r.video.computed.objectPosition = 'left top';
      await tick();
      expect(canvas.style.getPropertyValue('top')).toBe('0px');
      expect(r.device.submits).toBe(submits + 1);
    } finally {
      controller.stop();
    }
  });

  it('rejects an active session when the site object-position becomes an unsupported nested calc', async () => {
    const { r, controller, tick } = pausedController();
    try {
      controller.start();
      await flush();
      r.device.completeAll();
      await flush();
      const canvas = r.parent.children[0]!;
      expect(canvas.style.getPropertyValue('top')).toBe('75px');
      expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
      const submits = r.device.submits;
      r.video.computed.objectPosition = '50% calc(100% - min(10%, 40px))';
      await tick();
      expect(controller.reports()[0]?.reason).toBe('unsupported-layout');
      expect(r.video.style.getPropertyValue('object-position')).toBe('');
      expect(canvas.style.getPropertyValue('visibility')).toBe('hidden');
      expect(r.device.submits).toBe(submits);
    } finally {
      controller.stop();
    }
  });

  it('signals unsupported-layout to the controller after the placement self-check fails', async () => {
    const r = rig();
    await startSession(r);
    r.device.completeAll();
    await flush();
    const canvas = r.parent.children[0]!;
    const rect = canvas.getBoundingClientRect();
    canvas.canvasRect = { ...rect, left: rect.left + 1 };
    const submits = r.device.submits;
    r.session.refreshGeometry();
    expect(r.session.isLayoutSupported()).toBe(false);
    expect(r.video.style.getPropertyValue('object-position')).toBe('40% 60%');
    expect(canvas.style.getPropertyValue('visibility')).toBe('hidden');
    expect(r.calls.evaluations).toBe(1);
    expect(r.video.callback).toBeNull();
    expect(r.device.submits).toBe(submits);
    r.session.destroy();
  });

  it('renders with a static parent without patching its position', async () => {
    const r = rig();
    r.parent.forceStaticPosition = true;
    await startSession(r);
    expect(r.session.isLayoutSupported()).toBe(true);
    expect(r.parent.style.getPropertyValue('position')).toBe('');
    expect(r.video.callback).not.toBeNull();
    expect(r.device.submits).toBe(1);
    expect(r.calls.evaluations).toBe(0);
    r.device.completeAll();
    await flush();
    expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
    r.session.refreshGeometry();
    expect(r.session.isLayoutSupported()).toBe(true);
    expect(r.parent.style.getPropertyValue('position')).toBe('');
    r.session.destroy();
    expect(r.parent.style.getPropertyValue('position')).toBe('');
  });

  it('restores a paused picture before resizing and re-renders it before hiding again', async () => {
    const r = rig();
    await startSession(r);
    r.device.completeAll();
    await flush();
    r.video.paused = true;
    expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
    let release!: (v: ScopeResult) => void;
    r.device.popResults.push(new Promise((res) => (release = res)), Promise.resolve(null));
    r.video.rect = { ...r.video.rect, width: 1000, height: 600 };
    r.parent.rect = { ...r.video.rect };
    r.fx.fireResize();
    expect(r.video.style.getPropertyValue('object-position')).toBe('40% 60%');
    expect(r.parent.children[0]!.style.getPropertyValue('visibility')).toBe('hidden');
    await flush();
    expect(r.pipes).toHaveLength(2);
    expect(r.pipes[1]!.executed).toBe(1);
    expect(r.video.style.getPropertyValue('object-position')).toBe('40% 60%');
    release(null);
    r.device.completeAll();
    await flush();
    expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
    r.session.destroy();
  });

  it('keeps the video visible until the first frame passed its error scopes, then hides it', async () => {
    const r = rig();
    let release!: (v: ScopeResult) => void;
    r.device.popResults.push(new Promise((res) => (release = res)), Promise.resolve(null));
    await startSession(r);
    // submitted, even completed on the GPU, but not validated yet: the video must stay visible
    r.device.completeAll();
    await flush();
    expect(r.video.style.getPropertyValue('object-position')).toBe('40% 60%');
    expect(r.video.objectPositionWrites).toEqual([]);
    expect(r.calls.active).toBe(0);
    release(null);
    r.device.completeAll();
    await flush();
    expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
    expect(r.calls.active).toBe(1);
    r.session.destroy();
    expect(r.video.style.getPropertyValue('object-position')).toBe('40% 60%');
  });

  it('syncs site object-position changes after 500 ms without syncing every frame', async () => {
    const r = rig();
    r.video.rect.height = 600;
    r.video.style.removeProperty('object-position');
    await startSession(r);
    const canvas = r.parent.children[0]!;
    expect(canvas.style.getPropertyValue('top')).toBe('75px');
    r.video.computed.objectPosition = 'left top';
    r.device.completeAll();
    await flush();
    // First presentation flushes the hidden style with transitions suppressed. Count only the
    // following normal frame so this assertion still detects per-frame site-style suspension.
    const computed = vi.spyOn(r.video.style, 'getPropertyValue');
    r.tick(499);
    r.frame();
    expect(canvas.style.getPropertyValue('top')).toBe('75px');
    // A normal frame must not suspend the picture override to read site styles.
    expect(computed.mock.calls.filter(([name]) => name === 'object-position')).toHaveLength(0);
    r.device.completeAll();
    await flush();
    r.tick(1);
    r.frame();
    expect(canvas.style.getPropertyValue('top')).toBe('0px');
    expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
    r.session.destroy();
  });

  it('keeps the picture visible when seeking invalidates a delayed validation', async () => {
    const r = rig();
    let release!: (v: ScopeResult) => void;
    r.device.popResults.push(new Promise((res) => (release = res)), Promise.resolve(null));
    await startSession(r);
    r.device.completeAll();
    await flush();
    r.video.dispatch('seeking');
    release(null);
    await flush();
    expect(r.video.style.getPropertyValue('object-position')).toBe('40% 60%');
    expect(r.calls.active).toBe(0);
    r.session.destroy();
  });

  it('a validation error on the first frame fails the session; the video is never hidden', async () => {
    const r = rig();
    let release!: (v: ScopeResult) => void;
    r.device.popResults.push(new Promise((res) => (release = res)), Promise.resolve(null));
    await startSession(r);
    // more frames arrive while the first one is being validated: none of them may hide the video
    r.tick(16);
    r.frame();
    r.tick(16);
    r.frame();
    expect(r.pipes[0]!.executed).toBe(3);
    expect(r.video.objectPositionWrites).toEqual([]);
    release({ message: 'Invalid BindGroup' });
    await flush();
    expect(r.calls.errors).toEqual(['GPU error in rtx-vsr-streaming-low: Invalid BindGroup']);
    expect(r.video.objectPositionWrites).toEqual([]);
    expect(r.video.style.getPropertyValue('object-position')).toBe('40% 60%');
    expect(r.calls.active).toBe(0);
    // the loop stopped: no further frame is rendered
    expect(r.video.callback).toBeNull();
    r.session.destroy();
  });

  it('an out-of-memory error on a later frame fails the session and restores the video', async () => {
    const r = rig();
    await startSession(r);
    r.device.completeAll();
    await flush();
    expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
    r.device.popResults.push(Promise.resolve(null), Promise.resolve({ message: 'Out of memory' }));
    r.tick(16);
    expect(r.frame()).toBe(true);
    await flush();
    expect(r.calls.errors).toEqual(['GPU error in rtx-vsr-streaming-low: Out of memory']);
    expect(r.video.style.getPropertyValue('object-position')).toBe('40% 60%');
    expect(r.video.callback).toBeNull();
    r.session.destroy();
  });

  it('a new pipeline (resolution change) is validated again before the video is hidden', async () => {
    const r = rig();
    await startSession(r);
    r.device.completeAll();
    await flush();
    expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
    let release!: (v: ScopeResult) => void;
    r.device.popResults.push(new Promise((res) => (release = res)), Promise.resolve(null));
    r.video.videoWidth = 480;
    r.video.videoHeight = 270;
    r.tick(16);
    r.frame(); // size mismatch: video restored, new pipeline built and its first frame submitted
    await flush();
    expect(r.pipes).toHaveLength(2);
    expect(r.pipes[0]!.destroyed).toBe(true);
    expect(r.pipes[1]!.executed).toBe(1);
    expect(r.video.style.getPropertyValue('object-position')).toBe('40% 60%');
    release(null);
    r.device.completeAll();
    await flush();
    expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
    expect(r.calls.errors).toEqual([]);
    r.session.destroy();
  });
});

// ---------------------------------------------------------------------------------------------
// VideoFrame lifetime
// ---------------------------------------------------------------------------------------------

describe('VideoSRSession: every VideoFrame is closed', () => {
  it.each(['hdr', 'tainted'] as const)('restarts on a new SDR source before the deferred %s evaluation', async (reason) => {
    const r = rig();
    const doc = Object.assign(r.fx.doc, {
      documentElement: r.parent,
      querySelectorAll: (selector: string) => selector === 'video' ? [r.video] : [r.parent, r.video],
    });
    let periodic!: () => void;
    vi.stubGlobal('document', doc);
    vi.stubGlobal('window', {
      document: doc, location: { origin: 'https://example.com' }, devicePixelRatio: 1,
      getComputedStyle: r.fx.env().getComputedStyle,
      addEventListener: vi.fn(), removeEventListener: vi.fn(), setTimeout, clearTimeout,
      setInterval: (cb: () => void) => { periodic = cb; return 1; }, clearInterval: vi.fn(),
    });
    const create = vi.spyOn(r.factory, 'create');
    vi.spyOn(r.factory, 'isGpuAvailable').mockReturnValue(true);
    const controller = new ContentController({
      settings: r.settings.current, siteRule: defaultSiteRule(), hostname: 'example.com', isTopFrame: true,
      getUrl: () => 'https://example.com/player', send: async () => undefined, sessionFactory: r.factory,
    });
    let validate!: (result: ScopeResult) => void;
    try {
      controller.start();
      await flush();
      expect(create).toHaveBeenCalledTimes(1);
      expect(r.pipes[0]?.executed).toBe(1);
      r.device.completeAll();
      await flush();
      expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
      if (reason === 'hdr') FakeVideoFrame.transfer = 'pq';
      else FakeVideoFrame.throwNext = new DOMException('tainted frame', 'SecurityError');
      r.tick(16);
      expect(r.frame()).toBe(true);
      expect(r.video.callback).toBeNull();
      expect(r.video.style.getPropertyValue('object-position')).toBe('40% 60%');
      // Discovery observes the new source synchronously, before the 30 ms gate debounce.
      FakeVideoFrame.transfer = 'bt709';
      r.video.setAttribute('src', 'https://example.com/new-sdr.mp4');
      r.device.popResults.push(new Promise((resolve) => { validate = resolve; }), Promise.resolve(null));
      periodic();
      await flush();
      expect(create).toHaveBeenCalledTimes(2);
      expect(r.pipes[0]!.destroyed).toBe(true);
      expect(r.pipes[1]!.executed).toBe(1);
      r.device.completeAll();
      await flush();
      expect(r.video.style.getPropertyValue('object-position')).toBe('40% 60%');
      validate(null);
      await flush();
      expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
      expect(controller.reports()[0]!.state).toBe('active');
      expect(FakeVideoFrame.live).toBe(0);
    } finally {
      validate?.(null);
      controller.stop();
    }
  });

  it('stops and requests an hdr gate failure when a processed frame switches to PQ', async () => {
    const r = rig();
    await startSession(r);
    r.device.completeAll();
    await flush();
    expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
    FakeVideoFrame.transfer = 'pq';
    r.tick(16);
    expect(r.frame()).toBe(true);
    expect(r.pipes[0]!.executed).toBe(1);
    expect(FakeVideoFrame.live).toBe(0);
    expect(r.latches.isHdrLatched(r.video)).toBe(true);
    expect(r.calls.evaluations).toBe(1);
    expect(r.calls.errors).toEqual([]);
    expect(r.video.callback).toBeNull();
    expect(r.video.style.getPropertyValue('object-position')).toBe('40% 60%');
    r.session.destroy();
  });

  it('on the pipeline-build path, every presented frame, a resize and a failing encode', async () => {
    const r = rig();
    await startSession(r);
    // first callback built the pipeline (frame 1, closed), the swap rendered frame 2
    expect(FakeVideoFrame.created).toBe(2);
    expect(FakeVideoFrame.live).toBe(0);
    for (let i = 0; i < 50; i++) {
      r.tick(16);
      r.frame();
      expect(FakeVideoFrame.live).toBe(0);
      if (i % 3 === 0) r.device.completeAll();
      await Promise.resolve();
    }
    r.device.completeAll();
    await flush();
    r.video.videoWidth = 320;
    r.video.videoHeight = 180;
    r.tick(16);
    r.frame();
    expect(FakeVideoFrame.live).toBe(0);
    await flush();
    // no decoded frame right now (InvalidStateError): nothing to close, the loop keeps going
    FakeVideoFrame.throwNext = Object.assign(new Error('no frame'), { name: 'InvalidStateError' });
    r.tick(16);
    r.frame();
    expect(r.video.callback).not.toBeNull();
    // an exception while encoding still closes the frame (and fails the session)
    r.pipes[r.pipes.length - 1]!.failExecute = true;
    r.tick(16);
    r.frame();
    expect(r.calls.errors).toEqual(['encoder failure']);
    expect(FakeVideoFrame.created).toBeGreaterThan(50);
    expect(FakeVideoFrame.live).toBe(0);
    r.session.destroy();
  });
});

// ---------------------------------------------------------------------------------------------
// Sharpness
// ---------------------------------------------------------------------------------------------

describe('VideoSRSession: sharpness setting', () => {
  it('re-renders exactly once when sharpness changes while paused', async () => {
    const r = rig();
    await startSession(r);
    r.video.paused = true;
    const executed = r.pipes[0]!.executed;
    r.settings.current = { ...r.settings.current, sharpness: 0.3 };
    r.session.updateSettings(r.settings.current);
    expect(r.pipes[0]!.executed).toBe(executed + 1);
    await flush();
    expect(r.pipes[0]!.executed).toBe(executed + 1);
    r.session.destroy();
  });

  it('is applied to every new pipeline and forwarded on a settings change', async () => {
    const r = rig({ sharpness: 0.8 });
    await startSession(r);
    expect(r.pipes[0]!.sharpness).toEqual([0.8]);
    r.settings.current = { ...r.settings.current, sharpness: 0.3 };
    r.session.updateSettings(r.settings.current);
    expect(r.pipes[0]!.sharpness).toEqual([0.8, 0.3]);
    // an unrelated change does not re-send it
    r.settings.current = { ...r.settings.current, hudEnabled: true };
    r.session.updateSettings(r.settings.current);
    expect(r.pipes[0]!.sharpness).toEqual([0.8, 0.3]);
    // a rebuilt pipeline (source resolution change) starts with the current value
    r.video.videoWidth = 480;
    r.video.videoHeight = 270;
    r.tick(16);
    r.frame();
    await flush();
    expect(r.pipes).toHaveLength(2);
    expect(r.pipes[1]!.sharpness).toEqual([0.3]);
    r.session.destroy();
  });

  it('hot-swaps the pipeline without hiding glitches when fastFp16 or modelProfile is changed', async () => {
    const r = rig({ qualityLevel: 2, modelProfile: 'streaming', fastFp16: false });
    await startSession(r);
    expect(r.pipes).toHaveLength(1);
    expect(r.pipes[0]!.fastFp16).toBe(false);
    expect(r.pipes[0]!.id).toBe('rtx-vsr-streaming-medium');
    r.device.completeAll();
    await flush();

    // Toggle fastFp16 on: rebuilds with fastFp16 = true and updates activeModel id.
    r.settings.current = { ...r.settings.current, fastFp16: true };
    r.session.updateSettings(r.settings.current);
    r.tick(600);
    r.frame();
    await flush();
    expect(r.pipes).toHaveLength(2);
    expect(r.pipes[1]!.fastFp16).toBe(true);
    expect(r.pipes[1]!.id).toBe('rtx-vsr-streaming-medium-fp16');
    expect(r.pipes[0]!.destroyed).toBe(true);
    expect(r.calls.telemetry.at(-1)?.activeModel).toBe('rtx-vsr-streaming-medium-fp16');

    // Switch modelProfile to highbitrate: rebuilds seamlessly with highbitrate-medium-fp16.
    r.settings.current = { ...r.settings.current, modelProfile: 'highbitrate' };
    r.session.updateSettings(r.settings.current);
    r.tick(600);
    r.frame();
    await flush();
    expect(r.pipes).toHaveLength(3);
    expect(r.pipes[2]!.tier).toBe('highbitrate-medium');
    expect(r.pipes[2]!.id).toBe('rtx-vsr-highbitrate-medium-fp16');
    expect(r.pipes[1]!.destroyed).toBe(true);
    expect(r.calls.telemetry.at(-1)?.activeModel).toBe('rtx-vsr-highbitrate-medium-fp16');
    r.device.completeAll();
    await flush();

    // Switch to standard + exact f32: rebuilds exact standard medium pipeline.
    r.settings.current = { ...r.settings.current, modelProfile: 'standard', fastFp16: false };
    r.session.updateSettings(r.settings.current);
    r.tick(600);
    r.frame();
    await flush();
    expect(r.pipes).toHaveLength(4);
    expect(r.pipes[3]!.fastFp16).toBe(false);
    expect(r.pipes[3]!.id).toBe('rtx-vsr-medium');
    expect(r.calls.telemetry.at(-1)?.activeModel).toBe('rtx-vsr-medium');
    r.session.destroy();
  });
});

// ---------------------------------------------------------------------------------------------
// No frame-budget downgrade or throttling
// ---------------------------------------------------------------------------------------------

describe('VideoSRSession: no frame-budget limit', () => {
  it.each([
    [2, 'streaming-medium', 'rtx-vsr-streaming-medium'],
    [1, 'streaming-low', 'rtx-vsr-streaming-low'],
  ] as const)('keeps %s active through sustained slow completions and repeated ring-full drops', async (qualityLevel, tier, modelId) => {
    const r = rig({ qualityLevel });
    try {
      await startSession(r);
      expect(r.pipes[0]!.tier).toBe(tier);
      r.device.completeAll();
      await flush();
      expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);

      // Sustained slow frames (> 250 ms each) never downgrade or throttle.
      for (let i = 0; i < 100; i++) {
        r.tick(16);
        expect(r.frame()).toBe(true);
        r.tick(400);
        r.device.completeAll();
        await flush();
      }
      expect(r.pipes).toHaveLength(1);
      expect(r.pipes[0]!.destroyed).toBe(false);
      expect(r.calls.evaluations).toBe(0);
      expect(r.calls.errors).toEqual([]);
      expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);

      // Repeated ring-full drops (> 15 consecutive) are counted in telemetry without downgrading or stopping.
      expect(r.frame()).toBe(true);
      expect(r.frame()).toBe(true);
      expect(r.frame()).toBe(true);
      for (let i = 0; i < 25; i++) {
        r.tick(50);
        expect(r.frame()).toBe(true);
      }
      r.tick(500);
      r.device.completeAll();
      await flush();
      expect(r.pipes).toHaveLength(1);
      expect(r.calls.evaluations).toBe(0);
      expect(r.calls.errors).toEqual([]);
      expect(r.video.callback).not.toBeNull();
      expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
      const last = r.calls.telemetry.at(-1);
      expect(last?.activeModel).toBe(modelId);
      expect(last?.droppedFrames).toBeGreaterThanOrEqual(25);
    } finally {
      r.session.destroy();
    }
  });
});

// ---------------------------------------------------------------------------------------------
// Unified ComposedPipeline (8 feature combos, TrueHDR HDR canvas, VFG 2x scheduler & flushes)
// ---------------------------------------------------------------------------------------------

class FakeComposedPipeline implements SessionPipeline {
  readonly id: string;
  readonly features: ComposedFeatures;
  readonly inits: Array<[number, number, number, number]> = [];
  readonly directCalls: Array<ComposedPresentOptions | undefined> = [];
  readonly ingestSlots: Array<0 | 1> = [];
  readonly presentSlots: Array<{ slot: 0 | 1; opts?: ComposedPresentOptions }> = [];
  readonly interpolates: Array<{ prev: 0 | 1; curr: 0 | 1; opts?: ComposedInterpolateOptions }> = [];
  readonly presentInterps: Array<ComposedPresentOptions | undefined> = [];
  readonly sharpnessUpdates: number[] = [];
  readonly trueHdrUpdates: Array<Partial<TrueHdrParams>> = [];
  readonly shotCutUpdates: boolean[] = [];
  destroyed = false;
  readonly shotCutBuf: GPUBuffer | null;

  constructor(readonly config: ComposedPipelineConfig) {
    this.features = Object.freeze({ vsr: config.vsr, trueHdr: config.trueHdr, vfg: config.vfg });
    this.id = config.vsr
      ? `rtx-vsr-${config.vsrModel ?? 'streaming-low'}${config.vsrFastFp16 ? '-fp16' : ''}`
      : config.vfg && config.trueHdr
        ? 'vfg+truehdr'
        : config.trueHdr
          ? 'truehdr'
          : 'vfg-small';
    this.shotCutBuf = config.vfg ? ({ size: 16, destroy: () => undefined } as unknown as GPUBuffer) : null;
  }

  canvasMode(): CanvasMode {
    return this.features.trueHdr ? 'hdr' : 'sdr';
  }

  async initialize(_ctx: GpuContext, inW: number, inH: number, outW: number, outH: number): Promise<void> {
    this.inits.push([inW, inH, outW, outH]);
  }

  encodeDirect(_enc: GPUCommandEncoder, _ext: GPUExternalTexture, _view: GPUTextureView, opts?: ComposedPresentOptions): void {
    this.directCalls.push(opts);
  }

  encodeIngest(_enc: GPUCommandEncoder, _ext: GPUExternalTexture, slotIndex: 0 | 1): void {
    this.ingestSlots.push(slotIndex);
  }

  encodePresentSlot(_enc: GPUCommandEncoder, slotIndex: 0 | 1, _view: GPUTextureView, opts?: ComposedPresentOptions): void {
    this.presentSlots.push({ slot: slotIndex, opts });
  }

  encodeInterpolate(_enc: GPUCommandEncoder, prevSlot: 0 | 1, currSlot: 0 | 1, opts?: ComposedInterpolateOptions): void {
    this.interpolates.push({ prev: prevSlot, curr: currSlot, opts });
  }

  encodePresentInterp(_enc: GPUCommandEncoder, _view: GPUTextureView, opts?: ComposedPresentOptions): void {
    this.presentInterps.push(opts);
  }

  setSharpness(s: number): void {
    this.sharpnessUpdates.push(s);
  }

  setTrueHdrParams(p: Partial<TrueHdrParams>): void {
    this.trueHdrUpdates.push(p);
  }

  setVfgShotCutDetection(e: boolean): void {
    this.shotCutUpdates.push(e);
  }

  shotCutBuffer(): GPUBuffer | null {
    return this.shotCutBuf;
  }

  memoryBytes(): number {
    return 0;
  }

  destroy(): void {
    this.destroyed = true;
  }
}

interface ComposedRig {
  session: VideoSessionHandle;
  fx: FakeEnv;
  video: FakeVideo;
  device: FakeDevice & { importCalls: Array<{ colorSpace?: string }>; nextShotCut: boolean };
  canvasConfigure: ReturnType<typeof vi.fn>;
  pipes: FakeComposedPipeline[];
  calls: { errors: string[]; active: number; evaluations: number; telemetry: SessionTelemetry[] };
  settings: { current: UserSettings };
  state: { clock: number; hidden: boolean; isHdrDisplay: boolean };
  frame(dtMs?: number, presentedDelta?: number, mediaDeltaSec?: number): boolean;
  fireRaf(ts?: number): number;
  rafCount(): number;
  setHidden(hidden: boolean): void;
}

function composedRig(
  initial: Partial<UserSettings> = {},
  opts: { supportsHdrCanvas?: boolean; isHdrDisplay?: boolean; videoSize?: [number, number]; boxSize?: [number, number] } = {},
): ComposedRig {
  const fx = new FakeEnv();
  const canvasConfigure = vi.fn();
  fx.canvasContext = { configure: canvasConfigure, unconfigure: vi.fn(), getCurrentTexture: () => ({ createView: () => ({}) }) };
  const body = new FakeNode();
  body.connectedRoot = true;
  const parent = new FakeNode();
  body.appendChild(parent);
  const video = new FakeVideo();
  parent.appendChild(video);
  const [vw, vh] = opts.videoSize ?? [640, 360];
  const [bw, bh] = opts.boxSize ?? [1280, 720];
  parent.rect = { left: 0, top: 0, width: bw, height: bh };
  video.rect = { left: 0, top: 0, width: bw, height: bh };
  video.videoWidth = vw;
  video.videoHeight = vh;
  video.style.setProperty('object-position', '50% 50%');

  const rawDevice = new FakeDevice();
  const importCalls: Array<{ colorSpace?: string }> = [];
  const device = Object.assign(rawDevice, {
    importCalls,
    nextShotCut: false,
  });
  device.importExternalTexture = ((desc?: { colorSpace?: string }) => {
    importCalls.push({ colorSpace: desc?.colorSpace });
    return {};
  }) as unknown as FakeDevice['importExternalTexture'];
  device.createBuffer = ((d: { size: number }) => ({
    size: d.size,
    destroy: () => undefined,
    mapAsync: async () => undefined,
    getMappedRange: () => {
      const buf = new ArrayBuffer(d.size);
      if (d.size >= 4) new Uint32Array(buf, d.size - 4, 1)[0] = device.nextShotCut ? 1 : 0;
      return buf;
    },
    unmap: () => undefined,
  })) as unknown as FakeDevice['createBuffer'];

  const gpu = {
    adapter: {},
    device,
    hasTimestamps: false,
    storageFormat: 'bgra8unorm',
    supportsHdrCanvas: opts.supportsHdrCanvas ?? true,
  } as unknown as GpuContext;
  const manager = {
    current: gpu,
    acquire: async () => gpu,
    release: () => undefined,
    onLost: () => () => undefined,
    onRestored: () => () => undefined,
    whenRecovered: async () => undefined,
  } as unknown as GpuDeviceManager;

  const pipes: FakeComposedPipeline[] = [];
  const state = { clock: 1000, hidden: false, isHdrDisplay: opts.isHdrDisplay ?? true };
  let presented = 0;
  let mediaTime = 0;
  const settings = { current: { ...defaultSettings(), ...initial } };
  const calls = { errors: [] as string[], active: 0, evaluations: 0, telemetry: [] as SessionTelemetry[] };
  const visListeners = new Set<() => void>();
  let nextRafId = 1;
  const rafQueue = new Map<number, FrameRequestCallback>();

  const context: VideoSessionContext = {
    id: 'v1',
    video: video as unknown as HTMLVideoElement,
    siteRule: defaultSiteRule(),
    latches: new EligibilityLatches(),
    getSettings: () => settings.current,
    getEligibility: () => {
      const scale = Math.min(bw / vw, bh / vh);
      const needsUpscale = scale >= 1.15 && bw * bh > vw * vh;
      return {
        eligible: true,
        point: null,
        reason: null,
        message: null,
        sourceWidth: vw,
        sourceHeight: vh,
        targetWidth: bw,
        targetHeight: bh,
        features: {
          vsr: settings.current.vsrEnabled && needsUpscale,
          trueHdr: settings.current.trueHdrEnabled && state.isHdrDisplay,
          vfg: settings.current.vfgEnabled,
          displayHdr: state.isHdrDisplay,
          needsUpscale,
        },
      };
    },
    reportTelemetry: (t) => void calls.telemetry.push(t),
    reportActive: () => void calls.active++,
    reportError: (m) => void calls.errors.push(m),
    requestEvaluation: () => void calls.evaluations++,
  };

  const factory = new GpuSessionFactory({
    deviceManager: manager,
    createComposedPipeline: (cfg) => {
      const p = new FakeComposedPipeline(cfg);
      pipes.push(p);
      return p;
    },
    now: () => state.clock,
    isHdrDisplay: () => state.isHdrDisplay,
    isDocumentHidden: () => state.hidden,
    onVisibilityChange: (cb) => {
      visListeners.add(cb);
      return () => visListeners.delete(cb);
    },
    requestAnimationFrame: (cb) => {
      const id = nextRafId++;
      rafQueue.set(id, cb);
      return id;
    },
    cancelAnimationFrame: (id) => {
      rafQueue.delete(id);
    },
    overlayEnvironment: fx.env(),
  });

  const session = factory.create(context);
  return {
    session,
    fx,
    video,
    device,
    canvasConfigure,
    pipes,
    calls,
    settings,
    state,
    frame: (dtMs = 1000 / 30, presentedDelta = 1, mediaDeltaSec?: number) => {
      const cb = video.callback;
      if (!cb) return false;
      video.callback = null;
      state.clock += dtMs;
      presented += presentedDelta;
      mediaTime += mediaDeltaSec ?? (dtMs / 1000) * video.playbackRate;
      cb(state.clock, { presentedFrames: presented, mediaTime });
      return true;
    },
    fireRaf: (ts?: number) => {
      const entries = [...rafQueue.entries()];
      rafQueue.clear();
      const stamp = ts ?? state.clock;
      for (const [, cb] of entries) cb(stamp);
      return entries.length;
    },
    rafCount: () => rafQueue.size,
    setHidden: (hidden: boolean) => {
      state.hidden = hidden;
      for (const l of visListeners) l();
    },
  };
}

describe('VideoSRSession: unified ComposedPipeline (all 8 combos, TrueHDR, VFG 2x)', () => {
  it.each([
    ['1: VSR only', true, false, false, 'bgra8unorm', [1280, 720]],
    ['2: TrueHDR only', false, true, false, 'rgba16float', [640, 360]],
    ['3: VFG only', false, false, true, 'bgra8unorm', [640, 360]],
    ['4: VSR + TrueHDR', true, true, false, 'rgba16float', [1280, 720]],
    ['5: VSR + VFG', true, false, true, 'bgra8unorm', [1280, 720]],
    ['6: TrueHDR + VFG', false, true, true, 'rgba16float', [640, 360]],
    ['7: VSR + TrueHDR + VFG', true, true, true, 'rgba16float', [1280, 720]],
  ] as const)('initializes combo %s with exact canvas format, backing size and srgb external texture', async (_label, vsr, trueHdr, vfg, expectedFormat, expectedOut) => {
    const r = composedRig({ vsrEnabled: vsr, trueHdrEnabled: trueHdr, vfgEnabled: vfg });
    try {
      r.session.attach();
      await flush();
      expect(r.pipes).toHaveLength(1);
      expect(r.pipes[0]!.features).toEqual({ vsr, trueHdr, vfg });
      expect(r.pipes[0]!.inits[0]).toEqual([640, 360, expectedOut[0], expectedOut[1]]);
      expect(r.canvasConfigure.mock.calls.at(-1)?.[0].format).toBe(expectedFormat);
      if (expectedFormat === 'rgba16float') {
        expect(r.canvasConfigure.mock.calls.at(-1)?.[0]).toMatchObject({
          colorSpace: 'display-p3',
          toneMapping: { mode: 'extended' },
        });
      }
      expect(r.device.importCalls.every((c) => c.colorSpace === 'srgb')).toBe(true);
      expect(FakeVideoFrame.live).toBe(0);
      expect(FakeVideoFrame.maxOpen).toBe(1); // at most 1 inside try/finally, 0 after callback returns
      r.device.completeAll();
      await flush();
      expect(r.calls.errors).toEqual([]);
      expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
    } finally {
      r.session.destroy();
    }
  });

  it('handles live onDisplayDynamicRangeChange (XDR <-> SDR) by reconfiguring canvas mode cleanly', async () => {
    const r = composedRig({ vsrEnabled: true, trueHdrEnabled: true, vfgEnabled: false }, { isHdrDisplay: true });
    try {
      r.session.attach();
      await flush();
      expect(r.pipes[0]!.features).toEqual({ vsr: true, trueHdr: true, vfg: false });
      expect(r.canvasConfigure.mock.calls.at(-1)?.[0].format).toBe('rgba16float');
      r.device.completeAll();
      await flush();
      expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);

      // Drag to SDR monitor -> switches to SDR canvas & rebuilds VSR-only without error
      r.state.isHdrDisplay = false;
      r.session.onDisplayDynamicRangeChange?.(false);
      expect(r.canvasConfigure.mock.calls.at(-1)?.[0].format).toBe('bgra8unorm');
      expect(r.video.style.getPropertyValue('object-position')).toBe('50% 50%');
      r.frame();
      await flush();
      expect(r.pipes).toHaveLength(2);
      expect(r.pipes[1]!.features).toEqual({ vsr: true, trueHdr: false, vfg: false });
      r.device.completeAll();
      await flush();
      expect(r.video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);

      // Drag back to XDR monitor -> switches back to rgba16float Display-P3 extended
      r.state.isHdrDisplay = true;
      r.session.onDisplayDynamicRangeChange?.(true);
      expect(r.canvasConfigure.mock.calls.at(-1)?.[0].format).toBe('rgba16float');
      r.frame();
      await flush();
      expect(r.pipes).toHaveLength(3);
      expect(r.pipes[2]!.features).toEqual({ vsr: true, trueHdr: true, vfg: false });
    } finally {
      r.session.destroy();
    }
  });

  it('runs VFG 2x 1-frame lookahead with midpoint rAF, shot-cut telemetry, and strict VideoFrame.close()', async () => {
    const r = composedRig({ vsrEnabled: true, trueHdrEnabled: true, vfgEnabled: true });
    try {
      r.session.attach();
      await flush();
      const p = r.pipes[0]!;
      r.device.completeAll();
      await flush();

      // Prime 120 Hz ProMotion DisplayRefreshEstimator (8.33 ms intervals)
      let rafTs = r.state.clock;
      for (let i = 0; i < 6; i++) {
        rafTs += 8.33;
        r.fireRaf(rafTs);
      }
      r.state.clock = rafTs;

      // Frame 1 (priming cadence at 30 fps)
      r.frame(33.33);
      expect(FakeVideoFrame.live).toBe(0);
      r.device.completeAll();
      await flush();

      // Frame 2 (steady state: Submit A presents slot[prev], Submit B interpolates -> interpTex, arms midpoint rAF)
      r.device.nextShotCut = true;
      const beforeInterp = p.interpolates.length;
      r.frame(33.33);
      expect(FakeVideoFrame.live).toBe(0);
      expect(p.interpolates.length).toBe(beforeInterp + 1);
      expect(r.rafCount()).toBeGreaterThanOrEqual(1);

      // Complete Submit A & Submit B (marks interpReady = true and records shotCut = true)
      r.device.completeAll();
      await flush();

      // Early rAF (+6 ms < 16.67 - 2 ms): re-arms without presenting midpoint yet
      r.fireRaf(r.state.clock + 6);
      expect(p.presentInterps).toHaveLength(0);
      expect(r.rafCount()).toBeGreaterThanOrEqual(1);

      // Midpoint rAF (+16.67 ms): presents interpTex (Submit C)
      r.state.clock += 16.67;
      r.fireRaf(r.state.clock);
      expect(p.presentInterps).toHaveLength(1);
      r.device.completeAll();
      await flush();

      // Advance past 500ms telemetry limiter with real 30fps frames (16.66ms + 16.67ms = 33.33ms per frame)
      r.device.nextShotCut = false;
      for (let i = 0; i < 18; i++) {
        r.frame(16.66);
        r.device.completeAll();
        await flush();
        r.state.clock += 16.67;
        r.fireRaf(r.state.clock);
        r.device.completeAll();
        await flush();
      }
      const tel = r.calls.telemetry.at(-1);
      expect(tel?.activeStages).toMatchObject({ vsr: true, trueHdr: true, vfg: 'active', deband: true });
      expect(tel?.shotCuts).toBe(1);
      expect(tel?.dynamicRange).toBe('hdr-edr');
      expect(tel?.hdrPeakNits).toBe(650);
      expect(FakeVideoFrame.live).toBe(0);
    } finally {
      r.session.destroy();
    }
  });

  it('auto-bypasses VFG for >60.5 fps sources, 60Hz display on 60fps video, and extreme playbackRate', async () => {
    // 1. >60.5 fps (90 fps stream)
    const rHigh = composedRig({ vsrEnabled: false, trueHdrEnabled: false, vfgEnabled: true });
    try {
      rHigh.session.attach();
      await flush();
      rHigh.device.completeAll();
      await flush();
      for (let i = 0; i < 52; i++) {
        rHigh.frame(1000 / 90); // 11.11 ms -> 90 fps (~577 ms total -> triggers telemetry report)
        rHigh.device.completeAll();
        await flush();
      }
      expect(rHigh.pipes[0]!.interpolates).toHaveLength(0);
      expect(rHigh.calls.telemetry.at(-1)?.activeStages?.vfg).toBe('bypassed-high-fps');
    } finally {
      rHigh.session.destroy();
    }

    // 2. 60 fps on 60 Hz display
    const r60Hz = composedRig({ vsrEnabled: false, trueHdrEnabled: false, vfgEnabled: true });
    try {
      r60Hz.session.attach();
      await flush();
      r60Hz.device.completeAll();
      await flush();
      // Prime 60 Hz display (16.67 ms rAF) before rVFC playback starts
      let ts = r60Hz.state.clock;
      for (let i = 0; i < 6; i++) {
        ts += 16.67;
        r60Hz.fireRaf(ts);
      }
      r60Hz.state.clock = ts;
      const before = r60Hz.pipes[0]!.interpolates.length;
      for (let i = 0; i < 36; i++) {
        r60Hz.frame(16.67);
        r60Hz.device.completeAll();
        await flush();
      }
      expect(r60Hz.pipes[0]!.interpolates.length).toBe(before);
      expect(r60Hz.calls.telemetry.at(-1)?.activeStages?.vfg).toBe('bypassed-display-hz');
    } finally {
      r60Hz.session.destroy();
    }

    // 3. Extreme playbackRate = 3.0
    const rRate = composedRig({ vsrEnabled: false, trueHdrEnabled: false, vfgEnabled: true });
    try {
      rRate.video.playbackRate = 3.0;
      rRate.session.attach();
      await flush();
      rRate.device.completeAll();
      await flush();
      for (let i = 0; i < 18; i++) {
        rRate.frame(33.33);
        rRate.device.completeAll();
        await flush();
      }
      expect(rRate.pipes[0]!.interpolates).toHaveLength(0);
      expect(rRate.calls.telemetry.at(-1)?.activeStages?.vfg).toBe('bypassed-rate');
    } finally {
      rRate.session.destroy();
    }
  });

  it('flushes armed VFG midpoint cleanly on pause, seeking, and visibilitychange (no ghosted midpoint)', async () => {
    const r = composedRig({ vsrEnabled: false, trueHdrEnabled: false, vfgEnabled: true });
    try {
      r.session.attach();
      await flush();
      const p = r.pipes[0]!;
      r.device.completeAll();
      await flush();
      // Prime cadence and enter steady state with armed midpoint rAF
      r.frame(33.33);
      r.device.completeAll();
      await flush();
      r.frame(33.33);
      r.device.completeAll();
      await flush();
      expect(r.rafCount()).toBeGreaterThanOrEqual(1);

      // Pause cancels midpoint rAF and renders live current frame directly
      const slotsBeforePause = p.presentSlots.length;
      r.video.paused = true;
      r.video.dispatch('pause');
      expect(r.rafCount()).toBe(0);
      expect(p.presentSlots.length).toBe(slotsBeforePause + 1);
      expect(p.presentInterps).toHaveLength(0);
      r.device.completeAll();
      await flush();

      // Resume -> re-prime -> arm midpoint -> tab hidden flushes & skips work while hidden
      r.video.paused = false;
      r.frame(33.33);
      r.device.completeAll();
      await flush();
      r.frame(33.33);
      r.device.completeAll();
      await flush();
      r.frame(33.33);
      r.device.completeAll();
      await flush();
      expect(r.rafCount()).toBeGreaterThanOrEqual(1);

      r.setHidden(true);
      expect(r.rafCount()).toBe(0);
      const submitsWhileHidden = r.device.submits;
      r.frame(33.33);
      expect(r.device.submits).toBe(submitsWhileHidden);

      // Tab visible again -> resumes cleanly
      r.setHidden(false);
      r.frame(33.33);
      expect(r.device.submits).toBeGreaterThan(submitsWhileHidden);
      expect(FakeVideoFrame.live).toBe(0);
    } finally {
      r.session.destroy();
    }
  });

  it('applies live sharpness, TrueHDR slider, and VFG shot-cut changes with zero pipeline rebuilds, and respects anamorphic visibleRect', async () => {
    FakeVideoFrame.visibleRectOverride = { width: 480, height: 360 };
    const r = composedRig({ vsrEnabled: true, trueHdrEnabled: true, vfgEnabled: true });
    try {
      r.session.attach();
      await flush();
      const p = r.pipes[0]!;
      expect(p.inits[0]).toEqual([480, 360, 1280, 720]);
      r.device.completeAll();
      await flush();

      r.settings.current = {
        ...r.settings.current,
        sharpness: 0.6,
        trueHdrLuminance: 1200,
        trueHdrContrast: 115,
        trueHdrSaturation: 110,
        trueHdrMiddleGray: 55,
        trueHdrDebanding: false,
        vfgShotCutDetection: false,
      };
      r.session.updateSettings(r.settings.current);
      expect(r.pipes).toHaveLength(1);
      expect(p.sharpnessUpdates.at(-1)).toBe(0.6);
      expect(p.trueHdrUpdates.at(-1)).toEqual({
        contrast: 115,
        saturation: 110,
        middleGray: 55,
        maxLuminance: 1200,
        debanding: false,
      });
      expect(p.shotCutUpdates.at(-1)).toBe(false);
    } finally {
      FakeVideoFrame.visibleRectOverride = null;
      r.session.destroy();
    }
  });

  it('degrades adaptively on repeated missed midpoints: Level 1 skips midpoint deband, Level 2 pauses VFG while real frames continue', async () => {
    const r = composedRig({ vsrEnabled: true, trueHdrEnabled: true, vfgEnabled: true, trueHdrDebanding: true });
    try {
      r.session.attach();
      await flush();
      const p = r.pipes[0]!;
      r.device.completeAll();
      await flush();

      // Prime 120 Hz display & 30 fps cadence
      let ts = r.state.clock;
      for (let i = 0; i < 6; i++) {
        ts += 8.33;
        r.fireRaf(ts);
      }
      r.state.clock = ts;
      r.frame(33.33);
      r.device.completeAll();
      await flush();

      // Cause 4 missed midpoints (1 frame arms rAF + 4 frames arrive without midpoint rAF firing) -> Level 1
      for (let i = 0; i < 5; i++) {
        r.frame(33.33);
        r.device.completeAll();
        await flush();
      }
      // Next midpoint rAF fires -> should present with skipDeband: true (Level 1)
      r.state.clock += 16.67;
      r.fireRaf(r.state.clock);
      expect(p.presentInterps.length).toBeGreaterThanOrEqual(1);
      expect(p.presentInterps.at(-1)?.skipDeband).toBe(true);
      r.device.completeAll();
      await flush();

      // Cause 4 more missed midpoints -> Level 2 (VFG degraded, real frames continue presenting)
      for (let i = 0; i < 5; i++) {
        r.frame(33.33);
        r.device.completeAll();
        await flush();
      }
      const interpBefore = p.interpolates.length;
      const slotsBefore = p.presentSlots.length;
      for (let i = 0; i < 18; i++) {
        r.frame(33.33);
        r.device.completeAll();
        await flush();
      }
      expect(p.interpolates.length).toBe(interpBefore);
      expect(p.presentSlots.length).toBe(slotsBefore + 18);
      expect(r.calls.telemetry.at(-1)?.activeStages?.vfg).toBe('degraded');
    } finally {
      r.session.destroy();
    }
  });

  it('activates TrueHDR + HDR canvas when toggled ON on a running VSR-only session whose initial eligibility left displayHdr unprobed (false)', async () => {
    // Reproduces eligibility.ts skipping isHdrDisplay() while trueHdrEnabled === false:
    // initial elig.features.displayHdr is false, while services.isHdrDisplay() is true.
    const fx = new FakeEnv();
    const canvasConfigure = vi.fn();
    fx.canvasContext = { configure: canvasConfigure, unconfigure: vi.fn(), getCurrentTexture: () => ({ createView: () => ({}) }) };
    const body = new FakeNode();
    body.connectedRoot = true;
    const parent = new FakeNode();
    body.appendChild(parent);
    const video = new FakeVideo();
    parent.appendChild(video);
    parent.rect = { left: 0, top: 0, width: 1280, height: 720 };
    video.rect = { left: 0, top: 0, width: 1280, height: 720 };
    video.videoWidth = 640;
    video.videoHeight = 360;
    video.style.setProperty('object-position', '50% 50%');

    const device = new FakeDevice();
    device.createBuffer = ((d: { size: number }) => ({
      size: d.size,
      destroy: () => undefined,
      mapAsync: async () => undefined,
      getMappedRange: () => new ArrayBuffer(d.size),
      unmap: () => undefined,
    })) as unknown as FakeDevice['createBuffer'];
    const gpu = {
      adapter: {},
      device,
      hasTimestamps: false,
      storageFormat: 'bgra8unorm',
      supportsHdrCanvas: true,
    } as unknown as GpuContext;
    const manager = {
      current: gpu,
      acquire: async () => gpu,
      release: () => undefined,
      onLost: () => () => undefined,
      onRestored: () => () => undefined,
      whenRecovered: async () => undefined,
    } as unknown as GpuDeviceManager;

    const pipes: FakeComposedPipeline[] = [];
    const settings = { current: { ...defaultSettings(), vsrEnabled: true, trueHdrEnabled: false, vfgEnabled: false } };
    const context: VideoSessionContext = {
      id: 'v-toggle-hdr',
      video: video as unknown as HTMLVideoElement,
      siteRule: defaultSiteRule(),
      latches: new EligibilityLatches(),
      getSettings: () => settings.current,
      getEligibility: () => ({
        eligible: true,
        point: null,
        reason: null,
        message: null,
        sourceWidth: 640,
        sourceHeight: 360,
        targetWidth: 1280,
        targetHeight: 720,
        features: {
          vsr: settings.current.vsrEnabled,
          trueHdr: false,
          vfg: false,
          // Unprobed when trueHdrEnabled === false (matches eligibility.ts:297)
          displayHdr: false,
          needsUpscale: true,
        },
      }),
      reportTelemetry: () => undefined,
      reportActive: () => undefined,
      reportError: (m) => { throw new Error(`unexpected session error: ${m}`); },
      requestEvaluation: () => undefined,
    };

    const factory = new GpuSessionFactory({
      deviceManager: manager,
      createComposedPipeline: (cfg) => {
        const p = new FakeComposedPipeline(cfg);
        pipes.push(p);
        return p;
      },
      isHdrDisplay: () => true,
      isDocumentHidden: () => false,
      onVisibilityChange: () => () => undefined,
      overlayEnvironment: fx.env(),
    });
    const session = factory.create(context);
    try {
      session.attach();
      await flush();
      expect(pipes).toHaveLength(1);
      expect(pipes[0]!.features).toEqual({ vsr: true, trueHdr: false, vfg: false });
      expect(canvasConfigure.mock.calls.at(-1)?.[0].format).toBe('bgra8unorm');
      device.completeAll();
      await flush();

      // User toggles TrueHDR ON in popup on an HDR/XDR display while VSR session is running
      settings.current = { ...settings.current, trueHdrEnabled: true };
      session.updateSettings(settings.current);
      expect(canvasConfigure.mock.calls.at(-1)?.[0]).toMatchObject({
        format: 'rgba16float',
        colorSpace: 'display-p3',
        toneMapping: { mode: 'extended' },
      });

      // Next video frame rebuilds with TrueHDR active
      const cb = video.callback!;
      video.callback = null;
      cb(1033.33, { presentedFrames: 2, mediaTime: 0.033 });
      await flush();
      expect(pipes).toHaveLength(2);
      expect(pipes[1]!.features).toEqual({ vsr: true, trueHdr: true, vfg: false });
      device.completeAll();
      await flush();
      expect(video.style.getPropertyValue('object-position')).toBe(HIDDEN_OBJECT_POSITION);
    } finally {
      session.destroy();
    }
  });

  it('recovers VFG automatically from Level 2 (degraded) after cooldown and 16 healthy real frames', async () => {
    const r = composedRig({ vsrEnabled: true, trueHdrEnabled: false, vfgEnabled: true });
    try {
      r.session.attach();
      await flush();
      const p = r.pipes[0]!;
      r.device.completeAll();
      await flush();

      // Prime 120 Hz display & 30 fps cadence
      let ts = r.state.clock;
      for (let i = 0; i < 6; i++) {
        ts += 8.33;
        r.fireRaf(ts);
      }
      r.state.clock = ts;
      r.frame(33.33);
      r.device.completeAll();
      await flush();

      // Trigger Level 2 degradation (4 missed midpoints, no active TrueHDR debanding -> jumps straight to Level 2)
      for (let i = 0; i < 5; i++) {
        r.frame(33.33);
        r.device.completeAll();
        await flush();
      }
      // Run enough frames (> 500 ms telemetry interval) to observe degraded telemetry
      for (let i = 0; i < 16; i++) {
        r.frame(33.33);
        r.device.completeAll();
        await flush();
      }
      expect(r.calls.telemetry.at(-1)?.activeStages?.vfg).toBe('degraded');

      // Advance past the 5 s cooldown and feed healthy frames (with midpoint rAF once recovered)
      const interpWhileDegraded = p.interpolates.length;
      r.state.clock += 5_500;
      for (let i = 0; i < 20; i++) {
        r.frame(33.33);
        r.device.completeAll();
        await flush();
        // The refresh probe also runs after cooldown. Simulate all 120 Hz ticks.
        r.fireRaf(r.state.clock + 8.33);
        r.fireRaf(r.state.clock + 16.67);
        r.device.completeAll();
        await flush();
      }
      expect(p.interpolates.length).toBeGreaterThan(interpWhileDegraded);
      expect(r.calls.telemetry.at(-1)?.activeStages?.vfg).toBe('active');
    } finally {
      r.session.destroy();
    }
  });

  it('presents 24 fps 3:2 pulldown midpoints cleanly on a 60 Hz display without degrading', async () => {
    const r = composedRig({ vsrEnabled: true, trueHdrEnabled: false, vfgEnabled: true });
    try {
      r.session.attach();
      await flush();
      const p = r.pipes[0]!;
      r.device.completeAll();
      await flush();

      // Prime 60 Hz display (16.67 ms rAF)
      let ts = r.state.clock;
      for (let i = 0; i < 6; i++) {
        ts += 16.67;
        r.fireRaf(ts);
      }
      r.state.clock = ts;

      // Feed 24 fps 3:2 pulldown (33.33 ms / 50.00 ms alternating) with 60 Hz midpoint rAF at +16.67 ms
      const intervals = [33.33, 50.0, 33.33, 50.0, 33.33, 50.0, 33.33, 50.0, 33.33, 50.0, 33.33, 50.0];
      for (const dt of intervals) {
        r.frame(dt);
        r.device.completeAll();
        await flush();
        // Fire midpoint rAF at +16.67 ms (nearest 60 Hz vsync to +20.83 ms midpoint)
        r.fireRaf(r.state.clock + 16.67);
        r.device.completeAll();
        await flush();
      }
      expect(p.presentInterps.length).toBeGreaterThanOrEqual(8);
      expect(r.calls.telemetry.at(-1)?.activeStages?.vfg).toBe('active');
    } finally {
      r.session.destroy();
    }
  });

  it('allocates 6 ring slots for VFG sessions so concurrent real + interp + midpoint submissions do not drop', async () => {
    const r = composedRig({ vsrEnabled: true, trueHdrEnabled: false, vfgEnabled: true });
    try {
      r.session.attach();
      await flush();
      r.device.completeAll();
      await flush();

      let ts = r.state.clock;
      for (let i = 0; i < 6; i++) {
        ts += 8.33;
        r.fireRaf(ts);
      }
      r.state.clock = ts;
      r.frame(33.33);
      r.device.completeAll();
      await flush();

      // Queue 2 back-to-back VFG frames (4 submissions: A1+B1+A2+B2) before completing work:
      // 3-slot ring would drop B2 and degrade; 6-slot VFG ring absorbs all 4 cleanly.
      r.frame(33.33);
      r.frame(33.33);
      r.device.completeAll();
      await flush();
      // Advance past the 500 ms telemetry rate limit so the active snapshot is reported
      r.state.clock += 550;
      r.frame(33.33);
      r.device.completeAll();
      await flush();
      expect(r.calls.telemetry.at(-1)?.droppedFrames).toBe(0);
      expect(r.calls.telemetry.at(-1)?.activeStages?.vfg).toBe('active');
    } finally {
      r.session.destroy();
    }
  });
});

it('rechecks refresh during continuous playback across SDR screens and preserves the real frame model', async () => {
  const r = composedRig({ qualityLevel: 2, vfgEnabled: true, qualityLock: true });
  try {
    r.video.playbackRate = 2;
    r.session.attach();
    await flush();
    r.device.completeAll();
    await flush();
    for (const hz of [60, 120, 60]) {
      r.state.clock += 3100;
      r.frame(16.67);
      r.device.completeAll();
      await flush();
      for (let i = 1; i <= 5; i++) r.fireRaf(r.state.clock + i * 1000 / hz);
      r.state.clock += 500;
      const before = r.pipes[0]!.interpolates.length;
      for (let i = 0; i < 6; i++) {
        r.frame(16.67);
        r.device.completeAll();
        await flush();
        r.fireRaf(r.state.clock + 8.33);
        r.device.completeAll();
        await flush();
      }
      expect(r.calls.telemetry.at(-1)?.displayHz).toBeCloseTo(hz, 0);
      expect(r.pipes[0]!.interpolates.length > before).toBe(hz === 120);
    }
    expect(r.pipes).toHaveLength(1);
  } finally {
    r.session.destroy();
  }
});
