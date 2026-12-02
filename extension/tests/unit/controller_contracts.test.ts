import { afterEach, describe, expect, it, vi } from 'vitest';
import { ContentController, type VideoSessionContext, type VideoSessionHandle } from '../../src/content/index';
import { POLL_INTERVAL_MS } from '../../src/content/discovery';
import { defaultSettings, type UserSettings } from '../../src/shared/settings';
import { defaultSiteRule } from '../../src/content/site_rules';
import { FakeEnv, FakeNode } from './fake_dom';

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe('controller srcObject identity', () => {
  it.each(['tainted', 'hdr', 'drm', 'error'] as const)(
    'resets source state and starts a fresh session after a %s stop and MediaStream swap', (reason) => {
      vi.useFakeTimers();
      class FakeMediaStream {}
      const first = new FakeMediaStream();
      const second = new FakeMediaStream();
      const probe = vi.fn();
      vi.stubGlobal('VideoFrame', class {
        readonly colorSpace = { transfer: 'bt709' };
        constructor() { probe(); }
        close(): void {}
      });
      const fx = new FakeEnv();
      const parent = new FakeNode();
      parent.connectedRoot = true;
      const video = Object.assign(new FakeNode(), {
        readyState: 4, mediaKeys: null, src: '', currentSrc: '', srcObject: first,
      });
      parent.appendChild(video);
      video.videoWidth = 640;
      video.videoHeight = 360;
      video.rect = { left: 0, top: 0, width: 1280, height: 720 };
      const doc = Object.assign(fx.doc, {
        documentElement: parent,
        querySelectorAll: (selector: string) => selector === 'video' ? [video] : [parent, video],
      });
      vi.stubGlobal('document', doc);
      vi.stubGlobal('window', {
        document: doc, location: { origin: 'https://example.com' }, devicePixelRatio: 1,
        getComputedStyle: fx.env().getComputedStyle,
        addEventListener: vi.fn(), removeEventListener: vi.fn(), setTimeout, clearTimeout, setInterval, clearInterval,
      });
      vi.stubGlobal('chrome', { runtime: { id: 'test-extension', sendMessage: async () => undefined } });
      const contexts: VideoSessionContext[] = [];
      const destroy = vi.fn();
      const create = vi.fn((context: VideoSessionContext): VideoSessionHandle => {
        contexts.push(context);
        return {
          attach: vi.fn(), reattach: vi.fn(), detach: vi.fn(), refreshGeometry: vi.fn(),
          isLayoutSupported: () => true, updateSettings: vi.fn(), sourceChanged: vi.fn(),
          destroy,
        };
      });
      const controller = new ContentController({
        settings: defaultSettings(), siteRule: defaultSiteRule(), hostname: 'example.com', isTopFrame: true,
        getUrl: () => 'https://example.com/player', send: async () => undefined,
        sessionFactory: { isGpuAvailable: () => true, create },
      });
      try {
        controller.start();
        expect(create).toHaveBeenCalledTimes(1);
        expect(probe).toHaveBeenCalledTimes(1);
        const context = contexts[0]!;
        if (reason === 'tainted') context.latches.latchTaint(video);
        else if (reason === 'hdr') context.latches.latchHdr(video);
        else if (reason === 'drm') video.dispatch('encrypted');
        else context.reportError('old source failed');
        context.requestEvaluation();
        vi.advanceTimersByTime(POLL_INTERVAL_MS);
        expect(destroy).toHaveBeenCalledTimes(1);
        expect(create).toHaveBeenCalledTimes(1);
        expect(controller.reports()[0]).toMatchObject(reason === 'error' ?
          { state: 'error', error: 'old source failed' } : { state: 'ineligible', reason });
        expect(probe).toHaveBeenCalledTimes(1);

        video.srcObject = second;
        vi.advanceTimersByTime(POLL_INTERVAL_MS);
        expect(create).toHaveBeenCalledTimes(2);
        expect(contexts[1]).not.toBe(context);
        expect(contexts[1]!.video.srcObject).toBe(second);
        expect(context.latches.isDrmLatched(video)).toBe(false);
        expect(context.latches.isTaintLatched(video)).toBe(false);
        expect(context.latches.isHdrLatched(video)).toBe(false);
        expect(probe).toHaveBeenCalledTimes(2);
        expect(controller.reports()[0]).toMatchObject({ state: 'eligible', reason: null, error: null, telemetry: null });
        vi.advanceTimersByTime(POLL_INTERVAL_MS);
        expect(create).toHaveBeenCalledTimes(2);
        expect(probe).toHaveBeenCalledTimes(2);
      } finally {
        controller.stop();
      }
    },
  );
});

describe('controller HUD disable contract', () => {
  it.each(['extension', 'frame site', 'top-level site', 'site rule', 'site before gate 7'] as const)(
    'removes every extension node when disabled by %s', (disabledBy) => {
      vi.useFakeTimers();
      const fx = new FakeEnv();
      const parent = new FakeNode();
      parent.connectedRoot = true;
      const video = Object.assign(new FakeNode(), { readyState: 1, mediaKeys: null, currentSrc: '' });
      parent.appendChild(video);
      video.videoWidth = 640;
      video.videoHeight = 360;
      video.rect = { left: 0, top: 0, width: 1280, height: 720 };
      const doc = Object.assign(fx.doc, {
        documentElement: parent,
        querySelectorAll: (selector: string) => selector === 'video' ? [video] : [parent, video],
      });
      vi.stubGlobal('document', doc);
      vi.stubGlobal('window', {
        document: doc, location: { origin: 'https://example.com' }, devicePixelRatio: 1,
        getComputedStyle: fx.env().getComputedStyle,
        addEventListener: vi.fn(), removeEventListener: vi.fn(), setTimeout, clearTimeout, setInterval, clearInterval,
      });
      vi.stubGlobal('chrome', { runtime: { id: 'test-extension', sendMessage: async () => undefined } });
      const settings = { ...defaultSettings(), hudEnabled: true };
      const disabled: UserSettings = {
        ...settings,
        enabled: disabledBy !== 'extension',
        siteOverrides: disabledBy === 'top-level site' ? { 'top.example': false } :
          disabledBy === 'site before gate 7' || disabledBy === 'frame site' ? { 'example.com': false } : {},
      };
      const siteRule = { ...defaultSiteRule(), enabled: disabledBy !== 'site rule' };
      const controller = new ContentController({
        settings, siteRule, hostname: 'example.com', topHostname: 'top.example', isTopFrame: false,
        getUrl: () => 'https://example.com/player', send: async () => undefined,
        sessionFactory: { isGpuAvailable: () => false, create: vi.fn() },
      });
      try {
        controller.start();
        if (disabledBy !== 'site rule') expect(parent.children).toHaveLength(2);
        if (disabledBy === 'site before gate 7') video.rect = { left: 0, top: 0, width: 640, height: 360 };
        controller.applySettings(disabled);
        expect(parent.children).toEqual([video]);
        vi.advanceTimersByTime(6000);
        expect(parent.children).toEqual([video]);
      } finally {
        controller.stop();
      }
    },
  );
});

describe('controller dynamic-range and Safari webkit fullscreen contracts', () => {
  it('reacts to live matchMedia (dynamic-range: high) changes, notifies active sessions, and unsubscribes on stop', () => {
    vi.useFakeTimers();
    const fx = new FakeEnv();
    const parent = new FakeNode();
    parent.connectedRoot = true;
    const video = Object.assign(new FakeNode(), { readyState: 4, mediaKeys: null, src: '', currentSrc: '' });
    parent.appendChild(video);
    video.videoWidth = 1920;
    video.videoHeight = 1080;
    video.rect = { left: 0, top: 0, width: 1920, height: 1080 };
    const doc = Object.assign(fx.doc, {
      documentElement: parent,
      querySelectorAll: (selector: string) => (selector === 'video' ? [video] : [parent, video]),
    });
    vi.stubGlobal('VideoFrame', class {
      readonly colorSpace = { transfer: 'bt709' };
      close(): void {}
    });

    const mqListeners = new Set<(e: MediaQueryListEvent) => void>();
    const mq = {
      matches: false,
      media: '(dynamic-range: high)',
      addEventListener: (_type: string, cb: (e: MediaQueryListEvent) => void) => mqListeners.add(cb),
      removeEventListener: (_type: string, cb: (e: MediaQueryListEvent) => void) => mqListeners.delete(cb),
    };
    vi.stubGlobal('document', doc);
    vi.stubGlobal('window', {
      document: doc,
      location: { origin: 'https://example.com' },
      devicePixelRatio: 1,
      getComputedStyle: fx.env().getComputedStyle,
      matchMedia: () => mq,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      setTimeout,
      clearTimeout,
      setInterval,
      clearInterval,
    });
    vi.stubGlobal('chrome', { runtime: { id: 'test-extension', sendMessage: async () => undefined } });

    const onHdrChange = vi.fn();
    const destroy = vi.fn();
    const contexts: VideoSessionContext[] = [];
    const create = vi.fn((context: VideoSessionContext): VideoSessionHandle => {
      contexts.push(context);
      return {
        attach: vi.fn(),
        reattach: vi.fn(),
        detach: vi.fn(),
        refreshGeometry: vi.fn(),
        isLayoutSupported: () => true,
        updateSettings: vi.fn(),
        onDisplayDynamicRangeChange: onHdrChange,
        sourceChanged: vi.fn(),
        destroy,
      };
    });

    const controller = new ContentController({
      settings: { ...defaultSettings(), vsrEnabled: false, trueHdrEnabled: true, vfgEnabled: false },
      siteRule: defaultSiteRule(),
      hostname: 'example.com',
      isTopFrame: true,
      getUrl: () => 'https://example.com/watch',
      send: async () => undefined,
      sessionFactory: { isGpuAvailable: () => true, create },
    });
    try {
      controller.start();
      expect(mqListeners.size).toBe(1);
      // Starts on SDR display: TrueHDR-only is ineligible with sdr-display
      expect(create).toHaveBeenCalledTimes(0);
      expect(controller.reports()[0]).toMatchObject({ state: 'ineligible', point: 6, reason: 'sdr-display' });

      // Window dragged onto XDR display -> dynamic-range: high becomes true
      mq.matches = true;
      for (const l of mqListeners) l({ matches: true } as MediaQueryListEvent);
      expect(create).toHaveBeenCalledTimes(1);
      expect(contexts[0]!.getEligibility().features.trueHdr).toBe(true);
      expect(controller.reports()[0]).toMatchObject({ state: 'eligible', reason: null });

      // Window dragged back onto SDR monitor -> active session notified and dropped cleanly
      mq.matches = false;
      for (const l of mqListeners) l({ matches: false } as MediaQueryListEvent);
      expect(onHdrChange).toHaveBeenCalledWith(false);
      expect(destroy).toHaveBeenCalledTimes(1);
      expect(controller.reports()[0]).toMatchObject({ state: 'ineligible', point: 6, reason: 'sdr-display' });
    } finally {
      controller.stop();
    }
    expect(mqListeners.size).toBe(0);
  });

  it('re-evaluates immediately on Safari webkitbeginfullscreen and webkitendfullscreen', () => {
    vi.useFakeTimers();
    const fx = new FakeEnv();
    const parent = new FakeNode();
    parent.connectedRoot = true;
    const video = Object.assign(new FakeNode(), {
      readyState: 4,
      mediaKeys: null,
      src: '',
      currentSrc: '',
      webkitDisplayingFullscreen: false,
    });
    parent.appendChild(video);
    video.videoWidth = 640;
    video.videoHeight = 360;
    video.rect = { left: 0, top: 0, width: 1280, height: 720 };
    const doc = Object.assign(fx.doc, {
      documentElement: parent,
      querySelectorAll: (selector: string) => (selector === 'video' ? [video] : [parent, video]),
    });
    vi.stubGlobal('VideoFrame', class {
      readonly colorSpace = { transfer: 'bt709' };
      close(): void {}
    });
    vi.stubGlobal('document', doc);
    vi.stubGlobal('window', {
      document: doc,
      location: { origin: 'https://example.com' },
      devicePixelRatio: 1,
      getComputedStyle: fx.env().getComputedStyle,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      setTimeout,
      clearTimeout,
      setInterval,
      clearInterval,
    });
    vi.stubGlobal('chrome', { runtime: { id: 'test-extension', sendMessage: async () => undefined } });

    const destroy = vi.fn();
    const create = vi.fn((): VideoSessionHandle => ({
      attach: vi.fn(),
      reattach: vi.fn(),
      detach: vi.fn(),
      refreshGeometry: vi.fn(),
      isLayoutSupported: () => true,
      updateSettings: vi.fn(),
      sourceChanged: vi.fn(),
      destroy,
    }));

    const controller = new ContentController({
      settings: defaultSettings(),
      siteRule: defaultSiteRule(),
      hostname: 'example.com',
      isTopFrame: true,
      getUrl: () => 'https://example.com/watch',
      send: async () => undefined,
      sessionFactory: { isGpuAvailable: () => true, create },
    });
    try {
      controller.start();
      expect(create).toHaveBeenCalledTimes(1);

      video.webkitDisplayingFullscreen = true;
      video.dispatch('webkitbeginfullscreen');
      vi.advanceTimersByTime(100);
      expect(destroy).toHaveBeenCalledTimes(1);
      expect(controller.reports()[0]).toMatchObject({ state: 'ineligible', point: 2, reason: 'native-fullscreen' });

      video.webkitDisplayingFullscreen = false;
      video.dispatch('webkitendfullscreen');
      vi.advanceTimersByTime(100);
      expect(create).toHaveBeenCalledTimes(2);
      expect(controller.reports()[0]).toMatchObject({ state: 'eligible', reason: null });
    } finally {
      controller.stop();
    }
    expect(video.listenerCount()).toBe(0);
  });

  it('reports ineligible instead of stuck error when disabled/hidden, and retries on per-site re-enable or fastFp16 toggle', () => {
    vi.useFakeTimers();
    const fx = new FakeEnv();
    const parent = new FakeNode();
    parent.connectedRoot = true;
    const video = Object.assign(new FakeNode(), { readyState: 2, mediaKeys: null, currentSrc: 'https://example.com/v.mp4' });
    parent.appendChild(video);
    video.videoWidth = 640;
    video.videoHeight = 360;
    video.rect = { left: 0, top: 0, width: 1280, height: 720 };
    const doc = Object.assign(fx.doc, {
      documentElement: parent,
      querySelectorAll: (selector: string) => (selector === 'video' ? [video] : [parent, video]),
    });
    vi.stubGlobal('document', doc);
    vi.stubGlobal('window', {
      document: doc,
      location: { origin: 'https://example.com', href: 'https://example.com/watch' },
      devicePixelRatio: 1,
      getComputedStyle: fx.env().getComputedStyle,
      addEventListener: () => undefined,
      removeEventListener: () => undefined,
      setTimeout,
      clearTimeout,
      setInterval,
      clearInterval,
    });
    vi.stubGlobal('chrome', { runtime: { id: 'test-extension', sendMessage: async () => undefined } });

    const contexts: VideoSessionContext[] = [];
    const create = vi.fn((ctx: VideoSessionContext): VideoSessionHandle => {
      contexts.push(ctx);
      return {
        attach: vi.fn(),
        reattach: vi.fn(),
        detach: vi.fn(),
        refreshGeometry: vi.fn(),
        isLayoutSupported: () => true,
        updateSettings: vi.fn(),
        sourceChanged: vi.fn(),
        destroy: vi.fn(),
      };
    });
    const controller = new ContentController({
      settings: defaultSettings(),
      siteRule: defaultSiteRule(),
      hostname: 'example.com',
      isTopFrame: true,
      getUrl: () => 'https://example.com/watch',
      send: async () => undefined,
      sessionFactory: { isGpuAvailable: () => true, create },
    });
    try {
      controller.start();
      expect(create).toHaveBeenCalledTimes(1);
      contexts[0]!.reportError('gpu init failed');
      expect(controller.reports()[0]).toMatchObject({ state: 'error', error: 'gpu init failed' });

      // Disabling the site reports ineligible (not stuck red error)
      controller.applySettings({ ...defaultSettings(), siteOverrides: { 'example.com': false } });
      expect(controller.reports()[0]).toMatchObject({ state: 'ineligible', reason: 'site-disabled' });

      // Re-enabling the site clears the error and retries session creation
      controller.applySettings({ ...defaultSettings(), siteOverrides: { 'example.com': true } });
      expect(create).toHaveBeenCalledTimes(2);
      expect(controller.reports()[0]).toMatchObject({ state: 'eligible', error: null });

      // Failing again and toggling fastFp16 also retries
      contexts[1]!.reportError('fp16 validation error');
      expect(controller.reports()[0]).toMatchObject({ state: 'error' });
      controller.applySettings({ ...defaultSettings(), siteOverrides: { 'example.com': true }, fastFp16: true });
      expect(create).toHaveBeenCalledTimes(3);
      expect(controller.reports()[0]).toMatchObject({ state: 'eligible', error: null });
    } finally {
      controller.stop();
    }
  });
});
