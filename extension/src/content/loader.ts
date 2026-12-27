/**
 * Lightweight content script entry for Chrome (runs in every frame, document_idle).
 *
 * Most frames never contain a <video>, so only this detector is injected statically. It runs the
 * same {@link VideoDiscovery} as the full content script (mutations, polling, open shadow roots)
 * and, at the first video, asks the service worker to inject content.js into this document, then
 * stops. Until then the top frame reports an empty video list, which is how the popup tells a page
 * without videos from one the extension cannot run on.
 *
 * Only types may be imported from shared/messages: its validators would multiply the bundle size.
 */

import { LOG_PREFIX, hasExtensionContext, isBenignMessagingError } from '../shared/env';
import type { LoadContentScriptMessage, TelemetryUpdateMessage } from '../shared/messages';
import { VideoDiscovery, type DiscoveryEnvironment } from './discovery';

export interface LoaderOptions {
  isTopFrame: boolean;
  send: (message: LoadContentScriptMessage | TelemetryUpdateMessage) => Promise<unknown>;
  getLocation: () => { hostname: string; href: string };
  isContextAlive?: () => boolean;
  env?: DiscoveryEnvironment;
}

export class ContentLoader {
  private readonly discovery: VideoDiscovery;
  private readonly isContextAlive: () => boolean;
  private loading = false;
  private reportedUrl: string | null = null;

  constructor(private readonly options: LoaderOptions) {
    this.isContextAlive = options.isContextAlive ?? hasExtensionContext;
    // Site exclusions are left to the content script, which owns the site rules.
    this.discovery = new VideoDiscovery({ rule: { ignoreSelectors: [], spaEvents: [] }, env: options.env });
    // Every scan, not only `attached`: a failed request is retried at the next one.
    this.discovery.on('scan', () => this.onScan());
  }

  get isRunning(): boolean {
    return this.discovery.isRunning;
  }

  start(): void {
    this.discovery.start();
  }

  stop(): void {
    this.discovery.stop();
  }

  /** The service worker drops a tab's reports on navigation, including one back into the bfcache. */
  resendReport(): void {
    this.reportedUrl = null;
    if (this.isRunning) this.onScan();
  }

  private onScan(): void {
    if (!this.isContextAlive()) {
      this.stop();
      return;
    }
    if (this.discovery.attachedVideos().length > 0) void this.load();
    else if (this.options.isTopFrame) void this.reportEmpty();
  }

  private async load(): Promise<void> {
    if (this.loading) return;
    this.loading = true;
    try {
      const response = (await this.options.send({ type: 'LOAD_CONTENT_SCRIPT' })) as { type?: string; error?: string } | undefined;
      if (response?.type !== 'ACK') throw new Error(response?.error ?? 'no response');
      this.stop();
    } catch (err) {
      // An invalidated context can keep its runtime ID, which isContextAlive() cannot see.
      if (String(err).includes('Extension context invalidated')) this.stop();
      else if (!isBenignMessagingError(err)) console.warn(`${LOG_PREFIX} content script load failed`, err);
    } finally {
      this.loading = false;
    }
  }

  private async reportEmpty(): Promise<void> {
    const { hostname, href } = this.options.getLocation();
    const url = href.slice(0, 2048);
    if (this.loading || url === this.reportedUrl) return;
    this.reportedUrl = url;
    try {
      await this.options.send({ type: 'TELEMETRY_UPDATE', host: hostname, url, videos: [] });
    } catch (err) {
      this.reportedUrl = null;
      if (!isBenignMessagingError(err)) console.warn(`${LOG_PREFIX} telemetry delivery failed`, err);
    }
  }
}

if (typeof window !== 'undefined' && typeof document !== 'undefined' && hasExtensionContext()) {
  const loader = new ContentLoader({
    isTopFrame: window.top === window,
    send: (message) => chrome.runtime.sendMessage(message),
    getLocation: () => location,
  });
  window.addEventListener('pageshow', (event) => {
    if (event.persisted) loader.resendReport();
  });
  loader.start();
}
