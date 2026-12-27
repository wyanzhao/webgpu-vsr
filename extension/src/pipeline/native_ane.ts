import type { AneNetwork, AneNetworkFactory } from './ane_backend';
import { MODEL_CHANNELS } from '../weights/types';

interface Endpoint { ticket: string }
type Pending = { resolve: (data: ArrayBuffer) => void; reject: (err: Error) => void; timer: ReturnType<typeof setTimeout> };

// Chrome's native messaging channel carries only the short-lived capability.
// Each socket holds at most one outstanding frame. No site or media URL is sent.
export const connectCoreML: AneNetworkFactory = async (bundle, level0) => {
  const { width, height } = level0;
  const model = bundle.model;
  const channels = MODEL_CHANNELS[model][0];
  const port = chrome.runtime.connect({ name: 'vsr-coreml' });
  const frame = document.createElement('iframe');
  frame.style.cssText = 'display:none!important';
  frame.setAttribute('aria-hidden', 'true');
  frame.tabIndex = -1;
  const { port1: channel, port2 } = new MessageChannel();
  const pending: (Pending | undefined)[] = [];
  let closed = false;
  const destroy = () => {
    if (closed) return;
    closed = true;
    for (const job of pending) {
      if (job) {
        clearTimeout(job.timer);
        job.reject(Error('Core ML disconnected'));
      }
    }
    frame.remove();
    channel.close();
    port2.close();
    port.disconnect();
  };
  try {
    const endpoint = await new Promise<Endpoint>((resolve, reject) => {
      const timer = setTimeout(() => reject(Error('Core ML startup timeout')), 10000);
      port.onDisconnect.addListener(() => {
        void chrome.runtime.lastError;
        clearTimeout(timer);
        reject(Error('Core ML host not installed'));
        destroy();
      });
      port.onMessage.addListener(msg => {
        clearTimeout(timer);
        if (typeof msg.ticket !== 'string') {
          reject(Error(msg.error || 'Bad Core ML endpoint'));
        } else resolve(msg);
      });
      port.postMessage({ model, width, height, digest: bundle.manifest.bundle_sha256 });
    });
    await new Promise<void>((resolve, reject) => {
      const timer = setTimeout(() => reject(Error('Core ML relay timeout')), 5000);
      channel.onmessage = ({data: message}) => {
        clearTimeout(timer);
        if (message === 'ready') { resolve(); return; }
        const job = pending[message?.slot];
        if (!job || !(message.data instanceof ArrayBuffer) || message.data.byteLength !== width * height * channels * 2) {
          reject(Error('Core ML relay failed'));
          destroy();
          return;
        }
        clearTimeout(job.timer);
        pending[message.slot] = undefined;
        job.resolve(message.data);
      };
      frame.src = chrome.runtime.getURL('relay.html');
      frame.addEventListener('load', () => {
        if (!closed) frame.contentWindow?.postMessage(endpoint.ticket, 'chrome-extension://' + chrome.runtime.id, [port2]);
      }, { once: true });
      document.documentElement.appendChild(frame);
    });
    const net: AneNetwork = {
      native: true, level0, outputChannels: channels, maxConcurrency: 3, synchronousWrite: true,
      run(input, slot = 0) {
        if (closed || pending[slot] || !Number.isInteger(slot) || slot < 0 || slot > 2 || input.byteLength !== width * height * 24) {
          return Promise.reject(Error('Invalid Core ML request'));
        }
        return new Promise<ArrayBuffer>((resolve, reject) => {
          pending[slot] = { resolve, reject, timer: setTimeout(destroy, 5000) };
          try {
            // GPU mapped ranges are non-transferable. Snapshot before the caller unmaps.
            const bytes = input instanceof ArrayBuffer ? input.slice(0)
              : new Uint8Array(input.buffer, input.byteOffset, input.byteLength).slice().buffer;
            channel.postMessage({slot, input: bytes}, [bytes]);
          } catch { destroy(); }
        });
      },
      destroy,
    };
    return net;
  } catch (error) {
    destroy();
    throw error;
  }
};

export function withNativeAne(webnn: AneNetworkFactory | null): AneNetworkFactory | null {
  if (typeof chrome === 'undefined' || !chrome.runtime?.connect ||
      !chrome.runtime.getManifest?.().permissions?.includes('nativeMessaging')) return webnn;
  const factory: AneNetworkFactory = async (bundle, size, depth) => {
    if (bundle.model !== 'high') {
      try { return await connectCoreML(bundle, size); }
      catch (e) {
        if (!webnn) throw e;
        console.warn('[webgpu-vsr] Core ML host unavailable, using WebNN NPU:', (e as Error).message);
      }
    }
    if (!webnn) throw Error('No matching native model or WebNN NPU');
    return webnn(bundle, size, depth);
  };
  return Object.assign(factory, {nativeCapable: true});
}
