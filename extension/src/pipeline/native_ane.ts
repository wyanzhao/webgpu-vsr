import {
  CODED_SEGMENT,
  CODED_STRIDE,
  compactLayout,
  HOST_PROTOCOL,
  inputParts,
  type AneNetwork,
  type AneNetworkFactory,
  type CompactLayout,
  type CompactPart,
  type CompactRequest,
} from './ane_backend';
import type { WeightBundle } from '../weights/types';
import type { Size } from './geometry';

interface Endpoint {
  ticket: string;
  version?: number;
  /** Width, height and prediction time of each requested network, null if it is not installed. */
  parts: ([number, number, number] | null)[];
}

interface Pending {
  resolve: (data: ArrayBufferView) => void;
  reject: (err: Error) => void;
  timer: ReturnType<typeof setTimeout>;
  target: Uint8Array;
  /** Coded messages of the VSR output that are still to come. */
  coded: number;
  /** Byte ranges of the target that come after them, in the order the host sends them. */
  rest: [start: number, end: number][];
}

/**
 * Messages of at most this size. A part then crosses the socket, the relay frame and the copy into
 * GPU memory while the next one is still on its way.
 */
const OUTPUT_CHUNK_BYTES = 512 * 1024;
const INPUT_CHUNK_BYTES = 256 * 1024;

/** A frame message starts with this many bytes. Byte i is 1 if the frame uses part i. */
const HEADER_BYTES = 256;
/** The largest source that has an FP16 network of High, as HIGH_FP16_LIMIT in export_host.py. */
const HIGH_FP16_PIXELS = 1280 * 736;

function layoutOf(request: CompactRequest, names: readonly ('vsr' | 'flow' | 'deband')[], parts: Endpoint['parts']): CompactLayout {
  const sizes: Record<string, Size | null> = {};
  const ms = { vsr: 0, flow: 0, deband: 0 };
  names.forEach((name, i) => {
    const part = parts?.[i];
    if (!part) return;
    const [width, height, time] = part;
    const wanted = name === 'vsr' ? request.source : request[name]!;
    // Only a VSR network may be larger than what was asked for.
    const fits = name === 'vsr' ? width >= wanted.width && height >= wanted.height && width % 32 === 0 && height % 32 === 0
      : width === wanted.width && height === wanted.height;
    if (!fits) throw Error('Bad Core ML endpoint');
    sizes[name] = { width, height };
    ms[name] = time;
  });
  if (!sizes.vsr) throw Error('Bad Core ML endpoint');
  return compactLayout(sizes.vsr, sizes.flow ?? null, sizes.deband ?? null, ms);
}

// Chrome's native messaging channel carries only the short-lived capability.
// Each socket holds at most one outstanding frame. No site or media URL is sent.
export async function connectCoreML(bundle: WeightBundle, request: CompactRequest): Promise<AneNetwork> {
  const names = (['vsr', 'flow', 'deband'] as const).filter((name) => name === 'vsr' || request[name]);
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
      const timer = setTimeout(() => reject(Error('Core ML startup timeout')), 20000);
      port.onDisconnect.addListener(() => {
        void chrome.runtime.lastError;
        clearTimeout(timer);
        reject(Error('Core ML host not installed'));
        destroy();
      });
      port.onMessage.addListener(msg => {
        clearTimeout(timer);
        if (typeof msg.ticket !== 'string') {
          // A host without these networks, or one from before they existed.
          const missing = request.precision === 'fp16' && /^(model not installed|bad configuration)$/.test(msg.error);
          const { width, height } = request.source;
          reject(Error(!missing ? msg.error || 'Bad Core ML endpoint'
            : bundle.model === 'high' && width * height > HIGH_FP16_PIXELS ? 'High with FP16 weights takes sources up to 720p, choose INT8 or Medium'
              : 'FP16 networks not installed, rebuild the host and its networks'));
        } else if (msg.version !== HOST_PROTOCOL) {
          reject(Error('Core ML host is out of date, rebuild it'));
        } else resolve(msg);
      });
      const part = (model: string, { width, height, digest }: CompactPart) => ({ model, width, height, digest });
      port.postMessage({
        version: HOST_PROTOCOL,
        chunk: OUTPUT_CHUNK_BYTES,
        parts: names.map((name) => name === 'vsr'
          ? part(bundle.model + (request.precision === 'fp16' ? '-fp16' : ''), { ...request.source, digest: bundle.manifest.bundle_sha256 })
          : part(name, request[name]!)),
      });
    });
    const layout = layoutOf(request, names, endpoint.parts);
    const outputBytes = layout.reply.bytes;
    const segments = Math.ceil(layout.output.flow / CODED_SEGMENT);
    await new Promise<void>((resolve, reject) => {
      const timer = setTimeout(() => reject(Error('Core ML relay timeout')), 5000);
      channel.onmessage = ({data: message}) => {
        clearTimeout(timer);
        if (message === 'ready') { resolve(); return; }
        const job = pending[message?.slot];
        const segment = job ? segments - job.coded : 0;
        const coded = segment < segments;
        const range = coded ? [segment * CODED_STRIDE, (segment + 1) * CODED_STRIDE] as [number, number] : job?.rest[0];
        // A message never spans two outputs. Any division of an output that is not coded is accepted.
        const data: unknown = message?.data;
        if (!job || !range || !(data instanceof ArrayBuffer) || data.byteLength === 0 || range[0] + data.byteLength > range[1]) {
          reject(Error('Core ML relay failed'));
          destroy();
          return;
        }
        // Destroying the GPU buffer detaches its mapped range. The rest of the output still has
        // to be received before the slot can take another frame.
        if (job.target.byteLength === outputBytes) job.target.set(new Uint8Array(data), range[0]);
        if (coded) job.coded--;
        else {
          range[0] += data.byteLength;
          if (range[0] < range[1]) return;
          job.rest.shift();
        }
        if (job.coded || job.rest.length) return;
        clearTimeout(job.timer);
        pending[message.slot] = undefined;
        if (job.target.byteLength === outputBytes) job.resolve(job.target);
        else job.reject(Error('Core ML output buffer was released'));
      };
      frame.src = chrome.runtime.getURL('relay.html');
      frame.addEventListener('load', () => {
        if (!closed) frame.contentWindow?.postMessage(endpoint.ticket, 'chrome-extension://' + chrome.runtime.id, [port2]);
      }, { once: true });
      document.documentElement.appendChild(frame);
    });
    return {
      native: true, compact: layout, outputKind: 'compact', inputChannels: 6, outputChannels: 24,
      level0: { width: layout.vsr.width / 2, height: layout.vsr.height / 2 }, maxConcurrency: 3, synchronousWrite: true,
      run(input, slot = 0, outputTarget, use) {
        if (closed || pending[slot] || !Number.isInteger(slot) || slot < 0 || slot > 2 ||
            (use?.flow && !layout.flow) || (use?.deband && !layout.deband) ||
            input.byteLength !== inputParts(layout, use).reduce((sum, [start, end]) => sum + end - start, 0)) {
          return Promise.reject(Error('Invalid Core ML request'));
        }
        if (outputTarget && outputTarget.byteLength !== outputBytes) return Promise.reject(Error('Invalid Core ML output'));
        const target = outputTarget instanceof Uint8Array ? outputTarget
          : outputTarget ? new Uint8Array(outputTarget.buffer, outputTarget.byteOffset, outputTarget.byteLength)
          : new Uint8Array(outputBytes);
        const { reply } = layout;
        const rest: Pending['rest'] = [];
        if (use?.flow) rest.push([reply.flow, reply.deband]);
        if (use?.deband) rest.push([reply.deband, reply.bytes]);
        return new Promise<ArrayBufferView>((resolve, reject) => {
          const timer = setTimeout(destroy, 5000);
          pending[slot] = { resolve: () => resolve(outputTarget ?? target), reject, timer, target, coded: segments, rest };
          try {
            // GPU mapped ranges are non-transferable. Snapshot before the caller unmaps.
            const source = input instanceof ArrayBuffer ? new Uint8Array(input)
              : new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
            for (let at = -HEADER_BYTES; at < source.length;) {
              const end = Math.min(at + INPUT_CHUNK_BYTES, source.length);
              const bytes = new Uint8Array(end - at);
              if (at < 0) names.forEach((name, i) => { bytes[i] = name === 'vsr' || use?.[name] ? 1 : 0; });
              bytes.set(source.subarray(Math.max(at, 0), end), Math.max(-at, 0));
              channel.postMessage({slot, input: bytes.buffer}, [bytes.buffer]);
              at = end;
            }
          } catch { destroy(); }
        });
      },
      destroy,
    };
  } catch (error) {
    destroy();
    throw error;
  }
}

export function withNativeAne(webnn: AneNetworkFactory | null): AneNetworkFactory | null {
  if (typeof chrome === 'undefined' || !chrome.runtime?.connect ||
      !chrome.runtime.getManifest?.().permissions?.includes('nativeMessaging')) return webnn;
  const factory: AneNetworkFactory = async (bundle, size, depth, compact) => {
    if (compact) {
      try { return await connectCoreML(bundle, compact); }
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
