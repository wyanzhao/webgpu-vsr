/** Encoder of the block code in native-benchmark/Host/pack.h, written for clarity. */
import { CODED_SEGMENT, CODED_STRIDE, type CompactLayout, type CompactUse } from '../../src/pipeline/ane_backend';

/** One coded message for a segment of the VSR output. */
export function encodeSegment(values: Int8Array): Uint8Array {
  const groups = values.length / 512;
  const words = new Uint32Array((CODED_STRIDE / 4) | 0);
  let end = 3 * groups;
  for (let g = 0; g < groups; g++) {
    words[3 * g] = end - 3 * groups;
    for (let b = 0; b < 16; b++) {
      const block = values.subarray(512 * g + 32 * b, 512 * g + 32 * b + 32);
      let w = 0;
      while (block.some((v) => (w ? v < -(2 ** (w - 1)) || v >= 2 ** (w - 1) : v !== 0))) w++;
      words[3 * g + 1 + (b >> 3)]! |= w << (4 * (b & 7));
      let shift = 0;
      for (const bits of w === 8 ? [8] : [4, 2, 1].filter((n) => w & n)) {
        // A word holds 8 / bits words of four values, interleaved.
        block.forEach((v, i) => {
          const field = ((v + (1 << (w - 1))) >> shift) & (2 ** bits - 1);
          const word = i >> 2;
          words[end + Math.floor((word * bits) / 8)]! |= field << (8 * (i & 3) + ((word * bits) % 8));
        });
        shift += bits;
        end += bits;
      }
    }
  }
  return new Uint8Array(words.buffer, 0, 4 * end);
}

/** Messages of the VSR output of a frame. */
export function encodeResidual(values: Int8Array): Uint8Array[] {
  const messages = [];
  for (let at = 0; at < values.length; at += CODED_SEGMENT) messages.push(encodeSegment(values.subarray(at, at + CODED_SEGMENT)));
  return messages;
}

/** The reply buffer for outputs laid out as {@link CompactLayout.output}. */
export function encodeReply({ output, reply }: CompactLayout, tensors: Int8Array, use: CompactUse = { flow: true, deband: true }): Uint8Array {
  const out = new Uint8Array(reply.bytes);
  encodeResidual(tensors.subarray(0, output.flow)).forEach((message, i) => out.set(message, i * CODED_STRIDE));
  const parts = [[use.flow, output.flow, output.deband], [use.deband, output.deband, output.bytes]] as const;
  for (const [used, start, end] of parts) {
    // The host sends nothing for a network that did not run, so its place keeps some other bytes.
    out.subarray(reply.flow + start - output.flow, reply.flow + end - output.flow).fill(0x55);
    if (used) out.set(new Uint8Array(tensors.buffer, tensors.byteOffset + start, end - start), reply.flow + start - output.flow);
  }
  return out;
}
