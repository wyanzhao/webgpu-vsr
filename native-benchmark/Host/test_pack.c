// Round trip of the block code in pack.h. `make host-test` runs it with sanitizers.
#include "pack.h"
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    enum { SEGMENT = 1 << 19 };
    uint32_t seed = 1;
    for (int round = 0; round < 40; round++) {
        // Segments of one group up to a whole message, in buffers of exactly the size that is promised.
        const long n = round < 10 ? 512 * (round + 1) : round < 30 ? 512 * (1 + round * 37 % 1023) : SEGMENT;
        int8_t *in = malloc(n), *out = malloc(n);
        uint8_t *coded = malloc(pack_bound(n));
        for (long i = 0; i < n; i++) {
            seed = seed * 1664525 + 1013904223;
            // Blocks of every width from 0 to 8 bits, of constant extremes, or only of the widest values.
            const int w = round == 39 ? 8 : (i / 32 * 7 + i / 16384 + round) % 12;
            in[i] = w == 0 ? 0 : w <= 8 ? (int8_t)((int32_t)seed >> (32 - w)) : w == 9 ? -128 : w == 10 ? 127 : -1;
        }
        const long size = pack_segment(in, n, coded);
        if (size > pack_bound(n) || size % 4) { printf("size %ld of %ld\n", size, n); return 1; }
        // The decoder may only read what is sent.
        uint8_t *sent = malloc(size);
        memcpy(sent, coded, size);
        unpack_segment(sent, n, out);
        if (memcmp(in, out, n)) { printf("round %d differs\n", round); return 1; }
        free(in); free(out); free(coded); free(sent);
    }
    puts("block code ok");
    return 0;
}
