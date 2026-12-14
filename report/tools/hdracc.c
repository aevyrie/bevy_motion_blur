// usage: hdracc <sum.acc> <frame.hdr16>: adds a raw MB_HDR dump into a running sum.
// sum.acc: u32 width, u32 height, u32 count, then RGB f32 sums.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
    if (argc != 3) return 2;
    FILE *f = fopen(argv[2], "rb"); uint32_t wh[2];
    if (!f || fread(wh, 4, 2, f) != 2) { fprintf(stderr, "bad %s\n", argv[2]); return 1; }
    size_t np = (size_t)wh[0] * wh[1];
    _Float16 *raw = malloc(np * 8);
    if (fread(raw, 8, np, f) != np) { fprintf(stderr, "short %s\n", argv[2]); return 1; }
    fclose(f);
    uint32_t hdr[3] = {wh[0], wh[1], 0};
    float *sum = calloc(np * 3, 4);
    FILE *a = fopen(argv[1], "rb");
    if (a) {
        if (fread(hdr, 4, 3, a) != 3 || hdr[0] != wh[0] || hdr[1] != wh[1] || fread(sum, 4, np * 3, a) != np * 3) {
            fprintf(stderr, "bad acc\n"); return 1;
        }
        fclose(a);
    }
    for (size_t i = 0; i < np; i++)
        for (int c = 0; c < 3; c++) { float v = (float)raw[i * 4 + c]; if (v > 0 && v < 65504) sum[i * 3 + c] += v; }
    hdr[2]++;
    a = fopen(argv[1], "wb"); fwrite(hdr, 4, 3, a); fwrite(sum, 4, np * 3, a); fclose(a);
    return 0;
}
