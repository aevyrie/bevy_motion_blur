// HDR ground truth error for motion blur.
//
// usage: hdrerr <sharp.hdr16> <test.hdr16> <preview.bmp|-> <sub0.hdr16> ...
//
// Inputs are raw dumps from the eval's MB_HDR mode: u32 width, u32 height, then RGBA f16 rows of
// linear scene color with no tonemapping. Ground truth is the plain average of the sub-frames, as
// a camera integrates light over the shutter. Truth and test are then put through the same fixed
// display transform (Bevy's ACES Fitted, sRGB encode, 0-255) and compared there.
// Mask: pixels where truth or test differs from the sharp frame by more than 8/255 after the
// transform, which leaves out the frame-to-frame render noise of static pixels.
// Preview (optional): top half truth, bottom half test, both through the display transform,
// cropped to rows given by env PREVIEW_Y0/PREVIEW_H (default whole image, truth only).
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint32_t w, h; float *rgb; } Img;

static Img load(const char *path) {
    Img img = {0};
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    uint32_t wh[2];
    if (fread(wh, 4, 2, f) != 2) { fprintf(stderr, "bad header %s\n", path); exit(1); }
    img.w = wh[0]; img.h = wh[1];
    size_t np = (size_t)img.w * img.h;
    _Float16 *raw = malloc(np * 4 * sizeof(_Float16));
    if (fread(raw, sizeof(_Float16) * 4, np, f) != np) { fprintf(stderr, "short read %s\n", path); exit(1); }
    fclose(f);
    img.rgb = malloc(np * 3 * sizeof(float));
    for (size_t i = 0; i < np; i++)
        for (int c = 0; c < 3; c++) {
            float v = (float)raw[i * 4 + c];
            img.rgb[i * 3 + c] = isfinite(v) && v > 0 ? v : 0;
        }
    free(raw);
    return img;
}

// Bevy's ACES Fitted (Stephen Hill's fit), which the clips are rendered with, then sRGB.
static void display(const float in[3], float out[3]) {
    static const float m_in[3][3] = {{0.59719f, 0.35458f, 0.04823f}, {0.07600f, 0.90834f, 0.01566f}, {0.02840f, 0.13383f, 0.83777f}};
    static const float m_out[3][3] = {{1.60475f, -0.53108f, -0.07367f}, {-0.10208f, 1.10813f, -0.00605f}, {-0.00327f, -0.07276f, 1.07602f}};
    float c[3];
    for (int r = 0; r < 3; r++) {
        float v = m_in[r][0] * in[0] + m_in[r][1] * in[1] + m_in[r][2] * in[2];
        c[r] = (v * (v + 0.0245786f) - 0.000090537f) / (v * (0.983729f * v + 0.4329510f) + 0.238081f);
    }
    for (int r = 0; r < 3; r++) {
        float v = m_out[r][0] * c[0] + m_out[r][1] * c[1] + m_out[r][2] * c[2];
        v = v < 0 ? 0 : v > 1 ? 1 : v;
        out[r] = 255.0f * (v <= 0.0031308f ? 12.92f * v : 1.055f * powf(v, 1.0f / 2.4f) - 0.055f);
    }
}

static void write_bmp(const char *path, int w, int h, const uint8_t *rgb) {
    FILE *f = fopen(path, "wb");
    int stride = (w * 3 + 3) & ~3; uint32_t size = 54 + stride * h, v32;
    uint8_t hdr[54] = {'B', 'M'}; uint16_t v16;
    memcpy(hdr + 2, &size, 4); v32 = 54; memcpy(hdr + 10, &v32, 4);
    v32 = 40; memcpy(hdr + 14, &v32, 4); memcpy(hdr + 18, &w, 4); memcpy(hdr + 22, &h, 4);
    v16 = 1; memcpy(hdr + 26, &v16, 2); v16 = 24; memcpy(hdr + 28, &v16, 2);
    fwrite(hdr, 1, 54, f);
    uint8_t *line = calloc(stride, 1);
    for (int y = h - 1; y >= 0; y--) {
        for (int x = 0; x < w; x++) {
            const uint8_t *p = rgb + ((size_t)y * w + x) * 3;
            line[x * 3] = p[2]; line[x * 3 + 1] = p[1]; line[x * 3 + 2] = p[0];
        }
        fwrite(line, 1, stride, f);
    }
    fclose(f); free(line);
}

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: hdrerr sharp test preview|- sub...\n"); return 2; }
    Img sharp = load(argv[1]), test = load(argv[2]);
    uint32_t w = sharp.w, h = sharp.h; int nsub = argc - 4;
    size_t np = (size_t)w * h;
    float *acc = calloc(np * 3, sizeof(float));
    // A single .acc argument is a running sum from hdracc instead of individual sub-frames.
    const char *first = argv[4]; size_t fl = strlen(first);
    if (nsub == 1 && fl > 4 && strcmp(first + fl - 4, ".acc") == 0) {
        FILE *f = fopen(first, "rb"); uint32_t hd[3];
        if (!f || fread(hd, 4, 3, f) != 3 || hd[0] != w || hd[1] != h || fread(acc, 4, np * 3, f) != np * 3) {
            fprintf(stderr, "bad acc %s\n", first); return 1;
        }
        fclose(f); nsub = (int)hd[2];
    } else for (int k = 0; k < nsub; k++) {
        Img s = load(argv[4 + k]);
        if (s.w != w || s.h != h) { fprintf(stderr, "size mismatch %s\n", argv[4 + k]); return 1; }
        for (size_t i = 0; i < np * 3; i++) acc[i] += s.rgb[i];
        free(s.rgb);
    }
    double se = 0, ae = 0, se_sharp = 0; size_t count = 0;
    uint8_t *truth8 = malloc(np * 3), *test8 = malloc(np * 3);
    for (size_t i = 0; i < np; i++) {
        float d_gt = 0, d_test = 0, e2 = 0, e1 = 0, s2 = 0;
        float acc_px[3] = {acc[i * 3] / nsub, acc[i * 3 + 1] / nsub, acc[i * 3 + 2] / nsub};
        float tv[3], shv[3], tev[3];
        display(acc_px, tv); display(sharp.rgb + i * 3, shv); display(test.rgb + i * 3, tev);
        for (int c = 0; c < 3; c++) {
            float t = tv[c], sh = shv[c], te = tev[c];
            truth8[i * 3 + c] = (uint8_t)(t + 0.5f); test8[i * 3 + c] = (uint8_t)(te + 0.5f);
            d_gt = fmaxf(d_gt, fabsf(t - sh)); d_test = fmaxf(d_test, fabsf(te - sh));
            e2 += (te - t) * (te - t); e1 += fabsf(te - t); s2 += (sh - t) * (sh - t);
        }
        int in_region = 1;
        if (getenv("REGION")) { // x0,y0,x1,y1: score only this rectangle
            int x0, y0, x1, y1; sscanf(getenv("REGION"), "%d,%d,%d,%d", &x0, &y0, &x1, &y1);
            int x = (int)(i % w), y = (int)(i / w);
            in_region = x >= x0 && x < x1 && y >= y0 && y < y1;
        }
        if (in_region && (d_gt > 8.0f || d_test > 8.0f)) { se += e2 / 3.0; ae += e1 / 3.0; se_sharp += s2 / 3.0; count++; }
    }
    printf("rmse=%.3f mae=%.3f mask=%zu noblur_rmse=%.3f\n",
           count ? sqrt(se / count) : 0.0, count ? ae / count : 0.0, count,
           count ? sqrt(se_sharp / count) : 0.0);
    if (strcmp(argv[3], "-") != 0) {
        const char *y0s = getenv("PREVIEW_Y0"), *hs = getenv("PREVIEW_H");
        if (getenv("HEAT")) { // error map: |test - truth| per channel, x3, over the whole frame
            for (size_t i = 0; i < np * 3; i++) {
                int d = abs((int)test8[i] - (int)truth8[i]) * 3;
                test8[i] = d > 255 ? 255 : d;
            }
            write_bmp(argv[3], w, h, test8);
        } else if (y0s && hs) {
            int y0 = atoi(y0s), ph = atoi(hs);
            uint8_t *both = malloc((size_t)w * ph * 2 * 3);
            memcpy(both, truth8 + (size_t)y0 * w * 3, (size_t)w * ph * 3);
            memcpy(both + (size_t)w * ph * 3, test8 + (size_t)y0 * w * 3, (size_t)w * ph * 3);
            write_bmp(argv[3], w, ph * 2, both);
        } else {
            write_bmp(argv[3], w, h, truth8);
        }
    }
    return 0;
}
