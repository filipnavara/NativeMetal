// SPDX-License-Identifier: BSD-2-Clause-Patent
// Formats 552 to 555 (w40a and w30r, 10 bits per color with room below 0 and above 1). The memory of a surface holds Apple's bits, a pass and a shader
// get half floats, and shaders of the driver go between the two. The test plays the GPU: it runs the command stream on the memory of the driver. It
// knows the four shaders by their address and does what they do; a clear, a draw and a copy change the memory they name. Half floats of an earlier
// command buffer are thrown away, so nothing may depend on them. It also follows the caches: who wrote a line last, and whether the next reader
// can see it. Two devices with a surface each looked up by its ID stand for an app and the render server.
// The shaders themselves were compared with Apple's driver on a Mac; see NMV2Xr10.h.
// Argument "off": the formats must not exist.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
extern "C" void nm_v2_host_test_set_gpu(void (*gpu)(const uint32_t *words, uint32_t count));
extern "C" void nm_v2_host_test_set_transient(void (*note)(uint64_t va, void *cpu, uint64_t bytes));
extern "C" uint64_t nm_v2_host_test_memory(id<MTLResource> r, void **cpu, uint64_t *bytes);
extern "C" id<MTLFunction> nm_v2_host_test_make_reflected_fn(id<MTLDevice> device, const char *name, NSUInteger fnType, const uint64_t slotMask[4],
                                                             uint32_t maxSlot, BOOL fsUsesDescSet1);
extern "C" void nm_v2_host_test_set_shader(id<MTLFunction> fn, const uint8_t sourceHash[32], uint32_t reflFlags, uint32_t fetches, uint64_t textures);
extern "C" uint32_t nm_v2_host_test_color0(id<MTLRenderPipelineState> pso);
extern "C" void nm_v2_host_test_set_written_textures(id<MTLFunction> fn, uint64_t textures);
extern "C" NSArray<id<MTLComputePipelineState>> *nm_v2_host_test_xr_pipelines;

static int sFailed;
static std::string sWrong;  // the first thing the GPU could not do
static void wrong(const std::string &w) { if (sWrong.empty()) sWrong = w; }
static void check(const std::string &what, bool ok, const std::string &more = "") {
    ok = ok && sWrong.empty();
    printf("%s: %s%s%s\n", ok ? "PASS" : "FAIL", what.c_str(), ok ? "" : ": ", ok ? "" : (more + " " + sWrong).c_str());
    sFailed += !ok;
    sWrong.clear();
}

// What the bits mean.
static uint32_t half(float f) {
    uint32_t b;
    memcpy(&b, &f, 4);
    const uint32_t s = b >> 16 & 0x8000;
    const int e = (int)(b >> 23 & 255) - 112;
    if ((b & 0x7fffffff) > 0x7f800000) return 0x7e00;
    if (e >= 31) return s | 0x7c00;
    uint32_t m = (b & 0x7fffff) | 0x800000, shift = e > 0 ? 13 : 14 - e;
    if (shift > 24) return s;
    uint32_t v = m >> shift, rest = m & ((1u << shift) - 1), middle = 1u << (shift - 1);
    v += rest > middle || (rest == middle && (v & 1));
    return s + (e > 0 ? ((uint32_t)(e - 1) << 10) : 0) + v;
}
static float whole(uint32_t h) {
    const uint32_t e = h >> 10 & 31, m = h & 1023;
    const float f = e == 31 ? (m ? NAN : INFINITY) : e ? ldexpf(1024 + m, (int)e - 25) : ldexpf(m, -24);
    return h & 0x8000 ? -f : f;
}
static float curve(float v, bool toLinear) {
    const float a = fabsf(v);
    return copysignf(toLinear ? (a <= 0.04045f ? a / 12.92f : powf((a + 0.055f) / 1.055f, 2.4f))
                              : (a <= 0.0031308f ? a * 12.92f : 1.055f * powf(a, 1 / 2.4f) - 0.055f), v);
}
static uint32_t code(float v, bool linear) {
    if (linear) v = curve(v, false);
    v = v * 510 + 384.5f;
    return v >= 0 ? v >= 1023 ? 1023 : (uint32_t)v : v < 0 ? 0 : 384;
}
static float value(uint32_t code, bool linear) { const float v = ((float)code - 384) / 510; return linear ? curve(v, true) : v; }
struct Pixel { uint32_t c[4]; bool operator==(const Pixel &o) const { return !memcmp(c, o.c, 16); } };  // codes in the order r g b a
static Pixel get(const uint8_t *p, bool wide) {
    if (wide) { uint16_t w[4]; memcpy(w, p, 8); return {{(uint32_t)w[2] >> 6, (uint32_t)w[1] >> 6, (uint32_t)w[0] >> 6, (uint32_t)w[3] >> 6}}; }
    uint32_t w;
    memcpy(&w, p, 4);
    return {{w >> 20 & 1023, w >> 10 & 1023, w & 1023, 894}};
}
static void put(uint8_t *p, bool wide, const Pixel &v) {
    if (wide) { const uint16_t w[4] = {(uint16_t)(v.c[2] << 6), (uint16_t)(v.c[1] << 6), (uint16_t)(v.c[0] << 6), (uint16_t)(v.c[3] << 6)}; memcpy(p, w, 8); return; }
    const uint32_t w = 3u << 30 | v.c[0] << 20 | v.c[1] << 10 | v.c[2];
    memcpy(p, &w, 4);
}
struct Color { float c[4]; };
static Pixel codes(Color v, bool linear, bool wide) {
    for (float &f : v.c) f = whole(half(f));
    return {{code(v.c[0], linear), code(v.c[1], linear), code(v.c[2], linear), wide ? code(fminf(fmaxf(v.c[3], 0), 1), false) : 894}};
}

// Memory: what the driver tells, and the half floats, which the CPU cannot see.
struct Range { uint64_t bytes; uint8_t *at; };
struct Space {   // every program has its own addresses
    std::map<uint64_t, Range> memory;
    std::map<uint64_t, std::string> names;
    std::vector<uint64_t> kernels;   // unpack32, pack32, unpack64, pack64, write
};
static Space *sSpace;
static std::map<uint64_t, Range> sGpuOnly;
static std::vector<std::vector<uint8_t>> sOwn;
static void note(uint64_t va, void *cpu, uint64_t bytes) {
    auto &m = sSpace->memory;   // what was there before is gone
    auto it = m.lower_bound(va);
    if (it != m.begin() && std::prev(it)->first + std::prev(it)->second.bytes > va) --it;
    while (it != m.end() && it->first < va + bytes) it = m.erase(it);
    m[va] = {bytes, (uint8_t *)cpu};
}
static uint8_t *find(const std::map<uint64_t, Range> &m, uint64_t va, uint64_t bytes) {
    auto it = m.upper_bound(va);
    return it != m.begin() && (--it, va + bytes <= it->first + it->second.bytes) ? it->second.at + (va - it->first) : nullptr;
}
static uint8_t *at(uint64_t va, uint64_t bytes) {
    if (uint8_t *p = find(sGpuOnly, va, bytes)) return p;   // first: an address may have belonged to something else before
    if (uint8_t *p = find(sSpace->memory, va, bytes)) return p;
    char b[80];
    snprintf(b, sizeof b, "no memory at 0x%llx", (unsigned long long)va);
    wrong(b);
    static uint8_t none[1 << 16];
    return none;
}
static void own(id<MTLResource> r) {   // of a texture with these formats: its bits
    void *cpu = nullptr;
    uint64_t bytes = 0;
    const uint64_t va = nm_v2_host_test_memory(r, &cpu, &bytes);
    if (cpu) note(va, cpu, bytes);
}

// Caches. A pass writes into the color cache and loads through it, shaders write into the big cache and read through the small one of the texture unit.
enum { kPass, kShader };
static std::set<uint64_t> sDirty[2], sHeld[2];  // written and not yet in memory (kShader: visible to other shaders); read lines that stay in a cache
static std::set<uint64_t> sOld[2];              // held lines that someone else has written since
static std::set<uint64_t> sRunning;             // written by a shader that nobody has waited for
static bool sClean[2], sDrop[2];
static void touch(uint64_t va, uint64_t bytes, bool write, int who) {
    for (uint64_t l = va >> 6; l <= (va + bytes - 1) >> 6; ++l) {
        const char *w = nullptr;
        if (sDirty[!who].count(l)) w = who == kPass ? "a pass meets a line that is still in the shader cache" : "a shader meets a line that is still in the color cache";
        else if (sOld[who].count(l)) w = who == kPass ? "the color cache has an old line" : "the texture cache has an old line";
        else if (who == kShader && !write && sRunning.count(l)) w = "a shader reads what another one is still writing";
        if (w) { wrong(w); return; }
        if (!write || who == kPass) sHeld[who].insert(l);
        if (!write) continue;
        sDirty[who].insert(l);
        if (sHeld[!who].count(l)) sOld[!who].insert(l);
        if (who == kShader) {
            sRunning.insert(l);
            if (sHeld[kShader].count(l)) sOld[kShader].insert(l);   // the small cache does not see what a shader writes
        }
    }
}

struct Image { uint64_t va; uint32_t w, h, format, pitch; bool linear; };
static bool sTiles;                       // a pass used the memory for tiles
static std::vector<std::string> sLog;    // what happened, in order
static Color sFill = {{0, 0, 0, 0}};     // what the test's own compute shader writes
static Image image(uint64_t descriptor) {
    const uint32_t *d = (const uint32_t *)at(descriptor, 64);
    return {d[0] | (uint64_t)(d[1] & 0x1ffff) << 32, d[2] & 0x7fff, d[2] >> 15 & 0x7fff, d[3] & 0xff, d[6] >> 3 & 0x1fffff, !(d[4] & 3)};
}
static const uint32_t kR32 = 0x4b, kRgba16 = 0x63, kHalf = 0x62;
static std::string name(uint64_t va) { const auto it = sSpace->names.find(va); return it == sSpace->names.end() ? "?" : it->second; }
static uint32_t size(uint32_t format) { return format == kHalf || format == kRgba16 || (format >= 0x60 && format <= 0x64) ? 8 : 4; }
static uint8_t *pixel(const Image &i, uint32_t x, uint32_t y, bool write, int who) {
    const uint64_t va = i.va + (uint64_t)y * i.pitch + (uint64_t)x * size(i.format);
    touch(va, size(i.format), write, who);
    return at(va, size(i.format));
}
static Color halves(const uint8_t *p) { uint16_t h[4]; memcpy(h, p, 8); return {{whole(h[0]), whole(h[1]), whole(h[2]), whole(h[3])}}; }
static void setHalves(uint8_t *p, const Color &c) { uint16_t h[4]; for (int k = 0; k < 4; ++k) h[k] = (uint16_t)half(c.c[k]); memcpy(p, h, 8); }
static void gpuOnly(const Image &i) {   // half floats: garbage until this command buffer writes them
    if (i.format != kHalf || find(sGpuOnly, i.va, 1)) return;
    sOwn.emplace_back((size_t)i.pitch * i.h, 0x7e);
    sGpuOnly[i.va] = {(uint64_t)i.pitch * i.h, sOwn.back().data()};
}
static void dispatch(std::map<uint32_t, uint32_t> &r, const uint32_t *p) {
    const uint64_t base = (r[0xa9b4] | (uint64_t)r[0xa9b5] << 32) & 0x1ffffffffffffull, set = (r[0xa9e8] | (uint64_t)r[0xa9e9] << 32) & ~63ull;
    size_t k = 0;
    while (k < sSpace->kernels.size() && sSpace->kernels[k] != base) ++k;
    if (k == sSpace->kernels.size()) { if (k >= 5) { wrong("an unknown shader"); return; } sSpace->kernels.push_back(base); }
    const uint32_t w = r[0xa9d5], h = r[0xa9d7];
    if (p[1] != (w + 7) / 8 || p[2] != (h + 7) / 8 || p[3] != 1) wrong("groups");
    if (k == 4) {
        const Image to = image(set + 64 * 33);
        gpuOnly(to);
        sLog.push_back("write " + name(to.va));
        for (uint32_t y = 0; y < h; ++y) for (uint32_t x = 0; x < w; ++x) setHalves(pixel(to, x, y, true, kShader), sFill);
        return;
    }
    const bool pack = k & 1, wide = k & 2;
    const Image from = image(set + 64 * 32), to = image(set + 64 * 33);
    const Image &bits = pack ? to : from, &values = pack ? from : to;
    const uint32_t *c = (const uint32_t *)at(set, 64);
    uint32_t linear;
    memcpy(&linear, at(c[0] | (uint64_t)(c[1] & 0x1ffff) << 32, 4), 4);
    char b[160];
    if (!bits.linear || bits.format != (wide ? kRgba16 : kR32) || values.format != kHalf || !values.linear || from.w != w || to.w != w || from.h != h || to.h != h || linear > 1) {
        snprintf(b, sizeof b, "conversion %zu with formats 0x%x 0x%x, %ux%u %ux%u for %ux%u, linear %u", k, from.format, to.format, from.w, from.h, to.w, to.h, w, h, linear);
        wrong(b);
        return;
    }
    if (pack && !find(sGpuOnly, values.va, 1)) wrong("packs half floats nobody wrote");
    gpuOnly(values);
    sSpace->names[values.va] = name(bits.va);
    sLog.push_back(std::string(pack ? "pack " : "unpack ") + name(bits.va) + (linear ? " linear" : ""));
    for (uint32_t y = 0; y < h; ++y) for (uint32_t x = 0; x < w; ++x) {
        const uint8_t *f = pixel(from, x, y, false, kShader);
        uint8_t *t = pixel(to, x, y, true, kShader);
        if (pack) put(t, wide, codes(halves(f), linear, wide));
        else {
            const Pixel v = get(f, wide);
            setHalves(t, {{value(v.c[0], linear), value(v.c[1], linear), value(v.c[2], linear), wide ? value(v.c[3], false) : 1}});
        }
    }
}
static Color sColors[100];   // a draw with n vertices writes color n - 3; with n + 100 it reads the texture in slot n - 3 at the same pixel
static void draw(std::map<uint32_t, uint32_t> &r, uint32_t vertices) {
    const Image to = {r[0x8825] | (uint64_t)r[0x8826] << 32, 0, 0, r[0x8822] & 0xff, r[0x8823] << 6, !(r[0x8822] >> 8 & 3)};
    const uint32_t x0 = std::max(r[0x8240] & 0xffff, r[0x8270] & 0xffff), y0 = std::max(r[0x8240] >> 16, r[0x8270] >> 16),
                   x1 = std::min(r[0x8241] & 0xffff, r[0x8271] & 0xffff), y1 = std::min(r[0x8241] >> 16, r[0x8271] >> 16), mask = r[0x8820] >> 7 & 15;
    if (to.format != kHalf || !to.linear) { wrong("a pass with format " + std::to_string(to.format)); return; }
    if (!find(sGpuOnly, to.va, 1)) wrong("draws on half floats that were never loaded");
    Image from = {};
    if (vertices >= 103) {
        from = image(((r[0xab0a] | (uint64_t)r[0xab0b] << 32) & ~63ull) + 64 * (32 + vertices - 103));
        if (from.format != kHalf) { wrong("samples format " + std::to_string(from.format)); return; }
    }
    sLog.push_back("draw" + (from.va ? " " + name(from.va) : std::string()));
    for (uint32_t y = y0; y <= y1; ++y) for (uint32_t x = x0; x <= x1; ++x) {
        const Color c = from.va ? halves(pixel(from, x, y, false, kShader)) : sColors[vertices - 3];
        uint8_t *t = pixel(to, x, y, true, kPass);
        Color was = halves(t);
        for (int k = 0; k < 4; ++k) if (mask >> k & 1) was.c[k] = c.c[k];
        setHalves(t, was);
    }
}
static void blit(std::map<uint32_t, uint32_t> &r) {
    const uint32_t out = r[0x8c17] & 0xff, x0 = r[0x8505] & 0x3fff, y0 = r[0x8505] >> 16 & 0x3fff, x1 = r[0x8506] & 0x3fff, y1 = r[0x8506] >> 16 & 0x3fff;
    const uint32_t bpp = out == 0x82 || out == 0x83 || out == 0x84 ? 16 : out == 0x67 || out == 0x68 || out == 0x65 ? 8 : size(out);
    const Image to = {r[0x8c18] | (uint64_t)r[0x8c19] << 32, 0, y1 + 1, out, (r[0x8c1a] & 0xffff) << 6, true};
    gpuOnly(to);
    const uint32_t row = (x1 - x0 + 1) * bpp;
    if (r[0x8c00] >> 7 & 1) {   // one color
        if (out != kHalf) { wrong("a clear with format " + std::to_string(out)); return; }
        sLog.push_back("clear");
        uint16_t c[4];
        for (int k = 0; k < 4; ++k) c[k] = (uint16_t)r[0x8c2c + (uint32_t)k];
        for (uint32_t y = y0; y <= y1; ++y) for (uint32_t x = x0; x <= x1; ++x) memcpy(pixel(to, x, y, true, kPass), c, 8);
        return;
    }
    const uint64_t src = r[0xb2c2] | (uint64_t)r[0xb2c3] << 32;
    const uint32_t srcPitch = r[0xb2c4] >> 3;
    const int32_t sx = (int32_t)r[0x8501] >> 8, sy = (int32_t)r[0x8503] >> 8;
    sLog.push_back("copy " + name(src) + " to " + name(to.va));
    for (uint32_t y = y0; y <= y1; ++y) {
        const uint64_t f = src + (uint64_t)(sy + (int32_t)(y - y0)) * srcPitch + (uint64_t)sx * bpp, t = to.va + (uint64_t)y * to.pitch + (uint64_t)x0 * bpp;
        touch(f, row, false, kShader);
        touch(t, row, true, kPass);
        memmove(at(t, row), at(f, row), row);
    }
}
static void cp(uint64_t from, uint64_t to, uint64_t bytes) {
    for (uint64_t va : {from, to}) for (uint64_t l = va >> 6; l <= (va + bytes - 1) >> 6; ++l) {
        if (sDirty[kPass].count(l) || sDirty[kShader].count(l)) wrong("the command processor meets a line that is still in a cache");
        if (va == from) continue;
        for (int k = 0; k < 2; ++k) if (sHeld[k].count(l)) sOld[k].insert(l);
    }
    memmove(at(to, bytes), at(from, bytes), bytes);
}
static void play(const uint32_t *w, uint32_t count, std::map<uint32_t, uint32_t> &r) {
    if (count == 4 && w[0] == 0x70100001) { r[0x8820] = 15 << 7; return; }   // nothing is compiled here: a stand-in for the state of a pipeline
    for (uint32_t i = 0; i < count;) {
        const uint32_t type = w[i] >> 28, n = type == 7 ? w[i] & 0x3fff : w[i] & 0x7f, op = w[i] >> 16 & 0x7f;
        const uint32_t *p = w + i + 1;
        if (type == 4) for (uint32_t k = 0; k < n; ++k) r[(w[i] >> 8 & 0x3ffff) + k] = p[k];
        else if (type != 7) { char b[80]; snprintf(b, sizeof b, "not a packet: %u of %u: %x %x %x %x", i, count, w[0], count > 1 ? w[1] : 0, count > 2 ? w[2] : 0, count > 3 ? w[3] : 0); wrong(b); return; }
        else if (op == 0x5c || op == 0x5d) for (uint32_t k = op == 0x5d ? 1 : 0; k + 1 < n; k += 2) r[p[k]] = p[k + 1];
        else if (op == 0x43) {
            for (uint32_t k = 0; k + 2 < n; k += 3) {
                const uint32_t words = p[k] & 0xffff;
                if (words && !(p[k] >> 16 & 2)) play((const uint32_t *)at(p[k + 1] | (uint64_t)p[k + 2] << 32, words * 4), words, r);
            }
        } else if (op == 0x2c) blit(r);
        else if (op == 0x33) dispatch(r, p);
        else if (op == 0x38) draw(r, p[2]);
        else if (op == 0x46) {
            const uint32_t e = p[0] & 0xff;
            if (e == 29 || e == 33) sClean[kPass] = true;
            if (e == 25) { sDrop[kPass] = true; }
            if (e == 49 || e == 50) sClean[kShader] = true;
            if (e == 51 || e == 50) sDrop[kShader] = true;
            if (e == 30) {
                sTiles = true;
                const uint32_t kind = r[0x88e3] & 3;
                const uint64_t va = r[0x88d8] | (uint64_t)r[0x88d9] << 32;
                const uint32_t x0 = std::max(r[0x88d1] & 0x3fff, r[0x8270] & 0xffff), y0 = std::max(r[0x88d1] >> 16 & 0x3fff, r[0x8270] >> 16);
                const uint32_t x1 = std::min(r[0x88d2] & 0x3fff, r[0x8271] & 0xffff), y1 = std::min(r[0x88d2] >> 16 & 0x3fff, r[0x8271] >> 16);
                if (kind == 2) {   // clears a tile: here the memory at once
                    const Image to = {r[0x8825] | (uint64_t)r[0x8826] << 32, 0, 4096, kHalf, r[0x8823] << 6, true};
                    gpuOnly(to);
                    if (sLog.empty() || sLog.back() != "clear") sLog.push_back("clear");
                    uint16_t c[4];
                    memcpy(c, &r[0x88df], 4);
                    memcpy(c + 2, &r[0x88e0], 4);
                    for (uint32_t y = y0; y <= y1; ++y) for (uint32_t x = x0; x <= x1; ++x) memcpy(pixel(to, x, y, true, kPass), c, 8);
                } else for (uint32_t y = y0; y <= y1; ++y) touch(va + (uint64_t)y * (r[0x88da] << 6) + x0 * 8, (x1 - x0 + 1) * 8, kind != 3, kPass);
            }
        } else if (op == 0x26) {
            sRunning.clear();
            for (int k = 0; k < 2; ++k) {
                if (sClean[k]) { sDirty[k].clear(); sClean[k] = false; }
                if (sDrop[k]) { sHeld[k].clear(); sOld[k].clear(); sDrop[k] = false; }
            }
        } else if (op == 0x75 || op == 0x73) {   // the command processor copies
            const bool words = op == 0x75;
            const uint64_t a = p[1] | (uint64_t)p[2] << 32, b = p[3] | (uint64_t)p[4] << 32, bytes = words ? p[0] * 4ull : p[0] >> 29 & 1 ? 8 : 4;
            cp(words ? a : b, words ? b : a, bytes);
        } else if (op == 0x3d) sLog.push_back("signal");
        else if (op == 0x3c) sLog.push_back("wait");
        i += n + 1;
    }
}
static void gpu(const uint32_t *w, uint32_t count) {
    if (!w) { wrong("the command stream could not be written"); return; }
    std::map<uint32_t, uint32_t> r;
    sGpuOnly.clear();
    sOwn.clear();
    sRunning.clear();
    for (int k = 0; k < 2; ++k) { sDirty[k].clear(); sHeld[k].clear(); sOld[k].clear(); sClean[k] = sDrop[k] = false; }
    play(w, count, r);
    if (getenv("LOG")) for (const auto &l : sLog) printf("    %s\n", l.c_str());
}

// The programs.
static const MTLPixelFormat kFormat[4] = {(MTLPixelFormat)552, (MTLPixelFormat)553, (MTLPixelFormat)554, (MTLPixelFormat)555};
struct Surface {
    IOSurfaceRef s;
    uint32_t w, h, row;
    bool wide;
    std::string name;
    uint8_t *at(uint32_t x, uint32_t y) const { return (uint8_t *)IOSurfaceGetBaseAddress(s) + (size_t)y * row + x * (wide ? 8 : 4); }
    Pixel get(uint32_t x, uint32_t y) const { return ::get(at(x, y), wide); }
};
static uint32_t sSeed = 1;
static Surface surface(uint32_t w, uint32_t h, bool wide, uint32_t extra, const char *name) {
    const uint32_t row = ((w * (wide ? 8 : 4) + 63) & ~63u) + extra;
    Surface s = {IOSurfaceCreate((__bridge CFDictionaryRef)@{(id)kIOSurfaceWidth: @(w), (id)kIOSurfaceHeight: @(h), (id)kIOSurfaceBytesPerElement: @(wide ? 8 : 4),
        (id)kIOSurfaceBytesPerRow: @(row), (id)kIOSurfaceAllocSize: @((size_t)row * h), (id)kIOSurfacePixelFormat: @((unsigned)(wide ? 'w40a' : 'w30r'))}), w, h, row, wide, name};
    if (!s.s || IOSurfaceGetBytesPerRow(s.s) != row) abort();
    std::mt19937 rnd(sSeed++);
    for (uint32_t i = 0; i < row * h; ++i) ((uint8_t *)IOSurfaceGetBaseAddress(s.s))[i] = (uint8_t)rnd();   // also between the rows
    uint32_t n = 0;
    for (uint32_t y = 0; y < h; ++y) for (uint32_t x = 0; x < w; ++x, ++n)                                    // every code in every channel
        put(s.at(x, y), wide, {{n & 1023, (n * 7 + 5) & 1023, (n * 13 + 11) & 1023, 384 + (n * 3) % 511}});
    return s;
}
static id<MTLTexture> on(id<MTLDevice> dev, const Surface &s, MTLPixelFormat f) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:s.w height:s.h mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    id<MTLTexture> t = [dev newTextureWithDescriptor:d iosurface:s.s plane:0];
    if (!t) { check("a texture with format " + std::to_string((int)f), false, "nil"); exit(1); }
    void *cpu;
    uint64_t bytes;
    const uint64_t va = nm_v2_host_test_memory(t, &cpu, &bytes);   // of the bits
    note(va, IOSurfaceGetBaseAddress(s.s), (uint64_t)s.row * s.h);
    sSpace->names[va] = s.name;
    return t;
}
static std::string log() { std::string all; for (const auto &l : sLog) all += (all.empty() ? "" : ", ") + l; sLog.clear(); return all; }
static NSArray<id<MTLComputePipelineState>> *kernels(id<MTLDevice> dev, id<MTLComputePipelineState> __strong *write) {
    NSMutableArray *p = [NSMutableArray array];
    for (NSString *n in @[@"xr_unpack32", @"xr_pack32", @"xr_unpack64", @"xr_pack64", @"write"]) {
        id<MTLFunction> f = nm_v2_host_test_make_reflected_fn(dev, n.UTF8String, MTLFunctionTypeKernel, nullptr, 0, NO);
        nm_v2_host_test_set_shader(f, nullptr, 0, 0, [n isEqual:@"write"] ? 2 : 3);
        nm_v2_host_test_set_written_textures(f, 2);
        [p addObject:[dev newComputePipelineStateWithFunction:f error:nil]];
    }
    if (write) *write = p[4];
    [p removeLastObject];
    return p;
}
struct Program {   // an app, or the render server
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    NSArray *xr;
    id<MTLComputePipelineState> write;
    std::map<std::pair<int, int>, id<MTLRenderPipelineState>> pipes;
    Space space;
    void start() { sSpace = &space; dev = nm_v2_create_host_test_device(); queue = [dev newCommandQueue]; xr = kernels(dev, &write); }
    void here() { sSpace = &space; nm_v2_host_test_xr_pipelines = xr; }
    id<MTLRenderPipelineState> pipe(MTLPixelFormat f, uint32_t textures) {
        auto &p = pipes[{(int)f, (int)textures}];
        if (p) return p;
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = nm_v2_host_test_make_reflected_fn(dev, "v", MTLFunctionTypeVertex, nullptr, 0u, NO);
        d.fragmentFunction = nm_v2_host_test_make_reflected_fn(dev, ("f" + std::to_string(textures)).c_str(), MTLFunctionTypeFragment, nullptr, 0u, NO);
        nm_v2_host_test_set_shader(d.vertexFunction, nullptr, 1u, 0u, 0ULL);
        nm_v2_host_test_set_shader(d.fragmentFunction, nullptr, 0u, 0u, textures);
        d.colorAttachments[0].pixelFormat = f;
        NSError *e = nil;
        p = [dev newRenderPipelineStateWithDescriptor:d error:&e];
        if (!p) { check("a pipeline", false, e.description.UTF8String); exit(1); }
        return p;
    }
    id<MTLRenderCommandEncoder> pass(id<MTLCommandBuffer> cb, id<MTLTexture> to, MTLLoadAction load, MTLClearColor c = MTLClearColorMake(0, 0, 0, 0)) {
        MTLRenderPassDescriptor *d = [MTLRenderPassDescriptor renderPassDescriptor];
        d.colorAttachments[0].texture = to;
        d.colorAttachments[0].loadAction = load;
        d.colorAttachments[0].clearColor = c;
        d.colorAttachments[0].storeAction = MTLStoreActionStore;
        return [cb renderCommandEncoderWithDescriptor:d];
    }
    void fill(id<MTLRenderCommandEncoder> e, id<MTLTexture> to, MTLScissorRect r, int color) {
        [e setRenderPipelineState:pipe(to.pixelFormat, 0)];
        [e setScissorRect:r];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:(NSUInteger)color + 3];
    }
    void sample(id<MTLRenderCommandEncoder> e, id<MTLTexture> from, id<MTLTexture> to, MTLScissorRect r) {
        [e setRenderPipelineState:pipe(to.pixelFormat, 1)];
        [e setFragmentTexture:from atIndex:0];
        [e setScissorRect:r];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:103];
    }
};
static void run(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) wrong(cb.error.description.UTF8String ?: "a command buffer that did not end");
}
static bool in(const MTLScissorRect &r, uint32_t x, uint32_t y) { return x >= r.x && y >= r.y && x < r.x + r.width && y < r.y + r.height; }
// Every pixel, and that nothing between the rows has changed.
template <class Want> static std::string compare(const Surface &s, const std::vector<uint8_t> &was, Want want) {
    size_t bad = 0;
    char first[160] = "";
    for (uint32_t y = 0; y < s.h; ++y) for (uint32_t x = 0; x < s.w; ++x) {
        const Pixel have = s.get(x, y), w = want(x, y);
        if (have == w) continue;
        if (!bad++) snprintf(first, sizeof first, " pixels are wrong, first %u,%u: %u %u %u %u, want %u %u %u %u.", x, y, have.c[0], have.c[1], have.c[2], have.c[3], w.c[0], w.c[1], w.c[2], w.c[3]);
    }
    for (uint32_t y = 0; y < s.h; ++y) if (memcmp(s.at(s.w, y), &was[(size_t)(s.at(s.w, y) - s.at(0, 0))], s.row - s.w * (s.wide ? 8 : 4))) return "bytes between the rows";
    return bad ? std::to_string(bad) + first : "";
}
static std::vector<uint8_t> bytes(const Surface &s) { return {s.at(0, 0), s.at(0, 0) + (size_t)s.row * s.h}; }
static Pixel before(const std::vector<uint8_t> &was, const Surface &s, uint32_t x, uint32_t y) { return get(&was[(size_t)y * s.row + x * (s.wide ? 8 : 4)], s.wide); }

static Program app, server;
static void one(MTLPixelFormat f, uint32_t extra) {
    const bool wide = f < 554, linear = f & 1;
    const std::string tag = std::to_string((int)f) + (extra ? ", rows wider than the pixels" : "") + ": ";
    const Surface s = surface(100, 40, wide, extra, "A");
    app.here();
    id<MTLTexture> t = on(app.dev, s, f), other = on(app.dev, s, (MTLPixelFormat)(f ^ 1));
    check(tag + "the texture says what was asked for", t.pixelFormat == f && t.width == 100 && t.iosurface == s.s && !t.parentTexture);
    const MTLScissorRect rect = {10, 5, 30, 20};
    const uint32_t color = nm_v2_host_test_color0(app.pipe(f, 0));
    check(tag + "a pipeline draws on half floats, and on alpha only if there is one", color == ((wide ? 15u : 7u) << 16 | (nm_v2_host_test_color0(app.pipe(MTLPixelFormatRGBA16Float, 0)) & 0xffff)));
    sLog.clear();

    // A part of the pixels changes, all others keep their bits: this is also the round trip through all codes.
    std::vector<uint8_t> was = bytes(s);
    id<MTLCommandBuffer> cb = [app.queue commandBuffer];
    id<MTLRenderCommandEncoder> e = app.pass(cb, t, MTLLoadActionLoad);
    app.fill(e, t, rect, 0);
    app.fill(e, t, {0, 39, 100, 1}, 1);
    [e endEncoding];
    run(cb);
    std::string bad = compare(s, was, [&](uint32_t x, uint32_t y) {
        return in(rect, x, y) ? codes(sColors[0], linear, wide) : y == 39 ? codes(sColors[1], linear, wide) : before(was, s, x, y); });
    std::string l = log(), lin = linear ? " linear" : "";
    check(tag + "a pass that loads keeps the other pixels", bad.empty() && l == "unpack A" + lin + ", draw, draw, pack A" + lin, bad + l);

    // A clear does not read, and values below 0 and above 1 stay.
    was = bytes(s);
    const Color c = {{-0.5f, 1.2f, 0.25f, 0.5f}};
    cb = [app.queue commandBuffer];
    [app.pass(cb, t, MTLLoadActionClear, MTLClearColorMake(c.c[0], c.c[1], c.c[2], c.c[3])) endEncoding];
    run(cb);
    bad = compare(s, was, [&](uint32_t, uint32_t) { return codes(c, linear, wide); });
    l = log();
    check(tag + "a clear", bad.empty() && l == "clear, pack A" + lin, bad + l);

    // What one format writes, the other one reads in the same command buffer: the stored value.
    const Surface to = surface(100, 40, wide, 0, "B");
    id<MTLTexture> b = on(app.dev, to, (MTLPixelFormat)(f ^ 1));
    was = bytes(to);
    cb = [app.queue commandBuffer];
    e = app.pass(cb, t, MTLLoadActionLoad);
    app.fill(e, t, rect, 0);
    [e endEncoding];
    e = app.pass(cb, b, MTLLoadActionLoad);
    app.sample(e, other, b, {0, 0, 50, 40});
    [e endEncoding];
    run(cb);
    bad = compare(to, was, [&](uint32_t x, uint32_t y) { return x < 50 ? s.get(x, y) : before(was, to, x, y); });
    l = log();
    const std::string lout = linear ? "" : " linear";
    check(tag + "written with this one, read with " + std::to_string((int)f ^ 1), bad.empty() && s.get(10, 5) == codes(sColors[0], linear, wide) &&
          l == "unpack A" + lin + ", draw, unpack B" + lout + ", pack A" + lin + ", unpack A" + lout + ", draw A, pack B" + lout, bad + l);

    // A shader writes, then a pass that has no alpha of its own draws on it.
    was = bytes(s);
    cb = [app.queue commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:app.write];
    [ce setTexture:t atIndex:1];
    [ce dispatchThreads:MTLSizeMake(100, 17, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [ce endEncoding];
    e = app.pass(cb, t, MTLLoadActionLoad);
    app.fill(e, t, rect, 1);
    [e endEncoding];
    run(cb);
    bad = compare(s, was, [&](uint32_t x, uint32_t y) {
        return in(rect, x, y) ? codes(sColors[1], linear, wide) : y < 17 ? codes(sFill, linear, wide) : before(was, s, x, y); });
    l = log();
    check(tag + "a shader writes, then a pass draws", bad.empty() && l == "unpack A" + lin + ", write A, pack A" + lin + ", unpack A" + lin + ", draw, pack A" + lin, bad + l);

    // Copies and the CPU see the bits.
    const NSUInteger bpp = wide ? 8 : 4, tight = 60 * bpp;
    id<MTLBuffer> buffer = [app.dev newBufferWithLength:tight * 30 options:MTLResourceStorageModeShared];
    own(buffer);
    cb = [app.queue commandBuffer];
    e = app.pass(cb, t, MTLLoadActionLoad);
    app.fill(e, t, rect, 0);
    [e endEncoding];
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    [be copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(5, 3, 0) sourceSize:MTLSizeMake(60, 30, 1)
               toBuffer:buffer destinationOffset:0 destinationBytesPerRow:tight destinationBytesPerImage:tight * 30];
    [be endEncoding];
    run(cb);
    size_t off = 0;
    for (uint32_t y = 0; y < 30; ++y) off += memcmp((uint8_t *)buffer.contents + y * tight, s.at(5, y + 3), tight) != 0;
    l = log();
    check(tag + "a copy to a buffer after a pass", !off && s.get(10, 5) == codes(sColors[0], linear, wide), std::to_string(off) + " rows " + l);
    std::vector<uint8_t> read(tight * 30);
    [t getBytes:read.data() bytesPerRow:tight fromRegion:MTLRegionMake2D(5, 3, 60, 30) mipmapLevel:0];
    check(tag + "getBytes", !memcmp(read.data(), buffer.contents, read.size()));
    for (auto &v : read) v = (uint8_t)(v * 3 + 1);
    [t replaceRegion:MTLRegionMake2D(40, 10, 60, 30) mipmapLevel:0 withBytes:read.data() bytesPerRow:tight];
    off = 0;
    for (uint32_t y = 0; y < 30; ++y) off += memcmp(&read[y * tight], s.at(40, y + 10), tight) != 0;
    check(tag + "replaceRegion", !off);
    memcpy(buffer.contents, read.data(), read.size());
    was = bytes(s);
    cb = [app.queue commandBuffer];
    be = [cb blitCommandEncoder];
    [be copyFromBuffer:buffer sourceOffset:0 sourceBytesPerRow:tight sourceBytesPerImage:tight * 30 sourceSize:MTLSizeMake(60, 30, 1)
             toTexture:t destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 10, 0)];
    [be copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(100, 40, 1)
              toTexture:b destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
    [be endEncoding];
    run(cb);
    off = 0;
    for (uint32_t y = 0; y < 40; ++y) off += (y >= 10 && memcmp(&read[(y - 10) * tight], s.at(0, y), tight)) || memcmp(s.at(0, y), to.at(0, y), 100 * bpp);
    l = log();
    check(tag + "a copy from a buffer, then to the other format", !off, std::to_string(off) + " rows " + l);
}
static void passes(void) {
    // A texture that is bound while a pass is open: its half floats are made before the pass begins.
    const Surface a = surface(100, 40, false, 0, "A"), b = surface(100, 40, false, 0, "B");
    app.here();
    id<MTLTexture> ta = on(app.dev, a, kFormat[3]), tb = on(app.dev, b, kFormat[2]), ta2 = on(app.dev, a, kFormat[2]);
    sLog.clear();
    std::vector<uint8_t> was = bytes(a);
    id<MTLCommandBuffer> cb = [app.queue commandBuffer];
    id<MTLRenderCommandEncoder> e = app.pass(cb, ta, MTLLoadActionLoad);
    app.fill(e, ta, {0, 0, 20, 40}, 0);
    app.sample(e, tb, ta, {20, 0, 20, 40});
    app.fill(e, ta, {40, 0, 20, 40}, 1);
    [e endEncoding];
    run(cb);
    std::string l = log(), bad = compare(a, was, [&](uint32_t x, uint32_t y) {
        return x < 20 ? codes(sColors[0], true, false) : x < 40 ? codes({{value(b.get(x, y).c[0], false), value(b.get(x, y).c[1], false), value(b.get(x, y).c[2], false), 1}}, true, false)
             : x < 60 ? codes(sColors[1], true, false) : before(was, a, x, y); });
    check("a texture bound in an open pass", bad.empty() && l == "unpack A linear, unpack B, draw, draw B, draw, pack A linear", bad + l);

    // Three frames in one command buffer, each on the one before; what goes on with the same half floats is not converted.
    was = bytes(a);
    cb = [app.queue commandBuffer];
    for (uint32_t k = 0; k < 3; ++k) {
        e = app.pass(cb, ta, MTLLoadActionLoad);
        app.fill(e, ta, {k * 10, 0, 10, 40}, (int)k);
        [e endEncoding];
    }
    run(cb);
    l = log();
    bad = compare(a, was, [&](uint32_t x, uint32_t y) { return x < 30 ? codes(sColors[x / 10], true, false) : before(was, a, x, y); });
    check("three passes, one conversion each way", bad.empty() && l == "unpack A linear, draw, draw, draw, pack A linear", bad + l);

    // A pass that reads the surface it draws on, through the other format. Metal does not define what it reads; what it draws must arrive.
    was = bytes(a);
    cb = [app.queue commandBuffer];
    e = app.pass(cb, ta, MTLLoadActionLoad);
    app.fill(e, ta, {0, 0, 20, 40}, 1);
    app.sample(e, ta2, ta, {50, 0, 10, 40});
    app.fill(e, ta, {20, 0, 20, 40}, 2);
    [e endEncoding];
    run(cb);
    l = log();
    size_t off = 0;
    for (uint32_t y = 0; y < 40; ++y) for (uint32_t x = 0; x < 100; ++x)
        off += (x < 50 || x >= 60) && !(a.get(x, y) == (x < 20 ? codes(sColors[1], true, false) : x < 40 ? codes(sColors[2], true, false) : before(was, a, x, y)));
    check("a pass that also reads its target", !off, std::to_string(off) + " pixels " + l);

    // Own memory instead of a surface, and one pass after the other in different command buffers.
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:kFormat[1] width:100 height:40 mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    d.storageMode = MTLStorageModeShared;
    id<MTLTexture> t = [app.dev newTextureWithDescriptor:d];
    own(t);
    cb = [app.queue commandBuffer];
    [app.pass(cb, t, MTLLoadActionClear, MTLClearColorMake(0.1, 0.2, 0.3, 0.4)) endEncoding];
    run(cb);
    cb = [app.queue commandBuffer];
    e = app.pass(cb, t, MTLLoadActionLoad);
    app.fill(e, t, {0, 0, 50, 40}, 0);
    [e endEncoding];
    run(cb);
    std::vector<uint8_t> have(100 * 8 * 40);
    [t getBytes:have.data() bytesPerRow:800 fromRegion:MTLRegionMake2D(0, 0, 100, 40) mipmapLevel:0];
    off = 0;
    for (uint32_t i = 0; i < 4000; ++i) off += !(get(&have[i * 8], true) == codes(i % 100 < 50 ? sColors[0] : Color{{0.1f, 0.2f, 0.3f, 0.4f}}, true, true));
    l = log();
    check("a texture of its own", !off, std::to_string(off) + " pixels " + l);

    // Several samples or levels: half floats alone. They cannot be copied to bits, and the rest of the command buffer goes on.
    d.storageMode = MTLStorageModePrivate;
    d.textureType = MTLTextureType2DMultisample;
    d.sampleCount = 4;
    id<MTLTexture> many = [app.dev newTextureWithDescriptor:d];
    check("a texture with 4 samples", many != nil && many.pixelFormat == kFormat[1] && many.sampleCount == 4);
    d.sampleCount = 1;
    d.textureType = MTLTextureType2D;
    d.mipmapLevelCount = 3;
    id<MTLTexture> levels = [app.dev newTextureWithDescriptor:d];
    check("a texture with 3 levels", levels != nil && levels.pixelFormat == kFormat[1]);
    d.storageMode = MTLStorageModeShared;
    check("levels that the CPU can see: nil", [app.dev newTextureWithDescriptor:d] == nil);
    id<MTLBuffer> buffer = [app.dev newBufferWithLength:800 * 40 options:MTLResourceStorageModeShared];
    own(buffer);
    cb = [app.queue commandBuffer];
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    [be copyFromTexture:levels sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(100, 40, 1)
               toBuffer:buffer destinationOffset:0 destinationBytesPerRow:800 destinationBytesPerImage:32000];
    [be endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    check("a copy of half floats to a buffer is refused aloud", cb.status == MTLCommandBufferStatusError);
    sLog.clear();
}
static void twoPrograms(void) {
    // Two surfaces in turn, as a layer has them. The app writes the next frame while the server reads the last one.
    const Surface s[2] = {surface(100, 40, false, 128, "A"), surface(100, 40, false, 128, "B")}, screen = surface(100, 40, false, 0, "S");
    app.here();
    id<MTLTexture> mine[2] = {on(app.dev, s[0], kFormat[3]), on(app.dev, s[1], kFormat[3])};
    server.here();
    id<MTLTexture> theirs[2] = {on(server.dev, s[0], kFormat[2]), on(server.dev, s[1], kFormat[2])}, out = on(server.dev, screen, kFormat[2]);
    sLog.clear();
    size_t off = 0;
    for (uint32_t frame = 0; frame < 6; ++frame) {
        app.here();
        id<MTLCommandBuffer> next = [app.queue commandBuffer];
        id<MTLRenderCommandEncoder> e = app.pass(next, mine[frame & 1], MTLLoadActionClear, MTLClearColorMake(0.1 * frame, 0, 0, 1));
        app.fill(e, mine[frame & 1], {frame, 0, 50, 40}, (int)frame);
        [e endEncoding];
        if (frame) {   // recorded and run while the app's next frame is recorded and not committed
            server.here();
            id<MTLCommandBuffer> show = [server.queue commandBuffer];
            e = server.pass(show, out, MTLLoadActionLoad);
            server.sample(e, theirs[!(frame & 1)], out, {0, 0, 100, 40});
            [e endEncoding];
            app.here();
            if (frame & 2) run(next);
            server.here();
            run(show);
            const Pixel shown = codes(sColors[frame - 1], true, false), around = codes({{0.1f * (frame - 1), 0, 0, 1}}, true, false);
            for (uint32_t y = 0; y < 40; ++y) for (uint32_t x = 0; x < 100; ++x) off += !(screen.get(x, y) == (x >= frame - 1 && x < frame + 49 ? shown : around));
            app.here();
            if (!(frame & 2)) run(next);
        } else run(next);
    }
    log();
    check("the app writes the next frame while the server reads the last", !off, std::to_string(off) + " pixels");

    // The same surface again: a reader that ran before the next frame has the old one, whole, and one that ran after it the new one.
    app.here();
    id<MTLCommandBuffer> next = [app.queue commandBuffer];
    [app.pass(next, mine[0], MTLLoadActionClear, MTLClearColorMake(0.9, 0.9, 0.9, 1)) endEncoding];
    const std::vector<uint8_t> old = bytes(s[0]);
    for (int k = 0; k < 2; ++k) {
        server.here();
        id<MTLCommandBuffer> show = [server.queue commandBuffer];
        id<MTLRenderCommandEncoder> e = server.pass(show, out, MTLLoadActionLoad);
        server.sample(e, theirs[0], out, {0, 0, 100, 40});
        [e endEncoding];
        if (k) { app.here(); run(next); server.here(); }
        run(show);
        off = 0;
        for (uint32_t y = 0; y < 40; ++y) for (uint32_t x = 0; x < 100; ++x) off += !(screen.get(x, y) == (k ? codes({{0.9f, 0.9f, 0.9f, 1}}, true, false) : before(old, s[0], x, y)));
        check(k ? "recorded before the frame, run after it: the new frame" : "run before the frame: the old frame", !off, std::to_string(off) + " pixels");
    }
    log();

    // The bits are written before the signal, and read after the wait.
    app.here();
    id<MTLSharedEvent> event = [app.dev newSharedEvent];
    next = [app.queue commandBuffer];
    [app.pass(next, mine[0], MTLLoadActionClear, MTLClearColorMake(0.9, 0.9, 0.9, 1)) endEncoding];
    [next encodeSignalEvent:event value:7];
    id<MTLRenderCommandEncoder> e = app.pass(next, mine[1], MTLLoadActionClear, MTLClearColorMake(0.9, 0.9, 0.9, 1));
    [e endEncoding];
    run(next);
    std::string l = log();
    check("an event is signalled after the bits are written", l.find("clear, pack A linear, signal, clear, pack B linear") == 0, l);
    next = [app.queue commandBuffer];
    e = app.pass(next, mine[1], MTLLoadActionLoad);
    app.sample(e, mine[0], mine[1], {0, 0, 50, 40});
    [e endEncoding];
    [next encodeWaitForEvent:event value:7];
    e = app.pass(next, mine[1], MTLLoadActionLoad);
    app.sample(e, mine[0], mine[1], {50, 0, 50, 40});
    [e endEncoding];
    run(next);
    l = log();
    const size_t first = l.find("unpack A linear"), packed = l.find("pack B linear", l.find("draw A")), again = l.find("unpack A linear", packed);
    check("after a wait the bits are read again", first != std::string::npos && packed != std::string::npos && again != std::string::npos, l);
}
static void many(uint32_t width, uint32_t height, bool tiles) {
    // Many draws, straight into memory or in the memory for tiles: the shaders stay outside of the pass, in the right order.
    const Surface a = surface(width, height, false, 0, "A"), b = surface(width, height, false, 0, "B");
    app.here();
    id<MTLTexture> ta = on(app.dev, a, kFormat[3]), tb = on(app.dev, b, kFormat[2]);
    sLog.clear();
    sTiles = false;
    const std::vector<uint8_t> was = bytes(a);
    id<MTLCommandBuffer> cb = [app.queue commandBuffer];
    id<MTLRenderCommandEncoder> e = app.pass(cb, ta, MTLLoadActionLoad);
    for (uint32_t k = 0; k < 12; ++k) app.fill(e, ta, {k * 10, 0, 10, height}, (int)k % 3);
    app.sample(e, tb, ta, {120, 0, 60, height});
    [e endEncoding];
    run(cb);
    const std::string bad = compare(a, was, [&](uint32_t x, uint32_t y) {
        if (x >= 180) return before(was, a, x, y);
        const Pixel p = b.get(x, y);
        return x < 120 ? codes(sColors[x / 10 % 3], true, false) : codes({{value(p.c[0], false), value(p.c[1], false), value(p.c[2], false), 1}}, true, false); });
    const size_t n = sLog.size();
    check("a pass of " + std::to_string(width) + "x" + std::to_string(height) + (tiles ? " in tiles" : " straight into memory"),
          bad.empty() && sTiles == tiles && n >= 16 && sLog[0] == "unpack A linear" && sLog[1] == "unpack B" && sLog[n - 1] == "pack A linear",
          bad + std::to_string(n) + " steps" + (sTiles ? ", tiles" : ", no tiles"));
    log();
}

int main(int argc, char **argv) {
    const bool off = argc > 1 && !strcmp(argv[1], "off");
    setenv("NM_MOCK_CHIP_ID", "44010000", 1);
    setenv("NATIVE_METAL_XR10", off ? "0" : "1", 1);
    setvbuf(stdout, nullptr, _IOLBF, 0);
    nm_v2_host_test_set_transient(note);
    std::mt19937 rnd(5);
    for (Color &c : sColors) for (float &v : c.c) v = -0.7f + (float)(rnd() % 1000) / 1000 * 1.9f;
    for (Color &c : sColors) c.c[3] = (float)(rnd() % 1000) / 999;
    sFill = {{1.1f, -0.2f, 0.6f, 0.3f}};
    @autoreleasepool {
        app.start();
        server.start();
        app.here();
        if (off) {
            const Surface s = surface(16, 16, false, 0, "A");
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:kFormat[3] width:16 height:16 mipmapped:NO];
            check("switched off: no texture", ![app.dev newTextureWithDescriptor:d] && ![app.dev newTextureWithDescriptor:d iosurface:s.s plane:0]);
            return sFailed != 0;
        }
        nm_v2_host_test_set_gpu(gpu);
        // The test learns the addresses of the shaders by running each one once, in order.
        for (Program *p : {&server, &app}) {
            p->here();
            for (bool wide : {false, true}) {
                const Surface s = surface(8, 8, wide, 0, "A");
                id<MTLCommandBuffer> cb = [p->queue commandBuffer];
                [p->pass(cb, on(p->dev, s, wide ? kFormat[0] : kFormat[2]), MTLLoadActionLoad) endEncoding];
                run(cb);
            }
        }
        check("the shaders", app.space.kernels.size() == 4 && server.space.kernels.size() == 4);
        for (MTLPixelFormat f : kFormat) for (uint32_t extra : {0u, 192u}) @autoreleasepool { one(f, extra); }
        passes();
        twoPrograms();
        many(1264, 1400, false);
        many(256, 100, true);
    }
    printf("%d failed\n", sFailed);
    return sFailed ? 1 : 0;
}
