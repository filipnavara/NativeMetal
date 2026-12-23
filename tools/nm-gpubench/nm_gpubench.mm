// SPDX-License-Identifier: BSD-2-Clause-Patent
// nm-gpubench: native Metal GPU benchmark with Obs5Bench-style scenarios.
//
// Reimplemented from a written description of the scenarios only; numbers are
// comparable between driver stacks running this binary, not with Obs5Bench.
//
// Rules this file keeps:
//   * all shaders are compiled once at startup from kShaderSource;
//   * every pipeline, depth state, texture and buffer is created in the setup
//     phase, before the first timed loop of any scenario;
//   * a timed iteration is: create command buffer, encode, commit, wait;
//   * correctness readback happens outside the timed region.
//
// Build: tools/nm-gpubench/build.sh    Usage: nm-gpubench --help

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurfaceRef.h>
#import <Metal/Metal.h>

#include <mach/mach_time.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Build scripts that link this file need not name the framework.
__asm__(".linker_option \"-framework\", \"IOSurface\"");

namespace {

// ============================================================================
// Shaders
// ============================================================================

const char *kShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct FsTri { float4 pos [[position]]; };

// Full-screen triangle (-1,-1) (3,-1) (-1,3); clipping trims it to the viewport.
vertex FsTri fs_tri_vs(uint vid [[vertex_id]]) {
    float2 uv = float2(float((vid << 1) & 2u), float(vid & 2u));
    FsTri o;
    o.pos = float4(uv * 2.0 - 1.0, 0.5, 1.0);
    return o;
}

// Constant colour; used with fixed-function blending (src alpha 0.5) or opaque.
fragment float4 const_fs(constant float4 &c [[buffer(0)]]) { return c; }

// Programmable blending: per-channel affine map modulo 256 of the framebuffer
// value. Bijective and non-commutative across draws, so a skipped, repeated or
// reordered draw changes every pixel.
struct FetchParams { uint4 mul; uint4 add; };
fragment float4 fetch_affine_fs(float4 fb [[color(0)]], constant FetchParams &p [[buffer(0)]]) {
    uint4 v = uint4(rint(saturate(fb) * 255.0));
    v = (v * p.mul + p.add) & 255u;
    return float4(v) * (1.0 / 255.0);
}

// Separable box blur, one direction per pass, nearest + clamp-to-edge taps.
struct BlurParams { float2 step; float2 inv_size; int radius; float inv_count; };
fragment float4 blur_fs(FsTri in [[stage_in]], texture2d<float> src [[texture(0)]],
                        constant BlurParams &p [[buffer(0)]]) {
    constexpr sampler s(coord::normalized, filter::nearest, address::clamp_to_edge);
    float4 acc = float4(0.0);
    for (int i = -p.radius; i <= p.radius; ++i)
        acc += src.sample(s, (in.pos.xy + p.step * float(i)) * p.inv_size);
    return acc * p.inv_count;
}

// Many overlapping triangles in one draw, flat colour per triangle,
// non-commutative programmable blend.
struct OrderV { float4 pos [[position]]; float4 color [[flat]]; };
vertex OrderV order_vs(uint vid [[vertex_id]],
                       const device float2 *pos [[buffer(0)]],
                       const device float4 *col [[buffer(1)]],
                       constant float2 &inv_half [[buffer(2)]]) {
    float2 p = pos[vid];
    OrderV o;
    o.pos = float4(p.x * inv_half.x - 1.0, 1.0 - p.y * inv_half.y, 0.5, 1.0);
    o.color = col[vid / 3];
    return o;
}
fragment float4 order_fs(OrderV in [[stage_in]], float4 fb [[color(0)]]) {
    return fb * 0.5 + in.color * 0.5;
}
fragment float4 order_add_fs(OrderV in [[stage_in]]) { return in.color; }  // added by fixed-function blending

// Compositor scenarios: one textured quad per draw, premultiplied alpha.
struct Quad {
    float4 rect;     // x, y, w, h in target pixels
    float4 uv;       // u, v, w, h
    float4 tint;     // premultiplied multiplier
    float2 inv_half; // 2 / target size
    float radius;    // corner radius in pixels
    float mix_tint;  // 0: texture * tint, 1: tint only
};
struct QuadV { float4 pos [[position]]; float2 uv; float2 local; };
vertex QuadV quad_vs(uint vid [[vertex_id]], constant Quad &q [[buffer(0)]]) {
    float2 c = float2(float(vid & 1u), float(vid >> 1));
    float2 p = q.rect.xy + c * q.rect.zw;
    QuadV o;
    o.pos = float4(p.x * q.inv_half.x - 1.0, 1.0 - p.y * q.inv_half.y, 0.5, 1.0);
    o.uv = q.uv.xy + c * q.uv.zw;
    o.local = (c - 0.5) * q.rect.zw;
    return o;
}
fragment float4 quad_fs(QuadV in [[stage_in]], texture2d<float> tex [[texture(0)]], constant Quad &q [[buffer(0)]]) {
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float4 c = mix(tex.sample(s, in.uv) * q.tint, q.tint, q.mix_tint);
    float2 d = abs(in.local) - (q.rect.zw * 0.5 - q.radius);
    float dist = length(max(d, 0.0)) + min(max(d.x, d.y), 0.0) - q.radius;
    return c * saturate(0.5 - dist);
}
// 9-tap separable blur, linear filtering; also does the half-size reduction of the captured region.
struct GlassBlur { float2 step; float2 uv_org; float2 uv_scale; };
fragment float4 glass_blur_fs(FsTri in [[stage_in]], texture2d<float> src [[texture(0)]],
                              constant GlassBlur &p [[buffer(0)]]) {
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = p.uv_org + in.pos.xy * p.uv_scale;
    float4 acc = src.sample(s, uv) * 0.2;
    for (int i = 1; i <= 4; ++i) {
        float w = 0.16 - 0.024 * float(i);
        acc += (src.sample(s, uv + p.step * float(i)) + src.sample(s, uv - p.step * float(i))) * w;
    }
    return acc;
}
)MSL";

// ============================================================================
// Small utilities
// ============================================================================

double g_tick_ms = 0;  // mach_absolute_time tick -> milliseconds

void initClock() {
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    g_tick_ms = (double)tb.numer / (double)tb.denom / 1e6;
}

std::string nsstr(NSString *s) { return s ? std::string(s.UTF8String) : std::string("?"); }

[[noreturn]] void fail(const std::string &what, NSError *err = nil) {
    throw std::runtime_error(err ? what + ": " + nsstr(err.localizedDescription) : what);
}

uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

size_t alignUp(size_t v, size_t a) { return (v + a - 1) / a * a; }

// Logical colour (r, g, b, a) as passed to shaders.
struct RGBA { float r, g, b, a; };

// A value strictly between two 8-bit codes: blends with weight 1/2 or 1/8 of
// such a value never land on a rounding tie, so the CPU reference is exact.
float mid8(int k) { return ((float)k + 0.5f) / 255.0f; }

// float -> unorm8 as the GPU does it (round to nearest; ties never occur here).
int q8(double x) {
    if (!(x > 0.0)) return 0;
    if (x >= 1.0) return 255;
    return (int)std::floor(x * 255.0 + 0.5);
}

// dst = 0.5 * dst + 0.5 * src (fixed-function SourceAlpha/OneMinusSourceAlpha
// with src.a = 0.5, or order_fs).
int blendHalf(int dst, double src) { return q8(0.5 * (dst / 255.0) + 0.5 * src); }

void clearToBytes(const RGBA &c, int out[4]) {
    out[0] = q8(c.r); out[1] = q8(c.g); out[2] = q8(c.b); out[3] = q8(c.a);
}

// Memory byte order <-> logical channel order.
void loadBGRA(const uint8_t *p, int out[4]) { out[0] = p[2]; out[1] = p[1]; out[2] = p[0]; out[3] = p[3]; }
void loadRGBA(const uint8_t *p, int out[4]) { for (int i = 0; i < 4; ++i) out[i] = p[i]; }
void storeBGRA(const int in[4], uint8_t *p) {
    p[0] = (uint8_t)in[2]; p[1] = (uint8_t)in[1]; p[2] = (uint8_t)in[0]; p[3] = (uint8_t)in[3];
}

struct FetchParams { uint32_t mul[4]; uint32_t add[4]; };

FetchParams fetchParams(uint32_t seed) {
    FetchParams p;
    for (uint32_t ch = 0; ch < 4; ++ch) {
        uint32_t h = hash32(seed * 4u + ch + 0x9e3779b9U);
        p.mul[ch] = (h & 0xfeU) | 1U;  // odd multiplier: bijective mod 256
        p.add[ch] = (h >> 8) & 0xffU;
    }
    return p;
}

int applyFetch(int v, const FetchParams &p, int ch) {
    return (int)(((uint32_t)v * p.mul[ch] + p.add[ch]) & 255U);
}

// Pixel comparison accumulator.
struct Cmp {
    long long checked = 0, wrong = 0, exactMismatch = 0;
    int maxErr = 0;
    void add(const int got[4], const int exp[4], int tol) {
        int e = 0;
        for (int i = 0; i < 4; ++i) e = std::max(e, std::abs(got[i] - exp[i]));
        ++checked;
        if (e > 0) ++exactMismatch;
        if (e > tol) ++wrong;
        maxErr = std::max(maxErr, e);
    }
};

// ============================================================================
// Minimal ordered JSON tree
// ============================================================================

struct JV {
    enum Kind { Null, Bool, Num, Int, Str, Arr, Obj };
    Kind k = Null;
    bool b = false;
    double d = 0;
    long long i = 0;
    std::string s;
    std::vector<JV> a;
    std::vector<std::pair<std::string, JV>> o;

    static JV null() { return JV(); }
    static JV boolean(bool v) { JV j; j.k = Bool; j.b = v; return j; }
    static JV num(double v) { JV j; if (std::isfinite(v)) { j.k = Num; j.d = v; } return j; }
    static JV integer(long long v) { JV j; j.k = Int; j.i = v; return j; }
    static JV str(const std::string &v) { JV j; j.k = Str; j.s = v; return j; }
    static JV array() { JV j; j.k = Arr; return j; }
    static JV object() { JV j; j.k = Obj; return j; }
    JV &set(const std::string &key, JV v) { o.emplace_back(key, std::move(v)); return *this; }
    JV &push(JV v) { a.push_back(std::move(v)); return *this; }
    bool scalar() const { return k != Arr && k != Obj; }

    static void escape(std::string &out, const std::string &str) {
        out += '"';
        for (unsigned char c : str) {
            if (c == '"' || c == '\\') { out += '\\'; out += (char)c; }
            else if (c == '\n') out += "\\n";
            else if (c < 0x20) { char buf[8]; snprintf(buf, sizeof buf, "\\u%04x", c); out += buf; }
            else out += (char)c;
        }
        out += '"';
    }

    void write(std::string &out, int ind) const {
        switch (k) {
        case Null: out += "null"; break;
        case Bool: out += b ? "true" : "false"; break;
        case Int: out += std::to_string(i); break;
        case Num: { char buf[40]; snprintf(buf, sizeof buf, "%.6g", d); out += buf; } break;
        case Str: escape(out, s); break;
        case Arr: {
            bool flat = std::all_of(a.begin(), a.end(), [](const JV &e) { return e.scalar(); });
            if (a.empty()) { out += "[]"; break; }
            if (flat) {
                out += '[';
                for (size_t n = 0; n < a.size(); ++n) { if (n) out += ", "; a[n].write(out, ind); }
                out += ']';
                break;
            }
            out += "[\n";
            for (size_t n = 0; n < a.size(); ++n) {
                out.append((size_t)ind + 2, ' ');
                a[n].write(out, ind + 2);
                out += n + 1 < a.size() ? ",\n" : "\n";
            }
            out.append((size_t)ind, ' ');
            out += ']';
        } break;
        case Obj: {
            if (o.empty()) { out += "{}"; break; }
            out += "{\n";
            for (size_t n = 0; n < o.size(); ++n) {
                out.append((size_t)ind + 2, ' ');
                escape(out, o[n].first);
                out += ": ";
                o[n].second.write(out, ind + 2);
                out += n + 1 < o.size() ? ",\n" : "\n";
            }
            out.append((size_t)ind, ' ');
            out += '}';
        } break;
        }
    }
};

// ============================================================================
// Statistics (nearest-rank percentiles on the full sample)
// ============================================================================

struct Stats {
    size_t n = 0;
    double p50 = NAN, p95 = NAN, p99 = NAN, mean = NAN, min = NAN, max = NAN;
};

Stats computeStats(std::vector<double> v) {
    Stats s;
    v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return !std::isfinite(x); }), v.end());
    s.n = v.size();
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    auto rank = [&](double p) {
        size_t r = (size_t)std::ceil(p / 100.0 * (double)v.size());
        return v[std::min(std::max<size_t>(r, 1), v.size()) - 1];
    };
    double sum = 0;
    for (double x : v) sum += x;
    s.p50 = rank(50); s.p95 = rank(95); s.p99 = rank(99);
    s.mean = sum / (double)v.size();
    s.min = v.front(); s.max = v.back();
    return s;
}

JV statsJson(const Stats &s) {
    if (s.n == 0) return JV::null();
    JV j = JV::object();
    j.set("n", JV::integer((long long)s.n)).set("p50", JV::num(s.p50)).set("p95", JV::num(s.p95))
     .set("p99", JV::num(s.p99)).set("mean", JV::num(s.mean)).set("min", JV::num(s.min))
     .set("max", JV::num(s.max));
    return j;
}

// ============================================================================
// Metal context and helpers
// ============================================================================

struct Config {
    int iters = 60;
    int warmup = 5;
    std::vector<std::string> only;
    std::string jsonPath;
};

struct Ctx {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    id<MTLLibrary> lib;
    id<MTLRenderPipelineState> pBlend;        // BGRA8, fixed-function 50% blend
    id<MTLRenderPipelineState> pBlendDepth;   // same + Depth32Float attachment
    id<MTLRenderPipelineState> pOpaque;       // BGRA8, no blending
    id<MTLRenderPipelineState> pFetch;        // BGRA8, [[color(0)]] affine blend
    id<MTLRenderPipelineState> pBlur;         // RGBA8, box blur
    id<MTLRenderPipelineState> pOrder;        // BGRA8, single-draw order test
    id<MTLRenderPipelineState> pOrderAdd;     // BGRA8, the same triangles, dst + src
    id<MTLRenderPipelineState> pQuad;         // BGRA8, premultiplied blend (compositor scenarios)
    id<MTLRenderPipelineState> pGlassBlur;    // BGRA8, blur of a captured region
    id<MTLDepthStencilState> dsLessEqual;
};

enum class BlendMode { None, HalfSrcAlpha, Premultiplied, Add };

id<MTLFunction> function(Ctx &c, const char *name) {
    id<MTLFunction> f = [c.lib newFunctionWithName:@(name)];
    if (!f) fail(std::string("missing shader function ") + name);
    return f;
}

id<MTLRenderPipelineState> makePipeline(Ctx &c, const char *vs, const char *fs, MTLPixelFormat color,
                                        BlendMode blend, MTLPixelFormat depth = MTLPixelFormatInvalid) {
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.label = @(fs);
    d.vertexFunction = function(c, vs);
    d.fragmentFunction = function(c, fs);
    d.colorAttachments[0].pixelFormat = color;
    if (blend == BlendMode::HalfSrcAlpha) {
        MTLRenderPipelineColorAttachmentDescriptor *ca = d.colorAttachments[0];
        ca.blendingEnabled = YES;
        ca.rgbBlendOperation = MTLBlendOperationAdd;
        ca.alphaBlendOperation = MTLBlendOperationAdd;
        ca.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
        ca.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        ca.sourceAlphaBlendFactor = MTLBlendFactorZero;   // keep destination alpha
        ca.destinationAlphaBlendFactor = MTLBlendFactorOne;
    }
    if (blend == BlendMode::Premultiplied) {
        MTLRenderPipelineColorAttachmentDescriptor *ca = d.colorAttachments[0];
        ca.blendingEnabled = YES;
        ca.sourceRGBBlendFactor = ca.sourceAlphaBlendFactor = MTLBlendFactorOne;
        ca.destinationRGBBlendFactor = ca.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    }
    if (blend == BlendMode::Add) {
        MTLRenderPipelineColorAttachmentDescriptor *ca = d.colorAttachments[0];
        ca.blendingEnabled = YES;
        ca.sourceRGBBlendFactor = ca.sourceAlphaBlendFactor = MTLBlendFactorOne;
        ca.destinationRGBBlendFactor = ca.destinationAlphaBlendFactor = MTLBlendFactorOne;
    }
    d.depthAttachmentPixelFormat = depth;
    NSError *err = nil;
    id<MTLRenderPipelineState> p = [c.dev newRenderPipelineStateWithDescriptor:d error:&err];
    if (!p) fail(std::string("pipeline ") + fs, err);
    return p;
}

void initContext(Ctx &c) {
    c.dev = MTLCreateSystemDefaultDevice();
    if (!c.dev) fail("MTLCreateSystemDefaultDevice returned nil");
    c.q = [c.dev newCommandQueue];
    if (!c.q) fail("newCommandQueue returned nil");
    MTLCompileOptions *opt = [MTLCompileOptions new];
    opt.mathMode = MTLMathModeSafe;  // IEEE behaviour so CPU references stay exact
    NSError *err = nil;
    c.lib = [c.dev newLibraryWithSource:@(kShaderSource) options:opt error:&err];
    if (!c.lib) fail("shader compile", err);
    const MTLPixelFormat bgra = MTLPixelFormatBGRA8Unorm;
    c.pBlend = makePipeline(c, "fs_tri_vs", "const_fs", bgra, BlendMode::HalfSrcAlpha);
    c.pBlendDepth = makePipeline(c, "fs_tri_vs", "const_fs", bgra, BlendMode::HalfSrcAlpha,
                                 MTLPixelFormatDepth32Float);
    c.pOpaque = makePipeline(c, "fs_tri_vs", "const_fs", bgra, BlendMode::None);
    c.pFetch = makePipeline(c, "fs_tri_vs", "fetch_affine_fs", bgra, BlendMode::None);
    c.pBlur = makePipeline(c, "fs_tri_vs", "blur_fs", MTLPixelFormatRGBA8Unorm, BlendMode::None);
    c.pOrder = makePipeline(c, "order_vs", "order_fs", bgra, BlendMode::None);
    c.pOrderAdd = makePipeline(c, "order_vs", "order_add_fs", bgra, BlendMode::Add);
    c.pQuad = makePipeline(c, "quad_vs", "quad_fs", bgra, BlendMode::Premultiplied);
    c.pGlassBlur = makePipeline(c, "fs_tri_vs", "glass_blur_fs", bgra, BlendMode::None);
    MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
    dd.depthCompareFunction = MTLCompareFunctionLessEqual;
    dd.depthWriteEnabled = YES;
    c.dsLessEqual = [c.dev newDepthStencilStateWithDescriptor:dd];
    if (!c.dsLessEqual) fail("depth stencil state");
}

id<MTLTexture> makeTexture(Ctx &c, MTLPixelFormat fmt, NSUInteger w, NSUInteger h, MTLTextureUsage usage) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h
                                                                              mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = usage;
    id<MTLTexture> t = [c.dev newTextureWithDescriptor:td];
    if (!t) fail("newTextureWithDescriptor " + std::to_string(w) + "x" + std::to_string(h));
    return t;
}

id<MTLBuffer> makeBuffer(Ctx &c, size_t len) {
    id<MTLBuffer> b = [c.dev newBufferWithLength:len options:MTLResourceStorageModeShared];
    if (!b) fail("newBufferWithLength " + std::to_string(len));
    return b;
}

// Linear (buffer-backed) BGRA8 texture usable as a render target.
id<MTLTexture> makeLinearTexture(id<MTLBuffer> buf, NSUInteger w, NSUInteger h, size_t offset, size_t bpr) {
    MTLTextureDescriptor *td =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:w height:h
                                                       mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> t = [buf newTextureWithDescriptor:td offset:offset bytesPerRow:bpr];
    if (!t) fail("MTLBuffer newTextureWithDescriptor:offset:bytesPerRow: returned nil");
    return t;
}

size_t linearAlignment(Ctx &c) {
    return std::max<size_t>([c.dev minimumLinearTextureAlignmentForPixelFormat:MTLPixelFormatBGRA8Unorm], 16);
}

MTLRenderPassDescriptor *colorPass(id<MTLTexture> t, MTLLoadAction load, MTLStoreAction store,
                                   RGBA clear = RGBA{0, 0, 0, 1}) {
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = t;
    rp.colorAttachments[0].loadAction = load;
    rp.colorAttachments[0].storeAction = store;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(clear.r, clear.g, clear.b, clear.a);
    return rp;
}

void blitBufferToTexture(id<MTLCommandBuffer> cb, id<MTLBuffer> b, size_t bpr, id<MTLTexture> t, MTLOrigin o,
                         MTLSize s) {
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:b sourceOffset:0 sourceBytesPerRow:bpr sourceBytesPerImage:bpr * s.height sourceSize:s
             toTexture:t destinationSlice:0 destinationLevel:0 destinationOrigin:o];
    [bl endEncoding];
}

void blitTextureToBuffer(id<MTLCommandBuffer> cb, id<MTLTexture> t, MTLOrigin o, MTLSize s, id<MTLBuffer> b,
                         size_t offset, size_t bpr) {
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:o sourceSize:s toBuffer:b
        destinationOffset:offset destinationBytesPerRow:bpr destinationBytesPerImage:bpr * s.height];
    [bl endEncoding];
}

void checkCompleted(id<MTLCommandBuffer> cb, const char *what) {
    if (cb.status != MTLCommandBufferStatusCompleted)
        fail(std::string("command buffer failed (") + what + ", status " + std::to_string((long)cb.status) + ")",
             cb.error);
}

void submitWait(id<MTLCommandBuffer> cb, const char *what) {
    [cb commit];
    [cb waitUntilCompleted];
    checkCompleted(cb, what);
}

// ============================================================================
// Timed loop
// ============================================================================

struct Sample {
    double encodeMs = 0, wallMs = 0;
    double gpuMs = NAN;  // NAN -> null (GPUStartTime or GPUEndTime was 0)
};

using EncodeFn = std::function<void(id<MTLCommandBuffer>)>;

std::vector<Sample> runTimed(Ctx &c, const Config &cfg, const EncodeFn &encode) {
    for (int i = 0; i < cfg.warmup; ++i) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [c.q commandBuffer];
            encode(cb);
            submitWait(cb, "warmup");
        }
    }
    std::vector<Sample> out;
    out.reserve((size_t)cfg.iters);
    for (int i = 0; i < cfg.iters; ++i) {
        @autoreleasepool {
            uint64_t t0 = mach_absolute_time();
            id<MTLCommandBuffer> cb = [c.q commandBuffer];
            encode(cb);
            uint64_t t1 = mach_absolute_time();
            [cb commit];
            [cb waitUntilCompleted];
            uint64_t t2 = mach_absolute_time();
            checkCompleted(cb, "timed iteration");
            Sample s;
            s.encodeMs = (double)(t1 - t0) * g_tick_ms;
            s.wallMs = (double)(t2 - t1) * g_tick_ms;
            CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
            if (gs != 0 && ge != 0) s.gpuMs = (ge - gs) * 1000.0;
            out.push_back(s);
        }
    }
    return out;
}

// ============================================================================
// Scenario plumbing
// ============================================================================

struct Result {
    std::string name, desc;
    bool timed = false;
    std::vector<Sample> samples;
    bool ran = false, pass = false;
    std::string error;
    JV correctness = JV::object();
    std::string verdict;  // one-line human summary of the correctness check
};

struct Scenario {
    virtual ~Scenario() = default;
    virtual const char *name() const = 0;
    virtual const char *desc() const = 0;
    virtual void setup(Ctx &c) = 0;  // create every GPU object used by run()
    virtual void run(Ctx &c, const Config &cfg, Result &r) = 0;
};

std::string fmtCount(long long bad, long long total) { return std::to_string(bad) + "/" + std::to_string(total); }

void drawFullScreen(id<MTLRenderCommandEncoder> e) {
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
}

// ----------------------------------------------------------------------------
// A. pass_fusion_plain_1k
// ----------------------------------------------------------------------------

struct PassFusionPlain1k : Scenario {
    static constexpr int W = 1024, H = 1024;
    id<MTLTexture> target;
    id<MTLBuffer> readback;
    MTLRenderPassDescriptor *rp[4];
    RGBA clear = {51 / 255.f, 102 / 255.f, 153 / 255.f, 1.f};
    RGBA col[4] = {{mid8(200), mid8(30), mid8(90), 0.5f},
                   {mid8(10), mid8(220), mid8(140), 0.5f},
                   {mid8(128), mid8(64), mid8(250), 0.5f},
                   {mid8(77), mid8(180), mid8(5), 0.5f}};

    const char *name() const override { return "pass_fusion_plain_1k"; }
    const char *desc() const override {
        return "1024x1024 BGRA8 private target, 4 render passes (Clear+Store, then Load+Store x3) in one "
               "command buffer, one full-screen fixed-function 50% blend draw per pass";
    }
    void setup(Ctx &c) override {
        target = makeTexture(c, MTLPixelFormatBGRA8Unorm, W, H, MTLTextureUsageRenderTarget);
        readback = makeBuffer(c, (size_t)W * H * 4);
        for (int k = 0; k < 4; ++k)
            rp[k] = colorPass(target, k == 0 ? MTLLoadActionClear : MTLLoadActionLoad, MTLStoreActionStore, clear);
    }
    void encode(Ctx &c, id<MTLCommandBuffer> cb) {
        for (int k = 0; k < 4; ++k) {
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp[k]];
            [e setRenderPipelineState:c.pBlend];
            [e setFragmentBytes:&col[k] length:sizeof(RGBA) atIndex:0];
            drawFullScreen(e);
            [e endEncoding];
        }
    }
    void run(Ctx &c, const Config &cfg, Result &r) override {
        r.timed = true;
        r.samples = runTimed(c, cfg, [&](id<MTLCommandBuffer> cb) { encode(c, cb); });
        // The target still holds the last timed iteration's result.
        id<MTLCommandBuffer> cb = [c.q commandBuffer];
        blitTextureToBuffer(cb, target, MTLOriginMake(0, 0, 0), MTLSizeMake(W, H, 1), readback, 0, W * 4);
        submitWait(cb, "readback");
        int exp[4];
        clearToBytes(clear, exp);
        for (const RGBA &k : col) {
            exp[0] = blendHalf(exp[0], k.r); exp[1] = blendHalf(exp[1], k.g); exp[2] = blendHalf(exp[2], k.b);
        }
        Cmp cmp;
        const uint8_t *px = (const uint8_t *)readback.contents;
        for (int i = 0; i < W * H; ++i) { int got[4]; loadBGRA(px + i * 4, got); cmp.add(got, exp, 2); }
        r.pass = cmp.wrong == 0;
        r.correctness.set("checked_pixels", JV::integer(cmp.checked)).set("wrong_pixels", JV::integer(cmp.wrong))
            .set("max_abs_err", JV::integer(cmp.maxErr)).set("tolerance", JV::integer(2))
            .set("expected_rgba", JV::array().push(JV::integer(exp[0])).push(JV::integer(exp[1]))
                                      .push(JV::integer(exp[2])).push(JV::integer(exp[3])));
        r.verdict = "wrong " + fmtCount(cmp.wrong, cmp.checked) + " px, max_err " + std::to_string(cmp.maxErr);
    }
};

// ----------------------------------------------------------------------------
// B. fetch_blend_heavy
// ----------------------------------------------------------------------------

struct FetchBlendHeavy : Scenario {
    static constexpr int W = 1280, H = 720, DRAWS = 64;
    id<MTLTexture> target;
    id<MTLBuffer> seed, readback;
    MTLRenderPassDescriptor *rp;
    FetchParams params[DRAWS];

    const char *name() const override { return "fetch_blend_heavy"; }
    const char *desc() const override {
        return "1280x720 BGRA8 private target, one Load+Store pass with 64 full-screen draws whose fragment "
               "shader reads [[color(0)]] and writes a per-draw affine map (mod 256) of it";
    }
    static void seedPixel(int x, int y, int out[4]) {
        out[0] = (x * 5 + y * 3) & 255;
        out[1] = (((x >> 4) + (y >> 4)) & 1) ? 220 : 35;
        out[2] = (x ^ (y * 7)) & 255;
        out[3] = 128 + ((x + y) & 127);
    }
    void setup(Ctx &c) override {
        target = makeTexture(c, MTLPixelFormatBGRA8Unorm, W, H, MTLTextureUsageRenderTarget);
        seed = makeBuffer(c, (size_t)W * H * 4);
        readback = makeBuffer(c, (size_t)W * H * 4);
        uint8_t *p = (uint8_t *)seed.contents;
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) { int v[4]; seedPixel(x, y, v); storeBGRA(v, p + ((size_t)y * W + x) * 4); }
        rp = colorPass(target, MTLLoadActionLoad, MTLStoreActionStore);
        for (int i = 0; i < DRAWS; ++i) params[i] = fetchParams((uint32_t)i + 1000);
    }
    void encodeSeed(id<MTLCommandBuffer> cb) {
        blitBufferToTexture(cb, seed, W * 4, target, MTLOriginMake(0, 0, 0), MTLSizeMake(W, H, 1));
    }
    void encode(Ctx &c, id<MTLCommandBuffer> cb) {
        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
        [e setRenderPipelineState:c.pFetch];
        for (int i = 0; i < DRAWS; ++i) {
            [e setFragmentBytes:&params[i] length:sizeof(FetchParams) atIndex:0];
            drawFullScreen(e);
        }
        [e endEncoding];
    }
    void run(Ctx &c, const Config &cfg, Result &r) override {
        id<MTLCommandBuffer> cb0 = [c.q commandBuffer];
        encodeSeed(cb0);
        submitWait(cb0, "seed");
        r.timed = true;
        r.samples = runTimed(c, cfg, [&](id<MTLCommandBuffer> cb) { encode(c, cb); });
        // Verification: fresh seed, one iteration, readback (one untimed command buffer).
        id<MTLCommandBuffer> cb = [c.q commandBuffer];
        encodeSeed(cb);
        encode(c, cb);
        blitTextureToBuffer(cb, target, MTLOriginMake(0, 0, 0), MTLSizeMake(W, H, 1), readback, 0, W * 4);
        submitWait(cb, "verification");
        // Each channel's result depends only on its seed value: precompute a LUT.
        int lut[4][256];
        for (int ch = 0; ch < 4; ++ch)
            for (int v = 0; v < 256; ++v) {
                int x = v;
                for (int i = 0; i < DRAWS; ++i) x = applyFetch(x, params[i], ch);
                lut[ch][v] = x;
            }
        Cmp cmp;
        const uint8_t *px = (const uint8_t *)readback.contents;
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                int s[4], exp[4], got[4];
                seedPixel(x, y, s);
                for (int ch = 0; ch < 4; ++ch) exp[ch] = lut[ch][s[ch]];
                loadBGRA(px + ((size_t)y * W + x) * 4, got);
                cmp.add(got, exp, 3);
            }
        r.pass = cmp.wrong == 0;
        r.correctness.set("checked_pixels", JV::integer(cmp.checked)).set("wrong_pixels", JV::integer(cmp.wrong))
            .set("exact_mismatch_pixels", JV::integer(cmp.exactMismatch))
            .set("max_abs_err", JV::integer(cmp.maxErr)).set("tolerance", JV::integer(3));
        r.verdict = "wrong " + fmtCount(cmp.wrong, cmp.checked) + " px (exact mismatch " +
                    std::to_string(cmp.exactMismatch) + "), max_err " + std::to_string(cmp.maxErr);
    }
};

// ----------------------------------------------------------------------------
// C. blur_chain_offscreen
// ----------------------------------------------------------------------------

struct BlurChainOffscreen : Scenario {
    static constexpr int W = 3048, H = 2032, PASSES = 7, CROP = 64;
    struct BlurParams { float step[2]; float invSize[2]; int32_t radius; float invCount; };
    id<MTLTexture> tex[2];
    id<MTLBuffer> seed, readback;
    MTLRenderPassDescriptor *rpTo[2];
    BlurParams params[PASSES];
    static int radius(int p) { return 1 + p / 2; }  // 1,1,2,2,3,3,4
    static int margin() {
        int m = 0;
        for (int p = 0; p < PASSES; ++p) m += radius(p);
        return m + 2;  // 18
    }
    // Crops checked: one in the interior (as described) and one in the
    // bottom-right corner (exercises clamp-to-edge).
    const int crops[2][2] = {{1500, 1000}, {W - CROP, H - CROP}};

    const char *name() const override { return "blur_chain_offscreen"; }
    const char *desc() const override {
        return "two 3048x2032 RGBA8 private textures ping-pong, 7 render passes per command buffer, separable "
               "box blur alternating H/V with radius 1,1,2,2,3,3,4 (nearest, clamp-to-edge)";
    }
    static void seedPixel(int x, int y, int out[4]) {
        uint32_t h = hash32((uint32_t)y * 4096u + (uint32_t)x);
        out[0] = (int)(h & 255);
        out[1] = (int)((h >> 8) & 255);
        out[2] = (x * 255) / (W - 1);
        out[3] = (((x >> 3) + (y >> 3)) & 1) ? 255 : 64;
    }
    void setup(Ctx &c) override {
        for (auto &t : tex)
            t = makeTexture(c, MTLPixelFormatRGBA8Unorm, W, H, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
        seed = makeBuffer(c, (size_t)W * H * 4);
        readback = makeBuffer(c, (size_t)CROP * CROP * 4 * 2);
        uint8_t *p = (uint8_t *)seed.contents;
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                int v[4];
                seedPixel(x, y, v);
                for (int ch = 0; ch < 4; ++ch) p[((size_t)y * W + x) * 4 + ch] = (uint8_t)v[ch];
            }
        for (int i = 0; i < 2; ++i) rpTo[i] = colorPass(tex[i], MTLLoadActionDontCare, MTLStoreActionStore);
        for (int p = 0; p < PASSES; ++p) {
            int r = radius(p);
            params[p] = BlurParams{{p % 2 == 0 ? 1.f : 0.f, p % 2 == 0 ? 0.f : 1.f},
                                   {1.f / W, 1.f / H}, r, 1.f / (float)(2 * r + 1)};
        }
    }
    void encode(Ctx &c, id<MTLCommandBuffer> cb) {
        for (int p = 0; p < PASSES; ++p) {
            int src = p % 2, dst = 1 - src;  // pass 0 reads tex[0], the last pass writes tex[1]
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rpTo[dst]];
            [e setRenderPipelineState:c.pBlur];
            [e setFragmentTexture:tex[src] atIndex:0];
            [e setFragmentBytes:&params[p] length:sizeof(BlurParams) atIndex:0];
            drawFullScreen(e);
            [e endEncoding];
        }
    }
    void encodeSeed(id<MTLCommandBuffer> cb) {
        blitBufferToTexture(cb, seed, W * 4, tex[0], MTLOriginMake(0, 0, 0), MTLSizeMake(W, H, 1));
    }
    // CPU reference for one crop: run the 7 passes over the crop plus margin.
    // Indices clamp to the region; where the region meets the image edge this
    // is exactly clamp-to-edge, elsewhere the margin absorbs the error.
    std::vector<int> reference(int cx, int cy) const {
        const int m = margin();
        const int rx0 = std::max(0, cx - m), rx1 = std::min(W, cx + CROP + m);
        const int ry0 = std::max(0, cy - m), ry1 = std::min(H, cy + CROP + m);
        const int rw = rx1 - rx0, rh = ry1 - ry0;
        std::vector<int> cur((size_t)rw * rh * 4), nxt(cur.size());
        for (int y = 0; y < rh; ++y)
            for (int x = 0; x < rw; ++x) seedPixel(rx0 + x, ry0 + y, &cur[((size_t)y * rw + x) * 4]);
        for (int p = 0; p < PASSES; ++p) {
            const int r = radius(p), n = 2 * r + 1;
            const bool horiz = p % 2 == 0;
            for (int y = 0; y < rh; ++y)
                for (int x = 0; x < rw; ++x)
                    for (int ch = 0; ch < 4; ++ch) {
                        int sum = 0;
                        for (int i = -r; i <= r; ++i) {
                            int sx = horiz ? std::clamp(x + i, 0, rw - 1) : x;
                            int sy = horiz ? y : std::clamp(y + i, 0, rh - 1);
                            sum += cur[((size_t)sy * rw + sx) * 4 + ch];
                        }
                        nxt[((size_t)y * rw + x) * 4 + ch] = (2 * sum + n) / (2 * n);  // round(sum / n), no ties (n odd)
                    }
            std::swap(cur, nxt);
        }
        std::vector<int> out((size_t)CROP * CROP * 4);
        for (int y = 0; y < CROP; ++y)
            for (int x = 0; x < CROP; ++x)
                for (int ch = 0; ch < 4; ++ch)
                    out[((size_t)y * CROP + x) * 4 + ch] =
                        cur[((size_t)(cy - ry0 + y) * rw + (cx - rx0 + x)) * 4 + ch];
        return out;
    }
    void run(Ctx &c, const Config &cfg, Result &r) override {
        id<MTLCommandBuffer> cb0 = [c.q commandBuffer];
        encodeSeed(cb0);
        submitWait(cb0, "seed");
        r.timed = true;
        r.samples = runTimed(c, cfg, [&](id<MTLCommandBuffer> cb) { encode(c, cb); });
        // Verification chain from a fresh seed.
        id<MTLCommandBuffer> cb = [c.q commandBuffer];
        encodeSeed(cb);
        encode(c, cb);
        for (int i = 0; i < 2; ++i)
            blitTextureToBuffer(cb, tex[1], MTLOriginMake((NSUInteger)crops[i][0], (NSUInteger)crops[i][1], 0),
                                MTLSizeMake(CROP, CROP, 1), readback, (size_t)i * CROP * CROP * 4, CROP * 4);
        submitWait(cb, "verification");
        const uint8_t *px = (const uint8_t *)readback.contents;
        JV list = JV::array();
        long long wrong = 0, checked = 0;
        int maxErr = 0;
        for (int i = 0; i < 2; ++i) {
            std::vector<int> ref = reference(crops[i][0], crops[i][1]);
            Cmp cmp;
            for (int p = 0; p < CROP * CROP; ++p) {
                int got[4];
                loadRGBA(px + ((size_t)i * CROP * CROP + p) * 4, got);
                cmp.add(got, &ref[(size_t)p * 4], 3);
            }
            wrong += cmp.wrong; checked += cmp.checked; maxErr = std::max(maxErr, cmp.maxErr);
            list.push(JV::object().set("x", JV::integer(crops[i][0])).set("y", JV::integer(crops[i][1]))
                          .set("w", JV::integer(CROP)).set("h", JV::integer(CROP))
                          .set("kind", JV::str(i == 0 ? "interior" : "bottom_right_corner"))
                          .set("wrong_pixels", JV::integer(cmp.wrong))
                          .set("exact_mismatch_pixels", JV::integer(cmp.exactMismatch))
                          .set("max_abs_err", JV::integer(cmp.maxErr)));
        }
        r.pass = wrong == 0;
        r.correctness.set("checked_pixels", JV::integer(checked)).set("wrong_pixels", JV::integer(wrong))
            .set("max_abs_err", JV::integer(maxErr)).set("tolerance", JV::integer(3))
            .set("reference_margin", JV::integer(margin())).set("crops", list);
        r.verdict = "wrong " + fmtCount(wrong, checked) + " px in 2 crops, max_err " + std::to_string(maxErr);
    }
};

// ----------------------------------------------------------------------------
// D. pass_fusion_matrix
// ----------------------------------------------------------------------------

struct PassFusionMatrix : Scenario {
    static constexpr int S = 64, RW = 31, RH = 29;
    // Apple GPUs apply the Clear load action and the store to every whole
    // 32x32 tile the render area touches, so the 125 pixels between 31x29 and
    // 32x32 ("halo") legitimately end up with the clear colour. Halo pixels may
    // hold the sentinel or the clear colour exactly; pixels beyond the halo
    // must keep the sentinel exactly.
    static constexpr int HALO = 32;
    id<MTLTexture> privTarget, linTarget, depth;
    id<MTLBuffer> linBuf, sentinelBuf, readback;
    size_t linBpr = 0;
    const uint8_t sentinel[4] = {0x5A, 0xA5, 0x3C, 0xC3};  // memory bytes B,G,R,A
    RGBA clear = {20 / 255.f, 200 / 255.f, 120 / 255.f, 1.f};
    RGBA col[2] = {{mid8(240), mid8(16), mid8(99), 0.5f}, {mid8(33), mid8(170), mid8(201), 0.5f}};

    const char *name() const override { return "pass_fusion_matrix"; }
    const char *desc() const override {
        return "64x64 BGRA8, 8 combos of depth x separate command buffers x linear (buffer-backed) target; "
               "pass 1 Clear+Store, pass 2 Load+Store, render area 31x29 via renderTargetWidth/Height; pixels "
               "beyond the 32x32 tile halo must keep the sentinel exactly, halo pixels sentinel or clear colour";
    }
    void setup(Ctx &c) override {
        privTarget = makeTexture(c, MTLPixelFormatBGRA8Unorm, S, S, MTLTextureUsageRenderTarget);
        linBpr = alignUp(S * 4, linearAlignment(c));
        linBuf = makeBuffer(c, linBpr * S);
        linTarget = makeLinearTexture(linBuf, S, S, 0, linBpr);
        depth = makeTexture(c, MTLPixelFormatDepth32Float, S, S, MTLTextureUsageRenderTarget);
        sentinelBuf = makeBuffer(c, (size_t)S * S * 4);
        readback = makeBuffer(c, (size_t)S * S * 4);
        uint8_t *p = (uint8_t *)sentinelBuf.contents;
        for (int i = 0; i < S * S; ++i) memcpy(p + i * 4, sentinel, 4);
    }
    void encodePass(Ctx &c, id<MTLCommandBuffer> cb, id<MTLTexture> target, bool withDepth, int pass) {
        MTLRenderPassDescriptor *rp = colorPass(target, pass == 0 ? MTLLoadActionClear : MTLLoadActionLoad,
                                                MTLStoreActionStore, clear);
        rp.renderTargetWidth = RW;
        rp.renderTargetHeight = RH;
        if (withDepth) {
            rp.depthAttachment.texture = depth;
            rp.depthAttachment.loadAction = pass == 0 ? MTLLoadActionClear : MTLLoadActionLoad;
            rp.depthAttachment.storeAction = pass == 0 ? MTLStoreActionStore : MTLStoreActionDontCare;
            rp.depthAttachment.clearDepth = 1.0;
        }
        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
        const MTLViewport vp = {0, 0, RW, RH, 0, 1};
        const MTLScissorRect sc = {0, 0, RW, RH};
        [e setViewport:vp];
        [e setScissorRect:sc];
        [e setRenderPipelineState:withDepth ? c.pBlendDepth : c.pBlend];
        if (withDepth) [e setDepthStencilState:c.dsLessEqual];
        [e setFragmentBytes:&col[pass] length:sizeof(RGBA) atIndex:0];
        drawFullScreen(e);
        [e endEncoding];
    }
    void run(Ctx &c, const Config &, Result &r) override {
        int inside[4];
        clearToBytes(clear, inside);
        for (const RGBA &k : col) {
            inside[0] = blendHalf(inside[0], k.r); inside[1] = blendHalf(inside[1], k.g);
            inside[2] = blendHalf(inside[2], k.b);
        }
        int outside[4], clearPx[4];
        loadBGRA(sentinel, outside);
        clearToBytes(clear, clearPx);
        const int hx = (int)alignUp(RW, HALO), hy = (int)alignUp(RH, HALO);
        JV combos = JV::array();
        long long wrongTotal = 0, haloClearTotal = 0;
        int maxErrTotal = 0;
        for (int m = 0; m < 8; ++m) {
            const bool withDepth = m & 4, separate = m & 2, linear = m & 1;
            id<MTLTexture> target = linear ? linTarget : privTarget;
            // Sentinel fill (untimed).
            if (linear) {
                uint8_t *p = (uint8_t *)linBuf.contents;
                for (int y = 0; y < S; ++y)
                    for (int x = 0; x < S; ++x) memcpy(p + y * linBpr + x * 4, sentinel, 4);
            } else {
                id<MTLCommandBuffer> cb = [c.q commandBuffer];
                blitBufferToTexture(cb, sentinelBuf, S * 4, privTarget, MTLOriginMake(0, 0, 0), MTLSizeMake(S, S, 1));
                submitWait(cb, "sentinel fill");
            }
            if (!separate) {
                id<MTLCommandBuffer> cb = [c.q commandBuffer];
                encodePass(c, cb, target, withDepth, 0);
                encodePass(c, cb, target, withDepth, 1);
                submitWait(cb, "matrix");
            } else {
                id<MTLCommandBuffer> cb1 = [c.q commandBuffer];
                encodePass(c, cb1, target, withDepth, 0);
                [cb1 commit];
                id<MTLCommandBuffer> cb2 = [c.q commandBuffer];
                encodePass(c, cb2, target, withDepth, 1);
                [cb2 commit];
                [cb2 waitUntilCompleted];
                [cb1 waitUntilCompleted];
                checkCompleted(cb1, "matrix pass 1");
                checkCompleted(cb2, "matrix pass 2");
            }
            const uint8_t *base;
            size_t bpr;
            if (linear) {
                base = (const uint8_t *)linBuf.contents;  // the backing memory itself
                bpr = linBpr;
            } else {
                id<MTLCommandBuffer> cb = [c.q commandBuffer];
                blitTextureToBuffer(cb, privTarget, MTLOriginMake(0, 0, 0), MTLSizeMake(S, S, 1), readback, 0, S * 4);
                submitWait(cb, "readback");
                base = (const uint8_t *)readback.contents;
                bpr = S * 4;
            }
            Cmp in, far;
            long long haloSentinel = 0, haloClear = 0, haloOther = 0;
            for (int y = 0; y < S; ++y)
                for (int x = 0; x < S; ++x) {
                    int got[4];
                    loadBGRA(base + y * bpr + x * 4, got);
                    if (x < RW && y < RH) {
                        in.add(got, inside, 2);
                    } else if (x < hx && y < hy) {
                        if (std::equal(got, got + 4, outside)) ++haloSentinel;
                        else if (std::equal(got, got + 4, clearPx)) ++haloClear;
                        else ++haloOther;
                    } else {
                        far.add(got, outside, 0);
                    }
                }
            char nm[64];
            snprintf(nm, sizeof nm, "depth%d_sepcb%d_linear%d", (int)withDepth, (int)separate, (int)linear);
            combos.push(JV::object().set("name", JV::str(nm)).set("depth", JV::boolean(withDepth))
                            .set("separate_command_buffers", JV::boolean(separate)).set("linear", JV::boolean(linear))
                            .set("wrong_inside", JV::integer(in.wrong)).set("max_abs_err_inside", JV::integer(in.maxErr))
                            .set("wrong_outside_far", JV::integer(far.wrong))
                            .set("halo_sentinel", JV::integer(haloSentinel)).set("halo_clear", JV::integer(haloClear))
                            .set("halo_other", JV::integer(haloOther)));
            wrongTotal += in.wrong + far.wrong + haloOther;
            haloClearTotal += haloClear;
            maxErrTotal = std::max({maxErrTotal, in.maxErr, far.maxErr});
        }
        r.pass = wrongTotal == 0;
        r.correctness.set("render_area", JV::str("renderTargetWidth/Height 31x29 + viewport/scissor 31x29"))
            .set("halo_granularity", JV::integer(HALO))
            .set("linear_bytes_per_row", JV::integer((long long)linBpr))
            .set("wrong_pixels", JV::integer(wrongTotal)).set("max_abs_err", JV::integer(maxErrTotal))
            .set("halo_clear_pixels", JV::integer(haloClearTotal))
            .set("tolerance_inside", JV::integer(2)).set("tolerance_outside", JV::integer(0))
            .set("combos", combos);
        r.verdict = "wrong " + std::to_string(wrongTotal) + " px over 8 combos (halo clear-colour px " +
                    std::to_string(haloClearTotal) + "), max_err " + std::to_string(maxErrTotal);
    }
};

// ----------------------------------------------------------------------------
// E. optc_boundary_sentinel / optc_rt_sentinel
// ----------------------------------------------------------------------------

struct OptcSentinel : Scenario {
    static constexpr int W = 61, H = 57;
    enum class Op { None, Blend, Fetch, Opaque };
    struct Rect { int x, y, w, h; };
    struct Step {
        MTLLoadAction load;
        Rect scissor;   // w == 0: full target
        Rect viewport;  // w == 0: full target
        Op op;
        RGBA color;
        uint32_t fetchSeed;
    };
    const bool rtMode;
    id<MTLBuffer> buf, copySrcSeed;
    id<MTLTexture> target, copySrc;
    size_t align = 0, bpr = 0, offset = 0, tail = 256, total = 0;
    RGBA clear;
    std::vector<Step> steps;
    std::vector<MTLRenderPassDescriptor *> rps;
    const Rect copyRect = {50, 46, 11, 11};  // boundary mode: blit into the bottom-right corner

    explicit OptcSentinel(bool rt) : rtMode(rt) {}
    const char *name() const override { return rtMode ? "optc_rt_sentinel" : "optc_boundary_sentinel"; }
    const char *desc() const override {
        return rtMode ? "61x57 buffer-backed BGRA8 render target with padded rows and canaries: clear-only pass, "
                        "full blend, framebuffer-fetch draws and opaque edge row/column writes; checks image and "
                        "that nothing lands outside width*4 of each row"
                      : "61x57 buffer-backed BGRA8 target with padded rows and canaries: full pass then scissored "
                        "odd-size strips and a viewport touching the right/bottom edges, plus an 11x11 blit into "
                        "the bottom-right corner; checks image and canary bytes";
    }
    static uint8_t canary(size_t i) { return (uint8_t)((hash32((uint32_t)i) >> 24) ^ 0x5A); }
    bool isCanary(size_t i) const {
        if (i < offset || i >= offset + bpr * H) return true;
        return (i - offset) % bpr >= (size_t)W * 4;
    }
    static Rect full() { return Rect{0, 0, 0, 0}; }
    static void copyPixel(int x, int y, int out[4]) {
        out[0] = (x * 13 + y * 7) & 255; out[1] = (x * y) & 255; out[2] = 255 - x; out[3] = 100 + y;
    }

    void setup(Ctx &c) override {
        align = linearAlignment(c);
        bpr = alignUp((size_t)W * 4 + 40, align);  // >= 40 padding bytes per row
        offset = alignUp(256, align);
        total = offset + bpr * H + tail;
        buf = makeBuffer(c, total);
        target = makeLinearTexture(buf, W, H, offset, bpr);
        if (!rtMode) {
            clear = {20 / 255.f, 40 / 255.f, 60 / 255.f, 1.f};
            steps = {
                {MTLLoadActionClear, full(), full(), Op::Blend, {mid8(200), mid8(100), mid8(30), 0.5f}, 0},
                {MTLLoadActionLoad, {48, 0, 13, H}, full(), Op::Blend, {mid8(10), mid8(250), mid8(70), 0.5f}, 0},
                {MTLLoadActionLoad, {0, 50, W, 7}, full(), Op::Blend, {mid8(130), mid8(5), mid8(220), 0.5f}, 0},
                {MTLLoadActionLoad, {59, 55, 2, 2}, full(), Op::Blend, {mid8(255), mid8(255), mid8(0), 0.5f}, 0},
                {MTLLoadActionLoad, full(), {30, 28, W - 30, H - 28}, Op::Blend, {mid8(0), mid8(90), mid8(180), 0.5f}, 0},
            };
            copySrc = makeTexture(c, MTLPixelFormatBGRA8Unorm, W, H, MTLTextureUsageShaderRead);
            copySrcSeed = makeBuffer(c, 256 * H);
            uint8_t *p = (uint8_t *)copySrcSeed.contents;
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W; ++x) { int v[4]; copyPixel(x, y, v); storeBGRA(v, p + y * 256 + x * 4); }
        } else {
            clear = {200 / 255.f, 100 / 255.f, 50 / 255.f, 1.f};
            steps = {
                {MTLLoadActionClear, full(), full(), Op::None, {0, 0, 0, 0}, 0},
                {MTLLoadActionLoad, full(), full(), Op::Blend, {mid8(17), mid8(201), mid8(99), 0.5f}, 0},
                {MTLLoadActionLoad, full(), full(), Op::Fetch, {0, 0, 0, 0}, 7},
                {MTLLoadActionLoad, {0, 0, W, 1}, full(), Op::Opaque, {12 / 255.f, 34 / 255.f, 56 / 255.f, 78 / 255.f}, 0},
                {MTLLoadActionLoad, {W - 1, 0, 1, H}, full(), Op::Opaque, {250 / 255.f, 1 / 255.f, 128 / 255.f, 1.f}, 0},
                {MTLLoadActionLoad, full(), full(), Op::Fetch, {0, 0, 0, 0}, 8},
            };
        }
        for (const Step &s : steps) rps.push_back(colorPass(target, s.load, MTLStoreActionStore, clear));
    }

    void encode(Ctx &c, id<MTLCommandBuffer> cb) {
        for (size_t n = 0; n < steps.size(); ++n) {
            const Step &s = steps[n];
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rps[n]];
            if (s.op != Op::None) {
                Rect vp = s.viewport.w ? s.viewport : Rect{0, 0, W, H};
                Rect sc = s.scissor.w ? s.scissor : Rect{0, 0, W, H};
                const MTLViewport mv = {(double)vp.x, (double)vp.y, (double)vp.w, (double)vp.h, 0, 1};
                const MTLScissorRect ms = {(NSUInteger)sc.x, (NSUInteger)sc.y, (NSUInteger)sc.w, (NSUInteger)sc.h};
                [e setViewport:mv];
                [e setScissorRect:ms];
                if (s.op == Op::Fetch) {
                    FetchParams fp = fetchParams(s.fetchSeed);
                    [e setRenderPipelineState:c.pFetch];
                    [e setFragmentBytes:&fp length:sizeof fp atIndex:0];
                } else {
                    [e setRenderPipelineState:s.op == Op::Blend ? c.pBlend : c.pOpaque];
                    [e setFragmentBytes:&s.color length:sizeof(RGBA) atIndex:0];
                }
                drawFullScreen(e);
            }
            [e endEncoding];
        }
        if (!rtMode) {
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            MTLOrigin o = MTLOriginMake((NSUInteger)copyRect.x, (NSUInteger)copyRect.y, 0);
            [bl copyFromTexture:copySrc sourceSlice:0 sourceLevel:0 sourceOrigin:o
                     sourceSize:MTLSizeMake((NSUInteger)copyRect.w, (NSUInteger)copyRect.h, 1)
                      toTexture:target destinationSlice:0 destinationLevel:0 destinationOrigin:o];
            [bl endEncoding];
        }
    }

    // CPU model of the same steps, logical RGBA per pixel.
    std::vector<int> reference() const {
        std::vector<int> img((size_t)W * H * 4, 0);
        for (const Step &s : steps) {
            if (s.load == MTLLoadActionClear) {
                int v[4];
                clearToBytes(clear, v);
                for (int i = 0; i < W * H; ++i) memcpy(&img[(size_t)i * 4], v, sizeof v);
            }
            if (s.op == Op::None) continue;
            Rect vp = s.viewport.w ? s.viewport : Rect{0, 0, W, H};
            Rect sc = s.scissor.w ? s.scissor : Rect{0, 0, W, H};
            int x0 = std::max(vp.x, sc.x), x1 = std::min(vp.x + vp.w, sc.x + sc.w);
            int y0 = std::max(vp.y, sc.y), y1 = std::min(vp.y + vp.h, sc.y + sc.h);
            FetchParams fp = fetchParams(s.fetchSeed);
            for (int y = y0; y < y1; ++y)
                for (int x = x0; x < x1; ++x) {
                    int *p = &img[((size_t)y * W + x) * 4];
                    if (s.op == Op::Blend) {
                        p[0] = blendHalf(p[0], s.color.r); p[1] = blendHalf(p[1], s.color.g);
                        p[2] = blendHalf(p[2], s.color.b);
                    } else if (s.op == Op::Opaque) {
                        clearToBytes(s.color, p);
                    } else {
                        for (int ch = 0; ch < 4; ++ch) p[ch] = applyFetch(p[ch], fp, ch);
                    }
                }
        }
        if (!rtMode)
            for (int y = copyRect.y; y < copyRect.y + copyRect.h; ++y)
                for (int x = copyRect.x; x < copyRect.x + copyRect.w; ++x) copyPixel(x, y, &img[((size_t)y * W + x) * 4]);
        return img;
    }

    void run(Ctx &c, const Config &, Result &r) override {
        if (!rtMode) {
            id<MTLCommandBuffer> cb = [c.q commandBuffer];
            blitBufferToTexture(cb, copySrcSeed, 256, copySrc, MTLOriginMake(0, 0, 0), MTLSizeMake(W, H, 1));
            submitWait(cb, "copy source seed");
        }
        // Canary + image fill (untimed; image bytes get a value no step produces by accident).
        uint8_t *p = (uint8_t *)buf.contents;
        for (size_t i = 0; i < total; ++i) p[i] = isCanary(i) ? canary(i) : 0xEE;
        id<MTLCommandBuffer> cb = [c.q commandBuffer];
        encode(c, cb);
        submitWait(cb, name());
        long long canaryTotal = 0, canaryBad = 0, firstBad = -1;
        for (size_t i = 0; i < total; ++i) {
            if (!isCanary(i)) continue;
            ++canaryTotal;
            if (p[i] != canary(i)) { ++canaryBad; if (firstBad < 0) firstBad = (long long)i; }
        }
        std::vector<int> ref = reference();
        Cmp cmp;
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                int got[4];
                loadBGRA(p + offset + y * bpr + x * 4, got);
                cmp.add(got, &ref[((size_t)y * W + x) * 4], 2);
            }
        r.pass = canaryBad == 0 && cmp.wrong == 0;
        r.correctness.set("width", JV::integer(W)).set("height", JV::integer(H))
            .set("bytes_per_row", JV::integer((long long)bpr)).set("texture_offset", JV::integer((long long)offset))
            .set("tail_bytes", JV::integer((long long)tail)).set("linear_alignment", JV::integer((long long)align))
            .set("canary", JV::str(fmtCount(canaryBad, canaryTotal)))
            .set("canary_corrupted", JV::integer(canaryBad)).set("canary_total", JV::integer(canaryTotal))
            .set("first_corrupted_offset", firstBad < 0 ? JV::null() : JV::integer(firstBad))
            .set("checked_pixels", JV::integer(cmp.checked)).set("wrong_pixels", JV::integer(cmp.wrong))
            .set("max_abs_err", JV::integer(cmp.maxErr)).set("tolerance", JV::integer(2))
            .set("render_passes", JV::integer((long long)steps.size()));
        r.verdict = "canary " + fmtCount(canaryBad, canaryTotal) + " corrupted, wrong " +
                    fmtCount(cmp.wrong, cmp.checked) + " px, max_err " + std::to_string(cmp.maxErr);
    }
};

// ----------------------------------------------------------------------------
// F. fetch_blend_order
// ----------------------------------------------------------------------------

struct FetchBlendOrder : Scenario {
    static constexpr int S = 512, TRIS = 256, REPS = 5;
    struct Tri { int x[3], y[3]; };
    std::vector<Tri> tris;
    id<MTLTexture> target;
    id<MTLBuffer> posBuf, colBuf, readback;
    MTLRenderPassDescriptor *rp;
    RGBA clear = {40 / 255.f, 80 / 255.f, 120 / 255.f, 1.f};
    std::vector<RGBA> cols;

    const char *name() const override { return "fetch_blend_order"; }
    const char *desc() const override {
        return "512x512 BGRA8, one pass, ONE draw of 256 large overlapping right triangles, programmable blend "
               "out = fb*0.5 + c_tri*0.5; must equal applying the triangles in submission order";
    }
    void setup(Ctx &c) override {
        // Right triangles with axis-aligned legs from a corner region; vertices on
        // integer (pixel-corner) coordinates, exactly one leg length odd. Then no
        // edge passes through a pixel centre, so coverage needs no tie rule.
        uint32_t rng = 0x1234567u;
        auto rnd = [&](int lo, int hi) {
            rng = rng * 1664525u + 1013904223u;
            return lo + (int)((rng >> 8) % (uint32_t)(hi - lo + 1));
        };
        for (int t = 0; t < TRIS; ++t) {
            int corner = t & 3;
            int ox = rnd(0, 24), oy = rnd(0, 24);
            int lx = rnd(300, S - ox), ly = rnd(300, S - oy);
            bool xOdd = ((t >> 2) & 1) != 0;
            if (((lx & 1) != 0) != xOdd) lx -= 1;
            if (((ly & 1) != 0) == xOdd) ly -= 1;
            int sx = (corner & 1) ? -1 : 1, sy = (corner & 2) ? -1 : 1;
            int cx = (corner & 1) ? S - ox : ox, cy = (corner & 2) ? S - oy : oy;
            tris.push_back(Tri{{cx, cx + sx * lx, cx}, {cy, cy, cy + sy * ly}});
            cols.push_back(RGBA{mid8(rnd(0, 254)), mid8(rnd(0, 254)), mid8(rnd(0, 254)), mid8(rnd(0, 254))});
        }
        target = makeTexture(c, MTLPixelFormatBGRA8Unorm, S, S, MTLTextureUsageRenderTarget);
        posBuf = makeBuffer(c, sizeof(float) * 2 * 3 * TRIS);
        colBuf = makeBuffer(c, sizeof(RGBA) * TRIS);
        readback = makeBuffer(c, (size_t)S * S * 4);
        float *pos = (float *)posBuf.contents;
        for (int t = 0; t < TRIS; ++t)
            for (int v = 0; v < 3; ++v) { pos[(t * 3 + v) * 2] = (float)tris[t].x[v]; pos[(t * 3 + v) * 2 + 1] = (float)tris[t].y[v]; }
        memcpy(colBuf.contents, cols.data(), sizeof(RGBA) * TRIS);
        rp = colorPass(target, MTLLoadActionClear, MTLStoreActionStore, clear);
    }
    // Calls f(index of the pixel) for every pixel inside triangle t.
    template <class F> void eachPixel(int t, F f) const {
        const Tri &tr = tris[(size_t)t];
        int minx = std::min({tr.x[0], tr.x[1], tr.x[2]}), maxx = std::max({tr.x[0], tr.x[1], tr.x[2]});
        int miny = std::min({tr.y[0], tr.y[1], tr.y[2]}), maxy = std::max({tr.y[0], tr.y[1], tr.y[2]});
        long long area = (long long)(tr.x[1] - tr.x[0]) * (tr.y[2] - tr.y[0]) -
                         (long long)(tr.y[1] - tr.y[0]) * (tr.x[2] - tr.x[0]);
        for (int py = std::max(miny, 0); py < std::min(maxy, S); ++py)
            for (int px = std::max(minx, 0); px < std::min(maxx, S); ++px) {
                bool inside = true;
                for (int e = 0; e < 3; ++e) {
                    int a = e, b = (e + 1) % 3;
                    // Edge function at the pixel centre, all coordinates doubled.
                    long long ev = (long long)(2 * tr.x[b] - 2 * tr.x[a]) * (2 * py + 1 - 2 * tr.y[a]) -
                                   (long long)(2 * tr.y[b] - 2 * tr.y[a]) * (2 * px + 1 - 2 * tr.x[a]);
                    if (ev == 0) fail("fetch_blend_order: triangle edge hits a pixel centre (test bug)");
                    if ((ev > 0) != (area > 0)) { inside = false; break; }
                }
                if (inside) f((size_t)py * S + px);
            }
    }
    // Returns the expected image; also fills overlap statistics.
    std::vector<int> reference(long long &covered, int &maxOverlap) const {
        std::vector<int> img((size_t)S * S * 4);
        int c0[4];
        clearToBytes(clear, c0);
        for (int i = 0; i < S * S; ++i) memcpy(&img[(size_t)i * 4], c0, sizeof c0);
        std::vector<int> count((size_t)S * S, 0);
        for (int t = 0; t < TRIS; ++t)
            eachPixel(t, [&](size_t at) {
                int *p = &img[at * 4];
                const RGBA &k = cols[(size_t)t];
                p[0] = blendHalf(p[0], k.r); p[1] = blendHalf(p[1], k.g);
                p[2] = blendHalf(p[2], k.b); p[3] = blendHalf(p[3], k.a);
                ++count[at];
            });
        covered = 0;
        maxOverlap = 0;
        for (int n : count) { if (n) ++covered; maxOverlap = std::max(maxOverlap, n); }
        return img;
    }
    void run(Ctx &c, const Config &, Result &r) override {
        long long covered = 0;
        int maxOverlap = 0;
        std::vector<int> ref = reference(covered, maxOverlap);
        const float invHalf[2] = {2.f / S, 2.f / S};
        JV perRep = JV::array();
        long long worst = 0;
        int maxErr = 0;
        for (int rep = 0; rep < REPS; ++rep) {
            id<MTLCommandBuffer> cb = [c.q commandBuffer];
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
            [e setRenderPipelineState:c.pOrder];
            [e setVertexBuffer:posBuf offset:0 atIndex:0];
            [e setVertexBuffer:colBuf offset:0 atIndex:1];
            [e setVertexBytes:invHalf length:sizeof invHalf atIndex:2];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 * TRIS];
            [e endEncoding];
            blitTextureToBuffer(cb, target, MTLOriginMake(0, 0, 0), MTLSizeMake(S, S, 1), readback, 0, S * 4);
            submitWait(cb, "fetch_blend_order");
            Cmp cmp;
            const uint8_t *px = (const uint8_t *)readback.contents;
            for (int i = 0; i < S * S; ++i) { int got[4]; loadBGRA(px + i * 4, got); cmp.add(got, &ref[(size_t)i * 4], 2); }
            perRep.push(JV::integer(cmp.wrong));
            worst = std::max(worst, cmp.wrong);
            maxErr = std::max(maxErr, cmp.maxErr);
        }
        r.pass = worst == 0;
        r.correctness.set("triangles", JV::integer(TRIS)).set("width", JV::integer(S)).set("height", JV::integer(S))
            .set("checked_pixels", JV::integer((long long)S * S)).set("covered_pixels", JV::integer(covered))
            .set("max_overlap", JV::integer(maxOverlap)).set("reps", JV::integer(REPS))
            .set("wrong_pixels", JV::integer(worst)).set("wrong_pixels_per_rep", perRep)
            .set("max_abs_err", JV::integer(maxErr)).set("tolerance", JV::integer(2));
        r.verdict = "wrong " + fmtCount(worst, (long long)S * S) + " px (worst of " + std::to_string(REPS) +
                    " reps), max_err " + std::to_string(maxErr) + ", max overlap " + std::to_string(maxOverlap);
    }
};

// ----------------------------------------------------------------------------
// G. fetch_order_mixed
// ----------------------------------------------------------------------------

// Draws that read the framebuffer and a shape that does not, in turns in one pass. A driver may stop ordering overlapping triangles for the
// shape; then the draws before it must be done, and the next reading draw must see all of it. The reading draws between are small, because
// each layer halves what a mistake before it leaves behind.
struct FetchOrderMixed : FetchBlendOrder {
    static constexpr int W = 1080, H = 2392, X = 200, Y = 900, SHAPE = 100, FEW = 4, TURNS = 3;  // as large as a screen, drawn in S x S of it
    id<MTLBuffer> ones, linBuf;
    id<MTLTexture> targets[2];

    const char *name() const override { return "fetch_order_mixed"; }
    const char *desc() const override {
        return "1080x2392 BGRA8, private and linear; one pass: 256 triangles with out = fb*0.5 + c*0.5, then 3 times a shape of 100 overlapping "
               "triangles that add 1/255 by fixed-function blending and 4 more reading triangles; must equal submission order";
    }
    void setup(Ctx &c) override {
        FetchBlendOrder::setup(c);
        ones = makeBuffer(c, sizeof(RGBA) * TRIS);
        for (int t = 0; t < TRIS; ++t) ((RGBA *)ones.contents)[t] = RGBA{1 / 255.f, 1 / 255.f, 1 / 255.f, 1 / 255.f};
        const size_t align = linearAlignment(c), bpr = ((size_t)W * 4 + align - 1) / align * align;
        linBuf = makeBuffer(c, bpr * H);
        targets[0] = makeTexture(c, MTLPixelFormatBGRA8Unorm, W, H, MTLTextureUsageRenderTarget);
        targets[1] = makeLinearTexture(linBuf, W, H, 0, bpr);
    }
    void run(Ctx &c, const Config &, Result &r) override {
        long long covered = 0;
        int maxOverlap = 0;
        std::vector<int> ref = reference(covered, maxOverlap);
        for (int turn = 0; turn < TURNS; ++turn) {
            for (int t = 0; t < SHAPE; ++t) eachPixel(t, [&](size_t at) { for (int i = 0; i < 4; ++i) ref[at * 4 + i] = std::min(ref[at * 4 + i] + 1, 255); });
            for (int t = turn * FEW; t < (turn + 1) * FEW; ++t)
                eachPixel(t, [&](size_t at) {
                    int *p = &ref[at * 4];
                    const RGBA &k = cols[(size_t)t];
                    p[0] = blendHalf(p[0], k.r); p[1] = blendHalf(p[1], k.g); p[2] = blendHalf(p[2], k.b); p[3] = blendHalf(p[3], k.a);
                });
        }
        const float invHalf[2] = {2.f / S, 2.f / S};
        r.pass = true;
        for (int side = 0; side < 2; ++side) {
            JV perRep = JV::array(), gpuMs = JV::array();
            long long worst = 0;
            int maxErr = 0;
            double least = 1e9;
            for (int rep = 0; rep < REPS; ++rep) {
                id<MTLCommandBuffer> cb = [c.q commandBuffer];
                id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:colorPass(targets[side], MTLLoadActionClear, MTLStoreActionStore, clear)];
                [e setViewport:MTLViewport{(double)X, (double)Y, (double)S, (double)S, 0, 1}];
                [e setVertexBuffer:posBuf offset:0 atIndex:0];
                [e setVertexBytes:invHalf length:sizeof invHalf atIndex:2];
                auto draw = [&](bool reads, int from, int n) {
                    [e setRenderPipelineState:reads ? c.pOrder : c.pOrderAdd];
                    [e setVertexBuffer:reads ? colBuf : ones offset:0 atIndex:1];
                    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:(NSUInteger)from * 3 vertexCount:(NSUInteger)n * 3];
                };
                draw(true, 0, TRIS);
                for (int turn = 0; turn < TURNS; ++turn) { draw(false, 0, SHAPE); draw(true, turn * FEW, FEW); }
                [e endEncoding];
                id<MTLCommandBuffer> copy = [c.q commandBuffer];  // apart, so that the time is the pass alone
                blitTextureToBuffer(copy, targets[side], MTLOriginMake(X, Y, 0), MTLSizeMake(S, S, 1), readback, 0, S * 4);
                [cb commit];
                submitWait(copy, "fetch_order_mixed");
                checkCompleted(cb, "fetch_order_mixed");
                const double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000;
                gpuMs.push(JV::num(ms));
                least = std::min(least, ms);
                Cmp cmp;
                const uint8_t *px = (const uint8_t *)readback.contents;
                for (int i = 0; i < S * S; ++i) { int got[4]; loadBGRA(px + i * 4, got); cmp.add(got, &ref[(size_t)i * 4], 2); }
                perRep.push(JV::integer(cmp.wrong));
                worst = std::max(worst, cmp.wrong);
                maxErr = std::max(maxErr, cmp.maxErr);
            }
            r.pass = r.pass && worst == 0;
            r.correctness.set(side ? "linear" : "private", JV::object().set("wrong_pixels", JV::integer(worst)).set("wrong_pixels_per_rep", perRep)
                                                               .set("max_abs_err", JV::integer(maxErr)).set("gpu_ms", gpuMs));
            r.verdict += std::string(side ? "; linear: " : "private: ") + "wrong " + fmtCount(worst, (long long)S * S) + " px, max_err " +
                         std::to_string(maxErr) + ", " + std::to_string(least) + " ms at best";
        }
        r.correctness.set("reps", JV::integer(REPS)).set("tolerance", JV::integer(2));
    }
};

// ============================================================================
// Output
// ============================================================================

// ----------------------------------------------------------------------------
// H. compositor_*: a home-screen-like frame, with the screen buffer linear or compressed
// ----------------------------------------------------------------------------

constexpr int kScreenW = 1080, kScreenH = 2392;
constexpr size_t kScreenBpr = 4352;  // 1080 * 4 rounded up to 64 bytes

struct SharedSurface {
    IOSurfaceRef s = nullptr;
    id<MTLTexture> tex;
    ~SharedSurface() { tex = nil; if (s) CFRelease(s); }
    void create(Ctx &c, int w, int h, size_t bpr, MTLTextureUsage usage) {
        if (s) return;
        NSDictionary *props = @{
            (__bridge NSString *)kIOSurfaceWidth : @(w), (__bridge NSString *)kIOSurfaceHeight : @(h),
            (__bridge NSString *)kIOSurfaceBytesPerElement : @4, (__bridge NSString *)kIOSurfaceBytesPerRow : @(bpr),
            (__bridge NSString *)kIOSurfacePixelFormat : @(0x42475241u),  // 'BGRA'
            (__bridge NSString *)kIOSurfaceCacheMode : @(0x400),          // kIOMapWriteCombineCache, as display buffers use
        };
        s = IOSurfaceCreate((__bridge CFDictionaryRef)props);
        if (!s) fail("IOSurfaceCreate");
        tex = wrap(c, usage);
    }
    id<MTLTexture> wrap(Ctx &c, MTLTextureUsage usage) {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:IOSurfaceGetWidth(s)
                                                                                     height:IOSurfaceGetHeight(s)
                                                                                  mipmapped:NO];
        td.storageMode = MTLStorageModeShared;
        td.usage = usage;
        id<MTLTexture> t = [c.dev newTextureWithDescriptor:td iosurface:s plane:0];
        if (!t) fail("newTextureWithDescriptor:iosurface:plane: returned nil");
        return t;
    }
    void write(const std::function<void(uint8_t *, size_t)> &fn) {
        if (IOSurfaceLock(s, 0, nullptr) != 0) fail("IOSurfaceLock");
        fn((uint8_t *)IOSurfaceGetBaseAddress(s), IOSurfaceGetBytesPerRow(s));
        IOSurfaceUnlock(s, 0, nullptr);
    }
    std::vector<uint8_t> read() {
        const size_t w = IOSurfaceGetWidth(s) * 4, h = IOSurfaceGetHeight(s);
        std::vector<uint8_t> out(w * h);
        if (IOSurfaceLock(s, kIOSurfaceLockReadOnly, nullptr) != 0) fail("IOSurfaceLock");
        const uint8_t *p = (const uint8_t *)IOSurfaceGetBaseAddress(s);
        for (size_t y = 0; y < h; ++y) memcpy(&out[y * w], p + y * IOSurfaceGetBytesPerRow(s), w);
        IOSurfaceUnlock(s, kIOSurfaceLockReadOnly, nullptr);
        return out;
    }
};

struct Quad { float rect[4], uv[4], tint[4], invHalf[2], radius, mixTint; };

// Pictures and draw list of one frame, shared by all compositor scenarios.
struct CompositorScene {
    static constexpr int ATLAS = 1024, CELL = 256, GW = 540, GH = 480;  // GW x GH: half of a 1080 x 960 glass region
    struct GlassBlur { float step[2], uvOrg[2], uvScale[2]; };
    SharedSurface wall, atlas;      // linear, as layer contents are
    id<MTLTexture> glass[2];        // private
    id<MTLTexture> plain;           // private, the reference picture is drawn here and read back
    id<MTLBuffer> readback;
    std::vector<uint8_t> reference;

    static float lattice(int x, int y, int seed) { return (float)(hash32((uint32_t)(y * 8191 + x) + (uint32_t)seed * 0x9e3779b9u) & 1023u) / 1023.f; }
    static float noise(float x, float y, int seed) {
        const int xi = (int)x, yi = (int)y;
        float fx = x - (float)xi, fy = y - (float)yi;
        fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy);
        const float a = lattice(xi, yi, seed), b = lattice(xi + 1, yi, seed);
        const float d = lattice(xi, yi + 1, seed), e = lattice(xi + 1, yi + 1, seed);
        return (a + (b - a) * fx) * (1 - fy) + (d + (e - d) * fx) * fy;
    }
    // A stand-in for a photo: a gradient, soft shapes, texture down to 3 pixels and +-2 steps of sensor grain.
    static void photo(int x, int y, uint8_t *px) {
        const float g = (float)y / kScreenH;
        float v = 0, amp = 0.5f, period = 420;
        for (int o = 0; o < 6; ++o, amp *= 0.55f, period *= 0.4f) v += amp * (noise((float)x / period, (float)y / period, o) - 0.5f);
        const uint32_t h = hash32((uint32_t)(y * kScreenW + x));
        const float base[3] = {0.75f - 0.45f * g, 0.45f + 0.1f * g, 0.35f + 0.35f * g};  // b, g, r
        for (int ch = 0; ch < 3; ++ch) {
            const int grain = (int)((h >> (8 * ch)) % 5u) - 2;
            px[ch] = (uint8_t)std::clamp((int)((base[ch] + v * (0.7f + 0.2f * (float)ch)) * 255.f) + grain, 0, 255);
        }
        px[3] = 255;
    }
    static void icon(int x, int y, uint8_t *px) {
        const int cx = x / CELL, cy = y / CELL;
        const uint32_t h = hash32((uint32_t)(cy * 4 + cx) + 77u);
        const float u = (float)(x % CELL) / CELL, v = (float)(y % CELL) / CELL;
        const bool glyph = std::hypot(u - 0.5f, v - 0.5f) < 0.28f && ((x % CELL) / 24 + (y % CELL) / 40) % 3 != 0;
        for (int ch = 0; ch < 3; ++ch) {
            const float top = (float)((h >> (8 * ch)) & 255u) / 255.f;
            px[ch] = glyph ? (uint8_t)(245 - 20 * v) : (uint8_t)(255.f * (top * (1 - v) + (0.25f + 0.5f * top) * v));
        }
        px[3] = 255;
    }
    void setup(Ctx &c) {
        if (plain) return;
        wall.create(c, kScreenW, kScreenH, kScreenBpr, MTLTextureUsageShaderRead);
        atlas.create(c, ATLAS, ATLAS, ATLAS * 4, MTLTextureUsageShaderRead);
        wall.write([](uint8_t *p, size_t bpr) {
            std::vector<uint8_t> row(kScreenW * 4);  // write-combined memory: write whole rows
            for (int y = 0; y < kScreenH; ++y) {
                for (int x = 0; x < kScreenW; ++x) photo(x, y, &row[(size_t)x * 4]);
                memcpy(p + (size_t)y * bpr, row.data(), row.size());
            }
        });
        atlas.write([](uint8_t *p, size_t bpr) {
            std::vector<uint8_t> row(ATLAS * 4);
            for (int y = 0; y < ATLAS; ++y) {
                for (int x = 0; x < ATLAS; ++x) icon(x, y, &row[(size_t)x * 4]);
                memcpy(p + (size_t)y * bpr, row.data(), row.size());
            }
        });
        const MTLTextureUsage rw = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        for (auto &t : glass) t = makeTexture(c, MTLPixelFormatBGRA8Unorm, GW, GH, rw);
        plain = makeTexture(c, MTLPixelFormatBGRA8Unorm, kScreenW, kScreenH, rw);
        readback = makeBuffer(c, (size_t)kScreenW * kScreenH * 4);
    }
    void quad(id<MTLRenderCommandEncoder> e, id<MTLTexture> t, float x, float y, float w, float h, float radius,
              float u, float v, float uw, float vh, RGBA tint, float mixTint = 0) {
        Quad q = {{x, y, w, h}, {u, v, uw, vh}, {tint.r, tint.g, tint.b, tint.a}, {2.f / kScreenW, 2.f / kScreenH}, radius, mixTint};
        [e setFragmentTexture:t atIndex:0];
        [e setVertexBytes:&q length:sizeof q atIndex:0];
        [e setFragmentBytes:&q length:sizeof q atIndex:0];
        [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
    }
    void icons(id<MTLRenderCommandEncoder> e, int first, int count, float y0) {
        const RGBA one{1, 1, 1, 1}, label{0.9f, 0.9f, 0.9f, 0.9f};
        for (int i = 0; i < count; ++i) {
            const int k = first + i;
            const float x = 72.f + 252.f * (float)(i % 4), y = y0 + 290.f * (float)(i / 4);
            quad(e, atlas.tex, x, y, 180, 180, 40, (float)(k % 4) / 4, (float)(k / 4 % 4) / 4, 0.25f, 0.25f, one);
            quad(e, atlas.tex, x + 30, y + 200, 120, 26, 3, 0, 0, 0.02f, 0.02f, label, 1);
        }
    }
    id<MTLRenderCommandEncoder> screenPass(Ctx &c, id<MTLCommandBuffer> cb, id<MTLTexture> target, MTLLoadAction load) {
        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:colorPass(target, load, MTLStoreActionStore)];
        [e setRenderPipelineState:c.pQuad];
        return e;
    }
    // Reads 1080 x 960 pixels of the screen buffer from row y0 into glass[1], half size and blurred both ways.
    void capture(Ctx &c, id<MTLCommandBuffer> cb, id<MTLTexture> target, float y0) {
        const GlassBlur p[2] = {{{2.f / kScreenW, 0}, {0, y0 / kScreenH}, {2.f / kScreenW, 2.f / kScreenH}},
                                {{0, 1.5f / GH}, {0, 0}, {1.f / GW, 1.f / GH}}};
        for (int i = 0; i < 2; ++i) {
            id<MTLRenderCommandEncoder> e =
                [cb renderCommandEncoderWithDescriptor:colorPass(glass[i], MTLLoadActionDontCare, MTLStoreActionStore)];
            [e setRenderPipelineState:c.pGlassBlur];
            [e setFragmentTexture:(i == 0 ? target : glass[0]) atIndex:0];
            [e setFragmentBytes:&p[i] length:sizeof p[i] atIndex:0];
            drawFullScreen(e);
            [e endEncoding];
        }
    }
    // 5 passes into the screen buffer and 4 small ones, about 100 draws: the shape measured for one backboardd job.
    void encode(Ctx &c, id<MTLCommandBuffer> cb, id<MTLTexture> target) {
        const RGBA one{1, 1, 1, 1};
        id<MTLRenderCommandEncoder> e = screenPass(c, cb, target, MTLLoadActionDontCare);
        quad(e, wall.tex, 0, 0, kScreenW, kScreenH, 0, 0, 0, 1, 1, one);
        icons(e, 0, 24, 200);
        [e endEncoding];
        capture(c, cb, target, 1400);
        e = screenPass(c, cb, target, MTLLoadActionLoad);
        quad(e, glass[1], 0, 1400, kScreenW, 960, 80, 0, 0, 1, 1, RGBA{0.85f, 0.85f, 0.85f, 1});
        icons(e, 5, 12, 1460);
        [e endEncoding];
        e = screenPass(c, cb, target, MTLLoadActionLoad);  // a second picture sliding in, half transparent
        quad(e, wall.tex, 0, 300, kScreenW, 1500, 60, 0, 0.2f, 1, 0.627f, RGBA{0.5f, 0.5f, 0.5f, 0.5f});
        icons(e, 9, 8, 420);
        [e endEncoding];
        capture(c, cb, target, 0);
        e = screenPass(c, cb, target, MTLLoadActionLoad);
        quad(e, glass[1], 0, 0, kScreenW, 960, 80, 0, 0, 1, 1, RGBA{0.9f, 0.9f, 0.9f, 1});
        icons(e, 2, 4, 120);
        [e endEncoding];
        e = screenPass(c, cb, target, MTLLoadActionLoad);  // full-screen dimming, then the status row
        quad(e, wall.tex, 0, 0, kScreenW, kScreenH, 0, 0, 0, 0.01f, 0.01f, RGBA{0, 0, 0, 0.25f}, 1);
        for (int i = 0; i < 6; ++i) quad(e, atlas.tex, 60.f + 160.f * (float)i, 50, 90, 40, 8, 0, 0, 0.02f, 0.02f, one, 1);
        [e endEncoding];
    }
    std::vector<uint8_t> readTexture(Ctx &c, id<MTLTexture> t) {
        id<MTLCommandBuffer> cb = [c.q commandBuffer];
        blitTextureToBuffer(cb, t, MTLOriginMake(0, 0, 0), MTLSizeMake(kScreenW, kScreenH, 1), readback, 0, kScreenW * 4);
        submitWait(cb, "readback");
        const uint8_t *p = (const uint8_t *)readback.contents;
        return std::vector<uint8_t>(p, p + (size_t)kScreenW * kScreenH * 4);
    }
    const std::vector<uint8_t> &ref(Ctx &c) {
        if (reference.empty()) {
            id<MTLCommandBuffer> cb = [c.q commandBuffer];
            encode(c, cb, plain);
            submitWait(cb, "reference frame");
            reference = readTexture(c, plain);
        }
        return reference;
    }
};

CompositorScene g_scene;
SharedSurface g_screen;  // the linear screen buffer, one for all scenarios

// Compares whole screens; also fails on a nearly empty picture, which two equally broken paths could agree on.
void compareScreens(Result &r, const std::vector<uint8_t> &got, const std::vector<uint8_t> &want, int tol) {
    Cmp cmp;
    std::vector<bool> seen(1u << 15);
    for (size_t i = 0; i < want.size(); i += 4) {
        int g[4], w[4];
        loadBGRA(&got[i], g);
        loadBGRA(&want[i], w);
        cmp.add(g, w, tol);
        seen[(size_t)((g[0] >> 3) << 10 | (g[1] >> 3) << 5 | g[2] >> 3)] = true;
    }
    const long long colours = std::count(seen.begin(), seen.end(), true);
    r.pass = cmp.wrong == 0 && colours > 200;
    r.correctness.set("checked_pixels", JV::integer(cmp.checked)).set("wrong_pixels", JV::integer(cmp.wrong))
        .set("exact_mismatch_pixels", JV::integer(cmp.exactMismatch)).set("max_abs_err", JV::integer(cmp.maxErr))
        .set("tolerance", JV::integer(tol)).set("coarse_colours", JV::integer(colours));
    r.verdict = "wrong " + fmtCount(cmp.wrong, cmp.checked) + " px, max_err " + std::to_string(cmp.maxErr) + ", " +
                std::to_string(colours) + " colours";
}

struct Compositor : Scenario {
    enum Mode { Linear, Compressed, CompressedCopy, CopyFull, CopyPart };
    static constexpr int PART_Y = 1600, PART_H = 600;  // a quarter of the screen
    const Mode mode;
    id<MTLTexture> own;  // private, so compressed when the driver compresses render targets
    explicit Compositor(Mode m) : mode(m) {}
    const char *name() const override {
        switch (mode) {
        case Linear: return "compositor_linear";
        case Compressed: return "compositor_ubwc";
        case CompressedCopy: return "compositor_ubwc_copy";
        case CopyFull: return "compositor_copy_full";
        default: return "compositor_copy_part";
        }
    }
    const char *desc() const override {
        switch (mode) {
        case Linear: return "home-screen-like frame, 1080x2392: 5 load/store passes, 2 blurred captures, ~110 draws, drawn "
                            "directly into a linear shared IOSurface";
        case Compressed: return "the same frame drawn into a private (compressed) texture";
        case CompressedCopy: return "the same frame drawn into a private texture, then copied whole to the linear IOSurface";
        case CopyFull: return "only the copy: private 1080x2392 texture to the linear IOSurface";
        default: return "only the copy, 1080x600 of the 1080x2392 pixels";
        }
    }
    void setup(Ctx &c) override {
        g_scene.setup(c);
        g_screen.create(c, kScreenW, kScreenH, kScreenBpr, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
        if (mode != Linear)
            own = makeTexture(c, MTLPixelFormatBGRA8Unorm, kScreenW, kScreenH,
                              MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
    }
    void copy(id<MTLCommandBuffer> cb, int y, int h) {
        id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
        [b copyFromTexture:own sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, (NSUInteger)y, 0)
                sourceSize:MTLSizeMake(kScreenW, (NSUInteger)h, 1) toTexture:g_screen.tex destinationSlice:0
          destinationLevel:0 destinationOrigin:MTLOriginMake(0, (NSUInteger)y, 0)];
        [b endEncoding];
    }
    void run(Ctx &c, const Config &cfg, Result &r) override {
        const std::vector<uint8_t> &want = g_scene.ref(c);
        if (mode == CopyFull || mode == CopyPart) {
            id<MTLCommandBuffer> cb = [c.q commandBuffer];
            g_scene.encode(c, cb, own);
            copy(cb, 0, kScreenH);
            submitWait(cb, "frame to copy");
        }
        r.timed = true;
        r.samples = runTimed(c, cfg, [&](id<MTLCommandBuffer> cb) {
            if (mode == CopyFull) return copy(cb, 0, kScreenH);
            if (mode == CopyPart) return copy(cb, PART_Y, PART_H);
            g_scene.encode(c, cb, mode == Linear ? g_screen.tex : own);
            if (mode == CompressedCopy) copy(cb, 0, kScreenH);
        });
        compareScreens(r, mode == Compressed ? g_scene.readTexture(c, own) : g_screen.read(), want, 1);
    }
};

// Not timed: what every reader of a shared screen buffer relies on, whatever the driver does with it in between.
struct SharedSurfaceRules : Scenario {
    const char *name() const override { return "shared_surface_rules"; }
    const char *desc() const override {
        return "1080x2392 shared IOSurface: partial redraws with a scissor, a CPU write between frames, a blit into it, a "
               "second texture on the same surface and a signalled event; the CPU reads the surface after each step";
    }
    SharedSurface surf;
    id<MTLTexture> reader;
    id<MTLBuffer> pixels;
    id<MTLSharedEvent> event;
    void setup(Ctx &c) override {
        g_scene.setup(c);
        surf.create(c, kScreenW, kScreenH, kScreenBpr, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
        reader = surf.wrap(c, MTLTextureUsageShaderRead);
        pixels = makeBuffer(c, 200 * 100 * 4);
        event = [c.dev newSharedEvent];
        if (!event) fail("newSharedEvent");
    }
    void fill(std::vector<uint8_t> &img, int x, int y, int w, int h, const uint8_t bgra[4]) {
        for (int j = y; j < y + h; ++j)
            for (int i = x; i < x + w; ++i) memcpy(&img[((size_t)j * kScreenW + (size_t)i) * 4], bgra, 4);
    }
    void rect(Ctx &c, id<MTLCommandBuffer> cb, int x, int y, int w, int h, RGBA col) {
        id<MTLRenderCommandEncoder> e =
            [cb renderCommandEncoderWithDescriptor:colorPass(surf.tex, MTLLoadActionLoad, MTLStoreActionStore)];
        [e setRenderPipelineState:c.pOpaque];
        [e setScissorRect:MTLScissorRect{(NSUInteger)x, (NSUInteger)y, (NSUInteger)w, (NSUInteger)h}];
        [e setFragmentBytes:&col length:sizeof col atIndex:0];
        drawFullScreen(e);
        [e endEncoding];
    }
    void run(Ctx &c, const Config &, Result &r) override {
        JV steps = JV::array();
        std::string bad;
        long long wrongAll = 0;
        std::vector<uint8_t> want((size_t)kScreenW * kScreenH * 4);
        auto check = [&](const char *step) {
            const std::vector<uint8_t> got = surf.read();
            long long wrong = 0;
            for (size_t i = 0; i < want.size(); i += 4) wrong += memcmp(&got[i], &want[i], 4) != 0;
            steps.push(JV::object().set("step", JV::str(step)).set("wrong_pixels", JV::integer(wrong)));
            wrongAll += wrong;
            if (wrong && bad.empty()) bad = step;
        };
        const uint8_t red[4] = {0, 0, 255, 255}, green[4] = {0, 255, 0, 255}, blue[4] = {255, 0, 0, 255}, white[4] = {255, 255, 255, 255};
        // 1. The CPU paints a picture, the GPU changes an odd-sized rectangle: the rest must survive.
        surf.write([&](uint8_t *p, size_t bpr) {
            for (int y = 0; y < kScreenH; ++y)
                for (int x = 0; x < kScreenW; ++x) CompositorScene::photo(x, y, &want[((size_t)y * kScreenW + (size_t)x) * 4]);
            for (int y = 0; y < kScreenH; ++y) memcpy(p + (size_t)y * bpr, &want[(size_t)y * kScreenW * 4], kScreenW * 4);
        });
        id<MTLCommandBuffer> cb = [c.q commandBuffer];
        rect(c, cb, 333, 777, 101, 57, RGBA{1, 0, 0, 1});
        submitWait(cb, "partial redraw");
        fill(want, 333, 777, 101, 57, red);
        check("partial redraw over a CPU picture");
        // 2. Two command buffers, three passes, rectangles far apart and at the last row and column.
        id<MTLCommandBuffer> a = [c.q commandBuffer], b = [c.q commandBuffer];
        rect(c, a, 0, 0, 3, 5, RGBA{0, 1, 0, 1});
        rect(c, a, kScreenW - 7, kScreenH - 9, 7, 9, RGBA{0, 0, 1, 1});
        rect(c, b, 500, 1200, 64, 64, RGBA{0, 1, 0, 1});
        [a commit];
        submitWait(b, "second command buffer");
        checkCompleted(a, "first command buffer");
        fill(want, 0, 0, 3, 5, green);
        fill(want, kScreenW - 7, kScreenH - 9, 7, 9, blue);
        fill(want, 500, 1200, 64, 64, green);
        check("distant rectangles in two command buffers");
        // 3. The CPU writes again; the next partial redraw must not bring back the older picture.
        surf.write([&](uint8_t *p, size_t bpr) {
            for (int y = 100; y < 160; ++y)
                for (int x = 40; x < 440; ++x) memcpy(p + (size_t)y * bpr + (size_t)x * 4, white, 4);
        });
        fill(want, 40, 100, 400, 60, white);
        cb = [c.q commandBuffer];
        rect(c, cb, 40, 130, 100, 100, RGBA{0, 0, 1, 1});
        submitWait(cb, "redraw after CPU write");
        fill(want, 40, 130, 100, 100, blue);
        check("partial redraw after a CPU write");
        // 4. A blit into the surface, then a draw that samples it through a second texture in the same command buffer.
        uint8_t *px = (uint8_t *)pixels.contents;
        for (int i = 0; i < 200 * 100; ++i) memcpy(px + (size_t)i * 4, green, 4);
        cb = [c.q commandBuffer];
        blitBufferToTexture(cb, pixels, 200 * 4, surf.tex, MTLOriginMake(601, 303, 0), MTLSizeMake(200, 100, 1));
        id<MTLRenderCommandEncoder> e =
            [cb renderCommandEncoderWithDescriptor:colorPass(g_scene.glass[0], MTLLoadActionDontCare, MTLStoreActionStore)];
        const CompositorScene::GlassBlur one = {{0, 0}, {650.f / kScreenW, 350.f / kScreenH}, {0, 0}};
        [e setRenderPipelineState:c.pGlassBlur];
        [e setFragmentTexture:reader atIndex:0];
        [e setFragmentBytes:&one length:sizeof one atIndex:0];
        drawFullScreen(e);
        [e endEncoding];
        id<MTLBuffer> out = g_scene.readback;
        blitTextureToBuffer(cb, g_scene.glass[0], MTLOriginMake(0, 0, 0), MTLSizeMake(1, 1, 1), out, 0, 256);
        submitWait(cb, "blit and sample");
        fill(want, 601, 303, 200, 100, green);
        check("blit into the surface");
        const uint8_t *s = (const uint8_t *)out.contents;
        const bool sampled = s[0] < 8 && s[1] > 240 && s[2] < 8;
        if (!sampled) { ++wrongAll; if (bad.empty()) bad = "second texture reads this command buffer's picture"; }
        // 5. An event signalled inside the command buffer: the picture must be there when it arrives, not only at the end.
        cb = [c.q commandBuffer];
        rect(c, cb, 700, 2000, 300, 300, RGBA{1, 0, 0, 1});
        const uint64_t value = event.signaledValue + 1;
        [cb encodeSignalEvent:event value:value];
        for (int i = 0; i < 12; ++i) g_scene.capture(c, cb, g_scene.plain, 0);  // work that keeps the command buffer running
        [cb commit];
        const uint64_t t0 = mach_absolute_time();
        while (event.signaledValue < value && (double)(mach_absolute_time() - t0) * g_tick_ms < 2000) {}
        const bool early = cb.status != MTLCommandBufferStatusCompleted;
        fill(want, 700, 2000, 300, 300, red);
        check("picture complete at the signalled event");
        [cb waitUntilCompleted];
        checkCompleted(cb, "signalled command buffer");
        r.pass = wrongAll == 0;
        r.correctness.set("steps", steps).set("second_texture_ok", JV::boolean(sampled))
            .set("event_before_completion", JV::boolean(early)).set("wrong_pixels", JV::integer(wrongAll));
        r.verdict = r.pass ? "all 6 rules hold" : "first broken rule: " + bad;
    }
};

JV resultJson(const Result &r) {
    JV j = JV::object();
    j.set("name", JV::str(r.name)).set("description", JV::str(r.desc)).set("timed", JV::boolean(r.timed));
    if (r.timed) {
        std::vector<double> g, w, e;
        size_t positive = 0, nulls = 0;
        JV sg = JV::array(), sw = JV::array(), se = JV::array();
        for (const Sample &s : r.samples) {
            g.push_back(s.gpuMs); w.push_back(s.wallMs); e.push_back(s.encodeMs);
            if (std::isnan(s.gpuMs)) ++nulls;
            else if (s.gpuMs > 0) ++positive;
            sg.push(JV::num(s.gpuMs)); sw.push(JV::num(s.wallMs)); se.push(JV::num(s.encodeMs));
        }
        size_t n = r.samples.size();
        j.set("n", JV::integer((long long)n)).set("gpu_ms", statsJson(computeStats(g)))
         .set("wall_ms", statsJson(computeStats(w))).set("encode_ms", statsJson(computeStats(e)))
         .set("gpu_ms_positive_fraction", n ? JV::num((double)positive / (double)n) : JV::null())
         .set("gpu_ms_null_samples", JV::integer((long long)nulls))
         .set("samples", JV::object().set("gpu_ms", sg).set("wall_ms", sw).set("encode_ms", se));
    }
    j.set("pass", JV::boolean(r.pass)).set("error", r.error.empty() ? JV::null() : JV::str(r.error))
     .set("correctness", r.correctness);
    return j;
}

std::string fmtMs(double v) {
    char b[32];
    if (!std::isfinite(v)) return "-";
    snprintf(b, sizeof b, "%.3f", v);
    return b;
}

void printSummary(const std::vector<Result> &results) {
    fprintf(stderr, "\n%-24s %-26s %-26s %-9s %s\n", "timed scenario", "gpu_ms p50/p95/p99", "wall_ms p50/p95/p99",
            "enc p50", "gpu>0");
    for (const Result &r : results) {
        if (!r.timed) continue;
        std::vector<double> g, w, e;
        size_t positive = 0;
        for (const Sample &s : r.samples) {
            g.push_back(s.gpuMs); w.push_back(s.wallMs); e.push_back(s.encodeMs);
            if (s.gpuMs > 0) ++positive;
        }
        Stats sg = computeStats(g), sw = computeStats(w), se = computeStats(e);
        std::string gs = fmtMs(sg.p50) + "/" + fmtMs(sg.p95) + "/" + fmtMs(sg.p99);
        std::string ws = fmtMs(sw.p50) + "/" + fmtMs(sw.p95) + "/" + fmtMs(sw.p99);
        fprintf(stderr, "%-24s %-26s %-26s %-9s %zu/%zu\n", r.name.c_str(), gs.c_str(), ws.c_str(),
                fmtMs(se.p50).c_str(), positive, r.samples.size());
    }
    fprintf(stderr, "\n%-24s %-6s %s\n", "correctness", "result", "detail");
    for (const Result &r : results) {
        const char *res = !r.error.empty() ? "ERROR" : (r.pass ? "PASS" : "FAIL");
        fprintf(stderr, "%-24s %-6s %s\n", r.name.c_str(), res, r.error.empty() ? r.verdict.c_str() : r.error.c_str());
    }
}

void usage(FILE *f) {
    fprintf(f,
            "usage: nm-gpubench [--iters N] [--warmup N] [--only name[,name...]] [--json out.json]\n"
            "  --iters N    timed iterations per timed scenario (default 60)\n"
            "  --warmup N   untimed warmup iterations (default 5)\n"
            "  --only LIST  comma-separated scenario names\n"
            "  --json PATH  write the JSON document to PATH instead of stdout\n"
            "scenarios: pass_fusion_plain_1k fetch_blend_heavy blur_chain_offscreen pass_fusion_matrix\n"
            "           optc_boundary_sentinel optc_rt_sentinel fetch_blend_order fetch_order_mixed\n"
            "           compositor_linear compositor_ubwc compositor_ubwc_copy compositor_copy_full compositor_copy_part\n"
            "           shared_surface_rules\n"
            "Human summary goes to stderr. Exit status: 0 all pass, 1 a check failed/errored, 2 usage, 3 no device.\n");
}

bool parseInt(const char *s, int &out) {
    char *end = nullptr;
    long v = strtol(s, &end, 10);
    if (!s[0] || *end || v < 0 || v > 1000000) return false;
    out = (int)v;
    return true;
}

}  // namespace

int main(int argc, char **argv) {
    @autoreleasepool {
        initClock();
        Config cfg;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() -> const char * {
                if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); usage(stderr); exit(2); }
                return argv[++i];
            };
            if (a == "--iters") { if (!parseInt(next(), cfg.iters) || cfg.iters < 1) { usage(stderr); return 2; } }
            else if (a == "--warmup") { if (!parseInt(next(), cfg.warmup)) { usage(stderr); return 2; } }
            else if (a == "--only") {
                std::string list = next();
                size_t pos = 0;
                while (pos <= list.size()) {
                    size_t comma = list.find(',', pos);
                    if (comma == std::string::npos) comma = list.size();
                    if (comma > pos) cfg.only.push_back(list.substr(pos, comma - pos));
                    pos = comma + 1;
                }
            } else if (a == "--json") cfg.jsonPath = next();
            else if (a == "-h" || a == "--help") { usage(stdout); return 0; }
            else { fprintf(stderr, "unknown argument %s\n", a.c_str()); usage(stderr); return 2; }
        }

        std::vector<std::unique_ptr<Scenario>> all;
        all.emplace_back(new PassFusionPlain1k);
        all.emplace_back(new FetchBlendHeavy);
        all.emplace_back(new BlurChainOffscreen);
        all.emplace_back(new PassFusionMatrix);
        all.emplace_back(new OptcSentinel(false));
        all.emplace_back(new OptcSentinel(true));
        all.emplace_back(new FetchBlendOrder);
        all.emplace_back(new FetchOrderMixed);
        for (auto m : {Compositor::Linear, Compositor::Compressed, Compositor::CompressedCopy, Compositor::CopyFull,
                       Compositor::CopyPart})
            all.emplace_back(new Compositor(m));
        all.emplace_back(new SharedSurfaceRules);
        for (const std::string &n : cfg.only) {
            bool known = std::any_of(all.begin(), all.end(), [&](const auto &s) { return n == s->name(); });
            if (!known) { fprintf(stderr, "unknown scenario %s\n", n.c_str()); usage(stderr); return 2; }
        }
        std::vector<Scenario *> selected;
        for (auto &s : all)
            if (cfg.only.empty() || std::find(cfg.only.begin(), cfg.only.end(), s->name()) != cfg.only.end())
                selected.push_back(s.get());

        Ctx ctx;
        try {
            initContext(ctx);
        } catch (const std::exception &e) {
            fprintf(stderr, "nm-gpubench: %s\n", e.what());
            return 3;
        }
        const char *ts = getenv("NM_GPU_TIMESTAMPS");
        std::string os = nsstr([[NSProcessInfo processInfo] operatingSystemVersionString]);
        std::string devName = nsstr(ctx.dev.name);
        fprintf(stderr, "nm-gpubench\n  device            : %s\n  os                : %s\n"
                        "  NM_GPU_TIMESTAMPS : %s\n  iters=%d warmup=%d\n",
                devName.c_str(), os.c_str(), ts ? ts : "<unset>", cfg.iters, cfg.warmup);

        // Setup phase: every GPU object of every selected scenario, before any timed loop.
        std::vector<Result> results(selected.size());
        for (size_t i = 0; i < selected.size(); ++i) {
            results[i].name = selected[i]->name();
            results[i].desc = selected[i]->desc();
            try {
                selected[i]->setup(ctx);
            } catch (const std::exception &e) {
                results[i].error = std::string("setup: ") + e.what();
            }
        }
        // Run phase.
        for (size_t i = 0; i < selected.size(); ++i) {
            Result &r = results[i];
            if (!r.error.empty()) continue;
            fprintf(stderr, "running %s ...\n", r.name.c_str());
            @autoreleasepool {
                try {
                    selected[i]->run(ctx, cfg, r);
                    r.ran = true;
                } catch (const std::exception &e) {
                    r.error = e.what();
                    r.pass = false;
                }
            }
        }
        printSummary(results);

        bool allPass = std::all_of(results.begin(), results.end(),
                                   [](const Result &r) { return r.error.empty() && r.pass; });
        JV doc = JV::object();
        JV only = JV::array();
        for (const std::string &n : cfg.only) only.push(JV::str(n));
        doc.set("tool", JV::str("nm-gpubench")).set("schema_version", JV::integer(1))
           .set("device", JV::object().set("name", JV::str(devName))
                              .set("has_unified_memory", JV::boolean(ctx.dev.hasUnifiedMemory))
                              .set("min_linear_texture_alignment_bgra8",
                                   JV::integer((long long)[ctx.dev minimumLinearTextureAlignmentForPixelFormat:
                                                                           MTLPixelFormatBGRA8Unorm])))
           .set("os", JV::str(os))
           .set("env", JV::object().set("NM_GPU_TIMESTAMPS", ts ? JV::str(ts) : JV::null()))
           .set("config", JV::object().set("iters", JV::integer(cfg.iters)).set("warmup", JV::integer(cfg.warmup))
                              .set("only", only).set("percentiles", JV::str("nearest-rank over all samples")))
           .set("all_pass", JV::boolean(allPass));
        JV list = JV::array();
        for (const Result &r : results) list.push(resultJson(r));
        doc.set("scenarios", list);
        std::string text;
        doc.write(text, 0);
        text += '\n';
        if (cfg.jsonPath.empty()) {
            fwrite(text.data(), 1, text.size(), stdout);
        } else {
            FILE *f = fopen(cfg.jsonPath.c_str(), "w");
            if (!f || fwrite(text.data(), 1, text.size(), f) != text.size() || fclose(f) != 0) {
                fprintf(stderr, "nm-gpubench: cannot write %s\n", cfg.jsonPath.c_str());
                return 1;
            }
            fprintf(stderr, "\nJSON written to %s\n", cfg.jsonPath.c_str());
        }
        fprintf(stderr, "\noverall: %s\n", allPass ? "PASS" : "FAIL");
        return allPass ? 0 : 1;
    }
}
