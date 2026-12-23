// SPDX-License-Identifier: BSD-2-Clause-Patent
// NATIVE_METAL_DROP_HIDDEN: the picture must stay the same, bit for bit. The driver encodes a pass and commits it; the draws that are left are
// read from the command stream it writes for the GPU; the Mac's own GPU then draws the pass once with all draws and once with those that are left.
// How the passes are drawn, directly or in tiles, and which are joined must not change either: two processes, one without the switch, tell
// what the command stream does for the same passes. Runs as a program named backboardd, because only the render server drops fills.
// Arguments: ROUNDS SEED for the random passes; bench 0|1 [center] measures the CPU time instead.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
#include "pm4_a740/pm4_a740_cabi.h"
extern "C" const char *nm_pm4_a740_last_error_detail(void);

extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
extern "C" id<MTLFunction> nm_v2_host_test_make_reflected_fn(id<MTLDevice> device, const char *name, NSUInteger fnType, const uint64_t slotMask[4],
                                                             uint32_t maxSlot, BOOL fsUsesDescSet1);
extern "C" void nm_v2_host_test_set_shader(id<MTLFunction> fn, const uint8_t sourceHash[32], uint32_t reflFlags, uint32_t fetches, uint64_t textures);
extern "C" NSDictionary<NSString *, NSNumber *> *nm_v2_host_test_drop_counts(void);
extern "C" BOOL nm_v2_host_test_split_pass(id<MTLRenderCommandEncoder> enc);
extern "C" uint32_t nm_v2_host_test_drop_mode(void);
extern "C" void nm_v2_host_test_refuse_draws(int count);
extern "C" size_t nm_v2_test_last_batch(uint8_t *to, size_t room, uint64_t about[2]);

static const uint32_t kNoSideEffects = 1u << 23, kKill = 1u << 12, kSampleMask = 1u << 16;  // NM_AIR_REFL_*
static const uint8_t kSpc[32] = {0x46, 0xc5, 0xdf, 0xec, 0x46, 0xcc, 0x9f, 0x9e, 0xa7, 0x81, 0xc8, 0x6d, 0xd1, 0xbb, 0xbd, 0xfe,
                                 0x63, 0x21, 0x7d, 0x01, 0xc2, 0x19, 0x34, 0x49, 0x57, 0x9e, 0xd7, 0x68, 0xbb, 0x05, 0x6d, 0x6b};
static const uint8_t kGen[32] = {0xe2, 0x33, 0x2a, 0xc9, 0xde, 0xad, 0x8f, 0xf8, 0x02, 0x25, 0x1e, 0xe6, 0x45, 0xfa, 0x4e, 0x64,
                                 0xb8, 0xf9, 0xa2, 0xb3, 0xfb, 0xbd, 0x64, 0x0a, 0xc9, 0xe5, 0x00, 0x79, 0xa9, 0xe5, 0x23, 0xe8};
static int sFailed;
static void check(const char *what, bool ok) { printf("%s: %s\n", ok ? "PASS" : "FAIL", what); sFailed += !ok; }

enum Kind { kFill, kPicture, kBlended, kMasked, kFetch, kSamples, kWrites, kDiscards, kMaskOut, kKinds };
static const NSUInteger N = 64;
static id<MTLDevice> dev, mac;
static id<MTLCommandQueue> queue, macQueue;
static id<MTLTexture> screen, screenView, other, macScreen, macCopy, macOther;
static id<MTLRenderPipelineState> pipes[kKinds], general, stranger, macPipes[kKinds];

static id<MTLRenderPipelineState> pipeline(Kind k, const uint8_t *hash, BOOL attributes, const char *name = "vs") {
    static const struct { const char *name; BOOL blend; MTLColorWriteMask mask; uint32_t flags, fetches; uint64_t textures; } of[kKinds] = {
        {"fill", NO, MTLColorWriteMaskAll, kNoSideEffects, 0, 0}, {"picture", NO, MTLColorWriteMaskAll, kNoSideEffects, 0, 1},
        {"blended", YES, MTLColorWriteMaskAll, kNoSideEffects, 0, 1},
        {"masked", NO, MTLColorWriteMaskRed | MTLColorWriteMaskGreen | MTLColorWriteMaskBlue, kNoSideEffects, 0, 0},
        {"fetch", NO, MTLColorWriteMaskAll, kNoSideEffects, 1, 0}, {"samples", NO, MTLColorWriteMaskAll, kNoSideEffects, 0, 1},
        {"writes", NO, MTLColorWriteMaskAll, 0, 0, 0}, {"discards", NO, MTLColorWriteMaskAll, kNoSideEffects | kKill, 0, 0},
        {"maskout", NO, MTLColorWriteMaskAll, kNoSideEffects | kSampleMask, 0, 0}};
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = nm_v2_host_test_make_reflected_fn(dev, name, MTLFunctionTypeVertex, nullptr, 0u, NO);
    d.fragmentFunction = nm_v2_host_test_make_reflected_fn(dev, of[k].name, MTLFunctionTypeFragment, nullptr, 0u, NO);
    nm_v2_host_test_set_shader(d.vertexFunction, hash, 1u, 0u, 0ULL);
    nm_v2_host_test_set_shader(d.fragmentFunction, nullptr, of[k].flags, of[k].fetches, of[k].textures);
    d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    d.colorAttachments[0].blendingEnabled = of[k].blend;
    d.colorAttachments[0].sourceRGBBlendFactor = d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
    d.colorAttachments[0].destinationRGBBlendFactor = d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    d.colorAttachments[0].writeMask = of[k].mask;
    if (attributes) {
        MTLVertexDescriptor *v = [MTLVertexDescriptor vertexDescriptor];
        v.attributes[0].format = MTLVertexFormatFloat4; v.attributes[0].bufferIndex = 1;
        v.layouts[1].stride = 48;
        d.vertexDescriptor = v;
    }
    NSError *e = nil;
    id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&e];
    if (!p) { printf("FAIL: pipeline: %s\n", e.description.UTF8String); exit(1); }
    return p;
}
static void makeMac(void) {
    NSError *e = nil;
    id<MTLLibrary> lib = [mac newLibraryWithSource:@R"(
        #include <metal_stdlib>
        using namespace metal;
        struct V { float4 at; float4 rest[2]; };
        vertex float4 vs(uint i [[vertex_id]], const device V *v [[buffer(1)]], constant float4x4 &m [[buffer(2)]]) { return m * v[i].at; }
        fragment float4 fill(constant float4 &c [[buffer(0)]]) { return c; }
        fragment float4 picture(float4 p [[position]], constant float4 &c [[buffer(0)]], texture2d<float> t [[texture(0)]]) { return t.read(uint2(p.xy)) * c; }
        fragment float4 fetch(constant float4 &c [[buffer(0)]], float4 below [[color(0)]]) { return below.gbra * 0.75 + c * 0.25; }
        fragment float4 samples(float4 p [[position]], constant float4 &c [[buffer(0)]], texture2d<float> t [[texture(0)]]) {
            return t.read(uint2(p.yx) % 64) * 0.75 + c * 0.25;
        }
        fragment float4 discards(float4 p [[position]], constant float4 &c [[buffer(0)]]) { if ((uint(p.x) + uint(p.y)) & 1) discard_fragment(); return c; }
        struct M { float4 c [[color(0)]]; uint mask [[sample_mask]]; };
        fragment M maskout(float4 p [[position]], constant float4 &c [[buffer(0)]]) { return {c, uint(p.x) % 3 ? 1u : 0u}; })" options:nil error:&e];
    if (!lib) { printf("FAIL: the Mac's shaders: %s\n", e.description.UTF8String); exit(1); }
    NSArray *fs = @[@"fill", @"picture", @"picture", @"fill", @"fetch", @"samples", @"fill", @"discards", @"maskout"];
    for (int k = 0; k < kKinds; ++k) {
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [lib newFunctionWithName:@"vs"];
        d.fragmentFunction = [lib newFunctionWithName:fs[k]];
        d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        d.colorAttachments[0].blendingEnabled = k == kBlended;
        d.colorAttachments[0].sourceRGBBlendFactor = d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
        d.colorAttachments[0].destinationRGBBlendFactor = d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        d.colorAttachments[0].writeMask = k == kMasked ? MTLColorWriteMaskRed | MTLColorWriteMaskGreen | MTLColorWriteMaskBlue : MTLColorWriteMaskAll;
        macPipes[k] = [mac newRenderPipelineStateWithDescriptor:d error:&e];
        if (!macPipes[k]) { printf("FAIL: the Mac's pipeline: %s\n", e.description.UTF8String); exit(1); }
    }
}

struct Quad { float x0, y0, x1, y1; };
struct Vertex { float at[4], rest[8]; };
static const Quad kAll = {0, 0, (float)N, (float)N};
struct Draw {
    Kind kind;
    std::vector<Vertex> corners;   // four each, in the order 0 1 2, 0 2 3
    float color[4];
    MTLViewport view;
    MTLScissorRect clip;
    MTLCullMode cull;
    bool refused;
    std::vector<Quad> quads;       // empty if it is not made of upright rectangles
};
struct Pass {
    std::vector<Draw> draws;
    std::vector<Vertex> vertices;
    std::vector<uint16_t> indices;
    MTLViewport view = {0, 0, (double)N, (double)N, 0, 1};
    MTLScissorRect clip = {0, 0, N, N};
    MTLCullMode cull = MTLCullModeNone;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLRenderCommandEncoder> enc;
    id<MTLBuffer> vb, ib;
    id<MTLRenderPipelineState> instead = nil;
    int seed = 1;
    bool gen = false, badIndex = false;
    id<MTLTexture> target;

    Pass(id<MTLTexture> to = screen, size_t quads = 64) : target(to) {
        view.width = clip.width = to.width; view.height = clip.height = to.height;
        vb = [dev newBufferWithLength:quads * 4 * sizeof(Vertex) options:0];
        ib = [dev newBufferWithLength:quads * 32 options:0];
        open();
    }
    void open() {
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = target;
        rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        enc = [cb renderCommandEncoderWithDescriptor:rp];
    }
    static void matrix(float *m, float w = N, float h = N) { const float v[16] = {2.0f / w, 0, 0, 0, 0, -2.0f / h, 0, 0, 0, 0, 1, 0, -1, 1, 0, 1}; memcpy(m, v, sizeof v); }
    void draw(Kind kind, std::vector<Quad> quads, bool refused = false) {
        std::vector<Vertex> c;
        for (const Quad &q : quads) {
            const float p[4][2] = {{q.x0, q.y0}, {q.x1, q.y0}, {q.x1, q.y1}, {q.x0, q.y1}};
            for (auto &a : p) c.push_back({{a[0], a[1], 0, 1}, {}});
        }
        corners(kind, c, refused);
        draws.back().quads = quads;
    }
    void corners(Kind kind, std::vector<Vertex> c, bool refused = false) {
        Draw d = {kind, c, {}, view, clip, cull, refused};
        // Colors as different as possible, so that a missing fill shows. Premultiplied, alpha often below 1.
        std::minstd_rand r((unsigned)(seed++ * 7919));
        const float alpha = r() % 2 ? 1.0f : (r() % 200 + 30) / 255.0f;
        for (int i = 0; i < 3; ++i) d.color[i] = alpha * (r() % 256) / 255.0f;
        d.color[3] = alpha;
        // Its own place in the index buffer tells the draw in the command stream.
        const size_t first = indices.size(), base = vertices.size();
        for (size_t q = 0; q < c.size() / 4; ++q) for (uint16_t k : {0, 1, 2, 0, 2, 3}) indices.push_back((uint16_t)(q * 4 + k));
        vertices.insert(vertices.end(), c.begin(), c.end());
        memcpy(vb.contents, vertices.data(), vertices.size() * sizeof(Vertex));
        memcpy(ib.contents, indices.data(), indices.size() * 2);
        [enc setRenderPipelineState:instead ?: pipes[kind]];
        [enc setFragmentTexture:kind == kSamples ? screenView : other atIndex:0];
        [enc setViewport:view];
        [enc setScissorRect:clip];
        [enc setCullMode:cull];
        float m[16];
        matrix(m, target.width, target.height);
        const uint8_t config[4] = {};
        if (gen) [enc setVertexBytes:config length:4 atIndex:0];
        [enc setVertexBytes:m length:sizeof m atIndex:2];
        [enc setVertexBuffer:vb offset:0 atIndex:1];
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:c.size() / 4 * 6 indexType:MTLIndexTypeUInt16 indexBuffer:ib
                 indexBufferOffset:badIndex ? ib.length : first * 2 instanceCount:1 baseVertex:(NSInteger)base baseInstance:0];
        d.corners.assign(1, Vertex{{(float)first, (float)(c.size() / 4 * 6), (float)base, 0}, {}});  // from here on: where it is
        draws.push_back(d);
    }
    NSDictionary<NSString *, NSNumber *> *end() {
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return nm_v2_host_test_drop_counts();
    }
    std::vector<uint32_t> stream() {  // the command stream for the GPU
        uint64_t about[2];
        std::vector<uint8_t> batch(nm_v2_test_last_batch(nullptr, 0, about));
        nm_v2_test_last_batch(batch.data(), batch.size(), about);
        NmPm4EmitConfig config = {};
        config.max_dwords_per_ib = 1000000; config.max_bo_refs_per_ib = 65536; config.max_relocs_per_ib = 1048576; config.max_segments = 128;
        config.chip_id = (uint32_t)about[1];
        NmPm4SegmentedResult pm4 = {};
        const int status = (int)nm_pm4_a740_emit_batch_inprocess(batch.data(), batch.size(), about[0], &config, &pm4);
        if (status) { printf("FAIL: the command stream: %d %s\n", status, nm_pm4_a740_last_error_detail());
            for (const Draw &d : draws) printf("  kind %d view %g %g %g %g clip %lu %lu %lu %lu cull %lu, %g indices\n", d.kind, d.view.originX, d.view.originY, d.view.width, d.view.height,
                (unsigned long)d.clip.x, (unsigned long)d.clip.y, (unsigned long)d.clip.width, (unsigned long)d.clip.height, (unsigned long)d.cull, d.corners[0].at[1]);
            exit(1); }
        const std::vector<uint32_t> w(pm4.words, pm4.words + pm4.word_count);
        nm_pm4_a740_result_free(&pm4);
        return w;
    }
    // The numbers of the draws the GPU gets, from the draw packets of the command stream.
    std::vector<size_t> left() {
        const std::vector<uint32_t> w = stream();
        std::vector<size_t> out;
        for (size_t i = 0; i < w.size();) {
            const uint32_t type = w[i] >> 28;
            const size_t count = type == 7 ? w[i] & 0x3fff : w[i] & 0x7f;
            if (type != 7 && type != 4) { printf("FAIL: not a packet at %zu: %08x\n", i, w[i]); exit(1); }
            if (type == 7 && (w[i] >> 16 & 0x7f) == 0x38 && count == 7) {
                const uint64_t at = (w[i + 5] | (uint64_t)w[i + 6] << 32) - ib.gpuAddress;
                for (size_t d = 0; d < draws.size(); ++d) if (!draws[d].refused && at == (uint64_t)draws[d].corners[0].at[0] * 2) out.push_back(d);
            }
            i += count + 1;
        }
        return out;
    }
    std::vector<size_t> all() { std::vector<size_t> a; for (size_t i = 0; i < draws.size(); ++i) if (!draws[i].refused) a.push_back(i); return a; }
    std::vector<uint32_t> show(const std::vector<size_t> &which) {
        id<MTLBuffer> v = [mac newBufferWithBytes:vb.contents length:vb.length options:0], x = [mac newBufferWithBytes:ib.contents length:ib.length options:0];
        id<MTLCommandBuffer> c = [macQueue commandBuffer];
        __block id<MTLRenderCommandEncoder> e = nil;
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = macScreen;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.2, 0.4, 0.6, 0.8);
        e = [c renderCommandEncoderWithDescriptor:rp];
        rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
        for (size_t i : which) {
            const Draw &d = draws[i];
            if (d.kind == kSamples) {  // the target as it is before this draw
                [e endEncoding];
                id<MTLBlitCommandEncoder> b = [c blitCommandEncoder];
                [b copyFromTexture:macScreen toTexture:macCopy];
                [b endEncoding];
                e = [c renderCommandEncoderWithDescriptor:rp];
            }
            float m[16];
            matrix(m);
            [e setRenderPipelineState:macPipes[d.kind]];
            [e setViewport:d.view];
            [e setScissorRect:d.clip];
            [e setCullMode:d.cull];
            [e setVertexBuffer:v offset:0 atIndex:1];
            [e setVertexBytes:m length:sizeof m atIndex:2];
            [e setFragmentBytes:d.color length:16 atIndex:0];
            [e setFragmentTexture:d.kind == kSamples ? macCopy : macOther atIndex:0];
            [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:(NSUInteger)d.corners[0].at[1] indexType:MTLIndexTypeUInt16 indexBuffer:x
                   indexBufferOffset:(NSUInteger)d.corners[0].at[0] * 2 instanceCount:1 baseVertex:(NSInteger)d.corners[0].at[2] baseInstance:0];
        }
        [e endEncoding];
        [c commit];
        [c waitUntilCompleted];
        if (c.status != MTLCommandBufferStatusCompleted) { printf("FAIL: the Mac's GPU: %s\n", c.error.description.UTF8String); exit(1); }
        std::vector<uint32_t> px(N * N);
        [macScreen getBytes:px.data() bytesPerRow:N * 4 fromRegion:MTLRegionMake2D(0, 0, N, N) mipmapLevel:0];
        return px;
    }
};
static uint64_t of(NSDictionary<NSString *, NSNumber *> *d, NSString *k) { return d[k].unsignedLongLongValue; }

// By pixels: could this fill go? One later draw must own every pixel of it. Only for whole viewports and upright rectangles
// with edges that are not within 1/64 pixel of the pixel centers, where rounding decides and the driver keeps the fill.
static bool couldGo(const Pass &p, size_t f) {
    auto pixels = [](const Draw &d) {
        std::vector<bool> on(N * N);
        for (const Quad &q : d.quads) for (size_t y = d.clip.y; y < d.clip.y + d.clip.height; ++y) for (size_t x = d.clip.x; x < d.clip.x + d.clip.width; ++x)
            if (x + 0.5f > q.x0 && x + 0.5f < q.x1 && y + 0.5f > q.y0 && y + 0.5f < q.y1) on[y * N + x] = true;
        return on;
    };
    auto clear = [](const Draw &d) {
        for (const Quad &q : d.quads) for (float e : {q.x0, q.y0, q.x1, q.y1}) if (std::fabs(e - std::floor(e) - 0.5f) < 1.1f / 64.0f) return false;
        return true;
    };
    auto straight = [&](const Draw &d) { return !d.quads.empty() && clear(d) && d.view.width == N && d.view.height == N && d.cull == MTLCullModeNone; };
    if (p.draws[f].kind != kFill || !straight(p.draws[f])) return false;
    const std::vector<bool> mine = pixels(p.draws[f]);
    if (std::find(mine.begin(), mine.end(), true) == mine.end()) return false;  // draws nothing anyway
    for (size_t r = f + 1; r < p.draws.size() && p.draws[r].kind != kSamples; ++r) {
        if (p.draws[r].kind > kPicture || !straight(p.draws[r])) continue;
        const std::vector<bool> its = pixels(p.draws[r]);
        size_t i = 0;
        while (i < mine.size() && (!mine[i] || its[i])) ++i;
        if (i == mine.size()) return true;
    }
    return false;
}

// The first draw is the fill in question. It must be left out if `drop`, and must be there if not; then the picture without it must
// also differ, or the case would prove nothing. `same`: it is one of the cases that are kept although the picture would be the same.
static void expect(const char *what, Pass &p, bool drop, bool same = false) {
    NSDictionary *got = p.end();
    const std::vector<size_t> left = p.left(), all = p.all();
    const bool there = std::find(left.begin(), left.end(), 0) != left.end();
    std::vector<size_t> without(all.begin() + 1, all.end());
    const bool visible = p.show(all) != p.show(without);
    const bool ok = there != drop && p.show(all) == p.show(left) && of(got, @"removed") == all.size() - left.size() && visible == (!drop && !same);
    if (!ok) printf("  fill %s, %zu of %zu draws left, removed %llu, %s without it, unread %llu written %llu stops %llu, status %ld\n", there ? "there" : "gone", left.size(), all.size(),
                    of(got, @"removed"), visible ? "different" : "the same", of(got, @"unread"), of(got, @"written"), of(got, @"stops"), (long)p.cb.status);
    check(what, ok);
}
static Vertex at(float x, float y, float z = 0, float w = 1) { return {{x, y, z, w}, {}}; }

static void cases(void) {
    printf("== taken out\n");
    { Pass p; p.draw(kFill, {kAll}); p.draw(kFill, {kAll}); expect("under a fill", p, true); }
    { Pass p; p.draw(kFill, {{3, 4, 30, 40}}); p.draw(kPicture, {{3, 4, 30, 40}}); expect("under a picture of the same size", p, true); }
    { Pass p; p.draw(kFill, {kAll}); p.draw(kBlended, {{5, 5, 50, 50}}); p.draw(kPicture, {kAll}); expect("a draw in between that blends over it", p, true); }
    { Pass p; p.draw(kFill, {kAll}); p.draw(kFetch, {{5, 5, 50, 50}}); p.draw(kFill, {kAll}); expect("a draw in between that reads its own pixel", p, true); }
    { Pass p; p.draw(kFill, {{8, 8, 40, 40}}); p.draw(kBlended, {{0, 0, 64, 30}}); p.draw(kFill, {{8, 8, 40, 40}}); expect("one that blends over it and beyond", p, true); }
    { Pass p; p.draw(kFill, {{0.3f, 0.3f, 40.3f, 40.3f}}); p.draw(kFill, {{0.3f, 0.3f, 40.3f, 40.3f}}); expect("the same broken edges", p, true); }
    { Pass p; p.clip = {10, 10, 20, 20}; p.draw(kFill, {kAll}); p.clip = {0, 0, N, N}; p.draw(kFill, {{10, 10, 30, 30}}); expect("only its part inside the scissor counts", p, true); }
    { Pass p; p.draw(kFill, {{0, 0, 30, 30}, {30, 0, 60, 30}}); p.draw(kFill, {{0, 0, 45, 30}, {45, 0, 60, 30}}); expect("several rectangles each", p, true); }
    { Pass p; p.corners(kFill, {at(20, 0), at(40, 20), at(20, 40), at(0, 20)}); p.draw(kFill, {{0, 0, 40, 40}}); expect("a turned fill under a rectangle", p, true); }
    { Pass p; p.gen = true; p.instead = general; p.draw(kFill, {kAll}); p.draw(kFill, {kAll}); expect("the shader that reads the vertices itself", p, true); }
    { Pass p; for (Vertex *v = (Vertex *)p.vb.contents; v < (Vertex *)p.vb.contents + 8; ++v) *v = at(0, 0);
      p.draw(kFill, {kAll}); p.draw(kFill, {{0, 0, 10, 10}});
      // The corners are changed after the draws, before the commit: now the second covers the first.
      Vertex late[4] = {at(0, 0), at(64, 0), at(64, 64), at(0, 64)};
      memcpy((Vertex *)p.vb.contents + 4, late, sizeof late);
      expect("corners made larger before the commit", p, true); }

    printf("== kept: edges and shapes\n");
    { Pass p; p.draw(kFill, {{10.5f, 0, 40, 40}}); p.draw(kFill, {{10.505f, 0, 40, 40}}); expect("a left edge just beside the pixel centers", p, false); }
    { Pass p; p.draw(kFill, {{10, 0, 40.505f, 40}}); p.draw(kFill, {{10, 0, 40.5f, 40}}); expect("a right edge just beside the pixel centers", p, false); }
    { Pass p; p.draw(kFill, {{10, 20.5f, 40, 40}}); p.draw(kFill, {{10, 20.505f, 40, 40}}); expect("an upper edge just beside the pixel centers", p, false); }
    { Pass p; p.draw(kFill, {{10.5f, 0, 40, 40}}); p.draw(kFill, {{10.5f, 0, 40, 40}}); expect("the same edges on the pixel centers", p, false, true); }
    { Pass p; p.draw(kFill, {kAll}); p.draw(kFill, {{0, 0, 64, 63}}); expect("one row not covered", p, false); }
    { Pass p; p.draw(kFill, {kAll}); p.draw(kFill, {{0, 0, 64, 32}}); p.draw(kFill, {{0, 32, 64, 64}}); expect("covered by two draws together", p, false, true); }
    { Pass p; p.draw(kFill, {kAll}); p.draw(kFill, {{0, 0, 31, 64}, {32, 0, 64, 64}}); expect("a gap between the rectangles of one draw", p, false); }
    { Pass p; p.draw(kFill, {kAll}); p.clip = {0, 0, 64, 40}; p.draw(kFill, {kAll}); expect("a scissor cuts the cover", p, false); }
    { Pass p; p.draw(kFill, {kAll}); p.view = {0, 0, 32, 64, 0, 1}; p.draw(kFill, {kAll}); expect("a viewport moves the cover", p, false); }
    { Pass p; p.draw(kFill, {{10, 10, 60, 60}}); p.corners(kFill, {at(32, 0), at(64, 32), at(32, 64), at(0, 32)}); expect("a turned cover", p, false); }
    { Pass p; p.draw(kFill, {kAll}); p.corners(kFill, {at(0, 0), at(64, 0), at(128, 128, 0, 2), at(40, 128, 0, 2)}); expect("a cover in perspective", p, false); }
    { Pass p; p.draw(kFill, {kAll}); p.corners(kFill, {at(0, 0, 2), at(64, 0, 2), at(64, 64, 2), at(0, 64, 2)}); expect("a cover behind the depth range", p, false); }
    { Pass p; p.draw(kFill, {kAll}); p.cull = MTLCullModeFront; p.draw(kFill, {kAll}); expect("a culled cover", p, false); }

    printf("== kept: what the cover does\n");
    { Pass p; p.draw(kFill, {kAll}); p.draw(kMasked, {kAll}); expect("a cover that leaves out one channel", p, false); }
    { Pass p; p.draw(kFill, {kAll}); p.draw(kBlended, {kAll}); expect("a cover that blends", p, false); }
    { Pass p; p.draw(kFill, {kAll}); p.draw(kFetch, {kAll}); expect("a cover that reads the pixel below", p, false); }
    { Pass p; p.draw(kFill, {kAll}); p.draw(kSamples, {kAll}); expect("a cover that samples the target", p, false); }
    { Pass p; p.draw(kFill, {kAll}); p.draw(kDiscards, {kAll}); expect("a cover that discards pixels", p, false); }
    { Pass p; p.draw(kFill, {kAll}); p.draw(kMaskOut, {kAll}); expect("a cover with a sample mask from its shader", p, false); }
    { Pass p; p.draw(kFill, {kAll}); nm_v2_host_test_refuse_draws(1); p.draw(kFill, {kAll}, true); expect("a cover that the driver refused", p, false); }
    { Pass p; p.draw(kFill, {kAll}); p.badIndex = true; p.draw(kFill, {kAll}, true); NSDictionary *got = p.end();
      check("a cover with indices out of bounds: an error, nothing taken out", p.cb.status == MTLCommandBufferStatusError && !of(got, @"removed")); }
    { Pass p; p.draw(kFill, {kAll}); p.draw(kFill, {{0, 0, 10, 10}}); p.instead = stranger; p.draw(kFill, {kAll}); expect("a vertex shader nobody knows", p, false, true); }

    printf("== kept: what is in between\n");
    { Pass p; p.draw(kFill, {{0, 0, 40, 64}}); p.draw(kSamples, {{0, 0, 64, 64}}); p.draw(kFill, {{0, 0, 40, 64}}); expect("a draw that samples the target", p, false); }
    { Pass p; p.draw(kFill, {kAll}); p.draw(kWrites, {{0, 0, 10, 10}}); p.draw(kFill, {kAll}); expect("a draw that may write memory", p, false, true); }
    { Pass p; p.draw(kFill, {kAll}); check("the pass is split", nm_v2_host_test_split_pass(p.enc)); p.draw(kFill, {kAll}); expect("a pass that the driver split", p, false, true); }
    { Pass p; p.draw(kFill, {kAll}); [p.enc endEncoding]; p.open(); p.draw(kFill, {kAll}); expect("two passes", p, false, true); }
    { Pass p; [p.enc endEncoding];
      id<MTLBuffer> from = [dev newBufferWithLength:4096 options:0];
      id<MTLBlitCommandEncoder> b = [p.cb blitCommandEncoder];
      [b copyFromBuffer:from sourceOffset:0 toBuffer:p.vb destinationOffset:p.vb.length - 64 size:64];
      [b endEncoding];
      p.open(); p.draw(kFill, {kAll}); p.draw(kFill, {kAll}); expect("corners in a buffer that the GPU writes", p, false, true); }
    { Pass p; p.draw(kFill, {kAll}); p.draw(kFill, {kAll});
      // Changed after the draws, before the commit: the second covers nothing any more.
      Vertex late[4] = {at(0, 0), at(5, 0), at(5, 5), at(0, 5)};
      memcpy((Vertex *)p.vb.contents + 4, late, sizeof late);
      expect("corners made smaller before the commit", p, false); }
}

static void compare(int rounds, unsigned seed) {
    std::mt19937 rnd(seed);
    auto upTo = [&](uint32_t n) { return (uint32_t)(rnd() % n); };
    int wrong = 0, visible = 0;
    uint64_t draws = 0, removed = 0, fills = 0, lost = 0, could = 0, did = 0;
    for (int round = 0; round < rounds && wrong < 5; ++round) @autoreleasepool {
        Pass p;
        p.seed = round * 100 + 1;
        auto coordinate = [&](bool high) -> float {
            // Often the border or a few common lines, so that edges meet; then moved by nothing, a part of a pixel, or almost nothing.
            static const float part[8] = {0, 0, 0, 0.5f, 0.25f, 0.75f, 0.496f, 0.504f};
            const float at = upTo(2) ? (high ? (float)N : 0.0f) : (float)(upTo(9) * 8);
            const float by = part[upTo(8)] + (upTo(6) ? 0.0f : ((int)upTo(9) - 4) / 512.0f);
            return high && at == N ? at - (upTo(3) ? 0.0f : by) : at + by;
        };
        std::vector<std::vector<Quad>> before;
        const bool plain = round & 1;  // every other pass as QuartzCore makes them, the rest with everything mixed
        for (uint32_t i = 0, count = 3 + upTo(8); i < count; ++i) {
            p.view = {0, 0, (double)N, (double)N, 0, 1};
            p.clip = {0, 0, N, N};
            p.cull = plain || upTo(12) ? MTLCullModeNone : MTLCullModeBack;
            if (!plain && !upTo(8)) p.view = {(double)upTo(20), (double)upTo(20) + 0.5, (double)(64 - upTo(20)), (double)(64 - upTo(20)), 0, 1};
            if (!plain && !upTo(4)) { p.clip.x = upTo(16); p.clip.y = upTo(16); p.clip.width = N - p.clip.x - upTo(16); p.clip.height = N - p.clip.y - upTo(16); }
            static const Kind often[16] = {kFill, kFill, kFill, kFill, kFill, kFill, kFill, kPicture, kPicture, kBlended, kBlended, kMasked, kFetch, kSamples, kDiscards, kMaskOut};
            const Kind kind = often[upTo(plain ? 13 : 16)];
            if (!upTo(10)) {  // turned, or in perspective
                const float x = 32 + (float)upTo(20), y = 32 + (float)upTo(20), r = 10 + (float)upTo(50), w = upTo(2) ? 1.0f : 1.5f;
                p.corners(kind, {at(x, y - r), at(x + r, y), at(x * w, (y + r) * w, 0, w), at(x - r, y)});
                continue;
            }
            std::vector<Quad> quads;
            if (!before.empty() && upTo(3)) {  // like QuartzCore: exactly where an earlier draw was, at times almost
                quads = before[upTo((uint32_t)before.size())];
                if (!upTo(4)) quads[0].x0 += ((int)upTo(9) - 4) / 256.0f;
            } else for (uint32_t k = 0, q = 1 + (upTo(4) == 0) + (upTo(9) == 0); k < q; ++k) {
                float a = coordinate(false), b = coordinate(true), c = coordinate(false), d = coordinate(true);
                if (a > b) std::swap(a, b);
                if (c > d) std::swap(c, d);
                quads.push_back({a, c, b, d});
            }
            before.push_back(quads);
            p.draw(kind, quads);
        }
        const bool split = !upTo(20) && nm_v2_host_test_split_pass(p.enc);
        if (split) p.draw(kFill, {kAll});
        NSDictionary *got = p.end();
        const std::vector<size_t> all = p.all(), left = p.left();
        draws += all.size(); removed += all.size() - left.size(); fills += of(got, @"fills"); lost += of(got, @"kpx");
        if (!split) for (size_t i : all) if (couldGo(p, i)) { could += 1; did += std::find(left.begin(), left.end(), i) == left.end(); }
        const std::vector<uint32_t> whole = p.show(all);
        if (whole != p.show(left) || of(got, @"removed") != all.size() - left.size()) {
            wrong += 1;
            printf("  round %d: %zu of %zu draws left, the picture %s\n", round, left.size(), all.size(), whole == p.show(left) ? "is the same" : "differs");
        }
        // The control: the same number of other fills taken away must show in most rounds.
        std::vector<size_t> bad = left;
        for (auto i = bad.rbegin(); i != bad.rend(); ++i) if (p.draws[*i].kind == kFill) { bad.erase(std::next(i).base()); break; }
        visible += bad.size() < left.size() && whole != p.show(bad);
    }
    printf("random passes: %d, draws %llu, fills %llu, taken out %llu (%llu pixels); control: another fill taken away shows in %d\n", rounds, draws, fills, removed, lost, visible);
    printf("by pixels %llu upright fills could go, of these gone %llu\n", could, did);
    check("random passes: the same picture, bit for bit", !wrong && visible > rounds / 2);
    check("random passes: at least 99 % of what could go is gone", did * 100 >= could * 99 && could > (uint64_t)rounds / 10);
}

// As in scrolling: 21 passes with 102 draws, 24 of them fills. Or as when the Control Center opens: 32 passes, 151 draws, 32 fills.
static void bench(bool center) {
    const int passes = center ? 32 : 21, large = center ? 4 : 3;
    const int kFrames = 4000;
    id<MTLBuffer> vb = [dev newBufferWithLength:128 * 4 * sizeof(Vertex) options:0], ib = [dev newBufferWithLength:4096 options:0];
    uint16_t *x = (uint16_t *)ib.contents;
    for (int q = 0; q < 4; ++q) for (uint16_t k : {0, 1, 2, 0, 2, 3}) *x++ = (uint16_t)(q * 4 + k);
    Vertex *v = (Vertex *)vb.contents;
    for (int q = 0; q < 128; ++q) { const float s = q % 4 ? 20 : 64; *v++ = at(0, 0); *v++ = at(s, 0); *v++ = at(s, s); *v++ = at(0, s); }
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = screen;
    rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    float m[16];
    Pass::matrix(m);
    std::vector<double> encode, commit;
    uint64_t ns = 0, removed = 0;
    for (int f = 0; f < kFrames; ++f) @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        int n = 0;
        for (int pass = 0; pass < passes; ++pass) {
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            const int draws = pass < large ? 22 : 2 + (center && pass < large + 7);
            for (int i = 0; i < draws; ++i, ++n) {
                const bool isFill = pass < large && i % 3 == 0;
                [enc setRenderPipelineState:pipes[isFill ? kFill : kBlended]];
                [enc setVertexBytes:m length:sizeof m atIndex:2];
                [enc setVertexBuffer:vb offset:(NSUInteger)(n % 100) * 4 * sizeof(Vertex) atIndex:1];
                [enc setFragmentTexture:other atIndex:0];
                [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 indexType:MTLIndexTypeUInt16 indexBuffer:ib indexBufferOffset:0 instanceCount:1 baseVertex:0 baseInstance:0];
            }
            [enc endEncoding];
        }
        const uint64_t t1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        [cb commit];
        const uint64_t t2 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        [cb waitUntilCompleted];
        NSDictionary *got = nm_v2_host_test_drop_counts();
        if (f < 200) continue;
        encode.push_back((t1 - t0) / 1000.0); commit.push_back((t2 - t1) / 1000.0);
        ns += of(got, @"ns"); removed += of(got, @"removed");
    }
    auto middle = [](std::vector<double> &a) { std::sort(a.begin(), a.end()); return a[a.size() / 2]; };
    printf("BENCH encode %.2f us, commit %.2f us, of these at the commit %.2f us, removed %.1f per command buffer\n", middle(encode), middle(commit),
           ns / 1000.0 / encode.size(), (double)removed / encode.size());
}

// Prints for every pass how the GPU gets it. Some are at the limits where one draw more or less decides, the rest are random.
static void ways(void) {
    std::mt19937 rnd(5);
    auto upTo = [&](uint32_t n) { return (uint32_t)(rnd() % n); };
    NSMutableDictionary<NSNumber *, id<MTLTexture>> *targets = [NSMutableDictionary dictionary];
    auto target = [&](NSUInteger w, NSUInteger h) {
        NSNumber *key = @(w << 16 | h);
        if (!targets[key]) {
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:w height:h mipmapped:NO];
            d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
            d.storageMode = MTLStorageModePrivate;
            targets[key] = [dev newTextureWithDescriptor:d];
        }
        return targets[key];
    };
    uint64_t removed = 0, flips = 0;
    NmPm4PassEmitStats was, is;
    auto tell = [&](const std::string &what, Pass &p) {
        NSDictionary *got = p.end();  // the counter comes one command buffer late, which does not matter for the sum
        removed += of(got, @"removed"); flips += of(got, @"flips");
        nm_pm4_a740_get_pass_emit_stats(&was);
        p.stream();
        nm_pm4_a740_get_pass_emit_stats(&is);
        printf("%s: %llu in tiles, %llu directly\n", what.c_str(), is.gmem_emitted - was.gmem_emitted, is.sysmem_emitted - was.sysmem_emitted);
    };
    // `count` draws, the first a fill that the second hides. With `wide` the scissor of the hidden fill reaches over the whole target and
    // those of the others only over its upper left part. `fetches` of the draws read their own pixel, the last ones.
    auto one = [&](Pass &p, uint32_t count, uint32_t fetches, bool wide) {
        const float w = p.target.width, h = p.target.height;
        p.draw(kFill, {{0, 0, 40, 40}});
        if (wide) { p.clip.width = MIN((NSUInteger)w, 200); p.clip.height = MIN((NSUInteger)h, 200); }
        p.draw(kPicture, {{0, 0, 50, 50}});
        for (uint32_t i = 2; i < count; ++i) p.draw(i + fetches >= count ? kFetch : kBlended, {{0, 0, w, h}});
    };
    for (uint32_t h = 160; h <= 1920; h += 160) for (uint32_t draws = 3; draws <= 5; ++draws) @autoreleasepool {
        Pass p(target(512, h)); one(p, draws, 1, false);
        tell("512x" + std::to_string(h) + ", " + std::to_string(draws) + " draws, one reads its pixel", p);
    }
    for (uint32_t h = 160; h <= 1920; h += 160) @autoreleasepool {
        Pass p(target(512, h)); one(p, 20, 0, true);  // up to 16 draws in a linear target are drawn directly anyway
        tell("512x" + std::to_string(h) + ", 20 draws, only the hidden fill has a wide scissor", p);
    }
    for (uint32_t h : {30u, 60u, 90u, 120u}) for (uint32_t draws = 2; draws <= 4; ++draws) @autoreleasepool {
        Pass p(target(100, h)); one(p, draws, 0, false);
        tell("100x" + std::to_string(h) + ", " + std::to_string(draws) + " draws", p);
    }
    for (uint32_t h : {64u, 1920u}) for (uint32_t draws = h > 64 ? 126 : 510; draws <= (h > 64 ? 130u : 514u); ++draws) @autoreleasepool {
        Pass p(target(512, h), 600); one(p, draws / 2, 0, false);
        [p.enc endEncoding]; p.open(); one(p, draws - draws / 2, 0, false);
        tell("512x" + std::to_string(h) + ", two passes of " + std::to_string(draws) + " draws", p);
    }
    for (int i = 0; i < 400; ++i) @autoreleasepool {
        Pass p(target(64 + upTo(5) * 250, 64 + upTo(8) * 250));
        const int passes = 1 + (int)upTo(3);
        for (int k = 0; k < passes; ++k) {
            if (k) { [p.enc endEncoding]; p.open(); p.clip = {0, 0, p.target.width, p.target.height}; }
            one(p, 2 + upTo(upTo(2) ? 5 : 20), upTo(3), upTo(2));
        }
        tell("random " + std::to_string(i) + ", " + std::to_string(p.target.width) + "x" + std::to_string(p.target.height), p);
    }
    { Pass p; p.draw(kFill, {kAll}); flips += of(p.end(), @"flips"); }  // for the last ones
    printf("sum %llu %llu\n", removed, flips);
}
static void sameWays(const char *self) {
    std::vector<std::string> told[2];
    unsigned long long sum[2][2] = {};
    for (int on = 0; on < 2; ++on) {
        NSTask *t = [NSTask new];
        t.executableURL = [NSURL fileURLWithPath:@(self)];
        t.arguments = @[@"ways"];
        NSPipe *out = [NSPipe pipe];
        t.standardOutput = out;
        NSMutableDictionary *env = [NSProcessInfo.processInfo.environment mutableCopy];
        env[@"NATIVE_METAL_DROP_HIDDEN"] = on ? @"2" : @"0";
        t.environment = env;
        NSError *e = nil;
        if (![t launchAndReturnError:&e]) { check("the passes in a process of their own", false); return; }
        NSString *all = [[NSString alloc] initWithData:[out.fileHandleForReading readDataToEndOfFile] encoding:NSUTF8StringEncoding];
        [t waitUntilExit];
        for (NSString *line in [all componentsSeparatedByString:@"\n"]) {
            if (sscanf(line.UTF8String, "sum %llu %llu", &sum[on][0], &sum[on][1]) != 2 && line.length) told[on].push_back(line.UTF8String);
        }
        if (t.terminationStatus) { printf("%s\n", all.UTF8String); check("the passes in a process of their own", false); return; }
    }
    int other = 0, tiled = 0;
    for (size_t i = 0; i < std::min(told[0].size(), told[1].size()); ++i) {
        tiled += told[0][i].find(": 0 in tiles") == std::string::npos;
        if (told[0][i] != told[1][i] && ++other <= 40) printf("  %s; with the switch%s\n", told[0][i].c_str(), told[1][i].substr(told[1][i].rfind(": ") + 1).c_str());
    }
    printf("%zu command buffers, %d of them with tiles, %llu fills taken out; drawn in another way %d; the log counts %llu\n", told[0].size(), tiled, sum[1][0], other, sum[1][1]);
    check("every pass is drawn as without the switch", told[0].size() > 400 && told[0].size() == told[1].size() && !other && tiled > 50 && sum[1][0] >= told[0].size() && !sum[0][0]);
    check("the log counts passes that would be drawn differently", sum[1][1] > 0 && !sum[0][1]);
}

// The switch is read once per process, so every case is a process of its own that tells its mode.
static void switches(const char *self) {
    NSString *path = @(self), *copy = [NSTemporaryDirectory() stringByAppendingPathComponent:[NSString stringWithFormat:@"drop-%d-SpringBoard", getpid()]];
    [NSFileManager.defaultManager copyItemAtPath:path toPath:copy error:nil];
    struct { const char *what; NSString *path, *own, *image; int mode; } of[] = {
        {"neither name: off", path, nil, nil, 0}, {"its own name: on", path, @"1", nil, 1}, {"with the log", path, @"2", nil, 2},
        {"the image's name: on", path, nil, @"1", 1}, {"its own name switches it off in such an image", path, @"0", @"1", 0},
        {"its own name wins", path, @"2", @"1", 2}, {"nonsense does not count", path, @"yes", nil, 0}, {"not the render server: off", copy, @"1", @"1", 0}};
    for (auto &c : of) {
        NSTask *t = [NSTask new];
        t.executableURL = [NSURL fileURLWithPath:c.path];
        t.arguments = @[@"mode"];
        NSMutableDictionary *env = [NSProcessInfo.processInfo.environment mutableCopy];
        env[@"NATIVE_METAL_DROP_HIDDEN"] = c.own; env[@"NATIVE_METAL_DROP_HIDDEN_DEFAULT"] = c.image;
        t.environment = env;
        NSError *e = nil;
        const bool ran = [t launchAndReturnError:&e];
        if (ran) [t waitUntilExit];
        check(c.what, ran && t.terminationReason == NSTaskTerminationReasonExit && t.terminationStatus == 10 + c.mode);
    }
    [NSFileManager.defaultManager removeItemAtPath:copy error:nil];
}

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc == 2 && !strcmp(argv[1], "mode")) return 10 + (int)nm_v2_host_test_drop_mode();
    const bool measure = argc > 2 && !strcmp(argv[1], "bench"), tellWays = argc == 2 && !strcmp(argv[1], "ways");
    if (measure ? atoi(argv[2]) != 0 : !tellWays) setenv("NATIVE_METAL_DROP_HIDDEN", "2", 1);
    setenv("NM_MOCK_CHIP_ID", "44010000", 1);  // the A810: the others have other limits
    @autoreleasepool {
        dev = nm_v2_create_host_test_device();
        queue = [dev newCommandQueue];
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:N height:N mipmapped:NO];
        d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
        d.storageMode = MTLStorageModePrivate;
        screen = [dev newTextureWithDescriptor:d]; other = [dev newTextureWithDescriptor:d];
        screenView = [screen newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm];
        for (int k = 0; k < kKinds; ++k) pipes[k] = pipeline((Kind)k, kSpc, YES);
        general = pipeline(kFill, kGen, NO);
        uint8_t unknown[32] = {1};
        stranger = pipeline(kFill, unknown, YES, "vs2");
        if (measure) { bench(argc > 3); return 0; }
        if (tellWays) { ways(); return 0; }
        mac = MTLCreateSystemDefaultDevice();
        if (!mac) { printf("FAIL: this Mac has no GPU to draw with\n"); return 1; }
        printf("drawn by %s\n", mac.name.UTF8String);
        macQueue = [mac newCommandQueue];
        d.storageMode = MTLStorageModeShared;
        macScreen = [mac newTextureWithDescriptor:d]; macCopy = [mac newTextureWithDescriptor:d]; macOther = [mac newTextureWithDescriptor:d];
        std::vector<uint32_t> px(N * N);
        std::minstd_rand r(3);
        for (uint32_t &p : px) p = (uint32_t)r() | 0x80000000u;
        [macOther replaceRegion:MTLRegionMake2D(0, 0, N, N) mipmapLevel:0 withBytes:px.data() bytesPerRow:N * 4];
        printf("== the switch\n");
        switches(argv[0]);
        printf("== drawn as without it\n");
        sameWays(argv[0]);
        makeMac();
        cases();
        compare(argc > 1 ? atoi(argv[1]) : 1500, argc > 2 ? (unsigned)atoi(argv[2]) : 7u);
    }
    printf(sFailed ? "DROP HIDDEN TEST FAILED: %d\n" : "DROP HIDDEN TEST PASSED\n", sFailed);
    return sFailed != 0;
}
