// SPDX-License-Identifier: BSD-2-Clause-Patent
// NATIVE_METAL_BASE0=1 in a process that is not the render server: a pass whose shader reads a color it does not have is named with its label,
// its command buffer, its pipeline and the process, once, also after a pass that is fine and after one whose command buffer is never
// committed. Without the variable nothing is said. Run without arguments: the program starts itself for the second part.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
extern "C" id<MTLFunction> nm_v2_host_test_make_reflected_fn(id<MTLDevice> device, const char *name, NSUInteger fnType, const uint64_t slotMask[4],
                                                             uint32_t maxSlot, BOOL fsUsesDescSet1);
extern "C" void nm_v2_host_test_set_shader(id<MTLFunction> fn, const uint8_t sourceHash[32], uint32_t reflFlags, uint32_t fetches, uint64_t textures);
extern "C" NSArray<NSString *> *nm_v2_host_test_base0_told(void);

static int sFailed;
static void check(const char *what, bool ok) { printf("%s: %s\n", ok ? "PASS" : "FAIL", what); sFailed += !ok; }
static id<MTLDevice> dev;

static id<MTLRenderPipelineState> pipeline(NSString *label, const char *fragment, uint32_t fetches) {
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.label = label;
    d.vertexFunction = nm_v2_host_test_make_reflected_fn(dev, "corners", MTLFunctionTypeVertex, nullptr, 0u, NO);
    d.fragmentFunction = nm_v2_host_test_make_reflected_fn(dev, fragment, MTLFunctionTypeFragment, nullptr, 0u, NO);
    nm_v2_host_test_set_shader(d.vertexFunction, nullptr, 1u, 0u, 0ULL);
    nm_v2_host_test_set_shader(d.fragmentFunction, nullptr, 1u << 23, fetches, 0ULL);
    d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    NSError *e = nil;
    id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&e];
    if (!p) { printf("FAIL: pipeline: %s\n", e.description.UTF8String); exit(1); }
    return p;
}

int main(int argc, char **argv) {
    const bool off = argc > 1 && !strcmp(argv[1], "off");
    if (off) unsetenv("NATIVE_METAL_BASE0"); else setenv("NATIVE_METAL_BASE0", "1", 1);
    setenv("NM_MOCK_CHIP_ID", "44010000", 1);
    @autoreleasepool {
        dev = nm_v2_create_host_test_device();
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:64 height:32 mipmapped:NO];
        d.usage = MTLTextureUsageRenderTarget;
        d.storageMode = MTLStorageModePrivate;
        id<MTLTexture> target = [dev newTextureWithDescriptor:d];
        id<MTLRenderPipelineState> fine = pipeline(@"plain", "fill", 1u), wrong = pipeline(@"glow", "reads_two", 3u);
        const auto pass = [&](id<MTLCommandBuffer> cb, NSString *label, id<MTLRenderPipelineState> p) {
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = target;
            rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
            e.label = label;
            [e setRenderPipelineState:p];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [e endEncoding];
        };
        const auto run = [&](NSArray *passes) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            cb.label = @"frame";
            for (NSArray *p in passes) pass(cb, p[0], p[1]);
            [cb commit];
            [cb waitUntilCompleted];
            return nm_v2_host_test_base0_told();
        };
        check("passes with all they need", run(@[@[@"a", fine], @[@"b", fine]]).count == 0);
        @autoreleasepool { pass([queue commandBuffer], @"dropped", wrong); }
        NSArray<NSString *> *told = run(@[@[@"sky", fine], @[@"tone map", wrong], @[@"end", fine]]);
        for (NSString *t in told) printf("  %s\n", t.UTF8String);
        if (off) check("without the variable: silent", told.count == 0);
        else {
            NSString *want = [NSString stringWithFormat:@"base0 %s fetch 1 pass \"tone map\" 64x32 colors 0x1 of \"frame\" pipeline \"glow\": corners / reads_two", getprogname()];
            check("the pass, its pipeline and the process are named", told.count == 1 && [told[0] isEqualToString:want]);
            check("the same again: silent", run(@[@[@"sky", fine], @[@"tone map", wrong]]).count == 0);
            check("another pass with it: named", run(@[@[@"rain", wrong]]).count == 1);
            NSTask *again = [NSTask new];
            again.executableURL = [NSURL fileURLWithPath:@(argv[0])];
            again.arguments = @[@"off"];
            [again launchAndReturnError:nil];
            [again waitUntilExit];
            check("a process without the variable", again.terminationStatus == 0);
        }
    }
    return sFailed != 0;
}
