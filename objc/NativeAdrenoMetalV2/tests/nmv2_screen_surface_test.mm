// SPDX-License-Identifier: BSD-2-Clause-Patent
// The render server's screen buffers and other people's surfaces (NMV2ScreenRules.h), with real IOSurfaces and Mach ports against the mock
// kernel. Built and run by tools/run_objc_tests.py as a program called backboardd, because the driver goes by that name.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <mach/mach.h>

extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
extern "C" int32_t nm_v2_host_test_scan_answer;  // 1 the display shows the surface, 0 not (yet), < 0 the kernel cannot tell
extern "C" BOOL nm_v2_host_test_has_twin(id<MTLTexture> tex);
extern "C" BOOL nm_v2_host_test_waited(id<MTLCommandBuffer> cb);

static int sFailed;
static void check(const char *what, BOOL got, BOOL want) {
    printf("%s: %s: %s\n", got == want ? "PASS" : "FAIL", what, got ? "yes" : "no");
    sFailed += got != want;
}
static IOSurfaceRef surface(size_t w, size_t h) {
    const size_t row = (w * 4 + 255) & ~(size_t)255;
    IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth: @(w), (id)kIOSurfaceHeight: @(h), (id)kIOSurfaceBytesPerElement: @4, (id)kIOSurfaceBytesPerRow: @(row),
        (id)kIOSurfaceAllocSize: @(row * h), (id)kIOSurfacePixelFormat: @((unsigned)'BGRA')});
    if (!s) abort();
    return s;
}
static id<MTLTexture> target(id<MTLDevice> dev, IOSurfaceRef s) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:IOSurfaceGetWidth(s)
                                                                                height:IOSurfaceGetHeight(s) mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> t = [dev newTextureWithDescriptor:d iosurface:s plane:0];
    if (!t) abort();
    return t;
}
static BOOL draw_waits(id<MTLCommandQueue> queue, id<MTLTexture> t) {
    MTLRenderPassDescriptor *p = [MTLRenderPassDescriptor renderPassDescriptor];
    p.colorAttachments[0].texture = t;
    p.colorAttachments[0].loadAction = MTLLoadActionClear;
    p.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    [[cb renderCommandEncoderWithDescriptor:p] endEncoding];
    [cb commit];
    const BOOL waited = nm_v2_host_test_waited(cb);
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) { printf("FAIL: %s\n", cb.error.description.UTF8String); ++sFailed; }
    return waited;
}

int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    setenv("NATIVE_METAL_SCANOUT_TWIN_DEFAULT", "1", 1);
    @autoreleasepool {
        id<MTLDevice> dev = nm_v2_create_host_test_device();
        id<MTLCommandQueue> queue = [dev newCommandQueue];

        // CARenderServerRenderDisplay: the caller makes a port for a new surface as large as the screen and keeps it until the reply.
        nm_v2_host_test_scan_answer = 0;
        IOSurfaceRef shot = surface(1080, 2392);
        mach_port_t port = IOSurfaceCreateMachPort(shot);
        check("a surface with a live port is in use", IOSurfaceIsInUse(shot), YES);
        IOSurfaceRef seen = IOSurfaceLookupFromMachPort(port);
        id<MTLTexture> t = target(dev, seen);
        check("screenshot: a twin", nm_v2_host_test_has_twin(t), NO);
        check("screenshot: waits", draw_waits(queue, t), YES);
        check("screenshot: waits the second time", draw_waits(queue, t), YES);
        mach_port_deallocate(mach_task_self(), port);

        // A screen buffer: drawn before it is shown the first time, and known to the kernel from then on.
        IOSurfaceRef screen = surface(1080, 2392);
        t = target(dev, screen);
        check("new screen buffer: a twin", nm_v2_host_test_has_twin(t), YES);
        check("new screen buffer: waits while the kernel does not know it", draw_waits(queue, t), YES);
        nm_v2_host_test_scan_answer = 1;
        check("screen buffer: waits", draw_waits(queue, t), NO);
        nm_v2_host_test_scan_answer = 0;
        check("screen buffer: waits later", draw_waits(queue, t), NO);

        // The display may hold it when it is wrapped again.
        nm_v2_host_test_scan_answer = 1;
        IOSurfaceRef held = surface(1080, 2392);
        port = IOSurfaceCreateMachPort(held);
        t = target(dev, held);
        check("shown and in use: a twin", nm_v2_host_test_has_twin(t), YES);
        check("shown and in use: waits", draw_waits(queue, t), NO);
        mach_port_deallocate(mach_task_self(), port);

        // Any other linear surface, whoever holds it.
        nm_v2_host_test_scan_answer = 0;
        IOSurfaceRef part = surface(300, 200);
        t = target(dev, part);
        check("small surface: a twin", nm_v2_host_test_has_twin(t), NO);
        check("small surface: waits", draw_waits(queue, t), YES);
        port = IOSurfaceCreateMachPort(part);
        check("small surface in use: waits", draw_waits(queue, t), YES);
        mach_port_deallocate(mach_task_self(), port);

        // A kernel that cannot tell: as before.
        nm_v2_host_test_scan_answer = -1;
        IOSurfaceRef old = surface(300, 200);
        t = target(dev, old);
        check("kernel cannot tell: waits", draw_waits(queue, t), YES);
        port = IOSurfaceCreateMachPort(old);
        check("kernel cannot tell, in use: waits", draw_waits(queue, t), NO);
        mach_port_deallocate(mach_task_self(), port);
    }
    printf(sFailed ? "SCREEN SURFACE TEST FAILED: %d\n" : "SCREEN SURFACE TEST PASSED\n", sFailed);
    return sFailed != 0;
}
