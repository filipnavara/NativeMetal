// Which IOSurfaces of the render server the GPU's work is waited for, and which get a compressed twin. Plain C++, so that the host test
// (tests/nmv2_screen_rules_test.mm) checks the rules the driver uses.
#pragma once
#include <cstdint>

// What the kernel says about a surface (NM_V2_SCAN_ASK). A screen buffer is NotYet until it has been shown the first time.
enum : uint8_t { kNMV2ShownNotYet = 0, kNMV2ShownYes = 1, kNMV2ShownCannotTell = 2 };

// The render server or replayd (`compositor` false) wrote to a linear IOSurface: must the call wait until the GPU is done?
// The display holds a flip until the GPU has finished, so its own surfaces need no wait. Anybody else may read the pixels with the CPU as
// soon as the call returns. IOSurfaceIsInUse says nothing about that: a surface that came through a Mach port counts as in use for as long
// as the port lives, so during the whole of CARenderServerRenderDisplay. Only a kernel that cannot tell leaves us with it.
static inline bool nm_v2_surface_write_waits(bool compositor, uint8_t shown, bool inUse, bool inExternalUpdate) {
    if (!compositor) return true;
    if (shown == kNMV2ShownCannotTell) return !inUse && !inExternalUpdate;
    return shown != kNMV2ShownYes;
}

// May a screen-sized surface that has no twin get one? A screen buffer is drawn before it is shown the first time, so NotYet has to count
// as one; but the render server makes those itself, and nobody holds them then. A surface somebody holds already came from outside.
static inline bool nm_v2_surface_gets_twin(uint8_t shown, bool inUse) {
    return shown != kNMV2ShownNotYet || !inUse;
}
