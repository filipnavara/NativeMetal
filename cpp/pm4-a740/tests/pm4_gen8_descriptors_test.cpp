// SPDX-License-Identifier: BSD-2-Clause-Patent
// gen8 (Adreno 810) only, build with -DNM_PM4_CHIP=A8XX: every descriptor packer must write gen8's layout, not A7XX's. The words are read back
// with gen8's masks. In gen8 word 0 is the address, so a descriptor left in the A7XX layout points anywhere and has format 0.
#include "pm4_a740/descriptors_a740.h"
#include "pm4_a740/mesa_a740_regs.hpp"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

static_assert(NM_PM4_CHIP >= A8XX, "build with -DNM_PM4_CHIP=A8XX");

#define GET(w, field) ((d[w] & A8XX_TEX_MEMOBJ_##w##_##field##__MASK) >> A8XX_TEX_MEMOBJ_##w##_##field##__SHIFT)
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s: %s (words %08x %08x %08x %08x %08x)\n", what, #c, d[0], d[1], d[2], d[3], d[4]); bad = true; } } while (0)

static bool bad = false;

static uint64_t address(const uint32_t *d) { return (uint64_t(GET(1, BASE_HI)) << 32u) | d[0]; }

int main() {
    {
        const char *what = "null texture";
        uint32_t d[16];
        for (uint32_t &w : d) w = 0xffffffffu;
        CHECK(nm_a740_pack_null_texture_descriptor(d) == NM_EMIT_OK);
        CHECK(address(d) == 0u);
        CHECK(GET(1, TYPE) == A6XX_TEX_BUFFER);
        CHECK(GET(2, WIDTH) == 0u && GET(2, HEIGHT) == 0u && GET(2, SAMPLES) == MSAA_ONE);
        CHECK(GET(3, FMT) == FMT6_8_8_8_8_UNORM);
        CHECK(GET(3, SWIZ_X) == A8XX_SWIZ_ZERO && GET(3, SWIZ_Y) == A8XX_SWIZ_ZERO);
        CHECK(GET(3, SWIZ_Z) == A8XX_SWIZ_ZERO && GET(3, SWIZ_W) == A8XX_SWIZ_ZERO);
        for (int i = 4; i < 16; ++i) CHECK(d[i] == 0u);
    }
    for (const uint64_t va : {UINT64_C(0x123456780), UINT64_C(0x1234567ad)}) {   // gen8 takes any first byte, without a texel offset
        const char *what = "byte buffer";
        uint32_t d[16];
        const uint64_t bytes = (UINT64_C(5) << 15u) + 77u;
        CHECK(nm_a740_pack_buffer_u8_descriptor(va, bytes, d) == NM_EMIT_OK);
        CHECK(address(d) == va);
        CHECK(GET(1, TYPE) == A6XX_TEX_BUFFER && GET(1, STRUCTSIZETEXELS) == 1u);
        CHECK(GET(2, WIDTH) == 77u && GET(2, HEIGHT) == 5u && GET(2, SAMPLES) == MSAA_ONE);
        CHECK(GET(3, FMT) == FMT6_8_UINT && GET(3, SWIZ_X) == A8XX_SWIZ_X);
    }
    {
        const char *what = "buffer";
        uint32_t d[16];
        CHECK(nm_a740_pack_buffer_descriptor(UINT64_C(0x123456782), 4096u, d) == NM_EMIT_OK);
        CHECK(address(d) == UINT64_C(0x123456782));
        CHECK(GET(1, TYPE) == A6XX_TEX_BUFFER && GET(2, WIDTH) == 2048u && GET(3, FMT) == FMT6_16_UINT);
    }
    {
        const char *what = "texture";
        uint32_t d[16];
        NmA740TextureDescParams p{};
        p.gpu_va = UINT64_C(0x123456000);
        p.width = 64u; p.height = 32u; p.depth_or_layers = 1u; p.stride_bytes = 256u; p.mip_levels = 1u; p.sample_count = 1u;
        p.pixel_format = NM_FMT_RGBA8_UNORM; p.layout = NM_LAYOUT_LINEAR; p.tex_type = NM_A740_TEX_2D;
        CHECK(nm_a740_pack_texture_descriptor(&p, d) == NM_EMIT_OK);
        CHECK(address(d) == p.gpu_va);
        CHECK(GET(1, TYPE) == A6XX_TEX_2D && GET(2, WIDTH) == 64u && GET(2, HEIGHT) == 32u && GET(3, FMT) == FMT6_8_8_8_8_UNORM);
    }
    if (!bad) std::printf("PASS: null texture, byte buffer, buffer and texture descriptors are in gen8's layout\n");
    return bad;
}
