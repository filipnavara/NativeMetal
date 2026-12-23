// SPDX-License-Identifier: BSD-2-Clause-Patent
// gen8 (Adreno 810) only, build with -DNM_PM4_CHIP=A8XX: GRAS_SC_CNTL.single_prim_mode at every draw.
// A draw that reads the framebuffer must run with FLUSH_PER_OVERLAP_AND_OVERWRITE, in SYSMEM and in GMEM, whether the
// target has UBWC or not. Once a pass runs that way it stays so, and only its first framebuffer-fetch barrier is emitted:
// later ones would drain the GPU for overlaps GRAS already orders. Draws before the first such draw keep NO_FLUSH.
// NATIVE_METAL_A810_FB_BARRIERS=1: every barrier again, and NO_FLUSH for the draws between. NATIVE_METAL_A810_FB_ORDER=0:
// the A740 rule. nm_pm4_a740_set_loose_shapes: a plain draw with many vertices goes back to NO_FLUSH, after a wait; the next draw that
// reads gets its order and its barrier again. The test expects what its environment asks for. It also checks that compute registers say THREAD128.

#undef NDEBUG
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include "native_metal/command_batch.h"
#include "pm4_a740/ib_writer.hpp"
#include "pm4_a740/pm4_a740_cabi.h"
#include "pm4_a740/ubwc_a740.h"

static_assert(nm::pm4::IbWriter::kGen8, "build with -DNM_PM4_CHIP=A8XX");

namespace {

NmResourceDescriptor make_res(uint64_t id, uint16_t kind, uint64_t va, uint64_t size,
                              uint64_t as_gen, uint16_t fmt = NM_FMT_NONE,
                              uint32_t w = 0, uint32_t h = 0, uint32_t stride = 0,
                              uint16_t layout = NM_LAYOUT_LINEAR) {
    NmResourceDescriptor d{};
    d.token.id = id;
    d.token.generation = 1;
    d.token.kind = kind;
    d.gpu_addr.va = va;
    d.gpu_addr.address_space_generation = as_gen;
    d.gpu_addr.size_bytes = size;
    d.gpu_addr.align_bytes = 4096;
    d.visibility.coherency_mode = NM_COHERENCY_OWNED_COHERENT;
    d.visibility.cpu_access_mask = 3;
    d.visibility.gpu_access_mask = 3;
    d.layout = layout;
    d.pixel_format = fmt;
    d.width = w;
    d.height = h;
    d.stride_bytes = stride;
    return d;
}

std::vector<uint8_t> build_batch(uint64_t as_gen,
                                 const std::vector<NmCommandRecord> &cmds,
                                 const std::vector<NmResourceDescriptor> &ress,
                                 const std::vector<NmRelocEntry> &rels,
                                 const std::vector<NmFenceDependency> &fences,
                                 const std::vector<uint8_t> &payload) {
    NmCommandBatchHeader hdr{};
    hdr.magic = NM_COMMAND_BATCH_MAGIC;
    hdr.abi_major = NM_COMMAND_BATCH_ABI_MAJOR;
    hdr.abi_minor = NM_COMMAND_BATCH_ABI_MINOR;
    hdr.header_bytes = sizeof(NmCommandBatchHeader);
    hdr.feature_bits = 1;
    hdr.backend_kind = NM_BACKEND_LINUX_MSM;
    hdr.flags = NM_BATCH_FLAG_RELEASE_NO_SAMPLING;
    hdr.address_space_generation = as_gen;
    hdr.batch_id = 100;
    hdr.command_count = static_cast<uint32_t>(cmds.size());
    hdr.resource_count = static_cast<uint32_t>(ress.size());
    hdr.reloc_count = static_cast<uint32_t>(rels.size());
    hdr.fence_count = static_cast<uint32_t>(fences.size());

    uint32_t off = sizeof(NmCommandBatchHeader);
    hdr.commands_offset = off;
    hdr.commands_bytes = hdr.command_count * static_cast<uint32_t>(sizeof(NmCommandRecord));
    off += hdr.commands_bytes;

    hdr.resources_offset = off;
    hdr.resources_bytes = hdr.resource_count * static_cast<uint32_t>(sizeof(NmResourceDescriptor));
    off += hdr.resources_bytes;

    hdr.relocs_offset = off;
    hdr.relocs_bytes = hdr.reloc_count * static_cast<uint32_t>(sizeof(NmRelocEntry));
    off += hdr.relocs_bytes;

    hdr.fences_offset = off;
    hdr.fences_bytes = hdr.fence_count * static_cast<uint32_t>(sizeof(NmFenceDependency));
    off += hdr.fences_bytes;

    hdr.payload_offset = off;
    hdr.payload_bytes = static_cast<uint32_t>(payload.size());
    off += hdr.payload_bytes;
    hdr.total_bytes = off;

    std::vector<uint8_t> out(off, 0);
    std::memcpy(out.data(), &hdr, sizeof(hdr));
    if (!cmds.empty()) std::memcpy(out.data() + hdr.commands_offset, cmds.data(), hdr.commands_bytes);
    if (!ress.empty()) std::memcpy(out.data() + hdr.resources_offset, ress.data(), hdr.resources_bytes);
    if (!rels.empty()) std::memcpy(out.data() + hdr.relocs_offset, rels.data(), hdr.relocs_bytes);
    if (!fences.empty()) std::memcpy(out.data() + hdr.fences_offset, fences.data(), hdr.fences_bytes);
    if (!payload.empty()) std::memcpy(out.data() + hdr.payload_offset, payload.data(), hdr.payload_bytes);

    uint32_t crc = nm_command_batch_compute_checksum(out.data(), out.size());
    std::memcpy(out.data() + offsetof(NmCommandBatchHeader, checksum), &crc, sizeof(crc));
    return out;
}


constexpr uint64_t kTimeVa = 0x1D0000000ull, kCyclesVa = kTimeVa + 0x20000u;
constexpr uint64_t kSamplesVa = kTimeVa + 0x800u;

struct Case {
    const char *name;
    bool ubwc;       // color(0) layout
    bool gmem;       // small pass with a memoryless coverage target, stays in GMEM
    bool pass_order; // planner's RASTER_ORDER_FEEDBACK
};

struct Draw {
    bool reads;             // the framebuffer
    uint32_t vertices;
    bool indexed;
    bool barrier;           // a framebuffer-fetch barrier is asked for before it, as the driver does if an earlier draw since the last one overlaps
    bool barrier_after_bind;
    bool bind;              // false: the pipeline of the draw before
    uint32_t instances = 1u;
};
std::vector<Draw> five(uint32_t plain) {
    return {{false, plain, false, false, false, true}, {true, 96u, false, true, false, true}, {false, plain, false, false, false, true},
            {true, 96u, false, true, false, true}, {true, 96u, false, true, false, true}};
}

struct Seen {
    std::vector<uint32_t> modes;  // single_prim_mode in force at each draw
    uint32_t drains = 0;          // CP_WAIT_FOR_IDLE between the first and the last draw
    std::vector<uint32_t> waits;  // the same before each draw, and of these those with a clean of the color cache before them
    std::vector<uint32_t> fences;
};

// The body of a one-tile GMEM pass is in the IB itself.
Seen scan(const std::vector<uint32_t> &words) {
    const uint32_t reg = GRAS_SC_CNTL(A8XX, .dword = 0u).reg;
    Seen out;
    uint32_t mode = 0xFFu, waits = 0, fences = 0;
    bool cleaned = false;
    for (size_t i = 0; i < words.size();) {
        const uint32_t hdr = words[i], type = hdr >> 28u;
        const uint32_t cnt = type == 4u ? (hdr & 0x7Fu) : (hdr & 0x7FFFu);
        if (type == 4u) {
            const uint32_t base = (hdr >> 8u) & 0x3FFFFu;
            if (reg >= base && reg < base + cnt) mode = (words[i + 1u + reg - base] >> 3u) & 3u;
        } else if (type == 7u) {
            const uint32_t op = (hdr >> 16u) & 0x7Fu;
            if (op == CP_CONTEXT_REG_BUNCH) {
                for (uint32_t k = 0; k + 1u < cnt; k += 2u) {
                    if (words[i + 1u + k] == reg) mode = (words[i + 2u + k] >> 3u) & 3u;
                }
            } else if (op == CP_DRAW_INDX_OFFSET) {
                if (!out.modes.empty()) out.drains += waits;
                out.waits.push_back(waits);
                out.fences.push_back(fences);
                waits = fences = 0;
                cleaned = false;
                out.modes.push_back(mode);
            } else if (op == CP_EVENT_WRITE7) {
                const uint32_t ev = words[i + 1u] & 0xFFu;
                cleaned = cleaned || ev == CCU_CLEAN_COLOR || ev == CCU_FLUSH_COLOR;
            } else if (op == CP_WAIT_FOR_IDLE) {
                ++waits;
                fences += cleaned;
            }
        } else {
            break;
        }
        i += 1u + cnt;
    }
    return out;
}

std::vector<uint32_t> emit(const Case &c, const std::vector<Draw> &draws, bool stamp_inside = false) {
    constexpr uint64_t gen = 7;
    const uint32_t dim = c.gmem ? 64u : 256u;
    NmA740Ubwc4Layout ubwc{};
    assert(nm_a740_compute_ubwc4_layout(dim, dim, NM_FMT_BGRA8_UNORM, 1u, 1u, 1u, &ubwc) == NM_EMIT_OK);
    const uint32_t stride = c.ubwc ? ubwc.pixel_pitch : dim * 4u;
    const uint64_t bytes = c.ubwc ? ubwc.total_bo_bytes : static_cast<uint64_t>(stride) * dim;
    const uint16_t layout = c.ubwc ? NM_LAYOUT_UBWC_4 : NM_LAYOUT_LINEAR;
    std::vector<NmResourceDescriptor> ress = {
        make_res(1, NM_RES_TEXTURE_2D, 0x1C0000000ull, bytes, gen, NM_FMT_BGRA8_UNORM, dim, dim, stride, layout),
        make_res(2, NM_RES_TEXTURE_2D, 0x1C1000000ull, dim * dim * 4ull, gen, NM_FMT_RG16_FLOAT, dim, dim, dim * 4u),
        make_res(3, NM_RES_SHADER_BINARY, 0x1C2000000ull, 4096, gen),
        make_res(4, NM_RES_SHADER_BINARY, 0x1C2010000ull, 4096, gen),
    };
    NmRenderPassBeginPayload rp{};
    rp.render_width = rp.render_height = dim;
    rp.sample_count = 1;
    rp.reserved = 1;
    rp.render_mode = c.gmem ? NM_RENDER_MODE_GMEM : NM_RENDER_MODE_SYSMEM;
    rp.color_count = c.gmem ? 2u : 1u;
    for (uint32_t i = 0; i < rp.color_count; ++i) {
        auto &a = rp.colors[i];
        a.va = ress[i].gpu_addr.va;
        a.width = a.height = dim;
        a.pixel_format = ress[i].pixel_format;
        a.layout = ress[i].layout;
        a.stride_bytes = ress[i].stride_bytes;
        a.size_bytes = ress[i].gpu_addr.size_bytes;
        a.load_action = i == 0u ? NM_LOAD_ACTION_LOAD : NM_LOAD_ACTION_CLEAR;
        a.store_action = i == 0u ? NM_STORE_ACTION_STORE : NM_STORE_ACTION_DONT_CARE;
    }
    NmRenderPipelinePayload fb{};
    fb.vs_va = ress[2].gpu_addr.va;
    fb.fs_va = ress[3].gpu_addr.va;
    fb.vs_constlen_vec4s = fb.fs_constlen_vec4s = 4;
    fb.vs_instrlen = fb.fs_instrlen = 2;
    fb.vs_full_regs = fb.fs_full_regs = 2;
    fb.vpc_stride = 4;
    fb.psize_loc = 255;
    fb.vs_out_count = 1;
    fb.ps_ij_persp_pixel_regid = 0xFC;
    fb.sample_count = 1;
    fb.mrt0_format = NM_FMT_BGRA8_UNORM;
    fb.color_write_mask = 0xFu;
    fb.fs_flags = 1u << 8u;  // reads color(0)
    NmRenderPipelinePayload plain = fb;
    plain.fs_flags = 0u;

    std::vector<uint8_t> pay;
    auto put = [&](const auto &v) {
        while (pay.size() % 8u) pay.push_back(0u);
        const uint32_t off = static_cast<uint32_t>(pay.size());
        pay.resize(off + sizeof(v));
        std::memcpy(pay.data() + off, &v, sizeof(v));
        return off;
    };
    const uint32_t rp_off = put(rp), plain_off = put(plain), fb_off = put(fb);
    std::vector<NmCommandRecord> cmds;
    auto cmd = [&](uint16_t op) -> NmCommandRecord & {
        NmCommandRecord r{};
        r.opcode = op;
        r.flags = op == NM_CMD_END_PASS ? NM_CMD_FLAG_SAFE_SPLIT_POINT : NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        r.pass_id = 1;
        cmds.push_back(r);
        return cmds.back();
    };
    auto &bp = cmd(NM_CMD_BEGIN_PASS);
    bp.resource_count = rp.color_count;
    bp.payload_offset = rp_off;
    bp.payload_bytes = sizeof(rp);
    bp.inline_args[0] = 1;
    bp.inline_args[1] = 1;
    bp.inline_args[2] = c.pass_order ? NM_BEGIN_PASS_FLAG_RASTER_ORDER_FEEDBACK : 0ull;
    if (stamp_inside) {  // as the pass timer does once a pass's clears are done
        auto &at = cmd(NM_CMD_WRITE_TIMESTAMP);
        at.inline_args[0] = kTimeVa + 8u;
        at.inline_args[2] = kSamplesVa;  // the pixels drawn so far, and again at the pass's end
    }
    for (const Draw &w : draws) {
        auto barrier = [&]() {
            auto &bar = cmd(NM_CMD_BARRIER);
            bar.flags |= NM_CMD_FLAG_REQUIRES_CACHE_FLUSH | NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
            bar.inline_args[0] = 1;  // framebuffer fetch only
        };
        if (w.barrier && !w.barrier_after_bind) barrier();
        if (w.bind) {
            auto &b = cmd(NM_CMD_BIND_RENDER_PIPELINE);
            b.resource_start = 2;
            b.resource_count = 2;
            b.payload_offset = w.reads ? fb_off : plain_off;
            b.payload_bytes = sizeof(fb);
        }
        if (w.barrier && w.barrier_after_bind) barrier();
        auto &d = cmd(w.indexed ? NM_CMD_DRAW_INDEXED_PRIMITIVES : NM_CMD_DRAW_PRIMITIVES);
        if (w.indexed) {
            d.inline_args[0] = 0x1C4000000ull;
            d.inline_args[1] = NM_PRIM_TRIANGLE_LIST;  // 16-bit indices
            d.inline_args[2] = w.vertices | static_cast<uint64_t>(w.instances) << 32u;
            d.inline_args[4] = w.vertices * 2ull;
        } else {
            d.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
            d.inline_args[1] = static_cast<uint64_t>(w.vertices) << 32u;
            d.inline_args[2] = w.instances;
        }
    }
    cmd(NM_CMD_END_PASS).inline_args[0] = 1;
    // As the pass timer does at the end of a pass: wait, then the time and the core clock's cycles.
    auto &idle = cmd(NM_CMD_BARRIER);
    idle.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT | NM_CMD_FLAG_REQUIRES_CACHE_FLUSH;
    auto &stamp = cmd(NM_CMD_WRITE_TIMESTAMP);
    stamp.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
    stamp.inline_args[0] = kTimeVa;
    stamp.inline_args[1] = kCyclesVa;
    if (stamp_inside) stamp.inline_args[2] = kSamplesVa | 1u;

    const auto batch = build_batch(gen, cmds, ress, {}, {}, pay);
    nm::pm4::IbLimits lim{};
    lim.emit_ib1_preamble = false;
    nm::pm4::SegmentedBatch sb{};
    const auto st = nm::pm4::emit_command_batch(batch.data(), batch.size(), gen, lim, sb);
    if (st != NM_EMIT_OK) std::printf("%s: emit status %d\n", c.name, static_cast<int>(st));
    if (stamp_inside && st != NM_EMIT_OK) return {};
    assert(st == NM_EMIT_OK);
    return sb.words;
}

// The stamp after a pass: a wait between the last draw and it, then CP_ALWAYS_ON_COUNTER and CP counter 0, 64 bits each. And the
// window scissor of a direct pass: the whole target, or its first pixel with NATIVE_METAL_NULL_PIXELS=1.
bool stamps_and_scissor(const Case &c, const std::vector<uint32_t> &words) {
    const char *e = std::getenv("NATIVE_METAL_NULL_PIXELS");
    const bool null_pixels = e && e[0] == '1' && !c.gmem;
    const uint32_t br = GRAS_SC_WINDOW_SCISSOR_BR(A8XX, .dword = 0u).reg;
    uint32_t waits = 0, scissor = ~0u;
    std::vector<std::vector<uint32_t>> stamps;
    for (size_t i = 0; i < words.size();) {
        const uint32_t hdr = words[i], type = hdr >> 28u;
        const uint32_t cnt = type == 4u ? (hdr & 0x7Fu) : (hdr & 0x7FFFu), op = (hdr >> 16u) & 0x7Fu;
        if (type == 4u) {
            const uint32_t base = (hdr >> 8u) & 0x3FFFFu;
            if (br >= base && br < base + cnt) scissor = words[i + 1u + br - base];
        } else if (op == CP_CONTEXT_REG_BUNCH) {
            for (uint32_t k = 0; k + 1u < cnt; k += 2u) if (words[i + 1u + k] == br) scissor = words[i + 2u + k];
        } else if (op == CP_DRAW_INDX_OFFSET) {
            waits = 0;
        } else if (op == CP_WAIT_FOR_IDLE) {
            ++waits;
        } else if (op == CP_REG_TO_MEM) {
            stamps.push_back({words[i + 1u], words[i + 2u], words[i + 3u]});
        }
        i += 1u + cnt;
    }
    auto wants = [](uint32_t reg, uint64_t va) {
        return std::vector<uint32_t>{reg | (2u << 18u) | (1u << 30u), static_cast<uint32_t>(va), static_cast<uint32_t>(va >> 32u)};
    };
    const bool stamped = waits > 0u && stamps.size() == 2u && stamps[0] == wants(0x08E7u, kTimeVa) && stamps[1] == wants(0x01B0u, kCyclesVa);
    const bool clipped = c.gmem || (scissor == 0u) == null_pixels;
    std::printf("%s %s: %zu stamps after %u waits, window ends at %08x\n", stamped && clipped ? "PASS" : "FAIL", c.name, stamps.size(), waits, scissor);
    return stamped && clipped;
}

// A pipeline compiled for 64 fibers: SP_CS_CNTL_0, SP_CS_WGE_CNTL and SP_CS_WIE_CNTL_1 say THREAD128, SP_PS_WAVE_CNTL
// THREAD64 (Mesa on devices without double threadsize). NATIVE_METAL_A810_CS_THREAD64=1: the compiled size.
bool compute_threadsize() {
    const char *e = std::getenv("NATIVE_METAL_A810_CS_THREAD64");
    const uint32_t want = e && e[0] == '1' ? THREAD64 : THREAD128;
    nm::pm4::IbLimits lim{};
    lim.emit_ib1_preamble = false;
    nm::pm4::IbWriter w(lim);
    assert(w.ensure_budget(256u, 0u, 0u, 0u) == NM_EMIT_OK);
    nm::pm4::PersistentComputeState cs{};
    cs.valid = true;
    cs.shader_va = 0x1C3000000ull;
    cs.constlen_vec4s = 4;
    cs.full_regs = 4;
    cs.thread128 = cs.compiled_thread128 = false;
    cs.local_id_regid = cs.linear_local_id_regid = 0xFCu;
    cs.wgid_constid = cs.wgsize_constid = cs.wgoffset_constid = 0xFCu;
    w.set_compute_state(cs);
    assert(w.emit_compute_pipeline_state(cs) == NM_EMIT_OK);
    assert(w.sync_compute_threadsize(false, 9u, 0) == NM_EMIT_OK);  // writes the three registers again
    nm::pm4::SegmentedBatch sb{};
    assert(w.finish(sb) == NM_EMIT_OK);
    const struct { uint32_t reg, mask, val; } regs[] = {
        {A6XX_SP_CS_CNTL_0(.dword = 0u).reg, static_cast<uint32_t>(A6XX_SP_CS_CNTL_0(.threadsize = THREAD128).value), want},
        {SP_CS_WGE_CNTL(A8XX, .dword = 0u).reg, static_cast<uint32_t>(SP_CS_WGE_CNTL(A8XX, .threadsize = THREAD128).value), want},
        {SP_CS_WIE_CNTL_1(A8XX, .dword = 0u).reg, static_cast<uint32_t>(SP_CS_WIE_CNTL_1(A8XX, .threadsize = THREAD128).value), want},
        {SP_PS_WAVE_CNTL(A8XX, .dword = 0u).reg, static_cast<uint32_t>(SP_PS_WAVE_CNTL(A8XX, .threadsize = THREAD128).value), THREAD64},
    };
    uint32_t good[4] = {}, bad = 0;
    auto check = [&](uint32_t reg, uint32_t val) {
        for (uint32_t k = 0; k < 4u; ++k) {
            if (regs[k].reg != reg) continue;
            if (((val & regs[k].mask) != 0u) == (regs[k].val == THREAD128)) ++good[k]; else ++bad;
        }
    };
    for (size_t i = 0; i < sb.words.size();) {
        const uint32_t hdr = sb.words[i], type = hdr >> 28u;
        const uint32_t cnt = type == 4u ? (hdr & 0x7Fu) : (hdr & 0x7FFFu);
        if (type != 4u && type != 7u) break;
        if (type == 4u) {
            for (uint32_t k = 0; k < cnt; ++k) check(((hdr >> 8u) & 0x3FFFFu) + k, sb.words[i + 1u + k]);
        } else if (((hdr >> 16u) & 0x7Fu) == CP_CONTEXT_REG_BUNCH) {
            for (uint32_t k = 0; k + 1u < cnt; k += 2u) check(sb.words[i + 1u + k], sb.words[i + 2u + k]);
        }
        i += 1u + cnt;
    }
    const bool pass = bad == 0u && good[0] == 2u && good[1] == 2u && good[2] == 2u && good[3] == 1u;
    std::printf("%s compute threadsize: %u %u %u %u, %u wrong\n", pass ? "PASS" : "FAIL", good[0], good[1], good[2], good[3], bad);
    return pass;
}

// Random passes against what the picture needs, not against how the emitter does it. Rectangles in blocks of 64x32 stand for the draws; a
// barrier is asked for as the Metal side does: a draw that reads and overlaps something drawn since the last one asked for.
// 1. A draw that reads runs with the GPU's order.
// 2. It sees what overlapping draws before it have written: a barrier between, or both ran with the order.
// 3. A draw without the order that comes after a draw that reads: a wait between.
// 4. The limit counts: plain draws below it never leave the order, those above it always do. With 0 none does, and one barrier is all.
bool random_passes(uint32_t limit) {
    nm_pm4_a740_set_loose_shapes(limit);
    uint32_t rng = 0x2545F491u + limit;
    auto rnd = [&](uint32_t n) { rng ^= rng << 13u; rng ^= rng >> 17u; rng ^= rng << 5u; return rng % n; };
    uint64_t bad[5] = {}, loosened = 0, reading = 0;
    const uint64_t before = nm_pm4_a740_get_loosened_shapes();
    for (uint32_t pass = 0; pass < 3000u; ++pass) {
        const uint32_t n = 2u + rnd(14u);
        struct Box { uint32_t x0, y0, x1, y1; };
        std::vector<Box> box;
        std::vector<Draw> draws;
        uint32_t since = 0;
        auto meet = [&](uint32_t a, uint32_t b) { return box[a].x0 < box[b].x1 && box[b].x0 < box[a].x1 && box[a].y0 < box[b].y1 && box[b].y0 < box[a].y1; };
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t x = rnd(4u), y = rnd(4u);
            box.push_back({x, y, x + 1u + rnd(3u), y + 1u + rnd(3u)});
            static constexpr uint32_t kSizes[] = {3u, 6u, 48u, 54u, 63u, 64u, 66u, 300u, 1200u};
            Draw d{rnd(2u) != 0u, kSizes[rnd(9u)], rnd(2u) != 0u, false, rnd(2u) != 0u, true, rnd(4u) == 0u ? 2u : 1u};
            d.bind = i == 0u || draws.back().reads != d.reads || rnd(2u) != 0u;
            if (d.reads) for (uint32_t k = since; k < i; ++k) d.barrier = d.barrier || meet(k, i);
            if (d.barrier) since = i;
            draws.push_back(d);
        }
        const Seen got = scan(emit({"random", rnd(2u) != 0u, false, false}, draws));
        if (got.modes.size() != n) { ++bad[0]; continue; }
        bool ordered = false;
        uint32_t fences = 0;
        for (uint32_t i = 0; i < n; ++i) {
            const bool on = got.modes[i] == FLUSH_PER_OVERLAP_AND_OVERWRITE;
            reading += draws[i].reads;
            fences += i ? got.fences[i] : 0u;
            if (draws[i].reads && !on) ++bad[1];
            bool wait = false, fence = false;
            for (uint32_t k = i; k-- > 0u;) {
                wait = wait || got.waits[k + 1u];
                fence = fence || got.fences[k + 1u];
                const bool was = got.modes[k] == FLUSH_PER_OVERLAP_AND_OVERWRITE;
                if (draws[i].reads && meet(k, i) && !fence && !(was && on)) { ++bad[2]; break; }
                if (draws[k].reads && !on && !wait) { ++bad[3]; break; }
            }
            const bool large = limit && static_cast<uint64_t>(draws[i].vertices) * draws[i].instances >= limit;
            if (!draws[i].reads && ordered && on == large) ++bad[4];
            if (!draws[i].reads && ordered && !on) ++loosened;
            if (!draws[i].reads && !ordered && on) ++bad[4];
            ordered = on;
        }
        if (!limit && fences > 1u) ++bad[4];
    }
    const uint64_t counted = nm_pm4_a740_get_loosened_shapes() - before;
    const bool pass = !bad[0] && !bad[1] && !bad[2] && !bad[3] && !bad[4] && counted == loosened && reading > 1000u && (loosened > 1000u) == (limit && limit <= 64u);
    std::printf("%s random passes, limit %u: %llu draws read, %llu left the order (%llu counted); broken: %llu passes, %llu order, %llu barrier, %llu wait, %llu limit\n",
                pass ? "PASS" : "FAIL", limit, (unsigned long long)reading, (unsigned long long)loosened, (unsigned long long)counted, (unsigned long long)bad[0],
                (unsigned long long)bad[1], (unsigned long long)bad[2], (unsigned long long)bad[3], (unsigned long long)bad[4]);
    return pass;
}

// LRZ in a tiled pass: gen8 has none yet, so no draw may have it on. With it on and no buffer the GPU reads at whatever base address is
// left over (page faults at 0x2c00 on the phone). The second color target, which nobody keeps, holds the pass in tile memory. `size` 64: one
// tile; 256: several.
bool lrz_without_buffer(uint32_t size, bool load, bool stencil) {
    constexpr uint64_t gen = 7;
    const uint16_t format = stencil ? NM_FMT_DEPTH32_FLOAT_STENCIL8 : NM_FMT_DEPTH32_FLOAT;
    NmA740Tiled63Layout t63{};
    assert(nm_a740_compute_tiled63_layout(size, size, format, 1u, 1u, &t63) == NM_EMIT_OK);
    std::vector<NmResourceDescriptor> ress = {
        make_res(1, NM_RES_TEXTURE_2D, 0x1C0000000ull, size * size * 4ull, gen, NM_FMT_BGRA8_UNORM, size, size, size * 4u),
        make_res(2, NM_RES_TEXTURE_2D, 0x1C1000000ull, t63.total_bo_bytes, gen, format, size, size, t63.pixel_pitch, NM_LAYOUT_TILED_6_3),
        make_res(3, NM_RES_TEXTURE_2D, 0x1C2000000ull, size * size * 4ull, gen, NM_FMT_RG16_FLOAT, size, size, size * 4u),
        make_res(4, NM_RES_SHADER_BINARY, 0x1C3000000ull, 4096, gen),
        make_res(5, NM_RES_SHADER_BINARY, 0x1C3010000ull, 4096, gen),
    };
    NmRenderPassBeginPayload rp{};
    rp.render_width = rp.render_height = size;
    rp.sample_count = rp.reserved = 1;
    rp.render_mode = NM_RENDER_MODE_GMEM;
    rp.color_count = 2u;
    auto fill = [&](auto &a, const NmResourceDescriptor &r) {
        a.va = r.gpu_addr.va;
        a.width = a.height = size;
        a.pixel_format = r.pixel_format;
        a.layout = r.layout;
        a.stride_bytes = r.stride_bytes;
        a.size_bytes = r.gpu_addr.size_bytes;
        a.store_action = NM_STORE_ACTION_STORE;
    };
    fill(rp.colors[0], ress[0]);
    fill(rp.colors[1], ress[2]);
    rp.colors[0].load_action = rp.colors[1].load_action = NM_LOAD_ACTION_CLEAR;
    rp.colors[1].store_action = NM_STORE_ACTION_DONT_CARE;
    rp.has_depth_stencil = 1u;
    fill(rp.depth_stencil, ress[1]);
    rp.depth_stencil.load_action = load ? NM_LOAD_ACTION_LOAD : NM_LOAD_ACTION_CLEAR;
    NmRenderPipelinePayload pso{};
    pso.vs_va = ress[3].gpu_addr.va;
    pso.fs_va = ress[4].gpu_addr.va;
    pso.vs_constlen_vec4s = pso.fs_constlen_vec4s = 4;
    pso.vs_instrlen = pso.fs_instrlen = 2;
    pso.vs_full_regs = pso.fs_full_regs = 2;
    pso.vpc_stride = 4;
    pso.psize_loc = 255;
    pso.vs_out_count = 1;
    pso.ps_ij_persp_pixel_regid = 0xFC;
    pso.sample_count = 1;
    pso.mrt0_format = NM_FMT_BGRA8_UNORM;
    pso.color_write_mask = 0xFu;
    NmDepthStencilPayload ds{};
    ds.depth_test_enable = ds.depth_write_enable = 1u;
    ds.depth_compare_func = NM_COMPARE_LESS;
    ds.stencil_read_write_mask = 0xFFFFFFFFu;

    std::vector<uint8_t> pay;
    std::vector<NmCommandRecord> cmds;
    auto cmd = [&](uint16_t op) -> NmCommandRecord & {
        NmCommandRecord r{};
        r.opcode = op;
        r.flags = op == NM_CMD_END_PASS ? NM_CMD_FLAG_SAFE_SPLIT_POINT : NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        r.pass_id = 1;
        cmds.push_back(r);
        return cmds.back();
    };
    auto with = [&](NmCommandRecord &r, const auto &v) {
        while (pay.size() % 8u) pay.push_back(0u);
        r.payload_offset = static_cast<uint32_t>(pay.size());
        r.payload_bytes = sizeof(v);
        pay.resize(pay.size() + sizeof(v));
        std::memcpy(pay.data() + r.payload_offset, &v, sizeof(v));
    };
    auto &bp = cmd(NM_CMD_BEGIN_PASS);
    bp.resource_count = 3;
    bp.inline_args[0] = bp.inline_args[1] = 1;
    with(bp, rp);
    auto &bind = cmd(NM_CMD_BIND_RENDER_PIPELINE);
    bind.resource_start = 3;
    bind.resource_count = 2;
    with(bind, pso);
    with(cmd(NM_CMD_SET_DEPTH_STENCIL_STATE), ds);
    for (uint32_t i = 0; i < 2u; ++i) {
        auto &d = cmd(NM_CMD_DRAW_PRIMITIVES);
        d.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        d.inline_args[1] = 3ull << 32u;
        d.inline_args[2] = 1;
    }
    cmd(NM_CMD_END_PASS).inline_args[0] = 1;

    NmPm4LrzTracker lrz{};
    lrz.slot_bytes = 512u * 1024u;
    for (uint32_t i = 0; i < NM_PM4_LRZ_MAX_SLOTS; ++i) lrz.slots[i].lrz_buf_va = 0x1D1000000ull + i * 512ull * 1024ull;
    if (load) {  // as if a pass before had left its LRZ
        auto &s = lrz.slots[0];
        s.valid = 1u;
        s.depth_va = rp.depth_stencil.va;
        s.width = s.height = size;
        s.pixel_format = format;
    }
    nm::pm4::IbLimits lim{};
    lim.emit_ib1_preamble = false;
    lim.lrz_scratch_va = lrz.slots[0].lrz_buf_va;
    lim.lrz_scratch_bytes = NM_PM4_LRZ_MAX_SLOTS * lrz.slot_bytes;
    lim.lrz_tracker = &lrz;
    lim.vsc_bo_va = 0x1D4000000ull;
    lim.vsc_bo_bytes = 8u * 1024u * 1024u;
    NmPm4PassEmitStats stats{};
    nm_pm4_a740_reset_pass_emit_stats();
    const auto batch = build_batch(gen, cmds, ress, {}, {}, pay);
    nm::pm4::SegmentedBatch sb{};
    assert(nm::pm4::emit_command_batch(batch.data(), batch.size(), gen, lim, sb) == NM_EMIT_OK);
    nm_pm4_a740_get_pass_emit_stats(&stats);

    const uint32_t gras = GRAS_LRZ_CNTL(A8XX, .dword = 0u).reg, rb = A6XX_RB_LRZ_CNTL(.dword = 0u).reg;
    uint32_t on = 0, off = 0, draws = 0;
    for (size_t i = 0; i < sb.words.size();) {
        const uint32_t hdr = sb.words[i], type = hdr >> 28u;
        const uint32_t cnt = type == 4u ? (hdr & 0x7Fu) : (hdr & 0x7FFFu), op = (hdr >> 16u) & 0x7Fu;
        auto see = [&](uint32_t reg, uint32_t val) { if (reg == gras || reg == rb) ++((val & 1u) ? on : off); };
        if (type == 4u) {
            for (uint32_t k = 0; k < cnt; ++k) see(((hdr >> 8u) & 0x3FFFFu) + k, sb.words[i + 1u + k]);
        } else if (type == 7u && op == CP_CONTEXT_REG_BUNCH) {
            for (uint32_t k = 0; k + 1u < cnt; k += 2u) see(sb.words[i + 1u + k], sb.words[i + 2u + k]);
        } else if (type == 7u && op == CP_DRAW_INDX_OFFSET) {
            ++draws;
        }
        i += 1u + cnt;
    }
    const bool pass = stats.gmem_emitted == 1u && stats.sysmem_emitted == 0u && draws >= 2u && on == 0u && off > 0u;
    std::printf("%s tiled pass %ux%u, depth%s %s: LRZ switched on %u times, off %u times, %u draws, %llu passes tiled, %llu direct\n", pass ? "PASS" : "FAIL", size, size,
                stencil ? " and stencil" : "", load ? "loaded" : "cleared", on, off, draws, (unsigned long long)stats.gmem_emitted, (unsigned long long)stats.sysmem_emitted);
    return pass;
}

}  // namespace

int main() {
    auto env = [](const char *n) { const char *e = std::getenv(n); return e ? e[0] : '\0'; };
    const int rule = env("NATIVE_METAL_A810_FB_ORDER") == '0' ? 2 : env("NATIVE_METAL_A810_FB_BARRIERS") == '1' ? 1 : 0;
    const uint32_t N = NO_FLUSH, W = FLUSH_PER_OVERLAP_AND_OVERWRITE, O = FLUSH_PER_OVERLAP;
    using V = std::vector<uint32_t>;
    // Per rule: modes, waits between draws. A GMEM barrier is two waits, a SYSMEM one is one.
    struct { Case c; struct { V modes; uint32_t drains; } want[3]; } t[] = {
        {{"sysmem ubwc", true, false, false}, {{{N, W, W, W, W}, 1}, {{N, W, N, W, W}, 3}, {{N, O, N, O, O}, 3}}},
        {{"sysmem linear", false, false, false}, {{{N, W, W, W, W}, 1}, {{N, W, N, W, W}, 3}, {{N, N, N, N, N}, 3}}},
        {{"sysmem pass order", true, false, true}, {{{W, W, W, W, W}, 0}, {{W, W, W, W, W}, 3}, {{W, W, W, W, W}, 3}}},
        {{"gmem ubwc", true, true, false}, {{{W, W, W, W, W}, 2}, {{W, W, W, W, W}, 6}, {{N, N, N, N, N}, 6}}},
        {{"gmem linear", false, true, false}, {{{W, W, W, W, W}, 2}, {{W, W, W, W, W}, 6}, {{N, N, N, N, N}, 6}}},
    };
    bool ok = true;
    // Large plain draws with a limit: only the direct passes that order by themselves change. Small ones, or without a limit: nothing does.
    const V loose = {N, W, N, W, W};
    for (const auto &x : t) {
        for (const auto &[limit, plain] : {std::pair{0u, 96u}, {64u, 6u}, {64u, 63u}, {64u, 64u}, {64u, 96u}}) {
            nm_pm4_a740_set_loose_shapes(limit);
            const auto got = scan(emit(x.c, five(plain)));
            const bool changes = limit && plain >= limit && rule == 0 && !x.c.gmem && !x.c.pass_order;
            const bool pass = got.modes == (changes ? loose : x.want[rule].modes) && got.drains == (changes ? 3u : x.want[rule].drains);
            std::printf("%s %s, limit %u, plain draws of %u:", pass ? "PASS" : "FAIL", x.c.name, limit, plain);
            for (uint32_t m : got.modes) std::printf(" %u", m);
            std::printf(", %u waits\n", got.drains);
            ok = ok && pass;
        }
        nm_pm4_a740_set_loose_shapes(0u);
    }
    if (rule == 0) for (uint32_t limit : {0u, 1u, 48u, 64u, 100000u}) ok = random_passes(limit) && ok;
    nm_pm4_a740_set_loose_shapes(0u);
    for (const auto &x : t) {
        const auto words = emit(x.c, five(96u));
        const auto got = scan(words);
        ok = stamps_and_scissor(x.c, words) && ok;
        const auto &want = x.want[rule];
        const bool pass = got.modes == want.modes && got.drains == want.drains;
        std::printf("%s %s:", pass ? "PASS" : "FAIL", x.c.name);
        for (uint32_t m : got.modes) std::printf(" %u", m);
        std::printf(", %u waits\n", got.drains);
        ok = ok && pass;
    }
    // A timestamp inside a pass: once, before the first draw, in SYSMEM and in the body of a GMEM pass; the draws do not change.
    for (const auto &x : t) {
        const auto words = emit(x.c, five(96u), true);
        uint32_t stamps = 0, before = 0, draws = 0, first = 0, second = 0;
        for (size_t i = 0; i < words.size();) {
            const uint32_t type = words[i] >> 28u, cnt = type == 4u ? (words[i] & 0x7Fu) : (words[i] & 0x7FFFu), op = (words[i] >> 16u) & 0x7Fu;
            if (type == 7u && op == CP_DRAW_INDX_OFFSET) ++draws;
            if (type == 7u && op == CP_REG_TO_MEM && words[i + 2u] == static_cast<uint32_t>(kTimeVa + 8u)) { ++stamps; before += draws == 0u; }
            if (type == 7u && op == CP_EVENT_WRITE7 && words[i + 2u] == static_cast<uint32_t>(kSamplesVa)) {
                const bool end = (words[i + 1u] & CP_EVENT_WRITE7_0_SAMPLE_COUNT_END_OFFSET) != 0u;
                assert((words[i + 1u] & 0xFFu) == ZPASS_DONE && (words[i + 1u] & CP_EVENT_WRITE7_0_WRITE_SAMPLE_COUNT) != 0u);
                if (end) second += draws == 5u && first == 1u; else first += draws == 0u;
            }
            i += 1u + cnt;
        }
        const bool pass = stamps == 1u && before == 1u && first == 1u && second == 1u && scan(words).modes == x.want[rule].modes;
        std::printf("%s %s: %u stamps inside the pass, sample counts %u and %u\n", pass ? "PASS" : "FAIL", x.c.name, stamps, first, second);
        ok = ok && pass;
    }
    ok = compute_threadsize() && ok;
    for (uint32_t size : {64u, 256u}) for (bool load : {false, true}) for (bool stencil : {false, true}) ok = lrz_without_buffer(size, load, stencil) && ok;
    return ok ? 0 : 1;
}
