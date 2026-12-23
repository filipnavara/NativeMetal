// SPDX-License-Identifier: BSD-2-Clause-Patent
// nm_pm4_a740_set_base0_handler: the guard that tells what a pass writes or reads without a target. Random direct passes with missing colors:
// what it tells about outputs must be what SP_PS_OUTPUT_MASK in the commands says, and the commands must be the same with and without it.
// Then one pass for each other kind. Build with -DNM_PM4_CHIP=A8XX.
#undef NDEBUG
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "native_metal/command_batch.h"
#include "pm4_a740/ib_writer.hpp"
#include "pm4_a740/pm4_a740_cabi.h"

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

struct Told { uint32_t kind, index, pass; uint64_t fs; bool operator==(const Told &) const = default; };
std::vector<Told> told;
void hear(const NmPm4Base0Case *c) { told.push_back({c->kind, c->index, c->pass, c->fs_va}); }

constexpr uint64_t kFs = 0x1C2010000ull;
struct Pipe { NmRenderPipelinePayload pl{}; NmRenderPipelineMrtExtPayload mrt{}; NmRenderPipelineLinkageExtPayload link{}; NmRenderPipelineExt2Payload ext2{}; };
struct Pass {
    uint8_t colors = 1u;       // bit i: the pass has color i
    uint8_t gone = 0u;         // bit i: it has, but at address 0
    bool gmem = false, depth_gone = false;
    std::vector<Pipe> pipes;
};
Pipe pipe(uint8_t outputs, uint8_t fetches = 0u) {
    Pipe p;
    auto &l = p.pl;
    l.vs_va = 0x1C2000000ull; l.fs_va = kFs;
    l.vs_constlen_vec4s = l.fs_constlen_vec4s = 4; l.vs_instrlen = l.fs_instrlen = 2; l.vs_full_regs = l.fs_full_regs = 2;
    l.vpc_stride = 4; l.psize_loc = 255; l.vs_out_count = 1; l.ps_ij_persp_pixel_regid = 0xFC; l.sample_count = 1; l.color_write_mask = 0xF;
    l.mrt0_format = outputs & 1u ? NM_FMT_BGRA8_UNORM : NM_FMT_NONE;
    l.fs_flags = static_cast<uint32_t>(fetches) << 8u;
    p.mrt.fs_depth_regid = p.mrt.fs_smask_regid = 0xFC;
    for (uint32_t i = 0; i < 8u; ++i) {
        p.mrt.mrts[i].ps_output_regid = outputs & (1u << i) ? static_cast<uint8_t>(i * 4u) : 0xFCu;
        if (!(outputs & (1u << i))) continue;
        p.mrt.mrt_count = i + 1u;
        p.mrt.mrts[i].pixel_format = NM_FMT_BGRA8_UNORM;
        p.mrt.mrts[i].color_write_mask = 0xF;
    }
    auto &k = p.link;
    k.layer_loc = k.viewport_loc = k.primid_loc = k.viewid_loc = 255;
    k.fs_face_regid = k.fs_sample_id_regid = k.fs_sample_mask_in_regid = k.fs_coord_xy_regid = k.fs_coord_zw_regid = k.fs_stencilref_regid = 0xFC;
    for (auto &r : k.fs_ij_regid) r = 0xFC;
    p.ext2.clip_dist_03_loc = p.ext2.clip_dist_47_loc = 0xFF;
    return p;
}
Pipe second_source(uint8_t outputs) {
    Pipe p = pipe(outputs | 1u);
    p.mrt.mrts[0].blend_enable = 1u;
    p.mrt.mrts[1].ps_output_regid = 4u;
    p.link.flags |= NM_LINK_FLAG_DUAL_SRC_BLEND;
    return p;
}

std::vector<uint32_t> emit(const std::vector<Pass> &passes, bool guard, NmEmitStatus want = NM_EMIT_OK) {
    constexpr uint64_t gen = 7;
    constexpr uint32_t dim = 64u;
    std::vector<NmResourceDescriptor> ress = {make_res(3, NM_RES_SHADER_BINARY, 0x1C2000000ull, 4096, gen), make_res(4, NM_RES_SHADER_BINARY, kFs, 4096, gen)};
    for (uint32_t i = 0; i < 9u; ++i)
        ress.push_back(make_res(10u + i, NM_RES_TEXTURE_2D, 0x1C0000000ull + i * 0x100000ull, dim * dim * 4u, gen, NM_FMT_BGRA8_UNORM, dim, dim, dim * 4u));
    std::vector<uint8_t> pay;
    const auto put = [&](const void *v, size_t n) { const size_t off = (pay.size() + 7u) & ~size_t{7}; pay.resize(off + n); std::memcpy(pay.data() + off, v, n); return static_cast<uint32_t>(off); };
    std::vector<NmCommandRecord> cmds;
    uint64_t id = 0u;
    for (const Pass &p : passes) {
        const auto cmd = [&](uint16_t op) -> NmCommandRecord & {
            NmCommandRecord r{};
            r.opcode = op;
            r.flags = op == NM_CMD_END_PASS ? NM_CMD_FLAG_SAFE_SPLIT_POINT : NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            r.pass_id = static_cast<uint32_t>(id);
            cmds.push_back(r);
            return cmds.back();
        };
        ++id;
        NmRenderPassBeginPayload rp{};
        rp.render_width = rp.render_height = dim; rp.sample_count = 1; rp.reserved = 1;
        rp.render_mode = p.gmem ? NM_RENDER_MODE_GMEM : NM_RENDER_MODE_SYSMEM;
        for (uint32_t i = 0; i < 8u; ++i) {
            if (!(p.colors & (1u << i))) continue;
            rp.color_count = i + 1u;
            auto &a = rp.colors[i];
            a.va = p.gone & (1u << i) ? 0ull : ress[2u + i].gpu_addr.va;
            a.width = a.height = dim; a.pixel_format = NM_FMT_BGRA8_UNORM; a.stride_bytes = dim * 4u; a.size_bytes = dim * dim * 4u;
            a.load_action = NM_LOAD_ACTION_LOAD; a.store_action = NM_STORE_ACTION_STORE;
        }
        if (p.depth_gone) {
            rp.has_depth_stencil = 1u;
            auto &d = rp.depth_stencil;
            d.width = d.height = dim; d.pixel_format = NM_FMT_DEPTH32_FLOAT; d.layout = NM_LAYOUT_TILED_6_3; d.stride_bytes = dim * 4u; d.size_bytes = dim * dim * 4u;
            d.load_action = NM_LOAD_ACTION_LOAD;
        }
        auto &b = cmd(NM_CMD_BEGIN_PASS);
        b.payload_offset = put(&rp, sizeof rp); b.payload_bytes = sizeof rp; b.inline_args[0] = id; b.inline_args[1] = 1;
        b.resource_start = 2; b.resource_count = 8;
        for (const Pipe &q : p.pipes) {
            auto &k = cmd(NM_CMD_BIND_RENDER_PIPELINE);
            k.resource_start = 0; k.resource_count = 2;
            k.payload_offset = put(&q.pl, sizeof q.pl);
            put(&q.mrt, sizeof q.mrt); put(&q.link, sizeof q.link); put(&q.ext2, sizeof q.ext2);
            k.payload_bytes = static_cast<uint32_t>(pay.size()) - k.payload_offset;
            auto &d = cmd(NM_CMD_DRAW_PRIMITIVES);
            d.inline_args[0] = NM_PRIM_TRIANGLE_LIST; d.inline_args[1] = 3ull << 32u; d.inline_args[2] = 1u;
        }
        cmd(NM_CMD_END_PASS).inline_args[0] = id;
    }
    const auto batch = build_batch(gen, cmds, ress, {}, {}, pay);
    nm::pm4::IbLimits lim{};
    lim.emit_ib1_preamble = false;
    nm::pm4::SegmentedBatch sb{};
    told.clear();
    nm_pm4_a740_set_base0_handler(guard ? hear : nullptr);
    const auto st = nm::pm4::emit_command_batch(batch.data(), batch.size(), gen, lim, sb);
    nm_pm4_a740_set_base0_handler(nullptr);
    if (want != NM_EMIT_OK) { assert(st != NM_EMIT_OK); return {}; }
    if (st != NM_EMIT_OK) {
        char at[96] = "?";
        (void)nm_pm4_a740_take_last_failure(at, sizeof at, nullptr, nullptr);
        std::fprintf(stderr, "emit status %d at %s\n", static_cast<int>(st), at);
    }
    assert(st == NM_EMIT_OK);
    return sb.words;
}

// SP_PS_OUTPUT_MASK at each draw, a bit per output.
std::vector<uint8_t> outputs(const std::vector<uint32_t> &w) {
    const uint32_t reg = A6XX_SP_PS_OUTPUT_MASK(.dword = 0u).reg;
    std::vector<uint8_t> out;
    uint32_t now = 0u;
    for (size_t i = 0; i < w.size();) {
        const uint32_t hdr = w[i], type = hdr >> 28u, cnt = type == 4u ? hdr & 0x7Fu : hdr & 0x7FFFu, op = hdr >> 16u & 0x7Fu;
        assert(type == 4u || type == 7u);
        if (type == 4u) {
            for (uint32_t k = 0; k < cnt; ++k) if ((hdr >> 8u & 0x3FFFFu) + k == reg) now = w[i + 1u + k];
        } else if (op == CP_CONTEXT_REG_BUNCH) {
            for (uint32_t k = 0; k + 1u < cnt; k += 2u) if (w[i + 1u + k] == reg) now = w[i + 2u + k];
        } else if (op == CP_DRAW_INDX_OFFSET || op == CP_DRAW_AUTO) {
            uint8_t on = 0u;
            for (uint32_t k = 0; k < 8u; ++k) if (now >> (k * 4u) & 0xFu) on |= static_cast<uint8_t>(1u << k);
            out.push_back(on);
        }
        i += 1u + cnt;
    }
    return out;
}

int failed = 0;
void check(const char *what, bool ok) { std::printf("%s %s\n", ok ? "PASS" : "FAIL", what); failed += !ok; }

void random_passes() {
    std::mt19937 rnd(4);
    uint32_t cases = 0u, dual = 0u, draws = 0u;
    bool right = true, same = true;
    for (uint32_t n = 0; n < 20000u && right && same; ++n) {
        std::vector<Pass> ps(1u + rnd() % 3u);
        std::vector<Told> want;
        for (Pass &p : ps) {
            p.colors = static_cast<uint8_t>(rnd() & 0xFu);
            if (!p.colors) p.colors = 1u << rnd() % 4u;
            for (uint32_t k = 1u + rnd() % 3u; k; --k) {
                Pipe q = rnd() % 4u ? pipe(static_cast<uint8_t>(rnd() & 0xFu)) : second_source(0u);
                if (rnd() % 4u == 0u) q.ext2.reserved0 = 0xFu << (rnd() % 4u * 4u);       // a constant output
                if (rnd() % 8u == 0u) q.mrt.mrts[rnd() % 4u].ps_output_regid = 0xFCu;     // a color that the shader leaves out
                q.pl.fs_va = kFs + 256u * k;  // so that no two are the same
                p.pipes.push_back(q);
            }
        }
        const auto words = emit(ps, true);
        const auto heard = told;
        const auto on = outputs(words);
        size_t d = 0;
        for (uint32_t i = 0; i < ps.size(); ++i) for (const Pipe &q : ps[i].pipes) {
            if (d == on.size()) { right = false; break; }
            const uint8_t w = on[d++];
            const bool two = (q.link.flags & NM_LINK_FLAG_DUAL_SRC_BLEND) != 0u;
            for (uint32_t k = 0; k < 8u; ++k) {
                if (!(w & (1u << k))) continue;
                if (two && k == 1u) {
                    if (ps[i].colors & 1u) continue;
                    want.push_back({NM_PM4_BASE0_DUAL, k, i, q.pl.fs_va}); ++dual;
                } else if (!(ps[i].colors & (1u << k))) want.push_back({NM_PM4_BASE0_OUTPUT, k, i, q.pl.fs_va});
            }
        }
        draws += static_cast<uint32_t>(d);
        cases += static_cast<uint32_t>(want.size());
        right = right && d == on.size() && heard == want;
        same = words == emit(ps, false) && told.empty();
        if (!right) std::printf("round %u: heard %zu, the commands say %zu\n", n, heard.size(), want.size());
    }
    std::printf("%u draws, %u without a target, %u of them a second source\n", draws, cases, dual);
    check("outputs: the guard tells what the commands turn on", right && dual > 100u);
    check("the commands are the same with and without the guard", same);
}

void single(const char *what, const std::vector<Pass> &ps, const std::vector<Told> &want, NmEmitStatus st = NM_EMIT_OK) {
    (void)emit(ps, true, st);
    // A pass in tiles tells the same more than once.
    std::vector<Told> heard;
    for (const Told &t : told) { bool known = false; for (const Told &h : heard) known |= h == t; if (!known) heard.push_back(t); }
    const bool ok = heard == want;
    if (!ok) for (const Told &t : heard) std::printf("  heard kind %u index %u pass %u\n", t.kind, t.index, t.pass);
    check(what, ok);
}

}  // namespace

int main() {
    random_passes();
    const Pass fine{.pipes = {pipe(1)}};
    single("a pass with all it needs: silent", {fine}, {});
    single("a color that is missing is turned off: silent", {{.colors = 2, .pipes = {pipe(3)}}}, {});
    single("second source without color 0, in the second pass", {fine, {.colors = 4, .pipes = {second_source(4)}}}, {{NM_PM4_BASE0_DUAL, 1u, 1u, kFs}});
    single("second source with color 0: silent", {{.pipes = {second_source(0)}}}, {});
    single("fetch of color 0: silent", {{.pipes = {pipe(1, 1)}}}, {});
    single("fetch of a missing color 1", {{.pipes = {pipe(1, 3)}}}, {{NM_PM4_BASE0_FETCH, 1u, 0u, kFs}});
    single("fetch of a missing color 1 below one that is loaded: silent", {{.colors = 5, .pipes = {pipe(1, 3), pipe(1, 4)}}}, {});
    single("the same in tiles", {{.gmem = true, .pipes = {pipe(1, 3)}}}, {{NM_PM4_BASE0_FETCH, 1u, 0u, kFs}});
    single("color 0 at address 0", {{.gone = 1, .pipes = {pipe(1)}}}, {{NM_PM4_BASE0_ATTACHMENT, 0u, 0u, 0u}}, NM_EMIT_ERR_INVALID_ARGUMENT);
    single("depth at address 0", {{.depth_gone = true, .pipes = {pipe(1)}}}, {{NM_PM4_BASE0_ATTACHMENT, 8u, 0u, 0u}}, NM_EMIT_ERR_INVALID_ARGUMENT);
    std::printf("%d failed\n", failed);
    return failed != 0;
}
