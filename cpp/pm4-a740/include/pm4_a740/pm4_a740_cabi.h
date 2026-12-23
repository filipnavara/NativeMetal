/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/* Coarse-grained C ABI boundary between Rust metal-plan and C++ A740 PM4 emitter. */
#ifndef NATIVE_METAL_PM4_A740_CABI_H
#define NATIVE_METAL_PM4_A740_CABI_H

#include <stddef.h>
#include <stdint.h>

#include "native_metal/command_batch.h"
#include "native_metal/fence_contract.h"
#include "native_metal/resource_contract.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Opt-in flag enabling GMEM multi-tile draw-body outlining into IB2 (`CP_INDIRECT_BUFFER` 0x3f). */
#define NM_PM4_EMIT_FLAG_GMEM_IB2 (1u << 0)
/* Opt-in flag to skip copying legacy output bo_refs/relocs/fences arrays in NmPm4SegmentedResult
 * while preserving all internal emitter validation, BO tracking, and hazard/fusion checks. */
#define NM_PM4_EMIT_FLAG_NO_RELOC_TABLES (1u << 1)
/* Per-batch version of NATIVE_METAL_PREFER_GMEM_1X. Keep the caller's
 * single-sample GMEM preference, subject to normal eligibility and costs. */
#define NM_PM4_EMIT_FLAG_PREFER_GMEM_1X (1u << 2)

#define NM_PM4_LRZ_MAX_SLOTS 12u
#define NM_PM4_LRZ_TRACKER_FLAG_DISABLE_CROSS_PASS (1u << 0)

/* Active LRZ slot count inside NmPm4LrzTracker::slots[NM_PM4_LRZ_MAX_SLOTS]:
 * A750 uses 8 slots x 1.5 MiB = 12 MiB (fits 4K / 4096^2 shadows);
 * A740 uses 12 slots x 512 KiB = 6 MiB. */
static inline uint32_t nm_pm4_lrz_active_slots(uint32_t chip_id) {
    return (chip_id == NM_ADRENO750_CHIP_ID) ? 8u : 12u;
}

typedef struct NmPm4LrzSlot {
    uint64_t depth_va;
    uint64_t lrz_buf_va;
    uint64_t last_use_seq;
    uint32_t width;
    uint32_t height;
    uint32_t pixel_format;
    uint32_t clear_depth_bits;
    uint8_t valid;
    uint8_t prev_dir;                  /* 0=UNKNOWN, 1=LESS, 2=GREATER */
    uint8_t disable_write_for_rp;      /* 0 or 1 */
    uint8_t color_written_with_z_test; /* 0 or 1 */
    uint32_t reserved;
} NmPm4LrzSlot;

typedef struct NmPm4LrzTracker {
    uint64_t seq;
    uint32_t slot_bytes; /* per-slot byte capacity (e.g. 512 KiB inside 2 MiB lrz_scratch_bo) */
    uint32_t flags;      /* bitmask of NM_PM4_LRZ_TRACKER_FLAG_* */
    NmPm4LrzSlot slots[NM_PM4_LRZ_MAX_SLOTS];
} NmPm4LrzTracker;

typedef struct NmPm4EmitConfig {
    uint32_t max_dwords_per_ib;
    uint32_t max_bo_refs_per_ib;
    uint32_t max_relocs_per_ib;
    uint32_t max_segments;
    uint32_t chip_id; /* 0 defaults to NM_ADRENO740_CHIP_ID; pass NM_ADRENO750_CHIP_ID for A750 */
    uint32_t flags;   /* bitmask of NM_PM4_EMIT_FLAG_* */
    uint64_t lrz_scratch_va;    /* optional 4 KiB-aligned GPU VA for intra-pass Sysmem HW LRZ */
    uint32_t lrz_scratch_bytes; /* byte capacity of lrz_scratch_va (0 disables HW LRZ) */
    uint32_t reserved_lrz;
    NmPm4LrzTracker *lrz_tracker; /* optional cross-pass persistent LRZ slot tracker (NULL = intra-pass only) */
    uint64_t vsc_bo_va;         /* optional 4 KiB-aligned GPU VA for HW VSC binning streams (0 disables HW VSC) */
    uint32_t vsc_bo_bytes;      /* byte capacity of vsc_bo_va (>= 4 MiB for 32-pipe A750 VSC) */
    uint32_t reserved_vsc;
} NmPm4EmitConfig;

/* Optional occlusion query scratch configuration passed to `*_with_oq` emit entry points
 * (preserves `sizeof(NmPm4EmitConfig) == 48` backwards compatibility). */
typedef struct NmPm4OqConfig {
    uint64_t scratch_va;          /* 32B-aligned GPU VA for 32B OQ scratch slots (0 disables OQ) */
    uint32_t scratch_bytes;       /* byte capacity of scratch_va (multiple of 32) */
    uint32_t reserved;
    NmResourceToken scratch_token;/* optional BO token (id != 0 -> added to segment bo_refs iff OQ emitted) */
} NmPm4OqConfig;

/* Intra-BO IB2 relocation entry emitted when NM_PM4_EMIT_FLAG_GMEM_IB2 outlines a multi-tile
 * GMEM draw body. `ib1_word_offset` points to payload[0] (`IB_BASE_LO`) of a 4-dword
 * `CP_INDIRECT_BUFFER` (0x3f) packet inside `segments[segment_index]`. */
typedef struct NmPm4Ib2Patch {
    uint32_t segment_index;
    uint32_t ib1_word_offset;
    uint32_t ib2_word_offset;
    uint32_t ib2_word_count;
} NmPm4Ib2Patch;

typedef struct NmPm4SegmentedResult {
    uint32_t *words;
    uint32_t word_count;
    NmIbSegmentDesc *segments;
    uint32_t segment_count;
    NmResourceToken *bo_refs;
    uint32_t bo_ref_count;
    NmRelocEntry *relocs;
    uint32_t reloc_count;
    NmFenceDependency *fences;
    uint32_t fence_count;
    uint32_t *ib2_words;
    uint32_t ib2_word_count;
    NmPm4Ib2Patch *ib2_patches;
    uint32_t ib2_patch_count;
} NmPm4SegmentedResult;

/* Consume an immutable validated CommandBatch and produce a SegmentedBatch of A740 PM4 IBs. */
NmEmitStatus nm_pm4_a740_emit_batch(const uint8_t *batch_bytes, size_t batch_len,
                                    uint64_t expected_as_generation,
                                    const NmPm4EmitConfig *config,
                                    NmPm4SegmentedResult *out_result);

/* Trusted in-process entry point strictly for batches freshly serialized in the same synchronous
 * commit call (`nm_v2_batch_commit`): runs all structural, ABI, bounds, overlap, generation,
 * resource, command, reloc, and fence validations while skipping redundant CRC32 re-hashing. */
NmEmitStatus nm_pm4_a740_emit_batch_inprocess(const uint8_t *batch_bytes, size_t batch_len,
                                              uint64_t expected_as_generation,
                                              const NmPm4EmitConfig *config,
                                              NmPm4SegmentedResult *out_result);

/* Zero-copy borrowed-TLS variant for synchronous single-thread in-process commits:
 * populates `out_result` with read-only pointers directly into the calling thread's
 * `SegmentedBatch` scratch (zero malloc/memcpy/free). Caller MUST call
 * `nm_pm4_a740_release_borrowed()` on the same thread before issuing another emit call. */
NmEmitStatus nm_pm4_a740_emit_batch_inprocess_borrowed(const uint8_t *batch_bytes, size_t batch_len,
                                                       uint64_t expected_as_generation,
                                                       const NmPm4EmitConfig *config,
                                                       NmPm4SegmentedResult *out_result);
NmEmitStatus nm_pm4_a740_emit_batch_with_oq(const uint8_t *batch_bytes, size_t batch_len,
                                            uint64_t expected_as_generation,
                                            const NmPm4EmitConfig *config,
                                            const NmPm4OqConfig *oq_config,
                                            NmPm4SegmentedResult *out_result);
NmEmitStatus nm_pm4_a740_emit_batch_inprocess_with_oq(
    const uint8_t *batch_bytes, size_t batch_len, uint64_t expected_as_generation,
    const NmPm4EmitConfig *config, const NmPm4OqConfig *oq_config,
    NmPm4SegmentedResult *out_result);
NmEmitStatus nm_pm4_a740_emit_batch_inprocess_borrowed_with_oq(
    const uint8_t *batch_bytes, size_t batch_len, uint64_t expected_as_generation,
    const NmPm4EmitConfig *config, const NmPm4OqConfig *oq_config,
    NmPm4SegmentedResult *out_result);
void nm_pm4_a740_release_borrowed(void);

/* Free buffers owned by NmPm4SegmentedResult. Safe to call on zeroed structs. */
void nm_pm4_a740_result_free(NmPm4SegmentedResult *result);

/* Read and clear the thread-local last failure site recorded during PM4 emit/pack. */
int nm_pm4_a740_take_last_failure(char *site_out, size_t site_cap,
                                  uint32_t *cmd_index_out, uint32_t *opcode_out);

/* Export a SegmentedResult to a Mesa .rd file on disk for offline cffdump verification. */
NmEmitStatus nm_pm4_a740_write_rd(const NmPm4SegmentedResult *result, uint64_t base_ib_va,
                                  const char *out_path);

/* Pre-compile the immutable subset of a render pipeline's A740 register state into raw PM4
 * dwords for upload into a persistent state segment bound via `CP_SET_DRAW_STATE` (group_id=0).
 * Returns NM_EMIT_ERR_OUT_OF_CAPACITY if out_capacity_words is smaller than required. */
NmEmitStatus nm_pm4_a740_compile_pso_draw_state(
    const NmRenderPipelinePayload *pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext,
    const NmRenderPipelineLinkageExtPayload *link_ext,
    const NmRenderPipelineExt2Payload *ext2,
    uint32_t *out_words,
    uint32_t out_capacity_words,
    uint32_t *out_word_count);

/* Pre-compile the immutable VS-only subset of a render pipeline for HW-VSC BINNING_PASS
 * (`CP_SET_DRAW_STATE` group_id=0, paired inline with `emit_render_pipeline_state_binning_dynamic`). */
NmEmitStatus nm_pm4_a740_compile_pso_draw_state_binning(
    const NmRenderPipelinePayload *pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext,
    const NmRenderPipelineLinkageExtPayload *link_ext,
    const NmRenderPipelineExt2Payload *ext2,
    uint32_t *out_words,
    uint32_t out_capacity_words,
    uint32_t *out_word_count);

/* Diagnostic counters for pre-VSC GMEM framebuffer-fetch guard telemetry (`nm04a` -> `nm04b`). */
typedef struct NmPm4FbGuardStats {
    uint64_t gmem_kept;
    uint64_t sysmem_demoted;
    uint64_t max_tiles_seen;
    uint64_t max_draws_seen;
    uint64_t max_barriers_seen;
} NmPm4FbGuardStats;

void nm_pm4_a740_get_fb_guard_stats(NmPm4FbGuardStats *out_stats);

/* Post-emitter render-pass mode telemetry (counts actually emitted GMEM vs SYSMEM passes). */
typedef struct NmPm4PassEmitStats {
    uint64_t gmem_emitted;
    uint64_t sysmem_emitted;
    uint64_t a740_high_tile_demoted;
} NmPm4PassEmitStats;

void nm_pm4_a740_get_pass_emit_stats(NmPm4PassEmitStats *out_stats);

/* Passes since the last call that were drawn directly and would have been drawn in tiles if the draws taken out (NM_NOP_REMOVED_DRAW)
 * did not count any more. */
uint64_t nm_pm4_a740_take_removed_draw_flips(void);

/* gen8 (Adreno 810), for the whole process, 0 (off) at first: once a direct pass orders overlapping primitives for its draws that read the
 * framebuffer, draws of this many vertices and more that do not read it run without that order, after a wait for the draws before them.
 * And how many draws have done so. */
void nm_pm4_a740_set_loose_shapes(uint32_t vertices);
uint64_t nm_pm4_a740_get_loosened_shapes(void);

/* A guard for debugging: what a render pass is about to write to or read from without a target behind it, so from address 0. Set a handler to
 * turn it on for the whole process, NULL (the default) turns it off. It is called on the thread that emits, once per bound pipeline or
 * attachment; a pass that is drawn in tiles can tell the same twice. The commands do not change. */
enum NmPm4Base0Kind {
    NM_PM4_BASE0_OUTPUT = 0,  /* color output `index` is on, the pass has no such attachment */
    NM_PM4_BASE0_DUAL,        /* the second source of the blending with color 0 is on, the pass has no color 0 */
    NM_PM4_BASE0_FETCH,       /* the shader reads color `index` of the framebuffer; the pass has none and loads no descriptor for it */
    NM_PM4_BASE0_ATTACHMENT,  /* attachment `index` is loaded, cleared or stored at address 0: 0-7 color, 8 depth, 9 separate stencil */
    NM_PM4_BASE0_RESOLVE,     /* color `index` is resolved to address 0 */
    NM_PM4_BASE0_KINDS
};
typedef struct NmPm4Base0Case {
    uint32_t kind;
    uint32_t index;
    uint32_t pass;        /* render passes begun before this one in the batch */
    uint32_t color_mask;  /* the colors the pass has */
    uint64_t fs_va;       /* the bound pipeline's fragment shader, 0 for an attachment */
} NmPm4Base0Case;
typedef void (*NmPm4Base0Handler)(const NmPm4Base0Case *found);
void nm_pm4_a740_set_base0_handler(NmPm4Base0Handler handler);

/* What the emitter wrote since the process started, for the UniXNU boot log (NativeMetal sends deltas about once a second):
 * see NmPm4EmitCounter. */
enum NmPm4EmitCounter {
    NM_PM4_CNT_PASSES = 0,        /* render passes begun */
    NM_PM4_CNT_PASS_KPX,          /* their render area, 1000 pixels */
    NM_PM4_CNT_COLOR_CLEARS,      /* color attachments cleared at pass begin */
    NM_PM4_CNT_CLEAR_KPX,         /* their area, 1000 pixels */
    NM_PM4_CNT_FILL_BARRIERS,     /* barriers around FILL_BUFFER A2D clears that emitted anything */
    NM_PM4_CNT_BARRIERS,          /* emit_a740_barrier calls that emitted anything */
    NM_PM4_CNT_EXPLICIT_BARRIERS, /* NM_CMD_BARRIER (memoryBarrier / hazard tracker) barriers that emitted anything */
    NM_PM4_CNT_FENCE_BARRIERS,    /* barriers for fence signals/waits (in and out of passes) that emitted anything */
    NM_PM4_CNT_WFI,               /* CP_WAIT_FOR_IDLE packets */
    NM_PM4_CNT_DRAWS,             /* CP_DRAW_INDX_OFFSET / CP_DRAW_INDIRECT / CP_DRAW_INDX_INDIRECT */
    NM_PM4_CNT_DISPATCHES,        /* CP_EXEC_CS / CP_EXEC_CS_INDIRECT */
    NM_PM4_CNT_BLITS,             /* CP_BLIT (A2D: clears, copies, resolves) */
    NM_PM4_CNT_PASS_END_BARRIERS, /* sysmem pass ends whose barrier emitted anything */
    NM_PM4_CNT_CLEAR_BARRIERS,    /* barriers after pass-begin clears that emitted anything */
    NM_PM4_CNT_LOAD_STATES,       /* CP_LOAD_STATE6/7 packets */
    NM_PM4_CNT_DWORDS,            /* dwords written through emit_pkt7/emit_pkt4 (headers included) */
    NM_PM4_CNT_COUNT
};
void nm_pm4_a740_get_emit_counters(uint64_t out[NM_PM4_CNT_COUNT]);

/* How many GMEM tiles each sysmem pass would take on this chip (nm_a740_plan_gmem_tiles_mrt), to see what a GMEM path
 * without binning could cover. Same delivery as the emit counters. */
enum NmPm4TileCounter {
    NM_PM4_TILE_PASSES_1 = 0,     /* passes that would fit in 1 tile */
    NM_PM4_TILE_PASSES_2_4,       /* 2..4 tiles */
    NM_PM4_TILE_PASSES_5_16,      /* 5..16 tiles */
    NM_PM4_TILE_PASSES_17,        /* 17 tiles or more */
    NM_PM4_TILE_KPX_1,            /* their render area, 1000 pixels, by the same buckets */
    NM_PM4_TILE_KPX_2_4,
    NM_PM4_TILE_KPX_5_16,
    NM_PM4_TILE_KPX_17,
    NM_PM4_TILE_PLAN_FAILED,      /* passes the planner could not tile */
    NM_PM4_TILE_DEPTH,            /* passes with a depth/stencil attachment */
    NM_PM4_TILE_LOAD,             /* passes loading a color attachment (LoadActionLoad) */
    NM_PM4_TILE_TRANSIENT,        /* passes storing no color attachment (all DontCare) */
    NM_PM4_TILE_UBWC,             /* passes rendering to a UBWC color attachment */
    NM_PM4_TILE_CLEAR,            /* passes clearing a color attachment */
    NM_PM4_TILE_SMALL_LOAD,       /* 1..4-tile passes that load a color attachment */
    NM_PM4_TILE_TOTAL_TILES,      /* tiles summed over all passes */
    NM_PM4_TILE_COUNT
};
void nm_pm4_a740_get_tile_counters(uint64_t out[NM_PM4_TILE_COUNT]);
uint64_t nm_pm4_a740_get_msaa_gmem_emitted(void);
void nm_pm4_a740_reset_pass_emit_stats(void);
/* Host-test override for opt-in NATIVE_METAL_ENABLE_A740_GMEM_CLEAR_UBWC (-1=env, 0=off, 1=on). */
void nm_pm4_a740_set_a740_gmem_clear_ubwc_override(int state);
/* Host-test override for A740 3D/HDR/MRT/0-draw <=4-tile SYSMEM routing (-1=env, 0=off, 1=on). */
void nm_pm4_a740_set_a740_3d_sysmem_1x_override(int state);
/* Host-test override for A740 1x SYSMEM default (NATIVE_METAL_PREFER_SYSMEM_1X, -1=env, 0=off, 1=on). */
void nm_pm4_a740_set_a740_prefer_sysmem_1x_override(int state);

/* Optional per-pass hardware CP_ALWAYS_ON_COUNTER profiler (zero overhead when unarmed). */
/* NATIVE_METAL_PROFILE_CTRS=1 layout inside the pass-profile BO: per timestamp slot, 52 dwords of
 * A7xx perf counters (SP slots 1..15, TP slots 1..4, UCHE slots 1..6, RBBM slot 0 GPU cycles; 64-bit LO/HI pairs) starting at
 * NM_PM4_PROF_CTR_OFFSET. The BO must then hold NM_PM4_PROF_CTR_OFFSET + max_slots * 208 bytes. */
#define NM_PM4_PROF_CTR_OFFSET 16384u
#define NM_PM4_PROF_CTR_DWORDS 52u

typedef struct NmPm4PassProfileEntry {
    uint32_t kind;        /* 1=RP_GMEM, 2=RP_SYSMEM, 3=COMPUTE, 4=BLIT, 5=COMPUTE_INDIRECT, 6=VSC_BIN, 7=TILE_SUB */
    uint32_t width;
    uint32_t height;
    uint16_t draws;
    uint16_t mrt;
    uint16_t tiles;
    uint16_t flags;       /* bit0=vsc, bit1=lrz, bit2=has_ds, bit3=c0_ubwc, bit4=c0_tiled, bit5=ds_ubwc, bit6=ds_load, bit7=ds_store, bit8=c0_load, bit9=c0_store */
    uint16_t c0_fmt;
    uint16_t ds_fmt;
    uint32_t ts_start_slot;
    uint32_t ts_end_slot;
    uint32_t barriers_before;
    uint32_t fs_stats;    /* bits0..5=max_full_regs, 6..11=max_half_regs, 12=spill, 13=w64, 14=late_z, 15=kill, 16=prefetch, 17..24=max_instrlen, 25=fb_fetch */
} NmPm4PassProfileEntry;

void nm_pm4_a740_profile_arm(uint64_t ts_bo_va, uint32_t max_slots);
uint32_t nm_pm4_a740_profile_take(NmPm4PassProfileEntry *out_entries, uint32_t max_entries,
                                  uint32_t *out_total_slots, uint32_t *out_batch_start_slot,
                                  uint32_t *out_batch_end_slot);

typedef struct NmPm4LinearFbProbeEntry {
    uint64_t sig;
    uint32_t start_slot;
    uint32_t end_slot;
} NmPm4LinearFbProbeEntry;

void nm_pm4_a740_linear_fb_adapt_arm(const uint64_t *promote_sigs, uint32_t promote_count,
                                     const uint64_t *cooldown_sigs, uint32_t cooldown_count,
                                     uint64_t probe_ts_va, uint32_t max_slots);
uint32_t nm_pm4_a740_linear_fb_adapt_take(NmPm4LinearFbProbeEntry *out_probes, uint32_t max_probes,
                                          uint32_t *out_saw_candidate);

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_PM4_A740_CABI_H */
