# Adreno 810 (iOS / iPadOS 27) build

This branch (`asteroids-a810`) runs NativeMetal on the Adreno 810 (SM7635, gen8, chip `0x44010000`) of the Nothing Phone (3a)
"asteroids" under UniXNU iOS 27. The driver replaces UniXNU's metal2vulkan + Turnip executable inside its GPU add-on.

## What you need

- A UniXNU checkout on `filipnavara/UniXNU` branch `asteroids-resync` (or newer), with its iOS 27 build working.
  It carries the Mesa patch this port depends on, `patches/mesa/ir3-a810-immediates-via-preamble.patch` (see below).
- Xcode with the iPhoneOS SDK (`xcrun --sdk iphoneos`).
- rustup toolchain `1.98.0` with `rust-src` (the Rust part is built for `arm64e-apple-ios` with `-Z build-std`).

## Steps

1. Build UniXNU's runtime once, so its output tree has the Mesa sources and the arm64e iOS Mesa build. Below,
   `TREE` stands for that tree, e.g. `UniXNU/out-ios/asteroids/ios-27.0.1-24A446/asteroids_ios27/tree`:
   `TREE/.cache/mesa-work` (pinned Mesa 85fda3b plus UniXNU's patches) and `TREE/build/mesa-tu-ios27`.
   If you change anything under `mesa-work`, record it as a patch in UniXNU's
   `scripts/data/adreno-compiler-inputs.json` (the runtime build refuses unrecorded Mesa changes), then rebuild every
   Mesa archive the bundle links (`MESA_LIBS` in `tools/build_ios_bundle.py`), since the bundle only links them. Rebuilding
   only the ir3 archive is not enough when a header changes: a `libir3encode.a` built against an older `ir3_shader.h`
   corrupts memory at run time.

   ```bash
   ninja -C TREE/build/mesa-tu-ios27 src/freedreno/ir3/libfreedreno_ir3.a src/freedreno/isa/libir3encode.a \
     src/freedreno/isa/libir3decode.a src/freedreno/common/libfreedreno_common.a src/compiler/nir/libnir.a \
     src/compiler/isaspec/libisaspec.a src/compiler/libcompiler.a src/util/libmesa_util.a \
     src/c11/impl/libmesa_util_c11.a src/util/libmesa_util_simd.a src/util/blake3/libblake3.a
   ```

2. Build the bundle from this repository:

   ```bash
   python3 tools/build_ios_bundle.py --chip a810 --mesa-src TREE/.cache/mesa-work --mesa-build TREE/build/mesa-tu-ios27 --pac-rewrite ../UniXNU/scripts/rust-pac-rewrite.py --out OUT
   ```

   It prints `PASS: NativeAdrenoMetal.bundle for a810 (A8XX), CDHash ...`. The executable is
   `OUT/NativeAdrenoMetal.bundle/NativeAdrenoMetal`.

3. Build UniXNU's kernel, runtime, payload and boot image as usual, with the executable swapped into the GPU add-on:

   ```bash
   NATIVE_METAL_EXECUTABLE=OUT/NativeAdrenoMetal.bundle/NativeAdrenoMetal ./unixnu build kernel runtime payload ...
   ```

   `scripts/build-adreno-metal-plugin.py` copies it in place of the AdrenoMetal executable, records its SHA-256 in
   `gpu-build.json` and prints `NOTE: NativeAdrenoMetal executable from NativeMetal`. Signing and trust follow as usual.

Bump `NM_AIR_CACHE_FORMAT_VERSION` (`cpp/air-to-nir/include/air_to_nir/air_cache_cabi.h`) whenever compiler output
changes, so devices drop their old shader cache.

## Gen8 notes

- Constants: on gen8, shader immediates uploaded with `CP_LOAD_STATE6` (`ST6_CONSTANTS`) do not reliably reach every wave.
  Mesa's own driver never uses that path there (`load_shader_consts_via_preamble`). The UniXNU Mesa patch makes ir3 also
  write immediates from the shader preamble on gen8; without it, uniform branches read wrong constants (noise under glass,
  corrupted wallpapers). Driver params for vertex and compute shaders still go through `CP_LOAD_STATE6` and are untested.
- Registers: the A810's register file is smaller than the A740's (`reg_size_vec4` 96 vs 128). A compute kernel with
  barriers and no fixed workgroup size is allocated for 1024 resident threads, 12 vec4 registers each, and a bigger one
  spills to DRAM (VideoToolbox's `VTMTSComputeFunction1x1` took ~200 ms per dispatch). Such a kernel is compiled again for
  512, then 256 threads (UniXNU Mesa patch `ir3-variable-workgroup-size-limit.patch`), and its
  `maxTotalThreadsPerThreadgroup` reports that size; a dispatch with larger groups is dropped instead of hanging the GPU.
- Boot log (UniXNU-asteroids): `[gpu cs]` names compute kernels that dispatch 1024-thread groups, and any dispatch dropped
  for exceeding its pipeline's limit (`!over max`). Per-encoder GPU timing (`kNMV2PassTiming`) is off: all command buffers
  sharing one timestamp buffer delayed frames by ~50 ms and left stale frames on screen.
- UBWC is off on the A810 (gen8 layout not handled yet). LRZ is off.
- Pooled render targets are zeroed on iOS, since CoreAnimation expects new targets to be transparent.

## Debugging on the host

`cpp/air-to-nir/tools/nm_air_precompile.cpp` compiles a metallib for the A810 on macOS
(`--chip 0x44010000 --cache-dir DIR lib.metallib`). Useful environment variables: `NM_PRECOMPILE_ONLY=<function>`,
`NM_PRECOMPILE_VERBOSE=1`, `NIR_DEBUG=print_fs` and `IR3_SHADER_DEBUG=disasm`.
It must be built against a host build of the same Mesa pin with `freedreno-tools-nir.patch` applied.
