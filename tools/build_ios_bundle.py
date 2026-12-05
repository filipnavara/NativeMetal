#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build NativeAdrenoMetal.bundle (objc/NativeAdrenoMetalV2) for iOS/iPadOS 27 (arm64e) and a chip's register generation.

The bundle links, into one Metal plugin executable:
  - rust/native-metal-v2-ffi (metal-plan + backend-xnu-adreno), arm64e-apple-ios with std built from source;
  - cpp/pm4-a740 built for the chip's generation (-DNM_PM4_CHIP=A7XX|A8XX);
  - cpp/air-to-nir against Mesa's compiler archives cross-built for arm64e iOS (pinned Mesa 85fda3b, e.g. UniXNU's
    build/mesa-tu-ios27 and its .cache/mesa-work);
  - objc/NativeAdrenoMetalV2 and its RustPacBoundary.c.
As UniXNU's build-adreno-metal-plugin.py does for its bridge: the Rust archive's callback-taking imports are renamed to
RustPacBoundary's signing wrappers, and after the link rust-pac-rewrite.py routes the Rust code's indirect branches through
its stripping trampolines. The bundle is signed ad hoc with 4 KiB pages.

  tools/build_ios_bundle.py --mesa-src DIR --mesa-build DIR --pac-rewrite UniXNU/scripts/rust-pac-rewrite.py --out DIR [--chip a810]
"""
import argparse
import hashlib
import json
import os
import plistlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CHIPS = {'a740': ('A7XX', 0x43050a01), 'a750': ('A7XX', 0x43051401), 'a810': ('A8XX', 0x44010000)}
# Imports of the Rust archive that take a callback: their calls go through RustPacBoundary.c's signing wrappers.
PAC_RENAMES = {'_pthread_create': '_nmb_pac_pthread_create', '__tlv_atexit': '_nmb_pac_tlv_atexit', '_atexit': '_nmb_pac_atexit',
               '___cxa_atexit': '_nmb_pac_cxa_atexit',
               '__dyld_register_func_for_add_image': '_nmb_pac_dyld_register_func_for_add_image',
               '__Unwind_Backtrace': '_nmb_pac_Unwind_Backtrace', '_dlsym': '_nmb_pac_dlsym'}
MESA_LIBS = ['src/freedreno/ir3/libfreedreno_ir3.a', 'src/freedreno/isa/libir3encode.a', 'src/freedreno/isa/libir3decode.a',
             'src/freedreno/common/libfreedreno_common.a', 'src/compiler/nir/libnir.a', 'src/compiler/isaspec/libisaspec.a',
             'src/compiler/libcompiler.a', 'src/util/libmesa_util.a', 'src/c11/impl/libmesa_util_c11.a',
             'src/util/libmesa_util_simd.a', 'src/util/blake3/libblake3.a']


def run(cmd, **kw):
    cmd = [str(c) for c in cmd]
    result = subprocess.run(cmd, **kw)
    if result.returncode:
        raise SystemExit('failed (%d): %s' % (result.returncode, ' '.join(cmd)[:400]))
    return result


def compile_parallel(jobs):
    procs = [(out, subprocess.Popen([str(c) for c in cmd], stderr=subprocess.PIPE, text=True)) for out, cmd in jobs]
    failed = []
    for out, p in procs:
        _, err = p.communicate()
        if p.returncode:
            failed.append((out, err))
    for out, err in failed:
        sys.stderr.write('== %s\n%s\n' % (out, err[-4000:]))
    if failed:
        raise SystemExit('%d compile job(s) failed' % len(failed))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--chip', choices=sorted(CHIPS), default='a810')
    ap.add_argument('--mesa-src', type=Path, required=True, help='pinned Mesa source (85fda3b) the archives were built from')
    ap.add_argument('--mesa-build', type=Path, required=True, help='the arm64e iOS Mesa build directory')
    ap.add_argument('--pac-rewrite', type=Path, required=True, help="UniXNU's scripts/rust-pac-rewrite.py")
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--toolchain', default='+1.98.0', help='rustup toolchain for cargo (arm64e needs std from source)')
    args = ap.parse_args()

    gen, chip_id = CHIPS[args.chip]
    out = args.out.resolve()
    obj = out / 'obj'
    bundle = out / 'NativeAdrenoMetal.bundle'
    shutil.rmtree(bundle, ignore_errors=True)
    obj.mkdir(parents=True, exist_ok=True)
    bundle.mkdir(parents=True)
    sdk = subprocess.check_output(['xcrun', '--sdk', 'iphoneos', '--show-sdk-path'], text=True).strip()
    target = ['-target', 'arm64e-apple-ios27.0', '-isysroot', sdk]
    cc = ['xcrun', '--sdk', 'iphoneos', 'clang', *target, '-O2', '-g', '-fstack-protector-strong', '-DNDEBUG']
    cxx = ['xcrun', '--sdk', 'iphoneos', 'clang++', *target, '-O2', '-g', '-fstack-protector-strong', '-DNDEBUG']

    # 1. Rust FFI archive.
    rust_target = out / 'rust-target'
    env = dict(os.environ, RUSTC_BOOTSTRAP='1', IPHONEOS_DEPLOYMENT_TARGET='27.0')
    with open(out / 'rust.log', 'w') as log:
        r = subprocess.run(['cargo', args.toolchain, '-Z', 'build-std=std,panic_unwind', 'build', '--release',
                            '--manifest-path', str(REPO / 'Cargo.toml'), '-p', 'native-metal-v2-ffi',
                            '--target', 'arm64e-apple-ios', '--target-dir', str(rust_target)],
                           env=env, stdout=log, stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit('cargo failed; see %s' % (out / 'rust.log'))
    rust_lib = rust_target / 'arm64e-apple-ios/release/libnative_metal_v2_ffi.a'
    objcopy = next((p for p in ['/opt/homebrew/opt/llvm/bin/llvm-objcopy', shutil.which('llvm-objcopy') or ''] if p and Path(p).exists()), None)
    if not objcopy:
        raise SystemExit('llvm-objcopy is needed for the PAC renames')
    rust_pac = obj / 'libnative_metal_v2_ffi_pac.a'
    run([objcopy, *[f'--redefine-sym={a}={b}' for a, b in PAC_RENAMES.items()], rust_lib, rust_pac])

    # 2. C++: PM4 emitter for the chip's generation, AIR -> NIR -> IR3 with Mesa.
    pm4 = REPO / 'cpp/pm4-a740'
    air = REPO / 'cpp/air-to-nir'
    ms, mb = args.mesa_src.resolve(), args.mesa_build.resolve()
    pm4_flags = ['-std=c++20', f'-DNM_PM4_CHIP={gen}', '-I', REPO / 'schema/include', '-I', pm4 / 'include',
                 '-I', pm4 / 'third_party/mesa-registers/generated']
    air_flags = ['-std=c++20', '-DNM_AIR_HAS_MESA=1', '-DUTIL_ARCH_LITTLE_ENDIAN=1', '-DUTIL_ARCH_BIG_ENDIAN=0', '-DHAVE_PTHREAD=1',
                 '-DHAVE_TIMESPEC_GET=1', '-DHAVE_STRUCT_TIMESPEC=1', '-I', air / 'include', '-I', air / 'src']
    for d in ['include', 'src', 'src/compiler', 'src/compiler/nir', 'src/freedreno', 'src/freedreno/common', 'src/freedreno/ir3']:
        air_flags += ['-isystem', ms / d]
    for d in ['src', 'src/compiler', 'src/compiler/nir', 'src/freedreno/ir3', 'src/freedreno/isa', 'src/freedreno/common']:
        air_flags += ['-isystem', mb / d]
    jobs = []
    for src in sorted((pm4 / 'src').glob('*.cpp')):
        jobs.append((obj / ('pm4_' + src.stem + '.o'), [*cxx, *pm4_flags, '-c', src, '-o', obj / ('pm4_' + src.stem + '.o')]))
    for src in sorted((air / 'src').glob('*.cpp')):
        jobs.append((obj / ('air_' + src.stem + '.o'), [*cxx, *air_flags, '-c', src, '-o', obj / ('air_' + src.stem + '.o')]))
    boundary = obj / 'RustPacBoundary.o'
    jobs.append((boundary, [*cc, '-std=c11', '-c', REPO / 'objc/NativeAdrenoMetalV2/RustPacBoundary.c', '-o', boundary]))
    frontend = obj / 'NativeAdrenoMetalV2.o'
    jobs.append((frontend, [*cxx, '-std=c++20', '-fobjc-arc', '-Wno-deprecated-declarations', f'-DNM_PM4_CHIP={gen}',
                            f'-DNM_DEFAULT_CHIP_ID=0x{chip_id:08x}u', '-I', REPO / 'schema/include', '-I', pm4 / 'include',
                            '-I', pm4 / 'third_party/mesa-registers/generated', '-I', air / 'include',
                            '-I', REPO / 'cpp/compiler-shim/include', '-I', REPO / 'objc/NativeAdrenoMetalV2',
                            '-x', 'objective-c++', '-c', REPO / 'objc/NativeAdrenoMetalV2/NativeAdrenoMetalV2.mm', '-o', frontend]))
    compile_parallel(jobs)

    # 3. Link the plugin executable.
    exe = bundle / 'NativeAdrenoMetal'
    link_map = out / 'NativeAdrenoMetal.map'
    run([*cxx, '-bundle', frontend, *[o for o, _ in jobs if o.name.startswith(('pm4_', 'air_'))], boundary, rust_pac,
         *[mb / l for l in MESA_LIBS], '-Wl,-map,' + str(link_map), '-Wl,-dead_strip', '-lz', '-lobjc',
         '-framework', 'Foundation', '-framework', 'Metal', '-framework', 'IOSurface', '-framework', 'IOKit',
         '-framework', 'CoreFoundation', '-o', exe])
    run([sys.executable, args.pac_rewrite, exe, link_map, rust_pac.name])
    symbols = out / 'NativeAdrenoMetal.unstripped'
    shutil.copyfile(exe, symbols)
    run(['strip', '-x', exe])

    # 4. Info.plist and the 4 KiB ad hoc signature.
    (bundle / 'Info.plist').write_bytes(plistlib.dumps(dict(
        CFBundleIdentifier='org.blu-sharky.NativeAdrenoMetal', CFBundleExecutable='NativeAdrenoMetal', CFBundlePackageType='BNDL',
        CFBundleVersion='1', CFBundleShortVersionString='1', NSPrincipalClass='NativeAdrenoMetalDevice',
        MetalPluginClassName='NativeAdrenoMetalDevice', MinimumOSVersion='27.0'), fmt=plistlib.FMT_XML))
    run(['codesign', '--force', '--sign', '-', '--pagesize', '4096', '--identifier', 'org.blu-sharky.NativeAdrenoMetal', bundle])
    run(['codesign', '--verify', '--strict', bundle])
    detail = subprocess.run(['codesign', '--display', '--verbose=4', str(bundle)], capture_output=True, text=True, check=True).stderr
    cdhash = re.search(r'^CDHash=([a-f0-9]{40})$', detail, re.M)[1]
    assert re.search(r'^Page size=4096$', detail, re.M), 'the signature must use 4 KiB pages'
    header = exe.read_bytes()[:16]
    assert (int.from_bytes(header[0:4], 'little'), int.from_bytes(header[4:8], 'little'),
            int.from_bytes(header[8:12], 'little') & 0xffffff) == (0xfeedfacf, 0x100000c, 2), 'expected an arm64e Mach-O'
    commit = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    (out / 'trust.json').write_text(json.dumps(dict(cdhash=cdhash, bundle='NativeAdrenoMetal.bundle', chip=args.chip,
                                                    register_generation=gen, nativemetal_commit=commit,
                                                    executable_bytes=exe.stat().st_size), indent=2) + '\n')
    print('PASS: NativeAdrenoMetal.bundle for %s (%s), CDHash %s' % (args.chip, gen, cdhash))


if __name__ == '__main__':
    main()
