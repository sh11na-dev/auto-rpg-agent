#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if command -v i686-w64-mingw32-gcc >/dev/null 2>&1; then
    i686-w64-mingw32-gcc -std=c99 -shared -O2 -Wall -Wextra \
        AutoRPG_R10.c AutoRPG_R10.def \
        -static-libgcc \
        -Wl,--enable-stdcall-fixup \
        -o AutoRPG_R10.dll
    echo "[OK] Built 32-bit Windows PE DLL: $(pwd)/AutoRPG_R10.dll"
    file AutoRPG_R10.dll || true
else
    echo "[WARN] i686-w64-mingw32-gcc not found; skipping Windows DLL build."
fi
