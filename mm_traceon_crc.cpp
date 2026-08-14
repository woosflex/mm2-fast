/*
 * mm_traceon_crc.cpp — thin C shim over TracEon's header-only include/Crc32c.h
 *
 * The MIT License
 *
 * Copyright (c) 2018-     Dana-Farber Cancer Institute
 *               2017-2018 Broad Institute, Inc.
 * Copyright (c) 2021 Intel Corporation (mm2-fast modifications)
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 * NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
 * BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
 * ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
 * CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 * Derived from the minimap2 TRACEON fork's mm_traceon_crc.cpp (MIT) via the
 * Winnowmap port.
 *
 * TracEon's CRC-32C (Castagnoli) lives in a C++ header (namespace TracEon,
 * constexpr table, target("sse4.2") intrinsics). mm2-fast's tcache code is
 * otherwise C-style (mm_traceon_cache.c, compiled as C++ by the mm2-fast
 * build), so this TU is the one place that includes Crc32c.h and exposes the
 * same whole-payload checksum to the rest of the program: raw accumulator
 * init 0xFFFFFFFF, final XOR 0xFFFFFFFF — identical to the `.traceon` v4
 * format. Ported from the minimap2 TRACEON fork (mm_traceon_crc.cpp) via the
 * Winnowmap port.
 *
 * Compiled with $(CXX) and -DTRACEON_HAS_AVX2, which unlocks the SSE4.2 crc32
 * instruction path inside Crc32c.h (the function itself carries a
 * target("sse4.2") attribute, so no global -msse4.2 flag is required). The
 * whole file is linked only into TRACEON builds (same link model as
 * libtraceon_kmer: the final executable is driven by $(CXX), which mm2-fast
 * already uses for all objects).
 */
#include "Crc32c.h"

#include <cstddef>
#include <cstdint>
#include <new>

extern "C" {

struct mm_crc32c_s { TracEon::Crc32c c; };

mm_crc32c_s *mm_crc32c_new(void) noexcept {
    try { return new mm_crc32c_s(); }
    catch (...) { return nullptr; }
}

void mm_crc32c_free(mm_crc32c_s *s) noexcept {
    delete s;
}

void mm_crc32c_update(mm_crc32c_s *s, const void *data, size_t len) noexcept {
    s->c.update(data, len);
}

uint32_t mm_crc32c_final(mm_crc32c_s *s) noexcept {
    return s->c.finalize();
}

uint32_t mm_crc32c(const void *data, size_t len) noexcept {
    return TracEon::crc32c(data, len);
}

} // extern "C"
