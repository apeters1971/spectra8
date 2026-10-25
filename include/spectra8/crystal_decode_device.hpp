// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 CERN
// Author: Andreas Joachim Peters <andreas.joachim.peters@cern.ch>
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may
// not use this file except in compliance with the License. You may obtain
// a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Crystal lattice step, callable from CUDA or HIP device code.
//
// Include this header from a .cu or .hip translation unit and call
// crystal_decode_stream from your kernel. Every pointer is in the caller's
// address space: device pointers in a kernel, host pointers from host code.
// One thread decodes one rANS stream. The function does not parse a frame
// and does not allocate. prepare_crystal_decode (crystal_decode.hpp) builds
// the tables and the stream map on the host; copy those buffers to the
// device and pass the device pointers here. The output stays where `dst`
// points.
#ifndef SPECTRA8_CRYSTAL_DECODE_DEVICE_HPP
#define SPECTRA8_CRYSTAL_DECODE_DEVICE_HPP

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define SPECTRA8_HOST_DEVICE __host__ __device__ __forceinline__
#else
#define SPECTRA8_HOST_DEVICE inline
#endif

namespace spectra8 {

inline constexpr int kCrystalDecodeStreams = 16;

// One interleaved rANS stream inside `bytes`. The 4-byte coder state is the
// first four bytes of [in_off, in_off + in_len). The allocation continues
// past in_len with the encoder's zero pad; `bytes_n` is that end.
struct CrystalDecodeStream {
  std::uint32_t out_off = 0;
  std::uint32_t out_len = 0;
  std::uint32_t in_off = 0;
  std::uint32_t in_len = 0;
};

SPECTRA8_HOST_DEVICE std::uint32_t crystal_load32(const std::uint8_t* p) {
  return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
         (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

SPECTRA8_HOST_DEVICE void crystal_decode_stream(
    std::uint32_t s, std::uint8_t* dst, const std::uint8_t* bytes, const std::uint8_t* tab,
    const std::uint32_t* q, const std::uint32_t* lane_sh, const std::uint32_t* lane_mv,
    CrystalDecodeStream st, std::uint32_t n, std::uint32_t stride, std::uint32_t trend,
    std::uint32_t req, std::uint32_t bytes_n, std::uint32_t* bad) {
  if (stride == 0 || st.in_len < 4 || st.in_off > bytes_n || st.in_off + 4 > bytes_n ||
      st.out_len > n || st.out_off > n - st.out_len) {
    bad[s] = 1;
    return;
  }
  std::uint32_t x = crystal_load32(bytes + st.in_off);
  std::uint32_t p = st.in_off + 4;
  std::uint32_t hist = 0;
  std::uint32_t rec_eq = 1;
  std::uint32_t lane = 0;
  const std::uint32_t limit = st.in_off + st.in_len;
  for (std::uint32_t step = 0; step < st.out_len; ++step) {
    const std::uint32_t pos = st.out_off + step;
    std::uint32_t lat1 = 0;
    std::uint32_t lat2 = 0;
    if (step >= stride) lat1 = dst[pos - stride];
    if (step >= stride * 2u) lat2 = dst[pos - stride * 2u];
    unsigned long long packed = static_cast<unsigned long long>(hist & 0xFFFFu) << 8;
    packed |= static_cast<unsigned long long>(lat1) << 24;
    packed |= static_cast<unsigned long long>(lat2) << 32;
    if (trend) packed |= static_cast<unsigned long long>((2u * lat1 - lat2) & 255u) << 40;
    if (req) packed |= static_cast<unsigned long long>(rec_eq) << 48;
    const std::uint32_t sh = lane_sh[lane];
    const std::uint32_t mv = lane_mv[lane];
    std::uint32_t byte;
    if ((mv & 255u) != 0) {
      byte = dst[pos];
    } else {
      const std::uint32_t sha = sh & 63u;
      const std::uint32_t shb = ((sh >> 8) | (sh << 24)) & 63u;
      const std::uint32_t shr = ((sh >> 16) | (sh << 16)) & 63u;
      const std::uint32_t a = static_cast<std::uint32_t>(packed >> sha) & 255u;
      const std::uint32_t b = static_cast<std::uint32_t>(packed >> shb) & 255u;
      const std::uint32_t c = q[lane * 512u + a] + q[lane * 512u + 256u + b];
      const std::uint32_t slot = x & 4095u;
      const std::uint32_t sym = tab[c + slot];
      const std::uint32_t fc = crystal_load32(tab + c + 4096u + 4u * sym);
      const std::uint32_t freq = fc & 0xFFFFu;
      const std::uint32_t cum = fc >> 16;
      x = freq * (x >> 12) + slot - cum;
      if (x < 65536u) {
        if (p + 2 > bytes_n) {
          bad[s] = 1;
          return;
        }
        const std::uint32_t v =
            static_cast<std::uint32_t>(bytes[p]) | (static_cast<std::uint32_t>(bytes[p + 1]) << 8);
        x = (x << 16) | v;
        p += 2;
      }
      const std::uint32_t base = static_cast<std::uint32_t>(packed >> shr) & 255u;
      byte = (sym + base) & 255u;
      dst[pos] = static_cast<std::uint8_t>(byte);
    }
    hist = (hist << 8) | byte;
    if (req) rec_eq = rec_eq & ((byte == lat1) ? 1u : 0u);
    if (++lane == stride) {
      lane = 0;
      rec_eq = 1;
    }
  }
  if (p > limit) bad[s] = 1;
}

}  // namespace spectra8

#undef SPECTRA8_HOST_DEVICE

#endif
