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

// Crystal static-lattice decode on Metal, CUDA, or HIP.
//
// The host has already parsed the model, built dense slot tables, filled
// constant and raw lanes, and copied each rANS stream into `bytes` with
// padding. One GPU thread walks one stream. The three backends run the same
// step as decode_one in crystal_static.cpp.
#ifndef SPECTRA8_SRC_GPU_CRYSTAL_GPU_HPP
#define SPECTRA8_SRC_GPU_CRYSTAL_GPU_HPP

#include <cstdint>

namespace spectra8::detail {

inline constexpr int kCrystalGpuStreams = 16;

// One interleaved rANS stream. `bytes[in_off, in_off + in_len)` are the real
// stream bytes (the 4-byte coder state is the first four). The allocation
// extends past in_len with the encoder's zero pad; `bytes_n` is that end.
struct CrystalGpuStream {
  std::uint32_t out_off = 0;
  std::uint32_t out_len = 0;
  std::uint32_t in_off = 0;
  std::uint32_t in_len = 0;
};

struct CrystalGpuJob {
  std::uint8_t* dst = nullptr;  // skipped lanes already filled
  std::uint32_t n = 0;
  std::uint32_t stride = 0;
  std::uint32_t k = 0;
  std::uint32_t trend = 0;
  std::uint32_t req = 0;
  const std::uint8_t* tab = nullptr;
  std::uint32_t tab_bytes = 0;
  const std::uint32_t* q = nullptr;  // stride * 512, lane l at l * 512
  std::uint32_t q_u32s = 0;
  std::uint32_t lane_sh[kCrystalGpuStreams] = {};
  std::uint32_t lane_mv[kCrystalGpuStreams] = {};
  const std::uint8_t* bytes = nullptr;
  std::uint32_t bytes_n = 0;
  CrystalGpuStream streams[kCrystalGpuStreams] = {};
};

enum class CrystalGpuResult : std::uint8_t { Unavailable = 0, Ok = 1, Corrupt = 2, Failed = 3 };

// True when this build has a backend and a device answered.
[[nodiscard]] bool crystal_gpu_available() noexcept;

// Successful launches since process start (tests use this to see the kernel ran).
[[nodiscard]] std::uint64_t crystal_gpu_launches() noexcept;

// Decodes into job.dst. Unavailable: no device. Failed: device error, caller
// may use the CPU loop. Corrupt: the streams over-read their bytes.
[[nodiscard]] CrystalGpuResult crystal_gpu_decode(const CrystalGpuJob& job) noexcept;

}  // namespace spectra8::detail

#endif
