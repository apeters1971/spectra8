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

// Host-side preparation for crystal_decode_stream. The parse stays on the
// CPU. The rANS step is the call inside your kernel.
#ifndef SPECTRA8_CRYSTAL_DECODE_HPP
#define SPECTRA8_CRYSTAL_DECODE_HPP

#include "spectra8/crystal_decode_device.hpp"
#include "spectra8/spectra8.hpp"

#include <cstdint>
#include <vector>

namespace spectra8 {

// Tables and stream map for one Crystal static-lattice or profile block.
// `dst` holds constant and raw lanes (coded lanes are zero). `k == 0` means
// `dst` is already the decoded page (a stored block, or nothing was coded).
// Otherwise copy `dst`, `bytes`, `tab`, `q`, `lane_sh`, `lane_mv`, and
// `streams` to the device and call crystal_decode_stream once per stream.
struct CrystalDecodePlan {
  std::uint32_t n = 0;
  std::uint32_t stride = 0;
  std::uint32_t k = 0;
  std::uint32_t trend = 0;
  std::uint32_t req = 0;
  std::uint32_t bytes_n = 0;
  std::vector<std::uint8_t> dst;
  std::vector<std::uint8_t> bytes;
  std::vector<std::uint8_t> tab;
  std::vector<std::uint32_t> q;  // stride * 512; lane l begins at l * 512
  std::uint32_t lane_sh[kCrystalDecodeStreams] = {};
  std::uint32_t lane_mv[kCrystalDecodeStreams] = {};
  CrystalDecodeStream streams[kCrystalDecodeStreams] = {};
};

// `crystal_block` is the Crystal payload (version byte, kind byte, body),
// not a Spectra8 frame. `decoded_size` is the page size. BWT, context
// mixing, and a profile element transform are rejected: those inverses are
// not this device call. Does not launch a kernel and does not copy to a device.
[[nodiscard]] Result<CrystalDecodePlan> prepare_crystal_decode(
    std::span<const std::byte> crystal_block, std::size_t decoded_size) noexcept;

}  // namespace spectra8

#endif
