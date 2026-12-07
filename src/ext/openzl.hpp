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

// Optional OpenZL backend (native OpenZL frames). Implementation is a no-op
// stub when SPECTRA8_HAVE_OPENZL is not defined.
#ifndef SPECTRA8_SRC_EXT_OPENZL_HPP
#define SPECTRA8_SRC_EXT_OPENZL_HPP

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "spectra8/spectra8.hpp"

namespace spectra8::detail {

[[nodiscard]] bool openzl_available() noexcept;

// Highest positive OpenZL compression level (ZL_CParam_compressionLevel).
// 22 when the library is not linked.
[[nodiscard]] int openzl_max_level() noexcept;

[[nodiscard]] std::size_t openzl_compress_bound(std::size_t src_size) noexcept;

[[nodiscard]] Result<std::size_t> openzl_compress(std::span<const std::byte> src,
                                                  std::span<std::byte> dst,
                                                  int level) noexcept;

// OpenZL's numeric graph for one column of `width`-byte little-endian elements
// (`width` is 1, 2, 4, or 8). Levels 7 and above use the Compression
// Transformer, which is the successor the SAO profile selects at level 7.
// The frame is an ordinary OpenZL frame and decompresses with openzl_decompress.
[[nodiscard]] Result<std::size_t> openzl_compress_numeric(
    std::span<const std::byte> src, std::span<std::byte> dst, std::size_t width,
    int level) noexcept;

// Serialized compressor from `zli train` on a column of `width`-byte elements.
// Empty when the trainer is not available or the sample is rejected.
[[nodiscard]] std::vector<std::uint8_t> openzl_train_model(
    std::span<const std::byte> sample, int width);

[[nodiscard]] bool openzl_register_model(
    std::uint32_t id, std::span<const std::byte> model_bytes) noexcept;

[[nodiscard]] std::vector<std::uint8_t> openzl_export_model(std::uint32_t id);

// Compress with a compressor previously stored by openzl_register_model.
[[nodiscard]] Result<std::size_t> openzl_compress_model(
    std::span<const std::byte> src, std::span<std::byte> dst,
    std::uint32_t id) noexcept;

[[nodiscard]] Result<std::size_t> openzl_decompress(
    std::span<const std::byte> src, std::span<std::byte> dst) noexcept;

[[nodiscard]] std::optional<std::uint64_t> openzl_content_size(
    std::span<const std::byte> src) noexcept;

// True for an OpenZL frame magic (ZSTRONG_MAGIC_NUMBER_BASE + format version).
// Recognized even when the library is not linked, so decompress() can report
// UnsupportedVersion instead of BadMagic.
[[nodiscard]] bool looks_like_openzl(std::span<const std::byte> src) noexcept;

}  // namespace spectra8::detail

#endif  // SPECTRA8_SRC_EXT_OPENZL_HPP
