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

// Proof-of-concept record frontend.
//
// A fixed header plus a repeating record of known field widths is split into
// one column per field. Each column is a uniform array, so it is compressed
// with the codecs the library already has (Crystal and zstd, with the byte
// filter). A column whose width is 1, 2, 4, or 8 bytes is also offered to
// OpenZL's numeric graph at level 7, where the Compression Transformer chooses
// the codecs. The smaller result is kept, or the raw column when nothing
// shrinks it. This is not an LHC4 frame, Auto does not race it, and the layout is
// supplied by the caller: the frontend does not discover the record.

#ifndef SPECTRA8_RECORD_FRONT_HPP
#define SPECTRA8_RECORD_FRONT_HPP

#include "spectra8/spectra8.hpp"

#include <cstdint>
#include <vector>

namespace spectra8 {

// Field widths are in bytes and are concatenated with no padding. `header_size`
// bytes at the front of the input are stored unchanged.
struct RecordLayout {
  std::uint32_t header_size = 0;
  std::vector<std::uint16_t> fields;
};

// What the frontend chose for one column. `stored` means the raw column was
// smaller than every compressed trial.
struct RecordColumn {
  Codec codec = Codec::Crystal;
  int level = 5;
  bool filters = false;
  bool stored = false;
  std::size_t raw_size = 0;
  std::size_t comp_size = 0;
};

struct RecordFrontInfo {
  std::size_t records = 0;
  std::vector<RecordColumn> columns;
};

// Silesia `sao`: 28-byte header, then records of
// f64 right ascension, f64 declination, 2-byte spectral type, i16 magnitude,
// f32 proper motion in right ascension, f32 proper motion in declination.
[[nodiscard]] inline RecordLayout record_front_sao_layout() {
  return RecordLayout{28, {8, 8, 2, 2, 4, 4}};
}

// Bytes `record_front_compress` may write for an input of `src_size`.
[[nodiscard]] std::size_t record_front_bound(std::size_t src_size,
                                             const RecordLayout& layout) noexcept;

// Split `src` by `layout` and compress each column. On success `value` is the
// number of bytes written. `info`, when non-null, receives the per-column choice.
[[nodiscard]] Result<std::size_t> record_front_compress(
    std::span<const std::byte> src, std::span<std::byte> dst, const RecordLayout& layout,
    RecordFrontInfo* info = nullptr);

// Inverse of `record_front_compress`. The layout is stored in the frame.
[[nodiscard]] Result<std::size_t> record_front_decompress(std::span<const std::byte> src,
                                                          std::span<std::byte> dst);

}  // namespace spectra8

#endif
