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

#include "spectra8/record_front.hpp"

#include "ext/openzl.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace spectra8 {
namespace {

constexpr std::uint8_t kMagic[4] = {'S', '8', 'R', 'F'};
constexpr std::uint8_t kVersion = 1;
constexpr std::size_t kMaxFields = 64;
constexpr std::uint8_t kFlagFilters = 1;
constexpr std::uint8_t kFlagStored = 2;

struct Trial {
  Codec codec;
  int level;
  bool filters;
};

// Crystal on the column, and zstd with the byte filter when the library has it.
// Level 5 matches the verdict comparison this frontend was measured against.
constexpr Trial kTrials[] = {
    {Codec::Crystal, 5, true},
    {Codec::Zstd, 5, true},
    {Codec::Crystal, 5, false},
};

bool layout_ok(const RecordLayout& layout, std::size_t* record_size) {
  if (layout.fields.empty() || layout.fields.size() > kMaxFields) return false;
  std::size_t rec = 0;
  for (std::uint16_t w : layout.fields) {
    if (w == 0) return false;
    if (rec > std::numeric_limits<std::size_t>::max() - w) return false;
    rec += w;
  }
  *record_size = rec;
  return rec > 0;
}

void put_u8(std::vector<std::byte>& o, std::uint8_t v) { o.push_back(std::byte{v}); }

void put_u16(std::vector<std::byte>& o, std::uint16_t v) {
  put_u8(o, static_cast<std::uint8_t>(v));
  put_u8(o, static_cast<std::uint8_t>(v >> 8));
}

void put_u32(std::vector<std::byte>& o, std::uint32_t v) {
  put_u8(o, static_cast<std::uint8_t>(v));
  put_u8(o, static_cast<std::uint8_t>(v >> 8));
  put_u8(o, static_cast<std::uint8_t>(v >> 16));
  put_u8(o, static_cast<std::uint8_t>(v >> 24));
}

void put_bytes(std::vector<std::byte>& o, const std::byte* p, std::size_t n) {
  o.insert(o.end(), p, p + n);
}

struct Cursor {
  const std::byte* p;
  const std::byte* end;
  bool ok = true;

  std::uint8_t u8() {
    if (p >= end) {
      ok = false;
      return 0;
    }
    return static_cast<std::uint8_t>(*p++);
  }
  std::uint16_t u16() {
    const unsigned lo = u8();
    const unsigned hi = u8();
    return static_cast<std::uint16_t>(lo | (hi << 8));
  }
  std::uint32_t u32() {
    const unsigned b0 = u8();
    const unsigned b1 = u8();
    const unsigned b2 = u8();
    const unsigned b3 = u8();
    return static_cast<std::uint32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
  }
  const std::byte* take(std::size_t n) {
    if (!ok || static_cast<std::size_t>(end - p) < n) {
      ok = false;
      return nullptr;
    }
    const std::byte* s = p;
    p += n;
    return s;
  }
};

Status split_columns(std::span<const std::byte> src, const RecordLayout& layout,
                     std::size_t record_size, std::size_t* nrec_out,
                     std::vector<std::vector<std::byte>>& cols) {
  if (src.size() < layout.header_size) return Status::InvalidArgument;
  const std::size_t body = src.size() - layout.header_size;
  if (body % record_size != 0) return Status::InvalidArgument;
  const std::size_t nrec = body / record_size;
  cols.resize(layout.fields.size());
  for (std::size_t f = 0; f < layout.fields.size(); ++f) {
    const std::size_t w = layout.fields[f];
    if (nrec != 0 && w > std::numeric_limits<std::size_t>::max() / nrec)
      return Status::InvalidArgument;
    cols[f].assign(nrec * w, std::byte{0});
  }
  const std::byte* in = src.data() + layout.header_size;
  for (std::size_t r = 0; r < nrec; ++r) {
    for (std::size_t f = 0; f < layout.fields.size(); ++f) {
      const std::size_t w = layout.fields[f];
      std::memcpy(cols[f].data() + r * w, in, w);
      in += w;
    }
  }
  *nrec_out = nrec;
  return Status::Ok;
}

bool trial_compress(std::span<const std::byte> col, const Trial& t, std::vector<std::byte>& out) {
  if (!codec_available(t.codec)) return false;
  CompressParams p;
  p.codec = t.codec;
  p.level = t.level;
  p.filters = t.filters;
  p.threads = 1;
  const std::size_t bound = compress_bound(col.size(), t.codec);
  if (bound == 0) return false;
  out.resize(bound);
  const Result<std::size_t> r = compress(col, out, p);
  if (!r) return false;
  out.resize(r.value);
  return true;
}

}  // namespace

std::size_t record_front_bound(std::size_t src_size, const RecordLayout& layout) noexcept {
  std::size_t record_size = 0;
  if (!layout_ok(layout, &record_size)) return 0;
  if (src_size < layout.header_size) return 0;
  const std::size_t body = src_size - layout.header_size;
  if (body % record_size != 0) return 0;
  const std::size_t nrec = body / record_size;
  if (nrec > std::numeric_limits<std::uint32_t>::max()) return 0;
  // magic, version, nfields, header size, record count, widths, raw header,
  // and per column a 7-byte preface plus a full codec bound.
  std::size_t n = 4 + 1 + 1 + 4 + 4 + 2 * layout.fields.size() + layout.header_size;
  for (std::uint16_t w : layout.fields) {
    if (nrec != 0 && static_cast<std::size_t>(w) > std::numeric_limits<std::size_t>::max() / nrec)
      return 0;
    const std::size_t col = nrec * static_cast<std::size_t>(w);
    const std::size_t payload = compress_bound(col);
    if (payload == 0 && col != 0) return 0;
    if (n > std::numeric_limits<std::size_t>::max() - 7 - payload) return 0;
    n += 7 + payload;
  }
  return n;
}

Result<std::size_t> record_front_compress(std::span<const std::byte> src, std::span<std::byte> dst,
                                          const RecordLayout& layout, RecordFrontInfo* info) {
  std::size_t record_size = 0;
  if (!layout_ok(layout, &record_size)) return {Status::InvalidArgument, 0};
  std::size_t nrec = 0;
  std::vector<std::vector<std::byte>> cols;
  const Status st = split_columns(src, layout, record_size, &nrec, cols);
  if (st != Status::Ok) return {st, 0};
  if (nrec > std::numeric_limits<std::uint32_t>::max()) return {Status::InvalidArgument, 0};

  std::vector<std::byte> out;
  out.reserve(std::min(dst.size(), src.size() + 64));
  for (std::uint8_t b : kMagic) put_u8(out, b);
  put_u8(out, kVersion);
  put_u8(out, static_cast<std::uint8_t>(layout.fields.size()));
  put_u32(out, layout.header_size);
  put_u32(out, static_cast<std::uint32_t>(nrec));
  for (std::uint16_t w : layout.fields) put_u16(out, w);
  if (layout.header_size != 0) put_bytes(out, src.data(), layout.header_size);

  if (info) {
    info->records = nrec;
    info->columns.clear();
    info->columns.reserve(cols.size());
  }

  std::vector<std::byte> trial;
  for (std::size_t f = 0; f < cols.size(); ++f) {
    const auto col = std::span<const std::byte>(cols[f].data(), cols[f].size());
    RecordColumn chosen;
    chosen.raw_size = col.size();
    std::vector<std::byte> best;
    bool have = false;
    for (const Trial& t : kTrials) {
      if (!trial_compress(col, t, trial)) continue;
      if (!have || trial.size() < best.size()) {
        best.swap(trial);
        chosen.codec = t.codec;
        chosen.level = t.level;
        chosen.filters = t.filters;
        chosen.stored = false;
        have = true;
      }
    }
    // Same successor the OpenZL SAO profile uses at level 7: declare the
    // column as little-endian numbers of this width and let the Compression
    // Transformer build the graph. Widths other than 1, 2, 4, 8 stay on the
    // trials above.
    const std::size_t width = layout.fields[f];
    if (detail::openzl_available() &&
        (width == 1 || width == 2 || width == 4 || width == 8)) {
      const std::size_t bound = detail::openzl_compress_bound(col.size());
      if (bound != 0) {
        trial.resize(bound);
        const Result<std::size_t> r =
            detail::openzl_compress_numeric(col, trial, width, 7);
        if (r && (!have || r.value < best.size())) {
          trial.resize(r.value);
          best.swap(trial);
          chosen.codec = Codec::OpenZl;
          chosen.level = 7;
          chosen.filters = false;
          chosen.stored = false;
          have = true;
        }
      }
    }
    if (!have || best.size() >= col.size()) {
      best.assign(col.begin(), col.end());
      chosen.stored = true;
      chosen.filters = false;
      chosen.codec = Codec::Crystal;
      chosen.level = 0;
    }
    chosen.comp_size = best.size();
    put_u8(out, static_cast<std::uint8_t>(chosen.codec));
    put_u8(out, static_cast<std::uint8_t>((chosen.filters ? kFlagFilters : 0) |
                                          (chosen.stored ? kFlagStored : 0)));
    put_u8(out, static_cast<std::uint8_t>(chosen.level));
    put_u32(out, static_cast<std::uint32_t>(best.size()));
    put_bytes(out, best.data(), best.size());
    if (info) info->columns.push_back(chosen);
  }

  if (out.size() > dst.size()) return {Status::BufferTooSmall, 0};
  std::memcpy(dst.data(), out.data(), out.size());
  return {Status::Ok, out.size()};
}

Result<std::size_t> record_front_decompress(std::span<const std::byte> src,
                                            std::span<std::byte> dst) {
  Cursor c{src.data(), src.data() + src.size(), true};
  for (std::uint8_t m : kMagic) {
    if (c.u8() != m) return {Status::BadMagic, 0};
  }
  if (c.u8() != kVersion) return {Status::UnsupportedVersion, 0};
  const unsigned nfields = c.u8();
  const std::uint32_t header_size = c.u32();
  const std::uint32_t nrec32 = c.u32();
  if (!c.ok || nfields == 0 || nfields > kMaxFields) return {Status::CorruptInput, 0};
  std::vector<std::uint16_t> widths(nfields);
  std::size_t record_size = 0;
  for (unsigned f = 0; f < nfields; ++f) {
    widths[f] = c.u16();
    if (widths[f] == 0) return {Status::CorruptInput, 0};
    record_size += widths[f];
  }
  if (!c.ok) return {Status::CorruptInput, 0};
  const std::size_t nrec = nrec32;
  if (nrec != 0 && record_size > std::numeric_limits<std::size_t>::max() / nrec)
    return {Status::CorruptInput, 0};
  const std::size_t total = static_cast<std::size_t>(header_size) + nrec * record_size;
  if (total > dst.size()) return {Status::BufferTooSmall, 0};
  const std::byte* header = c.take(header_size);
  if (!c.ok) return {Status::CorruptInput, 0};
  if (header_size != 0) std::memcpy(dst.data(), header, header_size);

  std::vector<std::vector<std::byte>> cols(nfields);
  for (unsigned f = 0; f < nfields; ++f) {
    const auto codec = static_cast<Codec>(c.u8());
    const unsigned flags = c.u8();
    (void)c.u8();  // level is recorded for the caller; the frame is self-describing
    const std::uint32_t nbytes = c.u32();
    const std::byte* payload = c.take(nbytes);
    if (!c.ok) return {Status::CorruptInput, 0};
    const std::size_t expect = nrec * static_cast<std::size_t>(widths[f]);
    cols[f].resize(expect);
    if (flags & kFlagStored) {
      if (nbytes != expect) return {Status::CorruptInput, 0};
      if (expect != 0) std::memcpy(cols[f].data(), payload, expect);
    } else {
      (void)codec;
      const Result<std::size_t> r =
          decompress(std::span<const std::byte>(payload, nbytes), cols[f]);
      if (!r || r.value != expect) return {Status::CorruptInput, 0};
    }
  }
  if (c.p != c.end) return {Status::CorruptInput, 0};

  std::byte* body = dst.data() + header_size;
  for (std::size_t r = 0; r < nrec; ++r) {
    for (unsigned f = 0; f < nfields; ++f) {
      const std::size_t w = widths[f];
      std::memcpy(body, cols[f].data() + r * w, w);
      body += w;
    }
  }
  return {Status::Ok, total};
}

}  // namespace spectra8
