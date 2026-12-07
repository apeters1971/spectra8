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

#include "ext/openzl.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#ifdef SPECTRA8_HAVE_OPENZL
#include <filesystem>
#endif

#ifdef SPECTRA8_HAVE_OPENZL
#include <openzl/codecs/zl_ace.h>
#include <openzl/codecs/zl_conversion.h>
#include <openzl/codecs/zl_generic.h>
#include <openzl/codecs/zl_segmenters.h>
#include <openzl/zl_compress.h>
#include <openzl/zl_compressor.h>
#include <openzl/zl_compressor_serialization.h>
#include <openzl/zl_decompress.h>
#include <openzl/zl_version.h>
#endif

extern "C" char** environ;

namespace spectra8::detail {

namespace {

// OpenZL / Zstrong frame magic is ZSTRONG_MAGIC_NUMBER_BASE + format version,
// little-endian. Versions outside the supported window are not frames.
inline constexpr std::uint32_t kOpenZlMagicBase = 0xD7B1A5C0u;
#ifdef SPECTRA8_HAVE_OPENZL
inline constexpr std::uint32_t kOpenZlMinFormat = ZL_MIN_FORMAT_VERSION;
inline constexpr std::uint32_t kOpenZlMaxFormat = ZL_MAX_FORMAT_VERSION;
#else
inline constexpr std::uint32_t kOpenZlMinFormat = 8;
inline constexpr std::uint32_t kOpenZlMaxFormat = 27;
#endif

// Positive levels follow zstd's scale. 0 means "library default" inside
// OpenZL; spectra8 treats 0 as the fastest setting and clamps up to 1.
inline constexpr int kOpenZlMaxLevel = 22;

std::uint32_t load_le32(const std::byte* p) noexcept {
  const auto* b = reinterpret_cast<const unsigned char*>(p);
  return static_cast<std::uint32_t>(b[0]) |
         (static_cast<std::uint32_t>(b[1]) << 8) |
         (static_cast<std::uint32_t>(b[2]) << 16) |
         (static_cast<std::uint32_t>(b[3]) << 24);
}

#ifdef SPECTRA8_HAVE_OPENZL
int clamp_level(int level) noexcept {
  if (level < 1) level = 1;
  if (level > kOpenZlMaxLevel) level = kOpenZlMaxLevel;
  return level;
}

Result<std::size_t> from_report(ZL_Report report, bool decompress) noexcept {
  if (!ZL_isError(report)) return {Status::Ok, ZL_validResult(report)};
  if (ZL_errorCode(report) == ZL_ErrorCode_dstCapacity_tooSmall)
    return {Status::BufferTooSmall, 0};
  return {decompress ? Status::CorruptInput : Status::InternalError, 0};
}

bool executable(const char* path) noexcept {
  return path && path[0] != '\0' && access(path, X_OK) == 0;
}

std::string find_zli() {
  if (const char* env = std::getenv("SPECTRA8_ZLI"); executable(env)) return env;
  const char* path = std::getenv("PATH");
  if (!path) return {};
  std::string rest = path;
  while (!rest.empty()) {
    const auto colon = rest.find(':');
    const std::string dir = rest.substr(0, colon == std::string::npos ? rest.size() : colon);
    if (!dir.empty() && executable((dir + "/zli").c_str())) return dir + "/zli";
    if (colon == std::string::npos) break;
    rest.erase(0, colon + 1);
  }
  return {};
}

const char* profile_for_width(int width) noexcept {
  switch (width) {
    case 1: return "i8";
    case 2: return "le-i16";
    case 4: return "le-i32";
    case 8: return "le-i64";
    default: return nullptr;
  }
}

bool run_zli(const std::string& zli, const char* profile, const std::string& model,
             const std::string& sample_dir) {
  const char* argv[] = {zli.c_str(), "train", "--profile", profile, "--verbose", "0",
                        "--force",   "--output", model.c_str(), sample_dir.c_str(), nullptr};
  posix_spawn_file_actions_t actions;
  if (posix_spawn_file_actions_init(&actions) != 0) return false;
  struct Close {
    posix_spawn_file_actions_t* a;
    ~Close() { posix_spawn_file_actions_destroy(a); }
  } close{&actions};
  posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
  posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
  pid_t pid = 0;
  if (posix_spawn(&pid, zli.c_str(), &actions, nullptr, const_cast<char**>(argv), environ) != 0)
    return false;
  int status = 0;
  if (waitpid(pid, &status, 0) < 0) return false;
  return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

struct ModelStore {
  std::mutex mu;
  std::unordered_map<std::uint32_t, std::vector<std::uint8_t>> models;
};

ModelStore& model_store() {
  static ModelStore store;
  return store;
}
#endif

}  // namespace

bool looks_like_openzl(std::span<const std::byte> src) noexcept {
  if (src.size() < 4) return false;
  const std::uint32_t magic = load_le32(src.data());
  return magic >= kOpenZlMagicBase + kOpenZlMinFormat &&
         magic <= kOpenZlMagicBase + kOpenZlMaxFormat;
}

#ifdef SPECTRA8_HAVE_OPENZL

bool openzl_available() noexcept { return true; }

int openzl_max_level() noexcept { return kOpenZlMaxLevel; }

std::size_t openzl_compress_bound(std::size_t src_size) noexcept {
  return ZL_compressBound(src_size);
}

Result<std::size_t> openzl_compress(std::span<const std::byte> src,
                                    std::span<std::byte> dst,
                                    int level) noexcept {
  ZL_CCtx* cctx = ZL_CCtx_create();
  if (!cctx) return {Status::InternalError, 0};
  struct Free {
    ZL_CCtx* c;
    ~Free() { ZL_CCtx_free(c); }
  } guard{cctx};

  // 0 is rejected at finalize; the default encoding version is the current
  // frame format. The generic graph is OpenZL's level-selected LZ backend
  // for a single serial buffer (no hand-written schema).
  const ZL_Report ver = ZL_CCtx_setParameter(
      cctx, ZL_CParam_formatVersion,
      static_cast<int>(ZL_getDefaultEncodingVersion()));
  if (ZL_isError(ver)) return {Status::InternalError, 0};
  const ZL_Report set = ZL_CCtx_setParameter(
      cctx, ZL_CParam_compressionLevel, clamp_level(level));
  if (ZL_isError(set)) return {Status::InvalidArgument, 0};
  const ZL_Report graph = ZL_CCtx_selectStartingGraphID(
      cctx, nullptr, ZL_GRAPH_COMPRESS_GENERIC, nullptr);
  if (ZL_isError(graph)) return {Status::InternalError, 0};
  return from_report(
      ZL_CCtx_compress(cctx, dst.data(), dst.size(), src.data(), src.size()),
      false);
}

Result<std::size_t> openzl_compress_numeric(std::span<const std::byte> src,
                                            std::span<std::byte> dst,
                                            std::size_t width, int level) noexcept {
  if (width != 1 && width != 2 && width != 4 && width != 8)
    return {Status::InvalidArgument, 0};
  if (src.size() % width != 0) return {Status::InvalidArgument, 0};

  ZL_Compressor* compressor = ZL_Compressor_create();
  if (!compressor) return {Status::InternalError, 0};
  struct FreeCompressor {
    ZL_Compressor* c;
    ~FreeCompressor() { ZL_Compressor_free(c); }
  } free_compressor{compressor};

  // Untrained ACE forwards to ZL_GRAPH_NUMERIC. At level >= 7 that graph is
  // the Compression Transformer; below that it is the fixed field graph.
  ZL_GraphID graph =
      ZL_Compressor_buildACEGraphWithDefault(compressor, ZL_GRAPH_NUMERIC);
  if (!ZL_GraphID_isValid(graph)) return {Status::InternalError, 0};
  graph = ZL_Compressor_registerStaticGraph_fromNode1o(
      compressor, ZL_Node_convertSerialToNumLE(width * 8), graph);
  if (!ZL_GraphID_isValid(graph)) return {Status::InternalError, 0};
  graph = ZL_Compressor_buildNumFromSerialSegmenter(compressor, width, 0, graph);
  if (!ZL_GraphID_isValid(graph)) return {Status::InternalError, 0};
  if (ZL_isError(ZL_Compressor_setParameter(
          compressor, ZL_CParam_formatVersion,
          static_cast<int>(ZL_getDefaultEncodingVersion()))))
    return {Status::InternalError, 0};
  if (ZL_isError(ZL_Compressor_setParameter(compressor, ZL_CParam_compressionLevel,
                                            clamp_level(level))))
    return {Status::InvalidArgument, 0};
  if (ZL_isError(ZL_Compressor_selectStartingGraphID(compressor, graph)))
    return {Status::InternalError, 0};

  ZL_CCtx* cctx = ZL_CCtx_create();
  if (!cctx) return {Status::InternalError, 0};
  struct FreeCtx {
    ZL_CCtx* c;
    ~FreeCtx() { ZL_CCtx_free(c); }
  } free_ctx{cctx};

  // Referencing a compressor clears context parameters, so the format version
  // and the level are set again afterwards. The level is what selects the
  // transformer inside ZL_GRAPH_NUMERIC.
  if (ZL_isError(ZL_CCtx_refCompressor(cctx, compressor)))
    return {Status::InternalError, 0};
  if (ZL_isError(ZL_CCtx_setParameter(cctx, ZL_CParam_formatVersion,
                                      static_cast<int>(ZL_getDefaultEncodingVersion()))))
    return {Status::InternalError, 0};
  if (ZL_isError(ZL_CCtx_setParameter(cctx, ZL_CParam_compressionLevel, clamp_level(level))))
    return {Status::InvalidArgument, 0};
  return from_report(
      ZL_CCtx_compress(cctx, dst.data(), dst.size(), src.data(), src.size()), false);
}

std::vector<std::uint8_t> openzl_train_model(std::span<const std::byte> sample, int width) {
  const char* profile = profile_for_width(width);
  if (!profile || sample.empty() || sample.size() % static_cast<std::size_t>(width) != 0)
    return {};
  const std::string zli = find_zli();
  if (zli.empty()) return {};

  char tmpl[] = "/tmp/s8ozlXXXXXX";
  if (!mkdtemp(tmpl)) return {};
  const std::filesystem::path dir(tmpl);
  struct Clean {
    std::filesystem::path path;
    ~Clean() { std::error_code ec; std::filesystem::remove_all(path, ec); }
  } clean{dir};

  const auto sample_path = dir / "sample.bin";
  const auto model_path = dir / "model.zlc";
  {
    std::ofstream out(sample_path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(sample.data()),
              static_cast<std::streamsize>(sample.size()));
    if (!out) return {};
  }
  if (!run_zli(zli, profile, model_path.string(), dir.string())) return {};

  std::ifstream in(model_path, std::ios::binary);
  if (!in) return {};
  std::vector<std::uint8_t> model;
  in.seekg(0, std::ios::end);
  const auto n = in.tellg();
  if (n <= 0) return {};
  model.resize(static_cast<std::size_t>(n));
  in.seekg(0, std::ios::beg);
  in.read(reinterpret_cast<char*>(model.data()), n);
  if (!in) return {};
  return model;
}

bool openzl_register_model(std::uint32_t id, std::span<const std::byte> model_bytes) noexcept {
  if (id == 0 || model_bytes.empty()) return false;
  try {
    std::vector<std::uint8_t> copy(model_bytes.size());
    std::memcpy(copy.data(), model_bytes.data(), model_bytes.size());
    auto& store = model_store();
    std::lock_guard<std::mutex> lock(store.mu);
    store.models[id] = std::move(copy);
    return true;
  } catch (...) {
    return false;
  }
}

std::vector<std::uint8_t> openzl_export_model(std::uint32_t id) {
  auto& store = model_store();
  std::lock_guard<std::mutex> lock(store.mu);
  const auto it = store.models.find(id);
  if (it == store.models.end()) return {};
  return it->second;
}

Result<std::size_t> openzl_compress_model(std::span<const std::byte> src,
                                          std::span<std::byte> dst,
                                          std::uint32_t id) noexcept {
  std::vector<std::uint8_t> model;
  try {
    auto& store = model_store();
    std::lock_guard<std::mutex> lock(store.mu);
    const auto it = store.models.find(id);
    if (it == store.models.end()) return {Status::InvalidArgument, 0};
    model = it->second;
  } catch (...) {
    return {Status::InternalError, 0};
  }

  ZL_Compressor* compressor = ZL_Compressor_create();
  if (!compressor) return {Status::InternalError, 0};
  struct FreeCompressor {
    ZL_Compressor* c;
    ~FreeCompressor() { ZL_Compressor_free(c); }
  } free_compressor{compressor};

  ZL_CompressorDeserializer* deserializer = ZL_CompressorDeserializer_create();
  if (!deserializer) return {Status::InternalError, 0};
  struct FreeDeserializer {
    ZL_CompressorDeserializer* d;
    ~FreeDeserializer() { ZL_CompressorDeserializer_free(d); }
  } free_deserializer{deserializer};

  if (ZL_isError(ZL_CompressorDeserializer_deserialize(
          deserializer, compressor, model.data(), model.size(), nullptr, 0)))
    return {Status::InvalidArgument, 0};

  ZL_CCtx* cctx = ZL_CCtx_create();
  if (!cctx) return {Status::InternalError, 0};
  struct FreeCtx {
    ZL_CCtx* c;
    ~FreeCtx() { ZL_CCtx_free(c); }
  } free_ctx{cctx};

  if (ZL_isError(ZL_CCtx_refCompressor(cctx, compressor)))
    return {Status::InternalError, 0};
  // refCompressor installs the trained graph and clears context parameters.
  // The frame still needs an explicit format version.
  if (ZL_isError(ZL_CCtx_setParameter(cctx, ZL_CParam_formatVersion,
                                      static_cast<int>(ZL_getDefaultEncodingVersion()))))
    return {Status::InternalError, 0};
  return from_report(
      ZL_CCtx_compress(cctx, dst.data(), dst.size(), src.data(), src.size()), false);
}

Result<std::size_t> openzl_decompress(std::span<const std::byte> src,
                                      std::span<std::byte> dst) noexcept {
  return from_report(
      ZL_decompress(dst.data(), dst.size(), src.data(), src.size()), true);
}

std::optional<std::uint64_t> openzl_content_size(
    std::span<const std::byte> src) noexcept {
  const ZL_Report cs = ZL_getDecompressedSize(src.data(), src.size());
  if (ZL_isError(cs)) return std::nullopt;
  return static_cast<std::uint64_t>(ZL_validResult(cs));
}

#else  // !SPECTRA8_HAVE_OPENZL

bool openzl_available() noexcept { return false; }

int openzl_max_level() noexcept { return kOpenZlMaxLevel; }

std::size_t openzl_compress_bound(std::size_t) noexcept { return 0; }

Result<std::size_t> openzl_compress(std::span<const std::byte>,
                                    std::span<std::byte>, int) noexcept {
  return {Status::InvalidArgument, 0};
}

Result<std::size_t> openzl_compress_numeric(std::span<const std::byte>, std::span<std::byte>,
                                            std::size_t, int) noexcept {
  return {Status::InvalidArgument, 0};
}

std::vector<std::uint8_t> openzl_train_model(std::span<const std::byte>, int) { return {}; }

bool openzl_register_model(std::uint32_t, std::span<const std::byte>) noexcept { return false; }

std::vector<std::uint8_t> openzl_export_model(std::uint32_t) { return {}; }

Result<std::size_t> openzl_compress_model(std::span<const std::byte>, std::span<std::byte>,
                                          std::uint32_t) noexcept {
  return {Status::InvalidArgument, 0};
}

Result<std::size_t> openzl_decompress(std::span<const std::byte>,
                                      std::span<std::byte>) noexcept {
  return {Status::UnsupportedVersion, 0};
}

std::optional<std::uint64_t> openzl_content_size(
    std::span<const std::byte>) noexcept {
  return std::nullopt;
}

#endif

}  // namespace spectra8::detail
