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

#include "gpu/crystal_gpu.hpp"

#include <atomic>

namespace spectra8::detail {

#if defined(SPECTRA8_HAVE_CUDA)
bool cuda_crystal_available() noexcept;
CrystalGpuResult cuda_crystal_decode(const CrystalGpuJob& job) noexcept;
#endif
#if defined(SPECTRA8_HAVE_HIP)
bool hip_crystal_available() noexcept;
CrystalGpuResult hip_crystal_decode(const CrystalGpuJob& job) noexcept;
#endif
#if defined(SPECTRA8_HAVE_METAL)
bool metal_crystal_available() noexcept;
CrystalGpuResult metal_crystal_decode(const CrystalGpuJob& job) noexcept;
#endif

namespace {

std::atomic<std::uint64_t> g_launches{0};

bool job_ready(const CrystalGpuJob& job) noexcept {
  return job.dst && job.n && job.stride && job.k && job.k <= kCrystalGpuStreams && job.tab &&
         job.tab_bytes && job.q && job.q_u32s && job.bytes && job.bytes_n;
}

}  // namespace

bool crystal_gpu_available() noexcept {
#if defined(SPECTRA8_HAVE_CUDA)
  if (cuda_crystal_available()) return true;
#endif
#if defined(SPECTRA8_HAVE_HIP)
  if (hip_crystal_available()) return true;
#endif
#if defined(SPECTRA8_HAVE_METAL)
  if (metal_crystal_available()) return true;
#endif
  return false;
}

std::uint64_t crystal_gpu_launches() noexcept { return g_launches.load(std::memory_order_relaxed); }

CrystalGpuResult crystal_gpu_decode(const CrystalGpuJob& job) noexcept {
  if (!job_ready(job)) return CrystalGpuResult::Failed;
  CrystalGpuResult r = CrystalGpuResult::Unavailable;
#if defined(SPECTRA8_HAVE_CUDA)
  if (r == CrystalGpuResult::Unavailable && cuda_crystal_available()) r = cuda_crystal_decode(job);
#endif
#if defined(SPECTRA8_HAVE_HIP)
  if (r == CrystalGpuResult::Unavailable && hip_crystal_available()) r = hip_crystal_decode(job);
#endif
#if defined(SPECTRA8_HAVE_METAL)
  if (r == CrystalGpuResult::Unavailable && metal_crystal_available()) r = metal_crystal_decode(job);
#endif
  if (r == CrystalGpuResult::Ok) g_launches.fetch_add(1, std::memory_order_relaxed);
  return r;
}

}  // namespace spectra8::detail
