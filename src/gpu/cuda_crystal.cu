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

#ifdef SPECTRA8_HAVE_CUDA

#include <cuda_runtime_api.h>

#include "gpu/crystal_gpu_device.hpp"

namespace spectra8::detail {
namespace {

__global__ void cuda_crystal_kernel(std::uint8_t* dst, const std::uint8_t* bytes,
                                   const std::uint8_t* tab, const std::uint32_t* q,
                                   const std::uint32_t* lane_sh, const std::uint32_t* lane_mv,
                                   const CrystalGpuStream* streams, std::uint32_t n,
                                   std::uint32_t stride, std::uint32_t k, std::uint32_t trend,
                                   std::uint32_t req, std::uint32_t bytes_n, std::uint32_t* bad) {
  const std::uint32_t s = threadIdx.x;
  if (s >= k) return;
  crystal_gpu_decode_stream(s, dst, bytes, tab, q, lane_sh, lane_mv, streams[s], n, stride,
                            trend, req, bytes_n, bad);
}

void* cuda_upload(const void* src, std::size_t nbytes) {
  if (nbytes == 0 || !src) return nullptr;
  void* p = nullptr;
  if (cudaMalloc(&p, nbytes) != cudaSuccess) return nullptr;
  if (cudaMemcpy(p, src, nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
    cudaFree(p);
    return nullptr;
  }
  return p;
}

}  // namespace

bool cuda_crystal_available() noexcept {
  int n = 0;
  return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

CrystalGpuResult cuda_crystal_decode(const CrystalGpuJob& job) noexcept {
  if (!cuda_crystal_available() || job.k == 0 || job.k > kCrystalGpuStreams) return CrystalGpuResult::Failed;
  auto* d_dst = static_cast<std::uint8_t*>(cuda_upload(job.dst, job.n));
  auto* d_bytes = static_cast<const std::uint8_t*>(cuda_upload(job.bytes, job.bytes_n));
  auto* d_tab = static_cast<const std::uint8_t*>(cuda_upload(job.tab, job.tab_bytes));
  auto* d_q = static_cast<const std::uint32_t*>(cuda_upload(job.q, job.q_u32s * sizeof(std::uint32_t)));
  auto* d_sh = static_cast<const std::uint32_t*>(
      cuda_upload(job.lane_sh, sizeof job.lane_sh));
  auto* d_mv = static_cast<const std::uint32_t*>(
      cuda_upload(job.lane_mv, sizeof job.lane_mv));
  auto* d_st = static_cast<const CrystalGpuStream*>(
      cuda_upload(job.streams, sizeof(CrystalGpuStream) * job.k));
  std::uint32_t* d_bad = nullptr;
  std::uint32_t bad[kCrystalGpuStreams] = {};
  const bool alloc_ok = d_dst && d_bytes && d_tab && d_q && d_sh && d_mv && d_st &&
                        cudaMalloc(&d_bad, sizeof bad) == cudaSuccess &&
                        cudaMemcpy(d_bad, bad, sizeof bad, cudaMemcpyHostToDevice) == cudaSuccess;
  CrystalGpuResult result = CrystalGpuResult::Failed;
  if (alloc_ok) {
    cuda_crystal_kernel<<<1, kCrystalGpuStreams>>>(d_dst, d_bytes, d_tab, d_q, d_sh, d_mv, d_st,
                                                   job.n, job.stride, job.k, job.trend, job.req,
                                                   job.bytes_n, d_bad);
    if (cudaDeviceSynchronize() == cudaSuccess &&
        cudaMemcpy(bad, d_bad, sizeof bad, cudaMemcpyDeviceToHost) == cudaSuccess &&
        cudaMemcpy(job.dst, d_dst, job.n, cudaMemcpyDeviceToHost) == cudaSuccess) {
      result = CrystalGpuResult::Ok;
      for (std::uint32_t s = 0; s < job.k; ++s)
        if (bad[s]) result = CrystalGpuResult::Corrupt;
    }
  }
  cudaFree(d_dst);
  cudaFree(const_cast<std::uint8_t*>(d_bytes));
  cudaFree(const_cast<std::uint8_t*>(d_tab));
  cudaFree(const_cast<std::uint32_t*>(d_q));
  cudaFree(const_cast<std::uint32_t*>(d_sh));
  cudaFree(const_cast<std::uint32_t*>(d_mv));
  cudaFree(const_cast<CrystalGpuStream*>(d_st));
  cudaFree(d_bad);
  return result;
}

}  // namespace spectra8::detail

#endif  // SPECTRA8_HAVE_CUDA
