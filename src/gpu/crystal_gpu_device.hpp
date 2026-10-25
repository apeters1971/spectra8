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

// Device half of the Crystal lattice decoder. Included only from the CUDA
// and HIP translation units. The Metal kernel in metal_crystal.mm is the
// same loop; keep the two in step.
#ifndef SPECTRA8_SRC_GPU_CRYSTAL_GPU_DEVICE_HPP
#define SPECTRA8_SRC_GPU_CRYSTAL_GPU_DEVICE_HPP

#include "spectra8/crystal_decode_device.hpp"

#include "gpu/crystal_gpu.hpp"

namespace spectra8::detail {

// The library kernel and application kernels call the same function.
__device__ __forceinline__ void crystal_gpu_decode_stream(
    std::uint32_t s, std::uint8_t* dst, const std::uint8_t* bytes, const std::uint8_t* tab,
    const std::uint32_t* q, const std::uint32_t* lane_sh, const std::uint32_t* lane_mv,
    CrystalGpuStream st, std::uint32_t n, std::uint32_t stride, std::uint32_t trend,
    std::uint32_t req, std::uint32_t bytes_n, std::uint32_t* bad) {
  crystal_decode_stream(s, dst, bytes, tab, q, lane_sh, lane_mv, st, n, stride, trend, req,
                        bytes_n, bad);
}

}  // namespace spectra8::detail

#endif
