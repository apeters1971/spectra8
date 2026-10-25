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

// Metal Crystal lattice decoder. The MSL loop matches crystal_gpu_device.hpp.
#ifdef SPECTRA8_HAVE_METAL

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstring>
#include <mutex>

#include "gpu/crystal_gpu.hpp"

namespace spectra8::detail {
namespace {

const char* kKernelSrc = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct Stream {
  uint out_off;
  uint out_len;
  uint in_off;
  uint in_len;
};

struct Params {
  uint n;
  uint stride;
  uint k;
  uint trend;
  uint req;
  uint bytes_n;
};

inline uint load32(device const uchar* p) {
  return (uint)p[0] | ((uint)p[1] << 8) | ((uint)p[2] << 16) | ((uint)p[3] << 24);
}

kernel void crystal_decode(device uchar* dst [[buffer(0)]],
                           device const uchar* bytes [[buffer(1)]],
                           device const uchar* tab [[buffer(2)]],
                           device const uint* q [[buffer(3)]],
                           device const uint* lane_sh [[buffer(4)]],
                           device const uint* lane_mv [[buffer(5)]],
                           device const Stream* streams [[buffer(6)]],
                           constant Params& par [[buffer(7)]],
                           device uint* bad [[buffer(8)]],
                           uint s [[thread_position_in_grid]]) {
  if (s >= par.k) return;
  Stream st = streams[s];
  if (par.stride == 0u || st.in_len < 4u || st.in_off > par.bytes_n ||
      st.in_off + 4u > par.bytes_n || st.out_len > par.n || st.out_off > par.n - st.out_len) {
    bad[s] = 1u;
    return;
  }
  uint x = load32(bytes + st.in_off);
  uint p = st.in_off + 4u;
  uint hist = 0u;
  uint rec_eq = 1u;
  uint lane = 0u;
  uint limit = st.in_off + st.in_len;
  uint stride = par.stride;
  for (uint step = 0u; step < st.out_len; ++step) {
    uint pos = st.out_off + step;
    uint lat1 = 0u;
    uint lat2 = 0u;
    if (step >= stride) lat1 = dst[pos - stride];
    if (step >= stride * 2u) lat2 = dst[pos - stride * 2u];
    ulong packed = (ulong)(hist & 0xFFFFu) << 8;
    packed |= (ulong)lat1 << 24;
    packed |= (ulong)lat2 << 32;
    if (par.trend != 0u) packed |= (ulong)((2u * lat1 - lat2) & 255u) << 40;
    if (par.req != 0u) packed |= (ulong)rec_eq << 48;
    uint sh = lane_sh[lane];
    uint mv = lane_mv[lane];
    uint byte;
    if ((mv & 255u) != 0u) {
      byte = dst[pos];
    } else {
      uint sha = sh & 63u;
      uint shb = ((sh >> 8) | (sh << 24)) & 63u;
      uint shr = ((sh >> 16) | (sh << 16)) & 63u;
      uint a = (uint)(packed >> sha) & 255u;
      uint b = (uint)(packed >> shb) & 255u;
      uint c = q[lane * 512u + a] + q[lane * 512u + 256u + b];
      uint slot = x & 4095u;
      uint sym = tab[c + slot];
      uint fc = load32(tab + c + 4096u + 4u * sym);
      uint freq = fc & 0xFFFFu;
      uint cum = fc >> 16;
      x = freq * (x >> 12) + slot - cum;
      if (x < 65536u) {
        if (p + 2u > par.bytes_n) {
          bad[s] = 1u;
          return;
        }
        uint v = (uint)bytes[p] | ((uint)bytes[p + 1u] << 8);
        x = (x << 16) | v;
        p += 2u;
      }
      uint base = (uint)(packed >> shr) & 255u;
      byte = (sym + base) & 255u;
      dst[pos] = (uchar)byte;
    }
    hist = (hist << 8) | byte;
    if (par.req != 0u) rec_eq = rec_eq & ((byte == lat1) ? 1u : 0u);
    if (++lane == stride) {
      lane = 0u;
      rec_eq = 1u;
    }
  }
  if (p > limit) bad[s] = 1u;
}
)MSL";

struct MetalCtx {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLComputePipelineState> pso = nil;
  bool ok = false;
};

MetalCtx& ctx() {
  static MetalCtx c;
  static std::once_flag once;
  std::call_once(once, [&] {
    c.dev = MTLCreateSystemDefaultDevice();
    if (!c.dev) return;
    NSError* err = nil;
    id<MTLLibrary> lib = [c.dev newLibraryWithSource:@(kKernelSrc) options:nil error:&err];
    if (!lib) return;
    id<MTLFunction> fn = [lib newFunctionWithName:@"crystal_decode"];
    if (!fn) return;
    c.pso = [c.dev newComputePipelineStateWithFunction:fn error:&err];
    if (!c.pso) return;
    c.queue = [c.dev newCommandQueue];
    c.ok = c.queue != nil;
  });
  return c;
}

id<MTLBuffer> upload(id<MTLDevice> dev, const void* src, std::size_t n) {
  if (!src || n == 0) return nil;
  return [dev newBufferWithBytes:src length:n options:MTLResourceStorageModeShared];
}

}  // namespace

bool metal_crystal_available() noexcept { return ctx().ok; }

CrystalGpuResult metal_crystal_decode(const CrystalGpuJob& job) noexcept {
  MetalCtx& c = ctx();
  if (!c.ok || job.k == 0 || job.k > kCrystalGpuStreams) return CrystalGpuResult::Failed;
  @autoreleasepool {
    id<MTLBuffer> bdst = upload(c.dev, job.dst, job.n);
    id<MTLBuffer> bbytes = upload(c.dev, job.bytes, job.bytes_n);
    id<MTLBuffer> btab = upload(c.dev, job.tab, job.tab_bytes);
    id<MTLBuffer> bq = upload(c.dev, job.q, job.q_u32s * sizeof(std::uint32_t));
    id<MTLBuffer> bsh = upload(c.dev, job.lane_sh, sizeof job.lane_sh);
    id<MTLBuffer> bmv = upload(c.dev, job.lane_mv, sizeof job.lane_mv);
    id<MTLBuffer> bst = upload(c.dev, job.streams, sizeof(CrystalGpuStream) * job.k);
    std::uint32_t bad_init[kCrystalGpuStreams] = {};
    id<MTLBuffer> bbad = upload(c.dev, bad_init, sizeof bad_init);
    struct Params {
      std::uint32_t n, stride, k, trend, req, bytes_n;
    } par{job.n, job.stride, job.k, job.trend, job.req, job.bytes_n};
    if (!bdst || !bbytes || !btab || !bq || !bsh || !bmv || !bst || !bbad)
      return CrystalGpuResult::Failed;

    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:c.pso];
    [enc setBuffer:bdst offset:0 atIndex:0];
    [enc setBuffer:bbytes offset:0 atIndex:1];
    [enc setBuffer:btab offset:0 atIndex:2];
    [enc setBuffer:bq offset:0 atIndex:3];
    [enc setBuffer:bsh offset:0 atIndex:4];
    [enc setBuffer:bmv offset:0 atIndex:5];
    [enc setBuffer:bst offset:0 atIndex:6];
    [enc setBytes:&par length:sizeof par atIndex:7];
    [enc setBuffer:bbad offset:0 atIndex:8];
    [enc dispatchThreads:MTLSizeMake(job.k, 1, 1) threadsPerThreadgroup:MTLSizeMake(job.k, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return CrystalGpuResult::Failed;
    std::memcpy(job.dst, bdst.contents, job.n);
    auto* bad = static_cast<const std::uint32_t*>(bbad.contents);
    for (std::uint32_t s = 0; s < job.k; ++s)
      if (bad[s]) return CrystalGpuResult::Corrupt;
    return CrystalGpuResult::Ok;
  }
}

}  // namespace spectra8::detail

#endif  // SPECTRA8_HAVE_METAL
