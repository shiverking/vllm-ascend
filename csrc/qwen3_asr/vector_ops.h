// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "kernel_operator.h"
#include "utils/std/cmath.h"

namespace asr {
using namespace AscendC;
// Select storage and Fixpipe conversion together. Cube accumulates in FP32.
#ifdef QWEN3_ASR_FP16
using Elem16 = half;
constexpr auto kOutputMode = QuantMode_t::F322F16;
constexpr bool kFP16 = true;
#else
using Elem16 = bfloat16_t;
constexpr auto kOutputMode = QuantMode_t::F322BF16;
constexpr bool kFP16 = false;
#endif
static_assert(sizeof(Elem16) == 2);
using Ptr = __gm__ Elem16 *;

template <class T> __aicore__ inline LocalTensor<T> ub(int byteOffset) {
    return LocalTensor<T>(TPosition::VECCALC, byteOffset, (192 * 1024 - byteOffset) / sizeof(T));
}
template <class T> __aicore__ inline GlobalTensor<T> gm(__gm__ T *p) {
    GlobalTensor<T> t;
    t.SetGlobalBuffer(p);
    return t;
}
template <HardEvent E> __aicore__ inline void signal() {
    SetFlag<E>(0);
    WaitFlag<E>(0);
}
__aicore__ inline void barrier() { PipeBarrier<PIPE_V>(); }

// Preserve the eager 16-bit round points, including RMSNorm's intermediate cast.
__aicore__ inline void roundStorage(LocalTensor<float> v, LocalTensor<Elem16> scratch, int n) {
    Cast(scratch, v, RoundMode::CAST_RINT, n);
    barrier();
    Cast(v, scratch, RoundMode::CAST_NONE, n);
    barrier();
}

// Cache the layer scale in UB while one worker visits multiple rows.
template <int D> __aicore__ inline void norm_scale(Ptr scale) {
    auto b = ub<Elem16>(4096);
    auto w = ub<float>(24576);
    DataCopy(b, gm(scale), D);
    signal<HardEvent::MTE2_V>();
    Cast(w, b, RoundMode::CAST_NONE, D);
    barrier();
}
// With residual: res <- 16-bit(res + x), y <- RMSNorm(res).
// CopyInput scatters an embedding to its residual slot as we normalize it.
template <int D, bool AddResidual, bool Cached = false, bool Save = true, bool CopyInput = false>
__aicore__ inline void norm(Ptr x, Ptr res, Ptr scale, Ptr y) {
    auto a = ub<Elem16>(0), b = ub<Elem16>(4096), c = ub<Elem16>(8192), tmp = ub<Elem16>(12288);
    auto v = ub<float>(16384), w = ub<float>(24576), t = ub<float>(32768);
    auto s = ub<float>(40960), buf = ub<float>(49152);
    DataCopy(a, gm(x), D);
    if constexpr (!Cached) DataCopy(b, gm(scale), D);
    if constexpr (CopyInput) {
        signal<HardEvent::MTE2_MTE3>();
        DataCopy(gm(res), a, D);
    }
    if constexpr (AddResidual) DataCopy(c, gm(res), D);
    signal<HardEvent::MTE2_V>();
    Cast(v, a, RoundMode::CAST_NONE, D);
    if constexpr (!Cached) Cast(w, b, RoundMode::CAST_NONE, D);
    if constexpr (AddResidual) {
        Cast(t, c, RoundMode::CAST_NONE, D);
        barrier();
        Add(v, v, t, D);
        barrier();
        roundStorage(v, tmp, D);
        if constexpr (Save) {
            signal<HardEvent::V_MTE3>();
            DataCopy(gm(res), tmp, D);
        }
    } else
        barrier();
    Mul(t, v, v, D);
    barrier();
    ReduceSum<float>(s, t, buf, D);
    signal<HardEvent::V_S>();
    float inv = 1.0f / Std::sqrt(s.GetValue(0) * (1.0f / D) + 1.e-6f);
    Muls(v, v, inv, D);
    barrier();
    if constexpr (CopyInput) signal<HardEvent::MTE3_V>();
    roundStorage(v, a, D);
    Mul(v, v, w, D);
    barrier();
    Cast(a, v, RoundMode::CAST_RINT, D);
    signal<HardEvent::V_MTE3>();
    DataCopy(gm(y), a, D);
}

} // namespace asr
