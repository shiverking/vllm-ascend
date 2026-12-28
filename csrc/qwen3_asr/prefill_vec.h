// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "vector_ops.h"
namespace asr {
// One 1024-wide audio row per worker at a time. Fuse residual, LayerNorm
// and the optional positional embedding with a single activation load.
template <bool initial, bool AfterFFN = false>
__aicore__ inline void audio_norm(Ptr residual, Ptr dx, Ptr scale, Ptr y, Ptr pos, int m, int core) {
    constexpr int D = 1024;
    auto b = ub<Elem16>(0), d = ub<Elem16>(2048), w = ub<Elem16>(4096);
    auto v = ub<float>(8192), u = ub<float>(12288), g = ub<float>(16384);
    auto s = ub<float>(24576), buf = ub<float>(28672);
    DataCopy(w, gm(scale), D * 2);
    signal<HardEvent::MTE2_V>();
    Cast(g, w, RoundMode::CAST_NONE, D * 2);
    for (int r = core; r < m; r += 40) {
        DataCopy(b, gm(residual + r * D), D);
        DataCopy(d, gm(initial ? pos + (r % 13) * D : dx + r * D), D);
        signal<HardEvent::MTE2_V>();
        Cast(v, b, RoundMode::CAST_NONE, D);
        Cast(u, d, RoundMode::CAST_NONE, D);
        barrier();
        Add(v, v, u, D);
        barrier();
        if constexpr (kFP16 && AfterFFN) {
            // Qwen3OmniMoeAudioEncoderLayer clamps the second residual to
            // +/- (finfo(float16).max - 1000) before the next LayerNorm.
            Mins(v, v, 64504.f, D);
            barrier();
            Maxs(v, v, -64504.f, D);
            barrier();
        }
        roundStorage(v, d, D);
        signal<HardEvent::V_MTE3>();
        DataCopy(gm(residual + r * D), d, D);
        ReduceSum<float>(s, v, buf, D);
        signal<HardEvent::V_S>();
        float mean = s.GetValue(0) / D;
        Adds(v, v, -mean, D);
        barrier();
        Mul(u, v, v, D);
        barrier();
        ReduceSum<float>(s, u, buf, D);
        signal<HardEvent::V_S>();
        float inv = 1.f / Std::sqrt(s.GetValue(0) / D + 1.e-5f);
        Muls(v, v, inv, D);
        barrier();
        Mul(v, v, g, D);
        barrier();
        Add(v, v, g[D], D);
        barrier();
        Cast(b, v, RoundMode::CAST_RINT, D);
        signal<HardEvent::V_MTE3>();
        DataCopy(gm(y + r * D), b, D);
        PipeBarrier<PIPE_ALL>();
    }
}

// GELU in UB, preserving the 16-bit round before the next GEMM.
__aicore__ inline void gelu_values(LocalTensor<Elem16> b, LocalTensor<float> f, LocalTensor<float> t, int n) {
    Cast(f, b, RoundMode::CAST_NONE, n);
    barrier();
    Mul(t, f, f, n);
    barrier();
    Muls(t, t, 0.044715f, n);
    barrier();
    Adds(t, t, 1.f, n);
    barrier();
    Mul(t, t, f, n);
    barrier();
    Muls(t, t, -1.5957691216f, n);
    barrier();
    Exp(t, t, n);
    barrier();
    Adds(t, t, 1.f, n);
    barrier();
    Div(f, f, t, n);
    barrier();
    Cast(b, f, RoundMode::CAST_RINT, n);
}

__aicore__ inline void gelu(Ptr x, int count, int core) {
    constexpr int tile = 8192;
    auto b = ub<Elem16>(0);
    auto f = ub<float>(16384), t = ub<float>(49152);
    for (int o = core * tile; o < count; o += 40 * tile) {
        int n = count - o < tile ? count - o : tile;
        DataCopy(b, gm(x + o), n);
        signal<HardEvent::MTE2_V>();
        gelu_values(b, f, t, n);
        signal<HardEvent::V_MTE3>();
        DataCopy(gm(x + o), b, n);
        PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void flatten_conv(Ptr x, Ptr y, int rows, int core) {
    // [chunks,16,13,480] -> [rows,16*480]. conv_out is permuted at packing.
    auto b = ub<Elem16>(0);
    for (int r = core; r < rows; r += 40) {
        int off = (r / 13 * 16 * 13 + r % 13) * 480;
        DataCopy(b, gm(x + off), DataCopyParams(16, 30, 12 * 30, 0));
        signal<HardEvent::MTE2_V>();
        gelu_values(b, ub<float>(16384), ub<float>(49152), 7680);
        signal<HardEvent::V_MTE3>();
        DataCopy(gm(y + r * 7680), b, 7680);
        PipeBarrier<PIPE_ALL>();
    }
}

template <bool residual, bool Save = true>
__aicore__ inline void prompt_norm(Ptr x, Ptr res, Ptr scale, Ptr y, int rows, int core) {
    if (core >= rows) return;
    norm_scale<2048>(scale);
    for (int r = core; r < rows; r += 40) {
        norm<2048, residual, true, Save>(x + r * 2048, res + r * 2048, scale, y + r * 2048);
        PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void prompt_swiglu(Ptr gate, Ptr y, int rows, int core) {
    constexpr int N = 6144;
    auto b = ub<Elem16>(0);
    auto v = ub<float>(24576), u = ub<float>(49152), d = ub<float>(73728);
    for (int r = core; r < rows; r += 40) {
        DataCopy(b, gm(gate + r * 2 * N), 2 * N);
        signal<HardEvent::MTE2_V>();
        Cast(v, b, RoundMode::CAST_NONE, N * 2);
        barrier();
        Muls(d, v, -1.f, N);
        barrier();
        Exp(d, d, N);
        barrier();
        Adds(d, d, 1.f, N);
        barrier();
        Div(v, v, d, N);
        barrier();
        roundStorage(v, b, N);
        Mul(v, v, u, N);
        barrier();
        Cast(b, v, RoundMode::CAST_RINT, N);
        signal<HardEvent::V_MTE3>();
        DataCopy(gm(y + r * N), b, N);
        PipeBarrier<PIPE_ALL>();
    }
}
} // namespace asr
