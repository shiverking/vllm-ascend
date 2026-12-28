// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "paged_kv.h"
#include "vector_ops.h"

namespace asr {
namespace prompt_attention {
// A vector tile is a group of up to 32 successive tokens of one head.
__aicore__ inline void Normalize(Ptr qkv, const PagedKV &cache, Ptr norms, Ptr rope, Ptr q, int rows, int core) {
    constexpr int T = 32, D = 128;
    auto raw = ub<Elem16>(0), trig = ub<Elem16>(8192), scale = ub<Elem16>(24576), tmp = ub<Elem16>(28672);
    auto x = ub<float>(49152), angles = ub<float>(65536), w = ub<float>(98304);
    auto u = ub<float>(102400), v = ub<float>(118784), avg = ub<float>(135168), br = ub<float>(136192);
    int tiles = (rows + T - 1) / T;
    for (int job = core; job < 24 * tiles; job += 40) {
        int h = job / tiles, t = (job % tiles) * T;
        int n = rows - t < T ? rows - t : T;
        auto src = gm(qkv + t * 4096 + h * D);
        DataCopy(raw, src, DataCopyParams(n, 8, 248, 0));
        DataCopy(trig, gm(rope + t * 256), n * 256);
        DataCopy(scale, gm(norms + (h >= 16 ? D : 0)), D);
        if (h >= 16) {
            DataCopy(tmp, src[1024], DataCopyParams(n, 8, 248, 0));
            signal<HardEvent::MTE2_MTE3>();
            cache.write(tmp, cache.values, h - 16, t, n);
            signal<HardEvent::MTE3_V>();
        }
        signal<HardEvent::MTE2_V>();
        Cast(x, raw, RoundMode::CAST_NONE, n * D);
        Cast(angles, trig, RoundMode::CAST_NONE, n * 256);
        Cast(w, scale, RoundMode::CAST_NONE, D);
        Duplicate(avg[64], 1.f, 32);
        barrier();
        Mul(u, x, x, n * D);
        barrier();
        Add(u, u, u[64], 64, n, {1, 1, 1, 16, 16, 16});
        barrier();
        WholeReduceSum(avg, u, 64, n, 1, 1, 16);
        barrier();
        Muls(avg, avg, 1.f / 128.f, n);
        barrier();
        Adds(avg, avg, 1.e-6f, n);
        barrier();
        Sqrt(avg, avg, n);
        barrier();
        Div(avg, avg[64], avg, n);
        barrier();
        Brcb(br, avg, (n + 7) / 8, {1, 8});
        barrier();
        Mul(x, x, br, 64, n, {1, 1, 0, 16, 16, 1});
        Mul(x[64], x[64], br, 64, n, {1, 1, 0, 16, 16, 1});
        barrier();
        roundStorage(x, tmp, n * D);
        Mul(x, x, w, 64, n, {1, 1, 1, 16, 16, 0});
        Mul(x[64], x[64], w[64], 64, n, {1, 1, 1, 16, 16, 0});
        barrier();
        roundStorage(x, tmp, n * D);
        Mul(u, x, angles, 64, n, {1, 1, 1, 16, 16, 32});
        Mul(u[64], x[64], angles[64], 64, n, {1, 1, 1, 16, 16, 32});
        Mul(v, x[64], angles[128], 64, n, {1, 1, 1, 16, 16, 32});
        Mul(v[64], x, angles[192], 64, n, {1, 1, 1, 16, 16, 32});
        barrier();
        roundStorage(u, tmp, n * D);
        roundStorage(v, tmp, n * D);
        Sub(x, u, v, 64, n, {1, 1, 1, 16, 16, 16});
        Add(x[64], u[64], v[64], 64, n, {1, 1, 1, 16, 16, 16});
        barrier();
        Cast(raw, x, RoundMode::CAST_RINT, n * D);
        signal<HardEvent::V_MTE3>();
        if (h < 16)
            DataCopy(gm(q + (h * 256 + t) * D), raw, n * D);
        else
            cache.write(raw, cache.keys, h - 16, t, n);
        PipeBarrier<PIPE_ALL>();
    }
}

// One cube per output head. The complete K or V matrix fits in L0B.
// L1 receives the strided source as NZ. QK needs B transposed, PV doesn't.
template <bool Text, bool PV>
__aicore__ inline void Product(Ptr qkv, Ptr out, const PagedKV &cache, Ptr q, Ptr scores, int rows, int head) {
    if (head >= 16) return;
    constexpr int D = Text ? 128 : 64;
    constexpr int T = 128;
    int padded = (rows + 15) / 16 * 16;
    int n = PV ? D : padded, k = PV ? padded : D;
    int srcStride = Text ? D : 3072;
    Ptr a = PV ? scores + head * 256 * 256 : (Text ? q + head * 256 * D : qkv + head * D);
    Ptr c = PV ? out + head * D : scores + head * 256 * 256;
    int strideA = PV ? 256 : srcStride, strideC = PV ? 16 * D : 256;
    LocalTensor<Elem16> a1(TPosition::A1, 0, 32768), b1(TPosition::B1, 65536, 32768);
    LocalTensor<Elem16> a2(TPosition::A2, 0, 32768), b2(TPosition::B2, 0, 32768);
    LocalTensor<float> c0(TPosition::CO1, 0, 32768);
    if constexpr (Text) {
        // K and V may span non-adjacent physical blocks. Place each page
        // at the correct row in the same NZ tile in L1.
        for (int i = 0; i < rows; i += cache.pageSize) {
            int take = rows - i < cache.pageSize ? rows - i : cache.pageSize;
            Ptr src = cache.row(PV ? cache.values : cache.keys, head / 2, i);
            DataCopy(b1[i * 16], gm(src), Nd2NzParams(1, take, D, 0, 8 * D, padded, 1, 0));
        }
    } else {
        Ptr b = qkv + (PV ? 2048 : 1024) + head * D;
        DataCopy(b1, gm(b), Nd2NzParams(1, rows, D, 0, srcStride, padded, 1, 0));
    }
    signal<HardEvent::MTE2_MTE1>();
    if constexpr (PV) {
        for (int col = 0; col < k / 16; col++)
            LoadData(b2[col * D * 16], b1[col * 256], LoadData2DParams(0, D / 16, k / 16, 0, 0, true, 0));
    } else {
        LoadData(b2, b1, LoadData2DParams(0, k * n / 256, 1, 0, 0, false, 0));
    }
    for (int t = 0; t < rows; t += T) {
        int m = rows - t > T ? T : rows - t;
        int pm = (m + 15) / 16 * 16;
        DataCopy(a1, gm(a + t * strideA), Nd2NzParams(1, m, k, 0, strideA, pm, 1, 0));
        signal<HardEvent::MTE2_MTE1>();
        for (int row = 0; row < pm / 16; row++)
            LoadData(a2[row * k * 16], a1[row * 256], LoadData2DParams(0, k / 16, pm / 16, 0, 0, false, 0));
        signal<HardEvent::MTE1_M>();
        Mmad(c0, a2, b2, MmadParams(pm, n, PV ? rows : k, 0, false, true));
        signal<HardEvent::M_FIX>();
        FixpipeParamsV220 f(n, m, pm, strideC, false);
        f.quantPre = kOutputMode;
        Fixpipe<Elem16, float, CFG_ROW_MAJOR>(gm(c + t * strideC), c0, f);
        PipeBarrier<PIPE_ALL>();
    }
}

template <bool MaxReduction>
__aicore__ inline void ReduceRows(LocalTensor<float> x, LocalTensor<float> u, LocalTensor<float> v,
                                  LocalTensor<float> br, int n) {
    if constexpr (MaxReduction) {
        Max(u, x, x[64], 64, n, {1, 1, 1, 8, 32, 32});
        Max(v, x[128], x[192], 64, n, {1, 1, 1, 8, 32, 32});
        barrier();
        Max(u, u, v, n * 64);
        barrier();
        WholeReduceMax(v, u, 64, n, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    } else {
        Add(u, x, x[64], 64, n, {1, 1, 1, 8, 32, 32});
        Add(v, x[128], x[192], 64, n, {1, 1, 1, 8, 32, 32});
        barrier();
        Add(u, u, v, n * 64);
        barrier();
        WholeReduceSum(v, u, 64, n, 1, 1, 8);
    }
    barrier();
    Brcb(br, v, (n + 7) / 8, {1, 8});
    barrier();
#pragma unroll
    for (int col = 0; col < 256; col += 64) {
        if constexpr (MaxReduction)
            Sub(x[col], x[col], br, 64, n, {1, 1, 0, 32, 32, 1});
        else
            Div(x[col], x[col], br, 64, n, {1, 1, 0, 32, 32, 1});
    }
    barrier();
}

template <bool Text> __aicore__ inline void Softmax(Ptr scores, int rows, int core) {
    constexpr int T = 32;
    auto raw = ub<Elem16>(0);
    auto x = ub<float>(16384), u = ub<float>(81920);
    auto v = ub<float>(90112), br = ub<float>(98304);
    int tiles = (rows + T - 1) / T;
    for (int job = core; job < 16 * tiles; job += 40) {
        int h = job / tiles, t = (job % tiles) * T;
        int n = rows - t > T ? T : rows - t;
        auto buf = gm(scores + (h * 256 + t) * 256);
        DataCopy(raw, buf, n * 256);
        signal<HardEvent::MTE2_V>();
        Cast(x, raw, RoundMode::CAST_NONE, n * 256);
        barrier();
        Muls(x, x, Text ? 0.08838834764831845f : 0.125f, n * 256);
        barrier();
        if constexpr (Text) roundStorage(x, raw, n * 256);
        // All causal cutoffs in one 32-row tile end in the same 64-lane
        // block. Overwrite masked slots rather than adding a bias to stale
        // scratch memory. An uninitialized column may be NaN.
        int stop = Text ? t + n : rows;
        int last = (stop - 1) / 64 * 64;
        for (int col = last + 64; col < 256; col += 64)
            Duplicate(x[col], -1.e20f, 64, n, 1, 32);
        for (int i = 0; i < (Text ? n : 1); i++) {
            int valid = (Text ? t + i + 1 : rows) - last;
            if (valid < 64) {
                uint64_t mask[2] = {~0ULL << valid, 0};
                Duplicate(x[i * 256 + last], -1.e20f, mask, Text ? 1 : n, 1, 32);
            }
        }
        barrier();
        ReduceRows<true>(x, u, v, br, n);
        Exp(x, x, n * 256);
        barrier();
        ReduceRows<false>(x, u, v, br, n);
        Cast(raw, x, RoundMode::CAST_RINT, n * 256);
        signal<HardEvent::V_MTE3>();
        DataCopy(buf, raw, n * 256);
        PipeBarrier<PIPE_ALL>();
    }
}
} // namespace prompt_attention
} // namespace asr
