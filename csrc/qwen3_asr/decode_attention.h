// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "paged_kv.h"
#include "kernel_operator.h"

namespace asr_attention {
using namespace AscendC;
constexpr uint32_t D = 128, TILE = 128, CACHE = 2048;
using asr::Elem16;

__aicore__ inline void FoldRows(LocalTensor<float> matrix, uint32_t n) {
    // Fold non-power-of-two tails into the first rows before each halving.
    for (uint32_t halfRows = TILE / 2; halfRows; halfRows /= 2) {
        if (n > halfRows) {
            Add(matrix, matrix, matrix[halfRows * D], (n - halfRows) * D);
            PipeBarrier<PIPE_V>();
            n = halfRows;
        }
    }
}

__aicore__ inline void RoundStorage(LocalTensor<float> x, LocalTensor<Elem16> tmp, uint32_t n) {
    Cast(tmp, x, RoundMode::CAST_RINT, n);
    PipeBarrier<PIPE_V>();
    Cast(x, tmp, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void Softmax(LocalTensor<float> score, LocalTensor<float> red, LocalTensor<Elem16> tmp,
                               uint32_t n64) {
    // Replicate the eager model's three rounding points before AV.
    uint32_t n = n64 * 64;
    RoundStorage(score, tmp, n);
    Muls(score, score, 0.08838834764831845f, n);
    PipeBarrier<PIPE_V>();
    RoundStorage(score, tmp, n);
    WholeReduceMax(red, score, 64, n64, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    PipeBarrier<PIPE_V>();
    WholeReduceMax(red[64], red, n64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    PipeBarrier<PIPE_V>();
    Brcb(red, red[64], 1, {1, 8});
    PipeBarrier<PIPE_V>();
    Sub(score, score, red, 64, n64, {1, 1, 0, 8, 8, 0});
    PipeBarrier<PIPE_V>();
    Exp(score, score, n);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(red, score, 64, n64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(red[64], red, n64, 1, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    Brcb(red, red[64], 1, {1, 8});
    PipeBarrier<PIPE_V>();
    Div(score, score, red, 64, n64, {1, 1, 0, 8, 8, 0});
    PipeBarrier<PIPE_V>();
    RoundStorage(score, tmp, n);
}

} // namespace asr_attention
namespace asr {
namespace paired_attention {
using asr_attention::CACHE;
using asr_attention::D;
using asr_attention::TILE;
static_assert(TILE == 128 && D == 128 && CACHE <= 2048 && CACHE % 64 == 0);

// Apply RMSNorm and rotary jointly to Q0, Q1 and their common K.
// params packs the query and key scales followed by cosine and sine.
__aicore__ inline void rotate(LocalTensor<Elem16> qk, LocalTensor<Elem16> params, LocalTensor<Elem16> temp,
                              LocalTensor<float> work) {
    auto x = work, weights = work[384], trig = work[640];
    auto a = work[896], b = work[1280], mean = work[1664], br = work[1728];
    Cast(x, qk, RoundMode::CAST_NONE, 384);
    Cast(weights, params, RoundMode::CAST_NONE, 512);
    Duplicate(mean[32], 1.f, 8);
    barrier();
    Mul(a, x, x, 384);
    barrier();
    Add(a, a, a[64], 64, 3, {1, 1, 1, 16, 16, 16});
    barrier();
    WholeReduceSum(mean, a, 64, 3, 1, 1, 16);
    barrier();
    Muls(mean, mean, 1.f / 128.f, 3);
    barrier();
    Adds(mean, mean, 1.e-6f, 3);
    barrier();
    Sqrt(mean, mean, 3);
    barrier();
    Div(mean, mean[32], mean, 3);
    barrier();
    Brcb(br, mean, 1, {1, 8});
    barrier();
    Mul(x, x, br, 64, 3, {1, 1, 0, 16, 16, 1});
    Mul(x[64], x[64], br, 64, 3, {1, 1, 0, 16, 16, 1});
    barrier();
    roundStorage(x, temp, 384);
    Mul(x, x, weights, 64, 2, {1, 1, 1, 16, 16, 0});
    Mul(x[64], x[64], weights[64], 64, 2, {1, 1, 1, 16, 16, 0});
    Mul(x[256], x[256], weights[128], 128);
    barrier();
    roundStorage(x, temp, 384);
    Mul(a, x, trig, 64, 3, {1, 1, 1, 16, 16, 0});
    Mul(a[64], x[64], trig[64], 64, 3, {1, 1, 1, 16, 16, 0});
    Mul(b, x[64], trig[128], 64, 3, {1, 1, 1, 16, 16, 0});
    Mul(b[64], x, trig[192], 64, 3, {1, 1, 1, 16, 16, 0});
    barrier();
    roundStorage(a, temp, 768);
    Sub(x, a, b, 64, 3, {1, 1, 1, 16, 16, 16});
    Add(x[64], a[64], b[64], 64, 3, {1, 1, 1, 16, 16, 16});
    barrier();
    Cast(qk, x, RoundMode::CAST_RINT, 384);
    barrier();
}

// Verification flattens several positions of one request onto distinct
// workers. Rotate once and publish every K/V before any worker reads the
// new suffix. Q can replace its own input since the projection is complete.
__aicore__ inline void publish(Ptr qkv, const PagedKV &kv, Ptr norms, Ptr rope, int pos, int h) {
    auto qk = ub<Elem16>(0), params = ub<Elem16>(1024), temp = ub<Elem16>(2048);
    auto q = gm(qkv + 2 * h * D);
    // K and V of one head are 8 * D elements apart in the QKV projection.
    DataCopy(qk[2 * D], gm(qkv + (16 + h) * D), DataCopyParams(2, 8, 56, 0));
    SetFlag<HardEvent::MTE2_MTE3>(0);
    DataCopy(qk, q, 2 * D);
    DataCopy(params, gm(norms), 256);
    DataCopy(params[256], gm(rope), 256);
    WaitFlag<HardEvent::MTE2_MTE3>(0);
    DataCopy(gm(kv.row(kv.values, h, pos)), qk[3 * D], D);
    signal<HardEvent::MTE2_V>();
    rotate(qk, params, temp, ub<float>(4096));
    signal<HardEvent::V_MTE3>();
    DataCopy(gm(kv.row(kv.keys, h, pos)), qk[2 * D], D);
    DataCopy(q, qk, 2 * D);
    PipeBarrier<PIPE_ALL>();
}

// Reuse one 16-bit tile and one expanded FP32 tile across both queries.
// Prefetch the first V tile during the last QK tile and both softmaxes.
template <bool Published = false>
__aicore__ inline void pair(Ptr qkv, const PagedKV &kv, Ptr out, Ptr norms, Ptr rope, int pos, int h) {
    auto k = gm(qkv + (16 + h) * D), v = gm(qkv + (24 + h) * D);
    auto raw = ub<Elem16>(0);
    auto mat = ub<float>(32768), tmp = ub<float>(98304);
    auto score = ub<float>(163840), red = ub<float>(180224);
    auto qk = ub<Elem16>(184320), params = ub<Elem16>(185344), result = ub<Elem16>(188416);
    auto query = ub<float>(186368), accum = ub<float>(187392);
    auto temp = tmp.ReinterpretCast<Elem16>();
    const int n = pos + 1, n64 = (n + 63) / 64;
    // A published row reads the inclusive prefix, never any later draft.
    const int cached = Published ? n : pos;
    DataCopy(qk, gm(qkv + 2 * h * D), 2 * D);
    if constexpr (!Published) {
        DataCopy(qk[2 * D], k, D);
        DataCopy(params, gm(norms), 256);
        DataCopy(params[256], gm(rope), 256);
    }
    SetFlag<HardEvent::MTE2_V>(0);
    kv.fetch(raw, kv.keys, h, 0, cached);
    SetFlag<HardEvent::MTE2_V>(1);
    // These padding values pass through the storage type before softmax.
    constexpr float masked = kFP16 ? -65504.f : -1.e20f;
    Duplicate(score[(n64 - 1) * 64], masked, 64);
    Duplicate(score[CACHE + (n64 - 1) * 64], masked, 64);
    WaitFlag<HardEvent::MTE2_V>(0);
    if constexpr (!Published) {
        rotate(qk, params, temp, mat);
        signal<HardEvent::V_MTE3>();
        DataCopy(gm(kv.row(kv.keys, h, pos)), qk[2 * D], D);
    }
    Cast(query, qk, RoundMode::CAST_NONE, 2 * D);
    barrier();
    for (int i = 0; i < n; i += TILE) {
        const int rows = n - i > TILE ? TILE : n - i;
        WaitFlag<HardEvent::MTE2_V>(1);
        if (!Published && i + TILE >= n) {
            DataCopy(raw[(rows - 1) * D], qk[2 * D], D);
            barrier();
        }
        Cast(mat, raw, RoundMode::CAST_NONE, rows * D);
        signal<HardEvent::V_MTE2>();
        if (i + TILE < n)
            kv.fetch(raw, kv.keys, h, i + TILE, cached);
        else
            kv.fetch(raw, kv.values, h, 0, cached, Published ? nullptr : &v);
        SetFlag<HardEvent::MTE2_V>(1);
        barrier();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            Mul(tmp, mat, query[j * D], 64, rows, {1, 1, 1, 16, 16, 0});
            Mul(tmp[64], mat[64], query[j * D + 64], 64, rows, {1, 1, 1, 16, 16, 0});
            barrier();
            Add(tmp, tmp, tmp[64], 64, rows, {1, 1, 1, 16, 16, 16});
            barrier();
            WholeReduceSum(score[j * CACHE + i], tmp, 64, rows, 1, 1, 16);
            barrier();
        }
    }
    asr_attention::Softmax(score, red, temp, n64);
    asr_attention::Softmax(score[CACHE], red, temp, n64);
    for (int i = 0; i < n; i += TILE) {
        const int rows = n - i > TILE ? TILE : n - i;
        WaitFlag<HardEvent::MTE2_V>(1);
        Cast(mat, raw, RoundMode::CAST_NONE, rows * D);
        if (i + TILE < n) {
            signal<HardEvent::V_MTE2>();
            kv.fetch(raw, kv.values, h, i + TILE, cached, Published ? nullptr : &v);
            SetFlag<HardEvent::MTE2_V>(1);
        } else if constexpr (!Published) {
            signal<HardEvent::MTE2_MTE3>();
            DataCopy(gm(kv.row(kv.values, h, pos)), raw[(rows - 1) * D], D);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            Brcb(red, score[j * CACHE + i], (rows + 7) / 8, {1, 8});
            barrier();
            Mul(tmp, mat, red, 64, rows, {1, 1, 0, 16, 16, 1});
            Mul(tmp[64], mat[64], red, 64, rows, {1, 1, 0, 16, 16, 1});
            barrier();
            asr_attention::FoldRows(tmp, rows);
            if (i == 0)
                DataCopy(accum[j * D], tmp, D);
            else
                Add(accum[j * D], accum[j * D], tmp, D);
            barrier();
        }
    }
    Cast(result, accum, RoundMode::CAST_RINT, 2 * D);
    signal<HardEvent::V_MTE3>();
    DataCopy(gm(out + 2 * h * D), result, 2 * D);
    PipeBarrier<PIPE_ALL>();
}
} // namespace paired_attention

} // namespace asr
