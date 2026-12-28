// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "gemm.h"

namespace asr {
// Same API and weight layout as gemm(). Up to 128 activation rows feed
// two adjacent projections of 128 columns (96 in the convolutions). Each activation crosses GM -> L1
// and L1 -> L0A only once for the pair. Both complete FP32 accumulations
// fit in the 128 KiB L0C. Smaller products use the single-panel schedule.
template <int BN>
__aicore__ inline void panels(Ptr x, Ptr w, Ptr y, int m, int n, int k, int core,
                              __gm__ float *bias = nullptr) {

    constexpr int BM = 128, BK = 128, LK = 256;
    constexpr int A = BM * LK, B = BN * LK, T = BM * BK;
    constexpr int pair = 2 * BN;
    const int nt = (n + pair - 1) / pair, mt = (m + BM - 1) / BM;
    const int bm = ((m + 16 * mt - 1) / (16 * mt)) * 16;
    // Ping-pong L1 holds two sets of at most 64 KiB A, 128 KiB B and 1 KiB bias.
    LocalTensor<Elem16> a1(TPosition::A1, 0, 2 * A), b1(TPosition::B1, 4 * A, 4 * B);
    LocalTensor<float> c1(TPosition::C1, 4 * (A + 2 * B), 2 * pair);
    LocalTensor<float> bt(TPosition::C2, 0, pair);
    LocalTensor<Elem16> a2(TPosition::A2, 0, 2 * T), b2(TPosition::B2, 0, 2 * T);
    LocalTensor<float> co(TPosition::CO1, 0, 2 * T);
    auto X = gm(x), W = gm(w), Y = gm(y);
    // M_MTE1 events 0..2 belong to TPipe. 4/5 protect B and bias by
    // column panel, 6/7 protect A by K panel until its second consumer.
    for (int s = 0; s < 2; ++s) {
        SetFlag<HardEvent::MTE1_MTE2>(s);
        SetFlag<HardEvent::M_MTE1>(4 + s);
        SetFlag<HardEvent::M_MTE1>(6 + s);
        SetFlag<HardEvent::FIX_M>(s);
    }
    int p = 0, q = 0;
    for (int id = core; id < mt * nt; id += 20) {
        int i = (id / nt) * bm, j = (id % nt) * pair;
        // Convolutions have five 96-column tiles, leaving one final single tile.
        const bool paired = (j + BN < n);
        int mr = (m - i < bm ? m - i : bm), ma = (mr + 15) & ~15;
        for (int l = 0; l < k; l += LK) {
            int kl = (k - l < LK ? k - l : LK);
            auto a = a1[p * A], b = b1[p * 2 * B];
            WaitFlag<HardEvent::MTE1_MTE2>(p);
            if (l == 0 && bias) DataCopy(c1[p * pair], gm(bias + j), paired ? pair : BN);
            DataCopy(a, X[i * k + l], Nd2NzParams(1, mr, kl, 0, k, ma, 1, 0));
            DataCopy(b, W[j * k + BN * l], BN * kl);
            if (paired) DataCopy(b[B], W[(j + BN) * k + BN * l], BN * kl);
            SetFlag<HardEvent::MTE2_MTE1>(p);
            WaitFlag<HardEvent::MTE2_MTE1>(p);
            for (int d = 0; d < kl; d += BK) {
                int dk = (kl - d < BK ? kl - d : BK);
                bool first = (l + d == 0);
                bool last = (l + d + dk == k);
                WaitFlag<HardEvent::M_MTE1>(6 + q);
                auto aa = a2[q * T];
                for (int mi = 0; mi < ma; mi += 16) {
                    LoadData(aa[mi * dk], a[d * ma + mi * 16],
                             LoadData2DParams(0, dk / 16, ma / 16, 0, 0, false, 0));
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    if (h == 1 && !paired) continue;
                    WaitFlag<HardEvent::M_MTE1>(4 + h);
                    auto bb = b2[h * T];
                    if (first && bias)
                        DataCopy(bt[h * BN], c1[p * pair + h * BN], DataCopyParams(1, BN / 16, 0, 0));
                    LoadData(bb, b[h * B + d * BN], LoadData2DParams(0, BN * dk / 256, 1, 0, 0, false, 0));
                    SetFlag<HardEvent::MTE1_M>(h);
                    WaitFlag<HardEvent::MTE1_M>(h);
                    if (first) WaitFlag<HardEvent::FIX_M>(h);
                    if (first && bias)
                        Mmad(co[h * T], aa, bb, bt[h * BN], MmadParams(ma, BN, dk, 0, true, false));
                    else
                        Mmad(co[h * T], aa, bb, MmadParams(ma, BN, dk, 0, false, first));
                    SetFlag<HardEvent::M_MTE1>(4 + h);
                    if (last) SetFlag<HardEvent::M_FIX>(h);
                }
                SetFlag<HardEvent::M_MTE1>(6 + q);
                q ^= 1;
            }
            SetFlag<HardEvent::MTE1_MTE2>(p);
            p ^= 1;
        }
        FixpipeParamsV220 f(BN, mr, ma, n, false);
        f.quantPre = kOutputMode;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (h == 1 && !paired) continue;
            WaitFlag<HardEvent::M_FIX>(h);
            Fixpipe<Elem16, float, CFG_ROW_MAJOR>(Y[i * n + j + h * BN], co[h * T], f);
            SetFlag<HardEvent::FIX_M>(h);
        }
    }
    for (int s = 0; s < 2; ++s) {
        WaitFlag<HardEvent::MTE1_MTE2>(s);
        WaitFlag<HardEvent::M_MTE1>(4 + s);
        WaitFlag<HardEvent::M_MTE1>(6 + s);
        WaitFlag<HardEvent::FIX_M>(s);
    }
    PipeBarrier<PIPE_ALL>();
}
__aicore__ inline void gemm_reuse(Ptr x, Ptr w, Ptr y, int m, int n, int k, int core,
                                  __gm__ float *bias = nullptr) {
    if (n == 480)
        panels<96>(x, w, y, m, n, k, core, bias);
    else if (m < 256 || n % 256)
        gemm(x, w, y, m, n, k, core, bias);
    else
        panels<128>(x, w, y, m, n, k, core, bias);
}
} // namespace asr
