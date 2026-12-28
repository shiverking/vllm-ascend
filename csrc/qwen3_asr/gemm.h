// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "vector_ops.h"

namespace asr {
// 16-bit [M,K] x packed 16-bit [N,K]^T + optional FP32 [N] -> 16-bit [M,N].
// Call on the 20 AICs, synchronizing outside this function. No M padding
// needed in GM, including on the last output tile. K and N are multiples of 32.
__aicore__ inline void gemm(Ptr x, Ptr w, Ptr y, int m, int n, int k, int core,
                            __gm__ float *bias = nullptr) {
    // Double-buffer L1 (A, B and FP32 bias), L0A/B, C2 and L0C independently.
    // ND -> NZ at GM -> L1 keeps X row-major for the vector-side operations.
    constexpr int BM = 128, BK = 128, LK = 384;
    constexpr int A = BM * LK, B = 128 * LK, T = 128 * 128;
    const int bn = n % 128 == 0 ? 128 : (n == 480 ? 96 : 32);
    const int nt = n / bn;
    const int mt = (m + BM - 1) / BM;
    const int bm = ((m + 16 * mt - 1) / (16 * mt)) * 16;
    LocalTensor<Elem16> a1(TPosition::A1, 0, 2 * A), b1(TPosition::B1, 4 * A, 2 * B);
    LocalTensor<float> c1(TPosition::C1, 4 * (A + B), 256);
    LocalTensor<float> bt(TPosition::C2, 0, 256);
    LocalTensor<Elem16> a2(TPosition::A2, 0, 2 * T), b2(TPosition::B2, 0, 2 * T);
    LocalTensor<float> co(TPosition::CO1, 0, 2 * T);
    auto X = gm(x), W = gm(w), Y = gm(y);
    // TPipe on dav-2201 reserves M_MTE1 events 0, 1 and 2. Use 4 and 5.
    for (int s = 0; s < 2; s++) {
        SetFlag<HardEvent::MTE1_MTE2>(s);
        SetFlag<HardEvent::M_MTE1>(4 + s);
        SetFlag<HardEvent::FIX_M>(s);
    }
    int p = 0, q = 0, r = 0;
    for (int id = core; id < mt * nt; id += 20) {
        const int i = (id / nt) * bm, j = (id % nt) * bn;
        const int mr = (m - i < bm ? m - i : bm), ma = (mr + 15) & ~15;
        // Compute padded rows (also prevents the m=1 GEMV special case).
        // Only the original mr rows are written by Fixpipe.
        auto acc = co[r * T];
        WaitFlag<HardEvent::FIX_M>(r);
        for (int l = 0; l < k; l += LK) {
            const int kl = (k - l < LK ? k - l : LK);
            auto a = a1[p * A], b = b1[p * B];
            WaitFlag<HardEvent::MTE1_MTE2>(p);
            if (l == 0 && bias) DataCopy(c1[p * 128], gm(bias + j), bn);
            DataCopy(a, X[i * k + l], Nd2NzParams(1, mr, kl, 0, k, ma, 1, 0));
            DataCopy(b, W[j * k + bn * l], bn * kl);
            SetFlag<HardEvent::MTE2_MTE1>(p);
            WaitFlag<HardEvent::MTE2_MTE1>(p);
            for (int d = 0; d < kl; d += BK) {
                const int dk = (kl - d < BK ? kl - d : BK);
                const bool first = (d + l == 0);
                WaitFlag<HardEvent::M_MTE1>(4 + q);
                if (first && bias) DataCopy(bt[q * 128], c1[p * 128], DataCopyParams(1, bn / 16, 0, 0));
                auto aa = a2[q * T], bb = b2[q * T];
                for (int mi = 0; mi < ma; mi += 16)
                    LoadData(aa[mi * dk], a[d * ma + mi * 16],
                             LoadData2DParams(0, dk / 16, ma / 16, 0, 0, false, 0));
                LoadData(bb, b[d * bn], LoadData2DParams(0, bn * dk / 256, 1, 0, 0, false, 0));
                SetFlag<HardEvent::MTE1_M>(q);
                WaitFlag<HardEvent::MTE1_M>(q);
                if (first && bias)
                    Mmad(acc, aa, bb, bt[q * 128], MmadParams(ma, bn, dk, 0, true, false));
                else
                    Mmad(acc, aa, bb, MmadParams(ma, bn, dk, 0, false, first));
                SetFlag<HardEvent::M_MTE1>(4 + q);
                q ^= 1;
            }
            SetFlag<HardEvent::MTE1_MTE2>(p);
            p ^= 1;
        }
        signal<HardEvent::M_FIX>();
        FixpipeParamsV220 f(bn, mr, ma, n, false);
        f.quantPre = kOutputMode;
        Fixpipe<Elem16, float, CFG_ROW_MAJOR>(Y[i * n + j], acc, f);
        SetFlag<HardEvent::FIX_M>(r);
        r ^= 1;
    }
    for (int s = 0; s < 2; s++) {
        WaitFlag<HardEvent::MTE1_MTE2>(s);
        WaitFlag<HardEvent::M_MTE1>(4 + s);
        WaitFlag<HardEvent::FIX_M>(s);
    }
    PipeBarrier<PIPE_ALL>();
}
} // namespace asr
