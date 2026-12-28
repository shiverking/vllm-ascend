// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "prefill_vec.h"

namespace asr {
// Convolution 1, 128x100x1 NHWC -> 64x50x32. Build the byte offsets
// only once per AIV. Column 100 in each staged row holds a real zero.
__aicore__ inline void im2col_first(Ptr x, Ptr y, int chunks, int core) {
    auto indices = ub<uint32_t>(0);
    auto src = ub<Elem16>(8192);
    auto tile = ub<Elem16>(9216);
    Duplicate(indices, uint32_t(200), 1600);
    signal<HardEvent::V_S>();
    for (int j = 0; j < 50; ++j) {
        for (int dy = 0; dy < 3; ++dy) {
            const int a = 32 * j + 3 * dy;
            const uint32_t base = (112 * dy + 2 * j) * 2;
            if (j) indices.SetValue(a, base - 2);
            indices.SetValue(a + 1, base);
            indices.SetValue(a + 2, base + 2);
        }
    }
    signal<HardEvent::S_V>();
    for (int row = core; row < chunks * 64; row += 40) {
        int top = (row % 64 == 0);
        if (top) {
            Duplicate(src.ReinterpretCast<uint16_t>(), uint16_t(0), 112);
            signal<HardEvent::V_MTE2>();
        }
        DataCopyExtParams cp{uint16_t(3 - top), 200, 0, 0, 0};
        DataCopyPadExtParams<Elem16> pad{true, 0, 12, Elem16(0)};
        DataCopyPad(src[top * 112], gm(x + (2 * row - 1 + top) * 100), cp, pad);
        signal<HardEvent::MTE2_V>();
        Gather(tile.ReinterpretCast<half>(), src.ReinterpretCast<half>(), indices, 0, 1600);
        signal<HardEvent::V_MTE3>();
        DataCopy(gm(y + row * 1600), tile, 1600);
        PipeBarrier<PIPE_ALL>();
    }
}

// Convolutions 2 and 3. Stage three consecutive NHWC rows with a column
// of zeroes on each side. Emit each left tap, then center+right as a pair.
template <int H, int W> __aicore__ inline void im2col_480(Ptr x, Ptr y, int chunks, int core) {
    constexpr int C = 480, BW = C / 16, OW = (W + 1) / 2, OH = H / 2;
    constexpr int step = (W + 2) * C;
    auto src = ub<Elem16>(0);
    Duplicate(src.ReinterpretCast<uint16_t>(), uint16_t(0), 3 * step);
    signal<HardEvent::V_MTE2>();
    int start = chunks * OH * core / 40;
    int end = chunks * OH * (core + 1) / 40;
    for (int row = start; row < end; ++row) {
        int top = (row % OH == 0);
        if (top && row > start) {
            Duplicate(src.ReinterpretCast<uint16_t>(), uint16_t(0), step);
            signal<HardEvent::V_MTE2>();
        }
        DataCopyParams load{uint16_t(3 - top), W * BW, 0, 2 * BW};
        DataCopy(src[top * step + C], gm(x + (2 * row - 1 + top) * W * C), load);
        signal<HardEvent::MTE2_MTE3>();
        auto out = gm(y + row * OW * 9 * C);
        DataCopyParams left{OW, BW, BW, 8 * BW};
        DataCopyParams pair{OW, 2 * BW, 0, 7 * BW};
        for (int dy = 0; dy < 3; ++dy) {
            DataCopy(out[3 * dy * C], src[dy * step], left);
            DataCopy(out[(3 * dy + 1) * C], src[dy * step + C], pair);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void im2col(Ptr x, Ptr y, int chunks, int layer, int core) {
    if (layer == 1)
        im2col_first(x, y, chunks, core);
    else if (layer == 2)
        im2col_480<64, 50>(x, y, chunks, core);
    else
        im2col_480<32, 25>(x, y, chunks, core);
}

// Distribute one input row into the matching 3x3/stride-2 windows.
// Adjacent windows share their horizontal edge tap. Two strided stores
// write the left tap and center/right pair without assembling another tile.
template <int OW> __aicore__ inline void taps(Ptr dst, LocalTensor<Elem16> row) {
    constexpr int BW = 480 / 16;
    DataCopy(gm(dst), row, DataCopyParams(OW, BW, BW, 8 * BW));
    DataCopy(gm(dst + 480), row[480], DataCopyParams(OW, 2 * BW, 0, 7 * BW));
}

// The input to this function is the raw 16-bit convolution output. Process
// each source row once. Odd rows contribute to two consecutive windows
// except at the bottom of a chunk. The destination slices are disjoint.
template <int H, int W> __aicore__ inline void activated_cols(Ptr x, Ptr y, int chunks, int core) {
    constexpr int C = 480, OW = (W + 1) / 2, WIDTH = W * C, STRIDE = OW * 9 * C;
    constexpr int TILE = 12000;
    auto row = ub<Elem16>(0);
    auto f = ub<float>(50176), tmp = ub<float>(50176 + TILE * 4);
    Duplicate(row.ReinterpretCast<uint16_t>(), uint16_t(0), (W + 2) * C);
    signal<HardEvent::V_MTE3>();
    for (int j = core; j < chunks; j += 40)
        taps<OW>(y + j * (H / 2) * STRIDE, row);
    PipeBarrier<PIPE_ALL>();
    for (int i = core; i < chunks * H; i += 40) {
        DataCopy(row[C], gm(x + i * WIDTH), WIDTH);
        signal<HardEvent::MTE2_V>();
        for (int j = 0; j < WIDTH; j += TILE) {
            gelu_values(row[C + j], f, tmp, TILE);
            barrier();
        }
        signal<HardEvent::V_MTE3>();
        auto dst = y + (i / 2) * STRIDE;
        if (i % 2) {
            taps<OW>(dst + 6 * C, row);
            if (i % H != H - 1) taps<OW>(dst + STRIDE, row);
        } else {
            taps<OW>(dst + 3 * C, row);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void convolution_input(Ptr x, Ptr y, int chunks, int layer, int core) {
    if (layer == 1)
        im2col_first(x, y, chunks, core);
    else if (layer == 2)
        activated_cols<64, 50>(x, y, chunks, core);
    else
        activated_cols<32, 25>(x, y, chunks, core);
}
} // namespace asr
