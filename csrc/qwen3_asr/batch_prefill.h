// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "conv.h"
#include "gemm.h"
#include "gemm_reuse.h"
#include "prefill_att.h"
#include "prefill_vec.h"

namespace asr {
namespace packed_prefill {
constexpr int M = 1024 * 1024;
constexpr int max_batch = 80;
constexpr int attention_stride = M + M / 2;
using BiasPtr = __gm__ float *;

__aicore__ inline void project(Ptr x, Ptr w, Ptr y, int m, int n, int k, int core, BiasPtr bias = nullptr) {
    if ASCEND_IS_AIC
        gemm_reuse(x, w, y, m, n, k, core, bias);
    SyncAll<false>();
}

// Staging between layers reuses the FFN area. Convolve complete utterances in
// groups of at most 40 chunks. Only their valid rows enter the flat GEMMs.
__aicore__ inline void convolutions(Ptr mel, __gm__ int *meta, Ptr aw, BiasPtr bias, Ptr tmp,
                                    const int *offsets, int batch, int core) {
    Ptr flat = tmp + 240 * M, conv = tmp + 390 * M, cols = tmp + 450 * M;
    for (int b = 0; b < batch;) {
        int end = b, chunks = 0;
        while (end < batch && chunks + meta[3 * max_batch + end] <= 40) {
            chunks += meta[3 * max_batch + end];
            ++end;
        }
        int first_chunk = meta[4 * max_batch + b];
        Ptr src = mel + first_chunk * 12800;
        Ptr weight = aw;
        for (int layer = 1; layer <= 3; ++layer) {
            int m = chunks * (layer == 1 ? 3200 : (layer == 2 ? 800 : 208));
            int k = layer == 1 ? 32 : 4320;
            if ASCEND_IS_AIV
                convolution_input(layer == 1 ? src : conv, cols, chunks, layer, core);
            SyncAll<false>();
            project(cols, weight, conv, m, 480, k, core, bias + (layer - 1) * 480);
            weight += 480 * k;
        }
        if ASCEND_IS_AIV {
            for (int i = b; i < end; ++i) {
                int chunk = meta[4 * max_batch + i] - first_chunk;
                flatten_conv(conv + chunk * (208 * 480), flat + offsets[i] * 7680,
                             offsets[i + 1] - offsets[i], core);
            }
        }
        SyncAll<false>();
        b = end;
    }
}

__aicore__ inline void assemble(Ptr embed, __gm__ int *ids, __gm__ int *meta, Ptr res, Ptr scale,
                                Ptr x, const int *p, int batch, int core, bool padded = false) {
    norm_scale<2048>(scale);
    for (int i = 0; i < batch; ++i) {
        int first = p[i], rows = p[i + 1] - first;
        int idBase = padded ? i * 256 : first;
        int begin = meta[max_batch + i], count = meta[2 * max_batch + i];
        auto audio = reinterpret_cast<Ptr>(reinterpret_cast<__gm__ int64_t *>(meta + 8 * max_batch)[i]);
        for (int r = core; r < rows; r += 40) {
            Ptr src = (r >= begin && r < begin + count) ? audio + (r - begin) * 2048
                                                        : embed + ids[idBase + r] * 2048;
            norm<2048, false, true, true, true>(src, res + (first + r) * 2048, scale,
                                                x + (first + r) * 2048);
            PipeBarrier<PIPE_ALL>();
        }
    }
}
} // namespace packed_prefill
} // namespace asr
