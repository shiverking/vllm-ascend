// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "vector_ops.h"

namespace asr {
// vLLM owns the pages. K and V have separate [block, token, 8, 128]
// buffers. The block table is in scheduler order, including after compaction.
struct PagedKV {
    Ptr keys;
    Ptr values;
    __gm__ int *blocks;
    int pageSize;

    __aicore__ inline Ptr row(Ptr base, int h, int token) const {
        int64_t slot = !blocks ? token : static_cast<int64_t>(blocks[token / pageSize]) * pageSize + token % pageSize;
        return base + (slot * 8 + h) * 128;
    }

    // Normalization emits up to 32 contiguous rows of one head.
    __aicore__ inline void write(LocalTensor<Elem16> src, Ptr base, int h, int first, int count) const {
        for (int i = 0; i < count; ) {
            int room = pageSize - (first + i) % pageSize;
            int take = count - i < room ? count - i : room;
            DataCopy(gm(row(base, h, first + i)), src[i * 128], DataCopyParams(take, 8, 0, 56));
            i += take;
        }
    }

    // Read only prior tokens. The current K is normalized in UB. V comes
    // directly from QKV and is published after the final attention tile.
    __aicore__ inline void fetch(LocalTensor<Elem16> dst, Ptr base, int h, int start, int pos,
                                GlobalTensor<Elem16> *now = nullptr) const {
        int count = pos - start < 128 ? pos - start : 128;
        for (int i = 0; i < count; ) {
            int room = pageSize - (start + i) % pageSize;
            int take = count - i < room ? count - i : room;
            DataCopy(dst[i * 128], gm(row(base, h, start + i)), DataCopyParams(take, 8, 56, 0));
            i += take;
        }
        if (now != nullptr && count < 128) DataCopy(dst[count * 128], *now, 128);
    }
};

struct PageTable {
    __gm__ int64_t *layers;
    __gm__ int *blocks;
    __gm__ int *order;
    int stride;
    int pageSize;

    // A draft block uses one temporary contiguous K/V pair per prompt.
    Ptr scratch = nullptr;

    __aicore__ inline PagedKV at(int layer, int packedRow) const {
        if (scratch) {
            Ptr k = scratch + packedRow * 256 * 2048;
            return {k, k + 256 * 1024, nullptr, 256};
        }
        return {reinterpret_cast<Ptr>(layers[2 * layer]), reinterpret_cast<Ptr>(layers[2 * layer + 1]),
                blocks + order[packedRow] * stride, pageSize};
    }
};
} // namespace asr
