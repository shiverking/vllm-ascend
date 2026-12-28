// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "batch_prefill.h"
#include "decode_attention.h"

namespace asr {
namespace packed_prefill {
template <bool Text, bool PV>
__aicore__ inline void products(Ptr qkv, Ptr out, Ptr scratch, const int *offsets, int count, int core,
                                const PageTable &pages, int layer) {
    for (int job = core; job < count * 16; job += 20) {
        int i = job / 16, first = offsets[i], rows = offsets[i + 1] - first;
        Ptr scores = scratch + i * attention_stride;
        PagedKV kv{};
        if constexpr (Text) kv = pages.at(layer, i);
        prompt_attention::Product<Text, PV>(qkv + first * (Text ? 4096 : 3072), out + first * (Text ? 2048 : 1024),
                                            kv, scores + M, scores, rows, job % 16);
    }
}

// During a mixed step AICs compute prompt QK products while AIVs process
// continuations. Each request addresses its physical pages independently.
template <bool Text>
__aicore__ inline void attention(Ptr qkv, Ptr out, Ptr scratch, const int *offsets, int fresh, int core,
                                 const PageTable &pages = {}, int layer = 0, Ptr norms = nullptr,
                                 Ptr rope = nullptr, int decode = 0, __gm__ int *positions = nullptr,
                                 bool verify = false) {
    if constexpr (Text) {
        // Share the prompt normalization barrier with draft KV publication.
        if (fresh || (verify && decode)) {
            if ASCEND_IS_AIV {
                int lane = core;
                for (int i = 0; i < fresh; ++i) {
                    int first = offsets[i], rows = offsets[i + 1] - first;
                    prompt_attention::Normalize(qkv + first * 4096, pages.at(layer, i), norms, rope,
                                                scratch + i * attention_stride + M, rows, lane);
                    lane = (lane + 200 - 24 * ((rows + 31) / 32)) % 40;
                }
                if (verify && decode) {
                    for (int job = lane; job < decode * 8; job += 40) {
                        int row = offsets[fresh] + job / 8, i = fresh + job / 8, pos = positions[i];
                        paired_attention::publish(qkv + row * 4096, pages.at(layer, i), norms,
                                                  rope + pos * 256, pos, job % 8);
                    }
                }
            }
            SyncAll<false>();
        }
    }
    if ASCEND_IS_AIC
        products<Text, false>(qkv, out, scratch, offsets, fresh, core, pages, layer);
    if constexpr (Text) {
        if ASCEND_IS_AIV {
            if (decode) {
                PipeBarrier<PIPE_ALL>();
                for (int job = core; job < decode * 8; job += 40) {
                    int row = offsets[fresh] + job / 8, i = fresh + job / 8, pos = positions[i];
                    if (verify)
                        paired_attention::pair<true>(qkv + row * 4096, pages.at(layer, i), out + row * 2048,
                                                     norms, rope + pos * 256, pos, job % 8);
                    else
                        paired_attention::pair(qkv + row * 4096, pages.at(layer, i), out + row * 2048, norms,
                                               rope + pos * 256, pos, job % 8);
                }
            }
        }
    }
    SyncAll<false>();
    if (!fresh) return;
    if ASCEND_IS_AIV {
        int lane = core;
        for (int i = 0; i < fresh; ++i) {
            int rows = offsets[i + 1] - offsets[i];
            prompt_attention::Softmax<Text>(scratch + i * attention_stride, rows, lane);
            lane = (lane + 160 - 16 * ((rows + 31) / 32)) % 40;
        }
    }
    SyncAll<false>();
    if ASCEND_IS_AIC
        products<Text, true>(qkv, out, scratch, offsets, fresh, core, pages, layer);
    SyncAll<false>();
}
} // namespace packed_prefill
} // namespace asr
