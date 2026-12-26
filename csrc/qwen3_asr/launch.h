// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

// Copied into the torch_npu task queue. All storage is on the current NPU
// stream, including the per-layer K/V pointer table and the previous sample.
struct Qwen3ASRLaunch {
    void *weights[12];
    void *workspace;
    void *mel;
    void *audio;
    int32_t *meta;
    int32_t *prev;
    int64_t *layers;
    int32_t *out;
    int fresh;
    int batch;
    int pageSize;
    int stride;
};

extern "C" void run_qwen3_asr(void *stream, const Qwen3ASRLaunch &args);
