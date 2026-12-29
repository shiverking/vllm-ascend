// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

// Each precision has a distinct operator and entry point. The two libraries
// can be resident in the same worker without sharing registration names.
#ifdef QWEN3_ASR_FP16
#define QWEN_ASR_DEVICE_STEP qwen3_asr_step_fp16
#define QWEN_ASR_LAUNCH run_qwen3_asr_fp16
#define QWEN_ASR_OP "qwen3_asr_step_fp16"
#else
#define QWEN_ASR_DEVICE_STEP qwen3_asr_step
#define QWEN_ASR_LAUNCH run_qwen3_asr
#define QWEN_ASR_OP "qwen3_asr_step"
#endif

// Shared by submit.cpp, the device entry point and worker/asr_mtp.py.
// The verification buffer must also fit a full batch of 15-token rollback
// candidates even though the neural drafter only proposes five tokens.
namespace asr_layout {
constexpr int requests = 80;
constexpr int rollback = 15;
constexpr int heads = 5;
constexpr int context = 256;
constexpr int verifyRows = requests * (rollback + 1);
constexpr int draftStride = 96;
constexpr int outputSize = verifyRows + heads * draftStride;
constexpr int starts = 8 + 3 * verifyRows;
constexpr int history = starts + ((requests + 1 + 7) & ~7);
constexpr int bases = history + 2 * requests;
constexpr int ids = bases + requests;
} // namespace asr_layout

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
    int rows;
    int pageSize;
    int stride;
};

extern "C" void QWEN_ASR_LAUNCH(void *stream, const Qwen3ASRLaunch &args);
