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

// Copied into the torch_npu task queue. All storage is on the current NPU
// stream, including the per-layer K/V pointer table and the previous sample.
struct Qwen3ASRLaunch {
    void *weights[8];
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
