// SPDX-License-Identifier: Apache-2.0
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include "launch.h"

namespace {
void asr_step(at::TensorList weights, const at::Tensor &workspace, const std::optional<at::Tensor> &mel,
              const std::optional<at::Tensor> &audio, const at::Tensor &meta, const std::optional<at::Tensor> &prev,
              const at::Tensor &layers, const at::Tensor &out, int64_t fresh, int64_t batch,
              int64_t pageSize, int64_t stride)
{
    TORCH_CHECK((weights.size() == 8 || weights.size() == 12) && batch > 0 && batch <= 80 && fresh >= 0 && fresh <= batch);
    TORCH_CHECK(pageSize > 0 && pageSize % 16 == 0 && stride > 0 && meta.numel() >= (fresh ? 800 : 640) + batch * stride);
    TORCH_CHECK(mel.has_value() == audio.has_value());
    TORCH_CHECK(layers.numel() == 56 && out.numel() >= ((batch + 7) & ~7));
    TORCH_CHECK(workspace.device().type() == c10::DeviceType::PrivateUse1 &&
                workspace.numel() >= 721 * 1024 * 1024 && workspace.scalar_type() == at::kBFloat16);
    const auto device = workspace.device();
    TORCH_CHECK(meta.device() == device && layers.device() == device && out.device() == device);
    TORCH_CHECK(!mel || (mel->device() == device && audio->device() == device));
    TORCH_CHECK(!prev || (prev->device() == device && prev->is_contiguous()));
    if (weights.size() == 12) {
        TORCH_CHECK(!prev && out.numel() >= 960 &&
                    meta.numel() >= (fresh ? 800 : 640) + 1776 + batch * (256 + stride));
        TORCH_CHECK(weights[8].numel() == 5 * 56 * 1024 * 1024 && weights[9].numel() == 5 * 10496);
        TORCH_CHECK(weights[11].numel() > 0 && weights[11].numel() <= 151936 &&
                    weights[11].numel() % 128 == 0 && weights[10].numel() == weights[11].numel() * 2048);
        for (int j = 8; j < 12; ++j)
            TORCH_CHECK(weights[j].is_contiguous() &&
                        weights[j].scalar_type() == (j == 11 ? at::kInt : at::kBFloat16));
    }
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    Qwen3ASRLaunch args{};
    for (size_t i = 0; i < weights.size(); ++i) {
        TORCH_CHECK(weights[i].device() == device);
        args.weights[i] = weights[i].data_ptr();
    }
    args.workspace = workspace.data_ptr();
    args.mel = mel ? mel->data_ptr<at::BFloat16>() : nullptr;
    args.audio = audio ? audio->data_ptr<at::BFloat16>() : nullptr;
    args.meta = meta.data_ptr<int32_t>();
    args.prev = prev ? prev->data_ptr<int32_t>() : nullptr;
    args.layers = layers.data_ptr<int64_t>();
    args.out = out.data_ptr<int32_t>();
    args.fresh = fresh;
    args.batch = batch;
    args.pageSize = pageSize;
    args.stride = stride;

    // Queue behind the input copies on the same stream. No host-side wait
    // for prior decoding steps or for the torch_npu task queue to drain.
    at_npu::native::OpCommand::RunOpApi("Qwen3ASRMegaKernel", [=]() -> int {
        run_qwen3_asr(stream, args);
        return 0;
    });
}
} // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops)
{
    ops.def("qwen3_asr_step(Tensor[] weights, Tensor(a!) workspace, Tensor? mel, Tensor(b!)? audio, "
            "Tensor meta, Tensor? prev, Tensor layers, Tensor(c!) out, int fresh, int batch, int page_size, "
            "int stride) -> ()");
    ops.impl("qwen3_asr_step", c10::DispatchKey::PrivateUse1, &asr_step);
}
