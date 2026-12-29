// SPDX-License-Identifier: Apache-2.0
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include "launch.h"

namespace {
#ifdef QWEN3_ASR_FP16
constexpr auto kStorage = at::kHalf;
using StorageType = at::Half;
#else
constexpr auto kStorage = at::kBFloat16;
using StorageType = at::BFloat16;
#endif
void asr_step(at::TensorList weights, const at::Tensor &workspace, const std::optional<at::Tensor> &mel,
              const std::optional<at::Tensor> &audio, const at::Tensor &meta, const std::optional<at::Tensor> &prev,
              const at::Tensor &layers, const at::Tensor &out, int64_t fresh, int64_t batch,
              int64_t rows, int64_t pageSize, int64_t stride)
{
    const bool mtp = weights.size() == 12;
    TORCH_CHECK((weights.size() == 8 || mtp) && batch > 0 && batch <= asr_layout::requests &&
                fresh >= 0 && fresh <= batch);
    TORCH_CHECK(rows >= batch && rows <= batch + (mtp ? batch : batch - fresh) * asr_layout::rollback);
    const int64_t extra = mtp ? asr_layout::ids + batch * asr_layout::context : (rows > batch ? 3 * rows : 0);
    TORCH_CHECK(pageSize > 0 && pageSize % 16 == 0 && stride > 0 &&
                meta.numel() >= (fresh ? 800 : 640) + extra + batch * stride);
    TORCH_CHECK(meta.is_contiguous() && layers.is_contiguous() && out.is_contiguous());
    TORCH_CHECK(!extra || !prev);
    TORCH_CHECK(mel.has_value() == audio.has_value());
    TORCH_CHECK(layers.numel() == 56 && out.numel() >= ((rows + 7) & ~7));
    TORCH_CHECK(workspace.device().type() == c10::DeviceType::PrivateUse1 &&
                workspace.numel() >= 721 * 1024 * 1024 && workspace.scalar_type() == kStorage && workspace.is_contiguous());
    const auto device = workspace.device();
    TORCH_CHECK(meta.device() == device && layers.device() == device && out.device() == device);
    TORCH_CHECK(!mel || (mel->device() == device && audio->device() == device));
    TORCH_CHECK(!prev || (prev->device() == device && prev->is_contiguous()));
    if (mtp) {
        TORCH_CHECK(out.numel() >= asr_layout::outputSize);
        TORCH_CHECK(weights[8].numel() == asr_layout::heads * 56 * 1024 * 1024 &&
                    weights[9].numel() == asr_layout::heads * 10496);
        TORCH_CHECK(weights[11].numel() > 0 && weights[11].numel() <= 151936 &&
                    weights[11].numel() % 128 == 0 && weights[10].numel() == weights[11].numel() * 2048);
    }
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    Qwen3ASRLaunch args{};
    for (size_t i = 0; i < weights.size(); ++i) {
        TORCH_CHECK(weights[i].device() == device && weights[i].is_contiguous() &&
                    weights[i].scalar_type() == (i == 7 ? at::kFloat : (i == 11 ? at::kInt : kStorage)),
                    "Invalid ASR packed weight ", i, " for ", QWEN_ASR_OP);
        args.weights[i] = weights[i].data_ptr();
    }
    args.workspace = workspace.data_ptr();
    args.mel = mel ? mel->data_ptr<StorageType>() : nullptr;
    args.audio = audio ? audio->data_ptr<StorageType>() : nullptr;
    args.meta = meta.data_ptr<int32_t>();
    args.prev = prev ? prev->data_ptr<int32_t>() : nullptr;
    args.layers = layers.data_ptr<int64_t>();
    args.out = out.data_ptr<int32_t>();
    args.fresh = fresh;
    args.batch = batch;
    args.rows = rows;
    args.pageSize = pageSize;
    args.stride = stride;

    // Queue behind the input copies on the same stream. No host-side wait
    // for prior decoding steps or for the torch_npu task queue to drain.
#ifdef QWEN3_ASR_FP16
    constexpr auto op_name = "Qwen3ASRMegaKernelFP16";
#else
    constexpr auto op_name = "Qwen3ASRMegaKernel";
#endif
    at_npu::native::OpCommand::RunOpApi(op_name, [=]() -> int {
        QWEN_ASR_LAUNCH(stream, args);
        return 0;
    });
}
} // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops)
{
    ops.def(QWEN_ASR_OP "(Tensor[] weights, Tensor(a!) workspace, Tensor? mel, Tensor(b!)? audio, "
            "Tensor meta, Tensor? prev, Tensor layers, Tensor(c!) out, int fresh, int batch, int rows, int page_size, "
            "int stride) -> ()");
    ops.impl(QWEN_ASR_OP, c10::DispatchKey::PrivateUse1, &asr_step);
}
