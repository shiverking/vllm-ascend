#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend import utils
from vllm_ascend._310p.ops.mm_encoder_attention import AscendMMEncoderAttention310
from vllm_ascend.worker.encoder_acl_graph import use_audio_attention_mask
from vllm_ascend.worker.qwen3_audio_encoder_graph import build_audio_attention_mask


def test_register_customop_overrides_mm_encoder_attention_for_310p():
    original_registered = utils._ASCEND_CUSTOMOP_IS_REIGISTERED
    try:
        utils._ASCEND_CUSTOMOP_IS_REIGISTERED = False
        with (
            mock.patch("vllm.model_executor.custom_op.CustomOp.register_oot"),
            mock.patch("vllm_ascend.utils.is_310p", return_value=True),
        ):
            utils.register_ascend_customop()

        assert utils.REGISTERED_ASCEND_OPS["MMEncoderAttention"] is AscendMMEncoderAttention310
    finally:
        utils._ASCEND_CUSTOMOP_IS_REIGISTERED = original_registered


def test_mm_encoder_attention_310_forward_oot_with_padding():
    layer = AscendMMEncoderAttention310.__new__(AscendMMEncoderAttention310)
    layer.num_heads = 4
    layer.num_kv_heads = 2
    layer.head_size = 80
    layer.enable_pad = True
    layer.scale_value = layer.head_size**-0.5
    layer.support_approximate_calculation = False

    bsz, q_len, kv_len = 2, 3, 3
    query = torch.randn(bsz, q_len, layer.num_heads, layer.head_size)
    key = torch.randn(bsz, kv_len, layer.num_kv_heads, layer.head_size)
    value = torch.randn(bsz, kv_len, layer.num_kv_heads, layer.head_size)

    capture = {}

    def fake_flash_attention_unpad(*, query, key, value, seq_len, scale_value, num_heads, num_kv_heads, out):
        capture["query_shape"] = query.shape
        capture["key_shape"] = key.shape
        capture["value_shape"] = value.shape
        capture["seq_len"] = seq_len
        capture["scale_value"] = scale_value
        capture["num_heads"] = num_heads
        capture["num_kv_heads"] = num_kv_heads
        out.copy_(query + 1.0)

    with mock.patch(
        "vllm_ascend._310p.ops.mm_encoder_attention.torch_npu._npu_flash_attention_unpad",
        side_effect=fake_flash_attention_unpad,
        create=True,
    ):
        out = layer.forward_oot(query, key, value)

    assert capture["query_shape"] == (bsz * q_len, layer.num_heads, 128)
    assert capture["key_shape"] == (bsz * kv_len, layer.num_heads, 128)
    assert capture["value_shape"] == (bsz * kv_len, layer.num_heads, 128)
    assert capture["seq_len"].device.type == "cpu"
    torch.testing.assert_close(capture["seq_len"], torch.tensor([q_len, q_len], dtype=torch.int32))
    assert capture["num_heads"] == layer.num_heads
    assert capture["num_kv_heads"] == layer.num_kv_heads

    assert out.shape == query.shape
    torch.testing.assert_close(out, query + 1.0)


def test_mm_encoder_attention_310_graph_padding_isolates_sequences():
    layer = AscendMMEncoderAttention310.__new__(AscendMMEncoderAttention310)
    layer.num_heads = layer.num_kv_heads = 2
    layer.head_size = 80
    layer.enable_pad = True
    layer.scale_value = layer.head_size**-0.5

    q, k, v = (torch.randn(1, 26, 2, 80) for _ in range(3))
    mask = build_audio_attention_mask((12, 13), 26)

    def prompt_attention(query, key, value, *, atten_mask, scale_value, **kwargs):
        assert query.shape == (1, 2, 128, 128)
        assert atten_mask is mask
        return F.scaled_dot_product_attention(query, key, value, attn_mask=~atten_mask, scale=scale_value)

    with (
        use_audio_attention_mask(mask),
        mock.patch.object(layer, "_forward_unpad_attention", side_effect=AssertionError("host-length path")),
        mock.patch(
            "vllm_ascend.worker.encoder_acl_graph.torch_npu.npu_prompt_flash_attention", prompt_attention, create=True
        ),
    ):
        result = layer.forward_oot(q, k, v)

    for start, end in [(0, 12), (12, 25)]:
        expected = F.scaled_dot_product_attention(
            *(tensor[:, start:end].transpose(1, 2) for tensor in (q, k, v)), scale=layer.scale_value
        )
        torch.testing.assert_close(result[:, start:end], expected.transpose(1, 2))


@pytest.mark.parametrize("use_v2", [False, True])
def test_mm_encoder_attention_310_eager_cpu_sequence_lengths(use_v2):
    layer = AscendMMEncoderAttention310.__new__(AscendMMEncoderAttention310)
    layer.num_heads = layer.num_kv_heads = 2
    layer.head_size = 64
    layer.enable_pad = False
    layer.scale_value = layer.head_size**-0.5
    layer.support_approximate_calculation = use_v2

    q = torch.randn(1, 5, 2, 64)
    sequence_lengths = torch.tensor([2, 3], dtype=torch.int32)
    cu_seqlens = torch.tensor([0, 2, 5], dtype=torch.int32)
    op = "_npu_flash_attention_unpad_v2" if use_v2 else "_npu_flash_attention_unpad"

    def unpad(*, query, seq_len, out, **kwargs):
        torch.testing.assert_close(seq_len, sequence_lengths)
        assert kwargs.get("kernel_type") == (2 if use_v2 else None)
        out.copy_(query)

    with mock.patch(f"vllm_ascend._310p.ops.mm_encoder_attention.torch_npu.{op}", unpad, create=True):
        with mock.patch("torch.diff", side_effect=AssertionError("recomputed sequence lengths")):
            torch.testing.assert_close(layer.forward_oot(q, q, q, cu_seqlens, sequence_lengths=sequence_lengths), q)
        torch.testing.assert_close(layer.forward_oot(q, q, q, cu_seqlens), q)
