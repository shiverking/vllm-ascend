# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.models.config import HybridAttentionMambaModelConfig
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import EncoderOnlyAttentionSpec, FullAttentionSpec, MambaSpec

from vllm_ascend.ops import gdn, leapquant_native
from vllm_ascend.ops.leapquant_config import LeapQuantConfig
from vllm_ascend.patch.platform import patch_mamba_config

HEAD_LAYOUTS = (
    (1, 32, 512, (16, 32), 2_146_304),
    (2, 32, 512, (8, 16), 1_073_152),
    (4, 32, 512, (4, 8), 536_576),
    (8, 32, 256, (2, 4), 268_288),
    (1, 48, 768, (16, 48), 3_207_168),
    (2, 48, 768, (8, 24), 1_603_584),
    (4, 48, 768, (4, 12), 801_792),
    (8, 48, 384, (2, 6), 400_896),
)


@pytest.fixture
def library_path(tmp_path):
    path = tmp_path / "libleapquant_native.so"
    path.touch()
    return path


def make_config(library_path, tp_size, value_heads, block_size=None, *, model_type=None):
    hf_config = SimpleNamespace()
    if model_type is not None:
        hf_config.model_type = model_type
    return SimpleNamespace(
        additional_config={"leapquant_config": {"enabled": True, "library": str(library_path)}},
        model_config=SimpleNamespace(
            hf_config=hf_config,
            hf_text_config=SimpleNamespace(
                linear_num_key_heads=16,
                linear_num_value_heads=value_heads,
                linear_key_head_dim=128,
                linear_value_head_dim=128,
            ),
            is_hybrid=True,
            supports_mamba_prefix_caching=True,
            use_mla=False,
            architecture="FixtureHybridGDN",
            get_head_size=lambda: 256,
            get_num_kv_heads=lambda parallel: max(1, 4 // parallel.tensor_parallel_size),
            max_model_len=4096,
            dtype=torch.bfloat16,
            quantization=None,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
        cache_config=SimpleNamespace(
            cache_dtype="auto",
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="float32",
            block_size=block_size,
            user_specified_block_size=block_size is not None,
            enable_prefix_caching=True,
            mamba_cache_mode="align",
            mamba_block_size=None,
            mamba_page_size_padded=None,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False, enable_chunked_prefill=True),
        speculative_config=None,
        kv_transfer_config=None,
    )


@pytest.mark.parametrize(
    ("tp_size", "value_heads", "local_heads"),
    [(tp, v, heads) for tp, v, _, heads, _ in HEAD_LAYOUTS],
)
@pytest.mark.parametrize("model_type", [None, "arbitrary_gdn"])
def test_leapquant_config_resolves_rank_local_heads(library_path, tp_size, value_heads, local_heads, model_type):
    options = LeapQuantConfig.from_vllm_config(make_config(library_path, tp_size, value_heads, model_type=model_type))

    assert options.enabled
    assert (options.key_heads, options.value_heads) == local_heads


def test_leapquant_config_accepts_other_gdn_heads(library_path):
    config = make_config(library_path, 2, 24, model_type="arbitrary_gdn")
    config.model_config.hf_text_config.linear_num_key_heads = 12

    options = LeapQuantConfig.from_vllm_config(config)

    assert (options.key_heads, options.value_heads) == (6, 12)


@pytest.mark.parametrize(
    ("tp_size", "hf_overrides", "error"),
    [
        (4, {"linear_key_head_dim": 64}, "head dimensions"),
        (4, {"linear_value_head_dim": 256}, "head dimensions"),
        (2, {"linear_key_head_dim": None}, "head dimensions"),
        (0, {}, "positive integer"),
        (2, {"linear_num_key_heads": True}, "positive integer"),
        (2, {"linear_num_value_heads": 0}, "positive integer"),
        (3, {}, "divisible by tensor parallel size"),
        (8, {"linear_num_value_heads": 42}, "divisible by tensor parallel size"),
        (4, {"linear_num_value_heads": 40}, "integral GDN value-to-key"),
    ],
)
def test_leapquant_config_rejects_unsupported_layout(library_path, tp_size, hf_overrides, error):
    config = make_config(library_path, tp_size, 48)
    for key, value in hf_overrides.items():
        setattr(config.model_config.hf_text_config, key, value)
    with pytest.raises(ValueError, match=error):
        LeapQuantConfig.from_vllm_config(config)


@pytest.fixture
def native_library(monkeypatch):
    library = Mock()
    library.leapquant_packet_bytes.return_value = leapquant_native.PACKET_BYTES
    library.leapquant_format_tag.return_value = leapquant_native.FORMAT_TAG
    library.leapquant_supports_head_layout.return_value = 1
    monkeypatch.setattr(leapquant_native.ctypes, "CDLL", Mock(return_value=library))
    return library


@pytest.mark.parametrize(
    ("heads", "single_batch_cores"),
    [((16, 32), 32), ((16, 48), 40), ((8, 24), 24), ((4, 12), 12), ((2, 6), 6)],
)
def test_native_checks_every_layout_and_limits_cores(library_path, native_library, heads, single_batch_cores):
    op = leapquant_native.NativeLeapQuant(str(library_path), key_heads=heads[0], value_heads=heads[1])

    native_library.leapquant_supports_head_layout.assert_called_once_with(*heads)
    assert op._launch_cores(1) == single_batch_cores
    assert op._launch_cores(8) == 40


def test_native_rejects_explicitly_unsupported_aligned_layout(library_path, native_library):
    native_library.leapquant_supports_head_layout.return_value = 0
    with pytest.raises(ValueError, match="does not support local head layout"):
        leapquant_native.NativeLeapQuant(str(library_path), key_heads=16, value_heads=48)


@pytest.mark.parametrize(
    ("heads", "error"),
    [
        ((0, 8), "positive uint32"),
        ((4, True), "positive uint32"),
        ((1, 2**32), "positive uint32"),
        ((4, 10), "integral ratio"),
    ],
)
def test_native_rejects_invalid_layout_before_loading(library_path, native_library, heads, error):
    with pytest.raises(ValueError, match=error):
        leapquant_native.NativeLeapQuant(str(library_path), key_heads=heads[0], value_heads=heads[1])
    leapquant_native.ctypes.CDLL.assert_not_called()


def test_native_legacy_library_requires_aligned_value_heads(library_path, native_library):
    del native_library.leapquant_supports_head_layout

    legacy = leapquant_native.NativeLeapQuant(str(library_path))
    assert (legacy.key_heads, legacy.value_heads) == (16, 32)
    for nk, nv in ((8, 24), (4, 12), (2, 6)):
        with pytest.raises(ValueError, match="obsolete for unaligned value heads"):
            leapquant_native.NativeLeapQuant(str(library_path), key_heads=nk, value_heads=nv)


@pytest.fixture
def hybrid_shape_model(monkeypatch):
    def gdn_shapes(config):
        tp = config.parallel_config.tensor_parallel_size
        hf = config.model_config.hf_text_config
        key = hf.linear_num_key_heads // tp
        value = hf.linear_num_value_heads // tp
        return (3, (2 * key + value) * 128), (value, 128, 128)

    model_cls = SimpleNamespace(
        get_mamba_state_shape_from_config=Mock(side_effect=gdn_shapes),
        get_mamba_state_dtype_from_config=Mock(return_value=(torch.bfloat16, torch.float32)),
    )
    monkeypatch.setattr(patch_mamba_config.ModelRegistry, "resolve_model_cls", Mock(return_value=(model_cls, "GDN")))
    return model_cls


@pytest.mark.parametrize(
    ("tp_size", "value_heads", "block_size", "padded_bytes"),
    [(tp, v, block, size) for tp, v, block, _, size in HEAD_LAYOUTS],
)
def test_hybrid_kv_geometry_uses_exact_packet_stride(
    library_path, hybrid_shape_model, tp_size, value_heads, block_size, padded_bytes
):
    config = make_config(library_path, tp_size, value_heads)
    HybridAttentionMambaModelConfig.verify_and_update_config(config)

    assert config.cache_config.block_size == block_size
    assert config.cache_config.mamba_block_size == block_size
    assert config.cache_config.mamba_page_size_padded == padded_bytes


@pytest.mark.parametrize("block_size", [512, 800, 1536])
def test_hybrid_kv_geometry_rejects_different_explicit_block_size(library_path, hybrid_shape_model, block_size):
    config = make_config(library_path, 4, 48, block_size)
    with pytest.raises(ValueError, match="requires --block-size 768"):
        HybridAttentionMambaModelConfig.verify_and_update_config(config)


def test_hybrid_kv_geometry_aligns_prefix_cache_by_default(library_path, hybrid_shape_model):
    config = make_config(library_path, 2, 48)
    config.cache_config.mamba_cache_mode = "none"

    HybridAttentionMambaModelConfig.verify_and_update_config(config)

    assert config.cache_config.mamba_cache_mode == "align"
    assert config.cache_config.mamba_block_size == config.cache_config.block_size == 768


def test_hybrid_kv_geometry_rejects_explicit_all_prefix_mode(library_path, hybrid_shape_model):
    config = make_config(library_path, 2, 48)
    config.cache_config.mamba_cache_mode = "all"

    with pytest.raises(ValueError, match="requires --mamba-cache-mode align"):
        HybridAttentionMambaModelConfig.verify_and_update_config(config)


def test_hybrid_kv_geometry_rejects_different_explicit_mamba_block_size(library_path, hybrid_shape_model):
    config = make_config(library_path, 8, 48)
    config.cache_config.user_specified_mamba_block_size = True
    config.cache_config.mamba_block_size = 768

    with pytest.raises(ValueError, match="requires --mamba-block-size 384"):
        HybridAttentionMambaModelConfig.verify_and_update_config(config)


def test_hybrid_kv_geometry_rejects_unaligned_head_geometry(library_path, hybrid_shape_model):
    config = make_config(library_path, 8, 48)
    config.model_config.get_head_size = lambda: 320

    with pytest.raises(ValueError, match="cannot align"):
        HybridAttentionMambaModelConfig.verify_and_update_config(config)


def test_hybrid_kv_geometry_rejects_non_gdn_cache(library_path, hybrid_shape_model):
    config = make_config(library_path, 8, 48)
    hybrid_shape_model.get_mamba_state_shape_from_config.return_value = ((3, 1280), (6, 128, 64))
    hybrid_shape_model.get_mamba_state_shape_from_config.side_effect = None

    with pytest.raises(ValueError, match="GDN convolution cache"):
        HybridAttentionMambaModelConfig.verify_and_update_config(config)


def make_layer(config):
    hf = config.model_config.hf_text_config
    layer = SimpleNamespace(
        prefix="test_gdn",
        model_config=config.model_config,
        cache_config=config.cache_config,
        num_k_heads=hf.linear_num_key_heads,
        num_v_heads=hf.linear_num_value_heads,
        tp_size=config.parallel_config.tensor_parallel_size,
        head_k_dim=hf.linear_key_head_dim,
        head_v_dim=hf.linear_value_head_dim,
        conv_kernel_size=4,
        num_spec=0,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    gdn_class = gdn.AscendGatedDeltaNetAttention
    layer.get_state_shape = partial(gdn_class.get_state_shape, layer)
    layer.get_state_dtype = partial(gdn_class.get_state_dtype, layer)
    return layer


@pytest.mark.parametrize(("tp_size", "block_size", "local_value_heads"), [(2, 768, 24), (8, 384, 6)])
def test_layer_creates_compressed_cache_spec(
    library_path, native_library, hybrid_shape_model, tp_size, block_size, local_value_heads
):
    config = make_config(library_path, tp_size, 48, block_size)
    HybridAttentionMambaModelConfig.verify_and_update_config(config)

    spec = gdn.AscendGatedDeltaNetAttention.get_kv_cache_spec(make_layer(config), config)

    assert spec.block_size == block_size
    assert spec.shapes[-1] == (local_value_heads, leapquant_native.SERVING_PACKET_BYTES)
    assert spec.dtypes[-1] == torch.uint8
    assert spec.page_size_bytes == config.cache_config.mamba_page_size_padded


def test_layer_rejects_mismatched_head_geometry(library_path):
    config = make_config(library_path, 8, 48)
    layer = make_layer(config)
    layer.num_v_heads = 32

    with pytest.raises(ValueError, match="head layout does not match"):
        gdn.AscendGatedDeltaNetAttention.get_kv_cache_spec(layer, config)


@pytest.fixture
def runtime_specs():
    recurrent = MambaSpec(
        block_size=384,
        shapes=((3, 1280), (6, leapquant_native.SERVING_PACKET_BYTES)),
        dtypes=(torch.bfloat16, torch.uint8),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    attention = FullAttentionSpec(block_size=384, num_kv_heads=1, head_size=256, dtype=torch.bfloat16)
    return {"layer.attn": attention, "layer.gdn": recurrent}


def test_runtime_accepts_compressed_gdn_and_full_attention(runtime_specs):
    LeapQuantConfig(enabled=True, key_heads=2, value_heads=6).validate_kv_cache_specs(runtime_specs)
    LeapQuantConfig().validate_kv_cache_specs({})


@pytest.mark.parametrize("missing_layer", ["layer.gdn", "layer.attn"])
def test_runtime_requires_both_cache_types(runtime_specs, missing_layer):
    del runtime_specs[missing_layer]
    with pytest.raises(ValueError, match="both Ascend GDN and attention cache"):
        LeapQuantConfig(enabled=True, key_heads=2, value_heads=6).validate_kv_cache_specs(runtime_specs)


def test_runtime_does_not_count_encoder_only_cache_as_attention(runtime_specs):
    runtime_specs["layer.attn"] = EncoderOnlyAttentionSpec(
        block_size=384, num_kv_heads=1, head_size=256, dtype=torch.bfloat16
    )
    with pytest.raises(ValueError, match="both Ascend GDN and attention cache"):
        LeapQuantConfig(enabled=True, key_heads=2, value_heads=6).validate_kv_cache_specs(runtime_specs)


@pytest.mark.parametrize(
    "overrides",
    [
        {"mamba_type": MambaAttentionBackendEnum.MAMBA2},
        {"shapes": ((3, 1280), (6, 128, 128)), "dtypes": (torch.bfloat16, torch.float32)},
        {"shapes": ((3, 1280), (4, leapquant_native.SERVING_PACKET_BYTES))},
        {"dtypes": (torch.bfloat16, torch.float32)},
    ],
)
def test_runtime_rejects_any_unpatched_recurrent_layer(runtime_specs, overrides):
    runtime_specs["layer.unpatched"] = replace(runtime_specs["layer.gdn"], **overrides)
    with pytest.raises(ValueError, match="compressed GDN cache for layer 'layer.unpatched'"):
        LeapQuantConfig(enabled=True, key_heads=2, value_heads=6).validate_kv_cache_specs(runtime_specs)


@pytest.mark.parametrize(
    ("tp_size", "value_heads", "block_size", "cores", "prefill_opt_in", "expected"),
    [
        (1, 32, 512, 40, False, 0),
        (1, 32, 512, 40, True, 4),
        (4, 48, 768, 11, False, 0),
        (4, 48, 768, 24, False, 2),
        (4, 48, 768, 48, False, 3),
    ],
)
def test_leapquant_fused_prefill_batch_limit(
    library_path, monkeypatch, tp_size, value_heads, block_size, cores, prefill_opt_in, expected
):
    config = make_config(library_path, tp_size, value_heads, block_size)
    config.additional_config["leapquant_config"]["cores"] = cores
    config.additional_config["data_movement_optimizations"] = {"prefill_state_layout": prefill_opt_in}
    layer = make_layer(config)
    monkeypatch.setattr(gdn, "NativeLeapQuant", Mock())
    monkeypatch.setattr(gdn.MambaBase, "get_kv_cache_spec", Mock())

    gdn.AscendGatedDeltaNetAttention.get_kv_cache_spec(layer, config)

    assert layer.max_fused_prefill_states == expected
