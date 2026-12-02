# SPDX-License-Identifier: Apache-2.0
"""Validated, opt-in serving configuration for protected LeapQuant."""

from dataclasses import dataclass
from pathlib import Path

import torch
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import AttentionSpec, EncoderOnlyAttentionSpec, KVCacheSpec, MambaSpec

GDN_HEAD_DIM = 128


@dataclass(frozen=True)
class LeapQuantConfig:
    enabled: bool = False
    library: str = ""
    cores: int = 40
    key_heads: int = 16
    value_heads: int = 32

    @classmethod
    def from_vllm_config(cls, config):
        options = (config.additional_config or {}).get("leapquant_config", {})
        if not isinstance(options, dict):
            raise ValueError("leapquant_config must be a dictionary")
        if not options.get("enabled", False):
            return cls()
        unknown = set(options) - {"enabled", "library", "cores"}
        if unknown:
            raise ValueError(f"Unknown leapquant_config keys: {sorted(unknown)}")
        model = config.model_config
        parallel = config.parallel_config
        hf = model.hf_text_config
        tp_size = parallel.tensor_parallel_size
        if not model.is_hybrid:
            raise ValueError("LeapQuant requires a hybrid model with GDN and attention cache")
        head_dimensions = (
            getattr(hf, "linear_key_head_dim", None),
            getattr(hf, "linear_value_head_dim", None),
        )
        if any(type(dimension) is not int or dimension != GDN_HEAD_DIM for dimension in head_dimensions):
            raise ValueError(f"LeapQuant requires GDN key and value head dimensions of {GDN_HEAD_DIM}")
        key_heads = getattr(hf, "linear_num_key_heads", None)
        value_heads = getattr(hf, "linear_num_value_heads", None)
        if any(type(count) is not int or count < 1 for count in (key_heads, value_heads, tp_size)):
            raise ValueError("LeapQuant requires positive integer GDN head counts and tensor parallel size")
        if key_heads % tp_size or value_heads % tp_size:
            raise ValueError("LeapQuant requires both GDN head counts to be divisible by tensor parallel size")
        if value_heads % key_heads:
            raise ValueError("LeapQuant requires an integral GDN value-to-key head ratio")
        if model.dtype != torch.bfloat16 or any(
            getattr(parallel, key, 1) != 1
            for key in (
                "pipeline_parallel_size",
                "prefill_context_parallel_size",
                "decode_context_parallel_size",
            )
        ):
            raise ValueError("LeapQuant serving requires BF16 and PP/PCP/DCP=1")
        if config.speculative_config is not None or config.kv_transfer_config is not None:
            raise ValueError("LeapQuant serving does not support MTP or cache transfer")
        if model.quantization is not None or config.cache_config.cache_dtype != "auto":
            raise ValueError("LeapQuant serving excludes weight and full-attention KV quantization")
        cores = options.get("cores", 40)
        if type(cores) is not int or not 1 <= cores <= 48:
            raise ValueError("LeapQuant cores must be in [1,48]")
        library = Path(options.get("library", ""))
        if not library.is_file():
            raise ValueError("LeapQuant requires an existing native library")
        return cls(
            enabled=True,
            library=str(library.resolve()),
            cores=cores,
            key_heads=key_heads // tp_size,
            value_heads=value_heads // tp_size,
        )

    def validate_kv_cache_specs(self, specs: dict[str, KVCacheSpec]) -> None:
        if not self.enabled:
            return

        from vllm_ascend.ops.leapquant_native import SERVING_PACKET_BYTES

        recurrent_specs = {name: spec for name, spec in specs.items() if isinstance(spec, MambaSpec)}
        has_attention = any(
            isinstance(spec, AttentionSpec) and not isinstance(spec, EncoderOnlyAttentionSpec)
            for spec in specs.values()
        )
        if not recurrent_specs or not has_attention:
            raise ValueError("LeapQuant requires both Ascend GDN and attention cache specs from the model runner")
        expected_shape = (self.value_heads, SERVING_PACKET_BYTES)
        for name, spec in recurrent_specs.items():
            if (
                spec.mamba_type != MambaAttentionBackendEnum.GDN_ATTN
                or len(spec.shapes) != 2
                or len(spec.dtypes) != 2
                or spec.shapes[1] != expected_shape
                or spec.dtypes[1] != torch.uint8
            ):
                raise ValueError(f"LeapQuant requires the Ascend compressed GDN cache for layer {name!r}")
