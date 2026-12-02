# mypy: ignore-errors
import math

import vllm.model_executor.models.config
from vllm.logger import logger
from vllm.model_executor.models import ModelRegistry
from vllm.model_executor.models.config import MambaModelConfig
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE, get_dtype_size

from vllm_ascend.ops.leapquant_config import GDN_HEAD_DIM, LeapQuantConfig
from vllm_ascend.ops.leapquant_native import SERVING_PACKET_BYTES


def _using_kv_store(vllm_config) -> bool:
    """
    Check whether AscendStoreConnector is used.
    In the scenario where only PD separation is used, mamba_cache_mode is not automatically set to align.
    """
    if not vllm_config.kv_transfer_config:
        return False
    if vllm_config.kv_transfer_config.kv_connector == "AscendStoreConnector":
        return True
    if vllm_config.kv_transfer_config.kv_connector == "MultiConnector":
        kv_connector_extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
        if not kv_connector_extra_config:
            return False
        if connectors := kv_connector_extra_config.get("connectors"):
            return any(connector.get("kv_connector") == "AscendStoreConnector" for connector in connectors)
    return False


@classmethod
def verify_and_update_config(cls, vllm_config) -> None:
    """
    Ensure that page size of attention layers is greater than or
    equal to the mamba layers. If not, automatically set the attention
    block size to ensure that it is. If the attention page size is
    strictly greater than the mamba page size, we pad the mamba page size
    to make them equal.

    Args:
        vllm_config: vLLM Config
    """
    using_kv_store_with_hybrid = not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager and _using_kv_store(
        vllm_config
    )
    logger.debug("Using kv store: %s", using_kv_store_with_hybrid)
    leapquant = LeapQuantConfig.from_vllm_config(vllm_config)
    cache_config = vllm_config.cache_config
    if leapquant.enabled and cache_config.enable_prefix_caching and cache_config.mamba_cache_mode == "none":
        cache_config.mamba_cache_mode = "align"
    # Enable FULL_AND_PIECEWISE by default
    MambaModelConfig.verify_and_update_config(vllm_config)

    model_config = vllm_config.model_config
    parallel_config = vllm_config.parallel_config
    if leapquant.enabled and cache_config.mamba_cache_mode == "all":
        raise ValueError("LeapQuant requires --mamba-cache-mode align when prefix caching is enabled")

    if cache_config.cache_dtype == "auto":
        kv_cache_dtype = model_config.dtype
    else:
        kv_cache_dtype = STR_DTYPE_TO_TORCH_DTYPE[cache_config.cache_dtype]

    kernel_block_size = 128
    model_cls, _ = ModelRegistry.resolve_model_cls(
        model_config.architecture,
        model_config=model_config,
    )

    # get mamba block size
    mamba_shapes = model_cls.get_mamba_state_shape_from_config(vllm_config)
    mamba_dtypes = model_cls.get_mamba_state_dtype_from_config(vllm_config)
    if leapquant.enabled:
        expected_ssm_shape = (leapquant.value_heads, GDN_HEAD_DIM, GDN_HEAD_DIM)
        expected_conv_width = (2 * leapquant.key_heads + leapquant.value_heads) * GDN_HEAD_DIM
        if (
            len(mamba_shapes) != 2
            or len(mamba_dtypes) != 2
            or len(mamba_shapes[0]) != 2
            or min(mamba_shapes[0]) < 1
            or expected_conv_width not in mamba_shapes[0]
            or tuple(mamba_shapes[1]) != expected_ssm_shape
        ):
            raise ValueError("LeapQuant requires a GDN convolution cache followed by a [value_heads, 128, 128] state")
        conv_block_page_size = math.prod(mamba_shapes[0]) * get_dtype_size(mamba_dtypes[0])
        ssm_block_page_size = leapquant.value_heads * SERVING_PACKET_BYTES
    else:
        mamba_sizes = [math.prod(shape) * get_dtype_size(dtype) for shape, dtype in zip(mamba_shapes, mamba_dtypes)]
        ssm_block_page_size, conv_block_page_size = max(mamba_sizes), min(mamba_sizes)

    # Pure linear attention models (e.g. bailing 2.5) have only SSM state,
    # no conv block. Detected by a single 3-D mamba shape (ssm only, no conv).
    # Example shape: MambaSpec(shapes=((8, 128, 128),), mamba_type='linear_attention')
    if len(mamba_shapes) == 1 and len(mamba_shapes[0]) == 3:
        conv_block_page_size = 0

    # NOTE(zxr): because of the limit of Ascend Hardware, we need to keep
    # all cache tensors contiguous, so we align the page size of ssm_block
    # and single attn_block
    if model_config.use_mla:
        attn_num_kv_heads = model_config.get_num_kv_heads(parallel_config)
        kv_lora_rank = model_config.hf_text_config.kv_lora_rank
        qk_rope_head_dim = model_config.hf_text_config.qk_rope_head_dim
        attn_single_token_k_page_size = kv_lora_rank * attn_num_kv_heads * get_dtype_size(kv_cache_dtype)
        attn_rope_token_page_size = qk_rope_head_dim * attn_num_kv_heads * get_dtype_size(kv_cache_dtype)
        attn_token_page_size = attn_single_token_k_page_size + attn_rope_token_page_size
    else:
        attn_num_kv_heads = model_config.get_num_kv_heads(parallel_config)
        attn_head_size = model_config.get_head_size()
        attn_single_token_k_page_size = attn_head_size * attn_num_kv_heads * get_dtype_size(kv_cache_dtype)
        attn_token_page_size = 2 * attn_head_size * attn_num_kv_heads * get_dtype_size(kv_cache_dtype)

    if leapquant.enabled:
        if attn_single_token_k_page_size < 1:
            raise ValueError("LeapQuant requires nonempty attention K cache")
        attn_block_size, remainder = divmod(ssm_block_page_size, attn_single_token_k_page_size)
        if remainder or attn_block_size % kernel_block_size:
            raise ValueError(
                f"LeapQuant cannot align {ssm_block_page_size} SSM bytes per block with "
                f"{attn_single_token_k_page_size} K-cache bytes per token and {kernel_block_size}-token kernel blocks"
            )
        # The worker overlays contiguous GDN state blocks and K blocks on shared storage.
        # Their block strides must match so each block ID addresses the same bytes.
        if getattr(cache_config, "user_specified_block_size", False) and cache_config.block_size != attn_block_size:
            raise ValueError(f"LeapQuant requires --block-size {attn_block_size} for this cache layout")
        cache_config.block_size = attn_block_size
        logger.warning(
            "LeapQuant: padded SSM bytes=%d; aligned attention block=%d",
            ssm_block_page_size,
            attn_block_size,
        )
    else:
        attn_block_size = kernel_block_size * cdiv(
            ssm_block_page_size, kernel_block_size * attn_single_token_k_page_size
        )
        assert attn_single_token_k_page_size * attn_block_size == ssm_block_page_size, (
            "Cannot align ssm_page_size and attn_page_size."
        )
        if cache_config.block_size is None or cache_config.block_size < attn_block_size:
            cache_config.block_size = attn_block_size
            logger.info(
                "Setting attention block size to %d tokens to ensure that attention page size is >= mamba page size.",
                attn_block_size,
            )

    # compute new attention page size
    attn_page_size = cache_config.block_size * attn_token_page_size

    # pad mamba page size for conv_blocks
    if (
        cache_config.mamba_page_size_padded is None
        or cache_config.mamba_page_size_padded != attn_page_size + conv_block_page_size
    ):
        cache_config.mamba_page_size_padded = attn_page_size + conv_block_page_size
        mamba_padding_pct = 100 * conv_block_page_size / cache_config.mamba_page_size_padded
        logger.info(
            "Padding mamba page size by %.2f%% to ensure "
            "that mamba page size and attention page size are "
            "exactly equal.",
            mamba_padding_pct,
        )
    # The extract_hidden_states connector (ExampleHiddenStatesConnector) only
    # manages the dedicated hidden-state cache-only layer; it does not migrate
    # mamba KV blocks across instances, so it does not require the block-aligned
    # mamba cache mode. Forcing "align" for it would route hybrid models onto
    # vLLM's fused GPU postprocess Triton kernel (introduced in vLLM #40172),
    # which the Ascend Triton backend cannot compile. Leave the mode as vLLM
    # derived it (e.g. "none" when prefix caching is off) for this case.
    spec_config = vllm_config.speculative_config
    is_extract_hidden_states = (
        spec_config is not None and getattr(spec_config, "method", None) == "extract_hidden_states"
    )
    if using_kv_store_with_hybrid and not is_extract_hidden_states:
        if cache_config.mamba_cache_mode == "none":
            cache_config.mamba_cache_mode = "align"
        else:
            assert cache_config.mamba_cache_mode == "align", (
                "mamba_cache_mode only support 'align' when kv_transfer enabled now!"
            )
    mamba_block_size = (
        cache_config.block_size
        if cache_config.enable_prefix_caching and cache_config.mamba_cache_mode == "align"
        else model_config.max_model_len
    )
    if (
        leapquant.enabled
        and getattr(cache_config, "user_specified_mamba_block_size", False)
        and cache_config.mamba_block_size != mamba_block_size
    ):
        raise ValueError(f"LeapQuant requires --mamba-block-size {mamba_block_size} for this cache layout")
    cache_config.mamba_block_size = mamba_block_size


vllm.model_executor.models.config.HybridAttentionMambaModelConfig.verify_and_update_config = verify_and_update_config
