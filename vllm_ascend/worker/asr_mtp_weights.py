# SPDX-License-Identifier: Apache-2.0
"""Load the five shifted Qwen3-ASR draft blocks into the MegaKernel layout."""

import json
import re
from pathlib import Path

import torch
from tokenizers.decoders import ByteLevel

_DEPTH = 5
_HIDDEN = 2048
_VOCAB = 151936
_PANEL = 128
_MATRIX_STRIDE = 56 * 1024**2
_NORM_STRIDE = 10496

# Each projection ends on a panel boundary. Concatenating the packed Q, K, V
# panels (likewise gate and up) is equivalent to packing the combined matrix.
_MATRICES = (
    ("fusion", (2048, 4096)),
    ("decoder.self_attn.q_proj", (2048, 2048)),
    ("decoder.self_attn.k_proj", (1024, 2048)),
    ("decoder.self_attn.v_proj", (1024, 2048)),
    ("decoder.self_attn.o_proj", (2048, 2048)),
    ("decoder.mlp.gate_proj", (6144, 2048)),
    ("decoder.mlp.up_proj", (6144, 2048)),
    ("decoder.mlp.down_proj", (2048, 6144)),
)
_NORMS = (
    ("hidden_norm", (2048,)),
    ("token_norm", (2048,)),
    ("decoder.input_layernorm", (2048,)),
    ("decoder.post_attention_layernorm", (2048,)),
    ("decoder.self_attn.q_norm", (128,)),
    ("decoder.self_attn.k_norm", (128,)),
    ("output_norm", (2048,)),
)


def _zh_token_ids(model_path: str | Path) -> list[int]:
    """Select draft rows from Qwen's byte-level BPE. Verification uses the full vocabulary."""
    root = Path(model_path)
    vocab = json.loads((root / "vocab.json").read_text(encoding="utf-8"))
    config = json.loads((root / "tokenizer_config.json").read_text(encoding="utf-8"))
    ids = {int(i) for i in config["added_tokens_decoder"]}
    # Preserve Han characters and phrases, punctuation, full-width forms,
    # raw bytes, incomplete UTF-8 pieces, punctuation, digits, and ASCII
    # abbreviations that often occur in otherwise Chinese utterances.
    chinese = re.compile(
        r"[\u2000-\u206f\u2e80-\u303f\u3400-\u9fff\uf900-\ufaff\uff01-\uff65\ufffd\U00020000-\U000323af]"
    )
    decoder = ByteLevel()
    for token, index in vocab.items():
        text = decoder.decode([token])
        ascii_piece = text.isascii() and (len(text.strip()) <= 1 or text.isupper() or text.strip().isdigit())
        if index < 256 or chinese.search(text) or ascii_piece:
            ids.add(index)
    # Fill the last panel with additional low-rank BPE tokens, keeping global
    # token order so equal logits choose the smallest ID.
    for index in sorted(vocab.values()):
        if len(ids) % _PANEL == 0:
            break
        ids.add(index)
    if not ids or len(ids) % _PANEL or min(ids) < 0 or max(ids) >= _VOCAB or not {151643, 151645} <= ids:
        raise ValueError("Incompatible Qwen3-ASR tokenizer for the MTP draft vocabulary")
    return sorted(ids)


@torch.no_grad()
def load_mtp_weights(path, model, pack, vocab, model_path=None):
    """Return flat projections in the model dtype, scales and optional draft LM head and int32 ID map."""
    lm_head = model.language_model.lm_head.weight
    if lm_head.shape != (_VOCAB, _HIDDEN) or lm_head.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("MTP5 requires the Qwen3-ASR 1.7B BF16 or FP16 LM head")
    if vocab not in ("full", "zh"):
        raise ValueError("MTP draft vocabulary must be 'full' or 'zh'")
    ids = _zh_token_ids(model_path or model.config._name_or_path) if vocab == "zh" else None
    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    state = checkpoint.get("mtp", checkpoint)
    if len(state) != _DEPTH * (len(_MATRICES) + len(_NORMS)):
        raise ValueError("Expected the five Qwen3-ASR MTP blocks")
    for depth in range(_DEPTH):
        for name, shape in _MATRICES + _NORMS:
            key = f"blocks.{depth}.{name}.weight"
            weight = state.get(key)
            if not isinstance(weight, torch.Tensor) or weight.shape != shape or not weight.is_floating_point():
                raise ValueError(f"Expected floating-point MTP weight {key} with shape {shape}")

    matrix = lm_head.new_empty(_DEPTH * _MATRIX_STRIDE)
    scales = []
    offset = 0
    for depth in range(_DEPTH):
        for name, _ in _MATRICES:
            weight = state[f"blocks.{depth}.{name}.weight"]
            tile = pack(weight.to(lm_head))
            matrix[offset : offset + tile.numel()].copy_(tile)
            offset += tile.numel()
        scales.extend(state[f"blocks.{depth}.{name}.weight"] for name, _ in _NORMS)
    norms = torch.cat(scales).to(lm_head).contiguous()
    if offset != matrix.numel() or norms.numel() != _DEPTH * _NORM_STRIDE:
        raise ValueError("Unexpected Qwen3-ASR MTP5 kernel layout")
    if ids is None:
        return matrix, norms, None, None

    lookup = torch.tensor(ids, device=lm_head.device, dtype=torch.int32)
    head = pack(lm_head.index_select(0, lookup))
    return matrix, norms, head, lookup
