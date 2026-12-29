# SPDX-License-Identifier: Apache-2.0
"""Qwen3-ASR 1.7B fused encoder, decoder, LM head and greedy sampling for vLLM V1."""

from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.nn.functional as F
import torch_npu
from vllm.logger import logger
from vllm.v1.outputs import ModelRunnerOutput, SamplerOutput
from vllm.v1.worker.gpu_model_runner import AsyncGPUModelRunnerOutput

from vllm_ascend import envs
from vllm_ascend.spec_decode.external_draft_proposer import AscendExternalDraftProposer

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner

MAX_BATCH = 80
MAX_PROMPT = 256
MAX_POSITION = 2048
MAX_FRAMES = 1600
MEL_BINS = 128
CHUNK = 100
META_ROWS = 8
VOCAB = 151936
HIDDEN = 2048
LAYERS = 28
MIB = 1024**2
# Shared across the audio encoder, text transformer and vocabulary projection.
WORKSPACE_ELEMENTS = 721 * MIB


def _nd(w: torch.Tensor) -> torch.Tensor:
    # AscendLinear may have already converted this parameter to FRACTAL_NZ.
    if torch_npu.get_npu_format(w) != 2:
        w = torch_npu.npu_format_cast(w, 2)
    return w.contiguous()


def _pack(w: torch.Tensor) -> torch.Tensor:
    n, k = w.shape
    panel = 128 if n % 128 == 0 else (96 if n == 480 else 32)
    return _nd(w).view(n // panel, panel // 16, 16, k // 16, 16).permute(0, 3, 1, 2, 4).contiguous().view(-1)


def _pack_audio(audio):
    matrices, scales, biases = [], [], []
    for layer in (audio.conv2d1, audio.conv2d2, audio.conv2d3):
        w = _nd(layer.weight).permute(0, 2, 3, 1).reshape(480, -1)
        matrices.append(_pack(F.pad(w, (0, 23)) if w.shape[1] == 9 else w))
        biases.append(layer.bias)
    w = _nd(audio.conv_out.weight).view(1024, 480, 16).transpose(1, 2).reshape(1024, 7680)
    matrices.append(_pack(w))
    for layer in audio.layers:
        for proj in (layer.self_attn.qkv, layer.self_attn.out_proj, layer.fc1, layer.fc2):
            matrices.append(_pack(proj.weight))
            biases.append(proj.bias)
        for norm in (layer.self_attn_layer_norm, layer.final_layer_norm):
            scales.extend((norm.weight, norm.bias))
    pos = audio.positional_embedding.positional_embedding[:13].to(w).flatten()
    scales.extend((audio.ln_post.weight, audio.ln_post.bias, pos))
    for proj in (audio.proj1, audio.proj2):
        matrices.append(_pack(proj.weight))
        biases.append(proj.bias)
    return torch.cat(matrices), torch.cat(scales), torch.cat(biases).float()


def _pack_weights(model):
    lm = model.language_model.model
    embed = _nd(lm.embed_tokens.weight)
    projections = embed.new_empty((LAYERS, 48 * MIB))
    scales = []
    for i, layer in enumerate(lm.layers):
        attn, mlp = layer.self_attn, layer.mlp
        offset = 0
        for proj in (attn.qkv_proj, attn.o_proj, mlp.gate_up_proj, mlp.down_proj):
            tile = _pack(proj.weight)
            projections[i, offset : offset + tile.numel()].copy_(tile)
            offset += tile.numel()
        if offset != projections.shape[1]:
            raise ValueError("Unexpected Qwen3-ASR projection layout")
        scales.extend(
            m.weight for m in (layer.input_layernorm, layer.post_attention_layernorm, attn.q_norm, attn.k_norm)
        )
    norms = torch.cat([*scales, lm.norm.weight])
    head = _pack(model.language_model.lm_head.weight)
    # Audio and text advance all three M-RoPE axes together in Qwen3-ASR.
    cache = lm.layers[0].self_attn.rotary_emb.cos_sin_cache[:MAX_POSITION]
    rope = cache.view(-1, 2, 64).repeat(1, 1, 2).to(embed).contiguous()
    aw, an, bias = _pack_audio(model.audio_tower)
    weights = (embed, projections, norms, head, rope, aw, an, bias)
    sizes = (
        VOCAB * HIDDEN,
        LAYERS * 48 * MIB,
        LAYERS * 4352 + HIDDEN,
        VOCAB * HIDDEN,
        cache.shape[0] * 256,
        480 * (32 + 2 * 4320) + 1024 * 7680 + (24 * 12 + 3) * MIB,
        24 * 4096 + 2048 + 13 * 1024,
        1440 + 24 * 9216 + 3072,
    )
    for tensor, size in zip(weights, sizes):
        dtype = torch.float32 if tensor is bias else embed.dtype
        if (
            tensor.numel() != size
            or tensor.dtype != dtype
            or not tensor.is_contiguous()
            or tensor.device != embed.device
        ):
            raise ValueError(f"Unexpected Qwen3-ASR {embed.dtype} weight layout")
    return weights


def _greedy(params) -> bool:
    # Operations that modify the logits or need scores must use vLLM's sampler.
    return (
        params is not None
        and params.temperature == 0
        and params.logprobs is None
        and params.prompt_logprobs is None
        and params.structured_outputs is None
        and not params.logit_bias
        and not params.allowed_token_ids
        and not params.bad_words
        and not params.min_tokens
        and not params.frequency_penalty
        and not params.presence_penalty
        and params.repetition_penalty == 1
        and not getattr(params, "logprob_token_ids", None)
    )


class ASRStep(NamedTuple):
    scheduled: "SchedulerOutput"
    sampled: torch.Tensor
    last_hidden: torch.Tensor
    mtp_order: list[int] | None = None
    mtp_heads: list[list[int]] | None = None

    def finish(self, runner: "NPUModelRunner"):
        # A verified decode row can emit a matching prefix and one target token.
        runner.num_discarded_requests = 0
        _, ids, _, req_ids, indices, invalid = runner._bookkeeping_sync(
            self.scheduled,
            SamplerOutput(self.sampled, None),
            None,
            self.last_hidden,
            self.scheduled.total_num_scheduled_tokens,
            None,
        )
        if isinstance(runner.drafter, AscendExternalDraftProposer):
            if self.mtp_heads is not None:
                runner._draft_token_ids = runner.asr_megakernel.mtp.propose(runner, ids, self.mtp_order, self.mtp_heads)
            else:
                runner._draft_token_ids = runner.drafter.propose(ids)
            runner._copy_draft_token_ids_to_cpu(self.scheduled)
        output = ModelRunnerOutput(req_ids=req_ids, req_id_to_index=indices, sampled_token_ids=ids)
        runner._finalize_dump_data()
        if not runner.use_async_scheduling:
            return output
        async_output = AsyncGPUModelRunnerOutput(
            model_runner_output=output,
            sampled_token_ids=self.sampled,
            logprobs_tensors=None,
            invalid_req_indices=invalid,
            async_output_copy_stream=runner.async_output_copy_stream,
            vocab_size=runner.input_batch.vocab_size,
        )
        runner.input_batch.set_async_sampled_token_ids(
            async_output.sampled_token_ids_cpu, async_output.async_copy_ready_event
        )
        return async_output


class ASRMegaKernel:
    @classmethod
    @torch.no_grad()
    def create(cls, runner: "NPUModelRunner"):
        kernel = cls._try_create(runner)
        if type(runner.model).__name__ == "Qwen3ASRForConditionalGeneration" and envs.VLLM_ASCEND_ASR_MTP_PATH:
            if kernel is None or not isinstance(runner.drafter, AscendExternalDraftProposer):
                raise RuntimeError("Fused MTP5 requested but the Qwen3-ASR MegaKernel or draft transport is unavailable")
            from vllm_ascend.worker.asr_mtp import ASRMTP

            kernel.mtp = ASRMTP(runner, kernel.weights, _pack)
        return kernel

    @classmethod
    def _try_create(cls, runner: "NPUModelRunner"):
        model = runner.model
        if type(model).__name__ != "Qwen3ASRForConditionalGeneration" or not envs.VLLM_ASCEND_ENABLE_ASR_MEGAKERNEL:
            return None
        cfg = runner.vllm_config
        # The optional MTP proposer needs hidden states from the standard runner.
        if "asr_mtp" in (cfg.additional_config or {}):
            return None
        dtype = cfg.model_config.dtype
        if dtype not in (torch.float16, torch.bfloat16):
            return None
        if model.audio_tower.dtype != dtype or model.language_model.model.embed_tokens.weight.dtype != dtype:
            return None
        text, audio = model.config.text_config, model.config.audio_config
        if (
            cfg.parallel_config.world_size != 1
            or cfg.parallel_config.data_parallel_size != 1
            or cfg.quant_config is not None
            or cfg.cache_config.cache_dtype not in ("auto", "float16" if dtype == torch.float16 else "bfloat16")
            or cfg.offload_config.uva.cpu_offload_gb
            or cfg.offload_config.prefetch.offload_group_size
            or (
                cfg.speculative_config is not None
                and (not isinstance(runner.drafter, AscendExternalDraftProposer) or runner.drafter.width > 15)
            )
            or cfg.lora_config is not None
            or cfg.kv_transfer_config is not None
            or cfg.ec_transfer_config is not None
            or cfg.weight_transfer_config is not None
            or cfg.model_config.logits_processors
            or cfg.model_config.enable_sleep_mode
            or cfg.model_config.enable_return_routed_experts
            or text.attention_bias
            or text.hidden_act != "silu"
            or text.rms_norm_eps != 1e-6
            or audio.activation_function != "gelu"
            or audio.output_dim != HIDDEN
            or (text.hidden_size, text.intermediate_size, text.num_hidden_layers) != (HIDDEN, 6144, LAYERS)
            or (text.num_attention_heads, text.num_key_value_heads, text.head_dim, text.vocab_size)
            != (16, 8, 128, VOCAB)
            or (audio.encoder_layers, audio.d_model, audio.encoder_attention_heads, audio.encoder_ffn_dim)
            != (24, 1024, 16, 4096)
            or (audio.num_mel_bins, audio.downsample_hidden_size, audio.n_window, audio.n_window_infer)
            != (128, 480, 50, 800)
        ):
            return None
        props = torch.npu.get_device_properties(runner.device)
        if (props.cube_core_num, props.vector_core_num) != (20, 40):
            return None
        suffix = "_fp16" if dtype == torch.float16 else ""
        try:
            torch.ops.load_library(str(Path(__file__).resolve().parents[1] / f"libqwen3_asr{suffix}.so"))
            op = getattr(torch.ops._C_ascend, f"qwen3_asr_step{suffix}")
        except (OSError, AttributeError) as exc:
            logger.warning("Qwen3-ASR MegaKernel unavailable, using standard NPU execution: %s", exc)
            return None
        return cls(model, dtype, op)

    def __init__(self, model, dtype, op):
        self.dtype = dtype
        self.run = op
        self.mtp = None
        self.weights = _pack_weights(model)
        self.device = self.weights[0].device
        self.max_position = self.weights[4].size(0)
        self.workspace = self.weights[0].new_empty(WORKSPACE_ELEMENTS)
        self.cache_ptrs = None
        self.page_size = 0
        self.first_launch = True
        self.first_verification = True
        logger.info("Qwen3-ASR 1.7B MegaKernel enabled on %s (%s, paged KV, fused greedy sampling)", self.device, dtype)

    def bind_cache(self, kv_caches):
        # Bind in decoder-layer order. Rebuild on each cache initialization.
        self.cache_ptrs = None
        if len(kv_caches) != LAYERS or any(len(kv) != 2 for kv in kv_caches):
            return
        first = kv_caches[0][0]
        if first.ndim != 4 or first.shape[2:] != (8, 128) or first.shape[1] == 0 or first.shape[1] % 16:
            return
        ptrs = []
        for pair in kv_caches:
            for t in pair:
                if (
                    t.device != self.device
                    or t.dtype != self.dtype
                    or t.shape != first.shape
                    or not t.is_contiguous()
                    or torch_npu.get_npu_format(t) not in (0, 2)
                ):
                    return
                ptrs.append(t.data_ptr())
        self.page_size = first.shape[1]
        self.cache_ptrs = torch.tensor(ptrs, dtype=torch.int64, device=self.device)

    def try_step(self, runner: "NPUModelRunner", scheduled: "SchedulerOutput", counts: list[int]) -> ASRStep | None:
        batch = runner.input_batch
        n = len(counts)
        mtp = self.mtp
        if mtp is not None:
            mtp.prune(runner.requests)
        if not (1 <= n <= MAX_BATCH) or self.cache_ptrs is None or runner.num_prompt_logprobs:
            return None
        table = batch.block_table[0]
        if table.block_size != self.page_size:
            return None
        prev = batch.prev_sampled_token_ids
        prev_rows = batch.prev_req_id_to_index
        drafts = scheduled.scheduled_spec_decode_tokens
        if drafts and (prev is not None or not isinstance(runner.drafter, AscendExternalDraftProposer)):
            return None
        prompts, decodes = [], []
        decode_order = []
        misses = {}
        audio_ptrs = {}
        max_len = 0
        for i, (req_id, size) in enumerate(zip(batch.req_ids, counts)):
            req = runner.requests[req_id]
            pos = int(batch.num_computed_tokens_cpu[i])
            length = pos + size
            if (
                length > self.max_position
                or req.prompt_embeds is not None
                or not _greedy(req.sampling_params)
                or req.mrope_position_delta not in (0, None)
                or size < 1
                or pos < 0
            ):
                return None
            max_len = max(max_len, length)
            if pos == 0:
                if size != req.num_prompt_tokens or size > MAX_PROMPT or len(req.mm_features) != 1:
                    return None
                ids = req.prompt_token_ids
                if ids is None or len(ids) != size or min(ids) < 0 or max(ids) >= VOCAB:
                    return None
                feature = req.mm_features[0]
                key = feature.identifier
                start, count = feature.mm_position.offset, feature.mm_position.length
                if feature.modality != "audio" or start < 0 or count <= 0 or start + count > size:
                    return None
                cached = runner.encoder_cache.get(key)
                if cached is not None:
                    if (
                        cached.shape != (count, HIDDEN)
                        or cached.dtype != self.dtype
                        or cached.device != self.device
                        or not cached.is_contiguous()
                    ):
                        return None
                    audio_ptrs[key] = cached.data_ptr()
                elif key in misses:
                    if misses[key][1] != count:
                        return None
                else:
                    if feature.data is None or "input_audio_features" not in feature.data:
                        return None
                    mel = feature.data["input_audio_features"].data
                    if not isinstance(mel, torch.Tensor) or mel.ndim != 2 or mel.shape[0] != MEL_BINS:
                        return None
                    frames = mel.shape[1]
                    if not 1 <= frames <= MAX_FRAMES or count != frames // CHUNK * 13 + (frames % CHUNK + 7) // 8:
                        return None
                    misses[key] = (mel, count)
                prompts.append((i, ids, start, count, key))
            elif pos >= req.num_prompt_tokens:
                suffix = drafts.get(req_id, ())
                if size != len(suffix) + 1 or size > 16:
                    return None
                if suffix and any(t < 0 or t >= VOCAB for t in suffix):
                    return None
                if prev is not None and prev_rows and req_id in prev_rows:
                    token = -1 - prev_rows[req_id]
                else:
                    token = int(batch.token_ids_cpu[i, pos])
                    if not 0 <= token < VOCAB:
                        return None
                if drafts or mtp is not None:
                    decode_order.append(i)
                decodes.append((i, pos, token))
                for j, guess in enumerate(suffix, 1):
                    decodes.append((i, pos + j, guess))
            else:
                # A partial prompt, including a prefix-cache hit, uses the
                # standard path. Both paths read and update the same KV pages.
                return None

        # Long contexts retain the target-only MegaKernel and native rollback.
        if mtp is not None and (max_len > mtp.max_context or prev is not None):
            mtp = None
        stride = (max_len + self.page_size - 1) // self.page_size
        pages = table.get_numpy_array()[:n, :stride]
        if pages.shape != (n, stride):
            return None
        fresh = len(prompts)
        # Rows 0..2 describe prompts, 3..4 encoder chunks, 5 maps packed rows
        # to scheduler rows. Row 6 holds encoder output ends or decode positions.
        # Row 7 holds decode tokens. Only prefill needs the 64-bit audio pointers.
        header = (META_ROWS + (2 if fresh else 0)) * MAX_BATCH
        rows = fresh + len(decodes)
        verify = rows > n
        # Each suffix position needs a separate causal query against the
        # same paged KV. Keep the common one-position metadata compact.
        blocks = header + (mtp.extra_size(n) if mtp is not None else 3 * rows if verify else 0)
        ids_offset = blocks + n * stride
        # The MTP history includes prompt IDs, so no second copy is needed.
        host_size = ids_offset if mtp is not None else ids_offset + sum(len(p[1]) for p in prompts)
        host = torch.empty(host_size, dtype=torch.int32, device="cpu", pin_memory=True)
        data = host.numpy()
        meta = data[: META_ROWS * MAX_BATCH].reshape(META_ROWS, MAX_BATCH)
        packed = data[header:blocks].reshape(3, rows) if verify and mtp is None else meta[5:]
        data[blocks:ids_offset].reshape(n, stride)[:] = pages
        mel_batch = audio = None
        new_embeddings = {}
        if fresh:
            # Encode each new vLLM feature hash once. Existing encoder cache
            # entries are consumed in place, without gathering a second copy.
            meta[3, :fresh] = 0
            if misses:
                audio = self.workspace.new_empty((sum(v[1] for v in misses.values()), HIDDEN))
                chunks = offset = 0
                features = []
                for row, (key, (mel, count)) in enumerate(misses.items()):
                    nc = (mel.shape[1] + CHUNK - 1) // CHUNK
                    meta[3, row], meta[4, row] = nc, chunks
                    if mel.shape[1] % CHUNK:
                        mel = F.pad(mel, (0, nc * CHUNK - mel.shape[1]))
                    features.append(mel.reshape(MEL_BINS, nc, CHUNK).transpose(0, 1))
                    view = audio[offset : offset + count]
                    new_embeddings[key] = view
                    audio_ptrs[key] = view.data_ptr()
                    chunks += nc
                    offset += count
                    meta[6, row] = offset
                mel_batch = torch.cat(features).to(device=self.device, dtype=self.dtype, non_blocking=True)
            ptrs = data[META_ROWS * MAX_BATCH : header].view("int64")
            offset = ids_offset
            for row, (i, ids, start, count, key) in enumerate(prompts):
                meta[:3, row] = len(ids), start, count
                packed[0, row], ptrs[row] = i, audio_ptrs[key]
                if mtp is None:
                    data[offset : offset + len(ids)] = ids
                    offset += len(ids)
        if mtp is not None:
            order = [p[0] for p in prompts] + decode_order
            mtp.prepare(data[header:blocks], batch, order, fresh, counts, decodes)
        else:
            for row, values in enumerate(decodes, fresh):
                packed[:, row] = values
        inputs = host.to(self.device, non_blocking=True)
        if prev is not None:
            prev = prev.to(torch.int32).contiguous()
        output = inputs.new_empty(mtp.output_size if mtp is not None else (rows + 7) & ~7)
        self.run(
            mtp.weights if mtp is not None else self.weights,
            self.workspace,
            mel_batch,
            audio,
            inputs,
            prev,
            self.cache_ptrs,
            output,
            fresh,
            n,
            rows,
            self.page_size,
            stride,
        )
        if self.first_launch:
            self.first_launch = False
            logger.info(
                "Qwen3-ASR MegaKernel launched with %d prompts and %d decode rows, dtype=%s",
                fresh, rows - fresh, self.dtype,
            )
        if new_embeddings:
            runner.encoder_cache.update(new_embeddings)
        hidden = self.workspace[40 * MIB : 40 * MIB + n * HIDDEN].view(n, HIDDEN)
        if mtp is not None:
            target, heads = mtp.unpack(output, rows, n)
            sampled = self._verify(runner, drafts, target, order)
            if verify and self.first_verification:
                self.first_verification = False
                logger.info("Qwen3-ASR MegaKernel verified %d speculative candidates with MTP5", rows - n)
            return ASRStep(scheduled, sampled, hidden, order, heads)
        if not verify:
            return ASRStep(scheduled, output[:n].view(n, 1), hidden)
        # The kernel returns packed target argmaxes in a single transfer.
        # vLLM rolls back KV for rejected positions from the emitted length.
        order = [p[0] for p in prompts] + decode_order
        sampled = self._verify(runner, drafts, output[:rows].cpu().tolist(), order)
        if self.first_verification:
            self.first_verification = False
            logger.info("Qwen3-ASR MegaKernel verified %d rollback candidates", rows - n)
        return ASRStep(scheduled, sampled, hidden)

    @staticmethod
    def _verify(runner, drafts, target, order):
        accepted = torch.full((len(order), runner.drafter.width + 1), -1, dtype=torch.int32, device="cpu")
        tokens = accepted.numpy()
        first = 0
        for i in order:
            key = runner.input_batch.req_ids[i]
            guesses = drafts.get(key, ())
            params = runner.requests[key].sampling_params
            for j in range(len(guesses) + 1):
                token = target[first + j]
                tokens[i, j] = token
                if j == len(guesses) or token != guesses[j]:
                    break
                if token == params.eos_token_id or token in params.stop_token_ids:
                    break
            first += len(guesses) + 1
        return accepted
