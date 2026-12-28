"""Fixed-shape masked ACLGraphs for the Qwen3-ASR audio encoder body.

The frontend can use a separate CNN graph pool; per-audio split stays outside.
Each graph uses a device attention mask, so replay does not update FIA tasks.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import accumulate
from threading import Lock
from typing import Any

import torch
from vllm.logger import logger
from vllm.platforms import current_platform

from vllm_ascend.worker.audio_frontend_acl_graph import AudioFrontendGraphPool
from vllm_ascend.worker.encoder_acl_graph import (
    AUDIO_ATTENTION_ALIGNMENT,
    use_audio_attention_mask,
)

AudioEncoderOutputs = tuple[torch.Tensor, torch.Tensor]


def build_audio_attention_mask(topology: Sequence[int], budget: int) -> torch.Tensor:
    """Isolate the real sequences, graph padding and attention alignment padding."""
    actual = sum(topology)
    if not topology or any(length <= 0 for length in topology) or actual > budget:
        raise ValueError("audio sequence lengths do not fit the graph budget")
    alignment = AUDIO_ATTENTION_ALIGNMENT
    aligned = (budget + alignment - 1) // alignment * alignment
    mask = torch.ones((aligned, aligned), device="cpu", dtype=torch.bool)
    start = 0
    for end in accumulate(topology):
        mask[start:end, start:end] = False
        start = end
    mask[actual:budget, actual:budget] = False
    mask[budget:, budget:] = False
    return mask


@dataclass(frozen=True)
class AudioGraphChunk:
    sequence_start: int
    sequence_end: int
    token_start: int
    token_end: int
    budget: int | None

    @property
    def actual_tokens(self) -> int:
        return self.token_end - self.token_start


def build_audio_gather_indices(chunk_lengths: torch.Tensor, padded_tokens: int) -> torch.Tensor:
    """Map compact token order to flattened CNN rows using CPU metadata only."""
    if (
        chunk_lengths.device.type != "cpu"
        or chunk_lengths.ndim != 1
        or chunk_lengths.numel() == 0
        or chunk_lengths.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("CNN gather requires a nonempty CPU integer length vector")
    indices = []
    for row, length in enumerate(chunk_lengths.tolist()):
        if length <= 0 or length > padded_tokens:
            raise ValueError("CNN gather length exceeds the padded chunk width")
        indices.extend(range(row * padded_tokens, row * padded_tokens + length))
    return torch.tensor(indices, dtype=torch.int64, device="cpu")


def plan_audio_graph_chunks(topology: Sequence[int], budgets: Sequence[int]) -> tuple[AudioGraphChunk, ...]:
    """Minimize eager tokens, then padding, then the number of replays."""
    lengths = tuple(int(length) for length in topology)
    sizes = tuple(sorted(set(int(size) for size in budgets)))
    if not lengths or any(length <= 0 for length in lengths):
        raise ValueError("audio encoder sequence lengths must be positive")
    if not sizes or any(size <= 0 for size in sizes):
        raise ValueError("audio encoder graph budgets must be positive")

    offsets = tuple(accumulate((0, *lengths)))
    costs: list[tuple[int, int, int] | None] = [None] * (len(lengths) + 1)
    plans: list[tuple[AudioGraphChunk, ...] | None] = [None] * (len(lengths) + 1)
    costs[-1] = (0, 0, 0)
    plans[-1] = ()
    for start in range(len(lengths) - 1, -1, -1):
        candidates = []
        actual = 0
        for end in range(start + 1, len(lengths) + 1):
            actual += lengths[end - 1]
            budget = next((size for size in sizes if size >= actual), None)
            if budget is None:
                break
            tail_cost = costs[end]
            tail_plan = plans[end]
            assert tail_cost is not None and tail_plan is not None
            chunk = AudioGraphChunk(start, end, offsets[start], offsets[end], budget)
            candidates.append(
                (
                    (tail_cost[0], tail_cost[1] + budget - actual, tail_cost[2] + 1),
                    (chunk, *tail_plan),
                )
            )

        if lengths[start] > sizes[-1]:
            tail_cost = costs[start + 1]
            tail_plan = plans[start + 1]
            assert tail_cost is not None and tail_plan is not None
            chunk = AudioGraphChunk(start, start + 1, offsets[start], offsets[start + 1], None)
            candidates.append(
                (
                    (tail_cost[0] + lengths[start], tail_cost[1], tail_cost[2] + 1),
                    (chunk, *tail_plan),
                )
            )

        if not candidates:
            raise RuntimeError(f"no audio encoder graph plan at sequence {start}")
        costs[start], plans[start] = min(
            candidates,
            key=lambda item: (item[0], -item[1][0].actual_tokens),
        )

    result = plans[0]
    assert result is not None
    return result


class FixedAudioEncoderGraph:
    """One graph with fixed input/output addresses and a mutable device mask."""

    def __init__(self, model: Any, budget: int, device: torch.device, gather_chunk_tokens: int = 0):
        self.model = model
        self.budget = budget
        self.device = device
        self.graph: Any | None = None
        self.hidden_states: torch.Tensor | None = None
        self.cu_seqlens: torch.Tensor | None = None
        self.sequence_lengths: torch.Tensor | None = None
        self.mask: torch.Tensor | None = None
        self.host_mask: torch.Tensor | None = None
        self._mask_topology: tuple[int, ...] | None = None
        self.output: AudioEncoderOutputs | None = None
        # Each valid token may come from a different padded CNN row. This bound
        # covers that worst case without sizing buffers by request concurrency.
        self.source_capacity = budget * gather_chunk_tokens
        self.gather_source: torch.Tensor | None = None
        self.gather_indices: torch.Tensor | None = None
        self.host_indices: torch.Tensor | None = None

    def _forward(self) -> AudioEncoderOutputs:
        if self.gather_source is not None:
            assert self.gather_indices is not None
            hidden_states = torch.index_select(self.gather_source, 0, self.gather_indices)
        else:
            hidden_states = self.hidden_states
        assert hidden_states is not None
        assert self.cu_seqlens is not None
        assert self.sequence_lengths is not None
        assert self.mask is not None
        tower = self.model.audio_tower
        with use_audio_attention_mask(self.mask):
            return tower._forward_encoder_body(
                hidden_states,
                self.cu_seqlens,
                tower.compute_attn_mask_seqlen(self.cu_seqlens),
                self.sequence_lengths,
            )

    def capture(self, graph_pool: Any) -> None:
        hidden_size = int(self.model.audio_tower.ln_post.normalized_shape[0])
        if self.source_capacity:
            # The last row is a permanent zero sentinel for dummy tokens.
            self.gather_source = torch.zeros(
                (self.source_capacity + 1, hidden_size), device=self.device, dtype=torch.float16
            )
            self.host_indices = torch.full((self.budget,), self.source_capacity, dtype=torch.int64, device="cpu")
            self.gather_indices = self.host_indices.to(self.device)
        else:
            self.hidden_states = torch.zeros((self.budget, hidden_size), device=self.device, dtype=torch.float16)
        self.cu_seqlens = torch.tensor([0, self.budget], device=self.device, dtype=torch.int32)
        self.sequence_lengths = torch.tensor([self.budget], device="cpu", dtype=torch.int32)
        self._mask_topology = None
        self.host_mask = build_audio_attention_mask((self.budget,), self.budget)
        self.mask = self.host_mask.to(self.device)

        with torch.inference_mode():
            for _ in range(2):
                self._forward()
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, pool=graph_pool):
                projected, hidden = self._forward()
                self.output = (torch.empty_like(projected), torch.empty_like(hidden))
                self.output[0].copy_(projected)
                self.output[1].copy_(hidden)
            self.graph = graph
            torch.npu.synchronize()
        self._mask_topology = (self.budget,)

    def replay(self, hidden_states: torch.Tensor, topology: Sequence[int]) -> AudioEncoderOutputs:
        if self.graph is None:
            raise RuntimeError(f"audio graph {self.budget} was not captured")
        assert self.hidden_states is not None
        assert self.mask is not None
        assert self.host_mask is not None
        assert self.output is not None
        actual = hidden_states.shape[0]
        if sum(topology) != actual or actual > self.budget:
            raise ValueError("audio graph input and sequence lengths do not match")

        self.hidden_states[:actual].copy_(hidden_states)
        if actual < self.budget:
            self.hidden_states[actual:].zero_()
        return self._replay(topology, actual)

    def replay_padded(
        self, source: torch.Tensor, indices: torch.Tensor, topology: Sequence[int]
    ) -> AudioEncoderOutputs:
        """Copy a bounded CNN span; compact/pad it inside the captured body."""
        assert self.gather_source is not None
        assert self.gather_indices is not None and self.host_indices is not None
        if indices.device.type != "cpu" or indices.dtype != torch.int64 or indices.ndim != 1:
            raise ValueError("audio gather indices must be a CPU int64 vector")
        actual = indices.numel()
        if actual == 0 or actual > self.budget or sum(topology) != actual:
            raise ValueError("audio gather graph input and sequence lengths do not match")
        if source.shape[0] > self.source_capacity:
            raise ValueError("CNN span exceeds the captured gather source capacity")
        if bool((indices < 0).any()) or bool((indices >= source.shape[0]).any()):
            raise ValueError("audio gather indices are outside the CNN source span")
        self.gather_source[: source.shape[0]].copy_(source)
        self.host_indices.fill_(self.source_capacity)
        self.host_indices[:actual].copy_(indices)
        # Blocking host copy keeps the reusable CPU tensor live until consumed.
        self.gather_indices.copy_(self.host_indices)
        return self._replay(topology, actual)

    def _replay(self, topology: Sequence[int], actual: int) -> AudioEncoderOutputs:
        assert self.graph is not None and self.output is not None
        assert self.host_mask is not None and self.mask is not None
        topology = tuple(int(length) for length in topology)
        if not topology or any(length <= 0 for length in topology) or sum(topology) != actual or actual > self.budget:
            raise ValueError("audio graph input and sequence lengths do not match")
        if topology != self._mask_topology:
            # Serialized by the pool's lock/stream. Invalidate before updating
            # so a failed copy cannot leave a stale cache hit on the next call.
            self._mask_topology = None
            self.host_mask.fill_(True)
            offset = 0
            for length in topology:
                end = offset + length
                self.host_mask[offset:end, offset:end] = False
                offset = end
            # Keep graph padding and operator alignment padding separate, just
            # like build_audio_attention_mask. Never expose either to real tokens.
            self.host_mask[actual : self.budget, actual : self.budget] = False
            self.host_mask[self.budget :, self.budget :] = False
            self.mask.copy_(self.host_mask)
            self._mask_topology = topology
        self.graph.replay()
        projected, hidden = self.output
        return projected[:actual].clone(), hidden[:actual].clone()


class Qwen3AudioEncoderGraphPool:
    """Capture basis graphs at startup and replay complete attention sequences."""

    def __init__(
        self,
        model: Any,
        device: torch.device,
        budgets: Sequence[int],
        frontend_batches: Sequence[int] = (),
        gather: bool = False,
    ):
        self.model = model
        self.device = device
        self.budgets = tuple(sorted(set(budgets)))
        if type(gather) is not bool:
            raise ValueError("audio_encoder_graph_gather must be a boolean")
        self.gather = gather
        self.gather_chunk_tokens = 0
        if gather:
            if not callable(getattr(model, "_prepare_audio_encoder_gather_inputs", None)):
                raise ValueError("audio_encoder_graph_gather requires the matching vLLM padded CNN input interface")
            tower = model.audio_tower
            self.gather_chunk_tokens = int(tower._get_cnn_output_lengths(torch.tensor([2 * tower.n_window]))[0])
        self.frontend_pool = AudioFrontendGraphPool(model.audio_tower, frontend_batches) if frontend_batches else None
        window = model.audio_tower.get_attention_window_tokens()
        if not self.budgets or any(budget <= 0 for budget in self.budgets):
            raise ValueError("Qwen3-ASR audio graph budgets must be positive")
        self.runners = {
            budget: FixedAudioEncoderGraph(model, budget, device, self.gather_chunk_tokens) for budget in self.budgets
        }
        self._lock = Lock()
        self._stream: Any | None = None
        self._input_ready: Any | None = None
        self._output_ready: Any | None = None
        self._calls = 0
        logger.info(
            "[AUDIO_ENCODER_GRAPH] enabled: sizes=%s window=%d gather_in_graph=%s",
            list(self.budgets),
            window,
            self.gather,
        )

    def capture(self, graph_pool: Any | None = None) -> None:
        if self.frontend_pool is not None:
            self.frontend_pool.capture()
        pool = graph_pool if graph_pool is not None else current_platform.get_global_graph_pool()
        self._stream = torch.npu.Stream()
        self._input_ready = torch.npu.Event()
        self._output_ready = torch.npu.Event()
        with torch.npu.stream(self._stream):
            for budget in self.budgets:
                try:
                    # Gather allocates a captured intermediate. Keep each graph's
                    # private pool alive independently of cross-size replay order.
                    self.runners[budget].capture(None if self.gather else pool)
                except Exception as exc:
                    raise RuntimeError(f"Qwen3-ASR audio graph capture failed at {budget} tokens") from exc
        if self.frontend_pool is not None:
            # Install the frontend after both pools capture successfully.
            self.model.audio_tower._forward_cnn_frontend = self.frontend_pool
        logger.info("[AUDIO_ENCODER_GRAPH] captured sizes=%s gather_in_graph=%s", list(self.budgets), self.gather)

    def _execute_plan(
        self,
        hidden_states: torch.Tensor,
        topology: tuple[int, ...],
        plan: tuple[AudioGraphChunk, ...],
        gather_indices: torch.Tensor | None = None,
    ) -> tuple[AudioEncoderOutputs, list[int], int, int]:
        projected_parts: list[torch.Tensor] = []
        hidden_parts: list[torch.Tensor] = []
        graph_chunks: list[int] = []
        padding = 0
        eager_tokens = 0
        for chunk in plan:
            chunk_topology = topology[chunk.sequence_start : chunk.sequence_end]
            if gather_indices is None:
                chunk_input = hidden_states[chunk.token_start : chunk.token_end]
            else:
                # All scalar reads are from CPU metadata, never the NPU output.
                selected = gather_indices[chunk.token_start : chunk.token_end]
                start, end = int(selected[0]), int(selected[-1]) + 1
                chunk_input = hidden_states[start:end]
                selected = selected - start
            if chunk.budget is None:
                if gather_indices is not None:
                    chunk_input = torch.index_select(chunk_input, 0, selected.to(self.device))
                seq_cpu = torch.tensor(chunk_topology, dtype=torch.int32)
                cu_cpu = torch.tensor([0, *accumulate(chunk_topology)], dtype=torch.int32)
                cu = cu_cpu.to(self.device)
                tower = self.model.audio_tower
                projected, hidden = tower._forward_encoder_body(
                    chunk_input,
                    cu,
                    tower.compute_attn_mask_seqlen(cu),
                    seq_cpu,
                )
                eager_tokens += chunk.actual_tokens
            else:
                runner = self.runners[chunk.budget]
                if gather_indices is None:
                    projected, hidden = runner.replay(chunk_input, chunk_topology)
                else:
                    projected, hidden = runner.replay_padded(chunk_input, selected, chunk_topology)
                graph_chunks.append(chunk.budget)
                padding += chunk.budget - chunk.actual_tokens
            projected_parts.append(projected)
            hidden_parts.append(hidden)
        projected = projected_parts[0] if len(projected_parts) == 1 else torch.cat(projected_parts, dim=0)
        hidden = hidden_parts[0] if len(hidden_parts) == 1 else torch.cat(hidden_parts, dim=0)
        return (projected, hidden), graph_chunks, padding, eager_tokens

    @contextmanager
    def _ordered_stream(self) -> Iterator[None]:
        assert self._stream is not None
        assert self._input_ready is not None
        assert self._output_ready is not None
        with self._lock:
            caller = torch.npu.current_stream()
            self._input_ready.record(caller)
            self._stream.wait_event(self._input_ready)
            with torch.npu.stream(self._stream):
                yield
                self._output_ready.record(self._stream)
            caller.wait_event(self._output_ready)

    @torch.inference_mode()
    def execute(self, mm_kwargs: dict[str, Any]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Return per-audio projected embeddings and normalized encoder features."""
        (projected, hidden), item_lengths = self._execute_packed(mm_kwargs)
        return list(projected.split(item_lengths, dim=0)), list(hidden.split(item_lengths, dim=0))

    def _execute_packed(self, mm_kwargs: dict[str, Any]) -> tuple[AudioEncoderOutputs, list[int]]:
        """Return both packed outputs and their per-audio lengths without extra copies."""
        self._calls += 1
        gather_indices = None
        if self.gather:
            padded, chunk_lengths, sequence_lengths = self.model._prepare_audio_encoder_gather_inputs(mm_kwargs)
            if (
                padded.ndim != 3
                or not padded.is_contiguous()
                or padded.shape[0] != chunk_lengths.numel()
                or padded.shape[1] > self.gather_chunk_tokens
            ):
                raise ValueError("unsupported padded CNN layout for audio gather graph")
            gather_indices = build_audio_gather_indices(chunk_lengths, padded.shape[1])
            hidden_states = padded.view(-1, padded.shape[-1])
            actual_tokens = gather_indices.numel()
        else:
            hidden_states, _, _, sequence_lengths = self.model._prepare_audio_encoder_graph_inputs(mm_kwargs)
            actual_tokens = hidden_states.shape[0]
        if (
            hidden_states.dtype != torch.float16
            or hidden_states.device.type != "npu"
            or not hidden_states.is_contiguous()
            or sequence_lengths.device.type != "cpu"
            or sequence_lengths.dtype != torch.int32
        ):
            raise ValueError("unsupported Qwen3-ASR audio graph input")
        topology = tuple(int(n) for n in sequence_lengths.tolist())
        if sum(topology) != actual_tokens:
            raise ValueError("audio sequence lengths do not match the valid CNN tokens")
        plan = plan_audio_graph_chunks(topology, self.budgets)
        with self._ordered_stream():
            hidden_states.record_stream(torch.npu.current_stream())
            (projected, hidden), graph_chunks, padding, eager_tokens = self._execute_plan(
                hidden_states, topology, plan, gather_indices
            )
        caller = torch.npu.current_stream()
        projected.record_stream(caller)
        hidden.record_stream(caller)

        item_lengths = [spec.output_tokens for spec in self.model.get_encoder_cudagraph_item_specs(mm_kwargs)]
        if sum(item_lengths) != projected.shape[0] or hidden.shape[0] != projected.shape[0]:
            raise ValueError(
                "audio graph outputs do not match per-item token lengths: "
                f"items={item_lengths}, projected={projected.shape[0]}, hidden={hidden.shape[0]}"
            )
        logger.info(
            "[AUDIO_ENCODER_GRAPH] call=%d items=%d item_tokens=%s "
            "actual=%d seq_lens=%s graphs=%s replays=%d "
            "padding=%d eager=%d graph_used=%s graph_hit=%s "
            "gather_in_graph=%s source_rows=%d state=submitted",
            self._calls,
            len(item_lengths),
            item_lengths,
            actual_tokens,
            list(topology),
            graph_chunks,
            len(graph_chunks),
            padding,
            eager_tokens,
            bool(graph_chunks),
            bool(graph_chunks) and eager_tokens == 0,
            self.gather and bool(graph_chunks),
            hidden_states.shape[0],
        )
        return (projected, hidden), item_lengths


def install_qwen3_audio_ctc_compat(model_runner: Any) -> None:
    """Keep the legacy CTC worker's audio tower contract on this instance only."""
    tower = getattr(model_runner.get_model(), "audio_tower", None)
    if not (
        callable(getattr(tower, "_prepare_encoder_body_inputs", None))
        and callable(getattr(tower, "_forward_encoder_body", None))
    ):
        return

    @torch.inference_mode()
    def forward(
        input_features: torch.Tensor,
        feature_lens: torch.Tensor,
        aftercnn_lens: torch.Tensor,
    ) -> torch.Tensor:
        # The CTC RPC consumes this field synchronously on its worker. Clear it
        # before launching work so a failed call cannot expose a previous result.
        tower._ctc_hidden = None
        manager = getattr(model_runner, "encoder_cudagraph_manager", None)
        pool = getattr(manager, "_qwen_audio_pool", None)
        if pool is not None and pool._stream is not None:
            (projected, hidden), _ = pool._execute_packed(
                {"input_audio_features": input_features, "audio_feature_lengths": feature_lens}
            )
        else:
            body_inputs = tower._prepare_encoder_body_inputs(input_features, feature_lens, aftercnn_lens)
            projected, hidden = tower._forward_encoder_body(*body_inputs)
        tower._ctc_hidden = hidden
        return projected

    tower._ctc_hidden = None
    tower.forward = forward
    logger.info("[AUDIO_ENCODER_CTC] legacy dual-output compatibility enabled")
