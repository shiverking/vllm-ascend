# SPDX-License-Identifier: Apache-2.0
"""Check and time a rank-local LeapQuant GDN shard against uncompressed GDN."""

import argparse
import json
from pathlib import Path
from statistics import median, quantiles

import torch
import torch_npu  # noqa: F401
from torch import Tensor

from vllm_ascend.ops.leapquant_native import SERVING_PACKET_BYTES, NativeLeapQuant

HEAD_DIMENSION = 128
FOLD_INTERVAL = 16
PREFILL_TOKENS = 19
PREFIX_TOKEN = 7
SYNTHETIC_HEADS_BY_TP = {1: (16, 32), 4: (4, 12)}


def get_head_counts(config: Path | None, tp: int) -> tuple[int, int]:
    if type(tp) is not int or tp < 1:
        raise ValueError("tensor parallel size must be a positive integer")
    if config is None:
        if tp in SYNTHETIC_HEADS_BY_TP:
            return SYNTHETIC_HEADS_BY_TP[tp]
        raise ValueError(f"supply --model-config for TP={tp}")
    model = json.loads(config.read_text())
    if not isinstance(model, dict):
        raise ValueError("model config must be a JSON object")
    model = model.get("text_config", model)
    if not isinstance(model, dict):
        raise ValueError("text_config must be a JSON object")
    for dimension in ("linear_key_head_dim", "linear_value_head_dim"):
        size = model.get(dimension)
        if type(size) is not int or size != HEAD_DIMENSION:
            raise ValueError(f"{dimension} must be {HEAD_DIMENSION}")
    key_heads = model.get("linear_num_key_heads")
    value_heads = model.get("linear_num_value_heads")
    if any(type(heads) is not int or heads < 1 for heads in (key_heads, value_heads)):
        raise ValueError("GDN head counts must be positive integers")
    if key_heads % tp or value_heads % tp:
        raise ValueError("GDN head counts must be divisible by tensor parallel size")
    if value_heads % key_heads:
        raise ValueError("GDN requires an integral ratio of value to key heads")
    return key_heads // tp, value_heads // tp


def make_inputs(
    steps: int, batch: int, key_heads: int, value_heads: int, seed: int
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    rng = torch.Generator(device="cpu").manual_seed(seed)
    key_shape = (steps, batch, key_heads, HEAD_DIMENSION)
    value_shape = (steps, batch, value_heads, HEAD_DIMENSION)
    gate_shape = (steps, batch, value_heads)
    q = torch.nn.functional.normalize(torch.randn(key_shape, generator=rng), dim=-1).bfloat16()
    k = torch.nn.functional.normalize(torch.randn(key_shape, generator=rng), dim=-1).bfloat16()
    v = torch.randn(value_shape, generator=rng).bfloat16()
    beta = torch.rand(gate_shape, generator=rng).bfloat16()
    # Span fast forget gates and near-zero gates that retain state across folds.
    g = -torch.rand(gate_shape, generator=rng) * torch.logspace(-3, -0.5, value_heads)
    return q, k, v, beta, g


def reference_step(state: Tensor, q: Tensor, k: Tensor, v: Tensor, beta: Tensor, g: Tensor) -> Tensor:
    """Update FP32 [batch, value_heads, value_dim, key_dim] state in-place."""
    grouped_heads = v.shape[1] // q.shape[1]
    q = q.float().repeat_interleave(grouped_heads, dim=1) * HEAD_DIMENSION**-0.5
    k = k.float().repeat_interleave(grouped_heads, dim=1)
    state.mul_(g.exp()[..., None, None])
    prediction = (state @ k.unsqueeze(-1)).squeeze(-1)
    delta = (v.float() - prediction) * beta.float().unsqueeze(-1)
    state.add_(delta.unsqueeze(-1) * k.unsqueeze(-2))
    return (state @ q.unsqueeze(-1)).squeeze(-1).bfloat16()


def assert_accuracy(label: str, actual: Tensor, expected: Tensor, tolerance: float) -> None:
    actual, expected = actual.float().cpu(), expected.float().cpu()
    error = actual - expected
    normalized_rmse = error.norm() / expected.norm().clamp_min(1e-10)
    print(f"  {label}: normalized RMSE={normalized_rmse:.5%}, max |error|={error.abs().max():.6g}")
    if not torch.isfinite(actual).all() or normalized_rmse > tolerance:
        raise AssertionError(f"{label} exceeded the relative RMSE limit of {tolerance:.2%}")


def check_accuracy(
    op: NativeLeapQuant,
    device: torch.device,
    batch: int,
    heads: tuple[int, int],
    steps: int,
    tolerance: float,
    *,
    check_graph: bool,
) -> None:
    key_heads, value_heads = heads
    print(f"Accuracy, batch={batch}, tokens={steps}:")
    state = torch.zeros(batch, value_heads, HEAD_DIMENSION, HEAD_DIMENSION)
    prefill = make_inputs(PREFILL_TOKENS, batch, key_heads, value_heads, seed=42)
    for inputs in zip(*prefill, strict=True):
        reference_step(state, *inputs)

    packet = torch.empty((batch + 2, value_heads, SERVING_PACKET_BYTES), dtype=torch.uint8, device=device)
    indices = torch.arange(batch - 1, -1, -1, dtype=torch.int32, device=device)
    has_state = torch.ones(batch, dtype=torch.bool, device=device)
    op.encode_state(state.to(device), packet, indices)
    encoded = op.export_state(packet, indices, has_state)
    assert_accuracy("prefill state", encoded, state, tolerance)

    layout_packet = torch.empty_like(packet)
    op.encode_state(state.transpose(-1, -2).contiguous().to(device), layout_packet, indices, prefill_layout=True)
    layout_export = op.export_state(layout_packet, indices, has_state, prefill_layout=True)
    torch.testing.assert_close(layout_export.transpose(-1, -2), encoded, rtol=0, atol=0)
    has_state[0] = False
    masked = op.export_state(packet, indices, has_state)
    torch.testing.assert_close(masked[0], torch.zeros_like(masked[0]), rtol=0, atol=0)
    torch.testing.assert_close(masked[1:], encoded[1:], rtol=0, atol=0)
    has_state[0] = True

    decode_inputs = make_inputs(steps, batch, key_heads, value_heads, seed=43)
    decode_inputs_npu = [tensor.to(device) for tensor in decode_inputs]
    snapshot = None
    prefix_state = None
    outputs = []
    expected_outputs = []
    for token, inputs_ref in enumerate(zip(*decode_inputs, strict=True), start=1):
        expected_outputs.append(reference_step(state, *inputs_ref))
        outputs.append(op.decode(*(tensor[token - 1] for tensor in decode_inputs_npu), packet, indices))
        if token == PREFIX_TOKEN:
            snapshot = packet[batch - 1].clone()
            prefix_state = state[:1].clone()
        if token in (FOLD_INTERVAL - 1, FOLD_INTERVAL, FOLD_INTERVAL + 1, steps):
            exported = op.export_state(packet, indices, has_state)
            assert_accuracy(f"export after token {token}", exported, state, tolerance)

    assert_accuracy("all decode outputs", torch.stack(outputs), torch.stack(expected_outputs), tolerance)
    original = op.export_state(packet, indices, has_state)

    # Copy the old state with its pending log records into an independent cache block.
    assert snapshot is not None and prefix_state is not None
    branch_slot = batch
    packet[branch_slot].copy_(snapshot)
    branch_indices = torch.tensor([branch_slot], dtype=torch.int32, device=device)
    assert_accuracy(
        "restored prefix",
        op.export_state(packet, branch_indices, has_state[:1]),
        prefix_state,
        tolerance,
    )
    branch_inputs = tuple(tensor[0] for tensor in make_inputs(1, 1, key_heads, value_heads, seed=44))
    branch_expected = reference_step(prefix_state, *branch_inputs)
    branch_output = op.decode(*(tensor.to(device) for tensor in branch_inputs), packet, branch_indices)
    assert_accuracy("decode from restored prefix", branch_output, branch_expected, tolerance)
    torch.testing.assert_close(op.export_state(packet, indices, has_state), original, rtol=0, atol=0)

    # Capture padding slots must return zeros and leave cache blocks unchanged.
    padded_indices = indices.clone()
    padded_indices[0] = -1
    padded_output = op.decode(*(tensor[0] for tensor in decode_inputs_npu), packet, padded_indices)
    torch.testing.assert_close(padded_output[0], torch.zeros_like(padded_output[0]), rtol=0, atol=0)
    original_prefix = op.export_state(packet, indices[:1], has_state[:1])
    torch.testing.assert_close(original_prefix[0], original[0], rtol=0, atol=0)

    if check_graph:
        graph_packet = packet.clone()
        graph_indices = padded_indices.clone()
        if batch == 1:
            graph_indices.copy_(indices)
        inputs = list(zip(*(tensor[:FOLD_INTERVAL] for tensor in decode_inputs_npu), strict=True))
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            captured = [op.decode(*token_inputs, graph_packet, graph_indices) for token_inputs in inputs]
        graph_packet.copy_(packet)
        graph.replay()
        eager = [op.decode(*token_inputs, packet, graph_indices) for token_inputs in inputs]
        torch.testing.assert_close(torch.stack(captured), torch.stack(eager), rtol=0, atol=0)
        torch.testing.assert_close(graph_packet[:batch], packet[:batch], rtol=0, atol=0)
        print("  graph replay matched eager output and packet bytes")


def time_decode(decode, warmup: int, iterations: int) -> tuple[float, float, float]:
    for _ in range(warmup):
        decode()
    torch.npu.synchronize()
    # Record asynchronous device timestamps to avoid host synchronization per step.
    events = [torch.npu.Event(enable_timing=True) for _ in range(iterations + 1)]
    events[0].record()
    for event in events[1:]:
        decode()
        event.record()
    torch.npu.synchronize()
    samples = [start.elapsed_time(end) * 1000 for start, end in zip(events[:-1], events[1:], strict=True)]
    folds = [sample for token, sample in enumerate(samples, start=warmup + 1) if token % FOLD_INTERVAL == 0]
    return median(samples), quantiles(samples, n=20)[-1], median(folds)


def time_graph(operation, warmup: int, iterations: int) -> float:
    """Measure per-operation device time across multi-operation graph replays."""
    for _ in range(warmup):
        operation()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        # Keep output buffers alive until all graph replays have completed.
        outputs = [operation() for _ in range(FOLD_INTERVAL)]
    graph.replay()
    torch.npu.synchronize()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    replays = iterations // FOLD_INTERVAL
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / (replays * len(outputs))


def benchmark_decode(
    op: NativeLeapQuant,
    device: torch.device,
    batch: int,
    heads: tuple[int, int],
    warmup: int,
    iterations: int,
    baseline,
    timing: str,
) -> None:
    key_heads, value_heads = heads
    q, k, v, beta, g = (tensor[0].to(device) for tensor in make_inputs(1, batch, key_heads, value_heads, seed=45))
    packet = torch.empty((batch, value_heads, SERVING_PACKET_BYTES), dtype=torch.uint8, device=device)
    indices = torch.arange(batch, dtype=torch.int32, device=device)
    lengths = torch.cat((torch.zeros(1, dtype=torch.int32, device=device), torch.ones_like(indices)))
    state = torch.zeros(batch, value_heads, HEAD_DIMENSION, HEAD_DIMENSION, dtype=torch.float32, device=device)
    op.encode_state(state, packet, indices)

    def leapquant():
        return op.decode(q, k, v, beta, g, packet, indices)

    def uncompressed():
        return baseline(
            query=q,
            key=k,
            value=v,
            beta=beta,
            g=g,
            state=state,
            scale=HEAD_DIMENSION**-0.5,
            actual_seq_lengths=lengths,
            ssm_state_indices=indices,
        )

    if timing == "graph":
        leapquant_time = time_graph(leapquant, warmup, iterations)
        print(f"Graph decode, batch={batch}: LeapQuant mean={leapquant_time:.2f} us per decode step")
        if baseline is not None:
            baseline_time = time_graph(uncompressed, warmup, iterations)
            print(
                f"  FP32 state baseline mean={baseline_time:.2f} us per decode step, "
                f"speedup={baseline_time / leapquant_time:.2f}x"
            )
        return

    p50, p95, fold = time_decode(leapquant, warmup, iterations)
    print(f"Eager decode, batch={batch}: LeapQuant p50={p50:.2f} us, p95={p95:.2f} us, fold p50={fold:.2f} us")
    if baseline is not None:
        baseline_p50, baseline_p95, _ = time_decode(uncompressed, warmup, iterations)
        print(
            f"  FP32 state baseline p50={baseline_p50:.2f} us, "
            f"p95={baseline_p95:.2f} us, p50 speedup={baseline_p50 / p50:.2f}x"
        )


def benchmark_prefill_layout(
    op: NativeLeapQuant,
    device: torch.device,
    batch: int,
    value_heads: int,
    warmup: int,
    iterations: int,
    timing: str,
) -> None:
    state = torch.randn(batch, value_heads, HEAD_DIMENSION, HEAD_DIMENSION, dtype=torch.float32).to(device)
    packet = torch.empty((batch, value_heads, SERVING_PACKET_BYTES), dtype=torch.uint8, device=device)
    indices = torch.arange(batch, dtype=torch.int32, device=device)
    mask = torch.ones(batch, dtype=torch.bool, device=device)

    def latency(operation) -> float:
        if timing == "graph":
            return time_graph(operation, warmup, iterations)
        return time_decode(operation, warmup, iterations)[0]

    def encode_unfused():
        op.encode_state(state.transpose(-1, -2).contiguous(), packet, indices)

    def export_unfused():
        return op.export_state(packet, indices, mask).transpose(-1, -2).contiguous()

    def encode_fused():
        op.encode_state(state, packet, indices, prefill_layout=True)

    def export_fused():
        return op.export_state(packet, indices, mask, prefill_layout=True)

    print(f"Prefill layout, {timing}, batch={batch}:")
    for label, encode, export in (
        ("Transpose and codec", encode_unfused, export_unfused),
        ("Fused layout codec", encode_fused, export_fused),
    ):
        encode()
        print(f"  {label}: encode={latency(encode):.2f} us, export={latency(export):.2f} us")


def get_baseline(extension: Path | None):
    if extension is not None:
        torch.ops.load_library(extension)
    else:
        from vllm_ascend.utils import enable_custom_op

        if not enable_custom_op():
            raise RuntimeError("Install vLLM Ascend custom ops, provide --baseline-extension, or use --native-only")
    return torch.ops._C_ascend.npu_recurrent_gated_delta_rule


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, help="Read GDN geometry from a model's config.json.")
    parser.add_argument("--tp", type=int, default=4, help="Tensor parallel size used to compute the local head counts.")
    parser.add_argument("--device", type=int, default=0, help="Rank-local device ID within the visible device list.")
    parser.add_argument("--cores", type=int, default=40)
    parser.add_argument("--accuracy-batches", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 3, 4, 8, 16, 32])
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--tolerance", type=float, default=0.03, help="Maximum normalized RMSE against FP32 GDN.")
    parser.add_argument("--warmup", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=128)
    parser.add_argument(
        "--timing",
        choices=("eager", "graph"),
        default="eager",
        help="Measure eager stream spacing or graph replay latency per decode step.",
    )
    parser.add_argument("--baseline-extension", type=Path, help="Path to an existing vllm_ascend_C shared library.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--accuracy-only", action="store_true")
    mode.add_argument("--prefill-layout-only", action="store_true", help="Time both prefill layout paths.")
    parser.add_argument("--native-only", action="store_true", help="Skip the uncompressed NPU latency baseline.")
    args = parser.parse_args()
    if (
        args.steps <= FOLD_INTERVAL
        or args.iterations < FOLD_INTERVAL
        or args.warmup < 0
        or min(args.accuracy_batches + args.batch_sizes) < 1
        or args.tolerance <= 0
    ):
        parser.error("require steps > 16, iterations >= 16, warmup >= 0, and positive batch sizes and tolerance")
    try:
        heads = get_head_counts(args.model_config, args.tp)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    torch.set_num_threads(1)
    device = torch.device("npu", args.device)
    torch.npu.set_device(device)
    op = NativeLeapQuant(str(args.library), args.cores, key_heads=heads[0], value_heads=heads[1])
    print(f"{device}, TP{args.tp} shard, key/value heads={heads}, cores={args.cores}")
    for batch in args.accuracy_batches:
        check_accuracy(op, device, batch, heads, args.steps, args.tolerance, check_graph=args.timing == "graph")
    if args.prefill_layout_only:
        for batch in args.batch_sizes:
            benchmark_prefill_layout(op, device, batch, heads[1], args.warmup, args.iterations, args.timing)
    elif not args.accuracy_only:
        baseline = None if args.native_only else get_baseline(args.baseline_extension)
        for batch in args.batch_sizes:
            benchmark_decode(op, device, batch, heads, args.warmup, args.iterations, baseline, args.timing)


if __name__ == "__main__":
    main()
