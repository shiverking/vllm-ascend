from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.worker.qwen3_audio_encoder_graph import (
    FixedAudioEncoderGraph,
    Qwen3AudioEncoderGraphPool,
    install_qwen3_audio_ctc_compat,
    plan_audio_graph_chunks,
)


def _encoder_outputs(states):
    hidden = states + 1
    projected = torch.cat((hidden, hidden + 2), dim=-1)
    return projected, hidden


def _mock_audio_model():
    tower = SimpleNamespace(
        ln_post=SimpleNamespace(normalized_shape=(2,)),
        get_attention_window_tokens=lambda: 4,
        compute_attn_mask_seqlen=lambda cu: None,
        _forward_encoder_body=Mock(side_effect=lambda states, *_: _encoder_outputs(states)),
    )
    return SimpleNamespace(audio_tower=tower)


def _capture_on_cpu(monkeypatch, runner):
    def replay():
        for buffer, value in zip(runner.output, runner._forward()):
            buffer.copy_(value)

    graph = SimpleNamespace(replay=replay)
    npu = SimpleNamespace(NPUGraph=lambda: graph, graph=lambda *args, **kwargs: nullcontext(), synchronize=lambda: None)
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    runner.capture(graph_pool=None)


@pytest.mark.parametrize("gather", [False, True])
@torch.inference_mode()
def test_audio_graph_replay_retains_both_valid_outputs(monkeypatch, gather):
    model = _mock_audio_model()
    runner = FixedAudioEncoderGraph(model, 4, torch.device("cpu"), gather_chunk_tokens=2 if gather else 0)
    _capture_on_cpu(monkeypatch, runner)
    states = torch.arange(6, dtype=torch.float16).reshape(3, 2)
    source_indices = torch.tensor([0, 2], dtype=torch.int64)

    def replay(input_states):
        if gather:
            return runner.replay_padded(input_states, source_indices, (2,))
        return runner.replay(input_states[:2], (2,))

    first = replay(states)
    second = replay(states + 10)
    expected = _encoder_outputs(states[source_indices] if gather else states[:2])

    for previous, current, reference, buffer in zip(first, second, expected, runner.output):
        torch.testing.assert_close(previous, reference)
        torch.testing.assert_close(current, reference + 10)
        assert previous.untyped_storage().data_ptr() != buffer.untyped_storage().data_ptr()


@torch.inference_mode()
def test_audio_graph_plan_preserves_order_for_graph_and_eager_chunks(monkeypatch):
    model = _mock_audio_model()
    pool = Qwen3AudioEncoderGraphPool(model, torch.device("cpu"), [4])
    _capture_on_cpu(monkeypatch, pool.runners[4])
    topology = (2, 7, 1)
    states = torch.arange(2 * sum(topology), dtype=torch.float16).reshape(-1, 2)

    (projected, hidden), graphs, padding, eager = pool._execute_plan(
        states, topology, plan_audio_graph_chunks(topology, pool.budgets)
    )

    expected_projected, expected_hidden = _encoder_outputs(states)
    torch.testing.assert_close(projected, expected_projected)
    torch.testing.assert_close(hidden, expected_hidden)
    assert (graphs, padding, eager) == ([4, 4], 5, 7)
    eager_call = next(call for call in model.audio_tower._forward_encoder_body.call_args_list if len(call.args[0]) == 7)
    assert eager_call.args[3].tolist() == [7]


def test_audio_graph_pool_splits_both_outputs_per_item(monkeypatch):
    model = _mock_audio_model()
    pool = Qwen3AudioEncoderGraphPool(model, torch.device("cpu"), [4])
    projected, hidden = _encoder_outputs(torch.arange(12, dtype=torch.float16).reshape(6, 2))
    states = Mock(dtype=torch.float16, device=SimpleNamespace(type="npu"), shape=(6, 2))
    model._prepare_audio_encoder_graph_inputs = Mock(
        return_value=(states, None, None, torch.tensor([2, 1, 3], dtype=torch.int32))
    )
    model.get_encoder_cudagraph_item_specs = Mock(
        return_value=[SimpleNamespace(output_tokens=3), SimpleNamespace(output_tokens=3)]
    )
    monkeypatch.setattr(pool, "_ordered_stream", nullcontext)
    monkeypatch.setattr(pool, "_execute_plan", Mock(return_value=((projected, hidden), [4, 4], 2, 0)))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda: None), raising=False)
    record_stream = Mock()
    monkeypatch.setattr(torch.Tensor, "record_stream", record_stream)

    projected_items, hidden_items = pool.execute({})

    states.record_stream.assert_called_once_with(None)
    assert record_stream.call_count == 2
    assert len(projected_items) == len(hidden_items) == 2
    for items, whole in ((projected_items, projected), (hidden_items, hidden)):
        torch.testing.assert_close(items[0], whole[:3])
        torch.testing.assert_close(items[1], whole[3:])


@pytest.mark.parametrize("pool_state", ["disabled", "uncaptured", "captured"])
def test_legacy_ctc_tower_returns_projection_and_exposes_current_hidden(pool_state):
    model = _mock_audio_model()
    tower = model.audio_tower
    states = torch.arange(12, dtype=torch.float16).reshape(6, 2)
    lengths = torch.tensor([20, 20], dtype=torch.long)
    aftercnn_lens = torch.tensor([3, 3], dtype=torch.long)
    tower._prepare_encoder_body_inputs = Mock(return_value=(states, None, None, None))
    expected_projected, expected_hidden = _encoder_outputs(states)
    pool = Mock(_stream=object() if pool_state == "captured" else None)
    pool._execute_packed.return_value = (expected_projected, expected_hidden), [3, 3]
    runner = SimpleNamespace(get_model=lambda: model, encoder_cudagraph_manager=None)
    install_qwen3_audio_ctc_compat(runner)
    if pool_state != "disabled":
        runner.encoder_cudagraph_manager = SimpleNamespace(_qwen_audio_pool=pool)

    assert tower._ctc_hidden is None
    projected = tower.forward(states, feature_lens=lengths, aftercnn_lens=aftercnn_lens)
    torch.testing.assert_close(projected, expected_projected)
    torch.testing.assert_close(tower._ctc_hidden, expected_hidden)

    if pool_state == "captured":
        pool._execute_packed.assert_called_once_with({"input_audio_features": states, "audio_feature_lengths": lengths})
        tower._prepare_encoder_body_inputs.assert_not_called()
        tower._forward_encoder_body.assert_not_called()
        assert tower._ctc_hidden is expected_hidden  # No split or concatenation.
        failing_path = pool._execute_packed
    else:
        pool._execute_packed.assert_not_called()
        tower._prepare_encoder_body_inputs.assert_called_once_with(states, lengths, aftercnn_lens)
        tower._forward_encoder_body.assert_called_once_with(states, None, None, None)
        failing_path = tower._forward_encoder_body

    failing_path.side_effect = RuntimeError("encoder failure")
    with pytest.raises(RuntimeError, match="encoder failure"):
        tower.forward(states, lengths, aftercnn_lens)
    assert tower._ctc_hidden is None
