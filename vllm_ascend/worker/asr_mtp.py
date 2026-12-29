# SPDX-License-Identifier: Apache-2.0
"""Pack MTP5 history and return only verified target tokens to the scheduler."""

import torch
from vllm.logger import logger

from vllm_ascend import envs
from vllm_ascend.worker.asr_mtp_weights import load_mtp_weights

# int32 offsets shared with asr_layout in csrc/qwen3_asr/launch.h.
_REQUESTS = 80
_HEADS = 5
_ROWS = _REQUESTS * 16
_STRIDE = 96
_CONTEXT = 256
_STARTS = 8 + 3 * _ROWS
_HISTORY = _STARTS + ((_REQUESTS + 1 + 7) & ~7)
_BASES = _HISTORY + 2 * _REQUESTS
_IDS = _BASES + _REQUESTS
# The device stops writing subsequent heads after either of these IDs.
_EOS = (151643, 151645)


class ASRMTP:
    output_size = _ROWS + _HEADS * _STRIDE
    max_context = _CONTEXT

    def __init__(self, runner, weights, pack):
        self.window = envs.VLLM_ASCEND_ASR_MTP_WINDOW
        if not 1 <= self.window <= _CONTEXT:
            raise ValueError("VLLM_ASCEND_ASR_MTP_WINDOW must be in [1, 256]")
        matrices, norms, head, lookup = load_mtp_weights(
            envs.VLLM_ASCEND_ASR_MTP_PATH,
            runner.model,
            pack,
            envs.VLLM_ASCEND_ASR_MTP_VOCAB,
            runner.vllm_config.model_config.model,
        )
        if head is None:
            head = weights[3]
            lookup = torch.arange(151936, dtype=torch.int32, device=head.device)
        self.weights = (*weights, matrices, norms, head, lookup)
        self.vocab = lookup.numel()
        self.history = {}
        self.first_proposal = True
        logger.info(
            "Qwen3-ASR fused MTP5 enabled: dtype=%s draft_vocab=%d window=%d rollback=%s",
            matrices.dtype, self.vocab, self.window, runner.drafter.rollback,
        )

    def prune(self, requests):
        for key in tuple(self.history):
            if key not in requests:
                del self.history[key]

    @staticmethod
    def extra_size(n):
        return _IDS + n * _CONTEXT

    def prepare(self, spec, batch, order, fresh, counts, decodes):
        """Point each packed row at its own history, including after batch reordering."""
        coords = spec[8:_STARTS].reshape(3, _ROWS)
        starts = spec[_STARTS:_HISTORY]
        pointers = spec[_HISTORY:_BASES].view("int64")
        ids = spec[_IDS:].reshape(len(order), _CONTEXT)
        first = 0
        for row, i in enumerate(order):
            key = batch.req_ids[i]
            pos = int(batch.num_computed_tokens_cpu[i])
            length = pos + counts[i]
            # After fallback or preemption only the newly computed suffix is valid.
            entry = self.history.get(key)
            if pos == 0 or entry is None or entry[1] != pos:
                entry = (self.weights[0].new_empty((_CONTEXT, 2048)), pos, pos)
                self.history[key] = entry
            spec[_BASES + row] = entry[2]
            pointers[row] = entry[0].data_ptr()
            starts[row] = first
            ids[row, :length] = batch.token_ids_cpu[i, :length]
            if row < fresh:
                coords[:, first] = i, length - 1, ids[row, length - 1]
                first += 1
            else:
                first += counts[i]
        for row, values in enumerate(decodes, fresh):
            coords[:, row] = values
        starts[len(order)] = first
        # Native rollback uses decode verification, never a prefill suffix.
        spec[:5] = first, _HEADS, self.window, self.vocab, 0

    @staticmethod
    def unpack(output, rows, n):
        # A single D2H holds all target argmaxes and all five proposals.
        cpu = output.cpu().numpy()
        return cpu[:rows].tolist(), cpu[_ROWS:].reshape(_HEADS, _STRIDE)[:, :n].tolist()

    def propose(self, runner, sampled, order, heads):
        """Prefer a valid native rollback, otherwise use the fused neural proposals."""
        batch = runner.input_batch
        drafts = runner.drafter.propose(sampled)
        for row, i in enumerate(order):
            key = batch.req_ids[i]
            if not sampled[i] or key in batch.spec_decode_unsupported_reqs:
                continue
            req = runner.requests[key]
            params = req.sampling_params
            # Bookkeeping already appended the accepted prefix and target token.
            # The final target token is the input to the next decode step.
            length = req.num_prompt_tokens + len(req.output_token_ids) - 1
            states, _, base = self.history[key]
            self.history[key] = states, length, base
            if drafts[i]:
                continue
            last = sampled[i][-1]
            if last in _EOS or last == params.eos_token_id or last in params.stop_token_ids:
                continue
            # Reserve space for both the next input and a correction/bonus.
            limit = min(_HEADS, _CONTEXT - length - 1, runner.max_model_len - length - 2)
            if params.max_tokens is not None:
                limit = min(limit, params.max_tokens - len(req.output_token_ids) - 1)
            for depth in range(limit):
                token = heads[depth][row]
                if not 0 <= token < batch.vocab_size:
                    raise RuntimeError("Invalid fused Qwen3-ASR MTP5 token ID")
                drafts[i].append(token)
                if token in _EOS or token == params.eos_token_id or token in params.stop_token_ids:
                    break
            if self.first_proposal and drafts[i]:
                logger.info("Qwen3-ASR MegaKernel MTP5 proposed %d tokens", len(drafts[i]))
                self.first_proposal = False
        return drafts
