# SPDX-License-Identifier: Apache-2.0
"""Synchronous speculative scheduling bridge for the Qwen3-ASR MegaKernel."""

import torch
from vllm.logger import logger

from vllm_ascend import envs
from vllm_ascend.worker.asr_mtp_weights import load_mtp_weights

# Fixed metadata and output strides shared with csrc/qwen3_asr/mtp.h.
_ROWS = 480
_STRIDE = 96
_PREFIX = 1776
_LIMIT = 256
_EOS = (151643, 151645)


class ASRMTP:
    max_rows = _ROWS
    output_size = _ROWS + 5 * _STRIDE

    def __init__(self, runner, weights, pack):
        cfg = runner.vllm_config
        self.width = cfg.speculative_config.num_speculative_tokens
        self.depth = min(5, self.width)
        self.window = envs.VLLM_ASCEND_ASR_MTP_WINDOW
        if not 1 <= self.width <= 12 or not 1 <= self.window <= _LIMIT:
            raise ValueError("ASR MTP requires verification width 1..12 and draft window 1..256")
        matrices, norms, head, lookup = load_mtp_weights(
            envs.VLLM_ASCEND_ASR_MTP_PATH, runner.model, pack, envs.VLLM_ASCEND_ASR_MTP_VOCAB, cfg.model_config.model
        )
        if head is None:
            head = weights[3]
            lookup = torch.arange(151936, dtype=torch.int32, device=head.device)
        self.weights = (*weights, matrices, norms, head, lookup)
        self.vocab = lookup.numel()
        self.history = {}
        logger.info(
            "Qwen3-ASR fused MTP5: depth=%d draft_vocab=%d window=%d checkpoint=%s",
            self.depth, self.vocab, self.window, envs.VLLM_ASCEND_ASR_MTP_PATH,
        )

    def prune(self, runner):
        for key in tuple(self.history):
            if key not in runner.requests:
                del self.history[key]

    def can_verify(self, size, drafts):
        return 1 <= size <= self.depth + 1 and size == len(drafts) + 1

    @staticmethod
    def extra_size(n):
        return _PREFIX + n * _LIMIT

    def prepare(self, spec, batch, prompts, decodes, counts):
        # Prepend the hidden states for all prefill suffix positions. KV
        # addressing still uses one physical prompt per fresh request.
        order = [p[0] for p in prompts] + [d[0] for d in decodes]
        coords = spec[8 : 8 + 3 * _ROWS].reshape(3, _ROWS)
        starts = spec[1448:1536]
        pointers = spec[1536:1696].view("int64")
        ids = spec[_PREFIX:].reshape(len(order), _LIMIT)
        first = physical = 0
        for row, i in enumerate(order):
            key = batch.req_ids[i]
            pos = int(batch.num_computed_tokens_cpu[i])
            length = pos + counts[i]
            # A preemption or a fallback step can discard hidden states.
            # Restart this draft suffix from the first available anchor.
            if not pos or key not in self.history or self.history[key][1] != pos:
                self.history[key] = (self.weights[0].new_empty((_LIMIT, 2048)), pos, pos)
            spec[1696 + row] = self.history[key][2]
            pointers[row] = self.history[key][0].data_ptr()
            ids[row, :length] = batch.token_ids_cpu[i, :length]
            starts[row] = first
            begin = pos if pos else len(prompts[row][1]) - 1
            end = physical + (counts[i] if pos else 1)
            coords[0, physical:end] = i
            physical = end
            for j in range(begin, length):
                coords[1, first] = j
                coords[2, first] = ids[row, j]
                first += 1
        starts[len(order)] = first
        spec[:5] = first, self.depth, self.window, self.vocab, first - physical
        return order

    def finish(self, runner, scheduled, output, order):
        # One D2H for the target argmaxes and all following proposals. Only the
        # verified prefix and its correction/bonus go into the sampling buffer.
        # Convert only live rows, leaving gaps between head outputs on device
        # cache line boundaries. Avoid creating hundreds of unused Python ints.
        cpu = output.cpu().numpy()
        used = len(order) + sum(map(len, scheduled.scheduled_spec_decode_tokens.values()))
        result = cpu[:used].tolist()
        proposals = cpu[_ROWS:].reshape(5, _STRIDE)[: self.depth, : len(order)].tolist()
        batch = runner.input_batch
        accepted = torch.full((len(order), self.width + 1), -1, dtype=torch.int32, device="cpu")
        tokens = accepted.numpy()
        next_drafts = [[] for _ in order]
        first = 0
        for row, i in enumerate(order):
            key = batch.req_ids[i]
            guesses = scheduled.scheduled_spec_decode_tokens.get(key, ())
            count = 1
            for guess in guesses:
                if result[first + count - 1] != guess:
                    break
                count += 1
            verified = result[first : first + count]
            first += len(guesses) + 1
            for j, token in enumerate(verified):
                tokens[i, j] = token
                if token in _EOS:
                    break
            else:
                pos = int(batch.num_computed_tokens_cpu[i])
                # A prefill suffix is speculative too. Only the verified
                # prefix may become an anchor for the next neural proposal.
                length = pos + count if pos else scheduled.num_scheduled_tokens[key] - len(guesses) + count - 1
                self.history[key] = (self.history[key][0], length, self.history[key][2])
                for d in range(min(self.depth, _LIMIT - length - 1, runner.max_model_len - length - 1)):
                    draft = proposals[d][row]
                    next_drafts[i].append(draft)
                    if draft in _EOS:
                        break
        # The ngram scheduler protocol transports these lists. The proposals
        # themselves came from the neural heads in the very same device launch.
        runner._draft_token_ids = next_drafts
        runner._copy_draft_token_ids_to_cpu(scheduled)
        return accepted
