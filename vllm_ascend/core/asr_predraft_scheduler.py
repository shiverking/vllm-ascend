# SPDX-License-Identifier: Apache-2.0
"""First-pass verification of streaming Qwen3-ASR shadow predictions."""

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler

# The packed target projection has one row per request plus one per guess.
_VERIFY_ROWS = 480
_PREDRAFT_LIMIT = 12
_CONTEXT = 256
_VOCAB = 151936


class ASRPredraftScheduler(Scheduler):
    """Use vLLM's priority queue for waiting shadows and keep running work intact."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The ngram transport normally reserves no lookahead. Reserve KV before
        # admission, including when a prediction crosses a physical page.
        self._predraft_limit = min(_PREDRAFT_LIMIT, self.num_spec_tokens)
        self.num_lookahead_tokens = max(self.num_lookahead_tokens, self._predraft_limit)

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        if scheduler_output.scheduled_new_reqs:
            self._schedule_predrafts(scheduler_output)
        # Advance by prompt + guesses. vLLM's normal update_from_output rolls
        # back the rejected suffix and only appends the verified output.
        super()._update_after_schedule(scheduler_output)

    def _schedule_predrafts(self, output: SchedulerOutput) -> None:
        counts = output.num_scheduled_tokens
        drafts = output.scheduled_spec_decode_tokens
        budget = min(
            self.max_num_scheduled_tokens - output.total_num_scheduled_tokens,
            _VERIFY_ROWS - len(counts) - sum(map(len, drafts.values())),
        )
        for item in output.scheduled_new_reqs:
            if budget <= 0:
                break
            params = item.sampling_params
            if params is None or not params.extra_args or params.temperature != 0:
                continue
            candidates = params.extra_args.get("asr_predraft_ids")
            if not isinstance(candidates, list) or not candidates:
                continue
            key = item.req_id
            prompt = counts[key]
            # Skip prefix hits, partial prefills, resumed rows and requests
            # whose current step already carries a speculative suffix.
            if (
                item.num_computed_tokens
                or not item.prompt_token_ids
                or prompt != len(item.prompt_token_ids)
                or len(item.block_ids) != 1
                or key in drafts
            ):
                continue
            limit = min(
                budget,
                self._predraft_limit,
                len(item.block_ids[0]) * self.block_size - prompt,
                _CONTEXT - prompt,
                self.max_model_len - prompt - 1,
                self.requests[key].max_tokens - 1,
            )
            if limit <= 0:
                continue
            ids = candidates[:limit]
            if any(type(token) is not int or not 0 <= token < _VOCAB for token in ids):
                continue
            drafts[key] = ids
            counts[key] += len(ids)
            output.total_num_scheduled_tokens += len(ids)
            budget -= len(ids)
