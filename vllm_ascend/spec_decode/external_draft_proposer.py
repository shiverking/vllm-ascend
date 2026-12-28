# SPDX-License-Identifier: Apache-2.0
"""One-shot rollback proposals from the streaming Qwen3-ASR frontend."""

from vllm.logger import logger


class AscendExternalDraftProposer:
    """Use the unstable tail exactly once, after sampling the first token.

    The 310P frontend already omits the first token from its draft. Index the
    cached request by ID after bookkeeping so batch compaction, chunked
    prefills and reused slots cannot replay another utterance's suffix.
    """

    def __init__(self, vllm_config, runner=None):
        # vLLM constructs the class before the NPU runner binds the actual batch.
        self.runner = runner
        self.width = vllm_config.speculative_config.num_speculative_tokens
        if runner is not None:
            if runner.use_async_scheduling:
                raise ValueError("ASR rollback requires async_scheduling=False")
            logger.info("Qwen3-ASR rollback enabled: external draft, max %d tokens", self.width)

    def load_model(self, *args, **kwargs):
        pass

    def dummy_run(self, *args, **kwargs):
        pass

    def propose(self, sampled_token_ids: list[list[int]], *args, **kwargs) -> list[list[int]]:
        drafts: list[list[int]] = [[] for _ in sampled_token_ids]
        if self.runner is None:
            return drafts
        batch = self.runner.input_batch
        for i, tokens in enumerate(sampled_token_ids):
            if len(tokens) != 1:
                continue
            req = self.runner.requests[batch.req_ids[i]]
            if len(req.output_token_ids) != 1:
                continue
            params = req.sampling_params
            if params is None or not params.extra_args or params.temperature != 0:
                continue
            ids = params.extra_args.get("ascend_external_draft")
            if not isinstance(ids, (list, tuple)) or not ids:
                continue
            if tokens[0] == params.eos_token_id or tokens[0] in params.stop_token_ids:
                continue
            # Leave space for the target correction or bonus token.
            limit = min(self.width, self.runner.max_model_len - req.num_prompt_tokens - 2)
            if params.max_tokens is not None:
                limit = min(limit, params.max_tokens - 2)
            if limit <= 0:
                continue
            suffix = ids[:limit]
            if all(type(token) is int and 0 <= token < batch.vocab_size for token in suffix):
                drafts[i] = list(suffix)
        return drafts
