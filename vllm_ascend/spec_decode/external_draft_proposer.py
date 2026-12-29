# SPDX-License-Identifier: Apache-2.0
"""Streaming ASR rollback and optional first-verification draft rejoining."""

from vllm.logger import logger

from vllm_ascend.spec_decode.external_draft_rejoin import first_mismatch, next_draft

EXTERNAL_DRAFT_ATTR = "_external_draft_tokens"
EXTERNAL_DRAFT_FIRST_VERIFY_KEY = "ascend_external_draft_first_verify"
EXTERNAL_DRAFT_POLICY_KEY = "ascend_external_draft_rejoin"
EXTERNAL_DRAFT_FIRST_VERIFY_ATTR = "_external_draft_first_verify"
EXTERNAL_DRAFT_POLICIES_ATTR = "_external_draft_policies"
EXTERNAL_DRAFT_LAST_PROPOSAL_ATTR = "_external_draft_last_proposal"
EXTERNAL_DRAFT_ALIGNED_BLOCKED_ATTR = "_external_draft_aligned_blocked"
EXTERNAL_DRAFT_FIRST_MISMATCH_NGRAM_KEY = "ascend_external_draft_ngram_after_first_mismatch"
EXTERNAL_DRAFT_FIRST_MISMATCH_NGRAM_ATTR = "_external_draft_first_mismatch_ngram"


EXTERNAL_PROPOSER = f"{__name__}.AscendExternalDraftProposer"
MTP5_PROPOSER = f"{__name__}.AscendMTP5Proposer"


class AscendExternalDraftProposer:
    """Use the unstable tail exactly once, after sampling the first token.

    The 310P frontend already omits the first token from its draft. Index the
    cached request by ID after bookkeeping so batch compaction, chunked
    prefills and reused slots cannot replay another utterance's suffix.
    """

    rollback = True

    def __init__(self, vllm_config, runner=None):
        # vLLM constructs the class before the NPU runner binds the actual batch.
        self.runner = runner
        self.width = vllm_config.speculative_config.num_speculative_tokens
        if runner is not None:
            if runner.use_async_scheduling:
                raise ValueError("ASR rollback requires async_scheduling=False")
            if self.rollback:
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
        first_verify = getattr(batch, EXTERNAL_DRAFT_FIRST_VERIFY_ATTR, ())
        unsupported = getattr(batch, "spec_decode_unsupported_reqs", ())
        for i, tokens in enumerate(sampled_token_ids):
            if not tokens:
                continue
            req_id = batch.req_ids[i]
            if req_id in unsupported:
                continue
            if req_id in first_verify:
                drafts[i] = self._rejoin(req_id, tokens)
                continue
            if len(tokens) != 1:
                continue
            req = self.runner.requests[req_id]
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

    def _rejoin(self, req_id, sampled_ids):
        batch = self.runner.input_batch
        req = self.runner.requests[req_id]
        params = req.sampling_params
        # Bookkeeping already appended the sampled IDs. Read only confirmed IDs,
        # never the speculative suffix still present in the input buffer.
        confirmed = req.output_token_ids
        remaining = self.runner.max_model_len - req.num_prompt_tokens - len(confirmed) - 1
        if params.max_tokens is not None:
            remaining = min(remaining, params.max_tokens - len(confirmed) - 1)
        if remaining <= 0 or sampled_ids[-1] == params.eos_token_id or sampled_ids[-1] in params.stop_token_ids:
            return []

        candidate = getattr(batch, EXTERNAL_DRAFT_ATTR)[req_id]
        policy = getattr(batch, EXTERNAL_DRAFT_POLICIES_ATTR)[req_id]
        retry = req_id in getattr(batch, EXTERNAL_DRAFT_FIRST_MISMATCH_NGRAM_ATTR)
        last_proposals = getattr(batch, EXTERNAL_DRAFT_LAST_PROPOSAL_ATTR)
        blocked = getattr(batch, EXTERNAL_DRAFT_ALIGNED_BLOCKED_ATTR)
        previous = last_proposals.get(req_id)
        mismatch = first_mismatch(candidate, confirmed)
        if retry and mismatch == 0:
            if first_mismatch(candidate[1:], confirmed[1:]) is not None:
                blocked.add(req_id)
        elif previous and previous[0] == "aligned" and len(sampled_ids) <= 1:
            blocked.add(req_id)
        after_retry = retry and mismatch == 0 and req_id in blocked
        strategy = policy if after_retry or mismatch not in (None, 0) else "aligned"
        if strategy == "aligned" and req_id in blocked:
            return []
        proposal = next_draft(
            candidate,
            confirmed,
            policy=policy,
            max_draft_tokens=min(self.width, remaining),
            after_aligned_retry=after_retry,
        )
        if not proposal or (not after_retry and previous and len(sampled_ids) <= 1 and proposal == previous[1]):
            return []
        if not all(type(token) is int and 0 <= token < batch.vocab_size for token in proposal):
            return []
        last_proposals[req_id] = (strategy, proposal)
        return list(proposal)


class AscendMTP5Proposer(AscendExternalDraftProposer):
    """MTP-only transport. Ignore rollback hints supplied by the 310P frontend."""

    rollback = False

    def propose(self, sampled_token_ids: list[list[int]], *args, **kwargs) -> list[list[int]]:
        # Fused steps supply proposals directly. A standard runner fallback
        # cannot reconstruct MTP hidden states and must not replay stale drafts.
        return [[] for _ in sampled_token_ids]
