# SPDX-License-Identifier: Apache-2.0
"""Transport first-verify candidates. The runner registers the proposer directly."""

from vllm_ascend.spec_decode.external_draft_proposer import EXTERNAL_DRAFT_ATTR, EXTERNAL_DRAFT_FIRST_VERIFY_KEY
from vllm_ascend.worker.npu_input_batch import NPUInputBatch

_original_add_request = NPUInputBatch.add_request
_original_remove_request = NPUInputBatch.remove_request


def _patched_add_request(self, request, *args, **kwargs):
    index = _original_add_request(self, request, *args, **kwargs)
    extra = getattr(request.sampling_params, "extra_args", None)
    # Ordinary rollback reads the confirmed request by ID without copying its draft.
    if extra and extra.get(EXTERNAL_DRAFT_FIRST_VERIFY_KEY):
        if not hasattr(self, EXTERNAL_DRAFT_ATTR):
            setattr(self, EXTERNAL_DRAFT_ATTR, {})
        getattr(self, EXTERNAL_DRAFT_ATTR)[request.req_id] = list(extra["ascend_external_draft"])
    return index


def _patched_remove_request(self, req_id, *args, **kwargs):
    drafts = getattr(self, EXTERNAL_DRAFT_ATTR, None)
    if drafts is not None:
        drafts.pop(req_id, None)
    return _original_remove_request(self, req_id, *args, **kwargs)


NPUInputBatch.add_request = _patched_add_request
NPUInputBatch.remove_request = _patched_remove_request
