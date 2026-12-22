import pytest

from continuous_batching.request_queue import InferenceRequest, RequestStatus
from continuous_batching.scheduler import ContinuousBatchScheduler


def test_admission_is_atomic_and_retirement_frees_the_slot():
    queue = ContinuousBatchScheduler(max_batch_size=1)
    first = InferenceRequest("one", 1, "id")
    second = InferenceRequest("two", 2, "next")
    queue.add_requests([first])
    with pytest.raises(ValueError):
        queue.add_requests([second, InferenceRequest("dup", 2, "id")])
    assert queue.waiting_count == 1
    assert queue.schedule().prefill_requests == [first]
    with pytest.raises(ValueError):
        queue.add_requests([first])
    queue.add_requests([second])
    queue.mark_token_generated("id")
    queue.mark_token_generated("id")
    assert first.generated_tokens == 1
    assert queue.schedule().prefill_requests == [second]
    assert first.status == RequestStatus.COMPLETED
    queue.mark_token_generated("next")
    assert queue.schedule().decode_requests == [second]
    queue.mark_completed("next")
    done = second.completion_time
    queue.mark_completed("next")
    queue.mark_token_generated("next")
    assert second.completion_time == done
    assert queue.get_completed() == [second]
    assert queue.schedule().is_empty
    assert not queue.has_work and queue.active_count == 0


def test_failed_request_stays_failed():
    queue = ContinuousBatchScheduler()
    req = InferenceRequest("one")
    queue.add_requests([req])
    queue.schedule()
    req.status = RequestStatus.FAILED
    queue.mark_completed(req.request_id)
    assert queue.schedule().is_empty
    assert req.status == RequestStatus.FAILED and not queue.has_work


def test_nonpositive_limits_rejected():
    with pytest.raises(ValueError):
        ContinuousBatchScheduler(0)
    queue = ContinuousBatchScheduler()
    with pytest.raises(ValueError):
        queue.add_requests([InferenceRequest("one", 0)])
    assert not queue.has_work
