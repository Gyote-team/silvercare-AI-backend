"""비교 재시도 handler 테스트. 요청 본문 없이 DB 상태만으로 다시 실행하는지 본다."""

from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest

from app.application.ports.comparison_repository import ComparisonTarget
from app.application.ports.operation_repository import OperationExecution
from app.application.use_cases.match_comparison_tests import (
    MatchOutcome,
    MatchRejection,
)
from app.contracts.comparison import MatchTestsRequest, MatchTestsResponse
from app.domain.operation.error_code import AnalysisErrorCode, FailedStep
from app.domain.operation.status import JobStatus, OperationType, ResultStatus
from app.workers.comparison_retry_handler import ComparisonRetryHandler
from app.workers.retry_worker import RetryHandlerError

COMPARISON_ID = UUID("30303030-3030-3030-3030-303030303030")
CURRENT_VISIT = UUID("51515151-5151-5151-5151-515151515151")
PREVIOUS_VISIT = UUID("42424242-4242-4242-4242-424242424242")
CURRENT_DOC = UUID("aaaaaaaa-0000-0000-0000-00000000000a")
PREVIOUS_DOC = UUID("bbbbbbbb-0000-0000-0000-00000000000b")


def execution(target_id: UUID | None = COMPARISON_ID) -> OperationExecution:
    return OperationExecution(
        execution_id=uuid4(),
        request_id="req-001",
        execution_no=2,
        patient_id=uuid4(),
        requested_by_user_id=uuid4(),
        operation_type=OperationType.COMPARISON,
        target_id=target_id,
        job_status=JobStatus.QUEUED,
        result_status=None,
        current_step=None,
        progress=None,
        failed_step=None,
        error_code=None,
        retryable=False,
        missing_evidence_types=(),
        available_actions=(),
        idempotency_key=None,
        created_at=datetime(2026, 11, 28, tzinfo=UTC),
        completed_at=None,
    )


class FakeComparisonRepository:
    def __init__(
        self,
        *,
        target: ComparisonTarget | None = None,
        current_docs: tuple[UUID, ...] = (CURRENT_DOC,),
        previous_docs: tuple[UUID, ...] = (PREVIOUS_DOC,),
    ) -> None:
        self._target = target
        self._by_visit = {CURRENT_VISIT: current_docs, PREVIOUS_VISIT: previous_docs}

    def find_target(self, comparison_id: UUID) -> ComparisonTarget | None:
        return self._target

    def find_visit_document_ids(self, visit_id: UUID) -> tuple[UUID, ...]:
        return self._by_visit.get(visit_id, ())


def target() -> ComparisonTarget:
    return ComparisonTarget(
        comparison_id=COMPARISON_ID,
        request_id="cmp-retry-1",
        patient_id=uuid4(),
        requested_by_user_id=uuid4(),
        current_visit_id=CURRENT_VISIT,
        previous_visit_id=PREVIOUS_VISIT,
        test_item=None,
    )


class SpyUseCase:
    def __init__(self, outcome: MatchOutcome) -> None:
        self._outcome = outcome
        self.calls: list[tuple[UUID, MatchTestsRequest]] = []

    def run(self, comparison_id: UUID, request: MatchTestsRequest) -> MatchOutcome:
        self.calls.append((comparison_id, request))
        return self._outcome


def response(result_status: ResultStatus) -> MatchTestsResponse:
    return MatchTestsResponse(
        comparison_id=COMPARISON_ID,
        current_visit_id=CURRENT_VISIT,
        previous_visit_id=PREVIOUS_VISIT,
        job_status=JobStatus.SUCCEEDED,
        result_status=result_status,
        items=[],
        excluded_item_count=0,
        excluded_reasons=[],
        normalization_rule_version="name-rules-v1",
        conversion_rule_version="unit-rules-v1",
    )


def test_handler_rebuilds_document_scope_from_visits() -> None:
    """재시도 요청에 문서 범위가 없어도 방문에서 다시 구한다."""
    use_case = SpyUseCase(MatchOutcome(response=response(ResultStatus.COMPLETE)))
    handler = ComparisonRetryHandler(FakeComparisonRepository(target=target()), use_case)

    outcome = handler(execution())

    assert outcome.result_status is ResultStatus.COMPLETE
    comparison_id, request = use_case.calls[0]
    assert comparison_id == COMPARISON_ID
    assert request.current_document_ids == [CURRENT_DOC]
    assert request.previous_document_ids == [PREVIOUS_DOC]


def test_handler_passes_insufficient_result_through() -> None:
    """근거가 부족해도 실행 자체는 성공이다."""
    use_case = SpyUseCase(MatchOutcome(response=response(ResultStatus.INSUFFICIENT)))
    handler = ComparisonRetryHandler(FakeComparisonRepository(target=target()), use_case)

    assert handler(execution()).result_status is ResultStatus.INSUFFICIENT


def test_handler_rejects_execution_without_target() -> None:
    handler = ComparisonRetryHandler(
        FakeComparisonRepository(target=target()), SpyUseCase(MatchOutcome())
    )

    with pytest.raises(RetryHandlerError) as error:
        handler(execution(target_id=None))

    assert error.value.error_code is AnalysisErrorCode.SOURCE_NOT_READY
    assert error.value.retryable is False


def test_handler_rejects_unknown_comparison() -> None:
    handler = ComparisonRetryHandler(
        FakeComparisonRepository(target=None), SpyUseCase(MatchOutcome())
    )

    with pytest.raises(RetryHandlerError) as error:
        handler(execution())

    assert error.value.failed_step is FailedStep.INPUT_VALIDATION


@pytest.mark.parametrize(
    ("current_docs", "previous_docs"), [((), (PREVIOUS_DOC,)), ((CURRENT_DOC,), ())]
)
def test_missing_documents_are_retryable(
    current_docs: tuple[UUID, ...], previous_docs: tuple[UUID, ...]
) -> None:
    """비교할 문서가 아직 없으면 원본이 준비되지 않은 것이므로 다시 시도할 수 있다."""
    repository = FakeComparisonRepository(
        target=target(), current_docs=current_docs, previous_docs=previous_docs
    )
    handler = ComparisonRetryHandler(repository, SpyUseCase(MatchOutcome()))

    with pytest.raises(RetryHandlerError) as error:
        handler(execution())

    assert error.value.error_code is AnalysisErrorCode.SOURCE_NOT_READY
    assert error.value.failed_step is FailedStep.DOCUMENT_SEARCH
    assert error.value.retryable is True


def test_scope_violation_is_not_retryable() -> None:
    """허용 범위 밖 문서 때문에 거절되면 다시 해도 같으므로 재시도 불가다."""
    use_case = SpyUseCase(MatchOutcome(rejection=MatchRejection.SCOPE_VIOLATION))
    handler = ComparisonRetryHandler(FakeComparisonRepository(target=target()), use_case)

    with pytest.raises(RetryHandlerError) as error:
        handler(execution())

    assert error.value.error_code is AnalysisErrorCode.ACCESS_DENIED
    assert error.value.failed_step is FailedStep.ACCESS_VALIDATION
    assert error.value.retryable is False
