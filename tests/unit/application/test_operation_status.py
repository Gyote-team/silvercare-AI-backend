"""AI 작업 상태 조회·재시도·근거 부족 유스케이스 테스트.

저장소는 가짜로 두고, 상태 가공과 재시도 규칙만 검증한다.
"""

from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest

from app.application.ports.operation_repository import (
    OperationExecution,
    RetryRejection,
)
from app.application.use_cases.operation_status import (
    EvidenceInsufficiencyUseCase,
    OperationStatusUseCase,
    RetryOperationUseCase,
)
from app.contracts.operation import RetryOperationRequest
from app.domain.operation.error_code import AnalysisErrorCode, FailedStep
from app.domain.operation.status import (
    JobStatus,
    MissingEvidenceType,
    OperationType,
    ResultStatus,
)

NOW = datetime(2026, 11, 28, tzinfo=UTC)
PATIENT_ID = UUID("22222222-2222-2222-2222-222222222222")
USER_ID = UUID("11111111-1111-1111-1111-111111111111")


def make_execution(**overrides: object) -> OperationExecution:
    """기본값은 타임아웃으로 실패한 첫 실행이다."""
    values: dict[str, object] = {
        "execution_id": uuid4(),
        "request_id": "req-001",
        "execution_no": 1,
        "patient_id": PATIENT_ID,
        "requested_by_user_id": USER_ID,
        "operation_type": OperationType.RESULT_DOCUMENT,
        "target_id": uuid4(),
        "job_status": JobStatus.FAILED,
        "result_status": None,
        "current_step": "LLM_GENERATION",
        "progress": 70,
        "failed_step": FailedStep.AI_GENERATION,
        "error_code": AnalysisErrorCode.AI_TIMEOUT,
        "retryable": True,
        "missing_evidence_types": (),
        "available_actions": (),
        "idempotency_key": None,
        "created_at": NOW,
        "completed_at": NOW,
    }
    values.update(overrides)
    return OperationExecution(**values)  # type: ignore[arg-type]


class FakeRepository:
    """실행 이력을 메모리에 담는 가짜 저장소."""

    def __init__(self, executions: list[OperationExecution] | None = None) -> None:
        self.executions = executions or []
        self.appended: list[OperationExecution] = []

    def find_latest(
        self, request_id: str, *, requested_by_user_id: UUID
    ) -> OperationExecution | None:
        matched = [
            e
            for e in self.executions
            if e.request_id == request_id and e.requested_by_user_id == requested_by_user_id
        ]
        return max(matched, key=lambda e: e.execution_no) if matched else None

    def find_by_idempotency_key(
        self, request_id: str, key: str, *, requested_by_user_id: UUID
    ) -> OperationExecution | None:
        for execution in self.executions:
            if (
                execution.request_id == request_id
                and execution.idempotency_key == key
                and execution.requested_by_user_id == requested_by_user_id
            ):
                return execution
        return None

    def find_insufficient_result(self, result_document_id: UUID) -> OperationExecution | None:
        matched = [e for e in self.executions if e.target_id == result_document_id]
        return max(matched, key=lambda e: e.execution_no) if matched else None

    def append_retry(
        self,
        previous: OperationExecution,
        *,
        idempotency_key: str | None,
        retry_reason: str | None,
        now: datetime,
    ) -> OperationExecution:
        created = make_execution(
            execution_id=uuid4(),
            request_id=previous.request_id,
            requested_by_user_id=previous.requested_by_user_id,
            patient_id=previous.patient_id,
            execution_no=previous.execution_no + 1,
            job_status=JobStatus.QUEUED,
            result_status=None,
            current_step=None,
            progress=None,
            failed_step=None,
            error_code=None,
            retryable=False,
            idempotency_key=idempotency_key,
            target_id=previous.target_id,
        )
        self.executions.append(created)
        self.appended.append(created)
        return created


def test_same_request_and_idempotency_keys_are_isolated_by_requester() -> None:
    other_user = uuid4()
    other = make_execution(
        requested_by_user_id=other_user,
        execution_no=4,
        job_status=JobStatus.QUEUED,
        idempotency_key="same-key",
    )
    own = make_execution()
    repository = FakeRepository([other, own])
    status = OperationStatusUseCase(repository).status("req-001", requested_by_user_id=USER_ID)
    assert status is not None and status.execution_no == 1

    use_case = RetryOperationUseCase(repository, 3)
    request = RetryOperationRequest(idempotency_key="same-key")
    first = use_case.retry("req-001", request, requested_by_user_id=USER_ID)
    again = use_case.retry("req-001", request, requested_by_user_id=USER_ID)
    assert first.response is not None and first.response.execution_no == 2
    assert not first.response.reused
    assert again.response is not None and again.response.reused
    assert len(repository.appended) == 1
    assert repository.appended[0].requested_by_user_id == USER_ID


# --- 상태 조회 ---------------------------------------------------------------


def test_status_returns_none_when_request_is_unknown() -> None:
    assert (
        OperationStatusUseCase(FakeRepository()).status("req-없음", requested_by_user_id=USER_ID)
        is None
    )


def test_status_exposes_failure_step_and_user_message() -> None:
    """실패 단계와 오류 코드, 사용자 문구를 함께 돌려준다."""
    use_case = OperationStatusUseCase(FakeRepository([make_execution()]))

    status = use_case.status("req-001", requested_by_user_id=USER_ID)

    assert status is not None
    assert status.job_status is JobStatus.FAILED
    assert status.failed_step is FailedStep.AI_GENERATION
    assert status.error_code is AnalysisErrorCode.AI_TIMEOUT
    assert status.retryable is True
    assert status.user_message == "AI 처리 중 일시적인 오류가 발생했습니다."


def test_status_user_message_has_no_internal_detail() -> None:
    """사용자 문구에 모델 이름·예외 이름·단계 코드가 섞이지 않는다."""
    use_case = OperationStatusUseCase(FakeRepository([make_execution()]))

    status = use_case.status("req-001", requested_by_user_id=USER_ID)

    assert status is not None and status.user_message is not None
    for leaked in ("gpt", "openai", "Exception", "Error", "AI_GENERATION", "LLM_GENERATION"):
        assert leaked not in status.user_message


def test_status_counts_retries_from_execution_no() -> None:
    """첫 실행은 재시도 0회, 두 번째 실행은 1회다."""
    use_case = OperationStatusUseCase(FakeRepository([make_execution(execution_no=3)]))

    status = use_case.status("req-001", requested_by_user_id=USER_ID)

    assert status is not None
    assert (status.execution_no, status.retry_count) == (3, 2)


def test_status_builds_original_resource_url_per_operation_type() -> None:
    """AI가 실패해도 원본은 볼 수 있도록 주소를 내려준다."""
    target = uuid4()
    for operation_type, prefix in (
        (OperationType.DOCUMENT_EXPLANATION, "/api/ai-documents/"),
        (OperationType.RESULT_DOCUMENT, "/api/ai-result-documents/"),
        (OperationType.COMPARISON, "/api/comparisons/"),
    ):
        repository = FakeRepository(
            [make_execution(operation_type=operation_type, target_id=target)]
        )
        status = OperationStatusUseCase(repository).status("req-001", requested_by_user_id=USER_ID)
        assert status is not None
        assert status.original_resource_url == f"{prefix}{target}"


def test_status_omits_resource_url_without_target() -> None:
    repository = FakeRepository([make_execution(target_id=None)])

    status = OperationStatusUseCase(repository).status("req-001", requested_by_user_id=USER_ID)

    assert status is not None and status.original_resource_url is None


def test_status_marks_non_retryable_code_as_not_retryable() -> None:
    """저장된 retryable이 참이어도 재시도 불가 코드면 거짓으로 내린다."""
    repository = FakeRepository(
        [make_execution(error_code=AnalysisErrorCode.ACCESS_DENIED, retryable=True)]
    )

    status = OperationStatusUseCase(repository).status("req-001", requested_by_user_id=USER_ID)

    assert status is not None and status.retryable is False


def test_status_of_running_execution_is_not_retryable() -> None:
    repository = FakeRepository(
        [make_execution(job_status=JobStatus.RUNNING, failed_step=None, error_code=None)]
    )

    status = OperationStatusUseCase(repository).status("req-001", requested_by_user_id=USER_ID)

    assert status is not None
    assert status.retryable is False
    assert status.user_message is None


# --- 재시도 -----------------------------------------------------------------


def test_retry_issues_next_execution_no_and_keeps_history() -> None:
    """재시도는 새 실행 순번을 발급하고 이전 실행을 지우지 않는다."""
    previous = make_execution()
    repository = FakeRepository([previous])
    use_case = RetryOperationUseCase(repository, max_retries=3)

    outcome = use_case.retry(
        "req-001", RetryOperationRequest(retry_reason="AI_TIMEOUT"), requested_by_user_id=USER_ID
    )

    assert outcome.response is not None
    assert outcome.response.execution_no == 2
    assert outcome.response.job_status is JobStatus.QUEUED
    assert outcome.response.status_url == "/api/ai-operations/req-001"
    assert outcome.response.reused is False
    assert previous in repository.executions


def test_retry_with_same_idempotency_key_reuses_existing_execution() -> None:
    """같은 idempotencyKey는 새 실행을 만들지 않는다."""
    existing = make_execution(
        execution_no=2, job_status=JobStatus.QUEUED, idempotency_key="retry-001"
    )
    repository = FakeRepository([make_execution(), existing])
    use_case = RetryOperationUseCase(repository, max_retries=3)

    outcome = use_case.retry(
        "req-001", RetryOperationRequest(idempotency_key="retry-001"), requested_by_user_id=USER_ID
    )

    assert outcome.response is not None
    assert outcome.response.execution_no == 2
    assert outcome.response.reused is True
    assert repository.appended == []


def test_retry_rejects_unknown_request() -> None:
    use_case = RetryOperationUseCase(FakeRepository(), max_retries=3)

    outcome = use_case.retry("req-없음", RetryOperationRequest(), requested_by_user_id=USER_ID)

    assert outcome.response is None
    assert outcome.reason is RetryRejection.NOT_FOUND


@pytest.mark.parametrize(
    "job_status", [JobStatus.QUEUED, JobStatus.RUNNING, JobStatus.SUCCEEDED, JobStatus.CANCELED]
)
def test_retry_rejects_execution_that_did_not_fail(job_status: JobStatus) -> None:
    """실패하지 않은 실행은 재처리하지 않는다."""
    repository = FakeRepository([make_execution(job_status=job_status)])
    use_case = RetryOperationUseCase(repository, max_retries=3)

    outcome = use_case.retry("req-001", RetryOperationRequest(), requested_by_user_id=USER_ID)

    assert outcome.reason is RetryRejection.NOT_FAILED
    assert repository.appended == []


def test_retry_rejects_non_retryable_flag() -> None:
    repository = FakeRepository([make_execution(retryable=False)])

    outcome = RetryOperationUseCase(repository, max_retries=3).retry(
        "req-001", RetryOperationRequest(), requested_by_user_id=USER_ID
    )

    assert outcome.reason is RetryRejection.NOT_RETRYABLE


@pytest.mark.parametrize(
    "error_code",
    [
        AnalysisErrorCode.ACCESS_DENIED,
        AnalysisErrorCode.INVALID_QUESTION_TYPE,
        AnalysisErrorCode.UNIT_NOT_COMPARABLE,
    ],
)
def test_retry_rejects_non_retryable_error_codes(error_code: AnalysisErrorCode) -> None:
    """권한·질문 유형·단위 불일치는 다시 해도 결과가 같으므로 거절한다."""
    repository = FakeRepository([make_execution(error_code=error_code, retryable=True)])

    outcome = RetryOperationUseCase(repository, max_retries=3).retry(
        "req-001", RetryOperationRequest(), requested_by_user_id=USER_ID
    )

    assert outcome.reason is RetryRejection.NOT_RETRYABLE
    assert repository.appended == []


def test_retry_rejects_when_max_retries_reached() -> None:
    """execution_no 4는 재시도 3회를 쓴 상태이므로 상한 3에서 막힌다."""
    repository = FakeRepository([make_execution(execution_no=4)])

    outcome = RetryOperationUseCase(repository, max_retries=3).retry(
        "req-001", RetryOperationRequest(), requested_by_user_id=USER_ID
    )

    assert outcome.reason is RetryRejection.MAX_RETRIES_EXCEEDED


def test_retry_allows_last_attempt_within_limit() -> None:
    """상한이 3이면 execution_no 3(재시도 2회)까지는 한 번 더 허용한다."""
    repository = FakeRepository([make_execution(execution_no=3)])

    outcome = RetryOperationUseCase(repository, max_retries=3).retry(
        "req-001", RetryOperationRequest(), requested_by_user_id=USER_ID
    )

    assert outcome.response is not None and outcome.response.execution_no == 4


def test_retry_with_zero_limit_blocks_every_retry() -> None:
    repository = FakeRepository([make_execution()])

    outcome = RetryOperationUseCase(repository, max_retries=0).retry(
        "req-001", RetryOperationRequest(), requested_by_user_id=USER_ID
    )

    assert outcome.reason is RetryRejection.MAX_RETRIES_EXCEEDED


# --- 근거 부족 ---------------------------------------------------------------


def test_insufficiency_returns_missing_types_and_actions() -> None:
    """근거 부족은 시스템 실패가 아니므로 jobStatus는 SUCCEEDED다."""
    target = uuid4()
    repository = FakeRepository(
        [
            make_execution(
                target_id=target,
                job_status=JobStatus.SUCCEEDED,
                result_status=ResultStatus.INSUFFICIENT,
                failed_step=None,
                error_code=None,
                retryable=False,
                missing_evidence_types=(
                    MissingEvidenceType.PREVIOUS_VISIT,
                    MissingEvidenceType.LAB_RESULT,
                ),
                available_actions=("추가 문서를 등록합니다.",),
            )
        ]
    )

    response = EvidenceInsufficiencyUseCase(repository).insufficiency(target)

    assert response is not None
    assert response.job_status is JobStatus.SUCCEEDED
    assert response.result_status is ResultStatus.INSUFFICIENT
    assert response.missing_evidence_types == [
        MissingEvidenceType.PREVIOUS_VISIT,
        MissingEvidenceType.LAB_RESULT,
    ]
    assert response.available_actions == ["추가 문서를 등록합니다."]


def test_insufficiency_is_none_for_system_failure() -> None:
    """시스템 오류로 실패한 실행은 근거 부족이 아니다."""
    target = uuid4()
    repository = FakeRepository([make_execution(target_id=target)])

    assert EvidenceInsufficiencyUseCase(repository).insufficiency(target) is None


def test_insufficiency_is_none_for_complete_result() -> None:
    target = uuid4()
    repository = FakeRepository(
        [
            make_execution(
                target_id=target,
                job_status=JobStatus.SUCCEEDED,
                result_status=ResultStatus.COMPLETE,
                failed_step=None,
                error_code=None,
            )
        ]
    )

    assert EvidenceInsufficiencyUseCase(repository).insufficiency(target) is None


def test_insufficiency_does_not_invent_evidence_it_does_not_have() -> None:
    """저장된 사유가 없으면 빈 목록이다. 없는 자료를 있는 것처럼 적지 않는다."""
    target = uuid4()
    repository = FakeRepository(
        [
            make_execution(
                target_id=target,
                job_status=JobStatus.SUCCEEDED,
                result_status=ResultStatus.INSUFFICIENT,
                failed_step=None,
                error_code=None,
                missing_evidence_types=(),
                available_actions=(),
            )
        ]
    )

    response = EvidenceInsufficiencyUseCase(repository).insufficiency(target)

    assert response is not None
    assert response.missing_evidence_types == []
    assert response.available_actions == []


def test_insufficiency_is_none_for_unknown_document() -> None:
    assert EvidenceInsufficiencyUseCase(FakeRepository()).insufficiency(uuid4()) is None
