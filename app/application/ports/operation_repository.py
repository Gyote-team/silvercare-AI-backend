"""AI 작업 실행 이력을 읽고 쓰는 포트를 정의한다."""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Protocol
from uuid import UUID

from app.domain.operation.error_code import AnalysisErrorCode, FailedStep
from app.domain.operation.status import JobStatus, MissingEvidenceType, OperationType, ResultStatus


@dataclass(frozen=True)
class OperationExecution:
    """실행 한 번의 저장된 모습. 사용자 노출 가공은 use case가 한다."""

    execution_id: UUID
    request_id: str
    execution_no: int
    patient_id: UUID
    requested_by_user_id: UUID
    operation_type: OperationType
    target_id: UUID | None
    job_status: JobStatus
    result_status: ResultStatus | None
    current_step: str | None
    progress: int | None
    failed_step: FailedStep | None
    error_code: AnalysisErrorCode | None
    retryable: bool
    missing_evidence_types: tuple[MissingEvidenceType, ...]
    available_actions: tuple[str, ...]
    idempotency_key: str | None
    created_at: datetime
    completed_at: datetime | None


class RetryRejection(StrEnum):
    """재시도를 만들지 못한 이유. 거절은 예외가 아니라 값으로 돌려준다."""

    NOT_FOUND = "NOT_FOUND"
    NOT_FAILED = "NOT_FAILED"
    NOT_RETRYABLE = "NOT_RETRYABLE"
    MAX_RETRIES_EXCEEDED = "MAX_RETRIES_EXCEEDED"


class OperationRepository(Protocol):
    """실행 이력 저장소 인터페이스."""

    def find_latest(
        self, request_id: str, *, requested_by_user_id: UUID
    ) -> OperationExecution | None:
        """그 요청의 가장 최근 실행을 반환한다. 없으면 None이다."""
        ...

    def find_by_idempotency_key(
        self, request_id: str, key: str, *, requested_by_user_id: UUID
    ) -> OperationExecution | None:
        """같은 키로 이미 만든 실행이 있으면 반환한다."""
        ...

    def find_insufficient_result(self, result_document_id: UUID) -> OperationExecution | None:
        """결과 문서의 가장 최근 실행을 반환한다. 없으면 None이다."""
        ...

    def start_initial(
        self,
        *,
        request_id: str,
        patient_id: UUID,
        requested_by_user_id: UUID,
        operation_type: OperationType,
        target_id: UUID | None,
        now: datetime,
    ) -> OperationExecution:
        """최초 실행(execution_no=1)을 RUNNING으로 남긴다.

        이미 있으면 새로 만들지 않고 그 실행을 돌려준다. 상태 조회와 재시도가 이
        행을 먼저 찾기 때문에, 최초 처리도 이 행을 남겨야 공통 경로에 들어온다.
        """
        ...

    def append_retry(
        self,
        previous: OperationExecution,
        *,
        idempotency_key: str | None,
        retry_reason: str | None,
        now: datetime,
    ) -> OperationExecution:
        """이전 실행을 남긴 채로 execution_no를 올린 새 실행을 추가한다.

        같은 idempotency_key가 이미 있으면 새 행을 만들지 않고 기존 실행을 반환한다.
        """
        ...

    def claim_queued(self, limit: int, now: datetime) -> list[OperationExecution]:
        """QUEUED 실행을 RUNNING으로 바꿔 선점하고, 선점한 실행만 반환한다.

        여러 워커가 같은 행을 집지 않도록 version으로 조건부 갱신한다.
        """
        ...

    def mark_succeeded(
        self,
        execution: OperationExecution,
        *,
        result_status: ResultStatus,
        missing_evidence_types: tuple[MissingEvidenceType, ...] = (),
        available_actions: tuple[str, ...] = (),
        now: datetime,
    ) -> None:
        """실행을 SUCCEEDED로 끝낸다. 근거 부족도 성공이며 사유를 함께 남긴다."""
        ...

    def mark_failed(
        self,
        execution: OperationExecution,
        *,
        error_code: AnalysisErrorCode,
        failed_step: FailedStep,
        retryable: bool,
        now: datetime,
    ) -> None:
        """실행을 FAILED로 끝낸다. 내부 예외 메시지는 저장하지 않는다."""
        ...

    def release_claim(self, execution: OperationExecution, now: datetime) -> None:
        """선점한 실행을 다시 QUEUED로 돌린다. 담당 handler가 없을 때 쓴다."""
        ...
