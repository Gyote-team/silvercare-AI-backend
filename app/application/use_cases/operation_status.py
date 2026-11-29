"""AI 작업 상태 조회와 재시도, 근거 부족 상태를 다루는 유스케이스다.

저장된 실행 이력을 사용자에게 보여줄 수 있는 모습으로만 바꿔 돌려준다. 내부 예외
메시지와 모델 정보는 어디에도 담지 않는다.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID

from app.application.ports.operation_repository import (
    OperationExecution,
    OperationRepository,
    RetryRejection,
)
from app.contracts.operation import (
    EvidenceInsufficiencyResponse,
    OperationStatusResponse,
    RetryOperationRequest,
    RetryOperationResponse,
)
from app.domain.operation.error_code import NON_RETRYABLE_CODES
from app.domain.operation.status import JobStatus, OperationType, ResultStatus

logger = logging.getLogger(__name__)

# Spring이 사용자에게 보여줄 원본 자료 주소. AI 실패와 무관하게 원본은 볼 수 있다.
_ORIGINAL_RESOURCE_PATHS: dict[OperationType, str] = {
    OperationType.DOCUMENT_EXPLANATION: "/api/ai-documents/{target}",
    OperationType.RESULT_DOCUMENT: "/api/ai-result-documents/{target}",
    OperationType.COMPARISON: "/api/comparisons/{target}",
}


@dataclass(frozen=True)
class RetryOutcome:
    """재시도 결과. 거절은 예외가 아니라 reason으로 돌려준다."""

    response: RetryOperationResponse | None = None
    reason: RetryRejection | None = None


class OperationStatusUseCase:
    """실행 이력을 읽어 상태를 돌려준다."""

    def __init__(self, repository: OperationRepository) -> None:
        self._repository = repository

    def status(
        self, request_id: str, *, requested_by_user_id: UUID
    ) -> OperationStatusResponse | None:
        """그 요청의 최신 실행 상태를 반환한다. 없으면 None이다."""
        execution = self._repository.find_latest(
            request_id, requested_by_user_id=requested_by_user_id
        )
        return None if execution is None else _to_status(execution)


class RetryOperationUseCase:
    """실패한 실행에 새 실행 순번을 발급한다. 이전 이력은 남긴다."""

    def __init__(
        self,
        repository: OperationRepository,
        max_retries: int,
        on_enqueued: Callable[[], None] | None = None,
    ) -> None:
        self._repository = repository
        self._max_retries = max_retries
        # 새 실행을 남긴 직후 워커를 깨운다. 없으면 워커가 다음 주기에 집는다.
        self._on_enqueued = on_enqueued

    def retry(
        self, request_id: str, request: RetryOperationRequest, *, requested_by_user_id: UUID
    ) -> RetryOutcome:
        """재시도 가능 여부를 검증한 뒤 새 실행을 만든다.

        같은 idempotencyKey로 들어온 요청은 새 실행을 만들지 않고 기존 실행을 돌려준다.
        """
        if request.idempotency_key is not None:
            reused = self._repository.find_by_idempotency_key(
                request_id, request.idempotency_key, requested_by_user_id=requested_by_user_id
            )
            if reused is not None:
                return RetryOutcome(response=_to_retry(reused, reused=True))

        latest = self._repository.find_latest(request_id, requested_by_user_id=requested_by_user_id)
        if latest is None:
            return RetryOutcome(reason=RetryRejection.NOT_FOUND)
        rejection = self._rejection(latest)
        if rejection is not None:
            logger.info(
                "재시도 거절: request_id=%s execution_no=%d reason=%s error_code=%s",
                request_id,
                latest.execution_no,
                rejection.value,
                None if latest.error_code is None else latest.error_code.value,
            )
            return RetryOutcome(reason=rejection)

        created = self._repository.append_retry(
            latest,
            idempotency_key=request.idempotency_key,
            retry_reason=request.retry_reason,
            now=datetime.now(UTC),
        )
        # 멱등 충돌로 기존 실행을 돌려받았으면 새로 만든 것이 아니다.
        reused = created.execution_no == latest.execution_no
        logger.info(
            "재시도 발급: request_id=%s execution_no=%d reused=%s",
            request_id,
            created.execution_no,
            reused,
        )
        if not reused and self._on_enqueued is not None:
            # 깨우기에 실패해도 재시도 발급 자체는 성공으로 남긴다.
            try:
                self._on_enqueued()
            except Exception:
                logger.exception("재시도 워커를 깨우지 못했다: request_id=%s", request_id)
        return RetryOutcome(response=_to_retry(created, reused=reused))

    def _rejection(self, execution: OperationExecution) -> RetryRejection | None:
        if execution.job_status is not JobStatus.FAILED:
            return RetryRejection.NOT_FAILED
        if not execution.retryable or execution.error_code in NON_RETRYABLE_CODES:
            return RetryRejection.NOT_RETRYABLE
        # execution_no 1은 첫 실행이므로, 재시도 횟수는 execution_no - 1이다.
        if execution.execution_no - 1 >= self._max_retries:
            return RetryRejection.MAX_RETRIES_EXCEEDED
        return None


class EvidenceInsufficiencyUseCase:
    """근거 부족 상태를 조회한다. 시스템 실패와 구분해서 돌려준다."""

    def __init__(self, repository: OperationRepository) -> None:
        self._repository = repository

    def insufficiency(self, result_document_id: UUID) -> EvidenceInsufficiencyResponse | None:
        """결과가 근거 부족일 때만 부족 사유를 반환한다.

        실행이 없거나, 아직 끝나지 않았거나, 근거가 부족하지 않으면 None이다.
        시스템 오류로 실패한 실행도 근거 부족이 아니므로 None이다.
        """
        execution = self._repository.find_insufficient_result(result_document_id)
        if execution is None:
            return None
        if execution.job_status is not JobStatus.SUCCEEDED:
            return None
        if execution.result_status is not ResultStatus.INSUFFICIENT:
            return None
        return EvidenceInsufficiencyResponse(
            result_document_id=result_document_id,
            job_status=execution.job_status,
            result_status=execution.result_status,
            # 실제로 저장된 사유만 담는다. 비어 있으면 빈 목록이다.
            missing_evidence_types=list(execution.missing_evidence_types),
            available_actions=list(execution.available_actions),
        )


def _to_status(execution: OperationExecution) -> OperationStatusResponse:
    return OperationStatusResponse(
        request_id=execution.request_id,
        operation_type=execution.operation_type,
        execution_no=execution.execution_no,
        job_status=execution.job_status,
        result_status=execution.result_status,
        current_step=execution.current_step,
        progress=execution.progress,
        failed_step=execution.failed_step,
        error_code=execution.error_code,
        retryable=_is_retryable(execution),
        retry_count=execution.execution_no - 1,
        user_message=None if execution.error_code is None else execution.error_code.user_message(),
        original_resource_url=_original_resource_url(execution),
    )


def _is_retryable(execution: OperationExecution) -> bool:
    """저장된 retryable에 재시도 불가 코드 규칙을 한 번 더 적용한다."""
    if execution.job_status is not JobStatus.FAILED:
        return False
    return execution.retryable and execution.error_code not in NON_RETRYABLE_CODES


def _original_resource_url(execution: OperationExecution) -> str | None:
    if execution.target_id is None:
        return None
    template = _ORIGINAL_RESOURCE_PATHS.get(execution.operation_type)
    return None if template is None else template.format(target=execution.target_id)


def _to_retry(execution: OperationExecution, *, reused: bool) -> RetryOperationResponse:
    return RetryOperationResponse(
        request_id=execution.request_id,
        execution_no=execution.execution_no,
        job_status=execution.job_status,
        result_status=execution.result_status,
        status_url=f"/api/ai-operations/{execution.request_id}",
        reused=reused,
    )
