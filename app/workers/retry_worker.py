"""QUEUED 상태인 AI 작업 재시도를 집어 다시 실행한다.

재시도 요청은 execution_no를 올린 QUEUED 실행으로 남는다. 이 워커가 그 실행을
RUNNING으로 선점하고, 작업 종류별 handler에게 실제 재처리를 맡긴다.

handler는 각 작업의 파이프라인이 등록한다. 등록된 handler가 없는 종류는 실패로
바꾸지 않고 QUEUED로 되돌려, 담당 파이프라인이 붙은 뒤 집어가게 한다.
"""

import logging
from collections.abc import Callable, Mapping
from datetime import UTC, datetime

from app.application.ports.operation_repository import OperationExecution, OperationRepository
from app.domain.operation.error_code import AnalysisErrorCode, FailedStep
from app.domain.operation.status import MissingEvidenceType, OperationType, ResultStatus

logger = logging.getLogger(__name__)


class RetryHandlerError(Exception):
    """handler가 재처리에 실패했음을 알린다. 예외 원문은 저장하지 않는다."""

    def __init__(
        self,
        error_code: AnalysisErrorCode,
        failed_step: FailedStep,
        *,
        retryable: bool = True,
    ) -> None:
        super().__init__(error_code.value)
        self.error_code = error_code
        self.failed_step = failed_step
        self.retryable = retryable


class RetryOutcomeValue:
    """handler가 돌려주는 성공 결과. 근거 부족도 성공이다."""

    def __init__(
        self,
        result_status: ResultStatus,
        *,
        missing_evidence_types: tuple[MissingEvidenceType, ...] = (),
        available_actions: tuple[str, ...] = (),
    ) -> None:
        self.result_status = result_status
        self.missing_evidence_types = missing_evidence_types
        self.available_actions = available_actions


RetryHandler = Callable[[OperationExecution], RetryOutcomeValue]


def run_once(
    repository: OperationRepository,
    handlers: Mapping[OperationType, RetryHandler],
    *,
    batch_size: int,
) -> int:
    """QUEUED 실행을 batch_size만큼 집어 처리하고, 끝낸 실행 수를 반환한다."""
    now = datetime.now(UTC)
    claimed = repository.claim_queued(batch_size, now)
    finished = 0
    for execution in claimed:
        handler = handlers.get(execution.operation_type)
        if handler is None:
            # 담당 파이프라인이 없으면 실패로 만들지 않고 다시 대기로 돌린다.
            _release(repository, execution)
            logger.warning(
                "재시도 handler 없음: request_id=%s execution_no=%d operation_type=%s",
                execution.request_id,
                execution.execution_no,
                execution.operation_type.value,
            )
            continue
        finished += _run_handler(repository, execution, handler)
    return finished


def _run_handler(
    repository: OperationRepository, execution: OperationExecution, handler: RetryHandler
) -> int:
    try:
        outcome = handler(execution)
    except RetryHandlerError as error:
        repository.mark_failed(
            execution,
            error_code=error.error_code,
            failed_step=error.failed_step,
            retryable=error.retryable,
            now=datetime.now(UTC),
        )
        logger.info(
            "재시도 실패: request_id=%s execution_no=%d error_code=%s failed_step=%s",
            execution.request_id,
            execution.execution_no,
            error.error_code.value,
            error.failed_step.value,
        )
        return 1
    except Exception:
        # 예상 밖 예외는 표준 오류로 기록한다. traceback은 로그에만 남긴다.
        logger.exception(
            "재시도 처리 중 예상 밖 오류: request_id=%s execution_no=%d",
            execution.request_id,
            execution.execution_no,
        )
        repository.mark_failed(
            execution,
            error_code=AnalysisErrorCode.AI_GENERATION_FAILED,
            failed_step=FailedStep.AI_GENERATION,
            retryable=True,
            now=datetime.now(UTC),
        )
        return 1
    repository.mark_succeeded(
        execution,
        result_status=outcome.result_status,
        missing_evidence_types=outcome.missing_evidence_types,
        available_actions=outcome.available_actions,
        now=datetime.now(UTC),
    )
    logger.info(
        "재시도 완료: request_id=%s execution_no=%d result_status=%s",
        execution.request_id,
        execution.execution_no,
        outcome.result_status.value,
    )
    return 1


def _release(repository: OperationRepository, execution: OperationExecution) -> None:
    """선점한 실행을 다시 QUEUED로 돌린다. 실패로 기록하지 않는다."""
    repository.release_claim(execution, datetime.now(UTC))
