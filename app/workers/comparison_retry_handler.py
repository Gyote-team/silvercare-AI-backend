"""비교 작업의 재시도 handler다.

재시도는 요청 본문 없이 들어오므로, 비교 작업에 적힌 두 방문에서 문서 범위를 DB로 다시
구해 매칭을 처음부터 실행한다. 그래서 비교는 AI 쪽에서 스스로 재시작할 수 있다.
"""

import logging
from uuid import UUID

from app.application.ports.comparison_repository import ComparisonRepository
from app.application.ports.operation_repository import OperationExecution
from app.application.use_cases.match_comparison_tests import (
    MatchComparisonTestsUseCase,
    MatchRejection,
)
from app.contracts.comparison import MatchTestsRequest
from app.domain.operation.error_code import AnalysisErrorCode, FailedStep
from app.workers.retry_worker import RetryHandlerError, RetryOutcomeValue

logger = logging.getLogger(__name__)


class ComparisonRetryHandler:
    """비교 작업을 DB 상태만으로 다시 실행한다."""

    def __init__(
        self,
        repository: ComparisonRepository,
        use_case: MatchComparisonTestsUseCase,
    ) -> None:
        self._repository = repository
        self._use_case = use_case

    def __call__(self, execution: OperationExecution) -> RetryOutcomeValue:
        """실행의 target_id를 비교 작업으로 보고 매칭을 다시 돌린다."""
        comparison_id = execution.target_id
        if comparison_id is None:
            raise RetryHandlerError(
                AnalysisErrorCode.SOURCE_NOT_READY,
                FailedStep.INPUT_VALIDATION,
                retryable=False,
            )
        request = self._build_request(comparison_id)
        outcome = self._use_case.run(comparison_id, request)
        if outcome.response is None:
            error_code, failed_step, retryable = _failure(outcome.rejection)
            raise RetryHandlerError(error_code, failed_step, retryable=retryable)
        return RetryOutcomeValue(outcome.response.result_status)

    def _build_request(self, comparison_id: UUID) -> MatchTestsRequest:
        """비교 작업의 두 방문에서 문서 범위를 다시 구한다."""
        target = self._repository.find_target(comparison_id)
        if target is None:
            raise RetryHandlerError(
                AnalysisErrorCode.SOURCE_NOT_READY,
                FailedStep.INPUT_VALIDATION,
                retryable=False,
            )
        current = self._repository.find_visit_document_ids(target.current_visit_id)
        previous = self._repository.find_visit_document_ids(target.previous_visit_id)
        if not current or not previous:
            # 비교할 문서가 아직 없으면 원본이 준비되지 않은 것이다. 다시 시도할 수 있다.
            raise RetryHandlerError(
                AnalysisErrorCode.SOURCE_NOT_READY, FailedStep.DOCUMENT_SEARCH, retryable=True
            )
        return MatchTestsRequest(
            current_document_ids=list(current), previous_document_ids=list(previous)
        )


def _failure(
    rejection: MatchRejection | None,
) -> tuple[AnalysisErrorCode, FailedStep, bool]:
    if rejection is MatchRejection.SCOPE_VIOLATION:
        return AnalysisErrorCode.ACCESS_DENIED, FailedStep.ACCESS_VALIDATION, False
    return AnalysisErrorCode.SOURCE_NOT_READY, FailedStep.INPUT_VALIDATION, False
