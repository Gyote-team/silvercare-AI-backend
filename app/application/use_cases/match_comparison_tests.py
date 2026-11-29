"""진료기록 비교의 검사 항목 매칭과 단위 검증을 묶어 실행한다.

매칭과 단위 검증을 한 번에 하는 이유는 comparison_items.unit_status가 NOT NULL이기
때문이다. 매칭만 저장하면 단위 상태가 빈 행이 남는다.

비교할 수 없는 항목은 사유와 함께 남기고 변화량을 내지 않는다. 의학적 정상·비정상
판단은 생성하지 않는다.
"""

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from uuid import UUID, uuid4

from app.application.ports.comparison_repository import (
    ComparisonItemRecord,
    ComparisonRepository,
    ComparisonTarget,
    StoredCitation,
)
from app.application.ports.operation_repository import (
    OperationExecution,
    OperationRepository,
)
from app.contracts.comparison import (
    CitationPairView,
    ComparisonCitationsResponse,
    ComparisonCitationView,
    ComparisonItemView,
    MatchedSideView,
    MatchTestsRequest,
    MatchTestsResponse,
    ValidateUnitsResponse,
)
from app.domain.comparison.matching import (
    ComparisonCandidate,
    ComparisonMatch,
    MatchStatus,
    match_tests,
)
from app.domain.comparison.normalization import NORMALIZATION_RULE_VERSION, normalize_test_name
from app.domain.comparison.unit_validation import (
    UNIT_CONVERSION_RULE_VERSION,
    UnitStatus,
    validate_units,
)
from app.domain.operation.error_code import AnalysisErrorCode, FailedStep
from app.domain.operation.status import JobStatus, OperationType, ResultStatus

logger = logging.getLogger(__name__)


class MatchRejection(StrEnum):
    """매칭을 실행하지 못한 이유. 거절은 예외가 아니라 값으로 돌려준다."""

    NOT_FOUND = "NOT_FOUND"
    SCOPE_VIOLATION = "SCOPE_VIOLATION"


@dataclass(frozen=True)
class MatchOutcome:
    """매칭 결과. 거절이면 response가 없다."""

    response: MatchTestsResponse | None = None
    rejection: MatchRejection | None = None


class MatchComparisonTestsUseCase:
    """같은 검사끼리 짝을 짓고 단위를 검증해 비교 결과를 저장한다."""

    def __init__(
        self,
        repository: ComparisonRepository,
        operation_repository: OperationRepository | None = None,
    ) -> None:
        self._repository = repository
        # 최초 실행도 공통 작업 이력에 남겨, 상태 조회와 재시도가 같은 행을 보게 한다.
        self._operations = operation_repository

    def run(self, comparison_id: UUID, request: MatchTestsRequest) -> MatchOutcome:
        """문서 범위를 확인한 뒤 매칭·단위 검증을 실행하고 결과를 저장한다."""
        target = self._repository.find_target(comparison_id)
        if target is None:
            return MatchOutcome(rejection=MatchRejection.NOT_FOUND)

        execution = self._start_execution(target)
        try:
            current_scope = self._repository.find_lab_candidates(
                target.patient_id, request.current_document_ids
            )
            previous_scope = self._repository.find_lab_candidates(
                target.patient_id, request.previous_document_ids
            )
            # 허용 범위 밖 문서가 섞여 있으면 결과를 만들지 않고 끊는다.
            foreign = current_scope.foreign_document_ids | previous_scope.foreign_document_ids
            if foreign:
                self._repository.mark_failed(
                    comparison_id,
                    error_code=AnalysisErrorCode.ACCESS_DENIED.value,
                    failed_step=FailedStep.ACCESS_VALIDATION.value,
                    retryable=False,
                    now=datetime.now(UTC),
                )
                self._fail_execution(
                    execution,
                    error_code=AnalysisErrorCode.ACCESS_DENIED,
                    failed_step=FailedStep.ACCESS_VALIDATION,
                    retryable=False,
                )
                logger.warning(
                    "비교 범위 위반: comparison_id=%s foreign_document_count=%d",
                    comparison_id,
                    len(foreign),
                )
                return MatchOutcome(rejection=MatchRejection.SCOPE_VIOLATION)

            # 사용자가 검사를 하나 골랐으면 그 검사만 비교한다. 고르지 않은 검사의 단위
            # 불일치까지 결과의 완성도와 제외 개수에 섞이지 않게 한다.
            previous_candidates = _select_test(list(previous_scope.candidates), target.test_item)
            current_candidates = _select_test(list(current_scope.candidates), target.test_item)
            matches = match_tests(previous_candidates, current_candidates)
            records = tuple(_to_record(match) for match in matches)
            now = datetime.now(UTC)
            citations = self._repository.replace_items(comparison_id, records, now=now)

            excluded_reasons = _excluded_reasons(records, citations)
            comparable = _comparable_count(records, citations)
            result_status = _result_status(records, comparable, excluded_reasons)
            self._repository.mark_result(
                comparison_id,
                result_status=result_status,
                excluded_item_count=len(records) - comparable,
                excluded_reasons=excluded_reasons,
                now=now,
            )
        except Exception:
            self._repository.mark_failed(
                comparison_id,
                error_code=AnalysisErrorCode.AI_GENERATION_FAILED.value,
                failed_step=FailedStep.EXTRACTION.value,
                retryable=True,
                now=datetime.now(UTC),
            )
            self._fail_execution(
                execution,
                error_code=AnalysisErrorCode.AI_GENERATION_FAILED,
                failed_step=FailedStep.EXTRACTION,
                retryable=True,
            )
            logger.exception("비교 처리 실패: comparison_id=%s", comparison_id)
            raise
        self._succeed_execution(execution, result_status)
        logger.info(
            "비교 매칭 완료: comparison_id=%s items=%d comparable=%d result_status=%s",
            comparison_id,
            len(records),
            comparable,
            result_status.value,
        )
        return MatchOutcome(
            response=MatchTestsResponse(
                comparison_id=comparison_id,
                current_visit_id=target.current_visit_id,
                previous_visit_id=target.previous_visit_id,
                job_status=JobStatus.SUCCEEDED,
                result_status=result_status,
                items=[_to_view(record, citations) for record in records],
                excluded_item_count=len(records) - comparable,
                excluded_reasons=list(excluded_reasons),
                normalization_rule_version=NORMALIZATION_RULE_VERSION,
                conversion_rule_version=UNIT_CONVERSION_RULE_VERSION,
            )
        )
    def _start_execution(self, target: ComparisonTarget) -> OperationExecution | None:
        """최초 실행을 공통 작업 이력에 남긴다. 저장소가 없으면 아무것도 하지 않는다.

        이력 기록이 실패해도 비교 자체는 계속한다. 상태 조회가 안 되는 것보다
        비교 결과를 못 주는 것이 사용자에게 더 큰 손해다.
        """
        if self._operations is None:
            return None
        try:
            return self._operations.start_initial(
                request_id=target.request_id,
                patient_id=target.patient_id,
                requested_by_user_id=target.requested_by_user_id,
                operation_type=OperationType.COMPARISON,
                target_id=target.comparison_id,
                now=datetime.now(UTC),
            )
        except Exception:
            logger.exception(
                "최초 작업 이력을 남기지 못했다: comparison_id=%s", target.comparison_id
            )
            return None

    def _succeed_execution(
        self, execution: OperationExecution | None, result_status: ResultStatus
    ) -> None:
        if self._operations is None or execution is None:
            return
        try:
            self._operations.mark_succeeded(
                execution, result_status=result_status, now=datetime.now(UTC)
            )
        except Exception:
            logger.exception(
                "작업 이력을 성공으로 끝내지 못했다: request_id=%s", execution.request_id
            )

    def _fail_execution(
        self,
        execution: OperationExecution | None,
        *,
        error_code: AnalysisErrorCode,
        failed_step: FailedStep,
        retryable: bool,
    ) -> None:
        if self._operations is None or execution is None:
            return
        try:
            self._operations.mark_failed(
                execution,
                error_code=error_code,
                failed_step=failed_step,
                retryable=retryable,
                now=datetime.now(UTC),
            )
        except Exception:
            logger.exception(
                "작업 이력을 실패로 끝내지 못했다: request_id=%s", execution.request_id
            )







class ComparisonQueryUseCase:
    """저장된 비교 결과를 단위 검증·근거 관점으로 추려 돌려준다."""

    def __init__(self, repository: ComparisonRepository) -> None:
        self._repository = repository

    def unit_validation(self, comparison_id: UUID) -> ValidateUnitsResponse | None:
        """FC-11-01-02. 저장된 항목의 단위 검증 결과를 다시 계산하지 않고 읽어 준다."""
        if self._repository.find_target(comparison_id) is None:
            return None
        records = self._repository.find_items(comparison_id)
        citations = self._repository.find_citations(comparison_id)
        return ValidateUnitsResponse(
            comparison_id=comparison_id,
            items=[_to_view(record, citations) for record in records],
            conversion_rule_version=UNIT_CONVERSION_RULE_VERSION,
        )

    def citations(self, comparison_id: UUID) -> ComparisonCitationsResponse | None:
        """FC-11-02-01. 항목별 이전·현재 근거를 돌려준다. 한쪽이 없으면 None이다."""
        if self._repository.find_target(comparison_id) is None:
            return None
        citations = self._repository.find_citations(comparison_id)
        by_item: dict[UUID, dict[str, StoredCitation]] = {}
        for citation in citations:
            by_item.setdefault(citation.item_id, {})[citation.side] = citation
        return ComparisonCitationsResponse(
            comparison_id=comparison_id,
            items=[
                CitationPairView(
                    item_id=item_id,
                    previous=_to_citation_view(sides.get("PREVIOUS")),
                    current=_to_citation_view(sides.get("CURRENT")),
                )
                for item_id, sides in sorted(by_item.items(), key=lambda pair: str(pair[0]))
            ],
        )


def _to_record(match: ComparisonMatch) -> ComparisonItemRecord:
    """매칭 결과에 단위 검증을 붙여 저장할 모습으로 만든다."""
    if match.match_status is not MatchStatus.MATCHED:
        # 짝이 아니면 단위를 볼 필요가 없다. 변화량도 내지 않는다.
        return ComparisonItemRecord(
            item_id=uuid4(),
            test_name=match.test_name,
            previous=match.previous,
            current=match.current,
            match_status=match.match_status,
            match_confidence=match.match_confidence,
            unmatched_reason=match.unmatched_reason,
            unit_status=UnitStatus.NOT_COMPARABLE,
            comparison_value_previous=None,
            comparison_value_current=None,
            comparison_unit=None,
            difference=None,
            change_type=None,
            conversion_rule_version=None,
            not_comparable_reason=None,
        )
    assert match.previous is not None and match.current is not None
    validation = validate_units(
        match.previous.raw_value,
        match.previous.unit,
        match.current.raw_value,
        match.current.unit,
    )
    return ComparisonItemRecord(
        item_id=uuid4(),
        test_name=match.test_name,
        previous=match.previous,
        current=match.current,
        match_status=match.match_status,
        match_confidence=match.match_confidence,
        unmatched_reason=None,
        unit_status=validation.status,
        comparison_value_previous=validation.comparison_value_previous,
        comparison_value_current=validation.comparison_value_current,
        comparison_unit=validation.comparison_unit,
        difference=validation.difference,
        change_type=validation.change_type,
        conversion_rule_version=validation.conversion_rule_version,
        not_comparable_reason=validation.not_comparable_reason,
    )


def _has_both_citations(
    record: ComparisonItemRecord, citations: tuple[StoredCitation, ...]
) -> bool:
    """항목에 이전·현재 근거가 모두 있는지 본다."""
    sides = {citation.side for citation in citations if citation.item_id == record.item_id}
    return {"PREVIOUS", "CURRENT"} <= sides


def _is_comparable(record: ComparisonItemRecord, citations: tuple[StoredCitation, ...]) -> bool:
    """비교가 성립한 항목인지 본다.

    짝이 맞고, 단위가 검증됐고, 양쪽 원문 근거가 모두 있어야 한다. 한쪽 근거라도
    없으면 완전한 비교로 보지 않는다.
    """
    if record.match_status is not MatchStatus.MATCHED:
        return False
    if record.unit_status is UnitStatus.NOT_COMPARABLE:
        return False
    return _has_both_citations(record, citations)


def _comparable_count(
    records: tuple[ComparisonItemRecord, ...], citations: tuple[StoredCitation, ...]
) -> int:
    return sum(1 for record in records if _is_comparable(record, citations))


def _excluded_reasons(
    records: tuple[ComparisonItemRecord, ...], citations: tuple[StoredCitation, ...]
) -> tuple[str, ...]:
    """비교하지 못한 사유를 중복 없이 모은다. 순서는 안정적으로 둔다."""
    reasons: list[str] = []
    for record in records:
        if _is_comparable(record, citations):
            continue
        if record.not_comparable_reason is not None:
            reason = record.not_comparable_reason.value
        elif record.unmatched_reason is not None:
            reason = record.unmatched_reason.value
        elif record.match_status is MatchStatus.MATCHED:
            reason = "CITATION_MISSING"
        else:
            reason = "UNMATCHED"
        if reason not in reasons:
            reasons.append(reason)
    return tuple(sorted(reasons))


def _result_status(
    records: tuple[ComparisonItemRecord, ...], comparable: int, excluded_reasons: tuple[str, ...]
) -> ResultStatus:
    """비교할 수 있는 항목이 하나도 없으면 INSUFFICIENT, 일부만이면 PARTIAL이다."""
    if comparable == 0:
        return ResultStatus.INSUFFICIENT
    if excluded_reasons or comparable != len(records):
        return ResultStatus.PARTIAL
    return ResultStatus.COMPLETE


def _to_view(
    record: ComparisonItemRecord, citations: tuple[StoredCitation, ...]
) -> ComparisonItemView:
    by_side = {
        citation.side: citation for citation in citations if citation.item_id == record.item_id
    }
    return ComparisonItemView(
        item_id=record.item_id,
        test_name=record.test_name,
        previous=_to_side_view(record.previous, by_side.get("PREVIOUS")),
        current=_to_side_view(record.current, by_side.get("CURRENT")),
        match_status=record.match_status,
        match_confidence=record.match_confidence,
        unmatched_reason=record.unmatched_reason,
        original_previous_value=None if record.previous is None else record.previous.raw_value,
        original_previous_unit=None if record.previous is None else record.previous.unit,
        original_current_value=None if record.current is None else record.current.raw_value,
        original_current_unit=None if record.current is None else record.current.unit,
        comparison_value_previous=record.comparison_value_previous,
        comparison_value_current=record.comparison_value_current,
        comparison_unit=record.comparison_unit,
        difference=record.difference,
        change_type=record.change_type,
        unit_status=record.unit_status,
        conversion_rule_version=record.conversion_rule_version,
        not_comparable_reason=record.not_comparable_reason,
    )


def _to_side_view(
    candidate: ComparisonCandidate | None, citation: StoredCitation | None
) -> MatchedSideView | None:
    if candidate is None or citation is None:
        return None
    return MatchedSideView(
        source_item_id=candidate.source_item_id,
        raw_name=candidate.raw_name,
        value=candidate.raw_value,
        unit=candidate.unit,
        citation_id=citation.citation_id,
    )


def _to_citation_view(citation: StoredCitation | None) -> ComparisonCitationView | None:
    if citation is None or citation.source_item_id is None:
        return None
    return ComparisonCitationView(
        citation_id=citation.citation_id,
        source_item_id=citation.source_item_id,
        document_id=citation.document_id,
        page_no=citation.page_no,
        source_text=citation.source_text,
    )

def _select_test(
    candidates: list[ComparisonCandidate], test_item: str | None
) -> list[ComparisonCandidate]:
    """고른 검사의 항목만 남긴다. 고르지 않았으면 전부 그대로 둔다.

    고른 이름도 후보 이름과 같은 규칙으로 표준화해서 맞춘다. 사용자가 "당화혈색소"로
    골라도 문서에 "HbA1c"로 적혀 있으면 같은 검사로 보아야 한다.
    """
    if test_item is None or not test_item.strip():
        return candidates
    selected = normalize_test_name(test_item)
    if selected is None:
        return candidates
    return [
        candidate
        for candidate in candidates
        if normalize_test_name(candidate.raw_name) == selected
    ]
