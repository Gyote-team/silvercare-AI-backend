"""진료기록 비교 상태와 결과를 읽고 쓰는 포트를 정의한다."""

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Protocol
from uuid import UUID

from app.domain.comparison.matching import ComparisonCandidate, MatchStatus, UnmatchedReason
from app.domain.comparison.unit_validation import ChangeType, NotComparableReason, UnitStatus
from app.domain.operation.status import ResultStatus


@dataclass(frozen=True)
class ComparisonTarget:
    """비교 작업 한 건의 대상. 권한은 Spring이 검증하고 여기서 범위를 다시 확인한다."""

    comparison_id: UUID
    # 공통 작업 이력(ai_operation_executions)과 묶는 키다. Spring이 발급한다.
    request_id: str
    patient_id: UUID
    requested_by_user_id: UUID
    current_visit_id: UUID
    previous_visit_id: UUID
    test_item: str | None


@dataclass(frozen=True)
class CandidateScope:
    """비교 대상으로 받아들인 항목과, 받아들이지 않은 문서다.

    excluded_document_ids는 분석이 끝나지 않았거나 삭제된 문서다. 환자 범위를 벗어난
    문서는 여기 담지 않고 foreign_document_ids로 따로 알린다(403으로 끊어야 한다).
    """

    candidates: tuple[ComparisonCandidate, ...]
    excluded_document_ids: frozenset[UUID]
    foreign_document_ids: frozenset[UUID]


@dataclass(frozen=True)
class ComparisonItemRecord:
    """저장할 비교 항목 한 건. 원본 값과 비교용 값을 모두 담는다."""

    item_id: UUID
    test_name: str
    previous: ComparisonCandidate | None
    current: ComparisonCandidate | None
    match_status: MatchStatus
    match_confidence: Decimal | None
    unmatched_reason: UnmatchedReason | None
    unit_status: UnitStatus
    comparison_value_previous: Decimal | None
    comparison_value_current: Decimal | None
    comparison_unit: str | None
    difference: Decimal | None
    change_type: ChangeType | None
    conversion_rule_version: str | None
    not_comparable_reason: NotComparableReason | None


@dataclass(frozen=True)
class StoredCitation:
    """저장된 원문 근거 한 건."""

    citation_id: UUID
    item_id: UUID
    side: str
    source_item_id: UUID | None
    document_id: UUID
    page_no: int | None
    source_text: str


class ComparisonRepository(Protocol):
    """비교 대상 조회와 결과 저장 인터페이스."""

    def find_target(self, comparison_id: UUID) -> ComparisonTarget | None:
        """비교 작업과 그 대상 방문을 읽는다. 없으면 None이다."""
        ...

    def find_lab_candidates(self, patient_id: UUID, document_ids: list[UUID]) -> CandidateScope:
        """분석이 완료된 문서의 검사 수치 항목만 읽는다.

        최신 성공 분석 한 건만 보고, 삭제된 문서와 분석이 끝나지 않은 문서는 제외한다.
        환자 범위를 벗어난 문서 ID는 foreign_document_ids로 알린다.
        """
        ...

    def replace_items(
        self,
        comparison_id: UUID,
        items: tuple[ComparisonItemRecord, ...],
        *,
        now: datetime,
    ) -> tuple[StoredCitation, ...]:
        """비교 항목과 근거를 새로 저장하고, 저장한 근거를 돌려준다.

        같은 비교를 다시 계산하면 이전 결과를 지우고 새로 넣는다. 한 트랜잭션으로 한다.
        """
        ...

    def mark_result(
        self,
        comparison_id: UUID,
        *,
        result_status: ResultStatus,
        excluded_item_count: int,
        excluded_reasons: tuple[str, ...],
        now: datetime,
    ) -> None:
        """비교 작업을 SUCCEEDED로 끝내고 결과 완성도와 제외 사유를 남긴다."""
        ...

    def mark_failed(
        self,
        comparison_id: UUID,
        *,
        error_code: str,
        failed_step: str,
        retryable: bool,
        now: datetime,
    ) -> None:
        """비교 작업을 FAILED로 끝낸다. 내부 예외 메시지는 저장하지 않는다."""
        ...

    def find_items(self, comparison_id: UUID) -> tuple[ComparisonItemRecord, ...]:
        """저장된 비교 항목을 읽는다."""
        ...

    def find_citations(self, comparison_id: UUID) -> tuple[StoredCitation, ...]:
        """저장된 원문 근거를 읽는다."""
        ...

    def find_visit_document_ids(self, visit_id: UUID) -> tuple[UUID, ...]:
        """그 방문에서 비교에 쓸 수 있는 문서 ID를 읽는다.

        재시도는 요청 본문 없이 DB만으로 다시 실행해야 하므로, 방문에서 문서 범위를
        다시 구한다.
        """
        ...
