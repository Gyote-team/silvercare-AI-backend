"""비교 매칭 유스케이스 테스트. 저장소는 가짜로 두고 결과 완성도 규칙을 검증한다."""

from datetime import datetime
from decimal import Decimal
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from app.application.ports.comparison_repository import (
    CandidateScope,
    ComparisonItemRecord,
    ComparisonTarget,
    StoredCitation,
)
from app.application.use_cases.match_comparison_tests import (
    ComparisonQueryUseCase,
    MatchComparisonTestsUseCase,
    MatchRejection,
)
from app.contracts.comparison import MatchTestsRequest
from app.domain.comparison.matching import ComparisonCandidate, MatchStatus
from app.domain.comparison.unit_validation import UnitStatus
from app.domain.operation.status import JobStatus, ResultStatus

COMPARISON_ID = UUID("30303030-3030-3030-3030-303030303030")
PATIENT_ID = UUID("22222222-2222-2222-2222-222222222222")
REQUEST_ID = "cmp-request-1"
REQUESTER_ID = uuid4()
CURRENT_VISIT = UUID("51515151-5151-5151-5151-515151515151")
PREVIOUS_VISIT = UUID("42424242-4242-4242-4242-424242424242")
CURRENT_DOC = UUID("aaaaaaaa-0000-0000-0000-00000000000a")
PREVIOUS_DOC = UUID("bbbbbbbb-0000-0000-0000-00000000000b")


def candidate(
    name: str | None, value: str | None, unit: str | None, document_id: UUID
) -> ComparisonCandidate:
    return ComparisonCandidate(
        source_item_id=uuid4(),
        document_id=document_id,
        raw_name=name,
        raw_value=value,
        unit=unit,
        source_text=f"{name} {value} {unit}",
        page_no=1,
    )


class FakeRepository:
    """항목을 메모리에 담고, 근거는 양쪽 후보가 있을 때만 만든다."""

    def __init__(
        self,
        previous: list[ComparisonCandidate],
        current: list[ComparisonCandidate],
        *,
        target: ComparisonTarget | None = None,
        foreign: frozenset[UUID] = frozenset(),
        excluded: frozenset[UUID] = frozenset(),
        drop_citation_side: str | None = None,
        fail_candidate_lookup: bool = False,
    ) -> None:
        self._previous = previous
        self._current = current
        self._target = target or ComparisonTarget(
            comparison_id=COMPARISON_ID,
            request_id=REQUEST_ID,
            patient_id=PATIENT_ID,
            requested_by_user_id=REQUESTER_ID,
            current_visit_id=CURRENT_VISIT,
            previous_visit_id=PREVIOUS_VISIT,
            test_item=None,
        )
        self._foreign = foreign
        self._excluded = excluded
        self._drop_citation_side = drop_citation_side
        self._fail_candidate_lookup = fail_candidate_lookup
        self.items: tuple[ComparisonItemRecord, ...] = ()
        self.citations: tuple[StoredCitation, ...] = ()
        self.result: tuple[ResultStatus, int, tuple[str, ...]] | None = None
        self.failure: tuple[str, str, bool] | None = None

    def find_target(self, comparison_id: UUID) -> ComparisonTarget | None:
        return self._target if comparison_id == self._target.comparison_id else None

    def find_lab_candidates(self, patient_id: UUID, document_ids: list[UUID]) -> CandidateScope:
        if self._fail_candidate_lookup:
            raise RuntimeError("synthetic candidate lookup failure")
        side = self._current if CURRENT_DOC in document_ids else self._previous
        return CandidateScope(
            candidates=tuple(side),
            excluded_document_ids=self._excluded,
            foreign_document_ids=self._foreign,
        )

    def replace_items(
        self, comparison_id: UUID, items: tuple[ComparisonItemRecord, ...], *, now: datetime
    ) -> tuple[StoredCitation, ...]:
        self.items = items
        citations: list[StoredCitation] = []
        for record in items:
            for side, source in (("PREVIOUS", record.previous), ("CURRENT", record.current)):
                if source is None or side == self._drop_citation_side:
                    continue
                citations.append(
                    StoredCitation(
                        citation_id=uuid4(),
                        item_id=record.item_id,
                        side=side,
                        source_item_id=source.source_item_id,
                        document_id=source.document_id,
                        page_no=source.page_no,
                        source_text=source.source_text,
                    )
                )
        self.citations = tuple(citations)
        return self.citations

    def mark_result(
        self,
        comparison_id: UUID,
        *,
        result_status: ResultStatus,
        excluded_item_count: int,
        excluded_reasons: tuple[str, ...],
        now: datetime,
    ) -> None:
        self.result = (result_status, excluded_item_count, excluded_reasons)

    def mark_failed(
        self,
        comparison_id: UUID,
        *,
        error_code: str,
        failed_step: str,
        retryable: bool,
        now: datetime,
    ) -> None:
        self.failure = (error_code, failed_step, retryable)

    def find_items(self, comparison_id: UUID) -> tuple[ComparisonItemRecord, ...]:
        return self.items

    def find_citations(self, comparison_id: UUID) -> tuple[StoredCitation, ...]:
        return self.citations


def request() -> MatchTestsRequest:
    return MatchTestsRequest(
        current_document_ids=[CURRENT_DOC], previous_document_ids=[PREVIOUS_DOC]
    )


def test_all_comparable_items_make_a_complete_result() -> None:
    """모든 항목이 짝이 맞고 단위가 같고 근거가 둘이면 COMPLETE다."""
    repository = FakeRepository(
        previous=[candidate("HbA1c", "6.2", "%", PREVIOUS_DOC)],
        current=[candidate("당화혈색소", "6.5", "%", CURRENT_DOC)],
    )

    outcome = MatchComparisonTestsUseCase(repository).run(COMPARISON_ID, request())

    assert outcome.response is not None
    assert outcome.response.job_status is JobStatus.SUCCEEDED
    assert outcome.response.result_status is ResultStatus.COMPLETE
    assert outcome.response.excluded_item_count == 0
    assert outcome.response.excluded_reasons == []
    item = outcome.response.items[0]
    assert item.match_status is MatchStatus.MATCHED
    assert item.unit_status is UnitStatus.VALID
    assert item.difference == Decimal("0.3")
    # 원본 표기를 그대로 보존한다.
    assert (item.original_previous_value, item.original_previous_unit) == ("6.2", "%")


def test_unit_mismatch_makes_a_partial_result_without_difference() -> None:
    """단위를 맞출 수 없으면 그 항목만 빠지고 변화량도 내지 않는다."""
    repository = FakeRepository(
        previous=[
            candidate("HbA1c", "6.2", "%", PREVIOUS_DOC),
            candidate("Glucose", "100", "mg/dL", PREVIOUS_DOC),
        ],
        current=[
            candidate("HbA1c", "6.5", "%", CURRENT_DOC),
            candidate("Glucose", "5.5", "mmol/L", CURRENT_DOC),
        ],
    )

    outcome = MatchComparisonTestsUseCase(repository).run(COMPARISON_ID, request())

    assert outcome.response is not None
    assert outcome.response.result_status is ResultStatus.PARTIAL
    assert outcome.response.excluded_item_count == 1
    assert outcome.response.excluded_reasons == ["UNIT_NOT_COMPARABLE"]
    glucose = next(item for item in outcome.response.items if item.test_name == "GLUCOSE")
    assert glucose.unit_status is UnitStatus.NOT_COMPARABLE
    assert glucose.difference is None
    assert glucose.change_type is None
    # 원본 값은 남는다. 숨기는 것은 변화량뿐이다.
    assert glucose.original_current_value == "5.5"


def test_no_comparable_item_makes_an_insufficient_result() -> None:
    """비교할 수 있는 항목이 하나도 없으면 INSUFFICIENT다."""
    repository = FakeRepository(
        previous=[candidate("HbA1c", "6.2", "%", PREVIOUS_DOC)],
        current=[candidate("CRP", "0.3", "mg/L", CURRENT_DOC)],
    )

    outcome = MatchComparisonTestsUseCase(repository).run(COMPARISON_ID, request())

    assert outcome.response is not None
    assert outcome.response.result_status is ResultStatus.INSUFFICIENT
    assert repository.result is not None and repository.result[0] is ResultStatus.INSUFFICIENT


def test_missing_one_citation_side_is_not_complete() -> None:
    """양쪽 근거 중 하나라도 없으면 완전한 결과로 표시하지 않는다."""
    repository = FakeRepository(
        previous=[candidate("HbA1c", "6.2", "%", PREVIOUS_DOC)],
        current=[candidate("HbA1c", "6.5", "%", CURRENT_DOC)],
        drop_citation_side="PREVIOUS",
    )

    outcome = MatchComparisonTestsUseCase(repository).run(COMPARISON_ID, request())

    assert outcome.response is not None
    assert outcome.response.result_status is not ResultStatus.COMPLETE
    assert outcome.response.result_status is ResultStatus.INSUFFICIENT
    assert "CITATION_MISSING" in outcome.response.excluded_reasons


def test_unmatched_item_is_recorded_without_unit_check() -> None:
    """짝이 아닌 항목은 단위를 보지 않고 NOT_COMPARABLE로 남긴다."""
    repository = FakeRepository(
        previous=[candidate("HbA1c", "6.2", "%", PREVIOUS_DOC)],
        current=[
            candidate("HbA1c", "6.5", "%", CURRENT_DOC),
            candidate("CRP", "0.3", "mg/L", CURRENT_DOC),
        ],
    )

    outcome = MatchComparisonTestsUseCase(repository).run(COMPARISON_ID, request())

    assert outcome.response is not None
    crp = next(item for item in outcome.response.items if item.test_name == "CRP")
    assert crp.match_status is MatchStatus.UNMATCHED
    assert crp.unit_status is UnitStatus.NOT_COMPARABLE
    assert crp.difference is None
    assert crp.not_comparable_reason is None
    assert outcome.response.result_status is ResultStatus.PARTIAL


def test_foreign_document_is_rejected_and_marked_failed() -> None:
    """허용 범위 밖 문서가 섞이면 결과를 만들지 않고 실패로 기록한다."""
    foreign = uuid4()
    repository = FakeRepository(
        previous=[candidate("HbA1c", "6.2", "%", PREVIOUS_DOC)],
        current=[candidate("HbA1c", "6.5", "%", CURRENT_DOC)],
        foreign=frozenset({foreign}),
    )

    outcome = MatchComparisonTestsUseCase(repository).run(COMPARISON_ID, request())

    assert outcome.response is None
    assert outcome.rejection is MatchRejection.SCOPE_VIOLATION
    assert repository.failure == ("ACCESS_DENIED", "ACCESS_VALIDATION", False)
    # 범위 위반이면 항목을 저장하지 않는다.
    assert repository.items == ()


def test_unknown_comparison_is_rejected() -> None:
    repository = FakeRepository(previous=[], current=[])

    outcome = MatchComparisonTestsUseCase(repository).run(uuid4(), request())

    assert outcome.rejection is MatchRejection.NOT_FOUND
    assert repository.failure is None


def test_rule_versions_are_reported() -> None:
    """어느 규칙으로 나온 결과인지 응답에 남긴다."""
    repository = FakeRepository(
        previous=[candidate("HbA1c", "6.2", "%", PREVIOUS_DOC)],
        current=[candidate("HbA1c", "6.5", "%", CURRENT_DOC)],
    )

    outcome = MatchComparisonTestsUseCase(repository).run(COMPARISON_ID, request())

    assert outcome.response is not None
    assert outcome.response.normalization_rule_version == "name-rules-v1"
    assert outcome.response.conversion_rule_version == "unit-rules-v1"


def test_converted_item_keeps_rule_version() -> None:
    repository = FakeRepository(
        previous=[candidate("Hemoglobin", "1.2", "g/dL", PREVIOUS_DOC)],
        current=[candidate("Hgb", "1300", "mg/dL", CURRENT_DOC)],
    )

    outcome = MatchComparisonTestsUseCase(repository).run(COMPARISON_ID, request())

    assert outcome.response is not None
    item = outcome.response.items[0]
    assert item.unit_status is UnitStatus.CONVERTED
    assert item.conversion_rule_version == "unit-rules-v1"
    assert item.comparison_value_previous == Decimal("1200.000")
    # 원본 값과 단위는 바뀌지 않는다.
    assert (item.original_previous_value, item.original_previous_unit) == ("1.2", "g/dL")


def test_no_medical_judgement_fields_exist() -> None:
    """응답에 정상·비정상 판단을 담는 필드가 없어야 한다."""
    repository = FakeRepository(
        previous=[candidate("HbA1c", "6.2", "%", PREVIOUS_DOC)],
        current=[candidate("HbA1c", "6.5", "%", CURRENT_DOC)],
    )

    outcome = MatchComparisonTestsUseCase(repository).run(COMPARISON_ID, request())

    assert outcome.response is not None
    fields = set(outcome.response.items[0].model_dump().keys())
    for forbidden in ("abnormal", "is_normal", "interpretation", "assessment", "reference_range"):
        assert forbidden not in fields


def test_overlapping_document_scope_is_refused_by_contract() -> None:
    """같은 문서를 양쪽에 넣으면 계약에서 막는다."""
    with pytest.raises(ValueError, match="겹칩니다"):
        MatchTestsRequest(current_document_ids=[CURRENT_DOC], previous_document_ids=[CURRENT_DOC])


def test_query_use_case_pairs_citations_by_item() -> None:
    """근거 조회는 항목별로 이전·현재를 묶어 돌려준다."""
    repository = FakeRepository(
        previous=[candidate("HbA1c", "6.2", "%", PREVIOUS_DOC)],
        current=[candidate("HbA1c", "6.5", "%", CURRENT_DOC)],
    )
    MatchComparisonTestsUseCase(repository).run(COMPARISON_ID, request())

    response = ComparisonQueryUseCase(repository).citations(COMPARISON_ID)

    assert response is not None
    pair = response.items[0]
    assert pair.previous is not None and pair.current is not None
    assert pair.previous.source_text == "HbA1c 6.2 %"
    assert pair.current.source_text == "HbA1c 6.5 %"


def test_query_use_case_returns_none_for_unknown_comparison() -> None:
    repository = FakeRepository(previous=[], current=[])

    assert ComparisonQueryUseCase(repository).citations(uuid4()) is None
    assert ComparisonQueryUseCase(repository).unit_validation(uuid4()) is None


def test_selected_test_item_restricts_both_sides() -> None:
    """검사를 하나 골랐으면 그 검사만 비교한다.

    고르지 않은 검사의 단위 불일치가 결과의 완성도와 제외 개수에 섞이면, 사용자가
    고른 검사는 멀쩡한데도 결과가 PARTIAL로 내려간다.
    """
    repository = FakeRepository(
        previous=[
            candidate("HbA1c", "6.2", "%", PREVIOUS_DOC),
            candidate("Glucose", "100", "mg/dL", PREVIOUS_DOC),
        ],
        current=[
            candidate("당화혈색소", "6.5", "%", CURRENT_DOC),
            candidate("혈당", "5.5", "mmol/L", CURRENT_DOC),
        ],
        target=ComparisonTarget(
            comparison_id=COMPARISON_ID,
            request_id=REQUEST_ID,
            patient_id=PATIENT_ID,
            requested_by_user_id=REQUESTER_ID,
            current_visit_id=CURRENT_VISIT,
            previous_visit_id=PREVIOUS_VISIT,
            test_item="HbA1c",
        ),
    )

    outcome = MatchComparisonTestsUseCase(repository).run(COMPARISON_ID, request())

    assert outcome.response is not None
    assert [item.test_name for item in outcome.response.items] == ["HBA1C"]
    assert outcome.response.result_status is ResultStatus.COMPLETE
    assert outcome.response.excluded_item_count == 0
    assert outcome.response.excluded_reasons == []


def test_selected_test_item_matches_a_synonym_in_the_document() -> None:
    """고른 이름과 문서의 표기가 달라도 같은 검사로 본다."""
    repository = FakeRepository(
        previous=[candidate("HbA1c", "6.2", "%", PREVIOUS_DOC)],
        current=[candidate("당화혈색소", "6.5", "%", CURRENT_DOC)],
        target=ComparisonTarget(
            comparison_id=COMPARISON_ID,
            request_id=REQUEST_ID,
            patient_id=PATIENT_ID,
            requested_by_user_id=REQUESTER_ID,
            current_visit_id=CURRENT_VISIT,
            previous_visit_id=PREVIOUS_VISIT,
            test_item="당화혈색소",
        ),
    )

    outcome = MatchComparisonTestsUseCase(repository).run(COMPARISON_ID, request())

    assert outcome.response is not None
    assert [item.test_name for item in outcome.response.items] == ["HBA1C"]
    assert outcome.response.result_status is ResultStatus.COMPLETE


def test_no_selected_test_item_compares_everything() -> None:
    """검사를 고르지 않았으면 양쪽 전부를 비교한다."""
    repository = FakeRepository(
        previous=[
            candidate("HbA1c", "6.2", "%", PREVIOUS_DOC),
            candidate("Glucose", "100", "mg/dL", PREVIOUS_DOC),
        ],
        current=[
            candidate("당화혈색소", "6.5", "%", CURRENT_DOC),
            candidate("혈당", "110", "mg/dL", CURRENT_DOC),
        ],
    )

    outcome = MatchComparisonTestsUseCase(repository).run(COMPARISON_ID, request())

    assert outcome.response is not None
    assert sorted(item.test_name for item in outcome.response.items) == ["GLUCOSE", "HBA1C"]


def test_selected_test_item_absent_from_documents_yields_no_items() -> None:
    """고른 검사가 어느 문서에도 없으면 비교할 것이 없다."""
    repository = FakeRepository(
        previous=[candidate("HbA1c", "6.2", "%", PREVIOUS_DOC)],
        current=[candidate("당화혈색소", "6.5", "%", CURRENT_DOC)],
        target=ComparisonTarget(
            comparison_id=COMPARISON_ID,
            request_id=REQUEST_ID,
            patient_id=PATIENT_ID,
            requested_by_user_id=REQUESTER_ID,
            current_visit_id=CURRENT_VISIT,
            previous_visit_id=PREVIOUS_VISIT,
            test_item="Creatinine",
        ),
    )

    outcome = MatchComparisonTestsUseCase(repository).run(COMPARISON_ID, request())

    assert outcome.response is not None
    assert outcome.response.items == []
    assert outcome.response.result_status is ResultStatus.INSUFFICIENT


class SpyOperationRepository:
    """최초 실행 기록만 지켜보는 가짜 저장소."""

    def __init__(self, *, fail_start: bool = False) -> None:
        self.started: list[tuple[str, str]] = []
        self.succeeded: list[ResultStatus] = []
        self.failed: list[tuple[str, str, bool]] = []
        self._fail_start = fail_start

    def start_initial(
        self, *, request_id, patient_id, requested_by_user_id, operation_type, target_id, now
    ):
        if self._fail_start:
            raise RuntimeError("일시적인 연결 끊김")
        self.started.append((request_id, operation_type.value))
        return SimpleNamespace(
            request_id=request_id,
            execution_no=1,
            patient_id=patient_id,
            operation_type=operation_type,
            target_id=target_id,
        )

    def mark_succeeded(self, execution, *, result_status, now, **_: object) -> None:
        self.succeeded.append(result_status)

    def mark_failed(self, execution, *, error_code, failed_step, retryable, now) -> None:
        self.failed.append((error_code.value, failed_step.value, retryable))


def test_first_comparison_leaves_an_execution_row_for_the_common_status_path() -> None:
    """최초 비교도 공통 작업 이력에 남아야 상태 조회와 재시도가 찾을 수 있다."""
    repository = FakeRepository(
        previous=[candidate("HbA1c", "6.2", "%", PREVIOUS_DOC)],
        current=[candidate("당화혈색소", "6.5", "%", CURRENT_DOC)],
    )
    operations = SpyOperationRepository()

    outcome = MatchComparisonTestsUseCase(repository, operations).run(COMPARISON_ID, request())

    assert outcome.response is not None
    assert operations.started == [(REQUEST_ID, "COMPARISON")]
    assert operations.succeeded == [ResultStatus.COMPLETE]
    assert operations.failed == []


def test_scope_violation_also_ends_the_execution_as_failed() -> None:
    """범위 위반으로 끊을 때도 작업 이력을 실패로 끝낸다."""
    foreign = uuid4()
    repository = FakeRepository(
        previous=[candidate("HbA1c", "6.2", "%", PREVIOUS_DOC)],
        current=[candidate("당화혈색소", "6.5", "%", CURRENT_DOC)],
        foreign=frozenset({foreign}),
    )
    operations = SpyOperationRepository()

    MatchComparisonTestsUseCase(repository, operations).run(COMPARISON_ID, request())

    assert operations.failed == [("ACCESS_DENIED", "ACCESS_VALIDATION", False)]
    assert operations.succeeded == []


def test_unexpected_comparison_failure_ends_execution_as_retryable_failed() -> None:
    """최초 처리 중 예외가 나도 비교와 공통 실행 이력을 모두 FAILED로 끝낸다."""
    repository = FakeRepository(
        previous=[candidate("HbA1c", "6.2", "%", PREVIOUS_DOC)],
        current=[candidate("HbA1c", "6.5", "%", CURRENT_DOC)],
        fail_candidate_lookup=True,
    )
    operations = SpyOperationRepository()

    with pytest.raises(RuntimeError, match="synthetic candidate lookup failure"):
        MatchComparisonTestsUseCase(repository, operations).run(COMPARISON_ID, request())

    assert repository.failure == ("AI_GENERATION_FAILED", "EXTRACTION", True)
    assert operations.failed == [("AI_GENERATION_FAILED", "EXTRACTION", True)]
    assert operations.succeeded == []


def test_comparison_still_runs_when_the_execution_row_cannot_be_written() -> None:
    """이력을 못 남겨도 비교 결과는 내려줘야 한다. 상태 조회만 못 하는 편이 낫다."""
    repository = FakeRepository(
        previous=[candidate("HbA1c", "6.2", "%", PREVIOUS_DOC)],
        current=[candidate("당화혈색소", "6.5", "%", CURRENT_DOC)],
    )
    operations = SpyOperationRepository(fail_start=True)

    outcome = MatchComparisonTestsUseCase(repository, operations).run(COMPARISON_ID, request())

    assert outcome.response is not None
    assert outcome.response.result_status is ResultStatus.COMPLETE
    assert operations.succeeded == []


def test_use_case_works_without_an_operation_repository() -> None:
    """이력 저장소를 넘기지 않아도 그대로 동작한다."""
    repository = FakeRepository(
        previous=[candidate("HbA1c", "6.2", "%", PREVIOUS_DOC)],
        current=[candidate("당화혈색소", "6.5", "%", CURRENT_DOC)],
    )

    outcome = MatchComparisonTestsUseCase(repository).run(COMPARISON_ID, request())

    assert outcome.response is not None
