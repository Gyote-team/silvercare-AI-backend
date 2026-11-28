"""비교 저장소의 DB 통합 테스트.

문서 범위 분류(타인·삭제·분석 미완료), 최신 성공 분석 한 건만 보기, 결과 교체,
상태 기록을 실제 PostgreSQL에서 확인한다.
"""

from datetime import UTC, datetime
from decimal import Decimal
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker

from app.application.ports.comparison_repository import ComparisonItemRecord
from app.domain.comparison.matching import ComparisonCandidate, MatchStatus
from app.domain.comparison.unit_validation import ChangeType, UnitStatus
from app.domain.operation.status import ResultStatus
from app.infrastructure.db.repositories.comparison_repository import (
    SqlAlchemyComparisonRepository,
)

NOW = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)


@pytest.fixture
def repository(session_factory: sessionmaker[Session]) -> SqlAlchemyComparisonRepository:
    return SqlAlchemyComparisonRepository(session_factory)


class Fixture:
    """비교 한 건과 양쪽 방문·문서·분석·항목을 담는다."""

    def __init__(self, session: Session) -> None:
        self.session = session
        self.user_id = uuid4()
        self.patient_id = uuid4()
        self.current_visit_id = uuid4()
        self.previous_visit_id = uuid4()
        self.comparison_id = uuid4()
        session.execute(
            text(
                "INSERT INTO users (id, account_group_id, name, role)"
                " VALUES (:id, :id, 'test', 'PATIENT')"
            ),
            {"id": self.user_id},
        )
        session.execute(
            text("INSERT INTO patients (id, user_id, invite_code) VALUES (:id, :user_id, :code)"),
            {"id": self.patient_id, "user_id": self.user_id, "code": uuid4().hex[:16].upper()},
        )
        for visit_id in (self.current_visit_id, self.previous_visit_id):
            session.execute(
                text(
                    "INSERT INTO visits (id, patient_id, visited_on)"
                    " VALUES (:id, :patient_id, CURRENT_DATE)"
                ),
                {"id": visit_id, "patient_id": self.patient_id},
            )
        session.execute(
            text(
                "INSERT INTO comparisons (id, request_id, patient_id, requested_by_user_id,"
                " current_visit_id, previous_visit_id)"
                " VALUES (:id, :request_id, :patient_id, :user_id, :current, :previous)"
            ),
            {
                "id": self.comparison_id,
                "request_id": f"comparison-{uuid4().hex[:8]}",
                "patient_id": self.patient_id,
                "user_id": self.user_id,
                "current": self.current_visit_id,
                "previous": self.previous_visit_id,
            },
        )

    def add_document(
        self,
        visit_id: UUID,
        *,
        patient_id: UUID | None = None,
        status: str = "READY",
        deleted: bool = False,
        analysis_status: str | None = "SUCCEEDED",
    ) -> UUID:
        """문서와 (필요하면) 분석 행을 만든다."""
        document_id = uuid4()
        self.session.execute(
            text(
                "INSERT INTO documents (id, visit_id, patient_id, uploader_user_id,"
                " storage_key, file_name, mime_type, file_size_bytes, status, deleted_at)"
                " VALUES (:id, :visit_id, :patient_id, :user_id, :key, 'f.pdf',"
                " 'application/pdf', 1, :status, :deleted_at)"
            ),
            {
                "id": document_id,
                "visit_id": visit_id,
                "patient_id": patient_id or self.patient_id,
                "user_id": self.user_id,
                "key": f"documents/{document_id}/original.pdf",
                "status": status,
                "deleted_at": NOW if deleted else None,
            },
        )
        if analysis_status is not None:
            self.add_analysis(document_id, status=analysis_status)
        return document_id

    def add_analysis(
        self, document_id: UUID, *, status: str = "SUCCEEDED", created_at: datetime = NOW
    ) -> UUID:
        analysis_id = uuid4()
        self.session.execute(
            text(
                "INSERT INTO document_analyses (id, document_id, parser_version, status,"
                " created_at) VALUES (:id, :document_id, 'v1', :status, :created_at)"
            ),
            {
                "id": analysis_id,
                "document_id": document_id,
                "status": status,
                "created_at": created_at,
            },
        )
        return analysis_id

    def add_item(
        self,
        analysis_id: UUID,
        *,
        name: str = "HbA1c",
        value: str = "6.2",
        unit: str = "%",
        item_type: str = "LAB_VALUE",
    ) -> UUID:
        item_id = uuid4()
        self.session.execute(
            text(
                "INSERT INTO extracted_items (id, analysis_id, item_type, normalized_name,"
                " raw_value, unit, source_text)"
                " VALUES (:id, :analysis_id, :item_type, :name, :value, :unit, :source_text)"
            ),
            {
                "id": item_id,
                "analysis_id": analysis_id,
                "item_type": item_type,
                "name": name,
                "value": value,
                "unit": unit,
                "source_text": f"{name} {value} {unit}",
            },
        )
        return item_id

    def latest_analysis_of(self, document_id: UUID) -> UUID:
        return self.session.execute(
            text(
                "SELECT id FROM document_analyses WHERE document_id = :id"
                " AND status = 'SUCCEEDED' ORDER BY created_at DESC, id DESC LIMIT 1"
            ),
            {"id": document_id},
        ).scalar_one()


@pytest.fixture
def world(db_session: Session) -> Fixture:
    return Fixture(db_session)


def test_find_target_reads_both_visits(
    repository: SqlAlchemyComparisonRepository, world: Fixture
) -> None:
    target = repository.find_target(world.comparison_id)

    assert target is not None
    assert target.patient_id == world.patient_id
    assert target.current_visit_id == world.current_visit_id
    assert target.previous_visit_id == world.previous_visit_id


def test_find_target_is_none_for_unknown_comparison(
    repository: SqlAlchemyComparisonRepository, world: Fixture
) -> None:
    assert repository.find_target(uuid4()) is None


def test_lab_candidates_include_only_lab_values(
    repository: SqlAlchemyComparisonRepository, world: Fixture
) -> None:
    """복약·일정 항목은 비교 대상이 아니다."""
    document_id = world.add_document(world.current_visit_id)
    analysis_id = world.latest_analysis_of(document_id)
    world.add_item(analysis_id, name="HbA1c", value="6.5")
    world.add_item(analysis_id, name="아스피린", value="1일 1회", item_type="MEDICATION")

    scope = repository.find_lab_candidates(world.patient_id, [document_id])

    assert [candidate.raw_name for candidate in scope.candidates] == ["HbA1c"]


def test_other_patients_document_is_reported_as_foreign(
    repository: SqlAlchemyComparisonRepository, world: Fixture, db_session: Session
) -> None:
    """허용 범위 밖 문서는 제외가 아니라 범위 위반으로 알린다(403으로 끊어야 한다)."""
    other_user, other_patient, other_visit = uuid4(), uuid4(), uuid4()
    db_session.execute(
        text(
            "INSERT INTO users (id, account_group_id, name, role)"
            " VALUES (:id, :id, 'other', 'PATIENT')"
        ),
        {"id": other_user},
    )
    db_session.execute(
        text("INSERT INTO patients (id, user_id, invite_code) VALUES (:id, :user_id, :code)"),
        {"id": other_patient, "user_id": other_user, "code": uuid4().hex[:16].upper()},
    )
    db_session.execute(
        text(
            "INSERT INTO visits (id, patient_id, visited_on)"
            " VALUES (:id, :patient_id, CURRENT_DATE)"
        ),
        {"id": other_visit, "patient_id": other_patient},
    )
    foreign_document = world.add_document(other_visit, patient_id=other_patient)

    scope = repository.find_lab_candidates(world.patient_id, [foreign_document])

    assert scope.foreign_document_ids == frozenset({foreign_document})
    assert scope.excluded_document_ids == frozenset()
    assert scope.candidates == ()


def test_unknown_document_id_is_foreign(
    repository: SqlAlchemyComparisonRepository, world: Fixture
) -> None:
    """존재하지 않는 ID도 허용 범위 밖으로 본다."""
    missing = uuid4()

    scope = repository.find_lab_candidates(world.patient_id, [missing])

    assert scope.foreign_document_ids == frozenset({missing})


@pytest.mark.parametrize(
    ("status", "deleted", "analysis_status"),
    [
        ("DELETED", True, "SUCCEEDED"),
        ("PROCESSING", False, "RUNNING"),
        ("READY", False, None),
        ("UPLOADED", False, None),
    ],
)
def test_documents_without_finished_analysis_are_excluded(
    repository: SqlAlchemyComparisonRepository,
    world: Fixture,
    status: str,
    deleted: bool,
    analysis_status: str | None,
) -> None:
    """분석이 끝나지 않았거나 삭제된 문서는 비교 대상에서 제외한다."""
    document_id = world.add_document(
        world.current_visit_id,
        status=status,
        deleted=deleted,
        analysis_status=analysis_status,
    )

    scope = repository.find_lab_candidates(world.patient_id, [document_id])

    assert scope.excluded_document_ids == frozenset({document_id})
    assert scope.foreign_document_ids == frozenset()
    assert scope.candidates == ()


def test_only_latest_successful_analysis_is_used(
    repository: SqlAlchemyComparisonRepository, world: Fixture
) -> None:
    """같은 문서에 성공 분석이 여러 건이면 가장 최근 것만 본다."""
    document_id = world.add_document(world.current_visit_id, analysis_status=None)
    old_analysis = world.add_analysis(document_id, created_at=datetime(2026, 11, 1, tzinfo=UTC))
    new_analysis = world.add_analysis(document_id, created_at=datetime(2026, 11, 20, tzinfo=UTC))
    world.add_item(old_analysis, value="9.9")
    world.add_item(new_analysis, value="6.5")

    scope = repository.find_lab_candidates(world.patient_id, [document_id])

    assert [candidate.raw_value for candidate in scope.candidates] == ["6.5"]


def test_replace_items_stores_items_and_both_citations(
    repository: SqlAlchemyComparisonRepository, world: Fixture, db_session: Session
) -> None:
    """항목과 양쪽 근거를 함께 저장한다."""
    record = _matched_record(world)

    citations = repository.replace_items(world.comparison_id, (record,), now=NOW)

    assert {citation.side for citation in citations} == {"PREVIOUS", "CURRENT"}
    row = db_session.execute(
        text(
            "SELECT test_name, match_status, unit_status, difference, change_type,"
            " original_previous_value, comparison_value_previous"
            " FROM comparison_items WHERE comparison_id = :id"
        ),
        {"id": world.comparison_id},
    ).one()
    assert row.test_name == "HBA1C"
    assert (row.match_status, row.unit_status) == ("MATCHED", "VALID")
    assert row.difference == Decimal("0.300000")
    assert row.change_type == "INCREASED"
    # 원본 표기와 비교용 값이 모두 남는다.
    assert row.original_previous_value == "6.2"
    assert row.comparison_value_previous == Decimal("6.200000")


def test_replace_items_removes_previous_result(
    repository: SqlAlchemyComparisonRepository, world: Fixture, db_session: Session
) -> None:
    """같은 비교를 다시 계산하면 이전 항목과 근거가 남지 않는다."""
    repository.replace_items(world.comparison_id, (_matched_record(world),), now=NOW)
    repository.replace_items(world.comparison_id, (_matched_record(world),), now=NOW)

    items = db_session.execute(
        text("SELECT count(*) FROM comparison_items WHERE comparison_id = :id"),
        {"id": world.comparison_id},
    ).scalar_one()
    citations = db_session.execute(
        text(
            "SELECT count(*) FROM comparison_citations c"
            " JOIN comparison_items i ON i.id = c.comparison_item_id"
            " WHERE i.comparison_id = :id"
        ),
        {"id": world.comparison_id},
    ).scalar_one()
    assert (items, citations) == (1, 2)


def test_mark_result_records_completeness(
    repository: SqlAlchemyComparisonRepository, world: Fixture, db_session: Session
) -> None:
    repository.mark_result(
        world.comparison_id,
        result_status=ResultStatus.PARTIAL,
        excluded_item_count=2,
        excluded_reasons=("UNIT_NOT_COMPARABLE",),
        now=NOW,
    )

    row = db_session.execute(
        text(
            "SELECT job_status, result_status, excluded_item_count, excluded_reasons,"
            " error_code, failed_step, completed_at FROM comparisons WHERE id = :id"
        ),
        {"id": world.comparison_id},
    ).one()
    assert (row.job_status, row.result_status) == ("SUCCEEDED", "PARTIAL")
    assert row.excluded_item_count == 2
    assert row.excluded_reasons == ["UNIT_NOT_COMPARABLE"]
    assert (row.error_code, row.failed_step) == (None, None)
    assert row.completed_at is not None


def test_mark_failed_records_code_and_step_only(
    repository: SqlAlchemyComparisonRepository, world: Fixture, db_session: Session
) -> None:
    repository.mark_failed(
        world.comparison_id,
        error_code="ACCESS_DENIED",
        failed_step="ACCESS_VALIDATION",
        retryable=False,
        now=NOW,
    )

    row = db_session.execute(
        text(
            "SELECT job_status, result_status, error_code, failed_step, retryable"
            " FROM comparisons WHERE id = :id"
        ),
        {"id": world.comparison_id},
    ).one()
    assert row.job_status == "FAILED"
    assert row.result_status is None
    assert (row.error_code, row.failed_step, row.retryable) == (
        "ACCESS_DENIED",
        "ACCESS_VALIDATION",
        False,
    )


def test_find_visit_document_ids_skips_unusable_documents(
    repository: SqlAlchemyComparisonRepository, world: Fixture
) -> None:
    """재시도가 방문에서 범위를 다시 구할 때도 쓸 수 없는 문서는 빠진다."""
    usable = world.add_document(world.current_visit_id)
    world.add_document(world.current_visit_id, status="DELETED", deleted=True)
    world.add_document(world.current_visit_id, status="PROCESSING", analysis_status="RUNNING")

    assert repository.find_visit_document_ids(world.current_visit_id) == (usable,)


def _matched_record(world: Fixture) -> ComparisonItemRecord:
    """짝이 맞고 단위가 같은 항목 하나를 만든다."""
    previous_document = world.add_document(world.previous_visit_id)
    current_document = world.add_document(world.current_visit_id)
    previous_item = world.add_item(world.latest_analysis_of(previous_document), value="6.2")
    current_item = world.add_item(world.latest_analysis_of(current_document), value="6.5")
    return ComparisonItemRecord(
        item_id=uuid4(),
        test_name="HBA1C",
        previous=ComparisonCandidate(
            source_item_id=previous_item,
            document_id=previous_document,
            raw_name="HbA1c",
            raw_value="6.2",
            unit="%",
            source_text="HbA1c 6.2 %",
            page_no=1,
        ),
        current=ComparisonCandidate(
            source_item_id=current_item,
            document_id=current_document,
            raw_name="HbA1c",
            raw_value="6.5",
            unit="%",
            source_text="HbA1c 6.5 %",
            page_no=2,
        ),
        match_status=MatchStatus.MATCHED,
        match_confidence=Decimal("0.99"),
        unmatched_reason=None,
        unit_status=UnitStatus.VALID,
        comparison_value_previous=Decimal("6.2"),
        comparison_value_current=Decimal("6.5"),
        comparison_unit="%",
        difference=Decimal("0.3"),
        change_type=ChangeType.INCREASED,
        conversion_rule_version=None,
        not_comparable_reason=None,
    )
