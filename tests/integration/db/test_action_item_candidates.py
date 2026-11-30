"""분석 결과와 함께 저장하는 할 일 후보 테스트. 실제 PostgreSQL에 쓰고 끝나면 롤백한다."""

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import UUID, uuid4

import pytest
from sqlalchemy import Row, text
from sqlalchemy.exc import DataError
from sqlalchemy.orm import Session, sessionmaker

from app.application.ports.document_analysis_repository import AnalysisTarget
from app.domain.document.document_analysis import AnalysisFailure, AnalysisStatus, DocumentStatus
from app.domain.document.document_page import RenderedPage, rendered_page_key
from app.domain.document.page_extraction import (
    DocumentType,
    ExtractedItem,
    ExtractedItemType,
    PageExtraction,
)
from app.domain.operation.error_code import AnalysisErrorCode, FailedStep
from app.infrastructure.db.repositories.document_analysis_repository import (
    SqlAlchemyDocumentAnalysisRepository,
)
from tests.integration.db.conftest import insert_analysis, insert_document

pytestmark = pytest.mark.usefixtures("action_items")

STARTED_AT = datetime(2026, 10, 1, 9, 0, tzinfo=UTC)
STALE_AFTER = timedelta(minutes=60)
COMPLETED_AT = STARTED_AT + timedelta(minutes=5)
FAILURE = AnalysisFailure(
    error_code=AnalysisErrorCode.VLM_TIMEOUT,
    failed_step=FailedStep.VLM_EXTRACTION,
    retryable=True,
    detail_code="TIMEOUT",
)
STATUSES = ("PENDING", "APPROVED", "REJECTED", "CANCELED")


def make_item(
    name: str,
    item_type: ExtractedItemType = ExtractedItemType.MEDICATION,
    value: str | None = None,
    source_text: str = "합성 원문",
) -> ExtractedItem:
    """합성 항목 하나를 만든다."""
    return ExtractedItem(
        item_type=item_type,
        normalized_name=name,
        raw_value=None,
        normalized_value=value,
        unit=None,
        reference_range=None,
        confidence=0.9,
        source_text=source_text,
        source_box=None,
    )


def make_result(*items: ExtractedItem) -> dict[int, PageExtraction]:
    """1쪽에 항목이 든 추출 결과를 만든다."""
    extraction = PageExtraction(
        document_type=DocumentType.PRESCRIPTION, raw_text="합성 원문", items=list(items)
    )
    return {1: extraction}


def save(
    repository: SqlAlchemyDocumentAnalysisRepository,
    target: AnalysisTarget,
    *items: ExtractedItem,
    started_at: datetime = STARTED_AT,
) -> bool:
    """READY로 결과를 저장한다."""
    return repository.save_result(
        target, started_at, DocumentStatus.READY, make_result(*items), "fake-model", COMPLETED_AT
    )


def fetch_candidates(session: Session, document_id: UUID) -> Sequence[Row]:
    """문서의 후보를 모든 칼럼과 함께 제목 순서로 읽는다."""
    return session.execute(
        text("SELECT * FROM action_items WHERE document_id = :id ORDER BY title, id"),
        {"id": document_id},
    ).all()


def fetch_states(session: Session, document_id: UUID) -> list[tuple[str, str, str | None]]:
    """문서의 후보를 (제목, 상태, 취소 이유)로 읽는다."""
    return [
        (row.title, row.approval_status, row.cancel_reason)
        for row in fetch_candidates(session, document_id)
    ]


def insert_candidate(session: Session, document_id: UUID, status: str) -> None:
    """제목이 상태 이름인 기존 후보를 넣는다."""
    session.execute(
        text(
            "INSERT INTO action_items (id, visit_id, document_id, type, title, due_at,"
            " approval_status, cancel_reason)"
            " SELECT :id, visit_id, id, 'OTHER', :status, CURRENT_TIMESTAMP, :status, :reason"
            " FROM documents WHERE id = :document_id"
        ),
        {
            "id": uuid4(),
            "document_id": document_id,
            "status": status,
            "reason": "DOCUMENT_DELETED" if status == "CANCELED" else None,
        },
    )


def start_newer(
    session: Session, repository: SqlAlchemyDocumentAnalysisRepository, document_id: UUID
) -> AnalysisTarget:
    """같은 문서에 더 늦게 만든 분석을 넣고 시작한다."""
    session.execute(
        text(
            "INSERT INTO document_analyses (id, document_id, parser_version, created_at)"
            " VALUES (:id, :document_id, 'v1', CURRENT_TIMESTAMP + INTERVAL '1 second')"
        ),
        {"id": uuid4(), "document_id": document_id},
    )
    newer = repository.find_target(document_id)
    assert newer is not None
    assert repository.mark_started(newer, STARTED_AT) is True
    return newer


@pytest.fixture
def repository(session_factory: sessionmaker[Session]) -> SqlAlchemyDocumentAnalysisRepository:
    """테스트 연결에 묶인 저장소."""
    return SqlAlchemyDocumentAnalysisRepository(session_factory, stale_after=STALE_AFTER)


@pytest.fixture
def target(
    repository: SqlAlchemyDocumentAnalysisRepository, document_id: UUID, analysis_id: UUID
) -> AnalysisTarget:
    """1페이지가 저장된 문서의 시작된 분석."""
    page = RenderedPage(
        page_no=1,
        width_px=100,
        height_px=200,
        storage_key=rendered_page_key(document_id, 1),
    )
    repository.save_rendered_pages(document_id, [page], STARTED_AT)
    found = repository.find_target(document_id)
    assert found is not None
    assert repository.mark_started(found, STARTED_AT) is True
    return found


def test_candidates_are_stored_with_source_item(
    db_session: Session, repository: SqlAlchemyDocumentAnalysisRepository, target: AnalysisTarget
) -> None:
    """유형별 후보가 PENDING으로 저장되고, 각자 자기 추출 항목을 가리킨다."""
    schedule = ExtractedItemType.SCHEDULE
    assert save(
        repository,
        target,
        make_item("1 합성약", value="1정", source_text="약"),
        make_item("2 외래", schedule, "2026-11-03", "외래"),
        make_item("3 혈액검사", schedule, None, "검사"),
        make_item("주의", ExtractedItemType.CAUTION, None, "4 매일 걷기"),
        make_item("날짜 없는 외래", schedule, None, "외래"),
        make_item("운전 금지", ExtractedItemType.CAUTION, None, "운전 금지"),
        make_item("혈색소", ExtractedItemType.LAB_VALUE, "13.5", "혈색소 13.5"),
        make_item("매일", ExtractedItemType.OTHER, None, "매일"),
    )

    rows = fetch_candidates(db_session, target.document_id)
    assert [(row.type, row.title, row.description) for row in rows] == [
        ("MEDICATION", "1 합성약 1정", "약\n복용 시간은 승인할 때 입력해 주세요"),
        ("REVISIT", "2 외래", "외래\n예정일: 2026-11-03"),
        ("TEST", "3 혈액검사", "검사"),
        ("CAUTION", "4 매일 걷기", "4 매일 걷기"),
    ]
    visit_id = db_session.execute(
        text("SELECT visit_id FROM documents WHERE id = :id"), {"id": target.document_id}
    ).scalar_one()
    sources = {
        row.id: row.source_text
        for row in db_session.execute(
            text("SELECT id, source_text FROM extracted_items WHERE analysis_id = :id"),
            {"id": target.analysis_id},
        )
    }
    for row in rows:
        assert row.visit_id == visit_id
        assert row.description.startswith(sources[row.source_item_id])
        assert row.confidence == Decimal("0.9")
        assert row.approval_status == "PENDING"
        assert (row.due_at, row.cancel_reason) == (None, None)
        assert (row.approved_by_user_id, row.approved_at) == (None, None)
    assert len({row.source_item_id for row in rows}) == len(rows)


def test_reanalysis_cancels_only_pending(
    db_session: Session, repository: SqlAlchemyDocumentAnalysisRepository, target: AnalysisTarget
) -> None:
    """재분석하면 PENDING만 취소한다. 다른 상태의 후보는 어느 칼럼도 바뀌지 않는다."""
    assert save(repository, target, make_item("이전 약"))
    for status in STATUSES:
        insert_candidate(db_session, target.document_id, status)
    others = [
        row
        for row in fetch_candidates(db_session, target.document_id)
        if row.approval_status != "PENDING"
    ]
    newer = start_newer(db_session, repository, target.document_id)

    assert save(repository, newer, make_item("새 약"))

    rows = fetch_candidates(db_session, target.document_id)
    assert [row for row in rows if row.title in STATUSES and row.title != "PENDING"] == others
    assert sorted(fetch_states(db_session, target.document_id)) == sorted(
        [
            ("PENDING", "CANCELED", "REANALYZED"),
            ("이전 약", "CANCELED", "REANALYZED"),
            ("새 약", "PENDING", None),
            ("APPROVED", "APPROVED", None),
            ("REJECTED", "REJECTED", None),
            ("CANCELED", "CANCELED", "DOCUMENT_DELETED"),
        ]
    )
    # 이전 분석의 항목은 남아 있으므로 취소된 후보의 근거도 남는다.
    assert next(row for row in rows if row.title == "이전 약").source_item_id is not None


def test_reanalysis_leaves_schedules(
    db_session: Session, repository: SqlAlchemyDocumentAnalysisRepository, target: AnalysisTarget
) -> None:
    """승인된 후보로 만든 일정은 재분석해도 그대로다."""
    insert_candidate(db_session, target.document_id, "APPROVED")
    db_session.execute(
        text(
            "INSERT INTO schedules (id, patient_id, action_item_id, schedule_type, title,"
            " starts_at)"
            " SELECT :id, d.patient_id, a.id, 'OTHER', '합성 일정', CURRENT_TIMESTAMP"
            " FROM action_items a JOIN documents d ON d.id = a.document_id WHERE d.id = :document"
        ),
        {"id": uuid4(), "document": target.document_id},
    )
    query = text(
        "SELECT s.* FROM schedules s JOIN action_items a ON a.id = s.action_item_id"
        " WHERE a.document_id = :id"
    )
    before = db_session.execute(query, {"id": target.document_id}).all()
    assert len(before) == 1

    assert save(repository, target, make_item("새 약"))

    assert db_session.execute(query, {"id": target.document_id}).all() == before


def test_other_document_is_untouched(
    db_session: Session, repository: SqlAlchemyDocumentAnalysisRepository, target: AnalysisTarget
) -> None:
    """다른 문서의 PENDING 후보는 취소하지 않는다."""
    other_id = insert_document(db_session)
    insert_analysis(db_session, other_id)
    insert_candidate(db_session, other_id, "PENDING")

    assert save(repository, target, make_item("새 약"))

    assert fetch_states(db_session, other_id) == [("PENDING", "PENDING", None)]


def test_late_older_result_changes_no_candidates(
    db_session: Session, repository: SqlAlchemyDocumentAnalysisRepository, target: AnalysisTarget
) -> None:
    """새 분석보다 늦게 끝난 이전 분석은 후보를 만들지도 취소하지도 않는다."""
    newer = start_newer(db_session, repository, target.document_id)
    assert save(repository, newer, make_item("새 약"))
    before = fetch_candidates(db_session, target.document_id)

    assert save(repository, target, make_item("이전 약"))

    assert fetch_candidates(db_session, target.document_id) == before
    assert [row.title for row in before] == ["새 약"]


def test_older_result_before_newer_finishes_changes_no_candidates(
    db_session: Session, repository: SqlAlchemyDocumentAnalysisRepository, target: AnalysisTarget
) -> None:
    """새 분석이 아직 끝나지 않았어도 최신이 아닌 결과는 후보를 바꾸지 않는다."""
    insert_candidate(db_session, target.document_id, "PENDING")
    start_newer(db_session, repository, target.document_id)

    assert save(repository, target, make_item("이전 약"))

    assert fetch_states(db_session, target.document_id) == [("PENDING", "PENDING", None)]


def test_failed_analysis_changes_no_candidates(
    db_session: Session, repository: SqlAlchemyDocumentAnalysisRepository, target: AnalysisTarget
) -> None:
    """재분석이 실패하면 이전 분석의 후보와 근거가 그대로 남는다."""
    assert save(repository, target, make_item("이전 약"))
    before = fetch_candidates(db_session, target.document_id)
    newer = start_newer(db_session, repository, target.document_id)

    assert repository.mark_failed(newer, STARTED_AT, FAILURE, COMPLETED_AT) is True

    assert fetch_candidates(db_session, target.document_id) == before
    assert [(row.title, row.approval_status) for row in before] == [("이전 약", "PENDING")]


def test_rerun_after_failure_creates_candidates_once(
    db_session: Session, repository: SqlAlchemyDocumentAnalysisRepository, target: AnalysisTarget
) -> None:
    """FAILED로 끝난 분석을 같은 행으로 다시 돌리면 후보는 한 벌만 생긴다."""
    assert repository.mark_failed(target, STARTED_AT, FAILURE, COMPLETED_AT) is True
    rerun_at = STARTED_AT + timedelta(minutes=1)
    assert repository.mark_started(target, rerun_at) is True

    assert save(repository, target, make_item("합성약"), started_at=rerun_at)

    assert fetch_states(db_session, target.document_id) == [("합성약", "PENDING", None)]


def test_same_analysis_saved_twice_creates_once(
    db_session: Session, repository: SqlAlchemyDocumentAnalysisRepository, target: AnalysisTarget
) -> None:
    """이미 저장한 분석은 다시 시작하거나 저장할 수 없어 후보가 늘지 않는다."""
    assert save(repository, target, make_item("합성약"))
    before = fetch_candidates(db_session, target.document_id)

    assert save(repository, target, make_item("합성약")) is False
    assert repository.mark_started(target, STARTED_AT + STALE_AFTER) is False

    assert fetch_candidates(db_session, target.document_id) == before
    assert len(before) == 1


def test_old_run_after_stale_restart_creates_nothing(
    db_session: Session, repository: SqlAlchemyDocumentAnalysisRepository, target: AnalysisTarget
) -> None:
    """만료로 다시 시작한 뒤에는 이전 실행이 저장하지 못해 후보가 두 벌이 되지 않는다."""
    restarted_at = STARTED_AT + STALE_AFTER
    assert repository.mark_started(target, restarted_at) is True

    assert save(repository, target, make_item("이전 실행")) is False
    assert save(repository, target, make_item("새 실행"), started_at=restarted_at)
    assert save(repository, target, make_item("이전 실행")) is False

    assert fetch_states(db_session, target.document_id) == [("새 실행", "PENDING", None)]


def test_empty_result_cancels_pending_and_creates_nothing(
    db_session: Session, repository: SqlAlchemyDocumentAnalysisRepository, target: AnalysisTarget
) -> None:
    """항목이 없는 성공 결과도 이전 PENDING은 취소하고 새 후보는 만들지 않는다."""
    insert_candidate(db_session, target.document_id, "PENDING")

    assert save(repository, target)

    assert fetch_states(db_session, target.document_id) == [("PENDING", "CANCELED", "REANALYZED")]


def test_deleted_document_changes_no_candidates(
    db_session: Session, repository: SqlAlchemyDocumentAnalysisRepository, target: AnalysisTarget
) -> None:
    """분석 도중 삭제된 문서는 후보를 바꾸지 않는다."""
    insert_candidate(db_session, target.document_id, "PENDING")
    db_session.execute(
        text("UPDATE documents SET status = 'DELETED' WHERE id = :id"), {"id": target.document_id}
    )

    assert save(repository, target, make_item("합성약")) is False

    assert fetch_states(db_session, target.document_id) == [("PENDING", "PENDING", None)]


def test_long_title_is_stored_at_200(
    db_session: Session, repository: SqlAlchemyDocumentAnalysisRepository, target: AnalysisTarget
) -> None:
    """이름과 용법을 이어 200자를 넘어도 칼럼 길이에 맞게 잘려 저장된다."""
    assert save(repository, target, make_item("가" * 200, value="나" * 10))

    assert [row.title for row in fetch_candidates(db_session, target.document_id)] == ["가" * 200]


def test_failed_candidate_insert_rolls_back_everything(
    db_session: Session,
    repository: SqlAlchemyDocumentAnalysisRepository,
    target: AnalysisTarget,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """후보를 넣다 실패하면 취소, 항목, 분석 상태도 함께 되돌아간다."""
    insert_candidate(db_session, target.document_id, "PENDING")
    # 제목을 자르지 않으면 VARCHAR(200)을 넘어 INSERT가 실패한다.
    monkeypatch.setattr("app.domain.action_item.action_item.TITLE_MAX_LENGTH", 1000)

    with pytest.raises(DataError):
        save(repository, target, make_item("가" * 200, value="나" * 10))

    assert fetch_states(db_session, target.document_id) == [("PENDING", "PENDING", None)]
    status, items = db_session.execute(
        text(
            "SELECT status, (SELECT COUNT(*) FROM extracted_items WHERE analysis_id = :id)"
            " FROM document_analyses WHERE id = :id"
        ),
        {"id": target.analysis_id},
    ).one()
    assert (status, items) == (AnalysisStatus.RUNNING, 0)
