"""분석 결과와 함께 저장하는 문서 유형 테스트. 실제 PostgreSQL에 쓰고 끝나면 롤백한다."""

import logging
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker

from app.application.ports.document_analysis_repository import AnalysisTarget
from app.application.ports.document_chunk_repository import ChunkIndexTarget
from app.domain.document.document_analysis import AnalysisFailure, AnalysisStatus, DocumentStatus
from app.domain.document.document_page import PageOcrStatus, RenderedPage, rendered_page_key
from app.domain.document.page_extraction import (
    DocumentType,
    ExtractedItem,
    ExtractedItemType,
    PageExtraction,
)
from app.domain.operation.error_code import AnalysisErrorCode, FailedStep
from app.infrastructure.db.repositories import document_analysis_repository
from app.infrastructure.db.repositories.document_analysis_repository import (
    SqlAlchemyDocumentAnalysisRepository,
)
from app.infrastructure.db.repositories.document_chunk_repository import (
    SqlAlchemyDocumentChunkRepository,
)
from tests.integration.db.conftest import insert_analysis, insert_document

pytestmark = pytest.mark.usefixtures("action_items")

LAB = DocumentType.LAB_RESULT
PRESCRIPTION = DocumentType.PRESCRIPTION
DIAGNOSIS = DocumentType.DIAGNOSIS
UNKNOWN = DocumentType.UNKNOWN
STARTED_AT = datetime(2026, 10, 1, 9, 0, tzinfo=UTC)
STALE_AFTER = timedelta(minutes=60)
COMPLETED_AT = STARTED_AT + timedelta(minutes=5)
FAILURE = AnalysisFailure(
    error_code=AnalysisErrorCode.VLM_TIMEOUT,
    failed_step=FailedStep.VLM_EXTRACTION,
    retryable=True,
    detail_code="TIMEOUT",
)
MEDICATION = ExtractedItem(
    item_type=ExtractedItemType.MEDICATION,
    normalized_name="합성약",
    raw_value=None,
    normalized_value=None,
    unit=None,
    reference_range=None,
    confidence=0.9,
    source_text="합성 원문",
    source_box=None,
)


def make_page(
    document_type: DocumentType, raw_text: str = "합성 원문", items: tuple[ExtractedItem, ...] = ()
) -> PageExtraction:
    """페이지 추출 결과를 만든다."""
    return PageExtraction(document_type=document_type, raw_text=raw_text, items=list(items))


def save(
    repository: SqlAlchemyDocumentAnalysisRepository,
    target: AnalysisTarget,
    pages: dict[int, PageExtraction],
    status: DocumentStatus = DocumentStatus.READY,
    started_at: datetime = STARTED_AT,
) -> bool:
    """결과를 저장한다."""
    return repository.save_result(target, started_at, status, pages, "fake-model", COMPLETED_AT)


def fetch_type(session: Session, document_id: UUID) -> str:
    """문서에 저장된 유형을 읽는다."""
    return session.execute(
        text("SELECT document_type FROM documents WHERE id = :id"), {"id": document_id}
    ).scalar_one()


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
    """4페이지가 저장된 문서의 시작된 분석."""
    pages = [
        RenderedPage(
            page_no=page_no,
            width_px=100,
            height_px=200,
            storage_key=rendered_page_key(document_id, page_no),
        )
        for page_no in range(1, 5)
    ]
    repository.save_rendered_pages(document_id, pages, STARTED_AT)
    found = repository.find_target(document_id)
    assert found is not None
    assert repository.mark_started(found, STARTED_AT) is True
    return found


@pytest.mark.parametrize("status", [DocumentStatus.READY, DocumentStatus.NEEDS_REVIEW])
@pytest.mark.parametrize("document_type", list(DocumentType))
def test_type_is_stored(
    db_session: Session,
    repository: SqlAlchemyDocumentAnalysisRepository,
    target: AnalysisTarget,
    status: DocumentStatus,
    document_type: DocumentType,
) -> None:
    """READY와 NEEDS_REVIEW 모두 문서 유형을 저장한다. 다른 문서는 바꾸지 않는다."""
    other_id = insert_document(db_session)
    insert_analysis(db_session, other_id)

    assert save(repository, target, {1: make_page(document_type)}, status)

    assert fetch_type(db_session, target.document_id) == document_type
    assert fetch_type(db_session, other_id) == UNKNOWN


def test_majority_and_keyword_types_are_stored(
    db_session: Session, repository: SqlAlchemyDocumentAnalysisRepository, target: AnalysisTarget
) -> None:
    """과반으로 정한 유형과 낱말로 정한 유형도 저장한다."""
    pages = {1: make_page(PRESCRIPTION), 2: make_page(LAB), 3: make_page(LAB)}
    assert save(repository, target, pages)
    assert fetch_type(db_session, target.document_id) == LAB

    newer = start_newer(db_session, repository, target.document_id)
    assert save(repository, newer, {1: make_page(UNKNOWN), 2: make_page(UNKNOWN, "진단서")})
    assert fetch_type(db_session, target.document_id) == DIAGNOSIS


def test_failed_pages_are_excluded(
    db_session: Session, repository: SqlAlchemyDocumentAnalysisRepository, target: AnalysisTarget
) -> None:
    """이번에 실패한 페이지는 이전 분석에서 성공해 원문이 남아 있어도 세지 않는다."""
    assert save(
        repository, target, {page_no: make_page(UNKNOWN, "처방전") for page_no in (1, 2, 3, 4)}
    )
    assert fetch_type(db_session, target.document_id) == PRESCRIPTION
    newer = start_newer(db_session, repository, target.document_id)

    assert save(repository, newer, {1: make_page(UNKNOWN, "진단서")}, DocumentStatus.NEEDS_REVIEW)

    assert fetch_type(db_session, target.document_id) == DIAGNOSIS


@pytest.mark.parametrize("new_type", [PRESCRIPTION, UNKNOWN])
def test_reanalysis_overwrites(
    db_session: Session,
    repository: SqlAlchemyDocumentAnalysisRepository,
    target: AnalysisTarget,
    new_type: DocumentType,
) -> None:
    """재분석하면 UNKNOWN이어도 새 결과로 덮어쓴다."""
    assert save(repository, target, {1: make_page(LAB)})
    newer = start_newer(db_session, repository, target.document_id)
    assert fetch_type(db_session, target.document_id) == LAB

    assert save(repository, newer, {1: make_page(new_type)})

    assert fetch_type(db_session, target.document_id) == new_type


@pytest.mark.parametrize("newer_finished", [True, False])
def test_late_result_does_not_change_type(
    db_session: Session,
    repository: SqlAlchemyDocumentAnalysisRepository,
    target: AnalysisTarget,
    newer_finished: bool,
) -> None:
    """최신이 아닌 분석의 결과는 새 분석이 끝났든 아니든 유형을 바꾸지 않는다."""
    newer = start_newer(db_session, repository, target.document_id)
    if newer_finished:
        assert save(repository, newer, {1: make_page(LAB)})

    assert save(repository, target, {1: make_page(PRESCRIPTION)})

    expected = LAB if newer_finished else UNKNOWN
    assert fetch_type(db_session, target.document_id) == expected


def test_old_run_after_stale_restart_does_not_change_type(
    db_session: Session, repository: SqlAlchemyDocumentAnalysisRepository, target: AnalysisTarget
) -> None:
    """만료로 다시 시작한 뒤에는 이전 실행이 유형을 바꾸지 못한다."""
    restarted_at = STARTED_AT + STALE_AFTER
    assert repository.mark_started(target, restarted_at) is True

    assert save(repository, target, {1: make_page(PRESCRIPTION)}) is False

    assert fetch_type(db_session, target.document_id) == UNKNOWN


def test_deleted_document_does_not_change_type(
    db_session: Session, repository: SqlAlchemyDocumentAnalysisRepository, target: AnalysisTarget
) -> None:
    """분석 도중 삭제된 문서는 유형을 바꾸지 않는다."""
    db_session.execute(
        text("UPDATE documents SET status = 'DELETED' WHERE id = :id"), {"id": target.document_id}
    )

    assert save(repository, target, {1: make_page(LAB)}) is False

    assert fetch_type(db_session, target.document_id) == UNKNOWN


def test_mark_failed_keeps_type(
    db_session: Session, repository: SqlAlchemyDocumentAnalysisRepository, target: AnalysisTarget
) -> None:
    """재분석이 실패하면 이전 유형이 그대로 남는다."""
    assert save(repository, target, {1: make_page(LAB)})
    newer = start_newer(db_session, repository, target.document_id)

    assert repository.mark_failed(newer, STARTED_AT, FAILURE, COMPLETED_AT) is True

    assert fetch_type(db_session, target.document_id) == LAB


def test_other_status_does_not_change_type(
    db_session: Session, repository: SqlAlchemyDocumentAnalysisRepository, target: AnalysisTarget
) -> None:
    """READY·NEEDS_REVIEW가 아닌 상태로 저장하면 유형을 바꾸지 않는다."""
    assert save(repository, target, {1: make_page(LAB)}, DocumentStatus.FAILED)

    assert fetch_type(db_session, target.document_id) == UNKNOWN


def test_unknown_does_not_block_next_steps(
    db_session: Session,
    session_factory: sessionmaker[Session],
    repository: SqlAlchemyDocumentAnalysisRepository,
    target: AnalysisTarget,
) -> None:
    """UNKNOWN이어도 분석·항목·할 일 후보가 저장되고 청킹 대상이 된다."""
    assert save(repository, target, {1: make_page(UNKNOWN, items=(MEDICATION,))})

    row = db_session.execute(
        text(
            "SELECT d.document_type, d.status, a.status AS analysis_status,"
            " (SELECT ocr_status FROM document_pages"
            " WHERE document_id = d.id AND page_no = 1) AS page_status,"
            " (SELECT COUNT(*) FROM extracted_items WHERE analysis_id = a.id) AS items,"
            " (SELECT COUNT(*) FROM action_items WHERE document_id = d.id) AS candidates"
            " FROM documents d JOIN document_analyses a ON a.document_id = d.id WHERE d.id = :id"
        ),
        {"id": target.document_id},
    ).one()
    assert tuple(row) == (
        UNKNOWN,
        DocumentStatus.READY,
        AnalysisStatus.SUCCEEDED,
        PageOcrStatus.SUCCEEDED,
        1,
        1,
    )
    index_target = SqlAlchemyDocumentChunkRepository(session_factory).find_index_target(
        target.document_id, "fake-model"
    )
    assert isinstance(index_target, ChunkIndexTarget)
    assert [page.page_no for page in index_target.pages] == [1]


def test_failed_save_rolls_back_type(
    db_session: Session,
    repository: SqlAlchemyDocumentAnalysisRepository,
    target: AnalysisTarget,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """유형을 저장한 뒤 같은 트랜잭션에서 실패하면 유형도 되돌아간다."""
    seen: list[str] = []

    def fail(session: Session, *args: object, **kwargs: object) -> None:
        seen.append(fetch_type(session, target.document_id))
        raise RuntimeError

    monkeypatch.setattr(document_analysis_repository, "_update_analysis", fail)

    with pytest.raises(RuntimeError):
        save(repository, target, {1: make_page(LAB)})

    assert seen == [LAB]
    assert fetch_type(db_session, target.document_id) == UNKNOWN


@pytest.mark.parametrize(
    ("types", "expected"),
    [
        ((LAB, LAB, PRESCRIPTION), "document_type=LAB_RESULT, confidence=0.67, source=VLM"),
        ((UNKNOWN,), "document_type=DIAGNOSIS, confidence=0.50, source=RULE"),
        ((LAB, PRESCRIPTION), "document_type=UNKNOWN, confidence=0.00, source=NONE"),
    ],
)
def test_log_has_confidence_without_text(
    repository: SqlAlchemyDocumentAnalysisRepository,
    target: AnalysisTarget,
    caplog: pytest.LogCaptureFixture,
    types: tuple[DocumentType, ...],
    expected: str,
) -> None:
    """confidence는 로그에 남기고 원문은 남기지 않는다."""
    pages = {
        page_no: make_page(document_type, "비밀문장 진단서")
        for page_no, document_type in enumerate(types, start=1)
    }

    with caplog.at_level(logging.INFO, logger=document_analysis_repository.__name__):
        assert save(repository, target, pages)

    assert expected in caplog.text
    assert "비밀문장" not in caplog.text
    assert "진단서" not in caplog.text
