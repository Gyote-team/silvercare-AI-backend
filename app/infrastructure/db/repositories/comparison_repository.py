"""비교 대상 조회와 결과 저장의 SQLAlchemy 구현."""

from datetime import datetime
from decimal import Decimal
from uuid import UUID, uuid4

from sqlalchemy import bindparam, delete, select, text, update
from sqlalchemy.orm import Session, sessionmaker

from app.application.ports.comparison_repository import (
    CandidateScope,
    ComparisonItemRecord,
    ComparisonTarget,
    StoredCitation,
)
from app.domain.comparison.matching import ComparisonCandidate, MatchStatus, UnmatchedReason
from app.domain.comparison.unit_validation import ChangeType, NotComparableReason, UnitStatus
from app.domain.operation.status import JobStatus, ResultStatus
from app.infrastructure.db.models.comparison import (
    ComparisonCitationModel,
    ComparisonItemModel,
    ComparisonModel,
)

# 검색에 쓸 수 있는 문서 상태. 분석이 끝나 항목이 저장된 상태만 받는다.
_USABLE_DOCUMENT_STATUSES = frozenset({"READY", "NEEDS_REVIEW"})

# comparisons.excluded_reasons 칼럼 길이다.
_EXCLUDED_REASONS_MAX_LENGTH = 500

# 요청된 문서를 분류한다. 최신 성공 분석 한 건만 본다.
_CLASSIFY_DOCUMENTS = text(
    """
    SELECT d.id AS document_id,
           d.patient_id AS patient_id,
           d.status AS status,
           d.deleted_at AS deleted_at,
           (SELECT latest.id
              FROM document_analyses latest
             WHERE latest.document_id = d.id
               AND latest.status = 'SUCCEEDED'
             ORDER BY latest.created_at DESC, latest.id DESC
             LIMIT 1) AS analysis_id
      FROM documents d
     WHERE d.id IN :document_ids
    """
).bindparams(bindparam("document_ids", expanding=True))

# 받아들인 분석의 검사 수치 항목만 읽는다.
_SELECT_LAB_ITEMS = text(
    """
    SELECT ei.id AS source_item_id,
           a.document_id AS document_id,
           ei.normalized_name AS raw_name,
           ei.raw_value AS raw_value,
           ei.unit AS unit,
           ei.source_text AS source_text,
           p.page_no AS page_no
      FROM extracted_items ei
      JOIN document_analyses a ON a.id = ei.analysis_id
      LEFT JOIN document_pages p
             ON p.id = ei.page_id AND p.document_id = a.document_id
     WHERE ei.analysis_id IN :analysis_ids
       AND ei.item_type = 'LAB_VALUE'
     ORDER BY a.document_id, ei.created_at, ei.id
    """
).bindparams(bindparam("analysis_ids", expanding=True))


# 방문에서 비교에 쓸 수 있는 문서만 고른다. 재시도가 DB만으로 범위를 다시 구할 때 쓴다.
_SELECT_VISIT_DOCUMENTS = text(
    """
    SELECT d.id AS document_id
      FROM documents d
     WHERE d.visit_id = :visit_id
       AND d.deleted_at IS NULL
       AND d.status IN ('READY', 'NEEDS_REVIEW')
       AND EXISTS (SELECT 1 FROM document_analyses a
                    WHERE a.document_id = d.id AND a.status = 'SUCCEEDED')
     ORDER BY d.created_at, d.id
    """
)


class SqlAlchemyComparisonRepository:
    """비교 작업과 결과를 읽고 쓴다. 결과 교체는 한 트랜잭션으로 한다."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def find_target(self, comparison_id: UUID) -> ComparisonTarget | None:
        """비교 작업과 그 대상 방문을 읽는다."""
        with self._session_factory() as session:
            row = session.execute(
                select(ComparisonModel).where(ComparisonModel.id == comparison_id)
            ).scalar_one_or_none()
            if row is None:
                return None
            return ComparisonTarget(
                comparison_id=row.id,
                request_id=row.request_id,
                patient_id=row.patient_id,
                requested_by_user_id=row.requested_by_user_id,
                current_visit_id=row.current_visit_id,
                previous_visit_id=row.previous_visit_id,
                test_item=row.test_item,
            )

    def find_lab_candidates(self, patient_id: UUID, document_ids: list[UUID]) -> CandidateScope:
        """분석이 완료된 문서의 검사 수치 항목만 읽고, 받아들이지 않은 문서를 알린다."""
        requested = list(dict.fromkeys(document_ids))
        if not requested:
            return CandidateScope((), frozenset(), frozenset())
        with self._session_factory() as session:
            rows = session.execute(_CLASSIFY_DOCUMENTS, {"document_ids": requested}).all()
            found = {row.document_id: row for row in rows}
            # 조회되지 않은 ID와 다른 환자의 문서는 허용 범위 밖이다.
            foreign = {
                document_id
                for document_id in requested
                if document_id not in found or found[document_id].patient_id != patient_id
            }
            accepted: dict[UUID, UUID] = {}
            excluded: set[UUID] = set()
            for document_id in requested:
                if document_id in foreign:
                    continue
                row = found[document_id]
                usable = (
                    row.deleted_at is None
                    and row.status in _USABLE_DOCUMENT_STATUSES
                    and row.analysis_id is not None
                )
                if usable:
                    accepted[row.analysis_id] = document_id
                else:
                    excluded.add(document_id)
            if not accepted:
                return CandidateScope((), frozenset(excluded), frozenset(foreign))
            item_rows = session.execute(_SELECT_LAB_ITEMS, {"analysis_ids": list(accepted)}).all()
        candidates = tuple(
            ComparisonCandidate(
                source_item_id=row.source_item_id,
                document_id=row.document_id,
                raw_name=row.raw_name,
                raw_value=row.raw_value,
                unit=row.unit,
                source_text=row.source_text,
                page_no=row.page_no,
            )
            for row in item_rows
        )
        return CandidateScope(candidates, frozenset(excluded), frozenset(foreign))

    def replace_items(
        self,
        comparison_id: UUID,
        items: tuple[ComparisonItemRecord, ...],
        *,
        now: datetime,
    ) -> tuple[StoredCitation, ...]:
        """이전 결과를 지우고 새 항목과 근거를 넣는다. 근거는 양쪽 후보가 있을 때만 만든다."""
        citations: list[StoredCitation] = []
        with self._session_factory() as session:
            # 근거는 항목에 ON DELETE CASCADE로 묶여 있어 함께 지워진다.
            session.execute(
                delete(ComparisonItemModel).where(
                    ComparisonItemModel.comparison_id == comparison_id
                )
            )
            item_models = []
            for record in items:
                item_models.append(_to_item_model(comparison_id, record, now))
            session.add_all(item_models)
            # Citation 모델에는 관계 객체가 아니라 비교 항목 ID만 담긴다. 먼저 flush해
            # FK 부모 행을 보장하지 않으면 PostgreSQL executemany 순서에서 인용문이 먼저
            # INSERT될 수 있다.
            session.flush()
            for record in items:
                for side, source in (
                    ("PREVIOUS", record.previous),
                    ("CURRENT", record.current),
                ):
                    if source is None:
                        continue
                    citation = StoredCitation(
                        citation_id=uuid4(),
                        item_id=record.item_id,
                        side=side,
                        source_item_id=source.source_item_id,
                        document_id=source.document_id,
                        page_no=source.page_no,
                        source_text=source.source_text,
                    )
                    citations.append(citation)
                    session.add(
                        ComparisonCitationModel(
                            id=citation.citation_id,
                            comparison_item_id=record.item_id,
                            side=side,
                            document_id=citation.document_id,
                            source_item_id=citation.source_item_id,
                            page_no=citation.page_no,
                            source_text=citation.source_text,
                            created_at=now,
                        )
                    )
            session.commit()
        return tuple(citations)

    def mark_result(
        self,
        comparison_id: UUID,
        *,
        result_status: ResultStatus,
        excluded_item_count: int,
        excluded_reasons: tuple[str, ...],
        now: datetime,
    ) -> None:
        """비교 작업을 SUCCEEDED로 끝내고 완성도와 제외 사유를 남긴다."""
        self._update(
            comparison_id,
            {
                "job_status": JobStatus.SUCCEEDED.value,
                "result_status": result_status.value,
                "excluded_item_count": excluded_item_count,
                "excluded_reasons": _join_reasons(excluded_reasons),
                "progress": 100,
                "failed_step": None,
                "error_code": None,
                "retryable": False,
                "completed_at": now,
            },
            now,
        )

    def mark_failed(
        self,
        comparison_id: UUID,
        *,
        error_code: str,
        failed_step: str,
        retryable: bool,
        now: datetime,
    ) -> None:
        """비교 작업을 FAILED로 끝낸다. 코드와 단계만 남긴다."""
        self._update(
            comparison_id,
            {
                "job_status": JobStatus.FAILED.value,
                "result_status": None,
                "failed_step": failed_step,
                "error_code": error_code,
                "retryable": retryable,
                "completed_at": now,
            },
            now,
        )

    def find_items(self, comparison_id: UUID) -> tuple[ComparisonItemRecord, ...]:
        """저장된 비교 항목을 읽는다. 근거는 find_citations로 따로 읽는다."""
        with self._session_factory() as session:
            rows = (
                session.execute(
                    select(ComparisonItemModel)
                    .where(ComparisonItemModel.comparison_id == comparison_id)
                    .order_by(ComparisonItemModel.test_name, ComparisonItemModel.id)
                )
                .scalars()
                .all()
            )
            return tuple(_to_record(row) for row in rows)

    def find_citations(self, comparison_id: UUID) -> tuple[StoredCitation, ...]:
        """저장된 원문 근거를 읽는다."""
        with self._session_factory() as session:
            rows = (
                session.execute(
                    select(ComparisonCitationModel)
                    .join(
                        ComparisonItemModel,
                        ComparisonItemModel.id == ComparisonCitationModel.comparison_item_id,
                    )
                    .where(ComparisonItemModel.comparison_id == comparison_id)
                    .order_by(
                        ComparisonCitationModel.comparison_item_id, ComparisonCitationModel.side
                    )
                )
                .scalars()
                .all()
            )
            return tuple(
                StoredCitation(
                    citation_id=row.id,
                    item_id=row.comparison_item_id,
                    side=row.side,
                    source_item_id=row.source_item_id,
                    document_id=row.document_id,
                    page_no=row.page_no,
                    source_text=row.source_text,
                )
                for row in rows
            )

    def find_visit_document_ids(self, visit_id: UUID) -> tuple[UUID, ...]:
        """그 방문에서 분석이 끝나 비교에 쓸 수 있는 문서 ID를 읽는다."""
        with self._session_factory() as session:
            rows = session.execute(_SELECT_VISIT_DOCUMENTS, {"visit_id": visit_id}).all()
            return tuple(row.document_id for row in rows)

    def _update(self, comparison_id: UUID, values: dict[str, object], now: datetime) -> None:
        with self._session_factory() as session:
            session.execute(
                update(ComparisonModel)
                .where(ComparisonModel.id == comparison_id)
                .values(**values, updated_at=now, version=ComparisonModel.version + 1)
            )
            session.commit()


def _join_reasons(reasons: tuple[str, ...]) -> str | None:
    """제외 사유를 쉼표로 이어 담는다. 칼럼 길이를 넘기면 뒤를 자른다.

    사유는 enum 코드뿐이라 값에 쉼표가 들어가지 않는다. 코드 수가 고정이라 길이를
    넘길 일은 사실상 없지만, 넘겨서 저장이 실패하면 비교 결과 전체가 날아가므로 자른다.
    """
    if not reasons:
        return None
    joined = ",".join(reasons)
    if len(joined) <= _EXCLUDED_REASONS_MAX_LENGTH:
        return joined
    kept: list[str] = []
    for reason in reasons:
        candidate = ",".join([*kept, reason])
        if len(candidate) > _EXCLUDED_REASONS_MAX_LENGTH:
            break
        kept.append(reason)
    return ",".join(kept) or None


def _to_item_model(
    comparison_id: UUID, record: ComparisonItemRecord, now: datetime
) -> ComparisonItemModel:
    return ComparisonItemModel(
        id=record.item_id,
        comparison_id=comparison_id,
        test_name=record.test_name,
        previous_source_item_id=None if record.previous is None else record.previous.source_item_id,
        current_source_item_id=None if record.current is None else record.current.source_item_id,
        previous_raw_name=None if record.previous is None else record.previous.raw_name,
        current_raw_name=None if record.current is None else record.current.raw_name,
        original_previous_value=None if record.previous is None else record.previous.raw_value,
        original_previous_unit=None if record.previous is None else record.previous.unit,
        original_current_value=None if record.current is None else record.current.raw_value,
        original_current_unit=None if record.current is None else record.current.unit,
        comparison_value_previous=record.comparison_value_previous,
        comparison_value_current=record.comparison_value_current,
        comparison_unit=record.comparison_unit,
        difference=record.difference,
        change_type=None if record.change_type is None else record.change_type.value,
        match_status=record.match_status.value,
        match_confidence=record.match_confidence,
        unit_status=record.unit_status.value,
        conversion_rule_version=record.conversion_rule_version,
        not_comparable_reason=(
            None if record.not_comparable_reason is None else record.not_comparable_reason.value
        ),
        created_at=now,
    )


def _to_record(row: ComparisonItemModel) -> ComparisonItemRecord:
    """저장된 행을 다시 항목으로 읽는다. 근거와 짝 후보는 조회에서 따로 채운다."""
    return ComparisonItemRecord(
        item_id=row.id,
        test_name=row.test_name,
        previous=_side(
            row.previous_source_item_id,
            row.previous_raw_name,
            row.original_previous_value,
            row.original_previous_unit,
        ),
        current=_side(
            row.current_source_item_id,
            row.current_raw_name,
            row.original_current_value,
            row.original_current_unit,
        ),
        match_status=MatchStatus(row.match_status),
        match_confidence=_decimal(row.match_confidence),
        unmatched_reason=(
            None
            if row.not_comparable_reason is None
            else _unmatched_reason(row.not_comparable_reason)
        ),
        unit_status=UnitStatus(row.unit_status),
        comparison_value_previous=_decimal(row.comparison_value_previous),
        comparison_value_current=_decimal(row.comparison_value_current),
        comparison_unit=row.comparison_unit,
        difference=_decimal(row.difference),
        change_type=None if row.change_type is None else ChangeType(row.change_type),
        conversion_rule_version=row.conversion_rule_version,
        not_comparable_reason=_not_comparable_reason(row.not_comparable_reason),
    )


def _side(
    source_item_id: UUID | None, raw_name: str | None, raw_value: str | None, unit: str | None
) -> ComparisonCandidate | None:
    """저장된 값으로 짝 한쪽을 되살린다. 근거 원문은 citations에서 읽는다."""
    if source_item_id is None:
        return None
    return ComparisonCandidate(
        source_item_id=source_item_id,
        document_id=source_item_id,
        raw_name=raw_name,
        raw_value=raw_value,
        unit=unit,
        source_text="",
        page_no=None,
    )


def _decimal(value: Decimal | None) -> Decimal | None:
    return None if value is None else Decimal(value)


def _not_comparable_reason(value: str | None) -> NotComparableReason | None:
    try:
        return None if value is None else NotComparableReason(value)
    except ValueError:
        return None


def _unmatched_reason(value: str) -> UnmatchedReason | None:
    try:
        return UnmatchedReason(value)
    except ValueError:
        return None
