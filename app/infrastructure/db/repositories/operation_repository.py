"""ai_operation_executions를 읽고 쓰는 SQLAlchemy 구현."""

from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.application.ports.operation_repository import OperationExecution
from app.domain.operation.error_code import AnalysisErrorCode, FailedStep
from app.domain.operation.status import JobStatus, MissingEvidenceType, OperationType, ResultStatus
from app.infrastructure.db.models.ai_operation_execution import AiOperationExecutionModel


class SqlAlchemyOperationRepository:
    """실행 이력을 세션 하나에서 읽고, 재시도 행은 한 트랜잭션으로 추가한다."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def find_latest(
        self, request_id: str, *, requested_by_user_id: UUID
    ) -> OperationExecution | None:
        """execution_no가 가장 큰 실행을 반환한다."""
        with self._session_factory() as session:
            row = session.execute(
                select(AiOperationExecutionModel)
                .where(
                    AiOperationExecutionModel.request_id == request_id,
                    AiOperationExecutionModel.requested_by_user_id == requested_by_user_id,
                )
                .order_by(AiOperationExecutionModel.execution_no.desc())
                .limit(1)
            ).scalar_one_or_none()
            return None if row is None else _to_execution(row)

    def find_by_idempotency_key(
        self, request_id: str, key: str, *, requested_by_user_id: UUID
    ) -> OperationExecution | None:
        """같은 요청에서 같은 키로 만든 실행을 반환한다."""
        with self._session_factory() as session:
            row = session.execute(
                select(AiOperationExecutionModel).where(
                    AiOperationExecutionModel.request_id == request_id,
                    AiOperationExecutionModel.idempotency_key == key,
                    AiOperationExecutionModel.requested_by_user_id == requested_by_user_id,
                )
            ).scalar_one_or_none()
            return None if row is None else _to_execution(row)

    def find_insufficient_result(self, result_document_id: UUID) -> OperationExecution | None:
        """결과 문서를 대상으로 한 가장 최근 실행을 반환한다."""
        with self._session_factory() as session:
            row = session.execute(
                select(AiOperationExecutionModel)
                .where(
                    AiOperationExecutionModel.target_id == result_document_id,
                    AiOperationExecutionModel.operation_type == OperationType.RESULT_DOCUMENT,
                )
                .order_by(AiOperationExecutionModel.execution_no.desc())
                .limit(1)
            ).scalar_one_or_none()
            return None if row is None else _to_execution(row)

    def start_initial(
        self,
        *,
        request_id: str,
        patient_id: UUID,
        requested_by_user_id: UUID,
        operation_type: OperationType,
        target_id: UUID | None,
        now: datetime,
    ) -> OperationExecution:
        """최초 실행을 RUNNING으로 남긴다. 이미 있으면 그 실행을 돌려준다.

        (request_id, execution_no) 유니크 제약이 중복을 막으므로, 같은 요청이
        동시에 두 번 들어와도 행은 한 건만 남는다.
        """
        # request_id는 클라이언트 멱등 키이므로 사용자 간 전역 유일하지 않다.
        # 다른 사용자가 같은 값을 보낸 경우 기존 실행을 재사용하면 안 된다.
        with self._session_factory() as session:
            existing_row = session.execute(
                select(AiOperationExecutionModel)
                .where(
                    AiOperationExecutionModel.request_id == request_id,
                    AiOperationExecutionModel.requested_by_user_id == requested_by_user_id,
                )
                .order_by(AiOperationExecutionModel.execution_no.desc())
                .limit(1)
            ).scalar_one_or_none()
            existing = None if existing_row is None else _to_execution(existing_row)
        if existing is not None:
            return existing
        row = AiOperationExecutionModel(
            id=uuid4(),
            request_id=request_id,
            execution_no=1,
            patient_id=patient_id,
            requested_by_user_id=requested_by_user_id,
            operation_type=operation_type.value,
            target_id=target_id,
            job_status=JobStatus.RUNNING.value,
            result_status=None,
            current_step=None,
            progress=None,
            failed_step=None,
            error_code=None,
            retryable=False,
            missing_evidence_types=None,
            available_actions=None,
            retry_reason=None,
            idempotency_key=None,
            created_at=now,
            updated_at=now,
            completed_at=None,
            version=0,
        )
        with self._session_factory() as session:
            session.add(row)
            try:
                session.commit()
            except IntegrityError:
                session.rollback()
                with self._session_factory() as raced_session:
                    raced_row = raced_session.execute(
                        select(AiOperationExecutionModel)
                        .where(
                            AiOperationExecutionModel.request_id == request_id,
                            AiOperationExecutionModel.requested_by_user_id == requested_by_user_id,
                        )
                        .order_by(AiOperationExecutionModel.execution_no.desc())
                        .limit(1)
                    ).scalar_one_or_none()
                    raced = None if raced_row is None else _to_execution(raced_row)
                if raced is None:
                    raise
                return raced
            session.refresh(row)
            return _to_execution(row)

    def append_retry(
        self,
        previous: OperationExecution,
        *,
        idempotency_key: str | None,
        retry_reason: str | None,
        now: datetime,
    ) -> OperationExecution:
        """이전 실행을 그대로 두고 다음 execution_no로 새 실행을 만든다.

        같은 idempotency_key가 동시에 들어와도 DB의 부분 유니크 인덱스가 한 건만
        남기므로, 충돌하면 이미 만들어진 실행을 다시 읽어 돌려준다.
        """
        row = AiOperationExecutionModel(
            id=uuid4(),
            request_id=previous.request_id,
            execution_no=previous.execution_no + 1,
            patient_id=previous.patient_id,
            requested_by_user_id=previous.requested_by_user_id,
            operation_type=previous.operation_type.value,
            target_id=previous.target_id,
            job_status=JobStatus.QUEUED.value,
            result_status=None,
            current_step=None,
            progress=None,
            failed_step=None,
            error_code=None,
            retryable=False,
            missing_evidence_types=None,
            available_actions=None,
            retry_reason=retry_reason,
            idempotency_key=idempotency_key,
            created_at=now,
            updated_at=now,
            completed_at=None,
            version=0,
        )
        with self._session_factory() as session:
            session.add(row)
            try:
                session.commit()
            except IntegrityError:
                session.rollback()
                existing = None
                if idempotency_key is not None:
                    existing = self.find_by_idempotency_key(
                        previous.request_id,
                        idempotency_key,
                        requested_by_user_id=previous.requested_by_user_id,
                    )
                if existing is None:
                    # execution_no 경합이면 다음 번호로 다시 시도하지 않고 최신 실행을 돌려준다.
                    existing = self.find_latest(
                        previous.request_id, requested_by_user_id=previous.requested_by_user_id
                    )
                if existing is None:
                    raise
                return existing
            session.refresh(row)
            return _to_execution(row)

    def claim_queued(self, limit: int, now: datetime) -> list[OperationExecution]:
        """QUEUED 실행을 RUNNING으로 조건부 갱신해 선점한다.

        SELECT 뒤 UPDATE 사이에 다른 워커가 집었으면 rowcount가 0이므로 건너뛴다.
        """
        with self._session_factory() as session:
            candidates = (
                session.execute(
                    select(AiOperationExecutionModel)
                    .where(AiOperationExecutionModel.job_status == JobStatus.QUEUED.value)
                    .order_by(AiOperationExecutionModel.created_at)
                    .limit(limit)
                )
                .scalars()
                .all()
            )
            claimed: list[OperationExecution] = []
            for row in candidates:
                result = session.execute(
                    update(AiOperationExecutionModel)
                    .where(
                        AiOperationExecutionModel.id == row.id,
                        AiOperationExecutionModel.version == row.version,
                        AiOperationExecutionModel.job_status == JobStatus.QUEUED.value,
                    )
                    .values(
                        job_status=JobStatus.RUNNING.value,
                        updated_at=now,
                        version=row.version + 1,
                    )
                )
                if result.rowcount == 1:
                    session.refresh(row)
                    claimed.append(_to_execution(row))
            session.commit()
            return claimed

    def mark_succeeded(
        self,
        execution: OperationExecution,
        *,
        result_status: ResultStatus,
        missing_evidence_types: tuple[MissingEvidenceType, ...] = (),
        available_actions: tuple[str, ...] = (),
        now: datetime,
    ) -> None:
        """실행을 SUCCEEDED로 끝낸다. 실패 단계와 오류 코드는 비운다."""
        self._finish(
            execution,
            values={
                "job_status": JobStatus.SUCCEEDED.value,
                "result_status": result_status.value,
                "progress": 100,
                "failed_step": None,
                "error_code": None,
                "retryable": False,
                "missing_evidence_types": ([item.value for item in missing_evidence_types] or None),
                "available_actions": list(available_actions) or None,
                "completed_at": now,
            },
            now=now,
        )

    def mark_failed(
        self,
        execution: OperationExecution,
        *,
        error_code: AnalysisErrorCode,
        failed_step: FailedStep,
        retryable: bool,
        now: datetime,
    ) -> None:
        """실행을 FAILED로 끝낸다. 코드와 단계만 남기고 예외 원문은 저장하지 않는다."""
        self._finish(
            execution,
            values={
                "job_status": JobStatus.FAILED.value,
                "result_status": None,
                "failed_step": failed_step.value,
                "error_code": error_code.value,
                "retryable": retryable,
                "completed_at": now,
            },
            now=now,
        )

    def release_claim(self, execution: OperationExecution, now: datetime) -> None:
        """RUNNING으로 집어둔 실행을 다시 QUEUED로 되돌린다."""
        with self._session_factory() as session:
            session.execute(
                update(AiOperationExecutionModel)
                .where(
                    AiOperationExecutionModel.id == execution.execution_id,
                    AiOperationExecutionModel.job_status == JobStatus.RUNNING.value,
                )
                .values(
                    job_status=JobStatus.QUEUED.value,
                    updated_at=now,
                    version=AiOperationExecutionModel.version + 1,
                )
            )
            session.commit()

    def _finish(
        self, execution: OperationExecution, *, values: dict[str, object], now: datetime
    ) -> None:
        with self._session_factory() as session:
            session.execute(
                update(AiOperationExecutionModel)
                .where(AiOperationExecutionModel.id == execution.execution_id)
                .values(
                    **values,
                    updated_at=now,
                    version=AiOperationExecutionModel.version + 1,
                )
            )
            session.commit()


def _to_execution(row: AiOperationExecutionModel) -> OperationExecution:
    return OperationExecution(
        execution_id=row.id,
        request_id=row.request_id,
        execution_no=row.execution_no,
        patient_id=row.patient_id,
        requested_by_user_id=row.requested_by_user_id,
        operation_type=OperationType(row.operation_type),
        target_id=row.target_id,
        job_status=JobStatus(row.job_status),
        result_status=None if row.result_status is None else ResultStatus(row.result_status),
        current_step=row.current_step,
        progress=row.progress,
        failed_step=None if row.failed_step is None else FailedStep(row.failed_step),
        error_code=None if row.error_code is None else AnalysisErrorCode(row.error_code),
        retryable=row.retryable,
        missing_evidence_types=_evidence_types(row.missing_evidence_types),
        available_actions=tuple(str(action) for action in row.available_actions or ()),
        idempotency_key=row.idempotency_key,
        created_at=row.created_at,
        completed_at=row.completed_at,
    )


def _evidence_types(values: list[object] | None) -> tuple[MissingEvidenceType, ...]:
    """계약에 없는 값이 DB에 있어도 응답을 깨지 않고 버린다."""
    types: list[MissingEvidenceType] = []
    for value in values or ():
        try:
            types.append(MissingEvidenceType(value))
        except ValueError:
            continue
    return tuple(types)
