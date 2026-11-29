"""ai_operation_executions 저장소의 DB 통합 테스트.

재시도 이력 보존, idempotencyKey 경합, 선점, 종료 기록을 실제 PostgreSQL에서 확인한다.
"""

from collections.abc import Iterator
from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker

from app.application.ports.operation_repository import OperationExecution
from app.domain.operation.error_code import AnalysisErrorCode, FailedStep
from app.domain.operation.status import (
    JobStatus,
    MissingEvidenceType,
    OperationType,
    ResultStatus,
)
from app.infrastructure.db.repositories.operation_repository import (
    SqlAlchemyOperationRepository,
)

NOW = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)


@pytest.fixture
def repository(session_factory: sessionmaker[Session]) -> SqlAlchemyOperationRepository:
    """테스트 트랜잭션에 묶인 저장소."""
    return SqlAlchemyOperationRepository(session_factory)


@pytest.fixture
def owner(db_session: Session) -> tuple[UUID, UUID]:
    """FK를 채우려고 users, patients 행을 하나씩 만들고 (사용자, 개인) id를 돌려준다."""
    user_id, patient_id = uuid4(), uuid4()
    db_session.execute(
        text(
            "INSERT INTO users (id, account_group_id, name, role)"
            " VALUES (:id, :id, 'test', 'PATIENT')"
        ),
        {"id": user_id},
    )
    db_session.execute(
        text("INSERT INTO patients (id, user_id, invite_code) VALUES (:id, :user_id, :code)"),
        {"id": patient_id, "user_id": user_id, "code": uuid4().hex[:16].upper()},
    )
    return user_id, patient_id


@pytest.fixture
def failed_execution(
    db_session: Session,
    owner: tuple[UUID, UUID],
    repository: SqlAlchemyOperationRepository,
) -> Iterator[OperationExecution]:
    """타임아웃으로 실패한 첫 실행 행을 하나 만든다."""
    user_id, patient_id = owner
    request_id = f"req-{uuid4().hex[:8]}"
    db_session.execute(
        text(
            "INSERT INTO ai_operation_executions"
            " (id, request_id, execution_no, patient_id, requested_by_user_id,"
            "  operation_type, target_id, job_status, failed_step, error_code, retryable,"
            "  created_at, updated_at, version)"
            " VALUES (:id, :request_id, 1, :patient_id, :user_id,"
            "  'RESULT_DOCUMENT', :target_id, 'FAILED', 'AI_GENERATION', 'AI_TIMEOUT', TRUE,"
            "  :now, :now, 0)"
        ),
        {
            "id": uuid4(),
            "request_id": request_id,
            "patient_id": patient_id,
            "user_id": user_id,
            "target_id": uuid4(),
            "now": NOW,
        },
    )
    execution = repository.find_latest(request_id, requested_by_user_id=user_id)
    assert execution is not None
    yield execution


def test_find_latest_returns_highest_execution_no(
    repository: SqlAlchemyOperationRepository, failed_execution: OperationExecution
) -> None:
    """재시도를 두 번 쌓으면 가장 큰 순번을 돌려준다."""
    second = repository.append_retry(
        failed_execution, idempotency_key=None, retry_reason=None, now=NOW
    )
    assert second.execution_no == 2

    latest = repository.find_latest(
        failed_execution.request_id, requested_by_user_id=failed_execution.requested_by_user_id
    )

    assert latest is not None and latest.execution_no == 2


def test_same_request_and_retry_key_do_not_cross_requesters(
    db_session: Session,
    repository: SqlAlchemyOperationRepository,
    failed_execution: OperationExecution,
) -> None:
    other_user, other_patient = uuid4(), uuid4()
    db_session.execute(
        text(
            "INSERT INTO users (id, account_group_id, name, role)"
            " VALUES (:id, :id, 'other', 'PATIENT')"
        ),
        {"id": other_user},
    )
    db_session.execute(
        text("INSERT INTO patients (id, user_id, invite_code) VALUES (:id, :user, :code)"),
        {"id": other_patient, "user": other_user, "code": uuid4().hex[:16]},
    )
    other = repository.start_initial(
        request_id=failed_execution.request_id,
        patient_id=other_patient,
        requested_by_user_id=other_user,
        operation_type=OperationType.COMPARISON,
        target_id=uuid4(),
        now=NOW,
    )
    # A has the higher execution number, but B must still resolve its own latest row.
    first_retry = repository.append_retry(
        failed_execution, idempotency_key="shared-key", retry_reason=None, now=NOW
    )
    repository.append_retry(first_retry, idempotency_key="a-only", retry_reason=None, now=NOW)
    other_retry = repository.append_retry(
        other, idempotency_key="shared-key", retry_reason=None, now=NOW
    )
    own_latest = repository.find_latest(
        failed_execution.request_id, requested_by_user_id=other_user
    )
    assert own_latest is not None and own_latest.execution_id == other_retry.execution_id
    found = repository.find_by_idempotency_key(
        failed_execution.request_id, "shared-key", requested_by_user_id=other_user
    )
    assert found is not None and found.execution_id == other_retry.execution_id
    # Force the IntegrityError fallback with both users holding the same retry key.
    reused = repository.append_retry(
        other, idempotency_key="shared-key", retry_reason=None, now=NOW
    )
    assert reused.execution_id == other_retry.execution_id
    assert reused.requested_by_user_id == other_user


def test_append_retry_preserves_previous_execution(
    db_session: Session,
    repository: SqlAlchemyOperationRepository,
    failed_execution: OperationExecution,
) -> None:
    """새 실행을 만들어도 이전 실행 행은 그대로 남는다."""
    repository.append_retry(
        failed_execution, idempotency_key="retry-001", retry_reason="AI_TIMEOUT", now=NOW
    )

    rows = db_session.execute(
        text(
            "SELECT execution_no, job_status, error_code FROM ai_operation_executions"
            " WHERE request_id = :request_id ORDER BY execution_no"
        ),
        {"request_id": failed_execution.request_id},
    ).all()

    assert [(row.execution_no, row.job_status) for row in rows] == [
        (1, "FAILED"),
        (2, "QUEUED"),
    ]
    # 이전 실행의 실패 원인이 지워지지 않는다.
    assert rows[0].error_code == "AI_TIMEOUT"
    assert rows[1].error_code is None


def test_append_retry_with_duplicate_key_returns_existing(
    db_session: Session,
    repository: SqlAlchemyOperationRepository,
    failed_execution: OperationExecution,
) -> None:
    """같은 idempotencyKey가 두 번 들어오면 행이 늘지 않는다."""
    first = repository.append_retry(
        failed_execution, idempotency_key="retry-001", retry_reason=None, now=NOW
    )
    second = repository.append_retry(
        failed_execution, idempotency_key="retry-001", retry_reason=None, now=NOW
    )

    assert second.execution_id == first.execution_id
    count = db_session.execute(
        text("SELECT count(*) FROM ai_operation_executions WHERE request_id = :request_id"),
        {"request_id": failed_execution.request_id},
    ).scalar_one()
    assert count == 2


def test_find_by_idempotency_key(
    repository: SqlAlchemyOperationRepository, failed_execution: OperationExecution
) -> None:
    repository.append_retry(
        failed_execution, idempotency_key="retry-001", retry_reason=None, now=NOW
    )

    found = repository.find_by_idempotency_key(
        failed_execution.request_id,
        "retry-001",
        requested_by_user_id=failed_execution.requested_by_user_id,
    )
    missing = repository.find_by_idempotency_key(
        failed_execution.request_id,
        "retry-없음",
        requested_by_user_id=failed_execution.requested_by_user_id,
    )

    assert found is not None and found.execution_no == 2
    assert missing is None


def test_claim_queued_claims_each_execution_once(
    repository: SqlAlchemyOperationRepository, failed_execution: OperationExecution
) -> None:
    """한 번 선점한 실행은 다음 호출에서 다시 잡히지 않는다."""
    repository.append_retry(failed_execution, idempotency_key=None, retry_reason=None, now=NOW)

    first = repository.claim_queued(10, NOW)
    second = repository.claim_queued(10, NOW)

    claimed = [e for e in first if e.request_id == failed_execution.request_id]
    assert len(claimed) == 1
    assert claimed[0].job_status is JobStatus.RUNNING
    assert [e for e in second if e.request_id == failed_execution.request_id] == []


def test_release_claim_returns_execution_to_queue(
    repository: SqlAlchemyOperationRepository, failed_execution: OperationExecution
) -> None:
    """handler가 없을 때 선점을 풀면 다시 집을 수 있다."""
    repository.append_retry(failed_execution, idempotency_key=None, retry_reason=None, now=NOW)
    claimed = [
        e for e in repository.claim_queued(10, NOW) if e.request_id == failed_execution.request_id
    ][0]

    repository.release_claim(claimed, NOW)

    again = [
        e for e in repository.claim_queued(10, NOW) if e.request_id == failed_execution.request_id
    ]
    assert len(again) == 1


def test_mark_succeeded_stores_insufficiency_reasons(
    db_session: Session,
    repository: SqlAlchemyOperationRepository,
    failed_execution: OperationExecution,
) -> None:
    """근거 부족은 SUCCEEDED로 저장하고 실패 단계를 비운다."""
    queued = repository.append_retry(
        failed_execution, idempotency_key=None, retry_reason=None, now=NOW
    )

    repository.mark_succeeded(
        queued,
        result_status=ResultStatus.INSUFFICIENT,
        missing_evidence_types=(MissingEvidenceType.PREVIOUS_VISIT,),
        available_actions=("이전 방문 기록을 연결합니다.",),
        now=NOW,
    )

    row = db_session.execute(
        text(
            "SELECT job_status, result_status, failed_step, error_code,"
            " missing_evidence_types, available_actions, completed_at"
            " FROM ai_operation_executions WHERE id = :id"
        ),
        {"id": queued.execution_id},
    ).one()
    assert (row.job_status, row.result_status) == ("SUCCEEDED", "INSUFFICIENT")
    assert (row.failed_step, row.error_code) == (None, None)
    assert row.missing_evidence_types == ["PREVIOUS_VISIT"]
    assert row.available_actions == ["이전 방문 기록을 연결합니다."]
    assert row.completed_at is not None


def test_mark_succeeded_with_no_reasons_stores_sql_null(
    db_session: Session,
    repository: SqlAlchemyOperationRepository,
    failed_execution: OperationExecution,
) -> None:
    """사유가 없으면 JSON null이 아니라 SQL NULL로 둔다."""
    queued = repository.append_retry(
        failed_execution, idempotency_key=None, retry_reason=None, now=NOW
    )

    repository.mark_succeeded(queued, result_status=ResultStatus.COMPLETE, now=NOW)

    row = db_session.execute(
        text(
            "SELECT missing_evidence_types, available_actions"
            " FROM ai_operation_executions WHERE id = :id"
        ),
        {"id": queued.execution_id},
    ).one()
    assert (row.missing_evidence_types, row.available_actions) == (None, None)


def test_mark_failed_stores_code_and_step_only(
    db_session: Session,
    repository: SqlAlchemyOperationRepository,
    failed_execution: OperationExecution,
) -> None:
    """실패 기록에 코드와 단계만 남고 예외 원문은 남지 않는다."""
    queued = repository.append_retry(
        failed_execution, idempotency_key=None, retry_reason=None, now=NOW
    )

    repository.mark_failed(
        queued,
        error_code=AnalysisErrorCode.AI_TIMEOUT,
        failed_step=FailedStep.AI_GENERATION,
        retryable=True,
        now=NOW,
    )

    row = db_session.execute(
        text(
            "SELECT job_status, result_status, error_code, failed_step, retryable"
            " FROM ai_operation_executions WHERE id = :id"
        ),
        {"id": queued.execution_id},
    ).one()
    assert row.job_status == "FAILED"
    assert row.result_status is None
    assert (row.error_code, row.failed_step, row.retryable) == (
        "AI_TIMEOUT",
        "AI_GENERATION",
        True,
    )


def test_find_insufficient_result_scopes_to_result_documents(
    repository: SqlAlchemyOperationRepository, failed_execution: OperationExecution
) -> None:
    """결과 문서 대상 실행만 찾는다."""
    assert failed_execution.target_id is not None

    found = repository.find_insufficient_result(failed_execution.target_id)
    missing = repository.find_insufficient_result(uuid4())

    assert found is not None
    assert found.operation_type is OperationType.RESULT_DOCUMENT
    assert missing is None
