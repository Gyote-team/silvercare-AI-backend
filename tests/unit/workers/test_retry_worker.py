"""재시도 워커 테스트. 선점·성공·실패·handler 없음 경로를 검증한다."""

import threading
from datetime import UTC, datetime
from uuid import uuid4

from app.application.ports.operation_repository import OperationExecution
from app.domain.operation.error_code import AnalysisErrorCode, FailedStep
from app.domain.operation.status import (
    JobStatus,
    MissingEvidenceType,
    OperationType,
    ResultStatus,
)
from app.workers.retry_worker import (
    RetryHandlerError,
    RetryOutcomeValue,
    run_loop,
    run_once,
)

NOW = datetime(2026, 11, 28, tzinfo=UTC)


def make_queued(operation_type: OperationType = OperationType.COMPARISON) -> OperationExecution:
    """재시도로 새로 만들어진 QUEUED 실행이다."""
    return OperationExecution(
        execution_id=uuid4(),
        request_id="req-001",
        execution_no=2,
        patient_id=uuid4(),
        requested_by_user_id=uuid4(),
        operation_type=operation_type,
        target_id=uuid4(),
        job_status=JobStatus.QUEUED,
        result_status=None,
        current_step=None,
        progress=None,
        failed_step=None,
        error_code=None,
        retryable=False,
        missing_evidence_types=(),
        available_actions=(),
        idempotency_key="retry-001",
        created_at=NOW,
        completed_at=None,
    )


class SpyRepository:
    """선점과 종료 기록만 남기는 가짜 저장소."""

    def __init__(self, queued: list[OperationExecution]) -> None:
        self._queued = queued
        self.claimed_limit: int | None = None
        self.succeeded: list[tuple[OperationExecution, ResultStatus]] = []
        self.failed: list[tuple[OperationExecution, AnalysisErrorCode, FailedStep, bool]] = []
        self.released: list[OperationExecution] = []

    def claim_queued(self, limit: int, now: datetime) -> list[OperationExecution]:
        self.claimed_limit = limit
        return self._queued[:limit]

    def mark_succeeded(
        self,
        execution: OperationExecution,
        *,
        result_status: ResultStatus,
        missing_evidence_types: tuple[MissingEvidenceType, ...] = (),
        available_actions: tuple[str, ...] = (),
        now: datetime,
    ) -> None:
        self.succeeded.append((execution, result_status))
        self.last_missing = missing_evidence_types
        self.last_actions = available_actions

    def mark_failed(
        self,
        execution: OperationExecution,
        *,
        error_code: AnalysisErrorCode,
        failed_step: FailedStep,
        retryable: bool,
        now: datetime,
    ) -> None:
        self.failed.append((execution, error_code, failed_step, retryable))

    def release_claim(self, execution: OperationExecution, now: datetime) -> None:
        self.released.append(execution)


def test_run_once_marks_handler_success_as_succeeded() -> None:
    execution = make_queued()
    repository = SpyRepository([execution])

    finished = run_once(
        repository,
        {OperationType.COMPARISON: lambda _: RetryOutcomeValue(ResultStatus.COMPLETE)},
        batch_size=10,
    )

    assert finished == 1
    assert repository.succeeded == [(execution, ResultStatus.COMPLETE)]
    assert repository.failed == []


def test_run_once_passes_insufficiency_details_through() -> None:
    """근거 부족도 성공으로 끝내고 사유를 함께 저장한다."""
    repository = SpyRepository([make_queued()])

    def handler(_: OperationExecution) -> RetryOutcomeValue:
        return RetryOutcomeValue(
            ResultStatus.INSUFFICIENT,
            missing_evidence_types=(MissingEvidenceType.PREVIOUS_VISIT,),
            available_actions=("이전 방문 기록을 연결합니다.",),
        )

    run_once(repository, {OperationType.COMPARISON: handler}, batch_size=10)

    assert repository.succeeded[0][1] is ResultStatus.INSUFFICIENT
    assert repository.last_missing == (MissingEvidenceType.PREVIOUS_VISIT,)
    assert repository.last_actions == ("이전 방문 기록을 연결합니다.",)


def test_run_once_records_handler_error_code_and_step() -> None:
    execution = make_queued()
    repository = SpyRepository([execution])

    def handler(_: OperationExecution) -> RetryOutcomeValue:
        raise RetryHandlerError(
            AnalysisErrorCode.UNIT_NOT_COMPARABLE,
            FailedStep.EXTRACTION,
            retryable=False,
        )

    finished = run_once(repository, {OperationType.COMPARISON: handler}, batch_size=10)

    assert finished == 1
    assert repository.failed == [
        (execution, AnalysisErrorCode.UNIT_NOT_COMPARABLE, FailedStep.EXTRACTION, False)
    ]


def test_run_once_maps_unexpected_exception_to_standard_error() -> None:
    """예상 밖 예외도 표준 오류 코드로만 기록한다. 예외 원문은 저장하지 않는다."""
    repository = SpyRepository([make_queued()])

    def handler(_: OperationExecution) -> RetryOutcomeValue:
        raise RuntimeError("내부 스택 추적과 모델 키가 섞인 메시지")

    run_once(repository, {OperationType.COMPARISON: handler}, batch_size=10)

    _, error_code, failed_step, retryable = repository.failed[0]
    assert error_code is AnalysisErrorCode.AI_GENERATION_FAILED
    assert failed_step is FailedStep.AI_GENERATION
    assert retryable is True


def test_run_once_releases_claim_when_no_handler_is_registered() -> None:
    """담당 파이프라인이 없으면 실패로 만들지 않고 다시 대기로 돌린다."""
    execution = make_queued(OperationType.DOCUMENT_EXPLANATION)
    repository = SpyRepository([execution])

    finished = run_once(repository, {}, batch_size=10)

    assert finished == 0
    assert repository.released == [execution]
    assert repository.failed == []
    assert repository.succeeded == []


def test_run_once_respects_batch_size() -> None:
    repository = SpyRepository([make_queued() for _ in range(5)])

    run_once(
        repository,
        {OperationType.COMPARISON: lambda _: RetryOutcomeValue(ResultStatus.COMPLETE)},
        batch_size=2,
    )

    assert repository.claimed_limit == 2
    assert len(repository.succeeded) == 2


def test_run_once_with_empty_queue_does_nothing() -> None:
    repository = SpyRepository([])

    assert run_once(repository, {}, batch_size=10) == 0
    assert (repository.succeeded, repository.failed, repository.released) == ([], [], [])


def test_run_once_continues_after_one_failure() -> None:
    """한 건이 실패해도 나머지를 계속 처리한다."""
    first, second = make_queued(), make_queued()
    repository = SpyRepository([first, second])
    calls: list[OperationExecution] = []

    def handler(execution: OperationExecution) -> RetryOutcomeValue:
        calls.append(execution)
        if execution is first:
            raise RetryHandlerError(AnalysisErrorCode.AI_TIMEOUT, FailedStep.AI_GENERATION)
        return RetryOutcomeValue(ResultStatus.COMPLETE)

    finished = run_once(repository, {OperationType.COMPARISON: handler}, batch_size=10)

    assert finished == 2
    assert calls == [first, second]
    assert len(repository.failed) == 1 and len(repository.succeeded) == 1


class DrainingRepository(SpyRepository):
    """집은 실행을 큐에서 빼는 가짜 저장소. 루프가 같은 행을 반복 집지 않게 한다."""

    def __init__(self) -> None:
        super().__init__([])
        self.lock = threading.Lock()
        self.claim_calls = 0
        self.fail_first_claim = False

    def enqueue(self, execution: OperationExecution) -> None:
        with self.lock:
            self._queued.append(execution)

    def claim_queued(self, limit: int, now: datetime) -> list[OperationExecution]:
        with self.lock:
            self.claim_calls += 1
            if self.fail_first_claim and self.claim_calls == 1:
                raise RuntimeError("일시적인 연결 끊김")
            taken = self._queued[:limit]
            del self._queued[:limit]
        return taken


def run_worker(repository: SpyRepository, handlers: dict) -> tuple:
    """테스트용으로 워커 루프를 스레드에서 띄운다."""
    wake = threading.Event()
    stop = threading.Event()
    worker = threading.Thread(
        target=run_loop,
        args=(repository, handlers),
        kwargs={
            "batch_size": 10,
            "poll_interval_seconds": 0.01,
            "wake": wake,
            "stop": stop,
        },
        daemon=True,
    )
    worker.start()
    return worker, wake, stop


def test_run_loop_picks_up_a_retry_enqueued_after_start() -> None:
    """기동 뒤에 들어온 재시도도 서버를 다시 켜지 않고 처리돼야 한다."""
    repository = DrainingRepository()
    done = threading.Event()

    def handler(_: OperationExecution) -> RetryOutcomeValue:
        done.set()
        return RetryOutcomeValue(ResultStatus.COMPLETE)

    worker, wake, stop = run_worker(repository, {OperationType.COMPARISON: handler})
    try:
        # 기동 직후에는 집을 것이 없다. 이제 재시도 API가 남긴 것처럼 넣고 깨운다.
        repository.enqueue(make_queued())
        wake.set()
        assert done.wait(2.0), "뒤늦게 들어온 재시도가 처리되지 않았다"
        assert len(repository.succeeded) == 1
    finally:
        stop.set()
        wake.set()
        worker.join(2.0)
    assert not worker.is_alive(), "멈춤 신호를 받고도 워커가 끝나지 않았다"


def test_run_loop_survives_a_repository_failure() -> None:
    """DB가 잠깐 끊겨도 워커가 죽지 않고 다음 주기에 다시 집어야 한다."""
    repository = DrainingRepository()
    repository.fail_first_claim = True
    done = threading.Event()

    def handler(_: OperationExecution) -> RetryOutcomeValue:
        done.set()
        return RetryOutcomeValue(ResultStatus.COMPLETE)

    worker, wake, stop = run_worker(repository, {OperationType.COMPARISON: handler})
    try:
        repository.enqueue(make_queued())
        assert done.wait(2.0), "첫 주기 오류 뒤에 워커가 멈췄다"
    finally:
        stop.set()
        wake.set()
        worker.join(2.0)
    assert repository.claim_calls >= 2


def test_run_loop_picks_up_when_handler_is_registered_later() -> None:
    """파이프라인이 늦게 붙어도 대기 중인 재시도가 그때 집혀야 한다."""
    repository = DrainingRepository()
    handlers: dict = {}
    done = threading.Event()

    def handler(_: OperationExecution) -> RetryOutcomeValue:
        done.set()
        return RetryOutcomeValue(ResultStatus.COMPLETE)

    worker, wake, stop = run_worker(repository, handlers)
    try:
        repository.enqueue(make_queued())
        wake.set()
        # handler가 없으니 실패로 바뀌지 않고 대기로 돌아간다.
        assert not done.wait(0.2)
        assert repository.released
        repository.enqueue(make_queued())
        handlers[OperationType.COMPARISON] = handler
        wake.set()
        assert done.wait(2.0), "handler 등록 뒤에도 재시도가 집히지 않았다"
    finally:
        stop.set()
        wake.set()
        worker.join(2.0)
