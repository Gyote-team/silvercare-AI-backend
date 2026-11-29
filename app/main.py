"""FastAPI 앱을 만들고 상태 확인 API를 등록한다."""

import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.error_handlers import register_error_handlers
from app.api.internal.v1.ai_result_document_router import router as ai_result_document_router
from app.api.internal.v1.chat_classification_router import router as chat_classification_router
from app.api.internal.v1.comparison_router import router as comparison_router
from app.api.internal.v1.document_analysis_router import router as document_analysis_router
from app.api.internal.v1.operation_router import router as operation_router
from app.api.internal.v1.previsit_summary_router import router as previsit_summary_router
from app.application.use_cases.generate_result_document import GenerateResultDocumentUseCase
from app.application.use_cases.match_comparison_tests import (
    ComparisonQueryUseCase,
    MatchComparisonTestsUseCase,
)
from app.application.use_cases.operation_status import (
    EvidenceInsufficiencyUseCase,
    OperationStatusUseCase,
    RetryOperationUseCase,
)
from app.core.config import get_settings
from app.domain.operation.status import OperationType
from app.infrastructure.db.repositories.chunk_evidence_retriever import (
    SqlAlchemyChunkEvidenceRetriever,
)
from app.infrastructure.db.repositories.comparison_repository import (
    SqlAlchemyComparisonRepository,
)
from app.infrastructure.db.repositories.operation_repository import (
    SqlAlchemyOperationRepository,
)
from app.infrastructure.db.session import get_session_factory
from app.infrastructure.providers.embedding.openai_text_embedder import create_text_embedder
from app.infrastructure.providers.llm.openai_compatible_client import OpenAiCompatibleLlmClient
from app.workers.comparison_retry_handler import ComparisonRetryHandler
from app.workers.document_analysis_task import resume_unfinished_analyses
from app.workers.retry_worker import RetryHandler
from app.workers.retry_worker import run_loop as run_retry_loop


@asynccontextmanager
async def lifespan(app: FastAPI):
    """LLM 클라이언트와 문서 분석 실행기를 앱 인스턴스마다 한 번 만들고 종료 시 닫는다."""
    settings = get_settings()
    client = OpenAiCompatibleLlmClient(settings)
    embedder = create_text_embedder(settings)
    chunk_retriever = SqlAlchemyChunkEvidenceRetriever(get_session_factory())
    app.state.ai_result_document_use_case = GenerateResultDocumentUseCase(
        client,
        chunk_retriever=chunk_retriever,
        text_embedder=embedder,
        retrieval_enabled=settings.chat_retrieval_enabled,
        retrieval_top_k=settings.chat_retrieval_top_k,
        retrieval_min_similarity=settings.chat_retrieval_min_similarity,
    )
    # AI 작업 상태·재시도는 같은 저장소 하나를 공유한다.
    operation_repository = SqlAlchemyOperationRepository(get_session_factory())
    app.state.operation_status_use_case = OperationStatusUseCase(operation_repository)
    # 재시도 워커를 깨울 신호다. 유스케이스가 새 실행을 남기면 바로 집히게 한다.
    retry_wake = threading.Event()
    retry_stop = threading.Event()
    app.state.operation_retry_wake = retry_wake
    app.state.retry_operation_use_case = RetryOperationUseCase(
        operation_repository,
        settings.operation_max_retries,
        on_enqueued=retry_wake.set,
    )
    app.state.evidence_insufficiency_use_case = EvidenceInsufficiencyUseCase(operation_repository)
    # 비교 매칭·단위 검증은 같은 저장소 하나를 공유한다.
    comparison_repository = SqlAlchemyComparisonRepository(get_session_factory())
    # 최초 비교도 공통 작업 이력에 남겨, 상태 조회와 재시도가 같은 행을 보게 한다.
    match_comparison_tests_use_case = MatchComparisonTestsUseCase(
        comparison_repository, operation_repository
    )
    app.state.match_comparison_tests_use_case = match_comparison_tests_use_case
    app.state.comparison_query_use_case = ComparisonQueryUseCase(comparison_repository)
    # 비교는 방문에서 문서 범위를 다시 구할 수 있어 AI 쪽에서 스스로 재시작한다.
    # 워커가 호출할 때마다 이 dict를 다시 읽으므로 나중에 종류를 더 채워도 된다.
    retry_handlers: dict[OperationType, RetryHandler] = {
        OperationType.COMPARISON: ComparisonRetryHandler(
            comparison_repository, match_comparison_tests_use_case
        )
    }
    app.state.operation_retry_handlers = retry_handlers
    # 문서 분석은 API 스레드풀과 나눠 전용 스레드에서 돌린다.
    executor = ThreadPoolExecutor(
        max_workers=settings.document_analysis_max_workers,
        thread_name_prefix="document-analysis",
    )
    app.state.document_analysis_executor = executor
    if settings.document_analysis_resume_on_startup:
        # DB가 느리거나 죽어도 서버는 바로 뜨도록 조회도 실행기에서 한다.
        executor.submit(resume_unfinished_analyses, executor)
    retry_executor = ThreadPoolExecutor(
        max_workers=1,
        thread_name_prefix="operation-retry",
    )
    app.state.operation_retry_executor = retry_executor
    if settings.operation_retry_worker_enabled:
        # 워커를 계속 돌려 둔다. 재시도 API가 새 실행을 남기면 wake로 즉시 깨우고,
        # 다른 프로세스가 남긴 실행은 주기마다 집는다. handler가 없는 종류는 대기로
        # 돌아가므로, 파이프라인이 늦게 붙어도 그때 집힌다.
        retry_executor.submit(
            run_retry_loop,
            operation_repository,
            retry_handlers,
            batch_size=settings.operation_retry_batch_size,
            poll_interval_seconds=settings.operation_retry_poll_interval_seconds,
            wake=retry_wake,
            stop=retry_stop,
        )
    try:
        yield
    finally:
        # 워커 루프를 먼저 멈추고 깨워서, 대기 중이던 wait가 바로 풀리게 한다.
        retry_stop.set()
        retry_wake.set()
        retry_executor.shutdown(wait=False, cancel_futures=True)
        # 대기 중인 분석은 취소돼 PENDING으로 남고 다음 시작 때 다시 실행된다.
        # 실행 중인 분석은 끝날 때까지 프로세스 종료를 붙잡는다.
        executor.shutdown(wait=False, cancel_futures=True)
        embedder.close()
        client.close()


app = FastAPI(title="SilverCare AI Backend", lifespan=lifespan)
register_error_handlers(app)
app.include_router(ai_result_document_router)
app.include_router(chat_classification_router)
app.include_router(comparison_router)
app.include_router(document_analysis_router)
app.include_router(operation_router)
app.include_router(previsit_summary_router)


@app.get("/health")
def health() -> dict[str, str]:
    """서버가 살아 있는지 확인한다."""
    return {"status": "ok"}
