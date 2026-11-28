"""AI 작업 상태·재시도·근거 부족의 내부 계약이다.

Spring이 사용자에게 그대로 내려보낼 수 있는 필드만 담는다. 내부 예외 메시지와
모델 정보는 어떤 응답에도 포함하지 않는다.
"""

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

from app.domain.operation.error_code import AnalysisErrorCode, FailedStep
from app.domain.operation.status import JobStatus, MissingEvidenceType, OperationType, ResultStatus

_CAMEL = ConfigDict(extra="forbid", alias_generator=to_camel, populate_by_name=True)


class OperationStatusResponse(BaseModel):
    """FC-15-00-01. 실행 하나의 현재 상태와 가능한 후속 조치다."""

    model_config = _CAMEL

    request_id: str = Field(min_length=1, max_length=100)
    operation_type: OperationType
    execution_no: int = Field(ge=1)
    job_status: JobStatus
    result_status: ResultStatus | None = None
    current_step: str | None = Field(default=None, max_length=50)
    progress: int | None = Field(default=None, ge=0, le=100)
    failed_step: FailedStep | None = None
    error_code: AnalysisErrorCode | None = None
    retryable: bool = False
    # 사용자가 지금까지 몇 번 재시도했는지다. 첫 실행은 0이다.
    retry_count: int = Field(ge=0)
    user_message: str | None = None
    original_resource_url: str | None = None


class RetryOperationRequest(BaseModel):
    """FC-15-01-01 요청. 같은 idempotencyKey면 새 실행을 만들지 않는다."""

    model_config = _CAMEL

    idempotency_key: str | None = Field(default=None, min_length=1, max_length=100)
    retry_reason: str | None = Field(default=None, max_length=100)


class RetryOperationResponse(BaseModel):
    """FC-15-01-01 응답. 새로 발급한 실행 순번과 상태 조회 주소를 돌려준다."""

    model_config = _CAMEL

    request_id: str
    execution_no: int = Field(ge=1)
    job_status: JobStatus
    result_status: ResultStatus | None = None
    status_url: str
    # 멱등 처리로 기존 실행을 그대로 돌려준 경우를 Spring이 구분할 수 있게 한다.
    reused: bool = False


class EvidenceInsufficiencyResponse(BaseModel):
    """FC-10-02-02. 근거 부족은 시스템 실패가 아니므로 jobStatus는 SUCCEEDED다."""

    model_config = _CAMEL

    result_document_id: UUID
    job_status: JobStatus
    result_status: ResultStatus
    missing_evidence_types: list[MissingEvidenceType] = Field(default_factory=list)
    available_actions: list[str] = Field(default_factory=list)
