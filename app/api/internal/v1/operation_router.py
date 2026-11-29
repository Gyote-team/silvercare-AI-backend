"""Spring 내부 호출용 AI 작업 상태·재시도·근거 부족 API다.

사용자에게 노출되는 상태 조회와 재시도 API는 Spring이 담당하고, 여기서는 Spring이
읽어갈 내부 상태만 돌려준다.
"""

import logging
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request

from app.api.internal.v1.ai_result_document_router import require_internal_token
from app.application.ports.operation_repository import RetryRejection
from app.contracts.operation import (
    EvidenceInsufficiencyResponse,
    OperationStatusResponse,
    RetryOperationRequest,
    RetryOperationResponse,
)
from app.domain.common.error import ApiError, CommonErrorCode

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/internal", tags=["AI operations"])

# 거절 사유별 공통 오류 코드. 사유 문자열을 그대로 사용자에게 내보내지 않는다.
_REJECTION_ERRORS: dict[RetryRejection, CommonErrorCode] = {
    RetryRejection.NOT_FOUND: CommonErrorCode.INVALID_REQUEST,
    RetryRejection.NOT_FAILED: CommonErrorCode.CONFLICT,
    RetryRejection.NOT_RETRYABLE: CommonErrorCode.CONFLICT,
    RetryRejection.MAX_RETRIES_EXCEEDED: CommonErrorCode.CONFLICT,
}


@router.get("/ai-operations/{request_id}", response_model=OperationStatusResponse)
def operation_status(
    request_id: str,
    requested_by_user_id: Annotated[UUID, Query(alias="requestedByUserId")],
    _: Annotated[None, Depends(require_internal_token)],
    http_request: Request,
) -> OperationStatusResponse:
    """그 요청의 최신 실행 상태와 실패 단계를 반환한다."""
    status = http_request.app.state.operation_status_use_case.status(
        request_id, requested_by_user_id=requested_by_user_id
    )
    if status is None:
        raise ApiError(CommonErrorCode.INVALID_REQUEST)
    return status


@router.post("/ai-operations/{request_id}/retry", response_model=RetryOperationResponse)
def retry_operation(
    request_id: str,
    requested_by_user_id: Annotated[UUID, Query(alias="requestedByUserId")],
    request: RetryOperationRequest,
    _: Annotated[None, Depends(require_internal_token)],
    http_request: Request,
) -> RetryOperationResponse:
    """실패한 실행에 새 실행 순번을 발급한다. 이전 실행 이력은 그대로 남는다."""
    outcome = http_request.app.state.retry_operation_use_case.retry(
        request_id, request, requested_by_user_id=requested_by_user_id
    )
    if outcome.response is None:
        reason = outcome.reason or RetryRejection.NOT_FOUND
        raise ApiError(_REJECTION_ERRORS[reason])
    return outcome.response


@router.get(
    "/ai-result-documents/{result_document_id}/insufficiency",
    response_model=EvidenceInsufficiencyResponse,
)
def evidence_insufficiency(
    result_document_id: UUID,
    _: Annotated[None, Depends(require_internal_token)],
    http_request: Request,
) -> EvidenceInsufficiencyResponse:
    """근거 부족으로 끝난 결과 문서의 부족 사유와 가능한 조치를 반환한다.

    시스템 오류로 실패한 경우는 근거 부족이 아니므로 400으로 끊는다.
    """
    response = http_request.app.state.evidence_insufficiency_use_case.insufficiency(
        result_document_id
    )
    if response is None:
        raise ApiError(CommonErrorCode.INVALID_REQUEST)
    return response
