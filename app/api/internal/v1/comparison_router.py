"""Spring 내부 호출용 진료기록 비교 API다.

비교 요청 등록과 사용자 응답은 Spring이 담당하고, 여기서는 매칭·단위 검증과 그 결과
조회만 제공한다.
"""

import logging
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Request

from app.api.internal.v1.ai_result_document_router import require_internal_token
from app.application.use_cases.match_comparison_tests import MatchRejection
from app.contracts.comparison import (
    ComparisonCitationsResponse,
    MatchTestsRequest,
    MatchTestsResponse,
    ValidateUnitsResponse,
)
from app.domain.common.error import ApiError, CommonErrorCode

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/internal/comparisons", tags=["Comparisons"])

# 거절 사유별 공통 오류 코드. 사유 문자열을 그대로 사용자에게 내보내지 않는다.
_REJECTION_ERRORS: dict[MatchRejection, CommonErrorCode] = {
    MatchRejection.NOT_FOUND: CommonErrorCode.INVALID_REQUEST,
    # 허용 문서 범위를 벗어난 요청은 권한 문제다.
    MatchRejection.SCOPE_VIOLATION: CommonErrorCode.UNAUTHORIZED,
}


@router.post("/{comparison_id}/match-tests", response_model=MatchTestsResponse)
def match_tests(
    comparison_id: UUID,
    request: MatchTestsRequest,
    _: Annotated[None, Depends(require_internal_token)],
    http_request: Request,
) -> MatchTestsResponse:
    """같은 검사끼리 짝을 짓고 단위를 검증해 비교 결과를 저장한다.

    단위 검증을 함께 하는 이유는 comparison_items.unit_status가 NOT NULL이기 때문이다.
    매칭만 저장하면 단위 상태가 빈 행이 남는다.
    """
    outcome = http_request.app.state.match_comparison_tests_use_case.run(comparison_id, request)
    if outcome.response is None:
        raise ApiError(_REJECTION_ERRORS[outcome.rejection or MatchRejection.NOT_FOUND])
    return outcome.response


@router.post("/{comparison_id}/validate-units", response_model=ValidateUnitsResponse)
def validate_units(
    comparison_id: UUID,
    _: Annotated[None, Depends(require_internal_token)],
    http_request: Request,
) -> ValidateUnitsResponse:
    """저장된 항목의 단위 검증 결과를 돌려준다. 다시 계산하지 않는다."""
    response = http_request.app.state.comparison_query_use_case.unit_validation(comparison_id)
    if response is None:
        raise ApiError(CommonErrorCode.INVALID_REQUEST)
    return response


@router.get("/{comparison_id}/citations", response_model=ComparisonCitationsResponse)
def comparison_citations(
    comparison_id: UUID,
    _: Annotated[None, Depends(require_internal_token)],
    http_request: Request,
) -> ComparisonCitationsResponse:
    """항목별 이전·현재 원문 근거를 돌려준다. 한쪽이 없으면 그 쪽은 null이다."""
    response = http_request.app.state.comparison_query_use_case.citations(comparison_id)
    if response is None:
        raise ApiError(CommonErrorCode.INVALID_REQUEST)
    return response
