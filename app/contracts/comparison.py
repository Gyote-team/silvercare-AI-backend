"""진료기록 비교의 내부 계약이다.

Spring이 이 결과를 그대로 저장·반환할 수 있도록 필드와 상태값을 고정한다.
의학적 정상·비정상 판단은 어떤 필드에도 담지 않는다.
"""

from decimal import Decimal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic.alias_generators import to_camel

from app.domain.comparison.matching import MatchStatus, UnmatchedReason
from app.domain.comparison.unit_validation import ChangeType, NotComparableReason, UnitStatus
from app.domain.operation.status import JobStatus, ResultStatus

_CAMEL = ConfigDict(extra="forbid", alias_generator=to_camel, populate_by_name=True)


class MatchTestsRequest(BaseModel):
    """비교할 문서 범위다. 권한 검증은 Spring이 하고, 여기서 범위를 다시 확인한다."""

    model_config = _CAMEL

    current_document_ids: list[UUID] = Field(min_length=1, max_length=50)
    previous_document_ids: list[UUID] = Field(min_length=1, max_length=50)

    @model_validator(mode="after")
    def validate_scope(self) -> "MatchTestsRequest":
        """같은 문서를 양쪽에 넣으면 자기 자신과 비교하게 되므로 거절한다."""
        overlap = set(self.current_document_ids) & set(self.previous_document_ids)
        if overlap:
            raise ValueError("현재와 이전 문서 범위가 겹칩니다.")
        return self


class ComparisonCitationView(BaseModel):
    """한쪽 값의 원문 근거다. FC-11-02-01."""

    model_config = _CAMEL

    citation_id: UUID
    source_item_id: UUID
    document_id: UUID
    page_no: int | None = None
    source_text: str


class MatchedSideView(BaseModel):
    """짝의 한쪽. 원문 이름과 값을 표기 그대로 담는다. FC-11-01-01."""

    model_config = _CAMEL

    source_item_id: UUID
    raw_name: str | None = None
    value: str | None = None
    unit: str | None = None
    citation_id: UUID


class ComparisonItemView(BaseModel):
    """검사 한 항목의 매칭·단위 검증 결과다. FC-11-01-01·02·04를 합친 모습이다."""

    model_config = _CAMEL

    item_id: UUID
    test_name: str
    previous: MatchedSideView | None = None
    current: MatchedSideView | None = None
    match_status: MatchStatus
    match_confidence: Decimal | None = None
    unmatched_reason: UnmatchedReason | None = None
    # 원본 값은 표기 그대로, 비교용 값은 단위 검증을 통과한 경우에만 채운다.
    original_previous_value: str | None = None
    original_previous_unit: str | None = None
    original_current_value: str | None = None
    original_current_unit: str | None = None
    comparison_value_previous: Decimal | None = None
    comparison_value_current: Decimal | None = None
    comparison_unit: str | None = None
    difference: Decimal | None = None
    change_type: ChangeType | None = None
    unit_status: UnitStatus
    conversion_rule_version: str | None = None
    not_comparable_reason: NotComparableReason | None = None


class MatchTestsResponse(BaseModel):
    """FC-11-01-01·03. 매칭 결과와 비교 작업의 완성도를 함께 돌려준다."""

    model_config = _CAMEL

    comparison_id: UUID
    current_visit_id: UUID
    previous_visit_id: UUID
    job_status: JobStatus
    result_status: ResultStatus
    items: list[ComparisonItemView] = Field(default_factory=list)
    excluded_item_count: int = Field(ge=0)
    excluded_reasons: list[str] = Field(default_factory=list)
    # 표준화·변환 규칙 버전. 결과가 어느 규칙으로 나왔는지 남긴다.
    normalization_rule_version: str
    conversion_rule_version: str


class ValidateUnitsResponse(BaseModel):
    """FC-11-01-02. 저장된 항목의 단위 검증 결과만 추려 돌려준다."""

    model_config = _CAMEL

    comparison_id: UUID
    items: list[ComparisonItemView] = Field(default_factory=list)
    conversion_rule_version: str


class ComparisonCitationsResponse(BaseModel):
    """FC-11-02-01. 항목별 이전·현재 원문 근거다."""

    model_config = _CAMEL

    comparison_id: UUID
    items: list["CitationPairView"] = Field(default_factory=list)


class CitationPairView(BaseModel):
    """항목 하나의 양쪽 근거. 한쪽이 없으면 None이다."""

    model_config = _CAMEL

    item_id: UUID
    previous: ComparisonCitationView | None = None
    current: ComparisonCitationView | None = None
