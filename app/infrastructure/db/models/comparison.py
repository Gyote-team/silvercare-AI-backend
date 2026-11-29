"""Spring Flyway가 만든 비교 테이블 매핑. 비교 파이프라인이 읽고 쓰는 컬럼만 적는다."""

from datetime import datetime
from decimal import Decimal
from uuid import UUID

from sqlalchemy import Boolean, ForeignKey, Integer, Numeric, String, Text, Uuid, func
from sqlalchemy.dialects.postgresql import TIMESTAMP
from sqlalchemy.orm import Mapped, mapped_column

from app.infrastructure.db.models.base import Base


class ComparisonModel(Base):
    """비교 요청 한 건. 행은 Spring이 QUEUED로 만든다."""

    __tablename__ = "comparisons"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    request_id: Mapped[str] = mapped_column(String(100))
    patient_id: Mapped[UUID] = mapped_column(Uuid)
    requested_by_user_id: Mapped[UUID] = mapped_column(Uuid)
    current_visit_id: Mapped[UUID] = mapped_column(Uuid)
    previous_visit_id: Mapped[UUID] = mapped_column(Uuid)
    test_item: Mapped[str | None] = mapped_column(String(200))
    job_status: Mapped[str] = mapped_column(String(20))
    result_status: Mapped[str | None] = mapped_column(String(20))
    excluded_item_count: Mapped[int] = mapped_column(Integer)
    # 제외 사유 코드를 쉼표로 이어 담는다. Spring 엔티티가 그대로 읽는다.
    excluded_reasons: Mapped[str | None] = mapped_column(String(500))
    current_step: Mapped[str | None] = mapped_column(String(50))
    progress: Mapped[int | None] = mapped_column(Integer)
    failed_step: Mapped[str | None] = mapped_column(String(100))
    error_code: Mapped[str | None] = mapped_column(String(100))
    retryable: Mapped[bool] = mapped_column(Boolean)
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True, precision=6), server_default=func.current_timestamp()
    )
    updated_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True, precision=6), server_default=func.current_timestamp()
    )
    completed_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True, precision=6))
    version: Mapped[int] = mapped_column(Integer)


class ComparisonItemModel(Base):
    """매칭·단위 검증을 거친 검사 항목 하나.

    원본 값(original_*)과 비교용 값(comparison_*)을 모두 남긴다. NOT_COMPARABLE이면
    difference와 change_type을 가질 수 없고, CONVERTED일 때만 규칙 버전을 남긴다.
    두 규칙은 DB CHECK로도 받친다.
    """

    __tablename__ = "comparison_items"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    comparison_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("comparisons.id", name="comparison_items_comparison_fk")
    )
    test_name: Mapped[str] = mapped_column(String(200))
    previous_source_item_id: Mapped[UUID | None] = mapped_column(Uuid)
    current_source_item_id: Mapped[UUID | None] = mapped_column(Uuid)
    previous_raw_name: Mapped[str | None] = mapped_column(String(200))
    current_raw_name: Mapped[str | None] = mapped_column(String(200))
    original_previous_value: Mapped[str | None] = mapped_column(String(500))
    original_previous_unit: Mapped[str | None] = mapped_column(String(50))
    original_current_value: Mapped[str | None] = mapped_column(String(500))
    original_current_unit: Mapped[str | None] = mapped_column(String(50))
    comparison_value_previous: Mapped[Decimal | None] = mapped_column(Numeric(20, 6))
    comparison_value_current: Mapped[Decimal | None] = mapped_column(Numeric(20, 6))
    comparison_unit: Mapped[str | None] = mapped_column(String(50))
    difference: Mapped[Decimal | None] = mapped_column(Numeric(20, 6))
    change_type: Mapped[str | None] = mapped_column(String(20))
    match_status: Mapped[str] = mapped_column(String(20))
    match_confidence: Mapped[Decimal | None] = mapped_column(Numeric(5, 4))
    unit_status: Mapped[str] = mapped_column(String(20))
    conversion_rule_version: Mapped[str | None] = mapped_column(String(50))
    not_comparable_reason: Mapped[str | None] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True, precision=6), server_default=func.current_timestamp()
    )


class ComparisonCitationModel(Base):
    """항목 한쪽의 원문 근거. (comparison_item_id, side)가 유일하다."""

    __tablename__ = "comparison_citations"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    comparison_item_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("comparison_items.id", name="comparison_citations_item_fk")
    )
    side: Mapped[str] = mapped_column(String(10))
    document_id: Mapped[UUID] = mapped_column(Uuid)
    source_item_id: Mapped[UUID | None] = mapped_column(Uuid)
    page_no: Mapped[int | None] = mapped_column(Integer)
    source_text: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True, precision=6), server_default=func.current_timestamp()
    )
