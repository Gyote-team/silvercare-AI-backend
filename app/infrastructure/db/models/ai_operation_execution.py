"""Spring Flyway가 만든 ai_operation_executions 테이블 매핑.

재시도는 같은 request_id에 execution_no를 올려 새 행으로 남긴다. 이전 실행 행은
갱신하지 않으므로 이력이 그대로 보존된다.
"""

from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import Boolean, Integer, String, Uuid, func
from sqlalchemy.dialects.postgresql import JSONB, TIMESTAMP
from sqlalchemy.orm import Mapped, mapped_column

from app.infrastructure.db.models.base import Base


class AiOperationExecutionModel(Base):
    """AI 작업 실행 한 번. (request_id, execution_no)가 유일하다."""

    __tablename__ = "ai_operation_executions"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    request_id: Mapped[str] = mapped_column(String(100))
    execution_no: Mapped[int] = mapped_column(Integer)
    patient_id: Mapped[UUID] = mapped_column(Uuid)
    requested_by_user_id: Mapped[UUID] = mapped_column(Uuid)
    operation_type: Mapped[str] = mapped_column(String(30))
    target_id: Mapped[UUID | None] = mapped_column(Uuid)
    job_status: Mapped[str] = mapped_column(String(20))
    result_status: Mapped[str | None] = mapped_column(String(20))
    current_step: Mapped[str | None] = mapped_column(String(50))
    progress: Mapped[int | None] = mapped_column(Integer)
    failed_step: Mapped[str | None] = mapped_column(String(100))
    error_code: Mapped[str | None] = mapped_column(String(100))
    retryable: Mapped[bool] = mapped_column(Boolean)
    # 보유하지 않은 자료를 보유한 것처럼 적지 않는다. 없으면 SQL NULL로 둔다.
    missing_evidence_types: Mapped[list[Any] | None] = mapped_column(JSONB(none_as_null=True))
    available_actions: Mapped[list[Any] | None] = mapped_column(JSONB(none_as_null=True))
    retry_reason: Mapped[str | None] = mapped_column(String(100))
    idempotency_key: Mapped[str | None] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True, precision=6), server_default=func.current_timestamp()
    )
    updated_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True, precision=6), server_default=func.current_timestamp()
    )
    completed_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True, precision=6))
    version: Mapped[int] = mapped_column(Integer)
