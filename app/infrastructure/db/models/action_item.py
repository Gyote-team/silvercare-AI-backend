"""Spring Flyway가 만든 action_items 테이블 매핑. 후보를 만들고 취소할 때 쓰는 컬럼만 적는다."""

from datetime import datetime
from decimal import Decimal
from uuid import UUID

from sqlalchemy import ForeignKey, Numeric, String, Text, Uuid
from sqlalchemy.dialects.postgresql import TIMESTAMP
from sqlalchemy.orm import Mapped, mapped_column

from app.infrastructure.db.models.base import Base


class ActionItemModel(Base):
    """할 일 후보 하나. V2와 V202611271000을 따른다. 승인·거절은 Spring이 기록한다."""

    __tablename__ = "action_items"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    visit_id: Mapped[UUID] = mapped_column(Uuid)
    document_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("documents.id", name="action_items_document_fk")
    )
    type: Mapped[str] = mapped_column(String(20))
    title: Mapped[str] = mapped_column(String(200))
    description: Mapped[str | None] = mapped_column(Text)
    due_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True, precision=6))
    approval_status: Mapped[str] = mapped_column(String(20))
    cancel_reason: Mapped[str | None] = mapped_column(String(100))
    source_item_id: Mapped[UUID | None] = mapped_column(
        Uuid, ForeignKey("extracted_items.id", ondelete="SET NULL")
    )
    confidence: Mapped[Decimal | None] = mapped_column(Numeric(5, 4))
