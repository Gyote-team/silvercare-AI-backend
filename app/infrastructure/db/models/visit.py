"""Spring Flyway가 만든 visits 테이블 매핑. 분석이 읽는 컬럼만 적는다."""

from datetime import date
from uuid import UUID

from sqlalchemy import Date, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from app.infrastructure.db.models.base import Base


class VisitModel(Base):
    """진료 한 건. 행은 Spring이 만들고, 여기서는 일정 날짜 환산의 기준일만 읽는다."""

    __tablename__ = "visits"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    visited_on: Mapped[date] = mapped_column(Date)
