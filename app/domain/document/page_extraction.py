"""VLM이 페이지 한 장에서 추출한 결과 형식. 항목 필드는 extracted_items 컬럼과 같다."""

import re
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

NORMALIZED_BOX_MAX = 1000
# extracted_items.raw_value VARCHAR(500)과 같다.
RAW_VALUE_MAX_LENGTH = 500

# 검사 수치: 정수나 소수(음수 포함)만 숫자로 본다. "<0.1", "6.5 %", "1e3"은 숫자가 아니다.
_PLAIN_NUMBER = re.compile(r"-?\d+(?:\.\d+)?", re.ASCII)
# 천 단위 쉼표가 들어간 수. "1,5"처럼 소수점으로 쓴 쉼표는 여기에 맞지 않아 실패로 센다.
_THOUSANDS_NUMBER = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", re.ASCII)
# 참고범위 구분자: 물결과 하이픈·대시류. 원문 대조 전에 모두 ~로 바꾼다.
_RANGE_SEPARATORS = re.compile(r"[~～∼〜\-‐‑–—−－]")
_WHITESPACE = re.compile(r"\s+")

# 주민등록번호·외국인등록번호: 앞 6자리, 구분자(없을 수도 있음), 뒤 7자리.
# 구분자는 공백과 하이픈·대시류(- ‐ ‑ – — − －)를 합쳐 3글자까지다.
# 개인정보가 남지 않는 쪽으로 넓게 잡아, 같은 모양의 다른 숫자(하이픈 없는 13자리 등)도 가린다.
# 두 줄 이상으로 갈라진 번호나 모델이 잘못 읽은 번호는 잡지 못한다.
_RESIDENT_NUMBER = re.compile(
    r"(?<!\d)(\d{6})([\s\-‐‑–—−－]{0,3})\d{7}(?!\d)"
)
_MASKED_BACK_DIGITS = "*" * 7


def mask_resident_numbers(text: str) -> str:
    """주민등록번호·외국인등록번호의 뒤 7자리를 *로 가린 글을 반환한다."""
    return _RESIDENT_NUMBER.sub(rf"\1\2{_MASKED_BACK_DIGITS}", text)


class DocumentType(StrEnum):
    """문서 종류. documents.document_type의 CHECK 제약 값과 같다."""

    LAB_RESULT = "LAB_RESULT"
    PRESCRIPTION = "PRESCRIPTION"
    DIAGNOSIS = "DIAGNOSIS"
    DISCHARGE_GUIDE = "DISCHARGE_GUIDE"
    UNKNOWN = "UNKNOWN"


class ExtractedItemType(StrEnum):
    """추출 항목 종류. extracted_items.item_type의 CHECK 제약 값과 같다."""

    LAB_VALUE = "LAB_VALUE"
    MEDICATION = "MEDICATION"
    SCHEDULE = "SCHEDULE"
    DIAGNOSIS_TEXT = "DIAGNOSIS_TEXT"
    CAUTION = "CAUTION"
    OTHER = "OTHER"


class _StrictModel(BaseModel):
    """모르는 필드를 거절하고 값을 바꿀 수 없는 모델.

    OpenAI strict 구조화 출력 조건(additionalProperties false)과 맞춘다.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceBox(_StrictModel):
    """원문 위치 사각형. 페이지 PNG의 픽셀 좌표이고 왼쪽 위가 (0, 0)이다."""

    x: int
    y: int
    width: int
    height: int


class NormalizedBox(_StrictModel):
    """VLM이 돌려주는 원문 위치 사각형. 페이지 가로·세로를 각각 0~1000으로 본 좌표다."""

    x: int
    y: int
    width: int
    height: int

    def to_pixel_box(self, width_px: int, height_px: int) -> SourceBox | None:
        """페이지 픽셀 좌표로 바꾼다. 페이지를 벗어나거나 크기가 없으면 None을 반환한다."""
        right = self.x + self.width
        bottom = self.y + self.height
        if min(self.x, self.y) < 0 or min(self.width, self.height) <= 0:
            return None
        if max(right, bottom) > NORMALIZED_BOX_MAX:
            return None
        left_px = self.x * width_px // NORMALIZED_BOX_MAX
        top_px = self.y * height_px // NORMALIZED_BOX_MAX
        return SourceBox(
            x=left_px,
            y=top_px,
            width=max(1, right * width_px // NORMALIZED_BOX_MAX - left_px),
            height=max(1, bottom * height_px // NORMALIZED_BOX_MAX - top_px),
        )


class ExtractedItem(_StrictModel):
    """문서에서 옮겨 적은 항목 하나. 기본값이 없어 null이어도 키는 모두 있어야 한다.

    글자 필드는 주민등록번호 뒷자리를 가린 값만 담는다.
    """

    item_type: ExtractedItemType
    normalized_name: str | None = Field(max_length=200)
    raw_value: str | None = Field(max_length=RAW_VALUE_MAX_LENGTH)
    normalized_value: str | None = Field(max_length=500)
    unit: str | None = Field(max_length=50)
    reference_range: str | None = Field(max_length=100)
    confidence: float | None = Field(ge=0, le=1)
    source_text: str
    source_box: SourceBox | None

    @field_validator(
        "normalized_name",
        "raw_value",
        "normalized_value",
        "unit",
        "reference_range",
        "source_text",
    )
    @classmethod
    def _mask_text(cls, value: str | None) -> str | None:
        return None if value is None else mask_resident_numbers(value)

    @field_validator("source_text")
    @classmethod
    def _require_source_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("source_text가 비어 있습니다")
        return value


def normalize_item(item: ExtractedItem, raw_text: str) -> tuple[ExtractedItem, list[str]]:
    """항목 유형별로 값을 정리하고, 정리하지 못한 이유 코드를 함께 반환한다.

    raw_text는 그 항목이 나온 페이지의 원문이다. 받은 값은 이미 검증과 마스킹을 거친 값이라
    model_copy로 바꾼 필드도 그 안에서만 고른다.
    """
    if item.item_type is ExtractedItemType.LAB_VALUE:
        return _normalize_lab_value(item, raw_text)
    if item.item_type is ExtractedItemType.MEDICATION:
        return _normalize_medication(item)
    return item, []


def _normalize_lab_value(item: ExtractedItem, raw_text: str) -> tuple[ExtractedItem, list[str]]:
    issues: list[str] = []
    # 노션 FC-08-02: normalizedValue는 숫자나 null이다. 숫자가 아닌 글자는 넣지 않는다.
    number = next(
        (
            parsed
            for candidate in (item.normalized_value, item.raw_value)
            if (parsed := _parse_number(candidate)) is not None
        ),
        None,
    )
    if number is None:
        issues.append("LAB_VALUE_NOT_NUMERIC")
    reference_range = item.reference_range
    if reference_range is not None and not _range_in_source(
        reference_range, raw_text, item.source_text
    ):
        # 원문에 없는 참고범위는 모델이 지어낸 것일 수 있어 비운다. 값은 그대로 저장한다.
        reference_range = None
        issues.append("REFERENCE_RANGE_NOT_IN_SOURCE")
    updated = item.model_copy(
        update={"normalized_value": number, "reference_range": reference_range}
    )
    return updated, issues


def _parse_number(value: str | None) -> str | None:
    if value is None:
        return None
    text = _WHITESPACE.sub("", value)
    if _THOUSANDS_NUMBER.fullmatch(text):
        text = text.replace(",", "")
    return text if _PLAIN_NUMBER.fullmatch(text) else None


def _range_in_source(reference_range: str, raw_text: str, source_text: str) -> bool:
    """구분자와 공백을 통일한 뒤 참고범위가 페이지 원문이나 근거 원문 안에 있는지 본다.

    "12.0-16.0"과 "12.0 ~ 16.0"을 같은 범위로 본다. 음수의 - 도 ~로 바뀌지만 양쪽에 같은
    규칙을 쓰므로 대조 결과는 같다.
    """
    target = _canonical_range(reference_range)
    if not target:
        return False
    return target in _canonical_range(raw_text) or target in _canonical_range(source_text)


def _canonical_range(text: str) -> str:
    return _WHITESPACE.sub("", _RANGE_SEPARATORS.sub("~", text))


def _normalize_medication(item: ExtractedItem) -> tuple[ExtractedItem, list[str]]:
    # 용법 유무는 모델이 normalized_value를 비워 보냈는지로만 판단한다. 글자 모양은 보지 않는다.
    if item.normalized_value is not None and item.normalized_value.strip():
        return item, []
    raw_value = item.raw_value
    if raw_value is None and len(item.source_text) <= RAW_VALUE_MAX_LENGTH:
        # 원문이 raw_value 칸보다 길면 자르지 않고 비워 둔다.
        raw_value = item.source_text
    updated = item.model_copy(update={"normalized_value": None, "raw_value": raw_value})
    return updated, ["MEDICATION_DOSAGE_MISSING"]


class PageExtraction(_StrictModel):
    """페이지 한 장의 추출 결과. 옮길 항목이 없으면 items는 빈 목록이다.

    raw_text는 페이지 전체 원문이고, 주민등록번호 뒷자리를 가린 값만 담는다.
    글자가 없는 페이지는 raw_text가 빈 문자열이고 items도 비어 있다.
    """

    document_type: DocumentType
    raw_text: str
    items: list[ExtractedItem]

    @property
    def has_text(self) -> bool:
        """원문에 공백 말고 글자가 있는지 반환한다."""
        return bool(self.raw_text.strip())

    @field_validator("raw_text")
    @classmethod
    def _mask_raw_text(cls, value: str) -> str:
        return mask_resident_numbers(value)

    @model_validator(mode="after")
    def _require_text_for_items(self) -> Self:
        if self.items and not self.has_text:
            raise ValueError("raw_text가 비어 있는데 items가 있습니다")
        return self
