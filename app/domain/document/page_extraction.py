"""VLM이 페이지 한 장에서 추출한 결과 형식. 항목 필드는 extracted_items 컬럼과 같다."""

import calendar
import re
import unicodedata
from datetime import date, timedelta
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
_NUMBER_CHAR = re.compile(r"[\d.]", re.ASCII)
# 검사값 원문의 부등호·범위 표현. NFKC로 전각(＜ ＞)을 반각으로 바꾼 뒤 찾는다.
_INEQUALITY = re.compile(r"[<>≤≥]|미만|이하|이상|초과")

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
    # 원문이 "<0.1"처럼 범위를 말하면 모델이 "0.1"로 정리했어도 정확한 수가 아니어서 비운다.
    number = None
    if not _has_inequality(item):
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


def _has_inequality(item: ExtractedItem) -> bool:
    """raw_value나 근거 원문(source_text)에 부등호·미만·이상 같은 표현이 있는지 본다.

    페이지 원문 전체는 다른 항목의 표현까지 걸리므로 보지 않는다. 근거 원문에서는 그 항목의
    참고범위 글자를 먼저 지운다. "eGFR 85 mL/min ≥60"의 "≥60"은 값이 아니라 참고범위다.
    참고범위를 원문과 다르게 적었으면 지워지지 않아 숫자로 두지 않는다(안전한 쪽).
    """
    if item.raw_value is not None and _INEQUALITY.search(
        unicodedata.normalize("NFKC", item.raw_value)
    ):
        return True
    source = _canonical_range(item.source_text)
    if item.reference_range is not None and (reference := _canonical_range(item.reference_range)):
        source = source.replace(reference, " ")
    return bool(_INEQUALITY.search(source))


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
    규칙을 쓰므로 대조 결과는 같다. 다른 수의 일부로만 맞으면 불일치다. "2.0-16.0"은
    "12.0-16.0" 안에 있어도 앞이 숫자라 맞지 않는다.
    """
    target = _canonical_range(reference_range)
    if not target:
        return False
    # 앞뒤가 숫자이거나, 숫자에 붙은 소수점("12.0"의 ".0")이면 같은 수의 일부다.
    # 문장 끝 마침표("12.0-16.0.")는 뒤에 숫자가 없어 경계로 본다. 범위가 "<200"처럼 숫자가
    # 아닌 글자로 시작하거나 끝나면 그쪽은 수가 이어질 수 없어 보지 않는다("180 <200").
    before = r"(?<!\d)(?<!\d\.)" if _NUMBER_CHAR.match(target[0]) else ""
    after = r"(?!\d)(?!\.\d)" if _NUMBER_CHAR.match(target[-1]) else ""
    pattern = re.compile(before + re.escape(target) + after)
    return any(pattern.search(_canonical_range(text)) for text in (raw_text, source_text))


def _canonical_range(text: str) -> str:
    """전각 숫자·기호("１２．０～１６．０")를 반각으로, 구분자를 ~로 맞추고 공백을 지운다.

    숫자와 숫자 사이 공백만 한 칸으로 남긴다. 지우면 "13.5 12.0 ~ 16.0"이 "13.512.0~16.0"으로
    붙어 숫자 경계를 볼 수 없다.
    """
    text = _RANGE_SEPARATORS.sub("~", unicodedata.normalize("NFKC", text))
    return _WHITESPACE.sub(_keep_gap_between_numbers, text)


def _keep_gap_between_numbers(gap: re.Match[str]) -> str:
    before = gap.string[gap.start() - 1 : gap.start()]
    after = gap.string[gap.end() : gap.end() + 1]
    return " " if _NUMBER_CHAR.fullmatch(before) and _NUMBER_CHAR.fullmatch(after) else ""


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


def normalize_schedule(
    item: ExtractedItem, base_date: date | None
) -> tuple[ExtractedItem, list[str]]:
    """일정 항목의 raw_value를 YYYY-MM-DD로 환산해 normalized_value에 넣는다.

    base_date는 진료일(visits.visited_on)이다. DATE라 시간대 변환이 없다. 나중에 "오늘"을
    기준일로 쓰게 되면 Asia/Seoul 날짜로 구해야 한다.
    모델이 채운 normalized_value는 연도를 추측했을 수 있어 쓰지 않고 raw_value에서 다시 구한다.
    raw_value가 비어 있으면 근거 원문(source_text)에서 구한다.
    시간은 버리고 raw_value에만 남는다. SCHEDULE이 아닌 항목은 그대로 반환한다.
    """
    if item.item_type is not ExtractedItemType.SCHEDULE:
        return item, []
    text = item.raw_value if item.raw_value and item.raw_value.strip() else item.source_text
    resolved, issues = _resolve_schedule_date(text, base_date)
    return item.model_copy(update={"normalized_value": resolved}), issues


_SCHEDULE_UNRESOLVED = "SCHEDULE_DATE_UNRESOLVED"
# 날짜는 앞뒤가 다른 숫자에 붙어 있지 않을 때만 받는다. 날짜 범위는 두 개로 세어 실패다.
_FULL_DATE = re.compile(
    r"(?<!\d)(\d{4})\s*"
    r"(?:[./\-]\s*(\d{1,2})\s*[./\-]\s*(\d{1,2})|년\s*(\d{1,2})\s*월\s*(\d{1,2})\s*일)"
    r"(?!\d)",
    re.ASCII,
)
_MONTH_DAY = re.compile(r"(?<!\d)(\d{1,2})\s*월\s*(\d{1,2})\s*일", re.ASCII)
# 상대 날짜 바로 뒤에 더 구체적인 때를 말하는 말이 오면 받지 않는다. "다음 달 말", "다음 주말",
# "3주 후 월요일", "다음 달 5일"을 기준일 + 1개월·7일·21일로 바꾸면 틀린 날짜가 된다.
# "초"를 막으므로 "2주 후 초진"처럼 이어진 낱말도 실패로 센다(틀린 날짜보다 실패가 낫다).
_NO_FINER_TIME = r"(?!\s*(?:\d|말|초|중순|상순|하순|주말|평일|[월화수목금토일]요일))"
# 주일을 주보다 먼저 둬야 "1주일 후"가 주일로 읽힌다. N은 1 이상이다.
# 앞에 숫자·소수점·범위 기호가 붙으면 받지 않는다. "2~3주 후", "2.5주 후"를 3주·5주로 읽지 않는다.
_RELATIVE = re.compile(
    rf"(?<![\d.~∼〜\-–—])([1-9]\d*)\s*(주일|일|주|개월)\s*(?:후|뒤){_NO_FINER_TIME}", re.ASCII
)
# 숫자나 단위(주·일·개월) 뒤, 숫자 앞에 있는 범위 기호와 그 앞뒤 공백. "2주 ~ 3주 후"도 범위다.
# 앞이 숫자·단위가 아니면 글머리표로 보고 건드리지 않는다("외래 - 2주 후").
_NUMBER_RANGE_GAP = re.compile(r"(?<=[\d주일월])\s*([~∼〜\-–—])\s*(?=\d)")
# "다다음 주"는 받지 않는다.
_NEXT = re.compile(rf"(?<!다)다음\s*(주|달){_NO_FINER_TIME}")


def _resolve_schedule_date(text: str, base_date: date | None) -> tuple[str | None, list[str]]:
    """지원하는 표현이 정확히 하나일 때만 날짜로 바꾼다. 아니면 (None, [실패 코드])다."""
    full_dates = list(_FULL_DATE.finditer(text))
    # 연월일 날짜 안의 "11월 3일"을 월일 날짜로 다시 세지 않게 지운 뒤 나머지를 찾는다.
    # 범위 기호 앞뒤 공백도 지워 "2 ~ 3주 후"를 "2~3주 후"로 만든다. _RELATIVE가 범위로 보고 막는다.
    rest = _NUMBER_RANGE_GAP.sub(r"\1", _FULL_DATE.sub(" ", text))
    month_days = list(_MONTH_DAY.finditer(rest))
    relatives = list(_RELATIVE.finditer(rest))
    nexts = list(_NEXT.finditer(rest))
    if len(full_dates) + len(month_days) + len(relatives) + len(nexts) != 1:
        return None, [_SCHEDULE_UNRESOLVED]
    try:
        if full_dates:
            year, *parts = (int(part) for part in full_dates[0].groups() if part is not None)
            return date(year, *parts).isoformat(), []
        if base_date is None:
            return None, [_SCHEDULE_UNRESOLVED]
        if month_days:
            month, day = (int(part) for part in month_days[0].groups())
            # 일정은 앞으로의 일이므로 기준일보다 이른 월일은 다음 해로 본다.
            year = base_date.year + ((month, day) < (base_date.month, base_date.day))
            return date(year, month, day).isoformat(), ["SCHEDULE_YEAR_INFERRED"]
        if relatives:
            count, unit = int(relatives[0].group(1)), relatives[0].group(2)
            return _shift(base_date, count, unit).isoformat(), []
        unit = "주" if nexts[0].group(1) == "주" else "개월"
        return _shift(base_date, 1, unit).isoformat(), []
    except (ValueError, OverflowError):
        # 없는 날짜(2월 30일, 그해에 없는 2월 29일)나 날짜 범위를 넘는 경우다.
        return None, [_SCHEDULE_UNRESOLVED]


def _shift(base_date: date, count: int, unit: str) -> date:
    if unit == "일":
        return base_date + timedelta(days=count)
    if unit in ("주", "주일"):
        return base_date + timedelta(weeks=count)
    # 개월: 그 달에 같은 날이 없으면 말일로 맞춘다(1월 31일 + 1개월 → 2월 28일 또는 29일).
    months = base_date.month - 1 + count
    year, month = base_date.year + months // 12, months % 12 + 1
    return date(year, month, min(base_date.day, calendar.monthrange(year, month)[1]))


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
