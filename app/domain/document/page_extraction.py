"""VLM이 페이지 한 장에서 추출한 결과 형식. 항목 필드는 extracted_items 컬럼과 같다."""

import calendar
import re
import unicodedata
from datetime import date, timedelta
from decimal import Decimal
from enum import StrEnum
from typing import NamedTuple, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

NORMALIZED_BOX_MAX = 1000
# extracted_items.raw_value VARCHAR(500)과 같다.
RAW_VALUE_MAX_LENGTH = 500

# 검사 수치: 정수나 소수(음수 포함)만 숫자로 본다. "<0.1", "6.5 %", "1e3"은 숫자가 아니다.
_PLAIN_NUMBER = re.compile(r"-?\d+(?:\.\d+)?", re.ASCII)
# 천 단위 쉼표가 들어간 수. "1,5"처럼 소수점으로 쓴 쉼표는 여기에 맞지 않아 실패로 센다.
_THOUSANDS_NUMBER = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", re.ASCII)
_WHITESPACE = re.compile(r"\s+")
# 검사값 원문의 부등호·범위 표현. NFKC로 전각(＜ ＞)을 반각으로 바꾼 뒤 찾는다.
_INEQUALITY = re.compile(r"[<>≤≥≦≧⩽⩾]|미만|이하|이상|초과")
# 참고범위를 읽는 토큰. _nfkc를 거친 글에 쓴다. 공백(줄바꿈 제외)은 어느 것에도 맞지 않아 건너뛴다.
# - word: 단위나 이름(mg/dL, HbA1c, mL/min/1.73m2, 10^3/uL). 안에 든 숫자는 범위의 수가 아니다.
# - number: 숫자와 . , : 가운뎃점·따옴표·분수선이 이어진 덩어리. 통째로 읽어 다른 수의 일부만
#   맞는 일이 없게 한다("12·5-16"의 5, "2½"의 2).
# - dash: 하이픈·대시류와, 부호로 잘못 옮길 수 있는 비슷한 글자(소프트 하이픈, 괘선, ー, ㅡ).
# - other: 줄바꿈, 한글, 괄호 등. 앞뒤 토큰을 잇지 않게 끊는다.
_RANGE_TOKEN = re.compile(
    r"(?P<word>(?:\d+\^|[A-Za-zμ%/×*^_])[A-Za-z0-9μ%/×*^_.]*)"
    r"|(?P<number>[.,]?\d+(?:[.,:·∙⋅・'’⁄]\d+)*)"
    r"|(?P<tilde>[~∼〜])"
    r"|(?P<dash>[\-­‐-―−─━ーᅳㅡ])"
    r"|(?P<prefix><=|>=|=<|=>|[<>≤≥≦≧⩽⩾])"
    r"|(?P<suffix>미만|이하|이상|초과)"
    r"|(?P<other>\n|\S)",
    re.ASCII,
)
_OPERATORS = {
    "<": "<",
    "미만": "<",
    ">": ">",
    "초과": ">",
    "≤": "≤",
    "≦": "≤",
    "⩽": "≤",
    "<=": "≤",
    "=<": "≤",
    "이하": "≤",
    "≥": "≥",
    "≧": "≥",
    "⩾": "≥",
    ">=": "≥",
    "=>": "≥",
    "이상": "≥",
}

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
    """모델이 준 값이나 근거 원문(source_text)에 값의 부등호·미만·이상 같은 표현이 있는지 본다.

    페이지 원문 전체는 다른 항목의 표현까지 걸리므로 보지 않는다. 근거 원문에서는 그 항목의
    참고범위를 범위마다 한 번만 지운다. "eGFR 85 mL/min ≥60"의 "≥60"은 값이 아니라 참고범위다.
    값의 수가 참고범위 부등호의 수와 같으면("CRP <0.1"에 값 0.1, 참고범위 <0.1) 부등호가 값의
    것인지 구분할 수 없어 부등호가 있는 것으로 본다.
    참고범위를 원문과 다르게 적었으면 지워지지 않아 숫자로 두지 않는다(안전한 쪽).
    """
    values = [value for value in (item.normalized_value, item.raw_value) if value is not None]
    if any(_INEQUALITY.search(_nfkc(value)) for value in values):
        return True
    reference = _parse_ranges(item.reference_range or "")
    numbers = {Decimal(parsed) for value in values if (parsed := _parse_number(value)) is not None}
    if any(r.operator != "~" and r.numbers[0] in numbers for r in reference.ranges):
        return True
    source = _parse_ranges(item.source_text)
    text = source.text
    if reference.complete:
        found = list(source.ranges)
        for wanted in reference.ranges:
            match = next((r for r in found if r.key == wanted.key), None)
            if match is not None:
                found.remove(match)
                # 다른 범위의 위치가 밀리지 않게 같은 길이의 공백으로 지운다.
                blank = " " * (match.end - match.start)
                text = text[: match.start] + blank + text[match.end :]
    return bool(_INEQUALITY.search(text))


def _parse_number(value: str | None) -> str | None:
    if value is None:
        return None
    text = _WHITESPACE.sub("", value)
    if _THOUSANDS_NUMBER.fullmatch(text):
        text = text.replace(",", "")
    return text if _PLAIN_NUMBER.fullmatch(text) else None


def _range_in_source(reference_range: str, raw_text: str, source_text: str) -> bool:
    """참고범위에 적힌 범위가 모두 페이지 원문이나 근거 원문에 있는지 숫자로 비교한다.

    "12-16"과 "12.0 ~ 16.0", "≥60"과 "60 이상"은 같은 범위다. 범위로 읽히지 않은 수가 남으면
    원문에서 확인하지 못한 수가 있는 것이라 불일치다.
    """
    reference = _parse_ranges(reference_range)
    if not reference.complete:
        return False
    sources = [_parse_ranges(raw_text), _parse_ranges(source_text)]
    if not reference.ranges:
        # 수와 부등호가 없는 정성검사 참고범위("음성")는 낱말 단위로 대조한다.
        target = " ".join(reference.text.split())
        if not any(char.isalpha() for char in target):
            return False
        pattern = re.compile(rf"(?<!\w){re.escape(target)}(?!\w)")
        return any(pattern.search(" ".join(source.text.split())) for source in sources)
    keys = {r.key for source in sources for r in source.ranges}
    return all(r.key in keys for r in reference.ranges)


def _nfkc(text: str) -> str:
    """전각을 반각으로 바꾸고 폭 없는 글자를 지운다. 소프트 하이픈은 부호일 수 있어 남긴다."""
    return "".join(
        char
        for char in unicodedata.normalize("NFKC", text)
        if char == "­" or unicodedata.category(char) != "Cf"
    )


class _Range(NamedTuple):
    """글에서 읽은 범위 하나. operator가 ~면 numbers는 (하한, 상한), 아니면 수 하나다."""

    operator: str
    numbers: tuple[Decimal, ...]
    start: int
    end: int

    @property
    def key(self) -> tuple[str, tuple[Decimal, ...]]:
        return self.operator, self.numbers


class _ParsedRanges(NamedTuple):
    """text는 NFKC를 거친 글이고 범위의 위치는 text 기준이다.

    complete는 모든 수와 부등호가 범위로 읽혔는지를 뜻한다. 수도 부등호도 없으면 True다.
    """

    text: str
    ranges: list[_Range]
    complete: bool


class _Token(NamedTuple):
    kind: str  # word, number, separator, prefix, suffix, other
    text: str
    number: Decimal | None  # number인데 None이면 수로 읽지 못한 덩어리("12.0.5", "1:40")다.
    start: int
    end: int


def _range_tokens(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    sign_start: int | None = None
    for match in _RANGE_TOKEN.finditer(text):
        kind, value, start = str(match.lastgroup), match.group(), match.start()
        number = None
        if kind == "number":
            if (parsed := _parse_number(value)) is not None:
                number = Decimal(parsed)
            if sign_start is not None:
                start = sign_start
                number = None if number is None else -number
        elif sign_start is not None:
            # 부호 뒤에 수가 없으면 부호가 아니다. 앞뒤를 잇지 않게 끊는다.
            tokens.append(_Token("other", text[sign_start], None, sign_start, sign_start + 1))
        sign_start = None
        if kind == "tilde":
            kind = "separator"
        elif kind == "dash":
            if _is_minus_sign(text, start):
                sign_start = start
                continue
            kind = "separator"
        tokens.append(_Token(kind, value, number, start, match.end()))
    return tokens


def _is_minus_sign(text: str, index: int) -> bool:
    """하이픈이 맨 앞이나 숫자가 아닌 글자 뒤에 있으면 음수 부호, 숫자 뒤에 있으면 구분자다.

    숫자 뒤라도 "0.5 -2.0"처럼 앞은 띄고 뒤의 수에 붙어 있으면 음수 부호로 본다.
    """
    line = text[text.rfind("\n", 0, index) + 1 : index]
    before = line.rstrip()
    if not before or before[-1] not in "0123456789":
        return True
    return before != line and text[index + 1 : index + 2] in tuple("0123456789")


def _parse_ranges(text: str) -> _ParsedRanges:
    """글에서 양쪽 범위(수 구분자 수)와 한쪽 범위(부등호 수, 수 [단위] 이상)를 모두 읽는다.

    구분자가 더 이어지는 "2026-11-03"이나 부등호가 섞인 "0~<0.5"는 범위로 읽지 않는다.
    """
    text = _nfkc(text)
    tokens = _range_tokens(text)

    def kind(index: int) -> str:
        return tokens[index].kind if 0 <= index < len(tokens) else ""

    def skip_words(index: int) -> int:
        while kind(index) == "word":
            index += 1
        return index

    ranges: list[_Range] = []
    used: set[int] = set()

    def add(operator: str, numbers: list[int], first: int, last: int) -> None:
        values = [n for i in numbers if (n := tokens[i].number) is not None]
        if len(values) == len(numbers):
            ranges.append(_Range(operator, tuple(values), tokens[first].start, tokens[last].end))
            used.update(numbers, (first, last))

    for i, token in enumerate(tokens):
        if token.kind == "prefix" and kind(i + 1) == "number":
            blocked_after = kind(skip_words(i + 2)) in ("separator", "suffix")
            if kind(i - 1) not in ("prefix", "separator") and not blocked_after:
                add(_OPERATORS[token.text], [i + 1], i, i + 1)
        elif token.kind == "number" and kind(i - 1) != "prefix":
            after = skip_words(i + 1)
            follows_separator = kind(i - 1) == "separator"
            if kind(after) == "separator" and kind(after + 1) == "number":
                blocked_after = kind(skip_words(after + 2)) in ("separator", "suffix")
                if not follows_separator and not blocked_after:
                    add("~", [i, after + 1], i, after + 1)
            elif kind(after) == "suffix":
                # "60 이상 ~ 90 미만"의 ~는 두 한쪽 범위를 잇는 것이라 막지 않는다.
                if not follows_separator or kind(i - 2) == "suffix":
                    add(_OPERATORS[tokens[after].text], [i], i, after)
    complete = all(
        i in used or token.kind not in ("number", "prefix", "suffix")
        for i, token in enumerate(tokens)
    )
    return _ParsedRanges(text, ranges, complete)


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
