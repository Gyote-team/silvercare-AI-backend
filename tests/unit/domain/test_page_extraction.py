"""페이지 추출 결과 형식 단위 테스트. 값은 모두 합성 데이터다."""

from datetime import date
from time import perf_counter
from typing import Any

import pytest
from pydantic import ValidationError

from app.domain.document.page_extraction import (
    DocumentType,
    ExtractedItem,
    ExtractedItemType,
    NormalizedBox,
    PageExtraction,
    SourceBox,
    mask_resident_numbers,
    normalize_item,
    normalize_schedule,
)

RAW_TEXT = "혈색소 13.5 g/dL\n다음 진료 2026-11-03"


def make_item(**overrides: Any) -> dict[str, Any]:
    """합성 검사값 항목 하나를 dict로 만든다. 넘긴 값으로 필드를 바꾼다."""
    item: dict[str, Any] = {
        "item_type": "LAB_VALUE",
        "normalized_name": "혈색소",
        "raw_value": "13.5",
        "normalized_value": "13.5",
        "unit": "g/dL",
        "reference_range": "12.0-16.0",
        "confidence": 0.9,
        "source_text": "혈색소 13.5 g/dL",
        "source_box": {"x": 10, "y": 20, "width": 300, "height": 40},
    }
    return {**item, **overrides}


def make_page(**overrides: Any) -> dict[str, Any]:
    """합성 항목 하나가 든 페이지 결과를 dict로 만든다. 넘긴 값으로 필드를 바꾼다."""
    page: dict[str, Any] = {
        "document_type": "LAB_RESULT",
        "raw_text": RAW_TEXT,
        "items": [make_item()],
    }
    return {**page, **overrides}


def test_parses_valid_page() -> None:
    """올바른 결과는 Enum과 중첩 모델로 읽히고 원문을 그대로 담는다."""
    page = PageExtraction.model_validate(make_page())

    assert page.document_type is DocumentType.LAB_RESULT
    assert page.raw_text == RAW_TEXT
    assert page.has_text is True
    assert page.items[0].item_type is ExtractedItemType.LAB_VALUE
    assert page.items[0].source_box == SourceBox(x=10, y=20, width=300, height=40)


def test_empty_items_is_allowed() -> None:
    """옮길 항목이 없는 페이지는 빈 목록으로 받는다."""
    page = PageExtraction.model_validate(make_page(document_type="UNKNOWN", items=[]))

    assert page.items == []


def test_optional_values_accept_null() -> None:
    """source_text와 item_type 말고는 모두 null이어도 된다."""
    item = ExtractedItem.model_validate(
        make_item(
            normalized_name=None,
            raw_value=None,
            normalized_value=None,
            unit=None,
            reference_range=None,
            confidence=None,
            source_box=None,
        )
    )

    assert item.source_box is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"source_text": ""},
        {"source_text": "   "},
        {"item_type": "SURGERY"},
        {"confidence": 1.1},
        {"confidence": -0.1},
        {"normalized_name": "가" * 201},
        {"raw_value": "가" * 501},
        {"normalized_value": "가" * 501},
        {"unit": "가" * 51},
        {"reference_range": "가" * 101},
        {"medical_advice": "모르는 필드"},
    ],
)
def test_invalid_item_is_rejected(overrides: dict[str, Any]) -> None:
    """빈 근거, 모르는 종류, 범위·길이 초과, 모르는 필드는 거절한다."""
    with pytest.raises(ValidationError):
        ExtractedItem.model_validate(make_item(**overrides))


@pytest.mark.parametrize("missing_key", ["source_text", "item_type", "unit", "source_box"])
def test_missing_key_is_rejected(missing_key: str) -> None:
    """null을 허용하는 필드도 키 자체가 없으면 거절한다."""
    item = make_item()
    del item[missing_key]

    with pytest.raises(ValidationError):
        ExtractedItem.model_validate(item)


def test_unknown_document_type_is_rejected() -> None:
    """documents.document_type에 없는 문서 종류는 거절한다."""
    with pytest.raises(ValidationError):
        PageExtraction.model_validate(make_page(document_type="RECEIPT", items=[]))


def test_missing_raw_text_is_rejected() -> None:
    """raw_text 키가 없으면 거절한다."""
    page = make_page()
    del page["raw_text"]

    with pytest.raises(ValidationError):
        PageExtraction.model_validate(page)


@pytest.mark.parametrize("raw_text", ["", "   ", "\n"])
def test_blank_raw_text_with_items_is_rejected(raw_text: str) -> None:
    """원문이 비었는데 항목이 있으면 앞뒤가 맞지 않으므로 거절한다."""
    with pytest.raises(ValidationError):
        PageExtraction.model_validate(make_page(raw_text=raw_text))


@pytest.mark.parametrize("raw_text", ["", "   ", "\n"])
def test_blank_page_without_items_is_allowed(raw_text: str) -> None:
    """원문도 항목도 없는 빈 페이지는 받고, 글자가 없다고 알려 준다."""
    page = PageExtraction.model_validate(make_page(raw_text=raw_text, items=[]))

    assert page.has_text is False


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("주민등록번호 500101-1234567", "주민등록번호 500101-*******"),
        ("500101 - 1234567", "500101 - *******"),
        ("500101–1234567", "500101–*******"),
        ("500101‐1234567", "500101‐*******"),
        ("500101‑1234567", "500101‑*******"),
        ("500101—1234567", "500101—*******"),
        ("500101−1234567", "500101−*******"),
        ("500101－1234567", "500101－*******"),
        ("5001011234567", "500101*******"),
        (
            "환자 500101-1234567\n보호자 550202-2345678",
            "환자 500101-*******\n보호자 550202-*******",
        ),
    ],
)
def test_resident_number_back_digits_are_masked(text: str, expected: str) -> None:
    """주민등록번호·외국인등록번호는 구분자가 공백이든 어떤 하이픈·대시든 뒤 7자리를 가린다."""
    assert mask_resident_numbers(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "500101-1******",
        "500101-*******",
        "12345678901234",
        "010-1234-5678",
        "등록번호 12345678",
        "홍길동 2026-11-03 혈색소 13.5 g/dL",
        "500101~1234567",
        "500101.1234567",
        "500101 -- 1234567",
    ],
)
def test_other_text_is_not_masked(text: str) -> None:
    """이미 가려진 번호, 더 긴 숫자, 전화번호, 이름, 날짜, 검사값은 그대로 둔다.

    하이픈·대시가 아닌 구분자와 3글자를 넘는 구분자도 그대로 둔다.
    """
    assert mask_resident_numbers(text) == text


@pytest.mark.parametrize(
    "field",
    ["normalized_name", "raw_value", "normalized_value", "unit", "reference_range", "source_text"],
)
def test_item_text_fields_hold_masked_resident_number(field: str) -> None:
    """항목의 글자 필드는 모두 주민등록번호 뒷자리를 가린 값만 담는다."""
    item = ExtractedItem.model_validate(make_item(**{field: "500101-1234567"}))

    assert getattr(item, field) == "500101-*******"


def test_page_holds_masked_raw_text() -> None:
    """페이지 결과는 주민등록번호 뒷자리를 가린 원문만 담고, 이름은 그대로 둔다."""
    page = PageExtraction.model_validate(make_page(raw_text="홍길동 500101-1234567"))

    assert page.raw_text == "홍길동 500101-*******"


def test_json_schema_meets_strict_output_rules() -> None:
    """모든 객체가 전 필드 required, additionalProperties false다(OpenAI strict 조건)."""
    schema = PageExtraction.model_json_schema()
    objects = [schema, *schema["$defs"].values()]
    objects = [node for node in objects if node.get("type") == "object"]

    assert len(objects) == 3
    for node in objects:
        assert node["additionalProperties"] is False
        assert node["required"] == list(node["properties"])


def test_normalized_box_converts_to_pixels() -> None:
    """0~1000 좌표를 페이지 크기에 맞춰 픽셀로 바꾼다."""
    box = NormalizedBox(x=100, y=200, width=500, height=100)

    assert box.to_pixel_box(1240, 1754) == SourceBox(x=124, y=350, width=620, height=176)


@pytest.mark.parametrize(
    ("x", "y", "width", "height"),
    [(-1, 0, 10, 10), (0, 0, 0, 10), (0, 0, 10, -5), (900, 0, 200, 10), (0, 990, 10, 20)],
)
def test_box_outside_page_becomes_none(x: int, y: int, width: int, height: int) -> None:
    """음수 좌표, 크기 0 이하, 0~1000을 넘는 사각형은 None이다."""
    box = NormalizedBox(x=x, y=y, width=width, height=height)

    assert box.to_pixel_box(1240, 1754) is None


# 정규화 테스트용 페이지 원문. 기본 항목의 참고범위(12.0-16.0)가 그대로 적혀 있다.
LAB_RAW_TEXT = "혈색소 13.5 g/dL 12.0-16.0\n백혈구 1,234 /uL 4.0–10.0\n기준 -2.0-2.0"


def normalize(raw_text: str = LAB_RAW_TEXT, **overrides: Any) -> tuple[ExtractedItem, list[str]]:
    """합성 항목을 만들어 정규화한다."""
    return normalize_item(ExtractedItem.model_validate(make_item(**overrides)), raw_text)


@pytest.mark.parametrize(
    ("normalized_value", "raw_value", "expected"),
    [
        ("13.5", "13.5", "13.5"),
        (" 13.5 ", "13.5", "13.5"),
        ("1,234", "1,234", "1234"),
        ("1,234.5", None, "1234.5"),
        ("-0.3", "-0.3", "-0.3"),
        ("7", "7", "7"),
        (None, "13.5", "13.5"),
        ("6.5 %", "6.5", "6.5"),
    ],
)
def test_lab_value_becomes_number_string(
    normalized_value: str | None, raw_value: str | None, expected: str
) -> None:
    """정리한 값이나 원본 값 중 먼저 숫자로 읽히는 것을 숫자 문자열로 저장한다."""
    item, issues = normalize(
        normalized_value=normalized_value,
        raw_value=raw_value,
        source_text=f"합성 검사 {raw_value or normalized_value} g/dL",
    )

    assert item.normalized_value == expected
    assert issues == []


@pytest.mark.parametrize(
    ("normalized_value", "raw_value"),
    [
        ("6.5 %", "6.5 %"),
        ("<0.1", "<0.1"),
        ("1e3", "1e3"),
        ("1,5", "1,5"),
        ("음성", "음성"),
        ("13.5 H", "13.5 H"),
        ("", ""),
        (None, None),
    ],
)
def test_lab_value_not_numeric_keeps_raw_value_only(
    normalized_value: str | None, raw_value: str | None
) -> None:
    """숫자로 읽히지 않으면 normalized_value를 비우고 raw_value는 그대로 두며 실패로 센다."""
    item, issues = normalize(normalized_value=normalized_value, raw_value=raw_value)

    assert item.normalized_value is None
    assert item.raw_value == raw_value
    assert issues == ["LAB_VALUE_NOT_NUMERIC"]


@pytest.mark.parametrize(
    ("normalized_value", "raw_value"),
    [
        ("0.1", "<0.1"),
        ("0.1", "< 0.1"),
        ("500", ">500"),
        ("0.1", "≤0.1"),
        ("90", "≥90"),
        ("0.1", "＜0.1"),
        ("0.1", "0.1 미만"),
        ("0.1", "0.1이하"),
        ("90", "90 이상"),
        ("500", "500 초과"),
    ],
)
def test_lab_value_with_inequality_is_not_numeric(normalized_value: str, raw_value: str) -> None:
    """원문에 부등호·미만·이상 등이 있으면 모델이 숫자만 남겼어도 숫자로 저장하지 않는다."""
    item, issues = normalize(normalized_value=normalized_value, raw_value=raw_value)

    assert (item.normalized_value, item.raw_value) == (None, raw_value)
    assert issues == ["LAB_VALUE_NOT_NUMERIC"]


@pytest.mark.parametrize("raw_value", ["0.1", None])
def test_lab_value_with_inequality_in_source_text_is_not_numeric(raw_value: str | None) -> None:
    """raw_value에 부등호가 없어도 근거 원문에 있으면 숫자로 저장하지 않는다."""
    item, issues = normalize(
        raw_value=raw_value,
        normalized_value="0.1",
        source_text="CRP <0.1 mg/dL",
        reference_range=None,
    )

    assert (item.normalized_value, item.raw_value) == (None, raw_value)
    assert issues == ["LAB_VALUE_NOT_NUMERIC"]


@pytest.mark.parametrize(
    ("source_text", "reference_range"),
    [
        ("eGFR 85 mL/min ≥60", "≥60"),
        ("eGFR 85 mL/min ≥ 60", "≥ 60"),
        ("eGFR 85 mL/min 60 이상", "60 이상"),
        ("LDL 110 mg/dL <130", "<130"),
    ],
)
def test_inequality_only_in_reference_range_keeps_number(
    source_text: str, reference_range: str
) -> None:
    """근거 원문의 부등호가 그 항목의 참고범위 글자뿐이면 값은 숫자로 남긴다."""
    value = source_text.split()[1]
    item, issues = normalize(
        raw_text=source_text,
        raw_value=value,
        normalized_value=value,
        source_text=source_text,
        reference_range=reference_range,
    )

    assert item.normalized_value == value
    assert item.reference_range == reference_range
    assert issues == []


@pytest.mark.parametrize(
    ("source_text", "reference_range"),
    [("eGFR 85 mL/min ≥ 60", "≥60"), ("LDL 110 mg/dL <130", "< 130")],
)
def test_reference_range_spaced_differently_empties_value_too(
    source_text: str, reference_range: str
) -> None:
    """참고범위를 원문과 다르게 띄어 적었으면 부등호가 값의 것인지 몰라 값도 비운다."""
    value = source_text.split()[1]
    item, issues = normalize(
        raw_text=source_text,
        raw_value=value,
        normalized_value=value,
        source_text=source_text,
        reference_range=reference_range,
    )

    assert (item.normalized_value, item.reference_range) == (None, None)
    assert issues == ["LAB_VALUE_NOT_NUMERIC", "REFERENCE_RANGE_NOT_IN_SOURCE"]


def test_inequality_in_source_without_reference_range_is_not_numeric() -> None:
    """참고범위가 없으면 근거 원문의 부등호를 지우지 못해 숫자로 두지 않는다(안전한 쪽)."""
    item, issues = normalize(
        raw_value="85", normalized_value="85", source_text="eGFR 85 ≥60", reference_range=None
    )

    assert item.normalized_value is None
    assert issues == ["LAB_VALUE_NOT_NUMERIC"]


@pytest.mark.parametrize(
    ("reference_range", "raw_text"),
    [
        ("2.0-16.0", "혈색소 13.5 g/dL, 참고범위 12.0-16.0"),
        ("0-16.0", "혈색소 13.5 g/dL, 참고범위 12.0-16.0"),
        ("12.0-16.0", "혈색소 13.5 g/dL, 참고범위 12.0-16.05"),
        ("12.0-16.0", "혈색소 13.5 g/dL, 참고범위 12.0-16.0.5"),
    ],
)
def test_reference_range_matching_only_part_of_number_becomes_none(
    reference_range: str, raw_text: str
) -> None:
    """원문의 다른 수 일부로만 맞는 범위는 원문에 없는 것으로 본다."""
    item, issues = normalize(
        raw_text=raw_text, reference_range=reference_range, source_text="혈색소 13.5 g/dL"
    )

    assert item.reference_range is None
    assert issues == ["REFERENCE_RANGE_NOT_IN_SOURCE"]


@pytest.mark.parametrize(
    ("reference_range", "raw_text"),
    [
        ("12.0-16.0", "혈색소 13.5 12.0-16.0"),
        ("12.0-16.0", "혈색소 13.5 (12.0-16.0)"),
        ("12.0-16.0", "혈색소 13.5↑ 12.0-16.0"),
        ("12.0-16.0", "참고범위: 12.0-16.0"),
        ("12.0-16.0", "혈색소 12.0-16.0, 정상"),
        ("4.0-5.6", "HbA1c 5.0 4.0-5.6%"),
        ("12-16", "12-16(남)"),
        ("<200", "총콜레스테롤 180 <200"),
        ("≥60 mL/min/1.73m2", "eGFR 85 ≥60 mL/min/1.73m2"),
        ("4-10 10³/uL", "백혈구 5 4-10 10³/uL"),
        ("60 이상 90 미만", "합성 75 60 이상 90 미만"),
        ("less than or equal to 130", "LDL 110 less than or equal to 130"),
        ("12-16", "Reference below: 12-16"),
    ],
)
def test_reference_range_at_number_boundary_is_kept(reference_range: str, raw_text: str) -> None:
    """앞 수와 공백으로 떨어졌거나 괄호·표시·쉼표로 끊긴 범위는 남긴다."""
    item, issues = normalize(raw_text=raw_text, reference_range=reference_range)

    assert item.reference_range == reference_range
    assert issues == []


@pytest.mark.parametrize(
    ("reference_range", "raw_text"),
    [
        ("12.0-16.0", "혈색소 13.5 g/dL, 참고범위 12.0-16.0."),
        ("< 200", "총콜레스테롤 180 <200"),
        ("<200", "총콜레스테롤 180 < 200"),
        # 음수 부호
        ("2.0-16.0", "-2.0-16.0"),
        ("2.0-16.0", "기준 - 2.0-16.0"),
        ("2.0-16.0", "―2.0-16.0"),
        ("2.0-16.0", "ㅡ 2.0-16.0"),
        ("2.0-16.0", "\N{SOFT HYPHEN}2.0-16.0"),
        ("2.0-16.0", "-\N{ZERO WIDTH SPACE}2.0-16.0"),
        # 보이지 않는 글자
        ("512-16", "5\N{ZERO WIDTH SPACE}12-16"),
        ("512-16", "5\N{WORD JOINER}12-16"),
        ("512-16", "5\N{ZERO WIDTH NO-BREAK SPACE}12-16"),
        ("312-16", "3\N{INVISIBLE SEPARATOR}12-16"),
        ("312-16", "3\N{INVISIBLE TIMES}12-16"),
        ("12-16", "5\N{ZERO WIDTH SPACE}12-16"),
        ("12-16", "12-16\N{ZERO WIDTH SPACE}5"),
        ("12-16", "12-16,\N{ZERO WIDTH SPACE}5"),
        ("12-16", "12-16, \N{ZERO WIDTH SPACE}5"),
        ("200-300", "1\N{ZERO WIDTH SPACE} , 200-300"),
        ("130", "130 이\N{ZERO WIDTH SPACE}내"),
        ("130", "less\N{ZERO WIDTH SPACE} than 130"),
        ("12.0\N{ZERO WIDTH SPACE}-16.0", "혈색소 13.5 12.0-16.0"),
        ("12.0\N{ZERO WIDTH SPACE}-16.0", "혈색소 13.5 12.0\N{ZERO WIDTH SPACE}-16.0"),
        ("<2", "<-2"),
        # 다른 수의 일부
        ("200-3,000", "1,200-3,000"),
        ("40 미만", "1:40 미만"),
        ("40 미만", "1 : 40 미만"),
        ("<3", "<3 000"),
        ("<103", "<10³"),
        ("12.0-16", "12.0-16 .5"),
        ("12-16", "12-16,5"),
        ("12-16", "12-16, 5"),
        ("5-16", "12·5-16"),
        ("12-16", "12-16-20"),
        ("12~16", "8~12~16"),
        ("19-9", "CA19-9 35"),
        # 단위·라벨·둘째 수가 다름
        ("남 12-16 여 13-17", "남 13-17 여 12-16"),
        ("<140/90", "<140/80"),
        ("<140", "<140/80"),
        ("12-16 mg/dL", "12-16 g/dL"),
        ("2-3", "02-03"),
        # 부등호만 떼어 냄
        ("60", "≥60"),
        ("130", "130 미만"),
        ("130", "130 이 상"),
        ("130", "130 이내"),
        ("130", "less than 130"),
        ("130", "Less Than or equal to: 130"),
        ("12-16", "12-16 이 내원"),
    ],
)
def test_reference_range_not_exactly_in_source_becomes_none(
    reference_range: str, raw_text: str
) -> None:
    """원문에 그대로 없거나 다른 수·부호·부등호에 이어져 있으면 비운다."""
    item, issues = normalize(raw_text=raw_text, reference_range=reference_range)

    assert item.reference_range is None
    assert issues == ["REFERENCE_RANGE_NOT_IN_SOURCE"]


@pytest.mark.parametrize("reference_range", ["음성", "Negative", "(-)", "이상 없음"])
def test_reference_range_without_digit_becomes_none(reference_range: str) -> None:
    """숫자 없는 참고범위는 결과 칸의 글자와 구분할 수 없어 원문에 있어도 비운다."""
    item, issues = normalize(raw_text=f"요단백 {reference_range}", reference_range=reference_range)

    assert item.reference_range is None
    assert issues == ["REFERENCE_RANGE_NOT_IN_SOURCE"]


@pytest.mark.parametrize(
    ("reference_range", "raw_text"),
    [
        ("12.0~16.0", "혈색소 13.5 １２．０～１６．０"),
        ("１２．０ ～ １６．０", "혈색소 13.5 12.0 ~ 16.0"),
        ("12.0 - 16.0", "혈색소 13.5 １２.０　－　１６.０"),
    ],
)
def test_full_width_reference_range_matches(reference_range: str, raw_text: str) -> None:
    """전각 숫자·기호는 NFKC로 맞춰 대조한다. 저장값은 VLM이 준 표기 그대로다."""
    item, issues = normalize(raw_text=raw_text, reference_range=reference_range)

    assert item.reference_range == reference_range
    assert issues == []


@pytest.mark.parametrize(
    ("reference_range", "raw_text"),
    [
        ("12.0-16.0", "혈색소 13.5 １２．０～１６．０"),
        ("１２．０－１６．０", "혈색소 13.5 12.0 ~ 16.0"),
        ("12.0-16.0", "혈색소 13.5 １２.０ － １６.０"),
    ],
)
def test_full_width_reference_range_with_other_separator_becomes_none(
    reference_range: str, raw_text: str
) -> None:
    """전각을 맞춘 뒤에도 구분자나 공백이 다르면 원문에 그대로 있는 것이 아니다."""
    item, issues = normalize(raw_text=raw_text, reference_range=reference_range)

    assert item.reference_range is None
    assert issues == ["REFERENCE_RANGE_NOT_IN_SOURCE"]


# 참고범위를 물결과 공백, en 대시, 음수로 적은 페이지 원문.
SEPARATOR_RAW_TEXT = "혈색소 13.5 g/dL 12.0 ~ 16.0\n백혈구 1,234 /uL 4.0–10.0\n기준 -2.0-2.0"


@pytest.mark.parametrize(
    "reference_range", ["12.0 ~ 16.0", "12.0  ∼\n16.0", "12.0 〜 16.0", "4.0–10.0", "-2.0-2.0"]
)
def test_reference_range_in_source_is_kept(reference_range: str) -> None:
    """물결 종류와 공백 개수만 다른 범위는 VLM이 준 표기 그대로 남긴다."""
    item, issues = normalize(raw_text=SEPARATOR_RAW_TEXT, reference_range=reference_range)

    assert item.reference_range == reference_range
    assert issues == []


@pytest.mark.parametrize(
    "reference_range",
    ["12.0-16.0", "12.0–16.0", "12.0—16.0", "12.0∼16.0", "4.0-10.0", "-2.0~2.0"],
)
def test_reference_range_with_other_separator_becomes_none(reference_range: str) -> None:
    """하이픈은 음수 부호일 수 있어 물결과 같게 보지 않는다. 공백 유무도 원문과 같아야 한다."""
    item, issues = normalize(raw_text=SEPARATOR_RAW_TEXT, reference_range=reference_range)

    assert item.reference_range is None
    assert issues == ["REFERENCE_RANGE_NOT_IN_SOURCE"]


@pytest.mark.parametrize("reference_range", ["12.0-17.0", "3.5-5.0", "2.0-16.0x", " "])
def test_reference_range_not_in_source_becomes_none(reference_range: str) -> None:
    """원문에 없는 범위는 비우고 이유를 센다. 값은 그대로 저장한다."""
    item, issues = normalize(reference_range=reference_range)

    assert item.reference_range is None
    assert item.normalized_value == "13.5"
    assert issues == ["REFERENCE_RANGE_NOT_IN_SOURCE"]


def test_missing_reference_range_is_not_counted() -> None:
    """참고범위가 처음부터 없으면 NULL 그대로이고 이유 코드도 없다."""
    item, issues = normalize(reference_range=None)

    assert item.reference_range is None
    assert issues == []


def test_reference_range_found_in_source_text_only() -> None:
    """페이지 원문에 빠졌어도 항목 근거 원문에 있으면 남긴다."""
    item, issues = normalize(raw_text="혈색소", source_text="혈색소 13.5 12.0-16.0")

    assert item.reference_range == "12.0-16.0"
    assert issues == []


@pytest.mark.parametrize(
    ("value", "source_text", "reference_range"),
    [
        # 값의 숫자가 근거 원문에 그대로 없음
        ("0.05", "CRP <0.1", "<0.1"),
        ("2", "BE <-2", "<-2"),
        ("2", "BE -2", None),
        ("2", "BE - 2", None),
        ("234", "WBC 1,234", None),
        ("1", "HbA1c 5.6", None),
        ("40", "ANA 1:40", None),
        ("1", "ANA 1/40", None),
        ("1", "합성 1e5", None),
        ("10", "합성 10³", None),
        ("13", "Hb 13.5", None),
        ("13", "합성 135", None),
        ("5", "합성 5-7", None),
        ("5", "합성 5 - 7", None),
        ("12", "Hb 13.5 12 ~ 16", "12 ~ 16"),
        ("0.1", "CRP &lt;0.1", None),
        ("0.1", "CRP ≲0.1", None),
        # 보이지 않는 글자
        ("0.1", "CRP 이전 0.1 이번 <0.\N{ZERO WIDTH SPACE}5", "<0.5"),
        ("13.5", "Hb 1\N{ZERO WIDTH SPACE}3.5", None),
        ("5", "합성 5e\N{ZERO WIDTH SPACE}3", None),
        ("0.1", "CRP 0.1 미\N{ZERO WIDTH SPACE}만", None),
        ("0.1", "CRP 0.1 이\N{ZERO WIDTH SPACE}내", None),
        ("0.1", "CRP less \N{ZERO WIDTH SPACE} than 0.1", None),
        # 띄어 쓰거나 줄이 바뀐 한글 부등호
        ("0.1", "CRP 0.1 미 만", None),
        ("0.1", "CRP 0.1 미\n만", None),
        ("0.1", "CRP 0.1 미\N{SOFT HYPHEN}만", None),
        ("85", "eGFR 85 이 상", None),
        ("0.1", "CRP 0.1 이하", None),
        ("500", "합성 500 초과", None),
        # 부등호 기호
        ("85", "eGFR 85 > 60", None),
        ("0.1", "CRP 0.1 ≤ 0.5", None),
        ("0.1", "CRP 0.1 ≦ 0.5", None),
        ("0.1", "CRP 0.1 ≧ 0.5", None),
        ("0.1", "CRP 0.1 ⩽ 0.5", None),
        ("0.1", "CRP 0.1 ⩾ 0.5", None),
        # 참고범위는 마지막 한 곳만 지움
        ("110", "LDL 110 <130 (권장 <130)", "<130"),
        ("0.1", "CRP <0.1 mg/dL 참고범위 <0.5", "<0.5"),
        ("85", "eGFR 85 이상 ≥60", "≥60"),
        ("75", "합성 75 미만 60 이상 90 미만", "60 이상 90 미만"),
        ("85", "eGFR 85 이상", "이상"),
        # 값이 참고범위의 수와 같음
        ("0.1", "CRP <0.1 mg/dL 참고범위 <0.1", "<0.1"),
        ("0.1", "CRP 0.1 <0.1", "<0.1"),
        ("-2", "BE -2 <-2", "<-2"),
        ("60", "eGFR 60 60 이상", "60 이상"),
        ("1,000", "Ferritin 1,000 <1,000", "<1,000"),
        # 값에 붙은 낱말
        ("0.1", "CRP 0.1 이내", None),
        ("0.1", "CRP 0.1 mg/dL 이 내", None),
        ("85", "eGFR 85 mL/min/1.73m2 이내", None),
        ("5", "WBC 5 x10^3/uL 이내", None),
        ("0.1", "CRP Less Than 0.1", None),
        ("0.1", "CRP greater than 0.1", None),
        ("0.1", "CRP more than 0.1", None),
        ("0.1", "CRP less than or equal to 0.1", None),
        ("0.1", "CRP less than: 0.1", None),
        ("0.1", "CRP less than : 0.1", None),
        ("0.1", "CRP less than or equal to: 0.1", None),
        ("5", "합성 under 5", None),
        ("5", "합성 below 5", None),
        ("5", "합성 above or equal to 5", None),
        # 조건의 수가 값과 같으면 구분할 수 없어 비운다
        ("2", "식후 2 이내 혈당 2", None),
        ("13.5", "Hb 13.5 이 내원일", None),
    ],
)
def test_lab_value_that_may_not_be_exact_becomes_none(
    value: str, source_text: str, reference_range: str | None
) -> None:
    """원문에 그대로 없거나 부등호가 값의 것일 수 있으면 숫자로 저장하지 않는다."""
    item, issues = normalize(
        raw_text=f"{source_text} | {reference_range}",
        raw_value=value,
        normalized_value=value,
        source_text=source_text,
        reference_range=reference_range,
    )

    assert (item.normalized_value, item.raw_value) == (None, value)
    assert "LAB_VALUE_NOT_NUMERIC" in issues


@pytest.mark.parametrize(
    ("value", "source_text", "reference_range"),
    [
        ("13.5", "혈색소13.5g/dL", None),
        ("13.5", "Hb:13.5", None),
        ("13.5", "Hb 13.5(H)", None),
        ("13.5", "Hb 13.5↑ 12-16", "12-16"),
        ("6.5", "HbA1c 6.5% 4.0-5.6", "4.0-5.6"),
        ("5.2", "WBC 5.2x10^3/uL", None),
        ("5.2", "WBC 5.2 /uL", None),
        ("-0.3", "BE -0.3", None),
        ("0.5", "BE 0.5 -2.0-2.0", "-2.0-2.0"),
        ("2", "BE 2 <-2", "<-2"),
        ("12", "Hb 12 12-16", "12-16"),
        ("0.10", "CRP 0.10 <0.1", "<0.1"),
        ("85", "eGFR\n85\n60\n이상", "60 이상"),
        ("110", "식후 2시간 이내 혈당 110", None),
        ("110", "Glucose 110 fasting more than 8 hours", None),
        ("110", "Glucose 110 above 8 hours fasting", None),
        ("110", "See below: 110", None),
        ("5", "Thunder 5", None),
        ("10", "합성 10 less than 10.5", None),
        ("110", "LDL 110 130 이내", "130 이내"),
        ("110", "LDL 110 less than or equal to 130", "less than or equal to 130"),
    ],
)
def test_lab_value_exactly_in_source_is_kept(
    value: str, source_text: str, reference_range: str | None
) -> None:
    """값이 근거 원문에 그대로 있고 부등호가 값의 것이 아니면 숫자로 저장한다."""
    item, issues = normalize(
        raw_text=source_text,
        raw_value=value,
        normalized_value=value,
        source_text=source_text,
        reference_range=reference_range,
    )

    assert (item.normalized_value, item.reference_range) == (value, reference_range)
    assert issues == []


@pytest.mark.parametrize(
    ("normalized_value", "raw_value", "expected"),
    [
        ("1234", "1,234", "1234"),
        ("<0.1", "0.1", None),
        ("0.1", "0.1 이내", None),
        ("0.1", "less than 0.1", None),
        ("0.1", "under 0.1", None),
        ("0.1", "0.1 below normal", "0.1"),
    ],
)
def test_lab_value_checks_both_model_values(
    normalized_value: str, raw_value: str, expected: str | None
) -> None:
    """모델이 준 두 값 중 하나라도 부등호가 있으면 비우고, 쉼표만 다르면 같은 수로 찾는다."""
    item, issues = normalize(
        normalized_value=normalized_value,
        raw_value=raw_value,
        source_text="합성 1,234 0.1 mg/dL",
        reference_range=None,
    )

    assert item.normalized_value == expected
    assert issues == ([] if expected else ["LAB_VALUE_NOT_NUMERIC"])


@pytest.mark.parametrize("unit", ["5a", "5%", "12-16 "])
def test_long_source_text_is_handled_quickly(unit: str) -> None:
    """같은 글자가 반복되는 긴 원문에서 길이의 제곱으로 느려지지 않는다.

    제곱 시간이던 때는 "5a" 20,000자에 2초 가까이 걸렸다. 상한은 느린 환경을 고려해 넉넉히 둔다.
    """
    long_text = "합성 5 " + unit * (20_000 // len(unit))
    started_at = perf_counter()

    normalize(
        raw_text=long_text,
        raw_value="5",
        normalized_value="5",
        source_text=long_text,
        reference_range="12-16",
    )

    assert perf_counter() - started_at < 1.0


def test_removed_reference_range_does_not_join_neighbors() -> None:
    """참고범위를 지운 자리의 앞뒤 글자가 이어져 부등호 낱말이 되지 않는다."""
    item, issues = normalize(source_text="혈색소 13.5 이 12.0-16.0 상", reference_range="12.0-16.0")

    assert item.normalized_value == "13.5"
    assert issues == []


def test_lab_value_can_fail_both_checks() -> None:
    """숫자 변환과 참고범위 대조가 모두 실패하면 이유를 둘 다 센다."""
    item, issues = normalize(normalized_value="<0.1", raw_value="<0.1", reference_range="0-0.5")

    assert (item.normalized_value, item.reference_range, item.raw_value) == (None, None, "<0.1")
    assert issues == ["LAB_VALUE_NOT_NUMERIC", "REFERENCE_RANGE_NOT_IN_SOURCE"]


@pytest.mark.parametrize("normalized_value", ["1정 하루 3회 식후 30분", "하루 세 번 식후"])
def test_medication_with_dosage_is_unchanged(normalized_value: str) -> None:
    """VLM이 용법을 채워 보냈으면 숫자가 없어도 그대로 둔다."""
    item, issues = normalize(
        item_type="MEDICATION", raw_value="하루 세 번", normalized_value=normalized_value
    )

    assert item.normalized_value == normalized_value
    assert item.raw_value == "하루 세 번"
    assert issues == []


@pytest.mark.parametrize("normalized_value", [None, "", "   "])
def test_medication_without_dosage_keeps_raw_value_only(normalized_value: str | None) -> None:
    """VLM이 용법을 비워 보냈으면 normalized_value를 비우고 raw_value만 남긴다."""
    item, issues = normalize(
        item_type="MEDICATION", raw_value="타이레놀정 500mg", normalized_value=normalized_value
    )

    assert (item.raw_value, item.normalized_value) == ("타이레놀정 500mg", None)
    assert issues == ["MEDICATION_DOSAGE_MISSING"]


def test_medication_without_raw_value_uses_source_text() -> None:
    """raw_value도 없으면 근거 원문으로 채운다."""
    item, issues = normalize(
        item_type="MEDICATION", raw_value=None, normalized_value=None, source_text="타이레놀정"
    )

    assert (item.raw_value, item.normalized_value) == ("타이레놀정", None)
    assert issues == ["MEDICATION_DOSAGE_MISSING"]


def test_medication_long_source_text_is_not_copied_into_raw_value() -> None:
    """근거 원문이 raw_value 칸(500자)보다 길면 자르지 않고 raw_value를 비워 둔다."""
    item, issues = normalize(
        item_type="MEDICATION", raw_value=None, normalized_value=None, source_text="약" * 501
    )

    assert item.raw_value is None
    assert issues == ["MEDICATION_DOSAGE_MISSING"]


@pytest.mark.parametrize("item_type", ["SCHEDULE", "DIAGNOSIS_TEXT", "CAUTION", "OTHER"])
def test_other_item_types_are_unchanged(item_type: str) -> None:
    """검사값·약 외 유형은 값을 바꾸지 않는다(원문에 없는 참고범위도 그대로)."""
    original = ExtractedItem.model_validate(
        make_item(item_type=item_type, normalized_value="자유 글", reference_range="없는 범위")
    )

    item, issues = normalize_item(original, LAB_RAW_TEXT)

    assert item == original
    assert issues == []


BASE_DATE = date(2026, 11, 28)


def schedule(
    raw_value: str | None,
    base_date: date | None = BASE_DATE,
    source_text: str = "합성 일정 안내",
) -> tuple[ExtractedItem, list[str]]:
    """합성 일정 항목을 만들어 날짜를 환산한다. 모델이 넣은 normalized_value는 틀리게 둔다."""
    item = ExtractedItem.model_validate(
        make_item(
            item_type="SCHEDULE",
            raw_value=raw_value,
            normalized_value="1999-01-01",
            reference_range=None,
            source_text=source_text,
        )
    )
    return normalize_schedule(item, base_date)


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("3일 후", "2026-12-01"),
        ("3일 뒤", "2026-12-01"),
        ("14일후 재진", "2026-12-12"),
        ("2주 후", "2026-12-12"),
        ("2 주 뒤 외래", "2026-12-12"),
        ("2주 후 외래", "2026-12-12"),
        ("다음 진료 2주 후", "2026-12-12"),
        ("외래 - 2주 후", "2026-12-12"),
        ("2주 후 오전 10시", "2026-12-12"),
        ("다음 달 외래 예약", "2026-12-28"),
        ("1주일 후", "2026-12-05"),
        ("2주일 뒤", "2026-12-12"),
        ("1개월 후", "2026-12-28"),
        ("3개월 뒤 검사", "2027-02-28"),
        ("다음 주", "2026-12-05"),
        ("다음주 외래", "2026-12-05"),
        ("다음 달", "2026-12-28"),
        ("2026.12.03", "2026-12-03"),
        ("2026-12-3 오전 10시", "2026-12-03"),
        ("2026/1/5", "2026-01-05"),
        ("2026. 12. 03.", "2026-12-03"),
        ("2026년 12월 3일 오후 2시", "2026-12-03"),
        ("2026년12월3일", "2026-12-03"),
    ],
)
def test_schedule_expression_is_resolved(raw_value: str, expected: str) -> None:
    """지원하는 표현은 진료일 기준으로 날짜만 남긴다. 모델이 넣은 값은 쓰지 않는다."""
    item, issues = schedule(raw_value)

    assert item.normalized_value == expected
    assert item.raw_value == raw_value
    assert issues == []


@pytest.mark.parametrize(
    ("base_date", "raw_value", "expected"),
    [
        (date(2026, 1, 31), "1개월 후", "2026-02-28"),
        (date(2028, 1, 31), "1개월 후", "2028-02-29"),
        (date(2026, 1, 31), "다음 달", "2026-02-28"),
        (date(2026, 3, 31), "1개월 후", "2026-04-30"),
        (date(2026, 11, 30), "3개월 후", "2027-02-28"),
        (date(2026, 12, 31), "1개월 후", "2027-01-31"),
        (date(2026, 12, 29), "1주일 후", "2027-01-05"),
        (date(2026, 1, 31), "13개월 후", "2027-02-28"),
    ],
)
def test_month_end_and_year_boundaries(base_date: date, raw_value: str, expected: str) -> None:
    """그 달에 같은 날이 없으면 말일로 맞추고, 해를 넘기면 연도를 올린다."""
    item, issues = schedule(raw_value, base_date)

    assert item.normalized_value == expected
    assert issues == []


@pytest.mark.parametrize(
    ("base_date", "raw_value", "expected"),
    [
        (date(2026, 12, 20), "1월 5일", "2027-01-05"),
        (date(2026, 12, 20), "12월 25일", "2026-12-25"),
        (date(2026, 12, 20), "12월 20일 오전", "2026-12-20"),
        (date(2026, 12, 20), "12월 19일", "2027-12-19"),
        (date(2027, 12, 20), "2월 29일", "2028-02-29"),
    ],
)
def test_month_day_gets_inferred_year(base_date: date, raw_value: str, expected: str) -> None:
    """월일만 있으면 진료일 연도를 붙이고 진료일보다 이르면 다음 해로 본다. 실패와 따로 센다."""
    item, issues = schedule(raw_value, base_date)

    assert item.normalized_value == expected
    assert issues == ["SCHEDULE_YEAR_INFERRED"]


def test_month_day_feb_29_in_common_year_fails() -> None:
    """추측한 해에 2월 29일이 없으면 실패다."""
    item, issues = schedule("2월 29일", date(2026, 1, 10))

    assert item.normalized_value is None
    assert issues == ["SCHEDULE_DATE_UNRESOLVED"]


@pytest.mark.parametrize("raw_value", ["2주 후", "1주일 후", "다음 달", "12월 1일"])
def test_relative_without_base_date_fails(raw_value: str) -> None:
    """진료일이 없으면 상대 날짜와 월일 날짜는 환산하지 않고 실패로 센다."""
    item, issues = schedule(raw_value, None)

    assert (item.normalized_value, item.raw_value) == (None, raw_value)
    assert issues == ["SCHEDULE_DATE_UNRESOLVED"]


@pytest.mark.parametrize("raw_value", ["2026.12.03", "2026년 12월 3일 오전 10시"])
def test_absolute_date_without_base_date_is_resolved(raw_value: str) -> None:
    """연월일이 다 있는 날짜는 진료일이 없어도 환산한다."""
    item, issues = schedule(raw_value, None)

    assert item.normalized_value == "2026-12-03"
    assert issues == []


@pytest.mark.parametrize(
    "raw_value",
    [
        None,
        "",
        "다음 진료 때",
        "두 달 후",
        "일주일 후",
        "3일 전",
        "2~3주 후",
        "2 ~ 3주 후",
        "2 - 3주 후",
        "1 - 2개월 후",
        "2 – 3일 뒤",
        "2주 ~ 3주 후",
        "2.5주 후",
        "0일 후",
        "다다음 주",
        "다음 주 화요일",
        "다음 달 5일",
        "다음 주 또는 다음 달",
        "2주 후 또는 3주 후",
        "다음 주말",
        "다음주말",
        "다음 달 말",
        "다음 달 초",
        "다음 달 중순",
        "다음 달 하순",
        "다음 주 평일",
        "3주 후 월요일",
        "2주 후 금요일 오전",
        "1개월 뒤 말",
        "2주 후 10시",
        "1주일 후 일요일",
        "2026.12.03 또는 2주 후",
        "2026.12.01~2026.12.03",
        "26.12.03",
        "2026-02-30",
        "2026.13.01",
        "99999999일 후",
        "12월",
    ],
)
def test_unsupported_schedule_expression_fails(raw_value: str | None) -> None:
    """지원하지 않거나 여러 날짜가 섞인 표현은 추측하지 않고 normalized_value를 비운다."""
    item, issues = schedule(raw_value)

    assert (item.normalized_value, item.raw_value) == (None, raw_value)
    assert issues == ["SCHEDULE_DATE_UNRESOLVED"]


@pytest.mark.parametrize("raw_value", [None, "", "   "])
def test_schedule_without_raw_value_uses_source_text(raw_value: str | None) -> None:
    """raw_value가 비어 있으면 근거 원문에서 날짜를 구한다. raw_value는 그대로 둔다."""
    item, issues = schedule(raw_value, source_text="다음 진료 2026.12.03 오전")

    assert (item.normalized_value, item.raw_value) == ("2026-12-03", raw_value)
    assert issues == []


def test_schedule_prefers_raw_value_over_source_text() -> None:
    """raw_value가 있으면 근거 원문의 다른 날짜는 보지 않는다."""
    item, issues = schedule("2주 후", source_text="2026.11.28 진료, 2주 후 재진")

    assert item.normalized_value == "2026-12-12"
    assert issues == []


@pytest.mark.parametrize("item_type", ["LAB_VALUE", "MEDICATION", "DIAGNOSIS_TEXT", "OTHER"])
def test_schedule_normalization_skips_other_types(item_type: str) -> None:
    """일정이 아닌 항목은 날짜처럼 보여도 바꾸지 않는다."""
    original = ExtractedItem.model_validate(make_item(item_type=item_type, raw_value="2주 후"))

    item, issues = normalize_schedule(original, BASE_DATE)

    assert item == original
    assert issues == []
