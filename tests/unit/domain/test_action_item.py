"""할 일 후보 생성 규칙 테스트. 모두 합성 값이다."""

from datetime import date

import pytest

from app.domain.action_item.action_item import (
    MEDICATION_GUIDE,
    ActionItemCandidate,
    ActionItemType,
    create_candidate,
)
from app.domain.document.page_extraction import (
    ExtractedItem,
    ExtractedItemType,
    normalize_item,
    normalize_schedule,
)


def make_item(item_type: ExtractedItemType, **values: object) -> ExtractedItem:
    """받은 칸만 채운 항목을 만든다. 검증을 건너뛰어 범위 밖 값도 넣을 수 있다."""
    fields: dict[str, object] = {
        "normalized_name": None,
        "raw_value": None,
        "normalized_value": None,
        "unit": None,
        "reference_range": None,
        "confidence": 0.9,
        "source_text": "합성 원문",
        "source_box": None,
    }
    return ExtractedItem.model_construct(item_type=item_type, **{**fields, **values})


def medication(**values: object) -> ActionItemCandidate | None:
    """약 항목으로 후보를 만든다."""
    return create_candidate(make_item(ExtractedItemType.MEDICATION, **values))


def schedule(**values: object) -> ActionItemCandidate | None:
    """일정 항목으로 후보를 만든다."""
    return create_candidate(make_item(ExtractedItemType.SCHEDULE, **values))


def caution(**values: object) -> ActionItemCandidate | None:
    """주의사항 항목으로 후보를 만든다."""
    return create_candidate(make_item(ExtractedItemType.CAUTION, **values))


def test_medication_joins_name_and_dosage_with_guide() -> None:
    """약은 이름과 용법을 이어 제목으로 하고, 설명에 원문과 안내 문구를 넣는다."""
    assert medication(
        normalized_name=" 합성약 500mg ",
        normalized_value="1정 하루 2회",
        source_text="합성약 500mg 1정 하루 2회",
    ) == ActionItemCandidate(
        type=ActionItemType.MEDICATION,
        title="합성약 500mg 1정 하루 2회",
        description=f"합성약 500mg 1정 하루 2회\n{MEDICATION_GUIDE}",
        confidence=0.9,
    )


@pytest.mark.parametrize(
    ("name", "dosage", "title"),
    [("합성약", None, "합성약"), (None, "1정", "1정"), ("합성약", "  ", "합성약")],
)
def test_medication_uses_only_existing_parts(
    name: str | None, dosage: str | None, title: str
) -> None:
    """이름과 용법 중 있는 것만 쓴다."""
    candidate = medication(normalized_name=name, normalized_value=dosage)

    assert candidate is not None
    assert candidate.title == title


def test_medication_without_dosage_does_not_put_source_in_title() -> None:
    """용법이 없어 raw_value에 원문이 채워진 약도 제목은 이름뿐이다."""
    item = make_item(ExtractedItemType.MEDICATION, normalized_name="합성약")
    normalized, _ = normalize_item(item, "합성 원문")
    assert normalized.raw_value == "합성 원문"

    candidate = create_candidate(normalized)

    assert candidate is not None
    assert candidate.title == "합성약"


@pytest.mark.parametrize("blank", [None, "", " \n\t"])
def test_blank_medication_title_makes_nothing(blank: str | None) -> None:
    """제목이 비면 후보를 만들지 않는다."""
    assert medication(normalized_name=blank, normalized_value=blank) is None


def test_revisit_with_date_is_created() -> None:
    """날짜를 환산한 재진은 설명에 예정일을 넣는다."""
    candidate = schedule(
        normalized_name="내과 외래", normalized_value="2026-11-03", source_text="11월 3일 외래"
    )

    assert candidate == ActionItemCandidate(
        type=ActionItemType.REVISIT,
        title="내과 외래",
        description="11월 3일 외래\n예정일: 2026-11-03",
        confidence=0.9,
    )


def test_revisit_without_date_is_not_created() -> None:
    """날짜를 환산하지 못한 재진은 만들지 않는다."""
    assert schedule(normalized_name="내과 외래", raw_value="추후 안내") is None


@pytest.mark.parametrize(
    ("raw_value", "base_date", "due"),
    [
        ("2주 후", date(2026, 11, 1), "2026-11-15"),
        ("2026.11.03 오전 10시", None, "2026-11-03"),
        ("2주 후", None, None),
        ("2~3주 후", date(2026, 11, 1), None),
    ],
)
def test_revisit_follows_schedule_normalization(
    raw_value: str, base_date: date | None, due: str | None
) -> None:
    """재진은 normalize_schedule이 환산에 성공했을 때만 만든다. 모델이 준 날짜는 쓰지 않는다."""
    item = make_item(
        ExtractedItemType.SCHEDULE,
        normalized_name="외래",
        raw_value=raw_value,
        normalized_value="2030-01-01T10:00",
    )

    candidate = create_candidate(normalize_schedule(item, base_date)[0])

    if due is None:
        assert candidate is None
    else:
        assert candidate is not None
        assert candidate.description == f"합성 원문\n예정일: {due}"


@pytest.mark.parametrize(
    "word",
    [
        "검사",
        "채혈",
        "촬영",
        "CT",
        "ct",
        "복부CT촬영",
        "MRI",
        "ＭＲＩ",
        "초음파",
        "내시경",
        "X-ray",
        "x ray",
        "Xray",
        "엑스레이",
        "혈액",
        "소변",
        "조직",
    ],
)
@pytest.mark.parametrize("field", ["normalized_name", "raw_value", "source_text"])
def test_test_word_makes_test_without_date(word: str, field: str) -> None:
    """검사 낱말이 어느 칸에 있어도 TEST이고, 날짜가 없어도 만든다."""
    candidate = schedule(**{"source_text": "합성 원문", field: f"합성 {word} 예약"})

    assert candidate is not None
    assert candidate.type is ActionItemType.TEST
    assert "예정일" not in candidate.description


@pytest.mark.parametrize("text", ["doctor 진료", "OCT 예약", "MRIx", "외래"])
def test_other_words_are_not_tests(text: str) -> None:
    """다른 영어 낱말의 일부는 검사 낱말이 아니다."""
    candidate = schedule(normalized_name=text, normalized_value="2026-11-03")

    assert candidate is not None
    assert candidate.type is ActionItemType.REVISIT


def test_test_with_date_has_due_date_in_description() -> None:
    """날짜가 있는 검사도 설명에 예정일을 넣는다."""
    candidate = schedule(normalized_name="혈액검사", normalized_value="2026-11-03")

    assert candidate is not None
    assert candidate.description == "합성 원문\n예정일: 2026-11-03"


@pytest.mark.parametrize(
    ("name", "raw_value", "title"),
    [
        ("혈액검사", "2주 후", "혈액검사"),
        (None, "다음에 검사", "다음에 검사"),
        (" ", "다음에 검사", "다음에 검사"),
        (None, " ", "검사 예정"),
    ],
)
def test_schedule_title_falls_back(name: str | None, raw_value: str, title: str) -> None:
    """일정 제목은 이름, raw_value, 원문 순서로 고른다."""
    candidate = schedule(normalized_name=name, raw_value=raw_value, source_text=" 검사 예정 ")

    assert candidate is not None
    assert candidate.title == title


@pytest.mark.parametrize(
    "text",
    [
        "매일 혈당을 잰다",
        "하루 한 번 잰다",
        "8시간마다 잰다",
        "식전에 잰다",
        "식후에 잰다",
        "꾸준히 걷는다",
        "정기적으로 잰다",
        "1일 2회 잰다",
        "주 3회 걷는다",
        "주3 회 걷는다",
        "일 ２회 잰다",
    ],
)
def test_repeated_caution_is_created(text: str) -> None:
    """반복 낱말이 있는 주의사항만 만든다."""
    assert caution(source_text=text) == ActionItemCandidate(
        type=ActionItemType.CAUTION, title=text, description=text, confidence=0.9
    )


@pytest.mark.parametrize("text", ["운전을 피한다", "총 3회 방문", "오늘은 목욕하지 않는다"])
def test_one_time_caution_is_not_created(text: str) -> None:
    """반복 낱말이 없는 주의사항은 만들지 않는다."""
    assert caution(source_text=text, raw_value=text) is None


def test_caution_prefers_raw_value_for_title() -> None:
    """주의사항 제목은 raw_value가 있으면 raw_value다."""
    candidate = caution(raw_value="매일 걷기", source_text="1. 매일 걷기")

    assert candidate is not None
    assert (candidate.title, candidate.description) == ("매일 걷기", "1. 매일 걷기")


@pytest.mark.parametrize(
    "item_type",
    [ExtractedItemType.LAB_VALUE, ExtractedItemType.DIAGNOSIS_TEXT, ExtractedItemType.OTHER],
)
def test_other_item_types_make_nothing(item_type: ExtractedItemType) -> None:
    """다른 유형은 낱말과 날짜가 있어도 후보를 만들지 않는다."""
    item = make_item(
        item_type, normalized_name="매일 검사", normalized_value="2026-11-03", raw_value="하루"
    )

    assert create_candidate(item) is None


@pytest.mark.parametrize(
    ("name", "title"),
    [
        ("가" * 200, "가" * 200),
        ("가" * 201, "가" * 200),
        ("가" * 199 + " 나", "가" * 199),
        ("  " + "가" * 200 + "  ", "가" * 200),
    ],
)
def test_title_is_cut_at_200(name: str, title: str) -> None:
    """제목은 앞뒤 공백을 지운 뒤 200자까지만 남긴다."""
    candidate = medication(normalized_name=name)

    assert candidate is not None
    assert candidate.title == title


@pytest.mark.parametrize(
    ("confidence", "expected"),
    [
        (None, None),
        (0, 0),
        (0.5, 0.5),
        (1, 1),
        (-0.1, None),
        (1.1, None),
        (float("nan"), None),
        (float("inf"), None),
    ],
)
def test_confidence_out_of_range_is_none(confidence: float | None, expected: float | None) -> None:
    """confidence는 0~1 밖이면 비운다."""
    candidate = medication(normalized_name="합성약", confidence=confidence)

    assert candidate is not None
    assert candidate.confidence == expected
