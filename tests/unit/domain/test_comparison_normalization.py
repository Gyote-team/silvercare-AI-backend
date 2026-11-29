"""검사명 표준화 테스트."""

import pytest

from app.domain.comparison.normalization import (
    is_known_test,
    is_standard_name,
    normalize_test_name,
    squash_test_name,
)


@pytest.mark.parametrize(
    "raw_name",
    ["HbA1c", "Hemoglobin A1C", "당화혈색소", "A1C", "hba1c", "  HbA1c  ", "HbA1c 검사"],
)
def test_synonyms_resolve_to_one_standard_name(raw_name: str) -> None:
    """문서마다 다르게 적힌 이름이 한 표준 이름으로 모인다."""
    assert normalize_test_name(raw_name) == "HBA1C"


def test_full_width_characters_are_normalized() -> None:
    """전각으로 적힌 이름도 같은 표준 이름이 된다."""
    assert normalize_test_name("ＨｂＡ１ｃ") == "HBA1C"


def test_parenthetical_description_is_dropped() -> None:
    """괄호 안 보조 설명은 검사 이름이 아니다."""
    assert normalize_test_name("HbA1c (당화혈색소)") == "HBA1C"
    assert normalize_test_name("Creatinine [혈청]") == "CREATININE"


def test_noise_words_are_removed_only_as_whole_words() -> None:
    """꾸밈말을 글자열로 지우면 검사 이름의 일부가 잘려 나간다."""
    assert normalize_test_name("serum creatinine") == "CREATININE"
    # "test"를 글자열로 지우면 "osterone"이 된다.
    assert normalize_test_name("Testosterone") == "TESTOSTERONE"


def test_unknown_name_keeps_cleaned_form() -> None:
    """표에 없는 이름은 추측하지 않고 정리된 글자만 쓴다."""
    assert normalize_test_name("특수검사항목") == "특수검사항목"
    assert is_known_test("특수검사항목") is False
    assert is_standard_name(normalize_test_name("특수검사항목")) is False


@pytest.mark.parametrize("raw_name", [None, "", "   ", "검사", "test"])
def test_empty_or_all_noise_name_is_none(raw_name: str | None) -> None:
    """이름이 없거나 꾸밈말만 있으면 표준 이름을 만들지 않는다."""
    assert normalize_test_name(raw_name) is None


def test_is_standard_name_distinguishes_table_entries() -> None:
    """표준 이름 여부로 '다른 검사'임을 단정할 수 있어야 한다."""
    assert is_standard_name("LDL_CHOLESTEROL") is True
    assert is_standard_name("HDL_CHOLESTEROL") is True
    assert is_standard_name("특수검사항목") is False
    assert is_standard_name(None) is False


def test_squash_is_stable_for_the_same_name() -> None:
    assert squash_test_name("HbA1c (당화혈색소)") == squash_test_name("  hba1c  ")
