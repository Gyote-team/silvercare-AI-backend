"""검사 단위 검증·변환 테스트."""

from decimal import Decimal

import pytest

from app.domain.comparison.unit_validation import (
    UNIT_CONVERSION_RULE_VERSION,
    ChangeType,
    NotComparableReason,
    UnitStatus,
    canonical_unit,
    parse_value,
    validate_units,
)


def test_same_unit_is_valid_and_computes_difference() -> None:
    result = validate_units("6.2", "%", "6.5", "%")

    assert result.status is UnitStatus.VALID
    assert result.difference == Decimal("0.3")
    assert result.change_type is ChangeType.INCREASED
    assert result.comparison_unit == "%"
    # 변환하지 않았으므로 규칙 버전을 남기지 않는다.
    assert result.conversion_rule_version is None


@pytest.mark.parametrize(
    ("previous_unit", "current_unit"),
    [(" % ", "percent"), ("MG/DL", "mg/dl"), ("µg/dL", "ug/dl"), ("/mm3", "/uL")],
)
def test_unit_spelling_differences_are_still_the_same_unit(
    previous_unit: str, current_unit: str
) -> None:
    """표기만 다른 단위는 변환이 아니라 같은 단위다."""
    result = validate_units("1", previous_unit, "2", current_unit)

    assert result.status is UnitStatus.VALID
    assert result.conversion_rule_version is None


def test_decrease_and_no_change_are_distinguished() -> None:
    assert validate_units("6.5", "%", "6.2", "%").change_type is ChangeType.DECREASED
    assert validate_units("6.2", "%", "6.2", "%").change_type is ChangeType.UNCHANGED


def test_approved_conversion_keeps_both_values_and_rule_version() -> None:
    """승인된 규칙으로 변환하면 규칙 버전을 남긴다."""
    result = validate_units("1.2", "g/dL", "1300", "mg/dL")

    assert result.status is UnitStatus.CONVERTED
    assert result.conversion_rule_version == UNIT_CONVERSION_RULE_VERSION
    assert result.comparison_value_previous == Decimal("1200.000")
    assert result.comparison_value_current == Decimal("1300")
    assert result.comparison_unit == "mg/dL"
    assert result.difference == Decimal("100.000")


def test_cell_count_conversion() -> None:
    result = validate_units("7.5", "10^3/uL", "7000", "/uL")

    assert result.status is UnitStatus.CONVERTED
    assert result.comparison_value_previous == Decimal("7500.000")
    assert result.difference == Decimal("-500.000")


def test_molar_conversion_is_not_approved() -> None:
    """mg/dL과 mmol/L 변환은 검사마다 분자량이 필요하므로 하지 않는다."""
    result = validate_units("100", "mg/dL", "5.5", "mmol/L")

    assert result.status is UnitStatus.NOT_COMPARABLE
    assert result.not_comparable_reason is NotComparableReason.UNIT_NOT_COMPARABLE
    assert result.difference is None
    assert result.change_type is None
    assert result.conversion_rule_version is None


@pytest.mark.parametrize("missing_unit", [None, "", "   "])
def test_missing_unit_is_not_comparable(missing_unit: str | None) -> None:
    result = validate_units("6.2", missing_unit, "6.5", "%")

    assert result.status is UnitStatus.NOT_COMPARABLE
    assert result.not_comparable_reason is NotComparableReason.UNIT_MISSING
    assert result.difference is None


@pytest.mark.parametrize("raw_value", ["<0.1", ">100", "6.2-6.5", "음성", "", "abc", None])
def test_non_numeric_value_is_not_comparable(raw_value: str | None) -> None:
    """부등호·범위·문자 값은 정확한 수가 아니므로 변화량을 내지 않는다."""
    result = validate_units(raw_value, "mg/dL", "0.3", "mg/dL")

    assert result.status is UnitStatus.NOT_COMPARABLE
    assert result.not_comparable_reason is NotComparableReason.VALUE_NOT_NUMERIC
    assert result.difference is None


def test_thousands_separator_is_accepted() -> None:
    result = validate_units("1,200", "mg/dL", "1,300", "mg/dL")

    assert result.status is UnitStatus.VALID
    assert result.difference == Decimal("100")


def test_unknown_but_identical_unit_is_comparable() -> None:
    """표에 없는 단위라도 양쪽이 같으면 같은 척도이므로 비교할 수 있다."""
    result = validate_units("5", "widget", "7", "widget")

    assert result.status is UnitStatus.VALID
    assert result.comparison_unit == "widget"


def test_not_comparable_never_carries_difference() -> None:
    """NOT_COMPARABLE 결과에는 비교용 값이 하나도 남지 않는다."""
    result = validate_units("100", "mg/dL", "5.5", "mmol/L")

    assert result.comparison_value_previous is None
    assert result.comparison_value_current is None
    assert result.comparison_unit is None


@pytest.mark.parametrize("raw_value", ["Infinity", "-Infinity", "NaN"])
def test_non_finite_values_are_rejected(raw_value: str) -> None:
    """Decimal이 받아들이는 무한·NaN 표기도 수치로 보지 않는다."""
    assert parse_value(raw_value) is None


def test_canonical_unit_of_blank_is_none() -> None:
    assert canonical_unit(None) is None
    assert canonical_unit("   ") is None
