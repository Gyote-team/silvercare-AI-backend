"""검사 단위를 검증하고, 사전 승인된 규칙이 있을 때만 값을 변환한다.

단위가 같을 때만 변화량을 계산한다. 단위가 다르면 아래 표에 있는 규칙만 적용하고,
표에 없으면 NOT_COMPARABLE로 두고 변화량을 내지 않는다.

표에는 **분석물과 무관하게 성립하는 배수 변환만** 넣는다. mg/dL ↔ mmol/L처럼
검사 항목마다 분자량이 필요한 변환은 넣지 않는다. 잘못된 수치를 보여주는 것보다
비교하지 않는 것이 낫다.
"""

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import StrEnum

# 변환 규칙이 바뀌면 이 버전을 올린다. 변환한 항목에 어느 규칙을 썼는지 남긴다.
UNIT_CONVERSION_RULE_VERSION = "unit-rules-v1"


class UnitStatus(StrEnum):
    """단위 검증 결과. FC-11-01-02 unitStatus."""

    VALID = "VALID"
    CONVERTED = "CONVERTED"
    NOT_COMPARABLE = "NOT_COMPARABLE"


class NotComparableReason(StrEnum):
    """비교하지 못한 이유. 사용자에게 그대로 보여줄 수 있는 분류다."""

    UNIT_MISSING = "UNIT_MISSING"
    UNIT_NOT_COMPARABLE = "UNIT_NOT_COMPARABLE"
    VALUE_NOT_NUMERIC = "VALUE_NOT_NUMERIC"


class ChangeType(StrEnum):
    """수치 변화 방향. 의학적 정상·비정상 판단은 내지 않는다."""

    INCREASED = "INCREASED"
    DECREASED = "DECREASED"
    UNCHANGED = "UNCHANGED"


# 단위 표기를 하나로 모으는 표. 전각·대소문자·공백을 정리한 뒤 찾는다.
_UNIT_ALIASES: dict[str, str] = {
    "%": "%",
    "percent": "%",
    "g/dl": "g/dL",
    "mg/dl": "mg/dL",
    "ug/dl": "ug/dL",
    "µg/dl": "ug/dL",
    "mcg/dl": "ug/dL",
    "ng/dl": "ng/dL",
    "g/l": "g/L",
    "mg/l": "mg/L",
    "ug/l": "ug/L",
    "µg/l": "ug/L",
    "ng/ml": "ng/mL",
    "pg/ml": "pg/mL",
    "u/l": "U/L",
    "iu/l": "IU/L",
    "miu/l": "mIU/L",
    "uiu/ml": "uIU/mL",
    "µiu/ml": "uIU/mL",
    "mmol/l": "mmol/L",
    "umol/l": "umol/L",
    "µmol/l": "umol/L",
    "meq/l": "mEq/L",
    "/ul": "/uL",
    "/µl": "/uL",
    "/mm3": "/uL",
    "cells/ul": "/uL",
    "10^3/ul": "10^3/uL",
    "10³/µl": "10^3/uL",
    "k/ul": "10^3/uL",
    "10^6/ul": "10^6/uL",
    "m/ul": "10^6/uL",
    "ml/min/1.73m2": "mL/min/1.73m2",
    "ml/min/1.73㎡": "mL/min/1.73m2",
}

# (출발 단위, 도착 단위) -> 곱할 배수. 분석물과 무관하게 성립하는 변환만 둔다.
_CONVERSIONS: dict[tuple[str, str], Decimal] = {
    ("g/dL", "mg/dL"): Decimal("1000"),
    ("mg/dL", "g/dL"): Decimal("0.001"),
    ("mg/dL", "ug/dL"): Decimal("1000"),
    ("ug/dL", "mg/dL"): Decimal("0.001"),
    ("g/L", "mg/L"): Decimal("1000"),
    ("mg/L", "g/L"): Decimal("0.001"),
    ("mg/L", "ug/L"): Decimal("1000"),
    ("ug/L", "mg/L"): Decimal("0.001"),
    ("ng/mL", "ug/L"): Decimal("1"),
    ("ug/L", "ng/mL"): Decimal("1"),
    ("mmol/L", "umol/L"): Decimal("1000"),
    ("umol/L", "mmol/L"): Decimal("0.001"),
    ("10^3/uL", "/uL"): Decimal("1000"),
    ("/uL", "10^3/uL"): Decimal("0.001"),
    ("10^6/uL", "/uL"): Decimal("1000000"),
    ("/uL", "10^6/uL"): Decimal("0.000001"),
    ("mIU/L", "uIU/mL"): Decimal("1"),
    ("uIU/mL", "mIU/L"): Decimal("1"),
}


@dataclass(frozen=True)
class UnitValidation:
    """단위 검증 결과. 원본 값은 손대지 않고 비교용 값만 따로 담는다.

    status가 NOT_COMPARABLE이면 comparison_* 와 difference, change_type은 모두 None이다.
    conversion_rule_version은 CONVERTED일 때만 채운다.
    """

    status: UnitStatus
    comparison_value_previous: Decimal | None = None
    comparison_value_current: Decimal | None = None
    comparison_unit: str | None = None
    difference: Decimal | None = None
    change_type: ChangeType | None = None
    conversion_rule_version: str | None = None
    not_comparable_reason: NotComparableReason | None = None


def canonical_unit(raw_unit: str | None) -> str | None:
    """단위 표기를 표준형으로 바꾼다. 비어 있으면 None이다."""
    if raw_unit is None:
        return None
    text = raw_unit.strip().replace(" ", "")
    if not text:
        return None
    return _UNIT_ALIASES.get(text.lower(), text)


def parse_value(raw_value: str | None) -> Decimal | None:
    """수치 문자열을 Decimal로 바꾼다. 수가 아니면 None이다.

    부등호·범위 표기("<0.1", "6.2-6.5")는 정확한 수가 아니므로 받지 않는다.
    """
    if raw_value is None:
        return None
    text = raw_value.strip().replace(",", "")
    if not text:
        return None
    try:
        value = Decimal(text)
    except (InvalidOperation, ValueError):
        return None
    return None if not value.is_finite() else value


def validate_units(
    previous_value: str | None,
    previous_unit: str | None,
    current_value: str | None,
    current_unit: str | None,
) -> UnitValidation:
    """두 값의 단위를 검증하고 가능한 경우에만 변화량을 계산한다.

    단위가 같으면 VALID, 승인된 규칙으로 맞출 수 있으면 CONVERTED다. 단위가 없거나
    규칙이 없거나 값이 수가 아니면 NOT_COMPARABLE이고 변화량을 내지 않는다.
    """
    previous = parse_value(previous_value)
    current = parse_value(current_value)
    if previous is None or current is None:
        return _not_comparable(NotComparableReason.VALUE_NOT_NUMERIC)

    previous_canonical = canonical_unit(previous_unit)
    current_canonical = canonical_unit(current_unit)
    if previous_canonical is None or current_canonical is None:
        return _not_comparable(NotComparableReason.UNIT_MISSING)

    if previous_canonical == current_canonical:
        return _comparable(
            UnitStatus.VALID, previous, current, current_canonical, rule_version=None
        )

    factor = _CONVERSIONS.get((previous_canonical, current_canonical))
    if factor is None:
        return _not_comparable(NotComparableReason.UNIT_NOT_COMPARABLE)
    # 현재 단위를 기준으로 맞춘다. 원본 값은 호출한 쪽이 그대로 보존한다.
    return _comparable(
        UnitStatus.CONVERTED,
        previous * factor,
        current,
        current_canonical,
        rule_version=UNIT_CONVERSION_RULE_VERSION,
    )


def _comparable(
    status: UnitStatus,
    previous: Decimal,
    current: Decimal,
    unit: str,
    *,
    rule_version: str | None,
) -> UnitValidation:
    difference = current - previous
    if difference > 0:
        change = ChangeType.INCREASED
    elif difference < 0:
        change = ChangeType.DECREASED
    else:
        change = ChangeType.UNCHANGED
    return UnitValidation(
        status=status,
        comparison_value_previous=previous,
        comparison_value_current=current,
        comparison_unit=unit,
        difference=difference,
        change_type=change,
        conversion_rule_version=rule_version,
    )


def _not_comparable(reason: NotComparableReason) -> UnitValidation:
    return UnitValidation(status=UnitStatus.NOT_COMPARABLE, not_comparable_reason=reason)
