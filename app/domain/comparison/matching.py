"""이전 방문과 현재 방문의 검사 항목에서 같은 검사끼리 짝을 짓는다.

표준 이름이 같은 것만 짝으로 본다. 한쪽에 같은 표준 이름이 둘 이상 있으면 어느 것과
비교해야 하는지 알 수 없으므로 짝으로 만들지 않고 UNMATCHED로 둔다. 비슷한 이름은
글자 유사도로 한 번 더 보지만, 기준을 넘지 못하면 역시 UNMATCHED다.

같은 검사라고 단정하지 못한 항목을 자동으로 비교하면 사용자가 다른 검사의 변화를
자기 수치로 읽게 된다. 그래서 확실하지 않으면 비교하지 않는다.

현재 항목 하나는 짝 하나에만 쓴다. 한 번 측정한 수치에 서로 다른 이전 수치가 붙어
변화량이 두 개 생기면, 둘 중 하나는 반드시 틀린 값이다.
"""

from dataclasses import dataclass
from decimal import Decimal
from difflib import SequenceMatcher
from enum import StrEnum
from uuid import UUID

from app.domain.comparison.normalization import (
    is_known_test,
    is_standard_name,
    normalize_test_name,
    squash_test_name,
)

# 이 값 아래의 신뢰도는 같은 검사라고 보지 않는다.
MATCH_CONFIDENCE_THRESHOLD = Decimal("0.90")
# 표준 이름 표에 있는 검사가 정확히 같은 이름으로 모였을 때의 신뢰도.
_KNOWN_EXACT_CONFIDENCE = Decimal("0.99")
# 표에 없는 이름이 정확히 같은 글자로 모였을 때의 신뢰도.
_UNKNOWN_EXACT_CONFIDENCE = Decimal("0.92")
# 글자 유사도로만 짝을 지을 때 넘어야 하는 기준. 정확히 같은 경우보다 엄격하게 둔다.
_FUZZY_CONFIDENCE_THRESHOLD = Decimal("0.95")


class MatchStatus(StrEnum):
    """매칭 결과. FC-11-01-01 matchStatus."""

    MATCHED = "MATCHED"
    UNMATCHED = "UNMATCHED"


class UnmatchedReason(StrEnum):
    """짝을 짓지 못한 이유."""

    NO_COUNTERPART = "NO_COUNTERPART"
    AMBIGUOUS_CANDIDATE = "AMBIGUOUS_CANDIDATE"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    NAME_MISSING = "NAME_MISSING"


@dataclass(frozen=True)
class ComparisonCandidate:
    """비교 대상이 될 수 있는 검사 항목 하나. extracted_items 한 행에서 온다."""

    source_item_id: UUID
    document_id: UUID
    raw_name: str | None
    raw_value: str | None
    unit: str | None
    source_text: str
    page_no: int | None


@dataclass(frozen=True)
class ComparisonMatch:
    """짝 하나. UNMATCHED면 previous나 current 한쪽이 없을 수 있다."""

    test_name: str
    match_status: MatchStatus
    match_confidence: Decimal | None
    previous: ComparisonCandidate | None
    current: ComparisonCandidate | None
    unmatched_reason: UnmatchedReason | None = None


def match_tests(
    previous: list[ComparisonCandidate], current: list[ComparisonCandidate]
) -> list[ComparisonMatch]:
    """양쪽 항목을 표준 이름으로 묶어 짝을 짓는다.

    결과는 검사 이름 순으로 정렬해 돌려준다. 어느 쪽에도 짝이 없는 항목도 UNMATCHED로
    남겨, 비교하지 못한 항목 수를 셀 수 있게 한다.
    """
    previous_groups = _group_by_name(previous)
    current_groups = _group_by_name(current)

    matches: list[ComparisonMatch] = []
    matches.extend(_unnamed(previous, current))

    # 정확히 같은 이름을 먼저 전부 예약한다. 유사도 매칭을 섞어 돌리면, 앞서
    # 처리된 이름이 유사도로 집어간 현재 항목을 뒤의 정확 일치가 다시 집어
    # 한 번 측정한 수치에 서로 다른 이전 수치가 붙을 수 있다.
    used_current: set[str] = set()
    exact_names = [name for name in sorted(previous_groups) if name in current_groups]
    for name in exact_names:
        used_current.add(name)
        matches.append(_pair(name, previous_groups[name], current_groups[name]))

    # 남은 이름만 글자 유사도로 한 번 더 찾아본다. 이미 쓴 현재 항목은 제외된다.
    for name in sorted(previous_groups):
        if name in exact_names:
            continue
        previous_items = previous_groups[name]
        candidate = _closest(name, current_groups, used_current)
        if candidate is None:
            matches.append(_single(name, previous_items, side="previous"))
            continue
        candidate_name, confidence = candidate
        used_current.add(candidate_name)
        matches.append(
            _pair(name, previous_items, current_groups[candidate_name], confidence=confidence)
        )

    for name in sorted(set(current_groups) - used_current):
        matches.append(_single(name, current_groups[name], side="current"))
    return sorted(matches, key=lambda match: match.test_name)


def _group_by_name(items: list[ComparisonCandidate]) -> dict[str, list[ComparisonCandidate]]:
    groups: dict[str, list[ComparisonCandidate]] = {}
    for item in items:
        name = normalize_test_name(item.raw_name)
        if name is None:
            continue
        groups.setdefault(name, []).append(item)
    return groups


def _unnamed(
    previous: list[ComparisonCandidate], current: list[ComparisonCandidate]
) -> list[ComparisonMatch]:
    """검사명이 없는 항목은 짝을 지을 수 없으므로 그대로 UNMATCHED로 남긴다."""
    matches: list[ComparisonMatch] = []
    for item in previous:
        if normalize_test_name(item.raw_name) is None:
            matches.append(_nameless(item, side="previous"))
    for item in current:
        if normalize_test_name(item.raw_name) is None:
            matches.append(_nameless(item, side="current"))
    return matches


def _nameless(item: ComparisonCandidate, *, side: str) -> ComparisonMatch:
    return ComparisonMatch(
        test_name=(item.raw_name or "").strip() or "(이름 없음)",
        match_status=MatchStatus.UNMATCHED,
        match_confidence=None,
        previous=item if side == "previous" else None,
        current=item if side == "current" else None,
        unmatched_reason=UnmatchedReason.NAME_MISSING,
    )


def _pair(
    name: str,
    previous_items: list[ComparisonCandidate],
    current_items: list[ComparisonCandidate],
    *,
    confidence: Decimal | None = None,
) -> ComparisonMatch:
    """한쪽에 후보가 둘 이상이면 어느 것인지 단정하지 않고 UNMATCHED로 둔다."""
    if len(previous_items) > 1 or len(current_items) > 1:
        return ComparisonMatch(
            test_name=name,
            match_status=MatchStatus.UNMATCHED,
            match_confidence=None,
            previous=previous_items[0],
            current=current_items[0],
            unmatched_reason=UnmatchedReason.AMBIGUOUS_CANDIDATE,
        )
    resolved = confidence if confidence is not None else _exact_confidence(previous_items[0])
    if resolved < MATCH_CONFIDENCE_THRESHOLD:
        return ComparisonMatch(
            test_name=name,
            match_status=MatchStatus.UNMATCHED,
            match_confidence=resolved,
            previous=previous_items[0],
            current=current_items[0],
            unmatched_reason=UnmatchedReason.LOW_CONFIDENCE,
        )
    return ComparisonMatch(
        test_name=name,
        match_status=MatchStatus.MATCHED,
        match_confidence=resolved,
        previous=previous_items[0],
        current=current_items[0],
    )


def _exact_confidence(item: ComparisonCandidate) -> Decimal:
    return _KNOWN_EXACT_CONFIDENCE if is_known_test(item.raw_name) else _UNKNOWN_EXACT_CONFIDENCE


def _single(name: str, items: list[ComparisonCandidate], *, side: str) -> ComparisonMatch:
    return ComparisonMatch(
        test_name=name,
        match_status=MatchStatus.UNMATCHED,
        match_confidence=None,
        previous=items[0] if side == "previous" else None,
        current=items[0] if side == "current" else None,
        unmatched_reason=UnmatchedReason.NO_COUNTERPART,
    )


def _closest(
    name: str, current_groups: dict[str, list[ComparisonCandidate]], used: set[str]
) -> tuple[str, Decimal] | None:
    """글자 유사도가 기준을 넘는 후보가 **하나일 때만** 돌려준다.

    표준 이름끼리는 유사도를 보지 않는다. 표에 올라 있는 두 검사는 이름이 달라지는
    순간 다른 검사이고, 글자는 한 자만 달라도 된다. LDL_CHOLESTEROL과
    HDL_CHOLESTEROL의 글자 유사도는 0.93이지만 둘은 완전히 다른 검사다.

    같은 점수의 후보가 둘 이상이면 어느 것인지 단정할 수 없으므로 없는 것으로 본다.
    """
    if is_standard_name(name):
        return None
    scored: list[tuple[Decimal, str]] = []
    for candidate in current_groups:
        if candidate in used or is_standard_name(candidate):
            continue
        ratio = SequenceMatcher(None, squash_test_name(name), squash_test_name(candidate)).ratio()
        score = Decimal(str(round(ratio, 2)))
        if score >= _FUZZY_CONFIDENCE_THRESHOLD:
            scored.append((score, candidate))
    if not scored:
        return None
    best = max(score for score, _ in scored)
    tied = [candidate for score, candidate in scored if score == best]
    if len(tied) != 1:
        return None
    return tied[0], best
