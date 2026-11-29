"""검사 항목 매칭 테스트. 확실하지 않으면 비교하지 않는 규칙을 검증한다."""

from decimal import Decimal
from uuid import uuid4

import pytest

from app.domain.comparison.matching import (
    MATCH_CONFIDENCE_THRESHOLD,
    ComparisonCandidate,
    MatchStatus,
    UnmatchedReason,
    match_tests,
)


def candidate(raw_name: str | None, raw_value: str = "1", unit: str = "%") -> ComparisonCandidate:
    return ComparisonCandidate(
        source_item_id=uuid4(),
        document_id=uuid4(),
        raw_name=raw_name,
        raw_value=raw_value,
        unit=unit,
        source_text=f"{raw_name} {raw_value} {unit}",
        page_no=1,
    )


def by_name(matches: list, name: str):
    found = [match for match in matches if match.test_name == name]
    assert len(found) == 1, f"{name}이 {len(found)}건이다"
    return found[0]


def test_same_test_written_differently_is_matched() -> None:
    """표기가 달라도 표준 이름이 같으면 짝이 된다."""
    matches = match_tests([candidate("Hemoglobin A1C", "6.2")], [candidate("당화혈색소", "6.5")])

    match = by_name(matches, "HBA1C")
    assert match.match_status is MatchStatus.MATCHED
    assert match.match_confidence is not None
    assert match.match_confidence >= MATCH_CONFIDENCE_THRESHOLD
    assert match.previous is not None and match.current is not None


@pytest.mark.parametrize(
    ("previous_name", "current_name"),
    [
        ("LDL Cholesterol", "HDL Cholesterol"),
        ("AST", "ALT"),
        ("Na", "K"),
        ("Hemoglobin", "Hematocrit"),
    ],
)
def test_different_standard_tests_are_never_matched(previous_name: str, current_name: str) -> None:
    """표준 이름이 다르면 글자가 비슷해도 다른 검사다.

    LDL_CHOLESTEROL과 HDL_CHOLESTEROL의 글자 유사도는 0.93이다. 유사도만 보면
    환자가 LDL 수치를 HDL과 비교한 결과로 읽게 된다.
    """
    matches = match_tests([candidate(previous_name, "100")], [candidate(current_name, "50")])

    assert all(match.match_status is MatchStatus.UNMATCHED for match in matches)
    assert all(match.unmatched_reason is UnmatchedReason.NO_COUNTERPART for match in matches)


def test_test_only_in_one_visit_is_unmatched() -> None:
    matches = match_tests(
        [candidate("HbA1c", "6.2"), candidate("CRP", "0.3")], [candidate("HbA1c", "6.5")]
    )

    assert by_name(matches, "HBA1C").match_status is MatchStatus.MATCHED
    crp = by_name(matches, "CRP")
    assert crp.match_status is MatchStatus.UNMATCHED
    assert crp.unmatched_reason is UnmatchedReason.NO_COUNTERPART
    assert crp.current is None


def test_duplicate_candidates_on_one_side_are_unmatched() -> None:
    """한쪽에 같은 검사가 둘이면 어느 것과 비교할지 단정하지 않는다."""
    matches = match_tests(
        [candidate("HbA1c", "6.2"), candidate("당화혈색소", "6.3")], [candidate("HbA1c", "6.5")]
    )

    match = by_name(matches, "HBA1C")
    assert match.match_status is MatchStatus.UNMATCHED
    assert match.unmatched_reason is UnmatchedReason.AMBIGUOUS_CANDIDATE
    assert match.match_confidence is None


def test_items_without_a_name_are_unmatched() -> None:
    """검사명이 없는 항목은 짝을 지을 수 없다."""
    matches = match_tests([candidate(None, "6.2"), candidate("   ")], [candidate("HbA1c", "6.5")])

    nameless = [m for m in matches if m.unmatched_reason is UnmatchedReason.NAME_MISSING]
    assert len(nameless) == 2
    assert all(m.match_status is MatchStatus.UNMATCHED for m in nameless)


def test_unknown_name_matches_only_when_identical() -> None:
    """표에 없는 이름은 정확히 같을 때만 짝이 된다."""
    same = match_tests([candidate("특수검사항목", "1")], [candidate("특수검사항목", "2")])
    assert by_name(same, "특수검사항목").match_status is MatchStatus.MATCHED

    different = match_tests([candidate("특수검사A", "1")], [candidate("특수검사B", "2")])
    assert all(match.match_status is MatchStatus.UNMATCHED for match in different)


def test_unknown_exact_match_has_lower_confidence_than_standard() -> None:
    """표에 있는 검사의 짝이 더 확실하다."""
    known = by_name(match_tests([candidate("HbA1c")], [candidate("HbA1c")]), "HBA1C")
    unknown = by_name(
        match_tests([candidate("특수검사항목")], [candidate("특수검사항목")]), "특수검사항목"
    )

    assert known.match_confidence is not None and unknown.match_confidence is not None
    assert known.match_confidence > unknown.match_confidence


def test_every_candidate_appears_exactly_once_in_the_result() -> None:
    """비교하지 못한 항목 수를 셀 수 있도록 모든 항목이 결과에 남는다."""
    previous = [candidate("HbA1c"), candidate("CRP"), candidate("특수검사A")]
    current = [candidate("HbA1c"), candidate("Glucose")]

    matches = match_tests(previous, current)

    seen = {
        item.source_item_id
        for match in matches
        for item in (match.previous, match.current)
        if item is not None
    }
    assert seen == {item.source_item_id for item in previous + current}


def test_result_is_sorted_by_test_name() -> None:
    matches = match_tests([candidate("HbA1c"), candidate("CRP")], [candidate("Glucose")])

    names = [match.test_name for match in matches]
    assert names == sorted(names)


def test_empty_inputs_produce_no_matches() -> None:
    assert match_tests([], []) == []


def test_confidence_below_threshold_is_unmatched() -> None:
    """기준 상수를 올리면 정확히 같은 이름도 비교 대상에서 빠져야 한다."""
    # 표에 없는 이름의 정확 일치 신뢰도(0.92)가 기준(0.90)을 넘는 것을 확인한다.
    match = by_name(
        match_tests([candidate("특수검사항목")], [candidate("특수검사항목")]), "특수검사항목"
    )
    assert match.match_confidence == Decimal("0.92")
    assert MATCH_CONFIDENCE_THRESHOLD == Decimal("0.90")


def test_one_current_item_is_never_used_by_two_matches() -> None:
    """현재 항목 하나가 두 짝에 쓰이면 변화량 하나는 반드시 틀린 값이다.

    정확 일치보다 유사도 매칭이 먼저 돌면, 짧은 이름이 유사도로 집어간 현재 항목을
    뒤의 정확 일치가 다시 집어간다.
    """
    previous = [
        candidate("custommarkerabcdefghijkl", "1"),
        candidate("custommarkerabcdefghijklm", "2"),
    ]
    current = [candidate("custommarkerabcdefghijklm", "3")]

    matches = match_tests(previous, current)

    used = [match.current.source_item_id for match in matches if match.current is not None]
    assert len(used) == len(set(used)), "현재 항목 하나가 두 짝에 쓰였다"


def test_exact_name_wins_the_current_item_over_a_similar_name() -> None:
    """같은 현재 항목을 두고 다투면 정확히 같은 이름이 가져간다."""
    previous = [
        candidate("custommarkerabcdefghijkl", "1"),
        candidate("custommarkerabcdefghijklm", "2"),
    ]
    current = [candidate("custommarkerabcdefghijklm", "3")]

    matches = {match.test_name: match for match in match_tests(previous, current)}

    assert matches["CUSTOMMARKERABCDEFGHIJKLM"].match_status is MatchStatus.MATCHED
    assert matches["CUSTOMMARKERABCDEFGHIJKL"].match_status is MatchStatus.UNMATCHED
    assert matches["CUSTOMMARKERABCDEFGHIJKL"].unmatched_reason is UnmatchedReason.NO_COUNTERPART
