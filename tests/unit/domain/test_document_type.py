"""문서 유형 결정 규칙 테스트. 원문은 모두 합성 문장이다."""

import unicodedata

import pytest

from app.domain.document.document_type import (
    DecisionSource,
    DocumentTypeDecision,
    decide_document_type,
)
from app.domain.document.page_extraction import DocumentType, PageExtraction

LAB = DocumentType.LAB_RESULT
PRESCRIPTION = DocumentType.PRESCRIPTION
DIAGNOSIS = DocumentType.DIAGNOSIS
DISCHARGE = DocumentType.DISCHARGE_GUIDE
UNKNOWN = DocumentType.UNKNOWN
UNDECIDED = DocumentTypeDecision(UNKNOWN, 0.0, DecisionSource.NONE)


def decide(*pages: tuple[DocumentType, str]) -> DocumentTypeDecision:
    """(유형, 원문) 페이지들로 문서 유형을 정한다."""
    return decide_document_type(
        [
            PageExtraction(document_type=document_type, raw_text=raw_text, items=[])
            for document_type, raw_text in pages
        ]
    )


def decide_types(*types: DocumentType) -> DocumentTypeDecision:
    """원문에 낱말이 없는 페이지들로 문서 유형을 정한다."""
    return decide(*((document_type, "합성 원문") for document_type in types))


def decide_texts(*texts: str) -> DocumentTypeDecision:
    """모두 UNKNOWN인 페이지들로 문서 유형을 정한다."""
    return decide(*((UNKNOWN, text) for text in texts))


@pytest.mark.parametrize("document_type", [LAB, PRESCRIPTION, DIAGNOSIS, DISCHARGE])
@pytest.mark.parametrize("unknown_count", [0, 3])
def test_single_type(document_type: DocumentType, unknown_count: int) -> None:
    """유형이 하나뿐이면 UNKNOWN 페이지가 더 많아도 그 유형이다."""
    decision = decide_types(*[UNKNOWN] * unknown_count, document_type)

    assert decision == DocumentTypeDecision(document_type, 1.0, DecisionSource.VLM)


@pytest.mark.parametrize(
    ("types", "confidence"),
    [
        ((PRESCRIPTION, LAB, LAB), 2 / 3),
        ((LAB, UNKNOWN, PRESCRIPTION, UNKNOWN, LAB, UNKNOWN), 2 / 3),
        ((LAB, LAB, LAB, PRESCRIPTION, DIAGNOSIS), 3 / 5),
    ],
)
def test_majority(types: tuple[DocumentType, ...], confidence: float) -> None:
    """섞였으면 UNKNOWN이 아닌 페이지의 과반을 넘는 유형이다."""
    assert decide_types(*types) == DocumentTypeDecision(LAB, confidence, DecisionSource.VLM)


@pytest.mark.parametrize(
    "types",
    [
        (LAB, PRESCRIPTION),
        (LAB, LAB, PRESCRIPTION, PRESCRIPTION),
        (LAB, LAB, PRESCRIPTION, DIAGNOSIS),
        (LAB, PRESCRIPTION, DIAGNOSIS),
    ],
)
def test_no_majority_is_unknown(types: tuple[DocumentType, ...]) -> None:
    """동률이거나 가장 많아도 정확히 절반 이하면 UNKNOWN이다."""
    assert decide_types(*types) == UNDECIDED


def test_no_majority_does_not_use_keywords() -> None:
    """과반이 없을 때는 원문에 낱말이 있어도 규칙 보조를 쓰지 않는다."""
    assert decide((LAB, "처방전"), (PRESCRIPTION, "처방전")) == UNDECIDED


def test_vlm_type_wins_over_keywords() -> None:
    """VLM 유형이 하나라도 있으면 원문의 낱말은 보지 않는다."""
    decision = decide((LAB, "처방전"), (UNKNOWN, "진단서"))

    assert decision == DocumentTypeDecision(LAB, 1.0, DecisionSource.VLM)


@pytest.mark.parametrize(
    ("word", "document_type"),
    [
        ("검사결과", LAB),
        ("검사 결과", LAB),
        ("참고치", LAB),
        ("참고범위", LAB),
        ("처방전", PRESCRIPTION),
        ("복약안내", PRESCRIPTION),
        ("복약 안내", PRESCRIPTION),
        ("투약", PRESCRIPTION),
        ("진단서", DIAGNOSIS),
        ("소견서", DIAGNOSIS),
        ("퇴원", DISCHARGE),
        ("진료안내", DISCHARGE),
        ("진료 안내", DISCHARGE),
    ],
)
@pytest.mark.parametrize("form", ["NFC", "NFD"])
def test_keyword(word: str, document_type: DocumentType, form: str) -> None:
    """모두 UNKNOWN이면 낱말로 정한다. 자모가 풀린 글자도 같은 낱말로 본다."""
    decision = decide_texts("합성 원문", unicodedata.normalize(form, f"합성 {word} 원문"))

    assert decision == DocumentTypeDecision(document_type, 0.5, DecisionSource.RULE)


def test_same_type_keywords_on_many_pages() -> None:
    """같은 유형의 낱말은 여러 개여도 한 유형으로 본다."""
    decision = decide_texts("검사결과 참고치", "참고범위")

    assert decision == DocumentTypeDecision(LAB, 0.5, DecisionSource.RULE)


@pytest.mark.parametrize(
    "texts",
    [
        ("처방전 검사결과",),
        ("처방전", "검사결과"),
        ("합성 원문",),
        ("",),
        (),
        # 쪽 경계에 걸친 글자는 낱말이 아니다.
        ("합성 처방", "전 원문"),
    ],
)
def test_keywords_undecided(texts: tuple[str, ...]) -> None:
    """두 유형 이상 걸리거나 걸리는 낱말이 없으면 UNKNOWN이다."""
    assert decide_texts(*texts) == UNDECIDED
