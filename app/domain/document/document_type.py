"""페이지별 문서 종류를 모아 문서 하나의 종류를 정하는 규칙."""

import unicodedata
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass
from enum import StrEnum

from app.domain.document.page_extraction import DocumentType, PageExtraction

RULE_CONFIDENCE = 0.5

# VLM이 모든 페이지를 UNKNOWN으로 봤을 때만 쓰는 낱말.
_KEYWORDS: dict[DocumentType, tuple[str, ...]] = {
    DocumentType.LAB_RESULT: ("검사결과", "검사 결과", "참고치", "참고범위"),
    DocumentType.PRESCRIPTION: ("처방전", "복약안내", "복약 안내", "투약"),
    DocumentType.DIAGNOSIS: ("진단서", "소견서"),
    DocumentType.DISCHARGE_GUIDE: ("퇴원", "진료안내", "진료 안내"),
}


class DecisionSource(StrEnum):
    """문서 종류를 무엇으로 정했는지. 로그에만 남긴다."""

    VLM = "VLM"
    RULE = "RULE"
    NONE = "NONE"


@dataclass(frozen=True)
class DocumentTypeDecision:
    """문서 하나의 종류와 결정에 쓴 비율. UNKNOWN이면 비율은 0이다."""

    document_type: DocumentType
    confidence: float
    source: DecisionSource


_UNDECIDED = DocumentTypeDecision(DocumentType.UNKNOWN, 0.0, DecisionSource.NONE)


def decide_document_type(pages: Collection[PageExtraction]) -> DocumentTypeDecision:
    """추출에 성공한 페이지들로 문서의 종류를 정한다.

    UNKNOWN이 아닌 페이지의 과반이 같은 종류면 그 종류이고, 과반이 없으면 UNKNOWN이다.
    모든 페이지가 UNKNOWN일 때만 원문의 낱말로 판별한다.
    """
    counts = Counter(
        page.document_type for page in pages if page.document_type is not DocumentType.UNKNOWN
    )
    if not counts:
        return _decide_by_keywords(pages)
    document_type, count = counts.most_common(1)[0]
    total = counts.total()
    if count * 2 <= total:
        return _UNDECIDED
    return DocumentTypeDecision(document_type, count / total, DecisionSource.VLM)


def _decide_by_keywords(pages: Collection[PageExtraction]) -> DocumentTypeDecision:
    # 페이지마다 따로 찾는다. 이어 붙이면 앞 쪽의 끝과 뒤 쪽의 처음이 한 낱말로 잡힐 수 있다.
    texts = [unicodedata.normalize("NFKC", page.raw_text) for page in pages]
    matched = [
        document_type
        for document_type, words in _KEYWORDS.items()
        if any(word in text for text in texts for word in words)
    ]
    if len(matched) != 1:
        return _UNDECIDED
    return DocumentTypeDecision(matched[0], RULE_CONFIDENCE, DecisionSource.RULE)
