"""추출 항목에서 할 일 후보를 만드는 규칙. 승인·거절과 일정 등록은 Spring이 한다."""

import re
import unicodedata
from dataclasses import dataclass
from enum import StrEnum

from app.domain.document.page_extraction import ExtractedItem, ExtractedItemType

# action_items.title VARCHAR(200)과 같다.
TITLE_MAX_LENGTH = 200
MEDICATION_GUIDE = "복용 시간은 승인할 때 입력해 주세요"

# CT·MRI는 다른 영어 낱말의 일부(doctor, OCT)를 잡지 않게 앞뒤가 영문자가 아닐 때만 맞춘다.
_TEST_WORDS = re.compile(
    r"검사|채혈|촬영|초음파|내시경|엑스레이|혈액|소변|조직"
    r"|(?<![a-z])(?:ct|mri|x[-‐–\s]?ray)(?![a-z])",
    re.IGNORECASE,
)
_REPEAT_WORDS = re.compile(
    r"매일|하루|마다|식전|식후|꾸준히|정기적으로|[일주]\s*\d+\s*회", re.ASCII
)


class ActionItemType(StrEnum):
    """할 일 후보 종류. action_items.type의 CHECK 제약 값과 같다."""

    MEDICATION = "MEDICATION"
    REVISIT = "REVISIT"
    TEST = "TEST"
    CAUTION = "CAUTION"
    OTHER = "OTHER"


class ApprovalStatus(StrEnum):
    """할 일 후보의 승인 상태. action_items.approval_status의 CHECK 제약 값과 같다."""

    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    CANCELED = "CANCELED"


@dataclass(frozen=True)
class ActionItemCandidate:
    """할 일 후보 하나의 내용. due_at은 근거 없이 시간을 만들지 않으려고 두지 않는다."""

    type: ActionItemType
    title: str
    description: str
    confidence: float | None


def create_candidate(item: ExtractedItem) -> ActionItemCandidate | None:
    """항목 하나로 후보를 만든다. 만들 대상이 아니거나 제목이 비면 None이다.

    일정의 normalized_value는 normalize_schedule이 환산한 날짜이고, 환산에 실패했으면 None이다.
    """
    description = item.source_text
    if item.item_type is ExtractedItemType.MEDICATION:
        action_type = ActionItemType.MEDICATION
        # raw_value는 용법이 없을 때 원문이 들어가는 칸이라 제목에 쓰지 않는다.
        names = (_strip(item.normalized_name), _strip(item.normalized_value))
        title = " ".join(name for name in names if name)
        description = f"{description}\n{MEDICATION_GUIDE}"
    elif item.item_type is ExtractedItemType.SCHEDULE:
        is_test = _contains(_TEST_WORDS, item)
        action_type = ActionItemType.TEST if is_test else ActionItemType.REVISIT
        due_date = item.normalized_value
        if due_date:
            description = f"{description}\n예정일: {due_date}"
        elif not is_test:
            # 재진은 날짜를 환산했을 때만 만든다.
            return None
        title = _strip(item.normalized_name) or _strip(item.raw_value) or _strip(item.source_text)
    elif item.item_type is ExtractedItemType.CAUTION and _contains(_REPEAT_WORDS, item):
        action_type = ActionItemType.CAUTION
        title = _strip(item.raw_value) or _strip(item.source_text)
    else:
        return None
    if not title:
        return None
    return ActionItemCandidate(
        type=action_type,
        title=title[:TITLE_MAX_LENGTH].rstrip(),
        description=description,
        confidence=_valid_confidence(item.confidence),
    )


def _contains(words: re.Pattern[str], item: ExtractedItem) -> bool:
    # 칸마다 따로 찾는다. 이어 붙이면 앞 칸의 끝과 뒤 칸의 처음이 한 낱말로 잡힐 수 있다.
    return any(
        words.search(unicodedata.normalize("NFKC", text))
        for text in (item.normalized_name, item.raw_value, item.source_text)
        if text
    )


def _strip(text: str | None) -> str:
    return (text or "").strip()


def _valid_confidence(confidence: float | None) -> float | None:
    # NaN은 비교가 거짓이라 함께 걸러진다.
    return confidence if confidence is not None and 0 <= confidence <= 1 else None
