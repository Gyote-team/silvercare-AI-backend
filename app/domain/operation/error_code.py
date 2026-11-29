"""노션 FC-15 공통 오류 코드. 문서 분석·설명·채팅·비교가 함께 쓴다.

사용자에게 내려보내는 값은 이 코드와 user_message()뿐이다. 내부 예외 메시지,
모델 키, 문서 원문은 어디에도 담지 않는다.
"""

from enum import StrEnum

# 문구를 따로 두지 않은 코드에 쓰는 기본값.
_DEFAULT_USER_MESSAGE = "AI 처리 중 문제가 발생했습니다. 잠시 후 다시 시도해 주세요."


class AnalysisErrorCode(StrEnum):
    """실패 원인. 노션 FC-15 errorCode 전체 값이다.

    앞쪽은 문서 분석 파이프라인이 쓰는 값이고, 뒤쪽은 설명·채팅·비교가 함께 쓰는 값이다.
    """

    # 문서 분석 파이프라인
    OBJECT_FETCH_FAILED = "OBJECT_FETCH_FAILED"
    DOCUMENT_PAGE_SPLIT_FAILED = "DOCUMENT_PAGE_SPLIT_FAILED"
    VLM_TIMEOUT = "VLM_TIMEOUT"
    VLM_RATE_LIMIT = "VLM_RATE_LIMIT"
    STRUCTURE_VALIDATION_FAILED = "STRUCTURE_VALIDATION_FAILED"
    # 설명·채팅·비교 공통
    AI_TIMEOUT = "AI_TIMEOUT"
    AI_GENERATION_FAILED = "AI_GENERATION_FAILED"
    SOURCE_NOT_READY = "SOURCE_NOT_READY"
    ACCESS_DENIED = "ACCESS_DENIED"
    INVALID_QUESTION_TYPE = "INVALID_QUESTION_TYPE"
    UNIT_NOT_COMPARABLE = "UNIT_NOT_COMPARABLE"

    def user_message(self) -> str:
        """내부 정보가 없는 사용자 문구를 반환한다."""
        return _USER_MESSAGES.get(self, _DEFAULT_USER_MESSAGE)


class FailedStep(StrEnum):
    """실패한 단계. 노션 FC-15 failedStep 전체 값이다.

    앞쪽은 문서 분석 파이프라인의 단계이고, 뒤쪽은 설명·채팅·비교가 함께 쓰는 단계다.
    """

    # 문서 분석 파이프라인
    OBJECT_FETCH = "OBJECT_FETCH"
    PAGE_SPLIT = "PAGE_SPLIT"
    VLM_EXTRACTION = "VLM_EXTRACTION"
    STRUCTURE_VALIDATION = "STRUCTURE_VALIDATION"
    CHUNKING = "CHUNKING"
    # 설명·채팅·비교 공통
    INPUT_VALIDATION = "INPUT_VALIDATION"
    ACCESS_VALIDATION = "ACCESS_VALIDATION"
    DOCUMENT_SEARCH = "DOCUMENT_SEARCH"
    EXTRACTION = "EXTRACTION"
    AI_GENERATION = "AI_GENERATION"
    CITATION_MAPPING = "CITATION_MAPPING"
    RESULT_SAVE = "RESULT_SAVE"


# 재시도해도 결과가 달라지지 않는 오류. 이 코드로 들어온 재처리 요청은 거절한다.
NON_RETRYABLE_CODES = frozenset(
    {
        AnalysisErrorCode.ACCESS_DENIED,
        AnalysisErrorCode.INVALID_QUESTION_TYPE,
        AnalysisErrorCode.UNIT_NOT_COMPARABLE,
    }
)

_USER_MESSAGES: dict[AnalysisErrorCode, str] = {
    AnalysisErrorCode.OBJECT_FETCH_FAILED: (
        "문서 파일을 읽지 못했습니다. 잠시 후 다시 시도해 주세요."
    ),
    AnalysisErrorCode.DOCUMENT_PAGE_SPLIT_FAILED: (
        "문서를 페이지로 나누지 못했습니다. 다른 파일로 다시 올려 주세요."
    ),
    AnalysisErrorCode.VLM_TIMEOUT: (
        "문서 분석이 제한 시간을 넘었습니다. 잠시 후 다시 시도해 주세요."
    ),
    AnalysisErrorCode.VLM_RATE_LIMIT: (
        "요청이 많아 잠시 처리하지 못했습니다. 잠시 후 다시 시도해 주세요."
    ),
    AnalysisErrorCode.STRUCTURE_VALIDATION_FAILED: (
        "문서에서 항목을 정리하지 못했습니다. 원본 문서를 확인해 주세요."
    ),
    AnalysisErrorCode.AI_TIMEOUT: "AI 처리 중 일시적인 오류가 발생했습니다.",
    AnalysisErrorCode.AI_GENERATION_FAILED: (
        "AI가 답변을 만들지 못했습니다. 잠시 후 다시 시도해 주세요."
    ),
    AnalysisErrorCode.SOURCE_NOT_READY: (
        "원본 문서 분석이 끝나지 않았습니다. 분석이 끝난 뒤 다시 시도해 주세요."
    ),
    AnalysisErrorCode.ACCESS_DENIED: "이 자료를 볼 수 있는 권한이 없습니다.",
    AnalysisErrorCode.INVALID_QUESTION_TYPE: ("의료기록에서 확인할 수 있는 질문으로 바꿔 주세요."),
    AnalysisErrorCode.UNIT_NOT_COMPARABLE: "검사 단위가 달라 수치를 비교할 수 없습니다.",
}
