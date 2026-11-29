"""AI 작업의 실행 상태와 결과 완성도. 팀 기준(status값.html)에서 두 축을 분리한다.

jobStatus는 실행 자체가 어떻게 끝났는지, resultStatus는 그 결과가 쓸 만한지를 말한다.
근거가 부족한 경우는 실행이 실패한 것이 아니므로 jobStatus=SUCCEEDED에
resultStatus=INSUFFICIENT로 둔다.
"""

from enum import StrEnum


class JobStatus(StrEnum):
    """실행 자체의 상태. Spring AiJobStatus와 같은 값을 쓴다."""

    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELED = "CANCELED"

    @property
    def is_terminal(self) -> bool:
        """더 이상 진행되지 않는 상태인지 알려준다."""
        return self in (JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELED)


class ResultStatus(StrEnum):
    """결과의 완성도. NEEDS_REVIEW는 문서 상태값이므로 여기에 넣지 않는다."""

    COMPLETE = "COMPLETE"
    PARTIAL = "PARTIAL"
    INSUFFICIENT = "INSUFFICIENT"


class OperationType(StrEnum):
    """상태를 추적하는 AI 작업의 종류. FC-15 operationType."""

    DOCUMENT_EXPLANATION = "DOCUMENT_EXPLANATION"
    RESULT_DOCUMENT = "RESULT_DOCUMENT"
    COMPARISON = "COMPARISON"


class MissingEvidenceType(StrEnum):
    """근거 부족의 종류. 실제로 보유하지 않은 자료만 담는다(FC-10-02-02)."""

    PREVIOUS_VISIT = "PREVIOUS_VISIT"
    LAB_RESULT = "LAB_RESULT"
    PRESCRIPTION = "PRESCRIPTION"
    DIAGNOSIS = "DIAGNOSIS"
    HEALTH_RECORD = "HEALTH_RECORD"
