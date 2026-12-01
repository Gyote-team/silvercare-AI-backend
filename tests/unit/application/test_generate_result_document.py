import json
from uuid import uuid4

from app.application.ports.chunk_evidence_retriever import RetrievedChunk
from app.application.ports.text_embedder import EmbeddingError, EmbeddingErrorCode
from app.application.use_cases.generate_result_document import GenerateResultDocumentUseCase
from app.contracts.ai_result_document import (
    AnswerSentence,
    EvidenceSource,
    GeneratedAnswer,
    GenerateResultDocumentRequest,
    LlmUsage,
    QuestionType,
)
from app.domain.ai_result.error import AiResultErrorCode, AiResultGenerationError


class FakeLlm:
    """검증 가능한 고정 LLM 응답을 반환한다."""

    def __init__(self, answer: GeneratedAnswer) -> None:
        self.answer = answer

    def generate_grounded_answer(self, system_prompt: str, user_prompt: str) -> GeneratedAnswer:
        """테스트용 생성 결과를 반환한다."""
        return self.answer


class FailingLlm:
    """정규화된 LLM 생성 오류를 발생시킨다."""

    def generate_grounded_answer(self, system_prompt: str, user_prompt: str) -> GeneratedAnswer:
        """AI 공급자 시간 초과를 흉내 낸다."""
        raise AiResultGenerationError(AiResultErrorCode.AI_TIMEOUT, retryable=True)


class UsageLlm(FakeLlm):
    def generate_grounded_answer(self, system_prompt: str, user_prompt: str):
        return self.answer, LlmUsage(
            model="test", input_tokens=10, output_tokens=5, total_tokens=15
        )


class PromptAwareLlm:
    def __init__(self) -> None:
        self.evidence = []

    def generate_grounded_answer(self, system_prompt: str, user_prompt: str):
        self.evidence = json.loads(user_prompt)["evidence"]
        citation_id = self.evidence[0]["citation_id"]
        return GeneratedAnswer.model_validate(
            {
                "title": "검색 답변",
                "summary": "검색된 원문입니다.",
                "summary_citation_ids": [citation_id],
                "sections": [
                    {
                        "heading": "근거",
                        "items": [
                            {
                                "kind": "PARAGRAPH",
                                "text": "검색된 원문입니다.",
                                "citation_ids": [citation_id],
                            }
                        ],
                    }
                ],
            }
        )


class FakeEmbedder:
    model_name = "test-embedding"

    def __init__(self, error=None) -> None:
        self.error = error

    def embed(self, texts):
        if self.error:
            raise self.error
        return [[0.1] * 768 for _ in texts]


class FakeRetriever:
    def __init__(self, chunks) -> None:
        self.chunks = chunks

    def retrieve(self, **kwargs):
        return self.chunks


def request_with_evidence(citation_id):
    """원문 근거가 하나인 결과 문서 요청을 만든다."""
    document_id = uuid4()
    return GenerateResultDocumentRequest(
        request_id=uuid4(),
        patient_id=uuid4(),
        actor_user_id=uuid4(),
        question="이 문서를 자세하게 쉽게 설명해 줘",
        allowed_document_ids=[document_id],
        evidence=[
            EvidenceSource(
                citation_id=citation_id,
                source_type="DOCUMENT_CHUNK",
                document_id=document_id,
                source_text="HbA1c 6.5 %",
            )
        ],
    )


def test_medical_decision_question_is_blocked_without_llm_call():
    """진단·처방 판단 질문은 LLM 호출 전에 차단한다."""
    service = GenerateResultDocumentUseCase(
        FakeLlm(
            GeneratedAnswer(
                title="unused",
                answer="unused",
                sentences=[AnswerSentence(text="unused", citation_ids=[uuid4()])],
            )
        )
    )
    request = request_with_evidence(uuid4()).model_copy(update={"question": "약을 끊어도 돼?"})

    result = service.generate(request)

    assert result.blocked is True
    assert result.question_type is QuestionType.MEDICAL_DECISION_REQUEST


def test_response_without_allowed_citation_is_not_exposed():
    """허용되지 않은 citation만 든 문장은 응답에서 제외한다."""
    allowed = uuid4()
    service = GenerateResultDocumentUseCase(
        FakeLlm(
            GeneratedAnswer(
                title="설명",
                answer="근거 없는 답변",
                sentences=[AnswerSentence(text="근거 없는 문장", citation_ids=[uuid4()])],
            )
        )
    )

    result = service.generate(request_with_evidence(allowed))

    assert result.result_status == "INSUFFICIENT"
    assert result.sentences == []


def test_insufficient_response_preserves_usage_after_llm_call():
    allowed = uuid4()
    service = GenerateResultDocumentUseCase(
        UsageLlm(GeneratedAnswer(
            title="설명",
            answer="근거 없는 답변",
            sentences=[AnswerSentence(text="근거 없는 문장", citation_ids=[uuid4()])],
        ))
    )

    result = service.generate(request_with_evidence(allowed))

    assert result.result_status == "INSUFFICIENT"
    assert result.usage is not None
    assert result.usage.total_tokens == 15


def test_grounded_response_is_returned():
    """허용 근거를 인용한 문장은 COMPLETE 결과로 반환한다."""
    allowed = uuid4()
    service = GenerateResultDocumentUseCase(
        FakeLlm(
            GeneratedAnswer(
                title="문서 쉬운 설명",
                answer="HbA1c 6.5 %가 적혀 있습니다.",
                sentences=[
                    AnswerSentence(
                        text="HbA1c 6.5 %가 적혀 있습니다.",
                        citation_ids=[allowed],
                    )
                ],
            )
        )
    )

    result = service.generate(request_with_evidence(allowed))

    assert result.result_status == "COMPLETE"
    assert result.title == "문서 쉬운 설명"


def test_uncited_sentence_is_removed_from_partial_response():
    """근거가 없는 문장만 제외하고 나머지 설명은 유지한다."""
    allowed = uuid4()
    service = GenerateResultDocumentUseCase(
        FakeLlm(
            GeneratedAnswer(
                title="설명",
                answer="근거 있는 문장. 근거 없는 문장.",
                sentences=[
                    AnswerSentence(text="근거 있는 문장", citation_ids=[allowed]),
                    AnswerSentence(text="근거 없는 문장", citation_ids=[]),
                ],
            )
        )
    )

    result = service.generate(request_with_evidence(allowed))

    assert result.result_status == "PARTIAL"
    assert "근거 있는 문장" in result.answer
    assert len(result.sentences) == 1


def test_all_uncited_sentences_are_insufficient():
    """모든 문장에 근거가 없으면 답변을 노출하지 않는다."""
    allowed = uuid4()
    service = GenerateResultDocumentUseCase(
        FakeLlm(
            GeneratedAnswer(
                title="설명",
                answer="근거 없는 문장",
                sentences=[AnswerSentence(text="근거 없는 문장", citation_ids=[])],
            )
        )
    )

    result = service.generate(request_with_evidence(allowed))

    assert result.result_status == "INSUFFICIENT"
    assert result.answer is None
    assert result.sentences == []


def test_llm_timeout_is_returned_as_retryable_failed_result():
    """LLM 시간 초과는 민감한 세부 정보 없이 재시도 가능한 실패로 반환한다."""
    result = GenerateResultDocumentUseCase(FailingLlm()).generate(request_with_evidence(uuid4()))

    assert result.failed is True
    assert result.error_code == "AI_TIMEOUT"
    assert result.retryable is True
    assert result.answer is None


def test_uncited_summary_is_not_exposed():
    """섹션 근거가 유효해도 citation 없는 요약은 사용자에게 노출하지 않는다."""
    allowed = uuid4()
    answer = GeneratedAnswer.model_validate(
        {
            "title": "검사 설명",
            "summary": "근거 없이 생성된 요약",
            "summary_citation_ids": [],
            "sections": [
                {
                    "heading": "검사 결과",
                    "items": [
                        {
                            "kind": "PARAGRAPH",
                            "text": "HbA1c 6.5 %가 적혀 있습니다.",
                            "citation_ids": [allowed],
                        }
                    ],
                }
            ],
        }
    )

    result = GenerateResultDocumentUseCase(FakeLlm(answer)).generate(request_with_evidence(allowed))

    assert result.result_status == "PARTIAL"
    assert "근거 없이 생성된 요약" not in result.answer
    assert "HbA1c 6.5 %" in result.answer




def test_retrieved_chunk_is_merged_before_structured_evidence_and_returned_as_source():
    request = request_with_evidence(uuid4())
    chunk_id = uuid4()
    llm = PromptAwareLlm()
    service = GenerateResultDocumentUseCase(
        llm,
        chunk_retriever=FakeRetriever(
            [
                RetrievedChunk(
                    chunk_id=chunk_id,
                    document_id=request.allowed_document_ids[0],
                    page_no=2,
                    content="검색된 문서 원문",
                    similarity=0.91,
                )
            ]
        ),
        text_embedder=FakeEmbedder(),
        retrieval_enabled=True,
    )

    result = service.generate(request)

    assert llm.evidence[0]["source_type"] == "DOCUMENT_CHUNK"
    assert llm.evidence[0]["source_id"] == str(chunk_id)
    assert result.sources[0].source_id == chunk_id
    assert result.sources[0].document_id == request.allowed_document_ids[0]


def test_retrieved_chunk_source_text_is_limited_to_contract_length():
    request = request_with_evidence(uuid4()).model_copy(update={"evidence": []})
    llm = PromptAwareLlm()
    service = GenerateResultDocumentUseCase(
        llm,
        chunk_retriever=FakeRetriever(
            [
                RetrievedChunk(
                    chunk_id=uuid4(),
                    document_id=request.allowed_document_ids[0],
                    page_no=1,
                    content="A" + (" " * 7000) + "B",
                    similarity=0.91,
                )
            ]
        ),
        text_embedder=FakeEmbedder(),
        retrieval_enabled=True,
    )

    result = service.generate(request)

    assert result.failed is False
    assert len(llm.evidence[0]["source_text"]) == 6000


def test_structured_evidence_replaces_duplicate_chunk_and_preserves_numeric_metadata():
    request = request_with_evidence(uuid4())
    document_id = request.allowed_document_ids[0]
    source_text = "HbA1c 검사 결과"
    structured = EvidenceSource(
        citation_id=uuid4(),
        source_type="EXTRACTED_ITEM",
        document_id=document_id,
        page_no=2,
        source_text=source_text,
        value="6.5",
        unit="%",
        reference_range="4.0-5.6",
    )
    request = request.model_copy(update={"evidence": [structured]})
    llm = PromptAwareLlm()
    service = GenerateResultDocumentUseCase(
        llm,
        chunk_retriever=FakeRetriever(
            [
                RetrievedChunk(
                    chunk_id=uuid4(),
                    document_id=document_id,
                    page_no=2,
                    content=source_text,
                    similarity=0.91,
                )
            ]
        ),
        text_embedder=FakeEmbedder(),
        retrieval_enabled=True,
    )

    service.generate(request)

    assert len(llm.evidence) == 1
    assert llm.evidence[0]["source_type"] == "EXTRACTED_ITEM"
    assert llm.evidence[0]["value"] == "6.5"
    assert llm.evidence[0]["unit"] == "%"
    assert llm.evidence[0]["reference_range"] == "4.0-5.6"


def test_embedding_timeout_is_failed_and_retryable_not_insufficient():
    request = request_with_evidence(uuid4())
    service = GenerateResultDocumentUseCase(
        PromptAwareLlm(),
        chunk_retriever=FakeRetriever([]),
        text_embedder=FakeEmbedder(EmbeddingError(EmbeddingErrorCode.TIMEOUT)),
        retrieval_enabled=True,
    )

    result = service.generate(request)

    assert result.failed is True
    assert result.error_code == "EMBEDDING_TIMEOUT"
    assert result.retryable is True
    assert result.result_status is None


def test_medication_answer_requires_medication_evidence():
    """복약 안내는 다른 검사 항목이나 일반 지식으로 만들지 않는다."""
    allowed = uuid4()
    request = request_with_evidence(allowed).model_copy(
        update={
            "question": "복용약을 설명해 주세요",
            "evidence": [
                EvidenceSource(
                    citation_id=allowed,
                    source_type="EXTRACTED_ITEM",
                    document_id=uuid4(),
                    source_text="혈압 수치 120",
                    item_type="LAB_VALUE",
                )
            ],
        }
    )

    result = GenerateResultDocumentUseCase(PromptAwareLlm()).generate(request)

    assert result.result_status == "INSUFFICIENT"
    assert "복용약 원문 근거" in result.user_message


def test_unsafe_medication_change_sentence_is_removed_even_when_cited():
    """인용 ID가 맞더라도 복용 중단 권유는 노출하지 않는다."""
    allowed = uuid4()
    request = request_with_evidence(allowed).model_copy(
        update={
            "question": "복용약을 설명해 주세요",
            "evidence": [
                EvidenceSource(
                    citation_id=allowed,
                    source_type="EXTRACTED_ITEM",
                    document_id=uuid4(),
                    source_text="아침 식후 1정 복용",
                    item_type="MEDICATION",
                )
            ],
        }
    )
    answer = GeneratedAnswer.model_validate(
        {
            "title": "복약 안내",
            "summary": "아침 식후 1정 복용이라고 적혀 있습니다.",
            "summary_citation_ids": [allowed],
            "sections": [{"heading": "복용 방법", "items": [
                {"kind": "PARAGRAPH", "text": "이 약은 복용을 중단해도 됩니다.", "citation_ids": [allowed]}
            ]}],
        }
    )

    result = GenerateResultDocumentUseCase(FakeLlm(answer)).generate(request)

    assert result.result_status == "PARTIAL"
    assert "중단" not in result.answer


def test_unsafe_summary_is_removed_even_when_cited():
    """요약도 섹션 항목처럼 의료 판단·복약 변경 권유를 제거한다."""
    allowed = uuid4()
    answer = GeneratedAnswer.model_validate(
        {
            "title": "검사 설명",
            "summary": "복용을 중단하세요.",
            "summary_citation_ids": [allowed],
            "sections": [{"heading": "근거", "items": [
                {"kind": "PARAGRAPH", "text": "검사 수치가 기록되어 있습니다.", "citation_ids": [allowed]}
            ]}],
        }
    )

    result = GenerateResultDocumentUseCase(FakeLlm(answer)).generate(request_with_evidence(allowed))

    assert result.result_status == "PARTIAL"
    assert "중단" not in result.answer


def test_medication_summary_requires_medication_citation_in_summary():
    """복약 답변의 요약은 복약 원문을 인용해야 한다."""
    medication_id, lab_id = uuid4(), uuid4()
    request = request_with_evidence(medication_id).model_copy(
        update={
            "question": "복용약을 설명해 주세요",
            "evidence": [
                EvidenceSource(citation_id=medication_id, source_type="EXTRACTED_ITEM", document_id=uuid4(), source_text="아침 식후 1정", item_type="MEDICATION"),
                EvidenceSource(citation_id=lab_id, source_type="EXTRACTED_ITEM", document_id=uuid4(), source_text="혈압 120", item_type="LAB_VALUE"),
            ],
        }
    )
    answer = GeneratedAnswer.model_validate(
        {
            "title": "복약 안내",
            "summary": "혈압은 120입니다.",
            "summary_citation_ids": [lab_id],
            "sections": [{"heading": "복용 방법", "items": [
                {"kind": "PARAGRAPH", "text": "아침 식후 1정으로 기록되어 있습니다.", "citation_ids": [medication_id]}
            ]}],
        }
    )

    result = GenerateResultDocumentUseCase(FakeLlm(answer)).generate(request)

    assert result.result_status == "PARTIAL"
    assert "혈압은 120입니다." not in result.answer
