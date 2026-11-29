"""검사명을 표준 이름으로 바꾼다. 매칭은 이 표준 이름끼리만 한다.

같은 검사가 문서마다 다른 이름으로 적히기 때문에(Hemoglobin A1C / HbA1c / 당화혈색소),
비교하기 전에 같은 이름으로 모은다. 표를 넓히는 일은 의학 지식이 필요하므로,
표에 없는 이름은 추측하지 않고 글자만 정리한 값을 쓴다.
"""

import re
import unicodedata

# 표준화 규칙이 바뀌면 이 버전을 올린다. 저장된 비교 결과가 어느 규칙으로 나왔는지 남긴다.
NORMALIZATION_RULE_VERSION = "name-rules-v1"

# 이름에서 떼어낼 꾸밈말. 검사 자체를 가리키지 않는 말만 넣는다.
_NOISE_WORDS = (
    "검사",
    "수치",
    "농도",
    "결과",
    "test",
    "level",
    "value",
    "serum",
    "plasma",
    "blood",
    "혈청",
    "혈장",
)
_NON_ALNUM = re.compile(r"[^0-9a-z가-힣]+")

# 표준 이름 → 그 검사를 가리키는 다른 이름들. 모두 squash_test_name()을 거친 형태로 적는다.
_SYNONYMS: dict[str, tuple[str, ...]] = {
    "HBA1C": ("hba1c", "hemoglobina1c", "glycatedhemoglobin", "당화혈색소", "a1c"),
    "GLUCOSE": ("glucose", "fastingglucose", "fbs", "공복혈당", "혈당", "glu"),
    "HEMOGLOBIN": ("hemoglobin", "hgb", "hb", "헤모글로빈", "혈색소"),
    "HEMATOCRIT": ("hematocrit", "hct", "헤마토크릿"),
    "WBC": ("wbc", "whitebloodcell", "leukocyte", "백혈구"),
    "RBC": ("rbc", "redbloodcell", "erythrocyte", "적혈구"),
    "PLATELET": ("platelet", "plt", "혈소판"),
    "CREATININE": ("creatinine", "cr", "크레아티닌"),
    "BUN": ("bun", "bloodureanitrogen", "요소질소"),
    "EGFR": ("egfr", "estimatedgfr", "gfr", "사구체여과율"),
    "AST": ("ast", "sgot", "aspartateaminotransferase"),
    "ALT": ("alt", "sgpt", "alanineaminotransferase"),
    "TOTAL_CHOLESTEROL": ("totalcholesterol", "cholesteroltotal", "tchol", "총콜레스테롤"),
    "LDL_CHOLESTEROL": ("ldl", "ldlcholesterol", "ldl콜레스테롤"),
    "HDL_CHOLESTEROL": ("hdl", "hdlcholesterol", "hdl콜레스테롤"),
    "TRIGLYCERIDE": ("triglyceride", "tg", "중성지방"),
    "CRP": ("crp", "creactiveprotein", "crp정량"),
    "TSH": ("tsh", "thyroidstimulatinghormone", "갑상선자극호르몬"),
    "URIC_ACID": ("uricacid", "ua", "요산"),
    "ALBUMIN": ("albumin", "alb", "알부민"),
    "POTASSIUM": ("potassium", "k", "칼륨"),
    "SODIUM": ("sodium", "na", "나트륨"),
}

_BY_ALIAS: dict[str, str] = {
    alias: standard for standard, aliases in _SYNONYMS.items() for alias in aliases
}


def normalize_test_name(raw_name: str | None) -> str | None:
    """원문 검사명을 표준 이름으로 바꾼다. 비어 있으면 None이다.

    표에 있으면 표준 이름을, 없으면 글자만 정리한 값을 대문자로 돌려준다. 표에 없는
    이름끼리도 정리된 형태가 같으면 매칭될 수 있지만, 다른 검사를 같다고 단정하지는
    않는다(신뢰도는 matching에서 따로 매긴다).
    """
    squashed = squash_test_name(raw_name)
    if not squashed:
        return None
    standard = _BY_ALIAS.get(squashed)
    return standard if standard is not None else squashed.upper()


def is_known_test(raw_name: str | None) -> bool:
    """표준 이름 표에 있는 검사인지 알려준다."""
    squashed = squash_test_name(raw_name)
    return bool(squashed) and squashed in _BY_ALIAS


def is_standard_name(name: str | None) -> bool:
    """normalize_test_name()의 결과가 표의 표준 이름인지 알려준다.

    표준 이름이 서로 다르면 다른 검사다. 이름이 비슷하다고 같은 검사로 보면 안 된다
    (LDL_CHOLESTEROL과 HDL_CHOLESTEROL은 글자가 한 자만 다르지만 다른 검사다).
    """
    return name is not None and name in _SYNONYMS


def squash_test_name(raw_name: str | None) -> str:
    """전각·대소문자·구분자·꾸밈말을 떼어 비교용 문자열로 만든다.

    꾸밈말은 낱말 단위로만 떼어낸다. 글자열로 지우면 Testosterone의 "test"처럼
    검사 이름의 일부가 잘려 나간다.
    """
    if raw_name is None:
        return ""
    text = unicodedata.normalize("NFKC", raw_name).strip().lower()
    # 괄호 안 보조 설명은 검사 이름이 아니다. "HbA1c (당화혈색소)" -> "HbA1c"
    text = re.sub(r"[(\[{][^)\]}]*[)\]}]", " ", text)
    words = [word for word in _NON_ALNUM.sub(" ", text).split() if word not in _NOISE_WORDS]
    return "".join(words)
