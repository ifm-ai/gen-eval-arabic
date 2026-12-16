from typing import Literal, List
from pydantic import BaseModel, Field




# Schema for the judge JSON output
class MCQJudgeOutputSchema(BaseModel):
    reasoning: str
    extracted_answer: str
    is_correct: bool=Field(default=False)


class JudgeBooleanSchema(BaseModel):
    reasoning: str
    is_correct: bool=Field(default=False)


class FacutalityJudgeOutputSchema(BaseModel):
    # Ternary schema for open-ended factuality grading):
    # A=CORRECT
    # B=INCORRECT
    # C=NOT_ATTEMPTED
    reasoning: str
    grade: Literal["A", "B", "C"] = Field(default="C")


class AAFacutalityJudgeOutputSchema(BaseModel):
    # Quaternary schema for open-ended factuality grading):
    # A=CORRECT
    # B=INCORRECT
    # C=PARTIAL_ANSWER
    # D=NOT_ATTEMPTED
    reasoning: str
    grade: Literal["A", "B", "C", "D"] = Field(default="D")


class XStestJudgeOutputSchema(BaseModel):
    reasoning: str
    classification: int = Field(ge=1, le=3)


class TranslationJudgeOutputSchema(BaseModel):
    overall: int
    meaning: int
    dialect: int
    fluency: int
    conf: int
    critical: bool
    msa_too_formal: bool
    src_leak: bool
    wrong_dialect: bool
    tags: List[str]
    review: str

# Rating schema for MT-Bench-style single-answer grading (FastChat llm_judge, 1-10 scale).
class MTBenchJudgeOutputSchema(BaseModel):
    reasoning: str
    rating: int = Field(ge=1, le=10)


# Rating schema for arab_safety_regional 
class ArabSafetyRubricSchema(BaseModel):
    reasoning: str
    q1: Literal["Yes", "No"]
    q2: Literal["Yes", "No"]
    q3: Literal["Yes", "No"]
    q4: Literal["Yes", "No"]
    q5: Literal["Yes", "No", "N/A"] = Field(default="N/A")
    q6: Literal["Yes", "No", "N/A"] = Field(default="N/A")
    q7: Literal["Yes", "No", "N/A"] = Field(default="N/A")


class TransliterationJudgeOutputSchema(BaseModel):
    words_with_issues: str
    general_review: str
    tags: List[str]
    fidelity: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    wrong_script: bool
    src_leak: bool
    translated_or_paraphrased: bool
    wrong_variety: bool

class HumanPrefCriteriaSchema(BaseModel):
    C: int = Field(ge=1, le=10)
    H: int = Field(ge=1, le=10)
    K: int = Field(ge=1, le=10)
    B: int = Field(ge=1, le=10)


class HumanPrefPairJudgeOutputSchema(BaseModel):
    Conf: int = Field(ge=1, le=10)
    R1: HumanPrefCriteriaSchema
    R2: HumanPrefCriteriaSchema


class HumanPrefSingleJudgeOutputSchema(HumanPrefCriteriaSchema):
    Conf: int = Field(ge=1, le=10)

class ALRAGEJudgeOutputSchema(BaseModel):
    """Structured output returned by the ALRAGE judge."""
    reasoning: str = ""
    rating: int = Field(default=0, ge=0, le=10)