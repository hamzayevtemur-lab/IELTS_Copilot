from pydantic import BaseModel, Field
from typing import Optional


class ScoringRequest(BaseModel):
    """Payload for evaluating an essay."""
    question: str = Field(
        ..., 
        description="The IELTS Task 2 prompt/question.",
        min_length=5,
        example="Some people believe that unpaid community service should be compulsory. Do you agree?"
    )
    essay: str = Field(
        ..., 
        description="The student's essay draft to be scored.",
        min_length=10,
        example="Over the past few decades, community service has..."
    )


class CriterionScore(BaseModel):
    """Score breakdown for an individual IELTS criterion."""
    band: float = Field(..., description="Official rounded IELTS band score (0.0 to 9.0 in 0.5 increments).")
    raw: float = Field(..., description="Exact continuous score predicted by the model.")
    description: Optional[str] = Field(None, description="Summary band descriptor.")


class ScoringResponse(BaseModel):
    """Complete multi-criteria assessment result."""
    overall_band: float = Field(..., description="Overall IELTS band score (e.g. 6.5, 7.0, 7.5).")
    overall_raw: float = Field(..., description="Exact continuous overall score.")
    
    # The 4 official criteria
    task_response: CriterionScore = Field(..., description="Task Achievement / Task Response (TR)")
    coherence_cohesion: CriterionScore = Field(..., description="Coherence & Cohesion (CC)")
    lexical_resource: CriterionScore = Field(..., description="Lexical Resource / Vocabulary (LR)")
    grammatical_range: CriterionScore = Field(..., description="Grammatical Range & Accuracy (GRA)")
    
    word_count: int = Field(..., description="Total word count of the essay.")
    meets_word_count: bool = Field(..., description="Whether essay meets minimum 250 words requirement.")
    evaluation_time_ms: float = Field(..., description="Time taken to evaluate in milliseconds.")
