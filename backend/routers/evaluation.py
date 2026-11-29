from fastapi import APIRouter, HTTPException, status
from backend.schemas.scoring import ScoringRequest, ScoringResponse
from backend.services.scoring_service import ScoringService

router = APIRouter(prefix="/api/score", tags=["Scoring"])


@router.post(
    "",
    response_model=ScoringResponse,
    status_code=status.HTTP_200_OK,
    summary="Evaluate essay across all 4 official IELTS criteria + Overall Band",
)
async def score_essay_endpoint(payload: ScoringRequest) -> ScoringResponse:
    """
    Evaluates an IELTS Task 2 essay against the prompt using the fine-tuned DeBERTa-v3 model.
    
    Returns:
        - Overall Band Score (0.0 - 9.0 in half-bands)
        - Task Response (TR)
        - Coherence & Cohesion (CC)
        - Lexical Resource (LR)
        - Grammatical Range & Accuracy (GRA)
        - Word count and 250-word requirement validation
    """
    # Validate minimum essay length
    cleaned_essay = payload.essay.strip()
    words = cleaned_essay.split()
    if len(words) < 20:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Essay is too short to evaluate. Please write at least 20 words for preliminary scoring (250+ recommended for IELTS Task 2).",
        )

    service = ScoringService.get_instance()
    if not service.is_ready:
        try:
            service.initialize()
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Scoring service could not be initialized: {str(e)}",
            )

    try:
        result = service.score_essay(
            question=payload.question,
            essay=cleaned_essay,
        )
        return ScoringResponse(**result)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to score essay: {str(e)}",
        )
