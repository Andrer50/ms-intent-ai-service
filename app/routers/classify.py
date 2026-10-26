from fastapi import APIRouter
from app.schemas.intent import ClassifyRequest, ClassifyResponse
from app.ml.model_manager import model_manager

router = APIRouter(prefix="/api/v1", tags=["Inference"])


@router.post("/classify", response_model=ClassifyResponse)
async def classify_comment_intent(request: ClassifyRequest):
    """
    Clasifica en tiempo real la intención de un comentario en un Live.
    Clases: 'intencion_compra', 'consulta', 'spam'
    """
    result = model_manager.predict(request.text)
    return ClassifyResponse(
        intent=result["intent"],
        confidence=result["confidence"],
        probabilities=result["probabilities"],
        cleaned_text=result["cleaned_text"]
    )
