from fastapi import APIRouter, Query
from app.schemas.intent import ClassifyRequest, ClassifyResponse
from app.ml.model_manager import model_manager

router = APIRouter(prefix="/api/v1", tags=["Inference"])


@router.post("/classify", response_model=ClassifyResponse)
async def classify_comment_intent(request: ClassifyRequest):
    """
    Clasifica en tiempo real la intención de un comentario en un Live usando intent-v2.0.0.
    Clases: 'intencion_compra', 'consulta', 'spam'.
    Aplica clean_comment_v2, umbral configurable y registra la inferencia en JSONL.
    """
    result = model_manager.predict(
        text=request.text,
        comment_id=request.id,
        stream_id=request.streamId,
        threshold=request.threshold,
    )
    return ClassifyResponse(**result)


@router.get("/predictions/recent", tags=["Audit & Drift"])
async def get_recent_predictions(limit: int = Query(20, ge=1, le=200)):
    """Retorna las últimas predicciones registradas en logs/predictions.jsonl para auditoría."""
    entries = model_manager.get_recent_predictions(limit=limit)
    return {
        "count": len(entries),
        "predictions": entries,
    }
