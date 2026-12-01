from datetime import datetime, timezone
from fastapi import APIRouter, HTTPException
from app.schemas.intent import TrainResponse, MetricsResponse
from app.ml.trainer import trainer
from app.ml.model_manager import model_manager
from app.config import settings

router = APIRouter(prefix="/api/v1", tags=["Training & Metrics PROY"])


@router.post("/train", response_model=TrainResponse)
async def train_model():
    """
    Ejecuta el entrenamiento del pipeline v2 (FeatureUnion TF-IDF palabras + char_wb + Regresión Logística)
    con el dataset v2 y actualiza el modelo servido en producción.
    """
    try:
        pipeline, metrics = trainer.train()
        model_manager.pipeline = pipeline
        model_manager.last_metrics = metrics
        model_manager.last_metrics["last_trained"] = datetime.now(timezone.utc).isoformat()
        model_manager.model_sha256 = model_manager._compute_sha256(settings.MODEL_PATH)

        return TrainResponse(
            status="SUCCESS",
            message=f"Modelo {settings.MODEL_VERSION} entrenado y serializado exitosamente con scikit-learn",
            model_version=settings.MODEL_VERSION,
            total_samples=metrics["total_samples"],
            accuracy=metrics["accuracy"],
            recall_intencion_compra=metrics["recall_intencion_compra"],
            f1_macro=metrics["f1_macro"],
            classification_report=metrics["classification_report"],
            classes=metrics["classes"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error durante el entrenamiento: {str(e)}")


@router.get("/metrics", response_model=MetricsResponse)
async def get_metrics():
    """Retorna los indicadores de desempeño del modelo servido (PROY v2)."""
    metrics = model_manager.last_metrics
    if not metrics:
        _, metrics = trainer.train()
        model_manager.last_metrics = metrics
        model_manager.model_sha256 = model_manager._compute_sha256(settings.MODEL_PATH)

    return MetricsResponse(
        model_version=settings.MODEL_VERSION,
        model_sha256=model_manager.model_sha256,
        accuracy=metrics.get("accuracy", 0.0),
        recall_intencion_compra=metrics.get("recall_intencion_compra", 0.0),
        f1_macro=metrics.get("f1_macro", 0.0),
        classes=metrics.get("classes", []),
        sample_count=metrics.get("total_samples", 0),
        confidence_threshold=settings.CONFIDENCE_THRESHOLD,
        last_trained=metrics.get("last_trained"),
    )
