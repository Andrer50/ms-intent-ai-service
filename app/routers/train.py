from datetime import datetime
from fastapi import APIRouter, HTTPException
from app.schemas.intent import TrainResponse, MetricsResponse
from app.ml.trainer import trainer
from app.ml.model_manager import model_manager
from app.config import settings

router = APIRouter(prefix="/api/v1", tags=["Training & Metrics APF3"])


@router.post("/train", response_model=TrainResponse)
async def train_model():
    """
    Ejecuta el entrenamiento del pipeline TF-IDF + Regresión Logística
    con el dataset etiquetado y actualiza el modelo en producción.
    """
    try:
        pipeline, metrics = trainer.train()
        model_manager.pipeline = pipeline
        model_manager.last_metrics = metrics
        model_manager.last_metrics["last_trained"] = datetime.utcnow().isoformat()

        return TrainResponse(
            status="SUCCESS",
            message="Modelo entrenado y serializado exitosamente con scikit-learn",
            total_samples=metrics["total_samples"],
            accuracy=metrics["accuracy"],
            recall_intencion_compra=metrics["recall_intencion_compra"],
            classification_report=metrics["classification_report"],
            classes=metrics["classes"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error durante el entrenamiento: {str(e)}")


@router.get("/metrics", response_model=MetricsResponse)
async def get_metrics():
    """
    Retorna los indicadores de desempeño requeridos en el informe del APF3
    (Exactitud y Recall de intención de compra según Pág. 19).
    """
    metrics = model_manager.last_metrics
    if not metrics:
        # Si no se ha ejecutado un entrenamiento explícito, forzar cálculo
        _, metrics = trainer.train()
        model_manager.last_metrics = metrics

    return MetricsResponse(
        model_version=settings.VERSION,
        accuracy=metrics.get("accuracy", 0.0),
        recall_intencion_compra=metrics.get("recall_intencion_compra", 0.0),
        classes=metrics.get("classes", []),
        sample_count=metrics.get("total_samples", 0),
        last_trained=metrics.get("last_trained")
    )
