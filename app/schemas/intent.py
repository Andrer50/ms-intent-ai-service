from pydantic import BaseModel, Field
from typing import Dict, List, Optional, Any


class ClassifyRequest(BaseModel):
    id: Optional[str] = Field(default=None, description="Identificador del comentario (opcional)")
    streamId: Optional[str] = Field(default=None, description="Identificador de la transmisión (opcional)")
    text: str = Field(..., min_length=1, max_length=1000, description="Texto del comentario a clasificar")
    threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Umbral opcional de confianza para intencion_compra (si se omite usa CONFIDENCE_THRESHOLD)"
    )


class ClassifyResponse(BaseModel):
    id_comentario: Optional[str] = None
    streamId: Optional[str] = None
    text: str
    intent: str = Field(..., description="Clase predicha: consulta, intencion_compra, spam")
    confidence: float = Field(..., description="Probabilidad de la clase predicha (0.0 a 1.0)")
    probabilities: Dict[str, float] = Field(default_factory=dict, description="Probabilidad desglosada por cada clase")
    cleaned_text: Optional[str] = None
    accion_interfaz: str = Field(..., description="Acción recomendada en lenguaje de negocio para la interfaz")
    model_version: str = Field(..., description="Versión del modelo que generó la predicción")
    threshold_applied: float = Field(..., description="Umbral de confianza aplicado")
    below_threshold: bool = Field(default=False, description="Indica si se degradó por baja confianza")


class TrainResponse(BaseModel):
    status: str
    message: str
    model_version: str
    total_samples: int
    accuracy: float
    recall_intencion_compra: float
    f1_macro: float
    classification_report: Dict[str, Any]
    classes: List[str]


class MetricsResponse(BaseModel):
    model_version: str
    model_sha256: Optional[str] = None
    accuracy: float
    recall_intencion_compra: float
    f1_macro: float
    classes: List[str]
    sample_count: int
    confidence_threshold: float
    last_trained: Optional[str] = None
