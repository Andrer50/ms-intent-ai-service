from pydantic import BaseModel, Field
from typing import Dict, List, Optional


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000, description="Texto del comentario a clasificar")


class ClassifyResponse(BaseModel):
    intent: str = Field(..., description="Clase predicha: consulta, intencion_compra, spam")
    confidence: float = Field(..., description="Probabilidad de la clase predicha (0.0 a 1.0)")
    probabilities: Dict[str, float] = Field(default_factory=dict, description="Probabilidad desglosada por cada clase")
    cleaned_text: Optional[str] = None


class TrainResponse(BaseModel):
    status: str
    message: str
    total_samples: int
    accuracy: float
    recall_intencion_compra: float
    classification_report: Dict[str, Any] if False else dict
    classes: List[str]


class MetricsResponse(BaseModel):
    model_version: str
    accuracy: float
    recall_intencion_compra: float
    classes: List[str]
    sample_count: int
    last_trained: Optional[str] = None
