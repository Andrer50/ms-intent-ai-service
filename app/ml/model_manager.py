import os
import logging
import joblib
from typing import Dict, Any, Optional
from sklearn.pipeline import Pipeline

from app.config import settings
from app.ml.preprocessor import preprocessor
from app.ml.trainer import trainer

logger = logging.getLogger(__name__)


class ModelManager:
    """
    Gestor en memoria del modelo serializado scikit-learn.
    Carga el pipeline al iniciar el servicio para inferencias en tiempo real de baja latencia (< 5ms).
    """

    def __init__(self):
        self.pipeline: Optional[Pipeline] = None
        self.last_metrics: Dict[str, Any] = {}

    def load_or_train(self):
        """Carga el modelo serializado de disco; si no existe, entrena uno nuevo con el dataset base."""
        if os.path.exists(settings.MODEL_PATH):
            try:
                self.pipeline = joblib.load(settings.MODEL_PATH)
                logger.info(f"[ModelManager] Modelo cargado exitosamente desde {settings.MODEL_PATH}.")
                return
            except Exception as e:
                logger.warning(f"[ModelManager] No se pudo leer el archivo existente ({e}). Re-entrenando...")

        # Entrenar modelo inicial con el dataset provisto
        logger.info("[ModelManager] Inicializando primer entrenamiento con el dataset base...")
        self.pipeline, self.last_metrics = trainer.train()

    def predict(self, text: str) -> Dict[str, Any]:
        """
        Ejecuta la inferencia en tiempo real sobre el texto de un comentario.
        Retorna la intención predicha y las probabilidades por clase.
        """
        if not self.pipeline:
            self.load_or_train()

        cleaned = preprocessor.clean(text)
        if not cleaned:
            return {
                "intent": "spam",
                "confidence": 1.0,
                "probabilities": {"spam": 1.0, "consulta": 0.0, "intencion_compra": 0.0},
                "cleaned_text": ""
            }

        # Predicción e inferencia de probabilidades
        prediction = self.pipeline.predict([cleaned])[0]
        
        probabilities = {}
        confidence = 1.0
        if hasattr(self.pipeline, "predict_proba"):
            probs = self.pipeline.predict_proba([cleaned])[0]
            classes = self.pipeline.classes_
            probabilities = {cls: round(float(prob), 4) for cls, prob in zip(classes, probs)}
            confidence = round(float(max(probs)), 4)

        return {
            "intent": str(prediction),
            "confidence": confidence,
            "probabilities": probabilities,
            "cleaned_text": cleaned
        }


model_manager = ModelManager()
