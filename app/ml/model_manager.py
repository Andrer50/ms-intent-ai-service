import os
import json
import hashlib
import logging
from datetime import datetime, timezone
from typing import Dict, Any, Optional, List
import joblib
from sklearn.pipeline import Pipeline

from app.config import settings
from app.ml.preprocessor import preprocessor
from app.ml.trainer import trainer

logger = logging.getLogger(__name__)

VALID_INTENTS = {"consulta", "intencion_compra", "spam"}

BUSINESS_ACTIONS = {
    "intencion_compra": "Destacar en pestaña COMPRAS con alert badge",
    "consulta": "Mostrar en pestaña CONSULTAS para responder dudas",
    "spam": "Agrupar en pestaña SPAM / interacción social",
}


class ModelManager:
    """
    Gestor en memoria del modelo serializado scikit-learn (intent-v2.0.0).
    - Carga intent_pipeline_v2.joblib y calcula su huella SHA-256.
    - Aplica obligatoriamente clean_comment_v2 antes de predict().
    - Aplica umbral configurable (CONFIDENCE_THRESHOLD) para degradación segura.
    - Registra cada predicción en formato JSONL (entrada anonimizada, salida, probabilidad, versión y fecha UTC).
    """

    def __init__(self):
        self.pipeline: Optional[Pipeline] = None
        self.last_metrics: Dict[str, Any] = {}
        self.model_sha256: Optional[str] = None

    @staticmethod
    def _compute_sha256(path: str) -> Optional[str]:
        if not os.path.exists(path):
            return None
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]

    def load_or_train(self):
        """Carga el modelo serializado de disco; si no existe, entrena v2 con el dataset v2."""
        if os.path.exists(settings.MODEL_PATH):
            try:
                self.pipeline = joblib.load(settings.MODEL_PATH)
                self.model_sha256 = self._compute_sha256(settings.MODEL_PATH)
                logger.info(
                    f"[ModelManager] Modelo {settings.MODEL_VERSION} cargado desde {settings.MODEL_PATH} "
                    f"(sha256={self.model_sha256})."
                )
                return
            except Exception as e:
                logger.warning(f"[ModelManager] No se pudo leer {settings.MODEL_PATH} ({e}). Re-entrenando...")

        logger.info(f"[ModelManager] Entrenando modelo {settings.MODEL_VERSION} con {settings.DATASET_PATH}...")
        self.pipeline, self.last_metrics = trainer.train()
        self.model_sha256 = self._compute_sha256(settings.MODEL_PATH)

    def _log_prediction(self, entry: Dict[str, Any]) -> None:
        """Persiste cada inferencia en logs/predictions.jsonl para auditoría y monitoreo de drift."""
        try:
            log_dir = os.path.dirname(settings.PREDICTIONS_LOG_PATH)
            if log_dir:
                os.makedirs(log_dir, exist_ok=True)
            with open(settings.PREDICTIONS_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.warning(f"[ModelManager] No se pudo registrar log de predicción: {e}")

    def get_recent_predictions(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Devuelve las últimas predicciones registradas para inspección o auditoría."""
        if not os.path.exists(settings.PREDICTIONS_LOG_PATH):
            return []
        try:
            with open(settings.PREDICTIONS_LOG_PATH, "r", encoding="utf-8") as f:
                lines = f.readlines()[-limit:]
            return [json.loads(line) for line in lines if line.strip()]
        except Exception as e:
            logger.warning(f"[ModelManager] Error leyendo log de predicciones: {e}")
            return []

    def predict(
        self,
        text: str,
        comment_id: Optional[str] = None,
        stream_id: Optional[str] = None,
        threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Ejecuta la inferencia en tiempo real sobre el texto de un comentario.
        Aplica clean_comment_v2, umbral configurable y registra la predicción en JSONL.
        """
        if not self.pipeline:
            self.load_or_train()

        applied_threshold = settings.CONFIDENCE_THRESHOLD if threshold is None else float(threshold)
        masked_text = preprocessor.mask_pii(text)
        cleaned = preprocessor.clean(text)

        if not cleaned:
            result = {
                "id_comentario": comment_id,
                "streamId": stream_id,
                "text": masked_text,
                "intent": "spam",
                "confidence": 1.0,
                "probabilities": {"consulta": 0.0, "intencion_compra": 0.0, "spam": 1.0},
                "cleaned_text": "",
                "accion_interfaz": BUSINESS_ACTIONS["spam"],
                "model_version": settings.MODEL_VERSION,
                "threshold_applied": applied_threshold,
                "below_threshold": False,
            }
            self._log_prediction({
                "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "id_comentario": comment_id,
                "streamId": stream_id,
                "text": masked_text,
                "intent": result["intent"],
                "confidence": result["confidence"],
                "probabilities": result["probabilities"],
                "model_version": settings.MODEL_VERSION,
                "threshold": applied_threshold,
                "below_threshold": False,
            })
            return result

        prediction = str(self.pipeline.predict([cleaned])[0])

        probabilities: Dict[str, float] = {}
        confidence = 1.0
        if hasattr(self.pipeline, "predict_proba"):
            probs = self.pipeline.predict_proba([cleaned])[0]
            classes = self.pipeline.classes_
            probabilities = {str(cls): round(float(prob), 4) for cls, prob in zip(classes, probs)}
            confidence = round(float(probabilities.get(prediction, max(probs))), 4)

        # Validación de rango y degradación controlada por umbral configurable
        below_threshold = False
        if prediction not in VALID_INTENTS or not (0.0 <= confidence <= 1.0):
            prediction = "consulta"
            confidence = 0.0
            below_threshold = True
            accion_interfaz = "Revisar manualmente en CONSULTAS (predicción fuera de rango)"
        elif prediction == "intencion_compra" and confidence < applied_threshold:
            prediction = "consulta"
            below_threshold = True
            accion_interfaz = "Revisar manualmente en CONSULTAS (confianza bajo umbral)"
        else:
            accion_interfaz = BUSINESS_ACTIONS.get(prediction, BUSINESS_ACTIONS["consulta"])

        result = {
            "id_comentario": comment_id,
            "streamId": stream_id,
            "text": masked_text,
            "intent": prediction,
            "confidence": confidence,
            "probabilities": probabilities,
            "cleaned_text": cleaned,
            "accion_interfaz": accion_interfaz,
            "model_version": settings.MODEL_VERSION,
            "threshold_applied": applied_threshold,
            "below_threshold": below_threshold,
        }

        self._log_prediction({
            "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "id_comentario": comment_id,
            "streamId": stream_id,
            "text": masked_text,
            "intent": prediction,
            "confidence": confidence,
            "probabilities": probabilities,
            "model_version": settings.MODEL_VERSION,
            "threshold": applied_threshold,
            "below_threshold": below_threshold,
        })

        return result


model_manager = ModelManager()
