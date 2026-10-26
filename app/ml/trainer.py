import os
import logging
import joblib
import pandas as pd
from typing import Dict, Any, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, classification_report, confusion_matrix

from app.ml.preprocessor import preprocessor
from app.config import settings

logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Entrenador del modelo de Machine Learning basado en scikit-learn.
    Alineado con el APF2/APF3: TF-IDF + Regresión Logística.
    Evalúa Exactitud (Accuracy) y Recall para 'intencion_compra'.
    """

    @classmethod
    def train(cls, dataset_path: str = None) -> Tuple[Pipeline, Dict[str, Any]]:
        path = dataset_path or settings.DATASET_PATH
        if not os.path.exists(path):
            raise FileNotFoundError(f"No se encontró el dataset en la ruta: {path}")

        logger.info(f"[Trainer] Cargando dataset desde {path}...")
        df = pd.read_csv(path)

        if "texto" not in df.columns or "intencion" not in df.columns:
            raise ValueError("El dataset debe contener las columnas 'texto' e 'intencion'.")

        # Limpiar valores nulos y aplicar preprocesamiento NLP
        df = df.dropna(subset=["texto", "intencion"])
        df["texto_limpio"] = df["texto"].apply(preprocessor.clean)
        
        # Eliminar duplicados posteriores a la limpieza
        df = df.drop_duplicates(subset=["texto_limpio"])

        X = df["texto_limpio"].values
        y = df["intencion"].values

        total_samples = len(df)
        classes_present = sorted(list(set(y)))

        # Partición: 70% entrenamiento, 30% prueba (estratificado para balance de clases)
        test_size = 0.25 if total_samples >= 20 else 0.1
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=42,
            stratify=y if len(classes_present) > 1 else None
        )

        logger.info(f"[Trainer] Entrenando pipeline TF-IDF + LogisticRegression con {len(X_train)} muestras...")

        pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(
                ngram_range=(1, 2),
                sublinear_tf=True,
                max_features=5000
            )),
            ('clf', LogisticRegression(
                class_weight='balanced',
                max_iter=1000,
                C=1.5,
                random_state=42
            ))
        ])

        pipeline.fit(X_train, y_train)

        # Evaluación en conjunto de prueba
        y_pred = pipeline.predict(X_test)
        acc = float(accuracy_score(y_test, y_pred))

        # Recall específico de 'intencion_compra' (métrica primordial del documento)
        recall_compra = 0.0
        if "intencion_compra" in classes_present:
            recall_compra = float(recall_score(
                y_test, y_pred,
                labels=["intencion_compra"],
                average='micro',
                zero_division=0
            ))

        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        matrix = confusion_matrix(y_test, y_pred, labels=classes_present).tolist()

        metrics = {
            "total_samples": total_samples,
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "accuracy": round(acc, 4),
            "recall_intencion_compra": round(recall_compra, 4),
            "classes": classes_present,
            "classification_report": report,
            "confusion_matrix": matrix,
        }

        # Guardar modelo serializado (.joblib)
        os.makedirs(os.path.dirname(settings.MODEL_PATH), exist_ok=True)
        joblib.dump(pipeline, settings.MODEL_PATH)
        logger.info(f"[Trainer] Modelo guardado exitosamente en {settings.MODEL_PATH}. Accuracy: {metrics['accuracy']}")

        return pipeline, metrics


trainer = ModelTrainer()
