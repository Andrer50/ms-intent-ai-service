import os
import logging
import joblib
import pandas as pd
from typing import Dict, Any, Tuple, List
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from app.ml.preprocessor import preprocessor
from app.config import settings

logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Entrenador de Machine Learning v2 alineado con el PROY Final (Sección 2 - UTP 2026-2):
    - Dataset v2 (dataset_comentarios_basic21_v2.csv con corrección O5 en COM0102)
    - Preprocesamiento clean_comment_v2 (tokemoji, tokpregunta, sin tildes, Ley N.° 29733)
    - Línea base obligatoria: DummyClassifier (most_frequent)
    - Modelo PROY v2: FeatureUnion (TF-IDF palabras + char_wb) + LogisticRegression balanceada
    - Selección por F1 macro en 5-Fold Stratified CV sobre entrenamiento (16 combinaciones)
    - Comparación justa con RandomForest bajo las mismas métricas y partición fija (random_state=42)
    """

    @classmethod
    def train(cls, dataset_path: str = None) -> Tuple[Pipeline, Dict[str, Any]]:
        path = dataset_path or settings.DATASET_PATH
        if not os.path.exists(path):
            raise FileNotFoundError(f"No se encontró el dataset en la ruta: {path}")

        logger.info(f"[Trainer] Cargando dataset v2 desde {path}...")
        df = pd.read_csv(path)

        if "texto" not in df.columns or "intencion" not in df.columns:
            raise ValueError("El dataset debe contener al menos las columnas 'texto' e 'intencion'.")

        df = df.dropna(subset=["texto", "intencion"]).reset_index(drop=True)
        X = df["texto"].apply(preprocessor.clean).values
        y = df["intencion"].values

        total_samples = len(df)
        classes_present = sorted(list(set(y)))

        # Partición fija y reproducible 75/25 estratificada (idéntica a APF3 y notebooks/seccion2.py)
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.25,
            random_state=42,
            stratify=y if len(classes_present) > 1 else None,
        )

        logger.info(f"[Trainer] Muestras: Total={total_samples}, Train={len(X_train)}, Test={len(X_test)}")

        # 1. Línea base explícita (DummyClassifier)
        dummy = DummyClassifier(strategy="most_frequent")
        dummy.fit(X_train, y_train)
        y_pred_dummy = dummy.predict(X_test)

        baseline_metrics = {
            "model_name": "Línea Base (DummyClassifier - Most Frequent)",
            "accuracy": round(float(accuracy_score(y_test, y_pred_dummy)), 4),
            "recall_intencion_compra": round(float(recall_score(
                y_test, y_pred_dummy, labels=["intencion_compra"], average="micro", zero_division=0
            )), 4),
            "f1_macro": round(float(f1_score(y_test, y_pred_dummy, average="macro", zero_division=0)), 4),
        }

        # 2. Modelo PROY v2: FeatureUnion (palabras + char_wb) + LogisticRegression
        v2_pipeline = Pipeline([
            (
                "feats",
                FeatureUnion([
                    ("word", TfidfVectorizer(sublinear_tf=True)),
                    ("char", TfidfVectorizer(sublinear_tf=True, analyzer="char_wb")),
                ]),
            ),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=42,
                ),
            ),
        ])

        param_grid_v2 = {
            "feats__word__ngram_range": [(1, 1), (1, 2)],
            "feats__char__ngram_range": [(2, 4), (2, 5)],
            "clf__C": [1, 2, 5, 10],
        }

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        grid_v2 = GridSearchCV(v2_pipeline, param_grid_v2, cv=cv, scoring="f1_macro", n_jobs=-1)
        grid_v2.fit(X_train, y_train)

        champion_pipeline = grid_v2.best_estimator_
        train_cv_f1_macro = round(float(grid_v2.best_score_), 4)

        y_pred_champ = champion_pipeline.predict(X_test)

        champ_acc = round(float(accuracy_score(y_test, y_pred_champ)), 4)
        champ_recall_compra = round(float(recall_score(
            y_test, y_pred_champ, labels=["intencion_compra"], average="micro", zero_division=0
        )), 4)
        champ_precision_compra = round(float(precision_score(
            y_test, y_pred_champ, labels=["intencion_compra"], average="micro", zero_division=0
        )), 4)
        champ_recall_spam = round(float(recall_score(
            y_test, y_pred_champ, labels=["spam"], average="micro", zero_division=0
        )), 4)
        champ_f1 = round(float(f1_score(y_test, y_pred_champ, average="macro", zero_division=0)), 4)

        # 3. Modelo alternativo (RandomForest - comparación justa con mismas métricas)
        rf_pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=3000)),
            ("clf", RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42)),
        ])
        rf_pipeline.fit(X_train, y_train)
        y_pred_rf = rf_pipeline.predict(X_test)

        rf_metrics = {
            "model_name": "RandomForest (Unidad 3)",
            "accuracy": round(float(accuracy_score(y_test, y_pred_rf)), 4),
            "recall_intencion_compra": round(float(recall_score(
                y_test, y_pred_rf, labels=["intencion_compra"], average="micro", zero_division=0
            )), 4),
            "f1_macro": round(float(f1_score(y_test, y_pred_rf, average="macro", zero_division=0)), 4),
        }

        # 4. Análisis de errores en test
        error_cases: List[Dict[str, str]] = []
        for text, real_label, pred_label in zip(X_test, y_test, y_pred_champ):
            if real_label != pred_label:
                error_cases.append({
                    "texto": text,
                    "intencion_real": real_label,
                    "intencion_predicha": pred_label,
                })

        report = classification_report(y_test, y_pred_champ, output_dict=True, zero_division=0)
        matrix = confusion_matrix(y_test, y_pred_champ, labels=classes_present).tolist()

        metrics = {
            "model_version": settings.MODEL_VERSION,
            "best_params": {k: str(v) for k, v in grid_v2.best_params_.items()},
            "total_samples": total_samples,
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "train_cv_f1_macro": train_cv_f1_macro,
            "accuracy": champ_acc,
            "recall_intencion_compra": champ_recall_compra,
            "precision_intencion_compra": champ_precision_compra,
            "recall_spam": champ_recall_spam,
            "f1_macro": champ_f1,
            "classes": classes_present,
            "baseline": baseline_metrics,
            "comparison": [
                baseline_metrics,
                {
                    "model_name": f"Modelo PROY ({settings.MODEL_VERSION})",
                    "accuracy": champ_acc,
                    "recall_intencion_compra": champ_recall_compra,
                    "precision_intencion_compra": champ_precision_compra,
                    "recall_spam": champ_recall_spam,
                    "f1_macro": champ_f1,
                    "train_cv_f1_macro": train_cv_f1_macro,
                },
                rf_metrics,
            ],
            "error_cases": error_cases,
            "classification_report": report,
            "confusion_matrix": matrix,
        }

        os.makedirs(os.path.dirname(settings.MODEL_PATH), exist_ok=True)
        joblib.dump(champion_pipeline, settings.MODEL_PATH)
        logger.info(
            f"[Trainer] Modelo {settings.MODEL_VERSION} guardado en {settings.MODEL_PATH}. "
            f"Acc={champ_acc}, RecallCompra={champ_recall_compra}, F1Macro={champ_f1}"
        )

        return champion_pipeline, metrics


trainer = ModelTrainer()
