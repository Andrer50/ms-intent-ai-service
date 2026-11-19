import os
import logging
import joblib
import pandas as pd
from typing import Dict, Any, Tuple, List
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, classification_report, confusion_matrix

from app.ml.preprocessor import preprocessor
from app.config import settings

logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Entrenador de Machine Learning alineado con la consigna APF3 (UTP 2026-2).
    - Línea base obligatoria: DummyClassifier (most_frequent)
    - Modelo principal: TF-IDF + LogisticRegression (regularizado, class_weight='balanced')
    - Modelo alternativo de comparación (U3): TF-IDF + RandomForestClassifier
    - Control de sobreajuste y validación cruzada estratificada sobre datos de train.
    - Análisis de matriz de confusión y detección de casos de error en test.
    """

    @classmethod
    def train(cls, dataset_path: str = None) -> Tuple[Pipeline, Dict[str, Any]]:
        path = dataset_path or settings.DATASET_PATH
        if not os.path.exists(path):
            raise FileNotFoundError(f"No se encontró el dataset en la ruta: {path}")

        logger.info(f"[Trainer] Cargando dataset desde {path}...")
        df = pd.read_csv(path)

        if "texto" not in df.columns or "intencion" not in df.columns:
            raise ValueError("El dataset debe contener al menos las columnas 'texto' e 'intencion'.")

        # Limpieza de nulos y aplicación de preprocesamiento normalizado
        df = df.dropna(subset=["texto", "intencion"])
        df["texto_limpio"] = df["texto"].apply(preprocessor.clean)
        
        # Eliminar registros vacíos posteriores a la limpieza
        df = df[df["texto_limpio"].str.strip() != ""]
        df = df.drop_duplicates(subset=["texto_limpio"])

        X = df["texto_limpio"].values
        y = df["intencion"].values

        total_samples = len(df)
        classes_present = sorted(list(set(y)))

        # Partición fija y reproducible (75% train, 25% test) estratificada para evitar sesgo
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.25,
            random_state=42,
            stratify=y if len(classes_present) > 1 else None
        )

        logger.info(f"[Trainer] Muestras: Total={total_samples}, Train={len(X_train)}, Test={len(X_test)}")

        # -------------------------------------------------------------------------
        # 1. LÍNEA BASE OBLIGATORIA (DummyClassifier)
        # -------------------------------------------------------------------------
        dummy = DummyClassifier(strategy="most_frequent", random_state=42)
        dummy.fit(X_train, y_train)
        y_pred_dummy = dummy.predict(X_test)

        baseline_metrics = {
            "model_name": "Línea Base (DummyClassifier - Most Frequent)",
            "accuracy": round(float(accuracy_score(y_test, y_pred_dummy)), 4),
            "recall_intencion_compra": round(float(recall_score(
                y_test, y_pred_dummy, labels=["intencion_compra"], average="micro", zero_division=0
            )), 4),
            "f1_macro": round(float(f1_score(y_test, y_pred_dummy, average="macro", zero_division=0)), 4)
        }

        # -------------------------------------------------------------------------
        # 2. MODELO PRINCIPAL (TF-IDF + LogisticRegression con GridSearchCV)
        # -------------------------------------------------------------------------
        base_lr_pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(
                sublinear_tf=True
            )),
            ('clf', LogisticRegression(
                class_weight='balanced',
                max_iter=1000,
                random_state=42
            ))
        ])

        param_grid_lr = {
            'tfidf__ngram_range': [(1, 1), (1, 2)],
            'tfidf__max_features': [2000, 4000],
            'clf__C': [0.5, 1.0, 2.0]
        }

        # Búsqueda de hiperparámetros con 5-Fold Stratified CV optimizando recall_macro
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        grid_lr = GridSearchCV(base_lr_pipeline, param_grid_lr, cv=cv, scoring='recall_macro', n_jobs=-1)
        grid_lr.fit(X_train, y_train)

        champion_pipeline = grid_lr.best_estimator_
        train_cv_mean = round(float(grid_lr.best_score_), 4)

        y_pred_champ = champion_pipeline.predict(X_test)
        
        champ_acc = round(float(accuracy_score(y_test, y_pred_champ)), 4)
        champ_recall_compra = round(float(recall_score(
            y_test, y_pred_champ, labels=["intencion_compra"], average="micro", zero_division=0
        )), 4)
        champ_precision_compra = round(float(precision_score(
            y_test, y_pred_champ, labels=["intencion_compra"], average="micro", zero_division=0
        )), 4)
        champ_f1 = round(float(f1_score(y_test, y_pred_champ, average="macro", zero_division=0)), 4)

        # -------------------------------------------------------------------------
        # 3. MODELO ALTERNATIVO DE COMPARACIÓN (TF-IDF + RandomForestClassifier)
        # -------------------------------------------------------------------------
        rf_pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=3000
            )),
            ('clf', RandomForestClassifier(
                n_estimators=100,
                max_depth=15,
                random_state=42
            ))
        ])
        rf_pipeline.fit(X_train, y_train)
        y_pred_rf = rf_pipeline.predict(X_test)

        rf_metrics = {
            "model_name": "RandomForest (Unidad 3)",
            "accuracy": round(float(accuracy_score(y_test, y_pred_rf)), 4),
            "recall_intencion_compra": round(float(recall_score(
                y_test, y_pred_rf, labels=["intencion_compra"], average="micro", zero_division=0
            )), 4),
            "f1_macro": round(float(f1_score(y_test, y_pred_rf, average="macro", zero_division=0)), 4)
        }

        # -------------------------------------------------------------------------
        # 4. ANÁLISIS DE ERRORES EN TEST (Mínimo 3 casos para Sección 6.1)
        # -------------------------------------------------------------------------
        error_cases: List[Dict[str, str]] = []
        for text, real_label, pred_label in zip(X_test, y_test, y_pred_champ):
            if real_label != pred_label:
                error_cases.append({
                    "texto": text,
                    "intencion_real": real_label,
                    "intencion_predicha": pred_label,
                    "hipotesis": "Ambigüedad léxica o expresión corta susceptible de doble interpretación en el live."
                })
                if len(error_cases) >= 5:
                    break

        report = classification_report(y_test, y_pred_champ, output_dict=True, zero_division=0)
        matrix = confusion_matrix(y_test, y_pred_champ, labels=classes_present).tolist()

        metrics = {
            "total_samples": total_samples,
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "train_cv_accuracy_mean": train_cv_mean,
            "accuracy": champ_acc,
            "recall_intencion_compra": champ_recall_compra,
            "precision_intencion_compra": champ_precision_compra,
            "f1_macro": champ_f1,
            "classes": classes_present,
            "baseline": baseline_metrics,
            "comparison": [
                baseline_metrics,
                {
                    "model_name": "Regresión Logística (Seleccionado - APF2/APF3)",
                    "accuracy": champ_acc,
                    "recall_intencion_compra": champ_recall_compra,
                    "f1_macro": champ_f1,
                    "train_cv_accuracy": train_cv_mean
                },
                rf_metrics
            ],
            "error_cases": error_cases,
            "classification_report": report,
            "confusion_matrix": matrix,
        }

        # Guardar modelo serializado (.joblib)
        os.makedirs(os.path.dirname(settings.MODEL_PATH), exist_ok=True)
        joblib.dump(champion_pipeline, settings.MODEL_PATH)
        logger.info(f"[Trainer] Modelo guardado exitosamente en {settings.MODEL_PATH}. Accuracy={champ_acc}, Recall={champ_recall_compra}")

        return champion_pipeline, metrics


trainer = ModelTrainer()
