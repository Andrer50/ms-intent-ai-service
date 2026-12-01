# Changelog — MS-Intent-AI-Service (LiveCloud · Basic 21)

Registro de cambios entre la entrega de **APF3 (`v1.0.0`)** y la versión final integrada **PROY (`v2.0.0`)**.

---

## [2.0.0] — PROY Final (`intent-v2.0.0`)

### Correcciones al modelo base de APF3 (Paso 2a)
- **O1 (Emojis descartados):** `clean_comment_v2` reemplaza emojis por el token explícito `tokemoji` en `app/ml/preprocessor.py`, evitando vectores vacíos en comentarios compuestos solo por emojis.
- **O2 (Métrica de selección):** `GridSearchCV` optimiza `f1_macro` sobre validación cruzada estratificada (5 folds) en entrenamiento; la meta de negocio (`Recall compra >= 0.85`) se valida de forma independiente.
- **O3 (Comparación justa):** Regresión Logística y Random Forest se comparan con exactamente las mismas métricas (`accuracy`, `f1_macro`, `recall_macro`) en la misma partición (`random_state=42`).
- **O4 (Normalización ortográfica y preguntas):** Eliminación de tildes (NFD), token explícito `tokpregunta` para `?` / `¿` y enmascarado de teléfonos (`toktel`) y correos (`tokemail`) conforme a la Ley N.° 29733.
- **O5 (Consistencia de etiquetas):** Corrección de `COM0102` (`"donde hago el pago?"`) de `consulta` a `intencion_compra` en `app/ml/data/dataset_comentarios_basic21_v2.csv`.

### Mejoras del modelo y del servicio (Paso 2b y Paso 3)
- **Representación enriquecida (`FeatureUnion`):** Combinación de TF-IDF de palabras `(1, 1)` + TF-IDF de n-gramas de caracteres `char_wb (2, 4)` + `LogisticRegression(C=1, class_weight='balanced')` exportado en `models_saved/intent_pipeline_v2.joblib` (`SHA-256[:16] = 0a9e2eb34f818d4c`).
- **Métricas en test intacto (n = 63):** Accuracy `0.952 -> 0.984`, Precisión compra `0.933 -> 1.000`, Recall compra `1.000`, Recall spam `0.923 -> 1.000`, F1 macro `0.952 -> 0.980`.
- **Umbral configurable y degradación controlada:** Incorporación de `CONFIDENCE_THRESHOLD` (`0.55` por defecto) y validación de rango en `app/ml/model_manager.py`, más degradación por reglas en `ms-chat-service/app/services/ai_client.py` cuando el servicio IA no responde o excede el timeout.
- **Trazabilidad y auditoría:** Registro automático de cada inferencia en `logs/predictions.jsonl` (fecha UTC, entrada anonimizada, intención, confianza, probabilidades, versión y umbral) y nuevo endpoint `GET /api/v1/predictions/recent`.
- **Despliegue:** Actualización de `docker-compose.yml` a `ms-intent-ai-service:2.0` con volumen persistente `./logs:/app/logs`.

---

## [1.0.0] — APF3 (`intent-v1.0.0`)
- Pipeline inicial `TfidfVectorizer` de palabras + `LogisticRegression(class_weight='balanced')` serializado en `models_saved/intent_pipeline.joblib`.
- Dataset inicial simulado `app/ml/data/dataset_comentarios_basic21.csv` (250 registros, columna `origen = simulado`).
- API FastAPI inicial (`/api/v1/classify`, `/api/v1/train`, `/api/v1/metrics`, `/health`) integrada vía Docker en AWS Lightsail.
