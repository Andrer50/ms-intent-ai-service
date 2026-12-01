# MS-Intent-AI-Service (LiveCloud - Basic 21 · v2.0.0)

Microservicio de Inteligencia Artificial y Procesamiento de Lenguaje Natural (NLP) para detección e inferencia en tiempo real de intenciones de compra en Live Commerce.

## 🎯 Objetivo (PROY Final - UTP)
Clasificar en tiempo real los comentarios emitidos durante las transmisiones en vivo de **Basic 21** en tres clases fundamentales:
1. `intencion_compra`: Expresiones donde el comprador desea separar, pagar o adquirir una prenda (ej. *"Separame dos tops en negro talla M"*).
2. `consulta`: Preguntas sobre tallas, precios, disponibilidad o métodos de entrega (ej. *"¿tienen envío a Arequipa?"*).
3. `spam`: Saludos, emojis o interacción social sin valor comercial (ej. *"🔥🔥🔥"*).

## 🔬 Algoritmo y Arquitectura ML (`intent-v2.0.0`)
- **Preprocesamiento (`clean_comment_v2`):** Minúsculas, enmascarado de teléfonos (`toktel`) y correos (`tokemail`) conforme a la Ley N.° 29733, tokens explícitos `tokemoji` y `tokpregunta`, eliminación de tildes (NFD) y reducción de letras repetidas.
- **Vectorización (`FeatureUnion`):** TF-IDF de palabras `(1, 1)` + TF-IDF de n-gramas de caracteres `char_wb (2, 4)` (`2,729` características).
- **Clasificador:** `LogisticRegression(C=1, class_weight='balanced')` optimizado por `f1_macro` con 5-Fold Stratified CV (`random_state=42`).
- **Artefacto servido:** `models_saved/intent_pipeline_v2.joblib` (`SHA-256[:16] = 0a9e2eb34f818d4c`).
- **Umbral configurable y auditoría:** `CONFIDENCE_THRESHOLD` (`0.55` por defecto) y registro de cada inferencia en `logs/predictions.jsonl`.
- **Latencia:** `~1.04 ms` por comentario en CPU.

## 📡 Endpoints de la API

| Método | Endpoint | Descripción |
| :--- | :--- | :--- |
| `POST` | `/api/v1/classify` | Clasifica la intención de un comentario en vivo y devuelve acción en lenguaje de negocio y `model_version`. |
| `GET` | `/api/v1/predictions/recent` | Retorna las últimas predicciones registradas en `logs/predictions.jsonl` para auditoría y control de drift. |
| `POST` | `/api/v1/train` | Reentrena el pipeline v2 con `dataset_comentarios_basic21_v2.csv` y reporta métricas. |
| `GET` | `/api/v1/metrics` | Retorna versión, SHA-256, Accuracy, Recall de `intencion_compra`, F1 macro y umbral activo. |
| `GET` | `/health` | Health check para Docker / Portainer (incluye versión y SHA-256 del modelo cargado). |
| `GET` | `/docs` | Documentación interactiva Swagger. |

## 🛠️ Ejecución Local o con Docker

```bash
# Con Docker Compose (recomendado para AWS Lightsail)
docker compose up -d --build

# Ejecución local
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -m uvicorn app.main:app --host 0.0.0.0 --port 8086 --reload
```
