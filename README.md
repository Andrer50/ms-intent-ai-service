# MS-Intent-AI-Service (LiveCloud - Basic 21)

Microservicio de Inteligencia Artificial y Procesamiento de Lenguaje Natural (NLP) para detección e inferencia en tiempo real de intenciones de compra en Live Commerce.

## 🎯 Objetivo (APF3 - UTP)
Clasificar en tiempo real los comentarios emitidos durante las transmisiones en vivo en tres clases fundamentales:
1. `intencion_compra`: Expresiones donde el comprador desea separar o adquirir una prenda (ej. *"separame 2 en negro talla S"*).
2. `consulta`: Preguntas sobre tallas, precios, disponibilidad o métodos de entrega (ej. *"¿hacen envíos a provincia?"*).
3. `spam`: Saludos, emojis o texto sin valor comercial (ej. *"🔥🔥🔥"*).

## 🔬 Algoritmo y Arquitectura ML
- **Preprocesamiento:** Conversión a minúsculas, reducción de caracteres repetidos, anonimización de teléfonos (`<TEL>`) y correos (`<EMAIL>`).
- **Vectorización:** `TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, max_features=5000)`.
- **Clasificador:** `LogisticRegression(class_weight='balanced')`.
- **Latencia:** Inferencia en memoria `< 5 ms` por comentario.

## 📡 Endpoints de la API

| Método | Endpoint | Descripción |
| :--- | :--- | :--- |
| `POST` | `/api/v1/classify` | Clasifica la intención de un comentario en vivo. |
| `POST` | `/api/v1/train` | Entrena el modelo con el dataset actualizado y reporta métricas. |
| `GET` | `/api/v1/metrics` | Retorna Accuracy, Recall de `intencion_compra` y matriz de confusión para el informe APF3. |
| `GET` | `/health` | Health check para Docker / Portainer. |
| `GET` | `/docs` | Documentación interactiva Swagger. |

## 🛠️ Ejecución Local

```bash
# Crear entorno virtual
python -m venv venv
venv\Scripts\activate

# Instalar dependencias
pip install -r requirements.txt

# Iniciar servicio
python -m uvicorn app.main:app --host 0.0.0.0 --port 8086 --reload
```
