import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.ml.model_manager import model_manager
from app.routers import classify, train

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("ms-intent-ai-service")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Ciclo de vida: carga el modelo scikit-learn en memoria al iniciar."""
    logger.info(f"Iniciando {settings.SERVICE_NAME} v{settings.VERSION} en puerto {settings.PORT}...")
    model_manager.load_or_train()
    yield
    logger.info(f"Deteniendo {settings.SERVICE_NAME}...")


app = FastAPI(
    title="MS-Intent-AI-Service",
    description="Motor NLP e Inteligencia Artificial de detección de intenciones de compra (LiveCloud - Basic 21)",
    version=settings.VERSION,
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(classify.router)
app.include_router(train.router)


@app.get("/health", tags=["Health"])
def health_check():
    return {
        "status": "UP",
        "service": settings.SERVICE_NAME,
        "version": settings.VERSION,
        "modelVersion": settings.MODEL_VERSION,
        "modelSha256": model_manager.model_sha256,
        "confidenceThreshold": settings.CONFIDENCE_THRESHOLD,
        "modelLoaded": model_manager.pipeline is not None
    }


@app.get("/", tags=["Root"])
def root():
    return {
        "service": settings.SERVICE_NAME,
        "version": settings.VERSION,
        "docs": "/docs",
        "health": "/health"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=settings.HOST, port=settings.PORT, reload=True)
