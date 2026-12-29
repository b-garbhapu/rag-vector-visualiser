"""
FastAPI application entry point for RAG Vector Visualiser.
"""

import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.config import router as config_router
from app.api.documents import router as documents_router
from app.api.embeddings import router as embeddings_router
from app.api.experiments import router as experiments_router
from app.api.generation import router as generation_router
from app.api.health import router as health_router
from app.api.search import router as search_router
from app.api.vectors import router as vectors_router
from app.api.wiki import router as wiki_router
from app.config import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    application = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(health_router)
    application.include_router(config_router)
    application.include_router(documents_router)
    application.include_router(embeddings_router)
    application.include_router(vectors_router)
    application.include_router(search_router)
    application.include_router(generation_router)
    application.include_router(experiments_router)
    application.include_router(wiki_router)
    return application


app = create_app()
