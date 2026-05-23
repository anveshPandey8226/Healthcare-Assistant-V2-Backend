"""
MedAssist AI — FastAPI application entry point.
All routes live in app/api/routes.py.
"""
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from app.core.config import settings
from app.db.database import init_db
from app.services.rag_service import rag_service
from app.api.routes import router


# ─── Logging ──────────────────────────────────────────────────────────────────
logger.remove()
logger.add(
    sys.stdout,
    colorize=True,
    format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}",
)


# ─── Lifespan ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"🚀  Starting {settings.APP_NAME} v{settings.APP_VERSION}")
    await init_db()
    logger.info("✅  Database initialised")
    await rag_service.initialize()
    logger.info("✅  RAG service initialised")
    yield
    logger.info("👋  Shutting down …")


# ─── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title       = settings.APP_NAME,
    version     = settings.APP_VERSION,
    description = "AI-powered healthcare appointment assistant — multi-agent LangGraph workflow",
    docs_url    = "/docs",
    redoc_url   = "/redoc",
    lifespan    = lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins     = settings.cors_origins_list,
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

app.include_router(router)
