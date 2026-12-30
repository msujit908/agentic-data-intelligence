"""FastAPI application entrypoint for Agentic Data Intelligence."""

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import Depends, FastAPI

from api.routes.analytics import router as analytics_router
from app.config import Settings, get_settings
from app.dependencies import get_app_settings
from app.logging_config import setup_logging


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize logging and application resources on startup."""
    settings = get_settings()
    logger = setup_logging(level=settings.log_level)
    logger.info(
        "Starting %s v%s (env=%s, db_type=%s, llm_provider=%s)",
        settings.app_name,
        settings.app_version,
        settings.app_env,
        settings.db_type,
        settings.llm_provider,
    )
    yield
    logger.info("Shutting down %s", settings.app_name)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()
    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Autonomous multi-agent analytics and Text-to-SQL platform.",
        lifespan=lifespan,
    )
    application.include_router(analytics_router)

    @application.get("/api/v1/health", tags=["system"])
    def health_check(cfg: Settings = Depends(get_app_settings)) -> dict[str, str]:
        """Return service health and non-sensitive runtime metadata."""
        return {
            "status": "ok",
            "app_name": cfg.app_name,
            "version": cfg.app_version,
            "environment": cfg.app_env,
            "db_type": cfg.db_type,
            "llm_provider": cfg.llm_provider,
        }

    return application


app = create_app()
