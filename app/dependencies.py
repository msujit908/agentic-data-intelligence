"""FastAPI dependency injection providers."""

from app.config import Settings, get_settings


def get_app_settings() -> Settings:
    """Provide cached application settings to FastAPI routes."""
    return get_settings()
