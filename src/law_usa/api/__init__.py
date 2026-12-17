"""FastAPI REST service for legal evidence retrieval."""

from law_usa.api.app import CitationLookupResponse, app, create_app

__all__ = ["CitationLookupResponse", "app", "create_app"]
