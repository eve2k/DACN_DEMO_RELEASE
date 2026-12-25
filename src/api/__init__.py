"""FastAPI demo for medical Vietnamese fake/real news classification."""
from .service import InferenceService, MODELS

__all__ = ["InferenceService", "MODELS"]
