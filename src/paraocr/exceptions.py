"""Exceptions for paraOCR v3."""


class ParaOCRError(Exception):
    """Base exception for the paraOCR library."""


# Backward-compatible alias
paraOCRError = ParaOCRError


class FileProcessingError(ParaOCRError):
    """Raised when a single input file fails to open or render."""


class EngineStartupError(ParaOCRError):
    """Raised when a managed inference server (e.g. vLLM) fails to start or become healthy."""


class InferenceError(ParaOCRError):
    """Raised when a VLM inference request fails after retries."""
