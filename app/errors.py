"""Lightweight error types shared by the API and agent modules."""


class LLMNotConfiguredError(RuntimeError):
    """Raised when a chat request arrives without a usable Groq API key."""
