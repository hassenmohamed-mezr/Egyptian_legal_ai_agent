"""What the app needs from a language model, whoever runs it. A local model will be another LLMProvider."""

from typing import Protocol


class LLMError(Exception):
    """The model gave no usable answer. The message is for the log, not for users."""


class RateLimited(LLMError):
    """The quota is used up. `wait` is the number of seconds until it opens again."""

    def __init__(self, message: str, wait: float):
        super().__init__(message)
        self.wait = wait


class LLMProvider(Protocol):
    model: str

    def ask(self, instructions: str, text: str, schema: dict, max_tokens: int = 1000) -> dict:
        """Answer in JSON that follows the schema. Raises LLMError."""
