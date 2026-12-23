"""Language models on Groq."""

import json
import time
from collections.abc import Callable

import httpx
from pydantic import SecretStr

from app.llm.base import LLMError, RateLimited
from app.llm.privacy import hide_personal_data

URL = "https://api.groq.com/openai/v1/chat/completions"
ATTEMPTS = 4


class Groq:
    def __init__(
        self,
        key: SecretStr,
        model: str,
        max_wait: float = 10,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        """max_wait: the longest pause, in seconds, accepted when the limit per minute is reached."""
        self.model = model
        self.tokens_used = 0
        self._key = key
        self._max_wait = max_wait
        self._sleep = sleep
        self._client = httpx.Client(timeout=30, transport=transport)

    def ask(self, instructions: str, text: str, schema: dict, max_tokens: int = 1000) -> dict:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": hide_personal_data(text)},
            ],
            "temperature": 0,
            "max_completion_tokens": max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer", "strict": True, "schema": schema},
            },
        }
        if "gpt-oss" in self.model:
            body["reasoning_effort"] = "low"

        reason = ""
        for attempt in range(ATTEMPTS):
            wait = 2.0**attempt
            try:
                response = self._client.post(
                    URL, json=body, headers={"Authorization": f"Bearer {self._key.get_secret_value()}"}
                )
            except httpx.TransportError as error:
                reason = f"no connection ({type(error).__name__})"
            else:
                if response.is_success:
                    return self._read(response)
                reason = f"{response.status_code}: {_message(response)}"
                if response.status_code == 429:
                    wait = _seconds(response.headers.get("retry-after"), default=wait)
                    if wait > self._max_wait:
                        raise RateLimited(f"Groq {reason}", wait)
                elif response.status_code < 500:
                    raise LLMError(f"Groq {reason}")
            if attempt < ATTEMPTS - 1:
                self._sleep(wait)
        raise LLMError(f"Groq {reason}")

    def _read(self, response: httpx.Response) -> dict:
        data = response.json()
        self.tokens_used += data.get("usage", {}).get("total_tokens", 0)
        choice = data["choices"][0]
        try:
            return json.loads(choice["message"]["content"])
        except (TypeError, ValueError) as error:
            raise LLMError(f"Groq sent no valid JSON (finished: {choice.get('finish_reason')})") from error


def _message(response: httpx.Response) -> str:
    try:
        return response.json()["error"]["message"]
    except (ValueError, KeyError, TypeError):
        return response.reason_phrase


def _seconds(value: str | None, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
