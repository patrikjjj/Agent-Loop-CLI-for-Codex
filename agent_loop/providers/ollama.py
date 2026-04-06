import os
try:
    import ollama
except ImportError:
    ollama = None

from ..errors import ProviderError
from .base import ReviewProvider

DEFAULT_OLLAMA_MODEL = "llama3"


class OllamaProvider(ReviewProvider):
    def __init__(
        self,
        model: str | None = None,
    ) -> None:
        if ollama is None:
            raise ProviderError(
                "the 'ollama' package is not installed; please run `pip install ollama`"
            )

        self.model = model or os.getenv("agent_loop_OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)

    def review(self, system_instruction: str, user_payload: str) -> str:
        try:
            response = ollama.chat(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": system_instruction,
                    },
                    {
                        "role": "user",
                        "content": user_payload,
                    },
                ],
            )
            if response and response["message"] and response["message"]["content"]:
                return response["message"]["content"]
            else:
                raise ProviderError("Ollama response did not include content.")
        except Exception as e:
            raise ProviderError(f"Ollama request failed: {e}") from e

