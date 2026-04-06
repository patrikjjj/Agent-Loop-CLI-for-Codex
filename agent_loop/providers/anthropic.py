import os

from ..env import load_project_env
from ..errors import ProviderError
from .base import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_TEMPERATURE,
    ReviewProvider,
    extract_text_parts,
    post_json,
)

ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_CLAUDE_MODEL = "claude-sonnet-4-20250514"


class ClaudeProvider(ReviewProvider):
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> None:
        load_project_env()
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.model = model or os.getenv("agent_loop_CLAUDE_MODEL", DEFAULT_CLAUDE_MODEL)
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature

        if not self.api_key:
            raise ProviderError("ANTHROPIC_API_KEY is not set")

    def review(self, system_instruction: str, user_payload: str) -> str:
        payload = {
            "model": self.model,
            "max_tokens": self.max_output_tokens,
            "temperature": self.temperature,
            "system": system_instruction,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": user_payload,
                        }
                    ],
                }
            ],
        }
        headers = {
            "content-type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }

        response = post_json(ANTHROPIC_API_URL, headers, payload)
        review_text = extract_text_parts(response.get("content"))
        if not review_text:
            raise ProviderError("Anthropic response did not include text content")
        return review_text

