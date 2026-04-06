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

GEMINI_API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_GEMINI_MODEL = "gemini-2.5-pro"


class GeminiProvider(ReviewProvider):
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> None:
        load_project_env()
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model = model or os.getenv("agent_loop_GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature

        if not self.api_key:
            raise ProviderError("GEMINI_API_KEY is not set")

    def review(self, system_instruction: str, user_payload: str) -> str:
        url = f"{GEMINI_API_ROOT}/{self.model}:generateContent"
        payload = {
            "systemInstruction": {
                "parts": [
                    {
                        "text": system_instruction,
                    }
                ]
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": user_payload,
                        }
                    ],
                }
            ],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_output_tokens,
                "responseMimeType": "text/plain",
            },
        }
        headers = {
            "content-type": "application/json",
            "x-goog-api-key": self.api_key,
        }

        response = post_json(url, headers, payload)
        candidates = response.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            prompt_feedback = response.get("promptFeedback", {})
            if isinstance(prompt_feedback, dict) and prompt_feedback.get("blockReason"):
                raise ProviderError(
                    f"Gemini blocked the request: {prompt_feedback['blockReason']}"
                )
            raise ProviderError("Gemini response did not include candidates")

        first_candidate = candidates[0]
        if not isinstance(first_candidate, dict):
            raise ProviderError("Gemini response contained an invalid candidate")

        content = first_candidate.get("content", {})
        review_text = extract_text_parts(content.get("parts"))
        if not review_text:
            finish_reason = first_candidate.get("finishReason")
            if finish_reason:
                raise ProviderError(
                    f"Gemini response did not include text content (finishReason={finish_reason})"
                )
            raise ProviderError("Gemini response did not include text content")
        return review_text

