import json
from abc import ABC, abstractmethod
from urllib import error, request

from ..errors import ProviderError

DEFAULT_TIMEOUT_SECONDS = 30
DEFAULT_MAX_OUTPUT_TOKENS = 1200
DEFAULT_TEMPERATURE = 0.1


class ReviewProvider(ABC):
    @abstractmethod
    def review(self, system_instruction: str, user_payload: str) -> str:
        """Return a plain-text review response."""


def post_json(
    url: str,
    headers: dict[str, str],
    payload: dict,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> dict:
    request_body = json.dumps(payload).encode("utf-8")
    http_request = request.Request(url, data=request_body, headers=headers, method="POST")

    try:
        with request.urlopen(http_request, timeout=timeout) as response:
            status = getattr(response, "status", None) or response.getcode()
            raw_body = response.read()
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()
        if len(detail) > 400:
            detail = f"{detail[:397]}..."
        reason = detail or str(exc.reason)
        raise ProviderError(f"provider request failed with HTTP {exc.code}: {reason}") from exc
    except error.URLError as exc:
        raise ProviderError(f"provider request failed: {exc.reason}") from exc

    if status >= 400:
        raise ProviderError(f"provider request failed with HTTP {status}")

    try:
        return json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProviderError("provider returned invalid JSON") from exc


def extract_text_parts(parts: object) -> str:
    if not isinstance(parts, list):
        return ""

    text_chunks = []
    for part in parts:
        if isinstance(part, dict):
            text_value = part.get("text")
            if isinstance(text_value, str) and text_value.strip():
                text_chunks.append(text_value.strip())
    return "\n".join(text_chunks)
