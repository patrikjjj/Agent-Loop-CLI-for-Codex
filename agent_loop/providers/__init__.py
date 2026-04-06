from ..errors import ProviderError
from .anthropic import ClaudeProvider
from .gemini import GeminiProvider
from .native import NativeClaudeProvider, NativeGeminiProvider
from .ollama import OllamaProvider


def create_provider(model_alias: str, *, working_dir: str | None = None):
    providers = {
        "claude": lambda: NativeClaudeProvider(working_dir=working_dir),
        "gemini": lambda: NativeGeminiProvider(model="gemini-2.5-pro", working_dir=working_dir),
        "ollama": lambda: OllamaProvider(),
    }
    try:
        provider_factory = providers[model_alias]
    except KeyError as exc:
        raise ProviderError(f"unsupported model alias: {model_alias}") from exc
    return provider_factory()


__all__ = [
    "ClaudeProvider",
    "GeminiProvider",
    "NativeClaudeProvider",
    "NativeGeminiProvider",
    "OllamaProvider",
    "create_provider",
]
