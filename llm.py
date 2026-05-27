"""LLM Adapter — OpenAI-compatible API client (OpenRouter / Ollama)"""

import logging

from openai import OpenAI

import config

logger = logging.getLogger(__name__)


class LLMAdapter:
    """Provider-agnostic LLM adapter using OpenAI-compatible API."""

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ):
        self.provider = provider or config.LLM_PROVIDER
        self.model = model or config.LLM_MODEL
        self.api_key = api_key or config.LLM_API_KEY
        self.base_url = base_url or config.LLM_BASE_URL

        # Ollama doesn't require an API key
        client_kwargs = {"base_url": self.base_url}
        if self.provider != "ollama":
            client_kwargs["api_key"] = self.api_key

        self.client = OpenAI(**client_kwargs)
        logger.info("LLM adapter: provider=%s model=%s", self.provider, self.model)

    def generate(
            self,
            system_prompt: str,
            user_prompt: str,
            stream: bool = False) -> str:
        """Generate a response from the LLM.

        Args:
            system_prompt: System-level instruction
            user_prompt: User message (question + context)
            stream: If True, returns an iterator of deltas

        Returns:
            Generated text string, or stream iterator
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        kwargs = {
            "model": self.model,
            "messages": messages,
            "max_tokens": config.LLM_MAX_TOKENS,
            "temperature": config.LLM_TEMPERATURE,
            "stream": stream,
        }

        # Ollama doesn't support max_tokens in the same way
        if self.provider == "ollama":
            kwargs.pop("max_tokens", None)

        if stream:
            return self._stream_response(kwargs)

        try:
            response = self.client.chat.completions.create(**kwargs)
            text = response.choices[0].message.content.strip()
            logger.debug("LLM response (%d chars): %s...", len(text), text[:80])
            return text
        except Exception as e:
            logger.error("LLM API error: %s", e)
            raise

    def _stream_response(self, kwargs: dict):
        """Stream response, yielding text deltas."""
        try:
            stream = self.client.chat.completions.create(**kwargs)
            for chunk in stream:
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    yield delta.content
        except Exception as e:
            logger.error("LLM stream error: %s", e)
            raise

    def generate_stream(self, system_prompt: str, user_prompt: str):
        """Convenience method that returns a stream iterator."""
        return self.generate(system_prompt, user_prompt, stream=True)


# Singleton
_adapter: LLMAdapter | None = None


def get_adapter() -> LLMAdapter:
    global _adapter
    if _adapter is None:
        _adapter = LLMAdapter()
    return _adapter
