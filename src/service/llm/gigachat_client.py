"""Клиент GigaChat API на официальном SDK."""

from pathlib import Path
from typing import Any, Dict

import httpx
from gigachat import GigaChat
from gigachat.exceptions import (
    AuthenticationError,
    ForbiddenError,
    GigaChatException,
    NotFoundError,
    RateLimitError,
)

from src.core.config import settings
from src.core.logger import logger
from src.service.llm.errors import LLMError


class GigaChatClient:
    def __init__(self):
        self.model = settings.gigachat_model
        self._client: GigaChat | None = None

    async def status(self) -> str | None:
        """Почему провайдером нельзя пользоваться. None — настройки на месте.

        Сам ключ не проверяется: для этого нужен запрос к API.
        """
        if not settings.gigachat_credentials.get_secret_value():
            return "не задан GIGACHAT_CREDENTIALS в .env"
        ca_file = settings.gigachat_ca_bundle_file
        if ca_file and not Path(ca_file).is_file():
            return f"не найден сертификат {ca_file}"
        return None

    def _sdk(self) -> GigaChat:
        # Один клиент на приложение: SDK хранит токен и сам обновляет его раз в полчаса
        if self._client is None:
            self._client = GigaChat(
                credentials=settings.gigachat_credentials.get_secret_value(),
                scope=settings.gigachat_scope,
                model=self.model,
                ca_bundle_file=settings.gigachat_ca_bundle_file or None,
                timeout=settings.gigachat_timeout,
                max_retries=2,
            )
        return self._client

    async def generate(
        self, prompt: str, system: str | None = None, temperature: float = 0.1
    ) -> Dict[str, Any]:
        """Отправляет запрос модели и возвращает результат."""
        reason = await self.status()
        if reason:
            raise LLMError(f"GigaChat недоступен: {reason}")

        messages = [{"role": "user", "content": prompt}]
        if system:
            messages.insert(0, {"role": "system", "content": system})
        try:
            result = await self._sdk().achat({"messages": messages, "temperature": temperature})
        except (GigaChatException, httpx.HTTPError, OSError) as exc:
            # Только тип и код: в тексте ошибок SDK есть адреса и заголовки
            code = getattr(exc, "status_code", None)
            logger.error(f"llm.failed provider=gigachat error={type(exc).__name__} status={code}")
            raise LLMError(f"GigaChat: {_explain(exc)}") from exc

        return {
            "response": result.choices[0].message.content,
            "model": result.model,
            "tokens_used": result.usage.total_tokens,
        }

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


def _explain(exc: Exception) -> str:
    if isinstance(exc, AuthenticationError):
        return "ключ не принят, проверьте GIGACHAT_CREDENTIALS и GIGACHAT_SCOPE"
    if isinstance(exc, ForbiddenError):
        return "нет доступа, проверьте GIGACHAT_SCOPE и тариф"
    if isinstance(exc, NotFoundError):
        return "модель не найдена, проверьте GIGACHAT_MODEL"
    if isinstance(exc, RateLimitError):
        return "слишком много запросов, повторите позже"
    if "CERTIFICATE_VERIFY_FAILED" in str(exc):
        return "сертификат не проверен, укажите GIGACHAT_CA_BUNDLE_FILE (см. README)"
    if isinstance(exc, httpx.TimeoutException):
        return "истекло время ожидания ответа"
    if isinstance(exc, (httpx.HTTPError, OSError)):
        return "нет связи с сервером"
    return "сервис вернул ошибку"
