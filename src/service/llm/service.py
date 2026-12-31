from typing import Any, Dict

from src.core.config import settings
from src.core.logger import logger
from src.service.llm.gigachat_client import GigaChatClient
from src.service.llm.local_client import LocalClient

TITLES = {"local": "Локальная модель (llama.cpp)", "gigachat": "GigaChat API"}


class LLMService:
    """Выбор языковой модели: локальная через llama.cpp или GigaChat API."""

    def __init__(self):
        self.providers = {"local": LocalClient(), "gigachat": GigaChatClient()}

    async def generate(
        self, prompt: str, system: str | None = None, provider: str | None = None
    ) -> Dict[str, Any]:
        """Генерирует ответ. Без provider берётся LLM_PROVIDER из настроек.

        На другого провайдера сами не переключаемся: документы не должны уйти
        во внешний API без ведома пользователя.
        """
        provider = provider or settings.llm_provider
        if provider not in self.providers:
            raise ValueError(f"Неподдерживаемый провайдер: {provider}")
        result = await self.providers[provider].generate(prompt, system)
        logger.info(
            f"llm.done provider={provider} model={result['model']} tokens={result['tokens_used']}"
        )
        return result

    async def describe(self) -> Dict[str, Any]:
        """Какие модели есть и почему какая-то из них недоступна."""
        providers = []
        for name, client in self.providers.items():
            reason = await client.status()
            providers.append(
                {
                    "id": name,
                    "title": TITLES[name],
                    "model": client.model,
                    "available": reason is None,
                    "reason": reason,
                }
            )
        return {"default": settings.llm_provider, "providers": providers}

    async def close(self) -> None:
        for client in self.providers.values():
            await client.close()
