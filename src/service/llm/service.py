
from typing import Any, Dict

from src.service.llm.ollama_client import OllamaClient


class LLMService:
    """Сервис для работы с языковыми моделями."""

    def __init__(self):
        self.ollama = OllamaClient()

    async def generate(
        self,
        prompt: str,
        provider: str = "ollama",
    ) -> Dict[str, Any]:
        """Генерирует ответ с помощью выбранного провайдера."""

        if provider == "ollama":
            return await self.ollama.generate(prompt)

        raise ValueError(
            f"Неподдерживаемый провайдер: {provider}"
        )
