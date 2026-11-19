import httpx
from typing import Any, Dict

from src.core.config import settings


class OllamaClient:
    """Клиент для взаимодействия с локальной LLM через Ollama."""

    def __init__(
        self,
        base_url: str = "http://ollama:11434",
        model: str | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model or settings.llm_model

    async def generate(
        self,
        prompt: str,
        temperature: float = 0.3,
    ) -> Dict[str, Any]:
        """Отправляет запрос модели и возвращает результат."""

        url = f"{self.base_url}/api/generate"

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
            },
        }

        async with httpx.AsyncClient(timeout=300.0) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            result = response.json()

        return {
            "response": result.get("response", ""),
            "model": result.get("model", self.model),
            "tokens_used": (
                result.get("prompt_eval_count", 0)
                + result.get("eval_count", 0)
            ),
        }
